"""SDPA head-dimension padding and the additive-bias cotangent.

MLX's fused SDPA kernels only cover head dims 64/80/128 (full) and 64/96/128/256 (vector);
everything else falls back to an implementation that materialises the whole score matrix. The
handler now zero-pads the head axis up to a supported dim, which is exact. These tests pin that
exactness across the head dims protein structure models actually use (AlphaFold2 8 and 32, Boltz-2
triangle attention 32 and token attention 24) as well as the natively supported ones.

They also cover the fourth `mps.sdpa_bwd` output: the cotangent of a floating (additive) mask.
Triangle attention projects its bias from the pair representation, so without that gradient the
result is wrong rather than merely incomplete.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jax_plugins.mps.ops import sdpa

try:
    MPS_DEVICE = jax.devices("mps")[0]
except (RuntimeError, IndexError):
    MPS_DEVICE = None

pytestmark = pytest.mark.skipif(MPS_DEVICE is None, reason="requires the MPS backend")

# Below and above the padding thresholds, and on both exact boundaries.
HEAD_DIMS = [8, 16, 24, 32, 63, 64, 65, 80, 96, 128]


def _reference(q, k, v, mask, scale):
    s = jnp.einsum("bhtd,bhsd->bhts", q, k) * scale + mask
    return jnp.einsum("bhts,bhsd->bhtd", jax.nn.softmax(s, axis=-1), v)


def _inputs(head_dim, *, b=2, h=2, t=16, s=16, seed=0):
    keys = jax.random.split(jax.random.PRNGKey(seed), 5)
    q, k, v = (jax.random.normal(keys[i], (b, h, t, head_dim)) for i in range(3))
    mask = jax.random.normal(keys[3], (b, h, t, s))
    cot = jax.random.normal(keys[4], (b, h, t, head_dim))
    return q, k, v, mask, cot


@pytest.mark.parametrize("head_dim", HEAD_DIMS)
def test_forward_matches_reference(head_dim):
    """Padding must not change the result, at any head dim."""
    q, k, v, mask, _ = _inputs(head_dim)
    scale = head_dim**-0.5
    got = jax.jit(lambda *a: sdpa(*a[:3], scale=scale, mask=a[3]))(
        *(jax.device_put(x, MPS_DEVICE) for x in (q, k, v, mask))
    )
    np.testing.assert_allclose(
        np.asarray(got), np.asarray(_reference(q, k, v, mask, scale)), rtol=2e-5, atol=2e-5
    )


@pytest.mark.parametrize("head_dim", [8, 24, 32, 64, 128])
def test_backward_matches_reference(head_dim):
    """dq/dk/dv survive the pad-and-slice round trip."""
    q, k, v, mask, cot = _inputs(head_dim, seed=1)
    scale = head_dim**-0.5

    def loss(fn):
        return lambda q, k, v, mask: jnp.sum(fn(q, k, v, mask) * jnp.asarray(cot))

    fused = loss(lambda q, k, v, m: sdpa(q, k, v, scale=scale, mask=m))
    ref = loss(lambda q, k, v, m: _reference(q, k, v, m, scale))
    args = tuple(jax.device_put(x, MPS_DEVICE) for x in (q, k, v, mask))
    got = jax.jit(jax.grad(fused, argnums=(0, 1, 2)))(*args)
    want = jax.grad(ref, argnums=(0, 1, 2))(q, k, v, mask)
    for name, a, b in zip("qkv", got, want):
        np.testing.assert_allclose(
            np.asarray(a), np.asarray(b), rtol=2e-4, atol=2e-4, err_msg=f"d{name}"
        )


@pytest.mark.parametrize("head_dim", [32, 64])
def test_additive_mask_cotangent(head_dim):
    """A float mask is an additive bias, so it must receive a gradient."""
    q, k, v, mask, cot = _inputs(head_dim, seed=2)
    scale = head_dim**-0.5

    def loss(fn):
        return lambda q, k, v, mask: jnp.sum(fn(q, k, v, mask) * jnp.asarray(cot))

    fused = loss(lambda q, k, v, m: sdpa(q, k, v, scale=scale, mask=m))
    ref = loss(lambda q, k, v, m: _reference(q, k, v, m, scale))
    args = tuple(jax.device_put(x, MPS_DEVICE) for x in (q, k, v, mask))
    dmask = jax.jit(jax.grad(fused, argnums=3))(*args)
    want = jax.grad(ref, argnums=3)(q, k, v, mask)
    assert np.abs(np.asarray(want)).max() > 0, "reference dmask is zero; test proves nothing"
    np.testing.assert_allclose(np.asarray(dmask), np.asarray(want), rtol=2e-4, atol=2e-4)


def test_broadcast_mask_cotangent_is_summed():
    """A mask broadcast over the batch gets the cotangent summed over that axis.

    This is the shape triangle attention actually uses: one pair bias shared across the folded
    third index, so the gradient must accumulate over it rather than being returned per-slice.
    """
    head_dim, b, h, t = 32, 4, 2, 16
    q, k, v, _, cot = _inputs(head_dim, b=b, h=h, t=t, s=t, seed=3)
    mask = jax.random.normal(jax.random.PRNGKey(9), (1, h, t, t))
    scale = head_dim**-0.5

    def loss(fn):
        return lambda q, k, v, mask: jnp.sum(fn(q, k, v, mask) * jnp.asarray(cot))

    fused = loss(lambda q, k, v, m: sdpa(q, k, v, scale=scale, mask=m))
    ref = loss(lambda q, k, v, m: _reference(q, k, v, m, scale))
    args = tuple(jax.device_put(x, MPS_DEVICE) for x in (q, k, v, mask))
    dmask = jax.jit(jax.grad(fused, argnums=3))(*args)
    assert dmask.shape == mask.shape
    np.testing.assert_allclose(
        np.asarray(dmask),
        np.asarray(jax.grad(ref, argnums=3)(q, k, v, mask)),
        rtol=2e-4,
        atol=2e-4,
    )


def test_boolean_mask_still_gates_and_has_no_cotangent():
    """A boolean gating mask is not differentiable: three outputs, and q/k/v still correct."""
    head_dim = 32
    q, k, v, _, cot = _inputs(head_dim, seed=4)
    mask = jax.random.bernoulli(jax.random.PRNGKey(11), 0.7, (2, 2, 16, 16))
    scale = head_dim**-0.5
    additive = jnp.where(mask, 0.0, -1e9).astype(jnp.float32)

    def loss(fn, m):
        return lambda q, k, v: jnp.sum(fn(q, k, v, m) * jnp.asarray(cot))

    fused = loss(lambda q, k, v, m: sdpa(q, k, v, scale=scale, mask=m), mask)
    ref = loss(lambda q, k, v, m: _reference(q, k, v, m, scale), additive)
    args = tuple(jax.device_put(x, MPS_DEVICE) for x in (q, k, v))
    got = jax.jit(jax.grad(fused, argnums=(0, 1, 2)))(*args)
    want = jax.grad(ref, argnums=(0, 1, 2))(q, k, v)
    for name, a, bb in zip("qkv", got, want):
        np.testing.assert_allclose(
            np.asarray(a), np.asarray(bb), rtol=2e-4, atol=2e-4, err_msg=f"d{name}"
        )
