import os

import jax
import numpy
import pytest
from jax import dtypes, random
from jax import numpy as jnp

from .configs import (
    OperationTestConfig,
    make_binary_op_configs,
    make_collectives_op_configs,
    make_control_flow_op_configs,
    make_conv_op_configs,
    make_conversion_op_configs,
    make_donation_op_configs,
    make_flax_op_configs,
    make_fused_op_configs,
    make_linalg_op_configs,
    make_matmul_op_configs,
    make_metal_kernel_op_configs,
    make_misc_op_configs,
    make_numpyro_op_configs,
    make_quantized_op_configs,
    make_random_op_configs,
    make_reduction_op_configs,
    make_shape_op_configs,
    make_slice_op_configs,
    make_sort_op_configs,
    make_unary_op_configs,
)

# Test mode configuration via environment variable:
# - "compare" (default): Run on both CPU and MPS, compare results
# - "mps": Run only on MPS
# - "cpu": Run only on CPU
TEST_MODE = os.environ.get("JAX_TEST_MODE", "compare").lower()
if TEST_MODE not in ("compare", "mps", "cpu"):
    raise ValueError(
        f"Invalid JAX_TEST_MODE: {TEST_MODE}. Must be 'compare', 'mps', or 'cpu'."
    )


def get_test_platforms() -> list[str]:
    """Return the platforms to test based on JAX_TEST_MODE environment variable."""
    if TEST_MODE == "compare":
        return ["cpu", "mps"]
    else:
        return [TEST_MODE]


OPERATION_TEST_CONFIGS = [
    *make_binary_op_configs(),
    *make_collectives_op_configs(),
    *make_control_flow_op_configs(),
    *make_conv_op_configs(),
    *make_conversion_op_configs(),
    *make_donation_op_configs(),
    *make_flax_op_configs(),
    *make_linalg_op_configs(),
    *make_matmul_op_configs(),
    *make_metal_kernel_op_configs(),
    *make_misc_op_configs(),
    *make_numpyro_op_configs(),
    *make_quantized_op_configs(),
    # Run every random config under both jax_threefry_partitionable settings —
    # they select different count-packing lowerings around the same threefry2x32
    # primitive, so both must stay MPS-vs-CPU equivalent (issue #196).
    *make_random_op_configs(partitionable=False),
    *make_random_op_configs(partitionable=True),
    *make_reduction_op_configs(),
    *make_shape_op_configs(),
    *make_slice_op_configs(),
    *make_sort_op_configs(),
    *make_unary_op_configs(),
    *make_fused_op_configs(),
]


@pytest.fixture(params=OPERATION_TEST_CONFIGS, ids=lambda op_config: op_config.name)
def op_config(request: pytest.FixtureRequest):
    return request.param


@pytest.fixture(params=[True, False], ids=["jit", "eager"])
def jit(request: pytest.FixtureRequest):
    return request.param


def fassert(cond: bool, message: str) -> None:
    """Functional assertion."""
    assert cond, message


def assert_allclose_with_path(path, actual, desired):
    # Extract key data if these are random keys rather than regular data.
    is_prng_key = dtypes.issubdtype(actual.dtype, dtypes.prng_key)  # pyright: ignore[reportPrivateImportUsage]
    if is_prng_key:
        actual = random.key_data(actual)
        desired = random.key_data(desired)

    try:
        # Use exact comparison for exact dtypes, tolerance-based for inexact.
        if jnp.issubdtype(actual.dtype, jnp.inexact):
            numpy.testing.assert_allclose(actual, desired, atol=1e-5, rtol=1e-5)
        else:
            numpy.testing.assert_array_equal(actual, desired)
    except AssertionError as ex:
        raise AssertionError(f"Values are not close at path '{path}'.") from ex


def test_op_value(op_config: OperationTestConfig, jit: bool) -> None:
    platforms = get_test_platforms()
    results = []
    for platform in platforms:
        device = jax.devices(platform)[0]
        with jax.default_device(device):
            result = op_config.evaluate_value(jit)
            jax.tree.map_with_path(
                lambda path, value: fassert(
                    value.device == device,
                    f"Value at '{path}' is on device {value.device}; expected {device}.",
                ),
                result,
            )
            results.append(result)

    if len(results) == 2:
        jax.tree.map_with_path(assert_allclose_with_path, *results)


def test_op_grad(
    op_config: OperationTestConfig, jit: bool, request: pytest.FixtureRequest
) -> None:
    argnums = op_config.get_differentiable_argnums()
    if not argnums:
        pytest.skip(f"No differentiable arguments for operation '{op_config.func}'.")

    if op_config.grad_xfail:
        request.applymarker(
            pytest.mark.xfail(  # type: ignore[call-overload]
                reason=op_config.grad_xfail,
                match=op_config.grad_xfail,
                strict=op_config.grad_xfail_strict,
            )
        )

    platforms = get_test_platforms()
    for argnum in argnums:
        results = []
        for platform in platforms:
            device = jax.devices(platform)[0]
            with jax.default_device(device):
                result = op_config.evaluate_grad(argnum, jit)
                jax.tree.map_with_path(
                    lambda path, value: fassert(
                        value.device == device,
                        f"Value at '{path}' is on device {value.device}; expected {device}.",
                    ),
                    result,
                )
                results.append(result)

        if len(results) == 2:
            jax.tree.map_with_path(assert_allclose_with_path, *results)


def test_func_call_no_spurious_errors() -> None:
    """Test that func.call with while loops doesn't produce spurious MPS ERROR messages.

    Regression test for https://github.com/tillahoffmann/jax-mps/issues/91.
    Nested jax.jit calls generate func.call ops in StableHLO. When the callee
    contains stablehlo.while (from lax.scan), the mlx::core::compile() attempt
    fails and falls back to direct execution. This should NOT produce [MPS ERROR]
    messages on stderr.
    """
    if TEST_MODE == "cpu":
        pytest.skip("MPS-specific test skipped in CPU-only mode")

    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import jax
import jax.numpy as jnp
from jax import lax

def inner_fn(x):
    def scan_body(carry, elem):
        return carry + elem, carry + elem
    _, ys = lax.scan(scan_body, jnp.float32(0.0), x)
    return ys

fn = jax.jit(lambda x: jax.jit(inner_fn)(x).sum())
result = fn(jnp.ones((8,)))
result.block_until_ready()
""",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "JAX_PLATFORMS": "mps"},
    )
    assert result.returncode == 0, (
        f"Subprocess failed with return code {result.returncode}:\n{result.stderr}"
    )
    assert "[MPS ERROR]" not in result.stderr, (
        f"Spurious MPS ERROR messages in stderr:\n{result.stderr}"
    )


@pytest.mark.parametrize(
    "composite_name,decomposition_body,expected_fn",
    [
        pytest.param(
            "chlo.asin",
            # arcsin(x) = atan2(x, sqrt(1 - x*x))
            """
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<4xf32>
    %0 = stablehlo.multiply %arg0, %arg0 : tensor<4xf32>
    %1 = stablehlo.subtract %cst, %0 : tensor<4xf32>
    %2 = stablehlo.sqrt %1 : tensor<4xf32>
    %3 = stablehlo.atan2 %arg0, %2 : tensor<4xf32>
    return %3 : tensor<4xf32>
""",
            numpy.arcsin,
            id="arcsin",
        ),
        pytest.param(
            "chlo.sinh",
            # sinh(x) = (exp(x) - exp(-x)) / 2
            """
    %0 = stablehlo.exponential %arg0 : tensor<4xf32>
    %1 = stablehlo.negate %arg0 : tensor<4xf32>
    %2 = stablehlo.exponential %1 : tensor<4xf32>
    %3 = stablehlo.subtract %0, %2 : tensor<4xf32>
    %cst = stablehlo.constant dense<2.000000e+00> : tensor<4xf32>
    %4 = stablehlo.divide %3, %cst : tensor<4xf32>
    return %4 : tensor<4xf32>
""",
            numpy.sinh,
            id="sinh",
        ),
    ],
)
def test_composite_op(composite_name, decomposition_body, expected_fn) -> None:
    """Test that stablehlo.composite ops execute correctly.

    Regression test for https://github.com/tillahoffmann/jax-mps/issues/95.
    JAX 0.9.1+ wraps CHLO ops (arcsin, sinh, erf, etc.) as stablehlo.composite
    ops instead of dispatching them as custom_call or chlo.* ops directly.
    """
    OperationTestConfig.EXERCISED_STABLEHLO_OPS.add("stablehlo.composite")
    if TEST_MODE == "cpu":
        pytest.skip("MPS-specific test skipped in CPU-only mode")

    from jax._src import xla_bridge
    from jaxlib import xla_client

    impl_name = f"{composite_name}.impl"
    stablehlo_text = f"""
module @test {{
  func.func private @{impl_name}(%arg0: tensor<4xf32>) -> tensor<4xf32> {{
{decomposition_body}
  }}
  func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {{
    %0 = stablehlo.composite "{composite_name}" %arg0 {{decomposition = @{impl_name}}} : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }}
}}
"""

    client = xla_bridge.get_backend("mps")
    devices = client.local_devices()
    device_list = xla_client.DeviceList(tuple(devices[:1]))
    exe = client.compile_and_load(stablehlo_text.encode(), device_list)

    x = numpy.array([0.0, 0.5, -0.5, 0.9], dtype=numpy.float32)
    buf = jax.device_put(x, devices[0])
    result = numpy.asarray(exe.execute([buf])[0])
    expected = expected_fn(x)
    numpy.testing.assert_allclose(result, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "in_shape,out_shape,broadcast_dims",
    [
        # Ascending dims: the common, unaffected path (broadcastDims already
        # sorted, so the handler's isAscending fast path skips the transpose).
        pytest.param((4, 5), (4, 5, 3), [0, 1], id="ascending"),
        # Minimal non-ascending case: a pairwise swap. A trailing size-1 axis
        # is appended so this stays a rank-increasing broadcast_in_dim -- a
        # pure rank-preserving permutation gets canonicalized to
        # stablehlo.transpose by the plugin's own simplification pass before
        # HandleBroadcastInDim ever sees it (verified via
        # JAX_MPS_DUMP_OPTIMIZED_IR), so it wouldn't touch this handler at all.
        pytest.param((2, 3), (3, 2, 1), [1, 0], id="swap"),
        # A reordering touching every axis, not just two -- checks that the
        # sort-based axis reordering generalizes beyond a single transposition
        # (e.g. a cyclic or fully-reversed permutation), not just adjacent
        # swaps. Trailing size-1 axis for the same reason as `swap` above.
        pytest.param((2, 3, 4), (4, 3, 2, 1), [2, 1, 0], id="full_reverse"),
        # Size-1 axis STRETCHED under a permutation: spec C5 lets an operand dim
        # of 1 broadcast to a larger result dim, and here that coincides with a
        # non-ascending mapping. Input axis 0 (size 1) -> output axis 2 (size 6,
        # stretched); axis 1 (size 4) -> output axis 1; axis 2 (size 5) -> output
        # axis 0. The transpose and the stretch have to compose in the right
        # order, which neither a pure-permutation nor a pure-stretch case checks.
        pytest.param((1, 4, 5), (5, 4, 6), [2, 1, 0], id="permuted_stretch"),
        # A synthetic, non-adjacent permutation at rank 4 (arbitrary shapes, no
        # particular model's IR), confirms the sort-based reordering scales
        # past the small ranks exercised above rather than being coincidentally
        # correct only for rank <= 3. Trailing size-1 axis, same reason as `swap`.
        pytest.param(
            (2, 3, 4, 5), (3, 4, 5, 2, 1), [3, 0, 1, 2], id="higher_rank_permutation"
        ),
    ],
)
def test_broadcast_in_dim_permuted(in_shape, out_shape, broadcast_dims) -> None:
    """stablehlo.broadcast_in_dim with non-ascending broadcast_dimensions.

    StableHLO allows broadcast_dimensions to be unsorted, which encodes an axis
    permutation (a transpose), not just size-1-dim insertion. Reshaping alone
    (the old handler) preserves row-major order and silently returns transposed
    data.

    Raw StableHLO is used here to pin exact broadcast_dimensions lists
    independently of JAX tracing. jax.lax.broadcast_in_dim accepts unsorted
    broadcast_dimensions and lowers them verbatim (jax.jit of
    broadcast_dimensions=(1, 0) emits `dims = [1,0]`); the
    broadcast_in_dim-nonascending-dims config in tests/configs/shape.py covers
    that path. It went untested simply because no existing test happened to use
    an unsorted list.
    """
    OperationTestConfig.EXERCISED_STABLEHLO_OPS.add("stablehlo.broadcast_in_dim")
    if TEST_MODE == "cpu":
        pytest.skip("MPS-specific test skipped in CPU-only mode")

    from jax._src import xla_bridge
    from jaxlib import xla_client

    in_ty = "x".join(str(d) for d in in_shape)
    out_ty = "x".join(str(d) for d in out_shape)
    dims_txt = ", ".join(str(d) for d in broadcast_dims)
    stablehlo_text = f"""
module @test {{
  func.func @main(%arg0: tensor<{in_ty}xf32>) -> tensor<{out_ty}xf32> {{
    %0 = stablehlo.broadcast_in_dim %arg0, dims = [{dims_txt}] : (tensor<{in_ty}xf32>) -> tensor<{out_ty}xf32>
    return %0 : tensor<{out_ty}xf32>
  }}
}}
"""

    client = xla_bridge.get_backend("mps")
    devices = client.local_devices()
    device_list = xla_client.DeviceList(tuple(devices[:1]))
    exe = client.compile_and_load(stablehlo_text.encode(), device_list)

    x = numpy.arange(numpy.prod(in_shape), dtype=numpy.float32).reshape(in_shape)
    buf = jax.device_put(x, devices[0])
    result = numpy.asarray(exe.execute([buf])[0])

    # Reference: place each input axis at its target output dim, size-1 elsewhere,
    # then broadcast -- using numpy.transpose (a trusted primitive) for the
    # permutation the old handler omitted.
    order = sorted(range(x.ndim), key=lambda i: broadcast_dims[i])
    inter = [1] * len(out_shape)
    for i in order:
        inter[broadcast_dims[i]] = x.shape[i]
    expected = numpy.broadcast_to(numpy.transpose(x, order).reshape(inter), out_shape)
    numpy.testing.assert_allclose(result, expected, atol=1e-5, rtol=1e-5)


def test_unsupported_op_error_message(jit: bool) -> None:
    """Check that unsupported-op errors link to the issue template and CONTRIBUTING.md."""
    if TEST_MODE == "cpu":
        pytest.skip("MPS-specific test skipped in CPU-only mode")
    device = jax.devices("mps")[0]
    with jax.default_device(device):
        try:
            # This is an obscure op. It's unlikely to be implemented, but this test may
            # break if `clz` gets implemented.
            func = jax.lax.clz
            if jit:
                func = jax.jit(func)
            func(numpy.int32(7))
        except Exception as exc:
            message = str(exc)
            assert "issues/new?template=missing-op.yml" in message
            assert "CONTRIBUTING.md" in message
        else:
            pytest.skip("clz is now supported; test needs a new unregistered op")


@pytest.mark.parametrize(
    "jax_fn,target",
    [
        (jnp.sinh, "mhlo.sinh"),
        (jnp.cosh, "mhlo.cosh"),
        (jnp.arcsin, "mhlo.asin"),
        (jnp.arccos, "mhlo.acos"),
        (jnp.arctan, "mhlo.atan"),
        (jnp.arcsinh, "mhlo.asinh"),
        (jnp.arccosh, "mhlo.acosh"),
        (jnp.arctanh, "mhlo.atanh"),
        (jax.lax.erf, "mhlo.erf"),
        (jax.scipy.special.erfinv, "mhlo.erf_inv"),
    ],
)
def test_unary_ops_lower_to_mhlo_custom_call(jax_fn, target) -> None:
    """Regression: ensure our MPS-platform lowerings in jax_plugins.mps.ops
    keep these ops as stablehlo.custom_call @mhlo.<name> instead of letting
    JAX decompose them through CHLO. A future JAX pipeline change that
    silently reintroduces the decomposition would make this fail."""
    if TEST_MODE == "cpu":
        pytest.skip("MPS-specific test skipped in CPU-only mode")

    device = jax.devices("mps")[0]
    with jax.default_device(device):
        x = jnp.ones((3,), dtype=jnp.float32)
        ir_text = str(jax.jit(jax_fn).lower(x).compiler_ir(dialect="stablehlo"))
    assert f"@{target}" in ir_text, (
        f"Expected `@{target}` in lowered IR; got:\n{ir_text}"
    )


def test_rng_bit_generator() -> None:
    """Test that stablehlo.rng_bit_generator produces valid output and correct state."""
    OperationTestConfig.EXERCISED_STABLEHLO_OPS.add("stablehlo.rng_bit_generator")
    if TEST_MODE == "cpu":
        pytest.skip("MPS-specific test skipped in CPU-only mode")

    import jax.numpy as jnp
    from jax import lax

    device = jax.devices("mps")[0]
    with jax.default_device(device):
        state = jnp.array([0, 0, 0, 42], dtype=jnp.uint32)
        new_state, output = lax.rng_bit_generator(state, (8,))

        # Output should have the correct shape and dtype
        assert output.shape == (8,)
        assert output.dtype == jnp.uint32

        # State should be updated (counter incremented)
        assert new_state.shape == state.shape
        assert not jnp.array_equal(new_state, state)

        # Determinism: same input state and shape => same output and next-state.
        new_state2, output2 = lax.rng_bit_generator(state, (8,))
        assert jnp.array_equal(output2, output)
        assert jnp.array_equal(new_state2, new_state)


def test_threefry2x32_lowers_to_custom_call() -> None:
    """Regression: jax.random must lower to our fused @mps.threefry2x32 custom
    call (issue #196) rather than JAX's ~140-op inline PRNG expansion. A future
    JAX change that drops the mps-platform lowering would make this fail."""
    if TEST_MODE == "cpu":
        pytest.skip("MPS-specific test skipped in CPU-only mode")

    device = jax.devices("mps")[0]
    with jax.default_device(device):
        key = random.key(0)
        ir_text = str(
            jax.jit(lambda k: random.bits(k, shape=(16,)))
            .lower(key)
            .compiler_ir(dialect="stablehlo")
        )
    assert "@mps.threefry2x32" in ir_text, (
        f"Expected `@mps.threefry2x32` in lowered IR; got:\n{ir_text}"
    )
