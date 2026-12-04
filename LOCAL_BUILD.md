# Local build record

What the locally installed `libpjrt_plugin_mps.dylib` was built from. Recorded 2026-12-04. This is a
snapshot: update it when the plugin is rebuilt.

## Pins

| | |
|:--|:--|
| Upstream base (`tillahoffmann/jax-mps`, `main`) | `afa63e046286773efc286938f8dc3cd20d92e6a4` (`v0.11.1-2-gafa63e0`, package version 0.11.2) |
| Upstream PR 257 head (open, not in upstream `main`) | `2b7380e0fbbd645703bb13feb99176f495c0bfa4` |
| Local branch | `feat/flash-attention-metal-kernel` |
| Local commit | `30d177feaf3c6db7aa2a1dc130e993f7195dd6de` |
| Plus | uncommitted changes in the working tree (below) |

The build is **not** the local commit alone. After committing the changes, check these Git object ids with
`git rev-parse HEAD:<path>`; all matching means the committed source is the source that was built.

| path | object id as built |
|:--|:--|
| `src` | `37f585ee56232c6974418fa7488b1a2a01ab63ad` |
| `tests` | `362f16b73e64e560e505e6aab1fa2e9387e21a1e` |
| `third_party` | `d6a5781984ea8e4a426cfb4c6ae754a250a5de04` |
| `scripts` | `3b4b1bef22ed6971a1839404686beda88d0e54ce` |
| `CMakeLists.txt` | `4227c88fecdf328913832497e85449d0be97816c` |
| `pyproject.toml` | `f39cb46d78fd34af557e1f951b9d24c1b35d64ea` |

| binary | SHA-256 |
|:--|:--|
| `libpjrt_plugin_mps.dylib` | `faedf798eb1df56ce41790724dbf2b15067b30d7d21739c7e4d958961f35ac62` |
| `mlx.metallib` | `f0c9a5ca57470c56195e3c8a9d3c61464970583cc5876a8349ac6bf424943d67` |

The dylib is installed in `.venv/lib/python3.13/site-packages/jax_plugins/mps/lib/`,
`build/py3-none-macosx_26_0_arm64/lib/` and one `uv` cache environment
(`~/.cache/uv/archive-v0/L52RfXLxw1UgxsvdetZ5d`). The dylib it replaced is in `build/backup-nokeycheck-20261204/`.

## Dependencies and toolchain

Installed under `~/.local/jax-mps-deps-0.11.1` (the version stamps there):

| | |
|:--|:--|
| MLX | `v0.32.0`, with the patches in `third_party/mlx/patches` (SHA-256 of their concatenation `c6206b95091052ac0511e07c15d1db685af238c52b8f634f4eebf8a563853d04`) |
| XLA | `dcf304bc5dca1932b99f740b911dbd73631a1a69` |
| StableHLO | `7b1b15781ccbd770f50c7eef4b0c3e03834649fd` |
| LLVM | `75a45c373407c13a44c7abb28a78d891a97fe665` |
| Abseil / Protobuf | 20250127.0 / 29.3 |

MLX patches: `02-metallib-colocated-only.patch`, `07-compiler-cache-detach-on-destroy.patch`, `09-disable-jaccl.patch`, `10-scheduler-catch-task-exceptions.patch`, `11-scatter-complex64-support.patch`, `13-compile-fuse-buffer-budget.patch`, `14-dynamic-offset-fence-tracking.patch`.

macOS 26.6.2, Xcode 26.6 (17F113), Apple clang 21.0.0, CMake 4.4.5, Ninja 1.13.2, `Release`,
deployment target 14.0. Python 3.13.12, jax and jaxlib 0.11.1.

Rebuild (incremental build verified; a build from an empty directory was not tried for this record):

```bash
./scripts/setup_deps.sh --prefix ~/.local/jax-mps-deps-0.11.1
cmake -S . -B build/zero-init -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$HOME/.local/jax-mps-deps-0.11.1
cmake --build build/zero-init
```

## What differs from upstream `main`

| change | source | files |
|:--|:--|:--|
| `mps.metal_kernel_jit` and `mps.metal_kernel_lib` | others: PR 212, rebased with review fixes as PR 257 | `metal_kernel_lib.cc/.h`, `control_flow.cc`, `ops.py`, `CMakeLists.txt`, tests |
| SDPA head-dim padding and additive-mask cotangent | us, committed | `control_flow.cc`, `ops.py`, `tests/test_sdpa_head_dims.py` |
| `broadcast_in_dim` with non-ascending `broadcast_dimensions` (returned transposed data) | us, committed | `shape.cc`, tests |
| `bytes_to_zero` on `metal_kernel_lib` outputs | us, **uncommitted** | `metal_kernel_lib.cc/.h`, `control_flow.cc`, `ops.py`, tests |
| Unknown buffer keys and non-integer `bytes_to_zero` are errors | us, **uncommitted** | `control_flow.cc`, `ops.py`, tests |
| Removal of a second, stale copy of both Metal kernel handlers | us, **uncommitted** | `control_flow.cc` |

**Interface note.** The earlier, never committed `"zero_init": true` key is gone and is now an error. Callers send
`"bytes_to_zero": <bytes>`.

## Commits on top of upstream `main`

### Others: Metal kernel hooks, PR 257

| commit | date | author | subject |
|:--|:--|:--|:--|
| `be1062d` | 2026-07-10 | Milot Mirdita | Add mps.metal_kernel_lib and mps.metal_kernel_jit: - metal_kernel_jit: JIT-compile from... |
| `2011a68` | 2026-07-11 | Milot Mirdita | Cleanup metal_kernel integration |
| `bac6673` | 2026-07-11 | Milot Mirdita | Format metal kernel |
| `4d2bacb` | 2026-07-11 | Milot Mirdita | Further improve validation |
| `d294aad` | 2026-07-12 | Milot Mirdita | Validate maximum number of metal buffers |
| `f43c404` | 2026-07-12 | Milot Mirdita | Workaround MLX issue 3832 |
| `f130fd5` | 2026-07-12 | Milot Mirdita | Validate index/slot not reused |
| `289ff48` | 2026-09-14 | Milot Mirdita | Use mps_device fixture in metal kernel tests |
| `052decb` | 2026-09-14 | Milot Mirdita | Test JIT metal kernels sharing a name do not alias |
| `1c9ca42` | 2026-09-14 | Milot Mirdita | Include function constants in metal_kernel_lib pipeline cache key |
| `a094e18` | 2026-09-14 | Milot Mirdita | Validate buffer slots and constant indices in metal_kernel_lib |
| `a66f7c4` | 2026-09-14 | Milot Mirdita | Length-prefix fields in metal_kernel_jit cache hash |
| `24ba3aa` | 2026-09-14 | Milot Mirdita | Include kernel name in metal_kernel_lib pipeline cache key |
| `082890a` | 2026-09-14 | Milot Mirdita | Apply slot limit to metal_kernel_lib with empty buffers list |
| `fcd31f6` | 2026-09-14 | Milot Mirdita | Validate positional slot count in metal_kernel_lib |
| `d3613bc` | 2026-09-14 | Milot Mirdita | Test metal_kernel_lib with non-contiguous inputs |
| `2b7380e` | 2026-11-22 | David Gray | Address remaining review findings on user Metal kernels |

### Others: the same work as first merged here, PR 212

Superseded by PR 257. Having both in the history is what produced the duplicate handlers: Git merged the two
copies without a conflict.

| commit | date | author | subject |
|:--|:--|:--|:--|
| `a245c97` | 2026-07-10 | Milot Mirdita | Add mps.metal_kernel_lib and mps.metal_kernel_jit: - metal_kernel_jit: JIT-compile from... |
| `7dbf920` | 2026-07-11 | Milot Mirdita | Cleanup metal_kernel integration |
| `5269330` | 2026-07-11 | Milot Mirdita | Format metal kernel |
| `3dcb648` | 2026-07-11 | Milot Mirdita | Further improve validation |
| `51cb3c2` | 2026-07-12 | Milot Mirdita | Validate maximum number of metal buffers |
| `64dc386` | 2026-07-12 | Milot Mirdita | Workaround MLX issue 3832 |
| `3543598` | 2026-07-12 | Milot Mirdita | Validate index/slot not reused |

### Us: SDPA

| commit | date | author | subject |
|:--|:--|:--|:--|
| `2af89ee` | 2026-08-13 | Janssena | Fix merge fallout: PR 212 used core.Primitive/core.ShapedArray |
| `8e8d8b8` | 2026-08-14 | Janssena | Pad SDPA head dims to a fused kernel, and return the additive-mask cotangent |

### Us: `broadcast_in_dim`

| commit | date | author | subject |
|:--|:--|:--|:--|
| `f1c3d1e` | 2026-08-06 | Janssena | draft fix |
| `94c9d1a` | 2026-08-06 | Janssena | Merge branch 'tillahoffmann:main' into bugfix/broadcast-in-dim |
| `a499f40` | 2026-08-08 | Janssena | small edits |
| `9558674` | 2026-08-10 | Janssena | clean up tests |
| `e5f3639` | 2026-08-10 | Janssena | run ruff format |
| `1f56109` | 2026-08-10 | Janssena | leaner comments in shape.cc |

### Us (with one upstream style commit): `PJRT_Executable_OptimizedProgram`

Already upstream as `04bbb39` (PR 226), so these add no difference in content.

| commit | date | author | subject |
|:--|:--|:--|:--|
| `5d4f7ca` | 2026-07-30 | Janssena | patch |
| `2801f72` | 2026-07-30 | Janssena | patch |
| `26b9d43` | 2026-08-04 | Till Hoffmann | style: clang-format OptimizedProgram implementation |
| `a7f7393` | 2026-08-07 | Janssena | load optimized module from MlxExecutable |
| `fe606d8` | 2026-08-07 | Janssena | add tests for optimized program |
| `7f1a592` | 2026-08-07 | Janssena | merge main and resolve conflicts |
| `d5a9e3f` | 2026-08-07 | Janssena | remove old code in PJRT_Executable |
| `4dba5a4` | 2026-08-07 | Janssena | merge feat/implement-optimised-program into bugfix/broadcast-in-dim |
| `d5b29d7` | 2026-08-09 | Janssena | use mps_device fixture to run test on gpu only |
| `51723c3` | 2026-08-09 | Janssena | Merge branch 'feat/implement-optimised-program' of https://github.com/Janssena/jax-mps ... |

### Merges

| commit | date | author | subject |
|:--|:--|:--|:--|
| `ddd73aa` | 2026-08-13 | Janssena | Merge branch 'pr-212' into feat/flash-attention-metal-kernel |
| `b6f7ecf` | 2026-11-27 | Janssena | Merge upstream/main into feat/flash-attention-metal-kernel (trial) |
| `30d177f` | 2026-11-27 | Janssena | Merge upstream PR 257 (metal_kernel_jit/lib with review fixes) into feat/flash-attentio... |

## Where the work lives

* The `broadcast_in_dim` commits are on `origin/bugfix/broadcast-in-dim`.
* The SDPA commits and the three Metal-branch merges are **only on this machine**: `origin` has no
  `feat/flash-attention-metal-kernel` branch.
* `stash@{0}` (on `bugfix/broadcast-in-dim`) is not part of this build.

## Updating from upstream

On 2026-12-04 upstream `main` and PR 257 were both fully contained in the local commit, so there was nothing to
merge. When PR 257 lands upstream it will likely arrive under different commit ids, as happened between PR 212
and 257: after merging, check that each `callTargetName == "..."` in `control_flow.cc` appears once.

```bash
grep -oE 'callTargetName == "[^"]+"' src/pjrt_plugin/ops/control_flow.cc | sort | uniq -d
```
