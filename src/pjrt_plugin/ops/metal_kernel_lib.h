// Dispatch a named kernel from a precompiled Metal library (.metallib).
//
// Two levels of use:
//   * Simple: leave `buffers` empty and inputs bind positionally to slots
//     0..N-1, outputs to N..N+M-1 (all row-contiguous).
//   * Advanced: pass an explicit `buffers` layout (input / output / raw-bytes at
//     arbitrary slots) plus `function_constants`, so a caller can drive a kernel
//     with a fixed compiled signature. All array buffers are made row-contiguous.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "mlx/array.h"
#include "mlx/utils.h"

namespace mlx::core {

// One buffer binding for the kernel's argument table.
struct MklBuffer {
    enum Kind { kInput, kOutput, kBytes };
    int slot = 0;  // Metal [[buffer(slot)]] index
    Kind kind = kInput;
    int arg = 0;                 // operand index (kInput) / result index (kOutput)
    std::vector<uint8_t> bytes;  // payload for kBytes (e.g. a packed params struct)
    // kOutput only: zero the result's first `bytes_to_zero` bytes before the
    // dispatch (0: leave it uninitialized), for kernels that accumulate into
    // their output, e.g. with atomics. As jaxlib's triton_kernel_call
    // (TritonKernelCall.Parameter.Array.bytes_to_zero).
    uint64_t bytes_to_zero = 0;

    bool operator==(const MklBuffer& o) const {
        return slot == o.slot && kind == o.kind && arg == o.arg && bytes == o.bytes &&
               bytes_to_zero == o.bytes_to_zero;
    }
};

// One Metal function constant used to specialize the pipeline.
struct MklConstant {
    enum Type { kBool, kInt, kUint, kFloat };
    int index = 0;
    Type type = kBool;
    std::vector<uint8_t> value;  // little-endian packed scalar

    bool operator==(const MklConstant& o) const {
        return index == o.index && type == o.type && value == o.value;
    }
};

// Run kernel `kname` from the metallib at `libpath`, producing outputs of the
// given shapes/dtypes. `hash_name` is appended to the pipeline cache key, which
// always includes `kname` and the function-constant values.
// `threadgroup` is threads per group. When
// `by_threadgroups` is false, `grid` is the total thread count per dim (MLX
// dispatch_threads); when true, `grid` is the number of threadgroups per dim
// (dispatch_threadgroups, for kernels that index by threadgroup_position_in_grid).
// `buffers` empty => positional binding. Throws std::invalid_argument if the
// positional layout needs more than 31 slots, a buffer slot is outside 0..30 or
// bound twice, a bytes_to_zero is set on a non-output buffer or exceeds its
// output's size, or a function-constant index is negative or set twice.
std::vector<array> metal_kernel_lib(const std::vector<array>& inputs,
                                    const std::vector<Shape>& out_shapes,
                                    const std::vector<Dtype>& out_dtypes,
                                    const std::string& libpath, const std::string& kname,
                                    const std::string& hash_name, std::array<int, 3> grid,
                                    std::array<int, 3> threadgroup, bool by_threadgroups,
                                    std::vector<MklBuffer> buffers,
                                    std::vector<MklConstant> constants, StreamOrDevice s = {});

}  // namespace mlx::core
