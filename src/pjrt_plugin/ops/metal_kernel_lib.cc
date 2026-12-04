#include "pjrt_plugin/ops/metal_kernel_lib.h"

#include <array>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

#include "mlx/allocator.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

namespace mlx::core {

namespace {

// Metal exposes buffer slots [[buffer(0)]]..[[buffer(30)]].
constexpr size_t kMaxMetalBuffers = 31;

// Pipeline cache key. MLX caches a library's pipelines by this key alone, before
// applying function constants, so the kernel name and constant values must be
// part of it or two kernels sharing a hash_name, or two specializations of one
// kernel, would share the first compiled pipeline.
//
// MLX also uses a key that differs from the kernel name as the Metal
// *specialized function name*, so it must stay a valid identifier. The plain
// kernel name is the key when there is nothing to specialize (MLX then loads
// the function directly); otherwise the name and hash_name are length-prefixed
// ("k<len>_<name>_h<len>_<hash>") so different splits of the same characters
// (e.g. "vadd" + "x_h" vs "vadd_x" + "h") cannot produce the same key, and each
// constant's hex value has a fixed width for its type.
std::string PipelineKey(const std::string& kname, const std::string& hash_name,
                        const std::vector<MklConstant>& constants) {
    if (hash_name.empty() && constants.empty())
        return kname;
    std::string key = "k" + std::to_string(kname.size()) + "_" + kname + "_h" +
                      std::to_string(hash_name.size()) + "_" + hash_name;
    for (const auto& c : constants) {
        key += "_fc" + std::to_string(c.index) + "t" + std::to_string(c.type) + "v";
        for (uint8_t byte : c.value) {
            char hex[3];
            std::snprintf(hex, sizeof(hex), "%02x", byte);
            key += hex;
        }
    }
    return key;
}

MTL::DataType to_mtl_type(MklConstant::Type t) {
    switch (t) {
        case MklConstant::kBool:
            return MTL::DataType::DataTypeBool;
        case MklConstant::kInt:
            return MTL::DataType::DataTypeInt;
        case MklConstant::kUint:
            return MTL::DataType::DataTypeUInt;
        case MklConstant::kFloat:
            return MTL::DataType::DataTypeFloat;
    }
    return MTL::DataType::DataTypeBool;
}

// Zero the first `nbytes` bytes of `out`'s (already allocated) buffer on stream
// `s`: a scalar fill of a flat view of it, in 4-byte words when `nbytes` allows,
// else in bytes. Pushes the view and the scalar onto `keep`, which must outlive
// the command buffer.
void ZeroLeadingBytes(const array& out, size_t nbytes, const Stream& s, std::vector<array>& keep) {
    Dtype t = nbytes % 4 == 0 ? uint32 : uint8;
    size_t n = nbytes / size_of(t);
    if (n > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error("metal_kernel_lib: bytes_to_zero too large");
    array view(Shape{static_cast<int32_t>(n)}, t, nullptr, {});
    array::Flags flags;
    flags.contiguous = flags.row_contiguous = flags.col_contiguous = true;
    view.copy_shared_buffer(out, Strides{1}, flags, n);
    keep.emplace_back(0, t);
    copy_gpu_inplace(keep.back(), view, CopyType::Scalar, s);
    keep.push_back(std::move(view));
}

// Multi-output primitive that dispatches one kernel from a precompiled metallib.
class MetalKernelLibKernel : public Primitive {
public:
    MetalKernelLibKernel(Stream s, std::string libpath, std::string kname, std::string hash_name,
                         std::array<int, 3> grid, std::array<int, 3> tg, bool by_threadgroups,
                         std::vector<MklBuffer> buffers, std::vector<MklConstant> constants)
        : Primitive(s),
          libpath_(std::move(libpath)),
          kname_(std::move(kname)),
          hash_name_(std::move(hash_name)),
          grid_(grid),
          tg_(tg),
          by_threadgroups_(by_threadgroups),
          buffers_(std::move(buffers)),
          constants_(std::move(constants)) {}

    void eval_cpu(const std::vector<array>& /*inputs*/, std::vector<array>& /*outputs*/) override {
        throw std::runtime_error("mps.metal_kernel_lib has no CPU implementation");
    }
    void eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) override;

    DEFINE_NAME(MetalKernelLib)
    bool is_equivalent(const Primitive& other) const override {
        const auto& o = static_cast<const MetalKernelLibKernel&>(other);
        return libpath_ == o.libpath_ && kname_ == o.kname_ && hash_name_ == o.hash_name_ &&
               grid_ == o.grid_ && tg_ == o.tg_ && by_threadgroups_ == o.by_threadgroups_ &&
               buffers_ == o.buffers_ && constants_ == o.constants_;
    }

private:
    std::string libpath_;
    std::string kname_;
    std::string hash_name_;
    std::array<int, 3> grid_;
    std::array<int, 3> tg_;
    bool by_threadgroups_;
    std::vector<MklBuffer> buffers_;
    std::vector<MklConstant> constants_;
};

void MetalKernelLibKernel::eval_gpu(const std::vector<array>& inputs, std::vector<array>& outputs) {
    const auto& s = stream();
    auto& d = metal::device(s.device);

    // Make every input fully contiguous so the kernel can index with plain
    // strides. Reserve so &copies.back() stays valid across push_backs.
    std::vector<array> copies;
    copies.reserve(inputs.size());
    std::vector<const array*> in_ptrs;
    in_ptrs.reserve(inputs.size());
    for (const auto& a : inputs) {
        if (a.flags().row_contiguous) {
            in_ptrs.push_back(&a);
        } else {
            copies.push_back(contiguous_copy_gpu(a, s));
            in_ptrs.push_back(&copies.back());
        }
    }
    // Outputs are constructed row-contiguous by make_arrays; back them
    // (uninitialized), then zero the leading bytes_to_zero bytes of each output
    // a buffer entry asks for, on this stream before the dispatch, as jaxlib's
    // triton_kernel_call memsets them before its launch.
    for (auto& out : outputs)
        out.set_data(allocator::malloc(out.nbytes()));
    std::vector<array> zeroing;
    for (const auto& b : buffers_) {
        if (b.kind != MklBuffer::kOutput || b.bytes_to_zero == 0)
            continue;
        if (b.arg < 0 || static_cast<size_t>(b.arg) >= outputs.size() ||
            b.bytes_to_zero > outputs[b.arg].nbytes())
            throw std::runtime_error("metal_kernel_lib: bytes_to_zero out of range");
        ZeroLeadingBytes(outputs[b.arg], b.bytes_to_zero, s, zeroing);
    }

    // Specialize the pipeline on the requested function constants. The value
    // storage lives in constants_ (owned by this primitive), so the pointers we
    // hand to get_kernel stay valid through the call.
    metal::MTLFCList fclist;
    fclist.reserve(constants_.size());
    for (const auto& c : constants_) {
        fclist.emplace_back(c.value.data(), to_mtl_type(c.type),
                            static_cast<NS::UInteger>(c.index));
    }

    // Cache the library under its path so distinct metallibs never clash and the
    // same file is only mapped once.
    auto* lib = d.get_library(libpath_, libpath_);
    auto* kernel = d.get_kernel(kname_, lib, PipelineKey(kname_, hash_name_, constants_), fclist);
    auto& enc = metal::get_command_encoder(s);
    // The kernel must observe the zeroing. MLX would barrier on the output
    // rebind anyway (set_output_array checks prior outputs); be explicit.
    if (!zeroing.empty())
        enc.barrier();
    enc.set_compute_pipeline_state(kernel);

    if (buffers_.empty()) {
        // Default positional layout: inputs 0..N-1, outputs N..N+M-1.
        int idx = 0;
        for (const auto* a : in_ptrs) {
            enc.set_input_array(*a, idx++);
        }
        for (auto& out : outputs) {
            enc.set_output_array(out, idx++);
        }
    } else {
        for (const auto& b : buffers_) {
            switch (b.kind) {
                case MklBuffer::kInput:
                    if (b.arg < 0 || static_cast<size_t>(b.arg) >= in_ptrs.size())
                        throw std::runtime_error("metal_kernel_lib: input buffer arg out of range");
                    enc.set_input_array(*in_ptrs[b.arg], b.slot);
                    break;
                case MklBuffer::kOutput:
                    if (b.arg < 0 || static_cast<size_t>(b.arg) >= outputs.size())
                        throw std::runtime_error(
                            "metal_kernel_lib: output buffer arg out of range");
                    enc.set_output_array(outputs[b.arg], b.slot);
                    break;
                case MklBuffer::kBytes:
                    enc.set_bytes(b.bytes.data(), static_cast<int>(b.bytes.size()), b.slot);
                    break;
            }
        }
    }

    MTL::Size grid(grid_[0], grid_[1], grid_[2]);
    MTL::Size tg(tg_[0], tg_[1], tg_[2]);
    if (by_threadgroups_) {
        enc.dispatch_threadgroups(grid, tg);
    } else {
        enc.dispatch_threads(grid, tg);
    }
    enc.add_temporaries(std::move(copies));
    enc.add_temporaries(std::move(zeroing));
}

}  // namespace

std::vector<array> metal_kernel_lib(const std::vector<array>& inputs,
                                    const std::vector<Shape>& out_shapes,
                                    const std::vector<Dtype>& out_dtypes,
                                    const std::string& libpath, const std::string& kname,
                                    const std::string& hash_name, std::array<int, 3> grid,
                                    std::array<int, 3> threadgroup, bool by_threadgroups,
                                    std::vector<MklBuffer> buffers,
                                    std::vector<MklConstant> constants, StreamOrDevice s_) {
    // Validate before building the graph: a slot bound twice would let the later
    // set_* call silently replace the earlier binding.
    if (buffers.empty() && inputs.size() + out_shapes.size() > kMaxMetalBuffers)
        throw std::invalid_argument(
            "metal_kernel_lib: positional binding needs more than 31 buffer slots");
    std::array<bool, kMaxMetalBuffers> bound_slots{};
    std::vector<bool> bound_outputs(out_shapes.size(), false);
    for (const auto& b : buffers) {
        if (b.slot < 0 || static_cast<size_t>(b.slot) >= kMaxMetalBuffers || bound_slots[b.slot])
            throw std::invalid_argument(
                "metal_kernel_lib: buffer slot out of range or bound more than once");
        bound_slots[b.slot] = true;
        if (b.kind == MklBuffer::kOutput && b.arg >= 0 &&
            static_cast<size_t>(b.arg) < bound_outputs.size())
            bound_outputs[b.arg] = true;
        if (b.bytes_to_zero > 0) {
            if (b.kind != MklBuffer::kOutput || b.arg < 0 ||
                static_cast<size_t>(b.arg) >= out_shapes.size())
                throw std::invalid_argument(
                    "metal_kernel_lib: bytes_to_zero set on a buffer that is not an output");
            size_t nbytes = size_of(out_dtypes[b.arg]);
            for (auto dim : out_shapes[b.arg])
                nbytes *= static_cast<size_t>(dim);
            if (b.bytes_to_zero > nbytes)
                throw std::invalid_argument("metal_kernel_lib: bytes_to_zero of output " +
                                            std::to_string(b.arg) + " exceeds its " +
                                            std::to_string(nbytes) + " bytes");
        }
    }
    // Outputs are allocated uninitialized, so an explicit layout that never
    // binds one would hand back garbage.
    if (!buffers.empty()) {
        for (size_t i = 0; i < bound_outputs.size(); ++i) {
            if (!bound_outputs[i])
                throw std::invalid_argument("metal_kernel_lib: output " + std::to_string(i) +
                                            " is not bound to a buffer slot");
        }
    }
    std::unordered_set<int> constant_indices;
    for (const auto& c : constants) {
        if (c.index < 0 || !constant_indices.insert(c.index).second)
            throw std::invalid_argument(
                "metal_kernel_lib: function constant index negative or set more than once");
    }

    auto s = to_stream(s_);
    return array::make_arrays(out_shapes, out_dtypes,
                              std::make_shared<MetalKernelLibKernel>(
                                  s, libpath, kname, hash_name, grid, threadgroup, by_threadgroups,
                                  std::move(buffers), std::move(constants)),
                              inputs);
}

}  // namespace mlx::core
