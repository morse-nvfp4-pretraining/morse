// Grouped Morse NVFP4 encoders. SPDX-License-Identifier: Apache-2.0
// Python API of grouped.cu: tensors in, tensors out, on the input's device and current stream. Validation, output
// allocation and the per-stream workspace live here, so a grouped encode is one call; storages builds TE's per-expert
// NVFP4 GEMM operands from grouped payloads in one call. The encoders take their dither units from host dithers, or
// from a device tensor the kernels read when they run (CUDA graph replays); prepare_workspace creates a stream's
// workspace ahead of stream capture.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

void morse_dense_pair(uint8_t*, uint8_t*, float*, uint8_t*, uint8_t*, float*, uint8_t*, const nv_bfloat16*,
                      const nv_bfloat16*, int, int, int, int, float, float, float, float, float, float, const float*,
                      int, cudaStream_t);
void morse_dense_single(uint8_t*, uint8_t*, float*, uint8_t*, const void*, const void*, const __nv_fp8_e4m3*,
                        const float*, int, int, int, int, float, float, float, const float*, int, int, bool,
                        cudaStream_t);
void morse_grouped_pair(uint8_t*, uint8_t*, float*, uint8_t*, uint8_t*, float*, uint8_t*, const nv_bfloat16*, int,
                        const std::vector<std::uintptr_t>&, bool, const std::vector<int>&, int, int,
                        const std::vector<float>&, const std::vector<float>&, const std::vector<float>&,
                        const std::vector<float>&, const std::vector<float>&, const std::vector<float>&, const float*,
                        int, cudaStream_t);
void morse_grouped_single(uint8_t*, uint8_t*, float*, uint8_t*, const void*, int, const std::vector<std::uintptr_t>&, bool,
                          const __nv_fp8_e4m3*, const float*, const std::vector<int>&, int, int, const std::vector<float>&,
                          const std::vector<float>&, const std::vector<float>&, const float*, int, int, bool,
                          cudaStream_t);

namespace {
constexpr int64_t MAX_SEGMENTS = 64, HEADER_BYTES = 2048;
constexpr int PAYLOAD = 0, BF16 = 1;
constexpr float AMAX_PER_TENSOR_SCALE = 6.f * 448.f;

int64_t padded(int64_t n) { return (n + 127) / 128 * 128; }

// Segments of a grouped encode: one contiguous BF16 matrix per segment, or one matrix cut into consecutive row
// ranges (splits). whole: the kernels read that matrix through one map (every split a multiple of 128 rows).
struct Input {
    std::vector<std::uintptr_t> pointers;
    std::vector<int> rows;
    int64_t padded_rows = 0, cols = 0;
    bool whole = false;
};

Input input(const std::vector<at::Tensor>& xs, const std::vector<int64_t>& splits) {
    TORCH_CHECK(!xs.empty(), "grouped Morse encoding takes 1 to 64 segments");
    const at::Tensor& first = xs[0];
    Input in;
    in.cols = first.dim() == 2 ? first.size(1) : 0;
    auto valid = [&](const at::Tensor& x) {
        return x.is_cuda() && x.device() == first.device() && x.scalar_type() == at::kBFloat16 && x.dim() == 2
               && x.size(1) == in.cols
               && (x.size(0) == 0 || (x.is_contiguous() && reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0));
    };
    TORCH_CHECK(in.cols > 0 && in.cols % 8 == 0, "grouped Morse encoding needs columns divisible by 8");
    if (!splits.empty()) {
        TORCH_CHECK(xs.size() == 1 && valid(first) && first.is_contiguous(),
                    "grouped Morse splits cut one contiguous 16-byte aligned BF16 matrix");
        auto pointer = reinterpret_cast<std::uintptr_t>(first.data_ptr());
        int64_t total = 0;
        in.whole = true;
        for (int64_t n : splits) {
            TORCH_CHECK(n >= 0, "segment rows must be non-negative");
            in.pointers.push_back(pointer + 2 * in.cols * total);
            in.rows.push_back(static_cast<int>(n));
            in.whole &= n % 128 == 0;
            total += n;
        }
        TORCH_CHECK(total == first.size(0), "splits must cover the matrix rows");
        if (in.whole) in.pointers.assign(1, pointer);
    } else {
        for (const at::Tensor& x : xs) {
            TORCH_CHECK(valid(x), "grouped Morse encoding needs contiguous 16-byte aligned BF16 matrices with equal columns");
            in.pointers.push_back(reinterpret_cast<std::uintptr_t>(x.data_ptr()));
            in.rows.push_back(static_cast<int>(x.size(0)));
        }
    }
    TORCH_CHECK(in.rows.size() <= MAX_SEGMENTS, "grouped Morse encoding takes 1 to 64 segments");
    for (int n : in.rows) in.padded_rows += padded(n);
    return in;
}

// Rotations: one 128x128 matrix shared by every segment, or one per segment ([segments, 128, 128]).
int rotations(const at::Tensor& kt, at::ScalarType dtype, const at::Device& device, size_t segments) {
    TORCH_CHECK(kt.scalar_type() == dtype && kt.device() == device && kt.is_contiguous()
                && (kt.dim() == 2 || (kt.dim() == 3 && kt.size(0) == static_cast<int64_t>(segments)))
                && kt.size(-1) == 128 && kt.size(-2) == 128,
                "the Morse kernels need contiguous 128x128 natural-order rotations on the input device, one or one per segment");
    return kt.dim() == 2 ? 1 : static_cast<int>(segments);
}

// 2**U, 2**-U and 2**U / c per segment, rounded from double as the dense wrapper rounds them.
struct Units {
    std::vector<float> base, inv_base, unit;
};

Units units(const std::vector<double>& dithers, size_t segments, double constant) {
    TORCH_CHECK(dithers.size() == segments, "one dither per segment");
    Units u;
    for (double d : dithers) {
        const double base = std::pow(2.0, d);
        u.base.push_back(static_cast<float>(base));
        u.inv_base.push_back(static_cast<float>(std::pow(2.0, -d)));
        u.unit.push_back(static_cast<float>(base / constant));
    }
    return u;
}

// Device units: a contiguous FP32 tensor on the input device, [orientations, segments, 3] of (2**U, 2**-U, 2**U / c)
// per orientation and segment (one orientation: [segments, 3] too), computed like units() (morse_grouped_cuda.units)
// and read by the kernels when they run. Its pointer, or nullptr without one (the host dithers give the units).
const float* units_table(const std::optional<at::Tensor>& device_units, const at::Device& device, int64_t orientations,
                         size_t segments) {
    if (!device_units.has_value()) return nullptr;
    const at::Tensor& t = *device_units;
    const int64_t count = static_cast<int64_t>(segments);
    TORCH_CHECK(t.is_cuda() && t.device() == device && t.scalar_type() == at::kFloat && t.is_contiguous()
                && (t.sizes() == at::IntArrayRef({orientations, count, 3})
                    || (orientations == 1 && t.sizes() == at::IntArrayRef({count, 3}))),
                "Morse device units: a contiguous FP32 [orientations, segments, 3] tensor on the input device");
    return t.data_ptr<float>();
}

// Whether work enqueued on stream would be recorded by a stream capture (or invalidate one: the legacy default stream
// while another stream of the device captures in global mode).
bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaError_t error = cudaStreamIsCapturing(stream, &status);
    if (error == cudaErrorStreamCaptureImplicit) {
        (void)cudaGetLastError();
        return true;
    }
    C10_CUDA_CHECK(error);
    return status != cudaStreamCaptureStatusNone;
}

// Zeroed per (device, stream) workspace reused in stream order: the kernels return the per-segment maxima and the
// completion counter to zero after every launch; shifts and exponent bytes are rewritten. Never destroyed, so no CUDA
// frees run at interpreter exit; an outgrown workspace is kept as well, since CUDA graphs captured on its stream hold
// its address. Created outside stream capture only (prepare_workspace): under capture its zeroing would be recorded
// into the graph instead of run.
at::Tensor& workspace_tensor(const at::Device& device, cudaStream_t stream, int64_t tiles) {
    static auto* cache = new std::map<std::pair<int, cudaStream_t>, at::Tensor>();
    static auto* outgrown = new std::vector<at::Tensor>();
    const int64_t bytes = HEADER_BYTES + 32 * tiles;
    at::Tensor& entry = (*cache)[{device.index(), stream}];
    if (!entry.defined() || entry.numel() < bytes) {
        TORCH_CHECK(!capturing(stream), "the Morse workspace of the capturing stream has ",
                    entry.defined() ? entry.numel() : int64_t{0}, " of ", bytes, " bytes; it cannot be zeroed under ",
                    "stream capture: call morse_grouped_cuda.prepare_workspace on the capture stream before capture");
        if (entry.defined()) outgrown->push_back(entry);
        entry = at::zeros({std::max<int64_t>(bytes, 1 << 20)}, at::TensorOptions().dtype(at::kByte).device(device));
    }
    return entry;
}

uint8_t* workspace(const at::Device& device, cudaStream_t stream, int64_t tiles) {
    return workspace_tensor(device, stream, tiles).data_ptr<uint8_t>();
}

// The current stream's workspace, allocated and zeroed now (outside stream capture) for encodes of up to tiles output
// tiles (padded rows / 128 x padded columns / 128 of the largest encode), then the stream synchronized so the zeros
// are in place for a graph replayed on any stream. Returns the workspace bytes.
int64_t prepare_workspace(int64_t tiles) {
    TORCH_CHECK(tiles >= 0 && tiles <= (int64_t{1} << 32), "Morse workspace tiles out of range");
    const at::Device device(at::kCUDA, c10::cuda::current_device());
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(!capturing(stream), "prepare the Morse workspace before stream capture begins");
    const int64_t bytes = workspace_tensor(device, stream, tiles).numel();
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    return bytes;
}

// Outputs of one orientation: rows (padded rows x cols/2 codes, x cols/16 scales) or transposed (the segments' payloads
// back to back, flat), and [2, segments] scalars: tensor scales, then amax.
struct Payload {
    at::Tensor codes, scales, scalars;
};

Payload allocate(const at::Device& device, int64_t rows, int64_t cols, size_t segments, bool transposed) {
    const auto options = at::TensorOptions().device(device);
    Payload out;
    if (transposed) {
        out.codes = at::empty({rows * cols / 2}, options.dtype(at::kByte));
        out.scales = at::empty({rows * cols / 16}, options.dtype(at::kFloat8_e4m3fn));
    } else {
        out.codes = at::empty({rows, cols / 2}, options.dtype(at::kByte));
        out.scales = at::empty({rows, cols / 16}, options.dtype(at::kFloat8_e4m3fn));
    }
    out.scalars = at::empty({2, static_cast<int64_t>(segments)}, options.dtype(at::kFloat));
    return out;
}

// Every segment empty: no tiles to launch; each tensor scale is its unit (shift 0). Host units arrive by a pageable
// copy, which stream capture cannot record.
void fill_empty(Payload& out, const Units& u) {
    TORCH_CHECK(!capturing(at::cuda::getCurrentCUDAStream()),
                "an empty grouped Morse encode copies host units from pageable memory: under stream capture pass device units");
    std::vector<float> scalars(u.unit);
    for (float t : u.unit) scalars.push_back(t * AMAX_PER_TENSOR_SCALE);
    out.scalars.copy_(at::tensor(scalars).view(out.scalars.sizes()));
}

// The same from device units (orientation o of the table): device copies, the amax by the same FP32 product.
void fill_empty(Payload& out, const at::Tensor& device_units, int64_t o) {
    const at::Tensor unit = device_units.view({-1, out.scalars.size(1), 3}).select(0, o).select(1, 2);
    out.scalars[0].copy_(unit);
    out.scalars[1].copy_(unit).mul_(AMAX_PER_TENSOR_SCALE);
}

// codes, scales, tensor scales [segments], amax [segments] (views of the one scalars allocation).
std::vector<at::Tensor> tensors(const Payload& p) { return {p.codes, p.scales, p.scalars[0], p.scalars[1]}; }

template<class T> T* ptr(const at::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }

// Raw dY of every segment in both backward orientations from one read: (rows payload, transposed payload).
// device_units ([2, segments, 3], rows first): the dither units in place of dithers0/1 and constant (then ignored).
std::vector<at::Tensor> encode_pair(const std::vector<at::Tensor>& xs, const std::vector<int64_t>& splits,
                                    const at::Tensor& kt, const std::vector<double>& dithers0,
                                    const std::vector<double>& dithers1, int64_t rule, double constant,
                                    const std::optional<at::Tensor>& device_units) {
    const Input in = input(xs, splits);
    const at::Device device = xs[0].device();
    const c10::cuda::CUDAGuard guard(device);
    const int count = rotations(kt, at::kBFloat16, device, in.rows.size());
    const float* table = units_table(device_units, device, 2, in.rows.size());
    const Units u0 = table != nullptr ? Units{} : units(dithers0, in.rows.size(), constant);
    const Units u1 = table != nullptr ? Units{} : units(dithers1, in.rows.size(), constant);
    const int64_t N = padded(in.cols);
    Payload out0 = allocate(device, in.padded_rows, N, in.rows.size(), false);
    Payload out1 = allocate(device, in.padded_rows, N, in.rows.size(), true);
    if (in.padded_rows == 0 && table != nullptr) {
        fill_empty(out0, *device_units, 0);
        fill_empty(out1, *device_units, 1);
    } else if (in.padded_rows == 0) {
        fill_empty(out0, u0);
        fill_empty(out1, u1);
    } else {
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        morse_grouped_pair(ptr<uint8_t>(out0.codes), ptr<uint8_t>(out0.scales), ptr<float>(out0.scalars),
                           ptr<uint8_t>(out1.codes), ptr<uint8_t>(out1.scales), ptr<float>(out1.scalars),
                           workspace(device, stream, in.padded_rows / 128 * (N / 128)), ptr<nv_bfloat16>(kt), count,
                           in.pointers, in.whole, in.rows, static_cast<int>(in.cols), static_cast<int>(N), u0.base,
                           u0.inv_base, u0.unit, u1.base, u1.inv_base, u1.unit, table, static_cast<int>(rule), stream);
    }
    std::vector<at::Tensor> result = tensors(out0);
    for (const at::Tensor& t : tensors(out1)) result.push_back(t);
    return result;
}

// One orientation of every BF16 segment: rows (groups along the columns) or transposed (groups along the rows).
// device_units ([segments, 3] or [1, segments, 3]) as for the pair.
std::vector<at::Tensor> encode_single(const std::vector<at::Tensor>& xs, const std::vector<int64_t>& splits,
                                      const at::Tensor& kt, const std::vector<double>& dithers, int64_t rule,
                                      double constant, bool transposed, const std::optional<at::Tensor>& device_units) {
    const Input in = input(xs, splits);
    const at::Device device = xs[0].device();
    const c10::cuda::CUDAGuard guard(device);
    const int count = rotations(kt, at::kBFloat16, device, in.rows.size());
    const float* table = units_table(device_units, device, 1, in.rows.size());
    const Units u = table != nullptr ? Units{} : units(dithers, in.rows.size(), constant);
    const int64_t cols = padded(in.cols);
    Payload out = allocate(device, in.padded_rows, cols, in.rows.size(), transposed);
    if (in.padded_rows == 0 && table != nullptr) {
        fill_empty(out, *device_units, 0);
    } else if (in.padded_rows == 0) {
        fill_empty(out, u);
    } else {
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        morse_grouped_single(ptr<uint8_t>(out.codes), ptr<uint8_t>(out.scales), ptr<float>(out.scalars),
                             workspace(device, stream, in.padded_rows / 128 * (cols / 128)), kt.data_ptr(), count,
                             in.pointers, in.whole, nullptr, nullptr, in.rows, static_cast<int>(in.cols),
                             static_cast<int>(cols), u.base, u.inv_base, u.unit, table, static_cast<int>(rule), BF16,
                             transposed, stream);
    }
    return tensors(out);
}

// Decode, transpose, rotate and encode every segment of a rows-orientation grouped payload (codes, scales, tensor
// scales; segment rows) into the transposed orientation. device_units as for single.
std::vector<at::Tensor> requantize_payload(const at::Tensor& codes, const at::Tensor& scales,
                                           const at::Tensor& tensor_scale, const std::vector<int64_t>& rows,
                                           const at::Tensor& kt16, const std::vector<double>& dithers, int64_t rule,
                                           double constant, const std::optional<at::Tensor>& device_units) {
    TORCH_CHECK(!rows.empty() && rows.size() <= MAX_SEGMENTS, "grouped Morse encoding takes 1 to 64 segments");
    int64_t total = 0;
    std::vector<int> segment_rows;
    for (int64_t n : rows) {
        TORCH_CHECK(n >= 0, "segment rows must be non-negative");
        segment_rows.push_back(static_cast<int>(n));
        total += padded(n);
    }
    const int64_t cols = codes.dim() == 2 ? 2 * codes.size(1) : 0;
    const at::Device device = codes.device();
    TORCH_CHECK(codes.is_cuda() && codes.scalar_type() == at::kByte && codes.dim() == 2 && codes.size(0) == total
                && cols > 0 && cols % 128 == 0 && codes.is_contiguous()
                && scales.scalar_type() == at::kFloat8_e4m3fn && scales.device() == device && scales.is_contiguous()
                && scales.sizes() == at::IntArrayRef({total, cols / 16})
                && tensor_scale.scalar_type() == at::kFloat && tensor_scale.device() == device
                && tensor_scale.is_contiguous() && tensor_scale.sizes() == at::IntArrayRef({static_cast<int64_t>(rows.size())}),
                "invalid grouped rows payload");
    const c10::cuda::CUDAGuard guard(device);
    const int count = rotations(kt16, at::kHalf, device, rows.size());
    const float* table = units_table(device_units, device, 1, rows.size());
    const Units u = table != nullptr ? Units{} : units(dithers, rows.size(), constant);
    Payload out = allocate(device, total, cols, rows.size(), true);
    if (total == 0 && table != nullptr) {
        fill_empty(out, *device_units, 0);
    } else if (total == 0) {
        fill_empty(out, u);
    } else {
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        morse_grouped_single(ptr<uint8_t>(out.codes), ptr<uint8_t>(out.scales), ptr<float>(out.scalars),
                             workspace(device, stream, total / 128 * (cols / 128)), kt16.data_ptr(), count,
                             {reinterpret_cast<std::uintptr_t>(codes.data_ptr())}, false, ptr<__nv_fp8_e4m3>(scales),
                             ptr<float>(tensor_scale), segment_rows, static_cast<int>(cols), static_cast<int>(cols),
                             u.base, u.inv_base, u.unit, table, static_cast<int>(rule), PAYLOAD, true, stream);
    }
    return tensors(out);
}

// A contiguous view of base's storage at an element offset, built without dispatch: TE takes one tensor per expert and
// operand, the hot path of every grouped GEMM.
at::Tensor view(const at::Tensor& base, int64_t offset, at::IntArrayRef sizes, caffe2::TypeMeta dtype) {
    at::Tensor result = at::detail::make_tensor<c10::TensorImpl>(c10::TensorImpl::VIEW, c10::Storage(base.storage()),
                                                                 base.key_set(), dtype);
    result.unsafeGetTensorImpl()->set_storage_offset(base.storage_offset() + offset);
    result.unsafeGetTensorImpl()->set_sizes_contiguous(sizes);
    return result;
}

// One orientation of a grouped payload for storages: (codes, scales, amax [segments], transposed).
struct Operand {
    at::Tensor codes, scales, amax;
    bool transposed;
    PyObject* keys[3];
};

PyObject* key(const char* name) { return PyUnicode_InternFromString(name); }

// One TE NVFP4TensorStorage per segment without TE's Python constructor: fields is the __dict__ that constructor leaves
// (the adapter checks it), and each segment's copy takes its views of the rowwise and/or columnwise payload. cols is
// the logical column count: codes keep only logical rows (rows_e, or cols when transposed), scales keep the padding.
py::list storages(py::handle cls, const py::dict& fields, const py::object& rowwise, const py::object& columnwise,
                  const std::vector<int64_t>& rows, int64_t valid_cols) {
    static PyObject* names[6] = {key("_rowwise_data"), key("_rowwise_scale_inv"), key("_amax_rowwise"),
                                 key("_columnwise_data"), key("_columnwise_scale_inv"), key("_amax_columnwise")};
    static PyObject* no_arguments = PyTuple_New(0);
    std::vector<Operand> operands;
    for (int o = 0; o < 2; ++o) {
        const py::object& payload = o == 0 ? rowwise : columnwise;
        if (payload.is_none()) continue;
        const auto parts = payload.cast<std::tuple<at::Tensor, at::Tensor, at::Tensor, bool>>();
        operands.push_back({std::get<0>(parts), std::get<1>(parts), std::get<2>(parts), std::get<3>(parts),
                            {names[3 * o], names[3 * o + 1], names[3 * o + 2]}});
    }
    TORCH_CHECK(valid_cols > 0 && !rows.empty(), "grouped NVFP4 storages need columns and segments");
    const int64_t cols = padded(valid_cols);
    int64_t total = 0;
    for (int64_t n : rows) {
        TORCH_CHECK(n >= 0, "segment rows must be non-negative");
        total += padded(n);
    }
    for (const Operand& op : operands)
        TORCH_CHECK(op.codes.is_contiguous() && op.codes.element_size() == 1 && op.codes.numel() == total * cols / 2
                    && op.scales.is_contiguous() && op.scales.element_size() == 1 && op.scales.numel() == total * cols / 16
                    && op.amax.is_contiguous() && op.amax.scalar_type() == at::kFloat
                    && op.amax.numel() == static_cast<int64_t>(rows.size()),
                    "grouped NVFP4 storages need the grouped payload of these segments");
    const auto bytes = caffe2::TypeMeta::Make<uint8_t>();
    py::list result(rows.size());
    int64_t start = 0;
    for (size_t e = 0; e < rows.size(); ++e) {
        const int64_t extent = padded(rows[e]);
        py::dict d = py::reinterpret_steal<py::dict>(PyDict_Copy(fields.ptr()));
        for (const Operand& op : operands) {
            at::Tensor codes, scales;
            if (op.transposed) {
                codes = view(op.codes, start * cols / 2, {valid_cols, extent / 2}, bytes);
                scales = view(op.scales, start * cols / 16, {cols, extent / 16}, bytes);
            } else {
                codes = view(op.codes, start * cols / 2, {rows[e], cols / 2}, bytes);
                scales = view(op.scales, start * cols / 16, {extent, cols / 16}, bytes);
            }
            const at::Tensor amax = view(op.amax, static_cast<int64_t>(e), {1}, op.amax.dtype());
            PyDict_SetItem(d.ptr(), op.keys[0], py::cast(codes).ptr());
            PyDict_SetItem(d.ptr(), op.keys[1], py::cast(scales).ptr());
            PyDict_SetItem(d.ptr(), op.keys[2], py::cast(amax).ptr());
        }
        PyObject* instance = PyBaseObject_Type.tp_new(reinterpret_cast<PyTypeObject*>(cls.ptr()), no_arguments, nullptr);
        if (instance == nullptr) throw py::error_already_set();
        py::object storage = py::reinterpret_steal<py::object>(instance);
        if (PyObject_SetAttrString(instance, "__dict__", d.ptr()) < 0) throw py::error_already_set();
        result[e] = storage;
        start += extent;
    }
    return result;
}

const float* dense_units_table(const std::optional<at::Tensor>& device_units, const at::Device& device,
                               int64_t orientations) {
    if (!device_units.has_value()) return nullptr;
    const at::Tensor& t = *device_units;
    const bool ok = orientations == 2
        ? (t.sizes() == at::IntArrayRef({2, 3}) || t.sizes() == at::IntArrayRef({2, 1, 3}))
        : (t.sizes() == at::IntArrayRef({3}) || t.sizes() == at::IntArrayRef({1, 3})
           || t.sizes() == at::IntArrayRef({1, 1, 3}));
    TORCH_CHECK(t.is_cuda() && t.device() == device && t.scalar_type() == at::kFloat && t.is_contiguous() && ok,
                "Morse device units: a contiguous FP32 [orientations, 3] tensor on the input device");
    return t.data_ptr<float>();
}

void check_dense_matrix(const at::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.dim() == 2
                && x.size(1) > 0 && x.size(1) % 8 == 0
                && (x.size(0) == 0 || (x.is_contiguous() && reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0)),
                "dense Morse encoding needs a contiguous 16-byte aligned BF16 matrix with columns divisible by 8");
}

void fill_dense_empty(at::Tensor& scalars, double dither, double constant,
                      const std::optional<at::Tensor>& device_units, int64_t o) {
    if (device_units.has_value()) {
        const at::Tensor unit = device_units->view({-1, 1, 3}).select(0, o).select(1, 2);
        scalars[0].copy_(unit);
        scalars[1].copy_(unit).mul_(AMAX_PER_TENSOR_SCALE);
    } else {
        TORCH_CHECK(!capturing(at::cuda::getCurrentCUDAStream()),
                    "an empty Morse encode copies host units from pageable memory: under stream capture pass device units");
        const float u = static_cast<float>(std::pow(2.0, dither) / constant);
        scalars.copy_(at::tensor(std::vector<float>{u, u * AMAX_PER_TENSOR_SCALE}).view({2, 1}));
    }
}

py::tuple dense_pair(const at::Tensor& x, const at::Tensor& kt, double d0, double d1, int64_t rule, double constant,
                     const std::optional<at::Tensor>& device_units) {
    check_dense_matrix(x);
    const at::Device device = x.device();
    const c10::cuda::CUDAGuard guard(device);
    (void)rotations(kt, at::kBFloat16, device, 1);
    const float* table = dense_units_table(device_units, device, 2);
    const int64_t rows = x.size(0), cols = x.size(1);
    const int64_t M = padded(rows), N = padded(cols);
    const auto opts = at::TensorOptions().device(device);
    at::Tensor c0 = at::empty({M, N / 2}, opts.dtype(at::kByte));
    at::Tensor s0 = at::empty({M, N / 16}, opts.dtype(at::kFloat8_e4m3fn));
    at::Tensor sc0 = at::empty({2, 1}, opts.dtype(at::kFloat));
    at::Tensor c1 = at::empty({N, M / 2}, opts.dtype(at::kByte));
    at::Tensor s1 = at::empty({N, M / 16}, opts.dtype(at::kFloat8_e4m3fn));
    at::Tensor sc1 = at::empty({2, 1}, opts.dtype(at::kFloat));
    if (M == 0) {
        fill_dense_empty(sc0, d0, constant, device_units, 0);
        fill_dense_empty(sc1, d1, constant, device_units, 1);
    } else {
        float b0 = 0.f, ib0 = 0.f, u0 = 0.f, b1 = 0.f, ib1 = 0.f, u1 = 0.f;
        if (table == nullptr) {
            const double base0 = std::pow(2.0, d0), base1 = std::pow(2.0, d1);
            b0 = static_cast<float>(base0); ib0 = static_cast<float>(std::pow(2.0, -d0)); u0 = static_cast<float>(base0 / constant);
            b1 = static_cast<float>(base1); ib1 = static_cast<float>(std::pow(2.0, -d1)); u1 = static_cast<float>(base1 / constant);
        }
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        morse_dense_pair(ptr<uint8_t>(c0), ptr<uint8_t>(s0), ptr<float>(sc0),
                         ptr<uint8_t>(c1), ptr<uint8_t>(s1), ptr<float>(sc1),
                         workspace(device, stream, (M / 128) * (N / 128)), ptr<nv_bfloat16>(kt), ptr<nv_bfloat16>(x),
                         static_cast<int>(rows), static_cast<int>(cols), static_cast<int>(M), static_cast<int>(N),
                         b0, ib0, u0, b1, ib1, u1, table, static_cast<int>(rule), stream);
    }
    return py::make_tuple(c0, s0, sc0[0], sc0[1], c1, s1, sc1[0], sc1[1]);
}

py::tuple dense_single(const at::Tensor& x, const at::Tensor& kt, double dither, int64_t rule, double constant,
                       bool transposed, const std::optional<at::Tensor>& device_units) {
    check_dense_matrix(x);
    const at::Device device = x.device();
    const c10::cuda::CUDAGuard guard(device);
    (void)rotations(kt, at::kBFloat16, device, 1);
    const float* table = dense_units_table(device_units, device, 1);
    const int64_t rows = x.size(0), cols = x.size(1);
    const int64_t M = padded(rows), N = padded(cols);
    const auto opts = at::TensorOptions().device(device);
    at::Tensor codes = transposed ? at::empty({N, M / 2}, opts.dtype(at::kByte)) : at::empty({M, N / 2}, opts.dtype(at::kByte));
    at::Tensor scales = transposed ? at::empty({N, M / 16}, opts.dtype(at::kFloat8_e4m3fn)) : at::empty({M, N / 16}, opts.dtype(at::kFloat8_e4m3fn));
    at::Tensor sc = at::empty({2, 1}, opts.dtype(at::kFloat));
    if (M == 0) {
        fill_dense_empty(sc, dither, constant, device_units, 0);
    } else {
        float b = 0.f, ib = 0.f, u = 0.f;
        if (table == nullptr) {
            const double base = std::pow(2.0, dither);
            b = static_cast<float>(base); ib = static_cast<float>(std::pow(2.0, -dither)); u = static_cast<float>(base / constant);
        }
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        morse_dense_single(ptr<uint8_t>(codes), ptr<uint8_t>(scales), ptr<float>(sc),
                           workspace(device, stream, (M / 128) * (N / 128)), kt.data_ptr(), x.data_ptr(), nullptr,
                           nullptr, static_cast<int>(rows), static_cast<int>(cols), static_cast<int>(M),
                           static_cast<int>(N), b, ib, u, table, static_cast<int>(rule), BF16, transposed, stream);
    }
    return py::make_tuple(codes, scales, sc[0], sc[1]);
}

py::tuple dense_requantize(const at::Tensor& codes, const at::Tensor& scales, const at::Tensor& tensor_scale,
                           int64_t rows, const at::Tensor& kt16, double dither, int64_t rule, double constant,
                           const std::optional<at::Tensor>& device_units) {
    TORCH_CHECK(rows >= 0, "segment rows must be non-negative");
    const int64_t total = padded(rows);
    const int64_t cols = codes.dim() == 2 ? 2 * codes.size(1) : 0;
    const at::Device device = codes.device();
    TORCH_CHECK(codes.is_cuda() && codes.scalar_type() == at::kByte && codes.dim() == 2 && codes.size(0) == total
                && cols > 0 && cols % 128 == 0 && codes.is_contiguous()
                && scales.scalar_type() == at::kFloat8_e4m3fn && scales.device() == device && scales.is_contiguous()
                && scales.sizes() == at::IntArrayRef({total, cols / 16})
                && tensor_scale.scalar_type() == at::kFloat && tensor_scale.device() == device
                && tensor_scale.is_contiguous() && tensor_scale.numel() == 1,
                "invalid dense rows payload");
    const c10::cuda::CUDAGuard guard(device);
    (void)rotations(kt16, at::kHalf, device, 1);
    const float* table = dense_units_table(device_units, device, 1);
    const auto opts = at::TensorOptions().device(device);
    at::Tensor out_codes = at::empty({cols, total / 2}, opts.dtype(at::kByte));
    at::Tensor out_scales = at::empty({cols, total / 16}, opts.dtype(at::kFloat8_e4m3fn));
    at::Tensor sc = at::empty({2, 1}, opts.dtype(at::kFloat));
    if (total == 0) {
        fill_dense_empty(sc, dither, constant, device_units, 0);
    } else {
        float b = 0.f, ib = 0.f, u = 0.f;
        if (table == nullptr) {
            const double base = std::pow(2.0, dither);
            b = static_cast<float>(base); ib = static_cast<float>(std::pow(2.0, -dither)); u = static_cast<float>(base / constant);
        }
        const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        morse_dense_single(ptr<uint8_t>(out_codes), ptr<uint8_t>(out_scales), ptr<float>(sc),
                           workspace(device, stream, (total / 128) * (cols / 128)), kt16.data_ptr(), codes.data_ptr(),
                           ptr<__nv_fp8_e4m3>(scales), ptr<float>(tensor_scale), static_cast<int>(rows),
                           static_cast<int>(cols), static_cast<int>(total), static_cast<int>(cols), b, ib, u, table,
                           static_cast<int>(rule), PAYLOAD, true, stream);
    }
    return py::make_tuple(out_codes, out_scales, sc[0], sc[1]);
}

py::object dense_storage(py::handle cls, const py::dict& fields, const at::Tensor& codes, const at::Tensor& scales,
                         const at::Tensor& amax, int64_t rows, int64_t valid_cols, bool transposed) {
    static PyObject* names[6] = {key("_rowwise_data"), key("_rowwise_scale_inv"), key("_amax_rowwise"),
                                 key("_columnwise_data"), key("_columnwise_scale_inv"), key("_amax_columnwise")};
    static PyObject* no_arguments = PyTuple_New(0);
    TORCH_CHECK(valid_cols > 0 && rows >= 0, "dense NVFP4 storage needs valid shape");
    const int64_t cols = padded(valid_cols), extent = padded(rows);
    TORCH_CHECK(codes.is_contiguous() && codes.element_size() == 1 && codes.numel() == extent * cols / 2
                && scales.is_contiguous() && scales.element_size() == 1 && scales.numel() == extent * cols / 16
                && amax.is_contiguous() && amax.scalar_type() == at::kFloat && amax.numel() == 1,
                "dense NVFP4 storage needs a matching payload");
    const auto bytes = caffe2::TypeMeta::Make<uint8_t>();
    at::Tensor codes_v, scales_v;
    if (transposed) {
        if (valid_cols == cols && codes.dim() == 2 && codes.size(0) == valid_cols && codes.size(1) == extent / 2
            && codes.scalar_type() == at::kByte) {
            codes_v = codes;
        } else {
            codes_v = view(codes, 0, {valid_cols, extent / 2}, bytes);
        }
        scales_v = view(scales, 0, {cols, extent / 16}, bytes);
    } else {
        if (rows == extent && codes.dim() == 2 && codes.size(0) == rows && codes.size(1) == cols / 2
            && codes.scalar_type() == at::kByte) {
            codes_v = codes;
        } else {
            codes_v = view(codes, 0, {rows, cols / 2}, bytes);
        }
        scales_v = view(scales, 0, {extent, cols / 16}, bytes);
    }
    const at::Tensor amax_v = (amax.dim() == 1 && amax.size(0) == 1) ? amax : view(amax, 0, {1}, amax.dtype());
    py::dict d = py::reinterpret_steal<py::dict>(PyDict_Copy(fields.ptr()));
    const int o = transposed ? 3 : 0;
    PyDict_SetItem(d.ptr(), names[o], py::cast(codes_v).ptr());
    PyDict_SetItem(d.ptr(), names[o + 1], py::cast(scales_v).ptr());
    PyDict_SetItem(d.ptr(), names[o + 2], py::cast(amax_v).ptr());
    PyObject* instance = PyBaseObject_Type.tp_new(reinterpret_cast<PyTypeObject*>(cls.ptr()), no_arguments, nullptr);
    if (instance == nullptr) throw py::error_already_set();
    py::object storage = py::reinterpret_steal<py::object>(instance);
    if (PyObject_SetAttrString(instance, "__dict__", d.ptr()) < 0) throw py::error_already_set();
    return storage;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pair", &encode_pair);
    m.def("single", &encode_single);
    m.def("requantize", &requantize_payload);
    m.def("dense_pair", &dense_pair);
    m.def("dense_single", &dense_single);
    m.def("dense_requantize", &dense_requantize);
    m.def("dense_storage", &dense_storage);
    m.def("prepare_workspace", &prepare_workspace);
    m.def("storages", &storages);
}
