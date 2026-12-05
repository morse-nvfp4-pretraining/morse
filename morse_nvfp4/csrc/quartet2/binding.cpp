// Local integration of IST-DASLab/Quartet-II. SPDX-License-Identifier: Apache-2.0
// Pointer-only binding: Python validates tensor metadata; no tensor/scalar copies.
#include <pybind11/pybind11.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>

void transform_rht128_eden(__nv_fp4x2_storage_t*, __nv_fp8_e4m3*, float*, nv_bfloat16*, unsigned*,
    const nv_bfloat16*, const nv_bfloat16*, long, float, float, int, int, bool, cudaStream_t);
void rht128_requant(__nv_fp4x2_storage_t*, __nv_fp8_e4m3*, float*, nv_bfloat16*, unsigned*,
    const nv_bfloat16*, const __nv_fp4x2_storage_t*, const __nv_fp8_e4m3*, const float*,
    long, float, float, int, int, cudaStream_t);
void four_six_fp4(__nv_fp4x4_e2m1*, __nv_fp8_e4m3*, float*, const nv_bfloat16*, const float*, float, long, long, cudaStream_t);
void rtn_fp4(__nv_fp4x4_e2m1*, __nv_fp8_e4m3*, float*, const nv_bfloat16*, const float*, float, long, long, cudaStream_t);

template<class T> T* ptr(std::uintptr_t p) { return reinterpret_cast<T*>(p); }
void dimensions(int rows, int cols) {
    if (rows <= 0 || cols <= 0 || rows % 128 || cols % 128)
        throw std::invalid_argument("Quartet II requires positive dimensions divisible by 128");
    if (static_cast<long>(rows) * cols > 2147483647L)
        throw std::invalid_argument("Quartet II tensor exceeds the upstream int indexing limit");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", [](std::uintptr_t y, std::uintptr_t s, std::uintptr_t t,
        std::uintptr_t x, std::uintptr_t amax, int rows, int cols, bool four_six, std::uintptr_t stream) {
        dimensions(rows, cols);
        auto fn = four_six ? four_six_fp4 : rtn_fp4;
        fn(ptr<__nv_fp4x4_e2m1>(y), ptr<__nv_fp8_e4m3>(s), ptr<float>(t), ptr<nv_bfloat16>(x),
           ptr<float>(amax), 1.0f, rows, cols, reinterpret_cast<cudaStream_t>(stream));
    });
    m.def("gradient", [](std::uintptr_t y, std::uintptr_t s, std::uintptr_t t,
        std::uintptr_t scratch, std::uintptr_t maximum, std::uintptr_t h, std::uintptr_t x,
        long seed, float grid_max, int rows, int cols, bool transpose, std::uintptr_t stream) {
        dimensions(rows, cols);
        transform_rht128_eden(ptr<__nv_fp4x2_storage_t>(y), ptr<__nv_fp8_e4m3>(s), ptr<float>(t),
            ptr<nv_bfloat16>(scratch), ptr<unsigned>(maximum), ptr<nv_bfloat16>(h), ptr<nv_bfloat16>(x),
            seed, grid_max, 256.0f, rows, cols, transpose, reinterpret_cast<cudaStream_t>(stream));
    });
    m.def("requantize", [](std::uintptr_t y, std::uintptr_t s, std::uintptr_t t,
        std::uintptr_t scratch, std::uintptr_t maximum, std::uintptr_t h,
        std::uintptr_t x, std::uintptr_t xs, std::uintptr_t xt, long seed,
        float grid_max, int rows, int cols, std::uintptr_t stream) {
        dimensions(rows, cols);
        rht128_requant(ptr<__nv_fp4x2_storage_t>(y), ptr<__nv_fp8_e4m3>(s), ptr<float>(t),
            ptr<nv_bfloat16>(scratch), ptr<unsigned>(maximum), ptr<nv_bfloat16>(h),
            ptr<__nv_fp4x2_storage_t>(x), ptr<__nv_fp8_e4m3>(xs), ptr<float>(xt),
            seed, grid_max, 256.0f, rows, cols, reinterpret_cast<cudaStream_t>(stream));
    });
}
