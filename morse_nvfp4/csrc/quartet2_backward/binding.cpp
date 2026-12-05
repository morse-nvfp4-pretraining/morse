// Local Quartet II backward ablation. SPDX-License-Identifier: Apache-2.0
// The separate extension exports only saved-forward-operand requantization.
#include <pybind11/pybind11.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>

void rht128_four_six(__nv_fp4x2_storage_t*, __nv_fp8_e4m3*, float*, unsigned*,
    const nv_bfloat16*, const __nv_fp4x2_storage_t*, const __nv_fp8_e4m3*, const float*,
    int, int, cudaStream_t);

template<class T> T* ptr(std::uintptr_t p) { return reinterpret_cast<T*>(p); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("requantize", [](std::uintptr_t y, std::uintptr_t s, std::uintptr_t t,
        std::uintptr_t maximum, std::uintptr_t h, std::uintptr_t x,
        std::uintptr_t xs, std::uintptr_t xt, int rows, int cols, std::uintptr_t stream) {
        if (rows <= 0 || cols <= 0 || rows % 128 || cols % 128 ||
                static_cast<long>(rows) * cols > 2147483647L)
            throw std::invalid_argument("Quartet II requantization requires padded positive int-indexed matrices");
        rht128_four_six(ptr<__nv_fp4x2_storage_t>(y), ptr<__nv_fp8_e4m3>(s), ptr<float>(t),
            ptr<unsigned>(maximum), ptr<nv_bfloat16>(h), ptr<__nv_fp4x2_storage_t>(x),
            ptr<__nv_fp8_e4m3>(xs), ptr<float>(xt), rows, cols,
            reinterpret_cast<cudaStream_t>(stream));
    });
}
