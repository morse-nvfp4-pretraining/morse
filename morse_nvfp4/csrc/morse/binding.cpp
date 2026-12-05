// Morse NVFP4 encoders. SPDX-License-Identifier: Apache-2.0
// Pointer-only binding: Python validates tensor metadata; no tensor/scalar copies.
#include <pybind11/pybind11.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <stdexcept>

void morse_pair(uint8_t*, __nv_fp8_e4m3*, float*, uint8_t*, __nv_fp8_e4m3*, float*, uint8_t*,
               const nv_bfloat16*, const nv_bfloat16*, int, int, float, float, float, float, float, float,
               int, int, int, cudaStream_t);
void morse_single(uint8_t*, __nv_fp8_e4m3*, float*, uint8_t*, const void*, const void*, const __nv_fp8_e4m3*, const float*,
                 int, int, float, float, float, int, int, bool, int, int, cudaStream_t);

template<class T> T* ptr(std::uintptr_t p) { return reinterpret_cast<T*>(p); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pair", [](std::uintptr_t y0, std::uintptr_t s0, std::uintptr_t t0, std::uintptr_t y1, std::uintptr_t s1,
        std::uintptr_t t1, std::uintptr_t workspace, std::uintptr_t kt, std::uintptr_t x, int rows_valid, int cols_valid,
        float base0, float inv_base0, float unit0, float base1, float inv_base1, float unit1,
        int rule, int rows, int cols, std::uintptr_t stream) {
        morse_pair(ptr<uint8_t>(y0), ptr<__nv_fp8_e4m3>(s0), ptr<float>(t0), ptr<uint8_t>(y1), ptr<__nv_fp8_e4m3>(s1),
                  ptr<float>(t1), ptr<uint8_t>(workspace), ptr<nv_bfloat16>(kt), ptr<nv_bfloat16>(x), rows_valid, cols_valid,
                  base0, inv_base0, unit0, base1, inv_base1, unit1, rule, rows, cols, reinterpret_cast<cudaStream_t>(stream));
    });
    m.def("single", [](std::uintptr_t y, std::uintptr_t s, std::uintptr_t t, std::uintptr_t workspace, std::uintptr_t kt,
        std::uintptr_t x, std::uintptr_t xs, std::uintptr_t xt, int rows_valid, int cols_valid, float base, float inv_base,
        float unit, int rule, int source, bool transposed, int rows, int cols, std::uintptr_t stream) {
        morse_single(ptr<uint8_t>(y), ptr<__nv_fp8_e4m3>(s), ptr<float>(t), ptr<uint8_t>(workspace), ptr<void>(kt), ptr<void>(x),
                    ptr<__nv_fp8_e4m3>(xs), ptr<float>(xt), rows_valid, cols_valid, base, inv_base, unit, rule, source,
                    transposed, rows, cols, reinterpret_cast<cudaStream_t>(stream));
    });
}
