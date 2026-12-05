// Copyright (c) 2025-2026, IST Austria, developed by Erik Schultheis
// SPDX-License-Identifier: Apache-2.0
// Derived packed decode/transpose/H128 pipeline from Quartet II rht128_requant.cu.
// Local intervention: two identical packed-RHT passes and direct Four Over Six
// RTN encoding of FP32 RHT results; no EDEN correction or stochastic scales.

#include <cstdio>
#include <stdexcept>
#include <cuda_bf16.h>
#include <cuda/barrier>

#include "../quartet2/had128_utils.cuh"
#include "../quartet2/strided_iter.cuh"

constexpr int NUM_WARPS = 8;
using group_f_vec = GenericVector<float, 16>;
using group_n_vec = GenericVector<__nv_fp4x2_storage_t, 8>;

struct FourSixResult {
    group_n_vec bits;
    __nv_fp8_e4m3 scale;
    float error;
};

__device__ __forceinline__ FourSixResult encode_candidate(
    const group_f_vec& x, float abs_max, float inverse_limit, float global_scale)
{
    __nv_fp8_e4m3 encoded_scale = static_cast<__nv_fp8_e4m3>(
        (abs_max * inverse_limit) * reciprocal_approximate_ftz(global_scale));
    float rounded_scale = static_cast<float>(encoded_scale);
    float divisor = rounded_scale == 0.f ? 1.f : rounded_scale;
    float factor = reciprocal_approximate_ftz(divisor * global_scale);
    float descale = rounded_scale * global_scale;
    FourSixResult result;
    result.scale = encoded_scale;
    // Sum the two 8-element halves in the same order as the author FOS kernel.
    float2 errors[2] = {{0.f, 0.f}, {0.f, 0.f}};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float2 src = {x[2*i], x[2*i+1]};
        float2 scaled = __fmul2_rn(src, make_float2(factor, factor));
        auto bits = __nv_cvt_float2_to_fp4x2(scaled, __nv_fp4_interpretation_t::__NV_E2M1,
                                            cudaRoundMode::cudaRoundNearest);
        result.bits[i] = bits;
        float2 decoded = __nv_cvt_fp4x2_to_float2(bits);
        float2 delta = __ffma2_rn(decoded, make_float2(-descale, -descale), src);
        errors[i/4] = __ffma2_rn(delta, delta, errors[i/4]);
    }
    result.error = (errors[0].x + errors[0].y) + (errors[1].x + errors[1].y);
    return result;
}

template<bool ReduceOnly>
__device__ __forceinline__ void four_six_rounding_tp(
    __nv_fp4x2_storage_t* y, __nv_fp8_e4m3* scales, float& local_abs_max,
    const m16_n16_k32_c_fragment<float> (&tile_prods)[8],
    int row, int col, int rows, float global_scale)
{
    const int lane_id = threadIdx.x;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            group_f_vec group;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                group[4*j+0] = tile_prods[j + 4*g].v[0 + 2*k];
                group[4*j+1] = tile_prods[j + 4*g].v[1 + 2*k];
                group[4*j+2] = tile_prods[j + 4*g].v[4 + 2*k];
                group[4*j+3] = tile_prods[j + 4*g].v[5 + 2*k];
            }
            float abs_max = fabsf(group[0]);
            #pragma unroll
            for (int j = 1; j < 16; ++j) abs_max = fmaxf(abs_max, fabsf(group[j]));
            if constexpr (ReduceOnly) {
                local_abs_max = fmaxf(local_abs_max, abs_max);
            } else {
                FourSixResult six = encode_candidate(group, abs_max, 1.f/6.f, global_scale);
                FourSixResult four = encode_candidate(group, abs_max, 1.f/4.f, global_scale);
                // The ordered 6,4 author search keeps six on an exact SSE tie.
                FourSixResult result = four.error < six.error ? four : six;
                int t4 = lane_id % 4;
                int r4 = lane_id / 4;
                int output_row = col + r4 + 8*k;
                int output_group = row/16 + t4 + 4*g;
                result.bits.store(y + output_row * rows/2 + row/2 + 8*t4 + 32*g);
                scales[cvt_quant_to_fp4_get_sf_out_offset(output_row, output_group, rows/64)] = result.scale;
            }
        }
    }
}

template<bool ReduceOnly>
__global__ __launch_bounds__(NUM_WARPS*32, 1) void rht128_four_six_kernel(
    __nv_fp4x2_storage_t* y, __nv_fp8_e4m3* scales, float* output_tensor_scale,
    unsigned* max_scale, const nv_bfloat16* h,
    const __grid_constant__ CUtensorMap x_tmap, const __nv_fp8_e4m3* x_scales, const float* x_global_scale,
    int rows, int cols)
{
    constexpr int G = 128;
    constexpr int T = 16;
    constexpr int W = NUM_WARPS;
    constexpr int WarpSize = 32;

    constexpr int T_PER_G = G / T;

    using barrier = cuda::barrier<cuda::thread_scope_block>;
    namespace ptx = cuda::ptx;

    int lane_id = threadIdx.x;
    int warp_id = threadIdx.y;

    int start_i = 4*(warp_id + blockIdx.x * W);
    StridedIterator<int> iter(start_i * T, 4*W * gridDim.x * T, cols);

    __shared__ nv_bfloat16 h_smem[G * T];
    extern __shared__ AlignedSmem dynamic_smem[];
    __shared__ barrier bar[2*W];
    if (threadIdx.x < 2*W && threadIdx.y == 0) {
        init(bar + threadIdx.x, 32);
    }
    barrier* my_barrier = bar + warp_id;
    __syncthreads();

    float local_scale_max = 0.f;
    __nv_fp4x2_storage_t* smem_as_fp4 = reinterpret_cast<__nv_fp4x2_storage_t*>(dynamic_smem);
    __nv_fp4x2_storage_t* a_q_smem = smem_as_fp4 + 2*T*G*warp_id;
    nv_bfloat16* a_smem = reinterpret_cast<nv_bfloat16*>(smem_as_fp4 + 2 * T * G * NUM_WARPS) + T*G*warp_id;
    __nv_fp8_e4m3* scales_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(smem_as_fp4 + 4 * T * G * NUM_WARPS) + 4*G*warp_id;
    {
        nv_bfloat16* smem_base = h_smem + warp_id * T * T;
        const nv_bfloat16* gmem_base = h + warp_id * T;
        global_to_shared_swizzle_H(smem_base, gmem_base, G);
    }
    __pipeline_commit();

    float global_scale = *x_global_scale;
    float new_global_scale = 1.f;
    if constexpr (!ReduceOnly) {
        float amax = __uint_as_float(*max_scale);
        new_global_scale = amax == 0.f ? 1.f : amax * (1.f / 256.f) * (1.f / 6.f);
        if (blockIdx.x == 0 && lane_id == 0 && warp_id == 0)
            *output_tensor_scale = new_global_scale;
    }

    auto ldgsts = [&]() {
        const int col = iter.get<1>();
        const int row = iter.get<0>() * G;

        barrier::arrival_token token;
        if (threadIdx.x == 0) {
            // Initiate bulk tensor copy.
            int32_t tensor_coords[2] = { col / 2, row };
            ptx::cp_async_bulk_tensor(
#if defined(__NVCC__) and (__CUDACC_VER_MAJOR__ >= 13 or (__CUDACC_VER_MAJOR__ == 12 and __CUDACC_VER_MINOR__ >= 9))
              ptx::space_shared,
#else
              ptx::space_cluster,
#endif
              ptx::space_global,
              a_q_smem, &x_tmap, tensor_coords,
              cuda::device::barrier_native_handle(*my_barrier)
              );
            token = cuda::device::barrier_arrive_tx(*my_barrier, 1, 128*64/2);
        } else {
            token =  my_barrier->arrive();
        }
        if (row < rows) {
            const int s_row = threadIdx.x / 2;

            // condensed version of cvt_quant_to_fp4_get_sf_out_offset that exploits known factors
            int32_t kTileIdx = (col / T) >> 2;
            int32_t numKTiles = cols / 64;
            int32_t mTileIdx = row >> 7;         // mIdx / 128
            auto calc_idx = [&](int k){
                int mIdx = s_row + k * T;
                int32_t outerMIdx = mIdx & 31;        // mIdx % 32
                return (static_cast<int64_t>(mTileIdx) * numKTiles + kTileIdx) << 9 | (outerMIdx << 4) | ((k/2) << 2);
            };

            #pragma unroll
            for (int k = threadIdx.x % 2; k < T_PER_G; k += 2) {
                int scale_idx = calc_idx(k);
                __pipeline_memcpy_async(scales_fp8 + 4*(s_row + k * T), x_scales + scale_idx, 4);
            }
        }
        __pipeline_commit();
        return token;
    };

    auto wait_token = ldgsts();
    __pipeline_wait_prior(1);
    __syncthreads();

    m16_n16_a_fragment<nv_bfloat16> a_frags[T_PER_G];
    m16_n16_b_fragment<nv_bfloat16> b_frags[T_PER_G];
    // load RHT fragments into registers
    for (int k = 0; k < T_PER_G; ++k) {
        b_frags[k] = load_fragment_b_swizzle(lane_id, h_smem + k * T * T);
    }

    while (iter.get<0>() < rows / G) {
        __pipeline_wait_prior(0);
        my_barrier->wait(std::move(wait_token));

        using in_quant_vec = GenericVector<__nv_fp4x2_storage_t, 8>;
        using fp8x4 = GenericVector<__nv_fp8_e4m3, 4>;
        fp8x4 next_group_scales[G/WarpSize];
        in_quant_vec in_vecs[4][G/WarpSize];

        // the compiler cannot prove that the later smem stores don't overlap with these loads,
        // causing bad codegen. Let's manually move all loads to the top here.
        {
            const int s_row = threadIdx.x;
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                for (int k = 0; k < G / WarpSize; ++k) {
                    int raw = (2 * k * T + s_row) * 2 + g;
                    int y = raw / 8;
                    int x = raw % 8;
                    __nv_fp4x2_storage_t* smem_base = a_q_smem + y * 128 + 16 * (x^(y%2));
                    auto tmp =  GenericVector<__nv_fp4x2_storage_t, 16>::load(smem_base);
                    for (int s = 0; s < 8; ++s) {
                        in_vecs[2*g+0][k][s] = tmp[s+0];
                        in_vecs[2*g+1][k][s] = tmp[s+8];
                    }
                }
            }
            for (int k = 0; k < G/WarpSize; ++k) {
                next_group_scales[k] = fp8x4::load(scales_fp8 + 4*(2 * k * T + s_row));
            }
        }

        __syncwarp();  // everyone has finished loading the data and we can reuse smem
        int row = iter.get<0>() * G;
        int col = iter.get<1>();
        iter.advance();
        wait_token = ldgsts();

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            // dequantize
            #pragma unroll
            for (int k = 0; k < G/WarpSize; ++k) {
                const int s_row = threadIdx.x;
                float group_scale = static_cast<float>(next_group_scales[k][g]) * global_scale;
                float2 scale_v = {group_scale, group_scale};
                for (int c = 0; c < 2; ++c) {
                    auto quants = in_vecs[g][k];
                    GenericVector<nv_bfloat16, 8> res;
                    for (int s = 0; s < 4; ++s) {
                        float2 dq = __nv_cvt_fp4x2_to_float2(quants[s + 4*c]);
                        float2 p = __fmul2_rn(dq, scale_v);
                        res[2*s+0] = p.x;
                        res[2*s+1] = p.y;
                    }
                    res.store(a_smem + 2*k * T * T + (s_row/16) * T * T + swizzle_smem(s_row%16, c));
                }
            }

            __syncwarp();   // everyone has finished loading and storing

            for (int k = 0; k < T_PER_G; ++k) {
                a_frags[k] = load_fragment_aT_swizzle(lane_id, a_smem + k * T * T);
            }

            // now generate all tile-wise products
            m16_n16_k32_c_fragment<float> tile_prods[T_PER_G];
            had128_mma(a_frags, b_frags, tile_prods);
            four_six_rounding_tp<ReduceOnly>(y, scales, local_scale_max, tile_prods, row, col+T*g, rows, new_global_scale);
        }
    }

    if constexpr (ReduceOnly) {
        // All group values are nonnegative; float bit order equals value order.
        #pragma unroll
        for (int mask = 1; mask <= 16; mask *= 2)
            local_scale_max = fmaxf(local_scale_max, __shfl_xor_sync(0xFFFFFFFFu, local_scale_max, mask));
        if (lane_id == 0) atomicMax(max_scale, __float_as_uint(local_scale_max));
    }
}

template<bool ReduceOnly>
int configure_kernel(int smem)
{
    int blocks;
    CUDA_CHECK(cudaFuncSetAttribute(rht128_four_six_kernel<ReduceOnly>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,
        rht128_four_six_kernel<ReduceOnly>, 32*NUM_WARPS, smem));
    if (blocks <= 0) throw std::runtime_error("Four Over Six RHT kernel has no resident blocks");
    return blocks;
}

void rht128_four_six(
    __nv_fp4x2_storage_t* y, __nv_fp8_e4m3* scales, float* output_tensor_scale,
    unsigned* maximum, const nv_bfloat16* h, const __nv_fp4x2_storage_t* x,
    const __nv_fp8_e4m3* x_scales, const float* x_global_scale,
    int rows, int cols, cudaStream_t stream)
{
    if (rows <= 0 || cols <= 0 || rows % 128 || cols % 128)
        throw std::invalid_argument("Four Over Six packed RHT requires dimensions divisible by 128");
    const int smem = NUM_WARPS * 16 * 128 * 2 * 2 + NUM_WARPS * 128 * 4;
    int device, sms;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    int reduce_blocks = configure_kernel<true>(smem);
    int encode_blocks = configure_kernel<false>(smem);
    CUDA_CHECK(cudaMemsetAsync(maximum, 0, sizeof(unsigned), stream));
    auto tmap = create_xT_fp4_tensor_map(x, rows, cols);
    rht128_four_six_kernel<true><<<sms*reduce_blocks, dim3(32, NUM_WARPS), smem, stream>>>(
        y, scales, output_tensor_scale, maximum, h, tmap, x_scales, x_global_scale, rows, cols);
    CUDA_CHECK(cudaGetLastError());
    // The same stream orders the completed actual-amax reduction before encoding.
    // Repeat the packed pipeline instead of materializing a full FP32 RHT tensor.
    rht128_four_six_kernel<false><<<sms*encode_blocks, dim3(32, NUM_WARPS), smem, stream>>>(
        y, scales, output_tensor_scale, maximum, h, tmap, x_scales, x_global_scale, rows, cols);
    CUDA_CHECK(cudaGetLastError());
}
