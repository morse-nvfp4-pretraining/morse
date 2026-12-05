// Copyright (c) 2026. SPDX-License-Identifier: Apache-2.0
// Scale-search thread-layout lab: NVFP4 encoding with n candidate E4M3 group scales (grid steps from the nearest
// amax/6 scale; the lowest squared reconstruction error wins, the earlier candidate on ties) under five thread
// layouts, timed against a copy kernel and checked byte for byte against thread_per_group.
//
// Rule (every layout): g = amax(X) / (6 * 448); per 16-group base = e4m3_rn(amax * fp32(1 / (6 g))); candidate bits
// base + offset clamped to [1, 126], s = e4m3(bits) * g; codes = E2M1 round-to-nearest, saturating, of
// x * rcp.approx(s); error = sum (x - q s)^2 in FP32 over a fixed pairwise tree whose first level is an FMA per pair,
// which every split reproduces exactly (FP32 addition is commutative). All-zero groups write zero codes and scale.
//
// Layouts (256 threads per block, exact grid: groups * lanes / 256 blocks):
//   thread_per_group    one thread per group, all candidates in registers
//   lanes2/4/16         2, 4 or 16 adjacent lanes per group; amax and every candidate's error reduced by shuffles
//   lane_per_candidate  8 lanes per group, each reads the whole group and takes candidates lane, lane + 8, ...
//
// Least-squares microscales (one thread per group, the same loads, stores and tensor scale; morse_bridge rules):
//   ls_refit       round and refit: three least-squares refits from amax / 6, then the nearest E4M3 value (refit)
//   ls_extra       Morse-4d plus its codes' least-squares microscale in E4M3 as a fifth candidate (ls_extra)
//   ls_exact_full  exact least-squares optimum by the incremental sweep over all 112 boundaries, nearest E4M3
//                  (ls_exact_rounded)
//   ls_exact       the same optimum from the sweep restricted to an exact bracket (ls_exact_rounded)
//   ls_neighbor    the bracketed optimum, then the better of the E4M3 values below and above it (ls_exact_neighbor)
//   ls_e4m3        exact best E4M3 microscale: the bracketed sweep, rounding every interval's candidate (ls_exact_e4m3)
//
// Usage: lab --M 32768 --K 8192 [--iters 100] [--warmup 10] [--seed 0] [--flush 1] [--offsets 4:-1,0,4,5 ...]
// Prints one JSON object per layout and n, one per least-squares kernel, then one with the device and the copy kernel.
// lab --M 2048 --K 8192 --dump DIR instead runs Morse-1d, Morse-4d and every least-squares kernel once with a
// power-of-two tensor scale (so x / g is exact, as in the torch rules) and writes the input, codes, microscales and the
// bracketed sweep's step counts to DIR as raw bytes (scale_search_lab --check compares them with torch).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>

#define CHECK(call)                                                                                   \
    do {                                                                                              \
        const cudaError_t status = (call);                                                            \
        if (status != cudaSuccess) {                                                                  \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(status)); \
            exit(1);                                                                                  \
        }                                                                                             \
    } while (0)

constexpr int THREADS = 256;
constexpr int MAX_CANDIDATES = 9;
constexpr unsigned FULL = 0xFFFFFFFFu;
constexpr int COUNTS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
const char* const LAYOUTS[] = {"thread_per_group", "lanes2", "lanes4", "lanes16", "lane_per_candidate"};

__constant__ int offsets[MAX_CANDIDATES];

struct Args {
    const uint16_t* x;      // BF16 bits, M x K row-major
    uint8_t* codes;         // M x K/2, two codes per byte, low nibble first
    uint8_t* scales;        // M x K/16 E4M3 bytes
    float g, unit;          // tensor scale amax(X) / (6 * 448) and fp32(1 / (6 g))
    float rg;               // fp32(1 / g)
};

// ------------------------------------------------------------------------------------------
// The rule
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ float rcp_approx(float v) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}

// E4M3 bits in [1, 126] to FP32: exponent and mantissa shift into place; subnormals (bits < 8) read with exponent
// one, less its implicit 2**-6 (exact).
__device__ __forceinline__ float e4m3_value(int bits) {
    const float v = __uint_as_float((static_cast<uint32_t>(bits < 8 ? bits | 8 : bits) << 20) + (120u << 23));
    return bits < 8 ? v - 0x1p-6f : v;
}

__device__ __forceinline__ int base_bits(float amax, float unit) {
    return __nv_cvt_float_to_fp8(__fmul_rn(amax, unit), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ int candidate(int base, int j) {
    return min(max(base + offsets[j], 1), 126);
}

__device__ __forceinline__ float2 e2m1x2_value(__nv_fp4x2_storage_t b) {
    return __half22float2(__half2(__nv_cvt_fp4x2_to_halfraw2(b, __NV_E2M1)));
}

__device__ __forceinline__ float e2m1_value(__nv_fp4_storage_t b) {
    return __half2float(__half(__nv_cvt_fp4_to_halfraw(b, __NV_E2M1)));
}

// V consecutive BF16 values as exact FP32: one 16-byte load per 8 values, one 8-byte load for 4, 2 bytes for 1.
template<int V>
__device__ __forceinline__ void load(const uint16_t* p, float (&x)[V]) {
    if constexpr (V == 1) {
        x[0] = __uint_as_float(static_cast<uint32_t>(*p) << 16);
    } else {
        uint32_t w[V / 2];
        if constexpr (V == 4) {
            const uint2 v = *reinterpret_cast<const uint2*>(p);
            w[0] = v.x;
            w[1] = v.y;
        } else {
            #pragma unroll
            for (int i = 0; i < V / 8; ++i) {
                const uint4 v = reinterpret_cast<const uint4*>(p)[i];
                w[4 * i] = v.x;
                w[4 * i + 1] = v.y;
                w[4 * i + 2] = v.z;
                w[4 * i + 3] = v.w;
            }
        }
        #pragma unroll
        for (int i = 0; i < V / 2; ++i) {
            x[2 * i] = __uint_as_float(w[i] << 16);
            x[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
        }
    }
}

template<int V>
__device__ __forceinline__ float local_amax(const float (&x)[V]) {
    float m = fabsf(x[0]);
    #pragma unroll
    for (int i = 1; i < V; ++i) m = fmaxf(m, fabsf(x[i]));
    return m;
}

// Codes of V values under scale s (bytes packed low nibble first into c) and this lane's part of the error tree:
// pairs (d0^2 + d1^2 by one FMA), then pairwise sums. A single value (V = 1) returns its difference d, which the
// caller squares in pairs across lanes.
template<int V>
__device__ __forceinline__ float evaluate(const float (&x)[V], float s, uint32_t (&c)[(V + 7) / 8]) {
    const float r = rcp_approx(s);
    if constexpr (V == 1) {
        const __nv_fp4_storage_t b = __nv_cvt_float_to_fp4(__fmul_rn(x[0], r), __NV_E2M1, cudaRoundNearest);
        c[0] = b;
        return __fmaf_rn(-e2m1_value(b), s, x[0]);
    } else {
        float t[V / 2];
        #pragma unroll
        for (int i = 0; i < (V + 7) / 8; ++i) c[i] = 0u;
        #pragma unroll
        for (int i = 0; i < V / 2; ++i) {
            const __nv_fp4x2_storage_t b = __nv_cvt_float2_to_fp4x2(
                make_float2(__fmul_rn(x[2 * i], r), __fmul_rn(x[2 * i + 1], r)), __NV_E2M1, cudaRoundNearest);
            c[i / 4] |= static_cast<uint32_t>(b) << (8 * (i % 4));
            const float2 q = e2m1x2_value(b);
            const float d0 = __fmaf_rn(-q.x, s, x[2 * i]), d1 = __fmaf_rn(-q.y, s, x[2 * i + 1]);
            t[i] = __fmaf_rn(d1, d1, __fmul_rn(d0, d0));
        }
        #pragma unroll
        for (int w = 1; w < V / 2; w *= 2) {
            #pragma unroll
            for (int i = 0; i < V / 2; i += 2 * w) t[i] = __fadd_rn(t[i], t[i + w]);
        }
        return t[0];
    }
}

// ------------------------------------------------------------------------------------------
// Layouts
// ------------------------------------------------------------------------------------------
// A group over LANES adjacent lanes (1: thread_per_group), V = 16 / LANES values each. Every lane evaluates every
// candidate on its values; shuffles finish amax and each error tree, so all lanes of a group agree on the winner,
// and each keeps the winner's codes for its values.
template<int LANES, int N>
__device__ __forceinline__ void split(const Args& a) {
    constexpr int V = 16 / LANES, W = (V + 7) / 8;
    const int64_t t = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x, group = t / LANES;
    const int part = threadIdx.x % LANES;
    float x[V];
    load<V>(a.x + t * V, x);
    float amax = local_amax<V>(x);
    #pragma unroll
    for (int m = 1; m < LANES; m *= 2) amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, m));
    const int base = base_bits(amax, a.unit);
    float best = __int_as_float(0x7F800000);
    int bits = 0;
    uint32_t c[W] = {};
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const int b = candidate(base, j);
        uint32_t cj[W];
        float error = evaluate<V>(x, __fmul_rn(e4m3_value(b), a.g), cj);
        if constexpr (V == 1) {
            const float other = __shfl_xor_sync(FULL, error, 1);
            const float lo = (part & 1) ? other : error, hi = (part & 1) ? error : other;
            error = __fmaf_rn(hi, hi, __fmul_rn(lo, lo));
        }
        #pragma unroll
        for (int m = V == 1 ? 2 : 1; m < LANES; m *= 2) error = __fadd_rn(error, __shfl_xor_sync(FULL, error, m));
        if (N == 1 || error < best) {
            best = error;
            bits = b;
            #pragma unroll
            for (int w = 0; w < W; ++w) c[w] = cj[w];
        }
    }
    if (amax == 0.f) {
        bits = 0;
        #pragma unroll
        for (int w = 0; w < W; ++w) c[w] = 0u;
    }
    if constexpr (V == 16) {
        *reinterpret_cast<uint2*>(a.codes + t * 8) = make_uint2(c[0], c[1]);
    } else if constexpr (V == 8) {
        *reinterpret_cast<uint32_t*>(a.codes + t * 4) = c[0];
    } else if constexpr (V == 4) {
        *reinterpret_cast<uint16_t*>(a.codes + t * 2) = static_cast<uint16_t>(c[0]);
    } else {
        const uint32_t other = __shfl_xor_sync(FULL, c[0], 1);
        if (!(part & 1)) a.codes[t / 2] = static_cast<uint8_t>(c[0] | other << 4);
    }
    if (part == 0) a.scales[group] = static_cast<uint8_t>(bits);
}

template<int N> __global__ void __launch_bounds__(THREADS) thread_per_group(Args a) { split<1, N>(a); }
template<int N> __global__ void __launch_bounds__(THREADS) lanes2(Args a) { split<2, N>(a); }
template<int N> __global__ void __launch_bounds__(THREADS) lanes4(Args a) { split<4, N>(a); }
template<int N> __global__ void __launch_bounds__(THREADS) lanes16(Args a) { split<16, N>(a); }

// 8 lanes per group for every n (n = 9: lane 0 also takes candidate 8). Each lane reads the whole group (the 8 lanes
// load the same 32 bytes), keeps its best (error, index) and codes; the least key over the 8 lanes names the lane
// that writes.
template<int N>
__global__ void __launch_bounds__(THREADS) lane_per_candidate(Args a) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x, group = t / 8;
    const int part = threadIdx.x % 8;
    float x[16];
    load<16>(a.x + group * 16, x);
    const float amax = local_amax<16>(x);
    const int base = base_bits(amax, a.unit);
    unsigned long long key = ~0ull;
    int bits = 0;
    uint32_t c[2] = {};
    #pragma unroll
    for (int m = 0; m < (N + 7) / 8; ++m) {
        const int j = part + 8 * m;
        if (j < N) {
            const int b = candidate(base, j);
            uint32_t cj[2];
            const float error = evaluate<16>(x, __fmul_rn(e4m3_value(b), a.g), cj);
            // Errors are >= +0, so their bits order as unsigned integers; the index breaks ties.
            const unsigned long long k = static_cast<unsigned long long>(__float_as_uint(error)) << 32 | static_cast<unsigned>(j);
            if (N == 1 || k < key) {
                key = k;
                bits = b;
                c[0] = cj[0];
                c[1] = cj[1];
            }
        }
    }
    bool winner = part == 0;
    if constexpr (N > 1) {
        unsigned long long least = key;
        #pragma unroll
        for (int m = 1; m < 8; m *= 2) least = min(least, __shfl_xor_sync(FULL, least, m));
        winner = key == least;
    }
    if (winner) {
        if (amax == 0.f) {
            bits = 0;
            c[0] = c[1] = 0u;
        }
        *reinterpret_cast<uint2*>(a.codes + group * 8) = make_uint2(c[0], c[1]);
        a.scales[group] = static_cast<uint8_t>(bits);
    }
}

// Memory reference: lanes2's access pattern without arithmetic (16 bytes read and 4 code bytes written per lane,
// one scale byte per lane pair).
__global__ void __launch_bounds__(THREADS) copy(Args a) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x;
    const uint4 v = reinterpret_cast<const uint4*>(a.x)[t];
    const uint32_t w = v.x ^ v.y ^ v.z ^ v.w;
    reinterpret_cast<uint32_t*>(a.codes)[t] = w;
    if (!(threadIdx.x & 1)) a.scales[t / 2] = static_cast<uint8_t>(w);
}

// ------------------------------------------------------------------------------------------
// Least-squares microscales
// ------------------------------------------------------------------------------------------
// For fixed codes q the best microscale is P / D with P = sum x q = sum |x| |q| and D = sum q^2. Codes under a scale
// that is not an E4M3 value use correctly rounded reciprocals (torch.reciprocal); E4M3 scales use rcp.approx as above.
// For BF16 inputs P and D are exact in FP32 (at most ~21 significant bits) for every state that can win (the refit and
// fifth-candidate codes, and the bracketed sweep), so their summation order does not matter.

// E4M3 bits of a scale in units of g: nearest, saturating, at least the smallest subnormal (as candidate()).
__device__ __forceinline__ int e4m3_bits(float v) {
    return min(max(static_cast<int>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3)), 1), 126);
}

// Codes of x under reciprocal r (c, packed as evaluate does) and their (P, D).
__device__ __forceinline__ float2 fit(const float (&x)[16], float r, uint32_t (&c)[2]) {
    float p = 0.f, d = 0.f;
    c[0] = c[1] = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __nv_fp4x2_storage_t b = __nv_cvt_float2_to_fp4x2(
            make_float2(__fmul_rn(x[2 * i], r), __fmul_rn(x[2 * i + 1], r)), __NV_E2M1, cudaRoundNearest);
        c[i / 4] |= static_cast<uint32_t>(b) << (8 * (i % 4));
        const float2 q = e2m1x2_value(b);
        p = __fmaf_rn(x[2 * i + 1], q.y, __fmaf_rn(x[2 * i], q.x, p));
        d = __fmaf_rn(q.y, q.y, __fmaf_rn(q.x, q.x, d));
    }
    return make_float2(p, d);
}

// (P, D) of given packed codes.
__device__ __forceinline__ float2 moments(const float (&x)[16], const uint32_t (&c)[2]) {
    float p = 0.f, d = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 q = e2m1x2_value(static_cast<__nv_fp4x2_storage_t>(c[i / 4] >> (8 * (i % 4))));
        p = __fmaf_rn(x[2 * i + 1], q.y, __fmaf_rn(x[2 * i], q.x, p));
        d = __fmaf_rn(q.y, q.y, __fmaf_rn(q.x, q.x, d));
    }
    return make_float2(p, d);
}

__device__ __forceinline__ void store(const Args& a, int64_t t, float amax, int bits, const uint32_t (&c)[2]) {
    const bool zero = amax == 0.f;
    *reinterpret_cast<uint2*>(a.codes + t * 8) = zero ? make_uint2(0u, 0u) : make_uint2(c[0], c[1]);
    a.scales[t] = static_cast<uint8_t>(zero ? 0 : bits);
}

__global__ void __launch_bounds__(THREADS) ls_refit(Args a) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x;
    float x[16];
    load<16>(a.x + t * 16, x);
    const float amax = local_amax<16>(x);
    float s = __fmul_rn(amax, 1.f / 6.f);
    uint32_t c[2];
    #pragma unroll
    for (int round = 0; round < 3; ++round) {
        const float2 pd = fit(x, __frcp_rn(s), c);
        s = __fdiv_rn(pd.x, pd.y);
    }
    const int bits = e4m3_bits(__fmul_rn(s, a.rg));
    evaluate<16>(x, __fmul_rn(e4m3_value(bits), a.g), c);
    store(a, t, amax, bits, c);
}

// Morse-4d (thread_per_group's search over offsets[0..3]), then the least-squares microscale of the winning codes in
// E4M3 as a fifth candidate, which wins only with a strictly lower error.
__global__ void __launch_bounds__(THREADS) ls_extra(Args a) {
    const int64_t t = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x;
    float x[16];
    load<16>(a.x + t * 16, x);
    const float amax = local_amax<16>(x);
    const int base = base_bits(amax, a.unit);
    float best = __int_as_float(0x7F800000);
    int bits = 0;
    uint32_t c[2] = {};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int b = candidate(base, j);
        uint32_t cj[2];
        const float error = evaluate<16>(x, __fmul_rn(e4m3_value(b), a.g), cj);
        if (error < best) {
            best = error;
            bits = b;
            c[0] = cj[0];
            c[1] = cj[1];
        }
    }
    const float2 pd = moments(x, c);
    const int fifth = e4m3_bits(__fmul_rn(__fdiv_rn(pd.x, pd.y), a.rg));
    uint32_t c5[2];
    if (evaluate<16>(x, __fmul_rn(e4m3_value(fifth), a.g), c5) < best) {
        bits = fifth;
        c[0] = c5[0];
        c[1] = c5[1];
    }
    store(a, t, amax, bits, c);
}

// Descending sort in registers: Green's 60-comparator, 10-layer network.
__device__ __forceinline__ void sort16(float (&v)[16]) {
    constexpr int8_t net[60][2] = {
        {0, 13}, {1, 12}, {2, 15}, {3, 14}, {4, 8}, {5, 6}, {7, 11}, {9, 10},
        {0, 5}, {1, 7}, {2, 9}, {3, 4}, {6, 13}, {8, 14}, {10, 15}, {11, 12},
        {0, 1}, {2, 3}, {4, 5}, {6, 8}, {7, 9}, {10, 11}, {12, 13}, {14, 15},
        {0, 2}, {1, 3}, {4, 10}, {5, 11}, {6, 7}, {8, 9}, {12, 14}, {13, 15},
        {1, 2}, {3, 12}, {4, 6}, {5, 7}, {8, 10}, {9, 11}, {13, 14},
        {1, 4}, {2, 6}, {5, 8}, {7, 10}, {9, 13}, {11, 14},
        {2, 4}, {3, 6}, {9, 12}, {11, 13},
        {3, 5}, {6, 8}, {7, 9}, {10, 12},
        {3, 4}, {5, 6}, {7, 8}, {9, 10}, {11, 12},
        {6, 7}, {8, 9}};
    #pragma unroll
    for (int k = 0; k < 60; ++k) {
        const float hi = fmaxf(v[net[k][0]], v[net[k][1]]);
        v[net[k][1]] = fminf(v[net[k][0]], v[net[k][1]]);
        v[net[k][0]] = hi;
    }
}

// Per boundary list j (midpoint m_j = .25 .75 1.25 1.75 2.5 3.5 5): key multiplier 105 / m_j, the code rise dL_j and
// dD_j = (L_j + dL_j)^2 - L_j^2 = 2 m_j dL_j when s falls past |x| / m_j.
__constant__ float4 SWEEP[7] = {{420.f, .5f, .25f, 0.f}, {140.f, .5f, .75f, 0.f}, {84.f, .5f, 1.25f, 0.f},
                                {60.f, .5f, 1.75f, 0.f}, {42.f, 1.f, 5.f, 0.f}, {30.f, 1.f, 7.f, 0.f},
                                {21.f, 2.f, 20.f, 0.f}};

// Descending sort of the 7 list heads: a 16-comparator, 6-layer network.
__device__ __forceinline__ void sort7(float (&v)[7]) {
    constexpr int8_t net[16][2] = {{0, 6}, {2, 3}, {4, 5}, {0, 2}, {1, 4}, {3, 6}, {0, 1}, {2, 5},
                                   {3, 4}, {1, 2}, {4, 6}, {2, 3}, {4, 5}, {1, 2}, {3, 4}, {5, 6}};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float hi = fmaxf(v[net[k][0]], v[net[k][1]]);
        v[net[k][1]] = fminf(v[net[k][0]], v[net[k][1]]);
        v[net[k][0]] = hi;
    }
}

// Exact least-squares microscale (continuous_optimum) by the incremental boundary sweep, one thread per group. Code i
// rises a level each time s falls past a boundary |x_i| / m_j. With the magnitudes sorted descending each list
// (|x_i| / m_j)_i is sorted, and a 7-way merge visits all boundaries from the largest down, updating P and D by one
// table entry each and keeping the state with the largest P^2 / D, compared without division (P^2 D_best >= P_best^2 D:
// the later, smaller scale wins ties, as torch's first argmax over ascending scales). Keys |x_i| 105 / m_j are exact
// (at most 15 significant bits), so the low byte of each FP32 key holds its element p (bits 3-7) and list j (bits
// 0-2). The 7 list heads stay sorted in registers: the merge's next boundary is h[0], and the list's next key is
// inserted by 12 min/max. The sorted magnitudes live in shared memory (thread-private columns, conflict-free) as
// (m_p, m_p+1) pairs. Tied boundaries are crossed one at a time (every intermediate code vector is feasible, so the
// optimum is unchanged). The tag packing needs BF16 inputs (8-bit significands); FP32 inputs (such as rotated values)
// would need the element and list in separate registers, so these times are a lower bound for that case.
//
// BRACKET restricts the sweep to scales that can hold the optimum: s <= amax / 3.5, since if every code is at most 3,
// the doubled codes at s / 2 give the same values and the nearest codes there are no worse; and
// s >= (amax - sqrt(E0)) / 6, since below it clipping amax alone costs more than E0,
// the error of the starting codes at their own least-squares scale. It starts from the codes just below amax / 3.5
// (E2M1 codes of |x| * 3.5 / amax with ties pushed up) and stops at the lower bound: a data-dependent sweep length.
//
// EACH (ls_e4m3) keeps the best E4M3 value instead of the best real one. In every interval the codes are fixed and the
// error is the parabola E(s) = energy - 2 s P + s^2 D, so the interval's best E4M3 value is one of the two around P / D
// clamped into the interval; E scores both (exact inside the interval, an upper bound of the true error outside it).
// Its bracket uses E0 = the starting interval's best candidate score, an error some E4M3 value reaches.
template<bool BRACKET, bool NEIGHBOR, bool STATS, bool EACH = false>
__device__ __forceinline__ void sweep(const Args& a, uint8_t* steps) {
    static_assert(BRACKET || !EACH, "EACH needs the bracket's energy");
    constexpr float KEY[7] = {420.f, 140.f, 84.f, 60.f, 42.f, 30.f, 21.f};
    __shared__ float4 table[8];
    __shared__ float2 pairs[16][THREADS];
    if (threadIdx.x < 7) table[threadIdx.x] = SWEEP[threadIdx.x];
    __syncthreads();
    const int64_t t = static_cast<int64_t>(blockIdx.x) * THREADS + threadIdx.x;
    float x[16], m[16];
    load<16>(a.x + t * 16, x);
    #pragma unroll
    for (int i = 0; i < 16; ++i) m[i] = fabsf(x[i]);
    sort16(m);
    const float amax = m[0];
    #pragma unroll
    for (int i = 0; i < 16; ++i) pairs[i][threadIdx.x] = make_float2(m[i], i < 15 ? m[i + 1] : 0.f);

    float h[7];  // list heads: FP32 views of tagged keys, sorted descending; 0 once a list is exhausted
    float p = 0.f, d = 0.f, pb = 0.f, db = 1.f, qb = 0.f, lowest = 0.f, energy = 0.f;
    float eb = __int_as_float(0x7F800000);  // EACH: the lowest candidate score so far and its E4M3 bits
    int bb = 1;
    // EACH: score the E4M3 values around P / D clamped into the interval between boundary keys low and high.
    const auto consider = [&](float low, float high) {
        const float v = fminf(fmaxf(__fmul_rn(p, rcp_approx(d)), __fmul_rn(low, 1.f / 105.f)), __fmul_rn(high, 1.f / 105.f));
        const float s = __fmul_rn(v, a.rg);
        const int nearest = e4m3_bits(s);
        const int lo = max(nearest - (e4m3_value(nearest) > s), 1);
        const int hi = min(lo + (e4m3_value(lo) < s), 126);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int b = k ? hi : lo;
            const float u = __fmul_rn(e4m3_value(b), a.g);
            const float e = __fmaf_rn(u, __fmaf_rn(u, d, -2.f * p), energy);
            if (e < eb) {
                eb = e;
                bb = b;
            }
        }
    };
    if constexpr (BRACKET) {
        const float w = __fmul_rn(3.5f * (1.f + 0x1p-20f), rcp_approx(amax));
        uint32_t c[2] = {0u, 0u};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_fp4x2_storage_t b = __nv_cvt_float2_to_fp4x2(
                make_float2(__fmul_rn(m[2 * i], w), __fmul_rn(m[2 * i + 1], w)), __NV_E2M1, cudaRoundNearest);
            c[i / 4] |= static_cast<uint32_t>(b) << (8 * (i % 4));
            const float2 q = e2m1x2_value(b);
            p = __fmaf_rn(m[2 * i + 1], q.y, __fmaf_rn(m[2 * i], q.x, p));
            d = __fmaf_rn(q.y, q.y, __fmaf_rn(q.x, q.x, d));
            energy = __fmaf_rn(m[2 * i + 1], m[2 * i + 1], __fmaf_rn(m[2 * i], m[2 * i], energy));
        }
        // List j has crossed elements 0 .. n_j - 1, n_j = #{i : level_i > j} (nibble counts; levels stay <= 6).
        #pragma unroll
        for (int j = 0; j < 7; ++j) {
            const uint32_t add = (7u - j) * 0x11111111u;
            const int n = j == 6 ? 0 : __popc((c[0] + add) & 0x88888888u) + __popc((c[1] + add) & 0x88888888u);
            const float v = j == 6 ? m[0] : pairs[min(n, 15)][threadIdx.x].x;
            h[j] = n < 16 ? __uint_as_float(__float_as_uint(__fmul_rn(v, KEY[j])) | static_cast<uint32_t>(n << 3 | j)) : 0.f;
        }
        sort7(h);
        pb = p;
        db = d;
        qb = __fmul_rn(p, p);
        if constexpr (EACH) consider(h[0], __fmul_rn(30.f, amax));  // the starting interval ends at amax / 3.5
        // Key of (amax - sqrt(E0)) / 6, E0 with slack (2**-12 of the energy) far above FP32 rounding; E0 <= 16 amax^2 / 49
        // (no code error exceeds half a step at amax / 3.5), so the bound stays positive and stops before exhausted lists.
        // Approximate division and square root: their errors (~2**-22) are far inside the slack.
        float root;
        const float e0 = EACH ? __fmaf_rn(energy, 0x1p-12f, eb)
                              : fmaxf(__fsub_rn(__fmul_rn(energy, 1.f + 0x1p-12f), __fmul_rn(qb, rcp_approx(db))), 0.f);
        asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(e0));
        // All-zero (or non-finite) groups stop at once (their output is zeroed by store()).
        lowest = amax > 0.f ? __fmul_rn(17.5f, __fsub_rn(amax, root)) : __int_as_float(0x7F800000);
        // EACH's E0 has no such proof of staying below amax^2: a positive floor still stops before exhausted lists.
        if constexpr (EACH) lowest = fmaxf(lowest, 0x1p-126f);
    } else {
        #pragma unroll
        for (int j = 0; j < 7; ++j) h[j] = __uint_as_float(__float_as_uint(__fmul_rn(m[0], KEY[j])) | static_cast<uint32_t>(j));
    }
    int count = 0;
    // One merge step: cross the boundary h[0], insert its list's next key, keep the best state.
    const auto cross = [&](bool guard) {
        const uint32_t top = __float_as_uint(h[0]);
        const float2 v = pairs[(top >> 3) & 15][threadIdx.x];
        const float4 e = table[top & 7];
        p = __fmaf_rn(v.x, e.y, p);
        d = __fadd_rn(d, e.z);
        const uint32_t tag = (top & 0xFFu) + 8u;
        const float key = __uint_as_float(__float_as_uint(__fmul_rn(v.y, e.x)) | tag);
        const float next = guard && tag >= 128u ? 0.f : key;
        h[0] = fmaxf(h[1], next);
        #pragma unroll
        for (int k = 1; k < 6; ++k) h[k] = fmaxf(h[k + 1], fminf(h[k], next));
        h[6] = fminf(h[6], next);
        if constexpr (EACH) {
            consider(h[0], __uint_as_float(top));
        } else {
            const float q = __fmul_rn(p, p);
            if (__fmul_rn(q, db) >= __fmul_rn(qb, d)) {
                pb = p;
                db = d;
                qb = q;
            }
        }
        if constexpr (STATS) ++count;
    };
    if constexpr (BRACKET) {
        // No step cap or exhausted-list guard: an exhausted list's head (0 times its key, tag only) and zero elements'
        // keys are denormals below the positive bound, so the sweep stops before reaching them.
        while (h[0] >= lowest) cross(false);
    } else {
        #pragma unroll 4
        for (int step = 0; step < 112; ++step) cross(true);
    }
    const float s = __fmul_rn(__fdiv_rn(pb, db), a.rg);
    int bits;
    uint32_t c[2];
    if constexpr (EACH) {
        bits = bb;
        evaluate<16>(x, __fmul_rn(e4m3_value(bits), a.g), c);
    } else if constexpr (NEIGHBOR) {
        // E4M3 neighbors (subnormals included): the nearest value, one step down if above s; one step up unless exact.
        const int nearest = e4m3_bits(s);
        const int lo = max(nearest - (e4m3_value(nearest) > s), 1);
        const int hi = min(lo + (e4m3_value(lo) < s), 126);
        uint32_t ch[2];
        const float below = evaluate<16>(x, __fmul_rn(e4m3_value(lo), a.g), c);
        const bool up = evaluate<16>(x, __fmul_rn(e4m3_value(hi), a.g), ch) < below;
        bits = up ? hi : lo;
        c[0] = up ? ch[0] : c[0];
        c[1] = up ? ch[1] : c[1];
    } else {
        bits = e4m3_bits(s);
        evaluate<16>(x, __fmul_rn(e4m3_value(bits), a.g), c);
    }
    store(a, t, amax, bits, c);
    if constexpr (STATS) steps[t] = static_cast<uint8_t>(count);
}

__global__ void __launch_bounds__(THREADS) ls_exact_full(Args a) { sweep<false, false, false>(a, nullptr); }
__global__ void __launch_bounds__(THREADS) ls_exact(Args a) { sweep<true, false, false>(a, nullptr); }
__global__ void __launch_bounds__(THREADS) ls_neighbor(Args a) { sweep<true, true, false>(a, nullptr); }
__global__ void __launch_bounds__(THREADS) ls_e4m3(Args a) { sweep<true, false, false, true>(a, nullptr); }
// ls_exact with the number of merge steps per group (only for --dump).
__global__ void __launch_bounds__(THREADS) ls_exact_steps(Args a, uint8_t* steps) { sweep<true, false, true>(a, steps); }

// ------------------------------------------------------------------------------------------
// Input, tensor amax and comparison (outside timing)
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned long long mix(unsigned long long z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// Standard Gaussian BF16 pairs by Box-Muller from a seeded counter hash.
__global__ void fill(uint32_t* x, int64_t pairs, unsigned long long seed) {
    const unsigned long long key = mix(seed + 0x9E3779B97F4A7C15ull);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < pairs; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const unsigned long long h = mix(key ^ static_cast<unsigned long long>(i));
        const float u1 = static_cast<float>((h >> 40) + 1) * 0x1p-24f, u2 = static_cast<float>(h & 0xFFFFFFu) * 0x1p-24f;
        const float r = sqrtf(-2.f * logf(u1));
        float sine, cosine;
        sincospif(2.f * u2, &sine, &cosine);
        x[i] = __bfloat16_as_ushort(__float2bfloat16_rn(r * cosine))
             | static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(r * sine))) << 16;
    }
}

__global__ void tensor_amax(const uint32_t* x, int64_t words, unsigned* result) {
    unsigned m = 0u;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        m = max(m, max((x[i] << 16) & 0x7FFF0000u, x[i] & 0x7FFF0000u));
    m = __reduce_max_sync(FULL, m);
    if (threadIdx.x % 32 == 0) atomicMax(result, m);
}

__global__ void count_mismatches(const uint8_t* a, const uint8_t* b, int64_t n, unsigned long long* count) {
    unsigned local = 0u;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
        local += a[i] != b[i];
    local = __reduce_add_sync(FULL, local);
    if (threadIdx.x % 32 == 0 && local) atomicAdd(count, static_cast<unsigned long long>(local));
}

// ------------------------------------------------------------------------------------------
// Host
// ------------------------------------------------------------------------------------------
struct Options {
    long long M = 32768, K = 8192;
    int iters = 100, warmup = 10, flush = 1;
    unsigned long long seed = 0;
    std::vector<int> sets[MAX_CANDIDATES + 1];
    std::string dump;
};

struct Lab {
    Options o;
    int64_t groups = 0;
    int sms = 0;
    Args ref{}, test{};
    void* flush = nullptr;
    size_t flush_bytes = 0;
    unsigned long long* count = nullptr;
    cudaEvent_t start{}, stop{};
    double bytes = 0;
};

struct Timing {
    float median, min;
};

[[noreturn]] void usage(const char* message) {
    fprintf(stderr, "%s\nusage: lab --M rows --K cols [--iters 100] [--warmup 10] [--seed 0] [--flush 1] "
                    "[--offsets n:o1,...,on ...] [--dump DIR] (n in 1 to 9; K %% 16 == 0, M * K / 16 %% 256 == 0)\n",
            message);
    exit(2);
}

Options parse(int argc, char** argv) {
    Options o;
    o.sets[1] = {0};
    o.sets[2] = {0, 4};
    o.sets[3] = {0, 4, 5};
    o.sets[4] = {-1, 0, 4, 5};
    o.sets[5] = {-1, 0, 1, 4, 5};
    o.sets[6] = {-1, 0, 1, 3, 4, 5};
    o.sets[7] = {-1, 0, 1, 3, 4, 5, 6};
    o.sets[8] = {-2, -1, 0, 1, 3, 4, 5, 6};
    o.sets[9] = {-2, -1, 0, 1, 2, 3, 4, 5, 6};
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) usage("missing value");
        const std::string key = argv[i];
        const char* value = argv[i + 1];
        if (key == "--M") o.M = atoll(value);
        else if (key == "--K") o.K = atoll(value);
        else if (key == "--iters") o.iters = atoi(value);
        else if (key == "--warmup") o.warmup = atoi(value);
        else if (key == "--seed") o.seed = strtoull(value, nullptr, 10);
        else if (key == "--flush") o.flush = atoi(value);
        else if (key == "--dump") o.dump = value;
        else if (key == "--offsets") {
            char* end;
            const long n = strtol(value, &end, 10);
            if (*end != ':' || std::find(std::begin(COUNTS), std::end(COUNTS), n) == std::end(COUNTS)) usage("bad --offsets count");
            std::vector<int> set;
            for (const char* p = end + 1;; p = end + 1) {
                const long v = strtol(p, &end, 10);
                if (end == p || v < -126 || v > 126 || (*end && *end != ',')) usage("bad --offsets value");
                set.push_back(static_cast<int>(v));
                if (!*end) break;
            }
            if (static_cast<long>(set.size()) != n) usage("--offsets needs exactly n values");
            o.sets[n] = set;
        } else usage("unknown argument");
    }
    if (o.M <= 0 || o.K <= 0 || o.K % 16 || (o.M * o.K / 16) % THREADS || o.iters < 1 || o.warmup < 0) usage("bad shape or counts");
    return o;
}

// Median and minimum over iters launches after warmup; the L2 is overwritten before each timed launch (--flush 1).
template<typename Launch>
Timing measure(Lab& lab, Launch launch) {
    for (int i = 0; i < lab.o.warmup; ++i) launch();
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    std::vector<float> ms(lab.o.iters);
    for (int i = 0; i < lab.o.iters; ++i) {
        if (lab.flush) CHECK(cudaMemsetAsync(lab.flush, i & 255, lab.flush_bytes));
        CHECK(cudaEventRecord(lab.start));
        launch();
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(lab.stop));
        CHECK(cudaEventSynchronize(lab.stop));
        CHECK(cudaEventElapsedTime(&ms[i], lab.start, lab.stop));
    }
    std::sort(ms.begin(), ms.end());
    const int h = lab.o.iters / 2;
    return {lab.o.iters % 2 ? ms[h] : .5f * (ms[h - 1] + ms[h]), ms[0]};
}

unsigned long long mismatches(Lab& lab, const uint8_t* a, const uint8_t* b, int64_t n) {
    CHECK(cudaMemset(lab.count, 0, sizeof(unsigned long long)));
    count_mismatches<<<lab.sms * 8, THREADS>>>(a, b, n, lab.count);
    CHECK(cudaGetLastError());
    unsigned long long result;
    CHECK(cudaMemcpy(&result, lab.count, sizeof(result), cudaMemcpyDeviceToHost));
    return result;
}

template<int N>
void launch(int layout, const Args& a, int64_t groups) {
    const auto blocks = [groups](int lanes) { return static_cast<unsigned>(groups * lanes / THREADS); };
    switch (layout) {
        case 0: thread_per_group<N><<<blocks(1), THREADS>>>(a); break;
        case 1: lanes2<N><<<blocks(2), THREADS>>>(a); break;
        case 2: lanes4<N><<<blocks(4), THREADS>>>(a); break;
        case 3: lanes16<N><<<blocks(16), THREADS>>>(a); break;
        default: lane_per_candidate<N><<<blocks(8), THREADS>>>(a); break;
    }
}

template<int N>
void run(Lab& lab) {
    const std::vector<int>& set = lab.o.sets[N];
    CHECK(cudaMemcpyToSymbol(offsets, set.data(), N * sizeof(int)));
    std::string text;
    for (size_t i = 0; i < set.size(); ++i) text += (i ? "," : "") + std::to_string(set[i]);
    for (int layout = 0; layout < 5; ++layout) {
        const Args& a = layout == 0 ? lab.ref : lab.test;
        CHECK(cudaMemset(a.codes, 0xFF, lab.groups * 8));
        CHECK(cudaMemset(a.scales, 0xFF, lab.groups));
        const Timing t = measure(lab, [&] { launch<N>(layout, a, lab.groups); });
        const unsigned long long codes = layout ? mismatches(lab, lab.ref.codes, a.codes, lab.groups * 8) : 0;
        const unsigned long long scales = layout ? mismatches(lab, lab.ref.scales, a.scales, lab.groups) : 0;
        printf("{\"layout\":\"%s\",\"n\":%d,\"offsets\":[%s],\"M\":%lld,\"K\":%lld,\"median_ms\":%.6f,\"min_ms\":%.6f,"
               "\"effective_GBps\":%.3f,\"code_byte_mismatches_vs_A\":%llu,\"scale_byte_mismatches_vs_A\":%llu}\n",
               LAYOUTS[layout], N, text.c_str(), lab.o.M, lab.o.K, t.median, t.min, lab.bytes / (t.median * 1e6), codes, scales);
        fflush(stdout);
    }
}

const char* const LS[] = {"ls_refit", "ls_extra", "ls_exact_full", "ls_exact", "ls_neighbor", "ls_e4m3",
                          "ls_exact_steps"};
constexpr int LS_CANDIDATES[] = {1, 5, 1, 1, 2, 1, 1};  // E4M3 microscales whose codes and error (or codes) are formed
constexpr int MORSE_4D[] = {-1, 0, 4, 5};

void launch_ls(int variant, const Args& a, int64_t groups, uint8_t* steps = nullptr) {
    const unsigned blocks = static_cast<unsigned>(groups / THREADS);
    switch (variant) {
        case 0: ls_refit<<<blocks, THREADS>>>(a); break;
        case 1: ls_extra<<<blocks, THREADS>>>(a); break;
        case 2: ls_exact_full<<<blocks, THREADS>>>(a); break;
        case 3: ls_exact<<<blocks, THREADS>>>(a); break;
        case 4: ls_neighbor<<<blocks, THREADS>>>(a); break;
        case 5: ls_e4m3<<<blocks, THREADS>>>(a); break;
        default: ls_exact_steps<<<blocks, THREADS>>>(a, steps); break;
    }
}

// The least-squares kernels, timed like the layouts; ls_exact_full writes A's buffers so ls_exact can be compared.
void run_ls(Lab& lab) {
    CHECK(cudaMemcpyToSymbol(offsets, MORSE_4D, sizeof(MORSE_4D)));  // ls_extra's first four candidates
    for (int variant = 0; variant < 6; ++variant) {
        const Args& a = variant == 2 ? lab.ref : lab.test;
        CHECK(cudaMemset(a.codes, 0xFF, lab.groups * 8));
        CHECK(cudaMemset(a.scales, 0xFF, lab.groups));
        const Timing t = measure(lab, [&] { launch_ls(variant, a, lab.groups); });
        printf("{\"layout\":\"%s\",\"n\":%d,\"M\":%lld,\"K\":%lld,\"median_ms\":%.6f,\"min_ms\":%.6f,\"effective_GBps\":%.3f",
               LS[variant], LS_CANDIDATES[variant], lab.o.M, lab.o.K, t.median, t.min, lab.bytes / (t.median * 1e6));
        if (variant == 3)
            printf(",\"code_byte_mismatches_vs_ls_exact_full\":%llu,\"scale_byte_mismatches_vs_ls_exact_full\":%llu",
                   mismatches(lab, lab.ref.codes, a.codes, lab.groups * 8), mismatches(lab, lab.ref.scales, a.scales, lab.groups));
        printf("}\n");
        fflush(stdout);
    }
}

void write(const std::string& path, const void* device, size_t bytes) {
    std::vector<uint8_t> host(bytes);
    CHECK(cudaMemcpy(host.data(), device, bytes, cudaMemcpyDeviceToHost));
    FILE* f = fopen(path.c_str(), "wb");
    if (!f || fwrite(host.data(), 1, bytes, f) != bytes || fclose(f)) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        exit(1);
    }
}

// One launch of Morse-1d, Morse-4d and each least-squares kernel; raw input, codes, scales and step counts in o.dump.
void dump(Lab& lab, const uint16_t* x, uint8_t* steps) {
    const std::string dir = lab.o.dump + "/";
    write(dir + "x.bin", x, lab.groups * 32);
    const Args& a = lab.test;
    std::string names;
    const auto save = [&](const std::string& name) {
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        write(dir + name + ".codes", a.codes, lab.groups * 8);
        write(dir + name + ".scales", a.scales, lab.groups);
        names += (names.empty() ? "\"" : ",\"") + name + "\"";
    };
    const int one[] = {0};
    CHECK(cudaMemcpyToSymbol(offsets, one, sizeof(one)));
    launch<1>(0, a, lab.groups);
    save("morse_1d");
    CHECK(cudaMemcpyToSymbol(offsets, MORSE_4D, sizeof(MORSE_4D)));
    launch<4>(0, a, lab.groups);
    save("morse_4d");
    for (int variant = 0; variant < 7; ++variant) {
        launch_ls(variant, a, lab.groups, steps);
        save(LS[variant]);
    }
    write(dir + "steps.bin", steps, lab.groups);
    printf("{\"dump\":\"%s\",\"M\":%lld,\"K\":%lld,\"g\":%.9g,\"unit\":%.9g,\"kernels\":[%s]}\n", lab.o.dump.c_str(), lab.o.M,
           lab.o.K, a.g, a.unit, names.c_str());
}

int main(int argc, char** argv) {
    Lab lab;
    lab.o = parse(argc, argv);
    const Options& o = lab.o;
    const int64_t elements = o.M * o.K;
    lab.groups = elements / 16;
    int device, l2;
    CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, device));
    CHECK(cudaDeviceGetAttribute(&lab.sms, cudaDevAttrMultiProcessorCount, device));
    CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));

    uint16_t* x;
    uint8_t* out[4];
    unsigned* amax_bits;
    CHECK(cudaMalloc(&x, elements * 2));
    for (int i = 0; i < 4; ++i) CHECK(cudaMalloc(&out[i], i < 2 ? lab.groups * 8 : lab.groups));
    CHECK(cudaMalloc(&lab.count, sizeof(unsigned long long)));
    CHECK(cudaMalloc(&amax_bits, sizeof(unsigned)));
    CHECK(cudaMemset(amax_bits, 0, sizeof(unsigned)));
    if (o.flush) {
        lab.flush_bytes = 2 * static_cast<size_t>(l2);
        CHECK(cudaMalloc(&lab.flush, lab.flush_bytes));
    }
    CHECK(cudaEventCreate(&lab.start));
    CHECK(cudaEventCreate(&lab.stop));

    fill<<<lab.sms * 8, THREADS>>>(reinterpret_cast<uint32_t*>(x), elements / 2, o.seed);
    CHECK(cudaGetLastError());
    tensor_amax<<<lab.sms * 8, THREADS>>>(reinterpret_cast<const uint32_t*>(x), elements / 2, amax_bits);
    CHECK(cudaGetLastError());
    unsigned bits;
    CHECK(cudaMemcpy(&bits, amax_bits, sizeof(bits), cudaMemcpyDeviceToHost));
    float amax;
    memcpy(&amax, &bits, sizeof(amax));
    float g = amax > 0.f ? static_cast<float>(amax / (6.0 * 448.0)) : 1.f;
    if (!o.dump.empty()) {
        // 2**(e + 2) with g < 2**e: microscales <= 112 in units of g, so no candidate or optimum leaves E4M3's range.
        int e;
        frexp(g, &e);
        g = ldexpf(1.f, e + 2);
    }
    const float unit = static_cast<float>(1.0 / (6.0 * g)), rg = static_cast<float>(1.0 / g);
    lab.ref = {x, out[0], out[2], g, unit, rg};
    lab.test = {x, out[1], out[3], g, unit, rg};
    lab.bytes = elements * (2.0 + 1.0 / 2 + 1.0 / 16);
    if (!o.dump.empty()) {
        uint8_t* steps;
        CHECK(cudaMalloc(&steps, lab.groups));
        dump(lab, x, steps);
        CHECK(cudaFree(steps));
        return 0;
    }

    const Timing copied = measure(lab, [&] { copy<<<static_cast<unsigned>(lab.groups * 2 / THREADS), THREADS>>>(lab.test); });
    run<1>(lab);
    run<2>(lab);
    run<3>(lab);
    run<4>(lab);
    run<5>(lab);
    run<6>(lab);
    run<7>(lab);
    run<8>(lab);
    run<9>(lab);
    run_ls(lab);
    printf("{\"device\":\"%s\",\"sm_count\":%d,\"l2_bytes\":%d,\"M\":%lld,\"K\":%lld,\"tensor_amax\":%.9g,\"g\":%.9g,"
           "\"iters\":%d,\"warmup\":%d,\"l2_flush\":%d,\"copy_median_ms\":%.6f,\"copy_min_ms\":%.6f,\"copy_effective_GBps\":%.3f}\n",
           prop.name, lab.sms, l2, o.M, o.K, amax, g, o.iters, o.warmup, o.flush, copied.median, copied.min,
           lab.bytes / (copied.median * 1e6));

    CHECK(cudaEventDestroy(lab.start));
    CHECK(cudaEventDestroy(lab.stop));
    if (lab.flush) CHECK(cudaFree(lab.flush));
    for (uint8_t* p : out) CHECK(cudaFree(p));
    CHECK(cudaFree(lab.count));
    CHECK(cudaFree(amax_bits));
    CHECK(cudaFree(x));
    return 0;
}
