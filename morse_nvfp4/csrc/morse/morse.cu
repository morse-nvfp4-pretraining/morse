// Copyright (c) 2026. SPDX-License-Identifier: Apache-2.0
// Morse NVFP4 encoders (Blackwell tcgen05): Haar rotation in two 64-wide blocks, dithered unit 2**U,
// deterministic group rule (1d nearest, 2d Four Over Six's pair or 4d grid steps), power-of-two tensor shift, 1/c.
//
// Pair kernel (raw dY): a persistent warp-specialized kernel reads each 128x128 BF16 tile once by TMA (zero-filled
// beyond the valid extent, so unpadded inputs need no copy) and rotates it in both backward orientations with
// tcgen05 MMAs from the same shared-memory tile (K-major A for rows, MN-major A for the transposed orientation)
// into tensor memory. Epilogue warps read two natural 16-groups at a time via tcgen05.ld.32x32b.x32, stage codes
// directly without shift-register copies, and release TMEM before encoding the final pair.
// Single kernel (BF16): one orientation with all sixteen epilogue warps (two groups per warp, tiles in pairs), from
//   a BF16 matrix loaded by TMA (transposed: saved BF16 operands of a BF16 forward; rows: the forward encoder itself,
//   run with the identity, U = 0 and c = 1, i.e. the same rule alone).
// Requant kernel (saved native payload): a 768-thread kernel with a dedicated 4-warp decoder warpgroup that decodes
//   saved FP4 codes x E4M3 scales into FP16 shared memory asynchronously ahead of tcgen05 MMAs and the sixteen
//   epilogue warps.
//
// Output tiles are staged in shared memory and written by pipelined TMA bulk stores (wait_group.read 1). Each scale
// is stored as E4M3 under its writing warp's own power-of-two shift, directly in the final swizzled position, with
// one shift byte per warp and tile; the last CTA turns the global maximum into the tensor's shift k and tensor scale
// 2**(k+U)/c, and a light in-place pass moves every scale from its warp's shift to k. Natural column order:
// stored = block @ transform.

#include <cstdint>
#include <stdexcept>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "../quartet2/utils.cuh"

namespace morse {

constexpr int STAGES = 4;
constexpr int EPILOGUE_WARPS = 16;               // four per tensor-memory lane quadrant
constexpr int FIRST_EPILOGUE_WARP = 4;           // control warpgroup: 0 producer, 1 MMA, 2 store issuer, 3 idle
constexpr int THREADS = 32 * (FIRST_EPILOGUE_WARP + EPILOGUE_WARPS);
// Requantize kernel: 4 control (32 regs) + 4 decoder (48 regs) + 16 epilogue (96 regs) = 59,392 <= 61,440 (768 * 80).
constexpr int R2_DEC_WARPS = 4;
constexpr int R2_THREADS = 32 * (FIRST_EPILOGUE_WARP + R2_DEC_WARPS + EPILOGUE_WARPS);
// Registers per thread after redistribution (launch: 96 each): the control warpgroup gives its
// surplus to the epilogue warpgroups, 128 * 32 + 512 * 112 = 640 * 96.
constexpr int CONTROL_REGISTERS = 32;
constexpr int EPILOGUE_REGISTERS = 112;
constexpr int R2_DECODER_REGISTERS = 48;
constexpr int R2_EPILOGUE_REGISTERS = 96;
constexpr int TILE_BYTES = 128 * 128 * 2;
constexpr int ROT_BYTES = 2 * 64 * 64 * 2;       // two 64x64 diagonal Haar blocks (16 KB)
constexpr int CODE_TILE = 128 * 64;              // one orientation's codes for one tile
constexpr int SCALE_TILE = 1024;                 // one orientation's scale bytes for one tile
constexpr int STAGING = 2 * (CODE_TILE + SCALE_TILE);   // pair kernel: both orientations; single kernel: a tile pair
constexpr int STAGING_BUFFERS = 3;
constexpr int SMEM_BYTES = ROT_BYTES + STAGES * TILE_BYTES + STAGING_BUFFERS * STAGING + 1024;
constexpr uint32_t TMEM_COLUMNS = 512;           // two buffers x (rows 128 + transposed 128) or two tile pairs
constexpr int SLOTS = 256;                       // per-CTA maxima per orientation (>= SM count)
constexpr int WORKSPACE_SLOTS_BYTES = 2 * SLOTS * 4;
// Workspace: per-CTA maxima [2][SLOTS], then a completion counter (zero between launches) and the
// two power-of-two shifts, then the per-warp exponent bytes.
constexpr int WORKSPACE_HEADER_BYTES = WORKSPACE_SLOTS_BYTES + 64;

// Single/requantize shared-memory staging geometry (compact 16 KB rotation frees SMEM for 3 staging buffers).
constexpr int A_STAGES = 4;                      // BF16 single MMA operand tiles
constexpr int S_A_STAGES = 3;                    // PAYLOAD requantize decoded FP16 operand tiles
constexpr int S_RAW_STAGES = 4;                  // PAYLOAD requantize raw code+scale tiles
constexpr int RAW_BYTES = 128 * 64 + 1024;
constexpr int SINGLE_STAGING_BUFFERS = 3;
constexpr int SINGLE_SMEM_BF16_BYTES = ROT_BYTES + A_STAGES * TILE_BYTES + SINGLE_STAGING_BUFFERS * STAGING + 1024;
constexpr int SINGLE_SMEM_PAYLOAD_BYTES =
    ROT_BYTES + S_A_STAGES * TILE_BYTES + SINGLE_STAGING_BUFFERS * STAGING + S_RAW_STAGES * RAW_BYTES + 1024;

enum Rule : int { RULE_1D = 0, RULE_2D = 1, RULE_4D = 2 };
enum Source : int { PAYLOAD = 0, BF16 = 1 };

// ------------------------------------------------------------------------------------------
// PTX helpers
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

// Spin on a phase; a protocol bug traps (seconds) instead of hanging the job.
__device__ __forceinline__ void mbar_wait(uint64_t* bar, unsigned parity) {
    for (unsigned tries = 0;; ++tries) {
        unsigned done;
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(smem_u32(bar)), "r"(parity) : "memory");
        if (done) return;
        if (tries == (1u << 28)) __trap();
    }
}

// The same on precomputed shared-window addresses (barriers in an array are 8 bytes apart).
__device__ __forceinline__ void mbar_wait_at(uint32_t bar, unsigned parity) {
    for (unsigned tries = 0;; ++tries) {
        unsigned done;
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
                     : "=r"(done) : "r"(bar), "r"(parity) : "memory");
        if (done) return;
        if (tries == (1u << 28)) __trap();
    }
}

__device__ __forceinline__ void mbar_arrive_at(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}

__device__ __forceinline__ void st_shared_v4(uint32_t address, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(address), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

__device__ __forceinline__ void st_shared_b32(uint32_t address, uint32_t v) {
    asm volatile("st.shared.b32 [%0], %1;" :: "r"(address), "r"(v) : "memory");
}

__device__ __forceinline__ void st_shared_b8(uint32_t address, uint32_t v) {
    asm volatile("st.shared.b8 [%0], %1;" :: "r"(address), "r"(v) : "memory");
}

__device__ __forceinline__ void st_shared_b16(uint32_t address, uint32_t v) {
    asm volatile("st.shared.b16 [%0], %1;" :: "r"(address), "h"(static_cast<unsigned short>(v)) : "memory");
}

__device__ __forceinline__ uint4 ld_shared_v4(uint32_t address) {
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(address) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_shared_b16(uint32_t address) {
    unsigned short v;
    asm volatile("ld.shared.b16 %0, [%1];" : "=h"(v) : "r"(address) : "memory");
    return v;
}

__device__ __forceinline__ void ring_next(int& slot, unsigned& phase, int size) {
    if (++slot == size) {
        slot = 0;
        phase ^= 1u;
    }
}

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, uint64_t* bar, int c0, int c1) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void bulk_load(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, const void* src, int c0, int c1) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                 :: "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(smem_u32(src)) : "memory");
}

__device__ __forceinline__ void bulk_store(void* dst, const void* src, unsigned bytes) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(smem_u32(src)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read_0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read_1() { asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_all() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void proxy_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }

// Register redistribution, executed at the top of each warpgroup role's branch (all warps of a
// warpgroup execute the same instruction; code after the branches runs under the smaller limit).
__device__ __forceinline__ void control_registers() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(CONTROL_REGISTERS));
}
__device__ __forceinline__ void epilogue_registers() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(EPILOGUE_REGISTERS));
}
__device__ __forceinline__ void r2_decoder_registers() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(R2_DECODER_REGISTERS));
}
__device__ __forceinline__ void r2_epilogue_registers() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(R2_EPILOGUE_REGISTERS));
}

// Shared-memory matrix descriptor: 128-byte swizzle, SM100 version bits; offsets in bytes.
__device__ __forceinline__ uint64_t sdesc(uint32_t address, uint32_t lbo, uint32_t sbo) {
    return static_cast<uint64_t>((address & 0x3FFFFu) >> 4) | (static_cast<uint64_t>(lbo >> 4) << 16)
         | (static_cast<uint64_t>(sbo >> 4) << 32) | (1ull << 46) | (2ull << 61);
}

// Instruction descriptor for kind::f16 with BF16 (or FP16) inputs and FP32 accumulation.
__host__ __device__ constexpr uint32_t idesc(int M, int N, bool a_mn, bool fp16 = false) {
    return (1u << 4) | ((fp16 ? 0u : 1u) << 7) | ((fp16 ? 0u : 1u) << 10) | ((a_mn ? 1u : 0u) << 15)
         | (static_cast<uint32_t>(N >> 3) << 17) | (static_cast<uint32_t>(M >> 4) << 24);
}

__device__ __forceinline__ void umma(uint32_t d, uint64_t a, uint64_t b, uint32_t id, uint32_t accumulate) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %4, 0;\n"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}"
                 :: "r"(d), "l"(a), "l"(b), "r"(id), "r"(accumulate));
}

__device__ __forceinline__ void umma_commit(uint64_t* bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void tmem_ld16(uint32_t taddr, uint32_t (&r)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
                 : "r"(taddr));
}

__device__ __forceinline__ void tmem_ld32(uint32_t taddr, uint32_t (&r0)[16], uint32_t (&r1)[16]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];"
        : "=r"(r0[0]), "=r"(r0[1]), "=r"(r0[2]), "=r"(r0[3]), "=r"(r0[4]), "=r"(r0[5]), "=r"(r0[6]), "=r"(r0[7]),
          "=r"(r0[8]), "=r"(r0[9]), "=r"(r0[10]), "=r"(r0[11]), "=r"(r0[12]), "=r"(r0[13]), "=r"(r0[14]), "=r"(r0[15]),
          "=r"(r1[0]), "=r"(r1[1]), "=r"(r1[2]), "=r"(r1[3]), "=r"(r1[4]), "=r"(r1[5]), "=r"(r1[6]), "=r"(r1[7]),
          "=r"(r1[8]), "=r"(r1[9]), "=r"(r1[10]), "=r"(r1[11]), "=r"(r1[12]), "=r"(r1[13]), "=r"(r1[14]), "=r"(r1[15])
        : "r"(taddr));
}

__device__ __forceinline__ void tmem_wait_all() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }

// Orders later uses of loaded registers after the preceding wait (volatile asm keeps program order).
__device__ __forceinline__ void reg_fence(uint32_t (&r)[16]) {
    asm volatile(""
                 : "+r"(r[0]), "+r"(r[1]), "+r"(r[2]), "+r"(r[3]), "+r"(r[4]), "+r"(r[5]), "+r"(r[6]), "+r"(r[7]),
                   "+r"(r[8]), "+r"(r[9]), "+r"(r[10]), "+r"(r[11]), "+r"(r[12]), "+r"(r[13]), "+r"(r[14]), "+r"(r[15]));
}

// Rotation block pair (two 64-wide Haar blocks stored compactly back-to-back in 16 KB SMEM: block 0 at r, block 1 at
// r + 8192). Output columns 64h..64h+63 of a tile take input columns 64h..64h+63 only (four K=16 MMAs of N=64 each).
template<bool A_MN, bool FP16>
__device__ __forceinline__ void rotate_tile_compact(uint32_t d, uint32_t a, uint32_t r) {
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int h = kk / 4, k4 = kk % 4;
        const uint64_t bd = sdesc(r + 8192 * h + 32 * k4, 16, 1024);
        const uint64_t ad = A_MN ? sdesc(a + 2048 * kk, 16384, 1024) : sdesc(a + 16384 * h + 32 * k4, 16, 1024);
        umma(d + 64 * h, ad, bd, idesc(128, 64, A_MN, FP16), k4);
    }
}

// ------------------------------------------------------------------------------------------
// Encoder: one natural 16-group per thread.
// ------------------------------------------------------------------------------------------
struct Enc {
    uint2 bits;
    float scale;   // units of base: 3-bit mantissa, unbounded exponent
};

__device__ __forceinline__ float rcp_approx(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Round to 3 mantissa bits, ties away from zero (all inputs are positive).
__device__ __forceinline__ float m3_round(float v) {
    return __uint_as_float((__float_as_uint(v) + 0x80000u) & 0xFFF00000u);
}

// The grid step `offset` steps from a 3-bit-mantissa scale (exponent and mantissa form one integer).
// Scales here are at least 2**-125, so no step leaves the normal range.
__device__ __forceinline__ float grid_step(float scale, int offset) {
    return __uint_as_float(__float_as_uint(scale) + (static_cast<unsigned>(offset) << 20));
}

// E2M1 codes of eight scaled pairs from two four-wide conversions: stochastic rounding with only each element's
// top random bit set adds exactly half a code step before truncation (round to nearest, ties away from zero).
// Operand order {x3, x2, x1, x0} puts x0 in the lowest nibble; bits 8, 31, 0, 23 are the operands' top random bits.
__device__ __forceinline__ uint32_t pack_e2m1(float2 a, float2 b, float2 c, float2 d) {
    uint32_t word;
    asm("{\n.reg .b16 lo, hi;\n"
        "cvt.rs.satfinite.e2m1x4.f32 lo, {%4, %3, %2, %1}, %9;\n"
        "cvt.rs.satfinite.e2m1x4.f32 hi, {%8, %7, %6, %5}, %9;\n"
        "mov.b32 %0, {lo, hi};\n}"
        : "=r"(word) : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y), "f"(c.x), "f"(c.y), "f"(d.x), "f"(d.y), "r"(0x80800101u));
    return word;
}

__device__ __forceinline__ uint2 pack_group(const float (&x)[16], float factor) {
    const float2 f = make_float2(factor, factor);
    float2 y[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = __fmul2_rn(make_float2(x[2 * i], x[2 * i + 1]), f);
    return make_uint2(pack_e2m1(y[0], y[1], y[2], y[3]), pack_e2m1(y[4], y[5], y[6], y[7]));
}

__device__ __forceinline__ void decode_codes(uint32_t word, uint32_t (&q)[4]) {
    asm("{\n.reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n}"
        : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(word));
}

// Squared distances in units of the reference (six) step for every candidate, in packed FP16: x' = x / (six * base)
// rounded to FP16 once per group, distance x' - (s_c / six) q_c, per-candidate sums compared in FP16. The reference
// is evaluated first (reusing its scaled values); ties go to the candidate that comes first in the rule's order.
template<int NC, int REF>
__device__ __forceinline__ Enc evaluate(const float (&x)[16], const float (&scale)[NC], const float (&factor)[NC],
                                        const float (&ratio)[NC]) {
    float2 y[8];
    const float2 fr = make_float2(factor[REF], factor[REF]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = __fmul2_rn(make_float2(x[2 * i], x[2 * i + 1]), fr);
    __half2 xh[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) xh[i] = __float22half2_rn(y[i]);
    Enc out;
    __half best = __float2half(0.f);
    #pragma unroll
    for (int k = 0; k < NC; ++k) {
        const int c = k == 0 ? REF : (k <= REF ? k - 1 : k);
        if (k != 0) {
            const float2 f = make_float2(factor[c], factor[c]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) y[i] = __fmul2_rn(make_float2(x[2 * i], x[2 * i + 1]), f);
        }
        const uint2 bits = make_uint2(pack_e2m1(y[0], y[1], y[2], y[3]), pack_e2m1(y[4], y[5], y[6], y[7]));
        uint32_t q[8];
        decode_codes(bits.x, *reinterpret_cast<uint32_t(*)[4]>(q));
        decode_codes(bits.y, *reinterpret_cast<uint32_t(*)[4]>(q + 4));
        const __half2 minus_ratio = __float2half2_rn(-ratio[c]);
        __half2 sum = __float2half2_rn(0.f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 d = __hfma2(*reinterpret_cast<const __half2*>(&q[i]), minus_ratio, xh[i]);
            sum = __hfma2(d, d, sum);
        }
        const __half error = __hadd(__low2half(sum), __high2half(sum));
        if (k == 0 || (c < REF ? __hle(error, best) : __hlt(error, best))) {
            best = error;
            out.bits = bits;
            out.scale = scale[c];
        }
    }
    return out;
}

// Largest magnitude (floored at 2**-120, which keeps every scale and reciprocal finite for all-zero
// groups) as a depth-three tree of three-input maxima.
__device__ __forceinline__ float group_amax(const float (&x)[16]) {
    float a[6];
    #pragma unroll
    for (int i = 0; i < 5; ++i) a[i] = fmaxf(fmaxf(fabsf(x[3 * i]), fabsf(x[3 * i + 1])), fabsf(x[3 * i + 2]));
    a[5] = fmaxf(fabsf(x[15]), 0x1p-120f);
    return fmaxf(fmaxf(fmaxf(a[0], a[1]), a[2]), fmaxf(fmaxf(a[3], a[4]), a[5]));
}

// Candidates in order (2d: six, four; 4d: grid steps -1, 0, +4, +5 from six);
// the first smallest squared error wins. UNIT_DITHER=true specializes the bit-exact U=0 (base=1, inv_base=1) case.
template<int R, bool UNIT_DITHER = false>
__device__ __forceinline__ Enc encode(const float (&x)[16], float base, float inv_base) {
    const float amax = group_amax(x);
    const float unit = UNIT_DITHER ? amax : amax * inv_base;
    const float six = m3_round(unit * (1.f / 6.f));
    if constexpr (R == RULE_1D) {
        return Enc{pack_group(x, rcp_approx(UNIT_DITHER ? six : six * base)), six};
    } else {
        constexpr int NC = R == RULE_2D ? 2 : 4;
        constexpr int REF = R == RULE_2D ? 0 : 1;   // the candidate whose scale is six
        float scale[NC], factor[NC], ratio[NC];
        if constexpr (R == RULE_2D) {
            scale[0] = six;
            scale[1] = m3_round(unit) * .25f;
        } else {
            constexpr int offsets[4] = {-1, 0, 4, 5};
            #pragma unroll
            for (int c = 0; c < NC; ++c) scale[c] = grid_step(six, offsets[c]);
        }
        #pragma unroll
        for (int c = 0; c < NC; ++c) factor[c] = rcp_approx(UNIT_DITHER ? scale[c] : scale[c] * base);
        #pragma unroll
        for (int c = 0; c < NC; ++c) ratio[c] = c == REF ? 1.f : (UNIT_DITHER ? scale[c] : scale[c] * base) * factor[REF];
        return evaluate<NC, REF>(x, scale, factor, ratio);
    }
}

// Power-of-two shift k that fits the largest chosen scale (float bits) into E4M3: max * 2**-k <= 448.
__device__ __forceinline__ int fit_shift(unsigned top) {
    const int raw = top == 0u ? 0 : static_cast<int>((top >> 23) & 255u) - 135 + (((top >> 20) & 7u) == 7u ? 1 : 0);
    return max(-126, min(126, raw));
}

__device__ __forceinline__ float pow2(int e) {   // e in [-126, 127]
    return __uint_as_float(static_cast<uint32_t>(127 + e) << 23);
}

// Two scales as E4M3 relative to the writing warp's shift (exact for 3-bit mantissas in range).
__device__ __forceinline__ uint32_t e4m3x2(float lo, float hi) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void dense_tile_range(int tiles, int& begin, int& count) {
    const int c = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x), q = tiles / grid, r = tiles % grid;
    begin = c * q + min(c, r);
    count = q + (c < r ? 1 : 0);
}

__device__ __forceinline__ void dense_next_tile(int& bm, int& bn, int tiles_n) {
    if (++bn == tiles_n) {
        bn = 0;
        ++bm;
    }
}

__device__ __forceinline__ unsigned warp_max(unsigned v) {
    return __reduce_max_sync(0xFFFFFFFFu, v);
}

__device__ __forceinline__ float lane_max(float v) {
    #pragma unroll
    for (int mask = 1; mask <= 16; mask *= 2) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
    return v;
}

// After every CTA has published its maxima: the last CTA to finish turns the global maximum of each
// requested orientation into the power-of-two shift k (largest chosen scale * 2**-k fits E4M3) and the
// tensor scale 2**k * base/c, then resets the counter for the next launch on this stream.
__device__ __forceinline__ void finish_grid(uint8_t* workspace, int mask, float unit0, float unit1, float* tensor_scale0,
                                            float* tensor_scale1) {
    __shared__ unsigned last;
    unsigned* slots = reinterpret_cast<unsigned*>(workspace);
    unsigned* counter = reinterpret_cast<unsigned*>(workspace + WORKSPACE_SLOTS_BYTES);
    int* shifts = reinterpret_cast<int*>(workspace + WORKSPACE_SLOTS_BYTES + 4);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(counter, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < 64) {
        const int o = threadIdx.x / 32, lane = threadIdx.x % 32;
        if ((mask >> o) & 1) {
            unsigned m = 0u;
            for (int j = lane; j < static_cast<int>(gridDim.x); j += 32) m = max(m, *reinterpret_cast<volatile unsigned*>(slots + o * SLOTS + j));
            m = __reduce_max_sync(0xFFFFFFFFu, m);
            if (lane == 0) {
                const int k = fit_shift(m);
                shifts[o] = k;
                *(o == 0 ? tensor_scale0 : tensor_scale1) = (o == 0 ? unit0 : unit1) * __uint_as_float(static_cast<uint32_t>(127 + k) << 23);
            }
        }
    }
    if (threadIdx.x == 0) *counter = 0u;
}

// ------------------------------------------------------------------------------------------
// Pair kernel: raw dY in both backward orientations from one read.
// ------------------------------------------------------------------------------------------
struct PairParams {
    uint8_t* scales[2];          // final swizzled scale arrays; this kernel writes relative bytes
    uint8_t* refs[2];            // per output tile, kTile half and quadrant: 128 + the writing warp's shift
    uint8_t* workspace;          // per-CTA maxima, completion counter, shifts
    float* tensor_scale[2];
    float base[2], inv_base[2], unit[2];
    int M, N;                    // padded extents
};

template<int R>
__global__ __launch_bounds__(THREADS, 1) void pair_kernel(const PairParams p, const __grid_constant__ CUtensorMap x_map,
                                                          const __grid_constant__ CUtensorMap kt_map,
                                                          const __grid_constant__ CUtensorMap y0_map,
                                                          const __grid_constant__ CUtensorMap y1_map) {
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    uint8_t* rotation = smem;
    uint8_t* stages = smem + ROT_BYTES;
    uint8_t* staging = stages + STAGES * TILE_BYTES;   // [buffer][orientation] codes (SW64), then [buffer][orientation] scales
    uint8_t* staging_scales = staging + 2 * STAGING_BUFFERS * CODE_TILE;
    __shared__ uint64_t full[STAGES], empty[STAGES], tfull[2], tempty[2], staged[STAGING_BUFFERS], released[STAGING_BUFFERS], loaded;
    __shared__ uint32_t tmem_slot;
    __shared__ unsigned cta_max[2];
    __shared__ alignas(16) uint8_t refs_stage[STAGING_BUFFERS][2][16];   // shift bytes: [buffer][orientation][4h + q]

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tiles_m = p.M / 128, tiles_n = p.N / 128;
    int begin, count;
    dense_tile_range(tiles_m * tiles_n, begin, count);
    if (threadIdx.x < 2) cta_max[threadIdx.x] = 0u;
    if (warp == 1) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(&tmem_slot)), "r"(TMEM_COLUMNS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], 1);
        }
        for (int b = 0; b < 2; ++b) {
            mbar_init(&tfull[b], 1);
            mbar_init(&tempty[b], EPILOGUE_WARPS);
        }
        for (int b = 0; b < STAGING_BUFFERS; ++b) {
            mbar_init(&staged[b], EPILOGUE_WARPS);
            mbar_init(&released[b], 1);
        }
        mbar_init(&loaded, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
    const uint32_t tmem = tmem_slot;

    if (warp < FIRST_EPILOGUE_WARP) {
        control_registers();
        if (warp == 2) {
            // Store issuer: pipelined TMA stores (wait_group.read 1 releases previous buffer).
            if (lane == 0) {
                int bm = begin / tiles_n, bn = begin % tiles_n, sb = 0, prev_sb = -1;
                unsigned phase = 0u;
                const uint32_t staged_at = smem_u32(&staged[0]), released_at = smem_u32(&released[0]);
                for (int i = 0; i < count; ++i, dense_next_tile(bm, bn, tiles_n), ring_next(sb, phase, STAGING_BUFFERS)) {
                    mbar_wait_at(staged_at + 8 * sb, phase);
                    tma_store_2d(&y0_map, staging + (2 * sb) * CODE_TILE, 64 * bn, 128 * bm);
                    tma_store_2d(&y1_map, staging + (2 * sb + 1) * CODE_TILE, 64 * bm, 128 * bn);
                    const int64_t tile0 = static_cast<int64_t>(bm) * tiles_n + bn;
                    const int64_t tile1 = static_cast<int64_t>(bn) * tiles_m + bm;
                    bulk_store(p.scales[0] + tile0 * 1024, staging_scales + (2 * sb) * SCALE_TILE, SCALE_TILE);
                    bulk_store(p.refs[0] + 16 * tile0, &refs_stage[sb][0][0], 16);
                    bulk_store(p.scales[1] + tile1 * 1024, staging_scales + (2 * sb + 1) * SCALE_TILE, SCALE_TILE);
                    bulk_store(p.refs[1] + 16 * tile1, &refs_stage[sb][1][0], 16);
                    bulk_commit();
                    if (prev_sb >= 0) {
                        bulk_wait_read_1();
                        mbar_arrive_at(released_at + 8 * prev_sb);
                    }
                    prev_sb = sb;
                }
                bulk_wait_all();
            }
        } else if (warp == 0) {
            if (lane == 0) {
                mbar_expect_tx(&loaded, ROT_BYTES);
                tma_load_2d(rotation, &kt_map, &loaded, 0, 0);
                tma_load_2d(rotation + 8192, &kt_map, &loaded, 64, 64);
                int bm = begin / tiles_n, bn = begin % tiles_n;
                for (int i = 0; i < count; ++i, dense_next_tile(bm, bn, tiles_n)) {
                    const int s = i % STAGES;
                    mbar_wait(&empty[s], ((i / STAGES) & 1) ^ 1);
                    uint8_t* stage = stages + s * TILE_BYTES;
                    mbar_expect_tx(&full[s], TILE_BYTES);
                    tma_load_2d(stage, &x_map, &full[s], 128 * bn, 128 * bm);
                    tma_load_2d(stage + 16384, &x_map, &full[s], 128 * bn + 64, 128 * bm);
                }
            }
        } else if (warp == 1) {
            if (lane == 0) {
                mbar_wait(&loaded, 0);
                const uint32_t r = smem_u32(rotation);
                for (int i = 0; i < count; ++i) {
                    const int s = i % STAGES, b = i & 1;
                    mbar_wait(&tempty[b], ((i >> 1) & 1) ^ 1);
                    mbar_wait(&full[s], (i / STAGES) & 1);
                    tc_fence_after();
                    const uint32_t a = smem_u32(stages + s * TILE_BYTES);
                    const uint32_t d = tmem + 256 * b;
                    rotate_tile_compact<false, false>(d, a, r);
                    rotate_tile_compact<true, false>(d + 128, a, r);
                    umma_commit(&empty[s]);
                    umma_commit(&tfull[b]);
                }
            }
        }
    } else {
        epilogue_registers();
        const int q = warp % 4, role = (warp - FIRST_EPILOGUE_WARP) / 4;
        const int o = role >> 1, h = role & 1, g0 = 4 * h;
        const int row_local = 32 * q + lane;
        const float base = o == 0 ? p.base[0] : p.base[1], inv_base = o == 0 ? p.inv_base[0] : p.inv_base[1];
        const uint32_t refs_at = smem_u32(&refs_stage[0][o][4 * h + q]);
        const uint32_t tfull_at = smem_u32(&tfull[0]), tempty_at = smem_u32(&tempty[0]);
        const uint32_t staged_at = smem_u32(&staged[0]), released_at = smem_u32(&released[0]);
        const int swizzle = (row_local >> 1) & 3;
        const uint32_t codes_at = smem_u32(staging) + o * CODE_TILE + 64 * row_local;
        const uint32_t chunk0 = 16 * ((2 * h) ^ swizzle), chunk1 = 16 * ((2 * h + 1) ^ swizzle);
        const uint32_t scales_at = smem_u32(staging_scales) + o * SCALE_TILE + 512 * h + 16 * lane + 4 * q;
        const uint32_t taddr0 = tmem + 128 * o + 16 * g0 + (static_cast<uint32_t>(32 * q) << 16);
        float local_max = 0.f;
        int sb = 0;
        unsigned sb_phase = 0u;
        for (int i = 0; i < count; ++i, ring_next(sb, sb_phase, STAGING_BUFFERS)) {
            const int b = i & 1;
            mbar_wait_at(tfull_at + 8 * b, (i >> 1) & 1);
            tc_fence_after();
            mbar_wait_at(released_at + 8 * sb, sb_phase ^ 1u);
            const uint32_t taddr = taddr0 + 256 * b;
            const uint32_t row = codes_at + 2 * CODE_TILE * sb;
            float scales[4];
            // Rolled 2-group loop with tmem_ld32 + direct code staging (zero codes[4] live regs, small L1I footprint).
            #pragma unroll 1
            for (int g = 0; g < 4; g += 2) {
                uint32_t raw0[16], raw1[16];
                tmem_ld32(taddr + 16 * g, raw0, raw1);
                tmem_wait_all();
                reg_fence(raw0);
                reg_fence(raw1);
                if (g == 2) {
                    tc_fence_before();
                    __syncwarp();
                    if (lane == 0) mbar_arrive_at(tempty_at + 8 * b);
                }
                float x0[16];
                #pragma unroll
                for (int k = 0; k < 16; ++k) x0[k] = __uint_as_float(raw0[k]);
                const Enc e0 = encode<R>(x0, base, inv_base);
                float x1[16];
                #pragma unroll
                for (int k = 0; k < 16; ++k) x1[k] = __uint_as_float(raw1[k]);
                const Enc e1 = encode<R>(x1, base, inv_base);
                st_shared_v4(row + (g == 0 ? chunk0 : chunk1), e0.bits.x, e0.bits.y, e1.bits.x, e1.bits.y);
                scales[0] = scales[2];
                scales[1] = scales[3];
                scales[2] = e0.scale;
                scales[3] = e1.scale;
                local_max = fmaxf(local_max, fmaxf(e0.scale, e1.scale));
            }
            const int shift = fit_shift(warp_max(max(max(__float_as_uint(scales[0]), __float_as_uint(scales[1])),
                                                     max(__float_as_uint(scales[2]), __float_as_uint(scales[3])))));
            const float factor = pow2(-shift);
            st_shared_b32(scales_at + 2 * SCALE_TILE * sb, e4m3x2(scales[0] * factor, scales[1] * factor)
                                                          | (e4m3x2(scales[2] * factor, scales[3] * factor) << 16));
            st_shared_b8(refs_at + 32 * sb, 128 + shift);
            proxy_fence();
            __syncwarp();
            if (lane == 0) mbar_arrive_at(staged_at + 8 * sb);
        }
        local_max = lane_max(local_max);
        if (lane == 0) atomicMax(&cta_max[o], __float_as_uint(local_max));
    }
    tc_fence_before();
    __syncthreads();
    if (warp == 1) {
        tc_fence_after();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem), "r"(TMEM_COLUMNS));
    }
    if (threadIdx.x < 2) {
        reinterpret_cast<unsigned*>(p.workspace)[threadIdx.x * SLOTS + blockIdx.x] = cta_max[threadIdx.x];
        __threadfence();
    }
    finish_grid(p.workspace, 3, p.unit[0], p.unit[1], p.tensor_scale[0], p.tensor_scale[1]);
}

// ------------------------------------------------------------------------------------------
// Single BF16 kernel: one orientation of a rows x cols BF16 input, sixteen epilogue warps.
// ------------------------------------------------------------------------------------------
struct SingleParams {
    uint8_t* scales;             // final swizzled scales of the output (E4M3 under warp shifts here)
    uint8_t* refs;               // per output tile, role and quadrant: 128 + the writing warp's shift
    uint8_t* workspace;          // per-CTA maxima (second orientation's slots), completion counter, shifts
    float* tensor_scale;
    float unit;
    const uint8_t* x_scales;     // PAYLOAD: swizzled E4M3 scales of the rows x cols/16 payload
    const float* x_tensor_scale;
    float base, inv_base;
    int rows, cols;
};

template<int R, bool T, bool UNIT_DITHER>
__global__ __launch_bounds__(THREADS, 1) void single_bf16_kernel(const SingleParams p, const __grid_constant__ CUtensorMap x_map,
                                                                 const __grid_constant__ CUtensorMap kt_map,
                                                                 const __grid_constant__ CUtensorMap y_map) {
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    uint8_t* rotation = smem;
    uint8_t* a_stages = smem + ROT_BYTES;
    uint8_t* staging = a_stages + A_STAGES * TILE_BYTES;
    __shared__ uint64_t a_full[A_STAGES], a_empty[A_STAGES];
    __shared__ uint64_t tfull[2], tempty[2], staged[SINGLE_STAGING_BUFFERS], released[SINGLE_STAGING_BUFFERS], loaded;
    __shared__ uint32_t tmem_slot;
    __shared__ unsigned cta_max;
    __shared__ alignas(16) uint8_t refs_stage[SINGLE_STAGING_BUFFERS][2][16];

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tiles_m = p.rows / 128, tiles_n = p.cols / 128;
    int begin, count;
    dense_tile_range(tiles_m * tiles_n, begin, count);
    if (threadIdx.x == 0) cta_max = 0u;
    if (warp == 1) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(&tmem_slot)), "r"(TMEM_COLUMNS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < A_STAGES; ++s) {
            mbar_init(&a_full[s], 1);
            mbar_init(&a_empty[s], 1);
        }
        for (int b = 0; b < 2; ++b) {
            mbar_init(&tfull[b], 1);
            mbar_init(&tempty[b], EPILOGUE_WARPS);
        }
        for (int b = 0; b < SINGLE_STAGING_BUFFERS; ++b) {
            mbar_init(&staged[b], EPILOGUE_WARPS);
            mbar_init(&released[b], 1);
        }
        mbar_init(&loaded, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
    const uint32_t tmem = tmem_slot;

    if (warp < FIRST_EPILOGUE_WARP) {
        control_registers();
        if (warp == 2) {
            if (lane == 0) {
                int bm = begin / tiles_n, bn = begin % tiles_n, sb = 0, prev_sb = -1;
                unsigned phase = 0u;
                const uint32_t staged_at = smem_u32(&staged[0]), released_at = smem_u32(&released[0]);
                for (int k = 0; k < count; k += 2, ring_next(sb, phase, SINGLE_STAGING_BUFFERS)) {
                    mbar_wait_at(staged_at + 8 * sb, phase);
                    uint8_t* buffer = staging + sb * STAGING;
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        if (k + u >= count) break;
                        const int row_block = T ? bn : bm, col_block = T ? bm : bn;
                        tma_store_2d(&y_map, buffer + u * CODE_TILE, 64 * col_block, 128 * row_block);
                        const int64_t tile_out = static_cast<int64_t>(row_block) * (T ? tiles_m : tiles_n) + col_block;
                        bulk_store(p.scales + tile_out * 1024, buffer + 2 * CODE_TILE + u * SCALE_TILE, SCALE_TILE);
                        bulk_store(p.refs + 16 * tile_out, &refs_stage[sb][u][0], 16);
                        dense_next_tile(bm, bn, tiles_n);
                    }
                    bulk_commit();
                    if (prev_sb >= 0) {
                        bulk_wait_read_1();
                        mbar_arrive_at(released_at + 8 * prev_sb);
                    }
                    prev_sb = sb;
                }
                bulk_wait_all();
            }
        } else if (warp == 0) {
            if (lane == 0) {
                mbar_expect_tx(&loaded, ROT_BYTES);
                tma_load_2d(rotation, &kt_map, &loaded, 0, 0);
                tma_load_2d(rotation + 8192, &kt_map, &loaded, 64, 64);
                int bm = begin / tiles_n, bn = begin % tiles_n, s = 0;
                unsigned phase = 0u;
                for (int k = 0; k < count; ++k, dense_next_tile(bm, bn, tiles_n), ring_next(s, phase, A_STAGES)) {
                    mbar_wait(&a_empty[s], phase ^ 1u);
                    uint8_t* stage = a_stages + s * TILE_BYTES;
                    mbar_expect_tx(&a_full[s], TILE_BYTES);
                    tma_load_2d(stage, &x_map, &a_full[s], 128 * bn, 128 * bm);
                    tma_load_2d(stage + 16384, &x_map, &a_full[s], 128 * bn + 64, 128 * bm);
                }
            }
        } else if (warp == 1) {
            if (lane == 0) {
                mbar_wait(&loaded, 0);
                const uint32_t r = smem_u32(rotation);
                int s = 0;
                unsigned phase = 0u;
                for (int k = 0; k < count; ++k, ring_next(s, phase, A_STAGES)) {
                    const int j = k >> 1, b = j & 1, u = k & 1;
                    if (u == 0) mbar_wait(&tempty[b], ((j >> 1) & 1) ^ 1);
                    mbar_wait(&a_full[s], phase);
                    tc_fence_after();
                    rotate_tile_compact<T, false>(tmem + 256 * b + 128 * u, smem_u32(a_stages + s * TILE_BYTES), r);
                    umma_commit(&a_empty[s]);
                    if (u == 1 || k + 1 == count) umma_commit(&tfull[b]);
                }
            }
        }
    } else {
        epilogue_registers();
        const int q = warp % 4, role = (warp - FIRST_EPILOGUE_WARP) / 4, g0 = 2 * role, h = role >> 1;
        const int row_local = 32 * q + lane;
        const float base = p.base, inv_base = p.inv_base;
        const uint32_t tfull_at = smem_u32(&tfull[0]), tempty_at = smem_u32(&tempty[0]);
        const uint32_t staged_at = smem_u32(&staged[0]), released_at = smem_u32(&released[0]);
        const uint32_t codes_at = smem_u32(staging) + 64 * row_local + 16 * (role ^ ((row_local >> 1) & 3));
        const uint32_t scales_at = smem_u32(staging) + 2 * CODE_TILE + 512 * h + 16 * lane + 4 * q + 2 * (role & 1);
        const uint32_t taddr0 = tmem + 16 * g0 + (static_cast<uint32_t>(32 * q) << 16);
        const uint32_t refs_at = smem_u32(&refs_stage[0][0][4 * role + q]);
        float local_max = 0.f;
        int sb = 0;
        unsigned sb_phase = 0u;
        for (int k = 0; k < count; k += 2, ring_next(sb, sb_phase, SINGLE_STAGING_BUFFERS)) {
            const int j = k >> 1, b = j & 1;
            const bool two = k + 1 < count;
            mbar_wait_at(tfull_at + 8 * b, (j >> 1) & 1);
            tc_fence_after();
            mbar_wait_at(released_at + 8 * sb, sb_phase ^ 1u);
            const uint32_t taddr = taddr0 + 256 * b;
            const uint32_t buffer = STAGING * sb;
            #pragma unroll 1
            for (int u = 0; u < 2; ++u) {
                if (u == 1 && !two) break;
                uint32_t raw0[16], raw1[16];
                tmem_ld32(taddr + 128 * u, raw0, raw1);
                tmem_wait_all();
                reg_fence(raw0);
                reg_fence(raw1);
                if (u == 1 || !two) {
                    tc_fence_before();
                    __syncwarp();
                    if (lane == 0) mbar_arrive_at(tempty_at + 8 * b);
                }
                float x0[16];
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) x0[kk] = __uint_as_float(raw0[kk]);
                const Enc e0 = encode<R, UNIT_DITHER>(x0, base, inv_base);
                float x1[16];
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) x1[kk] = __uint_as_float(raw1[kk]);
                const Enc e1 = encode<R, UNIT_DITHER>(x1, base, inv_base);
                local_max = fmaxf(local_max, fmaxf(e0.scale, e1.scale));
                const int shift = fit_shift(warp_max(max(__float_as_uint(e0.scale), __float_as_uint(e1.scale))));
                const float factor = pow2(-shift);
                st_shared_b16(scales_at + buffer + u * SCALE_TILE, e4m3x2(e0.scale * factor, e1.scale * factor));
                st_shared_v4(codes_at + buffer + u * CODE_TILE, e0.bits.x, e0.bits.y, e1.bits.x, e1.bits.y);
                st_shared_b8(refs_at + 32 * sb + 16 * u, 128 + shift);
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) mbar_arrive_at(staged_at + 8 * sb);
        }
        local_max = lane_max(local_max);
        if (lane == 0) atomicMax(&cta_max, __float_as_uint(local_max));
    }
    tc_fence_before();
    __syncthreads();
    if (warp == 1) {
        tc_fence_after();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem), "r"(TMEM_COLUMNS));
    }
    if (threadIdx.x == 0) {
        reinterpret_cast<unsigned*>(p.workspace)[SLOTS + blockIdx.x] = cta_max;
        __threadfence();
    }
    finish_grid(p.workspace, 2, 0.f, p.unit, nullptr, p.tensor_scale);
}

// ------------------------------------------------------------------------------------------
// Requantize kernel (PAYLOAD, transposed): dedicated 4-warp decoder warpgroup (768 threads).
// ------------------------------------------------------------------------------------------
template<int R>
__global__ __launch_bounds__(R2_THREADS, 1) void requant_kernel(const SingleParams p, const __grid_constant__ CUtensorMap x_map,
                                                                const __grid_constant__ CUtensorMap kt_map,
                                                                const __grid_constant__ CUtensorMap y_map) {
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    uint8_t* rotation = smem;
    uint8_t* a_stages = smem + ROT_BYTES;
    uint8_t* staging = a_stages + S_A_STAGES * TILE_BYTES;
    uint8_t* raw_stages = staging + SINGLE_STAGING_BUFFERS * STAGING;
    __shared__ uint64_t raw_full[S_RAW_STAGES], raw_empty[S_RAW_STAGES], a_full[S_A_STAGES], a_empty[S_A_STAGES];
    __shared__ uint64_t tfull[2], tempty[2], staged[SINGLE_STAGING_BUFFERS], released[SINGLE_STAGING_BUFFERS], loaded;
    __shared__ uint32_t tmem_slot;
    __shared__ unsigned cta_max;
    __shared__ alignas(16) uint8_t refs_stage[SINGLE_STAGING_BUFFERS][2][16];

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tiles_m = p.rows / 128, tiles_n = p.cols / 128;
    int begin, count;
    dense_tile_range(tiles_m * tiles_n, begin, count);
    if (threadIdx.x == 0) cta_max = 0u;
    if (warp == 1) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(&tmem_slot)), "r"(TMEM_COLUMNS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < S_RAW_STAGES; ++s) {
            mbar_init(&raw_full[s], 1);
            mbar_init(&raw_empty[s], R2_DEC_WARPS);
        }
        for (int s = 0; s < S_A_STAGES; ++s) {
            mbar_init(&a_full[s], R2_DEC_WARPS);
            mbar_init(&a_empty[s], 1);
        }
        for (int b = 0; b < 2; ++b) {
            mbar_init(&tfull[b], 1);
            mbar_init(&tempty[b], EPILOGUE_WARPS);
        }
        for (int b = 0; b < SINGLE_STAGING_BUFFERS; ++b) {
            mbar_init(&staged[b], EPILOGUE_WARPS);
            mbar_init(&released[b], 1);
        }
        mbar_init(&loaded, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
    const uint32_t tmem = tmem_slot;

    if (warp < FIRST_EPILOGUE_WARP) {
        control_registers();
        if (warp == 2) {
            if (lane == 0) {
                int bm = begin / tiles_n, bn = begin % tiles_n, sb = 0, prev_sb = -1;
                unsigned phase = 0u;
                const uint32_t staged_at = smem_u32(&staged[0]), released_at = smem_u32(&released[0]);
                for (int k = 0; k < count; k += 2, ring_next(sb, phase, SINGLE_STAGING_BUFFERS)) {
                    mbar_wait_at(staged_at + 8 * sb, phase);
                    uint8_t* buffer = staging + sb * STAGING;
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        if (k + u >= count) break;
                        tma_store_2d(&y_map, buffer + u * CODE_TILE, 64 * bm, 128 * bn);
                        const int64_t tile_out = static_cast<int64_t>(bn) * tiles_m + bm;
                        bulk_store(p.scales + tile_out * 1024, buffer + 2 * CODE_TILE + u * SCALE_TILE, SCALE_TILE);
                        bulk_store(p.refs + 16 * tile_out, &refs_stage[sb][u][0], 16);
                        dense_next_tile(bm, bn, tiles_n);
                    }
                    bulk_commit();
                    if (prev_sb >= 0) {
                        bulk_wait_read_1();
                        mbar_arrive_at(released_at + 8 * prev_sb);
                    }
                    prev_sb = sb;
                }
                bulk_wait_all();
            }
        } else if (warp == 0) {
            if (lane == 0) {
                mbar_expect_tx(&loaded, ROT_BYTES);
                tma_load_2d(rotation, &kt_map, &loaded, 0, 0);
                tma_load_2d(rotation + 8192, &kt_map, &loaded, 64, 64);
                int bm = begin / tiles_n, bn = begin % tiles_n, s = 0;
                unsigned phase = 0u;
                const int k_tiles = p.cols / 64;
                for (int k = 0; k < count; ++k, dense_next_tile(bm, bn, tiles_n), ring_next(s, phase, S_RAW_STAGES)) {
                    mbar_wait(&raw_empty[s], phase ^ 1u);
                    uint8_t* raw = raw_stages + s * RAW_BYTES;
                    mbar_expect_tx(&raw_full[s], RAW_BYTES);
                    tma_load_2d(raw, &x_map, &raw_full[s], 64 * bn, 128 * bm);
                    bulk_load(raw + 128 * 64, p.x_scales + (static_cast<int64_t>(bm) * k_tiles + 2 * bn) * 512, 1024, &raw_full[s]);
                }
            }
        } else if (warp == 1) {
            if (lane == 0) {
                mbar_wait(&loaded, 0);
                const uint32_t r = smem_u32(rotation);
                int s = 0;
                unsigned phase = 0u;
                for (int k = 0; k < count; ++k, ring_next(s, phase, S_A_STAGES)) {
                    const int j = k >> 1, b = j & 1, u = k & 1;
                    if (u == 0) mbar_wait(&tempty[b], ((j >> 1) & 1) ^ 1);
                    mbar_wait(&a_full[s], phase);
                    tc_fence_after();
                    rotate_tile_compact<true, true>(tmem + 256 * b + 128 * u, smem_u32(a_stages + s * TILE_BYTES), r);
                    umma_commit(&a_empty[s]);
                    if (u == 1 || k + 1 == count) umma_commit(&tfull[b]);
                }
            }
        }
    } else if (warp < FIRST_EPILOGUE_WARP + R2_DEC_WARPS) {
        r2_decoder_registers();
        const int t = threadIdx.x - 32 * FIRST_EPILOGUE_WARP;
        const int dr0 = t >> 2, dc = t & 3;
        const uint32_t raw_full_at = smem_u32(&raw_full[0]), raw_empty_at = smem_u32(&raw_empty[0]);
        const uint32_t a_full_at = smem_u32(&a_full[0]), a_empty_at = smem_u32(&a_empty[0]);
        const uint32_t raw_code_base = smem_u32(raw_stages) + 64 * dr0 + 16 * dc;
        const uint32_t raw_scale_v4_base = smem_u32(raw_stages) + 128 * 64 + 512 * (dc >> 1) + 16 * dr0;
        const uint32_t a_row_base = smem_u32(a_stages) + 16384 * (dc >> 1) + 128 * dr0;
        uint32_t a_chunk[4];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) a_chunk[kk] = 16 * ((4 * (dc & 1) + kk) ^ (dr0 & 7));
        const int sc_shift = (dc & 1) ? 16 : 0;
        int raw_slot = 0, a_slot = 0;
        unsigned raw_phase = 0u, a_phase = 0u;
        for (int k = 0; k < count; ++k, ring_next(raw_slot, raw_phase, S_RAW_STAGES), ring_next(a_slot, a_phase, S_A_STAGES)) {
            mbar_wait_at(raw_full_at + 8 * raw_slot, raw_phase);
            mbar_wait_at(a_empty_at + 8 * a_slot, a_phase ^ 1u);
            const uint32_t rbase = raw_code_base + RAW_BYTES * raw_slot;
            const uint32_t abase = a_row_base + TILE_BYTES * a_slot;
            const uint4 sc4 = ld_shared_v4(raw_scale_v4_base + RAW_BYTES * raw_slot);
            const uint32_t sc_words[4] = {sc4.x, sc4.y, sc4.z, sc4.w};
            #pragma unroll
            for (int pp = 0; pp < 4; ++pp) {
                const uint4 code16 = ld_shared_v4(rbase + 2048 * pp);
                const unsigned short scale2 = static_cast<unsigned short>(sc_words[pp] >> sc_shift);
                uint32_t s2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(s2) : "h"(scale2));
                const __half2 scales2 = *reinterpret_cast<const __half2*>(&s2);
                const __half2 sa2 = __low2half2(scales2), sb2 = __high2half2(scales2);
                const uint32_t words[4] = {code16.x, code16.y, code16.z, code16.w};
                const uint32_t a_at = abase + 4096 * pp;
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t hv[4];
                    decode_codes(words[kk], hv);
                    const __half2 scale = kk < 2 ? sa2 : sb2;
                    uint32_t ow[4];
                    #pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&hv[jj]), scale);
                        ow[jj] = *reinterpret_cast<const uint32_t*>(&v);
                    }
                    st_shared_v4(a_at + a_chunk[kk], ow[0], ow[1], ow[2], ow[3]);
                }
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) {
                mbar_arrive_at(a_full_at + 8 * a_slot);
                mbar_arrive_at(raw_empty_at + 8 * raw_slot);
            }
        }
    } else {
        r2_epilogue_registers();
        const int ew = warp - (FIRST_EPILOGUE_WARP + R2_DEC_WARPS);
        const int q = ew % 4, role = ew / 4, g0 = 2 * role, h = role >> 1;
        const int row_local = 32 * q + lane;
        float ts = *p.x_tensor_scale;
        ts = ts > 0.f ? ts : 1.f;
        const float base = p.base / ts;
        const float inv_base = p.inv_base * ts;
        const uint32_t tfull_at = smem_u32(&tfull[0]), tempty_at = smem_u32(&tempty[0]);
        const uint32_t staged_at = smem_u32(&staged[0]), released_at = smem_u32(&released[0]);
        const uint32_t codes_at = smem_u32(staging) + 64 * row_local + 16 * (role ^ ((row_local >> 1) & 3));
        const uint32_t scales_at = smem_u32(staging) + 2 * CODE_TILE + 512 * h + 16 * lane + 4 * q + 2 * (role & 1);
        const uint32_t taddr0 = tmem + 16 * g0 + (static_cast<uint32_t>(32 * q) << 16);
        const uint32_t refs_at = smem_u32(&refs_stage[0][0][4 * role + q]);
        float local_max = 0.f;
        int sb = 0;
        unsigned sb_phase = 0u;
        for (int k = 0; k < count; k += 2, ring_next(sb, sb_phase, SINGLE_STAGING_BUFFERS)) {
            const int j = k >> 1, b = j & 1;
            const bool two = k + 1 < count;
            mbar_wait_at(tfull_at + 8 * b, (j >> 1) & 1);
            tc_fence_after();
            mbar_wait_at(released_at + 8 * sb, sb_phase ^ 1u);
            const uint32_t taddr = taddr0 + 256 * b;
            const uint32_t buffer = STAGING * sb;
            #pragma unroll 1
            for (int u = 0; u < 2; ++u) {
                if (u == 1 && !two) break;
                uint32_t raw0[16], raw1[16];
                tmem_ld32(taddr + 128 * u, raw0, raw1);
                tmem_wait_all();
                reg_fence(raw0);
                reg_fence(raw1);
                if (u == 1 || !two) {
                    tc_fence_before();
                    __syncwarp();
                    if (lane == 0) mbar_arrive_at(tempty_at + 8 * b);
                }
                float x0[16];
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) x0[kk] = __uint_as_float(raw0[kk]);
                const Enc e0 = encode<R>(x0, base, inv_base);
                float x1[16];
                #pragma unroll
                for (int kk = 0; kk < 16; ++kk) x1[kk] = __uint_as_float(raw1[kk]);
                const Enc e1 = encode<R>(x1, base, inv_base);
                local_max = fmaxf(local_max, fmaxf(e0.scale, e1.scale));
                const int shift = fit_shift(warp_max(max(__float_as_uint(e0.scale), __float_as_uint(e1.scale))));
                const float factor = pow2(-shift);
                st_shared_b16(scales_at + buffer + u * SCALE_TILE, e4m3x2(e0.scale * factor, e1.scale * factor));
                st_shared_v4(codes_at + buffer + u * CODE_TILE, e0.bits.x, e0.bits.y, e1.bits.x, e1.bits.y);
                st_shared_b8(refs_at + 32 * sb + 16 * u, 128 + shift);
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) mbar_arrive_at(staged_at + 8 * sb);
        }
        local_max = lane_max(local_max);
        if (lane == 0) atomicMax(&cta_max, __float_as_uint(local_max));
    }
    tc_fence_before();
    __syncthreads();
    if (warp == 1) {
        tc_fence_after();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem), "r"(TMEM_COLUMNS));
    }
    if (threadIdx.x == 0) {
        reinterpret_cast<unsigned*>(p.workspace)[SLOTS + blockIdx.x] = cta_max;
        __threadfence();
    }
    finish_grid(p.workspace, 2, 0.f, p.unit, nullptr, p.tensor_scale);
}

// In place: E4M3 scales under each writing warp's shift -> E4M3 under the tensor's shift (computed by
// the producer's last CTA). Programmatic dependent launch: the launch overlaps the producer's tail.
struct ConvertParams {
    uint8_t* scales[2];
    const uint8_t* refs[2];      // [tile][16]: byte 4w + q = 128 + shift of warp slot w, quadrant q
    int warps_per_quadrant;      // 2 (four groups per warp) or 4 (two groups per warp)
    const int* shifts;           // [2]
    long count[2];               // scale bytes per orientation (multiple of 1024)
};

template<int WPQ>
__global__ __launch_bounds__(256) void convert_kernel(const ConvertParams p) {
    const int o = (p.count[0] == 0 ? 1 : 0) + static_cast<int>(blockIdx.y);
    const long count = o == 0 ? p.count[0] : p.count[1];
    if (count == 0) return;
    uint8_t* scales = o == 0 ? p.scales[0] : p.scales[1];
    const uint8_t* refs = o == 0 ? p.refs[0] : p.refs[1];
    cudaGridDependencySynchronize();
    const int k = p.shifts[o];
    const uint32_t target4 = (static_cast<uint32_t>(128 + k) & 0xFFu) * 0x01010101u;
    for (long index = 16 * (static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x); index < count;
         index += 16 * static_cast<long>(gridDim.x) * blockDim.x) {
        const long tile = index >> 10;
        const int half = static_cast<int>((index >> 9) & 1);
        if constexpr (WPQ == 2) {
            const uint32_t ref = *reinterpret_cast<const uint32_t*>(refs + 16 * tile + 4 * half);
            if (ref == target4) continue;
            uint4* data = reinterpret_cast<uint4*>(scales + index);
            const uint4 v = *data;
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            uint32_t out[4];
            #pragma unroll
            for (int v4 = 0; v4 < 4; ++v4) {
                const int d = min(0, static_cast<int>((ref >> (8 * v4)) & 0xFFu) - 128 - k);
                if (d == 0) {
                    out[v4] = words[v4];
                } else {
                    const uint32_t fh = d >= -14 ? static_cast<uint32_t>(d + 15) << 10 : (d >= -24 ? 1u << (d + 24) : 0u);
                    const uint32_t f2 = fh | (fh << 16);
                    uint32_t hv0, hv1;
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hv0) : "h"(static_cast<unsigned short>(words[v4])));
                    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hv1) : "h"(static_cast<unsigned short>(words[v4] >> 16)));
                    const __half2 sc0 = __hmul2(*reinterpret_cast<const __half2*>(&hv0), *reinterpret_cast<const __half2*>(&f2));
                    const __half2 sc1 = __hmul2(*reinterpret_cast<const __half2*>(&hv1), *reinterpret_cast<const __half2*>(&f2));
                    unsigned short r0, r1;
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r0) : "r"(*reinterpret_cast<const uint32_t*>(&sc0)));
                    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r1) : "r"(*reinterpret_cast<const uint32_t*>(&sc1)));
                    out[v4] = static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16);
                }
            }
            *data = make_uint4(out[0], out[1], out[2], out[3]);
        } else {
            const uint32_t ref_lo = *reinterpret_cast<const uint32_t*>(refs + 16 * tile + 8 * half);
            const uint32_t ref_hi = *reinterpret_cast<const uint32_t*>(refs + 16 * tile + 8 * half + 4);
            if (ref_lo == target4 && ref_hi == target4) continue;
            uint4* data = reinterpret_cast<uint4*>(scales + index);
            const uint4 v = *data;
            const uint32_t words[4] = {v.x, v.y, v.z, v.w};
            uint32_t out[4];
            #pragma unroll
            for (int v4 = 0; v4 < 4; ++v4) {
                uint32_t acc = 0u;
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const uint32_t ref = pair == 0 ? ref_lo : ref_hi;
                    const int d = min(0, static_cast<int>((ref >> (8 * v4)) & 0xFFu) - 128 - k);
                    const unsigned short in = static_cast<unsigned short>(words[v4] >> (16 * pair));
                    if (d == 0) {
                        acc |= static_cast<uint32_t>(in) << (16 * pair);
                    } else {
                        const uint32_t fh = d >= -14 ? static_cast<uint32_t>(d + 15) << 10 : (d >= -24 ? 1u << (d + 24) : 0u);
                        const uint32_t f2 = fh | (fh << 16);
                        uint32_t hv;
                        asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(hv) : "h"(in));
                        const __half2 scaled = __hmul2(*reinterpret_cast<const __half2*>(&hv), *reinterpret_cast<const __half2*>(&f2));
                        unsigned short r;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(*reinterpret_cast<const uint32_t*>(&scaled)));
                        acc |= static_cast<uint32_t>(r) << (16 * pair);
                    }
                }
                out[v4] = acc;
            }
            *data = make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
}

// ------------------------------------------------------------------------------------------
// Host side
// ------------------------------------------------------------------------------------------
constexpr int MAX_DEVICES = 64;

static int current_device() {
    int device;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= MAX_DEVICES) throw std::runtime_error("device ordinal out of range");
    return device;
}

static int multiprocessors() {
    static int sms[MAX_DEVICES] = {};
    const int device = current_device();
    if (sms[device] == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&sms[device], cudaDevAttrMultiProcessorCount, device));
        if (sms[device] > SLOTS) throw std::runtime_error("more SMs than maximum slots");
    }
    return sms[device];
}

// The dynamic shared-memory opt-in is a per-device attribute: set it once for each device a kernel runs on.
template<class Kernel>
static void opt_in(Kernel kernel, int bytes, uint64_t& configured) {
    const int device = current_device();
    if (!((configured >> device) & 1u)) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
        configured |= 1ull << device;
    }
}

template<int WPQ>
static void launch_convert_wpq(const ConvertParams& c, long most, cudaStream_t stream) {
    const long needed = (most / 16 + 255) / 256, limit = 4L * multiprocessors();
    const unsigned gy = static_cast<unsigned>((c.count[0] > 0 ? 1 : 0) + (c.count[1] > 0 ? 1 : 0));
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned>(needed < limit ? needed : limit), gy, 1);
    config.blockDim = dim3(256, 1, 1);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    config.attrs = attribute;
    config.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, convert_kernel<WPQ>, c));
}

static int grid_size(long tiles) {
    const int sms = multiprocessors();
    return tiles < sms ? static_cast<int>(tiles) : sms;
}

static CUtensorMap tensor_map(CUtensorMapDataType type, const void* ptr, uint64_t rows, uint64_t cols, uint64_t row_bytes,
                              uint32_t box_cols, uint32_t box_rows, CUtensorMapSwizzle swizzle) {
    CUtensorMap map{};
    const cuuint64_t size[2] = {cols, rows};
    const cuuint64_t stride[1] = {row_bytes};
    const cuuint32_t box[2] = {box_cols, box_rows};
    const cuuint32_t element_stride[2] = {1, 1};
    const CUresult result = cuTensorMapEncodeTiled(&map, type, 2, const_cast<void*>(ptr), size, stride, box, element_stride,
                                                   CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (result != CUDA_SUCCESS) throw std::runtime_error("cuTensorMapEncodeTiled failed");
    return map;
}

// BF16/FP16 matrix: 64-element x 128-row boxes, 128-byte swizzle (MMA operand layout); out of range reads are zero.
static CUtensorMap operand_map(const void* ptr, uint64_t rows, uint64_t cols, bool fp16 = false) {
    return tensor_map(fp16 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ptr, rows, cols, cols * 2, 64,
                      128, CU_TENSOR_MAP_SWIZZLE_128B);
}

// Compact rotation map: 64x64 boxes for the two diagonal Haar blocks (16 KB total instead of 32 KB).
static CUtensorMap rotation_map_64(const void* ptr, uint64_t rows, bool fp16 = false) {
    return tensor_map(fp16 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ptr, rows, 128, 128 * 2, 64,
                      64, CU_TENSOR_MAP_SWIZZLE_128B);
}

// Packed FP4 codes: 64-byte x 128-row boxes; loads unswizzled, stores from the 64-byte-swizzled staging tile.
static CUtensorMap codes_map(const void* ptr, uint64_t rows, uint64_t bytes_per_row, bool swizzled) {
    return tensor_map(CU_TENSOR_MAP_DATA_TYPE_UINT8, ptr, rows, bytes_per_row, bytes_per_row, 64, 128,
                      swizzled ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE);
}

template<int R>
static void launch_pair(const PairParams& p, const CUtensorMap& x_map, const CUtensorMap& kt_map, const CUtensorMap& y0_map,
                        const CUtensorMap& y1_map, cudaStream_t stream) {
    static uint64_t configured = 0;
    opt_in(pair_kernel<R>, SMEM_BYTES, configured);
    pair_kernel<R><<<grid_size(static_cast<long>(p.M / 128) * (p.N / 128)), THREADS, SMEM_BYTES, stream>>>(
        p, x_map, kt_map, y0_map, y1_map);
    CUDA_CHECK(cudaGetLastError());
}

template<int R, bool T, bool UNIT_DITHER>
static void launch_single_bf16(const SingleParams& p, const CUtensorMap& x_map, const CUtensorMap& kt_map,
                               const CUtensorMap& y_map, cudaStream_t stream) {
    static uint64_t configured = 0;
    opt_in(single_bf16_kernel<R, T, UNIT_DITHER>, SINGLE_SMEM_BF16_BYTES, configured);
    single_bf16_kernel<R, T, UNIT_DITHER><<<grid_size(static_cast<long>(p.rows / 128) * (p.cols / 128)), THREADS,
                                            SINGLE_SMEM_BF16_BYTES, stream>>>(p, x_map, kt_map, y_map);
    CUDA_CHECK(cudaGetLastError());
}

template<int R>
static void launch_requant(const SingleParams& p, const CUtensorMap& x_map, const CUtensorMap& kt_map,
                           const CUtensorMap& y_map, cudaStream_t stream) {
    static uint64_t configured = 0;
    opt_in(requant_kernel<R>, SINGLE_SMEM_PAYLOAD_BYTES, configured);
    requant_kernel<R><<<grid_size(static_cast<long>(p.rows / 128) * (p.cols / 128)), R2_THREADS,
                        SINGLE_SMEM_PAYLOAD_BYTES, stream>>>(p, x_map, kt_map, y_map);
    CUDA_CHECK(cudaGetLastError());
}

template<bool T, bool UNIT_DITHER>
static void dispatch_single_bf16(int rule, const SingleParams& p, const CUtensorMap& x_map, const CUtensorMap& kt_map,
                                 const CUtensorMap& y_map, cudaStream_t stream) {
    if (rule == RULE_1D) launch_single_bf16<RULE_1D, T, UNIT_DITHER>(p, x_map, kt_map, y_map, stream);
    else if (rule == RULE_2D) launch_single_bf16<RULE_2D, T, UNIT_DITHER>(p, x_map, kt_map, y_map, stream);
    else if (rule == RULE_4D) launch_single_bf16<RULE_4D, T, UNIT_DITHER>(p, x_map, kt_map, y_map, stream);
    else throw std::invalid_argument("unknown Morse rule");
}

static void dispatch_requant(int rule, const SingleParams& p, const CUtensorMap& x_map, const CUtensorMap& kt_map,
                             const CUtensorMap& y_map, cudaStream_t stream) {
    if (rule == RULE_1D) launch_requant<RULE_1D>(p, x_map, kt_map, y_map, stream);
    else if (rule == RULE_2D) launch_requant<RULE_2D>(p, x_map, kt_map, y_map, stream);
    else if (rule == RULE_4D) launch_requant<RULE_4D>(p, x_map, kt_map, y_map, stream);
    else throw std::invalid_argument("unknown Morse rule");
}

static void check_extents(int rows, int cols) {
    if (rows <= 0 || cols <= 0 || rows % 128 != 0 || cols % 128 != 0)
        throw std::invalid_argument("Morse encoding needs positive extents padded to multiples of 128");
}

}  // namespace morse

// Encode raw dY in both backward orientations (rows M x N, transposed N x M) from one read.
// x: contiguous BF16 rows_valid x cols_valid (cols_valid % 8 == 0); M, N: extents padded to 128, read as zeros beyond
// the valid ones. workspace (zeroed once, reused in stream order): header of WORKSPACE_HEADER_BYTES, then 16 shift bytes
// per output tile for each orientation.
void morse_pair(uint8_t* codes0, __nv_fp8_e4m3* scales0, float* tensor_scale0,
               uint8_t* codes1, __nv_fp8_e4m3* scales1, float* tensor_scale1, uint8_t* workspace,
               const nv_bfloat16* kt, const nv_bfloat16* x, int rows_valid, int cols_valid,
               float base0, float inv_base0, float unit0, float base1, float inv_base1, float unit1,
               int rule, int M, int N, cudaStream_t stream) {
    using namespace morse;
    check_extents(M, N);
    if (rows_valid <= 0 || rows_valid > M || cols_valid <= 0 || cols_valid > N || cols_valid % 8 != 0)
        throw std::invalid_argument("invalid valid extents");
    const long tiles = static_cast<long>(M / 128) * (N / 128);
    uint8_t* refs0 = workspace + WORKSPACE_HEADER_BYTES;
    uint8_t* refs1 = refs0 + 16 * tiles;
    PairParams p{{reinterpret_cast<uint8_t*>(scales0), reinterpret_cast<uint8_t*>(scales1)}, {refs0, refs1}, workspace,
                 {tensor_scale0, tensor_scale1}, {base0, base1}, {inv_base0, inv_base1}, {unit0, unit1}, M, N};
    const CUtensorMap x_map = operand_map(x, rows_valid, cols_valid), kt_map = rotation_map_64(kt, 128);
    const CUtensorMap y0_map = codes_map(codes0, M, N / 2, true), y1_map = codes_map(codes1, N, M / 2, true);
    if (rule == RULE_1D) launch_pair<RULE_1D>(p, x_map, kt_map, y0_map, y1_map, stream);
    else if (rule == RULE_2D) launch_pair<RULE_2D>(p, x_map, kt_map, y0_map, y1_map, stream);
    else if (rule == RULE_4D) launch_pair<RULE_4D>(p, x_map, kt_map, y0_map, y1_map, stream);
    else throw std::invalid_argument("unknown Morse rule");
    const long count = static_cast<long>(M) * N / 16;
    ConvertParams c{{reinterpret_cast<uint8_t*>(scales0), reinterpret_cast<uint8_t*>(scales1)}, {refs0, refs1}, 2,
                    reinterpret_cast<const int*>(workspace + WORKSPACE_SLOTS_BYTES + 4), {count, count}};
    launch_convert_wpq<2>(c, count, stream);
}

// Encode one orientation of a rows x cols input (padded extents; valid extents for BF16 sources):
// source 0 = saved native payload (codes x, scales xs, tensor scale xt; transposed only; kt is FP16),
// source 1 = BF16 matrix x (kt is BF16); transposed: output cols x rows, else rows x cols.
// workspace (zeroed once, reused in stream order): header, then 16 exponent bytes per output tile.
void morse_single(uint8_t* codes, __nv_fp8_e4m3* scales, float* tensor_scale, uint8_t* workspace, const void* kt,
                 const void* x, const __nv_fp8_e4m3* xs, const float* xt, int rows_valid, int cols_valid,
                 float base, float inv_base, float unit, int rule, int source, bool transposed, int rows, int cols,
                 cudaStream_t stream) {
    using namespace morse;
    check_extents(rows, cols);
    uint8_t* refs = workspace + WORKSPACE_HEADER_BYTES;
    SingleParams p{reinterpret_cast<uint8_t*>(scales), refs, workspace, tensor_scale, unit, reinterpret_cast<const uint8_t*>(xs),
                   xt, base, inv_base, rows, cols};
    const CUtensorMap y_map = transposed ? codes_map(codes, cols, rows / 2, true) : codes_map(codes, rows, cols / 2, true);
    if (source == PAYLOAD) {
        if (!transposed) throw std::invalid_argument("payload sources are requantized into the transposed orientation only");
        const CUtensorMap x_map = codes_map(x, rows, cols / 2, false), kt_map = rotation_map_64(kt, 128, true);
        dispatch_requant(rule, p, x_map, kt_map, y_map, stream);
    } else if (source == BF16) {
        if (rows_valid <= 0 || rows_valid > rows || cols_valid <= 0 || cols_valid > cols || cols_valid % 8 != 0)
            throw std::invalid_argument("invalid valid extents");
        const CUtensorMap x_map = operand_map(x, rows_valid, cols_valid), kt_map = rotation_map_64(kt, 128);
        if (transposed) dispatch_single_bf16<true, false>(rule, p, x_map, kt_map, y_map, stream);
        else if (base == 1.f && inv_base == 1.f) dispatch_single_bf16<false, true>(rule, p, x_map, kt_map, y_map, stream);
        else dispatch_single_bf16<false, false>(rule, p, x_map, kt_map, y_map, stream);
    } else {
        throw std::invalid_argument("unknown source");
    }
    const long count = static_cast<long>(rows) * cols / 16;
    ConvertParams c{{nullptr, reinterpret_cast<uint8_t*>(scales)}, {nullptr, refs}, 4,
                    reinterpret_cast<const int*>(workspace + WORKSPACE_SLOTS_BYTES + 4), {0, count}};
    launch_convert_wpq<4>(c, count, stream);
}
