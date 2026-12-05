// Copyright (c) 2026. SPDX-License-Identifier: Apache-2.0
// Morse NVFP4 encoders over row segments (the routed experts of a grouped GEMM) and a compact single-segment fast
// path for dense matrices: one launch for all segments.
//
// Segment e has rows_e valid rows (an expert's tokens or an expert's weight). It is padded with zero rows to a
// multiple of 128, so every 128x128 tile belongs to exactly one segment and no Haar window along the rows crosses a
// segment boundary. Each segment is its own tensor, as TE quantizes each expert: its own rotation, its own dither
// 2**U_e and its own power-of-two tensor shift. Outputs:
//   - rows orientation (groups along the columns): one padded-rows payload; segment e is rows
//     [128 block_start[e], 128 block_start[e + 1]) of its codes and of its swizzled scales;
//   - transposed orientation (groups along the rows): segment e's cols x padded_e payload, segments back to back;
//   - per segment: the tensor scale and the NVFP4 amax TE's GEMM takes for it.
// Per expert the payloads are bit-identical to the dense kernels applied to that expert's rows alone.
// Dither units (base 2**U, inv_base 2**-U and unit 2**U / c of each orientation and segment) come from the launch
// arguments, or from a device table the kernels read when they run (a CUDA graph replays the table's current values);
// the same float values give the same bytes either way.

#include <vector>

#include "../morse/morse.cu"

namespace morse_grouped {
using namespace morse;

constexpr int MAX_SEGMENTS = 64;
// Workspace header: per-segment maxima [2][MAX_SEGMENTS] (zero between launches), shifts [2][MAX_SEGMENTS], the
// completion counter (zero between launches); then 16 shift bytes per output tile for each orientation.
constexpr int MAXIMA_OFFSET = 0;
constexpr int SHIFTS_OFFSET = 2 * MAX_SEGMENTS * 4;
constexpr int COUNTER_OFFSET = 4 * MAX_SEGMENTS * 4;
constexpr int HEADER_BYTES = 2048;
// NVFP4 amax for a tensor scale t: TE's GEMM scale is amax / (6 * 448).
constexpr float AMAX_PER_TENSOR_SCALE = 6.f * 448.f;

struct Segments {
    int count;
    int block_start[MAX_SEGMENTS + 1];   // first 128-row block of each segment in the padded row space
    int rotation_stride;                 // segment e's rotation: rows [128 e stride, +128) of the rotation map
    bool whole;                          // BF16 sources: one map of the whole matrix, segments consecutive row ranges
};

// The segment holding a padded row block: the largest e with block_start[e] <= block (an empty segment shares its
// start with the next one, which then holds the block).
__device__ __forceinline__ int segment_of(const Segments& s, int block) {
    int lo = 0, hi = s.count;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (s.block_start[mid] <= block) lo = mid;
        else hi = mid;
    }
    return lo;
}

// This CTA's tiles [begin, begin + count): one contiguous range, balanced to within one tile.
__device__ __forceinline__ void tile_range(int tiles, int& begin, int& count) {
    const int c = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x), q = tiles / grid, r = tiles % grid;
    begin = c * q + min(c, r);
    count = q + (c < r ? 1 : 0);
}

// Device units: entry j (0 base, 1 inv_base, 2 unit) of orientation o, segment e of a [orientations][count][3] FP32
// table, written in stream order before the launch and constant during it (uniform across CTAs).
__device__ __forceinline__ float device_unit(const float* units, int o, int e, int count, int j) {
    return units[3 * (o * count + e) + j];
}

__device__ __forceinline__ void next_tile(int& bm, int& bn, int tiles_n) {
    if (++bn == tiles_n) {
        bn = 0;
        ++bm;
    }
}

// BF16 source load of the tile at padded block bm of segment e: the whole matrix's rows are the padded rows, a
// segment map's rows are the segment's own.
__device__ __forceinline__ void load_tile(uint8_t* stage, const CUtensorMap* maps, const Segments& s, int e, int bm,
                                          int bn, uint64_t* bar) {
    const CUtensorMap* map = s.whole ? maps : maps + e;
    const int row = 128 * (s.whole ? bm : bm - s.block_start[e]);
    tma_load_2d(stage, map, bar, 128 * bn, row);
    tma_load_2d(stage + 16384, map, bar, 128 * bn + 64, row);
}

// One compact 16 KB rotation buffer (two 64x64 diagonal Haar blocks). Producer reloads where the tiles' rotation
// changes, once the MMA warp has released the previous one.
__device__ __forceinline__ void load_rotation(int r, int& current, unsigned& releases, uint8_t* rotation,
                                              const CUtensorMap* kt, uint64_t* loaded, uint64_t* released) {
    if (r == current) return;
    if (current >= 0) mbar_wait(released, releases++ & 1u);
    mbar_expect_tx(loaded, ROT_BYTES);
    tma_load_2d(rotation, kt, loaded, 0, 128 * r);
    tma_load_2d(rotation + 8192, kt, loaded, 64, 128 * r + 64);
    current = r;
}

__device__ __forceinline__ void use_rotation(int r, int& current, unsigned& loads, uint64_t* loaded, uint64_t* released) {
    if (r == current) return;
    if (current >= 0) umma_commit(released);
    mbar_wait(loaded, loads++ & 1u);
    current = r;
}

// Single-segment finish using the exact same workspace layout as finish_segments (segment 0 of each orientation).
__device__ __forceinline__ void finish_dense(uint8_t* workspace, const unsigned* cta_max, int orientations,
                                             float unit0, float unit1, const float* units,
                                             float* scalars0, float* scalars1) {
    __shared__ unsigned last;
    unsigned* maxima = reinterpret_cast<unsigned*>(workspace + MAXIMA_OFFSET);
    int* shifts = reinterpret_cast<int*>(workspace + SHIFTS_OFFSET);
    unsigned* counter = reinterpret_cast<unsigned*>(workspace + COUNTER_OFFSET);
    if (threadIdx.x < orientations) {
        const unsigned m = cta_max[threadIdx.x];
        if (m != 0u) atomicMax(maxima + threadIdx.x * MAX_SEGMENTS, m);
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(counter, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < orientations) {
        const int o = threadIdx.x;
        volatile unsigned* slot = maxima + o * MAX_SEGMENTS;
        const int k = fit_shift(*slot);
        const float u = units != nullptr ? units[3 * o + 2] : (o == 0 ? unit0 : unit1);
        const float t = u * pow2(k);
        float* scalars = o == 0 ? scalars0 : scalars1;
        shifts[o * MAX_SEGMENTS] = k;
        scalars[0] = t;
        scalars[1] = t * AMAX_PER_TENSOR_SCALE;
        *slot = 0u;
    }
    if (threadIdx.x == 0) *counter = 0u;
}

// Every CTA publishes its per-segment maxima by atomic maximum; the last CTA to finish turns each segment's maximum
// into its shift k, tensor scale unit * 2**k and amax, then clears the maxima and the counter for the next launch.
__device__ __forceinline__ void finish_segments(uint8_t* workspace, const unsigned* cta_max, int orientations,
                                                const Segments& seg, const float* unit, const float* units,
                                                float* scalars0, float* scalars1) {
    __shared__ unsigned last;
    unsigned* maxima = reinterpret_cast<unsigned*>(workspace + MAXIMA_OFFSET);
    int* shifts = reinterpret_cast<int*>(workspace + SHIFTS_OFFSET);
    unsigned* counter = reinterpret_cast<unsigned*>(workspace + COUNTER_OFFSET);
    if (threadIdx.x < orientations * MAX_SEGMENTS) {
        const unsigned m = cta_max[threadIdx.x];
        if (m != 0u) atomicMax(maxima + threadIdx.x, m);
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(counter, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (threadIdx.x < orientations * MAX_SEGMENTS) {
        const int o = threadIdx.x / MAX_SEGMENTS, e = threadIdx.x % MAX_SEGMENTS;
        if (e < seg.count) {
            volatile unsigned* slot = maxima + threadIdx.x;
            const int k = fit_shift(*slot);
            const float t = (units != nullptr ? device_unit(units, o, e, seg.count, 2) : unit[threadIdx.x]) * pow2(k);
            float* scalars = o == 0 ? scalars0 : scalars1;
            shifts[threadIdx.x] = k;
            scalars[e] = t;
            scalars[seg.count + e] = t * AMAX_PER_TENSOR_SCALE;
            *slot = 0u;
        }
    }
    if (threadIdx.x == 0) *counter = 0u;
}

// ==========================================================================================
// Compact single-segment (dense) fast-path kernels: ~300 B stack args, zero segment_of/heap.
// ==========================================================================================
struct PairDenseArgs {
    CUtensorMap kt, x, y0, y1;
    uint8_t* scales[2];
    uint8_t* refs[2];
    uint8_t* workspace;
    float* scalars[2];
    const float* units;                  // optional device [2][3] table (rows first)
    float base[2], inv_base[2], unit[2];
    int M, N;
};

template<int R>
__global__ __launch_bounds__(THREADS, 1) void dense_pair_kernel(const __grid_constant__ PairDenseArgs p) {
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    uint8_t* rotation = smem;
    uint8_t* stages = smem + ROT_BYTES;
    uint8_t* staging = stages + STAGES * TILE_BYTES;
    uint8_t* staging_scales = staging + 2 * STAGING_BUFFERS * CODE_TILE;
    __shared__ uint64_t full[STAGES], empty[STAGES], tfull[2], tempty[2], staged[STAGING_BUFFERS], released[STAGING_BUFFERS], loaded;
    __shared__ uint32_t tmem_slot;
    __shared__ unsigned cta_max[2];
    __shared__ alignas(16) uint8_t refs_stage[STAGING_BUFFERS][2][16];

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tiles_m = p.M / 128, tiles_n = p.N / 128;
    int begin, count;
    tile_range(tiles_m * tiles_n, begin, count);
    if (threadIdx.x < 2) cta_max[threadIdx.x] = 0u;
    if (warp == 1) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(&tmem_slot)), "r"(TMEM_COLUMNS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 1); }
        for (int b = 0; b < 2; ++b) { mbar_init(&tfull[b], 1); mbar_init(&tempty[b], EPILOGUE_WARPS); }
        for (int b = 0; b < STAGING_BUFFERS; ++b) { mbar_init(&staged[b], EPILOGUE_WARPS); mbar_init(&released[b], 1); }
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
                for (int i = 0; i < count; ++i, next_tile(bm, bn, tiles_n), ring_next(sb, phase, STAGING_BUFFERS)) {
                    mbar_wait_at(staged_at + 8 * sb, phase);
                    tma_store_2d(&p.y0, staging + (2 * sb) * CODE_TILE, 64 * bn, 128 * bm);
                    tma_store_2d(&p.y1, staging + (2 * sb + 1) * CODE_TILE, 64 * bm, 128 * bn);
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
                tma_load_2d(rotation, &p.kt, &loaded, 0, 0);
                tma_load_2d(rotation + 8192, &p.kt, &loaded, 64, 64);
                int bm = begin / tiles_n, bn = begin % tiles_n;
                for (int i = 0; i < count; ++i, next_tile(bm, bn, tiles_n)) {
                    const int s = i % STAGES;
                    mbar_wait(&empty[s], ((i / STAGES) & 1) ^ 1);
                    uint8_t* stage = stages + s * TILE_BYTES;
                    mbar_expect_tx(&full[s], TILE_BYTES);
                    tma_load_2d(stage, &p.x, &full[s], 128 * bn, 128 * bm);
                    tma_load_2d(stage + 16384, &p.x, &full[s], 128 * bn + 64, 128 * bm);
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
        const float base = p.units != nullptr ? p.units[3 * o] : (o == 0 ? p.base[0] : p.base[1]);
        const float inv_base = p.units != nullptr ? p.units[3 * o + 1] : (o == 0 ? p.inv_base[0] : p.inv_base[1]);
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
    finish_dense(p.workspace, cta_max, 2, p.unit[0], p.unit[1], p.units, p.scalars[0], p.scalars[1]);
}

struct SingleDenseArgs {
    CUtensorMap kt, x, y;
    uint8_t* scales;
    uint8_t* refs;
    uint8_t* workspace;
    float* scalars;
    const uint8_t* x_scales;
    const float* x_tensor_scale;
    const float* units;                  // optional device [3] table
    float base, inv_base, unit;
    int rows, cols;
};

template<int R, bool T, bool UNIT_DITHER>
__global__ __launch_bounds__(THREADS, 1) void dense_single_bf16_kernel(const __grid_constant__ SingleDenseArgs p) {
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
    tile_range(tiles_m * tiles_n, begin, count);
    if (threadIdx.x == 0) cta_max = 0u;
    if (warp == 1) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(&tmem_slot)), "r"(TMEM_COLUMNS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < A_STAGES; ++s) { mbar_init(&a_full[s], 1); mbar_init(&a_empty[s], 1); }
        for (int b = 0; b < 2; ++b) { mbar_init(&tfull[b], 1); mbar_init(&tempty[b], EPILOGUE_WARPS); }
        for (int b = 0; b < SINGLE_STAGING_BUFFERS; ++b) { mbar_init(&staged[b], EPILOGUE_WARPS); mbar_init(&released[b], 1); }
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
                        tma_store_2d(&p.y, buffer + u * CODE_TILE, 64 * col_block, 128 * row_block);
                        const int64_t tile_out = static_cast<int64_t>(row_block) * (T ? tiles_m : tiles_n) + col_block;
                        bulk_store(p.scales + tile_out * 1024, buffer + 2 * CODE_TILE + u * SCALE_TILE, SCALE_TILE);
                        bulk_store(p.refs + 16 * tile_out, &refs_stage[sb][u][0], 16);
                        next_tile(bm, bn, tiles_n);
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
                tma_load_2d(rotation, &p.kt, &loaded, 0, 0);
                tma_load_2d(rotation + 8192, &p.kt, &loaded, 64, 64);
                int bm = begin / tiles_n, bn = begin % tiles_n, s = 0;
                unsigned phase = 0u;
                for (int k = 0; k < count; ++k, next_tile(bm, bn, tiles_n), ring_next(s, phase, A_STAGES)) {
                    mbar_wait(&a_empty[s], phase ^ 1u);
                    uint8_t* stage = a_stages + s * TILE_BYTES;
                    mbar_expect_tx(&a_full[s], TILE_BYTES);
                    tma_load_2d(stage, &p.x, &a_full[s], 128 * bn, 128 * bm);
                    tma_load_2d(stage + 16384, &p.x, &a_full[s], 128 * bn + 64, 128 * bm);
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
        const float base = UNIT_DITHER ? 1.f : (p.units != nullptr ? p.units[0] : p.base);
        const float inv_base = UNIT_DITHER ? 1.f : (p.units != nullptr ? p.units[1] : p.inv_base);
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
    finish_dense(p.workspace, &cta_max, 1, p.unit, 0.f, p.units, p.scalars, nullptr);
}

template<int R>
__global__ __launch_bounds__(R2_THREADS, 1) void dense_requant_kernel(const __grid_constant__ SingleDenseArgs p) {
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
    tile_range(tiles_m * tiles_n, begin, count);
    if (threadIdx.x == 0) cta_max = 0u;
    if (warp == 1) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(&tmem_slot)), "r"(TMEM_COLUMNS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < S_RAW_STAGES; ++s) { mbar_init(&raw_full[s], 1); mbar_init(&raw_empty[s], R2_DEC_WARPS); }
        for (int s = 0; s < S_A_STAGES; ++s) { mbar_init(&a_full[s], R2_DEC_WARPS); mbar_init(&a_empty[s], 1); }
        for (int b = 0; b < 2; ++b) { mbar_init(&tfull[b], 1); mbar_init(&tempty[b], EPILOGUE_WARPS); }
        for (int b = 0; b < SINGLE_STAGING_BUFFERS; ++b) { mbar_init(&staged[b], EPILOGUE_WARPS); mbar_init(&released[b], 1); }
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
                        tma_store_2d(&p.y, buffer + u * CODE_TILE, 64 * bm, 128 * bn);
                        const int64_t tile_out = static_cast<int64_t>(bn) * tiles_m + bm;
                        bulk_store(p.scales + tile_out * 1024, buffer + 2 * CODE_TILE + u * SCALE_TILE, SCALE_TILE);
                        bulk_store(p.refs + 16 * tile_out, &refs_stage[sb][u][0], 16);
                        next_tile(bm, bn, tiles_n);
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
                tma_load_2d(rotation, &p.kt, &loaded, 0, 0);
                tma_load_2d(rotation + 8192, &p.kt, &loaded, 64, 64);
                int bm = begin / tiles_n, bn = begin % tiles_n, s = 0;
                unsigned phase = 0u;
                const int k_tiles = p.cols / 64;
                for (int k = 0; k < count; ++k, next_tile(bm, bn, tiles_n), ring_next(s, phase, S_RAW_STAGES)) {
                    mbar_wait(&raw_empty[s], phase ^ 1u);
                    uint8_t* raw = raw_stages + s * RAW_BYTES;
                    mbar_expect_tx(&raw_full[s], RAW_BYTES);
                    tma_load_2d(raw, &p.x, &raw_full[s], 64 * bn, 128 * bm);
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
        const float base = (p.units != nullptr ? p.units[0] : p.base) / ts;
        const float inv_base = (p.units != nullptr ? p.units[1] : p.inv_base) * ts;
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
    finish_dense(p.workspace, &cta_max, 1, p.unit, 0.f, p.units, p.scalars, nullptr);
}

template<int WPQ>
__global__ __launch_bounds__(256) void convert_dense_kernel(
        uint8_t* __restrict__ scales0, uint8_t* __restrict__ scales1,
        const uint8_t* __restrict__ refs0, const uint8_t* __restrict__ refs1,
        const int* __restrict__ shifts, long count0, long count1) {
    const int o = static_cast<int>(blockIdx.y);
    const long count = o == 0 ? count0 : count1;
    if (count == 0) return;
    uint8_t* scales = o == 0 ? scales0 : scales1;
    const uint8_t* refs = o == 0 ? refs0 : refs1;
    cudaGridDependencySynchronize();
    const int k = shifts[o * MAX_SEGMENTS];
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

template<int WPQ>
static void launch_convert_dense(uint8_t* s0, uint8_t* s1, const uint8_t* r0, const uint8_t* r1,
                                 const int* shifts, long c0, long c1, cudaStream_t stream) {
    const long most = c0 > c1 ? c0 : c1;
    const long needed = (most / 16 + 255) / 256, limit = 4L * multiprocessors();
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned>(needed < limit ? needed : limit), c1 > 0 ? 2 : 1, 1);
    config.blockDim = dim3(256, 1, 1);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    config.attrs = attribute;
    config.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, convert_dense_kernel<WPQ>, s0, s1, r0, r1, shifts, c0, c1));
}

// ==========================================================================================
// Multi-segment (MoE) grouped kernels: compact 16 KB rotation, tmem_ld32, pipelined TMA store,
// hoisted payload tensor scale, and 768-thread decoupled decoder for requantize.
// ==========================================================================================
struct PairArgs {
    CUtensorMap kt, y0;
    CUtensorMap x[MAX_SEGMENTS];
    CUtensorMap y1[MAX_SEGMENTS];
    uint8_t* scales[2];
    uint8_t* refs[2];
    uint8_t* workspace;
    float* scalars[2];
    const float* units;
    float base[2][MAX_SEGMENTS], inv_base[2][MAX_SEGMENTS], unit[2][MAX_SEGMENTS];
    int N;
    Segments seg;
};

template<int R>
__global__ __launch_bounds__(THREADS, 1) void grouped_pair_kernel(const __grid_constant__ PairArgs p) {
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    uint8_t* rotation = smem;
    uint8_t* stages = smem + ROT_BYTES;
    uint8_t* staging = stages + STAGES * TILE_BYTES;
    uint8_t* staging_scales = staging + 2 * STAGING_BUFFERS * CODE_TILE;
    __shared__ uint64_t full[STAGES], empty[STAGES], tfull[2], tempty[2], staged[STAGING_BUFFERS], released[STAGING_BUFFERS];
    __shared__ uint64_t loaded, rotation_free;
    __shared__ uint32_t tmem_slot;
    __shared__ unsigned seg_max[2 * MAX_SEGMENTS];
    __shared__ float dither[2][2][MAX_SEGMENTS];
    __shared__ alignas(16) uint8_t refs_stage[STAGING_BUFFERS][2][16];

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tiles_n = p.N / 128;
    int begin, count;
    tile_range(p.seg.block_start[p.seg.count] * tiles_n, begin, count);
    if (threadIdx.x < 2 * MAX_SEGMENTS) seg_max[threadIdx.x] = 0u;
    if (threadIdx.x < 4 * MAX_SEGMENTS && threadIdx.x % MAX_SEGMENTS < p.seg.count) {
        const int o = threadIdx.x / (2 * MAX_SEGMENTS), j = threadIdx.x / MAX_SEGMENTS % 2, e = threadIdx.x % MAX_SEGMENTS;
        dither[o][j][e] = p.units != nullptr ? device_unit(p.units, o, e, p.seg.count, j)
                                             : j == 0 ? p.base[o][e] : p.inv_base[o][e];
    }
    if (warp == 1) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(&tmem_slot)), "r"(TMEM_COLUMNS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 1); }
        for (int b = 0; b < 2; ++b) { mbar_init(&tfull[b], 1); mbar_init(&tempty[b], EPILOGUE_WARPS); }
        for (int b = 0; b < STAGING_BUFFERS; ++b) { mbar_init(&staged[b], EPILOGUE_WARPS); mbar_init(&released[b], 1); }
        mbar_init(&loaded, 1);
        mbar_init(&rotation_free, 1);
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
                for (int i = 0; i < count; ++i, next_tile(bm, bn, tiles_n), ring_next(sb, phase, STAGING_BUFFERS)) {
                    const int e = segment_of(p.seg, bm), start = p.seg.block_start[e];
                    const int j = bm - start, blocks = p.seg.block_start[e + 1] - start;
                    mbar_wait_at(staged_at + 8 * sb, phase);
                    tma_store_2d(&p.y0, staging + (2 * sb) * CODE_TILE, 64 * bn, 128 * bm);
                    tma_store_2d(&p.y1[e], staging + (2 * sb + 1) * CODE_TILE, 64 * j, 128 * bn);
                    const int64_t tile0 = static_cast<int64_t>(bm) * tiles_n + bn;
                    const int64_t tile1 = static_cast<int64_t>(start) * tiles_n + static_cast<int64_t>(bn) * blocks + j;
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
                int bm = begin / tiles_n, bn = begin % tiles_n, current = -1;
                unsigned releases = 0u;
                for (int i = 0; i < count; ++i, next_tile(bm, bn, tiles_n)) {
                    const int s = i % STAGES, e = segment_of(p.seg, bm);
                    mbar_wait(&empty[s], ((i / STAGES) & 1) ^ 1);
                    mbar_expect_tx(&full[s], TILE_BYTES);
                    load_tile(stages + s * TILE_BYTES, p.x, p.seg, e, bm, bn, &full[s]);
                    load_rotation(e * p.seg.rotation_stride, current, releases, rotation, &p.kt, &loaded, &rotation_free);
                }
            }
        } else if (warp == 1) {
            if (lane == 0) {
                const uint32_t r = smem_u32(rotation);
                int bm = begin / tiles_n, bn = begin % tiles_n, current = -1;
                unsigned loads = 0u;
                for (int i = 0; i < count; ++i, next_tile(bm, bn, tiles_n)) {
                    const int s = i % STAGES, b = i & 1;
                    use_rotation(segment_of(p.seg, bm) * p.seg.rotation_stride, current, loads, &loaded, &rotation_free);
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
        const uint32_t refs_at = smem_u32(&refs_stage[0][o][4 * h + q]);
        const uint32_t tfull_at = smem_u32(&tfull[0]), tempty_at = smem_u32(&tempty[0]);
        const uint32_t staged_at = smem_u32(&staged[0]), released_at = smem_u32(&released[0]);
        const int swizzle = (row_local >> 1) & 3;
        const uint32_t codes_at = smem_u32(staging) + o * CODE_TILE + 64 * row_local;
        const uint32_t chunk0 = 16 * ((2 * h) ^ swizzle), chunk1 = 16 * ((2 * h + 1) ^ swizzle);
        const uint32_t scales_at = smem_u32(staging_scales) + o * SCALE_TILE + 512 * h + 16 * lane + 4 * q;
        const uint32_t taddr0 = tmem + 128 * o + 16 * g0 + (static_cast<uint32_t>(32 * q) << 16);
        int sb = 0, bm = begin / tiles_n, bn = begin % tiles_n;
        unsigned sb_phase = 0u;
        for (int i = 0; i < count; ++i, ring_next(sb, sb_phase, STAGING_BUFFERS), next_tile(bm, bn, tiles_n)) {
            const int e = segment_of(p.seg, bm);
            const float base = dither[o][0][e], inv_base = dither[o][1][e];
            const int b = i & 1;
            mbar_wait_at(tfull_at + 8 * b, (i >> 1) & 1);
            tc_fence_after();
            mbar_wait_at(released_at + 8 * sb, sb_phase ^ 1u);
            const uint32_t taddr = taddr0 + 256 * b;
            const uint32_t row = codes_at + 2 * CODE_TILE * sb;
            float scales[4];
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
            }
            const unsigned top = warp_max(max(max(__float_as_uint(scales[0]), __float_as_uint(scales[1])),
                                              max(__float_as_uint(scales[2]), __float_as_uint(scales[3]))));
            const int shift = fit_shift(top);
            const float factor = pow2(-shift);
            st_shared_b32(scales_at + 2 * SCALE_TILE * sb, e4m3x2(scales[0] * factor, scales[1] * factor)
                                                          | (e4m3x2(scales[2] * factor, scales[3] * factor) << 16));
            st_shared_b8(refs_at + 32 * sb, 128 + shift);
            proxy_fence();
            __syncwarp();
            if (lane == 0) {
                mbar_arrive_at(staged_at + 8 * sb);
                atomicMax(&seg_max[o * MAX_SEGMENTS + e], top);
            }
        }
    }
    tc_fence_before();
    __syncthreads();
    if (warp == 1) {
        tc_fence_after();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem), "r"(TMEM_COLUMNS));
    }
    finish_segments(p.workspace, seg_max, 2, p.seg, &p.unit[0][0], p.units, p.scalars[0], p.scalars[1]);
}

struct SingleArgs {
    CUtensorMap kt;
    CUtensorMap x_payload;
    CUtensorMap y_rows;
    CUtensorMap x[MAX_SEGMENTS];
    CUtensorMap y[MAX_SEGMENTS];
    uint8_t* scales;
    uint8_t* refs;
    uint8_t* workspace;
    float* scalars;
    const uint8_t* x_scales;
    const float* x_tensor_scale;
    const float* units;
    float base[MAX_SEGMENTS], inv_base[MAX_SEGMENTS], unit[MAX_SEGMENTS];
    int cols;
    Segments seg;
};

template<int R, bool T>
__global__ __launch_bounds__(THREADS, 1) void grouped_single_bf16_kernel(const __grid_constant__ SingleArgs p) {
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    uint8_t* rotation = smem;
    uint8_t* a_stages = smem + ROT_BYTES;
    uint8_t* staging = a_stages + A_STAGES * TILE_BYTES;
    __shared__ uint64_t a_full[A_STAGES], a_empty[A_STAGES];
    __shared__ uint64_t tfull[2], tempty[2], staged[SINGLE_STAGING_BUFFERS], released[SINGLE_STAGING_BUFFERS];
    __shared__ uint64_t loaded, rotation_free;
    __shared__ uint32_t tmem_slot;
    __shared__ unsigned seg_max[MAX_SEGMENTS];
    __shared__ float dither[2][MAX_SEGMENTS];
    __shared__ alignas(16) uint8_t refs_stage[SINGLE_STAGING_BUFFERS][2][16];

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tiles_n = p.cols / 128;
    int begin, count;
    tile_range(p.seg.block_start[p.seg.count] * tiles_n, begin, count);
    if (threadIdx.x < MAX_SEGMENTS) seg_max[threadIdx.x] = 0u;
    if (threadIdx.x < 2 * MAX_SEGMENTS && threadIdx.x % MAX_SEGMENTS < p.seg.count) {
        const int j = threadIdx.x / MAX_SEGMENTS, e = threadIdx.x % MAX_SEGMENTS;
        dither[j][e] = p.units != nullptr ? device_unit(p.units, 0, e, p.seg.count, j)
                                          : j == 0 ? p.base[e] : p.inv_base[e];
    }
    if (warp == 1) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(&tmem_slot)), "r"(TMEM_COLUMNS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < A_STAGES; ++s) { mbar_init(&a_full[s], 1); mbar_init(&a_empty[s], 1); }
        for (int b = 0; b < 2; ++b) { mbar_init(&tfull[b], 1); mbar_init(&tempty[b], EPILOGUE_WARPS); }
        for (int b = 0; b < SINGLE_STAGING_BUFFERS; ++b) { mbar_init(&staged[b], EPILOGUE_WARPS); mbar_init(&released[b], 1); }
        mbar_init(&loaded, 1);
        mbar_init(&rotation_free, 1);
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
                        int64_t tile_out;
                        if constexpr (T) {
                            const int e = segment_of(p.seg, bm), start = p.seg.block_start[e];
                            const int j = bm - start, blocks = p.seg.block_start[e + 1] - start;
                            tma_store_2d(&p.y[e], buffer + u * CODE_TILE, 64 * j, 128 * bn);
                            tile_out = static_cast<int64_t>(start) * tiles_n + static_cast<int64_t>(bn) * blocks + j;
                        } else {
                            tma_store_2d(&p.y_rows, buffer + u * CODE_TILE, 64 * bn, 128 * bm);
                            tile_out = static_cast<int64_t>(bm) * tiles_n + bn;
                        }
                        bulk_store(p.scales + tile_out * 1024, buffer + 2 * CODE_TILE + u * SCALE_TILE, SCALE_TILE);
                        bulk_store(p.refs + 16 * tile_out, &refs_stage[sb][u][0], 16);
                        next_tile(bm, bn, tiles_n);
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
                int bm = begin / tiles_n, bn = begin % tiles_n, s = 0, current = -1;
                unsigned phase = 0u, releases = 0u;
                for (int k = 0; k < count; ++k, next_tile(bm, bn, tiles_n), ring_next(s, phase, A_STAGES)) {
                    const int e = segment_of(p.seg, bm);
                    mbar_wait(&a_empty[s], phase ^ 1u);
                    mbar_expect_tx(&a_full[s], TILE_BYTES);
                    load_tile(a_stages + s * TILE_BYTES, p.x, p.seg, e, bm, bn, &a_full[s]);
                    load_rotation(e * p.seg.rotation_stride, current, releases, rotation, &p.kt, &loaded, &rotation_free);
                }
            }
        } else if (warp == 1) {
            if (lane == 0) {
                const uint32_t r = smem_u32(rotation);
                int s = 0, bm = begin / tiles_n, bn = begin % tiles_n, current = -1;
                unsigned phase = 0u, loads = 0u;
                for (int k = 0; k < count; ++k, ring_next(s, phase, A_STAGES), next_tile(bm, bn, tiles_n)) {
                    const int j = k >> 1, b = j & 1, u = k & 1;
                    use_rotation(segment_of(p.seg, bm) * p.seg.rotation_stride, current, loads, &loaded, &rotation_free);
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
        const uint32_t tfull_at = smem_u32(&tfull[0]), tempty_at = smem_u32(&tempty[0]);
        const uint32_t staged_at = smem_u32(&staged[0]), released_at = smem_u32(&released[0]);
        const uint32_t codes_at = smem_u32(staging) + 64 * row_local + 16 * (role ^ ((row_local >> 1) & 3));
        const uint32_t scales_at = smem_u32(staging) + 2 * CODE_TILE + 512 * h + 16 * lane + 4 * q + 2 * (role & 1);
        const uint32_t taddr0 = tmem + 16 * g0 + (static_cast<uint32_t>(32 * q) << 16);
        const uint32_t refs_at = smem_u32(&refs_stage[0][0][4 * role + q]);
        int sb = 0, bm = begin / tiles_n, bn = begin % tiles_n;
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
                const int seg_u = segment_of(p.seg, bm);
                const float base = dither[0][seg_u], inv_base = dither[1][seg_u];
                next_tile(bm, bn, tiles_n);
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
                const unsigned top = warp_max(max(__float_as_uint(e0.scale), __float_as_uint(e1.scale)));
                const int shift = fit_shift(top);
                const float factor = pow2(-shift);
                st_shared_b16(scales_at + buffer + u * SCALE_TILE, e4m3x2(e0.scale * factor, e1.scale * factor));
                st_shared_v4(codes_at + buffer + u * CODE_TILE, e0.bits.x, e0.bits.y, e1.bits.x, e1.bits.y);
                st_shared_b8(refs_at + 32 * sb + 16 * u, 128 + shift);
                if (lane == 0) atomicMax(&seg_max[seg_u], top);
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) mbar_arrive_at(staged_at + 8 * sb);
        }
    }
    tc_fence_before();
    __syncthreads();
    if (warp == 1) {
        tc_fence_after();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem), "r"(TMEM_COLUMNS));
    }
    finish_segments(p.workspace, seg_max, 1, p.seg, p.unit, p.units, p.scalars, nullptr);
}

template<int R>
__global__ __launch_bounds__(R2_THREADS, 1) void grouped_requant_kernel(const __grid_constant__ SingleArgs p) {
    extern __shared__ uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
    uint8_t* rotation = smem;
    uint8_t* a_stages = smem + ROT_BYTES;
    uint8_t* staging = a_stages + S_A_STAGES * TILE_BYTES;
    uint8_t* raw_stages = staging + SINGLE_STAGING_BUFFERS * STAGING;
    __shared__ uint64_t raw_full[S_RAW_STAGES], raw_empty[S_RAW_STAGES], a_full[S_A_STAGES], a_empty[S_A_STAGES];
    __shared__ uint64_t tfull[2], tempty[2], staged[SINGLE_STAGING_BUFFERS], released[SINGLE_STAGING_BUFFERS];
    __shared__ uint64_t loaded, rotation_free;
    __shared__ uint32_t tmem_slot;
    __shared__ unsigned seg_max[MAX_SEGMENTS];
    __shared__ float dither[2][MAX_SEGMENTS];   // tensor scale pre-folded once at kernel entry (zero inner-loop FDIV)
    __shared__ alignas(16) uint8_t refs_stage[SINGLE_STAGING_BUFFERS][2][16];

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int tiles_n = p.cols / 128;
    int begin, count;
    tile_range(p.seg.block_start[p.seg.count] * tiles_n, begin, count);
    if (threadIdx.x < MAX_SEGMENTS) {
        seg_max[threadIdx.x] = 0u;
        const int e = threadIdx.x;
        if (e < p.seg.count) {
            float ts = p.x_tensor_scale[e];
            ts = ts > 0.f ? ts : 1.f;
            const float b = p.units != nullptr ? device_unit(p.units, 0, e, p.seg.count, 0) : p.base[e];
            const float ib = p.units != nullptr ? device_unit(p.units, 0, e, p.seg.count, 1) : p.inv_base[e];
            dither[0][e] = b / ts;
            dither[1][e] = ib * ts;
        }
    }
    if (warp == 1) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(smem_u32(&tmem_slot)), "r"(TMEM_COLUMNS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    if (threadIdx.x == 0) {
        for (int s = 0; s < S_RAW_STAGES; ++s) { mbar_init(&raw_full[s], 1); mbar_init(&raw_empty[s], R2_DEC_WARPS); }
        for (int s = 0; s < S_A_STAGES; ++s) { mbar_init(&a_full[s], R2_DEC_WARPS); mbar_init(&a_empty[s], 1); }
        for (int b = 0; b < 2; ++b) { mbar_init(&tfull[b], 1); mbar_init(&tempty[b], EPILOGUE_WARPS); }
        for (int b = 0; b < SINGLE_STAGING_BUFFERS; ++b) { mbar_init(&staged[b], EPILOGUE_WARPS); mbar_init(&released[b], 1); }
        mbar_init(&loaded, 1);
        mbar_init(&rotation_free, 1);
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
                        const int e = segment_of(p.seg, bm), start = p.seg.block_start[e];
                        const int j = bm - start, blocks = p.seg.block_start[e + 1] - start;
                        tma_store_2d(&p.y[e], buffer + u * CODE_TILE, 64 * j, 128 * bn);
                        const int64_t tile_out = static_cast<int64_t>(start) * tiles_n + static_cast<int64_t>(bn) * blocks + j;
                        bulk_store(p.scales + tile_out * 1024, buffer + 2 * CODE_TILE + u * SCALE_TILE, SCALE_TILE);
                        bulk_store(p.refs + 16 * tile_out, &refs_stage[sb][u][0], 16);
                        next_tile(bm, bn, tiles_n);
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
                int bm = begin / tiles_n, bn = begin % tiles_n, s = 0, current = -1;
                unsigned phase = 0u, releases = 0u;
                const int k_tiles = p.cols / 64;
                for (int k = 0; k < count; ++k, next_tile(bm, bn, tiles_n), ring_next(s, phase, S_RAW_STAGES)) {
                    mbar_wait(&raw_empty[s], phase ^ 1u);
                    uint8_t* raw = raw_stages + s * RAW_BYTES;
                    mbar_expect_tx(&raw_full[s], RAW_BYTES);
                    tma_load_2d(raw, &p.x_payload, &raw_full[s], 64 * bn, 128 * bm);
                    bulk_load(raw + 128 * 64, p.x_scales + (static_cast<int64_t>(bm) * k_tiles + 2 * bn) * 512, 1024, &raw_full[s]);
                    load_rotation(segment_of(p.seg, bm) * p.seg.rotation_stride, current, releases, rotation, &p.kt,
                                  &loaded, &rotation_free);
                }
            }
        } else if (warp == 1) {
            if (lane == 0) {
                const uint32_t r = smem_u32(rotation);
                int s = 0, bm = begin / tiles_n, bn = begin % tiles_n, current = -1;
                unsigned phase = 0u, loads = 0u;
                for (int k = 0; k < count; ++k, ring_next(s, phase, S_A_STAGES), next_tile(bm, bn, tiles_n)) {
                    const int j = k >> 1, b = j & 1, u = k & 1;
                    use_rotation(segment_of(p.seg, bm) * p.seg.rotation_stride, current, loads, &loaded, &rotation_free);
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
        const uint32_t tfull_at = smem_u32(&tfull[0]), tempty_at = smem_u32(&tempty[0]);
        const uint32_t staged_at = smem_u32(&staged[0]), released_at = smem_u32(&released[0]);
        const uint32_t codes_at = smem_u32(staging) + 64 * row_local + 16 * (role ^ ((row_local >> 1) & 3));
        const uint32_t scales_at = smem_u32(staging) + 2 * CODE_TILE + 512 * h + 16 * lane + 4 * q + 2 * (role & 1);
        const uint32_t taddr0 = tmem + 16 * g0 + (static_cast<uint32_t>(32 * q) << 16);
        const uint32_t refs_at = smem_u32(&refs_stage[0][0][4 * role + q]);
        int sb = 0, bm = begin / tiles_n, bn = begin % tiles_n;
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
                const int seg_u = segment_of(p.seg, bm);
                const float base = dither[0][seg_u], inv_base = dither[1][seg_u];
                next_tile(bm, bn, tiles_n);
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
                const unsigned top = warp_max(max(__float_as_uint(e0.scale), __float_as_uint(e1.scale)));
                const int shift = fit_shift(top);
                const float factor = pow2(-shift);
                st_shared_b16(scales_at + buffer + u * SCALE_TILE, e4m3x2(e0.scale * factor, e1.scale * factor));
                st_shared_v4(codes_at + buffer + u * CODE_TILE, e0.bits.x, e0.bits.y, e1.bits.x, e1.bits.y);
                st_shared_b8(refs_at + 32 * sb + 16 * u, 128 + shift);
                if (lane == 0) atomicMax(&seg_max[seg_u], top);
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) mbar_arrive_at(staged_at + 8 * sb);
        }
    }
    tc_fence_before();
    __syncthreads();
    if (warp == 1) {
        tc_fence_after();
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem), "r"(TMEM_COLUMNS));
    }
    finish_segments(p.workspace, seg_max, 1, p.seg, p.unit, p.units, p.scalars, nullptr);
}

struct ConvertArgs {
    uint8_t* scales[2];
    const uint8_t* refs[2];
    const int* shifts;                   // [2][MAX_SEGMENTS]
    long count[2];
    int warps_per_quadrant;
    int tiles_n;
    Segments seg;
};

template<int WPQ>
__global__ __launch_bounds__(256) void grouped_convert_kernel(const __grid_constant__ ConvertArgs p) {
    const int o = static_cast<int>(blockIdx.y);
    const long count = o == 0 ? p.count[0] : p.count[1];
    if (count == 0) return;
    uint8_t* scales = o == 0 ? p.scales[0] : p.scales[1];
    const uint8_t* refs = o == 0 ? p.refs[0] : p.refs[1];
    cudaGridDependencySynchronize();
    for (long index = 16 * (static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x); index < count;
         index += 16 * static_cast<long>(gridDim.x) * blockDim.x) {
        const long tile = index >> 10;
        const int k = p.shifts[o * MAX_SEGMENTS + segment_of(p.seg, static_cast<int>(tile / p.tiles_n))];
        const uint32_t target4 = (static_cast<uint32_t>(128 + k) & 0xFFu) * 0x01010101u;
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
template<int WPQ>
static void launch_grouped_convert(const ConvertArgs& c, long most, cudaStream_t stream) {
    const long needed = (most / 16 + 255) / 256, limit = 4L * multiprocessors();
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned>(needed < limit ? needed : limit), c.count[1] > 0 ? 2 : 1, 1);
    config.blockDim = dim3(256, 1, 1);
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    config.attrs = attribute;
    config.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, grouped_convert_kernel<WPQ>, c));
}

// Validated segment table: count in [1, MAX_SEGMENTS], rows in [0, 2**24), block starts of the zero-padded rows;
// rotations: 1 (shared) or count (one per segment).
static Segments segments(const std::vector<int>& rows, int rotations, bool whole) {
    if (rows.empty() || rows.size() > MAX_SEGMENTS) throw std::invalid_argument("1 to 64 segments per grouped encode");
    Segments s{};
    s.count = static_cast<int>(rows.size());
    long blocks = 0;
    for (int e = 0; e < s.count; ++e) {
        if (rows[e] < 0 || rows[e] >= (1 << 24) || (whole && rows[e] % 128 != 0))
            throw std::invalid_argument("segment rows out of range");
        s.block_start[e] = static_cast<int>(blocks);
        blocks += (rows[e] + 127) / 128;
    }
    if (blocks <= 0 || blocks >= (1 << 24)) throw std::invalid_argument("grouped encode needs 1 to 2**24 padded row blocks");
    if (rotations != 1 && rotations != s.count) throw std::invalid_argument("one rotation, or one per segment");
    s.block_start[s.count] = static_cast<int>(blocks);
    s.rotation_stride = rotations == 1 ? 0 : 1;
    s.whole = whole;
    return s;
}

static void check_vectors(size_t count, std::initializer_list<size_t> sizes) {
    for (size_t size : sizes)
        if (size != count) throw std::invalid_argument("one entry per segment");
}

// BF16 input maps: the whole matrix, or one per segment (empty segments have no tiles and keep a zero map).
static void input_maps(CUtensorMap* maps, const Segments& seg, const std::vector<std::uintptr_t>& x,
                       const std::vector<int>& rows, int cols_valid) {
    if (seg.whole) {
        if (x.size() != 1) throw std::invalid_argument("one whole matrix");
        maps[0] = operand_map(reinterpret_cast<const void*>(x[0]), 128L * seg.block_start[seg.count], cols_valid);
        return;
    }
    check_vectors(rows.size(), {x.size()});
    for (int e = 0; e < seg.count; ++e)
        if (rows[e] > 0) maps[e] = operand_map(reinterpret_cast<const void*>(x[e]), rows[e], cols_valid);
}

// Transposed output maps: segment e's codes, cols x padded_e/2, back to back.
static void transposed_maps(CUtensorMap* maps, const Segments& seg, uint8_t* codes, int cols) {
    for (int e = 0; e < seg.count; ++e) {
        const long start = 128L * seg.block_start[e], extent = 128L * seg.block_start[e + 1] - start;
        if (extent > 0) maps[e] = codes_map(codes + start * (cols / 2), cols, extent / 2, true);
    }
}

}  // namespace morse_grouped

// Direct single-segment dense pair entry: zero heap allocations, ~360 B kernel arguments.
void morse_dense_pair(uint8_t* codes0, uint8_t* scales0, float* scalars0, uint8_t* codes1, uint8_t* scales1,
                      float* scalars1, uint8_t* workspace, const nv_bfloat16* kt, const nv_bfloat16* x,
                      int rows_valid, int cols_valid, int M, int N, float base0, float inv_base0, float unit0,
                      float base1, float inv_base1, float unit1, const float* units, int rule, cudaStream_t stream) {
    using namespace morse_grouped;
    check_extents(M, N);
    if (rows_valid <= 0 || rows_valid > M || cols_valid <= 0 || cols_valid > N || cols_valid % 8 != 0)
        throw std::invalid_argument("invalid dense extents");
    const long tiles = static_cast<long>(M / 128) * (N / 128);
    uint8_t* refs0 = workspace + HEADER_BYTES;
    uint8_t* refs1 = refs0 + 16 * tiles;
    PairDenseArgs p{};
    p.kt = rotation_map_64(kt, 128, false);
    p.x = operand_map(x, rows_valid, cols_valid, false);
    p.y0 = codes_map(codes0, M, N / 2, true);
    p.y1 = codes_map(codes1, N, M / 2, true);
    p.scales[0] = scales0; p.scales[1] = scales1;
    p.refs[0] = refs0; p.refs[1] = refs1;
    p.workspace = workspace;
    p.scalars[0] = scalars0; p.scalars[1] = scalars1;
    p.units = units;
    p.base[0] = base0; p.inv_base[0] = inv_base0; p.unit[0] = unit0;
    p.base[1] = base1; p.inv_base[1] = inv_base1; p.unit[1] = unit1;
    p.M = M; p.N = N;
    auto launch = [&](auto kernel) {
        static uint64_t configured[3] = {};
        opt_in(kernel, SMEM_BYTES, configured[rule]);
        kernel<<<grid_size(tiles), THREADS, SMEM_BYTES, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
    };
    if (rule == RULE_1D) launch(dense_pair_kernel<RULE_1D>);
    else if (rule == RULE_2D) launch(dense_pair_kernel<RULE_2D>);
    else if (rule == RULE_4D) launch(dense_pair_kernel<RULE_4D>);
    else throw std::invalid_argument("unknown Morse rule");
    const long count = static_cast<long>(M) * N / 16;
    launch_convert_dense<2>(scales0, scales1, refs0, refs1, reinterpret_cast<const int*>(workspace + SHIFTS_OFFSET),
                            count, count, stream);
}

// Direct single-segment dense single/requantize entry: zero heap allocations, ~296 B kernel arguments.
void morse_dense_single(uint8_t* codes, uint8_t* scales, float* scalars, uint8_t* workspace, const void* kt,
                        const void* x, const __nv_fp8_e4m3* xs, const float* xt, int rows_valid, int cols_valid,
                        int rows, int cols, float base, float inv_base, float unit, const float* units, int rule,
                        int source, bool transposed, cudaStream_t stream) {
    using namespace morse_grouped;
    check_extents(rows, cols);
    if (rule < RULE_1D || rule > RULE_4D) throw std::invalid_argument("unknown Morse rule");
    const long tiles = static_cast<long>(rows / 128) * (cols / 128);
    SingleDenseArgs p{};
    p.scales = scales;
    p.refs = workspace + HEADER_BYTES;
    p.workspace = workspace;
    p.scalars = scalars;
    p.units = units;
    p.base = base; p.inv_base = inv_base; p.unit = unit;
    p.rows = rows; p.cols = cols;
    p.y = transposed ? codes_map(codes, cols, rows / 2, true) : codes_map(codes, rows, cols / 2, true);
    if (source == PAYLOAD) {
        if (!transposed) throw std::invalid_argument("payload sources are requantized into the transposed orientation only");
        if (cols_valid != cols) throw std::invalid_argument("one padded payload source");
        p.kt = rotation_map_64(kt, 128, true);
        p.x = codes_map(x, rows, cols / 2, false);
        p.x_scales = reinterpret_cast<const uint8_t*>(xs);
        p.x_tensor_scale = xt;
        auto launch = [&](auto kernel) {
            static uint64_t configured[3] = {};
            opt_in(kernel, SINGLE_SMEM_PAYLOAD_BYTES, configured[rule]);
            kernel<<<grid_size(tiles), R2_THREADS, SINGLE_SMEM_PAYLOAD_BYTES, stream>>>(p);
            CUDA_CHECK(cudaGetLastError());
        };
        if (rule == RULE_1D) launch(dense_requant_kernel<RULE_1D>);
        else if (rule == RULE_2D) launch(dense_requant_kernel<RULE_2D>);
        else launch(dense_requant_kernel<RULE_4D>);
    } else if (source == BF16) {
        if (rows_valid <= 0 || rows_valid > rows || cols_valid <= 0 || cols_valid > cols || cols_valid % 8 != 0)
            throw std::invalid_argument("invalid dense extents");
        p.kt = rotation_map_64(kt, 128, false);
        p.x = operand_map(x, rows_valid, cols_valid, false);
        static uint64_t configured[3][3] = {};
        auto launch = [&](auto kernel, uint64_t& flag) {
            opt_in(kernel, SINGLE_SMEM_BF16_BYTES, flag);
            kernel<<<grid_size(tiles), THREADS, SINGLE_SMEM_BF16_BYTES, stream>>>(p);
            CUDA_CHECK(cudaGetLastError());
        };
        if (transposed) {
            uint64_t& flag = configured[rule][0];
            if (rule == RULE_1D) launch(dense_single_bf16_kernel<RULE_1D, true, false>, flag);
            else if (rule == RULE_2D) launch(dense_single_bf16_kernel<RULE_2D, true, false>, flag);
            else launch(dense_single_bf16_kernel<RULE_4D, true, false>, flag);
        } else if (units == nullptr && base == 1.f && inv_base == 1.f) {
            uint64_t& flag = configured[rule][1];
            if (rule == RULE_1D) launch(dense_single_bf16_kernel<RULE_1D, false, true>, flag);
            else if (rule == RULE_2D) launch(dense_single_bf16_kernel<RULE_2D, false, true>, flag);
            else launch(dense_single_bf16_kernel<RULE_4D, false, true>, flag);
        } else {
            uint64_t& flag = configured[rule][2];
            if (rule == RULE_1D) launch(dense_single_bf16_kernel<RULE_1D, false, false>, flag);
            else if (rule == RULE_2D) launch(dense_single_bf16_kernel<RULE_2D, false, false>, flag);
            else launch(dense_single_bf16_kernel<RULE_4D, false, false>, flag);
        }
    } else {
        throw std::invalid_argument("unknown source");
    }
    const long count = static_cast<long>(rows) * cols / 16;
    launch_convert_dense<4>(scales, nullptr, p.refs, nullptr, reinterpret_cast<const int*>(workspace + SHIFTS_OFFSET),
                            count, 0, stream);
}

// Encode the raw dY of every segment in both backward orientations from one read.
void morse_grouped_pair(uint8_t* codes0, uint8_t* scales0, float* scalars0, uint8_t* codes1, uint8_t* scales1,
                        float* scalars1, uint8_t* workspace, const nv_bfloat16* kt, int rotations,
                        const std::vector<std::uintptr_t>& x, bool whole, const std::vector<int>& rows, int cols_valid,
                        int N, const std::vector<float>& base0, const std::vector<float>& inv_base0,
                        const std::vector<float>& unit0, const std::vector<float>& base1,
                        const std::vector<float>& inv_base1, const std::vector<float>& unit1, const float* units,
                        int rule, cudaStream_t stream) {
    using namespace morse_grouped;
    const Segments seg = segments(rows, rotations, whole);
    if (units == nullptr)
        check_vectors(rows.size(), {base0.size(), inv_base0.size(), unit0.size(), base1.size(), inv_base1.size(),
                                    unit1.size()});
    if (N <= 0 || N % 128 != 0 || cols_valid <= 0 || cols_valid > N || cols_valid % 8 != 0)
        throw std::invalid_argument("invalid grouped columns");
    if (seg.count == 1) {
        if (x.size() != 1) throw std::invalid_argument("one entry per segment");
        morse_dense_pair(codes0, scales0, scalars0, codes1, scales1, scalars1, workspace, kt,
                         reinterpret_cast<const nv_bfloat16*>(x[0]), rows[0], cols_valid, 128 * seg.block_start[1], N,
                         units == nullptr ? base0[0] : 0.f, units == nullptr ? inv_base0[0] : 0.f,
                         units == nullptr ? unit0[0] : 0.f, units == nullptr ? base1[0] : 0.f,
                         units == nullptr ? inv_base1[0] : 0.f, units == nullptr ? unit1[0] : 0.f, units, rule, stream);
        return;
    }
    const long padded = 128L * seg.block_start[seg.count], tiles = (padded / 128) * (N / 128);
    PairArgs* p = new PairArgs{};
    try {
        p->kt = rotation_map_64(kt, 128L * rotations, false);
        p->y0 = codes_map(codes0, padded, N / 2, true);
        input_maps(p->x, seg, x, rows, cols_valid);
        transposed_maps(p->y1, seg, codes1, N);
        p->units = units;
        for (int e = 0; units == nullptr && e < seg.count; ++e) {
            p->base[0][e] = base0[e], p->inv_base[0][e] = inv_base0[e], p->unit[0][e] = unit0[e];
            p->base[1][e] = base1[e], p->inv_base[1][e] = inv_base1[e], p->unit[1][e] = unit1[e];
        }
        uint8_t* refs0 = workspace + HEADER_BYTES;
        p->scales[0] = scales0, p->scales[1] = scales1, p->refs[0] = refs0, p->refs[1] = refs0 + 16 * tiles;
        p->workspace = workspace, p->scalars[0] = scalars0, p->scalars[1] = scalars1;
        p->N = N, p->seg = seg;
        auto launch = [&](auto kernel) {
            static uint64_t configured[3] = {};
            opt_in(kernel, SMEM_BYTES, configured[rule]);
            kernel<<<grid_size(tiles), THREADS, SMEM_BYTES, stream>>>(*p);
            CUDA_CHECK(cudaGetLastError());
        };
        if (rule == RULE_1D) launch(grouped_pair_kernel<RULE_1D>);
        else if (rule == RULE_2D) launch(grouped_pair_kernel<RULE_2D>);
        else if (rule == RULE_4D) launch(grouped_pair_kernel<RULE_4D>);
        else throw std::invalid_argument("unknown Morse rule");
    } catch (...) {
        delete p;
        throw;
    }
    delete p;
    const long count = padded * N / 16;
    ConvertArgs c{{scales0, scales1}, {workspace + HEADER_BYTES, workspace + HEADER_BYTES + 16 * tiles},
                  reinterpret_cast<const int*>(workspace + SHIFTS_OFFSET), {count, count}, 2, N / 128, seg};
    launch_grouped_convert<2>(c, count, stream);
}

// Encode one orientation of every segment.
void morse_grouped_single(uint8_t* codes, uint8_t* scales, float* scalars, uint8_t* workspace, const void* kt,
                          int rotations, const std::vector<std::uintptr_t>& x, bool whole, const __nv_fp8_e4m3* xs,
                          const float* xt, const std::vector<int>& rows, int cols_valid, int cols,
                          const std::vector<float>& base, const std::vector<float>& inv_base,
                          const std::vector<float>& unit, const float* units, int rule, int source, bool transposed,
                          cudaStream_t stream) {
    using namespace morse_grouped;
    const Segments seg = segments(rows, rotations, whole && source == BF16);
    if (units == nullptr) check_vectors(rows.size(), {base.size(), inv_base.size(), unit.size()});
    if (cols <= 0 || cols % 128 != 0 || cols_valid <= 0 || cols_valid > cols || cols_valid % 8 != 0)
        throw std::invalid_argument("invalid grouped columns");
    if (rule < RULE_1D || rule > RULE_4D) throw std::invalid_argument("unknown Morse rule");
    if (seg.count == 1) {
        if (x.size() != 1) throw std::invalid_argument("one entry per segment");
        morse_dense_single(codes, scales, scalars, workspace, kt, reinterpret_cast<const void*>(x[0]), xs, xt,
                           rows[0], cols_valid, 128 * seg.block_start[1], cols,
                           units == nullptr ? base[0] : 0.f, units == nullptr ? inv_base[0] : 0.f,
                           units == nullptr ? unit[0] : 0.f, units, rule, source, transposed, stream);
        return;
    }
    const long padded = 128L * seg.block_start[seg.count], tiles = (padded / 128) * (cols / 128);
    SingleArgs* p = new SingleArgs{};
    try {
        if (source == PAYLOAD) {
            if (!transposed) throw std::invalid_argument("payload sources are requantized into the transposed orientation only");
            if (x.size() != 1 || cols_valid != cols) throw std::invalid_argument("one padded payload source");
            p->kt = rotation_map_64(kt, 128L * rotations, true);
            p->x_payload = codes_map(reinterpret_cast<const void*>(x[0]), padded, cols / 2, false);
            p->x_scales = reinterpret_cast<const uint8_t*>(xs);
            p->x_tensor_scale = xt;
        } else if (source == BF16) {
            p->kt = rotation_map_64(kt, 128L * rotations, false);
            input_maps(p->x, seg, x, rows, cols_valid);
        } else {
            throw std::invalid_argument("unknown source");
        }
        if (transposed) transposed_maps(p->y, seg, codes, cols);
        else p->y_rows = codes_map(codes, padded, cols / 2, true);
        p->units = units;
        for (int e = 0; units == nullptr && e < seg.count; ++e)
            p->base[e] = base[e], p->inv_base[e] = inv_base[e], p->unit[e] = unit[e];
        p->scales = scales, p->refs = workspace + HEADER_BYTES, p->workspace = workspace;
        p->scalars = scalars, p->cols = cols, p->seg = seg;
        static uint64_t configured[3][3] = {};
        if (source == PAYLOAD) {
            auto launch = [&](auto kernel, uint64_t& flag) {
                opt_in(kernel, SINGLE_SMEM_PAYLOAD_BYTES, flag);
                kernel<<<grid_size(tiles), R2_THREADS, SINGLE_SMEM_PAYLOAD_BYTES, stream>>>(*p);
                CUDA_CHECK(cudaGetLastError());
            };
            uint64_t& flag = configured[rule][0];
            if (rule == RULE_1D) launch(grouped_requant_kernel<RULE_1D>, flag);
            else if (rule == RULE_2D) launch(grouped_requant_kernel<RULE_2D>, flag);
            else launch(grouped_requant_kernel<RULE_4D>, flag);
        } else {
            auto launch = [&](auto kernel, uint64_t& flag) {
                opt_in(kernel, SINGLE_SMEM_BF16_BYTES, flag);
                kernel<<<grid_size(tiles), THREADS, SINGLE_SMEM_BF16_BYTES, stream>>>(*p);
                CUDA_CHECK(cudaGetLastError());
            };
            const int variant = transposed ? 1 : 2;
            uint64_t& flag = configured[rule][variant];
            if (transposed) {
                if (rule == RULE_1D) launch(grouped_single_bf16_kernel<RULE_1D, true>, flag);
                else if (rule == RULE_2D) launch(grouped_single_bf16_kernel<RULE_2D, true>, flag);
                else launch(grouped_single_bf16_kernel<RULE_4D, true>, flag);
            } else {
                if (rule == RULE_1D) launch(grouped_single_bf16_kernel<RULE_1D, false>, flag);
                else if (rule == RULE_2D) launch(grouped_single_bf16_kernel<RULE_2D, false>, flag);
                else launch(grouped_single_bf16_kernel<RULE_4D, false>, flag);
            }
        }
    } catch (...) {
        delete p;
        throw;
    }
    delete p;
    const long count = padded * cols / 16;
    ConvertArgs c{{scales, nullptr}, {workspace + HEADER_BYTES, nullptr},
                  reinterpret_cast<const int*>(workspace + SHIFTS_OFFSET), {count, 0}, 4, cols / 128, seg};
    launch_grouped_convert<4>(c, count, stream);
}
