// The routed MXFP4 experts of a prompt chunk, with the pairs grouped by expert.
//
// An expert's rows are 17-byte blocks of 32 columns: an E8M0 scale and 32 E2M1 codes, the low
// nibble of code byte j column j and its high nibble column j + 16. Every E2M1 value is exact in
// BF16, so a block enters BF16 m16n8k16 products as its codes. The products of one block start from
// zero, take the block's scale in FP32 and join the row's FP32 sum in column order: a sum depends
// only on its row and its pair, not on the pairs around it.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/common/device_tier.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/gguf/ggml_bridge.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kRows = 64, kCols = 32, kPitch = kCols + 8, kWarps = 8, kStages = 3;
constexpr int kBlock = 17;
constexpr int kDefaultNarrowVariant = 4;

std::atomic<int> chosen_variant{-1};

int parse_variant() {
    const char* env = std::getenv("NINFER_MISTRAL5_NARROW");
    if (env == nullptr || *env == '\0') { return kDefaultNarrowVariant; }
    char* end        = nullptr;
    const long value = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || value < 0 || value >= narrow_variants) {
        return kDefaultNarrowVariant;
    }
    return int(value);
}

int active_variant() {
    int variant = chosen_variant.load(std::memory_order_relaxed);
    if (variant < 0) {
        variant = parse_variant();
        chosen_variant.store(variant, std::memory_order_relaxed);
    }
    return variant;
}

std::atomic<int> chosen_group{-1};

bool parse_group() {
    const char* env = std::getenv("NINFER_MISTRAL5_NARROW_GROUP");
    if (env == nullptr || *env == '\0') { return false; }
    return std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0 ||
           std::strcmp(env, "true") == 0 || std::strcmp(env, "yes") == 0;
}

bool group_enabled() {
    int enabled = chosen_group.load(std::memory_order_relaxed);
    if (enabled < 0) {
        enabled = parse_group() ? 1 : 0;
        chosen_group.store(enabled, std::memory_order_relaxed);
    }
    return enabled != 0;
}

template <bool Ldg, class T>
__device__ __forceinline__ T expert_load(const void* p) {
    if constexpr (Ldg) { return __ldg(static_cast<const T*>(p)); }
    return *static_cast<const T*>(p);
}

__device__ __forceinline__ float block_scale(unsigned exponent) {
    return exponent ? __uint_as_float(exponent << 23) : 0x1p-127f;
}

// Four codes, one a byte of `codes` from bit `shift`, as BF16 pairs.
__device__ __forceinline__ void codes_bf16(unsigned codes, int shift, unsigned& a, unsigned& b) {
    codes >>= shift;
    unsigned pick = codes & 0x07070707u;
    pick          = __byte_perm(pick | (pick >> 4), 0, 0x4420) & 0x7777u;
    // The low and the high bytes of 0, .5, 1, 1.5, 2, 3, 4 and 6.
    const unsigned low  = __byte_perm(0xC0800000u, 0xC0804000u, pick);
    const unsigned high = __byte_perm(0x3F3F3F00u, 0x40404040u, pick) | (codes & 0x08080808u) << 4;
    a                   = __byte_perm(low, high, 0x5140);
    b                   = __byte_perm(low, high, 0x7362);
}

// Block (row tile, active slot): 64 rows of one expert against its pairs, in tiles of
// 4 * WarpPairs pairs (128 pairs with 32 a warp, or 64 pairs with 16 a warp so low-pair experts
// keep more warps computing). Thread (row, quarter) unpacks eight codes of its row a step, from
// two aligned words loaded two steps ahead; the pairs' inputs arrive with cp.async.
template <int K, int N, bool Up, int WarpPairs>
__global__ void __launch_bounds__(kWarps * 32, 2)
    grouped_kernel(Weight base, const void* const* table, const int* __restrict__ bounds,
                   const int* __restrict__ sorted, const int* __restrict__ active,
                   const int* __restrict__ active_count, const B* __restrict__ x,
                   B* __restrict__ y) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    static_assert(N % kRows == 0 && K % kCols == 0 && K / kCols % 2 == 0);
    static_assert(WarpPairs % 16 == 0);
    constexpr int kPairGroups = kWarps / 2;
    constexpr int kPairs      = kPairGroups * WarpPairs;
    constexpr int kNTiles     = WarpPairs / 8;
    constexpr int kLoads      = kPairs / kRows;
    if (int(blockIdx.y) >= *active_count) { return; }
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock;
    __shared__ __align__(16) B ws[2][kRows][kPitch];
    __shared__ float scales[2][kRows];
    __shared__ __align__(16) B xs[kStages][kPairs][kPitch];
    const int e = active[blockIdx.y], begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int wm = warp & 1, wn = warp >> 1, row0 = blockIdx.x * kRows;
    const int own = tid >> 2, quarter = tid & 3;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * experts + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += (row0 + own) * kStride + 1 + 4 * quarter;

    struct Codes {
        unsigned low, high, scale;
    };

    const auto fetch = [&](Codes& c, int step) {
        if (step >= kSteps) { return; }
        const auto at = reinterpret_cast<std::uintptr_t>(w + step * kBlock);
        c.low         = *reinterpret_cast<const unsigned*>(at & ~std::uintptr_t(3));
        c.high        = *reinterpret_cast<const unsigned*>((at + 3) & ~std::uintptr_t(3));
        if (quarter == 0) { c.scale = w[step * kBlock - 1]; }
    };
    const auto unpack = [&](const Codes& c, int step) {
        if (step >= kSteps) { return; }
        const unsigned shift =
            8 * (unsigned(reinterpret_cast<std::uintptr_t>(w + step * kBlock)) & 3);
        const unsigned codes = __funnelshift_rc(c.low, c.high, shift);
        uint2 a, b;
        codes_bf16(codes, 0, a.x, a.y);
        codes_bf16(codes, 4, b.x, b.y);
        B* row                                            = ws[step & 1][own];
        *reinterpret_cast<uint2*>(row + 4 * quarter)      = a;
        *reinterpret_cast<uint2*>(row + 16 + 4 * quarter) = b;
        if (quarter == 0) { scales[step & 1][own] = block_scale(c.scale); }
    };
    for (int g = begin; g < end; g += kPairs) {
        const int n = min(kPairs, end - g);
        const B* from[kLoads];
#    pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int p = kRows * i + own;
            from[i] = p < n ? x + std::int64_t(Up ? sorted[g + p] / selected : sorted[g + p]) * K +
                                  8 * quarter
                            : nullptr;
        }
        const auto load = [&](int step) {
            if (step < kSteps) {
#    pragma unroll
                for (int i = 0; i < kLoads; ++i) {
                    if (from[i]) {
                        ops::cp_async<16, ops::Cache::cg>(
                            &xs[step % kStages][kRows * i + own][8 * quarter],
                            from[i] + step * kCols);
                    }
                }
            }
            ops::cp_commit();
        };
        const bool computes = WarpPairs * wn < n;
        float acc[2][kNTiles][4];
#    pragma unroll
        for (int m = 0; m < 2; ++m) {
#    pragma unroll
            for (int ni = 0; ni < kNTiles; ++ni) {
#    pragma unroll
                for (int r = 0; r < 4; ++r) { acc[m][ni][r] = 0.f; }
            }
        }
        const auto run = [&](int step) {
            if (!computes) { return; }
            const auto& a_rows = ws[step & 1];
            const auto& b_rows = xs[step % kStages];
            float part[2][kNTiles][4];
#    pragma unroll
            for (int m = 0; m < 2; ++m) {
#    pragma unroll
                for (int ni = 0; ni < kNTiles; ++ni) {
#    pragma unroll
                    for (int r = 0; r < 4; ++r) { part[m][ni][r] = 0.f; }
                }
            }
#    pragma unroll
            for (int k = 0; k < kCols; k += 16) {
                unsigned a[2][4], b[kNTiles][2];
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
                    ops::ldmatrix_x4(
                        a[m][0], a[m][1], a[m][2], a[m][3],
                        ops::smem_addr(
                            &a_rows[32 * wm + 16 * m + (lane & 15)][k + 8 * (lane >> 4)]));
                }
#    pragma unroll
                for (int bi = 0; bi < kNTiles; bi += 2) {
                    ops::ldmatrix_x4(
                        b[bi][0], b[bi][1], b[bi + 1][0], b[bi + 1][1],
                        ops::smem_addr(&b_rows[WarpPairs * wn + 8 * bi + (lane & 7) +
                                               8 * (lane >> 4)]
                                              [k + 8 * ((lane >> 3) & 1)]));
                }
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
#    pragma unroll
                    for (int ni = 0; ni < kNTiles; ++ni) {
                        auto& c       = part[m][ni];
                        const auto& u = a[m];
                        ops::mma_bf16(c[0], c[1], c[2], c[3], u[0], u[1], u[2], u[3], b[ni][0],
                                      b[ni][1]);
                    }
                }
            }
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float scale = scales[step & 1][32 * wm + 16 * (i / 2) + 8 * (i % 2) + gid];
#    pragma unroll
                for (int j = 0; j < 2 * kNTiles; ++j) {
                    float& sum = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                    sum        = fmaf(part[i / 2][j / 2][2 * (i % 2) + j % 2], scale, sum);
                }
            }
        };
        Codes even{}, odd{};
        __syncthreads(); // the previous pairs' last reads are done
        fetch(even, 0);
        fetch(odd, 1);
        load(0);
        load(1);
        unpack(even, 0);
        fetch(even, 2);
        const auto advance = [&](Codes& next, int step) {
            ops::cp_wait<kStages - 2>();
            __syncthreads(); // this step's rows and pairs are in place, the last step's read
            unpack(next, step + 1);
            fetch(next, step + 3);
            load(step + 2);
            run(step);
        };
        for (int step = 0; step < kSteps; step += 2) {
            advance(odd, step);
            advance(even, step + 1);
        }
        if (!computes) { continue; }
#    pragma unroll
        for (int j = 0; j < 2 * kNTiles; ++j) {
            const int p = WarpPairs * wn + 8 * (j / 2) + 2 * tig + j % 2;
            if (p >= n) { continue; }
            B* out = y + std::int64_t(sorted[g + p]) * N + row0 + 32 * wm + gid;
#    pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float sum                 = acc[i / 2][j / 2][2 * (i % 2) + j % 2];
                out[16 * (i / 2) + 8 * (i % 2)] = __float2bfloat16_rn(Up ? relu2(sum) : sum);
            }
        }
    }
#endif
}

// The same grouping without tensor cores: eight rows a block, 32 pairs at a time, lane l
// multiplying columns [8 l, 8 l + 8) of every 256. A row's codes are decoded once for its pairs.
template <int K, int N, bool Up>
__global__ void __launch_bounds__(128)
    grouped_simt_kernel(Weight base, const void* const* table, const int* __restrict__ bounds,
                        const int* __restrict__ sorted, const int* __restrict__ active,
                        const int* __restrict__ active_count, const B* __restrict__ x,
                        B* __restrict__ y) {
    if (int(blockIdx.y) >= *active_count) { return; }
    constexpr int kStride = K / kCols * kBlock, kGroup = 32, kPiece = 256;
    static_assert(K % kPiece == 0 && N % 8 == 0);
    __shared__ __align__(16) B xs[kGroup][kPiece];
    const int e = active[blockIdx.y], begin = bounds[e], end = bounds[e + 1];
    const int tid = threadIdx.x, lane = tid & 31, row0 = blockIdx.x * 8 + 2 * (tid >> 5);
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * experts + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += row0 * kStride + lane / 4 * kBlock;
    const int byte = 1 + 8 * (lane & 1), shift = lane & 2 ? 4 : 0;
    for (int g = begin; g < end; g += kGroup) {
        const int n = min(kGroup, end - g);
        float acc[2][kGroup];
#pragma unroll
        for (int i = 0; i < 2 * kGroup; ++i) { acc[i / kGroup][i % kGroup] = 0.f; }
        for (int c = 0; c < K; c += kPiece) {
            __syncthreads();
            for (int i = tid; i < n * (kPiece / 8); i += 128) {
                const int p = i / (kPiece / 8), v = i % (kPiece / 8);
                const std::int64_t from =
                    std::int64_t(Up ? sorted[g + p] / selected : sorted[g + p]);
                reinterpret_cast<uint4*>(xs[p])[v] =
                    *reinterpret_cast<const uint4*>(x + from * K + c + 8 * v);
            }
            __syncthreads();
            float wf[2][8];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const auto* block = w + r * kStride + c / kCols * kBlock;
                const float scale = block_scale(block[0]);
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    unsigned codes = 0, a, b;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        codes |= unsigned(block[byte + 4 * i + j]) << 8 * j;
                    }
                    codes_bf16(codes, shift, a, b);
                    const float2 p = pair_of(a), q = pair_of(b);
                    wf[r][4 * i] = p.x * scale, wf[r][4 * i + 1] = p.y * scale;
                    wf[r][4 * i + 2] = q.x * scale, wf[r][4 * i + 3] = q.y * scale;
                }
            }
#pragma unroll
            for (int p = 0; p < kGroup; ++p) {
                if (p >= n) { break; }
                const uint4 bits  = reinterpret_cast<const uint4*>(xs[p])[lane];
                const float2 f[4] = {pair_of(bits.x), pair_of(bits.y), pair_of(bits.z),
                                     pair_of(bits.w)};
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[r][p] = fmaf(wf[r][2 * j], f[j].x, acc[r][p]);
                        acc[r][p] = fmaf(wf[r][2 * j + 1], f[j].y, acc[r][p]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int p = 0; p < kGroup; ++p) {
                if (p >= n) { break; }
                const float sum = warp_sum(acc[r][p]);
                if (!lane) {
                    y[std::int64_t(sorted[g + p]) * N + row0 + r] =
                        __float2bfloat16_rn(Up ? relu2(sum) : sum);
                }
            }
        }
    }
}

// A few pairs, those with an expert (an ID of -1: another stage's pair): block (row tile, pair), 32
// rows of one expert against one input. Thread (row, quarter) holds eight of the row's 32 columns
// modulo 32 as FP32 sums of their own, which end in one fixed tree; it loads the codes of Ahead
// blocks at a time. The CPU's rows (cpu_rows.h) are these bit for bit: every weight is exact, and
// each sum one fused operation a column.
template <int K, int N, bool Up, bool Ldg, int Ahead>
__global__ void __launch_bounds__(128)
    narrow_kernel(Weight base, const void* const* table, const int* __restrict__ ids,
                  const B* __restrict__ x, B* __restrict__ y) {
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock, kAhead = Ahead, kTile = 32;
    static_assert(kSteps % kAhead == 0 && N % kTile == 0);
    __shared__ __align__(16) float xs[K];
    const int tid = threadIdx.x, pair = blockIdx.y, e = ids[pair];
    if (e < 0) { return; }
    const int row = blockIdx.x * kTile + (tid >> 2), quarter = tid & 3;
    const auto* from =
        reinterpret_cast<const uint2*>(x + std::int64_t(Up ? pair / selected : pair) * K);
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * experts + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += row * kStride;
    for (int i = tid; i < K / 4; i += 128) {
        const uint2 bits = from[i];
        const float2 a = pair_of(bits.x), b = pair_of(bits.y);
        reinterpret_cast<float4*>(xs)[i] = {a.x, a.y, b.x, b.y};
    }
    float acc[2][4] = {};
    __syncthreads();
    for (int first = 0; first < kSteps; first += kAhead) {
        unsigned low[kAhead], high[kAhead], scale[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const auto* block = w + (first + i) * kBlock;
            const auto at     = reinterpret_cast<std::uintptr_t>(block + 1 + 4 * quarter);
            low[i]            = expert_load<Ldg, unsigned>(
                reinterpret_cast<const void*>(at & ~std::uintptr_t(3)));
            high[i]           = expert_load<Ldg, unsigned>(
                reinterpret_cast<const void*>((at + 3) & ~std::uintptr_t(3)));
            scale[i]          = expert_load<Ldg, unsigned char>(block);
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const auto at        = reinterpret_cast<std::uintptr_t>(w + (first + i) * kBlock + 1);
            const unsigned codes = __funnelshift_rc(low[i], high[i], 8 * (unsigned(at) & 3));
            const float s        = block_scale(scale[i]);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float4 v = *reinterpret_cast<const float4*>(
                    &xs[(first + i) * kCols + 16 * half + 4 * quarter]);
                unsigned a, b;
                codes_bf16(codes, 4 * half, a, b);
                const float2 p = pair_of(a), q = pair_of(b);
                acc[half][0] = __fmaf_rn(__fmul_rn(p.x, s), v.x, acc[half][0]);
                acc[half][1] = __fmaf_rn(__fmul_rn(p.y, s), v.y, acc[half][1]);
                acc[half][2] = __fmaf_rn(__fmul_rn(q.x, s), v.z, acc[half][2]);
                acc[half][3] = __fmaf_rn(__fmul_rn(q.y, s), v.w, acc[half][3]);
            }
        }
    }
    float sum = ((acc[0][0] + acc[1][0]) + (acc[0][1] + acc[1][1])) +
                ((acc[0][2] + acc[1][2]) + (acc[0][3] + acc[1][3]));
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    if (!quarter) { y[std::int64_t(pair) * N + row] = __float2bfloat16_rn(Up ? relu2(sum) : sum); }
}

// The four-thread narrow kernel with each expert's pairs grouped: only the block of an expert's
// first pair computes, for that pair and every later one routed to the same expert, two at a time.
// Each pair keeps its own accumulators and sum order, so outputs match narrow_kernel bit for bit.
template <int K, int N, bool Up, bool Ldg, int Ahead>
__global__ void __launch_bounds__(128)
    narrow_group_kernel(Weight base, const void* const* table, const int* __restrict__ ids,
                        const B* __restrict__ x, B* __restrict__ y) {
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock, kAhead = Ahead, kTile = 32;
    constexpr int kTogether = 2;
    static_assert(kSteps % kAhead == 0 && N % kTile == 0);
    __shared__ __align__(16) float xs[kTogether][K];
    __shared__ int list[grouped_pairs], members;
    const int tid = threadIdx.x, pair = blockIdx.y, pairs = int(gridDim.y), e = ids[pair];
    if (e < 0) { return; }
    bool seen = false;
    for (int q = tid; q < pair; q += 128) { seen |= ids[q] == e; }
    if (__syncthreads_or(seen)) { return; }
    if (tid < 32) {
        int c = 0;
        for (int first = pair; first < pairs; first += 32) {
            const int q          = first + tid;
            const bool same      = q < pairs && ids[q] == e;
            const unsigned found = __ballot_sync(0xffffffffU, same);
            if (same) { list[c + __popc(found & ((1U << tid) - 1))] = q; }
            c += __popc(found);
        }
        if (!tid) { members = c; }
    }
    __syncthreads();
    const int row = blockIdx.x * kTile + (tid >> 2), quarter = tid & 3;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * experts + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += row * kStride;
    for (int done = 0; done < members; done += kTogether) {
        const int now = min(kTogether, members - done);
        for (int g = 0; g < now; ++g) {
            const int p      = list[done + g];
            const auto* from = reinterpret_cast<const uint2*>(
                x + std::int64_t(Up ? p / selected : p) * K);
            for (int i = tid; i < K / 4; i += 128) {
                const uint2 bits = from[i];
                const float2 a = pair_of(bits.x), b = pair_of(bits.y);
                reinterpret_cast<float4*>(xs[g])[i] = {a.x, a.y, b.x, b.y};
            }
        }
        __syncthreads();
        float acc[kTogether][2][4] = {};
        for (int first = 0; first < kSteps; first += kAhead) {
            unsigned low[kAhead], high[kAhead], scale[kAhead];
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                const auto* block = w + (first + i) * kBlock;
                const auto at     = reinterpret_cast<std::uintptr_t>(block + 1 + 4 * quarter);
                low[i]            = expert_load<Ldg, unsigned>(
                    reinterpret_cast<const void*>(at & ~std::uintptr_t(3)));
                high[i]           = expert_load<Ldg, unsigned>(
                    reinterpret_cast<const void*>((at + 3) & ~std::uintptr_t(3)));
                scale[i]          = expert_load<Ldg, unsigned char>(block);
            }
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                const auto at        = reinterpret_cast<std::uintptr_t>(w + (first + i) * kBlock + 1);
                const unsigned codes = __funnelshift_rc(low[i], high[i], 8 * (unsigned(at) & 3));
                const float s        = block_scale(scale[i]);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    unsigned a, b;
                    codes_bf16(codes, 4 * half, a, b);
                    const float2 p = pair_of(a), q = pair_of(b);
                    const float w0 = __fmul_rn(p.x, s), w1 = __fmul_rn(p.y, s),
                                w2 = __fmul_rn(q.x, s), w3 = __fmul_rn(q.y, s);
#pragma unroll
                    for (int g = 0; g < kTogether; ++g) {
                        if (g < now) {
                            const float4 v = *reinterpret_cast<const float4*>(
                                &xs[g][(first + i) * kCols + 16 * half + 4 * quarter]);
                            acc[g][half][0] = __fmaf_rn(w0, v.x, acc[g][half][0]);
                            acc[g][half][1] = __fmaf_rn(w1, v.y, acc[g][half][1]);
                            acc[g][half][2] = __fmaf_rn(w2, v.z, acc[g][half][2]);
                            acc[g][half][3] = __fmaf_rn(w3, v.w, acc[g][half][3]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < kTogether; ++g) {
            float sum = ((acc[g][0][0] + acc[g][1][0]) + (acc[g][0][1] + acc[g][1][1])) +
                        ((acc[g][0][2] + acc[g][1][2]) + (acc[g][0][3] + acc[g][1][3]));
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            if (g < now && !quarter) {
                y[std::int64_t(list[done + g]) * N + row] =
                    __float2bfloat16_rn(Up ? relu2(sum) : sum);
            }
        }
        __syncthreads();
    }
}

// Eight threads a row (16 rows a block), two lanes a quarter: lane (quarter, half) holds four of
// the quarter's eight accumulators and loads one aligned code word, exchanging the next word with
// its partner. The pair's per-position sums and the quarter tree are formed with shuffles in the
// four-thread kernel's order, so the result is that kernel's bit for bit with twice the warps.
template <int K, int N, bool Up, bool Ldg, int Ahead>
__global__ void __launch_bounds__(128)
    narrow_split8_kernel(Weight base, const void* const* table, const int* __restrict__ ids,
                         const B* __restrict__ x, B* __restrict__ y) {
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock, kAhead = Ahead, kTile = 16;
    static_assert(kSteps % kAhead == 0 && N % kTile == 0);
    __shared__ __align__(16) float xs[K];
    const int tid = threadIdx.x, pair = blockIdx.y, e = ids[pair];
    if (e < 0) { return; }
    const int row = blockIdx.x * kTile + (tid >> 3), within = tid & 7;
    const int quarter = within >> 1, half = within & 1;
    const auto* from =
        reinterpret_cast<const uint2*>(x + std::int64_t(Up ? pair / selected : pair) * K);
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * experts + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += row * kStride;
    for (int i = tid; i < K / 4; i += 128) {
        const uint2 bits = from[i];
        const float2 a = pair_of(bits.x), b = pair_of(bits.y);
        reinterpret_cast<float4*>(xs)[i] = {a.x, a.y, b.x, b.y};
    }
    float acc[4] = {};
    __syncthreads();
    for (int first = 0; first < kSteps; first += kAhead) {
        unsigned word[kAhead], scale[kAhead];
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const auto* block = w + (first + i) * kBlock;
            const auto at     = reinterpret_cast<std::uintptr_t>(block + 1 + 4 * quarter);
            const auto low_at = at & ~std::uintptr_t(3);
            const auto addr   = low_at + ((half && (at & 3)) ? 4 : 0);
            word[i]           = expert_load<Ldg, unsigned>(reinterpret_cast<const void*>(addr));
            scale[i]          = expert_load<Ldg, unsigned char>(block);
        }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            const unsigned partner = __shfl_xor_sync(0xffffffffu, word[i], 1);
            const unsigned low = half ? partner : word[i];
            const unsigned high = half ? word[i] : partner;
            const auto at       = reinterpret_cast<std::uintptr_t>(w + (first + i) * kBlock + 1);
            const unsigned codes = __funnelshift_rc(low, high, 8 * (unsigned(at) & 3));
            const float s        = block_scale(scale[i]);
            const float4 v       = *reinterpret_cast<const float4*>(
                &xs[(first + i) * kCols + 16 * half + 4 * quarter]);
            unsigned a, b;
            codes_bf16(codes, 4 * half, a, b);
            const float2 p = pair_of(a), q = pair_of(b);
            acc[0] = __fmaf_rn(__fmul_rn(p.x, s), v.x, acc[0]);
            acc[1] = __fmaf_rn(__fmul_rn(p.y, s), v.y, acc[1]);
            acc[2] = __fmaf_rn(__fmul_rn(q.x, s), v.z, acc[2]);
            acc[3] = __fmaf_rn(__fmul_rn(q.y, s), v.w, acc[3]);
        }
    }
    float pair_sum[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float other = __shfl_xor_sync(0xffffffffu, acc[i], 1);
        pair_sum[i]       = half ? other + acc[i] : acc[i] + other;
    }
    float sum = (pair_sum[0] + pair_sum[1]) + (pair_sum[2] + pair_sum[3]);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    sum += __shfl_xor_sync(0xffffffffu, sum, 4);
    if (!within) { y[std::int64_t(pair) * N + row] = __float2bfloat16_rn(Up ? relu2(sum) : sum); }
}

// The eight-thread narrow kernel with each expert's pairs grouped, two pairs at a time. The
// per-pair accumulation and shuffle tree match narrow_split8_kernel bit for bit.
template <int K, int N, bool Up, bool Ldg, int Ahead>
__global__ void __launch_bounds__(128)
    narrow_group_split8_kernel(Weight base, const void* const* table, const int* __restrict__ ids,
                               const B* __restrict__ x, B* __restrict__ y) {
    constexpr int kSteps = K / kCols, kStride = kSteps * kBlock, kAhead = Ahead, kTile = 16;
    constexpr int kTogether = 2;
    static_assert(kSteps % kAhead == 0 && N % kTile == 0);
    __shared__ __align__(16) float xs[kTogether][K];
    __shared__ int list[grouped_pairs], members;
    const int tid = threadIdx.x, pair = blockIdx.y, pairs = int(gridDim.y), e = ids[pair];
    if (e < 0) { return; }
    bool seen = false;
    for (int q = tid; q < pair; q += 128) { seen |= ids[q] == e; }
    if (__syncthreads_or(seen)) { return; }
    if (tid < 32) {
        int c = 0;
        for (int first = pair; first < pairs; first += 32) {
            const int q          = first + tid;
            const bool same      = q < pairs && ids[q] == e;
            const unsigned found = __ballot_sync(0xffffffffU, same);
            if (same) { list[c + __popc(found & ((1U << tid) - 1))] = q; }
            c += __popc(found);
        }
        if (!tid) { members = c; }
    }
    __syncthreads();
    const int row = blockIdx.x * kTile + (tid >> 3), within = tid & 7;
    const int quarter = within >> 1, half = within & 1;
    const auto* w = table ? static_cast<const unsigned char*>(table[(Up ? 0 : 3) * experts + e])
                          : static_cast<const unsigned char*>(base) + std::int64_t(e) * N * kStride;
    w += row * kStride;
    for (int done = 0; done < members; done += kTogether) {
        const int now = min(kTogether, members - done);
        for (int g = 0; g < now; ++g) {
            const int p      = list[done + g];
            const auto* from = reinterpret_cast<const uint2*>(
                x + std::int64_t(Up ? p / selected : p) * K);
            for (int i = tid; i < K / 4; i += 128) {
                const uint2 bits = from[i];
                const float2 a = pair_of(bits.x), b = pair_of(bits.y);
                reinterpret_cast<float4*>(xs[g])[i] = {a.x, a.y, b.x, b.y};
            }
        }
        __syncthreads();
        float acc[kTogether][4] = {};
        for (int first = 0; first < kSteps; first += kAhead) {
            unsigned word[kAhead], scale[kAhead];
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                const auto* block = w + (first + i) * kBlock;
                const auto at     = reinterpret_cast<std::uintptr_t>(block + 1 + 4 * quarter);
                const auto low_at = at & ~std::uintptr_t(3);
                const auto addr   = low_at + ((half && (at & 3)) ? 4 : 0);
                word[i]           = expert_load<Ldg, unsigned>(reinterpret_cast<const void*>(addr));
                scale[i]          = expert_load<Ldg, unsigned char>(block);
            }
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
                const unsigned partner = __shfl_xor_sync(0xffffffffu, word[i], 1);
                const unsigned low = half ? partner : word[i];
                const unsigned high = half ? word[i] : partner;
                const auto at       = reinterpret_cast<std::uintptr_t>(w + (first + i) * kBlock + 1);
                const unsigned codes = __funnelshift_rc(low, high, 8 * (unsigned(at) & 3));
                const float s        = block_scale(scale[i]);
                unsigned a, b;
                codes_bf16(codes, 4 * half, a, b);
                const float2 p = pair_of(a), q = pair_of(b);
                const float w0 = __fmul_rn(p.x, s), w1 = __fmul_rn(p.y, s),
                            w2 = __fmul_rn(q.x, s), w3 = __fmul_rn(q.y, s);
#pragma unroll
                for (int g = 0; g < kTogether; ++g) {
                    if (g < now) {
                        const float4 v = *reinterpret_cast<const float4*>(
                            &xs[g][(first + i) * kCols + 16 * half + 4 * quarter]);
                        acc[g][0] = __fmaf_rn(w0, v.x, acc[g][0]);
                        acc[g][1] = __fmaf_rn(w1, v.y, acc[g][1]);
                        acc[g][2] = __fmaf_rn(w2, v.z, acc[g][2]);
                        acc[g][3] = __fmaf_rn(w3, v.w, acc[g][3]);
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < kTogether; ++g) {
            float pair_sum[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float other = __shfl_xor_sync(0xffffffffu, acc[g][i], 1);
                pair_sum[i]       = half ? other + acc[g][i] : acc[g][i] + other;
            }
            float sum = (pair_sum[0] + pair_sum[1]) + (pair_sum[2] + pair_sum[3]);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2);
            sum += __shfl_xor_sync(0xffffffffu, sum, 4);
            if (g < now && !within) {
                y[std::int64_t(list[done + g]) * N + row] =
                    __float2bfloat16_rn(Up ? relu2(sum) : sum);
            }
        }
        __syncthreads();
    }
}

// The projection's variant: 4-lane base, or its __ldg / read-ahead modes and the 8-lane split.
template <int K, int N, bool Up>
void launch_narrow(const Layer& l, const void* const* table, const int* ids, const B* input,
                   B* output, int n, int variant, cudaStream_t stream) {
    constexpr int kSteps = K / kCols;
    const auto base = [&]<bool Ldg, int Want>() {
        constexpr int Ahead = kSteps % Want == 0 ? Want : 8;
        static_assert(kSteps % Ahead == 0);
        narrow_kernel<K, N, Up, Ldg, Ahead><<<dim3(N / 32, n * selected), 128, 0, stream>>>(
            Up ? l.w1 : l.w2, table, ids, input, output);
    };
    const auto split = [&]<bool Ldg, int Want>() {
        constexpr int Ahead = kSteps % Want == 0 ? Want : 8;
        static_assert(kSteps % Ahead == 0 && N % 16 == 0);
        narrow_split8_kernel<K, N, Up, Ldg, Ahead><<<dim3(N / 16, n * selected), 128, 0, stream>>>(
            Up ? l.w1 : l.w2, table, ids, input, output);
    };
    switch (variant) {
    case 0:
        base.template operator()<false, 8>();
        break;
    case 1:
        base.template operator()<true, 8>();
        break;
    case 2:
        base.template operator()<true, 16>();
        break;
    case 3:
        split.template operator()<true, 8>();
        break;
    case 4:
        if constexpr (Up) {
            if (group_enabled()) {
                static_assert(kSteps % 8 == 0);
                narrow_group_kernel<K, N, Up, true, 8>
                    <<<dim3(N / 32, n * selected), 128, 0, stream>>>(Up ? l.w1 : l.w2, table,
                                                                      ids, input, output);
            } else {
                base.template operator()<true, 8>();
            }
        } else {
            if (group_enabled()) {
                static_assert(kSteps % 8 == 0 && N % 16 == 0);
                narrow_group_split8_kernel<K, N, Up, true, 8>
                    <<<dim3(N / 16, n * selected), 128, 0, stream>>>(Up ? l.w1 : l.w2, table,
                                                                      ids, input, output);
            } else {
                split.template operator()<true, 8>();
            }
        }
        break;
    default:
        split.template operator()<true, 16>();
        break;
    }
}

// Block p: the CPU's row of pair p, which neither stage of the call computed.
__global__ void take_kernel(const uint4* from, uint4* to, const int* cached, const int* missing,
                            const int* cpu) {
    const int p = blockIdx.x;
    if (!*cpu || cached[p] >= 0 || missing[p] >= 0) { return; }
    const int i = p * (latent / 8) + threadIdx.x;
    to[i]       = from[i];
}

// Volta's FP32 products of the pairs' rows to BF16, squared ReLU first for the up products.
template <bool Up>
__global__ void volta_round_kernel(const float4* from, uint2* to, std::int64_t quads) {
    for (std::int64_t i = blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x; i < quads;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        float4 v = from[i];
        if (Up) { v = make_float4(relu2(v.x), relu2(v.y), relu2(v.z), relu2(v.w)); }
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
        to[i] = make_uint2(*reinterpret_cast<const unsigned*>(&a),
                           *reinterpret_cast<const unsigned*>(&b));
    }
}

std::size_t round256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

// Volta's part of the workspace after the routing: an FP16 plane of the pairs' inputs, then their
// FP32 products; the down product's plane takes the up products' place.
std::size_t volta_bytes(int pairs) {
    const auto plane = [&](int k) {
        return round256(ops::gguf::moe_matrix_activation_bytes(k, pairs));
    };
    return std::max(plane(latent) + std::size_t(pairs) * width * sizeof(float),
                    plane(width) + std::size_t(pairs) * latent * sizeof(float));
}

// The routed experts on Volta's FP16 tensor cores through the GGUF MoE matrix kernel
// (ggml_bridge_sm70.cuh): each pair's input in an FP16 plane with a power-of-two factor per column,
// the blocks' values in FP16 (every E2M1 value times a scale from 2^-23 to 2^13 is exact there),
// FP32 sums. The table's experts carry the zero tail the MXFP4 decoder reads past a row's last
// block.
void volta_experts(const void* const* table, const ops::gguf::MoeRouting& r, int slots,
                   const B* input, B* intermediate, B* products, std::byte* space, int pairs,
                   cudaStream_t stream) {
    const auto product = [&]<bool Up>(const void* const* experts, int rows, int k, const B* x,
                                      B* out) {
        const auto plan = ops::gguf::moe_matrix_activation(ops::gguf::GgmlType::MXFP4, k, false);
        ops::gguf::quantize_moe_matrix_activation(plan, x, r, pairs, Up ? selected : 1, space,
                                                  stream);
        auto* sums = reinterpret_cast<float*>(
            space + round256(ops::gguf::moe_matrix_activation_bytes(k, pairs)));
        const ops::gguf::MoeTable bank{.experts   = experts,
                                       .row_bytes = std::int64_t(k / 32 * kBlock),
                                       .rows      = rows,
                                       .k         = k};
        ops::gguf::moe_matrix_product(ops::gguf::GgmlType::MXFP4, bank, r, slots, pairs, false,
                                      space, sums, stream);
        const std::int64_t quads = std::int64_t(pairs) * rows / 4;
        const int blocks         = int(std::min<std::int64_t>((quads + 255) / 256, 8192));
        volta_round_kernel<Up><<<blocks, 256, 0, stream>>>(reinterpret_cast<const float4*>(sums),
                                                           reinterpret_cast<uint2*>(out), quads);
        CUDA_CHECK(cudaGetLastError());
    };
    product.template operator()<true>(table, width, latent, input, intermediate);
    product.template operator()<false>(table + 3 * experts, latent, width, intermediate, products);
}

} // namespace

void take_rows(const void* rows, B* products, const int* cached, const int* missing, const int* cpu,
               int n, cudaStream_t stream) {
    take_kernel<<<n * selected, latent / 8, 0, stream>>>(
        static_cast<const uint4*>(rows), reinterpret_cast<uint4*>(products), cached, missing, cpu);
    CUDA_CHECK(cudaGetLastError());
}

void set_narrow_variant(int variant) {
    if (variant >= narrow_variants) {
        throw std::invalid_argument("Mistral 5 experts: unknown narrow variant");
    }
    chosen_variant.store(variant, std::memory_order_relaxed);
}

int narrow_variant() { return active_variant(); }

// 0 disables pair grouping, 1 enables it, -1 restores NINFER_MISTRAL5_NARROW_GROUP/default off.
void set_narrow_group(int enabled) {
    if (enabled != -1 && enabled != 0 && enabled != 1) {
        throw std::invalid_argument("Mistral 5 experts: narrow group must be -1, 0 or 1");
    }
    chosen_group.store(enabled, std::memory_order_relaxed);
}

int narrow_group() { return group_enabled() ? 1 : 0; }

void narrow_experts(const Layer& l, const void* const* table, const int* ids, const B* input,
                    B* intermediate, B* products, int n, cudaStream_t stream) {
    const int variant = active_variant();
    launch_narrow<latent, width, true>(l, table, ids, input, intermediate, n, variant, stream);
    launch_narrow<width, latent, false>(l, table, ids, intermediate, products, n, variant, stream);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t expert_workspace_bytes(int n) {
    const int pairs = n * selected;
    return round256(ops::gguf::moe_routing_bytes(experts, pairs)) +
           (ops::current_device_volta() ? volta_bytes(pairs) : 0);
}

void grouped_experts(const Layer& l, const void* const* table, const int* ids, const B* input,
                     B* intermediate, B* products, void* workspace, int n, cudaStream_t stream,
                     int tile_pairs) {
    const int pairs = n * selected;
    const auto r    = ops::gguf::moe_sort_routes(ids, pairs, experts, workspace, stream);
    const int slots = std::min(pairs, experts);
    if (table && ops::current_device_volta()) {
        auto* space = static_cast<std::byte*>(workspace) +
                      round256(ops::gguf::moe_routing_bytes(experts, pairs));
        volta_experts(table, r, slots, input, intermediate, products, space, pairs, stream);
        return;
    }
    const auto tier = ops::current_device_tier();
    if (tier == ops::DeviceTier::Ampere || tier == ops::DeviceTier::Blackwell) {
        int tile = tile_pairs;
        bool choose = false;
        if (tile == 0) {
            if (const char* value = std::getenv("NINFER_MISTRAL5_GROUPED_TILE")) {
                if (std::strcmp(value, "64") == 0) { tile = 64; }
                else if (std::strcmp(value, "128") == 0) { tile = 128; }
                else if (std::strcmp(value, "auto") == 0) { choose = true; }
            }
        }
        if (tile == 0) {
            tile = choose && pairs <= 64 * slots ? 64 : 128;
        }
        if (tile == 64) {
            grouped_kernel<latent, width, true, 16>
                <<<dim3(width / kRows, slots), kWarps * 32, 0, stream>>>(
                    l.w1, table, r.bounds, r.sorted, r.active, r.active_count, input, intermediate);
            grouped_kernel<width, latent, false, 16>
                <<<dim3(latent / kRows, slots), kWarps * 32, 0, stream>>>(
                    l.w2, table, r.bounds, r.sorted, r.active, r.active_count, intermediate,
                    products);
        } else {
            grouped_kernel<latent, width, true, 32>
                <<<dim3(width / kRows, slots), kWarps * 32, 0, stream>>>(
                    l.w1, table, r.bounds, r.sorted, r.active, r.active_count, input, intermediate);
            grouped_kernel<width, latent, false, 32>
                <<<dim3(latent / kRows, slots), kWarps * 32, 0, stream>>>(
                    l.w2, table, r.bounds, r.sorted, r.active, r.active_count, intermediate,
                    products);
        }
    } else {
        grouped_simt_kernel<latent, width, true><<<dim3(width / 8, slots), 128, 0, stream>>>(
            l.w1, table, r.bounds, r.sorted, r.active, r.active_count, input, intermediate);
        grouped_simt_kernel<width, latent, false><<<dim3(latent / 8, slots), 128, 0, stream>>>(
            l.w2, table, r.bounds, r.sorted, r.active, r.active_count, intermediate, products);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
