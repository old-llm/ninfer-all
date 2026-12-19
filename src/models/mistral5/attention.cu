// The sparse attention of a prompt chunk: sixteen query heads a token over one key and value head,
// on the 2048 positions its four index heads score highest.
#include "models/mistral5/kv_rows.cuh"

#include "core/device_launch.h"
#include "ops/common/device_multiprocessors.h"
#include "ops/common/device_tier.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace ninfer::models::mistral5::kernels {
namespace {

using ops::Cache;
using ops::cp_async;
using ops::cp_commit;
using ops::cp_wait;
using ops::ldmatrix_x2;
using ops::ldmatrix_x4;
using ops::ldmatrix_x4_t;
using ops::mma_bf16;
using ops::smem_addr;

__device__ __forceinline__ unsigned sortable(float f) {
    const unsigned u = __float_as_uint(f);
    return u ^ ((u & 0x80000000U) ? ~0U : 0x80000000U);
}

// ---- Scores -------------------------------------------------------------------------------------
// Block (x, y): sixteen tokens against every gridDim.x-th tile of 64 keys. The tokens' four heads
// lie eight rows apart in shared memory, so that one thread holds all four dots of its token and
// adds their weighted positive parts in head order. After the scores come the largest of every 32.
constexpr int kIndexTokens = 16, kIndexKeys = 64, kIndexPitch = 136;

// FP8 rows reach shared memory through registers: a thread loads its four 16-code pieces of the
// next tile while the block scores this one, and widens them to BF16 after.
// IndexMode: 0 coded rows in `cache`, 1 BF16 rows in `cache`, 2 coded streamed index array.
// Mode 3 (the old BF16 streamed index array) is retired: streamed layers keep their index keys
// coded (E4M3 codes and one exponent byte a position), including the BF16-form MTP layer, whose
// index keys store rounds to E4M3 and therefore fit the coded form without loss.
template <int IndexMode>
__global__ void __launch_bounds__(256)
    index_tc_kernel(Attention a, const void* __restrict__ cache, const int* position, int first,
                    int rows, int keys_end, int stride) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    constexpr bool Coded = IndexMode == 0 || IndexMode == 2;
    static_assert(kIndexKeys == 4 * kIndexTokens);
    __shared__ __align__(16) B ks[2][kIndexKeys][kIndexPitch]; // the queries first, then keys
    __shared__ unsigned warp_largest[2][4][8]; // [row half][key quarter][token in half]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const int wm = warp & 1, wn = warp >> 1;
    const int t0     = first + int(blockIdx.y) * kIndexTokens;
    const int tokens = min(kIndexTokens, rows - int(blockIdx.y) * kIndexTokens);
    const int end    = *position + t0 + tokens; // of the last token
    const auto load  = [&](int tile) {
        if (tile * kIndexKeys < end) {
#    pragma unroll
            for (int i = 0; i < kIndexKeys * 16 / 256; ++i) {
                const int row = (i * 256 + tid) / 16, piece = tid % 16;
                if (tile * kIndexKeys + row >= end) { continue; } // past the cache's capacity
                const std::int64_t r = std::int64_t(tile * kIndexKeys + row);
                const B* from = IndexMode == 1
                                    ? static_cast<const B*>(cache) + r * cache_width + 512 + 8 * piece
                                    : reinterpret_cast<const B*>(a.index_codes) + r * 128 + 8 * piece;
                cp_async<16, Cache::cg>(&ks[tile / gridDim.x & 1][row][8 * piece], from);
            }
        }
        cp_commit();
    };
    constexpr int kCodePieces = kIndexKeys * 8 / 256;
    uint4 codes[kCodePieces];
    unsigned scale[kCodePieces];
    const RowLayout layout = row_layout(a.form);
    const auto fetch       = [&](int tile) {
#    pragma unroll
        for (int i = 0; i < kCodePieces; ++i) {
            const int piece = i * 256 + tid, key = tile * kIndexKeys + piece / 8;
            codes[i]        = make_uint4(0, 0, 0, 0);
            scale[i]        = 0;
            if (key < end) {
                if constexpr (IndexMode == 2) {
                    codes[i] = __ldcg(reinterpret_cast<const uint4*>(
                        a.index_codes + std::int64_t(key) * 128 + 16 * (piece % 8)));
                    scale[i] = a.index_scales != nullptr ? a.index_scales[key] : 0U;
                } else {
                    const auto* row =
                        static_cast<const unsigned char*>(cache) + std::int64_t(key) * layout.bytes;
                    codes[i] = __ldcg(
                        reinterpret_cast<const uint4*>(row + layout.index + 16 * (piece % 8)));
                    scale[i] = row[layout.index_scale];
                }
            }
        }
    };
    const auto put = [&](int buffer) {
#    pragma unroll
        for (int i = 0; i < kCodePieces; ++i) {
            const int piece = i * 256 + tid;
            uint4 lo, hi;
            widen16(codes[i], scale[i], lo, hi);
            auto* to = &ks[buffer][piece / 8][16 * (piece % 8)];
            *reinterpret_cast<uint4*>(to)     = lo;
            *reinterpret_cast<uint4*>(to + 8) = hi;
        }
    };
    auto& qs = ks[0];
    for (int i = tid; i < 4 * kIndexTokens * 16; i += 256) {
        const int row = i / 16, piece = i % 16, token = row / 32 * 8 + row % 8, h = row % 32 / 8;
        *reinterpret_cast<uint4*>(&qs[row][8 * piece]) =
            token < tokens ? *reinterpret_cast<const uint4*>(
                                 a.idx_q + (std::int64_t(4) * (t0 + token) + h) * 128 + 8 * piece)
                           : make_uint4(0, 0, 0, 0);
    }
    const int token = 8 * wm + g;
    float w[4];
#    pragma unroll
    for (int h = 0; h < 4; ++h) {
        w[h] = token < tokens ? get(a.idx_weight, 4 * (t0 + token) + h) : 0.f;
    }
    auto* scores = a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens + token) * stride;
    // A warp's 32 query rows are the four heads of eight tokens: tokens 8..15 are zero when fewer
    // than nine tokens are scored, so that wm half skips the MMAs and stores (its threads still
    // load the keys the active half shares).
    const bool active = wm * 8 < tokens;
    unsigned q[8][2][4];
    __syncthreads();
    if (active) {
#    pragma unroll
        for (int i = 0; i < 16; ++i) {
            auto& r = q[i / 2][i % 2];
            ldmatrix_x4(
                r[0], r[1], r[2], r[3],
                smem_addr(&qs[32 * wm + 16 * (i % 2) + (lane & 15)]
                              [16 * (i / 2) + 8 * (lane >> 4)]));
        }
    }
    __syncthreads(); // every warp holds its queries
    int tile = blockIdx.x;
    if constexpr (Coded) {
        fetch(tile);
        put(0);
    } else {
        load(tile);
    }
    for (; tile * kIndexKeys < end; tile += gridDim.x) {
        if constexpr (Coded) {
            __syncthreads(); // this tile is in place, and the one before it is read
            fetch(tile + gridDim.x);
        } else {
            cp_wait<0>();
            __syncthreads(); // this tile has landed, and the one before it is read
            load(tile + gridDim.x);
        }
        if (active) {
            const auto& keys = ks[tile / gridDim.x & 1];
            float c[2][2][4];
#    pragma unroll
            for (int m = 0; m < 2; ++m) {
#    pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#    pragma unroll
                    for (int r = 0; r < 4; ++r) { c[m][nt][r] = 0.f; }
                }
            }
#    pragma unroll
            for (int k = 0; k < 8; ++k) {
                unsigned b[2][2];
                ldmatrix_x4(b[0][0], b[0][1], b[1][0], b[1][1],
                            smem_addr(&keys[16 * wn + (lane & 7) + 8 * (lane >> 4)]
                                           [16 * k + 8 * ((lane >> 3) & 1)]));
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
#    pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        auto& z       = c[m][nt];
                        const auto& u = q[k][m];
                        mma_bf16(z[0], z[1], z[2], z[3], u[0], u[1], u[2], u[3], b[nt][0],
                                 b[nt][1]);
                    }
                }
            }
            unsigned largest = 0; // of the warp's 16 keys
#    pragma unroll
            for (int n = 0; n < 2; ++n) {
                float z[2] = {};
#    pragma unroll
                for (int h = 0; h < 4; ++h) {
#    pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        z[j] = fmaf(fmaxf(0.f, c[h / 2][n][2 * (h % 2) + j]), w[h], z[j]);
                    }
                }
                const uint2 v = make_uint2(sortable(z[0]), sortable(z[1]));
                largest       = max(largest, max(v.x, v.y));
                if (token < tokens) {
                    *reinterpret_cast<uint2*>(scores + tile * kIndexKeys + 16 * wn + 8 * n +
                                              2 * (lane & 3)) = v;
                }
            }
            largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 1));
            largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 2));
            if (token < tokens && !(lane & 3)) { warp_largest[wm][wn][g] = largest; }
        }
        __syncthreads();
        if (tid < kIndexTokens && tid < tokens) {
            const int tok = tid;
            const int half = tok >> 3, at = tok & 7;
            const unsigned m0 = max(warp_largest[half][0][at], warp_largest[half][1][at]);
            const unsigned m1 = max(warp_largest[half][2][at], warp_largest[half][3][at]);
            unsigned* out =
                a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens + tok) * stride + keys_end;
            out[2 * tile]     = m0;
            out[2 * tile + 1] = m1;
        }
        if constexpr (Coded) { put((tile / gridDim.x & 1) ^ 1); }
    }
#endif
}

// Thirty-two tokens in one block: 512 threads (16 warps = four 8-token token halves x four 16-key
// quarters). Every key tile is loaded and widened once for 32 tokens instead of 16, halving the
// index-key traffic of long prompts, and each warp runs the same two m16 x two n8 m16n8k16
// sequence as the eight-warp kernel. With one block per SM the 16 warps match the eight-warp
// kernel's two resident blocks' 16 warps; the shared key buffers (and the query staging, which
// reuses them) are unchanged.
constexpr int kIndexTokens32 = 32;
template <int IndexMode>
__global__ void __launch_bounds__(512)
    index_tc32_kernel(Attention a, const void* __restrict__ cache, const int* position, int first,
                      int rows, int keys_end, int stride) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    constexpr bool Coded = IndexMode == 0 || IndexMode == 2;
    __shared__ __align__(16) B ks[2][kIndexKeys][kIndexPitch]; // the queries first, then keys
    __shared__ unsigned warp_largest[4][4][8]; // [token half][key quarter][token in half]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const int wm = warp & 3, wn = warp >> 2;
    const int t0     = first + int(blockIdx.y) * kIndexTokens32;
    const int tokens = min(kIndexTokens32, rows - int(blockIdx.y) * kIndexTokens32);
    const int end    = *position + t0 + tokens; // of the last token
    const auto load  = [&](int tile) {
        if (tile * kIndexKeys < end) {
#    pragma unroll
            for (int i = 0; i < kIndexKeys * 16 / 512; ++i) {
                const int row = (i * 512 + tid) / 16, piece = tid % 16;
                if (tile * kIndexKeys + row >= end) { continue; } // past the cache's capacity
                const std::int64_t r = std::int64_t(tile * kIndexKeys + row);
                const B* from = IndexMode == 1
                                    ? static_cast<const B*>(cache) + r * cache_width + 512 + 8 * piece
                                    : reinterpret_cast<const B*>(a.index_codes) + r * 128 + 8 * piece;
                cp_async<16, Cache::cg>(&ks[tile / gridDim.x & 1][row][8 * piece], from);
            }
        }
        cp_commit();
    };
    constexpr int kCodePieces = kIndexKeys * 8 / 512;
    uint4 codes[kCodePieces];
    unsigned scale[kCodePieces];
    const RowLayout layout = row_layout(a.form);
    const auto fetch       = [&](int tile) {
#    pragma unroll
        for (int i = 0; i < kCodePieces; ++i) {
            const int piece = i * 512 + tid, key = tile * kIndexKeys + piece / 8;
            codes[i]        = make_uint4(0, 0, 0, 0);
            scale[i]        = 0;
            if (key < end) {
                if constexpr (IndexMode == 2) {
                    codes[i] = __ldcg(reinterpret_cast<const uint4*>(
                        a.index_codes + std::int64_t(key) * 128 + 16 * (piece % 8)));
                    scale[i] = a.index_scales != nullptr ? a.index_scales[key] : 0U;
                } else {
                    const auto* row =
                        static_cast<const unsigned char*>(cache) + std::int64_t(key) * layout.bytes;
                    codes[i] = __ldcg(
                        reinterpret_cast<const uint4*>(row + layout.index + 16 * (piece % 8)));
                    scale[i] = row[layout.index_scale];
                }
            }
        }
    };
    const auto put = [&](int buffer) {
#    pragma unroll
        for (int i = 0; i < kCodePieces; ++i) {
            const int piece = i * 512 + tid;
            uint4 lo, hi;
            widen16(codes[i], scale[i], lo, hi);
            auto* to = &ks[buffer][piece / 8][16 * (piece % 8)];
            *reinterpret_cast<uint4*>(to)     = lo;
            *reinterpret_cast<uint4*>(to + 8) = hi;
        }
    };
    // The 128 query rows (32 tokens x 4 heads, laid out 32 rows a token half) occupy the whole
    // two-buffer key storage while the warps load their fragments into registers.
    auto* qs = reinterpret_cast<B (*)[kIndexPitch]>(&ks[0][0][0]);
    for (int i = tid; i < 4 * kIndexTokens32 * 16; i += 512) {
        const int row = i / 16, piece = i % 16, token = row / 32 * 8 + row % 8, h = row % 32 / 8;
        *reinterpret_cast<uint4*>(&qs[row][8 * piece]) =
            token < tokens ? *reinterpret_cast<const uint4*>(
                                 a.idx_q + (std::int64_t(4) * (t0 + token) + h) * 128 + 8 * piece)
                           : make_uint4(0, 0, 0, 0);
    }
    const int token = 8 * wm + g;
    float w[4];
#    pragma unroll
    for (int h = 0; h < 4; ++h) {
        w[h] = token < tokens ? get(a.idx_weight, 4 * (t0 + token) + h) : 0.f;
    }
    auto* scores = a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens32 + token) * stride;
    const bool active = wm * 8 < tokens;
    unsigned q[8][2][4];
    __syncthreads();
    if (active) {
#    pragma unroll
        for (int i = 0; i < 16; ++i) {
            auto& r = q[i / 2][i % 2];
            ldmatrix_x4(
                r[0], r[1], r[2], r[3],
                smem_addr(&qs[32 * wm + 16 * (i % 2) + (lane & 15)]
                              [16 * (i / 2) + 8 * (lane >> 4)]));
        }
    }
    __syncthreads(); // every warp holds its queries
    int tile = blockIdx.x;
    if constexpr (Coded) {
        fetch(tile);
        put(0);
    } else {
        load(tile);
    }
    for (; tile * kIndexKeys < end; tile += gridDim.x) {
        if constexpr (Coded) {
            __syncthreads();
            fetch(tile + gridDim.x);
        } else {
            cp_wait<0>();
            __syncthreads();
            load(tile + gridDim.x);
        }
        if (active) {
            const auto& keys = ks[tile / gridDim.x & 1];
            float c[2][2][4];
#    pragma unroll
            for (int m = 0; m < 2; ++m) {
#    pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#    pragma unroll
                    for (int r = 0; r < 4; ++r) { c[m][nt][r] = 0.f; }
                }
            }
#    pragma unroll
            for (int k = 0; k < 8; ++k) {
                unsigned b[2][2];
                ldmatrix_x4(b[0][0], b[0][1], b[1][0], b[1][1],
                            smem_addr(&keys[16 * wn + (lane & 7) + 8 * (lane >> 4)]
                                           [16 * k + 8 * ((lane >> 3) & 1)]));
#    pragma unroll
                for (int m = 0; m < 2; ++m) {
#    pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        auto& z       = c[m][nt];
                        const auto& u = q[k][m];
                        mma_bf16(z[0], z[1], z[2], z[3], u[0], u[1], u[2], u[3], b[nt][0],
                                 b[nt][1]);
                    }
                }
            }
            unsigned largest = 0; // of the warp's 16 keys
#    pragma unroll
            for (int n = 0; n < 2; ++n) {
                float z[2] = {};
#    pragma unroll
                for (int h = 0; h < 4; ++h) {
#    pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        z[j] = fmaf(fmaxf(0.f, c[h / 2][n][2 * (h % 2) + j]), w[h], z[j]);
                    }
                }
                const uint2 v = make_uint2(sortable(z[0]), sortable(z[1]));
                largest       = max(largest, max(v.x, v.y));
                if (token < tokens) {
                    *reinterpret_cast<uint2*>(scores + tile * kIndexKeys + 16 * wn + 8 * n +
                                              2 * (lane & 3)) = v;
                }
            }
            largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 1));
            largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 2));
            if (token < tokens && !(lane & 3)) { warp_largest[wm][wn][g] = largest; }
        }
        __syncthreads();
        if (tid < kIndexTokens32 && tid < tokens) {
            const int tok = tid;
            const int half = tok >> 3, at = tok & 7;
            const unsigned m0 = max(warp_largest[half][0][at], warp_largest[half][1][at]);
            const unsigned m1 = max(warp_largest[half][2][at], warp_largest[half][3][at]);
            unsigned* out =
                a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens32 + tok) * stride + keys_end;
            out[2 * tile]     = m0;
            out[2 * tile + 1] = m1;
        }
        if constexpr (Coded) { put((tile / gridDim.x & 1) ^ 1); }
    }
#endif
}

// Forty-eight tokens in one block: 768 threads (24 warps = twelve 4-token groups x two 32-key
// halves). Each warp holds one m16 query tile (four tokens x four heads, 32 query registers) and
// scores 32 keys (four n8 tiles), so a key tile is loaded and widened once for 48 tokens: a third
// less index-key traffic than the 32-token kernel. The 192 query rows are staged in a dynamic
// shared buffer (52 KiB beside the 35 KiB static key buffers; one block per SM, 24 warps). The
// per-key dot is the same m16n8k16 K sequence and the head terms the same h0..h3 fmaf order as the
// four-token small kernel. Its maxima are double-buffered by tile parity and the previous tile's
// `most` epilogue runs after the next tile's top barrier (one barrier per key tile); the default
// path writes 16-key maxima by pairing the two 16-key quarters of each warp's 32-key half (the
// `NINFER_MISTRAL5_INDEX_MOST=32` switch leaves the previous 32-key ones).
constexpr int kIndexTokens48 = 48;
constexpr int kIndexQueryBytes48 = 4 * kIndexTokens48 * kIndexPitch * int(sizeof(B));
template <int IndexMode>
__global__ void __launch_bounds__(768)
    index_tc48_kernel(Attention a, const void* __restrict__ cache, const int* position, int first,
                      int rows, int keys_end, int stride) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    constexpr bool Coded = IndexMode == 0 || IndexMode == 2;
    __shared__ __align__(16) B ks[2][kIndexKeys][kIndexPitch];
    __shared__ unsigned warp_largest[2][kIndexTokens48 / 4][4][4]; // [parity][group][16-key quarter][token]
    extern __shared__ __align__(16) B query_rows[];
    auto* qs = reinterpret_cast<B (*)[kIndexPitch]>(query_rows);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int kg = warp & 1, tg = warp >> 1;
    const int t0     = first + int(blockIdx.y) * kIndexTokens48;
    const int tokens = min(kIndexTokens48, rows - int(blockIdx.y) * kIndexTokens48);
    const int end    = *position + t0 + tokens;
    const auto load  = [&](int tile, int buffer) {
        if (tile * kIndexKeys < end) {
            for (int i = tid; i < kIndexKeys * 16; i += 768) {
                const int row = i / 16, piece = i % 16;
                if (tile * kIndexKeys + row >= end) { continue; }
                const std::int64_t r = std::int64_t(tile * kIndexKeys + row);
                const B* from = IndexMode == 1
                                    ? static_cast<const B*>(cache) + r * cache_width + 512 + 8 * piece
                                    : reinterpret_cast<const B*>(a.index_codes) + r * 128 + 8 * piece;
                cp_async<16, Cache::cg>(&ks[buffer][row][8 * piece], from);
            }
        }
        cp_commit();
    };
    uint4 code = make_uint4(0, 0, 0, 0);
    unsigned scale = 0;
    const RowLayout layout = row_layout(a.form);
    const auto fetch       = [&](int tile) {
        if (tid < kIndexKeys * 8) {
            const int key = tile * kIndexKeys + tid / 8;
            code          = make_uint4(0, 0, 0, 0);
            scale         = 0;
            if (key < end) {
                if constexpr (IndexMode == 2) {
                    code = __ldcg(reinterpret_cast<const uint4*>(
                        a.index_codes + std::int64_t(key) * 128 + 16 * (tid % 8)));
                    scale = a.index_scales != nullptr ? a.index_scales[key] : 0U;
                } else {
                    const auto* row =
                        static_cast<const unsigned char*>(cache) + std::int64_t(key) * layout.bytes;
                    code = __ldcg(
                        reinterpret_cast<const uint4*>(row + layout.index + 16 * (tid % 8)));
                    scale = row[layout.index_scale];
                }
            }
        }
    };
    const auto put = [&](int buffer) {
        if (tid < kIndexKeys * 8) {
            uint4 lo, hi;
            widen16(code, scale, lo, hi);
            auto* to = &ks[buffer][tid / 8][16 * (tid % 8)];
            *reinterpret_cast<uint4*>(to)     = lo;
            *reinterpret_cast<uint4*>(to + 8) = hi;
        }
    };
    for (int i = tid; i < 4 * kIndexTokens48 * 16; i += 768) {
        const int row = i / 16, piece = i % 16;
        const int group = row / 16, within_row = row % 16;
        const int h = within_row / 4, within = within_row % 4;
        const int token = group * 4 + within;
        *reinterpret_cast<uint4*>(&qs[row][8 * piece]) =
            token < tokens ? *reinterpret_cast<const uint4*>(
                                 a.idx_q + (std::int64_t(4) * (t0 + token) + h) * 128 + 8 * piece)
                           : make_uint4(0, 0, 0, 0);
    }
    const int token = 4 * tg + (gid & 3);
    float w[4];
#    pragma unroll
    for (int h = 0; h < 4; ++h) {
        w[h] = token < tokens ? get(a.idx_weight, 4 * (t0 + token) + h) : 0.f;
    }
    auto* scores = a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens48 + token) * stride;
    const bool high   = gid >= 4;
    const bool active = 4 * tg < tokens;
    unsigned q[8][4];
    __syncthreads();
    if (active) {
#    pragma unroll
        for (int k = 0; k < 8; ++k) {
            ldmatrix_x4(q[k][0], q[k][1], q[k][2], q[k][3],
                        smem_addr(&qs[16 * tg + (lane & 15)][16 * k + 8 * (lane >> 4)]));
        }
    }
    __syncthreads(); // every warp holds its queries
    const auto write_most = [&](int at_tile, int parity) {
        if (tid < kIndexTokens48 && tid < tokens) {
            const int tok = tid;
            const int group = tok >> 2, within = tok & 3;
            unsigned* out =
                a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens48 + tok) * stride + keys_end;
            if (a.most16) {
                out[4 * at_tile]     = warp_largest[parity][group][0][within];
                out[4 * at_tile + 1] = warp_largest[parity][group][1][within];
                out[4 * at_tile + 2] = warp_largest[parity][group][2][within];
                out[4 * at_tile + 3] = warp_largest[parity][group][3][within];
            } else {
                out[2 * at_tile] = max(warp_largest[parity][group][0][within],
                                       warp_largest[parity][group][1][within]);
                out[2 * at_tile + 1] = max(warp_largest[parity][group][2][within],
                                           warp_largest[parity][group][3][within]);
            }
        }
    };
    const int tiles    = (end + kIndexKeys - 1) / kIndexKeys;
    const bool reverse = a.reverse_tiles;
    int linear         = blockIdx.x;
    int step           = 0, prev_tile = 0;
    if (linear < tiles) {
        const int tile = reverse ? tiles - 1 - linear : linear;
        if constexpr (Coded) {
            fetch(tile);
            put(0);
        } else {
            load(tile, 0);
        }
    }
    for (; linear < tiles; linear += gridDim.x, ++step) {
        const int tile        = reverse ? tiles - 1 - linear : linear;
        const int next_linear = linear + gridDim.x;
        const int next_tile   = next_linear < tiles ? (reverse ? tiles - 1 - next_linear : next_linear)
                                                    : tiles;
        if constexpr (Coded) {
            __syncthreads();
            if (step > 0) { write_most(prev_tile, (step - 1) & 1); }
            fetch(next_tile);
        } else {
            cp_wait<0>();
            __syncthreads();
            if (step > 0) { write_most(prev_tile, (step - 1) & 1); }
            load(next_tile, (step + 1) & 1);
        }
        if (active) {
            const auto& keys = ks[step & 1];
#    pragma unroll
            for (int half = 0; half < 2; ++half) {
                float c[2][4];
#    pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#    pragma unroll
                    for (int r = 0; r < 4; ++r) { c[nt][r] = 0.f; }
                }
#    pragma unroll
                for (int k = 0; k < 8; ++k) {
                    unsigned b[2][2];
                    ldmatrix_x4(b[0][0], b[0][1], b[1][0], b[1][1],
                                smem_addr(&keys[32 * kg + 16 * half + (lane & 7) + 8 * (lane >> 4)]
                                               [16 * k + 8 * ((lane >> 3) & 1)]));
#    pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        auto& z = c[nt];
                        mma_bf16(z[0], z[1], z[2], z[3], q[k][0], q[k][1], q[k][2], q[k][3],
                                 b[nt][0], b[nt][1]);
                    }
                }
                unsigned largest = 0; // of this 16-key quarter
#    pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const float a0  = fmaxf(0.f, c[nt][0]), a1 = fmaxf(0.f, c[nt][1]);
                    const float b2  = fmaxf(0.f, c[nt][2]), b3 = fmaxf(0.f, c[nt][3]);
                    const float pa0 = __shfl_xor_sync(0xffffffff, a0, 16);
                    const float pa1 = __shfl_xor_sync(0xffffffff, a1, 16);
                    const float pb2 = __shfl_xor_sync(0xffffffff, b2, 16);
                    const float pb3 = __shfl_xor_sync(0xffffffff, b3, 16);
                    float z[2];
#    pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float own_a = j ? a1 : a0, own_b = j ? b3 : b2;
                        const float par_a = j ? pa1 : pa0, par_b = j ? pb3 : pb2;
                        float zz = 0.f;
                        if (!high) {
                            zz = fmaf(own_a, w[0], zz);
                            zz = fmaf(par_a, w[1], zz);
                            zz = fmaf(own_b, w[2], zz);
                            zz = fmaf(par_b, w[3], zz);
                        } else {
                            zz = fmaf(par_a, w[0], zz);
                            zz = fmaf(own_a, w[1], zz);
                            zz = fmaf(par_b, w[2], zz);
                            zz = fmaf(own_b, w[3], zz);
                        }
                        z[j] = zz;
                    }
                    const uint2 v = make_uint2(sortable(z[0]), sortable(z[1]));
                    if (!high) {
                        largest = max(largest, max(v.x, v.y));
                        if (token < tokens) {
                            __stcs(reinterpret_cast<uint2*>(scores + tile * kIndexKeys + 32 * kg +
                                                            16 * half + 8 * nt + 2 * tig),
                                   v);
                        }
                    }
                }
                largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 1));
                largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 2));
                if (!high && tig == 0 && token < tokens) {
                    warp_largest[step & 1][tg][2 * kg + half][gid & 3] = largest;
                }
            }
        }
        if constexpr (Coded) { put((step & 1) ^ 1); }
        prev_tile = tile;
    }
    if (step > 0) {
        __syncthreads();
        write_most(prev_tile, (step - 1) & 1);
    }
#endif
}

// Eighty tokens in one block: 640 threads (20 warps), one four-token group per warp, each warp
// holding one m16 query tile (four tokens x four heads, 32 query registers) and scoring all 64
// keys of a tile in two 32-key passes (four n8 tiles each, 16 accumulator registers reused). One
// key tile is therefore loaded and widened once for 80 tokens: 5x less index-key traffic than the
// 16-token kernels, 2.5x less than the 32-token kernel and twice less than the 48-token kernel at
// the 785K prompt pass size (80 tokens), where one block now covers a whole pass. The 320 query
// rows are staged in three 128/128/64-row batches through the same 128 x 136 BF16 shared storage
// the key buffers use, then each warp keeps its fragments in registers. Per-key dots keep the same
// m16n8k16 K order and the head terms the same h0..h3 fmaf order as the four-token small kernels;
// the 32-key `most` maxima are the two key halves' warp maxima directly.
constexpr int kIndexTokens80 = 80;
template <int IndexMode>
__global__ void __launch_bounds__(640)
    index_tc80_kernel(Attention a, const void* __restrict__ cache, const int* position, int first,
                      int rows, int keys_end, int stride) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    constexpr bool Coded = IndexMode == 0 || IndexMode == 2;
    __shared__ __align__(16) B ks[2][kIndexKeys][kIndexPitch];
    __shared__ unsigned warp_largest[2][kIndexTokens80 / 4][4][4]; // [parity][group][16-key group][token]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int tg = warp;
    const int t0     = first + int(blockIdx.y) * kIndexTokens80;
    const int tokens = min(kIndexTokens80, rows - int(blockIdx.y) * kIndexTokens80);
    const int end    = *position + t0 + tokens;
    const auto load  = [&](int tile, int buffer) {
        if (tile * kIndexKeys < end) {
            for (int i = tid; i < kIndexKeys * 16; i += 640) {
                const int row = i / 16, piece = i % 16;
                if (tile * kIndexKeys + row >= end) { continue; }
                const std::int64_t r = std::int64_t(tile * kIndexKeys + row);
                const B* from = IndexMode == 1
                                    ? static_cast<const B*>(cache) + r * cache_width + 512 + 8 * piece
                                    : reinterpret_cast<const B*>(a.index_codes) + r * 128 + 8 * piece;
                cp_async<16, Cache::cg>(&ks[buffer][row][8 * piece], from);
            }
        }
        cp_commit();
    };
    uint4 code = make_uint4(0, 0, 0, 0);
    unsigned scale = 0;
    const RowLayout layout = row_layout(a.form);
    const auto fetch       = [&](int tile) {
        if (tid < kIndexKeys * 8) {
            const int key = tile * kIndexKeys + tid / 8;
            code          = make_uint4(0, 0, 0, 0);
            scale         = 0;
            if (key < end) {
                if constexpr (IndexMode == 2) {
                    code = __ldcg(reinterpret_cast<const uint4*>(
                        a.index_codes + std::int64_t(key) * 128 + 16 * (tid % 8)));
                    scale = a.index_scales != nullptr ? a.index_scales[key] : 0U;
                } else {
                    const auto* row =
                        static_cast<const unsigned char*>(cache) + std::int64_t(key) * layout.bytes;
                    code = __ldcg(
                        reinterpret_cast<const uint4*>(row + layout.index + 16 * (tid % 8)));
                    scale = row[layout.index_scale];
                }
            }
        }
    };
    const auto put = [&](int buffer) {
        if (tid < kIndexKeys * 8) {
            uint4 lo, hi;
            widen16(code, scale, lo, hi);
            auto* to = &ks[buffer][tid / 8][16 * (tid % 8)];
            *reinterpret_cast<uint4*>(to)     = lo;
            *reinterpret_cast<uint4*>(to + 8) = hi;
        }
    };
    const int token  = 4 * tg + (gid & 3);
    const bool high  = gid >= 4;
    const bool active = 4 * tg < tokens;
    float w[4];
#    pragma unroll
    for (int h = 0; h < 4; ++h) {
        w[h] = token < tokens ? get(a.idx_weight, 4 * (t0 + token) + h) : 0.f;
    }
    auto* scores = a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens80 + token) * stride;
    unsigned q[8][4];
    // Stage the 320 query rows in three batches through the 128-row key storage.
    for (int batch = 0; batch < 3; ++batch) {
        const int first_group = batch == 0 ? 0 : batch == 1 ? 8 : 16;
        const int groups      = batch < 2 ? 8 : 4;
        auto* qs              = reinterpret_cast<B (*)[kIndexPitch]>(&ks[0][0][0]);
        for (int i = tid; i < groups * 16 * 16; i += 640) {
            const int r = i / 16, piece = i % 16;
            const int group = first_group + r / 16, within_row = r % 16;
            const int h = within_row / 4, within = within_row % 4;
            const int tok = group * 4 + within;
            *reinterpret_cast<uint4*>(&qs[r][8 * piece]) =
                tok < tokens ? *reinterpret_cast<const uint4*>(
                                   a.idx_q + (std::int64_t(4) * (t0 + tok) + h) * 128 + 8 * piece)
                             : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        if (active && tg >= first_group && tg < first_group + groups) {
            const int base = 16 * (tg - first_group);
#    pragma unroll
            for (int k = 0; k < 8; ++k) {
                ldmatrix_x4(q[k][0], q[k][1], q[k][2], q[k][3],
                            smem_addr(&qs[base + (lane & 15)][16 * k + 8 * (lane >> 4)]));
            }
        }
        __syncthreads();
    }
    const auto write_most = [&](int at_tile, int parity) {
        if (tid < kIndexTokens80 && tid < tokens) {
            const int tok = tid;
            const int group = tok >> 2, within = tok & 3;
            unsigned* out =
                a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens80 + tok) * stride + keys_end;
            if (a.most16) {
                out[4 * at_tile]     = warp_largest[parity][group][0][within];
                out[4 * at_tile + 1] = warp_largest[parity][group][1][within];
                out[4 * at_tile + 2] = warp_largest[parity][group][2][within];
                out[4 * at_tile + 3] = warp_largest[parity][group][3][within];
            } else {
                out[2 * at_tile] = max(warp_largest[parity][group][0][within],
                                       warp_largest[parity][group][1][within]);
                out[2 * at_tile + 1] = max(warp_largest[parity][group][2][within],
                                           warp_largest[parity][group][3][within]);
            }
        }
    };
    const int tiles    = (end + kIndexKeys - 1) / kIndexKeys;
    const bool reverse = a.reverse_tiles;
    int linear = blockIdx.x, step = 0, prev_tile = 0;
    if (linear < tiles) {
        const int tile0 = reverse ? tiles - 1 - linear : linear;
        if constexpr (Coded) {
            fetch(tile0);
            put(0);
        } else {
            load(tile0, 0);
        }
    }
    for (; linear < tiles; linear += gridDim.x, ++step) {
        const int tile       = reverse ? tiles - 1 - linear : linear;
        const int next_linear = linear + gridDim.x;
        const int fetch_tile = next_linear < tiles
                                   ? (reverse ? tiles - 1 - next_linear : next_linear)
                                   : tiles; // past the last tile: load/fetch zeroes, put pads
        if constexpr (Coded) {
            __syncthreads();
            if (step > 0) { write_most(prev_tile, (step - 1) & 1); }
            fetch(fetch_tile);
        } else {
            cp_wait<0>();
            __syncthreads();
            if (step > 0) { write_most(prev_tile, (step - 1) & 1); }
            load(fetch_tile, (step + 1) & 1);
        }
        if (active) {
            const auto& keys = ks[step & 1];
#    pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
#    pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float c[2][4];
#    pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#    pragma unroll
                        for (int r = 0; r < 4; ++r) { c[nt][r] = 0.f; }
                    }
#    pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        unsigned b[2][2];
                        ldmatrix_x4(b[0][0], b[0][1], b[1][0], b[1][1],
                                    smem_addr(&keys[32 * kh + 16 * half + (lane & 7) +
                                                     8 * (lane >> 4)]
                                                   [16 * k + 8 * ((lane >> 3) & 1)]));
#    pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            auto& z = c[nt];
                            mma_bf16(z[0], z[1], z[2], z[3], q[k][0], q[k][1], q[k][2],
                                     q[k][3], b[nt][0], b[nt][1]);
                        }
                    }
                    unsigned largest = 0; // of this 16-key quarter
#    pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const float a0  = fmaxf(0.f, c[nt][0]), a1 = fmaxf(0.f, c[nt][1]);
                        const float b2  = fmaxf(0.f, c[nt][2]), b3 = fmaxf(0.f, c[nt][3]);
                        const float pa0 = __shfl_xor_sync(0xffffffff, a0, 16);
                        const float pa1 = __shfl_xor_sync(0xffffffff, a1, 16);
                        const float pb2 = __shfl_xor_sync(0xffffffff, b2, 16);
                        const float pb3 = __shfl_xor_sync(0xffffffff, b3, 16);
                        float z[2];
#    pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const float own_a = j ? a1 : a0, own_b = j ? b3 : b2;
                            const float par_a = j ? pa1 : pa0, par_b = j ? pb3 : pb2;
                            float zz = 0.f;
                            if (!high) {
                                zz = fmaf(own_a, w[0], zz);
                                zz = fmaf(par_a, w[1], zz);
                                zz = fmaf(own_b, w[2], zz);
                                zz = fmaf(par_b, w[3], zz);
                            } else {
                                zz = fmaf(par_a, w[0], zz);
                                zz = fmaf(own_a, w[1], zz);
                                zz = fmaf(par_b, w[2], zz);
                                zz = fmaf(own_b, w[3], zz);
                            }
                            z[j] = zz;
                        }
                        const uint2 v = make_uint2(sortable(z[0]), sortable(z[1]));
                        if (!high) {
                            largest = max(largest, max(v.x, v.y));
                            if (token < tokens) {
                                // Streaming store: the full score row is read only sparsely by the
                                // selection kernel, so it should not evict the key tiles (kept for
                                // the alternating reverse pass) or the small cached `most` rows.
                                __stcs(reinterpret_cast<uint2*>(scores + tile * kIndexKeys +
                                                                32 * kh + 16 * half + 8 * nt +
                                                                2 * tig),
                                       v);
                            }
                        }
                    }
                    largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 1));
                    largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 2));
                    if (!high && tig == 0 && token < tokens) {
                        warp_largest[step & 1][tg][2 * kh + half][gid & 3] = largest;
                    }
                }
            }
        }
        prev_tile = tile;
        if constexpr (Coded) { put((step & 1) ^ 1); }
    }
    if (step > 0) {
        __syncthreads();
        write_most(prev_tile, (step - 1) & 1);
    }
#endif
}

// Four tokens or fewer (decode, MTP verification, draft): one m16 query tile holds each token's
// four heads in rows token, token + 4, token + 8 and token + 12. Lanes gid = token hold heads 0
// and 2, lanes gid = token + 4 heads 1 and 3; one shfl_xor(16) exchanges the two head pairs and
// the heads are summed in the same order as the sixteen-token kernel, so the scores are the same
// bits. Each of the four warps scores 16 keys, half the MMA work of the wider kernel's active
// half for these calls.
template <int IndexMode>
__global__ void __launch_bounds__(128)
    index_tc_small_kernel(Attention a, const void* __restrict__ cache, const int* position,
                          int first, int rows, int keys_end, int stride) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    constexpr bool Coded = IndexMode == 0 || IndexMode == 2;
    __shared__ __align__(16) B ks[2][kIndexKeys][kIndexPitch];
    __shared__ unsigned warp_largest[4][4]; // [warp][token]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int t0     = first + int(blockIdx.y) * 4;
    const int tokens = min(4, rows - int(blockIdx.y) * 4);
    const int end    = *position + t0 + tokens;
    const auto load  = [&](int tile) {
        if (tile * kIndexKeys < end) {
#    pragma unroll
            for (int i = 0; i < kIndexKeys * 16 / 128; ++i) {
                const int row = (i * 128 + tid) / 16, piece = tid % 16;
                if (tile * kIndexKeys + row >= end) { continue; }
                const std::int64_t r = std::int64_t(tile * kIndexKeys + row);
                const B* from = IndexMode == 1
                                    ? static_cast<const B*>(cache) + r * cache_width + 512 + 8 * piece
                                    : reinterpret_cast<const B*>(a.index_codes) + r * 128 + 8 * piece;
                cp_async<16, Cache::cg>(&ks[tile / gridDim.x & 1][row][8 * piece], from);
            }
        }
        cp_commit();
    };
    uint4 codes[4];
    unsigned scale[4];
    const RowLayout layout = row_layout(a.form);
    const auto fetch       = [&](int tile) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece = i * 128 + tid, key = tile * kIndexKeys + piece / 8;
            codes[i]        = make_uint4(0, 0, 0, 0);
            scale[i]        = 0;
            if (key < end) {
                if constexpr (IndexMode == 2) {
                    codes[i] = __ldcg(reinterpret_cast<const uint4*>(
                        a.index_codes + std::int64_t(key) * 128 + 16 * (piece % 8)));
                    scale[i] = a.index_scales != nullptr ? a.index_scales[key] : 0U;
                } else {
                    const auto* row =
                        static_cast<const unsigned char*>(cache) + std::int64_t(key) * layout.bytes;
                    codes[i] = __ldcg(
                        reinterpret_cast<const uint4*>(row + layout.index + 16 * (piece % 8)));
                    scale[i] = row[layout.index_scale];
                }
            }
        }
    };
    const auto put = [&](int buffer) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece = i * 128 + tid;
            uint4 lo, hi;
            widen16(codes[i], scale[i], lo, hi);
            auto* to = &ks[buffer][piece / 8][16 * (piece % 8)];
            *reinterpret_cast<uint4*>(to)     = lo;
            *reinterpret_cast<uint4*>(to + 8) = hi;
        }
    };
    auto& qs = ks[0];
    for (int i = tid; i < 16 * 16; i += 128) {
        const int row = i / 16, piece = i % 16, token = row & 3, h = row >> 2;
        uint4 value = make_uint4(0, 0, 0, 0);
        if (token < tokens) {
            value = *reinterpret_cast<const uint4*>(
                a.idx_q + (std::int64_t(4) * (t0 + token) + h) * 128 + 8 * piece);
        }
        *reinterpret_cast<uint4*>(&qs[row][8 * piece]) = value;
    }
    unsigned q[8][4];
    __syncthreads();
#    pragma unroll
    for (int k = 0; k < 8; ++k) {
        ldmatrix_x4(q[k][0], q[k][1], q[k][2], q[k][3],
                    smem_addr(&qs[lane & 15][16 * k + 8 * (lane >> 4)]));
    }
    __syncthreads();
    const int token = gid & 3;
    float w[4];
#    pragma unroll
    for (int h = 0; h < 4; ++h) {
        w[h] = token < tokens ? get(a.idx_weight, 4 * (t0 + token) + h) : 0.f;
    }
    auto* scores = a.scores + std::int64_t(int(blockIdx.y) * 4 + token) * stride;
    const bool high = gid >= 4;
    int tile = blockIdx.x;
    if constexpr (Coded) {
        fetch(tile);
        put(0);
    } else {
        load(tile);
    }
    for (; tile * kIndexKeys < end; tile += gridDim.x) {
        if constexpr (Coded) {
            __syncthreads();
            fetch(tile + gridDim.x);
        } else {
            cp_wait<0>();
            __syncthreads();
            load(tile + gridDim.x);
        }
        const auto& keys = ks[tile / gridDim.x & 1];
        float c[2][4];
#    pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
#    pragma unroll
            for (int r = 0; r < 4; ++r) { c[nt][r] = 0.f; }
        }
#    pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned b[2][2];
            ldmatrix_x4(b[0][0], b[0][1], b[1][0], b[1][1],
                        smem_addr(&keys[16 * warp + (lane & 7) + 8 * (lane >> 4)]
                                       [16 * k + 8 * ((lane >> 3) & 1)]));
#    pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                mma_bf16(c[nt][0], c[nt][1], c[nt][2], c[nt][3], q[k][0], q[k][1], q[k][2],
                         q[k][3], b[nt][0], b[nt][1]);
            }
        }
        unsigned largest = 0;
#    pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const float a0 = fmaxf(0.f, c[nt][0]), a1 = fmaxf(0.f, c[nt][1]);
            const float b0 = fmaxf(0.f, c[nt][2]), b1 = fmaxf(0.f, c[nt][3]);
            const float pa0 = __shfl_xor_sync(0xffffffff, a0, 16);
            const float pa1 = __shfl_xor_sync(0xffffffff, a1, 16);
            const float pb0 = __shfl_xor_sync(0xffffffff, b0, 16);
            const float pb1 = __shfl_xor_sync(0xffffffff, b1, 16);
            float z[2];
#    pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float own_a = j ? a1 : a0, own_b = j ? b1 : b0;
                const float par_a = j ? pa1 : pa0, par_b = j ? pb1 : pb0;
                float zz = 0.f;
                if (!high) {
                    zz = fmaf(own_a, w[0], zz);
                    zz = fmaf(par_a, w[1], zz);
                    zz = fmaf(own_b, w[2], zz);
                    zz = fmaf(par_b, w[3], zz);
                } else {
                    zz = fmaf(par_a, w[0], zz);
                    zz = fmaf(own_a, w[1], zz);
                    zz = fmaf(par_b, w[2], zz);
                    zz = fmaf(own_b, w[3], zz);
                }
                z[j] = zz;
            }
            const uint2 v = make_uint2(sortable(z[0]), sortable(z[1]));
            if (!high) {
                largest = max(largest, max(v.x, v.y));
                if (token < tokens) {
                    *reinterpret_cast<uint2*>(scores + tile * kIndexKeys + 16 * warp + 8 * nt +
                                              2 * tig) = v;
                }
            }
        }
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 1));
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 2));
        if (!high && tig == 0 && token < tokens) { warp_largest[warp][token] = largest; }
        __syncthreads();
        if (tid < tokens) {
            const unsigned m0 = max(warp_largest[0][tid], warp_largest[1][tid]);
            const unsigned m1 = max(warp_largest[2][tid], warp_largest[3][tid]);
            unsigned* most = a.scores + std::int64_t(int(blockIdx.y) * 4 + tid) * stride + keys_end;
            most[2 * tile]     = m0;
            most[2 * tile + 1] = m1;
        }
        if constexpr (Coded) { put((tile / gridDim.x & 1) ^ 1); }
    }
#endif
}

template <int IndexMode>
__global__ void __launch_bounds__(128)
    index_tc_legacy_kernel(Attention a, const void* __restrict__ cache, const int* position, int first,
                    int rows, int keys_end, int stride) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    constexpr bool Coded = IndexMode == 0 || IndexMode == 2;
    static_assert(kIndexKeys == 4 * kIndexTokens);
    __shared__ __align__(16) B ks[2][kIndexKeys][kIndexPitch]; // the queries first, then keys
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2;
    const int wm = warp & 1, wn = warp >> 1;
    const int t0     = first + int(blockIdx.y) * kIndexTokens;
    const int tokens = min(kIndexTokens, rows - int(blockIdx.y) * kIndexTokens);
    const int end    = *position + t0 + tokens; // of the last token
    const auto load  = [&](int tile) {
        if (tile * kIndexKeys < end) {
#    pragma unroll
            for (int i = 0; i < kIndexKeys * 16 / 128; ++i) {
                const int row = (i * 128 + tid) / 16, piece = tid % 16;
                if (tile * kIndexKeys + row >= end) { continue; } // past the cache's capacity
                const std::int64_t r = std::int64_t(tile * kIndexKeys + row);
                const B* from = IndexMode == 1
                                    ? static_cast<const B*>(cache) + r * cache_width + 512 + 8 * piece
                                    : reinterpret_cast<const B*>(a.index_codes) + r * 128 + 8 * piece;
                cp_async<16, Cache::cg>(&ks[tile / gridDim.x & 1][row][8 * piece], from);
            }
        }
        cp_commit();
    };
    uint4 codes[4];
    unsigned scale[4];
    const RowLayout layout = row_layout(a.form);
    const auto fetch       = [&](int tile) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece = i * 128 + tid, key = tile * kIndexKeys + piece / 8;
            codes[i]        = make_uint4(0, 0, 0, 0);
            scale[i]        = 0;
            if (key < end) {
                if constexpr (IndexMode == 2) {
                    codes[i] = __ldcg(reinterpret_cast<const uint4*>(
                        a.index_codes + std::int64_t(key) * 128 + 16 * (piece % 8)));
                    scale[i] = a.index_scales != nullptr ? a.index_scales[key] : 0U;
                } else {
                    const auto* row =
                        static_cast<const unsigned char*>(cache) + std::int64_t(key) * layout.bytes;
                    codes[i] = __ldcg(
                        reinterpret_cast<const uint4*>(row + layout.index + 16 * (piece % 8)));
                    scale[i] = row[layout.index_scale];
                }
            }
        }
    };
    const auto put = [&](int buffer) {
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int piece = i * 128 + tid;
            uint4 lo, hi;
            widen16(codes[i], scale[i], lo, hi);
            auto* to = &ks[buffer][piece / 8][16 * (piece % 8)];
            *reinterpret_cast<uint4*>(to)     = lo;
            *reinterpret_cast<uint4*>(to + 8) = hi;
        }
    };
    auto& qs = ks[0];
    for (int i = tid; i < 4 * kIndexTokens * 16; i += 128) {
        const int row = i / 16, piece = i % 16, token = row / 32 * 8 + row % 8, h = row % 32 / 8;
        *reinterpret_cast<uint4*>(&qs[row][8 * piece]) =
            token < tokens ? *reinterpret_cast<const uint4*>(
                                 a.idx_q + (std::int64_t(4) * (t0 + token) + h) * 128 + 8 * piece)
                           : make_uint4(0, 0, 0, 0);
    }
    const int token = 8 * wm + g;
    float w[4];
#    pragma unroll
    for (int h = 0; h < 4; ++h) {
        w[h] = token < tokens ? get(a.idx_weight, 4 * (t0 + token) + h) : 0.f;
    }
    auto* scores = a.scores + std::int64_t(int(blockIdx.y) * kIndexTokens + token) * stride;
    auto* most   = scores + keys_end;
    // A warp's 32 query rows are the four heads of eight tokens: tokens 8..15 are zero when fewer
    // than nine tokens are scored, so that warp skips the MMAs and stores (its threads still load
    // the keys the active warps share).
    const bool active = wm * 8 < tokens;
    unsigned q[8][2][4];
    __syncthreads();
    if (active) {
#    pragma unroll
        for (int i = 0; i < 16; ++i) {
            auto& r = q[i / 2][i % 2];
            ldmatrix_x4(
                r[0], r[1], r[2], r[3],
                smem_addr(&qs[32 * wm + 16 * (i % 2) + (lane & 15)]
                              [16 * (i / 2) + 8 * (lane >> 4)]));
        }
    }
    __syncthreads(); // every warp holds its queries
    int tile = blockIdx.x;
    if constexpr (Coded) {
        fetch(tile);
        put(0);
    } else {
        load(tile);
    }
    for (; tile * kIndexKeys < end; tile += gridDim.x) {
        if constexpr (Coded) {
            __syncthreads(); // this tile is in place, and the one before it is read
            fetch(tile + gridDim.x);
        } else {
            cp_wait<0>();
            __syncthreads(); // this tile has landed, and the one before it is read
            load(tile + gridDim.x);
        }
        if (active) {
            const auto& keys = ks[tile / gridDim.x & 1];
            float c[2][4][4];
#    pragma unroll
            for (int i = 0; i < 32; ++i) { c[i / 16][i / 4 % 4][i % 4] = 0.f; }
#    pragma unroll
            for (int k = 0; k < 8; ++k) {
                unsigned b[4][2];
#    pragma unroll
                for (int i = 0; i < 2; ++i) {
                    ldmatrix_x4(b[2 * i][0], b[2 * i][1], b[2 * i + 1][0], b[2 * i + 1][1],
                                smem_addr(&keys[32 * wn + 16 * i + (lane & 7) + 8 * (lane >> 4)]
                                               [16 * k + 8 * ((lane >> 3) & 1)]));
                }
#    pragma unroll
                for (int i = 0; i < 8; ++i) {
                    auto& z       = c[i / 4][i % 4];
                    const auto& u = q[k][i / 4];
                    mma_bf16(z[0], z[1], z[2], z[3], u[0], u[1], u[2], u[3], b[i % 4][0],
                             b[i % 4][1]);
                }
            }
            unsigned largest = 0; // of the warp's 32 keys
#    pragma unroll
            for (int n = 0; n < 4; ++n) {
                float z[2] = {};
#    pragma unroll
                for (int h = 0; h < 4; ++h) {
#    pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        z[j] = fmaf(fmaxf(0.f, c[h / 2][n][2 * (h % 2) + j]), w[h], z[j]);
                    }
                }
                const uint2 v = make_uint2(sortable(z[0]), sortable(z[1]));
                largest       = max(largest, max(v.x, v.y));
                if (token < tokens) {
                    *reinterpret_cast<uint2*>(scores + tile * kIndexKeys + 32 * wn + 8 * n +
                                              2 * (lane & 3)) = v;
                }
            }
            largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 1));
            largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 2));
            if (token < tokens && !(lane & 3)) { most[2 * tile + wn] = largest; }
        }
        if constexpr (Coded) { put((tile / gridDim.x & 1) ^ 1); }
    }
#endif
}

// Eight-warp variant of the four-token kernel: 256 threads, each warp scores eight of the 64
// keys (one m16n8k16 tile) for the query tile of four tokens x four heads, so a block keeps twice
// the warps resident and hides the coded-key loads' latency. Every per-key dot product is the
// same m16n8k16 sequence over the same K blocks as the four-warp kernel and the shared key row
// layout is unchanged, so scores are the same bits. Each warp's eight-key maximum lets the
// default path pair two warps into the 16-key `most` maxima selection reads for decode, verify
// and draft tokens (NINFER_MISTRAL5_INDEX_MOST=32 leaves the 32-key maxima). The eight-key maxima
// are double-buffered by tile parity and the previous tile's `most` epilogue runs after the next
// tile's existing top barrier, removing one __syncthreads from each 64-key tile.
template <int IndexMode>
__global__ void __launch_bounds__(256)
    index_tc_small8_kernel(Attention a, const void* __restrict__ cache, const int* position,
                           int first, int rows, int keys_end, int stride) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    constexpr bool Coded = IndexMode == 0 || IndexMode == 2;
    __shared__ __align__(16) B ks[2][kIndexKeys][kIndexPitch];
    __shared__ unsigned warp_largest[2][8][4]; // [parity][key octet][token]
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int t0     = first + int(blockIdx.y) * 4;
    const int tokens = min(4, rows - int(blockIdx.y) * 4);
    const int end    = *position + t0 + tokens;
    const auto load  = [&](int tile) {
        if (tile * kIndexKeys < end) {
#    pragma unroll
            for (int i = 0; i < kIndexKeys * 16 / 256; ++i) {
                const int row = (i * 256 + tid) / 16, piece = tid % 16;
                if (tile * kIndexKeys + row >= end) { continue; }
                const std::int64_t r = std::int64_t(tile * kIndexKeys + row);
                const B* from = IndexMode == 1
                                    ? static_cast<const B*>(cache) + r * cache_width + 512 + 8 * piece
                                    : reinterpret_cast<const B*>(a.index_codes) + r * 128 + 8 * piece;
                cp_async<16, Cache::cg>(&ks[tile / gridDim.x & 1][row][8 * piece], from);
            }
        }
        cp_commit();
    };
    constexpr int kCodePieces = kIndexKeys * 8 / 256;
    uint4 codes[kCodePieces];
    unsigned scale[kCodePieces];
    const RowLayout layout = row_layout(a.form);
    const auto fetch       = [&](int tile) {
#    pragma unroll
        for (int i = 0; i < kCodePieces; ++i) {
            const int piece = i * 256 + tid, key = tile * kIndexKeys + piece / 8;
            codes[i]        = make_uint4(0, 0, 0, 0);
            scale[i]        = 0;
            if (key < end) {
                if constexpr (IndexMode == 2) {
                    codes[i] = __ldcg(reinterpret_cast<const uint4*>(
                        a.index_codes + std::int64_t(key) * 128 + 16 * (piece % 8)));
                    scale[i] = a.index_scales != nullptr ? a.index_scales[key] : 0U;
                } else {
                    const auto* row =
                        static_cast<const unsigned char*>(cache) + std::int64_t(key) * layout.bytes;
                    codes[i] = __ldcg(
                        reinterpret_cast<const uint4*>(row + layout.index + 16 * (piece % 8)));
                    scale[i] = row[layout.index_scale];
                }
            }
        }
    };
    const auto put = [&](int buffer) {
#    pragma unroll
        for (int i = 0; i < kCodePieces; ++i) {
            const int piece = i * 256 + tid;
            uint4 lo, hi;
            widen16(codes[i], scale[i], lo, hi);
            auto* to = &ks[buffer][piece / 8][16 * (piece % 8)];
            *reinterpret_cast<uint4*>(to)     = lo;
            *reinterpret_cast<uint4*>(to + 8) = hi;
        }
    };
    auto& qs = ks[0];
    for (int i = tid; i < 16 * 16; i += 256) {
        const int row = i / 16, piece = i % 16, token = row & 3, h = row >> 2;
        uint4 value = make_uint4(0, 0, 0, 0);
        if (token < tokens) {
            value = *reinterpret_cast<const uint4*>(
                a.idx_q + (std::int64_t(4) * (t0 + token) + h) * 128 + 8 * piece);
        }
        *reinterpret_cast<uint4*>(&qs[row][8 * piece]) = value;
    }
    unsigned q[8][4];
    __syncthreads();
#    pragma unroll
    for (int k = 0; k < 8; ++k) {
        ldmatrix_x4(q[k][0], q[k][1], q[k][2], q[k][3],
                    smem_addr(&qs[lane & 15][16 * k + 8 * (lane >> 4)]));
    }
    __syncthreads();
    const int token = gid & 3;
    float w[4];
#    pragma unroll
    for (int h = 0; h < 4; ++h) {
        w[h] = token < tokens ? get(a.idx_weight, 4 * (t0 + token) + h) : 0.f;
    }
    auto* scores = a.scores + std::int64_t(int(blockIdx.y) * 4 + token) * stride;
    const bool high = gid >= 4;
    const auto write_most = [&](int at_tile, int parity) {
        if (tid < tokens) {
            unsigned* most =
                a.scores + std::int64_t(int(blockIdx.y) * 4 + tid) * stride + keys_end;
            if (a.most16) {
                most[4 * at_tile] =
                    max(warp_largest[parity][0][tid], warp_largest[parity][1][tid]);
                most[4 * at_tile + 1] =
                    max(warp_largest[parity][2][tid], warp_largest[parity][3][tid]);
                most[4 * at_tile + 2] =
                    max(warp_largest[parity][4][tid], warp_largest[parity][5][tid]);
                most[4 * at_tile + 3] =
                    max(warp_largest[parity][6][tid], warp_largest[parity][7][tid]);
            } else {
                const unsigned m0 = max(max(warp_largest[parity][0][tid], warp_largest[parity][1][tid]),
                                        max(warp_largest[parity][2][tid], warp_largest[parity][3][tid]));
                const unsigned m1 = max(max(warp_largest[parity][4][tid], warp_largest[parity][5][tid]),
                                        max(warp_largest[parity][6][tid], warp_largest[parity][7][tid]));
                most[2 * at_tile]     = m0;
                most[2 * at_tile + 1] = m1;
            }
        }
    };
    int tile = blockIdx.x, step = 0, prev_tile = 0;
    if constexpr (Coded) {
        fetch(tile);
        put(0);
    } else {
        load(tile);
    }
    for (; tile * kIndexKeys < end; tile += gridDim.x, ++step) {
        if constexpr (Coded) {
            __syncthreads();
            if (step > 0) { write_most(prev_tile, (step - 1) & 1); }
            fetch(tile + gridDim.x);
        } else {
            cp_wait<0>();
            __syncthreads();
            if (step > 0) { write_most(prev_tile, (step - 1) & 1); }
            load(tile + gridDim.x);
        }
        const auto& keys = ks[tile / gridDim.x & 1];
        float c[4];
#    pragma unroll
        for (int r = 0; r < 4; ++r) { c[r] = 0.f; }
#    pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned b0, b1;
            ldmatrix_x2(b0, b1,
                        smem_addr(&keys[8 * warp + (lane & 7)][16 * k + 8 * ((lane >> 3) & 1)]));
            mma_bf16(c[0], c[1], c[2], c[3], q[k][0], q[k][1], q[k][2], q[k][3], b0, b1);
        }
        const float a0  = fmaxf(0.f, c[0]), a1 = fmaxf(0.f, c[1]);
        const float b2  = fmaxf(0.f, c[2]), b3 = fmaxf(0.f, c[3]);
        const float pa0 = __shfl_xor_sync(0xffffffff, a0, 16);
        const float pa1 = __shfl_xor_sync(0xffffffff, a1, 16);
        const float pb2 = __shfl_xor_sync(0xffffffff, b2, 16);
        const float pb3 = __shfl_xor_sync(0xffffffff, b3, 16);
        float z[2];
#    pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float own_a = j ? a1 : a0, own_b = j ? b3 : b2;
            const float par_a = j ? pa1 : pa0, par_b = j ? pb3 : pb2;
            float zz = 0.f;
            if (!high) {
                zz = fmaf(own_a, w[0], zz);
                zz = fmaf(par_a, w[1], zz);
                zz = fmaf(own_b, w[2], zz);
                zz = fmaf(par_b, w[3], zz);
            } else {
                zz = fmaf(par_a, w[0], zz);
                zz = fmaf(own_a, w[1], zz);
                zz = fmaf(par_b, w[2], zz);
                zz = fmaf(own_b, w[3], zz);
            }
            z[j] = zz;
        }
        const uint2 v = make_uint2(sortable(z[0]), sortable(z[1]));
        unsigned largest = 0;
        if (!high) {
            largest = max(v.x, v.y);
            if (token < tokens) {
                *reinterpret_cast<uint2*>(scores + tile * kIndexKeys + 8 * warp + 2 * tig) = v;
            }
        }
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 1));
        largest = max(largest, __shfl_xor_sync(0xffffffff, largest, 2));
        if (!high && tig == 0 && token < tokens) {
            warp_largest[step & 1][warp][token] = largest;
        }
        if constexpr (Coded) { put((tile / gridDim.x & 1) ^ 1); }
        prev_tile = tile;
    }
    if (step > 0) {
        __syncthreads();
        write_most(prev_tile, (step - 1) & 1);
    }
#endif
}

// Each warp computes one index score at a time, on the cards before Ampere.
template <bool Fp8>
__global__ void index_kernel(Attention a, const void* cache, const int* position, int first,
                             int stride) {
    int t = first + blockIdx.y, end = *position + t + 1;
    if (end <= index_top) { return; }
    int lane = threadIdx.x & 31;
    float q[4][4], w[4]; // lane's dims lane + 32 i of the four heads' queries
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        w[h] = get(a.idx_weight, 4 * t + h);
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[h][i] = get(a.idx_q, (4 * t + h) * 128 + 32 * i + lane); }
    }
    const RowLayout layout = row_layout(a.form);
    for (int pos = blockIdx.x * 8 + threadIdx.x / 32; pos < end; pos += gridDim.x * 8) {
        float k[4];
        if constexpr (Fp8) {
            const auto* row =
                static_cast<const unsigned char*>(cache) + std::int64_t(pos) * layout.bytes;
            const auto* codes = a.index_codes != nullptr
                                    ? a.index_codes + std::int64_t(pos) * 128
                                    : row + layout.index;
            const unsigned e = a.index_codes != nullptr
                                   ? (a.index_scales != nullptr ? a.index_scales[pos] : 0U)
                                   : row[layout.index_scale];
            const float s    = fp8_scale(e);
            if (fp8_plain(e)) {
#pragma unroll
                for (int i = 0; i < 4; ++i) { k[i] = fp8_code(codes[32 * i + lane]) * s; }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) { k[i] = fp8_times(codes[32 * i + lane], s); }
            }
        } else if (a.index_codes != nullptr) {
            // A BF16-form streamed layer's index keys are stored coded like a target layer's.
            const unsigned char* codes = a.index_codes + std::int64_t(pos) * 128;
            const float s              = fp8_scale(a.index_scales[pos]);
#pragma unroll
            for (int i = 0; i < 4; ++i) { k[i] = fp8_times(codes[32 * i + lane], s); }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) { k[i] = cached<false>(cache, pos, 512 + 32 * i + lane); }
        }
        float score = 0;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) { dot += q[h][i] * k[i]; }
            score += fmaxf(0.f, warp_sum(dot)) * w[h];
        }
        if (!lane) { a.scores[std::int64_t(blockIdx.y) * stride + pos] = sortable(score); }
    }
}

// ---- Selection ----------------------------------------------------------------------------------
// One block a token. A sample of the scores gives a bound that a little more than 2048 of them
// reach; one pass over the row keeps those, in order, in shared memory, skipping every 16 or 32
// keys whose largest score, where the scoring kernel left it, is below the bound; and the exact
// 2048th among them decides. A bound that kept too few or too many is bisected. Equal scores: the
// earliest win, so at most 2048 of those equal to a bound are kept.

template <int Capacity, int Warps>
__global__ void __launch_bounds__(Warps * 32, 1)
    select_kernel(Attention a, const int* position, int first, int keys_end, int stride,
                  int most16) {
    constexpr int kThreads = Warps * 32;
    constexpr int kBatch = 2048, kRows = kBatch / kThreads;
    // One token's live groups are scanned in windows of kLive `most` entries. The 8192-candidate
    // block (Ampere and later, 99 KiB shared) holds an 8192-entry window (16 KiB of static shared),
    // eight times fewer window boundaries and barriers at 1M; the 5376-candidate block (48 KiB
    // cards) keeps the 2048-entry window so static + dynamic shared still fits.
    constexpr int kLive = Capacity > 5376 ? 8192 : 2048;
    extern __shared__ unsigned shared[];
    unsigned* keys = shared;
    int* ids       = reinterpret_cast<int*>(shared + Capacity);
    // Per-warp counts of the current batch, double-buffered by batch parity so a batch's second
    // barrier can be removed: the previous batch's reads use the other parity from the next
    // batch's writes, and the next batch's first barrier already orders both before its reads.
    __shared__ int above[2][Warps], equal_above[2][Warps];
    __shared__ unsigned short live[kLive]; // the live groups to read in this window
    __shared__ int histogram[256], histogram_warps[8], chosen[2];
    const int t = first + blockIdx.x, count = *position + t + 1;
    if (count <= index_top) { return; }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const unsigned lower   = (1U << lane) - 1;
    const unsigned* scores = a.scores + std::int64_t(blockIdx.x) * stride;
    const unsigned* most   = keys_end ? scores + keys_end : nullptr;

    // The largest key that `rank` of keys[0, m) reach: the order key's `rank`-th largest value by
    // four 256-way radix passes, most significant byte first. Returns the same bits as the bit
    // serial select it replaces (a rank past m gives 0, a non-positive rank the largest key), with
    // four scans of keys and sixteen barriers instead of thirty-two scans and sixty-four barriers.
    const auto kth = [&](int m, int rank) -> unsigned {
        if (rank <= 0) { return 0xffffffffU; }
        if (m <= 0 || rank > m) { return 0U; }
        unsigned prefix = 0;
        int need        = rank;
#pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            const int shift      = 24 - 8 * pass;
            const unsigned upper = shift == 24 ? 0U : (~0U << (shift + 8));
            if (tid < 256) { histogram[tid] = 0; }
            __syncthreads();
            for (int i = tid; i < m; i += kThreads) {
                const unsigned v = keys[i];
                if (pass == 0 || (v & upper) == prefix) {
                    atomicAdd(&histogram[(v >> shift) & 255U], 1);
                }
            }
            __syncthreads();
            int h = 0, inclusive = 0;
            if (tid < 256) {
                h         = histogram[255 - tid];
                inclusive = h;
#pragma unroll
                for (int offset = 1; offset < 32; offset <<= 1) {
                    const int other = __shfl_up_sync(0xffffffffu, inclusive, offset);
                    if (lane >= offset) { inclusive += other; }
                }
                if (lane == 31) { histogram_warps[warp] = inclusive; }
            }
            __syncthreads();
            if (tid < 256) {
                int base = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) { base += histogram_warps[w]; }
                }
                const int total = base + inclusive;
                if (total >= need && total - h < need) {
                    chosen[0] = 255 - tid;
                    chosen[1] = total - h;
                }
            }
            __syncthreads();
            prefix |= static_cast<unsigned>(chosen[0]) << shift;
            need -= chosen[1];
        }
        return prefix;
    };
    // Passes the elements above `bound` and the first `ties` equal to it to sink(slot, i, key), in
    // order; adds how many are above it and how many equal it to `total`. `where` places each of its
    // rows of 32 elements.
    const auto batches = [&](int2 total, const unsigned* from, int m, int rows, unsigned bound,
                             int ties, auto key_at, auto sink, bool stream) {
        int parity = 0;
        for (int base = 0; base < rows; base += Warps * kRows, parity ^= 1) {
            unsigned v[kRows], gt[kRows], eq[kRows];
            int place[kRows];
#pragma unroll
            for (int i = 0; i < kRows; ++i) {
                const int row = base + kRows * warp + i;
                place[i]      = row < rows ? key_at(row, lane) : m;
                v[i]          = place[i] < m ? (stream ? __ldcs(from + place[i]) : from[place[i]])
                                             : 0;
            }
            int2 mine = {0, 0};
#pragma unroll
            for (int i = 0; i < kRows; ++i) {
                const bool in = place[i] < m;
                gt[i]         = __ballot_sync(0xffffffff, in && v[i] > bound);
                eq[i]         = __ballot_sync(0xffffffff, in && v[i] == bound);
                mine.x += __popc(gt[i]);
                mine.y += __popc(eq[i]);
            }
            if (!lane) { above[parity][warp] = mine.x, equal_above[parity][warp] = mine.y; }
            __syncthreads();
            int2 at = total;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                if (w < warp) { at.x += above[parity][w], at.y += equal_above[parity][w]; }
                total.x += above[parity][w], total.y += equal_above[parity][w];
            }
#pragma unroll
            for (int i = 0; i < kRows; ++i) {
                const int high = at.x + __popc(gt[i] & lower), tie = at.y + __popc(eq[i] & lower);
                if ((gt[i] >> lane & 1) || ((eq[i] >> lane & 1) && tie < ties)) {
                    sink(high + min(tie, ties), place[i], v[i]);
                }
                at.x += __popc(gt[i]), at.y += __popc(eq[i]);
            }
        }
        return total;
    };
    const auto compact = [&](const unsigned* from, int m, unsigned bound, int ties, auto sink,
                             bool stream) {
        return batches({0, 0}, from, m, (m + 31) / 32, bound, ties,
                       [](int row, int lane) { return 32 * row + lane; }, sink, stream);
    };
    // The same over the token's scores. A 16-key `most` (what the 80-token kernel writes for wide
    // scoring) lets a live group's candidates be read as 16 scores instead of 32; two live groups
    // share one 32-lane row (lanes 0-15 the first, 16-31 the second), in key order.
    const auto scan = [&](unsigned bound, auto sink) {
        if (!most || !bound) { return compact(scores, count, bound, index_top, sink, true); }
        int2 total = {0, 0};
        if (most16) {
            const int groups = (count + 15) / 16;
            for (int base = 0; base < groups; base += kLive) {
                const int2 reach =
                    compact(most + base, min(kLive, groups - base), bound - 1, 0,
                            [&](int slot, int i, unsigned) { live[slot] = (unsigned short)i; },
                            false);
                __syncthreads();
                total = batches(
                    total, scores, count, (reach.x + 1) / 2, bound, index_top,
                    [&](int row, int lane) {
                        const int which = 2 * row + (lane >> 4);
                        return which < reach.x ? 16 * (base + int(live[which])) + (lane & 15) : count;
                    },
                    sink, true);
                __syncthreads(); // the list is read
            }
            return total;
        }
        const int groups = (count + 31) / 32;
        for (int base = 0; base < groups; base += kLive) {
            const int2 reach =
                compact(most + base, min(kLive, groups - base), bound - 1, 0,
                        [&](int slot, int i, unsigned) { live[slot] = (unsigned short)i; }, false);
            __syncthreads();
            total = batches(total, scores, count, reach.x, bound, index_top,
                            [&](int row, int lane) {
                                return 32 * (base + int(live[row])) + lane;
                            },
                            sink, true);
            __syncthreads(); // the list is read
        }
        return total;
    };

    // The sampled key that about 2048 * rank / share of the row's reach. The Capacity samples are
    // groups of 32 consecutive keys (one 128-byte cache line per warp, starts aligned to 32 keys)
    // spread over the row: the same number of sample values, the same kth and the same bound
    // formula as the strided sample, but a 785K row touches 256 cache lines instead of 8192
    // (32x less score traffic per selection, and coalesced loads instead of 32 strided lines a
    // warp per step). Only the starting bound changes; the exact selection and tie order are
    // decided by the unchanged scan/kth/compact loops below.
    static_assert(Capacity % 32 == 0, "the sample windows cover Capacity keys");
    constexpr int kSampleWindow = 32;
    const int sample_windows    = Capacity / kSampleWindow;
    const float share           = float(index_top) * Capacity / count;
    const auto sample           = [&](float rank) {
        if (a.strided_sample) {
#pragma unroll 8
            for (int i = tid; i < Capacity; i += kThreads) {
                keys[i] = __ldcs(scores + std::int64_t(i) * count / Capacity);
            }
        } else {
#pragma unroll 4
            for (int i = tid; i < Capacity; i += kThreads) {
                const int w         = i / kSampleWindow, j = i % kSampleWindow;
                const std::int64_t start =
                    std::int64_t(w) * count / sample_windows / kSampleWindow * kSampleWindow;
                const std::int64_t at = start + j;
                keys[i]              = __ldcs(scores + (at < count ? at : count - 1));
            }
        }
        __syncthreads();
        return kth(Capacity, max(1, int(rank)));
    };
    constexpr int kMost = Capacity - index_top; // above a bound, beside 2048 equal to it
    unsigned bound = 0, low = 0, high = UINT_MAX;
    float rank = fminf(share + a.sample_margin * sqrtf(share) + 1.f,
                       .5f * share * (1 + kMost / float(index_top)));
    if (count > Capacity) { bound = sample(rank); }
    int2 kept;
    for (int attempt = 0;; ++attempt) {
        __syncthreads();
        kept = scan(bound, [&](int slot, int i, unsigned v) {
            if (slot < Capacity) { keys[slot] = v, ids[slot] = i; }
        });
        __syncthreads();
        const bool many = kept.x > kMost && count > Capacity;
        if (!many && kept.x + kept.y >= index_top) { break; }
        unsigned next;
        if (many) { // the first candidates are a sample of them all
            low  = bound + 1;
            next = kth(Capacity, int(Capacity * .5f * (index_top + kMost) / kept.x));
        } else {
            high = bound - 1;
            rank *= 1.5f;
            next = sample(rank);
        }
        bound = attempt < 4 && next >= low && next <= high ? next : low + (high - low) / 2;
    }
    const int m             = kept.x + min(kept.y, index_top);
    const unsigned smallest = kth(m, index_top);
    __syncthreads();
    int more = 0;
    for (int i = tid; i < m; i += kThreads) { more += keys[i] > smallest; }
#pragma unroll
    for (int i = 16; i; i >>= 1) { more += __shfl_xor_sync(0xffffffff, more, i); }
    if (!lane) { above[0][warp] = more; }
    __syncthreads();
    more = 0;
#pragma unroll
    for (int w = 0; w < Warps; ++w) { more += above[0][w]; }
    __syncthreads();
    int* top = a.top + std::int64_t(t) * index_top;
    (void)compact(keys, m, smallest, index_top - more,
                  [&](int slot, int i, unsigned) { top[slot] = ids[i]; }, false);
}

// ---- Attention ----------------------------------------------------------------------------------
// The row of position p in a streamed layer: the staged history of a wide call, the resident ring
// when its tag names p, or a narrow call's gathered rows.
template <KvForm F>
__device__ __forceinline__ const unsigned char* stream_row(const Attention& a, const void* cache,
                                                           int t, int slot, int p,
                                                           int end_of_call) {
    constexpr RowLayout L = row_layout(F);
    const int stored      = a.stream_compact ? L.index : L.bytes;
    if (a.stream_staged && a.stream_stage != nullptr) {
        return a.stream_stage + std::int64_t(p) * L.bytes;
    }
    if (a.stream_ring == nullptr) {
        return static_cast<const unsigned char*>(cache) + std::int64_t(p) * L.bytes;
    }
    if (a.stream_ring_slots > 0) {
        const int low   = end_of_call > a.stream_ring_slots ? end_of_call - a.stream_ring_slots : 0;
        const int at    = p % a.stream_ring_slots;
        if (p >= low && p < end_of_call &&
            (a.stream_ring_tag == nullptr || a.stream_ring_tag[at] == p)) {
            return a.stream_ring + std::int64_t(at) * stored;
        }
    }
    return a.stream_gather + (std::int64_t(t) * index_top + slot) * stored;
}

// Block (token, piece), four warps: one piece of the token's 2048 positions, all of them in a wide
// call. The sixteen query heads are the rows of the MMAs. Positions pass
// through shared memory 32 at a time: warp w scores keys 8 w .. 8 w + 7 of a tile against the whole
// query, the block shares the rows' maxima, and warp w then adds P V for dimensions 64 w ..
// 64 w + 63 over all 32 keys. A probability enters P V in three BF16 parts, all 24 bits of it; the
// online softmax and its sums are FP32. Several pieces leave their maxima, sums and P V for
// merge_kernel.
constexpr int kTile = 32, kPitch = 256 + 8, kProbPitch = kTile + 8, kPart = 256 + 2;

// Coded rows (all but BF16) pass through registers as in index_tc_kernel: tile c + 1's keys load
// while tile c's values multiply, and its values while its keys score.
template <KvForm F>
__global__ void __launch_bounds__(128, 2)
    attention_tc_kernel(Attention a, const void* __restrict__ cache, const int* position,
                        float* __restrict__ parts) {
#if !defined(NINFER_PRE_SM80_DEVICE)
    constexpr bool Fp8     = F != KvForm::Bf16;
    constexpr RowLayout L  = row_layout(F);
    constexpr Coding KC = key_coding(F), VC = value_coding(F);
    __shared__ __align__(16) B queries[16][kPitch];
    __shared__ __align__(16) B tiles[2][kTile][kPitch]; // keys, values
    __shared__ __align__(16) B probs[3][16][kProbPitch];
    __shared__ float maxima[4][16], sums[4][16];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tq = lane & 3, end = *position + t + 1;
    const int count = min(end, index_top), tiles_n = (count + kTile - 1) / kTile;
    const int begin = blockIdx.y * tiles_n / gridDim.y,
              last  = (blockIdx.y + 1) * tiles_n / gridDim.y;
    const int* top  = end > index_top ? a.top + std::int64_t(t) * index_top : nullptr;
    // Warp w copies rows w, w + 4, ...; lane l the row's 16-byte piece l; zero past the end.
    const int end_of_call = *position + int(gridDim.x);
    const auto stage = [&](int c, int part) {
        if (c < last) {
#    pragma unroll
            for (int row = warp; row < kTile; row += 4) {
                const int i = c * kTile + row, p = i < count ? (top ? top[i] : i) : 0;
                const int slot = i < count ? i : 0;
                const unsigned char* r = stream_row<F>(a, cache, t, slot, p, end_of_call);
                const B* from = reinterpret_cast<const B*>(
                    r + (part ? L.values : 0) + 16 * lane);
                ops::cp_async_zfill<16, Cache::cg>(&tiles[part][row][8 * lane], from,
                                                   i < count ? 16 : 0);
            }
        }
        cp_commit();
    };
    // A thread's four 16-value pieces of a tile's keys (part 0) or values (1), from the rows `rows`
    // chose; zeros past the end. The loads take no branch, so that none waits for another: a row
    // past the end reads position 0 and discards it.
    uint4 held[2][4];
    unsigned scale[2][4];
    int at[4], slots[4];
    bool live[4];
    const auto rows = [&](int c) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) { live[k] = false, at[k] = 0, slots[k] = 0; }
        if (c < last) {
#    pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = c * kTile + (k * 128 + tid) / 16;
                live[k]     = i < count;
                slots[k]    = live[k] ? i : 0;
                at[k]       = live[k] ? (top ? top[i] : i) : 0;
            }
        }
    };
    const auto fetch = [&](int part) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j     = (k * 128 + tid) % 16;
            const auto* row = stream_row<F>(a, cache, t, slots[k], at[k], end_of_call);
            const uint4 x   = part ? piece_bits<VC>(row + L.values, j) : piece_bits<KC>(row, j);
            const unsigned e = part ? piece_scale<VC>(row + L.value_scales, j)
                                    : piece_scale<KC>(row + L.key_scales, j);
            held[part][k]  = live[k] ? x : make_uint4(0, 0, 0, 0);
            scale[part][k] = live[k] ? e : 0U;
        }
    };
    const auto put = [&](int part) {
#    pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int piece = k * 128 + tid;
            uint4 lo, hi;
            if (part) {
                widen_piece<VC>(held[part][k], scale[part][k], lo, hi);
            } else {
                widen_piece<KC>(held[part][k], scale[part][k], lo, hi);
            }
            auto* to = &tiles[part][piece / 16][16 * (piece % 16)];
            *reinterpret_cast<uint4*>(to)     = lo;
            *reinterpret_cast<uint4*>(to + 8) = hi;
        }
    };
    if constexpr (Fp8) {
        rows(begin);
        fetch(0);
        fetch(1);
    } else {
        stage(begin, 0);
        stage(begin, 1);
    }
    if constexpr (rotated(F)) {
        // The rk formats' keys are H k / 8: each 128 of the query turns by H / 16, in BF16.
#    pragma unroll
        for (int i = warp; i < 32; i += 4) {
            const B* from = a.q + std::int64_t(16 * t + i / 2) * 256 + 128 * (i % 2);
            float x[4];
#    pragma unroll
            for (int r = 0; r < 4; ++r) { x[r] = get(from, lane + 32 * r); }
            ops::kv_row::hadamard128(x, lane);
#    pragma unroll
            for (int r = 0; r < 4; ++r) {
                queries[i / 2][128 * (i % 2) + lane + 32 * r] =
                    __float2bfloat16_rn(x[r] * ops::kv128::kRotatedQueryScale);
            }
        }
    } else {
#    pragma unroll
        for (int row = warp; row < 16; row += 4) {
            *reinterpret_cast<uint4*>(&queries[row][8 * lane]) =
                *reinterpret_cast<const uint4*>(a.q + std::int64_t(16 * t + row) * 256 + 8 * lane);
        }
    }
    if constexpr (Fp8) { put(0); }
    float high[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {}, acc[8][4] = {};
    for (int c = begin; c < last; ++c) {
        if constexpr (!Fp8) { cp_wait<1>(); }
        __syncthreads(); // the tile's keys, and the query with the first
        float score[4] = {};
#    pragma unroll
        for (int k = 0; k < 256; k += 16) {
            unsigned q0, q1, q2, q3, k0, k1;
            ldmatrix_x2(k0, k1,
                        smem_addr(&tiles[0][8 * warp + (lane & 7)][k + 8 * ((lane >> 3) & 1)]));
            ldmatrix_x4(q0, q1, q2, q3, smem_addr(&queries[lane & 15][k + 8 * (lane >> 4)]));
            mma_bf16(score[0], score[1], score[2], score[3], q0, q1, q2, q3, k0, k1);
        }
        const int key0 = c * kTile + 8 * warp + 2 * tq;
        float most[2]  = {-FLT_MAX, -FLT_MAX};
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            score[i]    = key0 + (i & 1) < count ? score[i] * (1.f / 16.f) : -FLT_MAX;
            most[i / 2] = fmaxf(most[i / 2], score[i]);
        }
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            most[r] = fmaxf(most[r], __shfl_xor_sync(0xffffffff, most[r], 1));
            most[r] = fmaxf(most[r], __shfl_xor_sync(0xffffffff, most[r], 2));
            if (!tq) { maxima[warp][g + 8 * r] = most[r]; }
        }
        __syncthreads(); // every warp has scored its keys and shared its maxima
        if constexpr (Fp8) {
            rows(c + 1);
            fetch(0);
        } else {
            stage(c + 1, 0);
        }
        float decay[2], p[4], part[2] = {};
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            float next = high[r];
#    pragma unroll
            for (int w = 0; w < 4; ++w) { next = fmaxf(next, maxima[w][g + 8 * r]); }
            decay[r] = expf(high[r] - next);
            high[r]  = next;
        }
#    pragma unroll
        for (int i = 0; i < 4; ++i) {
            p[i] = key0 + (i & 1) < count ? expf(score[i] - high[i / 2]) : 0.f;
            part[i / 2] += p[i];
        }
#    pragma unroll
        for (int r = 0; r < 2; ++r) {
            part[r] += __shfl_xor_sync(0xffffffff, part[r], 1);
            part[r] += __shfl_xor_sync(0xffffffff, part[r], 2);
            sum[r]  = sum[r] * decay[r] + part[r];
            float x = p[2 * r], y = p[2 * r + 1];
#    pragma unroll
            for (int i = 0; i < 3; ++i) {
                const unsigned bits = pack(x, y);
                const float2 f      = pair_of(bits);
                *reinterpret_cast<unsigned*>(&probs[i][g + 8 * r][8 * warp + 2 * tq]) = bits;
                x -= f.x, y -= f.y;
            }
        }
        if constexpr (Fp8) {
            put(1);
        } else {
            cp_wait<1>();
        }
        __syncthreads(); // the tile's values and its probabilities
        float z[8][4] = {};
#    pragma unroll
        for (int k = 0; k < kTile; k += 16) {
            unsigned u[3][4];
#    pragma unroll
            for (int i = 0; i < 3; ++i) {
                ldmatrix_x4(u[i][0], u[i][1], u[i][2], u[i][3],
                            smem_addr(&probs[i][lane & 15][k + 8 * (lane >> 4)]));
            }
#    pragma unroll
            for (int j = 0; j < 8; j += 2) {
                unsigned b[4];
                ldmatrix_x4_t(b[0], b[1], b[2], b[3],
                              smem_addr(&tiles[1][k + (lane & 7) + 8 * ((lane >> 3) & 1)]
                                              [64 * warp + 8 * j + 8 * (lane >> 4)]));
#    pragma unroll
                for (int i = 0; i < 6; ++i) {
                    auto& f       = z[j + i % 2];
                    const auto& v = u[i / 2];
                    mma_bf16(f[0], f[1], f[2], f[3], v[0], v[1], v[2], v[3], b[2 * (i % 2)],
                             b[2 * (i % 2) + 1]);
                }
            }
        }
#    pragma unroll
        for (int i = 0; i < 32; ++i) {
            float& f = acc[i / 4][i % 4];
            f        = __fadd_rn(__fmul_rn(f, decay[i % 4 / 2]), z[i / 4][i % 4]);
        }
        __syncthreads(); // every warp has read the values, probabilities and maxima
        if constexpr (Fp8) {
            fetch(1);
            put(0);
        } else {
            stage(c + 1, 1);
        }
    }
    if constexpr (!Fp8) { cp_wait<0>(); }
#    pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (!tq) { sums[warp][g + 8 * r] = sum[r]; }
    }
    __syncthreads();
#    pragma unroll
    for (int r = 0; r < 2; ++r) {
        float total = 0.f;
#    pragma unroll
        for (int w = 0; w < 4; ++w) { total += sums[w][g + 8 * r]; }
        if (gridDim.y > 1) {
            float* out = parts + ((t * gridDim.y + blockIdx.y) * 16 + g + 8 * r) * kPart;
            if (!warp && !tq) { out[256] = high[r], out[257] = total; }
#    pragma unroll
            for (int j = 0; j < 8; ++j) {
                out[64 * warp + 8 * j + 2 * tq]     = acc[j][2 * r];
                out[64 * warp + 8 * j + 2 * tq + 1] = acc[j][2 * r + 1];
            }
            continue;
        }
        const float inv = 1.f / total;
        B* out          = a.out + std::int64_t(16 * t + g + 8 * r) * 256 + 64 * warp + 2 * tq;
#    pragma unroll
        for (int j = 0; j < 8; ++j) {
            *reinterpret_cast<unsigned*>(out + 8 * j) =
                pack(acc[j][2 * r] * inv, acc[j][2 * r + 1] * inv);
        }
    }
#endif
}

// Block (token, head): the pieces' softmaxes as one.
__global__ void merge_kernel(Attention a, const float* parts, int pieces) {
    const int row = blockIdx.x * 16 + blockIdx.y, tid = threadIdx.x;
    const auto part = [&](int p) {
        return parts + ((int(blockIdx.x) * pieces + p) * 16 + int(blockIdx.y)) * kPart;
    };
    float high = -FLT_MAX, total = 0.f, sum = 0.f;
    for (int p = 0; p < pieces; ++p) { high = fmaxf(high, part(p)[256]); }
    for (int p = 0; p < pieces; ++p) {
        const float w = expf(part(p)[256] - high);
        total += w * part(p)[257];
        sum += w * part(p)[tid];
    }
    a.out[row * 256 + tid] = __float2bfloat16_rn(sum / total);
}

bool tensor_cores() {
    const auto tier = ops::current_device_tier();
    return tier == ops::DeviceTier::Ampere || tier == ops::DeviceTier::Blackwell;
}

// Shared memory holds 8192 candidates on the cards that allow a block 99 KiB of it.
bool wide_selection() {
    const auto tier = ops::current_device_tier();
    return tier != ops::DeviceTier::Pascal && tier != ops::DeviceTier::Turing;
}

template <int Capacity>
void select(Attention a, const int* position, int first, int keys_end, int stride, int n,
            bool most16, cudaStream_t stream) {
    // Only the dynamic part: the static arrays (5,296 bytes with a 2048-entry live window for
    // 5376 candidates, 17,584 bytes with an 8192-entry window for 8192) count apart. With 5376
    // candidates both fit the 48 KiB of a Pascal block; the 8192-candidate block's 17.6 KiB static
    // plus 64 KiB dynamic (82.5 KiB) fits the 99 KiB block limit of Ampere and later. The default
    // 512-thread block doubles the selection's resident warps per SM (the dynamic shared memory
    // admits one block per SM) while each token keeps one block;
    // NINFER_MISTRAL5_INDEX_SELECT_WARPS=8 selects the production 256-thread block.
    constexpr int kBytes = Capacity * 2 * sizeof(unsigned);
    if (a.select_256) {
        raise_dynamic_shared_memory(select_kernel<Capacity, 8>, kBytes);
        select_kernel<Capacity, 8><<<n, 256, kBytes, stream>>>(a, position, first, keys_end, stride,
                                                              int(most16));
    } else {
        raise_dynamic_shared_memory(select_kernel<Capacity, 16>, kBytes);
        select_kernel<Capacity, 16><<<n, 512, kBytes, stream>>>(a, position, first, keys_end, stride,
                                                                int(most16));
    }
}

} // namespace

namespace {
constexpr std::int64_t kIndexScoreBytes = std::int64_t(264) << 20;
constexpr std::int64_t kIndexScoreMinRows = 32;
} // namespace

int index_rows(int context, int n) {
    const std::int64_t fit =
        kIndexScoreBytes / (index_stride(context) * std::int64_t(sizeof(unsigned)));
    // Whole 80-token passes (where one fits) keep every pass from splitting the last block of 80
    // into a separate partial block; below 80 keep the 16-token rounding and 32-row cap.
    std::int64_t rows = fit / kIndexTokens80 * kIndexTokens80;
    if (rows < kIndexTokens80) { rows = fit / kIndexTokens * kIndexTokens; }
    return int(std::min<std::int64_t>(n, std::max<std::int64_t>(kIndexScoreMinRows, rows)));
}

int index_rows_legacy(int context, int n) {
    const std::int64_t fit =
        kIndexScoreBytes / (index_stride(context) * std::int64_t(sizeof(unsigned)));
    return int(std::min<std::int64_t>(n, std::max<std::int64_t>(128, fit / kIndexTokens * kIndexTokens)));
}

std::size_t index_scores_bytes(int context, int n) {
    const std::int64_t row = std::int64_t(index_stride(context)) * sizeof(unsigned);
    const std::int64_t widest = std::int64_t(n) * row;
    const std::int64_t target =
        std::max(kIndexScoreBytes, kIndexScoreMinRows * row);
    return std::size_t(std::min(widest, target));
}

namespace {
// The small-kernel choice for calls of at most four tokens: 8 (the default eight-warp kernel),
// 4 (the earlier four-warp small kernel), or 0 (the production four-warp sixteen-token kernel, for
// one-build A/B). Unset is 8.
int index_small_choice() {
    const char* value = std::getenv("NINFER_MISTRAL5_INDEX_SMALL");
    if (value == nullptr || *value == '\0') { return 8; }
    if (std::strcmp(value, "4") == 0) { return 4; }
    if (std::strcmp(value, "0") == 0 || std::strcmp(value, "off") == 0 ||
        std::strcmp(value, "false") == 0) {
        return 0;
    }
    return 8;
}
// NINFER_MISTRAL5_INDEX_SAMPLE=strided|old|0 keeps the previous strided score sample for
// one-build A/B; unset uses the aligned 32-key window sample.
// NINFER_MISTRAL5_INDEX_REVERSE=0|off|false disables the alternating reverse key-tile walk of
// the 80-token prompt kernel (keeps the previous pass's key tail in L2) for one-build A/B.
// NINFER_MISTRAL5_INDEX_SELECT_WARPS=8|256|old selects the production 256-thread selection
// block for one-build A/B; unset/16/512 uses the 512-thread block.
bool index_select_256() {
    const char* value = std::getenv("NINFER_MISTRAL5_INDEX_SELECT_WARPS");
    if (value == nullptr || *value == '\0') { return false; }
    return std::strcmp(value, "8") == 0 || std::strcmp(value, "256") == 0 ||
           std::strcmp(value, "old") == 0;
}

// NINFER_MISTRAL5_INDEX_MOST=32|old|0 leaves the previous 32-key `most` maxima (and selection
// scan) instead of the 16-key maxima of the 80-token kernel for one-build A/B; unset uses 16.
bool index_most16() {
    const char* value = std::getenv("NINFER_MISTRAL5_INDEX_MOST");
    if (value == nullptr || *value == '\0') { return true; }
    if (std::strcmp(value, "32") == 0 || std::strcmp(value, "old") == 0 ||
        std::strcmp(value, "0") == 0) {
        return false;
    }
    return true;
}
// NINFER_MISTRAL5_INDEX_MARGIN=old|3.5 restores the previous 3.5-standard-deviation margin of
// selection's sampled bound (more candidates, fewer retries) for one-build A/B; unset uses 2.
float index_sample_margin() {
    const char* value = std::getenv("NINFER_MISTRAL5_INDEX_MARGIN");
    if (value == nullptr || *value == '\0') { return 2.0f; }
    if (std::strcmp(value, "old") == 0 || std::strcmp(value, "3.5") == 0) { return 3.5f; }
    return 2.0f;
}
// NINFER_MISTRAL5_INDEX_GRID=old|0 restores the previous ceil(4 * sms / y) index launch grid
// (one-build A/B) instead of the whole-wave grids; unset uses the whole-wave grids.
bool index_grid_old() {
    const char* value = std::getenv("NINFER_MISTRAL5_INDEX_GRID");
    if (value == nullptr || *value == '\0') { return false; }
    return std::strcmp(value, "old") == 0 || std::strcmp(value, "0") == 0;
}

bool index_reverse_enabled() {
    const char* value = std::getenv("NINFER_MISTRAL5_INDEX_REVERSE");
    if (value == nullptr || *value == '\0') { return true; }
    return std::strcmp(value, "0") != 0 && std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "false") != 0;
}

bool index_sample_strided() {
    const char* value = std::getenv("NINFER_MISTRAL5_INDEX_SAMPLE");
    if (value == nullptr || *value == '\0') { return false; }
    return std::strcmp(value, "strided") == 0 || std::strcmp(value, "old") == 0 ||
           std::strcmp(value, "0") == 0;
}
// General (m > 4) kernel choice from NINFER_MISTRAL5_INDEX_WARPS: "80"/unset picks the 80-token
// kernel where it saves token blocks (else the 48-token, 32-token or 8-warp kernel fit to m);
// "48" the 48/32/8 choice of the previous branch; "32"/"16" the 32-token kernel; "8" the
// sixteen-token eight-warp kernel; "4" the production four-warp sixteen-token kernel.
int index_warps_choice() {
    const char* value = std::getenv("NINFER_MISTRAL5_INDEX_WARPS");
    if (value == nullptr || *value == '\0') { return 80; }
    if (std::strcmp(value, "4") == 0) { return 4; }
    if (std::strcmp(value, "8") == 0) { return 8; }
    if (std::strcmp(value, "32") == 0 || std::strcmp(value, "16") == 0) { return 32; }
    if (std::strcmp(value, "48") == 0) { return 48; }
    return 80;
}
} // namespace

void select_positions(Attention a, const void* cache, const int* position, int limit, int rows,
                      int n, cudaStream_t stream) {
    a.strided_sample = index_sample_strided();
    a.select_256     = index_select_256();
    const bool reverse_enabled = index_reverse_enabled();
    const bool most16_choice   = index_most16();
    const bool grid_old        = index_grid_old();
    a.sample_margin            = index_sample_margin();
    const int keys   = index_keys(limit);
    const int stride = index_stride(limit);
    const bool tiles = tensor_cores();
    const int sms    = int(ops::detail::current_device_multiprocessors(80));
    for (int first = 0; first < n; first += rows) {
        const int m        = std::min(n - first, rows);
        a.reverse_tiles    = reverse_enabled && (((first / rows) & 1) != 0);
        bool most16       = false;
        a.most16          = false;
        if (tiles) {
            const bool bf16 = a.form == KvForm::Bf16;
            const int small = m <= 4 ? index_small_choice() : 0;
            if (small != 0) {
                most16   = small == 8 && most16_choice;
                a.most16 = most16;
                const int y = (m + 3) / 4;
                // The small kernels hold two blocks per SM (256 or 128 threads, 35 KiB shared,
                // <= 93 or 178 registers): launch a whole multiple of two-block-per-SM waves.
                const int wave = 2 * sms, sg = std::gcd(y, wave);
                const int x = grid_old
                                  ? std::clamp((4 * sms + y - 1) / y, 1, keys / kIndexKeys)
                                  : std::clamp(wave / sg, 1, keys / kIndexKeys);
                const dim3 grid(x, y);
                const auto launch = [&](auto kernel, int threads) {
                    kernel<<<grid, threads, 0, stream>>>(a, cache, position, first, m, keys, stride);
                };
                const auto pick = [&](auto four, auto eight) {
                    if (small == 4) { launch(four, 128); }
                    else { launch(eight, 256); }
                };
                if (a.index_codes != nullptr) {
                    pick(index_tc_small_kernel<2>, index_tc_small8_kernel<2>);
                } else if (bf16) {
                    pick(index_tc_small_kernel<1>, index_tc_small8_kernel<1>);
                } else {
                    pick(index_tc_small_kernel<0>, index_tc_small8_kernel<0>);
                }
            } else {
                // Prompt batches use the 48-token kernel where it needs fewer token blocks than the
                // 32-token kernel, else the 32-token (m > 16) or eight-warp (m <= 16) kernel.
                // NINFER_MISTRAL5_INDEX_WARPS=32|8|4 fixes a kernel for one-build A/B; m <= 4
                // with the small kernel off also uses the production four-warp kernel.
                int warps = m <= 4 ? 4 : index_warps_choice();
                if (warps == 80) {
                    const int blocks80 = (m + kIndexTokens80 - 1) / kIndexTokens80;
                    const int blocks48 = (m + kIndexTokens48 - 1) / kIndexTokens48;
                    const int blocks32 = (m + kIndexTokens32 - 1) / kIndexTokens32;
                    if (blocks80 < blocks48) { warps = 80; }
                    else if (blocks48 < blocks32) { warps = 48; }
                    else if (m > kIndexTokens) { warps = 32; }
                    else { warps = 8; }
                } else if (warps == 48) {
                    const int blocks48 = (m + kIndexTokens48 - 1) / kIndexTokens48;
                    const int blocks32 = (m + kIndexTokens32 - 1) / kIndexTokens32;
                    if (blocks48 < blocks32) { warps = 48; }
                    else if (m > kIndexTokens) { warps = 32; }
                    else { warps = 8; }
                } else if (warps == 32 && m <= kIndexTokens) {
                    warps = 8;
                }
                const int tokens_per_block = warps == 80   ? kIndexTokens80
                                              : warps == 48 ? kIndexTokens48
                                              : warps == 32 ? kIndexTokens32
                                                            : kIndexTokens;
                const int y = (m + tokens_per_block - 1) / tokens_per_block;
                // Whole waves of resident blocks: one block per SM for the 80-, 48- and 32-token
                // kernels (640, 768 and 512 threads; >= 120 registers or 59k registers of 65k,
                // and 35 KiB shared or 52 KiB dynamic queries); two blocks per SM for the
                // eight-warp sixteen-token and legacy four-warp kernels (256 or 128 threads,
                // 35 KiB shared, <= 128 or 178 registers per thread fits two blocks in 64k).
                // `x * y` is an exact multiple of the resident block count, so no partial last
                // wave leaves most SMs idle on a long key scan; with one wave of blocks walking
                // consecutive key tiles the alternating reverse pass starts on the keys the
                // previous pass left in L2.
                const int resident = (warps == 4 || warps == 8) ? 2 * sms : sms;
                const int g         = std::gcd(y, resident);
                const int x         = grid_old
                                          ? std::clamp((4 * sms + y - 1) / y, 1, keys / kIndexKeys)
                                          : std::clamp(resident / g, 1, keys / kIndexKeys);
                const dim3 grid(x, y);
                const auto launch = [&](auto kernel, int threads, int shared = 0) {
                    kernel<<<grid, threads, shared, stream>>>(a, cache, position, first, m, keys,
                                                             stride);
                };
                if (warps == 4) {
                    if (a.index_codes != nullptr) { launch(index_tc_legacy_kernel<2>, 128); }
                    else if (bf16) { launch(index_tc_legacy_kernel<1>, 128); }
                    else { launch(index_tc_legacy_kernel<0>, 128); }
                } else if (warps == 8) {
                    if (a.index_codes != nullptr) { launch(index_tc_kernel<2>, 256); }
                    else if (bf16) { launch(index_tc_kernel<1>, 256); }
                    else { launch(index_tc_kernel<0>, 256); }
                } else if (warps == 32) {
                    if (a.index_codes != nullptr) { launch(index_tc32_kernel<2>, 512); }
                    else if (bf16) { launch(index_tc32_kernel<1>, 512); }
                    else { launch(index_tc32_kernel<0>, 512); }
                } else if (warps == 48) {
                    most16   = most16_choice;
                    a.most16 = most16;
                    const auto launch48 = [&](auto kernel) {
                        raise_dynamic_shared_memory(kernel, kIndexQueryBytes48);
                        launch(kernel, 768, kIndexQueryBytes48);
                    };
                    if (a.index_codes != nullptr) { launch48(index_tc48_kernel<2>); }
                    else if (bf16) { launch48(index_tc48_kernel<1>); }
                    else { launch48(index_tc48_kernel<0>); }
                } else {
                    // The 80-token kernel leaves 16-key maxima for selection unless the
                    // one-build A/B switch asks for the previous 32-key ones.
                    most16     = most16_choice;
                    a.most16   = most16;
                    if (a.index_codes != nullptr) { launch(index_tc80_kernel<2>, 640); }
                    else if (bf16) { launch(index_tc80_kernel<1>, 640); }
                    else { launch(index_tc80_kernel<0>, 640); }
                }
            }
        } else {
            const auto kernel = a.form != KvForm::Bf16 ? index_kernel<true> : index_kernel<false>;
            kernel<<<dim3(std::min(512, (limit + 7) / 8), m), 256, 0, stream>>>(a, cache, position,
                                                                               first, stride);
        }
        const int most = tiles ? keys : 0;
        if (wide_selection()) {
            select<8192>(a, position, first, most, stride, m, most16, stream);
        } else {
            select<5376>(a, position, first, most, stride, m, most16, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

bool attend_tiles(Attention a, const void* cache, const int* position, float* parts, int n,
                  cudaStream_t stream) {
    if (!tensor_cores()) { return false; }
    const int sms = int(ops::detail::current_device_multiprocessors(80));
    int pieces    = 1;
    while (pieces < attention_pieces && 2 * pieces * n <= sms) { pieces *= 2; }
    with_form(a.form, [&](auto form) {
        attention_tc_kernel<form()><<<dim3(n, pieces), 128, 0, stream>>>(a, cache, position, parts);
    });
    if (pieces > 1) { merge_kernel<<<dim3(n, 16), 256, 0, stream>>>(a, parts, pieces); }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void merge_pieces(Attention a, const float* parts, int n, int pieces, cudaStream_t stream) {
    merge_kernel<<<dim3(n, 16), 256, 0, stream>>>(a, parts, pieces);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::models::mistral5::kernels
