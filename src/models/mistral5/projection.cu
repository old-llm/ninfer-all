// The BF16 projections of a few tokens: several matrices with one input in one launch, so that a
// decode step streams a layer's weights without a launch's ramp for each matrix.
#include "models/mistral5/device_math.cuh"

#include "core/device_launch.h"
#include "ops/hyper_connection/coded_bf16.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ninfer::models::mistral5::kernels {
namespace {

constexpr int kWarps = 8, kChunk = 256; // a block's warps, a load's columns
constexpr int kQ8Group = 128;           // columns per INT8 scale
constexpr int kDefaultVariant = 4;

struct Parts {
    Projection at[projection_parts];
    int count = 0;
};

std::atomic<int> chosen_variant{-1};

int parse_variant() {
    const char* env = std::getenv("NINFER_MISTRAL5_PROJECT");
    if (env == nullptr || *env == '\0') { return kDefaultVariant; }
    char* end        = nullptr;
    const long value = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || value < 0 || value >= project_variants) {
        return kDefaultVariant;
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

template <bool Ldg, class T>
__device__ __forceinline__ T weight_load(const void* p) {
    if constexpr (Ldg) { return __ldg(static_cast<const T*>(p)); }
    return *static_cast<const T*>(p);
}

// Eight columns of `Rows` rows, as BF16 words, in their 12-bit form
// (ops/hyper_connection/coded_bf16.cuh), or as INT8 with one FP16 scale per 128 columns
// (QType::Q8_G128_FP16, row_split_k128_v1).
enum class Format : int { Bf16 = 0, Coded12 = 1, Q8G128 = 2 };

template <Format F, int Rows, bool Ldg>
struct Columns;

template <int Rows, bool Ldg>
struct Columns<Format::Bf16, Rows, Ldg> {
    uint4 w[Rows];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        w[r] = weight_load<Ldg, uint4>(at + std::int64_t(r) * cols * 2 + 512 * c + 16 * lane);
    }

    __device__ __forceinline__ uint4 words(int r, int) const { return w[r]; }
};

template <int Rows, bool Ldg>
struct Columns<Format::Coded12, Rows, Ldg> {
    uint2 low[Rows];
    unsigned codes[Rows];
    uint4 tail[Rows];

    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        constexpr std::int64_t bytes = ops::detail::kCodedBytes<kChunk>;
        const auto* p = at + (std::int64_t(r) * (cols / kChunk) + c) * bytes;
        low[r]        = weight_load<Ldg, uint2>(p + 8 * lane);
        codes[r]      = weight_load<Ldg, unsigned>(p + kChunk + 4 * lane);
        tail[r]       = weight_load<Ldg, uint4>(p + kChunk / 2 * 3);
    }

    __device__ __forceinline__ uint4 words(int r, int lane) const {
        uint4 out = ops::detail::coded_words(low[r].x, low[r].y, codes[r],
                                             ops::detail::coded_base4(tail[r]));
        for (int k = 0; k < ops::detail::coded_exceptions(tail[r]); ++k) {
            const unsigned record = ops::detail::coded_exception(tail[r], k);
            const int index       = int(record & 511u) - 8 * lane;
            if (index < 0 || index >= 8) { continue; }
            unsigned& word  = index < 4 ? (index < 2 ? out.x : out.y) : (index < 6 ? out.z : out.w);
            const int shift = index & 1 ? 24 : 8;
            word            = (word & ~(0x7fu << shift)) | (record >> 9) << shift;
        }
        return out;
    }
};

template <int Rows, bool Ldg>
struct Columns<Format::Q8G128, Rows, Ldg> {
    uint2 codes[Rows];
    float scale[Rows] = {};

    // Eight consecutive codes (bytes) of the row, at columns 256 c + 8 lane .. +7: lanes 0-15
    // cover one 128-column group and lanes 16-31 the next. A vector load on sm_80 and later
    // (sm_89 included); a byte-wise fallback elsewhere.
    __device__ __forceinline__ void load(const unsigned char* at, int r, int cols, int c,
                                         int lane) {
        const auto* p = at + std::int64_t(r) * cols + kChunk * c + 8 * lane;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        codes[r] = weight_load<Ldg, uint2>(p);
#else
        unsigned low = 0, high = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            low |= static_cast<unsigned>(p[i]) << (8 * i);
            high |= static_cast<unsigned>(p[4 + i]) << (8 * i);
        }
        codes[r] = make_uint2(low, high);
#endif
    }
};

// Warp w of a block holds `Rows` rows, each as 32 partial FP32 sums; lane l multiplies columns
// 8 l .. 8 l + 7 of every 256, the next 256 already on their way.
template <int N, Format F, int Rows, bool Ldg, bool XInAdd>
__device__ __forceinline__ void project_rows(const Projection& part, int first,
                                             const B* __restrict__ x, int cols, int n) {
    const int lane = threadIdx.x & 31, chunks = cols / kChunk;
    const std::int64_t row_bytes =
        F == Format::Coded12 ? chunks * ops::detail::kCodedBytes<kChunk>
        : F == Format::Q8G128 ? cols
                             : std::int64_t(cols) * 2;
    const auto* w = static_cast<const unsigned char*>(part.weights.data) + first * row_bytes;
    // The scale plane follows the whole matrix's code plane, aligned to 256 bytes.
    const auto* scales =
        static_cast<const unsigned char*>(part.weights.data) +
        (part.weights.values + 255) / 256 * 256;
    const auto* v = reinterpret_cast<const uint4*>(x) + lane;

    struct Chunk {
        Columns<F, Rows, Ldg> w;
        uint4 x[XInAdd ? 1 : N];
    };

    const auto load = [&](Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (first + r < part.rows) {
                z.w.load(w, r, cols, c, lane);
                if constexpr (F == Format::Q8G128) {
                    const int row = first + r;
                    const auto* p = reinterpret_cast<const __half*>(
                        scales + (std::int64_t(row) * (cols / kQ8Group) + 2 * c + (lane >> 4)) *
                                     2);
                    z.w.scale[r] = __half2float(*p);
                }
            }
        }
        if constexpr (!XInAdd) {
#pragma unroll
            for (int t = 0; t < N; ++t) {
                if (t < n) { z.x[t] = v[t * (cols / 8) + 32 * c]; }
            }
        }
    };
    float sum[Rows][N] = {};
    Chunk even{}, odd{};
    const auto add = [&](const Chunk& z, int c) {
        if (c >= chunks) { return; }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if constexpr (F == Format::Q8G128) {
                const uint2 word = z.w.codes[r];
                const float q[8] = {
                    static_cast<float>(static_cast<signed char>(word.x & 0xffu)),
                    static_cast<float>(static_cast<signed char>((word.x >> 8) & 0xffu)),
                    static_cast<float>(static_cast<signed char>((word.x >> 16) & 0xffu)),
                    static_cast<float>(static_cast<signed char>(word.x >> 24)),
                    static_cast<float>(static_cast<signed char>(word.y & 0xffu)),
                    static_cast<float>(static_cast<signed char>((word.y >> 8) & 0xffu)),
                    static_cast<float>(static_cast<signed char>((word.y >> 16) & 0xffu)),
                    static_cast<float>(static_cast<signed char>(word.y >> 24))};
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    uint4 xt;
                    if constexpr (XInAdd) {
                        if (t >= n) { continue; }
                        xt = v[t * (cols / 8) + 32 * c];
                    } else {
                        xt = z.x[t];
                    }
                    const float2 p = pair_of(xt.x), q2 = pair_of(xt.y),
                                 s = pair_of(xt.z), u = pair_of(xt.w);
                    float g = 0.f;
                    g = fmaf(q[0], p.x, g), g = fmaf(q[1], p.y, g);
                    g = fmaf(q[2], q2.x, g), g = fmaf(q[3], q2.y, g);
                    g = fmaf(q[4], s.x, g), g = fmaf(q[5], s.y, g);
                    g = fmaf(q[6], u.x, g), g = fmaf(q[7], u.y, g);
                    sum[r][t] = fmaf(g, z.w.scale[r], sum[r][t]);
                }
            } else {
                const uint4 words = z.w.words(r, lane);
                const float2 a = pair_of(words.x), b = pair_of(words.y), d = pair_of(words.z),
                             e = pair_of(words.w);
#pragma unroll
                for (int t = 0; t < N; ++t) {
                    uint4 xt;
                    if constexpr (XInAdd) {
                        if (t >= n) { continue; }
                        xt = v[t * (cols / 8) + 32 * c];
                    } else {
                        xt = z.x[t];
                    }
                    const float2 p = pair_of(xt.x), q = pair_of(xt.y),
                                 s = pair_of(xt.z), u = pair_of(xt.w);
                    float f = sum[r][t];
                    f = fmaf(a.x, p.x, f), f = fmaf(a.y, p.y, f);
                    f = fmaf(b.x, q.x, f), f = fmaf(b.y, q.y, f);
                    f = fmaf(d.x, s.x, f), f = fmaf(d.y, s.y, f);
                    f = fmaf(e.x, u.x, f), f = fmaf(e.y, u.y, f);
                    sum[r][t] = f;
                }
            }
        }
    };
    load(even, 0);
    load(odd, 1);
    for (int c = 0; c < chunks; c += 2) {
        Chunk now = even;
        load(even, c + 2);
        add(now, c);
        now = odd;
        load(odd, c + 3);
        add(now, c + 1);
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const float z = warp_sum(sum[r][t]);
            if (lane || t >= n || first + r >= part.rows) { continue; }
            const std::int64_t at = std::int64_t(t) * part.rows + first + r;
            if (part.fp32) {
                static_cast<float*>(part.out)[at] = z;
            } else {
                static_cast<B*>(part.out)[at] = __float2bfloat16_rn(z);
            }
        }
    }
}

// Block b: `kWarps * Rows` rows of one matrix.
template <int N, int Rows, bool Ldg, bool XInAdd>
__global__ void __launch_bounds__(kWarps * 32)
    project_kernel(Parts parts, const B* __restrict__ x, int cols, int n) {
    constexpr int kRows = kWarps * Rows;
    int tile = blockIdx.x, which = 0;
    while (tile >= (parts.at[which].rows + kRows - 1) / kRows) {
        tile -= (parts.at[which].rows + kRows - 1) / kRows;
        ++which;
    }
    const Projection& part = parts.at[which];
    const int first        = tile * kRows + (threadIdx.x >> 5) * Rows;
    if (part.weights.q8) {
        project_rows<N, Format::Q8G128, Rows, Ldg, XInAdd>(part, first, x, cols, n);
    } else if (part.weights.coded) {
        project_rows<N, Format::Coded12, Rows, Ldg, XInAdd>(part, first, x, cols, n);
    } else {
        project_rows<N, Format::Bf16, Rows, Ldg, XInAdd>(part, first, x, cols, n);
    }
}

// The previous INT8 wide decode (eight values a thread), selectable with
// NINFER_MISTRAL5_Q8_DECODE=8|legacy for a one-build A/B against the 32- and 16-value kernels.
__global__ void __launch_bounds__(256)
    decode_q8_legacy_kernel(const unsigned char* __restrict__ codes,
                            const unsigned char* __restrict__ scales, B* __restrict__ out,
                            int cols, int first_row, std::int64_t runs) {
    const std::int64_t run = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (run >= runs) { return; }
    const int per_row = cols / 8, row = int(run / per_row), within = int(run % per_row);
    const std::int64_t at = std::int64_t(first_row + row) * cols + std::int64_t(within) * 8;
    const uint2 word     = *reinterpret_cast<const uint2*>(codes + at);
    const int group      = within / (kQ8Group / 8);
    const auto* s = reinterpret_cast<const __half*>(
        scales + (std::int64_t(first_row + row) * (cols / kQ8Group) + group) * 2);
    const float scale = __half2float(*s);
    const float q[8] = {
        static_cast<float>(static_cast<signed char>(word.x & 0xffu)),
        static_cast<float>(static_cast<signed char>((word.x >> 8) & 0xffu)),
        static_cast<float>(static_cast<signed char>((word.x >> 16) & 0xffu)),
        static_cast<float>(static_cast<signed char>(word.x >> 24)),
        static_cast<float>(static_cast<signed char>(word.y & 0xffu)),
        static_cast<float>(static_cast<signed char>((word.y >> 8) & 0xffu)),
        static_cast<float>(static_cast<signed char>((word.y >> 16) & 0xffu)),
        static_cast<float>(static_cast<signed char>(word.y >> 24))};
    uint4 words;
    words.x = pack(q[0] * scale, q[1] * scale);
    words.y = pack(q[2] * scale, q[3] * scale);
    words.z = pack(q[4] * scale, q[5] * scale);
    words.w = pack(q[6] * scale, q[7] * scale);
    *reinterpret_cast<uint4*>(out + run * 8) = words;
}

// BF16 words of INT8 rows: 32 values a thread (one 128-column group is four consecutive threads),
// two 16-byte code loads and four 16-byte BF16 stores, with a 32-bit run index so prefill's
// per-span decode does not pay a 64-bit divide per eight values. Bit-identical to the legacy
// kernel: the same float(code) * scale products packed by the same round-to-nearest pairs.
__global__ void __launch_bounds__(256)
    decode_q8_kernel(const unsigned char* __restrict__ codes,
                     const unsigned char* __restrict__ scales, B* __restrict__ out, int cols,
                     int first_row, std::int64_t runs) {
    const std::int64_t run64 = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (run64 >= runs) { return; }
    const unsigned run     = static_cast<unsigned>(run64);
    const unsigned per_row = static_cast<unsigned>(cols) >> 5;
    const unsigned row     = run / per_row;
    const unsigned within  = run - row * per_row;
    const std::int64_t at =
        (std::int64_t(first_row) + row) * cols + std::int64_t(within) * 32;
    const uint4 lo = *reinterpret_cast<const uint4*>(codes + at);
    const uint4 hi = *reinterpret_cast<const uint4*>(codes + at + 16);
    const unsigned words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    const unsigned group    = within >> 2; // four 32-value runs per 128-column group
    const auto* s = reinterpret_cast<const __half*>(
        scales + (std::int64_t(first_row) * (cols >> 7) + std::int64_t(row) * (cols >> 7) + group) *
                     2);
    const float scale = __half2float(*s);
    unsigned packed[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned word = words[i];
        const float q0 = static_cast<float>(static_cast<signed char>(word & 0xffu)) * scale;
        const float q1 = static_cast<float>(static_cast<signed char>((word >> 8) & 0xffu)) * scale;
        const float q2 = static_cast<float>(static_cast<signed char>((word >> 16) & 0xffu)) * scale;
        const float q3 = static_cast<float>(static_cast<signed char>(word >> 24)) * scale;
        packed[2 * i]     = pack(q0, q1);
        packed[2 * i + 1] = pack(q2, q3);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + std::int64_t(row) * cols + std::int64_t(within) * 32);
    dst[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    dst[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
    dst[2] = make_uint4(packed[8], packed[9], packed[10], packed[11]);
    dst[3] = make_uint4(packed[12], packed[13], packed[14], packed[15]);
}

// NINFER_MISTRAL5_Q8_DECODE selects the INT8 wide-decode kernel for a one-build A/B:
// 8|legacy|old|0|off|false (the previous eight-value kernel), 16 (the sixteen-value kernel), or
// the default 32 (the thirty-two-value kernel).
std::atomic<int> chosen_q8_decode{-1};

int q8_decode_values() {
    int value = chosen_q8_decode.load(std::memory_order_relaxed);
    if (value < 0) {
        value = 32;
        if (const char* env = std::getenv("NINFER_MISTRAL5_Q8_DECODE")) {
            if (std::strcmp(env, "16") == 0) {
                value = 16;
            } else if (std::strcmp(env, "8") == 0 || std::strcmp(env, "legacy") == 0 ||
                       std::strcmp(env, "old") == 0 || std::strcmp(env, "0") == 0 ||
                       std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
                value = 8;
            }
        }
        chosen_q8_decode.store(value, std::memory_order_relaxed);
    }
    return value;
}

// Wide calls (prefill) read INT8 rows through this decoder: sixteen values a thread, one 16-byte
// code load and two 16-byte BF16 stores, the same `pack(float(code) * scale, ...)` bits.
__global__ void __launch_bounds__(256)
    decode_q8_wide_kernel(const unsigned char* __restrict__ codes,
                          const unsigned char* __restrict__ scales, B* __restrict__ out, int cols,
                          int first_row, std::int64_t runs) {
    const std::int64_t run = std::int64_t(blockIdx.x) * 256 + threadIdx.x;
    if (run >= runs) { return; }
    const int per_row = cols / 16, row = int(run / per_row), within = int(run % per_row);
    const std::int64_t at = std::int64_t(first_row + row) * cols + std::int64_t(within) * 16;
    const uint4 word     = __ldg(reinterpret_cast<const uint4*>(codes + at));
    const int group      = within / (kQ8Group / 16);
    const auto* s = reinterpret_cast<const __half*>(
        scales + (std::int64_t(first_row + row) * (cols / kQ8Group) + group) * 2);
    const float scale = __half2float(__ldg(s));
    const unsigned bits[4] = {word.x, word.y, word.z, word.w};
    float q[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const unsigned shift = 8 * (i & 3);
        q[i] = static_cast<float>(static_cast<signed char>((bits[i >> 2] >> shift) & 0xffu));
    }
    uint4 low, high;
    low.x  = pack(q[0] * scale, q[1] * scale);
    low.y  = pack(q[2] * scale, q[3] * scale);
    low.z  = pack(q[4] * scale, q[5] * scale);
    low.w  = pack(q[6] * scale, q[7] * scale);
    high.x = pack(q[8] * scale, q[9] * scale);
    high.y = pack(q[10] * scale, q[11] * scale);
    high.z = pack(q[12] * scale, q[13] * scale);
    high.w = pack(q[14] * scale, q[15] * scale);
    auto* const dst = reinterpret_cast<uint4*>(out + run * 16);
    dst[0]          = low;
    dst[1]          = high;
}

} // namespace

void set_project_variant(int variant) {
    if (variant >= project_variants) {
        throw std::invalid_argument("Mistral 5 projections: unknown variant");
    }
    chosen_variant.store(variant, std::memory_order_relaxed);
}

int project_variant() { return active_variant(); }

void set_q8_decode_values(int values) {
    if (values != -1 && values != 8 && values != 16 && values != 32) {
        throw std::invalid_argument("Mistral 5 INT8 decode: unknown values per thread");
    }
    chosen_q8_decode.store(values, std::memory_order_relaxed);
}

void project(const Projection* list, int count, const B* x, int cols, int n, cudaStream_t stream) {
    if (count < 1 || count > projection_parts || n < 1 || n > projection_tokens || cols % kChunk) {
        throw std::logic_error("Mistral 5 projections: invalid shape");
    }
    Parts parts;
    parts.count = count;
    bool encoded = false;
    for (int i = 0; i < count; ++i) {
        parts.at[i] = list[i];
        encoded |= list[i].weights.coded || list[i].weights.q8;
        if (list[i].weights.q8 &&
            (cols % kQ8Group || !list[i].weights.values)) {
            throw std::logic_error("Mistral 5 INT8 projection: invalid shape");
        }
    }
    const auto launch = [&]<int Rows, bool Ldg, bool XInAdd>() {
        constexpr int kRows = kWarps * Rows;
        int blocks          = 0;
        for (int i = 0; i < count; ++i) {
            blocks += (list[i].rows + kRows - 1) / kRows;
        }
        if (n == 1) {
            project_kernel<1, Rows, Ldg, XInAdd>
                <<<blocks, kWarps * 32, 0, stream>>>(parts, x, cols, n);
        } else if (n == 2 && !encoded) { // on Blackwell the kernel for four reads 12-bit words faster
            project_kernel<2, Rows, Ldg, XInAdd>
                <<<blocks, kWarps * 32, 0, stream>>>(parts, x, cols, n);
        } else if (n <= 4) {
            project_kernel<4, Rows, Ldg, XInAdd>
                <<<blocks, kWarps * 32, 0, stream>>>(parts, x, cols, n);
        } else {
            project_kernel<8, Rows, Ldg, XInAdd>
                <<<blocks, kWarps * 32, 0, stream>>>(parts, x, cols, n);
        }
    };
    switch (active_variant()) {
    case 0:
        launch.template operator()<4, false, false>();
        break;
    case 1:
        launch.template operator()<4, true, false>();
        break;
    case 2:
        launch.template operator()<2, true, false>();
        break;
    case 3:
        launch.template operator()<1, true, false>();
        break;
    default:
        launch.template operator()<1, true, true>();
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void decode(const Matrix& matrix, int first, int rows, int cols, B* out, cudaStream_t stream) {
    if (matrix.q8) {
        if (cols % kQ8Group || rows <= 0 || !matrix.values) {
            throw std::logic_error("Mistral 5 INT8 decode: invalid shape");
        }
        const auto* codes  = static_cast<const unsigned char*>(matrix.data);
        const auto* scales = codes + (matrix.values + 255) / 256 * 256;
        const int values = q8_decode_values();
        if (values == 32) {
            const std::int64_t run32 = std::int64_t(rows) * (cols / 32);
            if (run32 <= std::int64_t(std::numeric_limits<unsigned>::max())) {
                decode_q8_kernel<<<int((run32 + 255) / 256), 256, 0, stream>>>(codes, scales, out,
                                                                              cols, first, run32);
            } else {
                const std::int64_t runs = std::int64_t(rows) * (cols / 8);
                decode_q8_legacy_kernel<<<int((runs + 255) / 256), 256, 0, stream>>>(
                    codes, scales, out, cols, first, runs);
            }
        } else if (values == 16) {
            const std::int64_t runs = std::int64_t(rows) * (cols / 16);
            decode_q8_wide_kernel<<<int((runs + 255) / 256), 256, 0, stream>>>(
                codes, scales, out, cols, first, runs);
        } else {
            const std::int64_t runs = std::int64_t(rows) * (cols / 8);
            decode_q8_legacy_kernel<<<int((runs + 255) / 256), 256, 0, stream>>>(
                codes, scales, out, cols, first, runs);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ops::detail::launch_coded_decode(
        kChunk, static_cast<const unsigned char*>(matrix.data) + matrix_bytes(matrix, first, cols),
        std::int64_t(rows) * cols, out, stream);
}

} // namespace ninfer::models::mistral5::kernels
