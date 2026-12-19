#include "models/mistral5/cpu_rows_x86.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace ninfer::models::mistral5 {
namespace {

// The 16 four-bit E2M1 codes as twice their signed magnitudes: 0, .5, 1, 1.5, 2, 3, 4, 6 and
// their negatives. Twice a magnitude is a small integer, which vpshufb looks up as one signed
// byte per code; the FP32 weight is that integer times half the block's power-of-two scale
// (cpu_rows.h: every stored weight is exact, and multiplying by a power of two is exact here).
inline __m128i nibble_values() {
    alignas(16) static constexpr std::int8_t values[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
    };
    return _mm_load_si128(reinterpret_cast<const __m128i*>(values));
}

// Half of block_scale(e) for each exponent byte, computed by the same arithmetic as block_scale
// so every finite weight is the very same float as the table lookup's magnitude * scale.
inline const std::array<float, 256>& half_scales() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> scales{};
        for (int e = 0; e < 256; ++e) {
            scales[std::size_t(e)] = block_scale(static_cast<std::uint8_t>(e)) * 0.5F;
        }
        return scales;
    }();
    return table;
}

// Every stored weight is one of 16 signed values times half the block's power-of-two scale. Its
// FP32 bits have the low 16 bits zero (the 16 values have at most three significant mantissa
// bits), so binary16 holds the weight exactly whenever the binary16 exponent can hold it:
// exponents 104 (smallest 2^-24, a binary16 subnormal whose mantissa is one unit) through 140
// (largest 12 * 2^12 = 49152, below 65504); 103 and 141 lose values or overflow. The release
// artifact's expert blocks use exponents 119..121, in the middle of that range. A block outside
// the range is computed by the exact signed-integer rows instead (see run_fp16).
//
// The table holds, for each exponent in range, the 16 codes' binary16 weights as 16 low bytes
// followed by 16 high bytes: a vpshufb on the block's low and high nibbles selects each half, an
// unpack pairs them into binary16 values and vcvtph2ps widens eight at a time to the very FP32
// weights the signed-integer path computes. A 256-entry pointer table maps every exponent byte
// to its entry, or to a zero-filled dummy slot at offset 2048 for an exponent outside the range.
struct Fp16Weights {
    static constexpr int kFirst = 104, kLast = 140;

    alignas(4096) std::uint8_t bytes[4096] = {};
    const std::uint8_t* entry[256] = {};

    Fp16Weights() {
        alignas(16) static constexpr float kValues[16] = {
            0.F, 1.F, 2.F, 3.F, 4.F, 6.F, 8.F, 12.F, 0.F, -1.F, -2.F, -3.F, -4.F, -6.F, -8.F, -12.F,
        };
        for (int e = kFirst; e <= kLast; ++e) {
            const float half = block_scale(static_cast<std::uint8_t>(e)) * 0.5F;
            for (int c = 0; c < 16; ++c) {
                const float weight = kValues[c] * half;
                const std::uint16_t h = _cvtss_sh(weight, 0);
                bytes[(e - kFirst) * 32 + c]      = static_cast<std::uint8_t>(h & 0xff);
                bytes[(e - kFirst) * 32 + 16 + c] = static_cast<std::uint8_t>(h >> 8);
            }
        }
        for (int e = 0; e < 256; ++e) {
            entry[e] = e >= kFirst && e <= kLast ? bytes + (e - kFirst) * 32 : bytes + 2048;
        }
    }
};

static_assert(alignof(Fp16Weights) >= 4096,
              "the binary16 table's base must keep offsets below 2048 clear of bit 11");

inline const Fp16Weights& fp16_weights() {
    static const Fp16Weights table;
    return table;
}

// Optional software prefetch of the weight stream in the binary16 rows, off by default. The
// hardware prefetcher already keeps one worker near its compute ceiling (prefetcht0/t1/t2/nta
// distances 6..24 measured within 0.6% on one thread), but at many workers or SMT the shared
// DRAM latency may make it pay. NINFER_MISTRAL5_CPU_PREFETCH=off|0 (default) or
// DIST[:t0|t1|t2|nta] with DIST 1..64 blocks (17 bytes each) ahead.
struct RowPrefetch {
    int blocks       = 0;
    _mm_hint hint    = _MM_HINT_T0;
};

inline RowPrefetch row_prefetch() {
    static const RowPrefetch selected = [] {
        RowPrefetch out;
        const char* const env = std::getenv("NINFER_MISTRAL5_CPU_PREFETCH");
        if (env == nullptr || *env == '\0') { return out; }
        const char* const colon = std::strchr(env, ':');
        const std::string_view count_text(env, colon != nullptr ? std::size_t(colon - env)
                                                                : std::strlen(env));
        int blocks = 0;
        const bool parsed = !count_text.empty() && count_text.size() <= 3;
        if (parsed) {
            for (const char ch : count_text) {
                if (ch < '0' || ch > '9') { return out; }
                blocks = blocks * 10 + (ch - '0');
            }
        }
        if (blocks < 1 || blocks > 64) { return out; }
        _mm_hint hint = _MM_HINT_T0;
        if (colon != nullptr) {
            const std::string_view name(colon + 1);
            if (name == "t0") { hint = _MM_HINT_T0; }
            else if (name == "t1") { hint = _MM_HINT_T1; }
            else if (name == "t2") { hint = _MM_HINT_T2; }
            else if (name == "nta") { hint = _MM_HINT_NTA; }
            else { return out; }
        }
        out.blocks = blocks;
        out.hint   = hint;
        return out;
    }();
    return selected;
}

inline void prefetch_line(const char* address, _mm_hint hint) {
    switch (hint) {
    case _MM_HINT_T0: return _mm_prefetch(address, _MM_HINT_T0);
    case _MM_HINT_T1: return _mm_prefetch(address, _MM_HINT_T1);
    case _MM_HINT_T2: return _mm_prefetch(address, _MM_HINT_T2);
    case _MM_HINT_NTA: return _mm_prefetch(address, _MM_HINT_NTA);
    }
    _mm_prefetch(address, _MM_HINT_T0);
}

template <int C>
void activate_rows(const CpuRowsCall& call) {
    for (int c = 0; c < C; ++c) {
        for (int r = call.begin; r < call.end; r += 8) {
            __m256 x = _mm256_loadu_ps(call.out[c] + r);
            if (call.activate) { x = relu2(x); }
            _mm256_storeu_ps(call.out[c] + r, to_bf16(x));
        }
    }
}

template <int C>
inline void store_row(const CpuRowsCall& call, int r, const __m256 acc[C][4]) {
    for (int c = 0; c < C; ++c) {
        call.out[c][r] = tree(_mm256_add_ps(acc[c][0], acc[c][2]),
                              _mm256_add_ps(acc[c][1], acc[c][3]));
    }
}

// One block's 32 weights through binary16: `fore` points at the exponent's entry. The block's
// two nibble halves are looked up in the low-byte and high-byte 16-code tables, paired into
// binary16 values and widened to FP32; the four FP32 vectors are the same bit patterns as the
// signed-integer rows produce (see Fp16Weights for the exact exponent range).
inline void fp16_block(const std::uint8_t* w, const std::uint8_t* fore, __m128i mask,
                       __m256 wv[4]) {
    const __m128i tlo = _mm_load_si128(reinterpret_cast<const __m128i*>(fore));
    const __m128i thi = _mm_load_si128(reinterpret_cast<const __m128i*>(fore + 16));
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
    const __m128i ln  = _mm_and_si128(raw, mask);
    const __m128i hn  = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    const __m128i l_lo = _mm_shuffle_epi8(tlo, ln);
    const __m128i l_hi = _mm_shuffle_epi8(thi, ln);
    const __m128i h_lo = _mm_shuffle_epi8(tlo, hn);
    const __m128i h_hi = _mm_shuffle_epi8(thi, hn);
    wv[0] = _mm256_cvtph_ps(_mm_unpacklo_epi8(l_lo, l_hi));
    wv[1] = _mm256_cvtph_ps(_mm_unpackhi_epi8(l_lo, l_hi));
    wv[2] = _mm256_cvtph_ps(_mm_unpacklo_epi8(h_lo, h_hi));
    wv[3] = _mm256_cvtph_ps(_mm_unpackhi_epi8(h_lo, h_hi));
}

// One block's 32 weights by the signed-integer path, the exact fallback for a block whose
// exponent is outside the binary16-exact range. Not inlined: only the safe path calls it, on
// blocks the fast binary16 table cannot represent exactly.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void lut_block(const std::uint8_t* w, __m256 wv[4]) {
    const __m128i values = nibble_values();
    const auto& scales   = half_scales();
    const __m256 scale   = _mm256_broadcast_ss(&scales[w[0]]);
    const __m128i raw    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
    const __m128i low    = _mm_and_si128(raw, _mm_set1_epi8(0x0f));
    const __m128i high   = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0f));
    const __m128i lo8    = _mm_shuffle_epi8(values, low);
    const __m128i hi8    = _mm_shuffle_epi8(values, high);
    wv[0] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo8)), scale);
    wv[1] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo8, 8))),
                          scale);
    wv[2] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi8)), scale);
    wv[3] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi8, 8))),
                          scale);
}

// The signed-integer rows for one row: the exact fallback for a row with an exponent outside
// the binary16-exact range.
template <int C>
void run_lut_row(const CpuRowsCall& call, int r) {
    const __m128i values      = nibble_values();
    const auto& scales        = half_scales();
    const int steps           = call.k / 32;
    const std::int64_t stride = std::int64_t(steps) * kMxfp4Block;
    const std::uint8_t* w     = call.weights + std::int64_t(r) * stride;
    __m256 acc[C][4];
    for (int c = 0; c < C; ++c) {
        for (int j = 0; j < 4; ++j) { acc[c][j] = _mm256_setzero_ps(); }
    }
    for (int b = 0; b < steps; ++b, w += kMxfp4Block) {
        const __m256 scale = _mm256_broadcast_ss(&scales[w[0]]);
        const __m128i raw  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
        const __m128i low  = _mm_and_si128(raw, _mm_set1_epi8(0x0f));
        const __m128i high = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0f));
        const __m128i lo8  = _mm_shuffle_epi8(values, low);
        const __m128i hi8  = _mm_shuffle_epi8(values, high);
        const __m256 w0 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo8)), scale);
        const __m256 w1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo8, 8))), scale);
        const __m256 w2 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi8)), scale);
        const __m256 w3 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi8, 8))), scale);
        const int at = b * 32;
        for (int c = 0; c < C; ++c) {
            const float* x = call.x[c] + at;
            acc[c][0] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), acc[c][0]);
            acc[c][1] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + 8), acc[c][1]);
            acc[c][2] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x + 16), acc[c][2]);
            acc[c][3] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x + 24), acc[c][3]);
        }
    }
    store_row<C>(call, r, acc);
}

// The signed-integer rows for every columns count: vpshufb nibble LUT, int8 -> int32 -> FP32
// times scale, and the lane FMA chain of cpu_rows.h. NINFER_MISTRAL5_CPU_ROWS=lut runs these
// for the whole call (the path this file had before the binary16 table); blocks are read two
// at a time so the loads and decodes overlap their FMAs.
template <int C>
void run_lut(const CpuRowsCall& call) {
    const __m128i values      = nibble_values();
    const auto& scales        = half_scales();
    const int steps           = call.k / 32;
    const std::int64_t stride = std::int64_t(steps) * kMxfp4Block;

    const auto block = [&](const std::uint8_t* w, int at, __m256 acc[C][4]) {
        const __m256 scale = _mm256_broadcast_ss(&scales[w[0]]);
        const __m128i raw  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
        const __m128i low  = _mm_and_si128(raw, _mm_set1_epi8(0x0f));
        const __m128i high = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0f));
        const __m128i lo8  = _mm_shuffle_epi8(values, low);
        const __m128i hi8  = _mm_shuffle_epi8(values, high);
        const __m256 w0 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo8)), scale);
        const __m256 w1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo8, 8))), scale);
        const __m256 w2 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi8)), scale);
        const __m256 w3 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi8, 8))), scale);
        for (int c = 0; c < C; ++c) {
            const float* x = call.x[c] + at;
            acc[c][0]      = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), acc[c][0]);
            acc[c][1]      = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + 8), acc[c][1]);
            acc[c][2]      = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x + 16), acc[c][2]);
            acc[c][3]      = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x + 24), acc[c][3]);
        }
    };

    for (int r = call.begin; r < call.end; ++r) {
        const std::uint8_t* w = call.weights + std::int64_t(r) * stride;
        __m256 acc[C][4];
        for (int c = 0; c < C; ++c) {
            for (int j = 0; j < 4; ++j) { acc[c][j] = _mm256_setzero_ps(); }
        }
        int b = 0;
        for (; b + 1 < steps; b += 2) {
            if (b + 6 < steps) {
                _mm_prefetch(reinterpret_cast<const char*>(w + 6 * kMxfp4Block), _MM_HINT_T0);
            }
            block(w, b * 32, acc);
            block(w + kMxfp4Block, (b + 1) * 32, acc);
            w += 2 * kMxfp4Block;
        }
        if (b < steps) { block(w, b * 32, acc); }
        store_row<C>(call, r, acc);
    }
    activate_rows<C>(call);
}

// The binary16 rows with the activation and BF16 rounding pass. U blocks of a row per loop
// iteration share the loop control and x pointer advance. Each block's entry pointer is ORed
// into `seen`: every binary16-table entry lies below offset 2048 of the 4096-byte-aligned table
// (bit 11 clear), the out-of-range dummy entry is at offset 2048 (bit 11 set), so a row that
// touched one is recomputed exactly by run_lut_row right after the fast pass.
template <int C, int U, bool PREFETCH>
void run_fp16(const CpuRowsCall& call) {
    const RowPrefetch prefetch = PREFETCH ? row_prefetch() : RowPrefetch{};
    const Fp16Weights& weights = fp16_weights();
    const std::uint8_t* const* const entry = weights.entry;
    const __m128i mask     = _mm_set1_epi8(0x0f);
    const int steps        = call.k / 32;
    const std::int64_t stride = std::int64_t(steps) * kMxfp4Block;

    for (int r = call.begin; r < call.end; ++r) {
        const std::uint8_t* const row = call.weights + std::int64_t(r) * stride;
        const float* xp[C];
        for (int c = 0; c < C; ++c) { xp[c] = call.x[c]; }
        __m256 acc[C][4];
        for (int c = 0; c < C; ++c) {
            for (int j = 0; j < 4; ++j) { acc[c][j] = _mm256_setzero_ps(); }
        }
        std::uintptr_t seen = 0;
        const std::uint8_t* w = row;
        int b = 0;
        for (; b + U - 1 < steps; b += U, w += U * kMxfp4Block) {
            for (int u = 0; u < U; ++u) {
                if constexpr (PREFETCH) {
                    if (b + u + prefetch.blocks < steps) {
                        prefetch_line(reinterpret_cast<const char*>(
                                          w + (u + prefetch.blocks) * kMxfp4Block),
                                      prefetch.hint);
                    }
                }
                const std::uint8_t* const fore = entry[w[u * kMxfp4Block]];
                seen |= reinterpret_cast<std::uintptr_t>(fore);
                __m256 wv[4];
                fp16_block(w + u * kMxfp4Block, fore, mask, wv);
                const int off = u * 32;
                for (int c = 0; c < C; ++c) {
                    const float* x = xp[c] + off;
                    acc[c][0] = _mm256_fmadd_ps(wv[0], _mm256_loadu_ps(x), acc[c][0]);
                    acc[c][1] = _mm256_fmadd_ps(wv[1], _mm256_loadu_ps(x + 8), acc[c][1]);
                    acc[c][2] = _mm256_fmadd_ps(wv[2], _mm256_loadu_ps(x + 16), acc[c][2]);
                    acc[c][3] = _mm256_fmadd_ps(wv[3], _mm256_loadu_ps(x + 24), acc[c][3]);
                }
            }
            for (int c = 0; c < C; ++c) { xp[c] += 32 * U; }
        }
        for (; b < steps; ++b, w += kMxfp4Block) {
            if constexpr (PREFETCH) {
                if (b + prefetch.blocks < steps) {
                    prefetch_line(
                        reinterpret_cast<const char*>(w + prefetch.blocks * kMxfp4Block),
                        prefetch.hint);
                }
            }
            const std::uint8_t* const fore = entry[w[0]];
            seen |= reinterpret_cast<std::uintptr_t>(fore);
            __m256 wv[4];
            fp16_block(w, fore, mask, wv);
            for (int c = 0; c < C; ++c) {
                const float* x = xp[c];
                acc[c][0] = _mm256_fmadd_ps(wv[0], _mm256_loadu_ps(x), acc[c][0]);
                acc[c][1] = _mm256_fmadd_ps(wv[1], _mm256_loadu_ps(x + 8), acc[c][1]);
                acc[c][2] = _mm256_fmadd_ps(wv[2], _mm256_loadu_ps(x + 16), acc[c][2]);
                acc[c][3] = _mm256_fmadd_ps(wv[3], _mm256_loadu_ps(x + 24), acc[c][3]);
            }
            for (int c = 0; c < C; ++c) { xp[c] += 32; }
        }
        if ((seen & 2048U) == 0) {
            store_row<C>(call, r, acc);
        } else {
            run_lut_row<C>(call, r);
        }
    }
    activate_rows<C>(call);
}

// Safe variant (default; NINFER_MISTRAL5_CPU_ROWS=safe): U blocks at a time check the group's entry
// pointers before use. A group with no out-of-range exponent (table bit 11 clear) runs the
// branch-free binary16 body; the first group with such a block leaves the fast loop and the
// row finishes block by block with lut_block only where needed. Earlier valid groups keep
// their accumulators and FMA order, so no row is computed twice and every exponent 0..255
// stays bit-exact.
template <int C, int U, bool PREFETCH>
void run_fp16_safe(const CpuRowsCall& call) {
    const RowPrefetch prefetch = PREFETCH ? row_prefetch() : RowPrefetch{};
    const Fp16Weights& weights = fp16_weights();
    const std::uint8_t* const* const entry = weights.entry;
    const __m128i mask     = _mm_set1_epi8(0x0f);
    const int steps        = call.k / 32;
    const std::int64_t stride = std::int64_t(steps) * kMxfp4Block;

    for (int r = call.begin; r < call.end; ++r) {
        const std::uint8_t* const row = call.weights + std::int64_t(r) * stride;
        const float* xp[C];
        for (int c = 0; c < C; ++c) { xp[c] = call.x[c]; }
        __m256 acc[C][4];
        for (int c = 0; c < C; ++c) {
            for (int j = 0; j < 4; ++j) { acc[c][j] = _mm256_setzero_ps(); }
        }
        const auto fma_block = [&](int off, const __m256 wv[4]) {
            for (int c = 0; c < C; ++c) {
                const float* x = xp[c] + off;
                acc[c][0] = _mm256_fmadd_ps(wv[0], _mm256_loadu_ps(x), acc[c][0]);
                acc[c][1] = _mm256_fmadd_ps(wv[1], _mm256_loadu_ps(x + 8), acc[c][1]);
                acc[c][2] = _mm256_fmadd_ps(wv[2], _mm256_loadu_ps(x + 16), acc[c][2]);
                acc[c][3] = _mm256_fmadd_ps(wv[3], _mm256_loadu_ps(x + 24), acc[c][3]);
            }
        };
        const std::uint8_t* w = row;
        int b = 0;
        for (; b + U - 1 < steps; b += U, w += U * kMxfp4Block) {
            const std::uint8_t* fore[U];
            std::uintptr_t seen = 0;
            for (int u = 0; u < U; ++u) {
                if constexpr (PREFETCH) {
                    if (b + u + prefetch.blocks < steps) {
                        prefetch_line(reinterpret_cast<const char*>(
                                          w + (u + prefetch.blocks) * kMxfp4Block),
                                      prefetch.hint);
                    }
                }
                fore[u] = entry[w[u * kMxfp4Block]];
                seen |= reinterpret_cast<std::uintptr_t>(fore[u]);
            }
            if (__builtin_expect((seen & 2048U) != 0, 0)) { break; }
            for (int u = 0; u < U; ++u) {
                __m256 wv[4];
                fp16_block(w + u * kMxfp4Block, fore[u], mask, wv);
                fma_block(u * 32, wv);
            }
            for (int c = 0; c < C; ++c) { xp[c] += 32 * U; }
        }
        for (; b < steps; ++b, w += kMxfp4Block) {
            const std::uint8_t* const fore = entry[w[0]];
            __m256 wv[4];
            if (__builtin_expect((reinterpret_cast<std::uintptr_t>(fore) & 2048U) == 0, 1)) {
                fp16_block(w, fore, mask, wv);
            } else {
                lut_block(w, wv);
            }
            fma_block(0, wv);
            for (int c = 0; c < C; ++c) { xp[c] += 32; }
        }
        store_row<C>(call, r, acc);
    }
    activate_rows<C>(call);
}

// The previous AVX2 implementation (vpermd lookups), kept for one-build A/B isolation through
// NINFER_MISTRAL5_CPU_ROWS=baseline; every path gives the same bits.
template <int C>
void run_baseline(const CpuRowsCall& call) {
    const __m256 magnitudes = _mm256_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F);
    const __m256i sign      = _mm256_set1_epi32(int(0x80000000U));
    rows<C>(call, [&](const std::uint8_t* w, float* sums) {
        __m256 acc[C][4];
        for (auto& lanes : acc) {
            for (auto& lane : lanes) { lane = _mm256_setzero_ps(); }
        }
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m256 table = _mm256_mul_ps(magnitudes, _mm256_set1_ps(block_scale(w[0])));
            for (int h = 0; h < 2; ++h) {
                const __m256i codes = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 1 + 8 * h)));
                const __m256 low = _mm256_castsi256_ps(
                    _mm256_xor_si256(_mm256_castps_si256(_mm256_permutevar8x32_ps(table, codes)),
                                     _mm256_and_si256(_mm256_slli_epi32(codes, 28), sign)));
                const __m256 high = _mm256_castsi256_ps(
                    _mm256_xor_si256(_mm256_castps_si256(_mm256_permutevar8x32_ps(
                                         table, _mm256_srli_epi32(codes, 4))),
                                     _mm256_and_si256(_mm256_slli_epi32(codes, 24), sign)));
                for (int c = 0; c < C; ++c) {
                    const float* x = call.x[c] + at + 8 * h;
                    acc[c][h]      = _mm256_fmadd_ps(low, _mm256_loadu_ps(x), acc[c][h]);
                    acc[c][2 + h]  = _mm256_fmadd_ps(high, _mm256_loadu_ps(x + 16), acc[c][2 + h]);
                }
            }
        }
        for (int c = 0; c < C; ++c) {
            sums[c] =
                tree(_mm256_add_ps(acc[c][0], acc[c][2]), _mm256_add_ps(acc[c][1], acc[c][3]));
        }
    });
}

enum class RowsPath { Safe, Fp16, Lut, Baseline };

// NINFER_MISTRAL5_CPU_ROWS=baseline: the old vpermd rows; =lut (or vpshufb): the signed-integer
// vpshufb rows without the binary16 table; =fast (or optimistic): the old optimistic binary16
// rows (one pass, and a full signed-integer recompute only for a row with an out-of-range
// block); unset/other: the safe binary16 rows, whose per-block fallback never recomputes a row.
RowsPath rows_path() {
    static const RowsPath selected = [] {
        const char* const env = std::getenv("NINFER_MISTRAL5_CPU_ROWS");
        if (env == nullptr) { return RowsPath::Safe; }
        const std::string_view name(env);
        if (name == "baseline") { return RowsPath::Baseline; }
        if (name == "lut" || name == "vpshufb") { return RowsPath::Lut; }
        if (name == "fast" || name == "optimistic") { return RowsPath::Fp16; }
        return RowsPath::Safe;
    }();
    return selected;
}

} // namespace

void cpu_rows_avx2(const CpuRowsCall& call) {
    switch (rows_path()) {
    case RowsPath::Baseline:
        switch (call.columns) {
        case 1: return run_baseline<1>(call);
        case 2: return run_baseline<2>(call);
        case 3: return run_baseline<3>(call);
        default: return run_baseline<4>(call);
        }
    case RowsPath::Lut:
        switch (call.columns) {
        case 1: return run_lut<1>(call);
        case 2: return run_lut<2>(call);
        case 3: return run_lut<3>(call);
        default: return run_lut<4>(call);
        }
    case RowsPath::Fp16:
        if (row_prefetch().blocks > 0) {
            switch (call.columns) {
            case 1: return run_fp16<1, 4, true>(call);
            case 2: return run_fp16<2, 4, true>(call);
            case 3: return run_fp16<3, 2, true>(call);
            default: return run_fp16<4, 1, true>(call);
            }
        }
        switch (call.columns) {
        case 1: return run_fp16<1, 4, false>(call);
        case 2: return run_fp16<2, 4, false>(call);
        case 3: return run_fp16<3, 2, false>(call);
        default: return run_fp16<4, 1, false>(call);
        }
    default:
        if (row_prefetch().blocks > 0) {
            switch (call.columns) {
            case 1: return run_fp16_safe<1, 4, true>(call);
            case 2: return run_fp16_safe<2, 4, true>(call);
            case 3: return run_fp16_safe<3, 2, true>(call);
            default: return run_fp16_safe<4, 1, true>(call);
            }
        }
        switch (call.columns) {
        case 1: return run_fp16_safe<1, 4, false>(call);
        case 2: return run_fp16_safe<2, 4, false>(call);
        case 3: return run_fp16_safe<3, 2, false>(call);
        default: return run_fp16_safe<4, 1, false>(call);
        }
    }
}

} // namespace ninfer::models::mistral5
