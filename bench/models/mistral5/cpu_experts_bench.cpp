// Standalone CPU microbenchmark for Mistral 5 Nano's routed experts on host memory:
// 768 -> 4096 squared-ReLU -> 768, MXFP4 17-byte blocks (32 values), one to four pair columns per
// expert. Runs without a GPU: it needs no CUDA headers and can be compiled with g++ alone (see
// README/handoff) or built by CMake as ninfer_mistral5_cpu_experts_bench.
//
// Kernels:
//   avx2      production cpu_rows_avx2 (bit-exact with narrow_kernel / scalar rows; binary16
//             table for artifact-scale blocks, signed-integer vpshufb LUT for any other block)
//   baseline  the previous AVX2 rows (vpermd table lookups), for before/after comparison
//   q8        LOSSY variant B: int8 activations per 32-value block, vpmaddubsw/vpmaddwd with
//             unsigned weights (offset by +12), FP32 vector block accumulation and scaling.
//
// NINFER_EXPERT_TASKS_PER_THREAD mirrors Mistral 5's phase task target (default 16; 3 is the
// generic pool's three tasks per thread) for A/B of task blocking on this kernel.
// NINFER_EXPERT_CPU_SMT=1 makes the pool use every allowed logical CPU (both SMT siblings of
// each physical core) instead of one per core, so --threads can go up to 2x the core count.
// --mem-probe measures the raw DRAM read ceiling with the same threads/pinning/buffer (a
// buffer > L3) so the kernel's stored-weight GB/s per worker can be read against this machine's
// measured bandwidth limit rather than only the theoretical --ram-gbs.
//
// Reported per config: effective stored-weight GB/s for the whole pool and per worker
// (actual threads), us/expert, us/call and, with --ram-gbs, the pool's share of that DRAM
// ceiling. --per-worker also times each task per worker thread (min/avg/max worker GB/s and
// byte share) to expose a slow or mispinned worker.
//
// CPU pinning: workers stay inside sched_getaffinity; by default one worker per physical core
// (CpuSpinPool). --cores picks logical CPUs (e.g. 0-7,16); --no-pin allows one per logical CPU.
//
// usage: ninfer_mistral5_cpu_experts_bench [--threads 1,2,4,8,16,24] [--cores LIST] [--no-pin]
//        [--experts 10] [--working-experts 64] [--columns 1] [--reps 5]
//        [--kernel avx2|baseline|q8|all] [--error] [--per-worker] [--ram-gbs 204]
#include "core/cpu_spin_pool.h"
#include "models/mistral5/cpu_rows.h"
#include "models/mistral5/cpu_rows_x86.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#    include <sched.h>
#endif

namespace {

// A pinned CpuSpinPool pins its calling thread (the service thread in production) to the first
// core. The benchmark runs many configurations on one process, so it restores the original
// affinity mask after each measurement.
struct AffinityGuard {
#if defined(__linux__)
    cpu_set_t saved{};
    bool valid = false;
    AffinityGuard() { valid = sched_getaffinity(0, sizeof(saved), &saved) == 0; }
    ~AffinityGuard() {
        if (valid) { sched_setaffinity(0, sizeof(saved), &saved); }
    }
#endif
};

using namespace ninfer;
using namespace ninfer::models::mistral5;

constexpr int kLatent = 768, kWidth = 4096;
constexpr int kUpBytes   = kWidth * (kLatent / 32) * kMxfp4Block; // 1,671,168
constexpr int kDownBytes = kLatent * (kWidth / 32) * kMxfp4Block; // 1,671,168
constexpr std::size_t kExpertBytes = std::size_t(kUpBytes) + kDownBytes;

std::vector<std::string> split_text(const std::string& text, char sep = ',') {
    std::vector<std::string> out;
    std::stringstream stream(text);
    for (std::string item; std::getline(stream, item, sep);) {
        if (!item.empty()) { out.push_back(item); }
    }
    return out;
}

std::vector<int> split_ints(const std::string& text) {
    std::vector<int> out;
    for (const auto& item : split_text(text)) {
        const auto dash = item.find('-');
        if (dash == std::string::npos) {
            out.push_back(std::stoi(item));
            continue;
        }
        const int first = std::stoi(item.substr(0, dash));
        const int last  = std::stoi(item.substr(dash + 1));
        if (last < first) { throw std::invalid_argument("bad range " + item); }
        for (int i = first; i <= last; ++i) { out.push_back(i); }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// baseline AVX2 rows (the previous implementation)

// A cast-free variant of the baseline that uses CpuRowsCall's own pointers; same arithmetic.
void baseline(const CpuRowsCall& call) {
    const __m256 magnitudes = _mm256_setr_ps(0.F, .5F, 1.F, 1.5F, 2.F, 3.F, 4.F, 6.F);
    const __m256i sign      = _mm256_set1_epi32(int(0x80000000U));
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    for (int r = call.begin; r < call.end; ++r) {
        const std::uint8_t* w = call.weights + r * stride;
        __m256 acc[kCpuColumns][4];
        for (int c = 0; c < call.columns; ++c) {
            for (int j = 0; j < 4; ++j) { acc[c][j] = _mm256_setzero_ps(); }
        }
        for (int at = 0; at < call.k; at += 32, w += kMxfp4Block) {
            const __m256 table = _mm256_mul_ps(magnitudes, _mm256_set1_ps(block_scale(w[0])));
            for (int h = 0; h < 2; ++h) {
                const __m256i codes = _mm256_cvtepu8_epi32(
                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + 1 + 8 * h)));
                const __m256 low = _mm256_castsi256_ps(_mm256_xor_si256(
                    _mm256_castps_si256(_mm256_permutevar8x32_ps(table, codes)),
                    _mm256_and_si256(_mm256_slli_epi32(codes, 28), sign)));
                const __m256 high = _mm256_castsi256_ps(_mm256_xor_si256(
                    _mm256_castps_si256(_mm256_permutevar8x32_ps(
                        table, _mm256_srli_epi32(codes, 4))),
                    _mm256_and_si256(_mm256_slli_epi32(codes, 24), sign)));
                for (int c = 0; c < call.columns; ++c) {
                    const float* x = call.x[c] + at + 8 * h;
                    acc[c][h]     = _mm256_fmadd_ps(low, _mm256_loadu_ps(x), acc[c][h]);
                    acc[c][2 + h] = _mm256_fmadd_ps(high, _mm256_loadu_ps(x + 16), acc[c][2 + h]);
                }
            }
        }
        for (int c = 0; c < call.columns; ++c) {
            call.out[c][r] = tree(_mm256_add_ps(acc[c][0], acc[c][2]),
                                  _mm256_add_ps(acc[c][1], acc[c][3]));
        }
    }
    for (int c = 0; c < call.columns; ++c) {
        for (int r = call.begin; r < call.end; r += 8) {
            __m256 x = _mm256_loadu_ps(call.out[c] + r);
            if (call.activate) { x = relu2(x); }
            _mm256_storeu_ps(call.out[c] + r, to_bf16(x));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Variant B (lossy): MXFP4 weights against per-block int8 activations.

struct Q8RowsCall {
    const std::uint8_t* weights = nullptr;
    int k = 0, begin = 0, end = 0, columns = 0;
    const std::int8_t* codes[kCpuColumns] = {};
    const float* scales[kCpuColumns]      = {}; // one per 32-value block
    const std::int32_t* sums[kCpuColumns] = {}; // sum of the block's codes
    float* out[kCpuColumns] = {};
    bool activate           = false;
};

void quantize_q8(const float* x, int k, std::int8_t* codes, float* scales, std::int32_t* sums) {
    for (int at = 0; at < k; at += 32) {
        float amax = 0.F;
        for (int j = 0; j < 32; ++j) { amax = std::max(amax, std::fabs(x[at + j])); }
        const float d  = amax / 127.F;
        const float inv = d > 0.F ? 1.F / d : 0.F;
        std::int32_t sum = 0;
        for (int j = 0; j < 32; ++j) {
            int v = 0;
            if (inv > 0.F) {
                v = int(std::lrintf(x[at + j] * inv));
                v = std::clamp(v, -127, 127);
            }
            codes[at + j] = static_cast<std::int8_t>(v);
            sum += v;
        }
        scales[at / 32] = d;
        sums[at / 32]   = sum;
    }
}

inline __m128i q8_weight_lut() {
    // 12 + 2 * signed E2M1 magnitude (all in [0, 24]); code 8's -0 is offset to 12.
    alignas(16) static constexpr std::uint8_t values[16] = {
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    };
    return _mm_load_si128(reinterpret_cast<const __m128i*>(values));
}

inline float scale_from_byte(std::uint8_t e) { return block_scale(e); }

void q8_rows(const Q8RowsCall& call) {
    const __m128i lut = q8_weight_lut();
    const __m256i ones = _mm256_set1_epi16(1);
    const std::int64_t stride = std::int64_t(call.k / 32) * kMxfp4Block;
    const int blocks = call.k / 32;
    for (int r = call.begin; r < call.end; ++r) {
        const std::uint8_t* w = call.weights + r * stride;
        __m256 acc_raw[kCpuColumns];
        float correct[kCpuColumns] = {};
        for (int c = 0; c < call.columns; ++c) { acc_raw[c] = _mm256_setzero_ps(); }
        for (int b = 0; b < blocks; ++b, w += kMxfp4Block) {
            const float weight_scale = scale_from_byte(w[0]);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + 1));
            const __m128i lo  = _mm_and_si128(raw, _mm_set1_epi8(0x0f));
            const __m128i hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0f));
            const __m128i wl  = _mm_shuffle_epi8(lut, lo);
            const __m128i wh  = _mm_shuffle_epi8(lut, hi);
            const __m256i wu  = _mm256_inserti128_si256(_mm256_castsi128_si256(wl), wh, 1);
            const int at = b * 32;
            for (int c = 0; c < call.columns; ++c) {
                const __m256i q = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(call.codes[c] + at));
                const __m256i p16 = _mm256_maddubs_epi16(wu, q);
                const __m256i p32 = _mm256_madd_epi16(p16, ones);
                const float factor = weight_scale * 0.5F * call.scales[c][b];
                const __m256 f = _mm256_set1_ps(factor);
                acc_raw[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), f, acc_raw[c]);
                correct[c] += float(-12 * call.sums[c][b]) * factor;
            }
        }
        for (int c = 0; c < call.columns; ++c) {
            const __m256 pairs = _mm256_hadd_ps(acc_raw[c], acc_raw[c]);
            const __m256 quads = _mm256_hadd_ps(pairs, pairs);
            const __m128 eight = _mm_add_ps(_mm256_castps256_ps128(quads),
                                            _mm256_extractf128_ps(quads, 1));
            const float sum = _mm_cvtss_f32(eight) + correct[c];
            call.out[c][r] = sum;
        }
    }
    // Activation and BF16 rounding use the same vectors as the exact kernels.
    for (int c = 0; c < call.columns; ++c) {
        for (int r = call.begin; r < call.end; r += 8) {
            __m256 x = _mm256_loadu_ps(call.out[c] + r);
            if (call.activate) { x = relu2(x); }
            _mm256_storeu_ps(call.out[c] + r, to_bf16(x));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Harness

struct Workspace {
    // Expert 0's weights: w1 (up) at 0, w2 (down) at kUpBytes.
    int experts = 0;
    std::vector<std::uint8_t> weights; // experts * kExpertBytes
    const std::uint8_t* up(int e) const { return weights.data() + std::size_t(e) * kExpertBytes; }
    const std::uint8_t* down(int e) const { return up(e) + kUpBytes; }
};

Workspace make_workspace(int experts, std::uint32_t seed) {
    Workspace ws;
    ws.experts = experts;
    ws.weights.resize(std::size_t(experts) * kExpertBytes);
    std::mt19937 rng(seed);
    for (int e = 0; e < experts; ++e) {
        std::uint8_t* up   = ws.weights.data() + std::size_t(e) * kExpertBytes;
        std::uint8_t* down = up + kUpBytes;
        for (auto [base, bytes] : {std::pair{up, kUpBytes}, std::pair{down, kDownBytes}}) {
            for (int at = 0; at < bytes; at += kMxfp4Block) {
                // Stored MXFP4 scales are small powers of two (around 2^-4 .. 2^-1 in the release).
                base[at] = static_cast<std::uint8_t>(119 + (rng() % 3));
                for (int j = 1; j < kMxfp4Block; ++j) {
                    base[at + j] = static_cast<std::uint8_t>(rng());
                }
            }
        }
    }
    return ws;
}

struct GroupData {
    int expert = 0;
    std::vector<float> mid;  // columns * kWidth
    std::vector<float> out;  // columns * kLatent
    // q8 only: quantized input (w1) and middle (w2) per column.
    std::vector<std::int8_t> qin, qmid;
    std::vector<float> sin, smid;
    std::vector<std::int32_t> sumin, summid;
};

struct Options {
    std::string kernels = "avx2";
    std::vector<int> threads = {1, 2, 4, 8, 12, 16, 20, 24};
    std::vector<int> cores;
    bool pin = true;
    int experts_per_call = 10;
    int working_experts  = 64;
    int columns          = 1;
    int reps             = 5;
    bool error           = false;
    bool per_worker      = false;
    bool check           = false;
    bool mem_probe       = false;
    int mem_mib          = 256;
    int mem_reps         = 3;
    double ram_gbs       = 204.0; // EPYC 7352: 8ch DDR4-3200, ~204 GB/s theoretical
};

// Per-worker task timing for --per-worker. Each pool thread claims one slot per measurement
// generation and accumulates its own bytes and nanoseconds (cache-line separated, no lock).
struct WorkerMeter {
    static constexpr int kMaxWorkers = 128;
    struct alignas(64) Stat {
        std::atomic<long long> bytes{0};
        std::atomic<long long> ns{0};
    };
    Stat stats[kMaxWorkers];
    std::atomic<int> slots{0};
    std::atomic<unsigned> generation{0};

    void reset() {
        for (auto& s : stats) {
            s.bytes.store(0, std::memory_order_relaxed);
            s.ns.store(0, std::memory_order_relaxed);
        }
        slots.store(0, std::memory_order_relaxed);
        static std::atomic<unsigned> next_generation{0};
        generation.store(next_generation.fetch_add(1, std::memory_order_relaxed) + 1,
                         std::memory_order_relaxed);
    }
    void add(std::chrono::steady_clock::time_point start, double bytes) {
        thread_local unsigned seen_generation = 0;
        thread_local int slot = -1;
        const unsigned gen = generation.load(std::memory_order_relaxed);
        if (seen_generation != gen) {
            seen_generation = gen;
            slot = slots.fetch_add(1, std::memory_order_relaxed);
            if (slot >= kMaxWorkers) { slot = -1; }
        }
        if (slot < 0) { return; }
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - start)
                            .count();
        stats[slot].bytes.fetch_add(static_cast<long long>(bytes), std::memory_order_relaxed);
        stats[slot].ns.fetch_add(ns, std::memory_order_relaxed);
    }
};

std::atomic<WorkerMeter*> active_meter{nullptr};

// Mirror Mistral 5's CPU phase task target (same env override; 3 restores the generic target).
double tasks_per_thread() {
    static const double selected = [] {
        const char* const env = std::getenv("NINFER_EXPERT_TASKS_PER_THREAD");
        if (env != nullptr) {
            char* end = nullptr;
            const double value = std::strtod(env, &end);
            if (end != env && *end == '\0' && std::isfinite(value) && value > 0.0) {
                return value;
            }
        }
        return 16.0;
    }();
    return selected;
}

long run_call(CpuSpinPool& pool, const Workspace& ws, const std::vector<int>& ids,
              const std::vector<float>& inputs, int columns, const std::string& kernel,
              std::vector<GroupData>& groups) {
    WorkerMeter* const meter = active_meter.load(std::memory_order_relaxed);
    const int groups_count = int(ids.size());
    groups.resize(std::size_t(groups_count));
    for (int g = 0; g < groups_count; ++g) {
        groups[g].expert = ids[std::size_t(g)];
        groups[g].mid.resize(std::size_t(columns) * kWidth);
        groups[g].out.resize(std::size_t(columns) * kLatent);
    }
    const bool lossy = kernel == "q8";
    const int threads = int(pool.threads());
    // Up phase: kLatent -> kWidth, squared ReLU, BF16.
    if (lossy) {
        for (int g = 0; g < groups_count; ++g) {
            auto& gd = groups[std::size_t(g)];
            gd.qin.resize(std::size_t(columns) * kLatent);
            gd.sin.resize(std::size_t(columns) * (kLatent / 32));
            gd.sumin.resize(std::size_t(columns) * (kLatent / 32));
            for (int c = 0; c < columns; ++c) {
                quantize_q8(inputs.data() + std::size_t(c) * kLatent, kLatent,
                            gd.qin.data() + std::size_t(c) * kLatent,
                            gd.sin.data() + std::size_t(c) * (kLatent / 32),
                            gd.sumin.data() + std::size_t(c) * (kLatent / 32));
            }
        }
    }
    std::vector<RowPart> parts{std::size_t(groups_count)};
    for (int g = 0; g < groups_count; ++g) {
        parts[std::size_t(g)] = {kWidth, 1.0 + 0.25 * double(std::max(columns, 1) - 1)};
    }
    const auto uptasks = row_tasks(parts, std::uint32_t(threads), 16, tasks_per_thread());
    pool.run(uptasks.size(), [&](std::size_t ti) {
        const RowTask& task = uptasks[ti];
        const auto t0 = meter ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto& gd = groups[task.part];
        if (lossy) {
            Q8RowsCall call{};
            call.weights = ws.up(gd.expert);
            call.k       = kLatent;
            call.begin   = task.begin;
            call.end     = task.end;
            call.columns = columns;
            call.activate = true;
            for (int c = 0; c < columns; ++c) {
                call.codes[c]  = gd.qin.data() + std::size_t(c) * kLatent;
                call.scales[c] = gd.sin.data() + std::size_t(c) * (kLatent / 32);
                call.sums[c]   = gd.sumin.data() + std::size_t(c) * (kLatent / 32);
                call.out[c]    = gd.mid.data() + std::size_t(c) * kWidth;
            }
            q8_rows(call);
        } else {
            CpuRowsCall call{};
            call.weights  = ws.up(gd.expert);
            call.k        = kLatent;
            call.begin    = task.begin;
            call.end      = task.end;
            call.columns  = columns;
            call.activate = true;
            for (int c = 0; c < columns; ++c) {
                call.x[c]   = inputs.data() + std::size_t(c) * kLatent;
                call.out[c] = gd.mid.data() + std::size_t(c) * kWidth;
            }
            if (kernel == "baseline") { baseline(call); } else { cpu_rows_avx2(call); }
        }
        if (meter) {
            meter->add(t0, double(task.end - task.begin) * (kLatent / 32) * kMxfp4Block);
        }
    });
    // Down phase: kWidth -> kLatent, BF16.
    if (lossy) {
        for (int g = 0; g < groups_count; ++g) {
            auto& gd = groups[std::size_t(g)];
            gd.qmid.resize(std::size_t(columns) * kWidth);
            gd.smid.resize(std::size_t(columns) * (kWidth / 32));
            gd.summid.resize(std::size_t(columns) * (kWidth / 32));
            for (int c = 0; c < columns; ++c) {
                quantize_q8(gd.mid.data() + std::size_t(c) * kWidth, kWidth,
                            gd.qmid.data() + std::size_t(c) * kWidth,
                            gd.smid.data() + std::size_t(c) * (kWidth / 32),
                            gd.summid.data() + std::size_t(c) * (kWidth / 32));
            }
        }
    }
    for (int g = 0; g < groups_count; ++g) {
        parts[std::size_t(g)] = {kLatent, 1.0 + 0.25 * double(std::max(columns, 1) - 1)};
    }
    const auto downtasks = row_tasks(parts, std::uint32_t(threads), 16, tasks_per_thread());
    pool.run(downtasks.size(), [&](std::size_t ti) {
        const RowTask& task = downtasks[ti];
        const auto t0 = meter ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto& gd = groups[task.part];
        if (lossy) {
            Q8RowsCall call{};
            call.weights = ws.down(gd.expert);
            call.k       = kWidth;
            call.begin   = task.begin;
            call.end     = task.end;
            call.columns = columns;
            call.activate = false;
            for (int c = 0; c < columns; ++c) {
                call.codes[c]  = gd.qmid.data() + std::size_t(c) * kWidth;
                call.scales[c] = gd.smid.data() + std::size_t(c) * (kWidth / 32);
                call.sums[c]   = gd.summid.data() + std::size_t(c) * (kWidth / 32);
                call.out[c]    = gd.out.data() + std::size_t(c) * kLatent;
            }
            q8_rows(call);
        } else {
            CpuRowsCall call{};
            call.weights  = ws.down(gd.expert);
            call.k        = kWidth;
            call.begin    = task.begin;
            call.end      = task.end;
            call.columns  = columns;
            call.activate = false;
            for (int c = 0; c < columns; ++c) {
                call.x[c]   = gd.mid.data() + std::size_t(c) * kWidth;
                call.out[c] = gd.out.data() + std::size_t(c) * kLatent;
            }
            if (kernel == "baseline") { baseline(call); } else { cpu_rows_avx2(call); }
        }
        if (meter) {
            meter->add(t0, double(task.end - task.begin) * (kWidth / 32) * kMxfp4Block);
        }
    });
    long checksum = 0;
    for (const auto& gd : groups) {
        for (float v : gd.out) {
            std::uint32_t bits;
            std::memcpy(&bits, &v, 4);
            checksum += bits;
        }
    }
    return checksum;
}

std::vector<int> make_ids(int call, int experts_per_call, int working) {
    std::vector<int> ids;
    for (int i = 0; i < experts_per_call; ++i) {
        ids.push_back((call * experts_per_call + i) % working);
    }
    return ids;
}

struct WorkerSummary {
    int workers = 0;
    double gb_min = 0, gb_avg = 0, gb_max = 0;
    double share_min = 0, share_max = 0;
};

struct RowResult {
    std::string kernel;
    int requested_threads = 0, actual_threads = 0;
    double gb_s = 0, gb_s_worker = 0, us_per_expert = 0, us_per_call = 0;
    WorkerSummary workers;
};

RowResult measure(const Workspace& ws, const Options& opt, int requested, const std::string& kernel,
                  const std::vector<float>& inputs) {
    const AffinityGuard restore_affinity;
    const auto selected =
        opt.pin ? (opt.cores.empty() ? configured_worker_cpus() : core_cpus_for(opt.cores))
                : std::vector<int>{};
    // Pinned pools take the CPU list as given (one worker per listed logical CPU, the calling
    // thread on the first) so NINFER_EXPERT_CPU_SMT=1 can fill both siblings of each core.
    std::unique_ptr<CpuSpinPool> pool_holder;
    int requested_threads = requested;
    if (opt.pin && selected.size() > 1) {
        requested_threads = std::min<int>(requested, int(selected.size()));
    }
    if (!opt.pin || requested_threads <= 1) {
        pool_holder = std::make_unique<CpuSpinPool>(std::uint32_t(requested_threads), opt.pin,
                                                    selected);
    } else {
        pool_holder = std::make_unique<CpuSpinPool>(
            std::uint32_t(requested_threads - 1), true,
            std::span<const int>(selected.data() + 1, std::size_t(requested_threads - 1)),
            selected.front());
    }
    CpuSpinPool& pool = *pool_holder;
    const int actual = int(pool.threads());
    std::vector<GroupData> groups;
    // Warm-up one call.
    (void)run_call(pool, ws, make_ids(0, opt.experts_per_call, opt.working_experts), inputs,
                   opt.columns, kernel, groups);
    WorkerMeter meter;
    if (opt.per_worker) {
        meter.reset();
        active_meter.store(&meter, std::memory_order_relaxed);
    }
    pool.spin(true);
    const auto started = std::chrono::steady_clock::now();
    volatile long checksum = 0;
    for (int call = 0; call < opt.reps; ++call) {
        checksum = checksum + run_call(pool, ws,
                                       make_ids(call + 1, opt.experts_per_call, opt.working_experts),
                                       inputs, opt.columns, kernel, groups);
    }
    const auto ended = std::chrono::steady_clock::now();
    pool.spin(false);
    active_meter.store(nullptr, std::memory_order_relaxed);
    (void)checksum;
    const double seconds = std::chrono::duration<double>(ended - started).count();
    const double total_bytes =
        double(opt.reps) * double(opt.experts_per_call) * double(kExpertBytes);
    RowResult r;
    r.kernel            = kernel;
    r.requested_threads = requested;
    r.actual_threads    = actual;
    r.gb_s              = total_bytes / seconds / 1e9;
    r.gb_s_worker       = actual > 0 ? r.gb_s / double(actual) : 0.0;
    r.us_per_expert     = seconds / (double(opt.reps) * double(opt.experts_per_call)) * 1e6;
    r.us_per_call       = seconds / double(opt.reps) * 1e6;
    if (opt.per_worker) {
        const int slots = std::min(meter.slots.load(), WorkerMeter::kMaxWorkers);
        long long total_bytes = 0;
        for (int i = 0; i < slots; ++i) {
            total_bytes += meter.stats[i].bytes.load(std::memory_order_relaxed);
        }
        double gb_min = 0, gb_max = 0, gb_sum = 0, share_min = 1, share_max = 0;
        int counted = 0;
        for (int i = 0; i < slots; ++i) {
            const long long bytes = meter.stats[i].bytes.load(std::memory_order_relaxed);
            const long long ns    = meter.stats[i].ns.load(std::memory_order_relaxed);
            if (bytes <= 0 || ns <= 0) { continue; }
            const double gb = double(bytes) / double(ns); // bytes per ns = GB/s
            const double share = total_bytes > 0 ? double(bytes) / double(total_bytes) : 0.0;
            if (counted == 0 || gb < gb_min) { gb_min = gb; }
            if (counted == 0 || gb > gb_max) { gb_max = gb; }
            if (counted == 0 || share < share_min) { share_min = share; }
            if (counted == 0 || share > share_max) { share_max = share; }
            gb_sum += gb;
            ++counted;
        }
        r.workers.workers   = counted;
        r.workers.gb_min    = gb_min;
        r.workers.gb_avg    = counted ? gb_sum / counted : 0.0;
        r.workers.gb_max    = gb_max;
        r.workers.share_min = share_min;
        r.workers.share_max = share_max;
    }
    return r;
}

void print_error(const Workspace& ws, const Options& opt, const std::vector<float>& inputs) {
    const auto ids = make_ids(0, std::min(opt.experts_per_call, opt.working_experts),
                              opt.working_experts);
    // Single-threaded for deterministic comparison.
    CpuSpinPool pool(1, false);
    std::vector<GroupData> exact, lossy;
    const auto e1 = run_call(pool, ws, ids, inputs, opt.columns, "avx2", exact);
    const auto e2 = run_call(pool, ws, ids, inputs, opt.columns, "q8", lossy);
    (void)e1;
    (void)e2;
    double num = 0, den = 0, max_abs = 0;
    std::size_t count = 0;
    for (std::size_t g = 0; g < exact.size(); ++g) {
        for (std::size_t i = 0; i < exact[g].out.size(); ++i) {
            const double a = exact[g].out[i];
            const double b = lossy[g].out[i];
            num += (a - b) * (a - b);
            den += a * a;
            max_abs = std::max(max_abs, std::abs(a - b));
            ++count;
        }
    }
    const double rel_rms = den > 0 ? std::sqrt(num / den) : std::sqrt(num / double(count));
    std::printf("lossy q8 vs exact avx2 (same %zu experts, columns %d, %zu products): "
                "relative RMS %.3e, max abs %.3e\n",
                ids.size(), opt.columns, count, rel_rms, max_abs);
}



// Raw DRAM read ceiling with the same thread count, pinning and SMT/logical CPU selection as the
// kernel benchmark: 16 AVX2 loads (512 B) per iteration over disjoint contiguous slices of a
// buffer larger than L3, repeated mem_reps times. This is the bandwidth limit the expert kernel's
// stored-weight GB/s is measured against on this machine (the expert kernel also computes).
void memory_probe(const Options& opt, const std::vector<std::uint8_t>& buffer) {
    const auto selected =
        opt.pin ? (opt.cores.empty() ? configured_worker_cpus() : core_cpus_for(opt.cores))
                : std::vector<int>{};
    std::printf("\nmemory read ceiling (%zu MiB buffer, %d passes;\n"
                "the expert kernel reads stored weights plus x and computes)\n",
                buffer.size() >> 20, opt.mem_reps);
    std::printf("%-8s %-8s %10s %12s %7s\n", "threads", "actual", "GB/s", "GB/s/worker", "%RAM");
    for (const int requested : opt.threads) {
        const int actual = opt.pin ? std::min<int>(requested, int(selected.size())) : requested;
        if (actual < 1) { continue; }
        const std::size_t chunk = (buffer.size() / std::size_t(actual)) & ~std::size_t(511);
        std::vector<long long> thread_ns(std::size_t(actual), 0);
        std::vector<std::uint8_t> sink(std::size_t(actual) * 64, 0);
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> threads;
        threads.reserve(std::size_t(actual));
        for (int t = 0; t < actual; ++t) {
            threads.emplace_back([&, t] {
                if (opt.pin && t < int(selected.size())) {
                    (void)pin_thread_to_cpu(selected[std::size_t(t)]);
                }
                const std::size_t begin = std::size_t(t) * chunk;
                const std::uint8_t* const base = buffer.data() + begin;
                const std::size_t end = t + 1 == actual ? buffer.size() : begin + chunk;
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) { spin_hint(); }
                __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
                __m256i a4 = a0, a5 = a0, a6 = a0, a7 = a0;
                const auto t0 = std::chrono::steady_clock::now();
                for (int rep = 0; rep < opt.mem_reps; ++rep) {
                    for (std::size_t at = begin; at + 512 <= end; at += 512) {
                        const std::uint8_t* p = buffer.data() + at;
                        a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
                        a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32)));
                        a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 64)));
                        a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 96)));
                        a4 = _mm256_xor_si256(a4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128)));
                        a5 = _mm256_xor_si256(a5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 160)));
                        a6 = _mm256_xor_si256(a6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 192)));
                        a7 = _mm256_xor_si256(a7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 224)));
                        a0 = _mm256_xor_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 256)));
                        a1 = _mm256_xor_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 288)));
                        a2 = _mm256_xor_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 320)));
                        a3 = _mm256_xor_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 352)));
                        a4 = _mm256_xor_si256(a4, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 384)));
                        a5 = _mm256_xor_si256(a5, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 416)));
                        a6 = _mm256_xor_si256(a6, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 448)));
                        a7 = _mm256_xor_si256(a7, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 480)));
                    }
                }
                const auto t1 = std::chrono::steady_clock::now();
                thread_ns[std::size_t(t)] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                t1 - t0).count();
                const __m256i sum = _mm256_xor_si256(
                    _mm256_xor_si256(_mm256_xor_si256(a0, a1), _mm256_xor_si256(a2, a3)),
                    _mm256_xor_si256(_mm256_xor_si256(a4, a5), _mm256_xor_si256(a6, a7)));
                std::uint32_t word[8];
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(word), sum);
                sink[std::size_t(t) * 64] = static_cast<std::uint8_t>(word[0] ^ word[7] ^ base[0]);
            });
        }
        while (ready.load(std::memory_order_acquire) != actual) { spin_hint(); }
        go.store(true, std::memory_order_release);
        for (auto& th : threads) { th.join(); }
        long long max_ns = 0;
        for (const long long ns : thread_ns) { max_ns = std::max(max_ns, ns); }
        const double seconds = double(max_ns) * 1e-9;
        const double bytes_per_pass =
            double(std::min<std::size_t>(buffer.size(), std::size_t(actual) * chunk)) *
            double(opt.mem_reps);
        const double gb_s = bytes_per_pass / seconds / 1e9;
        std::printf("%-8d %-8d %10.2f %12.2f", requested, actual, gb_s, gb_s / actual);
        if (opt.ram_gbs > 0.0) { std::printf(" %6.1f%%", 100.0 * gb_s / opt.ram_gbs); }
        else { std::printf(" %7s", "-"); }
        std::printf("\n");
        if (opt.per_worker) {
            double min_gb = 0, max_gb = 0, sum_gb = 0;
            for (int t = 0; t < actual; ++t) {
                const double gb = double(chunk) * double(opt.mem_reps) /
                                  double(std::max(1LL, thread_ns[std::size_t(t)]));
                if (t == 0 || gb < min_gb) { min_gb = gb; }
                if (t == 0 || gb > max_gb) { max_gb = gb; }
                sum_gb += gb;
            }
            std::printf("         per-worker (%d): GB/s min %.2f avg %.2f max %.2f\n", actual,
                        min_gb, sum_gb / actual, max_gb);
        }
        std::fflush(stdout);
        (void)sink;
    }
}

void check_exact(const Workspace& ws, const Options& opt, const std::vector<float>& inputs) {
    const auto ids = make_ids(0, std::min(opt.experts_per_call, opt.working_experts),
                              opt.working_experts);
    CpuSpinPool pool(1, false);
    std::vector<GroupData> exact, baseline_out;
    (void)run_call(pool, ws, ids, inputs, opt.columns, "avx2", exact);
    (void)run_call(pool, ws, ids, inputs, opt.columns, "baseline", baseline_out);
    std::size_t values = 0, differing = 0;
    for (std::size_t g = 0; g < exact.size() && g < baseline_out.size(); ++g) {
        for (std::size_t i = 0; i < exact[g].out.size(); ++i) {
            std::uint32_t a, b;
            std::memcpy(&a, &exact[g].out[i], 4);
            std::memcpy(&b, &baseline_out[g].out[i], 4);
            ++values;
            if (a != b) { ++differing; }
        }
    }
    std::printf("\navx2 vs baseline (one thread, %zu experts, columns %d): %s (%zu values, %zu differ)\n",
                ids.size(), opt.columns, differing == 0 ? "bit-exact" : "MISMATCH", values,
                differing);
    if (differing != 0) { throw std::runtime_error("avx2 rows differ from baseline rows"); }
}
} // namespace

void usage(const char* argv0) {
    std::printf(
        "usage: %s [--threads 1-24|1,4,8] [--cores LIST] [--no-pin]\n"
        "          [--experts 10] [--working-experts 64] [--columns 1] [--reps 5]\n"
        "          [--kernel avx2|baseline|q8|all] [--error] [--per-worker] [--check]\n"
        "          [--ram-gbs 204] [--mem-probe] [--mem-mib 256] [--mem-reps 3]\n"
        "  shapes: 768 -> 4096 squared-ReLU -> 768, MXFP4 17-byte blocks (3.1875 MiB expert)\n"
        "  prints effective weight GB/s (pool and per worker), us/expert and us/call per\n"
        "  thread count, plus the pool's percent of --ram-gbs; --per-worker adds per-thread\n"
        "  min/avg/max; --check compares avx2 against baseline bit for bit on one thread\n",
        argv0);
}

int main(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") { usage(argv[0]); return 0; }
        if (arg == "--threads") { opt.threads = split_ints(value()); }
        else if (arg == "--cores") { opt.cores = parse_cpu_list(value()); }
        else if (arg == "--no-pin") { opt.pin = false; }
        else if (arg == "--experts") { opt.experts_per_call = std::stoi(value()); }
        else if (arg == "--working-experts") { opt.working_experts = std::stoi(value()); }
        else if (arg == "--columns") { opt.columns = std::stoi(value()); }
        else if (arg == "--reps") { opt.reps = std::stoi(value()); }
        else if (arg == "--kernel") { opt.kernels = value(); }
        else if (arg == "--error") { opt.error = true; }
        else if (arg == "--per-worker") { opt.per_worker = true; }
        else if (arg == "--check") { opt.check = true; }
        else if (arg == "--mem-probe") { opt.mem_probe = true; }
        else if (arg == "--mem-mib") { opt.mem_mib = std::stoi(value()); }
        else if (arg == "--mem-reps") { opt.mem_reps = std::stoi(value()); }
        else if (arg == "--ram-gbs") { opt.ram_gbs = std::stod(value()); }
        else { usage(argv[0]); throw std::invalid_argument("unknown argument " + arg); }
    }
    if (opt.experts_per_call < 1 || opt.working_experts < 1 ||
        opt.experts_per_call > opt.working_experts || opt.columns < 1 ||
        opt.columns > kCpuColumns || opt.reps < 1) {
        throw std::invalid_argument("experts in 1..working-experts, columns 1..4, reps >= 1");
    }
    std::vector<std::string> kernels;
    if (opt.kernels == "all") { kernels = {"baseline", "avx2", "q8"}; }
    else { kernels = split_text(opt.kernels); }
    for (const auto& k : kernels) {
        if (k != "avx2" && k != "baseline" && k != "q8") {
            throw std::invalid_argument("unknown kernel " + k);
        }
    }
    const auto allowed = usable_cpus();
    const auto cores   = configured_core_cpus();
    std::printf("allowed logical CPUs %u, physical cores %zu; pin %s\n", allowed,
                cores.size(), opt.pin ? "on" : "off");
    if (!opt.cores.empty()) {
        const auto picked = core_cpus_for(opt.cores);
        std::printf("--cores requested %zu CPUs -> %zu pinned cores:", opt.cores.size(),
                    picked.size());
        for (int c : picked) { std::printf(" %d", c); }
        std::printf("\n");
    } else {
        std::printf("selected cores:");
        for (int c : cores) { std::printf(" %d", c); }
        std::printf("\n");
    }
    const Workspace ws = make_workspace(opt.working_experts, 20261218U);
    std::mt19937 rng(7);
    std::vector<float> inputs(std::size_t(opt.columns) * kLatent);
    for (auto& v : inputs) { v = float(int(rng() % 2001) - 1000) / 1000.F; }
    std::printf("experts/call %d, columns %d, working set %d experts (%.1f MiB), reps %d\n",
                opt.experts_per_call, opt.columns, opt.working_experts,
                double(opt.working_experts) * double(kExpertBytes) / (1024.0 * 1024.0), opt.reps);
    if (opt.check) { check_exact(ws, opt, inputs); }
    if (opt.mem_probe) {
        if (opt.mem_mib < 1 || opt.mem_reps < 1) {
            throw std::invalid_argument("mem-probe needs mem-mib >= 1 and mem-reps >= 1");
        }
        std::vector<std::uint8_t> buffer(std::size_t(opt.mem_mib) << 20);
        for (std::size_t i = 0; i < buffer.size(); i += 64) { buffer[i] = std::uint8_t(i); }
        memory_probe(opt, buffer);
    }
    for (const auto& kernel : kernels) {
        std::printf("\nkernel %s%s\n", kernel.c_str(),
                    kernel == "q8" ? " (LOSSY: int8 activations)" : "");
        std::printf("%-8s %-8s %10s %12s %12s %10s %7s\n", "threads", "actual", "GB/s",
                    "GB/s/worker", "us/expert", "us/call", "%RAM");
        for (const int t : opt.threads) {
            const RowResult r = measure(ws, opt, t, kernel, inputs);
            std::printf("%-8d %-8d %10.2f %12.2f %12.1f %10.1f", r.requested_threads,
                        r.actual_threads, r.gb_s, r.gb_s_worker, r.us_per_expert, r.us_per_call);
            if (opt.ram_gbs > 0.0) {
                std::printf(" %6.1f%%", 100.0 * r.gb_s / opt.ram_gbs);
            } else {
                std::printf(" %7s", "-");
            }
            std::printf("\n");
            if (opt.per_worker && r.workers.workers > 0) {
                std::printf("         per-worker (%d): GB/s min %.2f avg %.2f max %.2f, "
                            "byte share %.1f%%..%.1f%%\n",
                            r.workers.workers, r.workers.gb_min, r.workers.gb_avg,
                            r.workers.gb_max, 100.0 * r.workers.share_min,
                            100.0 * r.workers.share_max);
            }
            std::fflush(stdout);
        }
        if (kernel == "q8" && opt.error) {
            print_error(ws, opt, inputs);
        }
    }
    return 0;
}
