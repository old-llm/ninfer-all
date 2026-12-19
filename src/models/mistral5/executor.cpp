#include "models/mistral5/executor.h"

#include "core/decode_graph.h"
#include "models/weight_read_ahead.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/growable_region.h"
#include "core/vmm.h"
#include "core/pinned_memory.h"
#include "models/mistral5/cpu_experts.h"
#include "models/mistral5/kernels.h"
#include "models/mistral5/kv_backing.h"
#include "models/mistral5/phase_timing.h"
#include "models/mistral5/prompt_span.h"
#include "models/inkling2/vision_kernels.h"

#include "ninfer/ops/argmax.h"
#include "ninfer/ops/linear.h"
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ninfer::models::mistral5 {
namespace {

using kernels::B;
using Tokens  = std::span<const std::int32_t>;
using Indices = std::span<const std::uint32_t>;

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Mistral 5 projection failed, ") +
                                 cublasGetStatusString(status));
    }
}

struct Blas {
    cublasHandle_t handle{};

    Blas() { check_blas(cublasCreate(&handle)); }

    ~Blas() { cublasDestroy(handle); }

    Blas(const Blas&)            = delete;
    Blas& operator=(const Blas&) = delete;
};

// A streamed buffer whose device backing follows the positions the context has reached: a
// virtual reservation at one address (captured graphs keep their pointers) mapped in granules as
// the expert cache gives the memory back, or a whole DeviceBuffer otherwise.
class GrowBuffer {
public:
    GrowBuffer() = default;
    GrowBuffer(const GrowBuffer&)            = delete;
    GrowBuffer& operator=(const GrowBuffer&) = delete;
    GrowBuffer(GrowBuffer&& other) noexcept { *this = std::move(other); }
    GrowBuffer& operator=(GrowBuffer&& other) noexcept {
        whole_   = std::move(other.whole_);
        region_  = std::move(other.region_);
        p        = std::exchange(other.p, nullptr);
        bytes    = std::exchange(other.bytes, 0);
        elastic_ = std::exchange(other.elastic_, false);
        return *this;
    }

    void allocate(std::size_t size, bool elastic, int device) {
        bytes = size;
        if (size == 0) { return; }
        elastic_ = elastic;
        if (elastic_) {
            region_ = GrowableRegion(size, {.device = device});
            p       = region_.data();
        } else {
            whole_ = DeviceBuffer(size);
            p      = whole_.p;
        }
    }

    [[nodiscard]] std::size_t unmapped(std::size_t offset, std::size_t length) const {
        return elastic_ ? region_.unmapped_bytes(offset, length) : 0;
    }
    [[nodiscard]] bool map(std::size_t offset, std::size_t length) {
        return length == 0 ? true : (!elastic_ || region_.map(offset, length));
    }
    [[nodiscard]] std::size_t mapped_bytes() const {
        return elastic_ ? region_.mapped_bytes() : bytes;
    }
    // Returns whole granules wholly inside [offset, offset + length) to the device (the first
    // and last partially covered granules stay mapped). The owner drains its stream first.
    void unmap(std::size_t offset, std::size_t length) {
        if (elastic_ && length != 0) { region_.unmap(offset, length); }
    }
    void unmap_all() {
        if (elastic_) { region_.unmap(0, region_.bytes()); }
    }

    void* p          = nullptr;
    std::size_t bytes = 0;

private:
    DeviceBuffer whole_;
    GrowableRegion region_;
    bool elastic_ = false;
};

struct Sequence {
    std::uint32_t position{};
    std::vector<std::int32_t> proposed;
    DeviceBuffer recurrence, kv, checkpoint, image;
    // Streamed KV (Options::kv_resident): the whole rows in pinned host memory, the latest
    // positions' rows in the device ring (with the position each slot holds), and the compact
    // index keys of every position on the device.
    std::unique_ptr<PinnedHostBuffer> host_kv;
    DeviceBuffer stream_ring, stream_ring_tag;
    GrowBuffer stream_index, stream_index_scales;
    std::uint32_t stream_backed_target = 0; // positions mapped for this sequence's index arrays
    // The recurrent state after each token of the last verification but its final one, or before
    // it.
    DeviceBuffer trail;
    std::vector<qwen3_5::VisionItem> items;
    std::vector<std::shared_ptr<const qwen3_5::PreparedMediaPayload>> payloads;
    std::size_t next_image = 0;
    bool encoded           = false;
    std::optional<CudaEventTimer> vision_timer;
    double prior_vision_ms = 0;
    bool timed             = false;
};

constexpr std::size_t state_stride =
    kernels::state_values * sizeof(float) + kernels::history * sizeof(B);

constexpr int kPhaseKinds = PhaseTimingStats::kKinds;
enum PhaseKind : int { kPhasePrompt = 0, kPhaseDecode = 1, kPhaseVerify = 2, kPhaseDraft = 3 };
enum PhaseMark : int {
    kExpertBegin = 0,
    kWaitBegin = 1,
    kWaitEnd = 2,
    kExpertEnd = 3,
    kDenseBegin = 4,
    kDenseEnd = 5,
    kPhaseMarks = 6,
};
constexpr std::uint64_t kPhaseSampleEvery = 8;

bool phase_timing_enabled() {
    const char* value = std::getenv("NINFER_PHASE_TIMING");
    return value != nullptr && phase_timing_requested(value);
}

bool env_flag_off(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return false; }
    const std::string_view text(value);
    return text == "0" || text == "off" || text == "false" || text == "legacy";
}

bool env_flag_on(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return false; }
    const std::string_view text(value);
    return text == "1" || text == "on" || text == "true" || text == "yes" ||
           text == "dynamic";
}

float env_float(const char* name, float fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return fallback; }
    char* end = nullptr;
    const float parsed = std::strtof(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(parsed)) {
        throw std::invalid_argument(std::string(name) + " must be a finite number");
    }
    return parsed;
}

std::uint32_t env_uint(const char* name, std::uint32_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') { return fallback; }
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed < 0 || parsed > 0x7fffffffL) {
        throw std::invalid_argument(std::string(name) + " must be a nonnegative integer");
    }
    return std::uint32_t(parsed);
}

// The expert tier for Mistral 5. Default: the upstream tier (legacy), because g2d's leave-one-out
// showed the dynamic tier's prompt settle/rounds cost ~25% decode on top of the kvres cache win
// (TIER=legacy + LEND=0: 64K decode 130, 785K decode 79.8, hits 52.9/59.6%, outputs identical).
// NINFER_MISTRAL5_TIER=dynamic selects the prompt-accumulate variant kept for a prefill-only A/B:
// prompt routes accumulate over the whole prompt (for kvres shrink's keep ranking and a settle
// that refreshes counts without swaps), strict upstream admissions, no round swaps, no free-slot
// copies. Per-field NINFER_MISTRAL5_TIER_* overrides still apply to either base.
ExpertTierOptions mistral5_tier_options() {
    ExpertTierOptions tier; // upstream legacy defaults
    if (const char* mode = std::getenv("NINFER_MISTRAL5_TIER");
        mode != nullptr && std::string_view(mode) == "dynamic") {
        tier.swaps              = 0;
        tier.prompt_accumulate  = true;
        tier.prompt_weight      = 1.0F;
        tier.prompt_settle      = false; // refresh counts at the first narrow call, no swaps
        tier.swap_free_slots    = false;
        tier.settle_gain_ratio  = 1.05F;
        tier.settle_min_gain    = 0.1F;
        tier.settle_min_count   = 0.1F;
        tier.settle_swaps       = 0;
    }
    tier.every               = env_uint("NINFER_MISTRAL5_TIER_EVERY", tier.every);
    tier.swaps               = env_uint("NINFER_MISTRAL5_TIER_SWAPS", tier.swaps);
    tier.decay               = env_float("NINFER_MISTRAL5_TIER_DECAY", tier.decay);
    tier.min_gain            = env_float("NINFER_MISTRAL5_TIER_MIN_GAIN", tier.min_gain);
    tier.min_count           = env_float("NINFER_MISTRAL5_TIER_MIN_COUNT", tier.min_count);
    tier.gain_ratio          = env_float("NINFER_MISTRAL5_TIER_GAIN_RATIO", tier.gain_ratio);
    if (const char* value = std::getenv("NINFER_MISTRAL5_TIER_PROMPT")) {
        const std::string_view mode(value);
        tier.prompt_accumulate =
            !(mode.empty() || mode == "0" || mode == "off" || mode == "false" || mode == "legacy");
    }
    tier.prompt_weight       = env_float("NINFER_MISTRAL5_TIER_PROMPT_WEIGHT", tier.prompt_weight);
    if (!(tier.prompt_weight >= 0 && tier.prompt_weight <= 1)) {
        throw std::invalid_argument("NINFER_MISTRAL5_TIER_PROMPT_WEIGHT must be 0..1");
    }
    if (const char* value = std::getenv("NINFER_MISTRAL5_TIER_SETTLE")) {
        const std::string_view mode(value);
        tier.prompt_settle = mode == "1" || mode == "on" || mode == "true" || mode == "yes";
    }
    if (const char* value = std::getenv("NINFER_MISTRAL5_TIER_SWAP_FREE")) {
        const std::string_view mode(value);
        tier.swap_free_slots = mode == "1" || mode == "on" || mode == "true" || mode == "yes";
    }
    tier.settle_gain_ratio   = env_float("NINFER_MISTRAL5_TIER_SETTLE_GAIN_RATIO", tier.settle_gain_ratio);
    tier.settle_min_gain     = env_float("NINFER_MISTRAL5_TIER_SETTLE_MIN_GAIN", tier.settle_min_gain);
    tier.settle_min_count    = env_float("NINFER_MISTRAL5_TIER_SETTLE_MIN_COUNT", tier.settle_min_count);
    tier.settle_swaps        = env_uint("NINFER_MISTRAL5_TIER_SETTLE_SWAPS", tier.settle_swaps);
    return tier;
}

struct PhaseTrace {
    int layers = 0, chunks = 1;
    std::vector<cudaEvent_t> marks;
    cudaEvent_t total_begin = nullptr, total_end = nullptr;

    PhaseTrace() = default;
    PhaseTrace(const PhaseTrace&)            = delete;
    PhaseTrace& operator=(const PhaseTrace&) = delete;
    ~PhaseTrace() {
        for (auto event : marks) { if (event) { cudaEventDestroy(event); } }
        if (total_begin) { cudaEventDestroy(total_begin); }
        if (total_end) { cudaEventDestroy(total_end); }
    }
};

std::unique_ptr<PhaseTrace> make_phase_trace(int layers, int chunks) {
    auto trace = std::make_unique<PhaseTrace>();
    trace->layers = layers;
    trace->chunks = chunks;
    trace->marks.resize(std::size_t(layers) * std::size_t(chunks) * kPhaseMarks);
    for (auto& event : trace->marks) { CUDA_CHECK(cudaEventCreate(&event)); }
    CUDA_CHECK(cudaEventCreate(&trace->total_begin));
    CUDA_CHECK(cudaEventCreate(&trace->total_end));
    return trace;
}

float event_ms(cudaEvent_t begin, cudaEvent_t end) {
    float ms = 0.0F;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    return ms;
}

} // namespace

struct Executor::Impl {
    const Model& model;
    Options options;
    cudaStream_t stream;
    bool tensor_cores;
    bool fp16; // wide calls on FP16 tensor cores (Volta, Turing)
    Memory memory;
    // --kv-resident: positions kept on the device per sparse-attention layer (0: all of them),
    // the narrow call's gather buffer, and the wide call's staging copy.
    std::uint32_t stream_positions = 0;
    GrowBuffer stream_gather;
    GrowBuffer stream_stage;
    std::size_t stage_row_bytes = 0;
    std::uint32_t stage_backed_target = 0; // positions mapped for the shared staging copy
    const Sequence* stage_seq = nullptr;
    int stage_state           = -1;
    std::uint32_t stage_end   = 0;
    static constexpr std::uint32_t kStreamNarrowTokens = 16;
    // Streamed index/staging buffers whose backing follows the context reached, with an elastic
    // expert cache that gives the memory back (NINFER_MISTRAL5_KV_GROW=0 allocates them whole).
    bool stream_grow = false;
    bool lend_grow_backings = false; // default off; NINFER_MISTRAL5_LEND=1 enables (shared with C1)
    // Quiesce compute + delivery + device before any growable backing map/unmap/shrink during a
    // request (long decode may cross an 8192-position backing boundary while graphs replay).
    // NINFER_MISTRAL5_KV_MAP_SYNC=0 restores the un-fenced path for a one-build A/B.
    bool kv_map_sync = true;
   bool suppress_stream_grow = false; // during CUDA graph capture
    bool vram_report = false;          // NINFER_MISTRAL5_VRAM_REPORT=1
    bool vram_report_after_run = false;
    std::uint32_t reported_index = 0, reported_stage = 0, reported_streams = 0;
    std::uint64_t reported_extra = 0;
    std::uint64_t graph_bytes_measured = 0;
    // A wide streamed call stores its new rows directly into the staging copy and copies them to
    // the host copy in one bulk D2H transfer afterwards (NINFER_MISTRAL5_KV_STAGE=0 restores the
    // earlier host-store path for A/B).
    bool wide_stage_direct = true;
    // A wide prompt fills the next layer's bank in the order its cumulative prompt routes rank the
    // experts (independent of the expert tier; NINFER_MISTRAL5_PREFILL_ORDER=0 restores tier order).
    bool prefill_order_enabled() const {
        const char* value = std::getenv("NINFER_MISTRAL5_PREFILL_ORDER");
        if (value == nullptr || *value == '\0') { return true; }
        const std::string_view mode(value);
        return mode != "0" && mode != "off" && mode != "false" && mode != "no" &&
               mode != "legacy";
    }
    // Streamed ring and narrow gather rows store only the key/value prefix, leaving the index
    // keys in the per-position device arrays (NINFER_MISTRAL5_KV_COMPACT=0 restores whole rows).
    bool compact_stream_rows = true;
    // The narrow gather buffer is mapped only on the first call whose context exceeds the ring
    // window (a call at or below the ring gathers nothing); its virtual reservation keeps the
    // address stable for captured graphs. NINFER_MISTRAL5_GATHER_LAZY=0 maps it at startup.
    bool lazy_stream_gather = true;
    bool gather_mapped       = false;
    // Snapshot checkpoint and branched-forward scratch are allocated on first use: normal
    // generation never touches the branch buffer and only touches the checkpoint when a
    // snapshot/restore/image needs it, so the expert cache can use their 27 MiB each.
    // NINFER_MISTRAL5_LAZY_STATE=0 restores startup allocation for a one-build A/B.
    bool lazy_state_buffers = true;
    Blas blas;
    std::vector<Sequence> sequences;
    DeviceBuffer products32; // linear_fp32()'s, on a card without tensor cores for BF16
    // The BF16 words of a coded matrix for a wide call's products: the whole matrix, or a band of
    // the head's rows. In a span of several chunks the coded matrices of the layer that runs stay
    // there after its first chunk (`decoded`, their offsets), so each is decoded once a span.
    DeviceBuffer words;
    std::vector<std::pair<Weight, std::int64_t>> decoded;
    std::int64_t decoded_end = 0;
    bool keeps_decoded       = false;
    // A wide call multiplies the head a band of rows at a time, either form, so that a 12-bit head
    // gives the products of the BF16 one.
    static constexpr int kHeadRows = 8192;
    DeviceBuffer handle_workspace, scratch, scratch_wide, tokens, position, indices,
        scores_wide, top, top_wide;
    GrowBuffer logits;
    GrowBuffer streams;
    GrowBuffer scores;
    bool lazy_narrow_scores = true; // NINFER_MISTRAL5_SCORES_LAZY=0 allocates it at startup
    std::size_t narrow_score_row_bytes = 0;
    std::uint32_t narrow_score_rows = 0;
    std::uint32_t scores_backed_rows = 0;
    std::uint32_t logits_backed_rows  = 0; // logits rows backed (growth monotonic)
    std::uint32_t streams_backed_rows = 0; // residual rows backed (growth monotonic)
    std::uint64_t keep_free_bytes = 512ULL << 20; // expert cache free reserve
    static constexpr std::size_t kMapHeadroom = 64ULL << 20; // free bytes kept when mapping
    DeviceBuffer router, weights, branch, routing;
    // Wide-call-only buffers (scores, top, scratch, coded words, prompt KV staging, vision
    // workspaces) lent to an elastic expert cache between phases: they are freed when only narrow
    // calls run (decode, verification, draft) and allocated again before a wide call (a prompt
    // chunk or a call with an image), the cache growing into the freed memory and giving it back.
    static constexpr int kLendNarrowTokens = kernels::projection_tokens;
    bool lend_buffers   = false; // default off; NINFER_MISTRAL5_LEND=1 enables
    bool elastic_cache  = false; // the delivery's cache is elastic and can grow and shrink
    bool wide_lent      = false; // the buffers below are freed into the cache
    bool lend_logged    = false;
    struct WideBuffer {
        DeviceBuffer* buffer;
        std::size_t bytes;
    };
    std::vector<WideBuffer> wide_buffers;
    std::byte* active_scratch = nullptr;
    std::size_t active_scratch_bytes = 0;
    bool legacy_index_rows = false; // NINFER_MISTRAL5_INDEX_ROWS=legacy: the pre-1M fixed passes
    int legacy_index_rows_count = 0;
    std::unique_ptr<CpuExperts> cpu_experts; // outlives `delivery`, whose service calls it
    std::unique_ptr<ExpertDelivery> delivery;
    // The first sequence's decode step (index 0) and verifications of two to kGraphTokens tokens,
    // and each of its draft steps.
    static constexpr std::uint32_t kGraphTokens = 4;
    std::vector<DecodeGraphExecutable> graphs, draft_graphs;
    // Reads a narrow call's weights into the L2 cache beside the kernels before those that take
    // them. Null where the device's cache is too small (ops::weight_read_ahead_budget).
    std::unique_ptr<models::WeightReadAhead> ahead;
    bool reads_ahead = false; // the call that runs

    // Per-call phase timing (NINFER_PHASE_TIMING): CUDA events around each host-expert call's
    // dense, host-service wait and expert segments, plus copy-engine event time from the delivery.
    bool phase_timing         = false;
    bool timing_calls_enabled = false;
    int current_kind          = kPhasePrompt;
    PhaseTrace* capture_trace = nullptr;
    PhaseTrace* trace         = nullptr;
    int trace_slot            = 0;
    bool trace_dense          = false;
    std::vector<std::uint8_t> layer_bank;
    bool draft_has_bank = false;
    std::vector<std::unique_ptr<PhaseTrace>> graph_traces, draft_traces, eager_traces;
    struct GraphSample {
        bool has_dense = false;
        std::uint64_t launches = 0;
        bool pending = false;
        int kind = kPhaseDecode;
    };
    std::vector<GraphSample> graph_samples, draft_samples;
    struct PendingEager {
        PhaseTrace* trace = nullptr;
        int kind = kPhasePrompt;
        std::uint64_t chunks = 1;
        bool has_dense = false;
    };
    std::vector<PendingEager> pending_eager;
    struct KindAccum {
        std::uint64_t launches = 0, samples = 0;
        double gpu_ms = 0, dense_ms = 0, wait_ms = 0, expert_ms = 0, sync_ms = 0;
    };
    KindAccum phase_acc[kPhaseKinds]{};

    void phase_mark(int mark) {
        if (!phase_timing || trace == nullptr) { return; }
        CUDA_CHECK(cudaEventRecord(trace->marks[std::size_t(trace_slot) + std::size_t(mark)],
                                   stream));
    }

    void accumulate_trace(const PhaseTrace& t, int kind, std::uint64_t chunks, bool has_dense,
                          bool draft) {
        const int layers = draft ? 1 : int(layer_bank.size());
        const float total = event_ms(t.total_begin, t.total_end);
        double wait = 0, expert = 0, dense = 0;
        const std::size_t stride = std::size_t(t.chunks);
        for (int li = 0; li < layers && li < t.layers; ++li) {
            const bool bank = draft ? draft_has_bank : layer_bank[std::size_t(li)] != 0;
            for (std::uint64_t c = 0; c < chunks && c < stride; ++c) {
                const std::size_t base =
                    (std::size_t(li) * stride + std::size_t(c)) * kPhaseMarks;
                if (bank) {
                    const auto begin = t.marks[base + kExpertBegin];
                    const auto wait_begin = t.marks[base + kWaitBegin];
                    const auto wait_end   = t.marks[base + kWaitEnd];
                    const auto end        = t.marks[base + kExpertEnd];
                    expert += event_ms(begin, wait_begin) + event_ms(wait_end, end);
                    wait += event_ms(wait_begin, wait_end);
                }
                if (has_dense) {
                    dense += event_ms(t.marks[base + kDenseBegin], t.marks[base + kDenseEnd]);
                }
            }
        }
        const double dense_ms = has_dense ? dense : std::max(0.0, double(total) - wait - expert);
        KindAccum& acc = phase_acc[kind % kPhaseKinds];
        acc.samples += 1;
        acc.gpu_ms += total;
        acc.dense_ms += dense_ms;
        acc.wait_ms += wait;
        acc.expert_ms += expert;
    }

    void drain_pending_eager(bool wait) {
        for (std::size_t i = 0; i < pending_eager.size();) {
            const auto p = pending_eager[i];
            if (wait) {
                CUDA_CHECK(ninfer::wait_for_event(p.trace->total_end));
            } else if (cudaEventQuery(p.trace->total_end) != cudaSuccess) {
                ++i;
                continue;
            }
            accumulate_trace(*p.trace, p.kind, p.chunks, p.has_dense, false);
            pending_eager.erase(pending_eager.begin() + std::ptrdiff_t(i));
        }
    }

    PhaseTrace* acquire_eager_trace() {
        drain_pending_eager(false);
        const auto busy = [&](const PhaseTrace* candidate) {
            for (const auto& p : pending_eager) {
                if (p.trace == candidate) { return true; }
            }
            return false;
        };
        for (std::size_t i = 0; i < eager_traces.size(); ++i) {
            if (!busy(eager_traces[i].get())) { return eager_traces[i].get(); }
        }
        if (!pending_eager.empty()) {
            CUDA_CHECK(ninfer::wait_for_event(pending_eager.front().trace->total_end));
            drain_pending_eager(true);
        }
        for (std::size_t i = 0; i < eager_traces.size(); ++i) {
            if (!busy(eager_traces[i].get())) { return eager_traces[i].get(); }
        }
        return nullptr;
    }

    void drain_graph_sample(PhaseTrace* t, GraphSample& s, bool draft, bool wait) {
        if (!phase_timing || !s.pending || t == nullptr) { return; }
        if (wait) {
            CUDA_CHECK(ninfer::wait_for_event(t->total_end));
        } else if (cudaEventQuery(t->total_end) != cudaSuccess) {
            return;
        }
        accumulate_trace(*t, s.kind, 1, s.has_dense, draft);
        s.pending = false;
    }

    // The side stream of fork_experts().
    struct Side {
        cudaStream_t stream = nullptr;

        ~Side() {
            if (stream) { (void)cudaStreamDestroy(stream); }
        }
    } side;

    struct Mark {
        cudaEvent_t event = nullptr;

        Mark() { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }

        ~Mark() { (void)cudaEventDestroy(event); }
    } forked, joined;

    ExpertDelivery::Call call; // of the MoE layer that runs
    DeviceBuffer draft_ids, draft_probs, draft_state, image_input;
    std::unique_ptr<PinnedHostBuffer> drafted; // the drafts and then their log-probabilities
    DeviceBuffer pixels, vision_scores, vision_prob;
    static constexpr int tile = 64;
    std::unique_ptr<WorkspaceArena> head_space;
    // A prompt step (prompt_step()): one chunk, or a span of up to kSpanChunks of them that run
    // layer by layer: with host or disk experts, so that a layer's missing experts cross the bus
    // once for the span, and with device experts beside 12-bit matrices, decoded once for it
    // (coded_span()). Every chunk computes the bits it would alone.
    // Array capacity for a span extended with the lazy prompt residual buffer (see
    // prepare_prompt_span); kBaseSpanChunks is the largest span plan_span() picks for the startup
    // stream buffers, unchanged from production so the expert cache is sized exactly as before.
    static constexpr std::uint32_t kSpanChunks     = 16;
    static constexpr std::uint32_t kBaseSpanChunks = 8;
    std::uint32_t span_tokens                      = 0;
    std::uint32_t prompt_span_tokens               = 0; // advertised prompt_step() span
    bool prompt_span_chosen                        = false;
    DeviceBuffer extra_streams; // lazy residual rows beyond span_tokens (non-growable path)
    std::uint32_t extra_capacity_tokens            = 0;
    bool prompt_span_extra_enabled                 = true;
    // A verification keeps the state after each of its tokens, so that a round that rejects drafts
    // takes the one after its last kept token. With many sequences it keeps only the state before
    // the call (`replays`), and the kept tokens run again.
    std::size_t trail_rows = 0;
    bool replays           = false;

    // One sequence's rows of a call: all of them, or beside other sequences' a few from `first` on.
    struct Part {
        Sequence* sequence;
        int first, n;
        kernels::Trail trail;
    };

    using Parts = std::span<const Part>;

    std::size_t recurrent_bytes() const {
        return state_stride * model.recurrent + (model.mtp ? hidden * sizeof(B) : 0);
    }

    // The target layers keep their caches in the rows of --kv-dtype (kv_rows.h); the MTP layer,
    // whose keys and values are not rounded, in BF16 rows after them.
    KvForm form(int state) const {
        return model.mtp && state == model.mtp->layer.state ? KvForm::Bf16 : options.kv_form;
    }
    std::size_t row_bytes(int state) const { return row_layout(form(state)).bytes; }
    // The bytes of a row's key/value prefix: the host and full device caches keep the whole row
    // including the index keys at its end, while the streamed ring and narrow gather keep only
    // this prefix (the index keys are in the per-position device arrays).
    std::size_t stored_row_bytes(int state) const {
        return compact_stream_rows ? row_layout(form(state)).index : row_bytes(state);
    }
    // The bytes of a position in the caches of the layers before `state`, of all of them by default.
    std::size_t position_bytes(int state = -1) const {
        std::size_t bytes = 0;
        for (int i = 0; i < (state < 0 ? model.attention : state); ++i) { bytes += row_bytes(i); }
        return bytes;
    }
    std::size_t stored_position_bytes(int state = -1) const {
        std::size_t bytes = 0;
        for (int i = 0; i < (state < 0 ? model.attention : state); ++i) {
            bytes += stored_row_bytes(i);
        }
        return bytes;
    }
    bool streamed() const noexcept { return stream_positions != 0; }
    bool streamed_state(int state) const noexcept {
        return streamed() && state >= 0 && state < model.attention;
    }
    // Bytes of one position's index keys in the compact device array: 128 E4M3 codes for every
    // streamed layer, plus one exponent byte a position in the separate scales array. store rounds
    // every layer's index keys to E4M3 (including the BF16-form MTP layer's), so a BF16-form row's
    // index keys are stored in the same compact form without loss.
    std::size_t index_bytes_per_position(int state = -1) const {
        return std::size_t(state < 0 ? model.attention : state) * 128;
    }
    std::size_t scale_bytes_per_position() const { return std::size_t(model.attention); }
    unsigned char* host_layer(const Sequence& s, int state) const {
        return static_cast<unsigned char*>(s.host_kv->data()) +
               position_bytes(state) * options.max_context;
    }
    unsigned char* ring_layer(const Sequence& s, int state) const {
        return static_cast<unsigned char*>(s.stream_ring.p) +
               stored_position_bytes(state) * stream_positions;
    }
    int* ring_tag_layer(const Sequence& s, int state) const {
        return static_cast<int*>(s.stream_ring_tag.p) + std::size_t(state) * stream_positions;
    }
    unsigned char* index_codes(const Sequence& s, int state) const {
        return static_cast<unsigned char*>(s.stream_index.p) +
               index_bytes_per_position(state) * options.max_context;
    }
    unsigned char* index_scales(const Sequence& s, int state) const {
        return static_cast<unsigned char*>(s.stream_index_scales.p) +
               std::size_t(state) * options.max_context;
    }
    void* layer_cache(const Sequence& s, int state) const {
        if (streamed_state(state)) { return host_layer(s, state); }
        return static_cast<std::byte*>(s.kv.p) + position_bytes(state) * options.max_context;
    }

    B* last_hidden(Sequence& s) const {
        return reinterpret_cast<B*>(static_cast<std::byte*>(s.recurrence.p) +
                                    model.recurrent * state_stride);
    }

    Impl(const Model& m, DeviceContext& device, Options opt)
        : model(m), options(std::move(opt)), stream(device.entry().stream),
          tensor_cores(device.entry().compute_capability() >= 80),
          fp16(!tensor_cores && kernels::fp16_products()), sequences(options.sequences) {
        if (const std::size_t drafts = std::max(options.lookup_tokens, options.mtp_tokens)) {
            constexpr std::size_t kMost = std::size_t(1) << 30;
            trail_rows = drafts * recurrent_bytes() * options.sequences <= kMost ? drafts : 1;
            replays    = trail_rows < drafts;
        }
        if (const char* value = std::getenv("NINFER_MISTRAL5_PROMPT_SPAN")) {
            const std::string_view mode(value);
            if (mode == "0" || mode == "off" || mode == "false") {
                prompt_span_extra_enabled = false;
            }
        }
        if (const char* value = std::getenv("NINFER_MISTRAL5_KV_STAGE")) {
            const std::string_view mode(value);
            if (mode == "0" || mode == "off" || mode == "false") { wide_stage_direct = false; }
        }
        bool grow_requested = true;
        if (const char* value = std::getenv("NINFER_MISTRAL5_KV_GROW")) {
            const std::string_view mode(value);
            if (mode == "0" || mode == "off" || mode == "false") { grow_requested = false; }
        }
        if (const char* value = std::getenv("NINFER_MISTRAL5_KV_COMPACT")) {
            const std::string_view mode(value);
            if (mode == "0" || mode == "off" || mode == "false" || mode == "no") {
                compact_stream_rows = false;
            }
        }
        if (const char* value = std::getenv("NINFER_MISTRAL5_GATHER_LAZY")) {
            const std::string_view mode(value);
            if (mode == "0" || mode == "off" || mode == "false" || mode == "no") {
                lazy_stream_gather = false;
            }
        }
        if (const char* value = std::getenv("NINFER_MISTRAL5_LAZY_STATE")) {
            const std::string_view mode(value);
            if (mode == "0" || mode == "off" || mode == "false" || mode == "no") {
                lazy_state_buffers = false;
            }
        }
        if (const char* value = std::getenv("NINFER_MISTRAL5_SCORES_LAZY")) {
            const std::string_view mode(value);
            if (mode == "0" || mode == "off" || mode == "false" || mode == "no") {
                lazy_narrow_scores = false;
            }
        }

        const auto env_lend_on = [](const char* name, bool fallback) {
            const char* value = std::getenv(name);
            if (value == nullptr || *value == '\0') { return fallback; }
            const std::string_view mode(value);
            if (mode == "0" || mode == "off" || mode == "false" || mode == "legacy" ||
                mode == "no") {
                return false;
            }
            if (mode == "1" || mode == "on" || mode == "true" || mode == "yes") { return true; }
            return fallback;
        };
        // g2d leave-one-out: expert-buffer lending cost decode time, so it is off by default;
        // LEND=1 (or on/true/yes) re-enables wide-buffer lending and growable-backing lending,
        // LEND_KV=1 enables only the latter (LEND_KV=0 disables it).
        const bool lend_wide_env = env_lend_on("NINFER_MISTRAL5_LEND", false);
        lend_grow_backings = env_lend_on("NINFER_MISTRAL5_LEND_KV", lend_wide_env);
        if (const char* value = std::getenv("NINFER_MISTRAL5_KV_MAP_SYNC")) {
            const std::string_view mode(value);
            if (mode == "0" || mode == "off" || mode == "false" || mode == "no") {
                kv_map_sync = false;
            }
        }
       if (const char* value = std::getenv("NINFER_MISTRAL5_VRAM_REPORT")) {
            const std::string_view mode(value);
            vram_report =
                !mode.empty() && mode != "0" && mode != "off" && mode != "false" && mode != "no";
        }
        stream_positions = options.kv_resident < options.max_context ? options.kv_resident : 0;
        stream_grow = stream_positions != 0 && grow_requested && !m.banks.empty() &&
                      vmm::granularity(device.device) != 0;
        if (stream_grow) { keep_free_bytes = 192ULL << 20; } // headroom for graph capture/mappings
        if (const char* value = std::getenv("NINFER_MISTRAL5_KEEP_FREE_MIB")) {
            char* end = nullptr;
            const long mib = std::strtol(value, &end, 10);
            if (end == value || *end != '\0' || mib < 32 || mib > 4096) {
                throw std::invalid_argument(
                    "NINFER_MISTRAL5_KEEP_FREE_MIB must be a whole number of MiB in 32..4096");
            }
            keep_free_bytes = static_cast<std::uint64_t>(mib) << 20;
        }
        const std::size_t index_per_position = index_bytes_per_position();
        const std::size_t scale_per_position = scale_bytes_per_position();
        for (auto& s : sequences) {
            s.recurrence = DeviceBuffer(recurrent_bytes());
            if (!lazy_state_buffers) { s.checkpoint = DeviceBuffer(s.recurrence.bytes); }
            if (trail_rows) { s.trail = DeviceBuffer(trail_rows * s.recurrence.bytes); }
            std::size_t kv_device = 0;
            if (stream_positions != 0) {
                s.host_kv = std::make_unique<PinnedHostBuffer>(position_bytes() *
                                                               options.max_context);
                s.stream_ring = DeviceBuffer(stored_position_bytes() * stream_positions);
                s.stream_ring_tag =
                    DeviceBuffer(std::size_t(model.attention) * stream_positions * sizeof(int));
                CUDA_CHECK(cudaMemsetAsync(s.stream_ring_tag.p, 0xFF, s.stream_ring_tag.bytes,
                                           stream));
                s.stream_index.allocate(std::size_t(options.max_context) * index_per_position,
                                        stream_grow, device.device);
                if (scale_per_position != 0) {
                    s.stream_index_scales.allocate(
                        std::size_t(options.max_context) * scale_per_position, stream_grow,
                        device.device);
                }
                kv_device = s.stream_ring.bytes + s.stream_ring_tag.bytes + s.stream_index.bytes +
                            s.stream_index_scales.bytes;
            } else {
                s.kv = DeviceBuffer(position_bytes() * options.max_context);
                kv_device = s.kv.bytes;
            }
            memory.kv_bytes +=
                s.recurrence.bytes + kv_device + s.checkpoint.bytes + s.trail.bytes;
        }
        memory.kv_backed_bytes = 0;
        for (const auto& s : sequences) {
            memory.kv_backed_bytes +=
                s.recurrence.bytes + s.checkpoint.bytes + s.trail.bytes;
            if (stream_positions != 0) {
                memory.kv_backed_bytes +=
                    s.stream_ring.bytes + s.stream_ring_tag.bytes +
                    s.stream_index.mapped_bytes() + s.stream_index_scales.mapped_bytes();
            } else {
                memory.kv_backed_bytes += s.kv.bytes;
            }
        }
        const std::size_t n    = options.prefill_chunk;
        if (const char* value = std::getenv("NINFER_MISTRAL5_INDEX_ROWS")) {
            const std::string_view mode(value);
            legacy_index_rows = mode == "legacy" || mode == "0";
        }
        auto reserve           = [&](DeviceBuffer& block, std::size_t bytes) {
            block = DeviceBuffer(bytes);
            memory.workspace_bytes += bytes;
        };
        auto reserve_wide      = [&](DeviceBuffer& block, std::size_t bytes) {
            if (bytes == 0) { return; }
            reserve(block, bytes);
            wide_buffers.push_back({&block, bytes});
        };
        reserve(handle_workspace, 8U << 20);
        if (stream_positions != 0) {
            std::size_t max_row = 0, target_row = 0;
            const int target_layers = model.attention - (model.mtp ? 1 : 0);
            for (int i = 0; i < model.attention; ++i) {
                max_row = std::max<std::size_t>(max_row, stored_row_bytes(i));
                if (i < target_layers) {
                    target_row = std::max<std::size_t>(target_row, row_bytes(i));
                }
            }
            const std::size_t gather_bytes =
                std::size_t(kStreamNarrowTokens) * index_top * max_row;
            stream_gather.allocate(gather_bytes, stream_grow && lazy_stream_gather,
                                   device.device);
            memory.workspace_bytes += gather_bytes;
            if (!stream_grow || !lazy_stream_gather) { gather_mapped = true; }
            stage_row_bytes = target_row;
            stream_stage.allocate(std::size_t(options.max_context) * target_row, stream_grow,
                                  device.device);
            memory.workspace_bytes += stream_stage.bytes;
        }
        check_blas(cublasSetStream(blas.handle, stream));
        check_blas(cublasSetWorkspace(blas.handle, handle_workspace.p, handle_workspace.bytes));
        if (!tensor_cores) { reserve(products32, kernels::product_space * sizeof(float)); }
        if (!lazy_state_buffers) { reserve(branch, recurrent_bytes()); }
        logits.allocate(std::size_t(kMaxLogitRows) * vocab * sizeof(B), stream_grow, device.device);
        memory.workspace_bytes += logits.bytes;
        reserve(position, kSpanChunks * sizeof(int));
        reserve(router, n * experts * sizeof(float));
        reserve(indices, n * selected * sizeof(int));
        reserve(weights, n * selected * sizeof(float));
        if (options.max_context > index_top) {
            const int narrow_n = kLendNarrowTokens;
            std::size_t narrow_scores_bytes = 0;
            if (legacy_index_rows) {
                legacy_index_rows_count =
                    kernels::index_rows_legacy(int(options.max_context), int(n));
                const auto stride = std::size_t(kernels::index_stride(options.max_context));
                reserve_wide(scores_wide, std::size_t(legacy_index_rows_count) * stride *
                                              sizeof(unsigned));
                narrow_scores_bytes =
                    std::size_t(kernels::index_rows_legacy(int(options.max_context), narrow_n)) *
                    stride * sizeof(unsigned);
            } else {
                reserve_wide(scores_wide,
                             kernels::index_scores_bytes(int(options.max_context), int(n)));
                narrow_scores_bytes =
                    kernels::index_scores_bytes(int(options.max_context), narrow_n);
            }
            narrow_score_row_bytes =
                std::size_t(kernels::index_stride(int(options.max_context))) * sizeof(unsigned);
            narrow_score_rows = narrow_score_row_bytes
                                    ? static_cast<std::uint32_t>(
                                          narrow_scores_bytes / narrow_score_row_bytes)
                                    : 0;
            const bool lazy_scores = stream_grow && lazy_narrow_scores;
            scores.allocate(narrow_scores_bytes, lazy_scores, device.device);
            memory.workspace_bytes += narrow_scores_bytes;
            if (!lazy_scores) { scores_backed_rows = narrow_score_rows; }
            reserve_wide(top_wide, n * index_top * sizeof(int));
            reserve(top, narrow_n * index_top * sizeof(int));
        }
        // Three independent hidden-width slots, a latent vector and the larger of the
        // mixer, dense and routed MLP workspaces. Reuse starts at a stream boundary. The mixer
        // rounds its projections' tokens up to whole spans.
        const auto scratch_bytes_for = [&](int tokens) {
            return std::size_t(tokens) * (3 * hidden + latent + selected * (width + latent)) *
                       sizeof(B) +
                   kernels::span_workspace_bytes(1);
        };
        reserve(scratch, scratch_bytes_for(kLendNarrowTokens));
        reserve_wide(scratch_wide, scratch_bytes_for(int(n)));
        reserve(routing, kernels::expert_workspace_bytes(int(n)));
        if (m.vision) {
            const std::size_t cells = options.image_cells;
            // Patches, residual and projected activations share storage over disjoint lifetimes.
            reserve_wide(pixels, 4 * cells * 8 * 2048 * sizeof(B));
            if (tensor_cores) {
                reserve_wide(vision_scores, 4 * cells * 16 * tile * sizeof(float));
                reserve_wide(vision_prob, 4 * cells * 16 * tile * sizeof(B));
            }
            if (m.mtp) { reserve_wide(image_input, n * hidden * sizeof(B)); }
            for (auto& seq : sequences) {
                reserve(seq.image, cells * hidden * sizeof(B));
                seq.vision_timer.emplace(device, stream);
            }
        }
        if (m.mtp) {
            draft_ids   = DeviceBuffer((1 + options.mtp_tokens) * sizeof(int));
            draft_probs = DeviceBuffer(options.mtp_tokens * sizeof(float));
            draft_state = DeviceBuffer(hidden * sizeof(B));
            auto bytes  = ops::argmax_logprobs_workspace_bytes(vocab, 1);
            if (const auto& head = m.mtp->head) {
                bytes = std::max(
                    bytes, ops::linear_workspace_capacity_bytes(head->qtype, vocab, hidden,
                                                                ops::LinearPolicy::AllowA8, 1, 1));
            }
            head_space = std::make_unique<WorkspaceArena>(bytes);
            drafted    = std::make_unique<PinnedHostBuffer>(options.mtp_tokens * 2 * sizeof(float));
            memory.drafter_bytes = draft_ids.bytes + draft_probs.bytes + draft_state.bytes + bytes;
        }
        if (tensor_cores) { ahead = std::make_unique<models::WeightReadAhead>(); }
        if (ahead && !ahead->active()) { ahead.reset(); }
        phase_timing = phase_timing_enabled();
        if (phase_timing) {
            layer_bank.resize(model.layers.size());
            for (std::size_t i = 0; i < model.layers.size(); ++i) {
                layer_bank[i] = model.layers[i].bank >= 0 ? 1 : 0;
            }
            draft_has_bank = model.mtp && model.mtp->layer.bank >= 0;
        }
        if (m.banks.empty() && n >= 64) { // fork_experts() needs room in `scratch`
            CUDA_CHECK(cudaStreamCreateWithFlags(&side.stream, cudaStreamNonBlocking));
        }
        span_tokens = plan_span();
        prompt_span_tokens = span_tokens;
        if (m.encoded) {
            const std::int64_t band = m.head.encoded() ? std::int64_t(kHeadRows) * hidden : 0;
            const std::int64_t span = span_tokens > n ? layer_values() : 0;
            reserve_wide(words, std::max({m.encoded_values, band, span}) * sizeof(B));
        }
        reserve(tokens, static_cast<std::size_t>(PromptSpan::max_token_capacity(
                               options.max_context, options.prefill_chunk, kSpanChunks)) *
                           sizeof(int));
        if (stream_grow) {
            const std::uint64_t max_rows = PromptSpan::max_token_capacity(
                options.max_context, options.prefill_chunk, kSpanChunks);
            streams.allocate(std::size_t(max_rows) * span_row, true, device.device);
            memory.workspace_bytes += streams.bytes;
        } else {
            streams.allocate(std::size_t(span_tokens) * span_row, false, device.device);
            memory.workspace_bytes += streams.bytes;
        }
        if (!m.banks.empty()) {
            std::vector<ExpertDeliveryLayer> sources;
            for (const auto& bank : m.banks) { sources.push_back(bank.delivery); }
            ExpertDeliveryOptions transport;
            transport.pair_capacity = options.prefill_chunk * selected;
            transport.top_k         = selected;
            transport.cache_bytes   = options.expert_cache_bytes;
            transport.disk          = options.disk;
            transport.device_waits  = options.cuda_graphs;
            transport.phase_timing  = phase_timing;
            transport.tier          = mistral5_tier_options();
            transport.elastic       = stream_grow ||
                                      (lend_wide_env && vmm::supported(device.entry().device));
            transport.keep_free_bytes = keep_free_bytes;

            transport.prefill_order = prefill_order_enabled();
            // Opt-in in-place eviction for the long-context elastic-cache shrink (no live slot
            // copies/table rewrites while growable KV mappings change). Default keeps the ranked
            // compaction; NINFER_MISTRAL5_KV_SHRINK_INPLACE=1 enables the in-place path.
            transport.shrink_move_live = true;
            if (const char* value = std::getenv("NINFER_MISTRAL5_KV_SHRINK_INPLACE");
                value != nullptr) {
                const std::string_view mode(value);
                transport.shrink_move_live =
                    mode.empty() || mode == "0" || mode == "off" || mode == "false" || mode == "no";
            }
           elastic_cache           = transport.elastic;
            lend_buffers            = lend_wide_env;
            const float dma_share   = options.expert_dma_share.value_or(0.F);
            if (!(dma_share >= 0 && dma_share <= 1) || options.expert_cpu_threads > 256) {
                throw std::invalid_argument(
                    "Mistral 5 Nano: the DMA share must be 0..1 and CPU threads 0..256");
            }
            if (dma_share < 1) {
                constexpr int most          = (kernels::grouped_pairs - 1) / selected;
                cpu_experts                 = std::make_unique<CpuExperts>();
                transport.cpu.products      = cpu_experts.get();
                transport.cpu.input_bytes   = CpuExperts::input_bytes(most);
                transport.cpu.product_bytes = CpuExperts::product_bytes(most);
                transport.cpu.share         = 1.0 - double(dma_share);
                transport.cpu.balance       = !options.expert_dma_share;
                transport.cpu.threads       = options.expert_cpu_threads;
                transport.cpu.pool_cores    = options.expert_cpu_cores;
                transport.cpu.service_cpus  = options.expert_service_cpus;
                // The AVX2 nibble-LUT rows reach tens of GB/s over the pool's cores; keep the
                // first split near that so auto starts by using the CPU, the fit refits it.
                // NINFER_MISTRAL5_CPU_PRIOR_US_PER_MB overrides the prior for one-build A/B.
                double cpu_prior = 33.0;
                if (const char* const text = std::getenv("NINFER_MISTRAL5_CPU_PRIOR_US_PER_MB");
                    text != nullptr && *text != '\0') {
                    char* end = nullptr;
                    const double value = std::strtod(text, &end);
                    if (end == text || *end != '\0' || !std::isfinite(value) || value <= 0) {
                        throw std::invalid_argument(
                            "NINFER_MISTRAL5_CPU_PRIOR_US_PER_MB must be a positive number");
                    }
                    cpu_prior = value;
                }
                transport.cpu.cpu_prior_us_per_mb = cpu_prior;
            }
            // Narrow-call router lookahead (ExpertDeliveryOptions::lookahead_experts): 16 staged
            // experts by default; NINFER_MISTRAL5_LOOKAHEAD sets the count, 0/off/false/no turns
            // it off (one-build A/B).
            std::uint32_t lookahead = m.placement == ExpertResidency::Host ? 16 : 0;
            if (const char* value = std::getenv("NINFER_MISTRAL5_LOOKAHEAD")) {
                const std::string_view mode(value);
                if (mode.empty() || mode == "0" || mode == "off" || mode == "false" ||
                    mode == "no") {
                    lookahead = 0;
                } else {
                    char* end           = nullptr;
                    const unsigned long parsed = std::strtoul(value, &end, 10);
                    if (end == value || *end != '\0' || parsed > 1024) {
                        throw std::invalid_argument(
                            "NINFER_MISTRAL5_LOOKAHEAD must be 0 (off) or 1..1024 experts");
                    }
                    lookahead = std::uint32_t(parsed);
                }
            }
            transport.lookahead_experts = lookahead;
            // Adaptation is on by default; NINFER_MISTRAL5_LOOKAHEAD_ADAPT=0 keeps the batch at
            // the fixed lookahead count for an A/B.
            if (const char* value = std::getenv("NINFER_MISTRAL5_LOOKAHEAD_ADAPT")) {
                const std::string_view mode(value);
                if (!mode.empty() && (mode == "0" || mode == "off" || mode == "false" ||
                                      mode == "no")) {
                    transport.lookahead_adaptive = false;
                }
            }
            if (const char* value = std::getenv("NINFER_MISTRAL5_LOOKAHEAD_PREV")) {
                const std::string_view mode(value);
                if (!mode.empty() && (mode == "0" || mode == "off" || mode == "false" ||
                                      mode == "no")) {
                    transport.lookahead_previous = false;
                }
            }
            if (const char* value = std::getenv("NINFER_MISTRAL5_LOOKAHEAD_CPU_SKIP")) {
                const std::string_view mode(value);
                if (!mode.empty() && (mode == "0" || mode == "off" || mode == "false" ||
                                      mode == "no")) {
                    transport.lookahead_cpu_skip = false;
                }
            }
            // Opt-in direct staging: NINFER_MISTRAL5_LOOKAHEAD_DIRECT=1 points the table at the
            // staging slot and promotes it on the rounds stream; unset keeps the D2D on `copies`.
            if (const char* value = std::getenv("NINFER_MISTRAL5_LOOKAHEAD_DIRECT")) {
                const std::string_view mode(value);
                if (!mode.empty() && !(mode == "0" || mode == "off" || mode == "false" ||
                                       mode == "no")) {
                    transport.lookahead_direct = true;
                }
            }
            delivery = std::make_unique<ExpertDelivery>(device.entry(), m.files, std::move(sources),
                                                        transport);
        }
    }

    // The wide-only buffers' total bytes (zero when none are registered).
    [[nodiscard]] std::uint64_t wide_buffer_bytes() const {
        std::uint64_t total = 0;
        for (const auto& w : wide_buffers) { total += w.bytes; }
        return total;
    }

    void release_wide_buffers() {
        for (auto& w : wide_buffers) { *w.buffer = DeviceBuffer(); }
        // Anything that remembered where a buffer was: a prompt span's staging rows, a wide
        // call's decoded words.
        stage_seq   = nullptr;
        stage_state = -1;
        stage_end   = 0;
        decoded.clear();
        decoded_end     = 0;
        keeps_decoded   = false;
    }

    // Allocates the registered wide buffers again, shrinking the elastic cache first when the
    // device keeps less than they and a small slack need.
    void allocate_wide_buffers() {
        const std::uint64_t need = wide_buffer_bytes();
        if (need == 0) { return; }
        const std::uint64_t slack = 32ULL << 20;
        // Keep the delivery's own free-memory margin beside the buffers (192 MiB on the growable
        // KV path, 512 MiB otherwise), so growing the cache back after the next narrow call has
        // the same room as before and the borrow does not evict cache slots needlessly.
        const std::uint64_t want_free = need + keep_free_bytes;
        for (;;) {
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            if (free >= want_free) { break; }
            const auto want = std::uint64_t(want_free - free) + slack;
            if (delivery->shrink_cache(want) == 0) { break; }
        }
        for (auto& w : wide_buffers) {
            for (;;) {
                try {
                    *w.buffer = DeviceBuffer(w.bytes);
                    break;
                } catch (const std::runtime_error&) {
                    (void)cudaGetLastError();
                    if (delivery->shrink_cache(std::max<std::uint64_t>(w.bytes, 64ULL << 20)) ==
                        0) {
                        throw std::runtime_error(
                            "Mistral 5: no device memory for the wide-call buffers");
                    }
                }
            }
        }
    }

    // Between phases: only narrow calls run, so the wide-only buffers are freed and the elastic
    // expert cache grows into the memory. The next wide call gives the memory back first.
    void lend_wide_buffers() {
        if (wide_lent || !delivery || !elastic_cache || !lend_buffers) { return; }
        wide_lent = true;
        if (wide_buffers.empty()) { return; }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        const auto bytes = wide_buffer_bytes();
        release_wide_buffers();
        const auto grown = delivery->grow_cache();
        if (!lend_logged) {
            lend_logged = true;
            std::fprintf(stderr,
                         "Mistral 5: expert tier lends %.1f MiB of wide buffers (cache grew "
                         "%.1f MiB)\n",
                         double(bytes) / 1048576.0, double(grown) / 1048576.0);
        }
    }

    void borrow_wide_buffers() {
        if (!wide_lent) { return; }
        if (wide_buffers.empty() || !delivery || !elastic_cache) {
            wide_lent = false;
            return;
        }
        allocate_wide_buffers();
        wide_lent = false;
    }

    // `wide`: this call uses the wide-only buffers (more than projection_tokens tokens, or an
    // image to encode). Called before every call the executor launches itself, never during
    // graph capture.
    void prepare_buffers(bool wide) {
        if (!delivery || !elastic_cache || !lend_buffers) { return; }
        if (wide) { borrow_wide_buffers(); }
        else { lend_wide_buffers(); }
    }

    struct Rows {
        const Matrix& weights;
        int rows, cols = hidden;
    };

    void read_ahead(std::initializer_list<Rows> matrices) {
        if (!reads_ahead) { return; }
        models::WeightSpans spans;
        for (const Rows& m : matrices) {
            spans.add(m.weights.data, kernels::matrix_bytes(m.weights, m.rows, m.cols));
        }
        ahead->launch(spans, stream);
    }

    static constexpr std::size_t span_row = 3 * hidden * sizeof(float); // a token's residual

    // The most chunks (kSpanChunks, 4 or 2, within the context) whose residual rows fit beside two
    // whole-layer banks: beside an automatic expert cache in an eighth of its memory, which the
    // span's other chunks must save in copies, beside a fixed one in half the memory left.
    std::uint32_t plan_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (chunk < 64) { return chunk; }
        if (model.banks.empty()) { return coded_span(); }
        std::uint64_t slot = 0;
        for (const auto& blob : model.banks.front().delivery.experts.front()) {
            slot += (blob.bytes + blob.zero_tail + 255) / 256 * 256;
        }
        const std::uint64_t bank = slot * experts, all = bank * model.banks.size();
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t fixed = ExpertDeliveryOptions{}.keep_free_bytes + chunk * span_row +
                                    2 * bank + options.expert_cache_bytes.value_or(0);
        if (free <= fixed) { return chunk; }
        const std::uint64_t room = free - fixed, cache = options.expert_cache_bytes.value_or(room);
        if (cache >= all) { return chunk; }
        // NINFER_MISTRAL5_PREFILL_SPAN_CHUNKS caps the span to 1/2/4/8 chunks, to trade its
        // residual plane's memory for fewer bank copies at large contexts without a rebuild.
        std::uint32_t most = kBaseSpanChunks;
        if (const char* value = std::getenv("NINFER_MISTRAL5_PREFILL_SPAN_CHUNKS")) {
            const std::string_view limit(value);
            if (limit == "1") { most = 1; }
            else if (limit == "2") { most = 2; }
            else if (limit == "4") { most = 4; }
        }
        for (std::uint32_t chunks = most; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            const std::uint64_t extra  = std::uint64_t(tokens - chunk) * span_row;
            const std::uint64_t others = (tokens + chunk - 1) / chunk - 1;
            if (options.expert_cache_bytes ? 2 * extra <= room
                                           : 8 * extra <= room && others * (all - cache) > extra) {
                return tokens;
            }
        }
        return chunk;
    }

    // A wider prefill span needs only residual rows beyond the startup `streams` buffer, in a
    // separate lazy buffer so captured decode graphs keep their `streams` pointer and the expert
    // cache keeps its production size. The memory comes from the kept-free headroom after
    // warm-up; prompt_step() only computes the widest span that current free memory can hold
    // (with `reserve` left free), and run() allocates it on the first wide prompt. Once allocated
    // it stays for later prompts, and decode calls never touch it (n <= span_tokens uses the
    // original path), so the decode path and cache are unchanged. NINFER_MISTRAL5_PROMPT_SPAN=0
    // returns the production span.
    std::uint32_t prepare_prompt_span() {
        if (!prompt_span_extra_enabled || model.banks.empty() || span_tokens >= options.max_context) {
            prompt_span_tokens = span_tokens;
            return prompt_span_tokens;
        }
        const std::uint32_t chunk = options.prefill_chunk;
        if (span_tokens % chunk != 0) {
            prompt_span_tokens = span_tokens;
            return prompt_span_tokens;
        }
        if (stream_grow) {
            if (prompt_span_chosen) { return prompt_span_tokens; }
            const std::uint32_t base_chunks = span_tokens / chunk;
            const std::uint32_t max_chunks = std::min<std::uint32_t>(
                kSpanChunks, static_cast<std::uint32_t>(
                                 (std::uint64_t(options.max_context) + chunk - 1) / chunk));
            if (max_chunks <= base_chunks) {
                prompt_span_tokens = span_tokens;
                return prompt_span_tokens;
            }
            // NINFER_MISTRAL5_PROMPT_SPAN_EXTRA sets the extra chunks beyond the startup base
            // span (0..15, default 8: 16 chunks = 32,768 tokens at chunk 2048; the growable
            // streams reservation holds kSpanChunks = 16 chunks). The rows beyond the base span are
            // mapped from headroom/cache only while prompting and recalled by lend_grow_backing()
            // at the first narrow call.
            const std::uint32_t wanted_extra = std::min<std::uint32_t>(
                kSpanChunks - 1, env_uint("NINFER_MISTRAL5_PROMPT_SPAN_EXTRA", 8));
            const std::uint32_t extra_chunks =
                std::min<std::uint32_t>(wanted_extra, max_chunks - base_chunks);
            prompt_span_tokens = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(options.max_context,
                                        std::uint64_t(span_tokens) +
                                            std::uint64_t(extra_chunks) * chunk));
            prompt_span_chosen = true;
            return prompt_span_tokens;
        }
        if (extra_streams.p != nullptr) {
            prompt_span_tokens =
                static_cast<std::uint32_t>(std::min<std::uint64_t>(
                    options.max_context,
                    std::uint64_t(span_tokens) + extra_capacity_tokens));
            return prompt_span_tokens;
        }
        const std::uint32_t base_chunks = span_tokens / chunk;
        if (base_chunks >= kSpanChunks) {
            prompt_span_tokens = span_tokens;
            return prompt_span_tokens;
        }
        const std::uint32_t max_chunks = std::min<std::uint32_t>(
            kSpanChunks, static_cast<std::uint32_t>(
                             (std::uint64_t(options.max_context) + chunk - 1) / chunk));
        if (max_chunks <= base_chunks) {
            prompt_span_tokens = span_tokens;
            return prompt_span_tokens;
        }
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        constexpr std::size_t kReserve = 160ULL << 20;
        const std::uint64_t chunk_bytes = std::uint64_t(chunk) * span_row;
        if (free <= kReserve || chunk_bytes == 0) {
            prompt_span_tokens = span_tokens;
            return prompt_span_tokens;
        }
        const std::uint64_t fit =
            static_cast<std::uint64_t>((free - kReserve) / chunk_bytes);
        const std::uint32_t extra_chunks = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(max_chunks - base_chunks, fit));
        if (extra_chunks == 0) {
            prompt_span_tokens = span_tokens;
            return prompt_span_tokens;
        }
        prompt_span_tokens = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(options.max_context,
                                    std::uint64_t(span_tokens) +
                                        std::uint64_t(extra_chunks) * chunk));
        prompt_span_chosen = true;
        return prompt_span_tokens;
    }

    void ensure_extra_streams(int need_tokens) {
        const std::uint32_t want = static_cast<std::uint32_t>(std::max(0, need_tokens));
        if (extra_streams.p != nullptr && extra_capacity_tokens >= want) { return; }
        if (extra_streams.p != nullptr) {
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            extra_streams           = DeviceBuffer{};
            extra_capacity_tokens   = 0;
        }
        const std::uint32_t capacity =
            std::max(want, prompt_span_tokens > span_tokens
                               ? prompt_span_tokens - span_tokens : want);
        const std::size_t bytes = std::size_t(capacity) * span_row;
        if (bytes == 0) { return; }
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        if (free < bytes + (32ULL << 20)) {
            throw DeviceMemoryExhausted(
                "Mistral 5 prompt span buffer: not enough free device memory");
        }
        extra_streams         = DeviceBuffer(bytes);
        extra_capacity_tokens = capacity;
    }

    // The most values of one layer's coded matrices.
    std::int64_t layer_values() const {
        std::int64_t most = 0;
        for (const Layer& l : model.layers) {
            std::int64_t sum = 0;
            for (const Matrix* w : {&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta, &l.gate, &l.idx_q,
                                    &l.idx_k, &l.idx_w, &l.up, &l.down, &l.router, &l.compress,
                                    &l.expand}) {
                sum += w->encoded() ? w->values : 0;
            }
            most = std::max(most, sum);
        }
        return most;
    }

    // With device experts, coded matrices take spans of up to kSpanChunks chunks layer by layer,
    // so that a long prompt decodes each matrix once a span and not once a chunk; the span's
    // residual rows and a layer's words take at most half the free memory.
    std::uint32_t coded_span() const {
        const std::uint32_t chunk = options.prefill_chunk;
        if (!model.encoded) { return chunk; }
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t words = std::uint64_t(layer_values()) * sizeof(B);
        for (std::uint32_t chunks = kBaseSpanChunks; chunks >= 2; chunks /= 2) {
            const std::uint32_t tokens = std::min(options.max_context, chunks * chunk);
            if (tokens <= chunk) { continue; }
            const std::uint64_t extra = std::uint64_t(tokens - chunk) * span_row + words;
            if (2 * (extra + ExpertDeliveryOptions{}.keep_free_bytes) <= free) { return tokens; }
        }
        return chunk;
    }

    // The BF16 words of coded rows first .. first + rows - 1 of `w` for a wide call.
    const B* words_of(const Matrix& w, int first, int rows, int cols) {
        auto* base = static_cast<B*>(words.p);
        if (!keeps_decoded) {
            kernels::decode(w, first, rows, cols, base, stream);
            return base;
        }
        for (const auto& [data, at] : decoded) {
            if (data == w.data) { return base + at; }
        }
        const std::int64_t values = std::int64_t(rows) * cols;
        if ((decoded_end + values) * std::int64_t(sizeof(B)) > std::int64_t(words.bytes)) {
            decoded.clear();
            decoded_end = 0;
        }
        kernels::decode(w, first, rows, cols, base + decoded_end, stream);
        decoded.emplace_back(w.data, decoded_end);
        decoded_end += values;
        return base + decoded.back().second;
    }

    void linear(const Matrix& w, const B* x, void* out, int rows, int cols, int n,
                bool fp32 = false) {
        if (n <= kernels::projection_tokens && cols % 256 == 0) {
            const kernels::Projection one{w, out, rows, fp32};
            kernels::project(&one, 1, x, cols, n, stream);
            return;
        }
        const int band = &w == &model.head ? kHeadRows : rows;
        for (int first = 0; first < rows; first += band) {
            const int count = std::min(band, rows - first);
            Weight weights  = static_cast<const B*>(w.data) + std::int64_t(first) * cols;
            if (w.encoded()) { weights = words_of(w, first, count, cols); }
            wide_linear(weights, x,
                        static_cast<std::byte*>(out) + first * (fp32 ? sizeof(float) : sizeof(B)),
                        rows, count, cols, n, fp32);
        }
    }

    // Token t's `rows` products start at value t * stride of `out`.
    void wide_linear(Weight w, const B* x, void* out, int stride, int rows, int cols, int n,
                     bool fp32) {
        if (fp16) {
            kernels::linear_fp16(w, x, out, stride, rows, cols, n, fp32, products32.p, stream);
            return;
        }
        if (!tensor_cores) {
            kernels::linear_fp32(w, x, out, stride, rows, cols, n, fp32,
                                 static_cast<float*>(products32.p), blas.handle, stream);
            return;
        }
        const float alpha = 1.f, beta = 0.f;
        check_blas(cublasGemmEx(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, cols, &alpha, w,
                                CUDA_R_16BF, cols, x, CUDA_R_16BF, cols, &beta, out,
                                fp32 ? CUDA_R_32F : CUDA_R_16BF, stride, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
    }

    // Several matrices over one input: in one launch for a few tokens.
    void linears(std::span<const kernels::Projection> parts, const B* x, int cols, int n) {
        if (n <= kernels::projection_tokens) {
            kernels::project(parts.data(), int(parts.size()), x, cols, n, stream);
            return;
        }
        for (const auto& p : parts) { linear(p.weights, x, p.out, p.rows, cols, n, p.fp32); }
    }

    void vision_attention(B* q, B* k, B* v, B* out, int n) {
        if (!tensor_cores) {
            kernels::vision_attention_simt(q, k, v, out, n, stream);
            return;
        }
        constexpr int h = 2048, d = 128;
        const float scale = 1.f / std::sqrt(float(d)), one = 1.f, zero = 0.f;
        auto* score = static_cast<float*>(vision_scores.p);
        auto* prob  = static_cast<B*>(vision_prob.p);
        for (int first = 0; first < n; first += tile) {
            int m = std::min(n - first, tile);
            check_blas(cublasGemmStridedBatchedEx(
                blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, d, &scale, k, CUDA_R_16BF, h, d,
                q + first * h, CUDA_R_16BF, h, d, &zero, score, CUDA_R_32F, n, n * m, 16,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            inkling2::vision_kernels::softmax_rows(score, 16 * m, n, prob, stream);
            check_blas(cublasGemmStridedBatchedEx(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, d, m, n,
                                                  &one, v, CUDA_R_16BF, h, d, prob, CUDA_R_16BF, n,
                                                  n * m, &zero, out + first * h, CUDA_R_16BF, h, d,
                                                  16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }

    void encode_image(Sequence& seq, const qwen3_5::VisionItem& item) {
        constexpr int h = 2048;
        int n           = item.grid.height * item.grid.width;
        const auto data = seq.payloads.at(seq.next_image)->span();
        if (!model.vision || !n || item.grid.height % 2 || item.grid.width % 2 ||
            data.size() != std::size_t(n) * 588 || std::size_t(n) > 4 * options.image_cells) {
            throw std::invalid_argument("Invalid Mistral 5 image grid");
        }
        auto& tower    = *model.vision;
        auto* residual = static_cast<B*>(pixels.p);
        B* x           = residual + n * h;
        B* a           = x + n * h;
        B* b           = a + 3 * n * h;
        CUDA_CHECK(
            cudaMemcpyAsync(x, data.data(), data.size_bytes(), cudaMemcpyHostToDevice, stream));
        linear(tower.patch, x, residual, h, 588, n);
        kernels::vision_norm(residual, nullptr, tower.pre, residual, n, stream);
        B* update = nullptr;
        for (auto& block : tower.blocks) {
            kernels::vision_norm(residual, update, block.attention_norm, x, n, stream);
            B* q = a;
            B* k = a + n * h;
            B* v = k + n * h;
            linear(block.q, x, q, h, h, n);
            linear(block.k, x, k, h, h, n);
            linear(block.v, x, v, h, h, n);
            kernels::vision_rope(q, k, n, item.grid.width, stream);
            vision_attention(q, k, v, b, n);
            linear(block.out, b, a, h, h, n);
            kernels::vision_norm(residual, a, block.ffn_norm, x, n, stream);
            linear(block.gate, x, a, 3 * h, h, n);
            linear(block.up, x, b, 3 * h, h, n);
            kernels::vision_activation(a, b, 3 * n * h, stream);
            linear(block.down, a, x, h, 3 * h, n);
            update = x;
        }
        kernels::vision_norm(residual, update, tower.norm, b, n, stream);
        kernels::vision_merge(b, x, n, item.grid.width, stream);
        linear(tower.merge, x, a, h, 4 * h, n / 4);
        linear(tower.input, a, b, hidden, h, n / 4);
        kernels::vision_activation(b, nullptr, hidden * (n / 4), stream);
        linear(tower.output, b, static_cast<B*>(seq.image.p), hidden, hidden, n / 4);
    }

    // Only the cells occupy image embeddings. Row separators and the image end
    // use their normal token vectors, even when a chunk ends in an image.
    bool inject(Sequence& seq, int n, float* residual) {
        const auto from = std::size_t(seq.position), until = from + n;
        bool injected = false;
        bool started  = false;
        while (seq.next_image < seq.items.size()) {
            const auto& item = seq.items[seq.next_image];
            if (item.token_spans.front().begin >= until) { break; }
            if (!seq.encoded) {
                // One event pair per sequence. Read it at the prompt fence, or before
                // another chunk with a new image needs to use the same pair.
                if (!started) {
                    if (seq.timed) {
                        CUDA_CHECK(ninfer::wait_for_stream(stream));
                        seq.prior_vision_ms += seq.vision_timer->elapsed_ms();
                    }
                    seq.vision_timer->start();
                    started = true;
                }
                encode_image(seq, item);
                seq.encoded = true;
            }
            std::size_t offset = 0;
            for (auto span : item.token_spans) {
                auto start = std::max(from, span.begin),
                     end   = std::min(until, span.begin + span.count);
                if (start < end) {
                    auto* embeddings =
                        static_cast<B*>(seq.image.p) + (offset + start - span.begin) * hidden;
                    kernels::overlay(residual + (start - from) * 3 * hidden, embeddings,
                                     int(end - start), stream);
                    injected = true;
                }
                offset += span.count;
            }
            const auto last = item.token_spans.back();
            if (last.begin + last.count > until) { break; }
            seq.payloads[seq.next_image++].reset();
            seq.encoded = false;
        }
        if (started) {
            seq.vision_timer->record_stop();
            seq.timed = true;
        }
        return injected;
    }

    // Backs the growable streamed index/staging buffers up to `reach` positions (rounded up to
    // kv_backing_target). The elastic expert cache gives the granules back first and the memory
    // is NOT grown back afterwards, so a decode never runs with empty slots: a short prompt
    // leaves almost the whole index/staging memory in the cache, and a longer one shrinks the
    // cache only as far as its reach needs and keeps the remaining slots populated.
    // Maps `length` bytes (at least `need` unmapped granules) at `offset` using free device memory
    // above kMapHeadroom first and only then shrinking the elastic expert cache for the rest.
    // Device memory ownership changes (VMM map/unmap or an expert-cache shrink moving live slots)
    // must not overlap queued compute, a replayed CUDA Graph or delivery copies/post work. Quiesce
    // every stream and the service worker, then synchronize the device before changing backing.
    void fence_kv_backing(const char* what) {
        if (!kv_map_sync || suppress_stream_grow) { return; }
        (void)what;
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        // Prompt growth is eager and synchronizes the compute stream; decode/verify/draft
        // growth can race replayed CUDA Graphs and delivery service copies, so quiesce all.
        if (current_kind == kPhasePrompt) { return; }
        if (delivery) { delivery->drain(); }
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    bool map_with_headroom(GrowBuffer& buffer, std::size_t offset, std::size_t length,
                           std::uint64_t need, const char* what) {
        if (length == 0 || need == 0) { return true; }
        fence_kv_backing(what);
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const std::uint64_t direct =
            free > kMapHeadroom ? std::uint64_t(free - kMapHeadroom) : 0;
        const std::uint64_t shrink = need > direct ? need - direct : 0;
        if (shrink != 0 && delivery) { (void)delivery->shrink_cache(shrink); }
        if (buffer.map(offset, length)) { return true; }
        if (delivery) {
            for (int attempt = 0; attempt < 8; ++attempt) {
                if (delivery->shrink_cache(64ULL << 20) == 0) { break; }
                if (buffer.map(offset, length)) { return true; }
            }
        }
        if (delivery) {
            throw DeviceMemoryExhausted(std::string("Mistral 5 ") + what +
                                        ": the device cannot back the buffer");
        }
        return false;
    }

    // Maps the narrow gather buffer on the first call whose context reaches past the resident
    // ring window; calls at or below the window never touch it (all selected rows are resident).
    void ensure_gather() {
        if (!stream_grow || suppress_stream_grow || gather_mapped) { return; }
        const std::size_t total = stream_gather.bytes;
        if (total != 0) {
            const std::uint64_t need = stream_gather.unmapped(0, total);
            if (need != 0 &&
                !map_with_headroom(stream_gather, 0, total, need, "narrow gather")) {
                return;
            }
        }
        gather_mapped = true;
    }

    // Maps only the narrow index-score rows the current call writes: the 8-row buffer is a
    // fixed-base elastic reservation and starts unbacked; a decode/verify with 1..4 tokens backs
    // just those rows. Prompt passes use scores_wide and never touch this buffer.
    void ensure_scores_rows(int rows) {
        if (!stream_grow || !lazy_narrow_scores || suppress_stream_grow || rows <= 0 ||
            narrow_score_row_bytes == 0) {
            return;
        }
        const std::uint32_t target =
            std::min<std::uint32_t>(static_cast<std::uint32_t>(rows), narrow_score_rows);
        if (target <= scores_backed_rows) { return; }
        const std::size_t old_bytes = std::size_t(scores_backed_rows) * narrow_score_row_bytes;
        const std::size_t new_bytes = std::size_t(target) * narrow_score_row_bytes;
        const std::uint64_t need = scores.unmapped(old_bytes, new_bytes - old_bytes);
        if (!map_with_headroom(scores, old_bytes, new_bytes - old_bytes, need,
                               "narrow index scores")) {
            return;
        }
        scores_backed_rows = target;
    }

    // Backs the residual rows [streams_backed_rows, rows) of the unified growable streams buffer
    // (only when streamed KV + host experts + VMM): a prompt span uses n rows, a narrow call n<=4.
    void ensure_stream_rows(int rows) {
        if (!stream_grow || suppress_stream_grow || rows <= 0) { return; }
        const std::uint32_t capacity =
            static_cast<std::uint32_t>(streams.bytes / span_row);
        const std::uint32_t target =
            std::min<std::uint32_t>(static_cast<std::uint32_t>(rows), capacity);
        if (target <= streams_backed_rows) { return; }
        const std::size_t old_bytes = std::size_t(streams_backed_rows) * span_row;
        const std::size_t new_bytes = std::size_t(target) * span_row;
        const std::uint64_t need = streams.unmapped(old_bytes, new_bytes - old_bytes);
        if (!map_with_headroom(streams, old_bytes, new_bytes - old_bytes, need, "streams")) {
            return;
        }
        streams_backed_rows = target;
    }

    // Between phases (first narrow call after a wide prompt): give the stage and the prompt rows
    // of streams back to the expert cache, keeping only the first granule of streams for narrow
    // calls. Next wide call remaps them via ensure_stream_reach/ensure_stream_rows; stage history
    // is refilled from the host copy.
    void lend_grow_backing() {
        if (!stream_grow || !lend_grow_backings || suppress_stream_grow || !delivery) { return; }
        constexpr std::uint64_t kKeepBytes = 2ULL << 20; // covers 56 residual rows (narrow <= 16)
        const std::uint32_t keep_rows =
            static_cast<std::uint32_t>(std::min<std::uint64_t>(streams_backed_rows,
                                                               kKeepBytes / span_row));
        const bool stage_mapped = stage_backed_target != 0;
        const bool streams_mapped = streams_backed_rows > keep_rows;
        if (!stage_mapped && !streams_mapped) { return; }
        fence_kv_backing("lend");
        if (stage_mapped) {
            stream_stage.unmap_all();
            stage_backed_target = 0;
            stage_seq           = nullptr;
            stage_state         = -1;
            stage_end           = 0;
        }
        if (streams_mapped) {
            streams.unmap(kKeepBytes, streams.bytes - kKeepBytes);
            streams_backed_rows = keep_rows;
        }
        (void)delivery->grow_cache();
        if (vram_report) { print_vram_report("afterlend"); }
    }

    void ensure_stream_reach(Sequence& s, std::uint32_t reach, bool with_stage) {
        if (!stream_grow || suppress_stream_grow || reach == 0) { return; }
        reach = std::min(reach, options.max_context);
        const std::uint32_t desired = kv_backing_target(reach, options.max_context);
        const std::uint32_t index_target = std::max(desired, s.stream_backed_target);
        const std::uint32_t stage_target =
            with_stage ? std::max(desired, stage_backed_target) : stage_backed_target;
        const bool grow_index = index_target > s.stream_backed_target;
        const bool grow_stage = stage_target > stage_backed_target;
        if (!grow_index && !grow_stage) { return; }
        const std::uint32_t old_index = s.stream_backed_target;
        const std::uint32_t old_stage = stage_backed_target;
        std::uint64_t need = 0;
        if (grow_index) {
            for (int i = 0; i < model.attention; ++i) {
                const std::size_t row =
                    index_bytes_per_position(i + 1) - index_bytes_per_position(i);
                const std::size_t off = index_bytes_per_position(i) * options.max_context;
                need += s.stream_index.unmapped(off + std::size_t(old_index) * row,
                                                std::size_t(index_target - old_index) * row);
            }
            for (int i = 0; i < model.attention; ++i) {
                const std::size_t off = std::size_t(i) * options.max_context;
                if (off >= s.stream_index_scales.bytes) { break; }
                need += s.stream_index_scales.unmapped(off + old_index,
                                                       std::size_t(index_target - old_index));
            }
        }
        if (grow_stage) {
            need += stream_stage.unmapped(std::size_t(old_stage) * stage_row_bytes,
                                          std::size_t(stage_target - old_stage) * stage_row_bytes);
        }
        if (need != 0) {
            fence_kv_backing("index/staging");
            std::size_t free = 0, total = 0;
            CUDA_CHECK(cudaMemGetInfo(&free, &total));
            const std::uint64_t direct =
                free > kMapHeadroom ? std::uint64_t(free - kMapHeadroom) : 0;
            const std::uint64_t shrink = need > direct ? need - direct : 0;
            if (shrink != 0 && delivery) { (void)delivery->shrink_cache(shrink); }
        }
        const auto map_grow = [&](GrowBuffer& buffer, std::size_t offset, std::size_t length) {
            if (length == 0) { return true; }
            if (buffer.map(offset, length)) { return true; }
            if (delivery) {
                for (int attempt = 0; attempt < 8; ++attempt) {
                    if (delivery->shrink_cache(64ULL << 20) == 0) { break; }
                    if (buffer.map(offset, length)) { return true; }
                }
            }
            return false;
        };
        bool ok = true;
        if (grow_index) {
            for (int i = 0; i < model.attention && ok; ++i) {
                const std::size_t row =
                    index_bytes_per_position(i + 1) - index_bytes_per_position(i);
                const std::size_t off = index_bytes_per_position(i) * options.max_context;
                ok = map_grow(s.stream_index, off + std::size_t(old_index) * row,
                              std::size_t(index_target - old_index) * row);
            }
            for (int i = 0; i < model.attention && ok; ++i) {
                const std::size_t off = std::size_t(i) * options.max_context;
                if (off >= s.stream_index_scales.bytes) { break; }
                ok = map_grow(s.stream_index_scales, off + old_index,
                              std::size_t(index_target - old_index));
            }
        }
        if (grow_stage && ok) {
            ok = map_grow(stream_stage, std::size_t(old_stage) * stage_row_bytes,
                          std::size_t(stage_target - old_stage) * stage_row_bytes);
        }
        if (!ok) {
            throw DeviceMemoryExhausted(
                "Mistral 5 streamed KV: the device cannot back the streamed index/staging "
                "buffers");
        }
        if (grow_index) { s.stream_backed_target = index_target; }
        if (grow_stage) { stage_backed_target = stage_target; }
        memory.kv_backed_bytes = 0;
        for (const auto& q : sequences) {
            memory.kv_backed_bytes +=
                q.recurrence.bytes + q.checkpoint.bytes + q.trail.bytes +
                q.stream_ring.bytes + q.stream_ring_tag.bytes +
                q.stream_index.mapped_bytes() + q.stream_index_scales.mapped_bytes();
        }
    }

    void ensure_run_stream_reach(Parts parts, int limit, bool with_stage) {
        if (!stream_grow || suppress_stream_grow) { return; }
        const auto reach = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(options.max_context, std::uint64_t(std::max(0, limit))));
        for (const Part& part : parts) { ensure_stream_reach(*part.sequence, reach, with_stage); }
    }

    // Back the logits rows `rows` (first + produced rows) a call writes: captured decode/verify and
    // MTP draft graphs use at most kGraphTokens rows, so normal generation leaves the rest of the
    // 128 MiB logits buffer in the expert cache; a scoring/branch call with more rows maps them
    // monotonically through shrink_cache. The base address is fixed for captured graphs.
    void ensure_logit_reach(int rows) {
        if (!stream_grow || suppress_stream_grow || rows <= 0) { return; }
        const std::uint32_t target =
            static_cast<std::uint32_t>(std::min(rows, int(kMaxLogitRows)));
        if (target <= logits_backed_rows) { return; }
        const std::size_t row_bytes = std::size_t(vocab) * sizeof(B);
        const std::size_t old_bytes = std::size_t(logits_backed_rows) * row_bytes;
        const std::size_t new_bytes = std::size_t(target) * row_bytes;
        const std::uint64_t need = logits.unmapped(old_bytes, new_bytes - old_bytes);
        if (!map_with_headroom(logits, old_bytes, new_bytes - old_bytes, need, "output logits")) {
            return;
        }
        logits_backed_rows = target;
    }

    // NINFER_MISTRAL5_VRAM_REPORT=1: every device allocation by name, its size and the free/total
    // device memory, so the VRAM breakdown can be read from a real run without guessing.
    void print_vram_report(const char* tag) const {
        if (!vram_report) { return; }
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const auto line = [&](const char* name, std::uint64_t bytes) {
            std::fprintf(stderr, "vram %s %s %llu\n", tag, name,
                         static_cast<unsigned long long>(bytes));
        };
        std::uint64_t weights_device = 0;
        const auto& stats = model.storage_stats();
        if (!stats.device_capacity_by_rank.empty()) {
            weights_device = stats.device_capacity_by_rank[0];
        }
        line("weights_device", weights_device);
        std::uint64_t w_q8 = 0, w_coded = 0, w_bf16 = 0;
        const auto add_matrix = [&](const Matrix& m) {
            if (!m.data) { return; }
            const std::uint64_t v = std::uint64_t(m.values);
            if (m.q8) {
                w_q8 += (v + 255) / 256 * 256 + v / 64;
            } else if (m.coded) {
                w_coded += v / 256 * 400;
            } else {
                w_bf16 += v * 2;
            }
        };
        const auto add_layer = [&](const Layer& l) {
            for (const Matrix* m : {&l.q, &l.k, &l.v, &l.out, &l.decay, &l.beta, &l.gate, &l.idx_q,
                                    &l.idx_k, &l.idx_w, &l.up, &l.down, &l.router, &l.compress,
                                    &l.expand}) {
                add_matrix(*m);
            }
        };
        add_matrix(model.head);
        for (const auto& l : model.layers) { add_layer(l); }
        if (model.mtp) {
            add_matrix(model.mtp->linear);
            add_layer(model.mtp->layer);
        }
        line("weights_matrices_q8", w_q8);
        line("weights_matrices_coded", w_coded);
        line("weights_matrices_bf16", w_bf16);
        line("weights_matrices_total", w_q8 + w_coded + w_bf16);
        line("weights_other", weights_device > w_q8 + w_coded + w_bf16
                                   ? weights_device - (w_q8 + w_coded + w_bf16)
                                   : 0);
        std::uint64_t rec = 0, chk = 0, trail = 0, ring = 0, tags = 0, index_v = 0, index_b = 0,
                      scales_v = 0, scales_b = 0;
        for (const auto& s : sequences) {
            rec += s.recurrence.bytes;
            chk += s.checkpoint.bytes;
            trail += s.trail.bytes;
            ring += s.stream_ring.bytes;
            tags += s.stream_ring_tag.bytes;
            index_v += s.stream_index.bytes;
            index_b += s.stream_index.mapped_bytes();
            scales_v += s.stream_index_scales.bytes;
            scales_b += s.stream_index_scales.mapped_bytes();
        }
        line("state_recurrence", rec);
        line("state_checkpoint", chk);
        line("state_trail", trail);
        line("stream_ring", ring);
        line("stream_ring_tag", tags);
        line("stream_index_virtual", index_v);
        line("stream_index_backed", index_b);
        line("stream_index_scales_virtual", scales_v);
        line("stream_index_scales_backed", scales_b);
        line("stream_gather", stream_gather.bytes);
        line("stream_gather_backed", stream_gather.mapped_bytes());
        line("stream_stage_virtual", stream_stage.bytes);
        line("stream_stage_backed", stream_stage.mapped_bytes());
        line("extra_streams", extra_streams.bytes);
        line("handle_workspace", handle_workspace.bytes);
        line("branch", branch.bytes);
        line("logits", logits.bytes);
        line("logits_backed", logits.mapped_bytes());
        line("position", position.bytes);
        line("router", router.bytes);
        line("indices", indices.bytes);
        line("route_weights", weights.bytes);
        line("scores", scores.bytes);
        line("scores_backed", scores.mapped_bytes());
        line("scores_backed_rows", scores_backed_rows);
        line("top", top.bytes);
        line("scratch", scratch.bytes);
        line("routing", routing.bytes);
        line("tokens", tokens.bytes);
        line("streams", streams.bytes);
        line("streams_backed", streams.mapped_bytes());
        line("words", words.bytes);
        line("drafter", memory.drafter_bytes);
        const auto experts = delivery ? delivery->memory() : memory.experts;
        line("expert_cache", experts.cache_bytes);
        line("expert_banks", experts.bank_bytes);
        line("expert_metadata", experts.metadata_bytes);
        line("graphs_modules", graph_bytes_measured);
        line("expert_pinned_host", experts.pinned_bytes);
        const auto count = [&](const char* name, std::uint64_t value) {
            std::fprintf(stderr, "vram %s %s_count %llu\n", tag, name,
                         static_cast<unsigned long long>(value));
        };
        count("expert_cache", experts.cache_slots);
        count("expert_banks", experts.banks);
        count("expert_lent", experts.lent_slots);
        line("keep_free", keep_free_bytes);
        line("free", free);
        line("total", total);
    }

    // Before a wide streamed call of layer `state` of `seq` whose first query is at
    // `first_position`: the staging copy holds the layer's rows [0, first_position), copied from
    // the host copy. store() then writes the call's rows into the staging copy as well.
    void ensure_stage(const Sequence& seq, int state, int first_position) {
        if (stage_seq != &seq || stage_state != state) {
            stage_seq   = &seq;
            stage_state = state;
            stage_end   = 0;
        }
        const std::uint32_t first = static_cast<std::uint32_t>(first_position);
        if (stage_end < first) {
            const std::size_t row = row_bytes(state);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<unsigned char*>(stream_stage.p) +
                                           std::size_t(stage_end) * row,
                                       host_layer(seq, state) + std::size_t(stage_end) * row,
                                       std::size_t(first - stage_end) * row,
                                       cudaMemcpyHostToDevice, stream));
            stage_end = first;
        }
    }

    // `at`: the device cell with the rows' first position, one a part; `limit`: the longest context
    // after them.
    void mixer(const Layer& l, Parts parts, const B* x, B* y, B* tmp, int n, const int* at,
               int limit) {
        // Each sequence's rows advance its own state. One sequence's are the call's n, which may be
        // a chunk of its part.
        const auto each = [&](auto&& advance) {
            if (parts.size() == 1) { return advance(parts.front(), 0, n, at); }
            for (std::size_t i = 0; i < parts.size(); ++i) {
                advance(parts[i], parts[i].first, parts[i].n, at + i);
            }
        };
        std::array<kernels::Projection, kernels::projection_parts> matrices;
        int count    = 0;
        auto project = [&](const Matrix& w, int dim) {
            B* out = tmp;
            tmp += (dim * n + 15) / 16 * 16; // the kernels load 16 bytes at once
            matrices[count++] = {w, out, dim, false};
            return out;
        };
        const auto run_projections = [&] {
            linears(std::span(std::as_const(matrices)).first(count), x, hidden, n);
        };
        if (l.kind == 'M') {
            kernels::Delta d{project(l.q, 3072),
                             project(l.k, 9216),
                             project(l.v, 4608),
                             project(l.beta, 72),
                             project(l.decay, 24),
                             project(l.gate, 1536),
                             tmp};
            run_projections();
            read_ahead({{l.out, hidden, 1536}, {l.up, width}, {l.down, hidden, width}});
            each([&](const Part& part, int row, int m, const int*) {
                auto* state = reinterpret_cast<float*>(
                    static_cast<std::byte*>(part.sequence->recurrence.p) + l.state * state_stride);
                auto* conv = reinterpret_cast<B*>(state + kernels::state_values);
                kernels::Trail kept;
                if (part.trail.p) {
                    kept = {part.trail.p + l.state * state_stride, part.trail.stride};
                }
                const kernels::Delta rows{
                    d.q + row * 3072,   d.k + row * 9216,    d.v + row * 4608,  d.beta + row * 72,
                    d.decay + row * 24, d.gate + row * 1536, d.out + row * 1536};
                kernels::delta(l, rows, conv, state, d.out + n * heads * value, m, kept, stream);
            });
            linear(l.out, d.out, y, hidden, 1536, n);
            return;
        }
        kernels::Attention a{};
        a.form                = form(l.state);
        a.round_kv            = !model.mtp || &l != &model.mtp->layer;
        a.stream_compact      = compact_stream_rows;
        const bool indexed = options.max_context > index_top,
                   selects = indexed && limit > index_top;
        a.q                = project(l.q, 4096);
        a.k                = project(l.k, 256);
        a.v                = project(l.v, 256);
        if (indexed) { a.idx_k = project(l.idx_k, 128); }
        if (selects) { a.idx_weight = project(l.idx_w, 4); }
        run_projections();
        read_ahead({{l.out, hidden, 4096}, {l.up, width}, {l.down, hidden, width}});
        if (indexed) {
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        }
        if (selects) {
            kernels::norm(x, l.idx_norm, l.idx_bias, y, hidden, n, stream);
            a.idx_q = tmp;
            tmp += 512 * n;
            linear(l.idx_q, y, a.idx_q, 512, hidden, n);
        }
        a.out    = tmp;
        const bool narrow_scores = n <= kLendNarrowTokens;
        a.scores = static_cast<unsigned*>(narrow_scores ? scores.p : scores_wide.p);
        a.top    = static_cast<int*>(narrow_scores ? top.p : top_wide.p);
        tmp += 4096 * n;
        // The partial results of a few tokens; a wide call leaves none.
        auto* results =
            reinterpret_cast<float*>((reinterpret_cast<std::uintptr_t>(tmp) + 15) / 16 * 16);
        const bool streamed_layer = streamed_state(l.state);
        each([&](const Part& part, int row, int m, const int* at) {
            kernels::Attention rows = a;
            rows.q += row * 4096, rows.k += row * 256, rows.v += row * 256, rows.out += row * 4096;
            if (indexed) { rows.idx_k += row * 128; }
            if (selects) { rows.idx_weight += row * 4, rows.idx_q += row * 512; }
            const int pass_rows = legacy_index_rows ? legacy_index_rows_count
                                                    : kernels::index_rows(limit, m);
            void* cache = layer_cache(*part.sequence, l.state);
            bool copy_wide_host   = false;
            int wide_first = 0;
            if (streamed_layer) {
                auto& s              = *part.sequence;
                rows.index_codes     = index_codes(s, l.state);
                rows.index_scales    = index_scales(s, l.state);
                rows.stream_ring     = ring_layer(s, l.state);
                rows.stream_ring_tag = ring_tag_layer(s, l.state);
                rows.stream_ring_slots = stream_positions;
                rows.stream_gather   = static_cast<unsigned char*>(stream_gather.p);
                if (m <= int(kStreamNarrowTokens)) {
                    rows.stream_staged = false;
                    rows.stream_stage  = nullptr;
                    // A narrow pass may overwrite rows the wide staging copy still holds; drop
                    // it so the next wide pass re-copies the history from the host rows.
                    if (stage_seq == &s) {
                        stage_seq   = nullptr;
                        stage_state = -1;
                        stage_end   = 0;
                    }
                } else {
                    const int first_position = limit - m;
                    ensure_stage(s, l.state, first_position);
                    rows.stream_staged = true;
                    rows.stream_stage  = static_cast<unsigned char*>(stream_stage.p);
                    stage_end = std::max(stage_end, static_cast<std::uint32_t>(limit));
                    if (wide_stage_direct) {
                        // store writes the call's rows into the staging copy itself (device
                        // memory), stream_import reads them from there, and one bulk D2H copy
                        // refreshes the host copy after attention.
                        cache          = stream_stage.p;
                        copy_wide_host = true;
                        wide_first     = first_position;
                    }
                }
            }
            kernels::attend(rows, cache, at, limit, pass_rows, results, m, stream);
            if (copy_wide_host) {
                auto& s        = *part.sequence;
                const std::size_t row = row_bytes(l.state);
                CUDA_CHECK(cudaMemcpyAsync(
                    host_layer(s, l.state) + std::size_t(wide_first) * row,
                    static_cast<const unsigned char*>(stream_stage.p) +
                        std::size_t(wide_first) * row,
                    std::size_t(m) * row, cudaMemcpyDeviceToHost, stream));
            }
        });
        linear(l.out, a.out, y, hidden, 4096, n);
    }

    // A call whose pairs run one by one, in two stages around the transfer of missing experts.
    static bool narrow(int n) { return n * selected < kernels::grouped_pairs; }

    void route(const Layer& l, const B* in, B* down, int n) {
        auto* ids  = static_cast<int*>(indices.p);
        auto* gate = static_cast<float*>(router.p);
        linears(std::array<kernels::Projection, 2>{{{l.router, gate, experts, true},
                                                    {l.compress, down, latent, false}}},
                in, hidden, n);
        kernels::route(gate, l.bias, ids, static_cast<float*>(weights.p), n, stream);
        if (delivery) {
            const ExpertDelivery::Input input{down, CpuExperts::input_bytes(n)};
            call = delivery->begin(l.bank, ids, n * selected, stream,
                                   cpu_experts && narrow(n)
                                       ? std::span(&input, 1)
                                       : std::span<const ExpertDelivery::Input>(),
                                   std::uint32_t(current_kind));
        }
    }

    void feed_forward(const Layer& l, const B* x, B* y, B* tmp, int n) {
        int dim = l.kind == '-' ? 12288 : width;
        linear(l.up, x, tmp, dim, hidden, n);
        kernels::activate(tmp, n * dim, stream);
        linear(l.down, tmp, y, hidden, dim, n);
    }

    // The routed experts after route(): `sum` takes their latent sum.
    void routed_experts(const Layer& l, const B* down, B* sum, B* routed, B* tmp, int n) {
        const auto table  = delivery ? delivery->tables(l.bank) : nullptr;
        const auto* share = static_cast<const float*>(weights.p);
        B* products       = tmp + n * selected * width;
        const auto sync = [&](std::uint64_t* ns) {
            if (phase_timing && (trace != nullptr || timing_calls_enabled)) {
                phase_acc[current_kind % kPhaseKinds].sync_ms += double(ns ? *ns : 0) / 1e6;
            }
        };
        if (delivery && narrow(n)) {
            // The experts at hand run while the others arrive or the CPU computes them.
            const auto stage = [&](const int* ids) {
                kernels::narrow_experts(l, table, ids, down, tmp, products, n, stream);
            };
            phase_mark(kExpertBegin);
            stage(call.cached_ids);
            phase_mark(kWaitBegin);
            std::uint64_t sync_ns = 0;
            delivery->await(stream, phase_timing ? &sync_ns : nullptr);
            sync(&sync_ns);
            phase_mark(kWaitEnd);
            stage(call.missing_ids);
            if (call.cpu) {
                kernels::take_rows(call.products, products, call.cached_ids, call.missing_ids,
                                   call.cpu, n, stream);
            }
            kernels::combine(l, products, share, sum, n, stream);
            phase_mark(kExpertEnd);
        } else {
            phase_mark(kExpertBegin);
            phase_mark(kWaitBegin);
            std::uint64_t sync_ns = 0;
            if (delivery) { delivery->await(stream, phase_timing ? &sync_ns : nullptr); }
            sync(&sync_ns);
            phase_mark(kWaitEnd);
            kernels::moe(l, table, static_cast<int*>(indices.p), share, down, tmp, products, sum,
                         routing.p, n, stream);
            phase_mark(kExpertEnd);
        }
        linear(l.expand, sum, routed, hidden, latent, n);
    }

    // The routed branch of a narrow call, from its input `routed`: on the side stream, beside the
    // layer's mixer and shared MLP, until join(). Both read the layer's input and neither reads the
    // other. Its buffers lie at the end of `scratch`, past what the others take of a narrow call.
    void fork_experts(const Layer& l, B* routed, int n) {
        B* end  = reinterpret_cast<B*>(active_scratch) + active_scratch_bytes / sizeof(B) / 16 * 16;
        B* tmp  = end - n * selected * (width + latent);
        B* sum  = tmp - n * latent;
        B* down = sum - n * latent;
        CUDA_CHECK(cudaEventRecord(forked.event, stream));
        CUDA_CHECK(cudaStreamWaitEvent(side.stream, forked.event, 0));
        std::swap(stream, side.stream);
        route(l, routed, down, n);
        routed_experts(l, down, sum, routed, tmp, n);
        std::swap(stream, side.stream);
    }

    void join_experts() {
        CUDA_CHECK(cudaEventRecord(joined.event, side.stream));
        CUDA_CHECK(cudaStreamWaitEvent(stream, joined.event, 0));
    }

    // Their projections must not take cuBLAS, whose handle runs on one stream.
    bool forks(int n) const { return side.stream && n <= kernels::projection_tokens; }

    // Only the MTP block's keys, values and index keys survive a target pass.
    // The target token at p pairs with the previous hidden state in cell p-1.
    void advance_draft(Sequence& seq, const int* ids, const int* at, B* current, B* tmp, int n,
                       bool image) {
        auto& d     = *model.mtp;
        auto& l     = d.layer;
        auto* prior = last_hidden(seq);
        kernels::draft_input(image ? nullptr : ids, image ? image_input.p : model.embedding, prior,
                             current, d.norm_e, d.norm_h, tmp, n, stream);
        CUDA_CHECK(cudaMemcpyAsync(prior, current + (n - 1) * hidden, hidden * sizeof(B),
                                   cudaMemcpyDeviceToDevice, stream));
        B* projected = tmp + 2 * n * hidden;
        linear(d.linear, tmp, projected, hidden, 2 * hidden, n);
        kernels::residual_norm(projected, nullptr, nullptr, l.mixer.norm, nullptr, tmp, n, stream);
        kernels::Attention a{};
        a.form           = KvForm::Bf16;
        a.round_kv       = false;
        a.stream_compact = compact_stream_rows;
        a.k              = projected;
        a.v      = a.k + n * 256;
        linear(l.k, tmp, a.k, 256, hidden, n);
        linear(l.v, tmp, a.v, 256, hidden, n);
        if (options.max_context > index_top) {
            a.idx_k = a.v + n * 256;
            linear(l.idx_k, tmp, a.idx_k, 128, hidden, n);
            kernels::norm(a.idx_k, l.idx_k_norm, l.idx_k_bias, a.idx_k, 128, n, stream);
        }
        if (streamed_state(l.state)) {
            a.index_codes     = index_codes(seq, l.state);
            a.index_scales    = index_scales(seq, l.state);
            a.stream_ring     = ring_layer(seq, l.state);
            a.stream_ring_tag = ring_tag_layer(seq, l.state);
            a.stream_ring_slots = stream_positions;
        }
        kernels::draft_cache(a, layer_cache(seq, l.state), at, n, stream);
    }

    // Draft step j of `seq`, whose position is in cell j; `limit` is the context after it.
    void draft_step(Sequence& seq, int j, int limit) {
        PhaseTrace* const saved_trace = trace;
        if (phase_timing && capture_trace != nullptr) {
            trace = capture_trace;
            trace_slot = 0;
            trace_dense = forks(1);
        }
        const auto& d    = *model.mtp;
        const auto& l    = d.layer;
        active_scratch   = static_cast<std::byte*>(scratch.p);
        active_scratch_bytes = scratch.bytes;
        B* x             = static_cast<B*>(scratch.p);
        B* y            = x + hidden;
        B* routed       = y + hidden;
        B* sum          = routed + hidden;
        B* down         = sum + hidden;
        B* tmp          = down + latent;
        const int* at   = static_cast<int*>(position.p) + j;
        auto* ids       = static_cast<int*>(draft_ids.p);
        auto* state     = static_cast<B*>(draft_state.p);
        const Part part = {&seq, 0, 1, {}};
        kernels::draft_input(ids + j, model.embedding, j ? state : last_hidden(seq), nullptr,
                             d.norm_e, d.norm_h, tmp, 1, stream);
        linear(d.linear, tmp, sum, hidden, 2 * hidden, 1);
        kernels::residual_norm(sum, nullptr, nullptr, l.pre_norm, nullptr, routed, 1, stream);
        const bool forked = forks(1);
        if (forked) {
            fork_experts(l, routed, 1);
            if (trace != nullptr && trace_dense) { phase_mark(kDenseBegin); }
        } else {
            route(l, routed, down, 1);
        }
        kernels::residual_norm(sum, nullptr, nullptr, l.mixer.norm, nullptr, x, 1, stream);
        mixer(l, Parts(&part, 1), x, y, tmp, 1, at, limit);
        kernels::residual_norm(sum, y, nullptr, l.ffn.norm, sum, x, 1, stream);
        feed_forward(l, x, y, tmp, 1);
        if (forked) {
            if (trace != nullptr && trace_dense) { phase_mark(kDenseEnd); }
            join_experts();
        } else {
            routed_experts(l, down, x, routed, tmp, 1);
        }
        kernels::residual_norm(sum, y, routed, d.norm, nullptr, state, 1, stream);
        Tensor head(logits.p, DType::BF16, {vocab, 1});
        if (d.head) {
            auto scope = head_space->scope();
            ops::linear(Tensor(state, DType::BF16, {hidden, 1}), *d.head, head,
                        ops::LinearPolicy::AllowA8, *head_space, stream);
        } else {
            linear(model.head, state, logits.p, vocab, hidden, 1);
        }
        Tensor token(ids + j + 1, DType::I32, {1}),
            logprob(static_cast<float*>(draft_probs.p) + j, DType::FP32, {1});
        auto scope = head_space->scope();
        ops::argmax_logprobs(head, nullptr, vocab, token, logprob, *head_space, stream);
        if (phase_timing && capture_trace != nullptr) {
            trace = saved_trace;
            trace_dense = false;
        }
    }

    void propose(std::uint32_t slot, int anchor, int steps, int* result, float* confidence) {
        auto& seq = sequences.at(slot);
        prepare_buffers(false);
        ensure_stream_reach(seq, seq.position + std::uint32_t(steps) + 1U, false);
        ensure_logit_reach(1);
        lend_grow_backing();
        if (stream_grow && seq.position + std::uint32_t(steps) + 1U > stream_positions) {
            ensure_gather();
        }
        ensure_scores_rows(1);
        std::array<int, kSpanChunks> at{};
        for (int j = 0; j < steps; ++j) { at[j] = int(seq.position) - 1 + j; }
        auto* ids = static_cast<int*>(draft_ids.p);
        CUDA_CHECK(cudaMemcpyAsync(ids, &anchor, sizeof(int), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(
            cudaMemcpyAsync(position.p, at.data(), sizeof(at), cudaMemcpyHostToDevice, stream));
        for (int j = 0; j < steps; ++j) {
            if (slot == 0 && std::size_t(j) < draft_graphs.size()) {
                if (phase_timing && timing_calls_enabled &&
                    std::size_t(j) < draft_traces.size() && draft_traces[j]) {
                    auto& t  = *draft_traces[j];
                    auto& st = draft_samples[j];
                    if (st.pending) { drain_graph_sample(&t, st, true, true); }
                    CUDA_CHECK(cudaEventRecord(t.total_begin, stream));
                    draft_graphs[j].launch(stream);
                    CUDA_CHECK(cudaEventRecord(t.total_end, stream));
                    phase_acc[kPhaseDraft].launches += 1;
                    st.launches += 1;
                    st.pending = true;
                    st.kind    = kPhaseDraft;
                } else {
                    draft_graphs[j].launch(stream);
                }
            } else {
                draft_step(seq, j, at[j] + 1);
            }
        }
        // A copy to pageable memory waits for the stream inside the driver, with the driver's lock:
        // the expert service, whose copies the graphs wait for, could then create no event.
        auto* token = static_cast<int*>(drafted->data());
        auto* log   = static_cast<float*>(drafted->data()) + options.mtp_tokens;
        CUDA_CHECK(
            cudaMemcpyAsync(token, ids + 1, sizeof(int) * steps, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(log, draft_probs.p, sizeof(float) * steps,
                                   cudaMemcpyDeviceToHost, stream));
        if (phase_timing && timing_calls_enabled) {
            const auto started = std::chrono::steady_clock::now();
            CUDA_CHECK(ninfer::wait_for_stream(stream));
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - started)
                                  .count();
            phase_acc[current_kind % kPhaseKinds].sync_ms += ms;
        } else {
            CUDA_CHECK(ninfer::wait_for_stream(stream));
        }
        std::copy_n(token, steps, result);
        std::transform(log, log + steps, confidence, [](float p) { return std::exp(p); });
    }

    // `n` tokens that end at position `limit`; the last `rows` of them leave logits from `first`.
    // Images arrive one chunk at a time (inject()).
    void run(Parts parts, int n, int limit, int rows, int first) {
        ensure_run_stream_reach(parts, limit, n > int(kStreamNarrowTokens));
        ensure_logit_reach(first + rows);
        if (n <= int(kStreamNarrowTokens)) { lend_grow_backing(); }
        if (n <= int(kStreamNarrowTokens) && limit > int(stream_positions)) { ensure_gather(); }
        if (n <= int(kLendNarrowTokens)) {
            int score_rows = 0;
            for (const Part& part : parts) { score_rows = std::max(score_rows, part.n); }
            ensure_scores_rows(score_rows);
        }
        const int chunk = std::min(n, int(options.prefill_chunk));
        const bool forked = forks(n);
        std::uint64_t trace_chunks = 1;
        PhaseTrace* trace_for_call = nullptr;
        if (phase_timing) {
            if (capture_trace != nullptr) {
                trace_for_call = capture_trace;
            } else if (timing_calls_enabled) {
                trace_chunks   = std::uint64_t((n + chunk - 1) / chunk);
                trace_for_call = acquire_eager_trace();
                if (trace_for_call) {
                    CUDA_CHECK(cudaEventRecord(trace_for_call->total_begin, stream));
                }
                phase_acc[current_kind % kPhaseKinds].launches += 1;
            }
        }
        PhaseTrace* const saved_trace = trace;
        trace     = trace_for_call;
        trace_slot = 0;
        trace_dense = forked;
        auto* residual  = static_cast<float*>(streams.p);
        auto* ids       = static_cast<int*>(tokens.p);
        auto* at        = static_cast<int*>(position.p);
        DeviceBuffer& space = n <= kLendNarrowTokens ? scratch : scratch_wide;
        active_scratch       = static_cast<std::byte*>(space.p);
        active_scratch_bytes = space.bytes;
        auto* x         = static_cast<B*>(space.p);
        B* y            = x + chunk * hidden;
        B* routed       = y + chunk * hidden;
        B* down         = routed + chunk * hidden;
        B* tmp          = down + chunk * latent;
        const PromptSpan span_layout{span_tokens};
        const bool unified_streams = stream_grow;
        const bool split_prompt =
            !unified_streams && span_layout.split(static_cast<std::uint32_t>(n));
        if (unified_streams) {
            ensure_stream_rows(n);
            kernels::embed(ids, model.embedding, residual, n, stream);
        } else if (split_prompt) {
            const std::uint32_t extra = span_layout.extra_tokens(static_cast<std::uint32_t>(n));
            ensure_extra_streams(int(extra));
            kernels::embed(ids, model.embedding, residual, int(span_tokens), stream);
            kernels::embed(ids + span_tokens, model.embedding,
                           static_cast<float*>(extra_streams.p), int(extra), stream);
        } else {
            kernels::embed(ids, model.embedding, residual, n, stream);
        }
        float* const residual_hi = static_cast<float*>(extra_streams.p);
        const auto chunk_residual = [&](int row) -> float* {
            if (unified_streams) { return residual + std::int64_t(row) * 3 * hidden; }
            const auto slot = span_layout.locate(static_cast<std::uint64_t>(row));
            if (!split_prompt || !slot.extra) {
                return residual + std::int64_t(slot.extra ? 0 : slot.row) * 3 * hidden;
            }
            return residual_hi + std::int64_t(slot.row) * 3 * hidden;
        };
        const bool image = model.vision && parts.size() == 1 && n == chunk &&
                           inject(*parts.front().sequence, n, residual);
        if (image && model.mtp) {
            kernels::save_embeddings(residual, static_cast<B*>(image_input.p), n, stream);
        }
        // Beside the forked experts a verification's kernels leave the memory nothing to read ahead
        // with: two drafts on an RTX PRO 6000 ran 202 tok/s with it and 206 without.
        reads_ahead      = ahead && n <= (forked ? 1 : ahead->columns());
        const auto layer = [&](const Layer& l, float* residual, const int* at, int n, int limit) {
            if (l.kind == 'M') {
                read_ahead({{l.q, 3072}, {l.k, 9216}, {l.v, 4608}, {l.gate, 1536}});
            } else if (l.kind != '-') {
                read_ahead({{l.q, 4096}, {l.k, 256}, {l.v, 256}});
            }
            if (l.bank < 0 && trace != nullptr && trace_dense) { phase_mark(kDenseBegin); }
            if (l.bank >= 0) {
                // Both readers see the same pre-mixer residual. Overlap the expert
                // transfer with the mixer and the shared MLP.
                kernels::read(residual, l.shortcut, l.pre_norm, routed, n, stream);
                if (forked) {
                    fork_experts(l, routed, n);
                    if (trace != nullptr && trace_dense) { phase_mark(kDenseBegin); }
                } else {
                    route(l, routed, down, n);
                }
            }
            if (l.kind != '-') {
                kernels::read(residual, l.mixer.read, l.mixer.norm, x, n, stream);
                mixer(l, parts, x, y, tmp, n, at, limit);
                kernels::write(residual, l.mixer, y, nullptr, n, stream);
                if (l.bank < 0) {
                    if (trace != nullptr && trace_dense) { phase_mark(kDenseEnd); }
                    return;
                }
            }
            kernels::read(residual, l.ffn.read, l.ffn.norm, x, n, stream);
            feed_forward(l, x, y, tmp, n);
            if (l.bank >= 0) {
                if (forked) {
                    if (trace != nullptr && trace_dense) { phase_mark(kDenseEnd); }
                    join_experts();
                } else {
                    routed_experts(l, down, x, routed, tmp, n);
                }
            }
            kernels::write(residual, l.ffn, y, l.bank >= 0 ? routed : nullptr, n, stream);
            if (l.bank < 0 && trace != nullptr && trace_dense) { phase_mark(kDenseEnd); }
        };
        keeps_decoded = model.encoded && n > chunk;
        int layer_index = 0;
        for (const Layer& l : model.layers) {
            decoded.clear();
            decoded_end = 0;
            for (int row = 0; row < n; row += chunk) {
                const int m = std::min(chunk, n - row);
                if (trace != nullptr) {
                    const int chunk_index = row / chunk;
                    trace_slot = int((std::size_t(layer_index) * std::size_t(trace->chunks) +
                                      std::size_t(chunk_index)) *
                                     kPhaseMarks);
                }
                layer(l, chunk_residual(row), at + row / chunk, m, limit - n + row + m);
            }
            ++layer_index;
        }
        keeps_decoded = false;
        for (int row = 0; row < n; row += chunk) {
            const int m = std::min(chunk, n - row), kept = row + m == n ? rows : 0;
            const int outputs = model.mtp ? m : kept;
            if (!outputs) { continue; }
            float* const res_chunk = chunk_residual(row);
            kernels::read(res_chunk + std::int64_t(m - outputs) * 3 * hidden, model.readout,
                          model.norm, x, outputs, stream);
            if (model.mtp) {
                for (std::size_t i = 0; i < parts.size(); ++i) {
                    const Part& part = parts[i];
                    const int from = part.first, count = parts.size() == 1 ? m : part.n;
                    if (part.trail.p && count > 1) {
                        CUDA_CHECK(cudaMemcpy2DAsync(part.trail.p + model.recurrent * state_stride,
                                                     part.trail.stride, x + from * hidden,
                                                     hidden * sizeof(B), hidden * sizeof(B),
                                                     count - 1, cudaMemcpyDeviceToDevice, stream));
                    }
                    advance_draft(*part.sequence, ids + row + from, at + row / chunk + i,
                                  x + from * hidden, tmp, count, image);
                }
            }
            if (kept) {
                linear(model.head, x + (outputs - kept) * hidden,
                       static_cast<B*>(logits.p) + first * vocab, vocab, hidden, kept);
            }
        }
        if (reads_ahead) { ahead->join(stream); }
        reads_ahead = false;
        if (phase_timing) {
            if (trace_for_call != nullptr && capture_trace == nullptr) {
                CUDA_CHECK(cudaEventRecord(trace_for_call->total_end, stream));
                pending_eager.push_back({trace_for_call, current_kind, trace_chunks, forked});
            }
            trace = saved_trace;
            trace_dense = false;
        }
        if (vram_report && !suppress_stream_grow) {
            std::uint32_t index = 0;
            for (const auto& s : sequences) {
                index = std::max(index, s.stream_backed_target);
            }
            if (!vram_report_after_run || index != reported_index ||
                stage_backed_target != reported_stage ||
                streams_backed_rows != reported_streams ||
                extra_streams.bytes != reported_extra) {
                vram_report_after_run = true;
                reported_index        = index;
                reported_stage        = stage_backed_target;
                reported_streams      = streams_backed_rows;
                reported_extra        = extra_streams.bytes;
                print_vram_report("afterrun");
            }
        }
    }

    // A first prompt would load the prompt's kernels, cuBLAS's among them, as it reaches them:
    // about 0.15 s. With host or disk experts only the products run here, not the experts'
    // transfer.
    void load_prompt_kernels() {
        const int n = int(std::min(options.prefill_chunk, options.max_context - 1));
        if (!delivery) {
            const int from = std::min(int(options.max_context) - n, 2 * index_top);
            CUDA_CHECK(cudaMemsetAsync(tokens.p, 0, n * sizeof(int), stream));
            CUDA_CHECK(
                cudaMemcpyAsync(position.p, &from, sizeof(int), cudaMemcpyHostToDevice, stream));
            run(std::array{Part{&sequences.front(), 0, n, {}}}, n, from + n, 1, 0);
        } else {
            DeviceBuffer& space = n <= kLendNarrowTokens ? scratch : scratch_wide;
            CUDA_CHECK(cudaMemsetAsync(space.p, 0, n * hidden * sizeof(B), stream));
            auto* x = static_cast<B*>(space.p);
            linear(model.layers.front().up ? model.layers.front().up : model.head, x,
                   x + n * hidden, latent, hidden, n);
        }
    }

    // The trail a verification of `slot` writes.
    kernels::Trail trail(std::uint32_t slot) {
        auto& s = sequences.at(slot);
        if (replays) { return {}; }
        return {static_cast<std::byte*>(s.trail.p), s.recurrence.bytes};
    }

    void step(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t first = 0,
              bool verifies = false) {
        auto& seq = sequences.at(slot);
        if (input.size() > options.prefill_chunk && input.size() <= prompt_span_tokens &&
            seq.next_image < seq.items.size()) {
            for (; input.size() > options.prefill_chunk;
                 input = input.subspan(options.prefill_chunk)) {
                step(slot, input.first(options.prefill_chunk), 0);
            }
        }
        if (input.empty() || input.size() > prompt_span_tokens ||
            rows > (input.size() - 1) % options.prefill_chunk + 1 || first + rows > kMaxLogitRows ||
            input.size() > options.max_context - seq.position ||
            std::any_of(input.begin(), input.end(), [](int id) { return id < 0 || id >= vocab; })) {
            throw std::invalid_argument("Invalid Mistral 5 token, context or logit range");
        }
        prepare_buffers(int(input.size()) > kLendNarrowTokens ||
                        seq.next_image < seq.items.size());
        ensure_stream_reach(seq, seq.position + std::uint32_t(input.size()), false);
        ensure_logit_reach(int(first + rows));
        ensure_stream_rows(int(input.size()));
        if (input.size() <= std::size_t(kStreamNarrowTokens) &&
            seq.next_image >= seq.items.size()) {
            lend_grow_backing();
            if (seq.position + std::uint32_t(input.size()) > stream_positions) {
                ensure_gather();
            }
        }
        if (input.size() <= std::size_t(kLendNarrowTokens)) {
            ensure_scores_rows(int(input.size()));
        }
        CUDA_CHECK(cudaMemcpyAsync(tokens.p, input.data(), input.size_bytes(),
                                   cudaMemcpyHostToDevice, stream));
        std::array<int, kSpanChunks> at{};
        for (std::uint32_t i = 0; i < kSpanChunks; ++i) {
            at[i] = int(seq.position + i * options.prefill_chunk);
        }
        CUDA_CHECK(
            cudaMemcpyAsync(position.p, at.data(), sizeof(at), cudaMemcpyHostToDevice, stream));
        const int n = int(input.size());
        if (slot == 0 && !first && rows == input.size() && input.size() <= graphs.size() &&
            (n == 1 || verifies) && seq.next_image == seq.items.size()) {
            const int kind = verifies ? kPhaseVerify
                                      : (current_kind == kPhasePrompt ? kPhasePrompt : kPhaseDecode);
            if (phase_timing && timing_calls_enabled && std::size_t(n - 1) < graph_traces.size() &&
                graph_traces[n - 1]) {
                auto& t  = *graph_traces[n - 1];
                auto& st = graph_samples[n - 1];
                if (st.pending) { drain_graph_sample(&t, st, false, true); }
                CUDA_CHECK(cudaEventRecord(t.total_begin, stream));
                graphs[n - 1].launch(stream);
                CUDA_CHECK(cudaEventRecord(t.total_end, stream));
                phase_acc[kind % kPhaseKinds].launches += 1;
                st.launches += 1;
                if (st.launches == 1 || st.launches % kPhaseSampleEvery == 0) {
                    st.pending = true;
                    st.kind    = kind;
                }
            } else {
                graphs[n - 1].launch(stream);
            }
        } else {
            run(std::array{Part{&seq, 0, n, verifies ? trail(slot) : kernels::Trail{}}}, n,
                int(seq.position) + n, int(rows), int(first));
        }
        seq.position += std::uint32_t(input.size());
    }

    // A few tokens of each of several sequences, all with their logits, in calls of up to
    // projection_tokens: the calls read the fixed weights once for their sequences.
    void together(Indices slots, Tokens input, Indices widths, bool verifies) {
        std::array<Part, kernels::projection_tokens> parts;
        std::array<int, kernels::projection_tokens> at{};
        static_assert(kernels::projection_tokens <= int(kSpanChunks));
        for (std::size_t i = 0, row = 0; i < slots.size();) {
            int n = 0, count = 0, limit = 0;
            const std::size_t first = i;
            for (; i < slots.size() && n + int(widths[i]) <= kernels::projection_tokens; ++i) {
                auto& s = sequences.at(slots[i]);
                if (s.next_image != s.items.size() ||
                    widths[i] > options.max_context - s.position) {
                    break;
                }
                at[count]      = int(s.position);
                parts[count++] = {&s, n, int(widths[i]),
                                  verifies ? trail(slots[i]) : kernels::Trail{}};
                n += int(widths[i]);
                limit = std::max(limit, int(s.position + widths[i]));
            }
            if (count < 2) { // the sequence alone, with its checks and graphs
                i = first + 1;
                step(slots[first], input.subspan(row, widths[first]), widths[first],
                     std::uint32_t(row), verifies);
                row += widths[first];
                continue;
            }
            const Tokens ids = input.subspan(row, n);
            if (row + n > kMaxLogitRows ||
                std::any_of(ids.begin(), ids.end(), [](int id) { return id < 0 || id >= vocab; })) {
                throw std::invalid_argument("Invalid Mistral 5 token or logit range");
            }
            prepare_buffers(n > kLendNarrowTokens);
            CUDA_CHECK(cudaMemcpyAsync(tokens.p, ids.data(), ids.size_bytes(),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(position.p, at.data(), count * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
            run(Parts(parts).first(count), n, limit, n, int(row));
            for (int j = 0; j < count; ++j) {
                parts[j].sequence->position += std::uint32_t(parts[j].n);
            }
            row += std::size_t(n);
        }
    }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst) { copy(src, dst, src.bytes); }

    void copy(const DeviceBuffer& src, DeviceBuffer& dst, std::size_t bytes, std::size_t from = 0) {
        CUDA_CHECK(cudaMemcpyAsync(dst.p, static_cast<const std::byte*>(src.p) + from, bytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }

    // Allocates a state buffer on first use. If the elastic expert cache has taken the free
    // memory, shrink it like the wide-buffer borrow does before giving up.
    void allocate_lazy(DeviceBuffer& buffer, std::size_t bytes, const char* what) {
        for (;;) {
            try {
                buffer = DeviceBuffer(bytes);
                return;
            } catch (const std::runtime_error&) {
                const std::uint64_t want = std::max<std::uint64_t>(bytes, 64ULL << 20);
                if (!delivery || delivery->shrink_cache(want) == 0) {
                    throw DeviceMemoryExhausted(std::string("Mistral 5: no device memory for ") +
                                                what);
                }
            }
        }
    }

    void ensure_checkpoint(Sequence& s) {
        if (s.checkpoint.p != nullptr) { return; }
        allocate_lazy(s.checkpoint, s.recurrence.bytes, "the sequence checkpoint");
        memory.kv_bytes += s.checkpoint.bytes;
        memory.kv_backed_bytes += s.checkpoint.bytes;
    }

    void ensure_branch() {
        if (branch.p != nullptr) { return; }
        allocate_lazy(branch, recurrent_bytes(), "the branched forward state");
        memory.workspace_bytes += branch.bytes;
    }

    void image(Sequence& seq, std::uint32_t at, bool saved, std::span<std::byte* const> pages,
               std::size_t page_bytes, bool load) {
        if (saved) { ensure_checkpoint(seq); }
        std::size_t off = 0;
        const auto page = [&](std::size_t bytes, auto&& copy) {
            while (bytes) {
                if (!page_bytes || off / page_bytes >= pages.size()) {
                    throw std::invalid_argument("Truncated Mistral 5 context image");
                }
                std::byte* host = pages[off / page_bytes] + off % page_bytes;
                const auto n    = std::min(bytes, page_bytes - off % page_bytes);
                copy(host, n);
                off += n;
                bytes -= n;
            }
        };
        auto transfer = [&](void* p, std::size_t bytes) {
            auto* data = static_cast<std::byte*>(p);
            page(bytes, [&](std::byte* host, std::size_t n) {
                if (load) {
                    CUDA_CHECK(cudaMemcpyAsync(data, host, n, cudaMemcpyHostToDevice, stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(host, data, n, cudaMemcpyDeviceToHost, stream));
                }
                data += n;
            });
        };
        transfer(saved ? seq.checkpoint.p : seq.recurrence.p, seq.recurrence.bytes);
        if (streamed()) {
            if (!load) { CUDA_CHECK(ninfer::wait_for_stream(stream)); }
            for (int i = 0; i < model.attention; ++i) {
                if (!streamed_state(i)) { continue; }
                auto* data = host_layer(seq, i);
                page(std::size_t(at) * row_bytes(i), [&](std::byte* host, std::size_t n) {
                    if (load) {
                        std::memcpy(data, host, n);
                    } else {
                        std::memcpy(host, data, n);
                    }
                    data += n;
                });
            }
            if (load) {
                for (int i = 0; i < model.attention; ++i) {
                    if (!streamed_state(i)) { continue; }
                    kernels::Attention a{};
                    a.form             = form(i);
                    a.stream_compact   = compact_stream_rows;
                    a.index_codes      = index_codes(seq, i);
                    a.index_scales     = index_scales(seq, i);
                    a.stream_ring      = ring_layer(seq, i);
                    a.stream_ring_tag  = ring_tag_layer(seq, i);
                    kernels::stream_rebuild(a, host_layer(seq, i), int(at), int(stream_positions),
                                            stream);
                }
                stage_state = -1;
                stage_end   = 0;
            }
        } else {
            for (int i = 0; i < model.attention; ++i) {
                transfer(layer_cache(seq, i), at * row_bytes(i));
            }
        }
    }
};

Executor::Executor(const Model& m, DeviceContext& device, Options options)
    : impl_(std::make_unique<Impl>(m, device, std::move(options))) {}

Executor::~Executor() = default;

const Options& Executor::options() const { return impl_->options; }

std::uint32_t Executor::prompt_step() const { return impl_->prepare_prompt_span(); }

Memory Executor::memory() const {
    auto out = impl_->memory;
    if (impl_->delivery) { out.experts = impl_->delivery->memory(); }
    return out;
}

cudaStream_t Executor::head_stream() const { return impl_->stream; }

void Executor::check_experts() const {
    if (impl_->delivery) { impl_->delivery->check(); }
}

ExpertDeliveryStats Executor::expert_stats() const {
    return impl_->delivery ? impl_->delivery->stats() : ExpertDeliveryStats{};
}

PhaseTimingStats Executor::phase_stats() {
    auto& p = *impl_;
    if (!p.phase_timing) { return {}; }
    p.drain_pending_eager(true);
    for (std::size_t i = 0; i < p.graph_traces.size(); ++i) {
        p.drain_graph_sample(p.graph_traces[i].get(), p.graph_samples[i], false, true);
    }
    for (std::size_t i = 0; i < p.draft_traces.size(); ++i) {
        p.drain_graph_sample(p.draft_traces[i].get(), p.draft_samples[i], true, true);
    }
    PhaseTimingStats out;
    for (int k = 0; k < kPhaseKinds; ++k) {
        const auto& acc = p.phase_acc[k];
        out.calls[k]    = acc.launches;
        if (acc.samples != 0) {
            const double scale = double(acc.launches) / double(acc.samples);
            out.gpu_seconds[k]    = acc.gpu_ms * scale / 1000.0;
            out.dense_seconds[k]  = acc.dense_ms * scale / 1000.0;
            out.wait_seconds[k]   = acc.wait_ms * scale / 1000.0;
            out.expert_seconds[k] = acc.expert_ms * scale / 1000.0;
        }
        out.sync_seconds[k] = acc.sync_ms / 1000.0;
    }
    if (p.delivery) {
        const auto stats = p.delivery->stats();
        for (int k = 0; k < kPhaseKinds; ++k) {
            out.copies_seconds[k] = double(stats.copy_event_ns[std::size_t(k)]) / 1e9;
        }
    }
    return out;
}

ExpertRouteCounts Executor::expert_totals() const {
    return impl_->delivery ? impl_->delivery->totals() : ExpertRouteCounts{};
}

std::string Executor::expert_cpu_description() const {
    return impl_->delivery ? impl_->delivery->cpu_description() : std::string{};
}

void Executor::warm_up() {
    auto& p = *impl_;
    p.load_prompt_kernels();
    for (std::uint32_t i = 0; i < options().sequences; ++i) { reset(i); }
    if (options().cuda_graphs) {
        CUDA_CHECK(ninfer::wait_for_stream(p.stream));
        std::size_t free_before_graphs = 0, total_before_graphs = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_before_graphs, &total_before_graphs));
        const auto record = [&](auto&& body) {
            DecodeGraphDefinition definition;
            definition.capture(p.stream, body);
            DecodeGraphExecutable out;
            out.instantiate(definition);
            out.upload(p.stream);
            return out;
        };
        auto& seq                = p.sequences.front();
        const int limit          = int(options().max_context);
        const auto drafts        = std::max(options().lookup_tokens, options().mtp_tokens);
        const std::uint32_t most = std::min(drafts + 1, Impl::kGraphTokens);
        if (p.phase_timing) {
            p.graph_traces.reserve(most);
            p.graph_samples.resize(most);
            for (std::uint32_t n = 1; n <= most; ++n) {
                p.graph_traces.push_back(make_phase_trace(int(p.model.layers.size()), 1));
                p.graph_samples[n - 1].has_dense = p.forks(int(n));
            }
            p.draft_traces.reserve(options().mtp_tokens);
            p.draft_samples.resize(options().mtp_tokens);
            for (std::uint32_t j = 0; j < options().mtp_tokens; ++j) {
                p.draft_traces.push_back(make_phase_trace(1, 1));
                p.draft_samples[j].has_dense = p.forks(1);
            }
        }
        p.suppress_stream_grow = true;
        for (std::uint32_t n = 1; n <= most; ++n) {
            const Impl::Part part{&seq, 0, int(n), n == 1 ? kernels::Trail{} : p.trail(0)};
            if (p.phase_timing) {
                p.current_kind  = n == 1 ? kPhaseDecode : kPhaseVerify;
                p.capture_trace = p.graph_traces[n - 1].get();
            }
            p.graphs.push_back(
                record([&] { p.run(Impl::Parts(&part, 1), int(n), limit, int(n), 0); }));
            p.capture_trace = nullptr;
        }
        for (std::uint32_t j = 0; j < options().mtp_tokens; ++j) {
            if (p.phase_timing) {
                p.current_kind  = kPhaseDraft;
                p.capture_trace = p.draft_traces[j].get();
            }
            p.draft_graphs.push_back(record([&] { p.draft_step(seq, int(j), limit); }));
            p.capture_trace = nullptr;
        }
        p.suppress_stream_grow = false;
        CUDA_CHECK(ninfer::wait_for_stream(p.stream));
        std::size_t free_after_graphs = 0, total_after_graphs = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_after_graphs, &total_after_graphs));
        if (free_before_graphs > free_after_graphs) {
            p.graph_bytes_measured = free_before_graphs - free_after_graphs;
        }
    }
    if (p.delivery) { p.delivery->prime(options().profile ? &*options().profile : nullptr); }
    if (p.phase_timing) {
        for (int i = 0; i < 2; ++i) {
            p.eager_traces.push_back(
                make_phase_trace(int(p.model.layers.size()), int(Impl::kSpanChunks)));
        }
        p.current_kind = kPhasePrompt;
        p.timing_calls_enabled = true;
    }
    p.print_vram_report("startup");
}

void Executor::set_media(std::uint32_t slot, const qwen3_5::PreparedPromptData& prompt) {
    auto& seq           = impl_->sequences.at(slot);
    seq.items           = prompt.vision_items;
    seq.payloads        = prompt.media_payloads;
    seq.next_image      = 0;
    seq.encoded         = false;
    seq.timed           = false;
    seq.prior_vision_ms = 0;
}

double Executor::vision_seconds(std::uint32_t slot) const {
    const auto& seq = impl_->sequences.at(slot);
    return seq.timed ? (seq.prior_vision_ms + seq.vision_timer->elapsed_ms()) / 1000.0 : 0.0;
}

void Executor::reset(std::uint32_t slot) {
    auto& s    = impl_->sequences.at(slot);
    s.position = 0;
    s.items.clear();
    s.payloads.clear();
    s.next_image = 0;
    if (impl_->stage_seq == &s) {
        impl_->stage_state = -1;
        impl_->stage_end   = 0;
    }
    CUDA_CHECK(cudaMemsetAsync(s.recurrence.p, 0, s.recurrence.bytes, head_stream()));
}

std::uint32_t Executor::position(std::uint32_t slot) const {
    return impl_->sequences.at(slot).position;
}

void Executor::forward(std::uint32_t slot, Tokens input, std::uint32_t rows, std::uint32_t) {
    impl_->current_kind = kPhasePrompt;
    impl_->step(slot, input, rows);
}

void Executor::score(std::uint32_t slot, Tokens input, std::size_t first, const LogitRows& take) {
    score_chunks(input, std::min(kMaxLogitRows, options().prefill_chunk), {&take, first},
                 [&](Tokens part, std::uint32_t rows) {
                     forward(slot, part, rows);
                     return rows ? logits(rows) : Tensor{};
                 });
}

void Executor::forward_branches(std::uint32_t slot, Tokens input, Indices lengths) {
    impl_->current_kind = kPhasePrompt;
    auto& s       = impl_->sequences.at(slot);
    const auto at = s.position;
    impl_->ensure_branch();
    impl_->copy(s.recurrence, impl_->branch);
    std::uint32_t row = 0;
    for (auto n : lengths) {
        impl_->step(slot, input.first(n), 1, row++);
        impl_->copy(impl_->branch, s.recurrence);
        s.position = at;
        input      = input.subspan(n);
    }
}

void Executor::forward_prompt_branches(std::uint32_t slot, Tokens prompt, Tokens input,
                                       Indices lengths) {
    forward(slot, prompt, 0);
    forward_branches(slot, input, lengths);
}

void Executor::forward_pieces(std::span<const Piece> pieces) {
    impl_->current_kind = kPhasePrompt;
    std::uint32_t row = 0;
    for (const auto& p : pieces) {
        impl_->step(p.sequence, p.tokens, p.logits ? 1 : 0, row);
        row += p.logits;
    }
}

void Executor::decode(Indices slots, Tokens input) {
    impl_->current_kind = kPhaseDecode;
    impl_->together(slots, input, std::vector<std::uint32_t>(slots.size(), 1), false);
}

Tensor Executor::logits(std::uint32_t rows) const {
    if (!rows || rows > kMaxLogitRows) {
        throw std::invalid_argument("Invalid Mistral 5 logit rows");
    }
    // Any caller that reads logits (sampling, argmax, structured-output warm-up, scoring) must
    // have its rows backed; SequenceCore's load_sampling_kernels() reads logits at construction
    // before any run()/step() call, which used to fault on the unmapped growable logits region.
    impl_->ensure_logit_reach(static_cast<int>(rows));
    return Tensor(impl_->logits.p, DType::BF16, {vocab, int(rows)});
}

void Executor::draft(Indices slots, Tokens anchors, std::uint32_t steps, std::span<int> drafts,
                     std::span<float> confidence) {
    impl_->current_kind = kPhaseDraft;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        impl_->propose(slots[i], anchors[i], int(steps), drafts.data() + i * steps,
                       confidence.data() + i * steps);
    }
}

void Executor::verify(Indices slots, Tokens input, Indices widths) {
    impl_->current_kind = kPhaseVerify;
    std::uint32_t first = 0;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto& s         = impl_->sequences.at(slots[i]);
        const auto part = input.subspan(first, widths[i]);
        s.proposed.assign(part.begin(), part.end());
        if (impl_->replays) { impl_->copy(s.recurrence, s.trail, s.recurrence.bytes); }
        first += widths[i];
    }
    impl_->together(slots, input, widths, true);
}

void Executor::commit(Indices slots, Indices kept) {
    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto& s = impl_->sequences.at(slots[i]);
        if (kept[i] < s.proposed.size()) {
            if (impl_->replays) {
                s.position -= std::uint32_t(s.proposed.size());
                impl_->copy(s.trail, s.recurrence, s.recurrence.bytes);
                if (kept[i]) { impl_->step(slots[i], Tokens(s.proposed).first(kept[i]), 0); }
            } else if (kept[i]) {
                s.position -= std::uint32_t(s.proposed.size()) - kept[i];
                impl_->copy(s.trail, s.recurrence, s.recurrence.bytes,
                            (kept[i] - 1) * s.recurrence.bytes);
            } else {
                throw std::logic_error("A Mistral 5 round keeps its first token");
            }
        }
        s.proposed.clear();
    }
}

void Executor::snapshot(std::uint32_t slot, Snapshot& at) {
    auto& s     = impl_->sequences.at(slot);
    at.position = s.position;
    impl_->ensure_checkpoint(s);
    impl_->copy(s.recurrence, s.checkpoint);
}

void Executor::restore(std::uint32_t slot, const Snapshot& at) {
    auto& s = impl_->sequences.at(slot);
    impl_->ensure_checkpoint(s);
    impl_->copy(s.checkpoint, s.recurrence);
    if (impl_->stage_seq == &s) {
        impl_->stage_seq   = nullptr;
        impl_->stage_state = -1;
        impl_->stage_end   = 0;
    }
    s.position = at.position;
}

std::uint64_t Executor::image_bytes(std::uint32_t at) const {
    return impl_->recurrent_bytes() + impl_->position_bytes() * at;
}

Snapshot Executor::save_image(std::uint32_t slot, const Snapshot* at,
                              std::span<std::byte* const> pages, std::size_t page_bytes,
                              std::size_t first) {
    if (first) { throw std::logic_error("A Mistral 5 image starts at its recurrent state"); }
    auto& s = impl_->sequences.at(slot);
    auto n  = at ? at->position : s.position;
    impl_->image(s, n, at != nullptr, pages, page_bytes, false);
    return {n};
}

void Executor::load_image(std::uint32_t slot, const Snapshot& at, std::span<std::byte* const> pages,
                          std::size_t page_bytes) {
    auto& s = impl_->sequences.at(slot);
    impl_->ensure_stream_reach(s, at.position, false);
    impl_->image(s, at.position, false, pages, page_bytes, true);
    s.position = at.position;
}

} // namespace ninfer::models::mistral5
