#include "runtime/engine/mistral5_core.h"

#include "core/cpu_spin_pool.h"
#include "core/startup.h"
#include "models/expert_profile.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/weight_values.h"

#include <set>
#include <string_view>

namespace ninfer::runtime {
namespace {

// The target layers' rows for a --kv-dtype (models/mistral5/kv_rows.h). The engine stores int8,
// mxfp8 and bf16p as the exact E4M3 rows and f16 as BF16 rows (engine.cpp).
models::mistral5::KvForm kv_form(KvCacheStorage storage) {
    using models::mistral5::KvForm;
    switch (storage) {
    case KvCacheStorage::BFloat16: return KvForm::Bf16;
    case KvCacheStorage::Fp8E4M3Row256: return KvForm::Exact;
    case KvCacheStorage::Fp8KeyNvfp4Value: return KvForm::K8v4;
    case KvCacheStorage::Nvfp4Group16: return KvForm::Nvfp4;
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64: return KvForm::Rk8v4;
    case KvCacheStorage::RotatedLloyd4KeyInt4Value: return KvForm::Rk4v4;
    case KvCacheStorage::RotatedInt4KeyInt4ValueE8: return KvForm::Rk4v4E8;
    case KvCacheStorage::RotatedE8RootKeyInt4Value: return KvForm::Rk2v4E8;
    default: break;
    }
    throw std::invalid_argument(
        "Mistral 5 Nano's attention reads the 2048 positions its index selects, one row each; "
        "sealed pages hold rows only as whole pages. Its rows: --kv-dtype fp8 (the default), "
        "bf16, f16, bf16p, int8, mxfp8, k8v4, nvfp4, rk8v4, rk4v4, rk4v4-e8 or rk2v4-e8");
}

} // namespace

bool is_mistral5_artifact(const std::filesystem::path& path) {
    if (path.extension() != ".ninfer") { return false; }
    try {
        return models::mistral5::is_mistral5(artifact::Reader(path));
    } catch (const std::exception&) { return false; }
}

ConstructedMistral5 construct_mistral5(const EngineOptions& options, DeviceContext& device) {
    using namespace models::mistral5;
    const auto start   = std::chrono::steady_clock::now();
    const auto& hybrid = options.hybrid_experts;
    const auto& spec   = options.speculative;
    const bool mtp     = spec.backend == SpeculativeBackend::Mtp;
    if (device.size() != 1 || options.tensor_parallel ||
        (options.enable_vision && options.vision_residency != VisionResidency::Auto &&
         options.vision_residency != VisionResidency::Resident) ||
        (!mtp && (spec.backend != SpeculativeBackend::None || spec.draft_tokens != 0)) ||
        (mtp && (spec.draft_tokens == 0 || spec.draft_tokens > 3)) ||
        spec.mtp_policy != MtpDraftPolicy::Fixed || spec.mtp_attention_window.value_or(0) ||
        (!mtp && spec.ngram_draft_tokens) || spec.ngram_archive_bytes || spec.draft_confidence ||
        spec.draft_experts || !spec.draft_model.empty() ||
        (!mtp && spec.proposal_head == ProposalHead::Optimized)) {
        throw std::invalid_argument(
            "Mistral 5 Nano runs on one GPU with context lookup or up to three MTP drafts");
    }
    const float floor = spec.draft_min_p.value_or(0.0F);
    if (!(floor >= 0.0F && floor <= 1.0F) || (!mtp && floor > 0.0F)) {
        throw std::invalid_argument(
            "Mistral 5 Nano requires --spec mtp for --draft-min-p in [0,1]");
    }
    if (mtp && spec.ngram_draft_tokens) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 Nano uses MTP. For copy proposals, use --lookup-ngram. "
                           "This model ignores --ngram-draft-tokens.");
    }
    if (!options.max_context || options.max_context > context || options.rope_yarn ||
        options.rope_yarn_factor > 1 || options.rope_scaling_factor > 1) {
        throw std::invalid_argument("Mistral 5 Nano uses NoPE with 1 to 1048576 positions");
    }
    const models::mistral5::KvForm form = kv_form(options.kv_cache);
    if (hybrid.mapped_misses || hybrid.tail_skip_rank || hybrid.prefill_buffers ||
        hybrid.adaptive_cache || hybrid.route_bias ||
        hybrid.experts_per_token.value_or(selected) != selected ||
        options.expert_placement == ExpertPlacement::Hot) {
        throw std::invalid_argument(
            "Mistral 5 Nano runs all ten routed experts of a token, without "
            "mapped misses, prefill buffers, an adaptive cache, a route "
            "bias or hot placement");
    }
    if (options.expert_residency == ExpertResidency::Device &&
        (hybrid.dma_share || hybrid.cpu_threads || !hybrid.record_profile.empty() ||
         !hybrid.routing_profile.empty() || !hybrid.cpu_cores.empty() ||
         !hybrid.service_cpus.empty())) {
        throw std::invalid_argument("Expert DMA shares, CPU threads, CPU cores, service CPUs and "
                                    "routing profiles require host or disk experts "
                                    "(--expert-residency host|disk)");
    }
    if (!hybrid.cpu_cores.empty()) {
        const std::vector<int> cpu_cores = parse_cpu_list(hybrid.cpu_cores);
        if (cpu_cores.empty()) {
            throw std::invalid_argument("--expert-cpu-cores takes a CPU list such as 1,2,6-20");
        }
        if (core_cpus_for(cpu_cores).empty()) {
            throw std::invalid_argument(
                "--expert-cpu-cores selects no physical core this process may run on");
        }
    }
    if (!hybrid.service_cpus.empty()) { (void)parse_service_cpus(hybrid.service_cpus); }
    CpuLayout cpu_layout;
    if (options.expert_residency != ExpertResidency::Device) {
        cpu_layout = configured_cpu_layout({hybrid.cpu_cores, hybrid.cpu_threads,
                                            hybrid.service_cpus});
    }
    StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
    const artifact::Reader reader(options.artifact_path, {}, weight_values(options));
    inspect.complete();
    const auto& proposal = reader.directory().component("text").proposal;
    const bool draft_head =
        proposal && !proposal->indexed && spec.proposal_head != ProposalHead::Full;
    if (spec.proposal_head == ProposalHead::Optimized && !draft_head) {
        throw std::invalid_argument("--lm-head-draft: the artifact stores no draft head over the "
                                    "whole vocabulary");
    }
    install_device_route_profile_for(options, device);
    StartupPhaseScope materialize(options.startup_observer, StartupPhase::TargetPlan);
    auto model = load(reader, options.artifact_path, options.expert_residency, hybrid.host_bytes,
                      mtp, draft_head, options.enable_vision,
                      options.embedding_residency == EmbeddingResidency::Host, device,
                      &options.startup_observer);
    device.synchronize();
    materialize.complete();
    const auto free_bytes = [] {
        std::size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        return free;
    };
    const auto cells =
        options.enable_vision
            ? std::min(
                  {3025U, options.max_context,
                   options.vision_max_merged_tokens ? options.vision_max_merged_tokens : 3025U})
            : 0U;
    StartupPhaseScope front(options.startup_observer, StartupPhase::FrontendInitialize);
    auto instance = std::make_unique<Mistral5Instance>(Mistral5Instance{
        .model    = nullptr,
        .frontend = models::qwen3_5::make_frontend(
            model->resources(), {.chat_template_path       = options.chat_template_path,
                                 .architecture             = models::Architecture::Mistral5,
                                 .vision_enabled           = options.enable_vision,
                                 .max_context              = options.max_context,
                                 .media_cache_bytes        = options.media_cache_bytes,
                                 .media_live_bytes         = options.media_live_bytes,
                                 .media_preprocess_threads = options.media_preprocess_threads,
                                 .vision_max_merged_tokens = cells}),
        .executor           = nullptr,
        .capacity           = options.max_context,
        .free_after_weights = free_bytes(),
        .record_profile     = hybrid.record_profile});
    front.complete();
    StartupPhaseScope program(options.startup_observer, StartupPhase::ProgramInitialize);
    Options run;
    run.max_context   = options.max_context;
    // --kv-resident: default 65536 with host or disk experts (measured 98.1 vs 92.9 tok/s at a
    // 64K prompt against 32768), all positions otherwise; a number below max_context streams the
    // sparse-attention layers' rows from pinned host memory and gathers the selected non-resident
    // rows a narrow call reads.
    const std::uint32_t resident = options.kv_resident_positions.value_or(
        options.expert_residency == ExpertResidency::Device ? 0U : 65536U);
    run.kv_resident = resident < options.max_context ? resident : 0U;
    run.kv_form       = form;
    run.image_cells   = cells;
    run.sequences     = options.max_concurrency;
    run.mtp_tokens    = spec.draft_tokens;
    run.lookup_tokens = lookup_round_width(spec, 7, SpeculativeOptions::kAutomaticLookupDraftTokens,
                                           "Mistral 5 Nano");
    run.checkpoints = options.context_cache.enabled && options.purpose == EnginePurpose::Generation;
    run.cuda_graphs = resolve_cuda_graphs(options, !model->banks.empty());
    run.expert_cache_bytes = options.expert_cache_bytes;
    run.expert_dma_share   = hybrid.dma_share;
    run.expert_cpu_threads = hybrid.cpu_threads;
    run.expert_cpu_cores    = hybrid.cpu_cores;
    run.expert_service_cpus = hybrid.service_cpus;
    run.disk               = {hybrid.mirror, hybrid.direct};
    if (!model->banks.empty()) {
        const std::vector<std::size_t> widths(model->banks.size(), experts);
        run.profile = models::expert_profile(hybrid.routing_profile, reader.artifact_id(),
                                             "mistral5", widths, reader.directory().expert_counts);
    }
    // Experts on the GPU take chunks of up to 8192 tokens: each expert then multiplies four times
    // the rows a launch. Host and disk experts default to 2048, whose routes size the transfer
    // buffers and workspace that would otherwise come out of the expert cache; an explicit
    // --prefill-chunk may ask for up to 8192, and the loop halves the chunk when an allocation
    // does not fit.
    const std::uint32_t automatic = model->banks.empty() ? 8192U : 2048U;
    const std::uint32_t requested =
        options.prefill_chunk ? options.prefill_chunk : automatic;
    const auto ceiling =
        std::min({std::uint32_t(8192U), requested, std::max(256U, options.max_context)});
    std::uint32_t chunk = ceiling;
    for (;; chunk = std::max(256U, chunk / 2)) {
        run.prefill_chunk = chunk;
        try {
            instance->executor = std::make_unique<Executor>(*model, device, run);
            break;
        } catch (const DeviceMemoryExhausted&) {
            if (chunk <= 256) { throw; }
        } catch (const std::invalid_argument& error) {
            // An explicit expert cache that fit beside a smaller chunk: the delivery reports it as
            // a refused cache size rather than a bare allocation failure.
            const std::string_view what(error.what());
            if (!options.expert_cache_bytes ||
                what.rfind("expert delivery: cache needs ", 0) != 0 || chunk <= 256) {
                throw;
            }
        }
    }
    if (chunk < ceiling) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 Nano: prompt chunk reduced to %u rows to fit device memory "
                           "(--prefill-chunk asked for %u)",
                           chunk, ceiling);
    }
    program.complete();
    StartupPhaseScope warm(options.startup_observer, StartupPhase::CudaGraphPrepare);
    instance->executor->warm_up();
    device.synchronize();
    warm.complete();
    instance->free_after_startup = free_bytes();
    const auto memory            = instance->executor->memory();
    const auto step              = instance->executor->prompt_step();
    const std::string spans =
        step > run.prefill_chunk ? " layer by layer in spans of " + std::to_string(step) : "";
    publish_diagnostic(
        options.diagnostic_observer, DiagnosticLevel::Info,
        "Mistral 5 Nano, %u sequences, %u prompt rows%s, %.0f MiB state, %.0f MiB expert cache",
        run.sequences, run.prefill_chunk, spans.c_str(), double(memory.kv_bytes) / 1048576,
        double(memory.experts.cache_bytes) / 1048576);
    if (run.kv_resident != 0) {
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 Nano: KV streamed from pinned host memory, %u positions "
                           "resident on the device a layer",
                           run.kv_resident);
    }
    if (!model->banks.empty()) {
        const auto cpu = instance->executor->expert_cpu_description();
        publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                           "Mistral 5 Nano: missing experts %s",
                           cpu.empty()
                               ? "copied to the GPU"
                               : ("split between copies and " + cpu +
                                  (hybrid.dma_share ? " (fixed share)" : " (by measured speeds)"))
                                     .c_str());
        if (options.expert_residency != ExpertResidency::Device && !cpu_layout.aux_cpus.empty()) {
            std::string aux;
            for (std::size_t i = 0; i < cpu_layout.aux_cpus.size() && i < 2; ++i) {
                if (!aux.empty()) { aux += ','; }
                aux += std::to_string(cpu_layout.aux_cpus[i]);
            }
            publish_diagnostic(options.diagnostic_observer, DiagnosticLevel::Info,
                               "Mistral 5 Nano: %u CPU workers pinned to %zu cores; hot runtime "
                               "threads %s",
                               cpu_layout.worker_threads, cpu_layout.worker_cores.size(),
                               cpu_layout.pin_aux ? ("pinned to CPUs " + aux).c_str()
                                                  : "unpinned (service pinning off)");
        }
    }
    ConstructedMistral5 out;
    const auto& stats          = model->storage_stats();
    out.load.architecture      = "Mistral5ForCausalLM";
    out.load.model_name        = model->info().name;
    out.load.prefill_signature = "mistral5";
    out.load.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    out.load.upload_seconds           = stats.upload_seconds;
    out.load.artifact_bytes_read      = stats.read_bytes;
    out.load.host_to_device_bytes     = stats.h2d_bytes;
    out.load.peak_staging_bytes       = stats.peak_staging_bytes;
    out.load.pinned_weight_bytes      = stats.pinned_bytes;
    out.load.device_object_count      = stats.device_object_count;
    out.load.host_object_count        = stats.host_object_count;
    out.load.rope.native_context      = context;
    out.model_metadata.model_id       = out.load.model_name;
    out.model_metadata.vocab_size     = vocab;
    out.model_metadata.embedding_size = hidden;
    out.model_metadata.native_context = context;
    std::set<std::string> formats;
    for (const auto& object : reader.directory().objects) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&object);
        if (!tensor) { continue; }
        std::uint64_t count = 1;
        for (auto dim : tensor->shape) { count *= dim; }
        out.model_metadata.parameters += count;
        out.model_metadata.weight_bytes += tensor->bytes;
        formats.emplace(tensor->format);
    }
    for (const auto& format : formats) {
        if (!out.model_metadata.weights_id.empty()) { out.model_metadata.weights_id += "+"; }
        out.model_metadata.weights_id += format;
    }
    out.load.weight_formats.assign(formats.begin(), formats.end());
    instance->model = std::move(model);
    out.instance    = std::move(instance);
    return out;
}

} // namespace ninfer::runtime
