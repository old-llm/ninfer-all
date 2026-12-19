include(cmake/NinferBenchmarks.cmake)
include(ops/benchmarks.cmake)
include(inference/benchmarks.cmake)
include(context_cost/benchmarks.cmake)
include(models/qwen3_5/benchmarks.cmake)
include(models/mistral5/benchmarks.cmake)

ninfer_finalize_bundle(ninfer_benches)

# Host-only Mistral 5 CPU expert microbenchmark (separate file from the CUDA decode bench).
include(models/mistral5/cpu_experts.cmake)
