# Standalone host-only CPU microbenchmark for Mistral 5 Nano's routed MXFP4 experts: effective
# weight GB/s and per-expert latency from 1 to N pinned threads, shapes 768 -> 4096 squared-ReLU
# -> 768. It needs no GPU; for a host-only build without CUDA link/download, compile it directly:
#   g++ -O3 -mavx2 -mfma -mf16c -ffp-contract=off -std=c++20 -Isrc \
#       bench/models/mistral5/cpu_experts_bench.cpp \
#       src/models/mistral5/cpu_rows_avx2.cpp src/core/cpu_spin_pool.cpp -lpthread
add_executable(ninfer_mistral5_cpu_experts_bench
  "${CMAKE_CURRENT_LIST_DIR}/cpu_experts_bench.cpp")
ninfer_internal_includes(ninfer_mistral5_cpu_experts_bench)
target_link_libraries(ninfer_mistral5_cpu_experts_bench PRIVATE
  ninfer_model_runtime ninfer_core Threads::Threads)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  if(MSVC)
    target_compile_options(ninfer_mistral5_cpu_experts_bench PRIVATE /arch:AVX2)
  else()
    target_compile_options(ninfer_mistral5_cpu_experts_bench PRIVATE
      -mavx2 -mfma -mf16c -ffp-contract=off)
  endif()
endif()
