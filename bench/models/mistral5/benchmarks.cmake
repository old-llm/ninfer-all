# Standalone one-token decode-path kernel microbenchmark for Mistral 5 Nano: project_kernel over
# 12-bit coded and BF16 dense matrices and narrow_kernel over MXFP4 experts at the release's
# shapes, cold-L2 effective GB/s over kernel variants with a bitwise output check. No artifact.
add_executable(ninfer_mistral5_decode_bench
  "${CMAKE_CURRENT_LIST_DIR}/decode_bench.cu")
ninfer_internal_includes(ninfer_mistral5_decode_bench)
target_link_libraries(ninfer_mistral5_decode_bench PRIVATE ninfer_model_runtime ninfer_core)

