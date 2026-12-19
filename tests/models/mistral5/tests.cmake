# Host-only: lazy extra prompt-span layout and token-buffer capacity (test_prompt_span.cpp).
ninfer_add_op_test(ninfer_mistral5_prompt_span_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_span.cpp")

# Host-only: growable streamed KV backing target positions (test_kv_backing.cpp).
ninfer_add_op_test(ninfer_mistral5_kv_backing_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kv_backing.cpp")

ninfer_add_op_test(ninfer_mistral5_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernels.cpp" "${CMAKE_CURRENT_LIST_DIR}/test_fp8_rows.cu"
  LIBRARIES ninfer_model_runtime)

# Host-only: the AVX2 rows against the scalar reference rows (tests/models/mistral5/test_cpu_rows.cpp).
ninfer_add_op_test(ninfer_mistral5_cpu_rows_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cpu_rows.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_mistral5_frontend_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mistral5_frontend.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer_text ninfer::json)

ninfer_add_op_test(ninfer_mistral5_phase_timing_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_phase_timing.cpp"
  LIBRARIES ninfer_model_runtime ninfer_core)

ninfer_add_test(ninfer_mistral5_tekken_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tekken.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer_text ninfer::json)
