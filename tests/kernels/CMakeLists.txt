# P0090 / D0066 CPU AVX-512F bit-exact microkernel unit, MXCSR, and parity tests.

add_executable(df_kernels_cpu_test avx512_quant_test.cpp)
target_include_directories(df_kernels_cpu_test PRIVATE
  "${PROJECT_SOURCE_DIR}/src/kernels/cpu"
  "${PROJECT_SOURCE_DIR}/src/quant")
target_link_libraries(df_kernels_cpu_test PRIVATE
  df_quant df_kernels_cpu df_platform df_cxx_baseline df_sanitize Threads::Threads)

set(_kernels_test_cmd "$<TARGET_FILE:df_kernels_cpu_test>")
set(_kernels_parity_extra)
if(DF_SANITIZE)
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=libasan.so
    OUTPUT_VARIABLE _kernels_asan_lib OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  set(_kernels_test_cmd "${CMAKE_CURRENT_BINARY_DIR}/df_kernels_cpu_test_sanitized")
  file(GENERATE OUTPUT "${_kernels_test_cmd}" CONTENT
    "#!/bin/sh\nexport LD_PRELOAD=\"${_kernels_asan_lib}\"\nexport ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=86\nexport UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1\nexec \"$<TARGET_FILE:df_kernels_cpu_test>\" \"$@\"\n"
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  list(APPEND _kernels_parity_extra --asan-preload "${_kernels_asan_lib}")
endif()

add_test(NAME kernels.avx512_quant COMMAND "${_kernels_test_cmd}")
set_tests_properties(kernels.avx512_quant PROPERTIES
  TIMEOUT 60
  PROCESSORS 4
  FAIL_REGULAR_EXPRESSION "False leaks are possible;LeakSanitizer has encountered a fatal error")

if(NOT DF_TEST_SCOPE STREQUAL "core")
  df_add_python_test(kernels.avx512_parity
    "${CMAKE_CURRENT_SOURCE_DIR}/test_avx512_parity.py"
    --quant-exec "$<TARGET_FILE:df_quant_exec>"
    --fp8-exec "$<TARGET_FILE:df_fp8_linear_exec>"
    ${_kernels_parity_extra})
  set_tests_properties(kernels.avx512_parity PROPERTIES PROCESSORS 4)
endif()

if(NOT DF_TEST_SCOPE STREQUAL "quant")
  df_add_python_test(kernels.avx512_core_attn_parity
    "${CMAKE_CURRENT_SOURCE_DIR}/test_avx512_parity.py"
    --core-exec "$<TARGET_FILE:df_core_exec>"
    --mhc-exec "$<TARGET_FILE:df_mhc_exec>"
    --bf16-exec "$<TARGET_FILE:df_bf16_grouped_linear_exec>"
    --sparse-exec "$<TARGET_FILE:df_sparse_attention_exec>"
    --compressor-exec "$<TARGET_FILE:df_compressor_exec>"
    --full-indexer-exec "$<TARGET_FILE:df_full_indexer_exec>"
    --reindex-indexer-exec "$<TARGET_FILE:df_reindex_indexer_exec>"
    ${_kernels_parity_extra})
  set_tests_properties(kernels.avx512_core_attn_parity PROPERTIES PROCESSORS 4)

  set(_runner_workers)
  if(DF_SANITIZE)
    set(_runner_workers --workers 1,3,7)
  endif()
  df_add_python_test(kernels.avx512_runner
    "${CMAKE_CURRENT_SOURCE_DIR}/test_avx512_parity.py"
    --model-runner-exec "$<TARGET_FILE:df_model_runner_exec>"
    ${_runner_workers} ${_kernels_parity_extra})
  set_tests_properties(kernels.avx512_runner PROPERTIES PROCESSORS 8 LABELS golden)
endif()
