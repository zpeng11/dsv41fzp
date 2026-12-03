# P0087 / D0063 persistent CPU thread pool unit, MXCSR, affinity, and C++ off-vs-on parity tests.

add_executable(df_platform_pool_test cpu_thread_pool_test.cpp)
target_include_directories(df_platform_pool_test PRIVATE
  "${PROJECT_SOURCE_DIR}/src/platform"
  "${PROJECT_SOURCE_DIR}/tests/quant")
target_link_libraries(df_platform_pool_test PRIVATE
  df_platform df_cxx_baseline df_sanitize Threads::Threads)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(df_platform_pool_test PRIVATE
    "-Wl,--wrap=pthread_create" "-Wl,--wrap=pthread_join")
endif()

set(_platform_pool_cmd "$<TARGET_FILE:df_platform_pool_test>")
set(_platform_parity_extra)
if(DF_SANITIZE)
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=libasan.so
    OUTPUT_VARIABLE _platform_asan_lib OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
  set(_platform_pool_cmd "${CMAKE_CURRENT_BINARY_DIR}/df_platform_pool_test_sanitized")
  file(GENERATE OUTPUT "${_platform_pool_cmd}" CONTENT
    "#!/bin/sh\nexport LD_PRELOAD=\"${_platform_asan_lib}\"\nexport ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=86\nexport UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1\nexec \"$<TARGET_FILE:df_platform_pool_test>\" \"$@\"\n"
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  list(APPEND _platform_parity_extra --asan-preload "${_platform_asan_lib}")
endif()

add_test(NAME platform.cpu_thread_pool COMMAND "${_platform_pool_cmd}")
add_test(NAME platform.cpu_thread_pool.fork COMMAND "${_platform_pool_cmd}" --fork)
set_tests_properties(platform.cpu_thread_pool platform.cpu_thread_pool.fork PROPERTIES
  TIMEOUT 30
  PROCESSORS 8
  FAIL_REGULAR_EXPRESSION "False leaks are possible;LeakSanitizer has encountered a fatal error")

set(_parity_args)
if(NOT DF_TEST_SCOPE STREQUAL "core")
  list(APPEND _parity_args
    --quant-exec "$<TARGET_FILE:df_quant_exec>"
    --fp8-exec "$<TARGET_FILE:df_fp8_linear_exec>")
endif()
if(NOT DF_TEST_SCOPE STREQUAL "quant")
  list(APPEND _parity_args
    --bf16-exec "$<TARGET_FILE:df_bf16_grouped_linear_exec>"
    --sparse-exec "$<TARGET_FILE:df_sparse_attention_exec>"
    --full-indexer-exec "$<TARGET_FILE:df_full_indexer_exec>"
    --reindex-indexer-exec "$<TARGET_FILE:df_reindex_indexer_exec>"
    --engram-exec "$<TARGET_FILE:df_engram_exec>"
    --model-io-exec "$<TARGET_FILE:df_model_io_exec>")
  set(_runner_workers)
  if(DF_SANITIZE)
    set(_runner_workers --workers 1,3,4,7)
  endif()
  df_add_python_test(platform.cpu_parallel.runner
    "${CMAKE_CURRENT_SOURCE_DIR}/test_cpu_parallel_parity.py"
    --model-runner-exec "$<TARGET_FILE:df_model_runner_exec>" ${_runner_workers} ${_platform_parity_extra})
  set_tests_properties(platform.cpu_parallel.runner PROPERTIES PROCESSORS 8 LABELS golden)
endif()

df_add_python_test(platform.cpu_parallel.parity
  "${CMAKE_CURRENT_SOURCE_DIR}/test_cpu_parallel_parity.py"
  ${_parity_args} ${_platform_parity_extra})
set_tests_properties(platform.cpu_parallel.parity PROPERTIES PROCESSORS 8)
