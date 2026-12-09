# P0080 small-model artifact acceptance; P0083 adds the text-entry consumer over
# the same fixture and parity run. Fixtures are created by the Python driver; the
# model_runner spec only consumes the checkpoint and workdir/engram_tables.bin.

add_executable(df_model_runner_exec model_runner_exec.cpp)
target_include_directories(df_model_runner_exec PRIVATE
  "${PROJECT_SOURCE_DIR}/src/artifact"
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core"
  "${PROJECT_SOURCE_DIR}/src/program")
target_link_libraries(df_model_runner_exec PRIVATE
  df_artifact df_prefill df_cxx_baseline df_sanitize)

add_executable(df_sampler_exec sampler_exec.cpp)
target_include_directories(df_sampler_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/program")
target_link_libraries(df_sampler_exec PRIVATE df_cxx_baseline df_sanitize)

add_executable(df_model_artifact_contract model_artifact_contract.cpp)
target_include_directories(df_model_artifact_contract PRIVATE
  "${PROJECT_SOURCE_DIR}/src/artifact"
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_model_artifact_contract PRIVATE
  df_artifact df_cxx_baseline df_sanitize)

if(DF_SANITIZE)
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=libasan.so
    OUTPUT_VARIABLE _artifact_asan_library OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
endif()

# Python drivers spawn these executables; the sanitizer wrapper makes leak
# detection active in the child exactly as the block model tests do.
foreach(_target IN ITEMS df_model_runner_exec df_model_artifact_contract df_model_run df_sampler_exec)
  set(_artifact_${_target} "$<TARGET_FILE:${_target}>")
  if(DF_SANITIZE)
    set(_artifact_${_target} "${CMAKE_CURRENT_BINARY_DIR}/${_target}_sanitized")
    file(GENERATE OUTPUT "${_artifact_${_target}}" CONTENT
      "#!/bin/sh\nexport LD_PRELOAD=\"${_artifact_asan_library}\"\nexport ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=86\nexport UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1\nexec \"$<TARGET_FILE:${_target}>\" \"$@\"\n"
      FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  endif()
endforeach()

df_add_python_test(artifact.model.contract
  "${CMAKE_CURRENT_SOURCE_DIR}/test_model_artifact.py"
  --suite contract --exe "${_artifact_df_model_artifact_contract}")

df_add_python_test(artifact.model_runner.test_shape
  "${CMAKE_CURRENT_SOURCE_DIR}/test_model_artifact.py"
  --suite parity --exe "${_artifact_df_model_runner_exec}"
  --text-entry "${PROJECT_SOURCE_DIR}/tools/text_generate.py")
set_property(TEST artifact.model_runner.test_shape APPEND PROPERTY ENVIRONMENT
  "DF_TEST_REF_CACHE_DIR=${CMAKE_BINARY_DIR}/test_cache")
df_golden(artifact.model_runner.test_shape 400)
set_tests_properties(artifact.model_runner.test_shape PROPERTIES PROCESSORS 5)

df_add_python_test(artifact.cli.smoke
  "${CMAKE_CURRENT_SOURCE_DIR}/test_model_cli.py"
  --run "${_artifact_df_model_run}" --runner "${_artifact_df_model_runner_exec}")

# P0088 synthetic sampler parity does not load model fixtures.
df_add_python_test(artifact.sampler.parity
  "${CMAKE_CURRENT_SOURCE_DIR}/test_sampler.py"
  --exe "${_artifact_df_sampler_exec}")

df_use_version_info(df_model_runner_exec)
df_add_python_test(artifact.serve_stdio.protocol
  "${CMAKE_CURRENT_SOURCE_DIR}/test_model_serve_stdio.py"
  --exe "${_artifact_df_model_runner_exec}" --suite protocol)
df_add_python_test(artifact.serve_stdio.cancel_cli
  "${CMAKE_CURRENT_SOURCE_DIR}/test_model_serve_stdio.py"
  --exe "${_artifact_df_model_runner_exec}" --suite cancel_cli)

set(_artifact_parallel_extra)
if(DF_SANITIZE)
  list(APPEND _artifact_parallel_extra --asan-preload "${_artifact_asan_library}")
endif()
df_add_python_test(artifact.load.parallel
  "${CMAKE_CURRENT_SOURCE_DIR}/test_artifact_load_parallel.py"
  --exe "$<TARGET_FILE:df_model_runner_exec>" ${_artifact_parallel_extra})
set_tests_properties(artifact.load.parallel PROPERTIES
  PROCESSORS 8
  FAIL_REGULAR_EXPRESSION "False leaks are possible;LeakSanitizer has encountered a fatal error")

df_add_python_test(artifact.session_reset_init
  "${CMAKE_CURRENT_SOURCE_DIR}/test_session_reset_init.py"
  --exe "$<TARGET_FILE:df_model_runner_exec>" ${_artifact_parallel_extra})
df_golden(artifact.session_reset_init 200)
set_tests_properties(artifact.session_reset_init PROPERTIES
  PROCESSORS 8
  FAIL_REGULAR_EXPRESSION "False leaks are possible;LeakSanitizer has encountered a fatal error")

df_add_python_test(artifact.model_trace
  "${CMAKE_CURRENT_SOURCE_DIR}/test_model_trace.py"
  --exe "${_artifact_df_model_runner_exec}")
set_property(TEST artifact.model_trace APPEND PROPERTY ENVIRONMENT
  "DF_TEST_REF_CACHE_DIR=${CMAKE_BINARY_DIR}/test_cache")
df_golden(artifact.model_trace 400)
set_tests_properties(artifact.model_trace PROPERTIES PROCESSORS 5)
