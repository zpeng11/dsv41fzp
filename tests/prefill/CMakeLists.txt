# P0096 CED prefill contract, parity, MXCSR, and stdio/quality-gate tests.
add_executable(df_ced_prefill_contract ced_prefill_contract.cpp)
target_include_directories(df_ced_prefill_contract PRIVATE
  "${PROJECT_SOURCE_DIR}/src/artifact"
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core"
  "${PROJECT_SOURCE_DIR}/tests/artifact"
  "${PROJECT_SOURCE_DIR}/tests/block"
  "${PROJECT_SOURCE_DIR}/tests/attn"
  "${PROJECT_SOURCE_DIR}/tests/core")
target_link_libraries(df_ced_prefill_contract PRIVATE
  df_prefill df_artifact df_cxx_baseline df_sanitize)

if(DF_SANITIZE)
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=libasan.so
    OUTPUT_VARIABLE _prefill_asan_library OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
endif()

foreach(_target IN ITEMS df_ced_prefill_contract df_model_runner_exec)
  set(_prefill_${_target} "$<TARGET_FILE:${_target}>")
  if(DF_SANITIZE)
    set(_prefill_${_target} "${CMAKE_CURRENT_BINARY_DIR}/${_target}_sanitized")
    file(GENERATE OUTPUT "${_prefill_${_target}}" CONTENT
      "#!/bin/sh\nexport LD_PRELOAD=\"${_prefill_asan_library}\"\nexport ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=86\nexport UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1\nexec \"$<TARGET_FILE:${_target}>\" \"$@\"\n"
      FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  endif()
endforeach()

df_add_python_test(prefill.ced_prefill.contract.short
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ced_prefill.py"
  --exe "${_prefill_df_ced_prefill_contract}"
  --runner "${_prefill_df_model_runner_exec}"
  --suite short)
df_golden(prefill.ced_prefill.contract.short 200)

df_add_python_test(prefill.ced_prefill.contract.long_model
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ced_prefill.py"
  --exe "${_prefill_df_ced_prefill_contract}"
  --runner "${_prefill_df_model_runner_exec}"
  --suite long_model)
df_golden(prefill.ced_prefill.contract.long_model 250)

df_add_python_test(prefill.ced_prefill.contract.long_decoder
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ced_prefill.py"
  --exe "${_prefill_df_ced_prefill_contract}"
  --runner "${_prefill_df_model_runner_exec}"
  --suite long_decoder)
df_golden(prefill.ced_prefill.contract.long_decoder 250)

df_add_python_test(prefill.ced_prefill.mxcsr
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ced_prefill.py"
  --exe "${_prefill_df_ced_prefill_contract}"
  --runner "${_prefill_df_model_runner_exec}"
  --suite mxcsr)
df_golden(prefill.ced_prefill.mxcsr 250)

df_add_python_test(prefill.ced_prefill.stdio_gate
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ced_prefill.py"
  --exe "${_prefill_df_ced_prefill_contract}"
  --runner "${_prefill_df_model_runner_exec}"
  --suite stdio_gate)
df_golden(prefill.ced_prefill.stdio_gate 250)
