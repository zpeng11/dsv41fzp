# P0044 production SWA-Block scalar executor, public consumer and contract suites.

add_executable(df_swa_block_exec swa_block_exec.cpp)
target_include_directories(df_swa_block_exec PRIVATE
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_swa_block_exec PRIVATE
  df_block df_attn df_core df_cxx_baseline df_sanitize)

add_executable(df_swa_block_consumer swa_block_consumer.cpp)
target_link_libraries(df_swa_block_consumer PRIVATE
  df_block df_cxx_baseline df_sanitize)
add_test(NAME block.swa_block.scalar.consumer COMMAND df_swa_block_consumer)

add_executable(df_swa_block_contract swa_block_contract.cpp)
target_include_directories(df_swa_block_contract PRIVATE
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_swa_block_contract PRIVATE
  df_block df_attn df_core df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME block.swa_block.contract.${_suite}
    COMMAND df_swa_block_contract --suite ${_suite})
endforeach()

foreach(_suite IN ITEMS parity contract)
  df_add_python_test(block.swa_block.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_swa_block_scalar.py"
    --exe "$<TARGET_FILE:df_swa_block_exec>" --suite ${_suite})
endforeach()

# P0046 layer.1 production composition and fixed-layer test executor.
add_executable(df_layer1_block_exec layer1_block_exec.cpp)
target_include_directories(df_layer1_block_exec PRIVATE
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_layer1_block_exec PRIVATE
  df_block df_cxx_baseline df_sanitize)

add_executable(df_layer1_block_consumer layer1_block_consumer.cpp)
target_link_libraries(df_layer1_block_consumer PRIVATE
  df_block df_cxx_baseline df_sanitize)
add_test(NAME block.layer1_block.scalar.consumer COMMAND df_layer1_block_consumer)

add_executable(df_layer1_block_contract layer1_block_contract.cpp)
target_include_directories(df_layer1_block_contract PRIVATE
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_layer1_block_contract PRIVATE
  df_block df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment certification)
  add_test(NAME block.layer1_block.contract.${_suite}
    COMMAND df_layer1_block_contract --suite ${_suite})
endforeach()

foreach(_suite IN ITEMS parity contract certification)
  df_add_python_test(block.layer1_block.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_layer1_block_scalar.py"
    --exe "$<TARGET_FILE:df_layer1_block_exec>" --suite ${_suite})
endforeach()

# P0047 fixed two-layer production consumers and directed acceptance.
foreach(_target IN ITEMS exec consumer contract ckpt_exec)
  add_executable(df_two_layer_forward_${_target} two_layer_forward_${_target}.cpp)
  target_link_libraries(df_two_layer_forward_${_target} PRIVATE
    df_block df_cxx_baseline df_sanitize)
  if(NOT _target STREQUAL "consumer")
    target_include_directories(df_two_layer_forward_${_target} PRIVATE
      "${PROJECT_SOURCE_DIR}/src/block"
      "${PROJECT_SOURCE_DIR}/src/attn"
      "${PROJECT_SOURCE_DIR}/src/core")
  endif()
endforeach()
add_test(NAME block.two_layer_forward.scalar.consumer
  COMMAND df_two_layer_forward_consumer)
foreach(_suite IN ITEMS contract environment certification)
  add_test(NAME block.two_layer_forward.contract.${_suite}
    COMMAND df_two_layer_forward_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract certification)
  df_add_python_test(block.two_layer_forward.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_two_layer_forward_scalar.py"
    --exe "$<TARGET_FILE:df_two_layer_forward_exec>" --suite ${_suite})
endforeach()
df_add_python_test(block.two_layer_forward.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_spec.py"
  --spec two_layer_forward --exe "$<TARGET_FILE:df_two_layer_forward_ckpt_exec>")

# P0065 ratio-1 Full Block numeric executor retained for parity and failure
# reference; the old public consumer/contract entries are internalized.
add_executable(df_ratio1_block_exec ratio1_block_exec.cpp)
target_include_directories(df_ratio1_block_exec PRIVATE
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core"
  "${PROJECT_SOURCE_DIR}/tests/attn"
  "${PROJECT_SOURCE_DIR}/tests/core")
target_link_libraries(df_ratio1_block_exec PRIVATE
  df_block df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity contract)
  df_add_python_test(block.ratio1_block.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_block_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_block_exec>" --suite ${_suite})
endforeach()

# P0065 test-only layer.20 complete Block checkpoint executor.
add_executable(df_ratio1_block_ckpt_exec ratio1_block_ckpt_exec.cpp)
target_include_directories(df_ratio1_block_ckpt_exec PRIVATE
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core"
  "${PROJECT_SOURCE_DIR}/tests/attn"
  "${PROJECT_SOURCE_DIR}/tests/core")
target_link_libraries(df_ratio1_block_ckpt_exec PRIVATE
  df_block df_cxx_baseline df_sanitize)
df_add_python_test(block.ratio1_block.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_spec.py"
  --spec ratio1_full_block --exe "$<TARGET_FILE:df_ratio1_block_ckpt_exec>")

# P0067 ratio-1 Reuse Block reference composition.
df_add_python_test(block.ratio1_reuse_block
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_reuse_block.py")

# Shared decoder checkpoint executor for four-layer and complete-decoder parity.
add_executable(df_ratio1_reuse_block_ckpt_exec ratio1_reuse_block_ckpt_exec.cpp)
target_include_directories(df_ratio1_reuse_block_ckpt_exec PRIVATE
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core"
  "${PROJECT_SOURCE_DIR}/tests/attn"
  "${PROJECT_SOURCE_DIR}/tests/core"
  "${PROJECT_SOURCE_DIR}/tests/block")
target_link_libraries(df_ratio1_reuse_block_ckpt_exec PRIVATE
  df_block df_cxx_baseline df_sanitize)
df_add_python_test(block.ratio1_reuse_block.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_spec.py"
  --spec ratio1_reuse_block --exe "$<TARGET_FILE:df_ratio1_reuse_block_ckpt_exec>")
df_add_python_test(block.decoder_forward.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_spec.py"
  --spec decoder_forward --exe "$<TARGET_FILE:df_ratio1_reuse_block_ckpt_exec>")

# Fixed-model decoder session public consumer.
add_executable(df_decoder_group_consumer decoder_group_consumer.cpp)
target_link_libraries(df_decoder_group_consumer PRIVATE
  df_block df_cxx_baseline df_sanitize)
add_test(NAME block.decoder_group.consumer COMMAND df_decoder_group_consumer)

# Small-shape decoder session contract.
add_executable(df_decoder_group_contract decoder_group_contract.cpp)
target_include_directories(df_decoder_group_contract PRIVATE
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core"
  "${PROJECT_SOURCE_DIR}/tests/attn"
  "${PROJECT_SOURCE_DIR}/tests/core")
target_link_libraries(df_decoder_group_contract PRIVATE
  df_block df_cxx_baseline df_sanitize)
add_test(NAME block.decoder_group.contract COMMAND df_decoder_group_contract)

# Decoder reference composition.
df_add_python_test(block.decoder_group
  "${CMAKE_CURRENT_SOURCE_DIR}/test_decoder_group.py")

# P0077 ratio-2 and encoder reference compositions, public boundary and shared
# checkpoint executor for the complete small encoder and real layer.14 -> 15.
df_add_python_test(block.ratio2_block
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio2_block.py")
df_add_python_test(block.encoder_group
  "${CMAKE_CURRENT_SOURCE_DIR}/test_encoder_group.py")
foreach(_target IN ITEMS ratio2_block_failure_exec encoder_group_consumer encoder_group_contract encoder_forward_ckpt_exec)
  add_executable(df_${_target} ${_target}.cpp)
  target_link_libraries(df_${_target} PRIVATE
    df_block df_cxx_baseline df_sanitize)
  if(NOT _target STREQUAL "encoder_group_consumer")
    target_include_directories(df_${_target} PRIVATE
      "${PROJECT_SOURCE_DIR}/src/block"
      "${PROJECT_SOURCE_DIR}/src/attn"
      "${PROJECT_SOURCE_DIR}/src/core"
      "${PROJECT_SOURCE_DIR}/tests/attn"
      "${PROJECT_SOURCE_DIR}/tests/core")
  endif()
endforeach()
add_test(NAME block.ratio2_block.failure COMMAND df_ratio2_block_failure_exec)
add_test(NAME block.encoder_group.consumer COMMAND df_encoder_group_consumer)
add_test(NAME block.encoder_group.contract COMMAND df_encoder_group_contract)
# P0082: observe the shared row dispatcher's worker creation in the contract call.
target_include_directories(df_encoder_group_contract PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/quant")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(df_encoder_group_contract PRIVATE "-Wl,--wrap=pthread_create")
endif()
df_add_python_test(block.encoder_forward.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_spec.py"
  --spec encoder_forward --exe "$<TARGET_FILE:df_encoder_forward_ckpt_exec>")

# D0061: measured over 60 s at 0.1.73.
set_tests_properties(
  block.swa_block.scalar.parity
  block.swa_block.contract.environment
  block.layer1_block.scalar.parity
  block.layer1_block.contract.environment
  block.two_layer_forward.scalar.parity
  block.two_layer_forward.contract.environment
  block.two_layer_forward.ckpt
  block.ratio1_reuse_block
  PROPERTIES LABELS golden)
set_tests_properties(block.decoder_group block.decoder_group.consumer
  block.decoder_forward.ckpt PROPERTIES LABELS golden)

# P0077: reference chains and full-shape consumers exceed 60 s; the group
# contract also crosses that threshold in Debug and sanitizer builds.
set_tests_properties(block.ratio2_block block.encoder_group
  block.encoder_group.consumer block.encoder_group.contract
  block.encoder_forward.ckpt PROPERTIES LABELS golden)

# P0078 model endpoints, complete-model seams and the one public model boundary.
foreach(_target IN ITEMS model_io_exec model_io_ckpt_exec model_forward_exec model_forward_contract model_forward_consumer)
  add_executable(df_${_target} ${_target}.cpp)
  target_link_libraries(df_${_target} PRIVATE
    df_block df_cxx_baseline df_sanitize)
  if(NOT _target STREQUAL "model_forward_consumer")
    target_include_directories(df_${_target} PRIVATE
      "${PROJECT_SOURCE_DIR}/src/block"
      "${PROJECT_SOURCE_DIR}/src/attn"
      "${PROJECT_SOURCE_DIR}/src/core"
      "${PROJECT_SOURCE_DIR}/tests/attn"
      "${PROJECT_SOURCE_DIR}/tests/core")
  endif()
endforeach()
if(DF_SANITIZE)
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=libasan.so
    OUTPUT_VARIABLE _model_asan_library OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
endif()
foreach(_target IN ITEMS model_io_exec model_io_ckpt_exec model_forward_exec model_forward_contract model_forward_consumer)
  set(_model_${_target} "$<TARGET_FILE:df_${_target}>")
  if(DF_SANITIZE)
    set(_model_${_target} "${CMAKE_CURRENT_BINARY_DIR}/${_target}_sanitized")
    file(GENERATE OUTPUT "${_model_${_target}}" CONTENT
      "#!/bin/sh\nexport LD_PRELOAD=\"${_model_asan_library}\"\nexport ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=86\nexport UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1\nexec \"$<TARGET_FILE:df_${_target}>\" \"$@\"\n"
      FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  endif()
endforeach()
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(block.model_io.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_model_io.py"
    --exe "${_model_model_io_exec}" --suite ${_suite})
endforeach()
df_add_python_test(block.model_io.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_spec.py"
  --spec model_io --exe "${_model_model_io_ckpt_exec}")
df_add_python_test(block.model_forward.reference
  "${CMAKE_CURRENT_SOURCE_DIR}/test_model_forward.py" --suite wiring)
df_add_python_test(block.model_forward.parity
  "${CMAKE_CURRENT_SOURCE_DIR}/test_model_forward.py"
  --suite parity --exe "${_model_model_forward_exec}")
add_test(NAME block.model_forward.consumer COMMAND "${_model_model_forward_consumer}")
add_test(NAME block.model_forward.contract COMMAND "${_model_model_forward_contract}")
set_tests_properties(block.model_forward.parity block.model_forward.consumer
  block.model_forward.contract PROPERTIES LABELS golden)
