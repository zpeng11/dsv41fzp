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
foreach(_suite IN ITEMS contract)
  add_test(NAME block.swa_block.contract.${_suite}
    COMMAND df_swa_block_contract --suite ${_suite})
endforeach()
foreach(_rounding RANGE 0 3)
  set(_test block.swa_block.contract.environment.round${_rounding})
  add_test(NAME ${_test} COMMAND df_swa_block_contract --suite environment --rounding ${_rounding})
  df_golden(${_test} 40)
endforeach()

foreach(_suite IN ITEMS contract)
  df_add_python_test(block.swa_block.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_swa_block_scalar.py"
    --exe "$<TARGET_FILE:df_swa_block_exec>" --suite ${_suite})
endforeach()
df_add_python_test(block.swa_block.scalar.parity.profiles
  "${CMAKE_CURRENT_SOURCE_DIR}/test_swa_block_scalar.py"
  --exe "$<TARGET_FILE:df_swa_block_exec>" --suite parity
  --case ParityTests.test_ordinary_and_trace_match_the_upper_reference
  --case ParityTests.test_positions_reach_the_composition)
df_golden(block.swa_block.scalar.parity.profiles 120)
df_add_python_test(block.swa_block.scalar.parity.variants
  "${CMAKE_CURRENT_SOURCE_DIR}/test_swa_block_scalar.py"
  --exe "$<TARGET_FILE:df_swa_block_exec>" --suite parity
  --case ParityTests.test_wrong_wiring_completes_matches_its_seam_and_diverges)
df_golden(block.swa_block.scalar.parity.variants 120)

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
foreach(_suite IN ITEMS contract certification)
  add_test(NAME block.layer1_block.contract.${_suite}
    COMMAND df_layer1_block_contract --suite ${_suite})
endforeach()
foreach(_rounding RANGE 0 3)
  set(_test block.layer1_block.contract.environment.round${_rounding})
  add_test(NAME ${_test} COMMAND df_layer1_block_contract --suite environment --rounding ${_rounding})
  df_golden(${_test} 40)
endforeach()

foreach(_suite IN ITEMS contract certification)
  df_add_python_test(block.layer1_block.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_layer1_block_scalar.py"
    --exe "$<TARGET_FILE:df_layer1_block_exec>" --suite ${_suite})
endforeach()
df_add_python_test(block.layer1_block.scalar.parity.profiles
  "${CMAKE_CURRENT_SOURCE_DIR}/test_layer1_block_scalar.py"
  --exe "$<TARGET_FILE:df_layer1_block_exec>" --suite parity
  --case ParityTests.test_ordinary_and_trace_match_the_upper_reference
  --case ParityTests.test_positions_reach_the_composition
  --case ParityTests.test_reference_reuses_one_engram_stage)
df_golden(block.layer1_block.scalar.parity.profiles 100)
df_add_python_test(block.layer1_block.scalar.parity.variants
  "${CMAKE_CURRENT_SOURCE_DIR}/test_layer1_block_scalar.py"
  --exe "$<TARGET_FILE:df_layer1_block_exec>" --suite parity
  --case ParityTests.test_wrong_wiring_completes_matches_its_seam_and_diverges)
df_golden(block.layer1_block.scalar.parity.variants 100)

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
foreach(_suite IN ITEMS contract certification)
  add_test(NAME block.two_layer_forward.contract.${_suite}
    COMMAND df_two_layer_forward_contract --suite ${_suite})
endforeach()
foreach(_rounding RANGE 0 3)
  set(_test block.two_layer_forward.contract.environment.round${_rounding})
  add_test(NAME ${_test} COMMAND df_two_layer_forward_contract --suite environment --rounding ${_rounding})
  df_golden(${_test} 55)
endforeach()
foreach(_suite IN ITEMS contract certification)
  df_add_python_test(block.two_layer_forward.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_two_layer_forward_scalar.py"
    --exe "$<TARGET_FILE:df_two_layer_forward_exec>" --suite ${_suite})
endforeach()
df_add_python_test(block.two_layer_forward.scalar.parity.profiles
  "${CMAKE_CURRENT_SOURCE_DIR}/test_two_layer_forward_scalar.py"
  --exe "$<TARGET_FILE:df_two_layer_forward_exec>" --suite parity
  --case ParityTests.test_ordinary_and_trace_match_reference_and_both_seams
  --case ParityTests.test_positions_reach_the_composition
  --case ParityTests.test_reference_uses_the_actual_layer0_handoff)
df_golden(block.two_layer_forward.scalar.parity.profiles 170)
df_add_python_test(block.two_layer_forward.scalar.parity.variants
  "${CMAKE_CURRENT_SOURCE_DIR}/test_two_layer_forward_scalar.py"
  --exe "$<TARGET_FILE:df_two_layer_forward_exec>" --suite parity
  --case ParityTests.test_wrong_wiring_completes_matches_its_seam_and_diverges)
df_golden(block.two_layer_forward.scalar.parity.variants 170)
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
foreach(_class IN ITEMS CombinationTests WiringSensitivityTests ContractTests)
  set(_test block.ratio1_reuse_block.${_class})
  df_add_python_test(${_test} "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_reuse_block.py"
    --case ${_class}.)
  df_golden(${_test} 55)
endforeach()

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
foreach(_scenario IN ITEMS empty seeded reindex513)
  set(_test block.decoder_forward.ckpt.${_scenario})
  df_add_python_test(${_test} "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_spec.py"
    --spec decoder_forward --scenario ${_scenario} --exe "$<TARGET_FILE:df_ratio1_reuse_block_ckpt_exec>")
  df_golden(${_test} 110)
endforeach()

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
df_add_python_test(block.decoder_group.empty
  "${CMAKE_CURRENT_SOURCE_DIR}/test_decoder_group.py"
  NumericChainTests.test_three_steps_from_empty_state)
df_golden(block.decoder_group.empty 800)
df_add_python_test(block.decoder_group.pos127
  "${CMAKE_CURRENT_SOURCE_DIR}/test_decoder_group.py"
  NumericChainTests.test_three_steps_from_private_position_127)
df_golden(block.decoder_group.pos127 800)
df_add_python_test(block.decoder_group.wiring
  "${CMAKE_CURRENT_SOURCE_DIR}/test_decoder_group.py" WiringTests ReindexBlockBoundaryTests)
df_golden(block.decoder_group.wiring 200)

# P0077 ratio-2 and encoder reference compositions, public boundary and shared
# checkpoint executor for the complete small encoder and real layer.14 -> 15.
df_add_python_test(block.ratio2_block.full_empty
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio2_block.py"
  FullBlockTests.test_five_steps_from_empty_history
  FullBlockTests.test_ffn_failure_leaves_state_uncommitted
  FullBlockTests.test_ordinary_and_trace_share_one_core)
df_golden(block.ratio2_block.full_empty 120)
df_add_python_test(block.ratio2_block.full_pos127
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio2_block.py"
  FullBlockTests.test_three_steps_from_position_127)
df_golden(block.ratio2_block.full_pos127 100)
df_add_python_test(block.ratio2_block.reuse
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio2_block.py" ReuseBlockTests)
df_golden(block.ratio2_block.reuse 100)

df_add_python_test(block.encoder_group.empty
  "${CMAKE_CURRENT_SOURCE_DIR}/test_encoder_group.py"
  EncoderGroupTests.test_five_steps_from_empty_history)
df_golden(block.encoder_group.empty 800)
df_add_python_test(block.encoder_group.pos127
  "${CMAKE_CURRENT_SOURCE_DIR}/test_encoder_group.py"
  EncoderGroupTests.test_three_steps_from_position_127)
df_golden(block.encoder_group.pos127 600)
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
foreach(_suite IN ITEMS contract row_parallel environment)
  set(_test block.encoder_group.contract.${_suite})
  add_test(NAME ${_test} COMMAND df_encoder_group_contract --suite ${_suite})
  df_golden(${_test} 150)
endforeach()
# P0082: observe the shared row dispatcher's worker creation in the contract call.
target_include_directories(df_encoder_group_contract PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/quant")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(df_encoder_group_contract PRIVATE "-Wl,--wrap=pthread_create")
endif()
foreach(_scenario IN ITEMS empty seeded)
  set(_test block.encoder_forward.ckpt.${_scenario})
  df_add_python_test(${_test} "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_spec.py"
    --spec encoder_forward --scenario ${_scenario} --exe "$<TARGET_FILE:df_encoder_forward_ckpt_exec>")
  df_golden(${_test} 360)
endforeach()

df_golden(block.two_layer_forward.ckpt 85)
df_golden(block.decoder_group.consumer 180)
df_golden(block.encoder_group.consumer 180)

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
foreach(_suite IN ITEMS construction continuous failure_encoder failure_decoder failure_head)
  set(_test block.model_forward.contract.${_suite})
  add_test(NAME ${_test} COMMAND "${_model_model_forward_contract}" --suite ${_suite})
  df_golden(${_test} 50)
endforeach()
set_property(TEST block.model_forward.parity APPEND PROPERTY ENVIRONMENT
  "DF_TEST_REF_CACHE_DIR=${CMAKE_BINARY_DIR}/test_cache")
df_golden(block.model_forward.parity 250)
df_golden(block.model_forward.consumer 250)
