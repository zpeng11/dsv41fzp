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

# P0065 ratio-1 Full Block production and upper-reference parity.
foreach(_target IN ITEMS exec consumer contract)
  add_executable(df_ratio1_block_${_target} ratio1_block_${_target}.cpp)
  target_link_libraries(df_ratio1_block_${_target} PRIVATE
    df_block df_cxx_baseline df_sanitize)
  target_include_directories(df_ratio1_block_${_target} PRIVATE
    "${PROJECT_SOURCE_DIR}/tests/attn"
    "${PROJECT_SOURCE_DIR}/tests/core")
  if(NOT _target STREQUAL "consumer")
    target_include_directories(df_ratio1_block_${_target} PRIVATE
      "${PROJECT_SOURCE_DIR}/src/block"
      "${PROJECT_SOURCE_DIR}/src/attn"
      "${PROJECT_SOURCE_DIR}/src/core")
  endif()
endforeach()
add_test(NAME block.ratio1_block.scalar.consumer COMMAND df_ratio1_block_consumer)
foreach(_suite IN ITEMS contract environment certification)
  add_test(NAME block.ratio1_block.contract.${_suite}
    COMMAND df_ratio1_block_contract --suite ${_suite})
endforeach()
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

# P0067 ratio-1 Reuse Block public-entry composition contract.
add_executable(df_ratio1_reuse_block_contract ratio1_reuse_block_contract.cpp)
target_include_directories(df_ratio1_reuse_block_contract PRIVATE
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core"
  "${PROJECT_SOURCE_DIR}/tests/attn"
  "${PROJECT_SOURCE_DIR}/tests/core")
target_link_libraries(df_ratio1_reuse_block_contract PRIVATE
  df_block df_cxx_baseline df_sanitize)
add_test(NAME block.ratio1_reuse_block.contract.contract
  COMMAND df_ratio1_reuse_block_contract)

# P0067 ratio-1 Reuse Block full-model public consumer.
add_executable(df_ratio1_reuse_block_consumer ratio1_reuse_block_consumer.cpp)
target_include_directories(df_ratio1_reuse_block_consumer PRIVATE
  "${PROJECT_SOURCE_DIR}/src/block"
  "${PROJECT_SOURCE_DIR}/src/attn"
  "${PROJECT_SOURCE_DIR}/src/core"
  "${PROJECT_SOURCE_DIR}/tests/attn"
  "${PROJECT_SOURCE_DIR}/tests/core")
target_link_libraries(df_ratio1_reuse_block_consumer PRIVATE
  df_block df_cxx_baseline df_sanitize)
add_test(NAME block.ratio1_reuse_block.consumer
  COMMAND df_ratio1_reuse_block_consumer)

# P0067 test-only layer.21 Reuse Block checkpoint executor.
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
if(TEST block.decoder_group)
  set_tests_properties(block.decoder_group PROPERTIES LABELS golden)
endif()
