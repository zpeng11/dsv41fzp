# P0024/P0026/P0032 production core executors and public consumers.

add_executable(df_core_exec core_exec.cpp)
target_include_directories(df_core_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_core_exec PRIVATE df_core df_cxx_baseline df_sanitize)

add_executable(df_full_moe_exec full_moe_exec.cpp)
target_include_directories(df_full_moe_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_full_moe_exec PRIVATE df_core df_cxx_baseline df_sanitize)

# P0034 test-only file-mapping executor for the real checkpoint closed loop; it links
# the same production core and is exercised under the existing core sanitizer scope.
add_executable(df_full_moe_ckpt_exec full_moe_ckpt_exec.cpp)
target_include_directories(df_full_moe_ckpt_exec PRIVATE
  "${PROJECT_SOURCE_DIR}/src/core" "${PROJECT_SOURCE_DIR}/src/quant")
target_link_libraries(df_full_moe_ckpt_exec PRIVATE df_core df_cxx_baseline df_sanitize)
if(DF_TEST_SCOPE STREQUAL "core")
  df_add_python_test(core.full_moe.ckpt "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_full_moe.py"
    --exe "$<TARGET_FILE:df_full_moe_ckpt_exec>")
endif()

# P0037 exercises FFN checkpoint binding without widening the sanitizer scope.
add_executable(df_ffn_ckpt_exec ffn_ckpt_exec.cpp)
target_include_directories(df_ffn_ckpt_exec PRIVATE
  "${PROJECT_SOURCE_DIR}/src/core" "${PROJECT_SOURCE_DIR}/src/quant")
target_link_libraries(df_ffn_ckpt_exec PRIVATE df_core df_cxx_baseline df_sanitize)
if(DF_TEST_SCOPE STREQUAL "core")
  df_add_python_test(core.ffn.ckpt "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_ffn.py"
    --exe "$<TARGET_FILE:df_ffn_ckpt_exec>")
endif()

# P0037 production FFN validation reuses the accepted Python trace as its oracle.
add_executable(df_ffn_exec ffn_exec.cpp)
target_include_directories(df_ffn_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_ffn_exec PRIVATE df_core df_cxx_baseline df_sanitize)

add_executable(df_ffn_consumer ffn_consumer.cpp)
target_link_libraries(df_ffn_consumer PRIVATE df_core df_cxx_baseline df_sanitize)
add_test(NAME core.ffn.scalar.consumer COMMAND df_ffn_consumer)

add_executable(df_ffn_contract ffn_contract.cpp)
target_include_directories(df_ffn_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_ffn_contract PRIVATE df_core df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME core.ffn.scalar.${_suite} COMMAND df_ffn_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity wiring harness)
  df_add_python_test(core.ffn.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ffn_scalar.py"
    --exe "$<TARGET_FILE:df_ffn_exec>" --suite ${_suite})
endforeach()
df_add_python_test(core.ffn.scalar.union
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ffn_scalar.py"
  --exe "$<TARGET_FILE:df_ffn_exec>" --suite contract)

# P0038 exercises the same pre-RoPE projection core at public and private shapes.
add_executable(df_attention_projection_exec attention_projection_exec.cpp)
target_include_directories(df_attention_projection_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_attention_projection_exec PRIVATE df_core df_cxx_baseline df_sanitize)

add_executable(df_attention_projection_consumer attention_projection_consumer.cpp)
target_link_libraries(df_attention_projection_consumer PRIVATE df_core df_cxx_baseline df_sanitize)
add_test(NAME core.attention.scalar.consumer COMMAND df_attention_projection_consumer)

add_executable(df_attention_projection_contract attention_projection_contract.cpp)
target_include_directories(df_attention_projection_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_attention_projection_contract PRIVATE df_core df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME core.attention.scalar.${_suite} COMMAND df_attention_projection_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity wiring harness)
  df_add_python_test(core.attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_attention_projection_scalar.py"
    --exe "$<TARGET_FILE:df_attention_projection_exec>" --suite ${_suite})
endforeach()
df_add_python_test(core.attention.scalar.union
  "${CMAKE_CURRENT_SOURCE_DIR}/test_attention_projection_scalar.py"
  --exe "$<TARGET_FILE:df_attention_projection_exec>" --suite contract)

add_executable(df_attention_projection_ckpt_exec attention_projection_ckpt_exec.cpp)
target_include_directories(df_attention_projection_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_attention_projection_ckpt_exec PRIVATE df_core df_cxx_baseline df_sanitize)
if(DF_TEST_SCOPE STREQUAL "core")
  df_add_python_test(core.attention.ckpt "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_attention_projection.py"
    --exe "$<TARGET_FILE:df_attention_projection_ckpt_exec>")
endif()

# P0039 validates BF16 grouped contraction and the complete output projection.
add_executable(df_bf16_grouped_linear_exec bf16_grouped_linear_exec.cpp)
target_include_directories(df_bf16_grouped_linear_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_bf16_grouped_linear_exec PRIVATE df_core df_cxx_baseline df_sanitize)

add_executable(df_bf16_grouped_linear_consumer bf16_grouped_linear_consumer.cpp)
target_link_libraries(df_bf16_grouped_linear_consumer PRIVATE df_core df_cxx_baseline df_sanitize)
add_test(NAME core.bf16_grouped.scalar.consumer COMMAND df_bf16_grouped_linear_consumer)

add_executable(df_bf16_grouped_linear_contract bf16_grouped_linear_contract.cpp)
target_include_directories(df_bf16_grouped_linear_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_bf16_grouped_linear_contract PRIVATE df_core df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME core.bf16_grouped.scalar.${_suite}
    COMMAND df_bf16_grouped_linear_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity harness)
  df_add_python_test(core.bf16_grouped.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_bf16_grouped_linear_scalar.py"
    --exe "$<TARGET_FILE:df_bf16_grouped_linear_exec>" --suite ${_suite})
endforeach()

add_executable(df_attention_output_projection_exec attention_output_projection_exec.cpp)
target_include_directories(df_attention_output_projection_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_attention_output_projection_exec PRIVATE df_core df_cxx_baseline df_sanitize)

add_executable(df_attention_output_projection_consumer attention_output_projection_consumer.cpp)
target_link_libraries(df_attention_output_projection_consumer PRIVATE df_core df_cxx_baseline df_sanitize)
add_test(NAME core.attention_output.scalar.consumer COMMAND df_attention_output_projection_consumer)

add_executable(df_attention_output_projection_contract attention_output_projection_contract.cpp)
target_include_directories(df_attention_output_projection_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_attention_output_projection_contract PRIVATE df_core df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME core.attention_output.scalar.${_suite}
    COMMAND df_attention_output_projection_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity wiring harness)
  df_add_python_test(core.attention_output.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_attention_output_projection_scalar.py"
    --exe "$<TARGET_FILE:df_attention_output_projection_exec>" --suite ${_suite})
endforeach()
df_add_python_test(core.attention_output.scalar.union
  "${CMAKE_CURRENT_SOURCE_DIR}/test_attention_output_projection_scalar.py"
  --exe "$<TARGET_FILE:df_attention_output_projection_exec>" --suite contract)

add_executable(df_attention_output_projection_ckpt_exec attention_output_projection_ckpt_exec.cpp)
target_include_directories(df_attention_output_projection_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_attention_output_projection_ckpt_exec PRIVATE df_core df_quant df_cxx_baseline df_sanitize)
if(DF_TEST_SCOPE STREQUAL "core")
  df_add_python_test(core.attention_output.ckpt "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_attention_output_projection.py"
    --exe "$<TARGET_FILE:df_attention_output_projection_ckpt_exec>")
endif()

# P0040 exercises only the new fixed-model RoPE production boundary.
add_executable(df_rope_exec rope_exec.cpp)
target_include_directories(df_rope_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_rope_exec PRIVATE df_core df_cxx_baseline df_sanitize)

add_executable(df_rope_consumer rope_consumer.cpp)
target_link_libraries(df_rope_consumer PRIVATE df_core df_cxx_baseline df_sanitize)
add_test(NAME core.rope.scalar.consumer COMMAND df_rope_consumer)

add_executable(df_rope_contract rope_contract.cpp)
target_include_directories(df_rope_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_rope_contract PRIVATE df_core df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment numeric)
  add_test(NAME core.rope.scalar.${_suite} COMMAND df_rope_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity numeric wiring harness)
  df_add_python_test(core.rope.scalar.${_suite}_parity
    "${CMAKE_CURRENT_SOURCE_DIR}/test_rope_scalar.py"
    --exe "$<TARGET_FILE:df_rope_exec>" --suite ${_suite})
endforeach()

add_executable(df_router_consumer router_consumer.cpp)
target_link_libraries(df_router_consumer PRIVATE df_core df_cxx_baseline df_sanitize)
add_test(NAME core.router.consumer COMMAND df_router_consumer)
add_test(NAME core.moe.consumer COMMAND df_router_consumer --moe-only)
df_add_python_test(core.moe.parity "${CMAKE_CURRENT_SOURCE_DIR}/test_moe_scalar.py"
  --exe "$<TARGET_FILE:df_core_exec>" --suite production)
df_add_python_test(core.moe.harness "${CMAKE_CURRENT_SOURCE_DIR}/test_moe_scalar.py"
  --exe "$<TARGET_FILE:df_core_exec>" --suite harness)

add_executable(df_full_moe_consumer full_moe_consumer.cpp)
target_link_libraries(df_full_moe_consumer PRIVATE df_core df_cxx_baseline df_sanitize)
add_test(NAME core.full_moe.scalar.consumer COMMAND df_full_moe_consumer)

foreach(_suite IN ITEMS parity contract environment harness)
  df_add_python_test(core.full_moe.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_full_moe_scalar.py"
    --exe "$<TARGET_FILE:df_full_moe_exec>" --suite ${_suite})
endforeach()

# P0036 production mHC validation stays inside the existing core sanitizer scope.
add_executable(df_mhc_exec mhc_exec.cpp)
target_include_directories(df_mhc_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_mhc_exec PRIVATE df_core df_cxx_baseline df_sanitize)

add_executable(df_mhc_consumer mhc_consumer.cpp)
target_link_libraries(df_mhc_consumer PRIVATE df_core df_cxx_baseline df_sanitize)
add_test(NAME core.mhc.scalar.consumer COMMAND df_mhc_consumer)

add_executable(df_mhc_contract mhc_contract.cpp)
target_include_directories(df_mhc_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/core")
target_link_libraries(df_mhc_contract PRIVATE df_core df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME core.mhc.scalar.${_suite} COMMAND df_mhc_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity nonlinear wiring sensitivity harness)
  df_add_python_test(core.mhc.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_mhc_scalar.py"
    --exe "$<TARGET_FILE:df_mhc_exec>" --suite ${_suite})
endforeach()

if(NOT DF_TEST_SCOPE STREQUAL "core")
  df_add_python_test(core.compile_flags "${DF_COMPILE_FLAGS_CHECK}"
    --compile-commands "${PROJECT_BINARY_DIR}/compile_commands.json" --profile default)
endif()

foreach(_suite IN ITEMS parity contract harness)
  df_add_python_test(core.router.${_suite} "${CMAKE_CURRENT_SOURCE_DIR}/test_router_parity.py"
    --exe "$<TARGET_FILE:df_core_exec>" --suite ${_suite})
endforeach()
if(NOT DF_TEST_SCOPE STREQUAL "core")
  df_add_python_test(core.router.combination "${CMAKE_CURRENT_SOURCE_DIR}/test_router_parity.py"
    --exe "$<TARGET_FILE:df_core_exec>" --expert-exe "$<TARGET_FILE:df_quant_exec>"
    --suite combination)
endif()
