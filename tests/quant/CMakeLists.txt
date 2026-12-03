# Production quant consumers (P0010, P0011, P0013, P0017, P0019, P0028): the executor links df_quant only,
# never its sources.

add_executable(df_quant_exec quant_exec.cpp)
target_link_libraries(df_quant_exec PRIVATE df_quant df_cxx_baseline df_sanitize Threads::Threads)
target_include_directories(df_quant_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/quant")
# P0082: observe the engine's worker threads through the thread_probe.h hooks.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_link_options(df_quant_exec PRIVATE "-Wl,--wrap=pthread_create" "-Wl,--wrap=pthread_join")
endif()

foreach(_suite IN ITEMS parity contract harness)
  df_add_python_test(quant.codec.${_suite} "${CMAKE_CURRENT_SOURCE_DIR}/test_codec_parity.py"
    --exe "$<TARGET_FILE:df_quant_exec>" --suite ${_suite})
endforeach()

foreach(_suite IN ITEMS parity contract multiply harness)
  df_add_python_test(quant.dequant.${_suite} "${CMAKE_CURRENT_SOURCE_DIR}/test_dequant_parity.py"
    --exe "$<TARGET_FILE:df_quant_exec>" --suite ${_suite})
endforeach()

foreach(_suite IN ITEMS parity contract combination harness)
  df_add_python_test(quant.act_quant.${_suite} "${CMAKE_CURRENT_SOURCE_DIR}/test_act_quant_parity.py"
    --exe "$<TARGET_FILE:df_quant_exec>" --suite ${_suite})
endforeach()

add_executable(df_linear_consumer linear_consumer.cpp)
target_link_libraries(df_linear_consumer PRIVATE df_quant df_cxx_baseline df_sanitize)
add_test(NAME quant.linear.consumer COMMAND df_linear_consumer)

add_executable(df_swiglu_consumer swiglu_consumer.cpp)
target_link_libraries(df_swiglu_consumer PRIVATE df_quant df_cxx_baseline df_sanitize)
add_test(NAME quant.swiglu.consumer COMMAND df_swiglu_consumer)

add_executable(df_expert_consumer expert_consumer.cpp)
target_link_libraries(df_expert_consumer PRIVATE df_quant df_cxx_baseline df_sanitize)
add_test(NAME quant.expert.consumer COMMAND df_expert_consumer)

add_executable(df_fp8_dot_consumer fp8_dot_consumer.cpp)
target_link_libraries(df_fp8_dot_consumer PRIVATE df_quant df_cxx_baseline df_sanitize)
add_test(NAME quant.fp8_dot.consumer COMMAND df_fp8_dot_consumer)

foreach(_suite IN ITEMS parity contract environment harness)
  df_add_python_test(quant.fp8_dot.${_suite} "${CMAKE_CURRENT_SOURCE_DIR}/test_fp8_compute_parity.py"
    --exe "$<TARGET_FILE:df_quant_exec>" --suite ${_suite})
endforeach()

# Fixed-profile FP4 quantization: public consumption, storage/environment contract,
# and direct-reference parity through a dedicated executor (P0048).
add_executable(df_fp4_act_quant_exec fp4_act_quant_exec.cpp)
target_include_directories(df_fp4_act_quant_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/quant")
target_link_libraries(df_fp4_act_quant_exec PRIVATE df_quant df_cxx_baseline df_sanitize)

add_executable(df_fp4_act_quant_consumer fp4_act_quant_consumer.cpp)
target_link_libraries(df_fp4_act_quant_consumer PRIVATE df_quant df_cxx_baseline df_sanitize)
add_test(NAME quant.fp4_act_quant.scalar.consumer COMMAND df_fp4_act_quant_consumer)

add_executable(df_fp4_act_quant_contract fp4_act_quant_contract.cpp)
target_include_directories(df_fp4_act_quant_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/quant")
target_link_libraries(df_fp4_act_quant_contract PRIVATE df_quant df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME quant.fp4_act_quant.scalar.${_suite} COMMAND df_fp4_act_quant_contract --suite ${_suite})
endforeach()

foreach(_suite IN ITEMS parity harness)
  df_add_python_test(quant.fp4_act_quant.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_fp4_act_quant_scalar.py"
    --exe "$<TARGET_FILE:df_fp4_act_quant_exec>" --suite ${_suite})
endforeach()

# P0038 production FP8 matrix projection: public consumer, private contract and
# environment suites, and parity/harness through the dedicated executor.
add_executable(df_fp8_linear_exec fp8_linear_exec.cpp)
target_include_directories(df_fp8_linear_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/quant")
target_link_libraries(df_fp8_linear_exec PRIVATE df_quant df_cxx_baseline df_sanitize)

add_executable(df_fp8_linear_consumer fp8_linear_consumer.cpp)
target_link_libraries(df_fp8_linear_consumer PRIVATE df_quant df_cxx_baseline df_sanitize)
add_test(NAME quant.fp8_linear.scalar.consumer COMMAND df_fp8_linear_consumer)

add_executable(df_fp8_linear_contract fp8_linear_contract.cpp)
target_include_directories(df_fp8_linear_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/quant")
target_link_libraries(df_fp8_linear_contract PRIVATE df_quant df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME quant.fp8_linear.scalar.${_suite} COMMAND df_fp8_linear_contract --suite ${_suite})
endforeach()

foreach(_suite IN ITEMS parity harness)
  df_add_python_test(quant.fp8_linear.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_fp8_linear_scalar.py"
    --exe "$<TARGET_FILE:df_fp8_linear_exec>" --suite ${_suite})
endforeach()

add_executable(df_shared_expert_consumer shared_expert_consumer.cpp)
target_link_libraries(df_shared_expert_consumer PRIVATE df_quant df_cxx_baseline df_sanitize)
add_test(NAME quant.shared_expert.consumer COMMAND df_shared_expert_consumer)

foreach(_suite IN ITEMS parity contract environment harness)
  df_add_python_test(quant.shared_expert.${_suite} "${CMAKE_CURRENT_SOURCE_DIR}/test_shared_expert_parity.py"
    --exe "$<TARGET_FILE:df_quant_exec>" --suite ${_suite})
endforeach()

foreach(_suite IN ITEMS parity contract harness)
  df_add_python_test(quant.linear.${_suite} "${CMAKE_CURRENT_SOURCE_DIR}/test_linear_parity.py"
    --exe "$<TARGET_FILE:df_quant_exec>" --suite ${_suite})
endforeach()

foreach(_suite IN ITEMS parity contract harness)
  df_add_python_test(quant.swiglu.${_suite} "${CMAKE_CURRENT_SOURCE_DIR}/test_swiglu_parity.py"
    --exe "$<TARGET_FILE:df_quant_exec>" --suite ${_suite})
endforeach()

foreach(_suite IN ITEMS parity contract harness parallel)
  df_add_python_test(quant.expert.${_suite} "${CMAKE_CURRENT_SOURCE_DIR}/test_expert_parity.py"
    --exe "$<TARGET_FILE:df_quant_exec>" --suite ${_suite})
endforeach()

foreach(_suite IN ITEMS parity contract add harness)
  df_add_python_test(quant.compute.${_suite} "${CMAKE_CURRENT_SOURCE_DIR}/test_compute_parity.py"
    --exe "$<TARGET_FILE:df_quant_exec>" --suite ${_suite})
endforeach()

# D0061: measured over 60 s at 0.1.73.
df_golden(quant.swiglu.harness 65)
set_tests_properties(quant.swiglu.harness PROPERTIES PROCESSORS 3)
