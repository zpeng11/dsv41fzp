# P0041 production sparse-attention executor, public consumer and contract suites.

add_executable(df_sparse_attention_exec sparse_attention_exec.cpp)
target_include_directories(df_sparse_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_sparse_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_sparse_attention_consumer sparse_attention_consumer.cpp)
target_link_libraries(df_sparse_attention_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.sparse_attention.scalar.consumer COMMAND df_sparse_attention_consumer)

add_executable(df_sparse_attention_contract sparse_attention_contract.cpp)
target_include_directories(df_sparse_attention_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_sparse_attention_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.sparse_attention.scalar.${_suite}
    COMMAND df_sparse_attention_contract --suite ${_suite})
endforeach()

foreach(_suite IN ITEMS parity math harness)
  df_add_python_test(attn.sparse_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_sparse_attention_scalar.py"
    --exe "$<TARGET_FILE:df_sparse_attention_exec>" --suite ${_suite})
endforeach()
df_add_python_test(attn.sparse_attention.scalar.contract_parity
  "${CMAKE_CURRENT_SOURCE_DIR}/test_sparse_attention_scalar.py"
  --exe "$<TARGET_FILE:df_sparse_attention_exec>" --suite contract)

add_executable(df_sparse_attention_ckpt_exec sparse_attention_ckpt_exec.cpp)
target_include_directories(df_sparse_attention_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_sparse_attention_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.sparse_attention.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_sparse_attention.py"
  --exe "$<TARGET_FILE:df_sparse_attention_ckpt_exec>")

add_executable(df_swa_attention_exec swa_attention_exec.cpp)
target_include_directories(df_swa_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_swa_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_swa_attention_consumer swa_attention_consumer.cpp)
target_link_libraries(df_swa_attention_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.swa_attention.scalar.consumer COMMAND df_swa_attention_consumer)

add_executable(df_swa_attention_contract swa_attention_contract.cpp)
target_include_directories(df_swa_attention_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_swa_attention_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.swa_attention.scalar.${_suite}
    COMMAND df_swa_attention_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract harness)
  df_add_python_test(attn.swa_attention.scalar.${_suite}_parity
    "${CMAKE_CURRENT_SOURCE_DIR}/test_swa_attention_scalar.py"
    --exe "$<TARGET_FILE:df_swa_attention_exec>" --suite ${_suite})
endforeach()

add_executable(df_swa_attention_ckpt_exec swa_attention_ckpt_exec.cpp)
target_include_directories(df_swa_attention_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_swa_attention_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.swa_attention.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_swa_attention.py"
  --exe "$<TARGET_FILE:df_swa_attention_ckpt_exec>")

add_executable(df_swa_sublayer_exec swa_sublayer_exec.cpp)
target_include_directories(df_swa_sublayer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_swa_sublayer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_swa_sublayer_consumer swa_sublayer_consumer.cpp)
target_link_libraries(df_swa_sublayer_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.swa_sublayer.scalar.consumer COMMAND df_swa_sublayer_consumer)

add_executable(df_swa_sublayer_contract swa_sublayer_contract.cpp)
target_include_directories(df_swa_sublayer_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_swa_sublayer_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.swa_sublayer.scalar.${_suite}
    COMMAND df_swa_sublayer_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract harness)
  df_add_python_test(attn.swa_sublayer.scalar.${_suite}_parity
    "${CMAKE_CURRENT_SOURCE_DIR}/test_swa_sublayer_scalar.py"
    --exe "$<TARGET_FILE:df_swa_sublayer_exec>" --suite ${_suite})
endforeach()

add_executable(df_swa_sublayer_ckpt_exec swa_sublayer_ckpt_exec.cpp)
target_include_directories(df_swa_sublayer_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_swa_sublayer_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.swa_sublayer.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_swa_sublayer.py"
  --exe "$<TARGET_FILE:df_swa_sublayer_ckpt_exec>")

add_executable(df_engram_exec engram_exec.cpp)
target_include_directories(df_engram_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_engram_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_engram_consumer engram_consumer.cpp)
target_link_libraries(df_engram_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.engram.scalar.consumer COMMAND df_engram_consumer)

add_executable(df_engram_contract engram_contract.cpp)
target_include_directories(df_engram_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_engram_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.engram.scalar.${_suite}
    COMMAND df_engram_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract harness)
  df_add_python_test(attn.engram.scalar.${_suite}_parity
    "${CMAKE_CURRENT_SOURCE_DIR}/test_engram_scalar.py"
    --exe "$<TARGET_FILE:df_engram_exec>" --suite ${_suite})
endforeach()

add_executable(df_engram_ckpt_exec engram_ckpt_exec.cpp)
target_include_directories(df_engram_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_engram_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.engram.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_engram.py"
  --exe "$<TARGET_FILE:df_engram_ckpt_exec>")

add_executable(df_compressor_exec compressor_exec.cpp)
target_include_directories(df_compressor_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressor_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_compressor_consumer compressor_consumer.cpp)
target_link_libraries(df_compressor_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.compressor.scalar.consumer COMMAND df_compressor_consumer)

add_executable(df_compressor_contract compressor_contract.cpp)
target_include_directories(df_compressor_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressor_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.compressor.scalar.${_suite}
    COMMAND df_compressor_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.compressor.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_compressor_scalar.py"
    --exe "$<TARGET_FILE:df_compressor_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_compressed_kv_exec compressed_kv_exec.cpp)
target_include_directories(df_compressed_kv_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_kv_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_compressed_kv_consumer compressed_kv_consumer.cpp)
target_link_libraries(df_compressed_kv_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.compressed_kv.scalar.consumer COMMAND df_compressed_kv_consumer)

add_executable(df_compressed_kv_contract compressed_kv_contract.cpp)
target_include_directories(df_compressed_kv_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_kv_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.compressed_kv.scalar.${_suite}
    COMMAND df_compressed_kv_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.compressed_kv.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_compressed_kv_scalar.py"
    --exe "$<TARGET_FILE:df_compressed_kv_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_full_indexer_exec full_indexer_exec.cpp)
target_include_directories(df_full_indexer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_full_indexer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_full_indexer_consumer full_indexer_consumer.cpp)
target_link_libraries(df_full_indexer_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.full_indexer.scalar.consumer COMMAND df_full_indexer_consumer)

add_executable(df_full_indexer_contract full_indexer_contract.cpp)
target_include_directories(df_full_indexer_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_full_indexer_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.full_indexer.scalar.${_suite}
    COMMAND df_full_indexer_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.full_indexer.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_full_indexer_scalar.py"
    --exe "$<TARGET_FILE:df_full_indexer_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_full_indexer_ckpt_exec full_indexer_ckpt_exec.cpp)
target_include_directories(df_full_indexer_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_full_indexer_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.full_indexer.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_full_indexer.py"
  --exe "$<TARGET_FILE:df_full_indexer_ckpt_exec>")

add_executable(df_compressed_kv_ckpt_exec compressed_kv_ckpt_exec.cpp)
target_include_directories(df_compressed_kv_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_kv_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.compressed_kv.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_compressed_kv.py"
  --exe "$<TARGET_FILE:df_compressed_kv_ckpt_exec>")

add_executable(df_compressed_attention_exec compressed_attention_exec.cpp)
target_include_directories(df_compressed_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_compressed_attention_consumer compressed_attention_consumer.cpp)
target_link_libraries(df_compressed_attention_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.compressed_attention.scalar.consumer COMMAND df_compressed_attention_consumer)

add_executable(df_compressed_attention_contract compressed_attention_contract.cpp)
target_include_directories(df_compressed_attention_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_attention_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.compressed_attention.scalar.${_suite}
    COMMAND df_compressed_attention_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.compressed_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_compressed_attention_scalar.py"
    --exe "$<TARGET_FILE:df_compressed_attention_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_compressed_attention_ckpt_exec compressed_attention_ckpt_exec.cpp)
target_include_directories(df_compressed_attention_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_attention_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.compressed_attention.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_compressed_attention.py"
  --exe "$<TARGET_FILE:df_compressed_attention_ckpt_exec>")

add_executable(df_compressed_attention_runtime_exec compressed_attention_runtime_exec.cpp)
target_include_directories(df_compressed_attention_runtime_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_attention_runtime_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_compressed_attention_runtime_consumer compressed_attention_runtime_consumer.cpp)
target_link_libraries(df_compressed_attention_runtime_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.compressed_attention_runtime.scalar.consumer COMMAND df_compressed_attention_runtime_consumer)

add_executable(df_compressed_attention_runtime_contract compressed_attention_runtime_contract.cpp)
target_include_directories(df_compressed_attention_runtime_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_attention_runtime_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.compressed_attention_runtime.scalar.${_suite}
    COMMAND df_compressed_attention_runtime_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.compressed_attention_runtime.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_compressed_attention_runtime_scalar.py"
    --exe "$<TARGET_FILE:df_compressed_attention_runtime_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_compressed_attention_runtime_ckpt_exec compressed_attention_runtime_ckpt_exec.cpp)
target_include_directories(df_compressed_attention_runtime_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_attention_runtime_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.compressed_attention_runtime.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_compressed_attention_runtime.py"
  --exe "$<TARGET_FILE:df_compressed_attention_runtime_ckpt_exec>")

add_executable(df_reuse_compressed_attention_exec reuse_compressed_attention_exec.cpp)
target_include_directories(df_reuse_compressed_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reuse_compressed_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_reuse_compressed_attention_consumer reuse_compressed_attention_consumer.cpp)
target_link_libraries(df_reuse_compressed_attention_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.reuse_compressed_attention.scalar.consumer COMMAND df_reuse_compressed_attention_consumer)

add_executable(df_reuse_compressed_attention_contract reuse_compressed_attention_contract.cpp)
target_include_directories(df_reuse_compressed_attention_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reuse_compressed_attention_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.reuse_compressed_attention.scalar.${_suite}
    COMMAND df_reuse_compressed_attention_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.reuse_compressed_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_reuse_compressed_attention_scalar.py"
    --exe "$<TARGET_FILE:df_reuse_compressed_attention_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_reuse_compressed_attention_ckpt_exec reuse_compressed_attention_ckpt_exec.cpp)
target_include_directories(df_reuse_compressed_attention_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reuse_compressed_attention_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.reuse_compressed_attention.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_reuse_compressed_attention.py"
  --exe "$<TARGET_FILE:df_reuse_compressed_attention_ckpt_exec>")

add_executable(df_candidate_indexer_exec candidate_indexer_exec.cpp)
target_include_directories(df_candidate_indexer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_candidate_indexer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_candidate_indexer_consumer candidate_indexer_consumer.cpp)
target_link_libraries(df_candidate_indexer_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.candidate_indexer.scalar.consumer COMMAND df_candidate_indexer_consumer)

add_executable(df_candidate_indexer_contract candidate_indexer_contract.cpp)
target_include_directories(df_candidate_indexer_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_candidate_indexer_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.candidate_indexer.scalar.${_suite}
    COMMAND df_candidate_indexer_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.candidate_indexer.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_candidate_indexer_scalar.py"
    --exe "$<TARGET_FILE:df_candidate_indexer_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_ratio1_kv_exec ratio1_kv_exec.cpp)
target_include_directories(df_ratio1_kv_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_kv_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_ratio1_kv_consumer ratio1_kv_consumer.cpp)
target_link_libraries(df_ratio1_kv_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.ratio1_kv.scalar.consumer COMMAND df_ratio1_kv_consumer)

add_executable(df_ratio1_kv_contract ratio1_kv_contract.cpp)
target_include_directories(df_ratio1_kv_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_kv_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment certification)
  add_test(NAME attn.ratio1_kv.scalar.${_suite}
    COMMAND df_ratio1_kv_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.ratio1_kv.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_kv_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_kv_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_ratio1_kv_ckpt_exec ratio1_kv_ckpt_exec.cpp)
target_include_directories(df_ratio1_kv_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_kv_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.ratio1_kv.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_ratio1_kv.py"
  --exe "$<TARGET_FILE:df_ratio1_kv_ckpt_exec>")

# P0056 explicit-pool Reindex production entry and incremental validation.
add_executable(df_reindex_indexer_exec reindex_indexer_exec.cpp)
target_include_directories(df_reindex_indexer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_indexer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_reindex_indexer_consumer reindex_indexer_consumer.cpp)
target_link_libraries(df_reindex_indexer_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.reindex_indexer.scalar.consumer COMMAND df_reindex_indexer_consumer)

add_executable(df_reindex_indexer_contract reindex_indexer_contract.cpp)
target_include_directories(df_reindex_indexer_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_indexer_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment)
  add_test(NAME attn.reindex_indexer.scalar.${_suite}
    COMMAND df_reindex_indexer_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.reindex_indexer.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_reindex_indexer_scalar.py"
    --exe "$<TARGET_FILE:df_reindex_indexer_exec>" --suite ${_driver_suite})
endforeach()

# P0056 test-only source-to-Reindex checkpoint handoff.
add_executable(df_reindex_indexer_ckpt_exec reindex_indexer_ckpt_exec.cpp)
target_include_directories(df_reindex_indexer_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_indexer_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.reindex_indexer.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_reindex_indexer.py"
  --exe "$<TARGET_FILE:df_reindex_indexer_ckpt_exec>")

add_executable(df_candidate_indexer_ckpt_exec candidate_indexer_ckpt_exec.cpp)
target_include_directories(df_candidate_indexer_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_candidate_indexer_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.candidate_indexer.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_candidate_indexer.py"
  --exe "$<TARGET_FILE:df_candidate_indexer_ckpt_exec>")

add_executable(df_ratio1_attention_exec ratio1_attention_exec.cpp)
target_include_directories(df_ratio1_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_ratio1_attention_consumer ratio1_attention_consumer.cpp)
target_link_libraries(df_ratio1_attention_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.ratio1_attention.scalar.consumer COMMAND df_ratio1_attention_consumer)

add_executable(df_ratio1_attention_contract ratio1_attention_contract.cpp)
target_include_directories(df_ratio1_attention_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment certification)
  add_test(NAME attn.ratio1_attention.scalar.${_suite}
    COMMAND df_ratio1_attention_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.ratio1_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_attention_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_attention_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_ratio1_reuse_attention_exec ratio1_reuse_attention_exec.cpp)
target_include_directories(df_ratio1_reuse_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_ratio1_reuse_attention_consumer ratio1_reuse_attention_consumer.cpp)
target_link_libraries(df_ratio1_reuse_attention_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.ratio1_reuse_attention.scalar.consumer COMMAND df_ratio1_reuse_attention_consumer)

add_executable(df_ratio1_reuse_attention_contract ratio1_reuse_attention_contract.cpp)
target_include_directories(df_ratio1_reuse_attention_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment certification)
  add_test(NAME attn.ratio1_reuse_attention.scalar.${_suite}
    COMMAND df_ratio1_reuse_attention_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.ratio1_reuse_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_reuse_attention_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_reuse_attention_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_reindex_attention_exec reindex_attention_exec.cpp)
target_include_directories(df_reindex_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_reindex_attention_consumer reindex_attention_consumer.cpp)
target_link_libraries(df_reindex_attention_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.reindex_attention.scalar.consumer COMMAND df_reindex_attention_consumer)

add_executable(df_reindex_attention_contract reindex_attention_contract.cpp)
target_include_directories(df_reindex_attention_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_attention_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment certification)
  add_test(NAME attn.reindex_attention.scalar.${_suite}
    COMMAND df_reindex_attention_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.reindex_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_reindex_attention_scalar.py"
    --exe "$<TARGET_FILE:df_reindex_attention_exec>" --suite ${_driver_suite})
endforeach()

# P0064 ratio-1 Full residual sublayer production and upper-reference parity.
add_executable(df_ratio1_attention_sublayer_exec ratio1_attention_sublayer_exec.cpp)
target_include_directories(df_ratio1_attention_sublayer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_sublayer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_ratio1_attention_sublayer_consumer ratio1_attention_sublayer_consumer.cpp)
target_link_libraries(df_ratio1_attention_sublayer_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.ratio1_attention_sublayer.scalar.consumer COMMAND df_ratio1_attention_sublayer_consumer)

add_executable(df_ratio1_attention_sublayer_contract ratio1_attention_sublayer_contract.cpp)
target_include_directories(df_ratio1_attention_sublayer_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_sublayer_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment certification)
  add_test(NAME attn.ratio1_attention_sublayer.scalar.${_suite}
    COMMAND df_ratio1_attention_sublayer_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.ratio1_attention_sublayer.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_attention_sublayer_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_attention_sublayer_exec>" --suite ${_driver_suite})
endforeach()

# P0064 layer.20 real-weight checkpoint continuation for the ratio-1 sublayer.
add_executable(df_ratio1_attention_sublayer_ckpt_exec ratio1_attention_sublayer_ckpt_exec.cpp)
target_include_directories(df_ratio1_attention_sublayer_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_sublayer_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.ratio1_attention_sublayer.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_ratio1_attention_sublayer.py"
  --exe "$<TARGET_FILE:df_ratio1_attention_sublayer_ckpt_exec>")

add_executable(df_ratio1_reuse_attention_runtime_exec ratio1_reuse_attention_runtime_exec.cpp)
target_include_directories(df_ratio1_reuse_attention_runtime_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_runtime_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_ratio1_reuse_attention_runtime_consumer ratio1_reuse_attention_runtime_consumer.cpp)
target_link_libraries(df_ratio1_reuse_attention_runtime_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.ratio1_reuse_attention_runtime.scalar.consumer COMMAND df_ratio1_reuse_attention_runtime_consumer)

add_executable(df_ratio1_reuse_attention_runtime_contract ratio1_reuse_attention_runtime_contract.cpp)
target_include_directories(df_ratio1_reuse_attention_runtime_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_runtime_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment certification)
  add_test(NAME attn.ratio1_reuse_attention_runtime.scalar.${_suite}
    COMMAND df_ratio1_reuse_attention_runtime_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.ratio1_reuse_attention_runtime.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_reuse_attention_runtime_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_reuse_attention_runtime_exec>" --suite ${_driver_suite})
endforeach()

# P0066 Reuse residual sublayer production and shared upper-reference parity.
add_executable(df_ratio1_reuse_attention_sublayer_exec ratio1_reuse_attention_sublayer_exec.cpp)
target_include_directories(df_ratio1_reuse_attention_sublayer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_sublayer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_ratio1_reuse_attention_sublayer_consumer ratio1_reuse_attention_sublayer_consumer.cpp)
target_link_libraries(df_ratio1_reuse_attention_sublayer_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.ratio1_reuse_attention_sublayer.scalar.consumer COMMAND df_ratio1_reuse_attention_sublayer_consumer)

add_executable(df_ratio1_reuse_attention_sublayer_contract ratio1_reuse_attention_sublayer_contract.cpp)
target_include_directories(df_ratio1_reuse_attention_sublayer_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_sublayer_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment certification resources)
  add_test(NAME attn.ratio1_reuse_attention_sublayer.scalar.${_suite}
    COMMAND df_ratio1_reuse_attention_sublayer_contract --suite ${_suite})
endforeach()
add_executable(df_ratio1_reuse_attention_sublayer_boundaries ratio1_reuse_attention_sublayer_boundaries.cpp)
target_include_directories(df_ratio1_reuse_attention_sublayer_boundaries PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_sublayer_boundaries PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS storage environment)
  add_test(NAME attn.ratio1_reuse_attention_sublayer.boundary.${_suite}
    COMMAND df_ratio1_reuse_attention_sublayer_boundaries --suite ${_suite})
endforeach()
df_add_python_test(attn.ratio1_reuse_attention_sublayer.scalar.parity
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_reuse_attention_sublayer_scalar.py"
  --exe "$<TARGET_FILE:df_ratio1_reuse_attention_sublayer_exec>" --suite parity)
add_test(NAME attn.ratio1_reuse_attention_sublayer.boundary.hc_post
  COMMAND df_ratio1_reuse_attention_sublayer_boundaries --suite hc-post)

add_executable(df_ratio1_reuse_attention_sublayer_ckpt_exec ratio1_reuse_attention_sublayer_ckpt_exec.cpp)
target_include_directories(df_ratio1_reuse_attention_sublayer_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_sublayer_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.ratio1_reuse_attention_sublayer.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_ratio1_reuse_attention_sublayer.py"
  --exe "$<TARGET_FILE:df_ratio1_reuse_attention_sublayer_ckpt_exec>")

add_executable(df_ratio1_reuse_attention_ckpt_exec ratio1_reuse_attention_ckpt_exec.cpp)
target_include_directories(df_ratio1_reuse_attention_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.ratio1_reuse_attention.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_ratio1_reuse_attention.py"
  --exe "$<TARGET_FILE:df_ratio1_reuse_attention_ckpt_exec>")

add_executable(df_reindex_attention_ckpt_exec reindex_attention_ckpt_exec.cpp)
target_include_directories(df_reindex_attention_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_attention_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.reindex_attention.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_reindex_attention.py"
  --exe "$<TARGET_FILE:df_reindex_attention_ckpt_exec>")

add_executable(df_ratio1_attention_runtime_exec ratio1_attention_runtime_exec.cpp)
target_include_directories(df_ratio1_attention_runtime_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_runtime_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_ratio1_attention_runtime_consumer ratio1_attention_runtime_consumer.cpp)
target_link_libraries(df_ratio1_attention_runtime_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.ratio1_attention_runtime.scalar.consumer COMMAND df_ratio1_attention_runtime_consumer)

add_executable(df_ratio1_attention_runtime_contract ratio1_attention_runtime_contract.cpp)
target_include_directories(df_ratio1_attention_runtime_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_runtime_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment certification)
  add_test(NAME attn.ratio1_attention_runtime.scalar.${_suite}
    COMMAND df_ratio1_attention_runtime_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.ratio1_attention_runtime.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_attention_runtime_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_attention_runtime_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_reindex_attention_runtime_exec reindex_attention_runtime_exec.cpp)
target_include_directories(df_reindex_attention_runtime_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_attention_runtime_exec PRIVATE df_attn df_cxx_baseline df_sanitize)

add_executable(df_reindex_attention_runtime_consumer reindex_attention_runtime_consumer.cpp)
target_link_libraries(df_reindex_attention_runtime_consumer PRIVATE df_attn df_cxx_baseline df_sanitize)
add_test(NAME attn.reindex_attention_runtime.scalar.consumer COMMAND df_reindex_attention_runtime_consumer)

add_executable(df_reindex_attention_runtime_contract reindex_attention_runtime_contract.cpp)
target_include_directories(df_reindex_attention_runtime_contract PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_attention_runtime_contract PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS contract environment certification)
  add_test(NAME attn.reindex_attention_runtime.scalar.${_suite}
    COMMAND df_reindex_attention_runtime_contract --suite ${_suite})
endforeach()
foreach(_suite IN ITEMS parity contract_parity harness)
  if(_suite STREQUAL "contract_parity")
    set(_driver_suite contract)
  else()
    set(_driver_suite ${_suite})
  endif()
  df_add_python_test(attn.reindex_attention_runtime.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_reindex_attention_runtime_scalar.py"
    --exe "$<TARGET_FILE:df_reindex_attention_runtime_exec>" --suite ${_driver_suite})
endforeach()

add_executable(df_ratio1_reuse_attention_runtime_ckpt_exec ratio1_reuse_attention_runtime_ckpt_exec.cpp)
target_include_directories(df_ratio1_reuse_attention_runtime_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_runtime_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.ratio1_reuse_attention_runtime.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_ratio1_reuse_attention_runtime.py"
  --exe "$<TARGET_FILE:df_ratio1_reuse_attention_runtime_ckpt_exec>")

add_executable(df_reindex_attention_runtime_ckpt_exec reindex_attention_runtime_ckpt_exec.cpp)
target_include_directories(df_reindex_attention_runtime_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_attention_runtime_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.reindex_attention_runtime.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_reindex_attention_runtime.py"
  --exe "$<TARGET_FILE:df_reindex_attention_runtime_ckpt_exec>")

add_executable(df_ratio1_attention_runtime_ckpt_exec ratio1_attention_runtime_ckpt_exec.cpp)
target_include_directories(df_ratio1_attention_runtime_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_runtime_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.ratio1_attention_runtime.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_ratio1_attention_runtime.py"
  --exe "$<TARGET_FILE:df_ratio1_attention_runtime_ckpt_exec>")

add_executable(df_ratio1_attention_ckpt_exec ratio1_attention_ckpt_exec.cpp)
target_include_directories(df_ratio1_attention_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.ratio1_attention.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_ratio1_attention.py"
  --exe "$<TARGET_FILE:df_ratio1_attention_ckpt_exec>")

add_executable(df_compressor_ckpt_exec compressor_ckpt_exec.cpp)
target_include_directories(df_compressor_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressor_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.compressor.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_compressor.py"
  --exe "$<TARGET_FILE:df_compressor_ckpt_exec>")
