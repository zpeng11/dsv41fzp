# P0041 production sparse-attention executor.

add_executable(df_sparse_attention_exec sparse_attention_exec.cpp)
target_include_directories(df_sparse_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_sparse_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity math environment)
  df_add_python_test(attn.sparse_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_sparse_attention_scalar.py"
    --exe "$<TARGET_FILE:df_sparse_attention_exec>" --suite ${_suite})
endforeach()

add_executable(df_swa_attention_exec swa_attention_exec.cpp)
target_include_directories(df_swa_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_swa_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
set(_cases_core
  --case ParityTests.
  --case RejectionTests.)
set(_cases_variants
  --case VariantTests.)
foreach(_shard IN ITEMS core variants)
  set(_test attn.swa_attention.scalar.parity.${_shard})
  df_add_python_test(${_test} "${CMAKE_CURRENT_SOURCE_DIR}/test_swa_attention_scalar.py"
    --exe "$<TARGET_FILE:df_swa_attention_exec>" --suite parity ${_cases_${_shard}})
  df_golden(${_test} 170)
endforeach()
foreach(_modes IN ITEMS "default;up" "down;zero" "ftz;daz;ftz_daz")
  list(GET _modes 0 _first)
  set(_args)
  foreach(_mode IN LISTS _modes)
    list(APPEND _args --mxcsr-mode ${_mode})
  endforeach()
  set(_test attn.swa_attention.scalar.environment.${_first})
  df_add_python_test(${_test} "${CMAKE_CURRENT_SOURCE_DIR}/test_swa_attention_scalar.py"
    --exe "$<TARGET_FILE:df_swa_attention_exec>" --suite environment ${_args})
  df_golden(${_test} 35)
endforeach()

add_executable(df_swa_sublayer_exec swa_sublayer_exec.cpp)
target_include_directories(df_swa_sublayer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_swa_sublayer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
set(_cases_core
  --case test_reduced_shape_parity_across_representative_positions
  --case test_nondefault_pre_and_position_reach_the_composition
  --case RejectionTests.)
set(_cases_variants
  --case test_wrong_wiring_completes_matches_reference_and_diverges
  --case test_wrong_current_publishes_the_stale_history_row
  --case test_skip_norm_feeds_the_collapsed_row_to_swa)
foreach(_shard IN ITEMS core variants)
  set(_test attn.swa_sublayer.scalar.parity.${_shard})
  df_add_python_test(${_test} "${CMAKE_CURRENT_SOURCE_DIR}/test_swa_sublayer_scalar.py"
    --exe "$<TARGET_FILE:df_swa_sublayer_exec>" --suite parity ${_cases_${_shard}})
  df_golden(${_test} 80)
endforeach()
foreach(_modes IN ITEMS "default;up" "down;zero" "ftz;daz;ftz_daz")
  list(GET _modes 0 _first)
  set(_args)
  foreach(_mode IN LISTS _modes)
    list(APPEND _args --mxcsr-mode ${_mode})
  endforeach()
  set(_test attn.swa_sublayer.scalar.environment.${_first})
  df_add_python_test(${_test} "${CMAKE_CURRENT_SOURCE_DIR}/test_swa_sublayer_scalar.py"
    --exe "$<TARGET_FILE:df_swa_sublayer_exec>" --suite environment ${_args})
  df_golden(${_test} 35)
endforeach()

add_executable(df_engram_exec engram_exec.cpp)
target_include_directories(df_engram_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_engram_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.engram.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_engram_scalar.py"
    --exe "$<TARGET_FILE:df_engram_exec>" --suite ${_suite})
endforeach()

add_executable(df_compressor_exec compressor_exec.cpp)
target_include_directories(df_compressor_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressor_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.compressor.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_compressor_scalar.py"
    --exe "$<TARGET_FILE:df_compressor_exec>" --suite ${_suite})
endforeach()

add_executable(df_compressed_kv_exec compressed_kv_exec.cpp)
target_include_directories(df_compressed_kv_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_kv_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.compressed_kv.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_compressed_kv_scalar.py"
    --exe "$<TARGET_FILE:df_compressed_kv_exec>" --suite ${_suite})
endforeach()

add_executable(df_full_indexer_exec full_indexer_exec.cpp)
target_include_directories(df_full_indexer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_full_indexer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.full_indexer.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_full_indexer_scalar.py"
    --exe "$<TARGET_FILE:df_full_indexer_exec>" --suite ${_suite})
endforeach()

add_executable(df_compressed_attention_exec compressed_attention_exec.cpp)
target_include_directories(df_compressed_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.compressed_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_compressed_attention_scalar.py"
    --exe "$<TARGET_FILE:df_compressed_attention_exec>" --suite ${_suite})
endforeach()

add_executable(df_compressed_attention_runtime_exec compressed_attention_runtime_exec.cpp)
target_include_directories(df_compressed_attention_runtime_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_compressed_attention_runtime_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.compressed_attention_runtime.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_compressed_attention_runtime_scalar.py"
    --exe "$<TARGET_FILE:df_compressed_attention_runtime_exec>" --suite ${_suite})
endforeach()

add_executable(df_reuse_compressed_attention_exec reuse_compressed_attention_exec.cpp)
target_include_directories(df_reuse_compressed_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reuse_compressed_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.reuse_compressed_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_reuse_compressed_attention_scalar.py"
    --exe "$<TARGET_FILE:df_reuse_compressed_attention_exec>" --suite ${_suite})
endforeach()

add_executable(df_reuse_compressed_attention_ckpt_exec reuse_compressed_attention_ckpt_exec.cpp)
target_include_directories(df_reuse_compressed_attention_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reuse_compressed_attention_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.reuse_compressed_attention.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_spec.py"
  --spec ratio2_full_reuse --exe "$<TARGET_FILE:df_reuse_compressed_attention_ckpt_exec>")

add_executable(df_candidate_indexer_exec candidate_indexer_exec.cpp)
target_include_directories(df_candidate_indexer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_candidate_indexer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.candidate_indexer.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_candidate_indexer_scalar.py"
    --exe "$<TARGET_FILE:df_candidate_indexer_exec>" --suite ${_suite})
endforeach()

add_executable(df_ratio1_kv_exec ratio1_kv_exec.cpp)
target_include_directories(df_ratio1_kv_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_kv_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.ratio1_kv.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_kv_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_kv_exec>" --suite ${_suite})
endforeach()

# P0056 explicit-pool Reindex production entry.
add_executable(df_reindex_indexer_exec reindex_indexer_exec.cpp)
target_include_directories(df_reindex_indexer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_indexer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.reindex_indexer.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_reindex_indexer_scalar.py"
    --exe "$<TARGET_FILE:df_reindex_indexer_exec>" --suite ${_suite})
endforeach()

add_executable(df_ratio1_attention_exec ratio1_attention_exec.cpp)
target_include_directories(df_ratio1_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.ratio1_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_attention_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_attention_exec>" --suite ${_suite})
endforeach()

add_executable(df_ratio1_reuse_attention_exec ratio1_reuse_attention_exec.cpp)
target_include_directories(df_ratio1_reuse_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.ratio1_reuse_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_reuse_attention_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_reuse_attention_exec>" --suite ${_suite})
endforeach()

add_executable(df_reindex_attention_exec reindex_attention_exec.cpp)
target_include_directories(df_reindex_attention_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_attention_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.reindex_attention.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_reindex_attention_scalar.py"
    --exe "$<TARGET_FILE:df_reindex_attention_exec>" --suite ${_suite})
endforeach()

# P0064 ratio-1 Full residual sublayer production and upper-reference parity.
add_executable(df_ratio1_attention_sublayer_exec ratio1_attention_sublayer_exec.cpp)
target_include_directories(df_ratio1_attention_sublayer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_sublayer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.ratio1_attention_sublayer.scalar.parity
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_attention_sublayer_scalar.py"
  --exe "$<TARGET_FILE:df_ratio1_attention_sublayer_exec>" --suite parity)

add_executable(df_ratio1_reuse_attention_runtime_exec ratio1_reuse_attention_runtime_exec.cpp)
target_include_directories(df_ratio1_reuse_attention_runtime_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_runtime_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.ratio1_reuse_attention_runtime.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_reuse_attention_runtime_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_reuse_attention_runtime_exec>" --suite ${_suite})
endforeach()

# P0066 Reuse residual sublayer production and shared upper-reference parity.
add_executable(df_ratio1_reuse_attention_sublayer_exec ratio1_reuse_attention_sublayer_exec.cpp)
target_include_directories(df_ratio1_reuse_attention_sublayer_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_sublayer_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.ratio1_reuse_attention_sublayer.scalar.parity
  "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_reuse_attention_sublayer_scalar.py"
  --exe "$<TARGET_FILE:df_ratio1_reuse_attention_sublayer_exec>" --suite parity)

add_executable(df_ratio1_attention_runtime_exec ratio1_attention_runtime_exec.cpp)
target_include_directories(df_ratio1_attention_runtime_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_attention_runtime_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.ratio1_attention_runtime.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ratio1_attention_runtime_scalar.py"
    --exe "$<TARGET_FILE:df_ratio1_attention_runtime_exec>" --suite ${_suite})
endforeach()

add_executable(df_reindex_attention_runtime_exec reindex_attention_runtime_exec.cpp)
target_include_directories(df_reindex_attention_runtime_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_reindex_attention_runtime_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
foreach(_suite IN ITEMS parity environment)
  df_add_python_test(attn.reindex_attention_runtime.scalar.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_reindex_attention_runtime_scalar.py"
    --exe "$<TARGET_FILE:df_reindex_attention_runtime_exec>" --suite ${_suite})
endforeach()

add_executable(df_ratio1_reuse_attention_runtime_ckpt_exec ratio1_reuse_attention_runtime_ckpt_exec.cpp)
target_include_directories(df_ratio1_reuse_attention_runtime_ckpt_exec PRIVATE "${PROJECT_SOURCE_DIR}/src/attn")
target_link_libraries(df_ratio1_reuse_attention_runtime_ckpt_exec PRIVATE df_attn df_cxx_baseline df_sanitize)
df_add_python_test(attn.ratio1_reuse_attention_runtime.ckpt
  "${PROJECT_SOURCE_DIR}/tests/tools/test_ckpt_spec.py"
  --spec ratio1_runtime_chain --exe "$<TARGET_FILE:df_ratio1_reuse_attention_runtime_ckpt_exec>")

# P0079 caller-side row supply and its public boundary.
foreach(_target IN ITEMS engram_lookup_exec engram_lookup_boundary)
  add_executable(df_${_target} ${_target}.cpp)
  target_link_libraries(df_${_target} PRIVATE df_attn df_cxx_baseline df_sanitize)
endforeach()
target_include_directories(df_engram_lookup_exec PRIVATE
  "${PROJECT_SOURCE_DIR}/src/attn")
if(DF_SANITIZE)
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" -print-file-name=libasan.so
    OUTPUT_VARIABLE _lookup_asan_library OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
endif()
foreach(_target IN ITEMS engram_lookup_exec engram_lookup_boundary)
  set(_lookup_${_target} "$<TARGET_FILE:df_${_target}>")
  if(DF_SANITIZE)
    set(_lookup_${_target} "${CMAKE_CURRENT_BINARY_DIR}/${_target}_sanitized")
    file(GENERATE OUTPUT "${_lookup_${_target}}" CONTENT
      "#!/bin/sh\nexport LD_PRELOAD=\"${_lookup_asan_library}\"\nexport ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:exitcode=86\nexport UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1\nexec \"$<TARGET_FILE:df_${_target}>\" \"$@\"\n"
      FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  endif()
endforeach()
df_add_python_test(attn.engram_lookup.reference
  "${CMAKE_CURRENT_SOURCE_DIR}/test_engram_lookup_reference.py")
df_add_python_test(attn.engram_lookup.parity
  "${CMAKE_CURRENT_SOURCE_DIR}/test_engram_lookup.py"
  --exe "${_lookup_engram_lookup_exec}" --suite parity)
foreach(_suite IN ITEMS consumer contract)
  df_add_python_test(attn.engram_lookup.${_suite}
    "${CMAKE_CURRENT_SOURCE_DIR}/test_engram_lookup.py"
    --boundary "${_lookup_engram_lookup_boundary}" --suite ${_suite})
endforeach()
