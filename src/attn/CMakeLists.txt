# P0041 production single-query sparse attention.
add_library(df_attn STATIC sparse_attention.cpp sparse_attention_detail.h
  sparse_attention_math.cpp sparse_attention_math.h
  swa_attention.cpp swa_attention_detail.h
  swa_sublayer.cpp swa_sublayer_detail.h
  engram.cpp engram_detail.h engram_lookup.cpp
  compressor.cpp compressor_detail.h
  compressed_kv.cpp compressed_kv_detail.h
  full_indexer.cpp full_indexer_detail.h
  ratio1_index_k.cpp ratio1_index_k_detail.h
  ratio1_kv.cpp ratio1_kv_detail.h
  candidate_indexer.cpp candidate_indexer_detail.h
  reindex_indexer.cpp reindex_indexer_detail.h
  compressed_attention.cpp compressed_attention_detail.h
  attn_preflight.h
  compressed_attention_runtime.cpp compressed_attention_runtime_detail.h
  reuse_compressed_attention.cpp reuse_compressed_attention_detail.h
  ratio1_attention.cpp ratio1_attention_detail.h
  ratio1_attention_runtime.cpp ratio1_attention_runtime_detail.h
  ratio1_attention_sublayer.cpp ratio1_attention_sublayer_detail.h
  reindex_attention.cpp reindex_attention_detail.h
  reindex_attention_runtime.cpp reindex_attention_runtime_detail.h
  ratio1_reuse_attention.cpp ratio1_reuse_attention_detail.h
  ratio1_reuse_attention_runtime.cpp ratio1_reuse_attention_runtime_detail.h
  ratio1_reuse_attention_sublayer.cpp ratio1_reuse_attention_sublayer_detail.h
  ratio1_reuse_attention_handoff.cpp
  compressed_attention_core.cpp compressed_attention_core.h)
target_include_directories(df_attn PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_compile_features(df_attn PUBLIC cxx_std_20)
target_link_libraries(df_attn PRIVATE df_core df_quant df_kernels_cpu df_platform df_cxx_baseline df_strict_fp df_sanitize)
