# P0044/P0046/P0047 production single-token layer.0, layer.1 and two-layer
# compositions; P0065 adds the ratio-1 Full complete block; P0067 adds the
# ratio-1 Reuse complete block.
add_library(df_block STATIC swa_block.cpp swa_block_detail.h
  layer1_block.cpp layer1_block_detail.h
  two_layer_forward.cpp two_layer_forward_detail.h
  ratio1_block.cpp ratio1_block_detail.h
  ratio1_reuse_block.cpp ratio1_reuse_block_detail.h
  reindex_block.cpp reindex_block.h
  decoder_group.cpp decoder_group_detail.h decoder_group_storage.h
  ratio2_block.cpp ratio2_block.h ratio2_block_detail.h
  encoder_group.cpp encoder_group_detail.h encoder_group_storage.h
  model_forward.cpp model_forward_detail.h model_io.cpp model_io.h
  encoder_weight_borrows.h ffn_storage.h session_init_parallel.h)
target_include_directories(df_block PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_compile_features(df_block PUBLIC cxx_std_20)
target_link_libraries(df_block PUBLIC df_attn df_core df_quant)
target_link_libraries(df_block PRIVATE df_platform df_cxx_baseline df_strict_fp df_sanitize)
