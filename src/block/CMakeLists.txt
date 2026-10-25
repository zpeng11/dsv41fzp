# P0044/P0046 production single-token layer.0 SWA block and layer.1 composition.
add_library(df_block STATIC swa_block.cpp swa_block_detail.h
  layer1_block.cpp layer1_block_detail.h)
target_include_directories(df_block PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_compile_features(df_block PUBLIC cxx_std_20)
target_link_libraries(df_block PUBLIC df_attn df_core df_quant)
target_link_libraries(df_block PRIVATE df_cxx_baseline df_strict_fp df_sanitize)
