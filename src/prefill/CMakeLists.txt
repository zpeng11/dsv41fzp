# P0096 CED encoder-only prefill and decoder SWA bounded replay.
add_library(df_prefill STATIC ced_prefill.cpp)
target_include_directories(df_prefill
  PUBLIC "${PROJECT_SOURCE_DIR}/include"
  PRIVATE "${PROJECT_SOURCE_DIR}/src/block")
target_compile_features(df_prefill PUBLIC cxx_std_20)
target_link_libraries(df_prefill PUBLIC df_block df_attn)
target_link_libraries(df_prefill PRIVATE df_cxx_baseline df_strict_fp df_sanitize)
