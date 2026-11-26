# P0080 fixed-model token-to-logits CLI.
add_executable(df_model_run model_runner.cpp)
target_link_libraries(df_model_run PRIVATE
  df_artifact df_block df_attn df_cxx_baseline df_strict_fp df_sanitize)
