# Fixed-model token-to-logits CLI and persistent stdio runner.
add_executable(df_model_run model_runner.cpp)
df_use_version_info(df_model_run)
target_link_libraries(df_model_run PRIVATE
  df_artifact df_prefill df_block df_attn df_cxx_baseline df_strict_fp df_sanitize)
