# Production scalar router, routed branch, full MoE, mHC and FFN (P0024, P0026, P0032, P0036, P0037).

add_library(df_core STATIC router.cpp router_math.cpp router_detail.h router_fixed.h
  moe.cpp moe_detail.h full_moe.cpp full_moe_detail.h
  mhc.cpp mhc_math.cpp mhc_detail.h ffn.cpp ffn_detail.h
  attention_projection.cpp attention_projection_detail.h
  bf16_grouped_linear.cpp bf16_grouped_linear_detail.h
  attention_output_projection.cpp attention_output_projection_detail.h
  rope.cpp rope_math.cpp rope_detail.h)
target_include_directories(df_core PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_compile_features(df_core PUBLIC cxx_std_20)
target_link_libraries(df_core PRIVATE df_quant df_kernels_cpu df_platform df_cxx_baseline df_strict_fp df_sanitize Threads::Threads)
