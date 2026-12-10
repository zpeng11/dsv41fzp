# CPU SIMD microkernels (D0066/D0067): isolated AVX-512F target with strict FP.

add_library(df_kernels_cpu STATIC
  avx512_common.h
  avx512_quant.cpp avx512_quant.h
  avx512_bf16.cpp avx512_bf16.h
  avx512_mhc.cpp avx512_mhc.h
  avx512_attn.cpp avx512_attn.h)
target_include_directories(df_kernels_cpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(df_kernels_cpu PUBLIC cxx_std_20)
target_compile_options(df_kernels_cpu PRIVATE -mavx512f -mavx512bw -mavx512dq -mavx512vl)
target_link_libraries(df_kernels_cpu PRIVATE df_cxx_baseline df_strict_fp df_sanitize)
