# CPU SIMD microkernels (D0066): isolated AVX-512F target with strict FP.

add_library(df_kernels_cpu STATIC avx512_quant.cpp avx512_quant.h)
target_include_directories(df_kernels_cpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(df_kernels_cpu PUBLIC cxx_std_20)
target_compile_options(df_kernels_cpu PRIVATE -mavx512f -mavx512bw -mavx512dq -mavx512vl)
target_link_libraries(df_kernels_cpu PRIVATE df_cxx_baseline df_strict_fp df_sanitize)
