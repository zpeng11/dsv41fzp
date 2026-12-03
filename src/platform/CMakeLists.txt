# Private CPU thread pool and affinity platform library (P0087 / D0063).
add_library(df_platform STATIC
  cpu_affinity.cpp cpu_affinity.h
  cpu_thread_pool.cpp cpu_thread_pool.h)
target_compile_features(df_platform PUBLIC cxx_std_20)
target_link_libraries(df_platform PRIVATE df_cxx_baseline df_strict_fp df_sanitize Threads::Threads)
