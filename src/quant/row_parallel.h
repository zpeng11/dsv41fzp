#pragma once

#include "../platform/cpu_thread_pool.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <pthread.h>

// Output-row parallelism and CPU SIMD runtime dispatch shared by the FP4 expert,
// FP8 linear, shared expert and BF16 grouped linear projections (P0082, P0085, P0090).
namespace df::quant::detail {

constexpr std::size_t kMaxRowWorkers = 256;

inline bool cpu_supports_avx512_set() noexcept {
  static const bool supported = []() noexcept {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("avx512vl");
  }();
  return supported;
}

// Default-off runtime toggle for AVX-512F kernels (D0066): enabled only by "1"
// or "avx512" when CPUID reports all required ISA extensions.
inline bool avx512_simd_enabled() noexcept {
  const char* value = std::getenv("DF_CPU_SIMD");
  if (value == nullptr ||
      (std::strcmp(value, "1") != 0 && std::strcmp(value, "avx512") != 0)) {
    return false;
  }
  return cpu_supports_avx512_set();
}

inline std::size_t row_workers(const char* enable, std::size_t rows) noexcept {
  const char* enabled = std::getenv(enable);
  if (enabled == nullptr || std::strcmp(enabled, "1") != 0) {
    return 1;
  }
  std::size_t workers = 2;
  if (const char* value = std::getenv("DF_EXPERT_ROW_WORKERS")) {
    const char* end = value + std::strlen(value);
    const auto parsed = std::from_chars(value, end, workers);
    if (parsed.ec != std::errc{} || parsed.ptr != end || workers == 0 ||
        workers > kMaxRowWorkers) {
      return 1;
    }
  }
  return std::min(rows, workers);
}

// Disjoint contiguous row ranges share the caller's read-only projection inputs.
// Unstarted ranges run on the caller when the OS cannot create another worker.
template <class RangeFn>
[[gnu::noinline]] void parallel_range_slices(std::size_t rows, std::size_t alignment,
                                             std::size_t workers, const RangeFn& range_fn) {
  struct Slice {
    const RangeFn* fn{};
    df::platform::ParallelRange range{};
    std::exception_ptr failure;
  };
  const auto run = +[](void* opaque) -> void* {
    auto& slice = *static_cast<Slice*>(opaque);
    try {
      (*slice.fn)(slice.range);
    } catch (...) {
      slice.failure = std::current_exception();
    }
    return nullptr;
  };
  std::array<Slice, kMaxRowWorkers> slices{};
  std::array<pthread_t, kMaxRowWorkers - 1> threads{};
  const std::size_t units = 1 + (rows - 1) / alignment;
  std::size_t unit_begin = 0;
  for (std::size_t i = 0; i < workers; ++i) {
    const std::size_t unit_count = units / workers + (i < units % workers ? 1 : 0);
    const std::size_t begin = unit_begin * alignment;
    unit_begin += unit_count;
    const std::size_t end = unit_begin == units ? rows : unit_begin * alignment;
    slices[i] = {&range_fn, df::platform::ParallelRange{begin, end, i, -1}, {}};
  }
  std::size_t started = 0;
  pthread_attr_t attributes;
  if (pthread_attr_init(&attributes) == 0) {
    for (; started + 1 < workers; ++started) {
      if (pthread_create(&threads[started], &attributes, run, &slices[started]) != 0) {
        break;
      }
    }
    const int result = pthread_attr_destroy(&attributes);
    assert(result == 0);
    (void)result;
  }
  for (std::size_t i = started; i < workers; ++i) {
    run(&slices[i]);
  }
  for (std::size_t i = 0; i < started; ++i) {
    const int result = pthread_join(threads[i], nullptr);
    assert(result == 0);
    (void)result;
  }
  for (std::size_t i = 0; i < workers; ++i) {
    if (slices[i].failure) {
      std::rethrow_exception(slices[i].failure);
    }
  }
}

template <class RangeFn>
void project_row_ranges(std::size_t rows, std::size_t alignment, const char* enable,
                        const RangeFn& range_fn) {
  if (rows == 0) {
    return;
  }
  if (df::platform::threadpool_enabled()) {
    df::platform::parallel_for_domain(enable, rows, alignment, range_fn);
    return;
  }
  const std::size_t units = 1 + (rows - 1) / alignment;
  const std::size_t workers = row_workers(enable, units);
  if (workers > 1) {
    parallel_range_slices(rows, alignment, workers, range_fn);
  } else {
    range_fn(df::platform::ParallelRange{0, rows, 0, -1});
  }
}

template <class Row>
void project_rows(std::size_t rows, const char* enable, const Row& row) {
  project_row_ranges(rows, 1, enable, [&](df::platform::ParallelRange range) {
    for (std::size_t i = range.begin; i < range.end; ++i) {
      row(i);
    }
  });
}

}  // namespace df::quant::detail
