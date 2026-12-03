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

// Output-row parallelism shared by the FP4 expert, FP8 linear and BF16 grouped
// linear projections (P0082, P0085). The caller names its own on/off variable;
// the worker count is shared.
namespace df::quant::detail {

constexpr std::size_t kMaxRowWorkers = 256;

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
template <class Row>
[[gnu::noinline]] void parallel_rows(std::size_t rows, std::size_t workers, const Row& row) {
  struct Slice {
    const Row* row{};
    std::size_t begin{};
    std::size_t end{};
    std::exception_ptr failure;
  };
  const auto run = +[](void* opaque) -> void* {
    auto& slice = *static_cast<Slice*>(opaque);
    try {
      for (std::size_t i = slice.begin; i < slice.end; ++i) {
        (*slice.row)(i);
      }
    } catch (...) {
      slice.failure = std::current_exception();
    }
    return nullptr;
  };
  std::array<Slice, kMaxRowWorkers> slices{};
  std::array<pthread_t, kMaxRowWorkers - 1> threads{};
  std::size_t begin = 0;
  for (std::size_t i = 0; i < workers; ++i) {
    const std::size_t count = rows / workers + (i < rows % workers ? 1 : 0);
    slices[i] = {&row, begin, begin + count, {}};
    begin += count;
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

template <class Row>
void project_rows(std::size_t rows, const char* enable, const Row& row) {
  if (df::platform::threadpool_enabled()) {
    df::platform::parallel_for_domain(enable, rows, 1, [&](df::platform::ParallelRange range) {
      for (std::size_t i = range.begin; i < range.end; ++i) {
        row(i);
      }
    });
    return;
  }
  const std::size_t workers = row_workers(enable, rows);
  if (workers > 1) {
    parallel_rows(rows, workers, row);
  } else {
    for (std::size_t i = 0; i < rows; ++i) {
      row(i);
    }
  }
}

}  // namespace df::quant::detail
