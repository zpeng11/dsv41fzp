#pragma once

// Test-only observation of the pthread workers created by row-parallel projections.
// One translation unit defines DF_THREAD_PROBE_IMPLEMENTATION and the bridge links
// -Wl,--wrap=pthread_create; that unit forwards to the real pthread_create unless the
// current window injects a 1-based failure, and samples MXCSR at creation, worker entry
// and worker exit. DF_THREAD_PROBE_WRAP_JOIN plus -Wl,--wrap=pthread_join additionally
// counts joins; without it the join counters stay zero.

#include <cstdint>
#include <initializer_list>
#include <span>

namespace df_test {

// Counters and floating-point environment samples of one reset window.
struct ThreadProbeReport {
  std::uint64_t attempts;
  std::uint64_t created;
  std::uint64_t failed;
  std::uint64_t started;
  std::uint64_t finished;
  std::uint64_t create_env_mismatch;
  std::uint64_t end_env_mismatch;
  std::uint64_t status_flags_changed;
  std::uint64_t last_error;
  std::uint64_t joins;
  std::uint64_t join_failures;
  std::uint64_t create_status_mismatch;
};

// Clears counters and the call index; the injected failure set is preserved.
void thread_probe_reset();

// Replaces the failure set with 1-based pthread_create indices of the current window.
void thread_probe_fail(std::span<const unsigned> attempts);
inline void thread_probe_fail(std::initializer_list<unsigned> attempts) {
  thread_probe_fail(std::span<const unsigned>(attempts.begin(), attempts.size()));
}

ThreadProbeReport thread_probe_report();

}  // namespace df_test

#ifdef DF_THREAD_PROBE_IMPLEMENTATION

#include <pthread.h>
#include <xmmintrin.h>

#include <algorithm>
#include <cerrno>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

extern "C" int __real_pthread_create(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
#ifdef DF_THREAD_PROBE_WRAP_JOIN
extern "C" int __real_pthread_join(pthread_t, void**);
#endif

namespace df_test {
namespace {

constexpr unsigned kMxcsrStatusFlags = 0x003Fu;

struct State {
  std::mutex mutex;
  ThreadProbeReport report{};
  std::vector<unsigned> failures;
  unsigned index = 0;
};

State& state() {
  static State value;
  return value;
}

struct Start {
  void* (*routine)(void*);
  void* argument;
  unsigned create_mxcsr;
};

void* trampoline(void* opaque) {
  const std::unique_ptr<Start> start(static_cast<Start*>(opaque));
  const unsigned entry = _mm_getcsr();
  {
    const std::lock_guard guard(state().mutex);
    ++state().report.started;
    if ((entry & ~kMxcsrStatusFlags) != (start->create_mxcsr & ~kMxcsrStatusFlags)) {
      ++state().report.create_env_mismatch;
    }
    if ((entry & kMxcsrStatusFlags) != (start->create_mxcsr & kMxcsrStatusFlags)) {
      ++state().report.create_status_mismatch;
    }
  }
  void* result = start->routine(start->argument);
  const unsigned exit = _mm_getcsr();
  {
    const std::lock_guard guard(state().mutex);
    ++state().report.finished;
    if ((exit & ~kMxcsrStatusFlags) != (entry & ~kMxcsrStatusFlags)) {
      ++state().report.end_env_mismatch;
    }
    if ((exit & kMxcsrStatusFlags) != (entry & kMxcsrStatusFlags)) {
      ++state().report.status_flags_changed;
    }
  }
  return result;
}

}  // namespace

void thread_probe_reset() {
  const std::lock_guard guard(state().mutex);
  state().report = {};
  state().index = 0;
}

void thread_probe_fail(std::span<const unsigned> attempts) {
  const std::lock_guard guard(state().mutex);
  state().failures.assign(attempts.begin(), attempts.end());
}

ThreadProbeReport thread_probe_report() {
  const std::lock_guard guard(state().mutex);
  return state().report;
}

}  // namespace df_test

extern "C" int __wrap_pthread_create(pthread_t* thread, const pthread_attr_t* attributes,
                                     void* (*routine)(void*), void* argument) {
  const unsigned caller_mxcsr = _mm_getcsr();
  std::unique_ptr<df_test::Start> start(
      new (std::nothrow) df_test::Start{routine, argument, caller_mxcsr});
  int error = 0;
  if (start == nullptr) {
    error = ENOMEM;
  }
  {
    const std::lock_guard guard(df_test::state().mutex);
    const unsigned current = ++df_test::state().index;
    ++df_test::state().report.attempts;
    if (df_test::state().failures.end() !=
        std::find(df_test::state().failures.begin(), df_test::state().failures.end(), current)) {
      error = error == 0 ? EAGAIN : error;
    }
  }
  if (error != 0) {
    const std::lock_guard guard(df_test::state().mutex);
    ++df_test::state().report.failed;
    df_test::state().report.last_error = static_cast<std::uint64_t>(error);
    return error;
  }
  const int result = __real_pthread_create(thread, attributes, &df_test::trampoline, start.get());
  if (result != 0) {
    const std::lock_guard guard(df_test::state().mutex);
    ++df_test::state().report.failed;
    df_test::state().report.last_error = static_cast<std::uint64_t>(result);
    return result;
  }
  start.release();
  const std::lock_guard guard(df_test::state().mutex);
  ++df_test::state().report.created;
  return 0;
}

#ifdef DF_THREAD_PROBE_WRAP_JOIN
extern "C" int __wrap_pthread_join(pthread_t thread, void** result) {
  const int status = __real_pthread_join(thread, result);
  const std::lock_guard guard(df_test::state().mutex);
  if (status == 0) {
    ++df_test::state().report.joins;
  } else {
    ++df_test::state().report.join_failures;
  }
  return status;
}
#endif  // DF_THREAD_PROBE_WRAP_JOIN

#endif  // DF_THREAD_PROBE_IMPLEMENTATION
