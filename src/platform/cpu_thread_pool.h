#pragma once

#include "cpu_affinity.h"

#include <pthread.h>

#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>

// Persistent CPU thread pool with per-batch MXCSR propagation, deterministic
// ascending-slice exception rethrow, aligned partitioning, and opt-in affinity
// (P0087 / D0063). Private to src/; not part of include/df/.
namespace df::platform {

inline constexpr std::size_t kMaxWorkers = 256;

struct ParallelRange {
  std::size_t begin = 0;
  std::size_t end = 0;
  std::size_t worker_id = 0;
  int numa_node = -1;
};

class CpuThreadPool {
 public:
  using RangeFn = void (*)(void* ctx, ParallelRange range);

  explicit CpuThreadPool(std::size_t workers, const AffinityConfig& affinity = {}) noexcept;
  CpuThreadPool(std::size_t workers, const AffinityConfig& affinity,
                const CpuTopology& topo) noexcept;
  ~CpuThreadPool() noexcept;

  CpuThreadPool(const CpuThreadPool&) = delete;
  CpuThreadPool& operator=(const CpuThreadPool&) = delete;

  std::size_t configured_workers() const noexcept { return configured_workers_; }
  std::size_t active_workers() const noexcept { return 1 + created_workers_; }
  void dispatch(std::size_t count, std::size_t alignment, RangeFn fn, void* ctx);

  template <class Fn>
  void parallel_for(std::size_t count, std::size_t alignment, const Fn& fn) {
    auto thunk = +[](void* opaque, ParallelRange range) {
      (*static_cast<const Fn*>(opaque))(range);
    };
    dispatch(count, alignment, thunk, const_cast<void*>(static_cast<const void*>(&fn)));
  }

 private:
  struct alignas(64) WorkerSlot {
    ParallelRange range{};
    std::exception_ptr failure{};
    std::atomic<std::uint32_t> generation{0};
    int os_cpu = -1;
    int numa_node = -1;
  };

  struct Batch {
    RangeFn fn = nullptr;
    void* ctx = nullptr;
    unsigned caller_mxcsr = 0;
  };

  struct WorkerArg {
    CpuThreadPool* pool;
    std::size_t worker_id;
  };

  static void* worker_entry(void* opaque) noexcept;
  void worker_loop(std::size_t worker_id) noexcept;
  void execute_slice(std::size_t worker_id) noexcept;

  std::size_t configured_workers_ = 1;
  std::size_t created_workers_ = 0;
  int caller_cpu_ = -1;
  Batch batch_{};
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
  std::array<WorkerSlot, kMaxWorkers> slots_{};
  std::array<pthread_t, kMaxWorkers - 1> threads_{};
  std::array<WorkerArg, kMaxWorkers - 1> worker_args_{};
};

// Runtime toggle queries for DF_CPU_THREADPOOL, DF_CPU_THREADS, DF_CPU_AFFINITY.
bool threadpool_enabled() noexcept;
std::size_t configured_thread_count() noexcept;
std::size_t effective_workers(const char* domain_env, std::size_t work_items) noexcept;

// Dispatches over the process-scoped lazy pool when DF_CPU_THREADPOOL=1 and
// domain_env (if non-null) == "1" and effective workers > 1; otherwise runs
// serially on the calling thread without spawning threads. Never throws
// infrastructure exceptions (safe for noexcept callbacks).
void parallel_for_domain(const char* domain_env, std::size_t count,
                         std::size_t alignment,
                         CpuThreadPool::RangeFn fn, void* ctx);

template <class Fn>
void parallel_for_domain(const char* domain_env, std::size_t count,
                         std::size_t alignment, const Fn& fn) {
  auto thunk = +[](void* opaque, ParallelRange range) {
    (*static_cast<const Fn*>(opaque))(range);
  };
  parallel_for_domain(domain_env, count, alignment, thunk,
                      const_cast<void*>(static_cast<const void*>(&fn)));
}

}  // namespace df::platform
