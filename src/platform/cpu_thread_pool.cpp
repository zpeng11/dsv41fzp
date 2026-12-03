#include "cpu_thread_pool.h"

#include <immintrin.h>
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>

// Persistent worker pool. Spin-then-park wakeups keep
// back-to-back projection latency low and idle CPU near zero; every batch
// propagates caller MXCSR to workers and restores worker MXCSR on slice exit.
namespace df::platform {
namespace {

constexpr int kWorkerSpinIters = 2048;
constexpr int kBarrierSpinIters = 4096;

constexpr auto kStop = std::numeric_limits<std::uint32_t>::max();

std::uint32_t next_ready(std::uint32_t completed) noexcept {
  return completed + (completed + 1 == kStop ? 3u : 1u);
}

thread_local bool g_in_parallel_region = false;
thread_local int g_numa_node = -1;

struct MxcsrGuard {
  unsigned saved;
  explicit MxcsrGuard(unsigned target) noexcept : saved(_mm_getcsr()) {
    if (saved != target) {
      _mm_setcsr(target);
    }
  }
  ~MxcsrGuard() noexcept {
    if (_mm_getcsr() != saved) {
      _mm_setcsr(saved);
    }
  }
};

struct ParallelRegionGuard {
  bool previous = g_in_parallel_region;
  int previous_node = g_numa_node;
  explicit ParallelRegionGuard(int node) noexcept {
    g_in_parallel_region = true;
    g_numa_node = node;
  }
  ~ParallelRegionGuard() noexcept {
    g_in_parallel_region = previous;
    g_numa_node = previous_node;
  }
};

// Only the dispatching thread changes its own mask, for the duration of its
// slice, and only when the selected CPU belongs to its inherited mask.
struct CallerAffinity {
  cpu_set_t saved{};
  bool restore = false;
  bool pinned = false;
  explicit CallerAffinity(int cpu) noexcept {
    if (cpu < 0 || pthread_getaffinity_np(pthread_self(), sizeof(saved), &saved) != 0 ||
        !CPU_ISSET(cpu, &saved)) {
      return;
    }
    if (CPU_COUNT(&saved) == 1) {
      pinned = true;
    } else {
      pinned = restore = pin_current_thread(cpu);
    }
  }
  ~CallerAffinity() noexcept {
    if (restore) {
      (void)pthread_setaffinity_np(pthread_self(), sizeof(saved), &saved);
    }
  }
};

std::uint32_t wait_for_change(std::atomic<std::uint32_t>& state,
                              std::uint32_t previous, int spins) noexcept {
  for (int i = 0; i < spins; ++i) {
    const auto value = state.load(std::memory_order_acquire);
    if (value != previous) {
      return value;
    }
    _mm_pause();
  }
  state.wait(previous, std::memory_order_acquire);
  return state.load(std::memory_order_acquire);
}

std::size_t parse_worker_count(const char* value) noexcept {
  std::size_t workers = 0;
  const char* end = value + std::strlen(value);
  const auto parsed = std::from_chars(value, end, workers);
  if (parsed.ec != std::errc{} || parsed.ptr != end || workers == 0 ||
      workers > kMaxWorkers) {
    return 1;
  }
  return workers;
}

struct GlobalPoolState {
  pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
  CpuThreadPool* pool = nullptr;
  std::atomic<bool> initialized{false};
  bool atfork_registered = false;

  ~GlobalPoolState() noexcept {
    if (pool != nullptr) {
      std::destroy_at(pool);
      (void)munmap(pool, sizeof(CpuThreadPool));
    }
  }
};

GlobalPoolState& global_state() noexcept {
  static GlobalPoolState state;
  return state;
}

void prepare_for_fork() noexcept {
  (void)pthread_mutex_lock(&global_state().mutex);
}

void unlock_after_fork() noexcept {
  (void)pthread_mutex_unlock(&global_state().mutex);
}

void child_reset_after_fork() noexcept {
  // The DONTFORK mapping and its worker threads are absent in the child.
  GlobalPoolState& state = global_state();
  state.pool = nullptr;
  state.initialized.store(false, std::memory_order_relaxed);
  unlock_after_fork();
}

CpuThreadPool* create_global_pool(std::size_t workers) noexcept {
  void* const mapping = mmap(nullptr, sizeof(CpuThreadPool), PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mapping == MAP_FAILED) {
    return nullptr;
  }
  if (madvise(mapping, sizeof(CpuThreadPool), MADV_DONTFORK) == 0) {
    const char* value = std::getenv("DF_CPU_AFFINITY");
    const CpuTopology topo = value != nullptr && *value != '\0' && std::strcmp(value, "off") != 0
                                 ? probe_cpu_topology() : CpuTopology{};
    return std::construct_at(static_cast<CpuThreadPool*>(mapping), workers,
                             parse_affinity_env(value, topo), topo);
  }
  (void)munmap(mapping, sizeof(CpuThreadPool));
  return nullptr;
}

CpuThreadPool* acquire_global_pool() noexcept {
  GlobalPoolState& state = global_state();
  if (!state.initialized.load(std::memory_order_acquire)) {
    if (pthread_mutex_lock(&state.mutex) != 0) {
      return nullptr;
    }
    if (!state.initialized.load(std::memory_order_relaxed)) {
      if (!state.atfork_registered) {
        state.atfork_registered =
            pthread_atfork(&prepare_for_fork, &unlock_after_fork, &child_reset_after_fork) == 0;
      }
      if (state.atfork_registered) {
        state.pool = create_global_pool(configured_thread_count());
      }
      state.initialized.store(true, std::memory_order_release);
    }
    (void)pthread_mutex_unlock(&state.mutex);
  }
  return state.pool;
}

}  // namespace

CpuThreadPool::CpuThreadPool(std::size_t workers, const AffinityConfig& affinity) noexcept
    : CpuThreadPool(workers, affinity,
                    workers > 1 && affinity.mode != AffinityMode::kOff ? probe_cpu_topology()
                                                                       : CpuTopology{}) {}

CpuThreadPool::CpuThreadPool(std::size_t workers, const AffinityConfig& affinity,
                             const CpuTopology& topo) noexcept
    : configured_workers_(std::clamp<std::size_t>(workers, 1, kMaxWorkers)) {
  if (configured_workers_ <= 1) {
    return;
  }
  std::size_t worker_limit = configured_workers_;
  if (affinity.mode != AffinityMode::kOff) {
    const std::vector<int> pinned = resolve_worker_cpus(affinity, topo, configured_workers_);
    if (!pinned.empty()) {
      caller_cpu_ = pinned.front();
      worker_limit = pinned.size();
      for (std::size_t i = 0; i < pinned.size(); ++i) {
        const int cpu = pinned[i];
        slots_[i].os_cpu = cpu;
        slots_[i].numa_node = topo.cpu_to_numa[static_cast<std::size_t>(cpu)];
      }
    }
  }

  pthread_attr_t attributes;
  if (pthread_attr_init(&attributes) != 0) {
    return;
  }
  if (pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_JOINABLE) == 0) {
    for (std::size_t idx = 0; idx + 1 < worker_limit; ++idx) {
      worker_args_[idx] = {this, idx + 1};
      if (pthread_create(&threads_[idx], &attributes, &worker_entry, &worker_args_[idx]) != 0) {
        break;
      }
      ++created_workers_;
    }
  }
  const int destroyed = pthread_attr_destroy(&attributes);
  assert(destroyed == 0);
  (void)destroyed;
}

CpuThreadPool::~CpuThreadPool() noexcept {
  for (std::size_t w = 1; w <= created_workers_; ++w) {
    slots_[w].generation.store(kStop, std::memory_order_seq_cst);
    slots_[w].generation.notify_one();
  }
  for (std::size_t idx = 0; idx < created_workers_; ++idx) {
    const int joined = pthread_join(threads_[idx], nullptr);
    assert(joined == 0);
    (void)joined;
  }
}

void* CpuThreadPool::worker_entry(void* opaque) noexcept {
  const auto& arg = *static_cast<const WorkerArg*>(opaque);
  arg.pool->worker_loop(arg.worker_id);
  return nullptr;
}

void CpuThreadPool::execute_slice(std::size_t worker_id) noexcept {
  WorkerSlot& slot = slots_[worker_id];
  const ParallelRegionGuard region(slot.range.numa_node);
  const MxcsrGuard mxcsr(batch_.caller_mxcsr);
  try {
    batch_.fn(batch_.ctx, slot.range);
  } catch (...) {
    slot.failure = std::current_exception();
  }
}

void CpuThreadPool::worker_loop(std::size_t worker_id) noexcept {
  WorkerSlot& slot = slots_[worker_id];
  const bool pinned = slot.os_cpu >= 0 && pin_current_thread(slot.os_cpu);
  std::uint32_t completed = 0;
  for (;;) {
    const auto ready = wait_for_change(slot.generation, completed, kWorkerSpinIters);
    if (ready == kStop) {
      return;
    }
    if (!pinned) {
      slot.range.numa_node = -1;
    }
    execute_slice(worker_id);
    completed = ready + 1;
    // seq_cst orders the generation publish before notify_one's waiter check.
    slot.generation.store(completed, std::memory_order_seq_cst);
    slot.generation.notify_one();
  }
}

void CpuThreadPool::dispatch(std::size_t count, std::size_t alignment,
                             RangeFn fn, void* ctx) {
  assert(alignment != 0 && fn != nullptr);
  if (count == 0) {
    return;
  }
  const std::size_t units = 1 + (count - 1) / alignment;
  const std::size_t slices = std::min(active_workers(), units);
  if (slices <= 1 || g_in_parallel_region ||
      busy_.test_and_set(std::memory_order_acquire)) {
    const ParallelRegionGuard region(g_numa_node);
    const MxcsrGuard mxcsr(_mm_getcsr());
    fn(ctx, ParallelRange{0, count, 0, g_numa_node});
    return;
  }

  std::size_t unit_begin = 0;
  for (std::size_t i = 0; i < slices; ++i) {
    const std::size_t unit_count = units / slices + (i < units % slices ? 1 : 0);
    const std::size_t begin = unit_begin * alignment;
    unit_begin += unit_count;
    const std::size_t end = unit_begin == units ? count : unit_begin * alignment;
    slots_[i].range = ParallelRange{begin, end, i, slots_[i].numa_node};
  }

  // Odd generations publish ready slices, even generations acknowledge them.
  // Idle workers outside this batch keep their previous generation.
  batch_ = Batch{fn, ctx, _mm_getcsr()};
  for (std::size_t w = 1; w < slices; ++w) {
    auto& generation = slots_[w].generation;
    generation.store(next_ready(generation.load(std::memory_order_relaxed)),
                     std::memory_order_seq_cst);
    generation.notify_one();
  }
  {
    const CallerAffinity affinity(caller_cpu_);
    if (!affinity.pinned) {
      slots_[0].range.numa_node = -1;
    }
    execute_slice(0);
  }
  for (std::size_t w = 1; w < slices; ++w) {
    auto& generation = slots_[w].generation;
    const auto value = generation.load(std::memory_order_acquire);
    if (value % 2 != 0) {
      (void)wait_for_change(generation, value, kBarrierSpinIters);
    }
  }

  std::exception_ptr first_failure;
  for (std::size_t i = 0; i < slices; ++i) {
    if (!first_failure && slots_[i].failure) {
      first_failure = slots_[i].failure;
    }
    slots_[i].failure = nullptr;
  }
  busy_.clear(std::memory_order_release);

  if (first_failure) {
    std::rethrow_exception(first_failure);
  }
}

bool threadpool_enabled() noexcept {
  const char* enabled = std::getenv("DF_CPU_THREADPOOL");
  return enabled != nullptr && std::strcmp(enabled, "1") == 0;
}

std::size_t configured_thread_count() noexcept {
  if (const char* value = std::getenv("DF_CPU_THREADS")) {
    return parse_worker_count(value);
  }
  if (const char* legacy = std::getenv("DF_EXPERT_ROW_WORKERS")) {
    return parse_worker_count(legacy);
  }
  return 2;
}

std::size_t effective_workers(const char* domain_env, std::size_t work_items) noexcept {
  if (!threadpool_enabled() || work_items <= 1) {
    return work_items == 0 ? 0 : 1;
  }
  if (domain_env != nullptr) {
    const char* enabled = std::getenv(domain_env);
    if (enabled == nullptr || std::strcmp(enabled, "1") != 0) {
      return 1;
    }
  }
  return std::min(work_items, configured_thread_count());
}

void parallel_for_domain(const char* domain_env, std::size_t count,
                         std::size_t alignment,
                         CpuThreadPool::RangeFn fn, void* ctx) {
  assert(alignment != 0 && fn != nullptr);
  if (count == 0) {
    return;
  }
  if (!g_in_parallel_region && count > alignment && effective_workers(domain_env, count) > 1) {
    if (CpuThreadPool* pool = acquire_global_pool(); pool != nullptr) {
      pool->dispatch(count, alignment, fn, ctx);
      return;
    }
  }
  const ParallelRegionGuard region(g_numa_node);
  const MxcsrGuard mxcsr(_mm_getcsr());
  fn(ctx, ParallelRange{0, count, 0, g_numa_node});
}

}  // namespace df::platform
