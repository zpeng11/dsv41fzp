// Unit, lifecycle, thread-probe, 16-state MXCSR, exception, and affinity tests
// for df::platform::CpuThreadPool (P0087 / D0063).

#define DF_THREAD_PROBE_IMPLEMENTATION
#define DF_THREAD_PROBE_WRAP_JOIN
#include "thread_probe.h"

#include "cpu_affinity.h"
#include "cpu_thread_pool.h"

#include <pthread.h>
#include <sched.h>
#include <xmmintrin.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cerrno>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace df::platform;

void require(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
  }
}

void test_serial_creates_no_threads() {
  df_test::thread_probe_fail({});
  df_test::thread_probe_reset();
  std::vector<int> seen(32, 0);
  {
    CpuThreadPool pool(1);
    require(pool.active_workers() == 1, "workers=1 active_workers");
    pool.parallel_for(seen.size(), 1, [&](ParallelRange r) {
      for (std::size_t i = r.begin; i < r.end; ++i) seen[i] += 1;
    });
  }
  for (int v : seen) require(v == 1, "workers=1 coverage");
  const auto report = df_test::thread_probe_report();
  require(report.attempts == 0 && report.created == 0 && report.joins == 0,
          "workers=1 must not create threads");
}

void test_reuse_and_clean_join() {
  df_test::thread_probe_fail({});
  df_test::thread_probe_reset();
  {
    CpuThreadPool pool(4);
    require(pool.active_workers() == 4, "workers=4 active_workers");
    for (int round = 0; round < 100; ++round) {
      std::array<std::uint64_t, 97> out{};
      pool.parallel_for(out.size(), 1, [&](ParallelRange r) {
        for (std::size_t i = r.begin; i < r.end; ++i) {
          out[i] = static_cast<std::uint64_t>(i * 13 + round);
        }
      });
      for (std::size_t i = 0; i < out.size(); ++i) {
        require(out[i] == static_cast<std::uint64_t>(i * 13 + round), "reuse values");
      }
    }
    const auto mid = df_test::thread_probe_report();
    require(mid.created == 3 && mid.started == 3 && mid.joins == 0,
            "persistent pool must create workers once and reuse them");
  }
  const auto end = df_test::thread_probe_report();
  require(end.joins == 3 && end.join_failures == 0 && end.finished == 3 &&
              end.create_env_mismatch == 0 && end.end_env_mismatch == 0 &&
              end.status_flags_changed == 0,
          "persistent pool must join cleanly with preserved MXCSR");
}

void test_spin_sleep_wakeup() {
  CpuThreadPool pool(8);
  for (int iter = 0; iter < 2000; ++iter) {
    if ((iter & 15) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds((iter / 16) % 40));
    }
    std::atomic<int> hits{0};
    pool.parallel_for(8, 1, [&](ParallelRange) { hits.fetch_add(1, std::memory_order_relaxed); });
    require(hits.load() == 8, "spin-to-sleep wakeup must not lose notifications");
  }
}

void test_detached_host_default() {
  pthread_attr_t detached{};
  require(pthread_attr_init(&detached) == 0, "attr init");
  require(pthread_attr_setdetachstate(&detached, PTHREAD_CREATE_DETACHED) == 0, "set detached");
  require(pthread_setattr_default_np(&detached) == 0, "setattr_default detached");
  (void)pthread_attr_destroy(&detached);

  df_test::thread_probe_fail({});
  df_test::thread_probe_reset();
  {
    CpuThreadPool pool(4);
    std::array<int, 32> hits{};
    pool.parallel_for(hits.size(), 1, [&](ParallelRange r) {
      for (std::size_t i = r.begin; i < r.end; ++i) hits[i] = 1;
    });
    for (int h : hits) require(h == 1, "detached host coverage");
  }
  const auto report = df_test::thread_probe_report();
  require(report.created == 3 && report.joins == 3 && report.join_failures == 0,
          "explicit joinable attribute must override detached host default");

  pthread_attr_t joinable{};
  require(pthread_attr_init(&joinable) == 0, "attr init joinable");
  require(pthread_attr_setdetachstate(&joinable, PTHREAD_CREATE_JOINABLE) == 0, "set joinable");
  require(pthread_setattr_default_np(&joinable) == 0, "restore joinable default");
  (void)pthread_attr_destroy(&joinable);
}

void test_create_failure_fallback() {
  for (const auto& fail_set : {std::vector<unsigned>{1, 2, 3}, std::vector<unsigned>{2, 3}}) {
    df_test::thread_probe_fail(fail_set);
    df_test::thread_probe_reset();
    {
      CpuThreadPool pool(4);
      const std::size_t expected_active = fail_set.size() == 3 ? 1 : 2;
      require(pool.active_workers() == expected_active, "create failure active count");
      std::array<int, 97> hits{};
      pool.parallel_for(hits.size(), 1, [&](ParallelRange r) {
        for (std::size_t i = r.begin; i < r.end; ++i) hits[i] += 1;
      });
      for (int h : hits) require(h == 1, "create failure complete coverage");
      pool.parallel_for(hits.size(), 1, [&](ParallelRange r) {
        for (std::size_t i = r.begin; i < r.end; ++i) hits[i] += 1;
      });
      for (int h : hits) require(h == 2, "create failure stays in fallback");
    }
    const auto report = df_test::thread_probe_report();
    require(report.attempts == report.created + 1 && report.failed == 1 &&
                report.last_error == EAGAIN && report.joins == report.created &&
                report.join_failures == 0,
            "create failure is not retried and surviving workers join");
  }
  df_test::thread_probe_fail({});
}

void test_aligned_partitioning_and_nested() {
  CpuThreadPool pool(8);
  for (std::size_t alignment : {std::size_t{1}, std::size_t{16}, std::size_t{32}}) {
    for (std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{5},
                              std::size_t{32}, std::size_t{33}, std::size_t{100},
                              std::size_t{130}}) {
      std::vector<int> hits(count, 0);
      pool.parallel_for(count, alignment, [&](ParallelRange r) {
        require(r.begin % alignment == 0, "range begin aligned");
        require(r.end == count || r.end % alignment == 0, "interior end aligned");
        for (std::size_t i = r.begin; i < r.end; ++i) hits[i] += 1;
      });
      for (int h : hits) require(h == 1, "aligned exact coverage");
    }
  }

  constexpr auto maximum = std::numeric_limits<std::size_t>::max();
  constexpr auto large_alignment = maximum / 2 + 1;
  std::array<ParallelRange, 2> large_ranges{};
  pool.parallel_for(maximum, large_alignment, [&](ParallelRange r) {
    require(r.worker_id < large_ranges.size(), "extreme partition worker id");
    large_ranges[r.worker_id] = r;
  });
  require(large_ranges[0].begin == 0 && large_ranges[0].end == large_alignment &&
              large_ranges[1].begin == large_alignment && large_ranges[1].end == maximum,
          "aligned ceiling and final end must not overflow");

  std::array<int, 32> outer{};
  pool.parallel_for(outer.size(), 1, [&](ParallelRange r) {
    for (std::size_t i = r.begin; i < r.end; ++i) {
      int inner_sum = 0;
      pool.parallel_for(8, 1, [&](ParallelRange ir) {
        require(ir.worker_id == 0 && ir.begin == 0 && ir.end == 8,
                "nested parallel_for must serialize on calling thread");
        for (std::size_t j = ir.begin; j < ir.end; ++j) inner_sum += 1;
      });
      outer[i] = inner_sum;
    }
  });
  for (int v : outer) require(v == 8, "nested coverage");
}

void test_concurrent_dispatch() {
  CpuThreadPool pool(4);
  std::atomic<int> phase{0};
  std::jthread first([&] {
    pool.parallel_for(4, 1, [&](ParallelRange r) {
      if (r.worker_id == 1) {
        phase.store(1, std::memory_order_release);
        phase.notify_one();
        phase.wait(1, std::memory_order_acquire);
      }
    });
  });
  phase.wait(0, std::memory_order_acquire);
  const auto caller = pthread_self();
  int callbacks = 0;
  pool.parallel_for(4, 1, [&](ParallelRange r) {
    require(pthread_equal(caller, pthread_self()) != 0 && r.begin == 0 &&
                r.end == 4 && r.worker_id == 0 && r.numa_node == -1,
            "concurrent fallback stays on the requesting caller");
    ++callbacks;
  });
  require(callbacks == 1, "one contiguous concurrent fallback slice");
  phase.store(2, std::memory_order_release);
  phase.notify_one();
}

void test_exception_ascending_order() {
  CpuThreadPool pool(4);
  std::atomic<int> completed{0};
  std::string caught;
  try {
    pool.parallel_for(4, 1, [&](ParallelRange r) {
      completed.fetch_add(1, std::memory_order_relaxed);
      if (r.worker_id == 1) throw std::runtime_error("slice-1");
      if (r.worker_id == 3) throw std::runtime_error("slice-3");
    });
  } catch (const std::runtime_error& err) {
    caught = err.what();
  }
  require(completed.load() == 4, "all slices must finish before rethrow");
  require(caught == "slice-1", "must rethrow lowest failing slice");
  completed.store(0);
  caught.clear();
  try {
    pool.parallel_for(4, 1, [&](ParallelRange r) {
      completed.fetch_add(1, std::memory_order_relaxed);
      if (r.worker_id == 0) throw std::runtime_error("slice-0");
      if (r.worker_id == 2) throw std::runtime_error("slice-2");
    });
  } catch (const std::runtime_error& err) {
    caught = err.what();
  }
  require(completed.load() == 4 && caught == "slice-0", "caller exception waits for all workers");
  completed.store(0);
  pool.parallel_for(4, 1, [&](ParallelRange) { completed.fetch_add(1); });
  require(completed.load() == 4, "pool recovers after exceptions without stale failures");
}

void test_mxcsr_16_states() {
  constexpr unsigned kBase = 0x1F80u;
  constexpr std::array<unsigned, 8> kModes{
      kBase,          kBase | 0x4000u, kBase | 0x2000u, kBase | 0x6000u,
      kBase | 0x8000u, kBase | 0x0040u, kBase | 0x8040u, kBase & ~0x0400u};
  constexpr std::array<unsigned, 2> kSticky{0u, 0x003Fu};

  const unsigned saved = _mm_getcsr();
  df_test::thread_probe_fail({});
  df_test::thread_probe_reset();
  {
    CpuThreadPool pool(4);
    for (unsigned mode : kModes) {
      for (unsigned sticky : kSticky) {
        const unsigned target = (saved & ~(0x6000u | 0x8040u | 0x003Fu | 0x0400u)) | mode | sticky;
        _mm_setcsr(target);
        std::array<unsigned, 4> seen{};
        pool.parallel_for(4, 1, [&](ParallelRange r) { seen[r.worker_id] = _mm_getcsr(); });
        require(_mm_getcsr() == target, "caller MXCSR changed after normal batch");
        for (unsigned v : seen) require(v == target, "worker did not see exact caller MXCSR");

        bool threw = false;
        try {
          pool.parallel_for(4, 1, [&](ParallelRange r) {
            seen[r.worker_id] = _mm_getcsr();
            // Deliberately change sticky bits on the caller and workers.
            _mm_setcsr(target ^ 0x003Fu);
            if (r.worker_id == 2) throw std::invalid_argument("mxcsr-fail");
          });
        } catch (const std::invalid_argument&) {
          threw = true;
        }
        require(threw && _mm_getcsr() == target, "caller MXCSR changed after throwing batch");
        for (unsigned v : seen) require(v == target, "worker MXCSR mismatch on throwing batch");
      }
    }
    _mm_setcsr(saved);
  }
  const auto report = df_test::thread_probe_report();
  require(report.created == 3 && report.joins == 3 &&
              report.create_env_mismatch == 0 && report.create_status_mismatch == 0 &&
              report.end_env_mismatch == 0 && report.status_flags_changed == 0,
          "worker exit MXCSR must match creation MXCSR after 16-state sweep");
}

void test_affinity_and_env() {
  const CpuTopology topo = probe_cpu_topology();
  require(!topo.allowed_cpus.empty(), "allowed_cpus non-empty");
  require(topo.physical_order.size() == topo.allowed_cpus.size(), "physical_order size");

  require(parse_affinity_env(nullptr, topo).mode == AffinityMode::kOff, "null -> off");
  require(parse_affinity_env("off", topo).mode == AffinityMode::kOff, "off -> off");
  require(parse_affinity_env("bogus", topo).mode == AffinityMode::kOff, "invalid -> off");
  require(parse_affinity_env("numa:999", topo).mode == AffinityMode::kOff, "bad numa -> off");
  require(parse_affinity_env("list:999999", topo).mode == AffinityMode::kOff, "bad list -> off");

  const AffinityConfig phys = parse_affinity_env("physical", topo);
  require(phys.mode == AffinityMode::kPhysical, "physical mode");
  const std::vector<int> resolved = resolve_worker_cpus(phys, topo, 4);
  for (int cpu : resolved) {
    require(std::binary_search(topo.allowed_cpus.begin(), topo.allowed_cpus.end(), cpu),
            "resolved CPU must be in allowed_cpus");
  }

  const std::string list_spec = "list:" + std::to_string(topo.allowed_cpus.front());
  const AffinityConfig list_cfg = parse_affinity_env(list_spec.c_str(), topo);
  require(list_cfg.mode == AffinityMode::kList && list_cfg.explicit_cpus.size() == 1,
          "explicit list parse");

  if (topo.physical_count == 58 && topo.allowed_cpus.size() == 116 &&
      topo.allowed_cpus.front() == 0 && topo.allowed_cpus.back() == 115 &&
      topo.cpu_to_numa.front() == 0 && topo.cpu_to_numa.back() == 1) {
    for (std::size_t i = 0; i < 58; ++i) {
      require(topo.physical_order[i] == 2 * static_cast<int>(i),
              "ENV-A physical order must skip SMT siblings");
    }
  }

  const int node = topo.cpu_to_numa[static_cast<std::size_t>(topo.allowed_cpus.front())];
  if (node >= 0) {
    const std::string numa_spec = "numa:" + std::to_string(node);
    const auto numa = parse_affinity_env(numa_spec.c_str(), topo);
    require(numa.mode == AffinityMode::kNuma, "numa parse for allowed node");
    const auto local = resolve_worker_cpus(numa, topo, kMaxWorkers);
    require(!local.empty(), "numa has eligible cores");
    for (int cpu : local) {
      require(topo.cpu_to_numa[static_cast<std::size_t>(cpu)] == node &&
                  std::find(topo.physical_order.begin(),
                            topo.physical_order.begin() + topo.physical_count, cpu) !=
                      topo.physical_order.begin() + topo.physical_count,
              "numa does not bind another node or SMT siblings");
    }
  }

  cpu_set_t before{}, after{};
  require(pthread_getaffinity_np(pthread_self(), sizeof(before), &before) == 0, "get before mask");
  const std::string invalid_list = list_spec + ",";
  require(parse_affinity_env(invalid_list.c_str(), topo).mode == AffinityMode::kOff,
          "list with an empty entry -> off");
  if (resolved.size() >= 2) {
    const std::string pair = "list:" + std::to_string(resolved[1]) + "," +
                             std::to_string(resolved[0]);
    CpuThreadPool pinned_pool(4, parse_affinity_env(pair.c_str(), topo));
    require(pinned_pool.active_workers() == 2, "pool does not escape short explicit CPU list");
    const std::array expected{resolved[1], resolved[0]};
    pinned_pool.parallel_for(2, 1, [&](ParallelRange r) {
      const int cpu = sched_getcpu();
      require(cpu == expected[r.worker_id] &&
                  r.numa_node == topo.cpu_to_numa[static_cast<std::size_t>(cpu)],
              "slice observes its assigned CPU and NUMA node");
      pinned_pool.parallel_for(2, 1, [&](ParallelRange inner) {
        require(inner.numa_node == r.numa_node, "nested fallback preserves actual NUMA node");
      });
    });
    require(pthread_getaffinity_np(pthread_self(), sizeof(after), &after) == 0 &&
                CPU_EQUAL(&before, &after), "caller affinity restored after dispatch");

    std::jthread restricted([&] {
      require(pin_current_thread(resolved[0]), "restrict external caller");
      pinned_pool.parallel_for(2, 1, [&](ParallelRange r) {
        if (r.worker_id == 0) {
          require(sched_getcpu() == resolved[0] && r.numa_node == -1,
                  "dispatch never overrides external caller mask or reports wrong node");
        }
      });
    });
  }
  require(pthread_getaffinity_np(pthread_self(), sizeof(after), &after) == 0 &&
              CPU_EQUAL(&before, &after), "caller affinity preserved on pool destruction");

  // Runtime environment parsing (without creating the global pool).
  unsetenv("DF_CPU_THREADPOOL");
  unsetenv("DF_CPU_THREADS");
  unsetenv("DF_EXPERT_ROW_WORKERS");
  require(!threadpool_enabled(), "pool disabled by default");
  require(configured_thread_count() == 2, "default worker count is 2");
  setenv("DF_EXPERT_ROW_WORKERS", "5", 1);
  require(configured_thread_count() == 5, "fallback to DF_EXPERT_ROW_WORKERS");
  setenv("DF_CPU_THREADS", "7", 1);
  require(configured_thread_count() == 7, "DF_CPU_THREADS overrides legacy");
  for (const char* bad : {"", "0", "257", "abc", "4x"}) {
    setenv("DF_CPU_THREADS", bad, 1);
    require(configured_thread_count() == 1, "invalid DF_CPU_THREADS falls back to 1");
  }
  unsetenv("DF_CPU_THREADS");
  unsetenv("DF_EXPERT_ROW_WORKERS");
}

void test_global_pool_and_fork(bool test_fork) {
  df_test::thread_probe_fail({});
  df_test::thread_probe_reset();
  unsetenv("DF_CPU_AFFINITY");
  unsetenv("DF_CPU_THREADPOOL");
  unsetenv("DF_HEAD_PARALLEL");
  auto serial = [](ParallelRange range) {
    require(range.worker_id == 0, "not yet eligible for global pool");
  };
  parallel_for_domain(nullptr, 16, 1, serial);
  setenv("DF_CPU_THREADPOOL", "1", 1);
  setenv("DF_CPU_THREADS", "1", 1);
  parallel_for_domain(nullptr, 16, 1, serial);
  setenv("DF_CPU_THREADS", "4", 1);
  parallel_for_domain("DF_HEAD_PARALLEL", 16, 1, serial);
  parallel_for_domain(nullptr, 16, 16, serial);
  parallel_for_domain(nullptr, 1, 1, [](ParallelRange) {
    parallel_for_domain(nullptr, 16, 1, [](ParallelRange nested) {
      require(nested.worker_id == 0, "serial outer domain must not initialize pool via nesting");
    });
  });
  require(df_test::thread_probe_report().attempts == 0, "global pool must be lazy");

  auto full = [] {
    std::array<bool, 4> ran{};
    parallel_for_domain(nullptr, ran.size(), 1, [&](ParallelRange range) {
      ran[range.worker_id] = true;
    });
    require(std::all_of(ran.begin(), ran.end(), [](bool value) { return value; }),
            "global pool dispatches all slices");
  };
  full();
  require(df_test::thread_probe_report().created == 3, "lazy pool creates only N-1 workers");

  if (!test_fork) {
    full();
    require(df_test::thread_probe_report().created == 3, "global pool reuses workers");
    return;
  }

  const pid_t child = fork();
  require(child >= 0, "fork");
  if (child == 0) {
    alarm(10);
    df_test::thread_probe_reset();
    full();
    const auto report = df_test::thread_probe_report();
    // Use _exit so LSan does not try to ptrace parent threads absent after fork.
    _exit(report.created == 3 && report.joins == 0 ? 0 : 1);
  }
  int status = 0;
  pid_t result;
  do {
    result = waitpid(child, &status, 0);
  } while (result < 0 && errno == EINTR);
  require(result == child && WIFEXITED(status) && WEXITSTATUS(status) == 0, "fork child exits cleanly");
  full();
  require(df_test::thread_probe_report().created == 3, "parent still reuses original pool");
}

}  // namespace

int main(int argc, char** argv) {
  require(argc == 1 || (argc == 2 && std::string(argv[1]) == "--fork"), "unknown test argument");
  if (argc == 2) {
    test_global_pool_and_fork(true);
    std::cout << "platform.cpu_thread_pool.fork: PASS\n";
    return 0;
  }
  test_serial_creates_no_threads();
  test_reuse_and_clean_join();
  test_spin_sleep_wakeup();
  test_detached_host_default();
  test_create_failure_fallback();
  test_aligned_partitioning_and_nested();
  test_concurrent_dispatch();
  test_exception_ascending_order();
  test_mxcsr_16_states();
  test_affinity_and_env();
  test_global_pool_and_fork(false);
  std::cout << "platform.cpu_thread_pool: PASS\n";
  return 0;
}
