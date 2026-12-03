#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// Linux CPU topology probe and opt-in worker affinity resolution (D0063).
// Never overrides external sched_getaffinity masks and never throws so
// noexcept callers can degrade safely to AffinityMode::kOff.
namespace df::platform {

enum class AffinityMode : std::uint8_t { kOff, kPhysical, kNuma, kList };

struct AffinityConfig {
  AffinityMode mode = AffinityMode::kOff;
  int numa_node = -1;
  std::vector<int> explicit_cpus;
};

struct CpuTopology {
  std::vector<int> allowed_cpus;
  std::vector<int> cpu_to_numa;
  std::vector<int> physical_order;
  std::size_t physical_count = 0;
};

CpuTopology probe_cpu_topology() noexcept;
AffinityConfig parse_affinity_env(const char* value, const CpuTopology& topo) noexcept;
std::vector<int> resolve_worker_cpus(const AffinityConfig& cfg,
                                     const CpuTopology& topo,
                                     std::size_t workers) noexcept;
bool pin_current_thread(int os_cpu) noexcept;

}  // namespace df::platform
