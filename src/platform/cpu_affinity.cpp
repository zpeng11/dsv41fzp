#include "cpu_affinity.h"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

// Parses Linux sched_getaffinity and /sys/devices/system/{cpu,node} sysfs
// without libnuma. Physical cores precede SMT siblings in NUMA-node order.
namespace df::platform {
namespace {

bool read_file_line(const char* path, char* buf, std::size_t size) noexcept {
  FILE* file = std::fopen(path, "r");
  if (file == nullptr) {
    return false;
  }
  const bool ok = std::fgets(buf, static_cast<int>(size), file) != nullptr;
  std::fclose(file);
  return ok;
}

int read_sysfs_int(const char* path) noexcept {
  char buf[64];
  if (!read_file_line(path, buf, sizeof(buf))) {
    return -1;
  }
  int value = -1;
  const char* end = buf + std::strlen(buf);
  while (end > buf && (end[-1] == '\n' || end[-1] == '\r' || end[-1] == ' ')) {
    --end;
  }
  const auto parsed = std::from_chars(buf, end, value);
  return (parsed.ec == std::errc{} && parsed.ptr == end && value >= 0) ? value : -1;
}

bool parse_nonneg_int(std::string_view text, int& out) noexcept {
  if (text.empty()) {
    return false;
  }
  int value = -1;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < 0) {
    return false;
  }
  out = value;
  return true;
}

void mark_cpulist_node(std::string_view list, int node, std::vector<int>& cpu_to_numa) {
  while (!list.empty() && (list.back() == '\n' || list.back() == '\r' || list.back() == ' ')) {
    list.remove_suffix(1);
  }
  std::size_t pos = 0;
  while (pos < list.size()) {
    const std::size_t comma = list.find(',', pos);
    const std::string_view token =
        list.substr(pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos);
    const std::size_t dash = token.find('-');
    int first = -1, last = -1;
    if (dash == std::string_view::npos) {
      if (parse_nonneg_int(token, first)) {
        last = first;
      }
    } else if (parse_nonneg_int(token.substr(0, dash), first) &&
               parse_nonneg_int(token.substr(dash + 1), last) && first <= last) {
    } else {
      first = -1;
    }
    if (first >= 0) {
      for (int cpu = first; cpu <= last && static_cast<std::size_t>(cpu) < cpu_to_numa.size();
           ++cpu) {
        cpu_to_numa[static_cast<std::size_t>(cpu)] = node;
      }
    }
    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1;
  }
}

}  // namespace

CpuTopology probe_cpu_topology() noexcept {
  CpuTopology topo;
  try {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
      return topo;
    }
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &mask)) {
        topo.allowed_cpus.push_back(cpu);
      }
    }
    if (topo.allowed_cpus.empty()) {
      return topo;
    }
    topo.cpu_to_numa.assign(static_cast<std::size_t>(topo.allowed_cpus.back() + 1), -1);

    char path[128];
    char line[1024];
    for (int node = 0; node < 64; ++node) {
      std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
      if (read_file_line(path, line, sizeof(line))) {
        mark_cpulist_node(line, node, topo.cpu_to_numa);
      }
    }

    struct CpuEntry {
      int numa;
      int package;
      int core;
      int cpu;
    };
    std::vector<CpuEntry> entries;
    entries.reserve(topo.allowed_cpus.size());
    for (int cpu : topo.allowed_cpus) {
      std::snprintf(path, sizeof(path),
                    "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
      const int pkg = read_sysfs_int(path);
      std::snprintf(path, sizeof(path),
                    "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
      const int core = read_sysfs_int(path);
      const int numa = topo.cpu_to_numa[static_cast<std::size_t>(cpu)];
      entries.push_back({numa >= 0 ? numa : 0, pkg >= 0 ? pkg : 0, core, cpu});
    }
    std::sort(entries.begin(), entries.end(), [](const CpuEntry& a, const CpuEntry& b) {
      return std::tie(a.numa, a.package, a.core, a.cpu) <
             std::tie(b.numa, b.package, b.core, b.cpu);
    });

    std::set<std::tuple<int, int, int>> seen_cores;
    std::vector<int> siblings;
    topo.physical_order.reserve(entries.size());
    for (const CpuEntry& entry : entries) {
      if (entry.core < 0 || seen_cores.emplace(entry.numa, entry.package, entry.core).second) {
        topo.physical_order.push_back(entry.cpu);
      } else {
        siblings.push_back(entry.cpu);
      }
    }
    topo.physical_count = topo.physical_order.size();
    topo.physical_order.insert(topo.physical_order.end(), siblings.begin(), siblings.end());
  } catch (...) {
    return CpuTopology{};
  }
  return topo;
}

AffinityConfig parse_affinity_env(const char* value, const CpuTopology& topo) noexcept {
  AffinityConfig cfg;
  if (value == nullptr || *value == '\0' || std::strcmp(value, "off") == 0) {
    return cfg;
  }
  try {
    const std::string_view text(value);
    if (text == "physical") {
      cfg.mode = AffinityMode::kPhysical;
      return cfg;
    }
    if (text.starts_with("numa:")) {
      int node = -1;
      if (!parse_nonneg_int(text.substr(5), node)) {
        return {};
      }
      const bool has_cpu = std::any_of(topo.allowed_cpus.begin(), topo.allowed_cpus.end(),
                                       [&](int cpu) {
                                         const auto idx = static_cast<std::size_t>(cpu);
                                         return idx < topo.cpu_to_numa.size() &&
                                                topo.cpu_to_numa[idx] == node;
                                       });
      if (!has_cpu) {
        return {};
      }
      cfg.mode = AffinityMode::kNuma;
      cfg.numa_node = node;
      return cfg;
    }
    if (text.starts_with("list:")) {
      const std::string_view list = text.substr(5);
      if (list.empty()) {
        return {};
      }
      std::size_t pos = 0;
      while (pos <= list.size()) {
        const std::size_t comma = list.find(',', pos);
        const std::string_view token = list.substr(
            pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos);
        int cpu = -1;
        if (!parse_nonneg_int(token, cpu) ||
            !std::binary_search(topo.allowed_cpus.begin(), topo.allowed_cpus.end(), cpu)) {
          return {};
        }
        cfg.explicit_cpus.push_back(cpu);
        if (comma == std::string_view::npos) {
          break;
        }
        pos = comma + 1;
      }
      cfg.mode = AffinityMode::kList;
      return cfg;
    }
  } catch (...) {
    return {};
  }
  return {};
}

std::vector<int> resolve_worker_cpus(const AffinityConfig& cfg,
                                     const CpuTopology& topo,
                                     std::size_t workers) noexcept {
  std::vector<int> result;
  if (cfg.mode == AffinityMode::kOff || workers == 0) {
    return result;
  }
  try {
    if (cfg.mode == AffinityMode::kPhysical) {
      const std::size_t count = std::min(workers, topo.physical_order.size());
      result.assign(topo.physical_order.begin(),
                    topo.physical_order.begin() + static_cast<std::ptrdiff_t>(count));
    } else if (cfg.mode == AffinityMode::kNuma) {
      for (std::size_t i = 0; i < topo.physical_count; ++i) {
        const int cpu = topo.physical_order[i];
        const auto idx = static_cast<std::size_t>(cpu);
        if (idx < topo.cpu_to_numa.size() && topo.cpu_to_numa[idx] == cfg.numa_node) {
          result.push_back(cpu);
          if (result.size() == workers) {
            break;
          }
        }
      }
    } else if (cfg.mode == AffinityMode::kList) {
      const std::size_t count = std::min(workers, cfg.explicit_cpus.size());
      result.assign(cfg.explicit_cpus.begin(),
                    cfg.explicit_cpus.begin() + static_cast<std::ptrdiff_t>(count));
    }
  } catch (...) {
    result.clear();
  }
  return result;
}

bool pin_current_thread(int os_cpu) noexcept {
  if (os_cpu < 0 || os_cpu >= CPU_SETSIZE) {
    return false;
  }
  cpu_set_t mask;
  CPU_ZERO(&mask);
  CPU_SET(os_cpu, &mask);
  return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask) == 0;
}

}  // namespace df::platform
