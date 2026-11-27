// P0084 FP4 expert product-lookup benchmark.
//
// Two process modes keep first-use and warm measurements separate:
//   --mode cold  a fresh process runs exactly one cell (one entry path, one lookup
//                setting) as its first expert call, so the sample is the process's
//                first use of the code path and, for lookup, of the product table.
//                It says nothing about hardware cache state.
//   --mode warm  a fresh process warms up all four cells {normal, bound} x lookup
//                {0, 1} and then measures them interleaved with a fixed rotation.
// Every cell owns its workspace; warm mode compares the complete BF16 output and all
// seven workspace slices bitwise across lookup settings and entry paths.
//
// The emitted JSON carries the compiled version metadata, the runtime work-tree
// state, the affinity mask and a sha256 manifest of the source and library under test.

#include "df/quant/expert.h"

#include "detail.h"

#include "df/version_info.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <sched.h>
#include <span>
#include <string>
#include <vector>

#include <time.h>

namespace {

constexpr std::uint32_t kRouteWeightBits = 0x3F800000u;  // 1.0f
constexpr std::size_t kCellCount = 4;
constexpr std::uint64_t kFnvOffset = 0xCBF29CE484222325ull;

struct Stats {
  double min_ns;
  double p10_ns;
  double median_ns;
  double mean_ns;
  double p90_ns;
  double max_ns;
};

Stats summarize(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  const auto at = [&](double q) {
    const std::size_t i = static_cast<std::size_t>(q * static_cast<double>(samples.size() - 1));
    return samples[std::min(i, samples.size() - 1)];
  };
  double sum = 0;
  for (const double value : samples) {
    sum += value;
  }
  return {samples.front(), at(0.10), at(0.50), sum / static_cast<double>(samples.size()),
          at(0.90), samples.back()};
}

std::uint64_t fnv1a64(std::uint64_t hash, const void* data, std::size_t bytes) {
  const auto* raw = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < bytes; ++i) {
    hash ^= raw[i];
    hash *= 0x100000001B3ull;
  }
  return hash;
}

std::string capture(const std::string& command) {
  FILE* pipe = popen(command.c_str(), "r");
  if (pipe == nullptr) {
    return "unavailable";
  }
  std::string value;
  char buffer[512];
  while (std::fgets(buffer, sizeof(buffer), pipe) != nullptr) {
    value += buffer;
  }
  pclose(pipe);
  while (!value.empty() && (value.back() == '\n' || value.back() == '\r')) {
    value.pop_back();
  }
  return value;
}

std::string sha256_of(const std::string& path) {
  const std::string value = capture("sha256sum \"" + path + "\" 2>/dev/null | cut -d' ' -f1");
  return value.empty() ? "unavailable" : value;
}

std::string affinity_mask() {
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) != 0) {
    return "unavailable";
  }
  std::string mask;
  bool started = false;
  for (int cpu = CPU_SETSIZE - 1; cpu >= 0; --cpu) {
    const bool present = CPU_ISSET(cpu, &set);
    if (!present && !started) {
      continue;
    }
    if (present) {
      started = true;
    }
    mask.push_back(present ? '1' : '0');
  }
  return mask.empty() ? "none" : mask;
}

std::uint16_t bf16_from_unit(double unit) {
  // The 24-bit numerator over 2^23 is exactly representable in binary32.
  const float value = static_cast<float>(unit);
  return df::quant::detail::bf16_rne(std::bit_cast<std::uint32_t>(value));
}

struct Matrix {
  df::quant::ExpertMatrix view;
  std::vector<std::uint8_t> packed;
  std::vector<std::uint8_t> scales;
};

Matrix make_matrix(std::size_t n, std::size_t k, std::mt19937_64& rng) {
  Matrix matrix;
  matrix.packed.resize(n * (k / 2));
  matrix.scales.resize(n * (k / 32));
  for (std::uint8_t& byte : matrix.packed) {
    byte = static_cast<std::uint8_t>(rng() & 0xFFu);
  }
  // E8M0 codes 120..127; 0xFF is the only rejected code.
  for (std::uint8_t& scale : matrix.scales) {
    scale = static_cast<std::uint8_t>(120 + (rng() % 8));
  }
  matrix.view = {n, k, matrix.packed, matrix.scales};
  return matrix;
}

// Per-cell workspace storage; every cell owns its buffers so final contents can be
// compared without aliasing.
struct WorkspaceStore {
  std::vector<std::uint8_t> input_codes;
  std::vector<std::uint8_t> input_scales;
  std::vector<std::uint16_t> gate;
  std::vector<std::uint16_t> up;
  std::vector<std::uint16_t> hidden;
  std::vector<std::uint8_t> hidden_codes;
  std::vector<std::uint8_t> hidden_scales;

  void resize(std::size_t d, std::size_t h) {
    input_codes.assign(d, 0);
    input_scales.assign(d / 32, 0);
    gate.assign(h, 0);
    up.assign(h, 0);
    hidden.assign(h, 0);
    hidden_codes.assign(h, 0);
    hidden_scales.assign(h / 32, 0);
  }

  df::quant::ExpertWorkspace view() {
    return {input_codes, input_scales, gate, up, hidden, hidden_codes, hidden_scales};
  }

  std::size_t bytes() const {
    return input_codes.size() + input_scales.size() + gate.size() * sizeof(gate[0]) +
           up.size() * sizeof(up[0]) + hidden.size() * sizeof(hidden[0]) +
           hidden_codes.size() + hidden_scales.size();
  }

  std::uint64_t hash() const {
    std::uint64_t hash = kFnvOffset;
    hash = fnv1a64(hash, input_codes.data(), input_codes.size());
    hash = fnv1a64(hash, input_scales.data(), input_scales.size());
    hash = fnv1a64(hash, gate.data(), gate.size() * sizeof(gate[0]));
    hash = fnv1a64(hash, up.data(), up.size() * sizeof(up[0]));
    hash = fnv1a64(hash, hidden.data(), hidden.size() * sizeof(hidden[0]));
    hash = fnv1a64(hash, hidden_codes.data(), hidden_codes.size());
    hash = fnv1a64(hash, hidden_scales.data(), hidden_scales.size());
    return hash;
  }

  bool operator==(const WorkspaceStore& other) const {
    return input_codes == other.input_codes && input_scales == other.input_scales &&
           gate == other.gate && up == other.up && hidden == other.hidden &&
           hidden_codes == other.hidden_codes && hidden_scales == other.hidden_scales;
  }

  void dump(std::ofstream& raw) const {
    raw.write(reinterpret_cast<const char*>(input_codes.data()),
              static_cast<std::streamsize>(input_codes.size()));
    raw.write(reinterpret_cast<const char*>(input_scales.data()),
              static_cast<std::streamsize>(input_scales.size()));
    raw.write(reinterpret_cast<const char*>(gate.data()),
              static_cast<std::streamsize>(gate.size() * sizeof(gate[0])));
    raw.write(reinterpret_cast<const char*>(up.data()),
              static_cast<std::streamsize>(up.size() * sizeof(up[0])));
    raw.write(reinterpret_cast<const char*>(hidden.data()),
              static_cast<std::streamsize>(hidden.size() * sizeof(hidden[0])));
    raw.write(reinterpret_cast<const char*>(hidden_codes.data()),
              static_cast<std::streamsize>(hidden_codes.size()));
    raw.write(reinterpret_cast<const char*>(hidden_scales.data()),
              static_cast<std::streamsize>(hidden_scales.size()));
  }
};

struct Cell {
  int lookup{};
  bool bound{};
  std::size_t cold_order{};
  double cold_ns{};
  std::vector<double> wall_ns;
  std::vector<double> cpu_ns;
  std::vector<std::uint16_t> out;
  WorkspaceStore workspace;
  std::uint64_t out_hash{};
  std::uint64_t workspace_hash{};
};

std::uint64_t out_hash_of(const Cell& cell) {
  return fnv1a64(kFnvOffset, cell.out.data(), cell.out.size() * sizeof(cell.out[0]));
}

void set_lookup(int lookup) {
  setenv("DF_EXPERT_PRODUCT_LOOKUP", lookup != 0 ? "1" : "0", 1);
}

}  // namespace

int main(int argc, char** argv) {
  std::size_t d = 0;
  std::size_t h = 0;
  int workers = 1;
  int rounds = 0;  // 0 = auto
  int warmup = 2;
  std::uint64_t seed = 20261127;
  std::string label = "shape";
  std::string mode = "warm";
  std::string entry = "normal";
  int lookup = 0;
  std::string dump_prefix;
  std::string library_path;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", name);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--d") {
      d = std::stoull(next("--d"));
    } else if (arg == "--h") {
      h = std::stoull(next("--h"));
    } else if (arg == "--workers") {
      workers = std::stoi(next("--workers"));
    } else if (arg == "--rounds") {
      rounds = std::stoi(next("--rounds"));
    } else if (arg == "--warmup") {
      warmup = std::stoi(next("--warmup"));
    } else if (arg == "--seed") {
      seed = std::stoull(next("--seed"));
    } else if (arg == "--label") {
      label = next("--label");
    } else if (arg == "--mode") {
      mode = next("--mode");
    } else if (arg == "--entry") {
      entry = next("--entry");
    } else if (arg == "--lookup") {
      lookup = std::stoi(next("--lookup"));
    } else if (arg == "--dump-prefix") {
      dump_prefix = next("--dump-prefix");
    } else if (arg == "--library") {
      library_path = next("--library");
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }
  if (d == 0 || h == 0 || d % 32 != 0 || h % 32 != 0 || workers < 1 || workers > 256 ||
      warmup < 0) {
    std::fprintf(stderr, "--d/--h must be positive multiples of 32, --workers 1..256\n");
    return 2;
  }
  if (mode != "cold" && mode != "warm") {
    std::fprintf(stderr, "--mode cold|warm\n");
    return 2;
  }
  if (entry != "normal" && entry != "bound") {
    std::fprintf(stderr, "--entry normal|bound\n");
    return 2;
  }
  if (lookup != 0 && lookup != 1) {
    std::fprintf(stderr, "--lookup 0|1\n");
    return 2;
  }
  const bool cold_mode = mode == "cold";

  // Runtime version check against the compiled metadata (docs/BUILD.md §6).
  const std::string source_dir = P0084_SOURCE_DIR;
  const std::string runtime_sha = capture("git -C \"" + source_dir + "\" rev-parse HEAD 2>/dev/null");
  const std::string runtime_status =
      capture("git -C \"" + source_dir + "\" status --porcelain --untracked-files=normal 2>/dev/null");
  const int runtime_dirty = runtime_status == "unavailable" ? -1 : (runtime_status.empty() ? 0 : 1);
  const bool version_matches = runtime_sha == DF_GIT_SHA && runtime_dirty == DF_GIT_DIRTY;

  std::mt19937_64 rng(seed);
  std::vector<std::uint16_t> input(d);
  for (std::uint16_t& value : input) {
    // 24 random bits mapped to [-1, 1) with an exact power-of-two divisor.
    const double unit = static_cast<double>(rng() >> 40) / 8388608.0 - 1.0;
    value = bf16_from_unit(unit);
  }
  Matrix w1 = make_matrix(h, d, rng);
  Matrix w2 = make_matrix(d, h, rng);
  Matrix w3 = make_matrix(h, d, rng);

  std::array<Cell, kCellCount> cells{};
  std::size_t active = kCellCount;
  if (cold_mode) {
    // A single cell, so the measured call is the process's first expert call.
    active = 1;
    cells[0].bound = entry == "bound";
    cells[0].lookup = lookup;
  } else {
    for (std::size_t i = 0; i < cells.size(); ++i) {
      cells[i].bound = (i / 2) == 1;
      cells[i].lookup = static_cast<int>(i % 2);
    }
    // One untimed checked call validates the generated parameters before timing.
    // It runs the scalar path so an inherited lookup=1 environment cannot
    // pre-initialize the product table ahead of the cells under test.
    WorkspaceStore scratch;
    scratch.resize(d, h);
    std::vector<std::uint16_t> checked(d, 0);
    auto work = scratch.view();
    set_lookup(0);
    df::quant::expert(input, w1.view, w2.view, w3.view, kRouteWeightBits, work, checked);
  }
  for (std::size_t i = 0; i < active; ++i) {
    cells[i].out.assign(d, 0);
    cells[i].workspace.resize(d, h);
  }

  // Row-parallel setting is fixed for the whole process.
  if (workers >= 2) {
    setenv("DF_EXPERT_ROW_PARALLEL", "1", 1);
    setenv("DF_EXPERT_ROW_WORKERS", std::to_string(workers).c_str(), 1);
  } else {
    unsetenv("DF_EXPERT_ROW_PARALLEL");
    unsetenv("DF_EXPERT_ROW_WORKERS");
  }

  const auto run = [&](Cell& cell) {
    auto work = cell.workspace.view();
    if (cell.bound) {
      df::quant::detail::run_expert(input, w1.view, w2.view, w3.view, kRouteWeightBits, work,
                                    cell.out);
    } else {
      df::quant::expert(input, w1.view, w2.view, w3.view, kRouteWeightBits, work, cell.out);
    }
  };
  const auto timed = [&](Cell& cell) {
    set_lookup(cell.lookup);
    timespec cpu_start{};
    timespec cpu_stop{};
    const auto wall_start = std::chrono::steady_clock::now();
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu_start);
    run(cell);
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu_stop);
    const auto wall_stop = std::chrono::steady_clock::now();
    cell.wall_ns.push_back(
        std::chrono::duration<double, std::nano>(wall_stop - wall_start).count());
    cell.cpu_ns.push_back(static_cast<double>(cpu_stop.tv_sec - cpu_start.tv_sec) * 1e9 +
                          static_cast<double>(cpu_stop.tv_nsec - cpu_start.tv_nsec));
  };

  const std::string load_before = capture("cat /proc/loadavg");
  double process_wall_s = 0;

  if (cold_mode) {
    // Exactly one timed call, nothing before it; no warmup is possible.
    warmup = 0;
    timed(cells[0]);
    cells[0].cold_order = 0;
    cells[0].cold_ns = cells[0].wall_ns.back();
    rounds = 1;
  } else {
    // Fixed deterministic rotation; cold is measured by separate processes.
    for (std::size_t step = 0; step < kCellCount; ++step) {
      Cell& cell = cells[(step + 1) % kCellCount];
      set_lookup(cell.lookup);
      run(cell);
    }
    for (int i = 0; i < warmup; ++i) {
      for (std::size_t step = 0; step < kCellCount; ++step) {
        Cell& cell = cells[(step + i) % kCellCount];
        set_lookup(cell.lookup);
        run(cell);
      }
    }

    if (rounds <= 0) {
      // One calibration round visits every cell once.
      double round_ns = 0;
      for (std::size_t step = 0; step < kCellCount; ++step) {
        Cell& cell = cells[step];
        set_lookup(cell.lookup);
        const auto start = std::chrono::steady_clock::now();
        run(cell);
        round_ns +=
            std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start)
                .count();
      }
      constexpr double kTargetNs = 750e6;
      rounds =
          std::clamp(static_cast<int>(std::ceil(kTargetNs / std::max(round_ns, 1.0))), 7, 2000);
    }

    const auto measure_start = std::chrono::steady_clock::now();
    for (int round = 0; round < rounds; ++round) {
      for (std::size_t step = 0; step < kCellCount; ++step) {
        Cell& cell = cells[(step + static_cast<std::size_t>(round)) % kCellCount];
        timed(cell);
      }
    }
    process_wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - measure_start).count();
  }
  const std::string load_after = capture("cat /proc/loadavg");

  for (std::size_t i = 0; i < active; ++i) {
    cells[i].out_hash = out_hash_of(cells[i]);
    cells[i].workspace_hash = cells[i].workspace.hash();
  }

  // Warm-mode parity: lookup inside one entry path, then entry path at one lookup.
  const auto index = [](bool bound, int lookup_value) {
    return (bound ? 2u : 0u) + static_cast<std::size_t>(lookup_value);
  };
  constexpr int kMaxPairs = 4;
  std::array<bool, kMaxPairs> out_match{};
  std::array<bool, kMaxPairs> workspace_match{};
  std::array<const char*, kMaxPairs> pair_name{};
  int pairs = 0;
  if (!cold_mode) {
    for (bool bound : {false, true}) {
      out_match[pairs] = cells[index(bound, 0)].out == cells[index(bound, 1)].out;
      workspace_match[pairs] =
          cells[index(bound, 0)].workspace == cells[index(bound, 1)].workspace;
      pair_name[pairs] = bound ? "bound_lookup0_vs_lookup1" : "normal_lookup0_vs_lookup1";
      ++pairs;
    }
    for (int lookup_value = 0; lookup_value < 2; ++lookup_value) {
      out_match[pairs] = cells[index(false, lookup_value)].out == cells[index(true, lookup_value)].out;
      workspace_match[pairs] =
          cells[index(false, lookup_value)].workspace == cells[index(true, lookup_value)].workspace;
      pair_name[pairs] =
          lookup_value == 0 ? "lookup0_normal_vs_bound" : "lookup1_normal_vs_bound";
      ++pairs;
    }
  }
  bool parity_ok = true;
  for (int i = 0; i < pairs; ++i) {
    parity_ok = parity_ok && out_match[i] && workspace_match[i];
  }

  if (!dump_prefix.empty()) {
    for (std::size_t i = 0; i < active; ++i) {
      const Cell& cell = cells[i];
      const std::string stem = dump_prefix + "_" + (cell.bound ? "bound" : "normal") + "_lookup" +
                               std::to_string(cell.lookup);
      std::ofstream raw_out(stem + "_out.bin", std::ios::binary | std::ios::trunc);
      raw_out.write(reinterpret_cast<const char*>(cell.out.data()),
                    static_cast<std::streamsize>(cell.out.size() * sizeof(cell.out[0])));
      std::ofstream raw_ws(stem + "_ws.bin", std::ios::binary | std::ios::trunc);
      cell.workspace.dump(raw_ws);
    }
  }

  std::printf(
      "{\"label\":\"%s\",\"mode\":\"%s\",\"d\":%zu,\"h\":%zu,\"workers\":%d,"
      "\"row_parallel\":\"%s\",\"version\":\"%s\",\"compiled_git_sha\":\"%s\","
      "\"compiled_dirty\":%d,\"runtime_git_sha\":\"%s\",\"runtime_dirty\":%d,"
      "\"version_matches\":%s,\"seed\":%llu,\"route_weight_bits\":%u,\"warmup\":%d,"
      "\"rounds\":%d,\"process_wall_s\":%.6f,\"affinity_mask\":\"%s\","
      "\"loadavg_before\":\"%s\",\"loadavg_after\":\"%s\",\"source_manifest\":{"
      "\"compute_cpp\":\"%s\",\"expert_cpp\":\"%s\",\"linear_cpp\":\"%s\","
      "\"detail_h\":\"%s\",\"library\":\"%s\"},\"workspace\":["
      "{\"name\":\"input_codes\",\"bytes\":%zu},{\"name\":\"input_scales\",\"bytes\":%zu},"
      "{\"name\":\"gate\",\"bytes\":%zu},{\"name\":\"up\",\"bytes\":%zu},"
      "{\"name\":\"hidden\",\"bytes\":%zu},{\"name\":\"hidden_codes\",\"bytes\":%zu},"
      "{\"name\":\"hidden_scales\",\"bytes\":%zu}],\"cells\":[",
      label.c_str(), mode.c_str(), d, h, workers, workers >= 2 ? "parallel" : "serial",
      DF_VERSION_STRING, DF_GIT_SHA, DF_GIT_DIRTY, runtime_sha.c_str(), runtime_dirty,
      version_matches ? "true" : "false", static_cast<unsigned long long>(seed), kRouteWeightBits,
      warmup, rounds, process_wall_s, affinity_mask().c_str(), load_before.c_str(),
      load_after.c_str(), sha256_of(source_dir + "/src/quant/compute.cpp").c_str(),
      sha256_of(source_dir + "/src/quant/expert.cpp").c_str(),
      sha256_of(source_dir + "/src/quant/linear.cpp").c_str(),
      sha256_of(source_dir + "/src/quant/detail.h").c_str(),
      sha256_of(library_path.empty() ? source_dir + "/build/cpu-release/src/quant/libdf_quant.a"
                                     : library_path)
          .c_str(),
      d, d / 32, h * sizeof(std::uint16_t), h * sizeof(std::uint16_t),
      h * sizeof(std::uint16_t), h, h / 32);

  for (std::size_t i = 0; i < active; ++i) {
    const Cell& cell = cells[i];
    const Stats stats = summarize(cell.wall_ns);
    const double wall_s = std::accumulate(cell.wall_ns.begin(), cell.wall_ns.end(), 0.0) * 1e-9;
    const double cpu_s = std::accumulate(cell.cpu_ns.begin(), cell.cpu_ns.end(), 0.0) * 1e-9;
    std::printf(
        "%s{\"entry\":\"%s\",\"lookup\":%d,\"cold\":%s,\"cold_order\":%zu,\"cold_us\":%.3f,"
        "\"samples\":%zu,\"min_us\":%.3f,\"p10_us\":%.3f,\"median_us\":%.3f,\"mean_us\":%.3f,"
        "\"p90_us\":%.3f,\"max_us\":%.3f,\"wall_s\":%.6f,\"cpu_s\":%.6f,\"cpu_ratio\":%.3f,"
        "\"out_fnv1a64\":\"%016llx\",\"out_bytes\":%zu,\"ws_fnv1a64\":\"%016llx\","
        "\"ws_bytes\":%zu}",
        i == 0 ? "" : ",", cell.bound ? "bound" : "normal", cell.lookup,
        cold_mode ? "true" : "false", cell.cold_order, cell.cold_ns * 1e-3, cell.wall_ns.size(),
        stats.min_ns * 1e-3, stats.p10_ns * 1e-3, stats.median_ns * 1e-3, stats.mean_ns * 1e-3,
        stats.p90_ns * 1e-3, stats.max_ns * 1e-3, wall_s, cpu_s,
        wall_s > 0 ? cpu_s / wall_s : 0.0, static_cast<unsigned long long>(cell.out_hash),
        cell.out.size() * sizeof(cell.out[0]),
        static_cast<unsigned long long>(cell.workspace_hash), cell.workspace.bytes());
  }

  std::printf("],\"lookup_ratio\":{");
  if (cold_mode) {
    std::printf("}");
  } else {
    for (int path = 0; path < 2; ++path) {
      const bool bound = path == 1;
      const double scalar = summarize(cells[index(bound, 0)].wall_ns).median_ns;
      const double lookup_value = summarize(cells[index(bound, 1)].wall_ns).median_ns;
      std::printf("%s\"%s\":%.4f", path == 0 ? "" : ",", bound ? "bound" : "normal",
                  scalar > 0 ? lookup_value / scalar : 0.0);
    }
    std::printf("}");
  }
  std::printf(",\"parity_checked\":%s,\"parity\":[", cold_mode ? "false" : "true");
  for (int i = 0; i < pairs; ++i) {
    std::printf("%s{\"pair\":\"%s\",\"out_equal\":%s,\"workspace_equal\":%s}",
                i == 0 ? "" : ",", pair_name[i], out_match[i] ? "true" : "false",
                workspace_match[i] ? "true" : "false");
  }
  std::printf("],\"parity_ok\":%s}\n", parity_ok ? "true" : "false");

  if (!version_matches) {
    std::fprintf(stderr,
                 "warning: compiled version metadata (%s, %s, dirty=%d) does not match the "
                 "current work tree (%s, dirty=%d)\n",
                 DF_VERSION_STRING, DF_GIT_SHA, DF_GIT_DIRTY, runtime_sha.c_str(), runtime_dirty);
  }
  if (!parity_ok) {
    std::fprintf(stderr, "lookup or entry-path parity failed\n");
    return 3;
  }
  return 0;
}
