// P0082 FP4 expert row-parallel benchmark.
//
// One process measures one (shape, path, worker-count) cell through the existing
// public expert entry or the construction-bound detail::run_expert entry, and writes
// the raw output for byte-for-byte comparison by the driver.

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
#include <span>
#include <string>
#include <vector>

#include <time.h>
#include <unistd.h>

namespace {

constexpr std::uint32_t kRouteWeightBits = 0x3F800000u;  // 1.0f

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

std::uint64_t fnv1a64(std::span<const std::uint8_t> bytes) {
  std::uint64_t hash = 0xCBF29CE484222325ull;
  for (const std::uint8_t byte : bytes) {
    hash ^= byte;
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

}  // namespace

int main(int argc, char** argv) {
  std::size_t d = 0;
  std::size_t h = 0;
  std::string path = "normal";
  int rounds = 0;  // 0 = auto
  int warmup = 2;
  std::uint64_t seed = 20261126;
  std::string out_prefix;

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
    } else if (arg == "--path") {
      path = next("--path");
    } else if (arg == "--rounds") {
      rounds = std::stoi(next("--rounds"));
    } else if (arg == "--warmup") {
      warmup = std::stoi(next("--warmup"));
    } else if (arg == "--seed") {
      seed = std::stoull(next("--seed"));
    } else if (arg == "--out-prefix") {
      out_prefix = next("--out-prefix");
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      return 2;
    }
  }
  if (d == 0 || h == 0 || d % 32 != 0 || h % 32 != 0 || (path != "normal" && path != "bound")) {
    std::fprintf(stderr, "--d/--h must be positive multiples of 32 and --path normal|bound\n");
    return 2;
  }

  // Runtime version check against the compiled metadata (docs/BUILD.md §6).
  const std::string source_dir = P0082_SOURCE_DIR;
  const std::string runtime_sha = capture("git -C \"" + source_dir + "\" rev-parse HEAD 2>/dev/null");
  const std::string runtime_status =
      capture("git -C \"" + source_dir + "\" status --porcelain --untracked-files=normal 2>/dev/null");
  const int runtime_dirty = runtime_status == "unavailable" ? -1 : (runtime_status.empty() ? 0 : 1);
  const bool version_matches =
      runtime_sha == DF_GIT_SHA && runtime_dirty == DF_GIT_DIRTY;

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

  std::vector<std::uint8_t> input_codes(d);
  std::vector<std::uint8_t> input_scales(d / 32);
  std::vector<std::uint16_t> gate(h);
  std::vector<std::uint16_t> up(h);
  std::vector<std::uint16_t> hidden(h);
  std::vector<std::uint8_t> hidden_codes(h);
  std::vector<std::uint8_t> hidden_scales(h / 32);
  const df::quant::ExpertWorkspace work{input_codes, input_scales, gate, up,
                                        hidden,      hidden_codes,  hidden_scales};

  std::vector<std::uint16_t> checked;
  if (path == "bound") {
    // Validate the generated parameters once through the checked public entry, untimed.
    checked.assign(d, 0);
    df::quant::expert(input, w1.view, w2.view, w3.view, kRouteWeightBits, work, checked);
  }

  constexpr std::array<int, 4> kWorkers{0, 2, 4, 8};
  struct Cell {
    int workers{};
    std::vector<double> wall_ns;
    std::vector<double> cpu_ns;
    std::vector<std::uint16_t> out;
  };
  std::array<Cell, kWorkers.size()> cells{};
  for (std::size_t i = 0; i < cells.size(); ++i) {
    cells[i].workers = kWorkers[i];
    cells[i].out.assign(d, 0);
  }

  const auto set_mode = [](int workers) {
    if (workers >= 2) {
      setenv("DF_EXPERT_ROW_PARALLEL", "1", 1);
      setenv("DF_EXPERT_ROW_WORKERS", std::to_string(workers).c_str(), 1);
    } else {
      unsetenv("DF_EXPERT_ROW_PARALLEL");
      unsetenv("DF_EXPERT_ROW_WORKERS");
    }
  };
  const auto run = [&](std::span<std::uint16_t> target) {
    if (path == "bound") {
      df::quant::detail::run_expert(input, w1.view, w2.view, w3.view, kRouteWeightBits, work,
                                    target);
    } else {
      df::quant::expert(input, w1.view, w2.view, w3.view, kRouteWeightBits, work, target);
    }
  };

  for (Cell& cell : cells) {
    set_mode(cell.workers);
    for (int i = 0; i < warmup; ++i) {
      run(cell.out);
    }
  }

  if (rounds <= 0) {
    double round_ns = 0;
    for (Cell& cell : cells) {
      set_mode(cell.workers);
      const auto start = std::chrono::steady_clock::now();
      run(cell.out);
      round_ns +=
          std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start)
              .count();
    }
    constexpr double kTargetNs = 750e6;
    rounds = std::clamp(static_cast<int>(std::ceil(kTargetNs / std::max(round_ns, 1.0))), 7, 2000);
  }

  // Interleave configs so drifting background load hits every config alike.
  const auto measure_start = std::chrono::steady_clock::now();
  for (int round = 0; round < rounds; ++round) {
    for (std::size_t k = 0; k < cells.size(); ++k) {
      Cell& cell = cells[(static_cast<std::size_t>(round) + k) % cells.size()];
      set_mode(cell.workers);
      timespec cpu_start{};
      timespec cpu_stop{};
      const auto wall_start = std::chrono::steady_clock::now();
      clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu_start);
      run(cell.out);
      clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &cpu_stop);
      const auto wall_stop = std::chrono::steady_clock::now();
      cell.wall_ns.push_back(
          std::chrono::duration<double, std::nano>(wall_stop - wall_start).count());
      cell.cpu_ns.push_back(
          static_cast<double>(cpu_stop.tv_sec - cpu_start.tv_sec) * 1e9 +
          static_cast<double>(cpu_stop.tv_nsec - cpu_start.tv_nsec));
    }
  }
  const double process_wall_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - measure_start).count();

  for (std::size_t i = 0; i < cells.size(); ++i) {
    if (cells[i].out != cells[0].out) {
      std::fprintf(stderr, "workers=%d output differs from serial\n", cells[i].workers);
      return 3;
    }
    if (path == "bound" && cells[i].out != checked) {
      std::fprintf(stderr, "bound output differs from the validated public output\n");
      return 3;
    }
    if (!out_prefix.empty()) {
      const std::string file = out_prefix + "_w" + std::to_string(cells[i].workers) + ".bin";
      std::ofstream raw(file, std::ios::binary | std::ios::trunc);
      raw.write(reinterpret_cast<const char*>(cells[i].out.data()),
                static_cast<std::streamsize>(cells[i].out.size() * sizeof(cells[i].out[0])));
    }
  }

  std::printf(
      "{\"d\":%zu,\"h\":%zu,\"path\":\"%s\",\"version\":\"%s\",\"compiled_git_sha\":\"%s\","
      "\"compiled_dirty\":%d,\"runtime_git_sha\":\"%s\",\"runtime_dirty\":%d,"
      "\"version_matches\":%s,\"seed\":%llu,\"route_weight_bits\":%u,\"warmup\":%d,"
      "\"rounds\":%d,\"process_wall_s\":%.6f,\"cells\":[",
      d, h, path.c_str(), DF_VERSION_STRING, DF_GIT_SHA, DF_GIT_DIRTY, runtime_sha.c_str(),
      runtime_dirty, version_matches ? "true" : "false",
      static_cast<unsigned long long>(seed), kRouteWeightBits, warmup, rounds, process_wall_s);
  for (std::size_t i = 0; i < cells.size(); ++i) {
    const Cell& cell = cells[i];
    const Stats stats = summarize(cell.wall_ns);
    const double wall_s = std::accumulate(cell.wall_ns.begin(), cell.wall_ns.end(), 0.0) * 1e-9;
    const double cpu_s = std::accumulate(cell.cpu_ns.begin(), cell.cpu_ns.end(), 0.0) * 1e-9;
    const auto out_bytes = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(cell.out.data()),
        cell.out.size() * sizeof(cell.out[0]));
    std::printf(
        "%s{\"workers\":%d,\"mode\":\"%s\",\"samples\":%d,\"min_ns\":%.1f,\"p10_ns\":%.1f,"
        "\"median_ns\":%.1f,\"mean_ns\":%.1f,\"p90_ns\":%.1f,\"max_ns\":%.1f,"
        "\"wall_s\":%.6f,\"cpu_s\":%.6f,\"cpu_ratio\":%.3f,\"out_fnv1a64\":\"%016llx\","
        "\"out_bytes\":%zu}",
        i == 0 ? "" : ",", cell.workers, cell.workers >= 2 ? "parallel" : "serial",
        static_cast<int>(cell.wall_ns.size()), stats.min_ns, stats.p10_ns, stats.median_ns,
        stats.mean_ns, stats.p90_ns, stats.max_ns, wall_s, cpu_s,
        wall_s > 0 ? cpu_s / wall_s : 0.0, static_cast<unsigned long long>(fnv1a64(out_bytes)),
        out_bytes.size());
  }
  std::printf("]}\n");
  if (!version_matches) {
    std::fprintf(stderr,
                 "warning: compiled version metadata (%s, %s, dirty=%d) does not match the "
                 "current work tree (%s, dirty=%d)\n",
                 DF_VERSION_STRING, DF_GIT_SHA, DF_GIT_DIRTY, runtime_sha.c_str(),
                 runtime_dirty);
  }
  return 0;
}
