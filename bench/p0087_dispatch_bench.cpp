// P0087 row-dispatch microbenchmark: persistent pool versus pthread create/join.
#include "row_parallel.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const auto rows = std::stoull(argv[1]);
  const auto inner = std::stoull(argv[2]);
  std::vector<std::uint64_t> output(rows);
  auto execute = [&] {
    df::quant::detail::project_rows(rows, "DF_EXPERT_ROW_PARALLEL", [&](std::size_t row) {
      std::uint64_t value = row + 1;
      for (std::size_t i = 0; i < inner; ++i) {
        value = (value ^ (value >> 13)) * 0x9e3779b97f4a7c15ULL + i;
      }
      output[row] = value;
    });
  };
  execute();
  std::vector<double> samples;
  for (int repeat = 0; repeat < 21; ++repeat) {
    const auto start = std::chrono::steady_clock::now();
    execute();
    samples.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
  }
  std::ofstream raw(argv[3], std::ios::binary);
  raw.write(reinterpret_cast<const char*>(output.data()), output.size() * sizeof(output[0]));
  if (!raw) return 3;
  std::sort(samples.begin(), samples.end());
  std::cout << "{\"median_seconds\":" << samples[10] << ",\"samples_seconds\":[";
  for (std::size_t i = 0; i < samples.size(); ++i) {
    if (i) std::cout << ',';
    std::cout << samples[i];
  }
  std::cout << "]}\n";
}
