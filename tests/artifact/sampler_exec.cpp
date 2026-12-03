// P0088 synthetic-logits executor for the D0065 sampling parity contract.
#include "sampler.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

int main() {
  using df::program::detail::Sampler;
  using df::program::detail::SamplingConfig;
  SamplingConfig config;
  std::string temperature;
  std::size_t steps = 0;
  if (!(std::cin >> temperature >> config.top_p >> config.top_k >> config.seed >>
        steps)) {
    return 1;
  }
  config.temperature = std::strtod(temperature.c_str(), nullptr);
  Sampler sampler(config);
  for (std::size_t step = 0; step != steps; ++step) {
    std::uint32_t greedy = 0;
    std::size_t count = 0;
    if (!(std::cin >> greedy >> count)) return 1;
    std::vector<std::uint32_t> bits(count);
    for (auto& value : bits) {
      if (!(std::cin >> value)) return 1;
    }
    // Inactive selection is a complete no-op, including private RNG state.
    std::array<std::byte, sizeof(Sampler)> before;
    std::memcpy(before.data(), &sampler, sizeof(Sampler));
    const auto selected = sampler.select(bits, greedy);
    if (!sampler.active() &&
        std::memcmp(before.data(), &sampler, sizeof(Sampler)) != 0) {
      return 2;
    }
    std::cout << selected << '\n';
  }
}
