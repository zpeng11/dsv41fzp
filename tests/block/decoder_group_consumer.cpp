// P0076 fixed-model twenty-layer decoder-group public consumer. The zero-payload
// fixture checks construction, one normal step with borrowed residual/pre
// handoff, MXCSR preservation and capacity rejection that leaves it usable.

#include "df/block/decoder_group.h"

#include "decoder_group_consumer_fixture.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace block = df::block;

using Fixture = decoder_group_consumer_test::ZeroWeights;
inline constexpr std::size_t kH = decoder_group_consumer_test::kH;
inline constexpr std::size_t kDim = decoder_group_consumer_test::kDim;
inline constexpr std::uint32_t kSteps = 1;

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

bool finite_bf16(std::uint16_t value) {
  return (value & 0x7F80u) != 0x7F80u;
}

bool finite_fp32(std::uint32_t value) {
  return (value & 0x7FFFFFFFu) < 0x7F800000u;
}

std::vector<std::uint16_t> residual_input() {
  std::vector<std::uint16_t> residual(kH * kDim, 0x3C00u);
  for (std::size_t index = 0; index < residual.size(); ++index) {
    residual[index] = static_cast<std::uint16_t>(0x3C00u + index % 17);
  }
  return residual;
}

}  // namespace

int main() {
  try {
    Fixture zero;
    block::DecoderGroupSession session(zero.weights(), kSteps);
    require(session.next_position() == 0, "fresh session is not at position 0");
    require(session.valid(), "fresh session is invalid");

    std::vector<std::uint16_t> residual = residual_input();
    std::array<std::uint32_t, kH> pre{0x3F000000u, 0xBE800000u, 0x3FA00000u,
                                     0x3F400000u};

    const unsigned saved_csr = _mm_getcsr();
    const unsigned probe_csr = (saved_csr & ~0x6000u) | 0x8040u;
    for (std::uint32_t step = 0; step < kSteps; ++step) {
      _mm_setcsr(probe_csr);
      block::DecoderGroupStepResult result{};
      try {
        result = session.step(residual, pre);
      } catch (...) {
        _mm_setcsr(saved_csr);
        throw;
      }
      const unsigned step_csr = _mm_getcsr();
      _mm_setcsr(saved_csr);
      require(step_csr == probe_csr,
              "successful group step changed the caller MXCSR");

      require(result.residual_bf16.size() == kH * kDim,
              "returned residual has the wrong length");
      for (const std::uint16_t value : result.residual_bf16) {
        require(finite_bf16(value), "returned residual is not finite");
      }
      for (const std::uint32_t value : result.next_pre_bits) {
        require(finite_fp32(value), "returned next pre is not finite");
      }
      require(session.next_position() == step + 1,
              "successful step did not advance the position");
      require(session.valid(), "successful step invalidated the session");

      residual.assign(result.residual_bf16.begin(), result.residual_bf16.end());
      pre = result.next_pre_bits;
    }

    _mm_setcsr(probe_csr);
    bool rejected = false;
    try {
      (void)session.step(residual, pre);
    } catch (const std::exception&) {
      rejected = true;
    }
    const unsigned exhaustion_csr = _mm_getcsr();
    _mm_setcsr(saved_csr);
    require(rejected, "capacity-exhausted step was not rejected");
    require(exhaustion_csr == probe_csr,
            "capacity rejection changed the caller MXCSR");
    require(session.next_position() == kSteps,
            "capacity rejection changed the session position");
    require(session.valid(), "capacity exhaustion invalidated the session");
  } catch (const std::exception& error) {
    std::cerr << "decoder_group_consumer: " << error.what() << '\n';
    return 1;
  }
  std::cout << "decoder_group_consumer: PASS\n";
  return 0;
}
