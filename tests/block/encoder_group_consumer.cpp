// P0077 public consumer with shared zero weights and two consecutive steps.

#include "df/block/encoder_group.h"

#include "encoder_group_consumer_fixture.h"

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

namespace attn = df::attn;
namespace block = df::block;
using Fixture = encoder_group_consumer_test::ZeroWeights;
constexpr std::size_t kH = encoder_group_consumer_test::kH;
constexpr std::size_t kDim = encoder_group_consumer_test::kDim;
constexpr std::size_t kC = encoder_group_consumer_test::kC;
constexpr std::size_t kJ = encoder_group_consumer_test::kJ;

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

}  // namespace

int main() {
  try {
    Fixture zero;
    const unsigned saved_csr = _mm_getcsr();
    block::EncoderGroupSession session(zero.weights(), 2);
    require(_mm_getcsr() == saved_csr, "construction changed MXCSR");
    require(session.valid() && session.next_position() == 0,
            "fresh session is not usable at position 0");

    std::array<std::int64_t, kC> ids1{}, ids14{};
    // docs/MODEL.md §2.1: the last valid layer.14 table row.
    ids14.back() = 384'016'681;
    const std::vector<std::uint8_t> codes(kC * kJ), scales(kC * (kJ / 32));
    const attn::EngramRows rows1{ids1, codes, scales};
    const attn::EngramRows rows14{ids14, codes, scales};
    std::vector<std::uint16_t> initial(kH * kDim);
    for (std::size_t index = 0; index < initial.size(); ++index) {
      initial[index] = static_cast<std::uint16_t>(0x3C00u + index % 17);
    }
    std::span<const std::uint16_t> residual = initial;
    std::array<std::uint32_t, kH> pre{
        0x3F000000u, 0xBE800000u, 0x3FA00000u, 0x3F400000u};
    for (std::uint32_t step = 0; step < 2; ++step) {
      const auto result = session.step({residual, pre, rows1, rows14});
      require(_mm_getcsr() == saved_csr, "step changed MXCSR");
      require(result.residual_bf16.size() == kH * kDim,
              "returned residual has the wrong length");
      require(session.valid() && session.next_position() == step + 1,
              "successful step did not advance the session");
      residual = result.residual_bf16;
      pre = result.next_pre_bits;
    }
    bool rejected = false;
    try {
      (void)session.step({residual, pre, rows1, rows14});
    } catch (const std::out_of_range&) {
      rejected = true;
    }
    require(_mm_getcsr() == saved_csr, "capacity rejection changed MXCSR");
    require(rejected && session.valid() && session.next_position() == 2,
            "capacity rejection damaged the session");
  } catch (const std::exception& error) {
    std::cerr << "encoder_group_consumer: " << error.what() << '\n';
    return 1;
  }
  std::cout << "encoder_group_consumer: PASS\n";
  return 0;
}
