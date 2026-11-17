#pragma once

#include "df/block/decoder_group.h"

#include "ffn_fixture.h"
#include "ratio1_block_production_fixture.h"
#include "ratio1_reuse_attention_sublayer_production_fixture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// P0074 small-shape four-layer group material. The accepted Full and Reuse
// sublayer fixtures supply each attention half; four independent FFN fixtures
// supply the relay. Every layer is perturbed so the four outputs are not equal.
namespace decoder_group_contract_test {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;

using FullFixture = ratio1_block_test::Fixture;
using ReuseFixture = ratio1_reuse_sublayer_test::Fixture;
using FfnFixture = ffn_test::Fixture;

class Fixture {
 public:
  Fixture() : full(), reuse(), ffn() { make_distinct(); }

  block::DecoderGroupWeights weights() const {
    block::DecoderGroupWeights result{};
    result.full.attention = full.attention.params();
    result.full.ffn = ffn[0].params(false, true);
    for (std::size_t index = 0; index < 3; ++index) {
      result.reuse[index].attention = reuse[index].params();
      result.reuse[index].ffn = ffn[index + 1].params(false, true);
    }
    return result;
  }

  attn::detail::Ratio1AttentionShape attention_shape() const {
    const auto& shape = full.shape;
    return {shape.dim, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
            shape.o_rank, shape.index_heads, shape.index_head_dim};
  }

  // Finite FFN weights whose mHC projection overflows at the last layer.
  void make_last_ffn_overflow() {
    std::fill(ffn[3].fn.begin(), ffn[3].fn.end(), std::uint32_t{0x7F7FFFFFu});
    std::fill(ffn[3].norm_weight.begin(), ffn[3].norm_weight.end(),
              std::uint16_t{0x3F80u});
  }

  FullFixture full;
  std::array<ReuseFixture, 3> reuse;
  std::array<FfnFixture, 4> ffn;

 private:
  void make_distinct() {
    full.attention.base.attention_inputs.wkv_codes[0] = 0x2A;
    full.attention.base.attention_inputs.wo_b_codes[0] = 0x38;
    for (std::size_t index = 0; index < 3; ++index) {
      reuse[index].base.base.base.wkv_codes[0] =
          static_cast<std::uint8_t>(0x30 + 8 * index);
      reuse[index].base.base.base.wo_b_codes[0] =
          static_cast<std::uint8_t>(0x3C + 4 * index);
    }
    constexpr std::array<std::uint16_t, 4> kNorm{0x3F00, 0x3F20, 0x3F40,
                                                 0x3F80};
    for (std::size_t index = 0; index < 4; ++index) {
      ffn[index].norm_weight[0] = kNorm[index];
      ffn[index].fn[0] = 0x3E800000u + static_cast<std::uint32_t>(index) *
                                            0x3D000000u;
    }
  }
};

}  // namespace decoder_group_contract_test
