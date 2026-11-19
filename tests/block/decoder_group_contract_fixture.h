#pragma once

#include "df/block/decoder_group.h"

#include "ffn_fixture.h"
#include "ratio1_block_production_fixture.h"
#include "ratio1_reuse_attention_sublayer_production_fixture.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

// P0076 small-shape twenty-layer group material: one Full and one Reuse
// attention payload shared by type, with a distinct small FFN per layer.
namespace decoder_group_contract_test {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;

using FullFixture = ratio1_block_test::Fixture;
using ReuseFixture = ratio1_reuse_sublayer_test::Fixture;
using FfnFixture = ffn_test::Fixture;

inline constexpr std::size_t kLayers = 20;
inline constexpr std::size_t kReuseLayers = 15;
inline constexpr std::size_t kReindexLayers = 4;

enum class LayerKind { full, reuse, reindex };

// layer.20 is Full, 24/28/32/36 are Reindex, every other layer is Reuse.
inline constexpr std::array<LayerKind, kLayers> kLayerPlan{
    LayerKind::full,
    LayerKind::reuse, LayerKind::reuse, LayerKind::reuse,
    LayerKind::reindex,
    LayerKind::reuse, LayerKind::reuse, LayerKind::reuse,
    LayerKind::reindex,
    LayerKind::reuse, LayerKind::reuse, LayerKind::reuse,
    LayerKind::reindex,
    LayerKind::reuse, LayerKind::reuse, LayerKind::reuse,
    LayerKind::reindex,
    LayerKind::reuse, LayerKind::reuse, LayerKind::reuse,
};
static_assert(kLayerPlan.size() == kLayers);
static_assert(1 + kReuseLayers + kReindexLayers == kLayers);

class Fixture {
 public:
  Fixture() : full(), reuse(), ffn() { make_distinct(); }

  block::DecoderGroupWeights weights() const {
    block::DecoderGroupWeights result{};
    const attn::Ratio1AttentionSublayerParams full_attention =
        full.attention.params();
    result.full.attention = full_attention;
    result.full.ffn = ffn[0].params(false, true);

    const attn::Ratio1ReuseAttentionSublayerParams reuse_attention =
        reuse.params();
    const attn::ReindexAttentionSublayerParams reindex_attention =
        reindex_params(full_attention);
    std::size_t reuse_index = 0;
    std::size_t reindex_index = 0;
    for (std::size_t lane = 1; lane < kLayers; ++lane) {
      if (kLayerPlan[lane] == LayerKind::reindex) {
        result.reindex[reindex_index].attention = reindex_attention;
        result.reindex[reindex_index].ffn = ffn[lane].params(false, true);
        ++reindex_index;
      } else {
        result.reuse[reuse_index].attention = reuse_attention;
        result.reuse[reuse_index].ffn = ffn[lane].params(false, true);
        ++reuse_index;
      }
    }
    return result;
  }

  attn::detail::Ratio1AttentionShape attention_shape() const {
    const auto& shape = full.shape;
    return {shape.dim, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
            shape.o_rank, shape.index_heads, shape.index_head_dim};
  }

  // Finite FFN weights whose mHC projection overflows at the requested layer.
  void make_ffn_overflow(std::size_t lane) {
    auto& target = ffn[lane];
    std::fill(target.fn.begin(), target.fn.end(), std::uint32_t{0x7F7FFFFFu});
    std::fill(target.norm_weight.begin(), target.norm_weight.end(),
              std::uint16_t{0x3F80u});
  }

  void make_last_ffn_overflow() { make_ffn_overflow(kLayers - 1); }

  FullFixture full;
  ReuseFixture reuse;
  std::array<FfnFixture, kLayers> ffn;

 private:
  static attn::ReindexAttentionSublayerParams reindex_params(
      const attn::Ratio1AttentionSublayerParams& source) {
    const attn::Ratio1AttentionParams& attention = source.attention.attention;
    return {source.hc, source.norm_weight,
            {attention.projection, attention.indexer,
             attention.output_projection, attention.sink}};
  }

  void make_distinct() {
    full.attention.base.attention_inputs.wkv_codes[0] = 0x2A;
    full.attention.base.attention_inputs.wo_b_codes[0] = 0x38;
    reuse.base.base.base.wkv_codes[0] = 0x30;
    reuse.base.base.base.wo_b_codes[0] = 0x3C;
    for (std::size_t lane = 0; lane < kLayers; ++lane) {
      ffn[lane].norm_weight[0] =
          static_cast<std::uint16_t>(0x3F00u + (lane % 16) * 0x10u);
      ffn[lane].fn[0] =
          std::bit_cast<std::uint32_t>(0.25f + 0.05f * static_cast<float>(lane));
    }
  }
};

}  // namespace decoder_group_contract_test
