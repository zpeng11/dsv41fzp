#pragma once

#include "df/block/encoder_group.h"

#include "compressed_attention_runtime_fixture.h"
#include "encoder_group_detail.h"
#include "engram_fixture.h"
#include "ffn_fixture.h"
#include "swa_block_fixture.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0077 small-shape encoder material: fixed SWA (heads 64, head_dim 512) and
// reduced ratio-2 (2 heads, head_dim 64), one distinct FFN per layer.
namespace encoder_group_contract_test {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;

inline constexpr std::size_t kLayers = block::kEncoderGroupLayers;
inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kD = 32;
inline constexpr std::size_t kSwaHeadDim = 512;
inline constexpr std::size_t kR2HeadDim = 64;
inline constexpr std::size_t kR2IndexDim = 64;
inline constexpr std::size_t kC = 2;
inline constexpr std::size_t kJ = 32;

inline constexpr df::attn::detail::SwaAttentionShape kSwaShape{
    kD, 32, 64, kSwaHeadDim, 8, 32};
inline constexpr df::attn::detail::CompressedAttentionShape kFullShape{
    kD, 32, 2, kR2HeadDim, 2, 32, 2, kR2IndexDim};
inline constexpr df::attn::detail::ReuseCompressedAttentionShape kReuseShape{
    kD, 32, 2, kR2HeadDim, 2, 32};

inline constexpr std::array<std::size_t, 2> kSwaLayers{0, 1};
inline constexpr std::array<std::size_t, 3> kFullLayers{2, 8, 14};
inline constexpr std::array<std::size_t, 15> kReuseLayers{
    3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19};

inline std::size_t full_index(std::size_t layer) {
  return layer == 2 ? 0 : (layer == 8 ? 1 : 2);
}

inline std::size_t reuse_index(std::size_t layer) {
  if (layer < 8) return layer - 3;
  if (layer < 14) return layer - 4;
  return layer - 5;
}

inline std::size_t group_full_index(std::size_t layer) {
  if (layer < 8) return 0;
  if (layer < 14) return 1;
  return 2;
}

class Fixture {
 public:
  Fixture()
      : swa(swa_block_test::Shape{kD, 32, 64, kSwaHeadDim, 8, 32, 32, 8}),
        runtime(compressed_attention_test::Shape{kD, 32, 2, kR2HeadDim, 2, 32,
                                                 2, kR2IndexDim},
                0),
        engram(kD, kC, kJ) {}

  block::EncoderGroupWeights weights() const {
    block::EncoderGroupWeights result{};
    for (std::size_t layer = 0; layer < kSwaLayers.size(); ++layer) {
      result.swa[layer].attention = swa.params().attention;
      result.swa[layer].ffn = ffn[kSwaLayers[layer]].params(false, true);
    }
    const attn::CompressedAttentionRuntimeParams source = runtime.params();
    for (std::size_t index = 0; index < kFullLayers.size(); ++index) {
      const std::size_t layer = kFullLayers[index];
      auto& params = result.full[index];
      params.attention.hc = swa.params().attention.hc;
      params.attention.norm_weight = ffn[layer].norm_weight;
      params.attention.attention = source;
      params.ffn = ffn[layer].params(false, true);
    }
    const attn::CompressedAttentionParams& attention = source.attention;
    for (std::size_t index = 0; index < kReuseLayers.size(); ++index) {
      const std::size_t layer = kReuseLayers[index];
      auto& params = result.reuse[index];
      params.attention.hc = swa.params().attention.hc;
      params.attention.norm_weight = ffn[layer].norm_weight;
      params.attention.attention = {attention.projection,
                                    attention.output_projection,
                                    attention.sink};
      params.ffn = ffn[layer].params(false, true);
    }
    const attn::EngramParams engram_params = engram.params();
    const block::EncoderEngramWeights engram_weights{
        engram_params.wkv, engram_params.q_weight_bf16,
        engram_params.k_weight_bf16};
    result.engram1 = engram_weights;
    result.engram14 = engram_weights;
    return result;
  }

  df::attn::EngramRows rows() const { return engram.params().rows; }

  block::detail::EncoderGroupShape shape() const {
    return {kSwaShape, kFullShape, kReuseShape,
            {kD, kC, kJ, attn::detail::EngramTableIdentity::layer1}, 32, 8};
  }

  // Finite FFN weights whose mHC projection overflows at the requested layer.
  void make_ffn_overflow(std::size_t layer) {
    auto& target = ffn[layer];
    std::fill(target.fn.begin(), target.fn.end(), std::uint32_t{0x7F7FFFFFu});
    std::fill(target.norm_weight.begin(), target.norm_weight.end(),
              std::uint16_t{0x3F80u});
  }

  swa_block_test::Fixture swa;
  runtime_test::Fixture runtime;
  engram_test::Fixture engram;
  std::array<ffn_test::Fixture, kLayers> ffn;
};

}  // namespace encoder_group_contract_test
