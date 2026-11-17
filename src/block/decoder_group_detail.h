#pragma once

#include "df/block/decoder_group.h"
#include "../attn/ratio1_attention_detail.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

// P0074 reduced-shape construction, state seeding and same-step observations.
namespace df::block::detail {

struct DecoderGroupLayerObservation {
  std::uint32_t next_position;
  std::span<const std::uint16_t> swa_bf16, residual_bf16, current_kv_bf16;
  std::array<std::uint32_t, 4> next_pre_bits;
};

struct DecoderGroupObservation {
  std::array<DecoderGroupLayerObservation, 4> layers;
  std::span<const std::uint8_t> main_packed, main_scales, index_packed, index_scales;
  std::span<const std::int32_t> selected, candidate_blocks;
};

struct DecoderGroupInitialState {
  std::uint32_t position;
  std::array<std::span<const std::uint16_t>, 4> swa_bf16;
  std::span<const std::uint8_t> main_packed, main_scales, index_packed, index_scales;
};

struct DecoderGroupAccess {
  static std::unique_ptr<DecoderGroupSession> create(
      DecoderGroupWeights weights, std::uint32_t capacity,
      df::attn::detail::Ratio1AttentionShape shape,
      std::size_t intermediate, std::size_t experts,
      unsigned max_precision = 12288);
  static DecoderGroupObservation observe(const DecoderGroupSession& session);
  static void seed(DecoderGroupSession& session,
                   const DecoderGroupInitialState& initial);
};

}  // namespace df::block::detail
