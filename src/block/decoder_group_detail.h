#pragma once

#include "df/block/decoder_group.h"
#include "../attn/ratio1_attention_detail.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

// Reduced-shape construction, private state seeding and same-step observations.
namespace df::block::detail {

struct DecoderGroupLayerObservation {
  std::uint32_t next_position;
  std::span<const std::uint16_t> swa_bf16, residual_bf16, current_kv_bf16;
  std::array<std::uint32_t, 4> next_pre_bits;
  std::span<const std::int32_t> selected, candidate_blocks;
};

struct DecoderGroupObservation {
  std::vector<DecoderGroupLayerObservation> layers;
  std::span<const std::uint8_t> main_packed, main_scales, index_packed, index_scales;
  std::span<const std::int32_t> selected, candidate_blocks;
};

struct DecoderGroupInitialState {
  std::uint32_t position;
  std::vector<std::span<const std::uint16_t>> swa_bf16;
  std::span<const std::uint8_t> main_packed, main_scales, index_packed, index_scales;
};

struct DecoderGroupAccess {
  static std::unique_ptr<DecoderGroupSession> create(
      DecoderGroupWeights weights, std::uint32_t capacity,
      df::attn::detail::Ratio1AttentionShape shape,
      std::size_t intermediate, std::size_t experts,
      unsigned max_precision = 12288,
      std::size_t layer_count = kDecoderGroupLayers);
  static DecoderGroupObservation observe(const DecoderGroupSession& session);
  static std::vector<std::uint32_t> layer_positions(
      const DecoderGroupSession& session);
  static void seed(DecoderGroupSession& session,
                   const DecoderGroupInitialState& initial);
  static void step_kv_only(DecoderGroupSession& session,
                           std::span<const std::uint16_t> residual,
                           std::span<const std::uint32_t> incoming_pre);
  static std::size_t swa_valid_rows(const DecoderGroupSession& session) noexcept;
  static void fill_swa(DecoderGroupSession& session, std::uint16_t bits) noexcept;
};

}  // namespace df::block::detail
