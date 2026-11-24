#pragma once

#include "df/block/encoder_group.h"

#include "../attn/compressed_attention_detail.h"
#include "../attn/engram_detail.h"
#include "../attn/reuse_compressed_attention_detail.h"
#include "../attn/swa_attention_detail.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

// P0077 reduced-shape construction, private state seeding and same-step
// observations. create_pair fixes layer.14 -> layer.15 for real-checkpoint
// parity; the session layout is either the complete group or that pair, never a
// caller-chosen range.
namespace df::block::detail {

struct EncoderGroupShape {
  df::attn::detail::SwaAttentionShape swa;
  df::attn::detail::CompressedAttentionShape full;
  df::attn::detail::ReuseCompressedAttentionShape reuse;
  df::attn::detail::EngramShape engram;
  std::size_t intermediate, experts;
};

inline constexpr EncoderGroupShape kEncoderGroupModelShape{
    df::attn::detail::kSwaModelShape,
    df::attn::detail::kCompressedAttentionModelShape,
    df::attn::detail::kReuseCompressedAttentionModelShape,
    {5120, 24, 256, df::attn::detail::EngramTableIdentity::layer1},
    2304,
    384};

// Full-layer committed prefix: J = position/2 rows and one pending pair.
struct EncoderGroupFullState {
  std::span<const std::uint32_t> pending_kv_bits, pending_score_bits;
  std::span<const std::uint8_t> main_packed, main_scales, index_packed,
      index_scales;
};

struct EncoderGroupInitialState {
  std::uint32_t position;
  // One local window per layer, min(position, window-1) rows of head_dim BF16.
  std::array<std::span<const std::uint16_t>, kEncoderGroupLayers> swa_bf16;
  // Full layers 2, 8, 14 in that order.
  std::array<EncoderGroupFullState, 3> full;
};

struct EncoderGroupLayerObservation {
  std::size_t layer_index;
  std::uint32_t next_position;
  std::span<const std::uint16_t> swa_bf16;
  std::span<const std::uint16_t> residual_bf16, current_kv_bf16;
  // Ratio-2 layers expose this step's mHC collapsed/normalized BF16; SWA layers
  // leave them as their SWA sublayer values.
  std::span<const std::uint16_t> collapsed_bf16, normalized_bf16;
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
  // Full layers expose their owned selection; Reuse layers expose the borrowed
  // source span. SWA layers leave it empty.
  std::span<const std::int32_t> selected;
};

struct EncoderGroupFullObservation {
  std::uint32_t next_position;
  std::span<const std::uint32_t> pending_kv_bits, pending_score_bits;
  std::span<const std::uint8_t> main_packed, main_scales, index_packed,
      index_scales;
  std::span<const std::int32_t> selected;
};

// The borrowed main prefix handed to each Reuse layer; identity is the source
// Full prefix, not a copy.
struct EncoderGroupReuseBorrow {
  std::span<const std::uint8_t> main_packed, main_scales;
};

struct EncoderGroupObservation {
  std::vector<EncoderGroupLayerObservation> layers;
  // Full slots 0, 1, 2 are layer.2, 8, 14. The pair session fills only slot 2.
  std::array<EncoderGroupFullObservation, 3> full;
  // Reuse slots follow layer order 3..7, 9..13, 15..19. The pair fills only 10.
  std::array<EncoderGroupReuseBorrow, 15> reuse_borrow;
  std::span<const std::uint16_t> engram1_residual_bf16,
      engram14_residual_bf16;
};

struct EncoderPairWeights {
  EncoderEngramWeights engram14;
  Ratio2BlockParams full14;
  Ratio2ReuseBlockParams reuse15;
};

struct EncoderGroupAccess {
  static std::unique_ptr<EncoderGroupSession> create(
      EncoderGroupWeights weights, std::uint32_t capacity,
      EncoderGroupShape shape = kEncoderGroupModelShape,
      unsigned max_precision = 12288);
  static void seed(EncoderGroupSession& session,
                   const EncoderGroupInitialState& initial);
  static EncoderGroupObservation observe(const EncoderGroupSession& session);
  static std::vector<std::uint32_t> layer_positions(
      const EncoderGroupSession& session);

  // Fixed layer.14 Engram/Full -> layer.15 Reuse. Returns the same session with
  // the two-layer layout; only engram_layer14 is consumed from the step input.
  static std::unique_ptr<EncoderGroupSession> create_pair(
      EncoderPairWeights weights, std::uint32_t capacity,
      EncoderGroupShape shape = kEncoderGroupModelShape,
      unsigned max_precision = 12288);
};

}  // namespace df::block::detail
