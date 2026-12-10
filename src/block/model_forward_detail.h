#pragma once

#include "df/block/model_forward.h"

#include "decoder_group_detail.h"
#include "encoder_group_detail.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

// P0078 reduced model construction and observations of model-level handoffs.
namespace df::block::detail {

struct ModelShape {
  EncoderGroupShape encoder;
  df::attn::detail::Ratio1AttentionShape decoder;
  std::size_t vocabulary;
};

inline constexpr ModelShape kModelShape{
    kEncoderGroupModelShape, df::attn::detail::kRatio1AttentionModelShape,
    129280};

struct ModelObservation {
  std::span<const std::uint16_t> embedding_bf16, encoder_residual_bf16,
      decoder_residual_bf16, collapsed_bf16, normalized_bf16;
  std::array<std::uint32_t, df::core::kMhcCopies> initial_pre_bits,
      encoder_pre_bits, decoder_pre_bits;
  std::uint32_t encoder_position, decoder_position;
  bool encoder_valid, decoder_valid;
};

struct ModelAccess {
  static std::unique_ptr<ModelSession> create(
      ModelWeights weights, std::uint32_t capacity, ModelShape shape,
      unsigned max_precision = 12288);
  static ModelObservation observe(const ModelSession& session);
  static void step_prefix_kv_only(ModelSession& session, ModelInput input);
  static void step_replay_no_head(ModelSession& session, ModelInput input);
  static std::uint32_t capacity(const ModelSession& session) noexcept;
  static std::size_t vocabulary(const ModelSession& session) noexcept;
  static const EncoderGroupSession& encoder(const ModelSession& session) noexcept;
  static const DecoderGroupSession& decoder(const ModelSession& session) noexcept;
};

}  // namespace df::block::detail
