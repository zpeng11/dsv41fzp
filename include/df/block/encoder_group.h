#pragma once

#include "df/attn/engram.h"
#include "df/block/swa_block.h"
#include "df/block/weights.h"
#include "df/quant/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

// P0077 fixed encoder layer.0..19 session. Weight descriptors, including expert
// tables, are copied; referenced weight payloads must stay valid and unchanged.
// The session owns every cross-layer state and workspace and starts empty at
// position 0. Input rejection and exhausted capacity leave it usable; a failed
// evaluation invalidates it. Results are borrowed until the next valid step.
namespace df::block {

inline constexpr std::size_t kEncoderGroupLayers = 20;

// Fixed Engram projection weights. Per-step rows stay in EncoderGroupInput.
struct EncoderEngramWeights {
  df::quant::Fp8Matrix wkv;
  std::span<const std::uint16_t> q_weight_bf16;
  std::span<const std::uint16_t> k_weight_bf16;
};

// layer.0..1 SWA, layer.2/8/14 ratio-2 Full, the remaining fifteen Reuse.
// Reuse order follows layer order inside each group: 3..7, 9..13, 15..19.
struct EncoderGroupWeights {
  std::array<SwaBlockParams, 2> swa;
  std::array<Ratio2BlockParams, 3> full;
  std::array<Ratio2ReuseBlockParams, 15> reuse;
  EncoderEngramWeights engram1;
  EncoderEngramWeights engram14;
};

struct EncoderGroupInput {
  std::span<const std::uint16_t> residual_bf16;
  std::span<const std::uint32_t> incoming_pre;
  df::attn::EngramRows engram_layer1;
  df::attn::EngramRows engram_layer14;
};

struct EncoderGroupStepResult {
  // Borrowed until the next valid step begins.
  std::span<const std::uint16_t> residual_bf16;
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
};

namespace detail {
struct EncoderGroupAccess;
}  // namespace detail

class EncoderGroupSession {
 public:
  explicit EncoderGroupSession(EncoderGroupWeights weights,
                               std::uint32_t capacity);
  ~EncoderGroupSession();

  EncoderGroupSession(const EncoderGroupSession&) = delete;
  EncoderGroupSession& operator=(const EncoderGroupSession&) = delete;
  EncoderGroupSession(EncoderGroupSession&&) = delete;
  EncoderGroupSession& operator=(EncoderGroupSession&&) = delete;

  EncoderGroupStepResult step(EncoderGroupInput input);
  void reset() noexcept;
  std::uint32_t next_position() const noexcept;
  bool valid() const noexcept;

 private:
  struct Impl;

  explicit EncoderGroupSession(std::unique_ptr<Impl> impl);
  friend struct detail::EncoderGroupAccess;

  std::unique_ptr<Impl> impl_;
};

}  // namespace df::block
