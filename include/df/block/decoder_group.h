#pragma once

#include "df/block/weights.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

// Fixed-model layer.20..39 decoder session. Descriptors, including expert tables,
// are copied; referenced weight payloads must stay valid and unchanged. The
// session owns every cross-layer state and workspace and starts empty at position
// 0. Input rejection and exhausted capacity leave it usable; a failed evaluation
// invalidates it. Results are borrowed until the next valid step begins.
namespace df::block {

inline constexpr std::size_t kDecoderGroupLayers = 20;

struct DecoderGroupWeights {
  Ratio1BlockParams full;
  std::array<Ratio1ReuseBlockParams, 15> reuse;
  std::array<ReindexBlockParams, 4> reindex;
};

struct DecoderGroupStepResult {
  // Borrowed until the next valid step begins.
  std::span<const std::uint16_t> residual_bf16;
  std::array<std::uint32_t, 4> next_pre_bits;
};

namespace detail {
struct DecoderGroupAccess;
}  // namespace detail

class DecoderGroupSession {
 public:
  explicit DecoderGroupSession(DecoderGroupWeights weights, std::uint32_t capacity);
  ~DecoderGroupSession();

  DecoderGroupSession(const DecoderGroupSession&) = delete;
  DecoderGroupSession& operator=(const DecoderGroupSession&) = delete;
  DecoderGroupSession(DecoderGroupSession&&) = delete;
  DecoderGroupSession& operator=(DecoderGroupSession&&) = delete;

  DecoderGroupStepResult step(std::span<const std::uint16_t> residual,
                              std::span<const std::uint32_t> incoming_pre);
  void reset() noexcept;
  std::uint32_t next_position() const noexcept;
  bool valid() const noexcept;

 private:
  struct Impl;

  explicit DecoderGroupSession(std::unique_ptr<Impl> impl);
  friend struct detail::DecoderGroupAccess;

  std::unique_ptr<Impl> impl_;
};

}  // namespace df::block
