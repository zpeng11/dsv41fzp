#pragma once

#include "df/block/weights.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>

// Fixed-model decoder group session. The session owns all cross-layer state and
// workspaces; the caller only supplies one token per step. Descriptors, including
// the expert table, are copied, while every referenced payload must stay valid
// and unchanged until the session is destroyed. A session starts empty at
// position 0 with the given capacity. Rejected inputs and exhausted capacity
// leave a valid session usable; a failed evaluation invalidates it. The returned
// residual is borrowed and must not be used after the next valid step begins.
namespace df::block {

struct DecoderGroupWeights {
  Ratio1BlockParams full;
  std::array<Ratio1ReuseBlockParams, 3> reuse;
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
  std::uint32_t next_position() const noexcept;
  bool valid() const noexcept;

 private:
  struct Impl;

  explicit DecoderGroupSession(std::unique_ptr<Impl> impl);
  friend struct detail::DecoderGroupAccess;

  std::unique_ptr<Impl> impl_;
};

}  // namespace df::block
