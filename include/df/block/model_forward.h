#pragma once

#include "df/block/decoder_group.h"
#include "df/block/encoder_group.h"

#include <cstdint>
#include <memory>
#include <span>

// P0078 fixed-model token-to-logits session. Descriptors are copied and weight
// payloads remain borrowed for the session lifetime. Engram rows are supplied
// per token. Input rejection and exhausted capacity preserve usability; failed
// evaluation invalidates the complete session. Results are borrowed until the
// next successful input begins evaluation or the session is destroyed.
namespace df::block {

struct ModelWeights {
  EncoderGroupWeights encoder;
  DecoderGroupWeights decoder;
  std::span<const std::uint16_t> embedding_bf16;
  std::span<const std::uint16_t> norm_bf16;
  std::span<const std::uint16_t> head_bf16;
};

struct ModelInput {
  std::uint32_t token_id;
  df::attn::EngramRows engram_layer1;
  df::attn::EngramRows engram_layer14;
};

struct ModelStepResult {
  std::span<const std::uint32_t> logits_bits;
  std::uint32_t greedy_token;
};

namespace detail {
struct ModelAccess;
}  // namespace detail

class ModelSession {
 public:
  explicit ModelSession(ModelWeights weights, std::uint32_t capacity);
  ~ModelSession();

  ModelSession(const ModelSession&) = delete;
  ModelSession& operator=(const ModelSession&) = delete;
  ModelSession(ModelSession&&) = delete;
  ModelSession& operator=(ModelSession&&) = delete;

  ModelStepResult step(ModelInput input);
  void reset() noexcept;
  std::uint32_t next_position() const noexcept;
  bool valid() const noexcept;

 private:
  struct Impl;

  explicit ModelSession(std::unique_ptr<Impl> impl);
  friend struct detail::ModelAccess;

  std::unique_ptr<Impl> impl_;
};

}  // namespace df::block
