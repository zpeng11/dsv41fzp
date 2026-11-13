#pragma once

#include "df/core/mhc.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0049 ratio-2 single-token Compressor under docs/ATTENTION.md section 6.1.
// Model dimensions are defined by docs/MODEL.md; BF16 and FP32 use raw bit spans.
namespace df::attn {

inline constexpr std::size_t kCompressorDim = 5120;
inline constexpr std::size_t kCompressorHeadDim = 512;
inline constexpr std::size_t kCompressorContext = 1'048'576;
inline constexpr std::size_t kCompressorRatio = 2;

struct CompressorParams {
  std::span<const std::uint16_t> wkv_weight_bf16, wgate_weight_bf16;
  std::span<const std::uint16_t> norm_weight_bf16;
};

struct CompressorStateIn {
  std::uint32_t next_position;
  std::span<const std::uint32_t> pending_kv_bits, pending_score_bits;
};

struct CompressorStateOut {
  std::span<std::uint32_t> pending_kv_bits, pending_score_bits;
};

struct CompressorWorkspace {
  std::span<std::uint32_t> kv_projected_bits, score_projected_bits, pooled_bits;
  std::span<std::uint16_t> norm_input_bf16;
  df::core::RmsNormWorkspace norm;
};

struct CompressorStep {
  std::uint32_t next_position;
  bool completed;
};

// Runs one ratio-2 step. A position below kCompressorContext equal to
// state.next_position, payloads of the model shape and workspace and latent
// capacities of at least L are preconditions. Nonfinite inputs, weights and
// pending bits, nonzero pending bits at an even position and nonfinite generated
// values throw std::invalid_argument; certification exhaustion throws
// std::runtime_error. Even positions only save the pending projection; odd
// positions pool the completed group and write the L-element latent prefix.
CompressorStep compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out);

}  // namespace df::attn
