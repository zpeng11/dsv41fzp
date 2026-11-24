#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// P0078 model-level first and last numeric stages: BF16 embedding copy, final
// hc_pre plus RMSNorm, the FP32 head and greedy selection. Fixed shapes and the
// complete finite weight payload are validated once at construction; the run
// entries treat shapes and capacities as debug preconditions but keep every
// per-step input, product, accumulation and normalised-value failure check.
namespace df::block::detail {

struct ModelIoShape {
  std::size_t d;
  std::size_t vocabulary;
};

struct ModelIoWeights {
  std::span<const std::uint16_t> embedding_bf16;  // vocabulary rows of D
  std::span<const std::uint16_t> norm_bf16;       // D
  std::span<const std::uint16_t> head_bf16;       // vocabulary rows of D
};

struct ModelIoWorkspace {
  std::span<std::uint32_t> collapsed_bits;   // D
  std::span<std::uint32_t> normalized_bits;  // D
  std::span<std::uint32_t> weighted_bits;    // D
  std::span<std::uint16_t> collapsed_bf16;   // D
  std::span<std::uint16_t> normalized_bf16;  // D
};

void validate_model_io_weights(ModelIoWeights weights, ModelIoShape shape);

// Copies one finite BF16 embedding row into all H residual copies.
void run_model_embedding(std::uint32_t token_id, ModelIoWeights weights,
                         ModelIoShape shape, std::span<std::uint16_t> residual_bf16);

// Exactly widens one BF16 normalised row and the given BF16 head rows, then
// accumulates each logit in ascending column order from +0, checking every
// product and every addition for finite FP32.
void run_model_head(std::span<const std::uint16_t> normalized_bf16,
                    std::span<const std::uint16_t> head_bf16, std::size_t d,
                    std::span<std::uint32_t> logits_bits);

// Final hc_pre over the H residual copies, RMSNorm through the validated weight,
// the full vocabulary head, and greedy selection (ties and signed zeros keep the
// lowest id). Returns the greedy token id.
std::uint32_t run_model_finish(std::span<const std::uint16_t> residual_bf16,
                               std::span<const std::uint32_t> pre_bits,
                               ModelIoWeights weights, ModelIoShape shape,
                               ModelIoWorkspace work,
                               std::span<std::uint32_t> logits_bits);

}  // namespace df::block::detail
