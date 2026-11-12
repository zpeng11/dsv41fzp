#pragma once

#include "df/core/bf16_grouped_linear.h"
#include "df/quant/fp8_linear.h"

#include <cstdint>
#include <span>

// P0039 fixed-model single-token output projection under
// docs/ATTENTION.md section 2.2. Matrix shapes and workspace capacities are
// preconditions; each stage checks the encodings it consumes, so a failure may
// change workspace prefixes only, while out is written after both stages succeed.
namespace df::core {

struct AttentionOutputProjectionParams {
  Bf16GroupedMatrix wo_a;
  df::quant::Fp8Matrix wo_b;
};

struct AttentionOutputProjectionWorkspace {
  Bf16GroupedLinearWorkspace wo_a;
  std::span<std::uint16_t> wo_a_bf16;
  df::quant::Fp8LinearWorkspace wo_b;
  std::span<std::uint16_t> result_bf16;
};

void attention_output_projection(std::span<const std::uint16_t> input,
                                 AttentionOutputProjectionParams params,
                                 AttentionOutputProjectionWorkspace work,
                                 std::span<std::uint16_t> out);

}  // namespace df::core
