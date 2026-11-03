#pragma once

#include "df/attn/ratio1_kv.h"

#include "attn_preflight.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0057 private same-core shape, observation and certification boundary.
namespace df::attn::detail {

struct Ratio1KvShape {
  std::size_t dim = kRatio1KvDim;
  std::size_t head_dim = kRatio1KvHeadDim;
  std::size_t index_head_dim = kRatio1KvIndexHeadDim;
};

struct Ratio1KvTrace {
  std::span<std::uint16_t> latent_bf16, main_rotated_bf16;
  std::span<std::uint16_t> index_projected_bf16, index_normalized_bf16;
  std::span<std::uint16_t> index_rotated_bf16;
};

// Ordinary and observing entries share one core. max_precision accepts 1
// through 12288; the public entry passes 12288.
Ratio1KvResult evaluate_ratio1_kv(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1KvParams params, Ratio1KvWorkspace work, Ratio1KvRows out,
    const Ratio1KvTrace* trace = nullptr, Ratio1KvShape shape = {},
    unsigned max_precision = 12288);

Ratio1KvResult trace_ratio1_kv(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1KvParams params, Ratio1KvWorkspace work, Ratio1KvRows out,
    Ratio1KvTrace trace, Ratio1KvShape shape = {},
    unsigned max_precision = 12288);

// Split preflight and execution for the cross-step runtime. outputs_are_workspace
// registers the four row prefixes as workspace writes instead of formal outputs.
void preflight_ratio1_kv_metadata(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1KvParams params, Ratio1KvWorkspace work, Ratio1KvRows out,
    const Ratio1KvTrace* trace, Ratio1KvShape shape, unsigned max_precision,
    RangeCollector& ranges, bool outputs_are_workspace);

void validate_ratio1_kv_contents(std::span<const std::uint16_t> x_bf16,
                                 Ratio1KvParams params);

Ratio1KvResult run_ratio1_kv(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1KvParams params, Ratio1KvWorkspace work, Ratio1KvRows out,
    const Ratio1KvTrace* trace, Ratio1KvShape shape = {},
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
