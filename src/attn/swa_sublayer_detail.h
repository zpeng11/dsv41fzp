#pragma once

#include "df/attn/swa_sublayer.h"
#include "swa_attention_detail.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// P0043 private same-core observation and reduced-matrix test shape. The model
// heads and head_dim stay fixed because RoPE and sparse attention are
// model-specialized; only the remaining matrix dimensions may shrink.
// max_precision reaches only the SWA certification budget; mHC and RMSNorm keep
// their fixed budgets, so exhausting it does not demonstrate mHC exhaustion.
namespace df::attn::detail {

struct SwaSublayerTrace {
  std::span<std::uint32_t> post_bits, comb_bits;
  std::span<std::uint16_t> collapsed_bf16, normalized_bf16, swa_hidden_bf16;
};

void check_swa_sublayer_range(std::uintptr_t begin, std::size_t count,
                              std::size_t element_bytes);

std::array<std::uint32_t, df::core::kMhcCopies> evaluate_swa_sublayer(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    SwaSublayerParams params, SwaSublayerWorkspace work,
    std::span<std::uint16_t> out, std::span<std::uint16_t> current_kv_out,
    const SwaSublayerTrace* trace, SwaAttentionShape shape = kSwaModelShape,
    unsigned max_precision = 12288);

std::array<std::uint32_t, df::core::kMhcCopies> trace_swa_sublayer(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    SwaSublayerParams params, SwaSublayerWorkspace work,
    std::span<std::uint16_t> out, std::span<std::uint16_t> current_kv_out,
    SwaSublayerTrace trace, unsigned max_precision = 12288);

}  // namespace df::attn::detail
