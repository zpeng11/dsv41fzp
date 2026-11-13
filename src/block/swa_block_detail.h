#pragma once

#include "df/block/swa_block.h"

#include "../attn/swa_sublayer_detail.h"
#include "../core/ffn_detail.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// P0044 private same-core observation and reduced-matrix test shape. As in the
// accepted sublayers, only the matrix dimensions may shrink: the SWA heads and
// head_dim stay fixed because RoPE and sparse attention are model-specialized.
// max_precision reaches only the SWA certification budget; the mHC and RMSNorm
// budgets do not change.
namespace df::block::detail {

struct SwaBlockShape {
  df::attn::detail::SwaAttentionShape attention;
  std::size_t intermediate;
  std::size_t experts;
};

inline constexpr SwaBlockShape kSwaBlockModelShape{
    df::attn::detail::kSwaModelShape, 2304, 384};

struct SwaBlockTrace {
  std::span<std::uint16_t> attention_residual_bf16;
  std::span<std::uint32_t> attention_pre_bits;
};

// Effective counts used by a composing caller's union preflight.
struct SwaBlockCounts {
  df::attn::detail::SwaSublayerCounts attention;
  df::core::detail::FfnShape ffn;
};

SwaBlockCounts validate_swa_block_metadata(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, const SwaBlockParams& params,
    const SwaBlockWorkspace& work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, const SwaBlockTrace* trace,
    SwaBlockShape shape = kSwaBlockModelShape, unsigned max_precision = 12288);

void check_swa_block_capacity(const SwaBlockWorkspace& work,
                              const SwaBlockCounts& counts);

std::array<std::uint32_t, df::core::kMhcCopies> evaluate_swa_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    SwaBlockParams params, SwaBlockWorkspace work,
    std::span<std::uint16_t> out, std::span<std::uint16_t> current_kv_out,
    const SwaBlockTrace* trace,
    SwaBlockShape shape = kSwaBlockModelShape,
    unsigned max_precision = 12288);

std::array<std::uint32_t, df::core::kMhcCopies> trace_swa_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    SwaBlockParams params, SwaBlockWorkspace work,
    std::span<std::uint16_t> out, std::span<std::uint16_t> current_kv_out,
    SwaBlockTrace trace, unsigned max_precision = 12288);

}  // namespace df::block::detail
