#pragma once

#include "ratio2_block.h"

#include "../attn/compressed_attention_detail.h"
#include "../attn/reuse_compressed_attention_detail.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0077 private weight binding and reduced-shape numeric cores. A session
// validates its weights at construction; each step uses debug assertions for
// internal state and workspace preconditions.
namespace df::block::detail {

struct Ratio2BlockShape {
  df::attn::detail::CompressedAttentionShape attention;
  std::size_t intermediate, experts;
};

struct Ratio2ReuseBlockShape {
  df::attn::detail::ReuseCompressedAttentionShape attention;
  std::size_t intermediate, experts;
};

void validate_ratio2_block_binding(
    const Ratio2BlockParams& params, const Ratio2BlockWorkspace& work,
    const Ratio2BlockBuffers& out, Ratio2BlockShape shape,
    unsigned max_precision = 12288);

Ratio2BlockResult run_ratio2_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::CompressedAttentionRuntimeState& state, Ratio2BlockParams params,
    Ratio2BlockWorkspace work, Ratio2BlockBuffers out, Ratio2BlockShape shape,
    unsigned max_precision = 12288);

void validate_ratio2_reuse_block_binding(
    const Ratio2ReuseBlockParams& params,
    const Ratio2ReuseBlockWorkspace& work, const Ratio2ReuseBlockBuffers& out,
    Ratio2ReuseBlockShape shape, unsigned max_precision = 12288);

Ratio2ReuseBlockResult run_ratio2_reuse_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    Ratio2ReuseBlockState& state, Ratio2ReuseSharedHistory shared,
    df::attn::CompressedAttentionSelection selection,
    Ratio2ReuseBlockParams params, Ratio2ReuseBlockWorkspace work,
    Ratio2ReuseBlockBuffers out, Ratio2ReuseBlockShape shape,
    unsigned max_precision = 12288);

}  // namespace df::block::detail
