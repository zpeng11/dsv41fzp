#pragma once

#include "df/attn/engram.h"
#include "df/block/swa_block.h"

#include <array>
#include <cstdint>
#include <span>

// P0046 fixed layer.1 single-token composition under docs/LAYER1_BLOCK.md.
// Engram consumes the external residual and writes only the caller-owned staging
// prefix; the pure SWA Block consumes that actual BF16 handoff. Every external
// material is validated before Engram evaluation, and the formal outputs commit
// only after the complete composition succeeds.
namespace df::block {

struct Layer1BlockParams {
  df::attn::EngramParams engram;
  SwaBlockParams block;
};

// Caller-owned storage. The Engram residual staging is separate from every
// nested Engram and Block workspace and holds H*D BF16 values.
struct Layer1BlockWorkspace {
  df::attn::EngramWorkspace engram;
  SwaBlockWorkspace block;
  std::span<std::uint16_t> engram_residual_bf16;
};

std::array<std::uint32_t, df::core::kMhcCopies> layer1_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    Layer1BlockParams params, Layer1BlockWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out);

}  // namespace df::block
