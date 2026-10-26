#pragma once

#include "df/block/layer1_block.h"
#include "df/block/swa_block.h"

#include <array>
#include <cstdint>
#include <span>

// P0047 fixed layer.0 -> layer.1 single-token composition under
// docs/TWO_LAYER_FORWARD.md. Both layers are snapshotted by value; every external
// material is joined into one metadata/storage preflight before any payload is
// read, and the four formal results commit only after the complete two-layer
// evaluation succeeds.
namespace df::block {

struct TwoLayerForwardParams {
  SwaBlockParams layer0;
  Layer1BlockParams layer1;
};

// Caller-owned storage. The three new staging spans are separate from every
// nested workspace: layer.0 writes its formal residual and current KV row there,
// and layer.1 writes its current KV row there before the final copies.
struct TwoLayerForwardWorkspace {
  SwaBlockWorkspace layer0;
  Layer1BlockWorkspace layer1;
  std::span<std::uint16_t> layer0_residual_bf16;
  std::span<std::uint16_t> layer0_current_kv_bf16;
  std::span<std::uint16_t> layer1_current_kv_bf16;
};

std::array<std::uint32_t, df::core::kMhcCopies> two_layer_forward(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> layer0_history,
    std::span<const std::uint16_t> layer1_history,
    TwoLayerForwardParams params, TwoLayerForwardWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> layer0_current_kv_out,
    std::span<std::uint16_t> layer1_current_kv_out);

}  // namespace df::block
