#pragma once

#include "df/core/moe.h"
#include "df/quant/shared_expert.h"

#include <cstdint>
#include <optional>
#include <span>

// Single-token full MoE under docs/MOE.md section 7 (P0032): the production routed
// FP4 branch, one production FP8 shared expert and the integer join of both into D
// BF16 bits. Both branches consume the same stable read-only input and keep separate
// workspaces; FullMoEWorkspace adds the D-element routed FP32 bits, the shared BF16
// output and the joined FP32 bits. Out holds at least D BF16 elements and only that
// prefix is committed.
//
// Both branches' metadata, capacities, counts and address ranges are checked before
// any numerical payload is read, and every supplied parameter of both branches is
// validated before either branch is evaluated. Effective workspace write prefixes are
// pairwise disjoint and disjoint from all read-only material, from the complete out
// span and from the complete observation spans; formal write prefixes are disjoint
// from all read-only material, and formal output spans are disjoint from each other.
// Descriptors are snapshotted by value and payloads must stay stable for the call.
// Parameter rejection throws std::invalid_argument and leaves all storage unchanged;
// a runtime numerical rejection may change workspace prefixes only. The successful
// numerical path allocates no storage and the integer path never reads or changes the
// floating-point environment.
namespace df::core {

struct FullMoEWorkspace {
  RoutedWorkspace routed;
  df::quant::SharedExpertWorkspace shared;
  std::span<std::uint32_t> routed_bits;
  std::span<std::uint16_t> shared_output;
  std::span<std::uint32_t> merged_bits;
};

void full_moe(std::span<const std::uint16_t> input, GateMatrix gate,
              std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
              df::quant::SharedExpertMatrix shared_w1, df::quant::SharedExpertMatrix shared_w2,
              df::quant::SharedExpertMatrix shared_w3, FullMoEWorkspace work,
              std::span<std::uint16_t> out, bool image_token = false,
              std::optional<std::span<const std::uint32_t>> bias_vl = std::nullopt);

}  // namespace df::core
