#pragma once

#include "df/core/full_moe.h"

#include <cstdint>
#include <optional>
#include <span>

namespace df::core::detail {

// Each span holds at least D elements; the D-element prefixes are written after both
// branches and the join succeed.
struct FullMoETrace {
  std::span<std::uint32_t> routed_bits;
  std::span<std::uint16_t> shared_bf16;
  std::span<std::uint32_t> merged_bits;
};

void trace_full_moe(std::span<const std::uint16_t> input, GateMatrix gate,
                    std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
                    df::quant::SharedExpertMatrix shared_w1,
                    df::quant::SharedExpertMatrix shared_w2,
                    df::quant::SharedExpertMatrix shared_w3, FullMoEWorkspace work,
                    std::span<std::uint16_t> out, const FullMoETrace& trace,
                    bool image_token = false,
                    std::optional<std::span<const std::uint32_t>> bias_vl = std::nullopt);

// Narrow same-core entry for a bound composition: both branches skip their fixed
// weight preflights while the step input, generated stages and join stay checked.
void run_full_moe(std::span<const std::uint16_t> input, GateMatrix gate,
                  std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
                  df::quant::SharedExpertMatrix shared_w1,
                  df::quant::SharedExpertMatrix shared_w2,
                  df::quant::SharedExpertMatrix shared_w3, FullMoEWorkspace work,
                  std::span<std::uint16_t> out, bool image_token = false,
                  std::optional<std::span<const std::uint32_t>> bias_vl = std::nullopt);

// The join node shared by the ordinary and observed entries: merged_bits receives
// routed_bits plus the exactly widened shared BF16 row through one FP32 RNE addition,
// and out receives one BF16 RNE conversion of it. D is routed_bits.size(); the other
// spans hold at least D elements.
void merge_full_moe(std::span<const std::uint32_t> routed_bits,
                    std::span<const std::uint16_t> shared_bf16,
                    std::span<std::uint32_t> merged_bits, std::span<std::uint16_t> out);

}  // namespace df::core::detail
