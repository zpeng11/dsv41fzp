#pragma once

#include "df/core/ffn.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// Private same-core FFN observation plus the shape and parameter-content checks
// used by the df::block entries before they evaluate anything.
namespace df::core::detail {

struct FfnTrace {
  std::span<std::uint32_t> post_bits;
  std::span<std::uint32_t> comb_bits;
  std::span<std::uint16_t> collapsed_bf16;
  std::span<std::uint16_t> normalized_bf16;
  std::span<std::uint16_t> moe_bf16;
};

struct FfnShape {
  std::size_t d;
  std::size_t length;
  std::size_t intermediate;
};

// Checks every FFN length and workspace capacity that ffn requires for D =
// params.hc.dim, with out holding at least H*D elements. Reads no payload and
// throws std::invalid_argument on the first inconsistency.
FfnShape validate_ffn_shapes(const FfnParams& params, const FfnWorkspace& work,
                             std::span<const std::uint16_t> out);

// Checks every borrowed FFN parameter encoding, including unselected experts and
// an unused vision bias, without the generated residual or pre.
void validate_ffn_parameter_contents(const FfnParams& params);

std::array<std::uint32_t, kMhcCopies> trace_ffn(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, FfnParams params,
    FfnWorkspace work, std::span<std::uint16_t> out,
    const FfnTrace& trace);

// Narrow same-core FFN entry for a session that validated every fixed weight once
// at construction. Shapes and capacities are debug preconditions; the step residual,
// generated stages and final BF16 domain keep their failure checks.
std::array<std::uint32_t, kMhcCopies> run_ffn(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, FfnParams params,
    FfnWorkspace work, std::span<std::uint16_t> out);

}  // namespace df::core::detail
