#pragma once

#include "df/attn/compressor.h"

#include "attn_preflight.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0049 private same-core observation and parameterized test shapes. Ratio,
// context limit and storage semantics stay fixed; dim and head_dim are the only
// parameterized dimensions.
namespace df::attn::detail {

struct CompressorShape {
  std::size_t dim, head_dim;
};

inline constexpr CompressorShape kCompressorModelShape{
    kCompressorDim, kCompressorHeadDim};

struct CompressorTrace {
  std::span<std::uint32_t> kv_projected_bits, score_projected_bits, pooled_bits;
  std::span<std::uint16_t> norm_input_bf16;
};

// Metadata-only range probe shared by every span check, so callers can exercise
// count and address overflow without constructing an invalid span.
void check_compressor_range(std::uintptr_t begin, std::size_t count,
                            std::size_t element_bytes);

// Shared core behind the public entry. A null trace runs the ordinary path.
CompressorStep evaluate_compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const CompressorTrace* trace,
    CompressorShape shape = kCompressorModelShape,
    unsigned max_precision = 12288);

// Split preflight and execution for the cross-step runtime. Metadata covers
// shape, position, capacities and storage registration without touching payload
// contents. The runtime registers all components first, validates all external
// contents second, and only then executes the numerical cores.
void preflight_compressor_step_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const CompressorTrace* trace,
    CompressorShape shape, unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace);

void validate_compressor_step_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const CompressorTrace* trace,
    CompressorShape shape, unsigned max_precision);

CompressorStep preflight_compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const CompressorTrace* trace,
    CompressorShape shape, unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace);

CompressorStep run_compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, const CompressorTrace* trace,
    CompressorShape shape, unsigned max_precision);

CompressorStep trace_compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out, CompressorTrace trace,
    CompressorShape shape = kCompressorModelShape,
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
