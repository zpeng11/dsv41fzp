#pragma once

#include "df/attn/compressed_kv.h"

#include "attn_preflight.h"

// P0050 same-core private shape, observation and certification boundary.
namespace df::attn::detail {

struct CompressedKvShape {
  std::size_t head_dim = kCompressedKvHeadDim;
  std::size_t index_head_dim = kCompressedKvIndexHeadDim;
};
struct CompressedKvTrace {
  std::span<std::uint16_t> index_projected_bf16, index_normalized_bf16;
  std::span<std::uint16_t> index_rotated_bf16, main_rotated_bf16;
};

CompressedKvLocation evaluate_compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const CompressedKvTrace* trace = nullptr, CompressedKvShape shape = {},
    unsigned max_precision = 12288);
CompressedKvLocation trace_compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    CompressedKvTrace trace, CompressedKvShape shape = {},
    unsigned max_precision = 12288);

// Split preflight and execution for the cross-step runtime. Metadata covers
// shape, position, capacities and storage registration; contents validate only
// material that already exists. On even positions the runtime passes
// latent_ready=false and latent_is_external=false.
void preflight_compressed_kv_metadata(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const CompressedKvTrace* trace, CompressedKvShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace, bool latent_ready, bool latent_is_external);

void validate_compressed_kv_contents(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const CompressedKvTrace* trace, CompressedKvShape shape,
    unsigned max_precision, bool latent_ready);

CompressedKvLocation preflight_compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const CompressedKvTrace* trace, CompressedKvShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace, bool latent_ready, bool latent_is_external);

CompressedKvLocation run_compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const CompressedKvTrace* trace, CompressedKvShape shape,
    unsigned max_precision);

}  // namespace df::attn::detail
