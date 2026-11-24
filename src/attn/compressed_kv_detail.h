#pragma once

#include "df/attn/compressed_kv.h"

// P0050 same-core private shape, observation and certification boundary.
// max_precision accepts 1 through 12288; the public entry passes 12288.
// parameters_bound skips rechecking static weights already accepted by a
// binding; latent and generated values are still checked.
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
    unsigned max_precision = 12288, bool parameters_bound = false);
CompressedKvLocation trace_compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    CompressedKvTrace trace, CompressedKvShape shape = {},
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
