#include "df/attn/compressed_kv.h"

#include "compressed_kv_detail.h"
#include "../core/bf16_grouped_linear_detail.h"
#include "../core/mhc_detail.h"
#include "../core/rope_detail.h"
#include "df/quant/fp4_act_quant.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>

// P0050 completed ratio-2 group to one compressed row. Shapes, the completing
// position and capacities are preconditions; the grouped projection, RMSNorm
// and RoPE stages check the encodings they consume, and the four row prefixes
// are written as FP4 quantization produces them.
namespace df::attn {
namespace {

using Shape = detail::CompressedKvShape;
using Trace = detail::CompressedKvTrace;

CompressedKvLocation evaluate(
    std::span<const std::uint16_t> latent, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const Trace* trace, Shape shape, unsigned max_precision,
    bool parameters_bound) {
  const std::size_t head = shape.head_dim;
  const std::size_t index = shape.index_head_dim;
  assert(head >= df::core::kRopeDim && head % 16 == 0 &&
         index >= df::core::kRopeDim && index % 32 == 0 &&
         index <= (std::size_t{1} << 24));
  assert(position < kCompressedKvContext && position % 2 == 1);
  assert(max_precision != 0 && max_precision <= 12288);
  assert(latent.size() == head && params.wk_weight_bf16.size() == head * index &&
         params.k_norm_weight_bf16.size() == index);
  assert(work.wk.accumulator_bits.size() >= index &&
         work.k_norm.normalized_bits.size() >= index &&
         work.k_norm.weighted_bits.size() >= index &&
         work.index_rope.rotated_bits.size() >= df::core::kRopeDim &&
         work.main_rope.rotated_bits.size() >= df::core::kRopeDim &&
         work.index_projected_bf16.size() >= index &&
         work.index_normalized_bf16.size() >= index &&
         work.index_rotated_bf16.size() >= index &&
         work.main_rotated_bf16.size() >= head);
  assert(out.main_packed.size() >= head / 2 && out.main_scales.size() >= head / 16 &&
         out.index_packed.size() >= index / 2 && out.index_scales.size() >= index / 32);
  assert(trace == nullptr ||
         (trace->index_projected_bf16.size() >= index &&
          trace->index_normalized_bf16.size() >= index &&
          trace->index_rotated_bf16.size() >= index &&
          trace->main_rotated_bf16.size() >= head));

  const auto projected = work.index_projected_bf16.first(index);
  const auto normalized = work.index_normalized_bf16.first(index);
  const auto index_rotated = work.index_rotated_bf16.first(index);
  const auto main_rotated = work.main_rotated_bf16.first(head);
  if (parameters_bound) {
    df::core::detail::run_bf16_grouped_linear(
        latent, {1, index, head, params.wk_weight_bf16},
        {work.wk.accumulator_bits.first(index)}, projected);
    df::core::detail::run_rms_norm(
        projected, params.k_norm_weight_bf16,
        {work.k_norm.normalized_bits.first(index),
         work.k_norm.weighted_bits.first(index)}, normalized);
  } else {
    df::core::bf16_grouped_linear(
        latent, {1, index, head, params.wk_weight_bf16},
        {work.wk.accumulator_bits.first(index)}, projected);
    df::core::rms_norm(projected, params.k_norm_weight_bf16,
                       {work.k_norm.normalized_bits.first(index),
                        work.k_norm.weighted_bits.first(index)}, normalized);
  }
  const std::uint32_t group_start = position - 1u;
  const auto factors = df::core::detail::make_rope_factors(
      group_start, df::core::RopeProfile::kYarn, max_precision);
  df::core::detail::rotate_rope_row(
      normalized, factors, work.index_rope.rotated_bits.first(df::core::kRopeDim),
      index_rotated);
  df::quant::fp4_act_quant(index_rotated, df::quant::Fp4QuantProfile::kIndexQk,
                           out.index_packed.first(index / 2),
                           out.index_scales.first(index / 32));
  df::core::detail::rotate_rope_row(
      latent, factors, work.main_rope.rotated_bits.first(df::core::kRopeDim),
      main_rotated);
  df::quant::fp4_act_quant(main_rotated, df::quant::Fp4QuantProfile::kMainKv,
                           out.main_packed.first(head / 2),
                           out.main_scales.first(head / 16));

  if (trace != nullptr) {
    std::copy(projected.begin(), projected.end(), trace->index_projected_bf16.begin());
    std::copy(normalized.begin(), normalized.end(), trace->index_normalized_bf16.begin());
    std::copy(index_rotated.begin(), index_rotated.end(), trace->index_rotated_bf16.begin());
    std::copy(main_rotated.begin(), main_rotated.end(), trace->main_rotated_bf16.begin());
  }
  return {group_start, position / 2u};
}

}  // namespace

namespace detail {

CompressedKvLocation evaluate_compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const CompressedKvTrace* trace, CompressedKvShape shape,
    unsigned max_precision, bool parameters_bound) {
  return evaluate(latent_bf16, position, params, work, out, trace, shape,
                  max_precision, parameters_bound);
}

CompressedKvLocation trace_compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    CompressedKvTrace trace, CompressedKvShape shape, unsigned max_precision) {
  return evaluate(latent_bf16, position, params, work, out, &trace, shape,
                  max_precision, false);
}

}  // namespace detail

CompressedKvLocation compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out) {
  return detail::evaluate_compressed_kv(latent_bf16, position, params, work, out);
}

}  // namespace df::attn
