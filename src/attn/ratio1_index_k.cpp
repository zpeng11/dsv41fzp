#include "df/attn/ratio1_index_k.h"

#include "ratio1_index_k_detail.h"
#include "../core/rope_detail.h"
#include "df/quant/fp4_act_quant.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace df::attn {
namespace {

using Dims = detail::Ratio1IndexKShape;
using Trace = detail::Ratio1IndexKTrace;

constexpr std::size_t kGroup = 32;
constexpr std::size_t kRopeWidth = df::core::kRopeDim;

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message) {
  for (const std::uint16_t bits : values) {
    if ((bits & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument(message);
    }
  }
}

// Projection, RMSNorm, index projection and norm, YaRN rotation and the
// index-profile FP4 encoding written straight into the formal outputs. Each
// stage checks the encodings it consumes; the normalized and rotated values
// are checked before they are encoded.
Ratio1IndexKRow evaluate(std::span<const std::uint16_t> x,
                         std::uint32_t position,
                         const Ratio1IndexKParams& params,
                         const Ratio1IndexKWorkspace& work,
                         std::span<std::uint8_t> packed_out,
                         std::span<std::uint8_t> scales_out,
                         const Trace* trace, Dims shape,
                         unsigned max_precision) {
  const std::size_t dim = shape.dim;
  const std::size_t head_dim = shape.head_dim;
  const std::size_t index_head_dim = shape.index_head_dim;
  const std::size_t packed_count = index_head_dim / 2;
  const std::size_t scale_count = index_head_dim / kGroup;
  assert(dim != 0 && head_dim != 0);
  assert(index_head_dim >= kRopeWidth && index_head_dim % kGroup == 0);
  assert(x.size() == dim && params.wkv_weight_bf16.size() == head_dim * dim &&
         params.wk_weight_bf16.size() == index_head_dim * head_dim);
  assert(packed_out.size() >= packed_count && scales_out.size() >= scale_count);

  const auto projected = work.projected_bf16.first(head_dim);
  df::core::bf16_grouped_linear(
      x,
      df::core::Bf16GroupedMatrix{1, head_dim, dim, params.wkv_weight_bf16},
      df::core::Bf16GroupedLinearWorkspace{
          work.projection.accumulator_bits.first(head_dim)},
      projected);

  const auto latent = work.latent_bf16.first(head_dim);
  df::core::rms_norm(
      projected, params.norm_weight_bf16,
      df::core::RmsNormWorkspace{work.norm.normalized_bits.first(head_dim),
                                 work.norm.weighted_bits.first(head_dim)},
      latent);

  const auto index_projected = work.index_projected_bf16.first(index_head_dim);
  df::core::bf16_grouped_linear(
      latent,
      df::core::Bf16GroupedMatrix{1, index_head_dim, head_dim,
                                  params.wk_weight_bf16},
      df::core::Bf16GroupedLinearWorkspace{
          work.index_projection.accumulator_bits.first(index_head_dim)},
      index_projected);

  const auto index_normalized =
      work.index_normalized_bf16.first(index_head_dim);
  df::core::rms_norm(
      index_projected, params.k_norm_weight_bf16,
      df::core::RmsNormWorkspace{
          work.index_norm.normalized_bits.first(index_head_dim),
          work.index_norm.weighted_bits.first(index_head_dim)},
      index_normalized);
  require_finite_bf16(index_normalized,
                      "ratio-1 index K normalized value is nonfinite");

  const auto factors = df::core::detail::make_rope_factors(
      position, df::core::RopeProfile::kYarn, max_precision);
  const auto index_rotated = work.index_rotated_bf16.first(index_head_dim);
  df::core::detail::rotate_rope_row(
      index_normalized, factors, work.rope.rotated_bits.first(kRopeWidth),
      index_rotated);
  require_finite_bf16(index_rotated,
                      "ratio-1 index K rotated value is nonfinite");

  const auto packed = packed_out.first(packed_count);
  const auto scales = scales_out.first(scale_count);
  df::quant::fp4_act_quant(index_rotated, df::quant::Fp4QuantProfile::kIndexQk,
                           packed, scales);

  if (trace != nullptr) {
    std::copy(projected.begin(), projected.end(),
              trace->projected_bf16.begin());
    std::copy(latent.begin(), latent.end(), trace->latent_bf16.begin());
    std::copy(index_projected.begin(), index_projected.end(),
              trace->index_projected_bf16.begin());
    std::copy(index_normalized.begin(), index_normalized.end(),
              trace->index_normalized_bf16.begin());
    std::copy(index_rotated.begin(), index_rotated.end(),
              trace->index_rotated_bf16.begin());
  }
  return Ratio1IndexKRow{position, packed, scales};
}

}  // namespace

namespace detail {

Ratio1IndexKRow evaluate_ratio1_index_k(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1IndexKParams params, Ratio1IndexKWorkspace work,
    std::span<std::uint8_t> packed_out, std::span<std::uint8_t> scales_out,
    const Ratio1IndexKTrace* trace, Ratio1IndexKShape shape,
    unsigned max_precision) {
  return evaluate(x_bf16, position, params, work, packed_out, scales_out, trace,
                  shape, max_precision);
}

Ratio1IndexKRow trace_ratio1_index_k(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1IndexKParams params, Ratio1IndexKWorkspace work,
    std::span<std::uint8_t> packed_out, std::span<std::uint8_t> scales_out,
    Ratio1IndexKTrace trace, Ratio1IndexKShape shape,
    unsigned max_precision) {
  return evaluate(x_bf16, position, params, work, packed_out, scales_out, &trace,
                  shape, max_precision);
}

}  // namespace detail

Ratio1IndexKRow ratio1_index_k(std::span<const std::uint16_t> x_bf16,
                               std::uint32_t position,
                               Ratio1IndexKParams params,
                               Ratio1IndexKWorkspace work,
                               std::span<std::uint8_t> packed_out,
                               std::span<std::uint8_t> scales_out) {
  return detail::evaluate_ratio1_index_k(x_bf16, position, params, work,
                                         packed_out, scales_out);
}

}  // namespace df::attn
