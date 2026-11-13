#include "df/attn/ratio1_kv.h"

#include "ratio1_kv_detail.h"
#include "../core/rope_detail.h"
#include "df/quant/fp4_act_quant.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace df::attn {
namespace {

using Dims = detail::Ratio1KvShape;
using Trace = detail::Ratio1KvTrace;

constexpr std::size_t kMainGroup = 16;
constexpr std::size_t kIndexGroup = 32;
constexpr std::size_t kRopeWidth = df::core::kRopeDim;
constexpr std::size_t kStatisticLimit = std::size_t{1} << 24;
constexpr unsigned kMaximumPrecision = 12288;

struct Counts {
  std::size_t dim, head_dim, index_head_dim;
  std::size_t main_packed_count, main_scale_count;
  std::size_t index_packed_count, index_scale_count;
};

Counts counts(Dims shape) {
  return {shape.dim,
          shape.head_dim,
          shape.index_head_dim,
          shape.head_dim / 2,
          shape.head_dim / kMainGroup,
          shape.index_head_dim / 2,
          shape.index_head_dim / kIndexGroup};
}

std::size_t checked_product(std::size_t left, std::size_t right,
                            const char* message) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument(message);
  }
  return left * right;
}

// Throwing shape, length and capacity checks for the cross-step runtime's
// preflight seam; the evaluation core takes the same conditions as
// preconditions.
void metadata(std::span<const std::uint16_t> x, std::uint32_t position,
              const Ratio1KvParams& params, const Ratio1KvWorkspace& work,
              Ratio1KvRows out, const Trace* trace, Dims shape,
              unsigned max_precision) {
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "ratio-1 KV certification budget is outside [1,12288]");
  }
  if (shape.dim == 0) {
    throw std::invalid_argument("ratio-1 KV dim must be positive");
  }
  if (shape.head_dim < kRopeWidth || shape.head_dim > kStatisticLimit ||
      shape.head_dim % kMainGroup != 0) {
    throw std::invalid_argument(
        "ratio-1 KV head dim is outside the component domain");
  }
  if (shape.index_head_dim < kRopeWidth ||
      shape.index_head_dim > kStatisticLimit ||
      shape.index_head_dim % kIndexGroup != 0) {
    throw std::invalid_argument(
        "ratio-1 KV index head dim is outside the component domain");
  }
  if (position >= kRatio1KvContext) {
    throw std::invalid_argument(
        "ratio-1 KV position is outside the model context");
  }
  const Counts size = counts(shape);
  const std::size_t projected_weight_count = checked_product(
      shape.head_dim, shape.dim,
      "ratio-1 KV latent weight count overflows size_t");
  const std::size_t index_weight_count = checked_product(
      shape.index_head_dim, shape.head_dim,
      "ratio-1 KV index weight count overflows size_t");
  if (x.size() != size.dim ||
      params.wkv_weight_bf16.size() != projected_weight_count ||
      params.norm_weight_bf16.size() != size.head_dim ||
      params.wk_weight_bf16.size() != index_weight_count ||
      params.k_norm_weight_bf16.size() != size.index_head_dim) {
    throw std::invalid_argument(
        "ratio-1 KV parameter lengths do not match shape");
  }
  if (work.projection.accumulator_bits.size() < size.head_dim ||
      work.index_projection.accumulator_bits.size() < size.index_head_dim ||
      work.norm.normalized_bits.size() < size.head_dim ||
      work.norm.weighted_bits.size() < size.head_dim ||
      work.index_norm.normalized_bits.size() < size.index_head_dim ||
      work.index_norm.weighted_bits.size() < size.index_head_dim ||
      work.index_rope.rotated_bits.size() < kRopeWidth ||
      work.main_rope.rotated_bits.size() < kRopeWidth ||
      work.projected_bf16.size() < size.head_dim ||
      work.latent_bf16.size() < size.head_dim ||
      work.index_projected_bf16.size() < size.index_head_dim ||
      work.index_normalized_bf16.size() < size.index_head_dim ||
      work.index_rotated_bf16.size() < size.index_head_dim ||
      work.main_rotated_bf16.size() < size.head_dim ||
      work.staged.main_packed.size() < size.main_packed_count ||
      work.staged.main_scales.size() < size.main_scale_count ||
      work.staged.index_packed.size() < size.index_packed_count ||
      work.staged.index_scales.size() < size.index_scale_count) {
    throw std::invalid_argument("ratio-1 KV workspace capacity is too small");
  }
  if (out.main_packed.size() < size.main_packed_count ||
      out.main_scales.size() < size.main_scale_count ||
      out.index_packed.size() < size.index_packed_count ||
      out.index_scales.size() < size.index_scale_count) {
    throw std::invalid_argument("ratio-1 KV output capacity is too small");
  }
  if (trace != nullptr &&
      (trace->latent_bf16.size() < size.head_dim ||
       trace->main_rotated_bf16.size() < size.head_dim ||
       trace->index_projected_bf16.size() < size.index_head_dim ||
       trace->index_normalized_bf16.size() < size.index_head_dim ||
       trace->index_rotated_bf16.size() < size.index_head_dim)) {
    throw std::invalid_argument("ratio-1 KV trace capacity is too small");
  }
}

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message) {
  for (const std::uint16_t bits : values) {
    if ((bits & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument(message);
    }
  }
}

// Shared numerical core: projection, RMSNorm, index projection and norm, one
// YaRN factor set for both rotations, then the two FP4 encodings written
// straight into out. Each stage checks the encodings it consumes; the
// normalized and rotated values are checked before they are encoded.
Ratio1KvResult run(std::span<const std::uint16_t> x, std::uint32_t position,
                   const Ratio1KvParams& params, const Ratio1KvWorkspace& work,
                   Ratio1KvRows out, const Trace* trace, Dims shape,
                   unsigned max_precision) {
  const Counts size = counts(shape);
  assert(size.head_dim >= kRopeWidth && size.head_dim % kMainGroup == 0);
  assert(size.index_head_dim >= kRopeWidth &&
         size.index_head_dim % kIndexGroup == 0);
  assert(x.size() == size.dim &&
         params.wkv_weight_bf16.size() == size.head_dim * size.dim &&
         params.wk_weight_bf16.size() == size.index_head_dim * size.head_dim);
  assert(out.main_packed.size() >= size.main_packed_count &&
         out.main_scales.size() >= size.main_scale_count &&
         out.index_packed.size() >= size.index_packed_count &&
         out.index_scales.size() >= size.index_scale_count);

  const auto projected = work.projected_bf16.first(size.head_dim);
  df::core::bf16_grouped_linear(
      x,
      df::core::Bf16GroupedMatrix{1, size.head_dim, size.dim,
                                  params.wkv_weight_bf16},
      df::core::Bf16GroupedLinearWorkspace{
          work.projection.accumulator_bits.first(size.head_dim)},
      projected);

  const auto latent = work.latent_bf16.first(size.head_dim);
  df::core::rms_norm(
      projected, params.norm_weight_bf16,
      df::core::RmsNormWorkspace{
          work.norm.normalized_bits.first(size.head_dim),
          work.norm.weighted_bits.first(size.head_dim)},
      latent);

  const auto index_projected =
      work.index_projected_bf16.first(size.index_head_dim);
  df::core::bf16_grouped_linear(
      latent,
      df::core::Bf16GroupedMatrix{1, size.index_head_dim, size.head_dim,
                                  params.wk_weight_bf16},
      df::core::Bf16GroupedLinearWorkspace{
          work.index_projection.accumulator_bits.first(size.index_head_dim)},
      index_projected);

  const auto index_normalized =
      work.index_normalized_bf16.first(size.index_head_dim);
  df::core::rms_norm(
      index_projected, params.k_norm_weight_bf16,
      df::core::RmsNormWorkspace{
          work.index_norm.normalized_bits.first(size.index_head_dim),
          work.index_norm.weighted_bits.first(size.index_head_dim)},
      index_normalized);
  require_finite_bf16(index_normalized,
                      "ratio-1 KV normalized index value is nonfinite");

  const auto factors = df::core::detail::make_rope_factors(
      position, df::core::RopeProfile::kYarn, max_precision);

  const auto index_rotated =
      work.index_rotated_bf16.first(size.index_head_dim);
  df::core::detail::rotate_rope_row(
      index_normalized, factors,
      work.index_rope.rotated_bits.first(kRopeWidth), index_rotated);
  require_finite_bf16(index_rotated,
                      "ratio-1 KV rotated index value is nonfinite");

  const auto index_packed = out.index_packed.first(size.index_packed_count);
  const auto index_scales = out.index_scales.first(size.index_scale_count);
  df::quant::fp4_act_quant(index_rotated, df::quant::Fp4QuantProfile::kIndexQk,
                           index_packed, index_scales);

  const auto main_rotated = work.main_rotated_bf16.first(size.head_dim);
  df::core::detail::rotate_rope_row(
      latent, factors, work.main_rope.rotated_bits.first(kRopeWidth),
      main_rotated);
  require_finite_bf16(main_rotated,
                      "ratio-1 KV rotated main value is nonfinite");

  const auto main_packed = out.main_packed.first(size.main_packed_count);
  const auto main_scales = out.main_scales.first(size.main_scale_count);
  df::quant::fp4_act_quant(main_rotated, df::quant::Fp4QuantProfile::kMainKv,
                           main_packed, main_scales);

  if (trace != nullptr) {
    std::copy(latent.begin(), latent.end(), trace->latent_bf16.begin());
    std::copy(main_rotated.begin(), main_rotated.end(),
              trace->main_rotated_bf16.begin());
    std::copy(index_projected.begin(), index_projected.end(),
              trace->index_projected_bf16.begin());
    std::copy(index_normalized.begin(), index_normalized.end(),
              trace->index_normalized_bf16.begin());
    std::copy(index_rotated.begin(), index_rotated.end(),
              trace->index_rotated_bf16.begin());
  }
  return Ratio1KvResult{position, main_packed, main_scales, index_packed,
                        index_scales};
}

}  // namespace

namespace detail {

Ratio1KvResult evaluate_ratio1_kv(std::span<const std::uint16_t> x_bf16,
                                  std::uint32_t position,
                                  Ratio1KvParams params,
                                  Ratio1KvWorkspace work, Ratio1KvRows out,
                                  const Ratio1KvTrace* trace,
                                  Ratio1KvShape shape,
                                  unsigned max_precision) {
  return run(x_bf16, position, params, work, out, trace, shape, max_precision);
}

Ratio1KvResult trace_ratio1_kv(std::span<const std::uint16_t> x_bf16,
                               std::uint32_t position, Ratio1KvParams params,
                               Ratio1KvWorkspace work, Ratio1KvRows out,
                               Ratio1KvTrace trace, Ratio1KvShape shape,
                               unsigned max_precision) {
  return run(x_bf16, position, params, work, out, &trace, shape,
             max_precision);
}

void preflight_ratio1_kv_metadata(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1KvParams params, Ratio1KvWorkspace work, Ratio1KvRows out,
    const Ratio1KvTrace* trace, Ratio1KvShape shape, unsigned max_precision) {
  metadata(x_bf16, position, params, work, out, trace, shape, max_precision);
}

void validate_ratio1_kv_contents(std::span<const std::uint16_t> x_bf16,
                                 Ratio1KvParams params) {
  require_finite_bf16(x_bf16, "ratio-1 KV x is nonfinite");
  require_finite_bf16(params.wkv_weight_bf16,
                      "ratio-1 KV wkv weight is nonfinite");
  require_finite_bf16(params.norm_weight_bf16,
                      "ratio-1 KV norm weight is nonfinite");
  require_finite_bf16(params.wk_weight_bf16,
                      "ratio-1 KV wk weight is nonfinite");
  require_finite_bf16(params.k_norm_weight_bf16,
                      "ratio-1 KV k_norm weight is nonfinite");
}

Ratio1KvResult run_ratio1_kv(std::span<const std::uint16_t> x_bf16,
                             std::uint32_t position, Ratio1KvParams params,
                             Ratio1KvWorkspace work, Ratio1KvRows out,
                             const Ratio1KvTrace* trace, Ratio1KvShape shape,
                             unsigned max_precision) {
  return run(x_bf16, position, params, work, out, trace, shape, max_precision);
}

}  // namespace detail

Ratio1KvResult ratio1_kv(std::span<const std::uint16_t> x_bf16,
                         std::uint32_t position, Ratio1KvParams params,
                         Ratio1KvWorkspace work, Ratio1KvRows out) {
  return detail::evaluate_ratio1_kv(x_bf16, position, params, work, out);
}

}  // namespace df::attn
