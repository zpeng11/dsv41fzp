#include "df/attn/ratio1_index_k.h"

#include "ratio1_index_k_detail.h"
#include "attn_preflight.h"
#include "../core/rope_detail.h"
#include "df/quant/fp4_act_quant.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace df::attn {
namespace {

using Dims = detail::Ratio1IndexKShape;
using Trace = detail::Ratio1IndexKTrace;
using detail::RangeCollector;

constexpr std::size_t kGroup = 32;
constexpr std::size_t kRopeWidth = df::core::kRopeDim;
constexpr std::size_t kStatisticLimit = std::size_t{1} << 24;
constexpr unsigned kMaximumPrecision = 12288;

struct Counts {
  std::size_t dim, head_dim, index_head_dim;
  std::size_t projected_weight_count, index_weight_count;
  std::size_t packed_count, scale_count;
};

std::size_t checked_product(std::size_t left, std::size_t right,
                            const char* message) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument(message);
  }
  return left * right;
}

Counts counts(Dims shape, std::uint32_t position) {
  if (shape.dim == 0) {
    throw std::invalid_argument("ratio-1 index K dim must be positive");
  }
  if (shape.head_dim == 0 || shape.head_dim > kStatisticLimit) {
    throw std::invalid_argument(
        "ratio-1 index K head dim must be positive and at most 2**24");
  }
  if (shape.index_head_dim < kRopeWidth ||
      shape.index_head_dim > kStatisticLimit ||
      shape.index_head_dim % kGroup != 0) {
    throw std::invalid_argument(
        "ratio-1 index K index head dim is outside the component domain");
  }
  if (position >= kRatio1IndexKContext) {
    throw std::invalid_argument(
        "ratio-1 index K position is outside the model context");
  }

  Counts size{};
  size.dim = shape.dim;
  size.head_dim = shape.head_dim;
  size.index_head_dim = shape.index_head_dim;
  size.projected_weight_count = checked_product(
      shape.head_dim, shape.dim,
      "ratio-1 index K latent weight count overflows size_t");
  size.index_weight_count = checked_product(
      shape.index_head_dim, shape.head_dim,
      "ratio-1 index K index weight count overflows size_t");
  size.packed_count = shape.index_head_dim / 2;
  size.scale_count = shape.index_head_dim / kGroup;
  (void)checked_product(size.head_dim, sizeof(std::uint16_t),
                        "ratio-1 index K latent byte count overflows size_t");
  (void)checked_product(size.index_head_dim, sizeof(std::uint16_t),
                        "ratio-1 index K index byte count overflows size_t");
  (void)checked_product(size.projected_weight_count, sizeof(std::uint16_t),
                        "ratio-1 index K weight byte count overflows size_t");
  (void)checked_product(size.index_weight_count, sizeof(std::uint16_t),
                        "ratio-1 index K weight byte count overflows size_t");
  (void)checked_product(size.packed_count, sizeof(std::uint8_t),
                        "ratio-1 index K packed byte count overflows size_t");
  (void)checked_product(size.scale_count, sizeof(std::uint8_t),
                        "ratio-1 index K scale byte count overflows size_t");
  return size;
}

void metadata(std::span<const std::uint16_t> x,
              const Ratio1IndexKParams& params,
              const Ratio1IndexKWorkspace& work,
              std::span<std::uint8_t> packed_out,
              std::span<std::uint8_t> scales_out, const Trace* trace,
              const Counts& size) {
  const auto check_descriptor = [](auto values) {
    (void)detail::checked_byte_range(
        values, "ratio-1 index K storage range is invalid");
  };
  check_descriptor(x);
  check_descriptor(params.wkv_weight_bf16);
  check_descriptor(params.norm_weight_bf16);
  check_descriptor(params.wk_weight_bf16);
  check_descriptor(params.k_norm_weight_bf16);
  if (x.size() != size.dim ||
      params.wkv_weight_bf16.size() != size.projected_weight_count ||
      params.norm_weight_bf16.size() != size.head_dim ||
      params.wk_weight_bf16.size() != size.index_weight_count ||
      params.k_norm_weight_bf16.size() != size.index_head_dim) {
    throw std::invalid_argument(
        "ratio-1 index K parameter lengths do not match shape");
  }

  check_descriptor(work.projection.accumulator_bits);
  check_descriptor(work.index_projection.accumulator_bits);
  check_descriptor(work.norm.normalized_bits);
  check_descriptor(work.norm.weighted_bits);
  check_descriptor(work.index_norm.normalized_bits);
  check_descriptor(work.index_norm.weighted_bits);
  check_descriptor(work.rope.rotated_bits);
  check_descriptor(work.projected_bf16);
  check_descriptor(work.latent_bf16);
  check_descriptor(work.index_projected_bf16);
  check_descriptor(work.index_normalized_bf16);
  check_descriptor(work.index_rotated_bf16);
  check_descriptor(work.packed);
  check_descriptor(work.scales);
  check_descriptor(packed_out);
  check_descriptor(scales_out);
  if (trace != nullptr) {
    check_descriptor(trace->projected_bf16);
    check_descriptor(trace->latent_bf16);
    check_descriptor(trace->index_projected_bf16);
    check_descriptor(trace->index_normalized_bf16);
    check_descriptor(trace->index_rotated_bf16);
  }

  if (work.projection.accumulator_bits.size() < size.head_dim ||
      work.index_projection.accumulator_bits.size() < size.index_head_dim ||
      work.norm.normalized_bits.size() < size.head_dim ||
      work.norm.weighted_bits.size() < size.head_dim ||
      work.index_norm.normalized_bits.size() < size.index_head_dim ||
      work.index_norm.weighted_bits.size() < size.index_head_dim ||
      work.rope.rotated_bits.size() < kRopeWidth ||
      work.projected_bf16.size() < size.head_dim ||
      work.latent_bf16.size() < size.head_dim ||
      work.index_projected_bf16.size() < size.index_head_dim ||
      work.index_normalized_bf16.size() < size.index_head_dim ||
      work.index_rotated_bf16.size() < size.index_head_dim ||
      work.packed.size() < size.packed_count ||
      work.scales.size() < size.scale_count) {
    throw std::invalid_argument(
        "ratio-1 index K workspace capacity is too small");
  }
  if (packed_out.size() < size.packed_count ||
      scales_out.size() < size.scale_count) {
    throw std::invalid_argument(
        "ratio-1 index K output capacity is too small");
  }
  if (trace != nullptr &&
      (trace->projected_bf16.size() < size.head_dim ||
       trace->latent_bf16.size() < size.head_dim ||
       trace->index_projected_bf16.size() < size.index_head_dim ||
       trace->index_normalized_bf16.size() < size.index_head_dim ||
       trace->index_rotated_bf16.size() < size.index_head_dim)) {
    throw std::invalid_argument(
        "ratio-1 index K trace capacity is too small");
  }
}

void register_storage(std::span<const std::uint16_t> x,
                      const Ratio1IndexKParams& params,
                      const Ratio1IndexKWorkspace& work,
                      std::span<std::uint8_t> packed_out,
                      std::span<std::uint8_t> scales_out, const Trace* trace,
                      const Counts& size, RangeCollector& ranges) {
  constexpr const char* kOverlap = "ratio-1 index K storage ranges overlap";
  ranges.add_read(x, kOverlap);
  ranges.add_read(params.wkv_weight_bf16, kOverlap);
  ranges.add_read(params.norm_weight_bf16, kOverlap);
  ranges.add_read(params.wk_weight_bf16, kOverlap);
  ranges.add_read(params.k_norm_weight_bf16, kOverlap);

  ranges.add_write(work.projection.accumulator_bits, size.head_dim, kOverlap);
  ranges.add_write(work.index_projection.accumulator_bits,
                   size.index_head_dim, kOverlap);
  ranges.add_write(work.norm.normalized_bits, size.head_dim, kOverlap);
  ranges.add_write(work.norm.weighted_bits, size.head_dim, kOverlap);
  ranges.add_write(work.index_norm.normalized_bits, size.index_head_dim,
                   kOverlap);
  ranges.add_write(work.index_norm.weighted_bits, size.index_head_dim,
                   kOverlap);
  ranges.add_write(work.rope.rotated_bits, kRopeWidth, kOverlap);
  ranges.add_write(work.projected_bf16, size.head_dim, kOverlap);
  ranges.add_write(work.latent_bf16, size.head_dim, kOverlap);
  ranges.add_write(work.index_projected_bf16, size.index_head_dim, kOverlap);
  ranges.add_write(work.index_normalized_bf16, size.index_head_dim, kOverlap);
  ranges.add_write(work.index_rotated_bf16, size.index_head_dim, kOverlap);
  ranges.add_write(work.packed, size.packed_count, kOverlap);
  ranges.add_write(work.scales, size.scale_count, kOverlap);

  ranges.add_output(packed_out, size.packed_count, false, kOverlap);
  ranges.add_output(scales_out, size.scale_count, false, kOverlap);
  if (trace != nullptr) {
    ranges.add_observation(trace->projected_bf16, size.head_dim, kOverlap);
    ranges.add_observation(trace->latent_bf16, size.head_dim, kOverlap);
    ranges.add_observation(trace->index_projected_bf16, size.index_head_dim,
                           kOverlap);
    ranges.add_observation(trace->index_normalized_bf16, size.index_head_dim,
                           kOverlap);
    ranges.add_observation(trace->index_rotated_bf16, size.index_head_dim,
                           kOverlap);
  }
}

bool finite_bf16(std::uint16_t bits) noexcept {
  return (bits & 0x7F80u) != 0x7F80u;
}

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message) {
  for (const std::uint16_t bits : values) {
    if (!finite_bf16(bits)) {
      throw std::invalid_argument(message);
    }
  }
}

void contents(std::span<const std::uint16_t> x,
              const Ratio1IndexKParams& params) {
  require_finite_bf16(x, "ratio-1 index K x is nonfinite");
  require_finite_bf16(params.wkv_weight_bf16,
                      "ratio-1 index K wkv weight is nonfinite");
  require_finite_bf16(params.norm_weight_bf16,
                      "ratio-1 index K norm weight is nonfinite");
  require_finite_bf16(params.wk_weight_bf16,
                      "ratio-1 index K wk weight is nonfinite");
  require_finite_bf16(params.k_norm_weight_bf16,
                      "ratio-1 index K k_norm weight is nonfinite");
}

Ratio1IndexKRow run(std::span<const std::uint16_t> x, std::uint32_t position,
                    const Ratio1IndexKParams& params,
                    const Ratio1IndexKWorkspace& work,
                    std::span<std::uint8_t> packed_out,
                    std::span<std::uint8_t> scales_out, const Trace* trace,
                    const Counts& size, unsigned max_precision) {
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
                      "ratio-1 index K normalized value is nonfinite");

  const auto factors = df::core::detail::make_rope_factors(
      position, df::core::RopeProfile::kYarn, max_precision);
  const auto index_rotated = work.index_rotated_bf16.first(size.index_head_dim);
  df::core::detail::rotate_rope_row(
      index_normalized, factors, work.rope.rotated_bits.first(kRopeWidth),
      index_rotated);
  require_finite_bf16(index_rotated,
                      "ratio-1 index K rotated value is nonfinite");

  const auto packed = work.packed.first(size.packed_count);
  const auto scales = work.scales.first(size.scale_count);
  df::quant::fp4_act_quant(index_rotated, df::quant::Fp4QuantProfile::kIndexQk,
                           packed, scales);

  std::copy(packed.begin(), packed.end(), packed_out.begin());
  std::copy(scales.begin(), scales.end(), scales_out.begin());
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
  return Ratio1IndexKRow{position, packed_out.first(size.packed_count),
                         scales_out.first(size.scale_count)};
}

Ratio1IndexKRow evaluate(std::span<const std::uint16_t> x,
                         std::uint32_t position, Ratio1IndexKParams params,
                         Ratio1IndexKWorkspace work,
                         std::span<std::uint8_t> packed_out,
                         std::span<std::uint8_t> scales_out, const Trace* trace,
                         Dims shape, unsigned max_precision) {
  const Ratio1IndexKParams params_snapshot = params;
  const Ratio1IndexKWorkspace work_snapshot = work;
  const Trace trace_snapshot = trace != nullptr ? *trace : Trace{};
  const Trace* const observation = trace != nullptr ? &trace_snapshot : nullptr;

  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "ratio-1 index K certification budget is outside [1,12288]");
  }
  const Counts size = counts(shape, position);
  metadata(x, params_snapshot, work_snapshot, packed_out, scales_out,
           observation, size);
  RangeCollector ranges;
  register_storage(x, params_snapshot, work_snapshot, packed_out, scales_out,
                   observation, size, ranges);
  contents(x, params_snapshot);
  return run(x, position, params_snapshot, work_snapshot, packed_out,
             scales_out, observation, size, max_precision);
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
