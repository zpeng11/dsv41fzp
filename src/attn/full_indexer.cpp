#include "df/attn/full_indexer.h"

#include "full_indexer_detail.h"
#include "../core/rope_detail.h"
#include "../quant/detail.h"
#include "../quant/fp8_linear_detail.h"
#include "df/quant/dequant.h"
#include "df/quant/fp4_act_quant.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace df::attn {
namespace {

using ReadBytes = std::span<const std::byte>;
using Dims = detail::FullIndexerShape;
using Trace = detail::FullIndexerTrace;

constexpr std::size_t kGroup = 32;
constexpr std::size_t kPrivateRowCapacity = 128;
constexpr std::size_t kTopk = 512;
constexpr std::size_t kRatio = 2;
constexpr std::uint32_t kMixingScale = 0x3C800000u;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr unsigned kMaximumPrecision = 12288;

struct Counts {
  std::size_t dim, q_rank, heads, index_head_dim;
  std::size_t q_count, weight_count;
  std::size_t rows, emitted;
  std::size_t packed_stride, scale_stride;
  std::size_t q_packed_count, q_scale_count;
  std::size_t history_packed, history_scales;
};

std::size_t checked_product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("full indexer count overflows size_t");
  }
  return left * right;
}

Counts counts(Dims shape, std::uint32_t position) {
  if (shape.dim == 0 || shape.q_rank == 0 || shape.heads == 0 ||
      shape.index_head_dim == 0) {
    throw std::invalid_argument("full indexer shape must be positive");
  }
  if (shape.dim % kGroup != 0 || shape.q_rank % kGroup != 0) {
    throw std::invalid_argument(
        "full indexer dim and q_rank must be multiples of 32");
  }
  if (shape.index_head_dim < df::core::kRopeDim ||
      shape.index_head_dim % kGroup != 0) {
    throw std::invalid_argument(
        "full indexer index head dim is outside the component domain");
  }
  if (shape.index_head_dim > kPrivateRowCapacity) {
    throw std::overflow_error(
        "full indexer private row capacity is insufficient");
  }
  if (position >= kFullIndexerContext) {
    throw std::invalid_argument(
        "full indexer position is outside the model context");
  }

  Counts size{};
  size.dim = shape.dim;
  size.q_rank = shape.q_rank;
  size.heads = shape.heads;
  size.index_head_dim = shape.index_head_dim;
  size.q_count = checked_product(shape.heads, shape.index_head_dim);
  size.weight_count = checked_product(shape.heads, shape.dim);
  size.rows = (static_cast<std::size_t>(position) + 1) / kRatio;
  size.emitted = std::min(size.rows, kTopk);
  size.packed_stride = shape.index_head_dim / kRatio;
  size.scale_stride = shape.index_head_dim / kGroup;
  size.q_packed_count = checked_product(shape.heads, size.packed_stride);
  size.q_scale_count = checked_product(shape.heads, size.scale_stride);
  size.history_packed = checked_product(size.rows, size.packed_stride);
  size.history_scales = checked_product(size.rows, size.scale_stride);
  (void)checked_product(size.q_count, sizeof(std::uint16_t));
  (void)checked_product(size.rows, sizeof(std::uint16_t));
  (void)checked_product(size.rows, sizeof(std::int32_t));
  return size;
}

template <class T>
void check_range(std::span<T> values) {
  df::core::detail::check_rope_range(
      reinterpret_cast<std::uintptr_t>(values.data()), values.size(),
      sizeof(T));
}

void disjoint(ReadBytes left, ReadBytes right) {
  if (left.empty() || right.empty()) {
    return;
  }
  const auto left_begin = reinterpret_cast<std::uintptr_t>(left.data());
  const auto right_begin = reinterpret_cast<std::uintptr_t>(right.data());
  if (left_begin < right_begin + right.size() &&
      right_begin < left_begin + left.size()) {
    throw std::invalid_argument("full indexer storage ranges overlap");
  }
}

bool finite_bf16(std::uint16_t bits) noexcept {
  return (bits & 0x7F80u) != 0x7F80u;
}

bool finite_fp32(std::uint32_t bits) noexcept {
  return (bits & 0x7FFFFFFFu) < kInf;
}

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message) {
  for (const std::uint16_t value : values) {
    if (!finite_bf16(value)) {
      throw std::invalid_argument(message);
    }
  }
}

void require_finite_bf16(std::uint16_t value, const char* message) {
  if (!finite_bf16(value)) {
    throw std::invalid_argument(message);
  }
}

void require_finite_fp32(std::uint32_t value, const char* message) {
  if (!finite_fp32(value)) {
    throw std::invalid_argument(message);
  }
}

void metadata(std::span<const std::uint16_t> x,
              std::span<const std::uint16_t> qr, FullIndexerHistory history,
              const FullIndexerParams& params,
              const FullIndexerWorkspace& work, std::span<std::int32_t> out,
              const Trace* trace, const Counts& size) {
  df::quant::detail::validate_fp8_matrix(params.wq_b);
  check_range(x);
  check_range(qr);
  check_range(params.weights_proj_bf16);
  check_range(history.packed);
  check_range(history.scales);
  check_range(work.q_projection.input_codes);
  check_range(work.q_projection.input_scales);
  check_range(work.weights_projection.accumulator_bits);
  check_range(work.q_rope.rotated_bits);
  check_range(work.q_projected_bf16);
  check_range(work.q_rotated_bf16);
  check_range(work.q_reconstructed_bf16);
  check_range(work.q_packed);
  check_range(work.q_scales);
  check_range(work.weights_projected_bf16);
  check_range(work.weights_scaled_bf16);
  check_range(work.k_row_bf16);
  check_range(work.score_bf16);
  check_range(work.selected);
  check_range(out);
  if (trace != nullptr) {
    check_range(trace->q_projected_bf16);
    check_range(trace->q_rotated_bf16);
    check_range(trace->q_packed);
    check_range(trace->q_scales);
    check_range(trace->weights_projected_bf16);
    check_range(trace->weights_scaled_bf16);
    check_range(trace->score_bf16);
  }

  if (x.size() != size.dim || qr.size() != size.q_rank ||
      params.weights_proj_bf16.size() != size.weight_count ||
      params.wq_b.n != size.q_count || params.wq_b.k != size.q_rank ||
      history.packed.size() != size.history_packed ||
      history.scales.size() != size.history_scales) {
    throw std::invalid_argument(
        "full indexer parameter lengths do not match shape");
  }
  if (size.rows == 0) {
    return;
  }

  if (work.q_projection.input_codes.size() < size.q_rank ||
      work.q_projection.input_scales.size() < size.q_rank / kGroup ||
      work.weights_projection.accumulator_bits.size() < size.heads ||
      work.q_rope.rotated_bits.size() < df::core::kRopeDim ||
      work.q_projected_bf16.size() < size.q_count ||
      work.q_rotated_bf16.size() < size.q_count ||
      work.q_reconstructed_bf16.size() < size.q_count ||
      work.q_packed.size() < size.q_packed_count ||
      work.q_scales.size() < size.q_scale_count ||
      work.weights_projected_bf16.size() < size.heads ||
      work.weights_scaled_bf16.size() < size.heads ||
      work.k_row_bf16.size() < size.index_head_dim ||
      work.score_bf16.size() < size.rows ||
      work.selected.size() < size.emitted) {
    throw std::invalid_argument("full indexer workspace capacity is too small");
  }
  if (out.size() < size.emitted) {
    throw std::invalid_argument("full indexer output capacity is too small");
  }
  if (trace != nullptr &&
      (trace->q_projected_bf16.size() < size.q_count ||
       trace->q_rotated_bf16.size() < size.q_count ||
       trace->q_packed.size() < size.q_packed_count ||
       trace->q_scales.size() < size.q_scale_count ||
       trace->weights_projected_bf16.size() < size.heads ||
       trace->weights_scaled_bf16.size() < size.heads ||
       trace->score_bf16.size() < size.rows)) {
    throw std::invalid_argument("full indexer trace capacity is too small");
  }
}

void storage(std::span<const std::uint16_t> x,
             std::span<const std::uint16_t> qr, FullIndexerHistory history,
             const FullIndexerParams& params,
             const FullIndexerWorkspace& work, std::span<std::int32_t> out,
             const Trace* trace, const Counts& size) {
  const std::array<ReadBytes, 7> reads{
      std::as_bytes(x), std::as_bytes(qr),
      std::as_bytes(params.weights_proj_bf16),
      std::as_bytes(params.wq_b.w_codes), std::as_bytes(params.wq_b.scale_b),
      std::as_bytes(history.packed), std::as_bytes(history.scales)};

  std::array<ReadBytes, 14> work_prefixes{};
  std::size_t work_count = 0;
  const bool active = size.rows != 0;
  if (active) {
    work_prefixes[work_count++] = std::as_writable_bytes(
        work.q_projection.input_codes.first(size.q_rank));
    work_prefixes[work_count++] = std::as_writable_bytes(
        work.q_projection.input_scales.first(size.q_rank / kGroup));
    work_prefixes[work_count++] = std::as_writable_bytes(
        work.weights_projection.accumulator_bits.first(size.heads));
    work_prefixes[work_count++] = std::as_writable_bytes(
        work.q_rope.rotated_bits.first(df::core::kRopeDim));
    work_prefixes[work_count++] =
        std::as_writable_bytes(work.q_projected_bf16.first(size.q_count));
    work_prefixes[work_count++] =
        std::as_writable_bytes(work.q_rotated_bf16.first(size.q_count));
    work_prefixes[work_count++] =
        std::as_writable_bytes(work.q_reconstructed_bf16.first(size.q_count));
    work_prefixes[work_count++] =
        std::as_writable_bytes(work.q_packed.first(size.q_packed_count));
    work_prefixes[work_count++] =
        std::as_writable_bytes(work.q_scales.first(size.q_scale_count));
    work_prefixes[work_count++] = std::as_writable_bytes(
        work.weights_projected_bf16.first(size.heads));
    work_prefixes[work_count++] =
        std::as_writable_bytes(work.weights_scaled_bf16.first(size.heads));
    work_prefixes[work_count++] =
        std::as_writable_bytes(work.k_row_bf16.first(size.index_head_dim));
    work_prefixes[work_count++] =
        std::as_writable_bytes(work.score_bf16.first(size.rows));
    work_prefixes[work_count++] =
        std::as_writable_bytes(work.selected.first(size.emitted));
  }

  std::array<ReadBytes, 8> fulls{};
  std::array<ReadBytes, 8> prefixes{};
  std::size_t output_count = 0;
  const auto add_output = [&](auto values, std::size_t used) {
    fulls[output_count] = std::as_writable_bytes(values);
    prefixes[output_count++] = std::as_writable_bytes(values.first(used));
  };
  add_output(out, active ? size.emitted : 0);
  if (trace != nullptr) {
    add_output(trace->q_projected_bf16, active ? size.q_count : 0);
    add_output(trace->q_rotated_bf16, active ? size.q_count : 0);
    add_output(trace->q_packed, active ? size.q_packed_count : 0);
    add_output(trace->q_scales, active ? size.q_scale_count : 0);
    add_output(trace->weights_projected_bf16, active ? size.heads : 0);
    add_output(trace->weights_scaled_bf16, active ? size.heads : 0);
    add_output(trace->score_bf16, active ? size.rows : 0);
  }

  for (std::size_t i = 0; i < work_count; ++i) {
    for (const ReadBytes read : reads) {
      disjoint(work_prefixes[i], read);
    }
    for (std::size_t j = 0; j < i; ++j) {
      disjoint(work_prefixes[j], work_prefixes[i]);
    }
    for (std::size_t j = 0; j < output_count; ++j) {
      disjoint(work_prefixes[i], fulls[j]);
    }
  }
  for (std::size_t i = 0; i < output_count; ++i) {
    for (const ReadBytes read : reads) {
      disjoint(prefixes[i], read);
    }
    for (std::size_t j = 0; j < i; ++j) {
      disjoint(fulls[j], fulls[i]);
    }
  }
}

void contents(std::span<const std::uint16_t> x,
              std::span<const std::uint16_t> qr, FullIndexerHistory history,
              const FullIndexerParams& params, const Counts& size) {
  require_finite_bf16(x, "full indexer x is nonfinite");
  df::quant::detail::validate_fp8_linear_contents(qr, params.wq_b);
  require_finite_bf16(params.weights_proj_bf16,
                      "full indexer weights are nonfinite");

  std::array<std::uint16_t, kPrivateRowCapacity> row{};
  const std::size_t data_shape_values[1] = {size.packed_stride};
  const std::size_t scale_shape_values[1] = {size.scale_stride};
  const std::span<const std::size_t> data_shape(data_shape_values, 1);
  const std::span<const std::size_t> scale_shape(scale_shape_values, 1);
  for (std::size_t index = 0; index < size.rows; ++index) {
    const auto row_out =
        std::span<std::uint16_t>(row).first(size.index_head_dim);
    df::quant::dequantize_index_k(
        history.packed.subspan(index * size.packed_stride,
                               size.packed_stride),
        data_shape,
        history.scales.subspan(index * size.scale_stride, size.scale_stride),
        scale_shape, row_out);
    require_finite_bf16(row_out, "full indexer history row is nonfinite");
  }
}

std::uint16_t score_row(std::span<const std::uint16_t> q,
                        std::span<const std::uint16_t> k,
                        std::span<const std::uint16_t> weights,
                        std::size_t heads, std::size_t head_dim) {
  std::uint32_t head_sum = 0;
  for (std::size_t head = 0; head < heads; ++head) {
    std::uint32_t dot = 0;
    const std::size_t base = head * head_dim;
    for (std::size_t channel = 0; channel < head_dim; ++channel) {
      const std::uint32_t product = df::quant::detail::multiply_fp32(
          static_cast<std::uint32_t>(q[base + channel]) << 16,
          static_cast<std::uint32_t>(k[channel]) << 16);
      require_finite_fp32(product, "full indexer dot product is nonfinite");
      dot = df::quant::detail::add_fp32(dot, product);
      require_finite_fp32(dot, "full indexer dot accumulator is nonfinite");
    }
    const std::uint16_t dot_bf16 = df::quant::detail::bf16_rne(dot);
    require_finite_bf16(dot_bf16, "full indexer dot is nonfinite");
    const std::uint16_t relu_bf16 =
        ((dot_bf16 & 0x8000u) != 0 || (dot_bf16 & 0x7FFFu) == 0)
            ? static_cast<std::uint16_t>(0)
            : dot_bf16;
    const std::uint32_t weighted = df::quant::detail::multiply_fp32(
        static_cast<std::uint32_t>(relu_bf16) << 16,
        static_cast<std::uint32_t>(weights[head]) << 16);
    require_finite_fp32(weighted,
                        "full indexer weighted product is nonfinite");
    const std::uint16_t weighted_bf16 =
        df::quant::detail::bf16_rne(weighted);
    require_finite_bf16(weighted_bf16,
                        "full indexer weighted score is nonfinite");
    head_sum = df::quant::detail::add_fp32(
        head_sum, static_cast<std::uint32_t>(weighted_bf16) << 16);
    require_finite_fp32(head_sum, "full indexer head sum is nonfinite");
  }
  const std::uint16_t score = df::quant::detail::bf16_rne(head_sum);
  require_finite_bf16(score, "full indexer score is nonfinite");
  return score;
}

std::int32_t score_number(std::uint16_t bits) noexcept {
  const std::int32_t magnitude =
      static_cast<std::int32_t>(bits & 0x7FFFu);
  return (bits & 0x8000u) != 0 ? -magnitude : magnitude;
}

void select(std::span<const std::uint16_t> scores,
            std::span<std::int32_t> selected) {
  const auto better = [&](std::int32_t left, std::int32_t right) {
    const std::int32_t left_value =
        score_number(scores[static_cast<std::size_t>(left)]);
    const std::int32_t right_value =
        score_number(scores[static_cast<std::size_t>(right)]);
    return left_value > right_value ||
           (left_value == right_value && left < right);
  };
  const auto worse = [&](std::int32_t left, std::int32_t right) {
    return better(right, left);
  };

  const std::size_t capacity = selected.size();
  std::size_t size = 0;
  for (std::size_t index = 0; index < scores.size(); ++index) {
    const auto slot = static_cast<std::int32_t>(index);
    if (size < capacity) {
      selected[size] = slot;
      std::size_t child = size++;
      while (child != 0) {
        const std::size_t parent = (child - 1) / 2;
        if (!worse(selected[child], selected[parent])) {
          break;
        }
        std::swap(selected[child], selected[parent]);
        child = parent;
      }
    } else if (better(slot, selected[0])) {
      selected[0] = slot;
      std::size_t parent = 0;
      for (;;) {
        const std::size_t left = parent * 2 + 1;
        if (left >= size) {
          break;
        }
        std::size_t child = left;
        const std::size_t right = left + 1;
        if (right < size && worse(selected[right], selected[left])) {
          child = right;
        }
        if (!worse(selected[child], selected[parent])) {
          break;
        }
        std::swap(selected[parent], selected[child]);
        parent = child;
      }
    }
  }

  for (std::size_t i = 1; i < size; ++i) {
    const std::int32_t value = selected[i];
    std::size_t position = i;
    while (position != 0 && selected[position - 1] > value) {
      selected[position] = selected[position - 1];
      --position;
    }
    selected[position] = value;
  }
}

std::size_t evaluate(std::span<const std::uint16_t> x,
                     std::span<const std::uint16_t> qr, std::uint32_t position,
                     FullIndexerHistory history, FullIndexerParams params,
                     FullIndexerWorkspace work, std::span<std::int32_t> out,
                     const Trace* trace, Dims shape, unsigned max_precision) {
  const Trace trace_snapshot = trace != nullptr ? *trace : Trace{};
  const Trace* observation = trace != nullptr ? &trace_snapshot : nullptr;
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "full indexer certification budget is outside [1,12288]");
  }
  const Counts size = counts(shape, position);
  metadata(x, qr, history, params, work, out, observation, size);
  storage(x, qr, history, params, work, out, observation, size);
  contents(x, qr, history, params, size);
  if (size.rows == 0) {
    return 0;
  }

  const auto q_codes =
      work.q_projection.input_codes.first(size.q_rank);
  const auto q_work_scales =
      work.q_projection.input_scales.first(size.q_rank / kGroup);
  const auto projected =
      work.q_projected_bf16.first(size.q_count);
  df::quant::fp8_linear(qr, params.wq_b,
                        df::quant::Fp8LinearWorkspace{q_codes, q_work_scales},
                        projected);
  require_finite_bf16(projected,
                      "full indexer projected Q is nonfinite");

  const auto factors = df::core::detail::make_rope_factors(
      position, df::core::RopeProfile::kYarn, max_precision);
  const auto rotated = work.q_rotated_bf16.first(size.q_count);
  const auto reconstructed =
      work.q_reconstructed_bf16.first(size.q_count);
  const auto packed = work.q_packed.first(size.q_packed_count);
  const auto scales = work.q_scales.first(size.q_scale_count);
  const auto rope_scratch =
      work.q_rope.rotated_bits.first(df::core::kRopeDim);
  const std::span<const std::uint16_t> projected_view = projected;
  const std::span<const std::uint16_t> rotated_view = rotated;
  const std::size_t data_shape_values[1] = {size.packed_stride};
  const std::size_t scale_shape_values[1] = {size.scale_stride};
  const std::span<const std::size_t> data_shape(data_shape_values, 1);
  const std::span<const std::size_t> scale_shape(scale_shape_values, 1);
  for (std::size_t head = 0; head < size.heads; ++head) {
    const std::size_t base = head * size.index_head_dim;
    const auto head_packed =
        packed.subspan(head * size.packed_stride, size.packed_stride);
    const auto head_scales =
        scales.subspan(head * size.scale_stride, size.scale_stride);
    df::core::detail::rotate_rope_row(
        projected_view.subspan(base, size.index_head_dim), factors,
        rope_scratch, rotated.subspan(base, size.index_head_dim));
    require_finite_bf16(rotated_view.subspan(base, size.index_head_dim),
                        "full indexer rotated Q is nonfinite");
    df::quant::fp4_act_quant(
        rotated_view.subspan(base, size.index_head_dim),
        df::quant::Fp4QuantProfile::kIndexQk, head_packed, head_scales);
    df::quant::dequantize_index_k(
        head_packed, data_shape, head_scales, scale_shape,
        reconstructed.subspan(base, size.index_head_dim));
    require_finite_bf16(
        std::span<const std::uint16_t>(reconstructed).subspan(
            base, size.index_head_dim),
        "full indexer reconstructed Q is nonfinite");
  }

  const auto accumulators =
      work.weights_projection.accumulator_bits.first(size.heads);
  const auto weights_projected =
      work.weights_projected_bf16.first(size.heads);
  df::core::bf16_grouped_linear(
      x,
      df::core::Bf16GroupedMatrix{1, size.heads, size.dim,
                                  params.weights_proj_bf16},
      df::core::Bf16GroupedLinearWorkspace{accumulators}, weights_projected);
  require_finite_bf16(weights_projected,
                      "full indexer projected weights are nonfinite");
  const auto weights_scaled =
      work.weights_scaled_bf16.first(size.heads);
  for (std::size_t head = 0; head < size.heads; ++head) {
    const std::uint32_t product = df::quant::detail::multiply_fp32(
        static_cast<std::uint32_t>(weights_projected[head]) << 16,
        kMixingScale);
    require_finite_fp32(product,
                        "full indexer mixing product is nonfinite");
    const std::uint16_t scaled = df::quant::detail::bf16_rne(product);
    require_finite_bf16(scaled, "full indexer scaled weight is nonfinite");
    weights_scaled[head] = scaled;
  }

  const auto k_row = work.k_row_bf16.first(size.index_head_dim);
  const auto scores = work.score_bf16.first(size.rows);
  const std::span<const std::uint16_t> reconstructed_view = reconstructed;
  const std::span<const std::uint16_t> weights_view = weights_scaled;
  for (std::size_t row = 0; row < size.rows; ++row) {
    df::quant::dequantize_index_k(
        history.packed.subspan(row * size.packed_stride,
                               size.packed_stride),
        data_shape,
        history.scales.subspan(row * size.scale_stride, size.scale_stride),
        scale_shape, k_row);
    require_finite_bf16(k_row,
                        "full indexer history row is nonfinite");
    scores[row] = score_row(reconstructed_view, k_row, weights_view,
                            size.heads, size.index_head_dim);
  }

  const auto selected = work.selected.first(size.emitted);
  select(scores, selected);
  std::copy(selected.begin(), selected.end(), out.begin());
  if (observation != nullptr) {
    std::copy(projected.begin(), projected.end(),
              observation->q_projected_bf16.begin());
    std::copy(rotated.begin(), rotated.end(),
              observation->q_rotated_bf16.begin());
    std::copy(packed.begin(), packed.end(),
              observation->q_packed.begin());
    std::copy(scales.begin(), scales.end(),
              observation->q_scales.begin());
    std::copy(weights_projected.begin(), weights_projected.end(),
              observation->weights_projected_bf16.begin());
    std::copy(weights_scaled.begin(), weights_scaled.end(),
              observation->weights_scaled_bf16.begin());
    std::copy(scores.begin(), scores.end(),
              observation->score_bf16.begin());
  }
  return size.emitted;
}

}  // namespace

namespace detail {

std::size_t evaluate_full_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    FullIndexerWorkspace work, std::span<std::int32_t> out,
    const FullIndexerTrace* trace, FullIndexerShape shape,
    unsigned max_precision) {
  return evaluate(x_bf16, qr_bf16, position, history, params, work, out, trace,
                  shape, max_precision);
}

std::size_t trace_full_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    FullIndexerWorkspace work, std::span<std::int32_t> out,
    FullIndexerTrace trace, FullIndexerShape shape, unsigned max_precision) {
  return evaluate(x_bf16, qr_bf16, position, history, params, work, out, &trace,
                  shape, max_precision);
}

}  // namespace detail

std::size_t full_indexer(std::span<const std::uint16_t> x_bf16,
                         std::span<const std::uint16_t> qr_bf16,
                         std::uint32_t position, FullIndexerHistory history,
                         FullIndexerParams params, FullIndexerWorkspace work,
                         std::span<std::int32_t> out) {
  return detail::evaluate_full_indexer(x_bf16, qr_bf16, position, history,
                                       params, work, out);
}

}  // namespace df::attn
