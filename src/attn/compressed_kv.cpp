#include "df/attn/compressed_kv.h"

#include "compressed_kv_detail.h"
#include "../core/rope_detail.h"
#include "df/quant/fp4_act_quant.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace df::attn {
namespace {

using ReadBytes = std::span<const std::byte>;
using WriteBytes = std::span<std::byte>;
using Shape = detail::CompressedKvShape;
using Trace = detail::CompressedKvTrace;

struct Counts {
  std::size_t head, index, weight;
};

std::size_t product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("compressed KV count overflows size_t");
  }
  return left * right;
}

Counts counts(Shape shape) {
  if (shape.head_dim < df::core::kRopeDim || shape.head_dim % 16 != 0 ||
      shape.index_head_dim < df::core::kRopeDim ||
      shape.index_head_dim % 32 != 0 ||
      shape.index_head_dim > (std::size_t{1} << 24)) {
    throw std::invalid_argument("compressed KV shape is outside the component domain");
  }
  const auto weight = product(shape.head_dim, shape.index_head_dim);
  (void)product(weight, sizeof(std::uint16_t));
  return {shape.head_dim, shape.index_head_dim, weight};
}

template <class T>
void check_range(std::span<T> values) {
  df::core::detail::check_rope_range(
      reinterpret_cast<std::uintptr_t>(values.data()), values.size(), sizeof(T));
}

template <class T>
void exact(std::span<T> values, std::size_t count) {
  check_range(values);
  if (values.size() != count) {
    throw std::invalid_argument("compressed KV input length differs from its shape");
  }
}

template <class T>
void capacity(std::span<T> values, std::size_t count) {
  check_range(values);
  if (values.size() < count) {
    throw std::invalid_argument("compressed KV output, workspace or trace capacity is too small");
  }
}

void check_rows(CompressedKvRows rows, const Counts& size) {
  capacity(rows.main_packed, size.head / 2);
  capacity(rows.main_scales, size.head / 16);
  capacity(rows.index_packed, size.index / 2);
  capacity(rows.index_scales, size.index / 32);
}

CompressedKvRows row_prefixes(CompressedKvRows rows, const Counts& size) {
  return {rows.main_packed.first(size.head / 2),
          rows.main_scales.first(size.head / 16),
          rows.index_packed.first(size.index / 2),
          rows.index_scales.first(size.index / 32)};
}

void metadata(std::span<const std::uint16_t> latent,
              const CompressedKvParams& params,
              const CompressedKvWorkspace& work, CompressedKvRows out,
              const Trace* trace, const Counts& size, bool latent_ready) {
  if (latent_ready) {
    exact(latent, size.head);
  } else {
    (void)check_range(latent);
  }
  exact(params.wk_weight_bf16, size.weight);
  exact(params.k_norm_weight_bf16, size.index);
  capacity(work.wk.accumulator_bits, size.index);
  capacity(work.k_norm.normalized_bits, size.index);
  capacity(work.k_norm.weighted_bits, size.index);
  capacity(work.index_rope.rotated_bits, df::core::kRopeDim);
  capacity(work.main_rope.rotated_bits, df::core::kRopeDim);
  capacity(work.index_projected_bf16, size.index);
  capacity(work.index_normalized_bf16, size.index);
  capacity(work.index_rotated_bf16, size.index);
  capacity(work.main_rotated_bf16, size.head);
  check_rows(work.staged, size);
  check_rows(out, size);
  if (trace != nullptr) {
    capacity(trace->index_projected_bf16, size.index);
    capacity(trace->index_normalized_bf16, size.index);
    capacity(trace->index_rotated_bf16, size.index);
    capacity(trace->main_rotated_bf16, size.head);
  }
}

void register_storage(std::span<const std::uint16_t> latent,
                      const CompressedKvParams& params,
                      const CompressedKvWorkspace& work, CompressedKvRows out,
                      const Trace* trace, const Counts& size,
                      detail::RangeCollector& ranges,
                      bool outputs_are_workspace, bool latent_ready,
                      bool latent_is_external) {
  constexpr const char* kOverlap = "compressed KV storage ranges overlap";
  ranges.add_read(params.wk_weight_bf16, kOverlap);
  ranges.add_read(params.k_norm_weight_bf16, kOverlap);
  if (latent_ready && latent_is_external) {
    ranges.add_read(latent, kOverlap);
  }

  if (!latent_ready) {
    return;
  }
  ranges.add_write(work.wk.accumulator_bits, size.index, kOverlap);
  ranges.add_write(work.k_norm.normalized_bits, size.index, kOverlap);
  ranges.add_write(work.k_norm.weighted_bits, size.index, kOverlap);
  ranges.add_write(work.index_rope.rotated_bits, df::core::kRopeDim, kOverlap);
  ranges.add_write(work.main_rope.rotated_bits, df::core::kRopeDim, kOverlap);
  ranges.add_write(work.index_projected_bf16, size.index, kOverlap);
  ranges.add_write(work.index_normalized_bf16, size.index, kOverlap);
  ranges.add_write(work.index_rotated_bf16, size.index, kOverlap);
  ranges.add_write(work.main_rotated_bf16, size.head, kOverlap);
  ranges.add_write(work.staged.main_packed, size.head / 2, kOverlap);
  ranges.add_write(work.staged.main_scales, size.head / 16, kOverlap);
  ranges.add_write(work.staged.index_packed, size.index / 2, kOverlap);
  ranges.add_write(work.staged.index_scales, size.index / 32, kOverlap);

  ranges.add_output(out.main_packed, size.head / 2, outputs_are_workspace,
                    kOverlap);
  ranges.add_output(out.main_scales, size.head / 16, outputs_are_workspace,
                    kOverlap);
  ranges.add_output(out.index_packed, size.index / 2, outputs_are_workspace,
                    kOverlap);
  ranges.add_output(out.index_scales, size.index / 32, outputs_are_workspace,
                    kOverlap);
  if (trace != nullptr) {
    ranges.add_observation(trace->index_projected_bf16, size.index, kOverlap);
    ranges.add_observation(trace->index_normalized_bf16, size.index, kOverlap);
    ranges.add_observation(trace->index_rotated_bf16, size.index, kOverlap);
    ranges.add_observation(trace->main_rotated_bf16, size.head, kOverlap);
  }
}

void finite(std::span<const std::uint16_t> values) {
  for (auto value : values) {
    if ((value & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("compressed KV material must be finite BF16");
    }
  }
}

void commit_rows(CompressedKvRows staged, CompressedKvRows out) {
  std::copy(staged.main_packed.begin(), staged.main_packed.end(), out.main_packed.begin());
  std::copy(staged.main_scales.begin(), staged.main_scales.end(), out.main_scales.begin());
  std::copy(staged.index_packed.begin(), staged.index_packed.end(), out.index_packed.begin());
  std::copy(staged.index_scales.begin(), staged.index_scales.end(), out.index_scales.begin());
}

void preflight_compressed_kv_metadata_impl(
    std::span<const std::uint16_t> latent, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const Trace* trace, Shape shape, unsigned max_precision,
    detail::RangeCollector& ranges, bool outputs_are_workspace, bool latent_ready,
    bool latent_is_external) {
  const Counts size = counts(shape);
  if (position >= kCompressedKvContext || (latent_ready && position % 2 != 1)) {
    throw std::invalid_argument(
        "compressed KV position must complete a ratio-2 group");
  }
  if (max_precision == 0 || max_precision > 12288) {
    throw std::invalid_argument(
        "compressed KV certification budget is outside [1,12288]");
  }
  metadata(latent, params, work, out, trace, size, latent_ready);
  register_storage(latent, params, work, out, trace, size, ranges,
                   outputs_are_workspace, latent_ready, latent_is_external);
}

void validate_compressed_kv_contents_impl(
    std::span<const std::uint16_t> latent, CompressedKvParams params,
    bool latent_ready) {
  if (latent_ready) {
    finite(latent);
  }
  finite(params.wk_weight_bf16);
  finite(params.k_norm_weight_bf16);
}

CompressedKvLocation run_compressed_kv_impl(
    std::span<const std::uint16_t> latent, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const Trace* trace, Shape shape, unsigned max_precision) {
  const Trace trace_snapshot = trace != nullptr ? *trace : Trace{};
  const Trace* observation = trace != nullptr ? &trace_snapshot : nullptr;
  const Counts size = counts(shape);
  finite(latent);

  const auto projected = work.index_projected_bf16.first(size.index);
  const auto normalized = work.index_normalized_bf16.first(size.index);
  const auto index_rotated = work.index_rotated_bf16.first(size.index);
  const auto main_rotated = work.main_rotated_bf16.first(size.head);
  const auto staged = row_prefixes(work.staged, size);
  df::core::bf16_grouped_linear(
      latent, {1, size.index, size.head, params.wk_weight_bf16},
      {work.wk.accumulator_bits.first(size.index)}, projected);
  df::core::rms_norm(projected, params.k_norm_weight_bf16,
                     {work.k_norm.normalized_bits.first(size.index),
                      work.k_norm.weighted_bits.first(size.index)}, normalized);
  finite(normalized);
  const std::uint32_t group_start = position - 1u;
  const auto factors = df::core::detail::make_rope_factors(
      group_start, df::core::RopeProfile::kYarn, max_precision);
  df::core::detail::rotate_rope_row(
      normalized, factors, work.index_rope.rotated_bits.first(df::core::kRopeDim),
      index_rotated);
  df::quant::fp4_act_quant(index_rotated, df::quant::Fp4QuantProfile::kIndexQk,
                           staged.index_packed, staged.index_scales);
  df::core::detail::rotate_rope_row(
      latent, factors, work.main_rope.rotated_bits.first(df::core::kRopeDim),
      main_rotated);
  df::quant::fp4_act_quant(main_rotated, df::quant::Fp4QuantProfile::kMainKv,
                           staged.main_packed, staged.main_scales);

  commit_rows(staged, out);
  if (observation != nullptr) {
    std::copy(projected.begin(), projected.end(), observation->index_projected_bf16.begin());
    std::copy(normalized.begin(), normalized.end(), observation->index_normalized_bf16.begin());
    std::copy(index_rotated.begin(), index_rotated.end(), observation->index_rotated_bf16.begin());
    std::copy(main_rotated.begin(), main_rotated.end(), observation->main_rotated_bf16.begin());
  }
  return {group_start, position / 2u};
}

CompressedKvLocation evaluate(
    std::span<const std::uint16_t> latent, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const Trace* trace, Shape shape, unsigned max_precision) {
  detail::RangeCollector ranges;
  preflight_compressed_kv_metadata_impl(latent, position, params, work, out,
                                        trace, shape, max_precision, ranges,
                                        false, true, true);
  validate_compressed_kv_contents_impl(latent, params, true);
  return run_compressed_kv_impl(latent, position, params, work, out, trace,
                                shape, max_precision);
}

}  // namespace

namespace detail {

CompressedKvLocation evaluate_compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const CompressedKvTrace* trace, CompressedKvShape shape, unsigned max_precision) {
  return evaluate(latent_bf16, position, params, work, out, trace, shape, max_precision);
}

CompressedKvLocation trace_compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    CompressedKvTrace trace, CompressedKvShape shape, unsigned max_precision) {
  return evaluate(latent_bf16, position, params, work, out, &trace, shape, max_precision);
}

void preflight_compressed_kv_metadata(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const CompressedKvTrace* trace, CompressedKvShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace, bool latent_ready, bool latent_is_external) {
  preflight_compressed_kv_metadata_impl(
      latent_bf16, position, params, work, out, trace, shape, max_precision,
      ranges, outputs_are_workspace, latent_ready, latent_is_external);
}

void validate_compressed_kv_contents(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const CompressedKvTrace* trace, CompressedKvShape shape,
    unsigned max_precision, bool latent_ready) {
  (void)position;
  (void)work;
  (void)out;
  (void)trace;
  (void)shape;
  (void)max_precision;
  validate_compressed_kv_contents_impl(latent_bf16, params, latent_ready);
}

CompressedKvLocation preflight_compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const CompressedKvTrace* trace, CompressedKvShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace, bool latent_ready, bool latent_is_external) {
  preflight_compressed_kv_metadata_impl(
      latent_bf16, position, params, work, out, trace, shape, max_precision,
      ranges, outputs_are_workspace, latent_ready, latent_is_external);
  validate_compressed_kv_contents_impl(latent_bf16, params, latent_ready);
  return {position - 1u, position / 2u};
}

CompressedKvLocation run_compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const CompressedKvTrace* trace, CompressedKvShape shape,
    unsigned max_precision) {
  return run_compressed_kv_impl(latent_bf16, position, params, work, out, trace,
                                shape, max_precision);
}

}  // namespace detail

CompressedKvLocation compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out) {
  return detail::evaluate_compressed_kv(latent_bf16, position, params, work, out);
}

}  // namespace df::attn
