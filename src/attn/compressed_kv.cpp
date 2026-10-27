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
              const Trace* trace, const Counts& size) {
  exact(latent, size.head);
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

void disjoint(ReadBytes left, ReadBytes right) {
  const auto a = reinterpret_cast<std::uintptr_t>(left.data());
  const auto b = reinterpret_cast<std::uintptr_t>(right.data());
  if (!left.empty() && !right.empty() && a < b + right.size() && b < a + left.size()) {
    throw std::invalid_argument("compressed KV storage ranges overlap");
  }
}

void storage(std::span<const std::uint16_t> latent,
             const CompressedKvParams& params,
             const CompressedKvWorkspace& work, CompressedKvRows out,
             const Trace* trace, const Counts& size) {
  const std::array reads{std::as_bytes(latent), std::as_bytes(params.wk_weight_bf16),
                         std::as_bytes(params.k_norm_weight_bf16)};
  const auto staged = row_prefixes(work.staged, size);
  const std::array scratch{
      std::as_writable_bytes(work.wk.accumulator_bits.first(size.index)),
      std::as_writable_bytes(work.k_norm.normalized_bits.first(size.index)),
      std::as_writable_bytes(work.k_norm.weighted_bits.first(size.index)),
      std::as_writable_bytes(work.index_rope.rotated_bits.first(df::core::kRopeDim)),
      std::as_writable_bytes(work.main_rope.rotated_bits.first(df::core::kRopeDim)),
      std::as_writable_bytes(work.index_projected_bf16.first(size.index)),
      std::as_writable_bytes(work.index_normalized_bf16.first(size.index)),
      std::as_writable_bytes(work.index_rotated_bf16.first(size.index)),
      std::as_writable_bytes(work.main_rotated_bf16.first(size.head)),
      std::as_writable_bytes(staged.main_packed),
      std::as_writable_bytes(staged.main_scales),
      std::as_writable_bytes(staged.index_packed),
      std::as_writable_bytes(staged.index_scales)};
  std::array<WriteBytes, 8> fulls{}, prefixes{};
  std::size_t output_count = 0;
  const auto add = [&](auto values, std::size_t used) {
    fulls[output_count] = std::as_writable_bytes(values);
    prefixes[output_count++] = std::as_writable_bytes(values.first(used));
  };
  add(out.main_packed, size.head / 2);
  add(out.main_scales, size.head / 16);
  add(out.index_packed, size.index / 2);
  add(out.index_scales, size.index / 32);
  if (trace != nullptr) {
    add(trace->index_projected_bf16, size.index);
    add(trace->index_normalized_bf16, size.index);
    add(trace->index_rotated_bf16, size.index);
    add(trace->main_rotated_bf16, size.head);
  }
  for (std::size_t i = 0; i < scratch.size(); ++i) {
    for (auto read : reads) disjoint(scratch[i], read);
    for (std::size_t j = 0; j < i; ++j) disjoint(scratch[i], scratch[j]);
    for (std::size_t j = 0; j < output_count; ++j) disjoint(scratch[i], fulls[j]);
  }
  for (std::size_t i = 0; i < output_count; ++i) {
    for (auto read : reads) disjoint(prefixes[i], read);
    for (std::size_t j = 0; j < i; ++j) disjoint(fulls[i], fulls[j]);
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

CompressedKvLocation evaluate(
    std::span<const std::uint16_t> latent, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out,
    const Trace* trace, Shape shape, unsigned max_precision) {
  const Trace trace_snapshot = trace != nullptr ? *trace : Trace{};
  const Trace* observation = trace != nullptr ? &trace_snapshot : nullptr;
  const Counts size = counts(shape);
  if (position >= kCompressedKvContext || position % 2 != 1) {
    throw std::invalid_argument("compressed KV position must complete a ratio-2 group");
  }
  if (max_precision == 0 || max_precision > 12288) {
    throw std::invalid_argument("compressed KV certification budget is outside [1,12288]");
  }
  metadata(latent, params, work, out, observation, size);
  storage(latent, params, work, out, observation, size);
  finite(latent);
  finite(params.wk_weight_bf16);
  finite(params.k_norm_weight_bf16);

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

}  // namespace detail

CompressedKvLocation compressed_kv(
    std::span<const std::uint16_t> latent_bf16, std::uint32_t position,
    CompressedKvParams params, CompressedKvWorkspace work, CompressedKvRows out) {
  return detail::evaluate_compressed_kv(latent_bf16, position, params, work, out);
}

}  // namespace df::attn
