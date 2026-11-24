#include "df/attn/swa_attention.h"

#include "sparse_attention_detail.h"
#include "swa_attention_detail.h"
#include "../core/attention_output_projection_detail.h"
#include "../core/attention_projection_detail.h"
#include "../core/router_fixed.h"
#include "df/quant/act_quant.h"
#include "df/quant/dequant.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

// P0042 single-token pure SWA composition. Each stage checks the encodings it
// consumes; with a trace, the observed stages land directly in the trace spans.
namespace df::attn {
namespace {

constexpr std::size_t kRopeWidth = df::core::kRopeDim;

struct Counts {
  std::size_t q_count, group_k, middle, history_rows, rows, slots;
};

Counts counts(detail::SwaAttentionShape shape, std::uint32_t position) {
  const std::size_t q_count = shape.heads * shape.head_dim;
  const std::size_t history_rows = std::min<std::size_t>(position, kSwaWindow - 1);
  return {q_count, q_count / shape.groups, shape.groups * shape.o_rank, history_rows,
          history_rows + 1, position == 0 ? std::size_t{1} : kSwaWindow};
}

[[maybe_unused]] bool holds(const detail::SwaAttentionTrace& stages,
                            const SwaAttentionWorkspace& work,
                            detail::SwaAttentionShape shape, const Counts& size) {
  return stages.projected_q_bf16.size() >= size.q_count &&
         stages.projected_kv_bf16.size() >= shape.head_dim &&
         stages.rotated_q_bf16.size() >= size.q_count &&
         stages.rotated_kv_bf16.size() >= shape.head_dim &&
         stages.kv_codes.size() >= shape.head_dim &&
         stages.kv_scales.size() >= shape.head_dim / 32 &&
         stages.window_bf16.size() >= size.rows * shape.head_dim &&
         stages.indices.size() >= size.slots &&
         stages.attention_bf16.size() >= size.q_count &&
         stages.inverse_bf16.size() >= size.q_count &&
         work.forward_rope.rotated_bits.size() >= (shape.heads + 1) * kRopeWidth &&
         work.inverse_rope.rotated_bits.size() >= shape.heads * kRopeWidth;
}

void indices(std::span<std::int32_t> values, std::uint32_t position,
             const Counts& size) {
  if (position == 0) {
    values[0] = 0;
    return;
  }
  const std::size_t leading = kSwaWindow - size.rows;
  std::fill_n(values.begin(), leading, std::int32_t{-1});
  for (std::size_t row = 0; row < size.rows; ++row) {
    values[leading + row] = static_cast<std::int32_t>(row);
  }
}

void evaluate(std::span<const std::uint16_t> input, std::uint32_t position,
              std::span<const std::uint16_t> history,
              SwaAttentionParams params, SwaAttentionWorkspace work,
              std::span<std::uint16_t> hidden_out,
              std::span<std::uint16_t> current_kv_out,
              const detail::SwaAttentionTrace* trace,
              detail::SwaAttentionShape shape, unsigned max_precision,
              bool parameters_bound = false) {
  assert(shape.heads == kAttentionHeads && shape.head_dim == kAttentionHeadDim &&
         shape.groups != 0 && (shape.heads * shape.head_dim) % shape.groups == 0);
  assert(position < df::core::kRopeContext);
  assert(max_precision == 0 || df::core::detail::fixed::valid_precision(max_precision));
  const Counts size = counts(shape, position);
  const detail::SwaAttentionTrace stages =
      trace != nullptr
          ? *trace
          : detail::SwaAttentionTrace{work.projected_q_bf16, work.projected_kv_bf16,
                                      work.rotated_q_bf16,   work.rotated_kv_bf16,
                                      work.kv_codes,         work.kv_scales,
                                      work.window_bf16,      work.indices,
                                      work.attention_bf16,   work.inverse_bf16};
  assert(input.size() == shape.d && history.size() == size.history_rows * shape.head_dim &&
         params.sink.size() == shape.heads);
  assert(holds(stages, work, shape, size) && hidden_out.size() >= shape.d &&
         current_kv_out.size() >= shape.head_dim);

  const auto projected_q = stages.projected_q_bf16.first(size.q_count);
  const auto projected_kv = stages.projected_kv_bf16.first(shape.head_dim);
  const auto rotated_q = stages.rotated_q_bf16.first(size.q_count);
  const auto rotated_kv = stages.rotated_kv_bf16.first(shape.head_dim);
  const auto codes = stages.kv_codes.first(shape.head_dim);
  const auto scales = stages.kv_scales.first(shape.head_dim / 32);
  const auto current = current_kv_out.first(shape.head_dim);
  const auto window = stages.window_bf16.first(size.rows * shape.head_dim);
  const auto selected = stages.indices.first(size.slots);
  const auto attention = stages.attention_bf16.first(size.q_count);
  const auto inverse = stages.inverse_bf16.first(size.q_count);

  df::core::detail::attention_projection_for_shape(
      input, params.projection, work.projection, projected_q, projected_kv,
      {shape.d, shape.q_rank, shape.heads, shape.head_dim}, parameters_bound);
  df::core::rope_qkv(position, df::core::RopeProfile::kBase, projected_q,
                     projected_kv, work.forward_rope, rotated_q, rotated_kv);

  df::quant::act_quant(rotated_kv, codes, scales);
  const std::array<std::size_t, 1> data_shape{shape.head_dim};
  const std::array<std::size_t, 1> scale_shape{shape.head_dim / 32};
  df::quant::dequantize_swa(codes, data_shape, scales, scale_shape, current);

  std::copy(history.begin(), history.end(), window.begin());
  std::copy(current.begin(), current.end(),
            window.begin() + size.history_rows * shape.head_dim);
  indices(selected, position, size);

  df::attn::detail::evaluate_sparse_attention(
      rotated_q, window, size.rows, selected, params.sink, work.attention, attention,
      nullptr, df::attn::detail::kModelShape, max_precision, parameters_bound);

  df::core::rope_attention_inverse(position, df::core::RopeProfile::kBase, attention,
                                   work.inverse_rope, inverse);

  df::core::detail::attention_output_projection_for_shape(
      inverse, params.output_projection, work.output_projection, hidden_out.first(shape.d),
      {shape.d, shape.groups, shape.o_rank, size.group_k}, parameters_bound);
}

}  // namespace

namespace detail {

void evaluate_swa_attention(std::span<const std::uint16_t> input,
                            std::uint32_t position,
                            std::span<const std::uint16_t> history,
                            SwaAttentionParams params, SwaAttentionWorkspace work,
                            std::span<std::uint16_t> hidden_out,
                            std::span<std::uint16_t> current_kv_out,
                            const SwaAttentionTrace* trace, SwaAttentionShape shape,
                            unsigned max_precision, bool parameters_bound) {
  evaluate(input, position, history, params, work, hidden_out, current_kv_out, trace,
           shape, max_precision, parameters_bound);
}

void trace_swa_attention(std::span<const std::uint16_t> input,
                         std::uint32_t position,
                         std::span<const std::uint16_t> history,
                         SwaAttentionParams params, SwaAttentionWorkspace work,
                         std::span<std::uint16_t> hidden_out,
                         std::span<std::uint16_t> current_kv_out,
                         SwaAttentionTrace trace, unsigned max_precision) {
  evaluate(input, position, history, params, work, hidden_out, current_kv_out, &trace,
           kSwaModelShape, max_precision);
}

}  // namespace detail

void swa_attention(std::span<const std::uint16_t> input, std::uint32_t position,
                   std::span<const std::uint16_t> history,
                   SwaAttentionParams params, SwaAttentionWorkspace work,
                   std::span<std::uint16_t> hidden_out,
                   std::span<std::uint16_t> current_kv_out) {
  detail::evaluate_swa_attention(input, position, history, params, work, hidden_out,
                                 current_kv_out, nullptr);
}

}  // namespace df::attn
