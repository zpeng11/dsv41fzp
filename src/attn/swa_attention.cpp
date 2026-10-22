#include "df/attn/swa_attention.h"

#include "sparse_attention_detail.h"
#include "swa_attention_detail.h"
#include "../core/attention_output_projection_detail.h"
#include "../core/attention_projection_detail.h"
#include "../core/bf16_grouped_linear_detail.h"
#include "../quant/detail.h"
#include "../quant/fp8_linear_detail.h"
#include "df/quant/act_quant.h"
#include "df/quant/dequant.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

// P0042 single-token pure SWA composition. Every external parameter and every
// workspace capacity is preflighted before any caller storage is written; the
// two formal outputs and the observation spans commit only after all stages.
namespace df::attn {
namespace {

constexpr std::size_t kRopeWidth = df::core::kRopeDim;
constexpr std::uint32_t kFiniteFp32 = 0x7F800000u;

std::size_t product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("SWA attention count overflows size_t");
  }
  return left * right;
}

struct Counts {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank;
  std::size_t q_count, group_k, middle;
  std::size_t history_rows, rows, slots, blocks;
};

Counts counts(detail::SwaAttentionShape shape, std::uint32_t position,
              std::size_t history_size, unsigned max_precision) {
  if (shape.heads != kAttentionHeads || shape.head_dim != kAttentionHeadDim) {
    throw std::invalid_argument("SWA attention fixes model heads and head_dim");
  }
  if (position >= df::core::kRopeContext) {
    throw std::invalid_argument("SWA attention position is outside the model context");
  }
  const std::size_t q_count = df::core::detail::check_attention_projection_shape(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim});
  if (shape.groups == 0 || q_count % shape.groups != 0) {
    throw std::invalid_argument("SWA attention groups must divide the attention width");
  }
  const std::size_t group_k = q_count / shape.groups;
  const df::core::detail::Bf16GroupedCounts grouped =
      df::core::detail::check_bf16_grouped_counts(shape.groups, shape.o_rank, group_k);
  const std::size_t middle = df::core::detail::check_attention_output_projection_shape(
      {shape.d, shape.groups, shape.o_rank, group_k});
  if (grouped.input_count != q_count || grouped.output_count != middle) {
    throw std::invalid_argument("SWA attention output projection shape is inconsistent");
  }
  bool valid_precision = max_precision == 0;
  for (unsigned precision = 192; precision <= 12288; precision *= 2) {
    valid_precision = valid_precision || precision == max_precision;
  }
  if (!valid_precision) {
    throw std::invalid_argument("SWA attention precision must be zero or 192 doubled through 12288");
  }
  const std::size_t history_rows = std::min<std::size_t>(position, kSwaWindow - 1);
  const std::size_t rows = history_rows + 1;
  const std::size_t slots = position == 0 ? 1 : kSwaWindow;
  const std::size_t blocks = slots / kAttentionBlock + (slots % kAttentionBlock != 0);
  if (history_size != product(history_rows, shape.head_dim)) {
    throw std::invalid_argument("SWA attention history length does not match the position");
  }
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups, shape.o_rank,
          q_count, group_k, middle, history_rows, rows, slots, blocks};
}

struct Range {
  std::uintptr_t begin, end;
};

template <class T>
Range range(std::span<T> values) {
  const auto begin = reinterpret_cast<std::uintptr_t>(values.data());
  detail::check_swa_attention_range(begin, values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("SWA attention nonempty span is null");
  }
  return {begin, begin + values.size() * sizeof(T)};
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required) {
  (void)range(values);
  if (values.size() < required) {
    throw std::invalid_argument("SWA attention workspace or trace capacity is too small");
  }
}

void require_capacity_metadata(const Counts& size,
                               const SwaAttentionWorkspace& work) {
  require_capacity(work.projected_q_bf16, size.q_count);
  require_capacity(work.projected_kv_bf16, size.head_dim);
  require_capacity(work.forward_rope.rotated_bits,
                   product(size.heads + 1, kRopeWidth));
  require_capacity(work.inverse_rope.rotated_bits, product(size.heads, kRopeWidth));
  require_capacity(work.rotated_q_bf16, size.q_count);
  require_capacity(work.rotated_kv_bf16, size.head_dim);
  require_capacity(work.kv_codes, size.head_dim);
  require_capacity(work.kv_scales, size.head_dim / 32);
  require_capacity(work.current_kv_bf16, size.head_dim);
  require_capacity(work.window_bf16, product(size.rows, size.head_dim));
  require_capacity(work.indices, size.slots);
  require_capacity(work.attention_bf16, size.q_count);
  require_capacity(work.inverse_bf16, size.q_count);
  require_capacity(work.hidden_bf16, size.d);

  const auto& projection = work.projection;
  require_capacity(projection.q_a_linear.input_codes, size.d);
  require_capacity(projection.q_a_linear.input_scales, size.d / 32);
  require_capacity(projection.q_b_linear.input_codes, size.q_rank);
  require_capacity(projection.q_b_linear.input_scales, size.q_rank / 32);
  require_capacity(projection.kv_linear.input_codes, size.d);
  require_capacity(projection.kv_linear.input_scales, size.d / 32);
  require_capacity(projection.q_norm.normalized_bits, size.q_rank);
  require_capacity(projection.q_norm.weighted_bits, size.q_rank);
  require_capacity(projection.kv_norm.normalized_bits, size.head_dim);
  require_capacity(projection.kv_norm.weighted_bits, size.head_dim);
  require_capacity(projection.q_a_bf16, size.q_rank);
  require_capacity(projection.qr_bf16, size.q_rank);
  require_capacity(projection.kv_projected_bf16, size.head_dim);
  require_capacity(projection.q_bf16, size.q_count);
  require_capacity(projection.kv_bf16, size.head_dim);

  const std::size_t slot_values = product(size.heads, size.slots);
  const std::size_t block_values = product(size.heads, size.blocks);
  const std::size_t output = product(size.heads, size.head_dim);
  require_capacity(work.attention.score_bits, slot_values);
  require_capacity(work.attention.exp_bits, slot_values);
  require_capacity(work.attention.weight_bf16, slot_values);
  require_capacity(work.attention.max_bits, block_values);
  require_capacity(work.attention.rescale_bits, block_values);
  require_capacity(work.attention.block_sum_bits, block_values);
  require_capacity(work.attention.running_sum_bits, block_values);
  require_capacity(work.attention.numerator_bits, output);
  require_capacity(work.attention.normalized_bits, output);
  require_capacity(work.attention.sink_exp_bits, size.heads);
  require_capacity(work.attention.normalizer_bits, size.heads);

  const auto& output_projection = work.output_projection;
  require_capacity(output_projection.wo_a.accumulator_bits, size.middle);
  require_capacity(output_projection.wo_a_bf16, size.middle);
  require_capacity(output_projection.wo_b.input_codes, size.middle);
  require_capacity(output_projection.wo_b.input_scales, size.middle / 32);
  require_capacity(output_projection.result_bf16, size.d);
}

void disjoint(Range left, Range right) {
  if (left.begin != left.end && right.begin != right.end &&
      left.begin < right.end && right.begin < left.end) {
    throw std::invalid_argument("SWA attention storage ranges overlap");
  }
}

void validate_storage(std::span<const std::uint16_t> input,
                      std::span<const std::uint16_t> history,
                      const SwaAttentionParams& params,
                      const SwaAttentionWorkspace& work,
                      std::span<std::uint16_t> hidden_out,
                      std::span<std::uint16_t> current_kv_out,
                      const detail::SwaAttentionTrace* trace,
                      const Counts& size) {
  require_capacity(hidden_out, size.d);
  require_capacity(current_kv_out, size.head_dim);
  const std::array<Range, 14> reads{
      range(input), range(history),
      range(params.projection.q_norm_weight), range(params.projection.kv_norm_weight),
      range(params.projection.wq_a.w_codes), range(params.projection.wq_a.scale_b),
      range(params.projection.wq_b.w_codes), range(params.projection.wq_b.scale_b),
      range(params.projection.wkv.w_codes), range(params.projection.wkv.scale_b),
      range(params.output_projection.wo_a.weight_bf16),
      range(params.output_projection.wo_b.w_codes),
      range(params.output_projection.wo_b.scale_b), range(params.sink)};

  const std::size_t slot_values = product(size.heads, size.slots);
  const std::size_t block_values = product(size.heads, size.blocks);
  const std::size_t width = product(size.heads, size.head_dim);
  const std::array<Range, 45> writes{
      range(work.projection.q_a_linear.input_codes.first(size.d)),
      range(work.projection.q_a_linear.input_scales.first(size.d / 32)),
      range(work.projection.q_b_linear.input_codes.first(size.q_rank)),
      range(work.projection.q_b_linear.input_scales.first(size.q_rank / 32)),
      range(work.projection.kv_linear.input_codes.first(size.d)),
      range(work.projection.kv_linear.input_scales.first(size.d / 32)),
      range(work.projection.q_norm.normalized_bits.first(size.q_rank)),
      range(work.projection.q_norm.weighted_bits.first(size.q_rank)),
      range(work.projection.kv_norm.normalized_bits.first(size.head_dim)),
      range(work.projection.kv_norm.weighted_bits.first(size.head_dim)),
      range(work.projection.q_a_bf16.first(size.q_rank)),
      range(work.projection.qr_bf16.first(size.q_rank)),
      range(work.projection.kv_projected_bf16.first(size.head_dim)),
      range(work.projection.q_bf16.first(size.q_count)),
      range(work.projection.kv_bf16.first(size.head_dim)),
      range(work.projected_q_bf16.first(size.q_count)),
      range(work.projected_kv_bf16.first(size.head_dim)),
      range(work.forward_rope.rotated_bits.first(product(size.heads + 1, kRopeWidth))),
      range(work.inverse_rope.rotated_bits.first(product(size.heads, kRopeWidth))),
      range(work.rotated_q_bf16.first(size.q_count)),
      range(work.rotated_kv_bf16.first(size.head_dim)),
      range(work.kv_codes.first(size.head_dim)),
      range(work.kv_scales.first(size.head_dim / 32)),
      range(work.current_kv_bf16.first(size.head_dim)),
      range(work.window_bf16.first(product(size.rows, size.head_dim))),
      range(work.indices.first(size.slots)),
      range(work.attention.score_bits.first(slot_values)),
      range(work.attention.exp_bits.first(slot_values)),
      range(work.attention.weight_bf16.first(slot_values)),
      range(work.attention.max_bits.first(block_values)),
      range(work.attention.rescale_bits.first(block_values)),
      range(work.attention.block_sum_bits.first(block_values)),
      range(work.attention.running_sum_bits.first(block_values)),
      range(work.attention.numerator_bits.first(width)),
      range(work.attention.normalized_bits.first(width)),
      range(work.attention.sink_exp_bits.first(size.heads)),
      range(work.attention.normalizer_bits.first(size.heads)),
      range(work.attention_bf16.first(size.q_count)),
      range(work.inverse_bf16.first(size.q_count)),
      range(work.output_projection.wo_a.accumulator_bits.first(size.middle)),
      range(work.output_projection.wo_a_bf16.first(size.middle)),
      range(work.output_projection.wo_b.input_codes.first(size.middle)),
      range(work.output_projection.wo_b.input_scales.first(size.middle / 32)),
      range(work.output_projection.result_bf16.first(size.d)),
      range(work.hidden_bf16.first(size.d))};

  std::array<Range, 2> output_full{range(hidden_out), range(current_kv_out)};
  const std::array<Range, 2> output_prefix{
      range(hidden_out.first(size.d)), range(current_kv_out.first(size.head_dim))};
  std::array<Range, 10> observation_full{}, observation_prefix{};
  std::size_t observations = 0;
  if (trace != nullptr) {
    const auto add = [&](auto values, std::size_t required) {
      require_capacity(values, required);
      observation_full[observations] = range(values);
      observation_prefix[observations] = range(values.first(required));
      ++observations;
    };
    add(trace->projected_q_bf16, size.q_count);
    add(trace->projected_kv_bf16, size.head_dim);
    add(trace->rotated_q_bf16, size.q_count);
    add(trace->rotated_kv_bf16, size.head_dim);
    add(trace->kv_codes, size.head_dim);
    add(trace->kv_scales, size.head_dim / 32);
    add(trace->window_bf16, product(size.rows, size.head_dim));
    add(trace->indices, size.slots);
    add(trace->attention_bf16, size.q_count);
    add(trace->inverse_bf16, size.q_count);
  }

  for (std::size_t index = 0; index < writes.size(); ++index) {
    for (const auto read : reads) {
      disjoint(writes[index], read);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(writes[previous], writes[index]);
    }
    for (const auto output : output_full) {
      disjoint(writes[index], output);
    }
    for (std::size_t observation = 0; observation < observations; ++observation) {
      disjoint(writes[index], observation_full[observation]);
    }
  }
  for (std::size_t index = 0; index < output_full.size(); ++index) {
    for (const auto read : reads) {
      disjoint(output_prefix[index], read);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(output_full[previous], output_full[index]);
    }
    for (std::size_t observation = 0; observation < observations; ++observation) {
      disjoint(output_full[index], observation_full[observation]);
    }
  }
  for (std::size_t index = 0; index < observations; ++index) {
    for (const auto read : reads) {
      disjoint(observation_prefix[index], read);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(observation_full[previous], observation_full[index]);
    }
  }
}

void validate_metadata(std::span<const std::uint16_t> input,
                       const SwaAttentionParams& params, const Counts& size) {
  if (input.size() != size.d) {
    throw std::invalid_argument("SWA attention input length does not match the shape");
  }
  if (params.sink.size() != size.heads) {
    throw std::invalid_argument("SWA attention sink length does not match the heads");
  }
  if (params.projection.q_norm_weight.size() != size.q_rank ||
      params.projection.kv_norm_weight.size() != size.head_dim) {
    throw std::invalid_argument("SWA attention norm lengths do not match the shape");
  }
  if (params.projection.wq_a.n != size.q_rank || params.projection.wq_a.k != size.d ||
      params.projection.wq_b.n != size.q_count ||
      params.projection.wq_b.k != size.q_rank ||
      params.projection.wkv.n != size.head_dim ||
      params.projection.wkv.k != size.d) {
    throw std::invalid_argument("SWA attention projection matrices do not match the shape");
  }
  for (const auto matrix : {params.projection.wq_a, params.projection.wq_b,
                            params.projection.wkv}) {
    df::quant::detail::validate_fp8_matrix(matrix);
  }

  const auto& output = params.output_projection;
  if (output.wo_a.g != size.groups || output.wo_a.n != size.o_rank ||
      output.wo_a.k != size.group_k) {
    throw std::invalid_argument("SWA attention wo_a does not match the SWA shape");
  }
  const df::core::detail::Bf16GroupedCounts grouped =
      df::core::detail::check_bf16_grouped_counts(output.wo_a.g, output.wo_a.n,
                                                  output.wo_a.k);
  if (output.wo_a.weight_bf16.size() != grouped.weight_count) {
    throw std::invalid_argument("SWA attention wo_a payload length does not match the shape");
  }
  if (output.wo_b.n != size.d || output.wo_b.k != size.middle) {
    throw std::invalid_argument("SWA attention wo_b does not match the SWA shape");
  }
  df::quant::detail::validate_fp8_matrix(output.wo_b);
}

void require_finite_bf16(std::span<const std::uint16_t> values, const char* name) {
  for (const std::uint16_t value : values) {
    if ((value & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument(name);
    }
  }
}

void require_finite_fp32(std::span<const std::uint32_t> values, const char* name) {
  for (const std::uint32_t value : values) {
    if ((value & 0x7FFFFFFFu) >= kFiniteFp32) {
      throw std::invalid_argument(name);
    }
  }
}

void validate_contents(std::span<const std::uint16_t> input,
                       std::span<const std::uint16_t> history,
                       const SwaAttentionParams& params) {
  require_finite_bf16(input, "SWA attention requires finite input BF16");
  require_finite_bf16(history, "SWA attention requires finite history BF16");
  require_finite_bf16(params.projection.q_norm_weight,
                      "SWA attention requires finite q norm BF16");
  require_finite_bf16(params.projection.kv_norm_weight,
                      "SWA attention requires finite kv norm BF16");
  require_finite_bf16(params.output_projection.wo_a.weight_bf16,
                      "SWA attention requires finite wo_a BF16");
  for (const auto matrix : {params.projection.wq_a, params.projection.wq_b,
                            params.projection.wkv, params.output_projection.wo_b}) {
    df::quant::detail::validate_fp8_matrix_contents(matrix);
  }
  require_finite_fp32(params.sink, "SWA attention requires finite sink FP32");
}

df::core::AttentionProjectionWorkspace projection_work(
    const SwaAttentionWorkspace& work, const Counts& size) {
  const auto linear = [](df::quant::Fp8LinearWorkspace value, std::size_t codes,
                         std::size_t scales) {
    return df::quant::Fp8LinearWorkspace{value.input_codes.first(codes),
                                        value.input_scales.first(scales)};
  };
  const auto norm = [](df::core::RmsNormWorkspace value, std::size_t count) {
    return df::core::RmsNormWorkspace{value.normalized_bits.first(count),
                                     value.weighted_bits.first(count)};
  };
  return {linear(work.projection.q_a_linear, size.d, size.d / 32),
          linear(work.projection.q_b_linear, size.q_rank, size.q_rank / 32),
          linear(work.projection.kv_linear, size.d, size.d / 32),
          norm(work.projection.q_norm, size.q_rank),
          norm(work.projection.kv_norm, size.head_dim),
          work.projection.q_a_bf16.first(size.q_rank),
          work.projection.qr_bf16.first(size.q_rank),
          work.projection.kv_projected_bf16.first(size.head_dim),
          work.projection.q_bf16.first(size.q_count),
          work.projection.kv_bf16.first(size.head_dim)};
}

SparseAttentionWorkspace attention_work(const SwaAttentionWorkspace& work,
                                        const Counts& size) {
  const std::size_t slot_values = product(size.heads, size.slots);
  const std::size_t block_values = product(size.heads, size.blocks);
  const std::size_t output = product(size.heads, size.head_dim);
  return {work.attention.score_bits.first(slot_values),
          work.attention.exp_bits.first(slot_values),
          work.attention.weight_bf16.first(slot_values),
          work.attention.max_bits.first(block_values),
          work.attention.rescale_bits.first(block_values),
          work.attention.block_sum_bits.first(block_values),
          work.attention.running_sum_bits.first(block_values),
          work.attention.numerator_bits.first(output),
          work.attention.normalized_bits.first(output),
          work.attention.sink_exp_bits.first(size.heads),
          work.attention.normalizer_bits.first(size.heads)};
}

df::core::AttentionOutputProjectionWorkspace output_projection_work(
    const SwaAttentionWorkspace& work, const Counts& size) {
  return {df::core::Bf16GroupedLinearWorkspace{
              work.output_projection.wo_a.accumulator_bits.first(size.middle)},
          work.output_projection.wo_a_bf16.first(size.middle),
          df::quant::Fp8LinearWorkspace{
              work.output_projection.wo_b.input_codes.first(size.middle),
              work.output_projection.wo_b.input_scales.first(size.middle / 32)},
          work.output_projection.result_bf16.first(size.d)};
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

void commit(std::span<const std::uint16_t> hidden,
            std::span<const std::uint16_t> current,
            std::span<const std::uint16_t> projected_q,
            std::span<const std::uint16_t> projected_kv,
            std::span<const std::uint16_t> rotated_q,
            std::span<const std::uint16_t> rotated_kv,
            std::span<const std::uint8_t> codes,
            std::span<const std::uint8_t> scales,
            std::span<const std::uint16_t> window,
            std::span<const std::int32_t> selected,
            std::span<const std::uint16_t> attention,
            std::span<const std::uint16_t> inverse,
            std::span<std::uint16_t> hidden_out,
            std::span<std::uint16_t> current_kv_out,
            const detail::SwaAttentionTrace* trace, const Counts& size) {
  std::copy_n(hidden.begin(), size.d, hidden_out.begin());
  std::copy_n(current.begin(), size.head_dim, current_kv_out.begin());
  if (trace != nullptr) {
    std::copy_n(projected_q.begin(), size.q_count, trace->projected_q_bf16.begin());
    std::copy_n(projected_kv.begin(), size.head_dim, trace->projected_kv_bf16.begin());
    std::copy_n(rotated_q.begin(), size.q_count, trace->rotated_q_bf16.begin());
    std::copy_n(rotated_kv.begin(), size.head_dim, trace->rotated_kv_bf16.begin());
    std::copy_n(codes.begin(), size.head_dim, trace->kv_codes.begin());
    std::copy_n(scales.begin(), size.head_dim / 32, trace->kv_scales.begin());
    std::copy_n(window.begin(), product(size.rows, size.head_dim),
                trace->window_bf16.begin());
    std::copy_n(selected.begin(), size.slots, trace->indices.begin());
    std::copy_n(attention.begin(), size.q_count, trace->attention_bf16.begin());
    std::copy_n(inverse.begin(), size.q_count, trace->inverse_bf16.begin());
  }
}

void evaluate(std::span<const std::uint16_t> input, std::uint32_t position,
              std::span<const std::uint16_t> history,
              SwaAttentionParams params, SwaAttentionWorkspace work,
              std::span<std::uint16_t> hidden_out,
              std::span<std::uint16_t> current_kv_out,
              const detail::SwaAttentionTrace* trace,
              detail::SwaAttentionShape shape, unsigned max_precision) {
  const Counts size = counts(shape, position, history.size(), max_precision);
  validate_metadata(input, params, size);
  require_capacity_metadata(size, work);
  validate_storage(input, history, params, work, hidden_out, current_kv_out, trace, size);
  validate_contents(input, history, params);

  const auto projected_q = work.projected_q_bf16.first(size.q_count);
  const auto projected_kv = work.projected_kv_bf16.first(size.head_dim);
  const auto rotated_q = work.rotated_q_bf16.first(size.q_count);
  const auto rotated_kv = work.rotated_kv_bf16.first(size.head_dim);
  const auto codes = work.kv_codes.first(size.head_dim);
  const auto scales = work.kv_scales.first(size.head_dim / 32);
  const auto current = work.current_kv_bf16.first(size.head_dim);
  const auto window = work.window_bf16.first(product(size.rows, size.head_dim));
  const auto selected = work.indices.first(size.slots);
  const auto attention = work.attention_bf16.first(size.q_count);
  const auto inverse = work.inverse_bf16.first(size.q_count);
  const auto hidden = work.hidden_bf16.first(size.d);

  const auto projection = projection_work(work, size);
  df::core::detail::attention_projection_for_shape(
      input, params.projection, projection, projected_q, projected_kv,
      {size.d, size.q_rank, size.heads, size.head_dim});

  const auto forward_rope = df::core::RopeWorkspace{
      work.forward_rope.rotated_bits.first(product(size.heads + 1, kRopeWidth))};
  df::core::rope_qkv(position, df::core::RopeProfile::kBase, projected_q,
                     projected_kv, forward_rope, rotated_q, rotated_kv);

  df::quant::act_quant(rotated_kv, codes, scales);
  const std::array<std::size_t, 1> data_shape{size.head_dim};
  const std::array<std::size_t, 1> scale_shape{size.head_dim / 32};
  df::quant::dequantize_swa(codes, data_shape, scales, scale_shape, current);

  std::copy(history.begin(), history.end(), window.begin());
  std::copy_n(current.begin(), size.head_dim,
              window.begin() + size.history_rows * size.head_dim);
  indices(selected, position, size);

  df::attn::detail::evaluate_sparse_attention(
      rotated_q, window, size.rows, selected, params.sink, attention_work(work, size),
      attention, nullptr, df::attn::detail::kModelShape, max_precision);

  const auto inverse_rope = df::core::RopeWorkspace{
      work.inverse_rope.rotated_bits.first(product(size.heads, kRopeWidth))};
  df::core::rope_attention_inverse(position, df::core::RopeProfile::kBase, attention,
                                   inverse_rope, inverse);

  df::core::detail::attention_output_projection_for_shape(
      inverse, params.output_projection, output_projection_work(work, size), hidden,
      {size.d, size.groups, size.o_rank, size.group_k});

  commit(hidden, current, projected_q, projected_kv, rotated_q, rotated_kv, codes,
         scales, window, selected, attention, inverse, hidden_out, current_kv_out,
         trace, size);
}

}  // namespace

namespace detail {

void check_swa_attention_range(std::uintptr_t begin, std::size_t count,
                               std::size_t element_bytes) {
  if (element_bytes == 0) {
    throw std::invalid_argument("SWA attention element size must be positive");
  }
  const std::size_t bytes = product(count, element_bytes);
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
    throw std::invalid_argument("SWA attention address range overflows uintptr_t");
  }
}

void evaluate_swa_attention(std::span<const std::uint16_t> input,
                            std::uint32_t position,
                            std::span<const std::uint16_t> history,
                            SwaAttentionParams params, SwaAttentionWorkspace work,
                            std::span<std::uint16_t> hidden_out,
                            std::span<std::uint16_t> current_kv_out,
                            const SwaAttentionTrace* trace, SwaAttentionShape shape,
                            unsigned max_precision) {
  evaluate(input, position, history, params, work, hidden_out, current_kv_out, trace,
           shape, max_precision);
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
