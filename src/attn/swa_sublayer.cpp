#include "df/attn/swa_sublayer.h"

#include "../core/attention_output_projection_detail.h"
#include "../core/attention_projection_detail.h"
#include "../core/bf16_grouped_linear_detail.h"
#include "../quant/fp8_linear_detail.h"
#include "swa_attention_detail.h"
#include "swa_sublayer_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

// P0043 single-token SWA sublayer composition. The union preflight covers mHC,
// RMSNorm and every SWA parameter/workspace before any caller storage is written;
// the formal residual, current KV row, observations and next pre commit only after
// every numerical stage succeeded.
namespace df::attn {
namespace {

constexpr std::size_t kStatisticLimit = std::size_t{1} << 24;
constexpr std::size_t kRopeWidth = df::core::kRopeDim;
constexpr std::size_t kReadCount = 19;
constexpr std::size_t kWriteCount = 55;

std::size_t product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("SWA sublayer count overflows size_t");
  }
  return left * right;
}

using Counts = detail::SwaSublayerCounts;

Counts counts(detail::SwaAttentionShape shape, std::uint32_t position,
              std::size_t history_size, unsigned max_precision) {
  if (shape.heads != kAttentionHeads || shape.head_dim != kAttentionHeadDim) {
    throw std::invalid_argument("SWA sublayer fixes model heads and head_dim");
  }
  if (position >= df::core::kRopeContext) {
    throw std::invalid_argument("SWA sublayer position is outside the model context");
  }
  const std::size_t q_count = df::core::detail::check_attention_projection_shape(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim});
  if (shape.groups == 0 || q_count % shape.groups != 0) {
    throw std::invalid_argument("SWA sublayer groups must divide the attention width");
  }
  const std::size_t group_k = q_count / shape.groups;
  const df::core::detail::Bf16GroupedCounts grouped =
      df::core::detail::check_bf16_grouped_counts(shape.groups, shape.o_rank, group_k);
  const std::size_t middle = df::core::detail::check_attention_output_projection_shape(
      {shape.d, shape.groups, shape.o_rank, group_k});
  if (grouped.input_count != q_count || grouped.output_count != middle) {
    throw std::invalid_argument("SWA sublayer output projection shape is inconsistent");
  }
  if (shape.d > kStatisticLimit / df::core::kMhcCopies) {
    throw std::invalid_argument("SWA sublayer D must keep H*D at most 2**24");
  }
  bool valid_precision = max_precision == 0;
  for (unsigned precision = 192; precision <= 12288; precision *= 2) {
    valid_precision = valid_precision || precision == max_precision;
  }
  if (!valid_precision) {
    throw std::invalid_argument(
        "SWA sublayer precision must be zero or 192 doubled through 12288");
  }
  const std::size_t history_rows = std::min<std::size_t>(position, kSwaWindow - 1);
  const std::size_t rows = history_rows + 1;
  const std::size_t slots = position == 0 ? 1 : kSwaWindow;
  const std::size_t blocks = slots / kAttentionBlock + (slots % kAttentionBlock != 0);
  if (history_size != product(history_rows, shape.head_dim)) {
    throw std::invalid_argument("SWA sublayer history length does not match the position");
  }
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups, shape.o_rank,
          q_count, group_k, middle, history_rows, rows, slots, blocks,
          df::core::kMhcCopies * shape.d};
}

using Range = detail::SwaSublayerRange;

template <class T>
Range range(std::span<T> values) {
  const auto begin = reinterpret_cast<std::uintptr_t>(values.data());
  detail::check_swa_sublayer_range(begin, values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("SWA sublayer nonempty span is null");
  }
  return {begin, begin + values.size() * sizeof(T)};
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required) {
  (void)range(values);
  if (values.size() < required) {
    throw std::invalid_argument("SWA sublayer workspace or trace capacity is too small");
  }
}

void require_workspace_capacity(const Counts& size,
                                const SwaSublayerWorkspace& work,
                                const detail::SwaSublayerTrace* trace) {
  require_capacity(work.pre.collapsed_bits, size.d);
  require_capacity(work.norm.normalized_bits, size.d);
  require_capacity(work.norm.weighted_bits, size.d);
  require_capacity(work.collapsed_bf16, size.d);
  require_capacity(work.normalized_bf16, size.d);
  require_capacity(work.swa_hidden_bf16, size.d);
  require_capacity(work.current_kv_bf16, size.head_dim);
  require_capacity(work.post.expanded_bits, size.length);
  require_capacity(work.post.mixed_bits, size.length);
  require_capacity(work.post.merged_bits, size.length);

  const auto& attention = work.attention;
  require_capacity(attention.projected_q_bf16, size.q_count);
  require_capacity(attention.projected_kv_bf16, size.head_dim);
  require_capacity(attention.forward_rope.rotated_bits,
                   product(size.heads + 1, kRopeWidth));
  require_capacity(attention.inverse_rope.rotated_bits, product(size.heads, kRopeWidth));
  require_capacity(attention.rotated_q_bf16, size.q_count);
  require_capacity(attention.rotated_kv_bf16, size.head_dim);
  require_capacity(attention.kv_codes, size.head_dim);
  require_capacity(attention.kv_scales, size.head_dim / 32);
  require_capacity(attention.current_kv_bf16, size.head_dim);
  require_capacity(attention.window_bf16, product(size.rows, size.head_dim));
  require_capacity(attention.indices, size.slots);
  require_capacity(attention.attention_bf16, size.q_count);
  require_capacity(attention.inverse_bf16, size.q_count);
  require_capacity(attention.hidden_bf16, size.d);

  const auto& projection = attention.projection;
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
  require_capacity(attention.attention.score_bits, slot_values);
  require_capacity(attention.attention.exp_bits, slot_values);
  require_capacity(attention.attention.weight_bf16, slot_values);
  require_capacity(attention.attention.max_bits, block_values);
  require_capacity(attention.attention.rescale_bits, block_values);
  require_capacity(attention.attention.block_sum_bits, block_values);
  require_capacity(attention.attention.running_sum_bits, block_values);
  require_capacity(attention.attention.numerator_bits, output);
  require_capacity(attention.attention.normalized_bits, output);
  require_capacity(attention.attention.sink_exp_bits, size.heads);
  require_capacity(attention.attention.normalizer_bits, size.heads);

  const auto& output_projection = attention.output_projection;
  require_capacity(output_projection.wo_a.accumulator_bits, size.middle);
  require_capacity(output_projection.wo_a_bf16, size.middle);
  require_capacity(output_projection.wo_b.input_codes, size.middle);
  require_capacity(output_projection.wo_b.input_scales, size.middle / 32);
  require_capacity(output_projection.result_bf16, size.d);

  if (trace != nullptr) {
    require_capacity(trace->post_bits, df::core::kMhcCopies);
    require_capacity(trace->comb_bits, df::core::kMhcCopies * df::core::kMhcCopies);
    require_capacity(trace->collapsed_bf16, size.d);
    require_capacity(trace->normalized_bf16, size.d);
    require_capacity(trace->swa_hidden_bf16, size.d);
  }
}

void require_output_capacity(const Counts& size, std::span<std::uint16_t> out,
                             std::span<std::uint16_t> current_kv_out) {
  require_capacity(out, size.length);
  require_capacity(current_kv_out, size.head_dim);
}

void disjoint(Range left, Range right) {
  if (left.begin != left.end && right.begin != right.end &&
      left.begin < right.end && right.begin < left.end) {
    throw std::invalid_argument("SWA sublayer storage ranges overlap");
  }
}

void validate_metadata(std::span<const std::uint16_t> residual,
                       std::span<const std::uint32_t> incoming_pre,
                       const SwaSublayerParams& params, const Counts& size) {
  if (params.hc.dim != size.d) {
    throw std::invalid_argument("SWA sublayer hc dim must equal D");
  }
  if (residual.size() != size.length) {
    throw std::invalid_argument("SWA sublayer residual length must be H*D");
  }
  if (incoming_pre.size() != df::core::kMhcCopies) {
    throw std::invalid_argument("SWA sublayer incoming pre length must be H");
  }
  if (params.hc.scale_bits.size() != 3 ||
      params.hc.base_bits.size() != df::core::kMhcMixCount) {
    throw std::invalid_argument("SWA sublayer mHC scale or base shape is invalid");
  }
  if (params.hc.fn_bits.size() !=
      product(df::core::kMhcMixCount, size.length)) {
    throw std::invalid_argument("SWA sublayer mHC projection length must be (2+H)*H*H*D");
  }
  if (params.norm_weight.size() != size.d) {
    throw std::invalid_argument("SWA sublayer norm weight length must equal D");
  }

  const auto& attention = params.attention;
  if (attention.sink.size() != size.heads) {
    throw std::invalid_argument("SWA sublayer sink length does not match the heads");
  }
  if (attention.projection.q_norm_weight.size() != size.q_rank ||
      attention.projection.kv_norm_weight.size() != size.head_dim) {
    throw std::invalid_argument("SWA sublayer norm lengths do not match the shape");
  }
  if (attention.projection.wq_a.n != size.q_rank ||
      attention.projection.wq_a.k != size.d ||
      attention.projection.wq_b.n != size.q_count ||
      attention.projection.wq_b.k != size.q_rank ||
      attention.projection.wkv.n != size.head_dim ||
      attention.projection.wkv.k != size.d) {
    throw std::invalid_argument("SWA sublayer projection matrices do not match the shape");
  }
  for (const auto matrix : {attention.projection.wq_a, attention.projection.wq_b,
                            attention.projection.wkv}) {
    df::quant::detail::validate_fp8_matrix(matrix);
  }

  const auto& output = attention.output_projection;
  if (output.wo_a.g != size.groups || output.wo_a.n != size.o_rank ||
      output.wo_a.k != size.group_k) {
    throw std::invalid_argument("SWA sublayer wo_a does not match the shape");
  }
  const df::core::detail::Bf16GroupedCounts grouped =
      df::core::detail::check_bf16_grouped_counts(output.wo_a.g, output.wo_a.n,
                                                  output.wo_a.k);
  if (output.wo_a.weight_bf16.size() != grouped.weight_count) {
    throw std::invalid_argument("SWA sublayer wo_a payload length does not match the shape");
  }
  if (output.wo_b.n != size.d || output.wo_b.k != size.middle) {
    throw std::invalid_argument("SWA sublayer wo_b does not match the shape");
  }
  df::quant::detail::validate_fp8_matrix(output.wo_b);
}

std::array<Range, kReadCount> read_ranges(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::span<const std::uint16_t> history, const SwaSublayerParams& params) {
  return {range(residual),
          range(incoming_pre),
          range(params.hc.fn_bits),
          range(params.hc.scale_bits),
          range(params.hc.base_bits),
          range(params.norm_weight),
          range(history),
          range(params.attention.sink),
          range(params.attention.projection.q_norm_weight),
          range(params.attention.projection.kv_norm_weight),
          range(params.attention.projection.wq_a.w_codes),
          range(params.attention.projection.wq_a.scale_b),
          range(params.attention.projection.wq_b.w_codes),
          range(params.attention.projection.wq_b.scale_b),
          range(params.attention.projection.wkv.w_codes),
          range(params.attention.projection.wkv.scale_b),
          range(params.attention.output_projection.wo_a.weight_bf16),
          range(params.attention.output_projection.wo_b.w_codes),
          range(params.attention.output_projection.wo_b.scale_b)};
}

std::array<Range, kWriteCount> write_ranges(const SwaSublayerWorkspace& work,
                                            const Counts& size) {
  const std::size_t slot_values = product(size.heads, size.slots);
  const std::size_t block_values = product(size.heads, size.blocks);
  const std::size_t width = product(size.heads, size.head_dim);
  std::array<Range, kWriteCount> writes{};
  std::size_t write_count = 0;
  const auto push_write = [&](auto values) {
    if (write_count == writes.size()) {
      throw std::logic_error("SWA sublayer workspace prefix inventory overflows");
    }
    writes[write_count++] = range(values);
  };
  push_write(work.pre.collapsed_bits.first(size.d));
  push_write(work.norm.normalized_bits.first(size.d));
  push_write(work.norm.weighted_bits.first(size.d));
  push_write(work.post.expanded_bits.first(size.length));
  push_write(work.post.mixed_bits.first(size.length));
  push_write(work.post.merged_bits.first(size.length));
  push_write(work.collapsed_bf16.first(size.d));
  push_write(work.normalized_bf16.first(size.d));
  push_write(work.swa_hidden_bf16.first(size.d));
  push_write(work.current_kv_bf16.first(size.head_dim));

  const auto& attention = work.attention;
  const auto& projection = attention.projection;
  push_write(projection.q_a_linear.input_codes.first(size.d));
  push_write(projection.q_a_linear.input_scales.first(size.d / 32));
  push_write(projection.q_b_linear.input_codes.first(size.q_rank));
  push_write(projection.q_b_linear.input_scales.first(size.q_rank / 32));
  push_write(projection.kv_linear.input_codes.first(size.d));
  push_write(projection.kv_linear.input_scales.first(size.d / 32));
  push_write(projection.q_norm.normalized_bits.first(size.q_rank));
  push_write(projection.q_norm.weighted_bits.first(size.q_rank));
  push_write(projection.kv_norm.normalized_bits.first(size.head_dim));
  push_write(projection.kv_norm.weighted_bits.first(size.head_dim));
  push_write(projection.q_a_bf16.first(size.q_rank));
  push_write(projection.qr_bf16.first(size.q_rank));
  push_write(projection.kv_projected_bf16.first(size.head_dim));
  push_write(projection.q_bf16.first(size.q_count));
  push_write(projection.kv_bf16.first(size.head_dim));
  push_write(attention.projected_q_bf16.first(size.q_count));
  push_write(attention.projected_kv_bf16.first(size.head_dim));
  push_write(attention.forward_rope.rotated_bits.first(
      product(size.heads + 1, kRopeWidth)));
  push_write(attention.inverse_rope.rotated_bits.first(product(size.heads, kRopeWidth)));
  push_write(attention.rotated_q_bf16.first(size.q_count));
  push_write(attention.rotated_kv_bf16.first(size.head_dim));
  push_write(attention.kv_codes.first(size.head_dim));
  push_write(attention.kv_scales.first(size.head_dim / 32));
  push_write(attention.current_kv_bf16.first(size.head_dim));
  push_write(attention.window_bf16.first(product(size.rows, size.head_dim)));
  push_write(attention.indices.first(size.slots));
  push_write(attention.attention.score_bits.first(slot_values));
  push_write(attention.attention.exp_bits.first(slot_values));
  push_write(attention.attention.weight_bf16.first(slot_values));
  push_write(attention.attention.max_bits.first(block_values));
  push_write(attention.attention.rescale_bits.first(block_values));
  push_write(attention.attention.block_sum_bits.first(block_values));
  push_write(attention.attention.running_sum_bits.first(block_values));
  push_write(attention.attention.numerator_bits.first(width));
  push_write(attention.attention.normalized_bits.first(width));
  push_write(attention.attention.sink_exp_bits.first(size.heads));
  push_write(attention.attention.normalizer_bits.first(size.heads));
  push_write(attention.attention_bf16.first(size.q_count));
  push_write(attention.inverse_bf16.first(size.q_count));
  push_write(attention.output_projection.wo_a.accumulator_bits.first(size.middle));
  push_write(attention.output_projection.wo_a_bf16.first(size.middle));
  push_write(attention.output_projection.wo_b.input_codes.first(size.middle));
  push_write(attention.output_projection.wo_b.input_scales.first(size.middle / 32));
  push_write(attention.output_projection.result_bf16.first(size.d));
  push_write(attention.hidden_bf16.first(size.d));
  if (write_count != writes.size()) {
    throw std::logic_error("SWA sublayer workspace prefix inventory is inconsistent");
  }
  return writes;
}

void validate_storage(std::span<const std::uint16_t> residual,
                      std::span<const std::uint32_t> incoming_pre,
                      std::span<const std::uint16_t> history,
                      const SwaSublayerParams& params,
                      const SwaSublayerWorkspace& work,
                      std::span<std::uint16_t> out,
                      std::span<std::uint16_t> current_kv_out,
                      const detail::SwaSublayerTrace* trace, const Counts& size) {
  require_workspace_capacity(size, work, trace);
  require_output_capacity(size, out, current_kv_out);

  const std::array<Range, kReadCount> reads =
      read_ranges(residual, incoming_pre, history, params);
  const std::array<Range, kWriteCount> writes = write_ranges(work, size);

  const std::array<Range, 2> output_full{range(out), range(current_kv_out)};
  const std::array<Range, 2> output_prefix{range(out.first(size.length)),
                                           range(current_kv_out.first(size.head_dim))};
  std::array<Range, 5> trace_full{};
  std::array<Range, 5> trace_prefix{};
  std::size_t trace_count = 0;
  if (trace != nullptr) {
    trace_full[trace_count] = range(trace->post_bits);
    trace_prefix[trace_count++] = range(trace->post_bits.first(df::core::kMhcCopies));
    trace_full[trace_count] = range(trace->comb_bits);
    trace_prefix[trace_count++] =
        range(trace->comb_bits.first(df::core::kMhcCopies * df::core::kMhcCopies));
    trace_full[trace_count] = range(trace->collapsed_bf16);
    trace_prefix[trace_count++] = range(trace->collapsed_bf16.first(size.d));
    trace_full[trace_count] = range(trace->normalized_bf16);
    trace_prefix[trace_count++] = range(trace->normalized_bf16.first(size.d));
    trace_full[trace_count] = range(trace->swa_hidden_bf16);
    trace_prefix[trace_count++] = range(trace->swa_hidden_bf16.first(size.d));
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
    for (std::size_t observation = 0; observation < trace_count; ++observation) {
      disjoint(writes[index], trace_full[observation]);
    }
  }
  for (std::size_t index = 0; index < output_full.size(); ++index) {
    for (const auto read : reads) {
      disjoint(output_prefix[index], read);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(output_full[previous], output_full[index]);
    }
    for (std::size_t observation = 0; observation < trace_count; ++observation) {
      disjoint(output_full[index], trace_full[observation]);
    }
  }
  for (std::size_t index = 0; index < trace_count; ++index) {
    for (const auto read : reads) {
      disjoint(trace_prefix[index], read);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(trace_full[previous], trace_full[index]);
    }
  }
}

void require_finite_bf16(std::span<const std::uint16_t> values, const char* message) {
  for (const std::uint16_t value : values) {
    if ((value & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument(message);
    }
  }
}

void require_finite_fp32(std::span<const std::uint32_t> values, const char* message) {
  for (const std::uint32_t value : values) {
    if ((value & 0x7FFFFFFFu) >= 0x7F800000u) {
      throw std::invalid_argument(message);
    }
  }
}

void validate_prefix_parameter_contents(const SwaSublayerParams& params) {
  require_finite_fp32(params.hc.fn_bits, "SWA sublayer requires finite mHC projection FP32");
  require_finite_fp32(params.hc.scale_bits, "SWA sublayer requires finite mHC scale FP32");
  require_finite_fp32(params.hc.base_bits, "SWA sublayer requires finite mHC base FP32");
  require_finite_bf16(params.norm_weight, "SWA sublayer requires finite norm weight BF16");
}

void validate_suffix_parameter_contents(const SwaSublayerParams& params) {
  require_finite_bf16(params.attention.projection.q_norm_weight,
                      "SWA sublayer requires finite q norm BF16");
  require_finite_bf16(params.attention.projection.kv_norm_weight,
                      "SWA sublayer requires finite kv norm BF16");
  require_finite_bf16(params.attention.output_projection.wo_a.weight_bf16,
                      "SWA sublayer requires finite wo_a BF16");
  for (const auto matrix : {params.attention.projection.wq_a,
                            params.attention.projection.wq_b,
                            params.attention.projection.wkv,
                            params.attention.output_projection.wo_b}) {
    df::quant::detail::validate_fp8_matrix_contents(matrix);
  }
  require_finite_fp32(params.attention.sink,
                      "SWA sublayer requires finite sink FP32");
}

void validate_parameter_contents(const SwaSublayerParams& params) {
  validate_prefix_parameter_contents(params);
  validate_suffix_parameter_contents(params);
}

// The order matches the original entry so the first rejected material does not
// change when the parameter-only adapter is used by a composing caller.
void validate_contents(std::span<const std::uint16_t> residual,
                       std::span<const std::uint32_t> incoming_pre,
                       std::span<const std::uint16_t> history,
                       const SwaSublayerParams& params) {
  require_finite_bf16(residual, "SWA sublayer requires finite residual BF16");
  require_finite_fp32(incoming_pre, "SWA sublayer requires finite incoming pre FP32");
  validate_prefix_parameter_contents(params);
  require_finite_bf16(history, "SWA sublayer requires finite history BF16");
  validate_suffix_parameter_contents(params);
}

SwaAttentionWorkspace attention_work(const SwaAttentionWorkspace& work,
                                     const Counts& size) {
  return {work.projection,
          work.projected_q_bf16.first(size.q_count),
          work.projected_kv_bf16.first(size.head_dim),
          df::core::RopeWorkspace{
              work.forward_rope.rotated_bits.first(product(size.heads + 1, kRopeWidth))},
          df::core::RopeWorkspace{
              work.inverse_rope.rotated_bits.first(product(size.heads, kRopeWidth))},
          work.rotated_q_bf16.first(size.q_count),
          work.rotated_kv_bf16.first(size.head_dim),
          work.kv_codes.first(size.head_dim),
          work.kv_scales.first(size.head_dim / 32),
          work.current_kv_bf16.first(size.head_dim),
          work.window_bf16.first(product(size.rows, size.head_dim)),
          work.indices.first(size.slots),
          work.attention,
          work.attention_bf16.first(size.q_count),
          work.inverse_bf16.first(size.q_count),
          work.output_projection,
          work.hidden_bf16.first(size.d)};
}

std::array<std::uint32_t, df::core::kMhcCopies> evaluate(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, SwaSublayerParams params,
    SwaSublayerWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out,
    const detail::SwaSublayerTrace* trace, detail::SwaAttentionShape shape,
    unsigned max_precision) {
  const SwaSublayerParams params_snapshot = params;
  const SwaSublayerWorkspace work_snapshot = work;
  const detail::SwaSublayerTrace trace_snapshot =
      trace == nullptr ? detail::SwaSublayerTrace{} : *trace;
  const detail::SwaSublayerTrace* active_trace =
      trace == nullptr ? nullptr : &trace_snapshot;

  const Counts size =
      counts(shape, position, history.size(), max_precision);
  validate_metadata(residual, incoming_pre, params_snapshot, size);
  validate_storage(residual, incoming_pre, history, params_snapshot, work_snapshot,
                   out, current_kv_out, active_trace, size);
  validate_contents(residual, incoming_pre, history, params_snapshot);

  const auto collapsed = work_snapshot.collapsed_bf16.first(size.d);
  const auto normalized = work_snapshot.normalized_bf16.first(size.d);
  const auto hidden = work_snapshot.swa_hidden_bf16.first(size.d);
  const auto current = work_snapshot.current_kv_bf16.first(size.head_dim);
  const auto expanded = work_snapshot.post.expanded_bits.first(size.length);
  const auto mixed = work_snapshot.post.mixed_bits.first(size.length);
  const auto merged = work_snapshot.post.merged_bits.first(size.length);

  const df::core::HcMixes mixes =
      df::core::hc_mixes(residual, params_snapshot.hc);
  df::core::hc_pre(residual, incoming_pre,
                   df::core::HcPreWorkspace{
                       work_snapshot.pre.collapsed_bits.first(size.d)},
                   collapsed);
  df::core::rms_norm(collapsed, params_snapshot.norm_weight,
                     df::core::RmsNormWorkspace{
                         work_snapshot.norm.normalized_bits.first(size.d),
                         work_snapshot.norm.weighted_bits.first(size.d)},
                     normalized);
  detail::evaluate_swa_attention(
      normalized, position, history, params_snapshot.attention,
      attention_work(work_snapshot.attention, size), hidden, current, nullptr, shape,
      max_precision);
  df::core::hc_post(hidden, residual, mixes.post_bits, mixes.comb_bits,
                    df::core::HcPostWorkspace{expanded, mixed, merged},
                    out.first(size.length));

  std::copy_n(current.begin(), size.head_dim, current_kv_out.begin());
  if (active_trace != nullptr) {
    std::copy(mixes.post_bits.begin(), mixes.post_bits.end(),
              trace_snapshot.post_bits.begin());
    std::copy(mixes.comb_bits.begin(), mixes.comb_bits.end(),
              trace_snapshot.comb_bits.begin());
    std::copy_n(collapsed.begin(), size.d, trace_snapshot.collapsed_bf16.begin());
    std::copy_n(normalized.begin(), size.d, trace_snapshot.normalized_bf16.begin());
    std::copy_n(hidden.begin(), size.d, trace_snapshot.swa_hidden_bf16.begin());
  }
  return mixes.pre_bits;
}

}  // namespace

namespace detail {

void check_swa_sublayer_range(std::uintptr_t begin, std::size_t count,
                              std::size_t element_bytes) {
  if (element_bytes == 0) {
    throw std::invalid_argument("SWA sublayer element size must be positive");
  }
  const std::size_t bytes = product(count, element_bytes);
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
    throw std::invalid_argument("SWA sublayer address range overflows uintptr_t");
  }
}

SwaSublayerCounts validate_swa_sublayer_metadata(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, const SwaSublayerParams& params,
    SwaAttentionShape shape, unsigned max_precision) {
  const Counts size = counts(shape, position, history.size(), max_precision);
  validate_metadata(residual, incoming_pre, params, size);
  return size;
}

SwaSublayerInventory swa_sublayer_inventory(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::span<const std::uint16_t> history, const SwaSublayerParams& params,
    const SwaSublayerWorkspace& work, const SwaSublayerCounts& counts_value) {
  require_workspace_capacity(counts_value, work, nullptr);
  return SwaSublayerInventory{
      read_ranges(residual, incoming_pre, history, params),
      write_ranges(work, counts_value)};
}

void validate_swa_sublayer_storage(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::span<const std::uint16_t> history, const SwaSublayerParams& params,
    const SwaSublayerWorkspace& work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, const SwaSublayerTrace* trace,
    const SwaSublayerCounts& counts_value) {
  validate_storage(residual, incoming_pre, history, params, work, out,
                   current_kv_out, trace, counts_value);
}

void validate_swa_sublayer_contents(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::span<const std::uint16_t> history, const SwaSublayerParams& params) {
  validate_contents(residual, incoming_pre, history, params);
}

void validate_swa_sublayer_parameter_contents(const SwaSublayerParams& params) {
  validate_parameter_contents(params);
}

std::array<std::uint32_t, df::core::kMhcCopies> evaluate_swa_sublayer(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, SwaSublayerParams params,
    SwaSublayerWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, const SwaSublayerTrace* trace,
    SwaAttentionShape shape, unsigned max_precision) {
  return evaluate(residual, incoming_pre, position, history, params, work, out,
                  current_kv_out, trace, shape, max_precision);
}

std::array<std::uint32_t, df::core::kMhcCopies> trace_swa_sublayer(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, SwaSublayerParams params,
    SwaSublayerWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, SwaSublayerTrace trace,
    unsigned max_precision) {
  return evaluate(residual, incoming_pre, position, history, params, work, out,
                  current_kv_out, &trace, kSwaModelShape, max_precision);
}

}  // namespace detail

std::array<std::uint32_t, df::core::kMhcCopies> swa_sublayer(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, SwaSublayerParams params,
    SwaSublayerWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out) {
  return detail::evaluate_swa_sublayer(residual, incoming_pre, position, history,
                                       params, work, out, current_kv_out, nullptr);
}

}  // namespace df::attn
