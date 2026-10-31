#include "compressed_attention_core.h"

#include "df/attn/compressed_attention.h"
#include "../core/attention_output_projection_detail.h"
#include "../core/attention_projection_detail.h"
#include "../core/bf16_grouped_linear_detail.h"
#include "../core/rope_detail.h"
#include "../quant/detail.h"
#include "../quant/fp8_linear_detail.h"
#include "sparse_attention_detail.h"
#include "df/quant/act_quant.h"
#include "df/quant/dequant.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

// P0054 shared private composition core. The Full publish entry and the Reuse
// consumer both reach these exact ordered component calls; only the source of
// the selected slots and the position bookkeeping differ.
namespace df::attn::detail {
namespace {

constexpr std::size_t kRopeWidth = df::core::kRopeDim;
constexpr std::size_t kWindow = kCompressedAttentionWindow;
constexpr std::size_t kTopk = kCompressedAttentionTopk;
constexpr std::size_t kRatio = 2;
constexpr std::size_t kBlock = kAttentionBlock;
constexpr std::uint32_t kFiniteFp32 = 0x7F800000u;
constexpr std::uint32_t kPositiveScaleLimit = 0x7Fu;

std::uint32_t sparse_scale_bits(std::size_t head_dim) {
  switch (head_dim) {
    case 64:
      return 0x3E000000u;
    case 96:
      return 0x3DD105ECu;
    case 512:
      return 0x3D3504F3u;
    default:
      throw std::invalid_argument(
          "compressed attention head_dim has no certified sparse scale");
  }
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required,
                      const char* message) {
  (void)checked_byte_range(values, message);
  if (values.size() < required) {
    throw std::invalid_argument(message);
  }
}

df::quant::Fp8LinearWorkspace linear_work(df::quant::Fp8LinearWorkspace value,
                                          std::size_t codes,
                                          std::size_t scales) {
  return {value.input_codes.first(codes),
          value.input_scales.first(scales)};
}

df::core::RmsNormWorkspace norm_work(df::core::RmsNormWorkspace value,
                                     std::size_t count) {
  return {value.normalized_bits.first(count),
          value.weighted_bits.first(count)};
}

df::core::AttentionProjectionWorkspace projection_workspace(
    const df::core::AttentionProjectionWorkspace& work,
    const AttentionCoreCounts& size) {
  return {linear_work(work.q_a_linear, size.d, size.d / 32),
          linear_work(work.q_b_linear, size.q_rank, size.q_rank / 32),
          linear_work(work.kv_linear, size.d, size.d / 32),
          norm_work(work.q_norm, size.q_rank),
          norm_work(work.kv_norm, size.head_dim),
          work.q_a_bf16.first(size.q_rank),
          work.qr_bf16.first(size.q_rank),
          work.kv_projected_bf16.first(size.head_dim),
          work.q_bf16.first(size.q_count),
          work.kv_bf16.first(size.head_dim)};
}

SparseAttentionWorkspace attention_workspace(
    const SparseAttentionWorkspace& work, const AttentionCoreCounts& size) {
  const std::size_t slot_values = checked_product(size.heads, size.slots,
                                                  "compressed attention count overflows size_t");
  const std::size_t block_values = checked_product(size.heads, size.blocks,
                                                   "compressed attention count overflows size_t");
  const std::size_t width = checked_product(size.heads, size.head_dim,
                                            "compressed attention count overflows size_t");
  return {work.score_bits.first(slot_values),
          work.exp_bits.first(slot_values),
          work.weight_bf16.first(slot_values),
          work.max_bits.first(block_values),
          work.rescale_bits.first(block_values),
          work.block_sum_bits.first(block_values),
          work.running_sum_bits.first(block_values),
          work.numerator_bits.first(width),
          work.normalized_bits.first(width),
          work.sink_exp_bits.first(size.heads),
          work.normalizer_bits.first(size.heads)};
}

df::core::AttentionOutputProjectionWorkspace output_projection_workspace(
    const df::core::AttentionOutputProjectionWorkspace& work,
    const AttentionCoreCounts& size) {
  return {df::core::Bf16GroupedLinearWorkspace{
              work.wo_a.accumulator_bits.first(size.middle)},
          work.wo_a_bf16.first(size.middle),
          df::quant::Fp8LinearWorkspace{
              work.wo_b.input_codes.first(size.middle),
              work.wo_b.input_scales.first(size.middle / 32)},
          work.result_bf16.first(size.d)};
}

void build_indices(std::span<std::int32_t> values, std::uint32_t position,
                   const AttentionCoreCounts& size) {
  if (position == 0) {
    values[0] = 0;
  } else {
    const std::size_t leading = kWindow - size.source_rows;
    std::fill_n(values.begin(), leading, std::int32_t{-1});
    for (std::size_t row = 0; row < size.source_rows; ++row) {
      values[leading + row] = static_cast<std::int32_t>(row);
    }
  }
  for (std::size_t index = 0; index < size.selected; ++index) {
    values[size.local_slots + index] =
        static_cast<std::int32_t>(size.source_rows + index);
  }
}

}  // namespace

std::size_t checked_product(std::size_t left, std::size_t right,
                            const char* message) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument(message);
  }
  return left * right;
}

std::size_t checked_sum(std::size_t left, std::size_t right,
                        const char* message) {
  if (left > std::numeric_limits<std::size_t>::max() - right) {
    throw std::invalid_argument(message);
  }
  return left + right;
}

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message) {
  for (const std::uint16_t value : values) {
    if ((value & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument(message);
    }
  }
}

void require_finite_fp32(std::span<const std::uint32_t> values,
                         const char* message) {
  for (const std::uint32_t value : values) {
    if ((value & 0x7FFFFFFFu) >= kFiniteFp32) {
      throw std::invalid_argument(message);
    }
  }
}

AttentionCoreCounts attention_core_counts_rows(AttentionCoreShape shape,
                                               std::uint32_t position,
                                               std::size_t visible_rows) {
  if (position >= df::core::kRopeContext) {
    throw std::invalid_argument(
        "compressed attention position is outside the model context");
  }
  if (shape.head_dim < kRopeWidth) {
    throw std::invalid_argument(
        "compressed attention head_dim must preserve the rotary width");
  }
  if (shape.heads == 0 || shape.heads > kAttentionHeads) {
    throw std::invalid_argument(
        "compressed attention heads are outside the sparse attention domain");
  }

  AttentionCoreCounts size{};
  size.d = shape.d;
  size.q_rank = shape.q_rank;
  size.heads = shape.heads;
  size.head_dim = shape.head_dim;
  size.groups = shape.groups;
  size.o_rank = shape.o_rank;
  size.q_count = df::core::detail::check_attention_projection_shape(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim});
  if (shape.groups == 0 || size.q_count % shape.groups != 0) {
    throw std::invalid_argument(
        "compressed attention groups must divide the attention width");
  }
  size.group_k = size.q_count / shape.groups;
  const df::core::detail::Bf16GroupedCounts grouped =
      df::core::detail::check_bf16_grouped_counts(shape.groups, shape.o_rank,
                                                  size.group_k);
  size.middle = df::core::detail::check_attention_output_projection_shape(
      {shape.d, shape.groups, shape.o_rank, size.group_k});
  if (grouped.input_count != size.q_count || grouped.output_count != size.middle) {
    throw std::invalid_argument(
        "compressed attention output projection shape is inconsistent");
  }

  size.local_rows = std::min<std::size_t>(position, kWindow - 1);
  size.source_rows = checked_sum(
      size.local_rows, 1, "compressed attention count overflows size_t");
  size.compressed_rows = visible_rows;
  size.selected = std::min(size.compressed_rows, kTopk);
  size.local_slots = position == 0 ? 1 : kWindow;
  size.slots = checked_sum(size.local_slots, size.selected,
                           "compressed attention count overflows size_t");
  size.blocks = size.slots / kBlock + (size.slots % kBlock != 0);
  size.candidate_rows = checked_sum(size.source_rows, size.selected,
                                    "compressed attention count overflows size_t");
  size.main_packed_stride = shape.head_dim / 2;
  size.main_scale_stride = shape.head_dim / 16;
  size.scale_bits = sparse_scale_bits(shape.head_dim);

  (void)checked_product(size.local_rows, size.head_dim,
                        "compressed attention count overflows size_t");
  (void)checked_product(size.compressed_rows, size.main_packed_stride,
                        "compressed attention count overflows size_t");
  (void)checked_product(size.compressed_rows, size.main_scale_stride,
                        "compressed attention count overflows size_t");
  (void)checked_product(size.candidate_rows, size.head_dim,
                        "compressed attention count overflows size_t");
  (void)checked_product(size.heads, size.slots,
                        "compressed attention count overflows size_t");
  (void)checked_product(size.heads, size.blocks,
                        "compressed attention count overflows size_t");
  (void)checked_product(size.heads, size.head_dim,
                        "compressed attention count overflows size_t");
  return size;
}

AttentionCoreCounts attention_core_counts(AttentionCoreShape shape,
                                          std::uint32_t position) {
  return attention_core_counts_rows(
      shape, position, (static_cast<std::size_t>(position) + 1) / kRatio);
}

void require_attention_core_capacity(const AttentionCoreCounts& size,
                                     const AttentionCoreWorkspace& work) {
  const char* projection_message =
      "compressed attention projection workspace is too small";
  const auto& projection = work.projection;
  require_capacity(projection.q_a_linear.input_codes, size.d,
                   projection_message);
  require_capacity(projection.q_a_linear.input_scales, size.d / 32,
                   projection_message);
  require_capacity(projection.q_b_linear.input_codes, size.q_rank,
                   projection_message);
  require_capacity(projection.q_b_linear.input_scales, size.q_rank / 32,
                   projection_message);
  require_capacity(projection.kv_linear.input_codes, size.d, projection_message);
  require_capacity(projection.kv_linear.input_scales, size.d / 32,
                   projection_message);
  require_capacity(projection.q_norm.normalized_bits, size.q_rank,
                   projection_message);
  require_capacity(projection.q_norm.weighted_bits, size.q_rank,
                   projection_message);
  require_capacity(projection.kv_norm.normalized_bits, size.head_dim,
                   projection_message);
  require_capacity(projection.kv_norm.weighted_bits, size.head_dim,
                   projection_message);
  require_capacity(projection.q_a_bf16, size.q_rank, projection_message);
  require_capacity(projection.qr_bf16, size.q_rank, projection_message);
  require_capacity(projection.kv_projected_bf16, size.head_dim,
                   projection_message);
  require_capacity(projection.q_bf16, size.q_count, projection_message);
  require_capacity(projection.kv_bf16, size.head_dim, projection_message);

  require_capacity(work.projected_q_bf16, size.q_count,
                   "compressed attention projected Q workspace is too small");
  require_capacity(work.projected_kv_bf16, size.head_dim,
                   "compressed attention projected KV workspace is too small");
  require_capacity(work.forward_rope.rotated_bits,
                   checked_product(size.heads + 1, kRopeWidth,
                                   "compressed attention count overflows size_t"),
                   "compressed attention forward RoPE workspace is too small");
  require_capacity(work.inverse_rope.rotated_bits,
                   checked_product(size.heads, kRopeWidth,
                                   "compressed attention count overflows size_t"),
                   "compressed attention inverse RoPE workspace is too small");
  require_capacity(work.rotated_q_bf16, size.q_count,
                   "compressed attention rotated Q workspace is too small");
  require_capacity(work.rotated_kv_bf16, size.head_dim,
                   "compressed attention rotated KV workspace is too small");
  require_capacity(work.kv_codes, size.head_dim,
                   "compressed attention KV code workspace is too small");
  require_capacity(work.kv_scales, size.head_dim / 32,
                   "compressed attention KV scale workspace is too small");
  require_capacity(work.current_kv_bf16, size.head_dim,
                   "compressed attention current KV workspace is too small");
  require_capacity(work.candidates_bf16,
                   checked_product(size.candidate_rows, size.head_dim,
                                   "compressed attention count overflows size_t"),
                   "compressed attention candidate workspace is too small");
  require_capacity(work.indices, size.slots,
                   "compressed attention index workspace is too small");

  const std::size_t slot_values = checked_product(
      size.heads, size.slots, "compressed attention count overflows size_t");
  const std::size_t block_values = checked_product(
      size.heads, size.blocks, "compressed attention count overflows size_t");
  const std::size_t width = checked_product(
      size.heads, size.head_dim, "compressed attention count overflows size_t");
  const char* sparse_message =
      "compressed attention sparse workspace is too small";
  require_capacity(work.attention.score_bits, slot_values, sparse_message);
  require_capacity(work.attention.exp_bits, slot_values, sparse_message);
  require_capacity(work.attention.weight_bf16, slot_values, sparse_message);
  require_capacity(work.attention.max_bits, block_values, sparse_message);
  require_capacity(work.attention.rescale_bits, block_values, sparse_message);
  require_capacity(work.attention.block_sum_bits, block_values, sparse_message);
  require_capacity(work.attention.running_sum_bits, block_values, sparse_message);
  require_capacity(work.attention.numerator_bits, width, sparse_message);
  require_capacity(work.attention.normalized_bits, width, sparse_message);
  require_capacity(work.attention.sink_exp_bits, size.heads, sparse_message);
  require_capacity(work.attention.normalizer_bits, size.heads, sparse_message);

  require_capacity(work.attention_bf16, size.q_count,
                   "compressed attention attention workspace is too small");
  require_capacity(work.inverse_bf16, size.q_count,
                   "compressed attention inverse workspace is too small");

  const char* output_message =
      "compressed attention output workspace is too small";
  const auto& output = work.output_projection;
  require_capacity(output.wo_a.accumulator_bits, size.middle, output_message);
  require_capacity(output.wo_a_bf16, size.middle, output_message);
  require_capacity(output.wo_b.input_codes, size.middle, output_message);
  require_capacity(output.wo_b.input_scales, size.middle / 32, output_message);
  require_capacity(output.result_bf16, size.d, output_message);
  require_capacity(work.hidden_bf16, size.d,
                   "compressed attention hidden workspace is too small");
}

void validate_attention_core_metadata(
    const AttentionCoreCounts& size,
    const df::core::AttentionProjectionParams& projection,
    const df::core::AttentionOutputProjectionParams& output_projection,
    std::span<const std::uint32_t> sink) {
  if (projection.q_norm_weight.size() != size.q_rank ||
      projection.kv_norm_weight.size() != size.head_dim) {
    throw std::invalid_argument(
        "compressed attention norm lengths do not match the shape");
  }
  if (projection.wq_a.n != size.q_rank || projection.wq_a.k != size.d ||
      projection.wq_b.n != size.q_count || projection.wq_b.k != size.q_rank ||
      projection.wkv.n != size.head_dim || projection.wkv.k != size.d) {
    throw std::invalid_argument(
        "compressed attention projection matrices do not match the shape");
  }
  for (const auto matrix : {projection.wq_a, projection.wq_b, projection.wkv}) {
    df::quant::detail::validate_fp8_matrix(matrix);
  }

  const auto& output = output_projection;
  if (output.wo_a.g != size.groups || output.wo_a.n != size.o_rank ||
      output.wo_a.k != size.group_k) {
    throw std::invalid_argument(
        "compressed attention wo_a does not match the shape");
  }
  const df::core::detail::Bf16GroupedCounts grouped =
      df::core::detail::check_bf16_grouped_counts(
          output.wo_a.g, output.wo_a.n, output.wo_a.k);
  if (output.wo_a.weight_bf16.size() != grouped.weight_count) {
    throw std::invalid_argument(
        "compressed attention wo_a payload length does not match the shape");
  }
  if (output.wo_b.n != size.d || output.wo_b.k != size.middle) {
    throw std::invalid_argument(
        "compressed attention wo_b does not match the shape");
  }
  df::quant::detail::validate_fp8_matrix(output.wo_b);

  if (sink.size() != size.heads) {
    throw std::invalid_argument(
        "compressed attention sink length does not match the heads");
  }
}

void validate_attention_core_contents(
    const df::core::AttentionProjectionParams& projection,
    const df::core::AttentionOutputProjectionParams& output_projection,
    std::span<const std::uint32_t> sink) {
  require_finite_bf16(projection.q_norm_weight,
                      "compressed attention requires finite q norm BF16");
  require_finite_bf16(projection.kv_norm_weight,
                      "compressed attention requires finite kv norm BF16");
  require_finite_bf16(output_projection.wo_a.weight_bf16,
                      "compressed attention requires finite wo_a BF16");
  for (const auto matrix : {projection.wq_a, projection.wq_b, projection.wkv,
                            output_projection.wo_b}) {
    df::quant::detail::validate_fp8_matrix_contents(matrix);
  }
  require_finite_fp32(sink,
                      "compressed attention requires finite sink FP32");
}

void register_attention_core_storage(
    const AttentionCoreCounts& size, std::span<const std::uint16_t> input,
    const df::core::AttentionProjectionParams& projection,
    const df::core::AttentionOutputProjectionParams& output_projection,
    std::span<const std::uint32_t> sink, const AttentionCoreWorkspace& work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out, RangeCollector& ranges,
    bool outputs_are_workspace, const char* message) {
  ranges.add_read(input, message);
  ranges.add_read(projection.q_norm_weight, message);
  ranges.add_read(projection.kv_norm_weight, message);
  ranges.add_read(projection.wq_a.w_codes, message);
  ranges.add_read(projection.wq_a.scale_b, message);
  ranges.add_read(projection.wq_b.w_codes, message);
  ranges.add_read(projection.wq_b.scale_b, message);
  ranges.add_read(projection.wkv.w_codes, message);
  ranges.add_read(projection.wkv.scale_b, message);
  ranges.add_read(output_projection.wo_a.weight_bf16, message);
  ranges.add_read(output_projection.wo_b.w_codes, message);
  ranges.add_read(output_projection.wo_b.scale_b, message);
  ranges.add_read(sink, message);

  const std::size_t slot_values = checked_product(
      size.heads, size.slots, "compressed attention count overflows size_t");
  const std::size_t block_values = checked_product(
      size.heads, size.blocks, "compressed attention count overflows size_t");
  const std::size_t width = checked_product(
      size.heads, size.head_dim, "compressed attention count overflows size_t");
  const std::size_t candidate_values = checked_product(
      size.candidate_rows, size.head_dim,
      "compressed attention count overflows size_t");

  const auto add = [&](auto values, std::size_t used) {
    require_capacity(values, used, message);
    ranges.add(RangeCollector::kWorkspaceWrite,
               checked_byte_range(values.first(used), message), message);
  };

  const auto& p = work.projection;
  add(p.q_a_linear.input_codes, size.d);
  add(p.q_a_linear.input_scales, size.d / 32);
  add(p.q_b_linear.input_codes, size.q_rank);
  add(p.q_b_linear.input_scales, size.q_rank / 32);
  add(p.kv_linear.input_codes, size.d);
  add(p.kv_linear.input_scales, size.d / 32);
  add(p.q_norm.normalized_bits, size.q_rank);
  add(p.q_norm.weighted_bits, size.q_rank);
  add(p.kv_norm.normalized_bits, size.head_dim);
  add(p.kv_norm.weighted_bits, size.head_dim);
  add(p.q_a_bf16, size.q_rank);
  add(p.qr_bf16, size.q_rank);
  add(p.kv_projected_bf16, size.head_dim);
  add(p.q_bf16, size.q_count);
  add(p.kv_bf16, size.head_dim);
  add(work.projected_q_bf16, size.q_count);
  add(work.projected_kv_bf16, size.head_dim);
  add(work.forward_rope.rotated_bits,
      checked_product(size.heads + 1, kRopeWidth,
                      "compressed attention count overflows size_t"));
  add(work.inverse_rope.rotated_bits,
      checked_product(size.heads, kRopeWidth,
                      "compressed attention count overflows size_t"));
  add(work.rotated_q_bf16, size.q_count);
  add(work.rotated_kv_bf16, size.head_dim);
  add(work.kv_codes, size.head_dim);
  add(work.kv_scales, size.head_dim / 32);
  if (!(outputs_are_workspace &&
        work.current_kv_bf16.data() == current_kv_out.data())) {
    add(work.current_kv_bf16, size.head_dim);
  }
  add(work.candidates_bf16, candidate_values);
  add(work.indices, size.slots);
  add(work.attention.score_bits, slot_values);
  add(work.attention.exp_bits, slot_values);
  add(work.attention.weight_bf16, slot_values);
  add(work.attention.max_bits, block_values);
  add(work.attention.rescale_bits, block_values);
  add(work.attention.block_sum_bits, block_values);
  add(work.attention.running_sum_bits, block_values);
  add(work.attention.numerator_bits, width);
  add(work.attention.normalized_bits, width);
  add(work.attention.sink_exp_bits, size.heads);
  add(work.attention.normalizer_bits, size.heads);
  add(work.attention_bf16, size.q_count);
  add(work.inverse_bf16, size.q_count);
  const auto& o = work.output_projection;
  add(o.wo_a.accumulator_bits, size.middle);
  add(o.wo_a_bf16, size.middle);
  add(o.wo_b.input_codes, size.middle);
  add(o.wo_b.input_scales, size.middle / 32);
  add(o.result_bf16, size.d);
  if (!(outputs_are_workspace && work.hidden_bf16.data() == hidden_out.data())) {
    add(work.hidden_bf16, size.d);
  }

  ranges.add_output(hidden_out, size.d, outputs_are_workspace, message);
  ranges.add_output(current_kv_out, size.head_dim, outputs_are_workspace,
                    message);
}

void run_projection_stage(std::span<const std::uint16_t> input,
                          std::uint32_t position,
                          const df::core::AttentionProjectionParams& params,
                          const AttentionCoreWorkspace& work,
                          std::span<std::uint16_t> qr,
                          const AttentionCoreCounts& size,
                          unsigned max_precision) {
  const auto projected_q = work.projected_q_bf16.first(size.q_count);
  const auto projected_kv = work.projected_kv_bf16.first(size.head_dim);
  const auto rotated_q = work.rotated_q_bf16.first(size.q_count);
  const auto rotated_kv = work.rotated_kv_bf16.first(size.head_dim);
  const auto codes = work.kv_codes.first(size.head_dim);
  const auto scales = work.kv_scales.first(size.head_dim / 32);
  const auto current = work.current_kv_bf16.first(size.head_dim);
  const auto projection = projection_workspace(work.projection, size);
  const df::core::detail::AttentionProjectionShape shape{
      size.d, size.q_rank, size.heads, size.head_dim};

  if (qr.empty()) {
    df::core::detail::attention_projection_for_shape(
        input, params, projection, projected_q, projected_kv, shape);
  } else {
    df::core::detail::attention_projection_with_qr_for_shape(
        input, params, projection, projected_q, projected_kv,
        qr.first(size.q_rank), shape);
  }

  const auto forward_rope = df::core::RopeWorkspace{
      work.forward_rope.rotated_bits.first(
          checked_product(size.heads + 1, kRopeWidth,
                          "compressed attention count overflows size_t"))};
  df::core::detail::evaluate_rope_qkv(
      position, df::core::RopeProfile::kYarn, projected_q, projected_kv,
      forward_rope, rotated_q, rotated_kv, size.heads, size.head_dim,
      max_precision);

  df::quant::act_quant(rotated_kv, codes, scales);
  const std::size_t swa_data_shape_values[1] = {size.head_dim};
  const std::size_t swa_scale_shape_values[1] = {size.head_dim / 32};
  const std::span<const std::size_t> swa_data_shape(swa_data_shape_values, 1);
  const std::span<const std::size_t> swa_scale_shape(swa_scale_shape_values, 1);
  df::quant::dequantize_swa(codes, swa_data_shape, scales, swa_scale_shape,
                            current);
}

void run_consume_stage(
    const AttentionCoreCounts& size, std::span<const std::uint16_t> rotated_q,
    std::span<const std::uint16_t> local_swa, SplitRows main_packed,
    SplitRows main_scales, bool tail_generated,
    std::span<const std::int32_t> selected, std::uint32_t position,
    std::span<const std::uint32_t> sink,
    const df::core::AttentionOutputProjectionParams& params,
    const AttentionCoreWorkspace& work, std::span<std::uint16_t> hidden,
    unsigned max_precision) {
  const std::size_t candidate_values = checked_product(
      size.candidate_rows, size.head_dim,
      "compressed attention count overflows size_t");
  const auto candidates = work.candidates_bf16.first(candidate_values);
  const auto indices = work.indices.first(size.slots);
  const auto current = work.current_kv_bf16.first(size.head_dim);

  std::copy(local_swa.begin(), local_swa.end(), candidates.begin());
  std::copy(current.begin(), current.end(),
            candidates.begin() + size.local_rows * size.head_dim);

  const std::size_t main_data_shape_values[1] = {size.main_packed_stride};
  const std::size_t main_scale_shape_values[1] = {size.main_scale_stride};
  const std::span<const std::size_t> main_data_shape(main_data_shape_values, 1);
  const std::span<const std::size_t> main_scale_shape(main_scale_shape_values,
                                                      1);
  for (std::size_t index = 0; index < size.selected; ++index) {
    const std::int32_t slot = selected[index];
    if (slot < 0 || static_cast<std::size_t>(slot) >= size.compressed_rows) {
      throw std::runtime_error(
          "compressed attention selected slot is outside the history");
    }
    const auto row = static_cast<std::size_t>(slot);
    const bool generated =
        tail_generated && row == main_packed.prefix_rows;
    if (generated) {
      for (const std::uint8_t code :
           main_scales.row(row, size.main_scale_stride)) {
        if (code == 0 || code >= kPositiveScaleLimit) {
          throw std::invalid_argument(
              "compressed attention generated main KV scale is invalid");
        }
      }
    }
    const auto destination =
        candidates.subspan((size.source_rows + index) * size.head_dim,
                           size.head_dim);
    df::quant::dequantize_main_kv(
        main_packed.row(row, size.main_packed_stride), main_data_shape,
        main_scales.row(row, size.main_scale_stride), main_scale_shape,
        destination);
    if (generated) {
      require_finite_bf16(
          destination,
          "compressed attention generated main KV row is nonfinite");
    }
  }

  build_indices(indices, position, size);

  df::attn::detail::evaluate_sparse_attention(
      rotated_q, candidates, size.candidate_rows, indices, sink,
      attention_workspace(work.attention, size),
      work.attention_bf16.first(size.q_count), nullptr,
      {size.heads, size.head_dim, kAttentionKvRows, kAttentionSlots,
       size.scale_bits},
      max_precision);

  const auto inverse_rope = df::core::RopeWorkspace{
      work.inverse_rope.rotated_bits.first(
          checked_product(size.heads, kRopeWidth,
                          "compressed attention count overflows size_t"))};
  df::core::detail::evaluate_rope_attention_inverse(
      position, df::core::RopeProfile::kYarn, work.attention_bf16.first(
                                                   size.q_count),
      inverse_rope, work.inverse_bf16.first(size.q_count), size.heads,
      size.head_dim, max_precision);

  df::core::detail::attention_output_projection_for_shape(
      work.inverse_bf16.first(size.q_count), params,
      output_projection_workspace(work.output_projection, size), hidden,
      {size.d, size.groups, size.o_rank, size.group_k});
}

void check_attention_main_scales(SplitRows scales, std::size_t rows,
                                 std::size_t stride) {
  for (std::size_t index = 0; index < rows; ++index) {
    for (const std::uint8_t code : scales.row(index, stride)) {
      if (code == 0 || code >= kPositiveScaleLimit) {
        throw std::invalid_argument(
            "compressed attention main KV scales must be strictly positive "
            "E4M3FN");
      }
    }
  }
}

}  // namespace df::attn::detail
