#include "df/attn/compressed_attention.h"

#include "compressed_attention_detail.h"
#include "full_indexer_detail.h"
#include "sparse_attention_detail.h"
#include "../core/attention_output_projection_detail.h"
#include "../core/attention_projection_detail.h"
#include "../core/bf16_grouped_linear_detail.h"
#include "../core/rope_detail.h"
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

// P0052 single-token Full compressed attention. Every descriptor, external
// payload, capacity and storage relation is preflighted before the first
// caller write; both formal outputs and observation spans commit only after
// every numerical stage succeeds.
namespace df::attn {
namespace {

constexpr std::size_t kRopeWidth = df::core::kRopeDim;
constexpr std::size_t kWindow = kCompressedAttentionWindow;
constexpr std::size_t kTopk = kCompressedAttentionTopk;
constexpr std::size_t kRatio = 2;
constexpr std::size_t kBlock = kAttentionBlock;
constexpr std::size_t kPrivateRowCapacity = 128;
constexpr std::size_t kMaximumPrecision = 12288;
constexpr std::uint32_t kFiniteFp32 = 0x7F800000u;
constexpr std::uint32_t kPositiveScaleLimit = 0x7Fu;

std::size_t product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("compressed attention count overflows size_t");
  }
  return left * right;
}

std::size_t sum(std::size_t left, std::size_t right) {
  if (left > std::numeric_limits<std::size_t>::max() - right) {
    throw std::invalid_argument("compressed attention count overflows size_t");
  }
  return left + right;
}

struct Counts {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank, index_heads,
      index_head_dim;
  std::size_t q_count, group_k, middle;
  std::size_t local_rows, source_rows, compressed_rows, selected;
  std::size_t local_slots, slots, blocks, candidate_rows;
  std::size_t index_q_count, index_weight_count;
  std::size_t main_packed_stride, main_scale_stride;
  std::size_t index_packed_stride, index_scale_stride;
  std::size_t index_q_packed, index_q_scales;
  std::uint32_t scale_bits;
};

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

Counts counts(detail::CompressedAttentionShape shape, std::uint32_t position,
              unsigned max_precision) {
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "compressed attention precision must be between 1 and 12288");
  }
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
  if (shape.index_head_dim < kRopeWidth || shape.index_head_dim % 32 != 0) {
    throw std::invalid_argument(
        "compressed attention index_head_dim is outside the index domain");
  }
  if (shape.index_head_dim > kPrivateRowCapacity) {
    throw std::overflow_error(
        "compressed attention private index row capacity is insufficient");
  }

  Counts size{};
  size.d = shape.d;
  size.q_rank = shape.q_rank;
  size.heads = shape.heads;
  size.head_dim = shape.head_dim;
  size.groups = shape.groups;
  size.o_rank = shape.o_rank;
  size.index_heads = shape.index_heads;
  size.index_head_dim = shape.index_head_dim;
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
  size.index_q_count = product(shape.index_heads, shape.index_head_dim);
  size.index_weight_count = product(shape.index_heads, shape.d);
  (void)df::quant::detail::check_fp8_linear_counts(size.index_q_count,
                                                   shape.q_rank);

  size.local_rows = std::min<std::size_t>(position, kWindow - 1);
  size.source_rows = sum(size.local_rows, 1);
  size.compressed_rows = (static_cast<std::size_t>(position) + 1) / kRatio;
  size.selected = std::min(size.compressed_rows, kTopk);
  size.local_slots = position == 0 ? 1 : kWindow;
  size.slots = sum(size.local_slots, size.selected);
  size.blocks = size.slots / kBlock + (size.slots % kBlock != 0);
  size.candidate_rows = sum(size.source_rows, size.selected);
  size.main_packed_stride = shape.head_dim / 2;
  size.main_scale_stride = shape.head_dim / 16;
  size.index_packed_stride = shape.index_head_dim / 2;
  size.index_scale_stride = shape.index_head_dim / 32;
  size.index_q_packed = product(shape.index_heads, size.index_packed_stride);
  size.index_q_scales = product(shape.index_heads, size.index_scale_stride);
  size.scale_bits = sparse_scale_bits(shape.head_dim);

  (void)product(size.local_rows, size.head_dim);
  (void)product(size.compressed_rows, size.main_packed_stride);
  (void)product(size.compressed_rows, size.main_scale_stride);
  (void)product(size.compressed_rows, size.index_packed_stride);
  (void)product(size.compressed_rows, size.index_scale_stride);
  (void)product(size.candidate_rows, size.head_dim);
  (void)product(size.heads, size.slots);
  (void)product(size.heads, size.blocks);
  (void)product(size.heads, size.head_dim);
  (void)product(size.index_q_count, sizeof(std::uint16_t));
  (void)product(size.compressed_rows, sizeof(std::uint16_t));
  return size;
}

struct Range {
  std::uintptr_t begin, end;
};

template <class T>
Range range(std::span<T> values) {
  const auto begin = reinterpret_cast<std::uintptr_t>(values.data());
  detail::check_compressed_attention_range(begin, values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("compressed attention nonempty span is null");
  }
  return {begin, begin + values.size() * sizeof(T)};
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required,
                      const char* message) {
  (void)range(values);
  if (values.size() < required) {
    throw std::invalid_argument(message);
  }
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

void require_history_rows(const detail::SplitRows& rows, std::size_t total,
                          std::size_t stride, const char* message) {
  if (rows.prefix_rows > total || total > rows.prefix_rows + 1 ||
      (!rows.tail.empty()) != (total != rows.prefix_rows) ||
      rows.prefix.size() != rows.prefix_rows * stride ||
      (!rows.tail.empty() && rows.tail.size() != stride)) {
    throw std::invalid_argument(message);
  }
}

void validate_metadata(std::span<const std::uint16_t> input,
                       const detail::CompressedAttentionHistoryView& history,
                       const CompressedAttentionParams& params,
                       const Counts& size) {
  if (input.size() != size.d) {
    throw std::invalid_argument(
        "compressed attention input length does not match the shape");
  }
  if (history.swa_bf16.size() != product(size.local_rows, size.head_dim)) {
    throw std::invalid_argument(
        "compressed attention local history length does not match the position");
  }
  if (history.main_packed.prefix_rows != history.main_scales.prefix_rows ||
      history.index_packed.prefix_rows != history.index_scales.prefix_rows ||
      history.main_packed.prefix_rows != history.index_packed.prefix_rows ||
      history.main_packed.has_tail() != history.main_scales.has_tail() ||
      history.index_packed.has_tail() != history.index_scales.has_tail() ||
      history.main_packed.has_tail() != history.index_packed.has_tail()) {
    throw std::invalid_argument(
        "compressed attention history rows do not match the position");
  }
  require_history_rows(history.main_packed, size.compressed_rows,
                       size.main_packed_stride,
                       "compressed attention main history length does not match the position");
  require_history_rows(history.main_scales, size.compressed_rows,
                       size.main_scale_stride,
                       "compressed attention main history length does not match the position");
  require_history_rows(history.index_packed, size.compressed_rows,
                       size.index_packed_stride,
                       "compressed attention index history length does not match the position");
  require_history_rows(history.index_scales, size.compressed_rows,
                       size.index_scale_stride,
                       "compressed attention index history length does not match the position");

  const auto& projection = params.projection;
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
  for (const auto matrix :
       {projection.wq_a, projection.wq_b, projection.wkv}) {
    df::quant::detail::validate_fp8_matrix(matrix);
  }

  if (params.indexer.weights_proj_bf16.size() != size.index_weight_count) {
    throw std::invalid_argument(
        "compressed attention indexer weights do not match the shape");
  }
  if (params.indexer.wq_b.n != size.index_q_count ||
      params.indexer.wq_b.k != size.q_rank) {
    throw std::invalid_argument(
        "compressed attention indexer matrix does not match the shape");
  }
  df::quant::detail::validate_fp8_matrix(params.indexer.wq_b);

  const auto& output = params.output_projection;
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

  if (params.sink.size() != size.heads) {
    throw std::invalid_argument(
        "compressed attention sink length does not match the heads");
  }
}

void require_capacity_metadata(const Counts& size,
                               const CompressedAttentionWorkspace& work) {
  const auto& projection = work.projection;
  require_capacity(projection.q_a_linear.input_codes, size.d,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.q_a_linear.input_scales, size.d / 32,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.q_b_linear.input_codes, size.q_rank,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.q_b_linear.input_scales, size.q_rank / 32,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.kv_linear.input_codes, size.d,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.kv_linear.input_scales, size.d / 32,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.q_norm.normalized_bits, size.q_rank,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.q_norm.weighted_bits, size.q_rank,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.kv_norm.normalized_bits, size.head_dim,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.kv_norm.weighted_bits, size.head_dim,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.q_a_bf16, size.q_rank,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.qr_bf16, size.q_rank,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.kv_projected_bf16, size.head_dim,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.q_bf16, size.q_count,
                   "compressed attention projection workspace is too small");
  require_capacity(projection.kv_bf16, size.head_dim,
                   "compressed attention projection workspace is too small");

  require_capacity(work.qr_bf16, size.q_rank,
                   "compressed attention qr workspace is too small");
  require_capacity(work.projected_q_bf16, size.q_count,
                   "compressed attention projected Q workspace is too small");
  require_capacity(work.projected_kv_bf16, size.head_dim,
                   "compressed attention projected KV workspace is too small");
  require_capacity(work.forward_rope.rotated_bits,
                   product(size.heads + 1, kRopeWidth),
                   "compressed attention forward RoPE workspace is too small");
  require_capacity(work.inverse_rope.rotated_bits,
                   product(size.heads, kRopeWidth),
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
  require_capacity(work.selected, size.selected,
                   "compressed attention selected workspace is too small");
  require_capacity(work.candidates_bf16,
                   product(size.candidate_rows, size.head_dim),
                   "compressed attention candidate workspace is too small");
  require_capacity(work.indices, size.slots,
                   "compressed attention index workspace is too small");

  const std::size_t slot_values = product(size.heads, size.slots);
  const std::size_t block_values = product(size.heads, size.blocks);
  const std::size_t output = product(size.heads, size.head_dim);
  require_capacity(work.attention.score_bits, slot_values,
                   "compressed attention sparse workspace is too small");
  require_capacity(work.attention.exp_bits, slot_values,
                   "compressed attention sparse workspace is too small");
  require_capacity(work.attention.weight_bf16, slot_values,
                   "compressed attention sparse workspace is too small");
  require_capacity(work.attention.max_bits, block_values,
                   "compressed attention sparse workspace is too small");
  require_capacity(work.attention.rescale_bits, block_values,
                   "compressed attention sparse workspace is too small");
  require_capacity(work.attention.block_sum_bits, block_values,
                   "compressed attention sparse workspace is too small");
  require_capacity(work.attention.running_sum_bits, block_values,
                   "compressed attention sparse workspace is too small");
  require_capacity(work.attention.numerator_bits, output,
                   "compressed attention sparse workspace is too small");
  require_capacity(work.attention.normalized_bits, output,
                   "compressed attention sparse workspace is too small");
  require_capacity(work.attention.sink_exp_bits, size.heads,
                   "compressed attention sparse workspace is too small");
  require_capacity(work.attention.normalizer_bits, size.heads,
                   "compressed attention sparse workspace is too small");

  require_capacity(work.attention_bf16, size.q_count,
                   "compressed attention attention workspace is too small");
  require_capacity(work.inverse_bf16, size.q_count,
                   "compressed attention inverse workspace is too small");

  const auto& output_projection = work.output_projection;
  require_capacity(output_projection.wo_a.accumulator_bits, size.middle,
                   "compressed attention output workspace is too small");
  require_capacity(output_projection.wo_a_bf16, size.middle,
                   "compressed attention output workspace is too small");
  require_capacity(output_projection.wo_b.input_codes, size.middle,
                   "compressed attention output workspace is too small");
  require_capacity(output_projection.wo_b.input_scales, size.middle / 32,
                   "compressed attention output workspace is too small");
  require_capacity(output_projection.result_bf16, size.d,
                   "compressed attention output workspace is too small");
  require_capacity(work.hidden_bf16, size.d,
                   "compressed attention hidden workspace is too small");

  if (size.compressed_rows == 0) {
    return;
  }
  const auto& indexer = work.indexer;
  require_capacity(indexer.q_projection.input_codes, size.q_rank,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_projection.input_scales, size.q_rank / 32,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.weights_projection.accumulator_bits,
                   size.index_heads,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_rope.rotated_bits, kRopeWidth,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_projected_bf16, size.index_q_count,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_rotated_bf16, size.index_q_count,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_reconstructed_bf16, size.index_q_count,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_packed, size.index_q_packed,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.q_scales, size.index_q_scales,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.weights_projected_bf16, size.index_heads,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.weights_scaled_bf16, size.index_heads,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.k_row_bf16, size.index_head_dim,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.score_bf16, size.compressed_rows,
                   "compressed attention indexer workspace is too small");
  require_capacity(indexer.selected, size.selected,
                   "compressed attention indexer workspace is too small");
}

template <class T>
void add_write(std::array<Range, 64>& writes, std::size_t& count,
               std::span<T> values, std::size_t used, const char* message) {
  require_capacity(values, used, message);
  if (count == writes.size()) {
    throw std::overflow_error(
        "compressed attention internal write capacity is insufficient");
  }
  writes[count++] = range(values.first(used));
}

FullIndexerWorkspace indexer_work(const CompressedAttentionWorkspace& work,
                                  const Counts& size);

void register_storage(std::span<const std::uint16_t> input,
                      const detail::CompressedAttentionHistoryView& history,
                      std::uint32_t position,
                      const CompressedAttentionParams& params,
                      const CompressedAttentionWorkspace& work,
                      std::span<std::uint16_t> hidden_out,
                      std::span<std::uint16_t> current_kv_out,
                      const detail::CompressedAttentionTrace* trace,
                      const Counts& size, detail::RangeCollector& ranges,
                      bool outputs_are_workspace, unsigned max_precision) {
  constexpr const char* kWorkspace =
      "compressed attention workspace or trace capacity is too small";
  ranges.add_read(input, kWorkspace);
  ranges.add_read(history.swa_bf16, kWorkspace);
  if (history.prefix_is_external) {
    ranges.add_read(history.main_packed.prefix, kWorkspace);
    ranges.add_read(history.main_scales.prefix, kWorkspace);
    ranges.add_read(history.index_packed.prefix, kWorkspace);
    ranges.add_read(history.index_scales.prefix, kWorkspace);
    if (history.main_packed.has_tail() && !history.tail_generated) {
      ranges.add_read(history.main_packed.tail, kWorkspace);
      ranges.add_read(history.main_scales.tail, kWorkspace);
      ranges.add_read(history.index_packed.tail, kWorkspace);
      ranges.add_read(history.index_scales.tail, kWorkspace);
    }
  }
  ranges.add_read(params.projection.q_norm_weight, kWorkspace);
  ranges.add_read(params.projection.kv_norm_weight, kWorkspace);
  ranges.add_read(params.projection.wq_a.w_codes, kWorkspace);
  ranges.add_read(params.projection.wq_a.scale_b, kWorkspace);
  ranges.add_read(params.projection.wq_b.w_codes, kWorkspace);
  ranges.add_read(params.projection.wq_b.scale_b, kWorkspace);
  ranges.add_read(params.projection.wkv.w_codes, kWorkspace);
  ranges.add_read(params.projection.wkv.scale_b, kWorkspace);
  ranges.add_read(params.indexer.wq_b.w_codes, kWorkspace);
  ranges.add_read(params.indexer.wq_b.scale_b, kWorkspace);
  ranges.add_read(params.indexer.weights_proj_bf16, kWorkspace);
  ranges.add_read(params.output_projection.wo_a.weight_bf16, kWorkspace);
  ranges.add_read(params.output_projection.wo_b.w_codes, kWorkspace);
  ranges.add_read(params.output_projection.wo_b.scale_b, kWorkspace);
  ranges.add_read(params.sink, kWorkspace);

  const std::size_t slot_values = product(size.heads, size.slots);
  const std::size_t block_values = product(size.heads, size.blocks);
  const std::size_t width = product(size.heads, size.head_dim);
  const std::size_t candidate_values =
      product(size.candidate_rows, size.head_dim);

  std::array<Range, 64> writes{};
  std::size_t write_count = 0;
  const auto& projection = work.projection;
  add_write(writes, write_count, projection.q_a_linear.input_codes, size.d,
            kWorkspace);
  add_write(writes, write_count, projection.q_a_linear.input_scales,
            size.d / 32, kWorkspace);
  add_write(writes, write_count, projection.q_b_linear.input_codes, size.q_rank,
            kWorkspace);
  add_write(writes, write_count, projection.q_b_linear.input_scales,
            size.q_rank / 32, kWorkspace);
  add_write(writes, write_count, projection.kv_linear.input_codes, size.d,
            kWorkspace);
  add_write(writes, write_count, projection.kv_linear.input_scales, size.d / 32,
            kWorkspace);
  add_write(writes, write_count, projection.q_norm.normalized_bits, size.q_rank,
            kWorkspace);
  add_write(writes, write_count, projection.q_norm.weighted_bits, size.q_rank,
            kWorkspace);
  add_write(writes, write_count, projection.kv_norm.normalized_bits,
            size.head_dim, kWorkspace);
  add_write(writes, write_count, projection.kv_norm.weighted_bits,
            size.head_dim, kWorkspace);
  add_write(writes, write_count, projection.q_a_bf16, size.q_rank, kWorkspace);
  add_write(writes, write_count, projection.qr_bf16, size.q_rank, kWorkspace);
  add_write(writes, write_count, projection.kv_projected_bf16, size.head_dim,
            kWorkspace);
  add_write(writes, write_count, projection.q_bf16, size.q_count, kWorkspace);
  add_write(writes, write_count, projection.kv_bf16, size.head_dim, kWorkspace);
  add_write(writes, write_count, work.qr_bf16, size.q_rank, kWorkspace);
  add_write(writes, write_count, work.projected_q_bf16, size.q_count,
            kWorkspace);
  add_write(writes, write_count, work.projected_kv_bf16, size.head_dim,
            kWorkspace);
  add_write(writes, write_count, work.forward_rope.rotated_bits,
            product(size.heads + 1, kRopeWidth), kWorkspace);
  add_write(writes, write_count, work.inverse_rope.rotated_bits,
            product(size.heads, kRopeWidth), kWorkspace);
  add_write(writes, write_count, work.rotated_q_bf16, size.q_count, kWorkspace);
  add_write(writes, write_count, work.rotated_kv_bf16, size.head_dim,
            kWorkspace);
  add_write(writes, write_count, work.kv_codes, size.head_dim, kWorkspace);
  add_write(writes, write_count, work.kv_scales, size.head_dim / 32,
            kWorkspace);
  if (!(outputs_are_workspace &&
        work.current_kv_bf16.data() == current_kv_out.data())) {
    add_write(writes, write_count, work.current_kv_bf16, size.head_dim,
              kWorkspace);
  }
  add_write(writes, write_count, work.candidates_bf16, candidate_values,
            kWorkspace);
  add_write(writes, write_count, work.indices, size.slots, kWorkspace);
  add_write(writes, write_count, work.attention.score_bits, slot_values,
            kWorkspace);
  add_write(writes, write_count, work.attention.exp_bits, slot_values,
            kWorkspace);
  add_write(writes, write_count, work.attention.weight_bf16, slot_values,
            kWorkspace);
  add_write(writes, write_count, work.attention.max_bits, block_values,
            kWorkspace);
  add_write(writes, write_count, work.attention.rescale_bits, block_values,
            kWorkspace);
  add_write(writes, write_count, work.attention.block_sum_bits, block_values,
            kWorkspace);
  add_write(writes, write_count, work.attention.running_sum_bits, block_values,
            kWorkspace);
  add_write(writes, write_count, work.attention.numerator_bits, width,
            kWorkspace);
  add_write(writes, write_count, work.attention.normalized_bits, width,
            kWorkspace);
  add_write(writes, write_count, work.attention.sink_exp_bits, size.heads,
            kWorkspace);
  add_write(writes, write_count, work.attention.normalizer_bits, size.heads,
            kWorkspace);
  add_write(writes, write_count, work.attention_bf16, size.q_count, kWorkspace);
  add_write(writes, write_count, work.inverse_bf16, size.q_count, kWorkspace);
  add_write(writes, write_count,
            work.output_projection.wo_a.accumulator_bits, size.middle,
            kWorkspace);
  add_write(writes, write_count, work.output_projection.wo_a_bf16, size.middle,
            kWorkspace);
  add_write(writes, write_count, work.output_projection.wo_b.input_codes,
            size.middle, kWorkspace);
  add_write(writes, write_count, work.output_projection.wo_b.input_scales,
            size.middle / 32, kWorkspace);
  add_write(writes, write_count, work.output_projection.result_bf16, size.d,
            kWorkspace);
  if (!(outputs_are_workspace &&
        work.hidden_bf16.data() == hidden_out.data())) {
    add_write(writes, write_count, work.hidden_bf16, size.d, kWorkspace);
  }

  for (std::size_t index = 0; index < write_count; ++index) {
    ranges.add(detail::RangeCollector::kWorkspaceWrite,
               detail::ByteRange{writes[index].begin, writes[index].end},
               "compressed attention storage ranges overlap");
  }

  ranges.add_output(hidden_out, size.d, outputs_are_workspace,
                    "compressed attention storage ranges overlap");
  ranges.add_output(current_kv_out, size.head_dim, outputs_are_workspace,
                    "compressed attention storage ranges overlap");

  if (trace != nullptr) {
    ranges.add_observation(trace->qr_bf16, size.q_rank,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->projected_q_bf16, size.q_count,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->projected_kv_bf16, size.head_dim,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->rotated_q_bf16, size.q_count,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->rotated_kv_bf16, size.head_dim,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->kv_codes, size.head_dim,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->kv_scales, size.head_dim / 32,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->selected, size.selected,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->candidates_bf16, candidate_values,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->indices, size.slots,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->attention_bf16, size.q_count,
                           "compressed attention storage ranges overlap");
    ranges.add_observation(trace->inverse_bf16, size.q_count,
                           "compressed attention storage ranges overlap");
  }

  const detail::FullIndexerHistoryView index_view{
      history.index_packed, history.index_scales, history.prefix_is_external,
      history.check_prefix_contents, history.tail_generated};
  if (size.compressed_rows == 0) {
    detail::preflight_full_indexer_view_metadata(
        input, work.qr_bf16.first(size.q_rank), position, index_view,
        params.indexer, FullIndexerWorkspace{}, {}, nullptr,
        {size.d, size.q_rank, size.index_heads, size.index_head_dim},
        max_precision, ranges, true, false);
  } else {
    detail::preflight_full_indexer_view_metadata(
        input, work.qr_bf16.first(size.q_rank), position, index_view,
        params.indexer, indexer_work(work, size),
        work.selected.first(size.selected), nullptr,
        {size.d, size.q_rank, size.index_heads, size.index_head_dim},
        max_precision, ranges, true, false);
  }
}

void check_external_index_history(
    const detail::CompressedAttentionHistoryView& history,
    const Counts& size) {
  if (!history.check_prefix_contents) {
    return;
  }
  std::array<std::uint16_t, kPrivateRowCapacity> row{};
  const std::size_t data_shape_values[1] = {size.index_packed_stride};
  const std::size_t scale_shape_values[1] = {size.index_scale_stride};
  const std::span<const std::size_t> data_shape(data_shape_values, 1);
  const std::span<const std::size_t> scale_shape(scale_shape_values, 1);
  const std::size_t rows =
      history.index_packed.prefix_rows +
      (history.index_packed.has_tail() && !history.tail_generated ? 1 : 0);
  for (std::size_t index = 0; index < rows; ++index) {
    const auto reconstructed =
        std::span<std::uint16_t>(row).first(size.index_head_dim);
    df::quant::dequantize_index_k(
        history.index_packed.row(index, size.index_packed_stride), data_shape,
        history.index_scales.row(index, size.index_scale_stride), scale_shape,
        reconstructed);
    require_finite_bf16(
        reconstructed,
        "compressed attention index history row is nonfinite");
  }
}

void check_main_scales(const detail::CompressedAttentionHistoryView& history,
                       const Counts& size) {
  if (!history.check_prefix_contents) {
    return;
  }
  const std::size_t rows =
      history.main_scales.prefix_rows +
      (history.main_scales.has_tail() && !history.tail_generated ? 1 : 0);
  for (std::size_t index = 0; index < rows; ++index) {
    const auto codes =
        history.main_scales.row(index, size.main_scale_stride);
    for (const std::uint8_t code : codes) {
      if (code == 0 || code >= kPositiveScaleLimit) {
        throw std::invalid_argument(
            "compressed attention main KV scales must be strictly positive "
            "E4M3FN");
      }
    }
  }
}

void validate_contents(std::span<const std::uint16_t> input,
                       const detail::CompressedAttentionHistoryView& history,
                       std::uint32_t position,
                       const CompressedAttentionParams& params,
                       const Counts& size, unsigned max_precision) {
  require_finite_bf16(
      input, "compressed attention requires finite input BF16");
  require_finite_bf16(
      history.swa_bf16, "compressed attention requires finite local history");
  require_finite_bf16(
      params.projection.q_norm_weight,
      "compressed attention requires finite q norm BF16");
  require_finite_bf16(
      params.projection.kv_norm_weight,
      "compressed attention requires finite kv norm BF16");
  require_finite_bf16(
      params.indexer.weights_proj_bf16,
      "compressed attention requires finite indexer weights");
  require_finite_bf16(
      params.output_projection.wo_a.weight_bf16,
      "compressed attention requires finite wo_a BF16");
  for (const auto matrix :
       {params.projection.wq_a, params.projection.wq_b, params.projection.wkv,
        params.indexer.wq_b, params.output_projection.wo_b}) {
    df::quant::detail::validate_fp8_matrix_contents(matrix);
  }
  require_finite_fp32(
      params.sink, "compressed attention requires finite sink FP32");
  check_main_scales(history, size);
  check_external_index_history(history, size);

  const detail::FullIndexerHistoryView index_view{
      history.index_packed, history.index_scales, history.prefix_is_external,
      history.check_prefix_contents, history.tail_generated};
  detail::validate_full_indexer_view_contents(
      input, std::span<const std::uint16_t>{}, position, index_view,
      params.indexer, FullIndexerWorkspace{}, {},
      nullptr, {size.d, size.q_rank, size.index_heads, size.index_head_dim},
      max_precision, false);
}

df::core::AttentionProjectionWorkspace projection_work(
    const CompressedAttentionWorkspace& work, const Counts& size) {
  const auto linear = [](df::quant::Fp8LinearWorkspace value,
                         std::size_t codes, std::size_t scales) {
    return df::quant::Fp8LinearWorkspace{value.input_codes.first(codes),
                                        value.input_scales.first(scales)};
  };
  const auto norm = [](df::core::RmsNormWorkspace value, std::size_t count) {
    return df::core::RmsNormWorkspace{value.normalized_bits.first(count),
                                     value.weighted_bits.first(count)};
  };
  const auto& projection = work.projection;
  return {linear(projection.q_a_linear, size.d, size.d / 32),
          linear(projection.q_b_linear, size.q_rank, size.q_rank / 32),
          linear(projection.kv_linear, size.d, size.d / 32),
          norm(projection.q_norm, size.q_rank),
          norm(projection.kv_norm, size.head_dim),
          projection.q_a_bf16.first(size.q_rank),
          projection.qr_bf16.first(size.q_rank),
          projection.kv_projected_bf16.first(size.head_dim),
          projection.q_bf16.first(size.q_count),
          projection.kv_bf16.first(size.head_dim)};
}

FullIndexerWorkspace indexer_work(const CompressedAttentionWorkspace& work,
                                  const Counts& size) {
  const auto& indexer = work.indexer;
  return {df::quant::Fp8LinearWorkspace{
              indexer.q_projection.input_codes.first(size.q_rank),
              indexer.q_projection.input_scales.first(size.q_rank / 32)},
          df::core::Bf16GroupedLinearWorkspace{
              indexer.weights_projection.accumulator_bits.first(
                  size.index_heads)},
          df::core::RopeWorkspace{
              indexer.q_rope.rotated_bits.first(kRopeWidth)},
          indexer.q_projected_bf16.first(size.index_q_count),
          indexer.q_rotated_bf16.first(size.index_q_count),
          indexer.q_reconstructed_bf16.first(size.index_q_count),
          indexer.q_packed.first(size.index_q_packed),
          indexer.q_scales.first(size.index_q_scales),
          indexer.weights_projected_bf16.first(size.index_heads),
          indexer.weights_scaled_bf16.first(size.index_heads),
          indexer.k_row_bf16.first(size.index_head_dim),
          indexer.score_bf16.first(size.compressed_rows),
          indexer.selected.first(size.selected)};
}

SparseAttentionWorkspace attention_work(
    const CompressedAttentionWorkspace& work, const Counts& size) {
  const std::size_t slot_values = product(size.heads, size.slots);
  const std::size_t block_values = product(size.heads, size.blocks);
  const std::size_t width = product(size.heads, size.head_dim);
  const auto& attention = work.attention;
  return {attention.score_bits.first(slot_values),
          attention.exp_bits.first(slot_values),
          attention.weight_bf16.first(slot_values),
          attention.max_bits.first(block_values),
          attention.rescale_bits.first(block_values),
          attention.block_sum_bits.first(block_values),
          attention.running_sum_bits.first(block_values),
          attention.numerator_bits.first(width),
          attention.normalized_bits.first(width),
          attention.sink_exp_bits.first(size.heads),
          attention.normalizer_bits.first(size.heads)};
}

df::core::AttentionOutputProjectionWorkspace output_projection_work(
    const CompressedAttentionWorkspace& work, const Counts& size) {
  const auto& output = work.output_projection;
  return {df::core::Bf16GroupedLinearWorkspace{
              output.wo_a.accumulator_bits.first(size.middle)},
          output.wo_a_bf16.first(size.middle),
          df::quant::Fp8LinearWorkspace{
              output.wo_b.input_codes.first(size.middle),
              output.wo_b.input_scales.first(size.middle / 32)},
          output.result_bf16.first(size.d)};
}

void build_indices(std::span<std::int32_t> values, std::uint32_t position,
                   const Counts& size) {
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

void commit(std::span<const std::uint16_t> hidden,
            std::span<const std::uint16_t> current,
            std::span<const std::uint16_t> qr,
            std::span<const std::uint16_t> projected_q,
            std::span<const std::uint16_t> projected_kv,
            std::span<const std::uint16_t> rotated_q,
            std::span<const std::uint16_t> rotated_kv,
            std::span<const std::uint8_t> codes,
            std::span<const std::uint8_t> scales,
            std::span<const std::int32_t> selected,
            std::span<const std::uint16_t> candidates,
            std::span<const std::int32_t> indices,
            std::span<const std::uint16_t> attention,
            std::span<const std::uint16_t> inverse,
            std::span<std::uint16_t> hidden_out,
            std::span<std::uint16_t> current_kv_out,
            const detail::CompressedAttentionTrace* trace,
            const Counts& size) {
  const std::size_t candidate_values =
      product(size.candidate_rows, size.head_dim);
  std::copy_n(hidden.begin(), size.d, hidden_out.begin());
  std::copy_n(current.begin(), size.head_dim, current_kv_out.begin());
  if (trace == nullptr) {
    return;
  }
  std::copy_n(qr.begin(), size.q_rank, trace->qr_bf16.begin());
  std::copy_n(projected_q.begin(), size.q_count,
              trace->projected_q_bf16.begin());
  std::copy_n(projected_kv.begin(), size.head_dim,
              trace->projected_kv_bf16.begin());
  std::copy_n(rotated_q.begin(), size.q_count,
              trace->rotated_q_bf16.begin());
  std::copy_n(rotated_kv.begin(), size.head_dim,
              trace->rotated_kv_bf16.begin());
  std::copy_n(codes.begin(), size.head_dim, trace->kv_codes.begin());
  std::copy_n(scales.begin(), size.head_dim / 32, trace->kv_scales.begin());
  std::copy_n(selected.begin(), size.selected, trace->selected.begin());
  std::copy_n(candidates.begin(), candidate_values,
              trace->candidates_bf16.begin());
  std::copy_n(indices.begin(), size.slots, trace->indices.begin());
  std::copy_n(attention.begin(), size.q_count,
              trace->attention_bf16.begin());
  std::copy_n(inverse.begin(), size.q_count, trace->inverse_bf16.begin());
}

void preflight_metadata_impl(
    std::span<const std::uint16_t> input, std::uint32_t position,
    const detail::CompressedAttentionHistoryView& history,
    CompressedAttentionParams params, CompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const detail::CompressedAttentionTrace* trace,
    detail::CompressedAttentionShape shape, unsigned max_precision,
    detail::RangeCollector& ranges, bool outputs_are_workspace) {
  const Counts size = counts(shape, position, max_precision);
  validate_metadata(input, history, params, size);
  require_capacity_metadata(size, work);
  register_storage(input, history, position, params, work, hidden_out,
                   current_kv_out, trace, size, ranges, outputs_are_workspace,
                   max_precision);
}

void validate_contents_impl(
    std::span<const std::uint16_t> input, std::uint32_t position,
    const detail::CompressedAttentionHistoryView& history,
    CompressedAttentionParams params,
    detail::CompressedAttentionShape shape, unsigned max_precision) {
  const Counts size = counts(shape, position, max_precision);
  validate_contents(input, history, position, params, size, max_precision);
}

void run_compressed_attention(
    std::span<const std::uint16_t> input, std::uint32_t position,
    const detail::CompressedAttentionHistoryView& history,
    CompressedAttentionParams params, CompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const detail::CompressedAttentionTrace* trace,
    detail::CompressedAttentionShape shape, unsigned max_precision) {
  const detail::CompressedAttentionTrace snapshot =
      trace != nullptr ? *trace : detail::CompressedAttentionTrace{};
  const detail::CompressedAttentionTrace* observation =
      trace != nullptr ? &snapshot : nullptr;
  const Counts size = counts(shape, position, max_precision);

  const auto qr = work.qr_bf16.first(size.q_rank);
  const auto projected_q = work.projected_q_bf16.first(size.q_count);
  const auto projected_kv = work.projected_kv_bf16.first(size.head_dim);
  const auto rotated_q = work.rotated_q_bf16.first(size.q_count);
  const auto rotated_kv = work.rotated_kv_bf16.first(size.head_dim);
  const auto codes = work.kv_codes.first(size.head_dim);
  const auto scales = work.kv_scales.first(size.head_dim / 32);
  const auto current = work.current_kv_bf16.first(size.head_dim);
  const auto selected = work.selected.first(size.selected);
  const auto candidates =
      work.candidates_bf16.first(product(size.candidate_rows, size.head_dim));
  const auto indices = work.indices.first(size.slots);
  const auto attention = work.attention_bf16.first(size.q_count);
  const auto inverse = work.inverse_bf16.first(size.q_count);
  const auto hidden = work.hidden_bf16.first(size.d);

  df::core::detail::attention_projection_with_qr_for_shape(
      input, params.projection, projection_work(work, size), projected_q,
      projected_kv, qr,
      {size.d, size.q_rank, size.heads, size.head_dim});

  const auto forward_rope = df::core::RopeWorkspace{
      work.forward_rope.rotated_bits.first(
          product(size.heads + 1, kRopeWidth))};
  df::core::detail::evaluate_rope_qkv(
      position, df::core::RopeProfile::kYarn, projected_q, projected_kv,
      forward_rope, rotated_q, rotated_kv, size.heads, size.head_dim,
      max_precision);

  df::quant::act_quant(rotated_kv, codes, scales);
  const std::size_t swa_data_shape_values[1] = {size.head_dim};
  const std::size_t swa_scale_shape_values[1] = {size.head_dim / 32};
  const std::span<const std::size_t> swa_data_shape(swa_data_shape_values, 1);
  const std::span<const std::size_t> swa_scale_shape(swa_scale_shape_values,
                                                     1);
  df::quant::dequantize_swa(codes, swa_data_shape, scales, swa_scale_shape,
                            current);

  if (size.compressed_rows != 0) {
    const detail::FullIndexerHistoryView index_view{
        history.index_packed, history.index_scales,
        history.prefix_is_external, history.check_prefix_contents,
        history.tail_generated};
    df::attn::detail::run_full_indexer_view(
        input, qr, position, index_view, params.indexer,
        indexer_work(work, size), selected, nullptr,
        {size.d, size.q_rank, size.index_heads, size.index_head_dim},
        max_precision);
  }

  std::copy(history.swa_bf16.begin(), history.swa_bf16.end(),
            candidates.begin());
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
        history.tail_generated && row == history.main_packed.prefix_rows;
    if (generated) {
      for (const std::uint8_t code :
           history.main_scales.row(row, size.main_scale_stride)) {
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
        history.main_packed.row(row, size.main_packed_stride),
        main_data_shape,
        history.main_scales.row(row, size.main_scale_stride),
        main_scale_shape, destination);
    if (generated) {
      require_finite_bf16(
          destination,
          "compressed attention generated main KV row is nonfinite");
    }
  }

  build_indices(indices, position, size);

  df::attn::detail::evaluate_sparse_attention(
      rotated_q, candidates, size.candidate_rows, indices, params.sink,
      attention_work(work, size), attention, nullptr,
      {size.heads, size.head_dim, kAttentionKvRows, kAttentionSlots,
       size.scale_bits},
      max_precision);

  const auto inverse_rope = df::core::RopeWorkspace{
      work.inverse_rope.rotated_bits.first(
          product(size.heads, kRopeWidth))};
  df::core::detail::evaluate_rope_attention_inverse(
      position, df::core::RopeProfile::kYarn, attention, inverse_rope, inverse,
      size.heads, size.head_dim, max_precision);

  df::core::detail::attention_output_projection_for_shape(
      inverse, params.output_projection, output_projection_work(work, size),
      hidden, {size.d, size.groups, size.o_rank, size.group_k});

  commit(hidden, current, qr, projected_q, projected_kv, rotated_q, rotated_kv,
         codes, scales, selected, candidates, indices, attention, inverse,
         hidden_out, current_kv_out, observation, size);
}

void evaluate(std::span<const std::uint16_t> input, std::uint32_t position,
              CompressedAttentionHistory history,
              CompressedAttentionParams params,
              CompressedAttentionWorkspace work,
              std::span<std::uint16_t> hidden_out,
              std::span<std::uint16_t> current_kv_out,
              const detail::CompressedAttentionTrace* trace,
              detail::CompressedAttentionShape shape,
              unsigned max_precision) {
  const std::size_t rows = (static_cast<std::size_t>(position) + 1) / kRatio;
  const detail::CompressedAttentionHistoryView view{
      history.swa_bf16,
      {history.main_packed, {}, rows},
      {history.main_scales, {}, rows},
      {history.index.packed, {}, rows},
      {history.index.scales, {}, rows},
      true,
      true,
      false};
  detail::RangeCollector ranges;
  preflight_metadata_impl(input, position, view, params, work, hidden_out,
                          current_kv_out, trace, shape, max_precision, ranges,
                          false);
  validate_contents_impl(input, position, view, params, shape, max_precision);
  run_compressed_attention(input, position, view, params, work, hidden_out,
                           current_kv_out, trace, shape, max_precision);
}

}  // namespace

namespace detail {

void check_compressed_attention_range(std::uintptr_t begin, std::size_t count,
                                      std::size_t element_bytes) {
  if (element_bytes == 0) {
    throw std::invalid_argument(
        "compressed attention element size must be positive");
  }
  const std::size_t bytes = product(count, element_bytes);
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
    throw std::invalid_argument(
        "compressed attention address range overflows uintptr_t");
  }
}

void evaluate_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistory history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision) {
  evaluate(input_bf16, position, history, params, work, hidden_out,
           current_kv_out, trace, shape, max_precision);
}

void trace_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistory history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out, CompressedAttentionTrace trace,
    unsigned max_precision) {
  evaluate(input_bf16, position, history, params, work, hidden_out,
           current_kv_out, &trace, kCompressedAttentionModelShape,
           max_precision);
}

void preflight_compressed_attention_view_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace) {
  preflight_metadata_impl(input_bf16, position, history, params, work,
                          hidden_out, current_kv_out, trace, shape,
                          max_precision, ranges, outputs_are_workspace);
}

void validate_compressed_attention_view_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision) {
  (void)work;
  (void)hidden_out;
  (void)current_kv_out;
  (void)trace;
  validate_contents_impl(input_bf16, position, history, params, shape,
                         max_precision);
}

void preflight_compressed_attention_view(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool outputs_are_workspace) {
  preflight_metadata_impl(input_bf16, position, history, params, work,
                          hidden_out, current_kv_out, trace, shape,
                          max_precision, ranges, outputs_are_workspace);
  validate_contents_impl(input_bf16, position, history, params, shape,
                         max_precision);
}

void run_compressed_attention_view(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistoryView history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work, std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionTrace* trace, CompressedAttentionShape shape,
    unsigned max_precision) {
  run_compressed_attention(input_bf16, position, history, params, work,
                           hidden_out, current_kv_out, trace, shape,
                           max_precision);
}

}  // namespace detail

void compressed_attention(std::span<const std::uint16_t> input,
                          std::uint32_t position,
                          CompressedAttentionHistory history,
                          CompressedAttentionParams params,
                          CompressedAttentionWorkspace work,
                          std::span<std::uint16_t> hidden_out,
                          std::span<std::uint16_t> current_kv_out) {
  detail::evaluate_compressed_attention(input, position, history, params, work,
                                        hidden_out, current_kv_out);
}

}  // namespace df::attn
