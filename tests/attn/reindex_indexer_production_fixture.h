#pragma once

#include "df/attn/candidate_pool.h"
#include "df/attn/full_indexer.h"
#include "df/attn/reindex_indexer.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <utility>
#include <vector>
#include <xmmintrin.h>

// P0056 shared production fixture. Only public production headers are
// included; private shapes and traces are supplied by the caller through
// shape_value<>() and trace<>(). The default retrieval shape is 32/32/2/64.
// Ordinary and trace entries can reuse one arena; a trace never feeds
// production values. The protocol executor and the scalar consumer/contract
// suites share this material and storage builder.
namespace reindex_indexer_test {

namespace attn = df::attn;

inline constexpr std::size_t kPad = 4;
inline constexpr std::size_t kRope = df::core::kRopeDim;
inline constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
inline constexpr std::size_t kTopkBlocks = attn::kCandidateTopkBlocks;
inline constexpr std::size_t kTopk = attn::kFullIndexerTopk;
inline constexpr std::uint32_t kContext = attn::kFullIndexerContext;
inline constexpr std::uint16_t kFill16 = 0xA55Au;
inline constexpr std::uint32_t kFill32 = 0xA55AA55Au;
inline constexpr std::uint8_t kFill8 = 0xA5u;

class MxcsrRestore {
 public:
  MxcsrRestore() : saved_(_mm_getcsr()) {}
  ~MxcsrRestore() { _mm_setcsr(saved_); }
  MxcsrRestore(const MxcsrRestore&) = delete;
  MxcsrRestore& operator=(const MxcsrRestore&) = delete;

 private:
  unsigned saved_;
};

struct ReindexShape {
  std::size_t dim = 32;
  std::size_t q_rank = 32;
  std::size_t heads = 2;
  std::size_t index_head_dim = 64;

  bool operator==(const ReindexShape&) const = default;
};

inline constexpr std::array<std::uint16_t, 16> kAnchors = {
    0x3F80u, 0xBF00u, 0x3F40u, 0xBB00u, 0x4040u, 0xC020u, 0x3B00u, 0x8000u,
    0x0000u, 0x3E80u, 0xBE80u, 0x4120u, 0xC120u, 0x3D80u, 0xBD80u, 0x4000u};

inline constexpr std::array<std::uint8_t, 8> kFp8Anchors = {
    0x38u, 0xB8u, 0x30u, 0xB0u, 0x3Cu, 0xBCu, 0x40u, 0xC0u};

inline constexpr std::array<std::uint16_t, 4> kPositive = {
    0x3F80u, 0x3F00u, 0x3E80u, 0x4000u};

inline std::uint16_t anchor(std::size_t index, std::size_t offset = 0) {
  return kAnchors[(index * 5 + offset) % kAnchors.size()];
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                     values.end(), [fill](T value) { return value == fill; });
}

template <class T>
bool any_not_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

template <class T>
bool prefix_equal(const std::vector<T>& left, const std::vector<T>& right,
                  std::size_t count) {
  return std::equal(left.begin(),
                    left.begin() + static_cast<std::ptrdiff_t>(count),
                    right.begin());
}

inline std::vector<std::uint16_t> matrix_material(std::size_t rows,
                                                   std::size_t columns,
                                                   std::size_t offset = 0) {
  std::vector<std::uint16_t> values(rows * columns, 0);
  for (std::size_t row = 0; row < rows; ++row) {
    const std::size_t base = row * columns;
    for (std::size_t column = 0; column < columns; ++column) {
      const std::size_t index =
          (row * 7 + column * 3 + (row / 16) * 5 + offset) % kAnchors.size();
      std::uint16_t value = kAnchors[index];
      if (column == (row * 5 + offset) % columns)
        value = kPositive[(row + offset) % kPositive.size()];
      else if (columns > 1 && column == (row * 11 + offset + 1) % columns)
        value = static_cast<std::uint16_t>(
            kAnchors[(row + offset + 1) % kAnchors.size()] | 0x8000u);
      values[base + column] = value;
    }
  }
  return values;
}

class ReindexInputs {
 public:
  ReindexShape shape;
  std::uint32_t position = 7;

  // Borrowed read-only material.
  std::vector<std::uint16_t> x, qr, weights;
  std::vector<std::uint8_t> wq_codes, wq_scales;
  std::vector<std::uint8_t> history_packed, history_scales;
  std::vector<std::int32_t> blocks;

  ReindexInputs() { reset(); }
  explicit ReindexInputs(ReindexShape value, std::uint32_t position_ = 7)
      : shape(value), position(position_) {
    reset();
  }
  ReindexInputs(ReindexShape value, std::uint32_t position_,
                std::vector<std::int32_t> blocks_)
      : shape(value), position(position_) {
    reset();
    set_blocks(std::move(blocks_));
  }

  std::size_t rows() const { return static_cast<std::size_t>(position) + 1; }
  std::size_t q_width() const { return shape.heads * shape.index_head_dim; }
  std::size_t packed_stride() const { return shape.index_head_dim / 2; }
  std::size_t scale_stride() const { return shape.index_head_dim / 32; }
  std::size_t block_count() const {
    return (rows() + kBlockSize - 1) / kBlockSize;
  }
  std::size_t block_limit() const {
    return std::min(kTopkBlocks, block_count());
  }
  std::size_t capacity() const { return std::min(kTopk, rows()); }
  // Contract pool size derived from the position and model limits.
  std::size_t pool_size() const {
    const std::size_t latest = (rows() - 1) / kBlockSize;
    return (block_limit() - 1) * kBlockSize +
           (rows() - latest * kBlockSize);
  }
  std::size_t slot_count() const { return pool_size(); }

  std::span<const std::uint16_t> x_span() const {
    return {x.data(), x.size()};
  }
  std::span<const std::uint16_t> qr_span() const {
    return {qr.data(), qr.size()};
  }
  std::span<const std::uint16_t> weights_span() const {
    return {weights.data(), weights.size()};
  }

  attn::FullIndexerHistory history() const {
    return {history_packed, history_scales};
  }
  attn::FullIndexerParams params() const {
    return {df::quant::Fp8Matrix{q_width(), shape.q_rank, wq_codes, wq_scales},
            weights_span()};
  }
  attn::CandidatePool pool() const {
    return {position, rows(), blocks};
  }

  std::vector<std::int32_t> pool_slots() const {
    std::vector<std::int32_t> slots;
    slots.reserve(pool_size());
    for (const std::int32_t block : blocks) {
      if (block < 0) continue;
      const std::size_t start =
          static_cast<std::size_t>(block) * kBlockSize;
      if (start >= rows()) continue;
      const std::size_t stop = std::min(start + kBlockSize, rows());
      for (std::size_t slot = start; slot < stop; ++slot)
        slots.push_back(static_cast<std::int32_t>(slot));
    }
    return slots;
  }

  void set_blocks(std::vector<std::int32_t> value) {
    blocks = std::move(value);
  }

  void reset() {
    x.assign(shape.dim, 0);
    for (std::size_t index = 0; index < shape.dim; ++index)
      x[index] = anchor(index, 0);
    qr.assign(shape.q_rank, 0);
    for (std::size_t index = 0; index < shape.q_rank; ++index)
      qr[index] = anchor(index, 7);
    weights.assign(shape.heads * shape.dim, 0);
    for (std::size_t index = 0; index < weights.size(); ++index)
      weights[index] = anchor(index, 3);

    const std::size_t matrix_rows = q_width();
    const std::size_t matrix_columns = shape.q_rank;
    wq_codes.assign(matrix_rows * matrix_columns, 0);
    for (std::size_t row = 0; row < matrix_rows; ++row) {
      const std::size_t base = row * matrix_columns;
      for (std::size_t step = 0; step < kFp8Anchors.size(); ++step)
        wq_codes[base + (row * 37 + step * 101) % matrix_columns] =
            kFp8Anchors[step];
    }
    wq_scales.assign((matrix_rows / 32) * (matrix_columns / 32), 0);
    for (std::size_t index = 0; index < wq_scales.size(); ++index)
      wq_scales[index] = static_cast<std::uint8_t>(118 + (index * 3) % 5);

    history_packed.assign(rows() * packed_stride(), 0);
    history_scales.assign(rows() * scale_stride(), 0);
    for (std::size_t row = 0; row < rows(); ++row) {
      for (std::size_t byte = 0; byte < packed_stride(); ++byte)
        history_packed[row * packed_stride() + byte] =
            static_cast<std::uint8_t>(
                ((row * 53 + byte * 29 + 5 * 7) ^ (byte * 11)) & 0xFF);
      for (std::size_t group = 0; group < scale_stride(); ++group)
        history_scales[row * scale_stride() + group] =
            static_cast<std::uint8_t>(125 + (row * 3 + 5) % 5);
    }

    blocks.assign(block_limit(), 0);
    std::iota(blocks.begin(), blocks.end(), std::int32_t{0});
  }

  void zero_history() {
    std::fill(history_packed.begin(), history_packed.end(), std::uint8_t{0});
    std::fill(history_scales.begin(), history_scales.end(), std::uint8_t{127});
  }
  void zero_weights() {
    std::fill(weights.begin(), weights.end(), std::uint16_t{0});
  }
  void zero_material() {
    std::fill(x.begin(), x.end(), std::uint16_t{0});
    std::fill(qr.begin(), qr.end(), std::uint16_t{0});
    std::fill(weights.begin(), weights.end(), std::uint16_t{0});
    std::fill(wq_codes.begin(), wq_codes.end(), std::uint8_t{0});
    std::fill(wq_scales.begin(), wq_scales.end(), std::uint8_t{127});
    zero_history();
  }

  bool readonly_equal(const ReindexInputs& other) const {
    return shape == other.shape && position == other.position && x == other.x &&
           qr == other.qr && weights == other.weights &&
           wq_codes == other.wq_codes && wq_scales == other.wq_scales &&
           history_packed == other.history_packed &&
           history_scales == other.history_scales && blocks == other.blocks;
  }
};

using Inputs = ReindexInputs;

class ReindexArena {
 public:
  ReindexShape shape;
  std::uint32_t position = 0;
  std::size_t rows = 0, capacity = 0, pool_size = 0, block_count = 0,
              block_limit = 0;

  // Nested production workspace, one padded buffer per field.
  std::vector<std::uint8_t> q_codes, q_input_scales;
  std::vector<std::uint32_t> w_accum, w_rope;
  std::vector<std::uint16_t> work_projected, work_rotated,
      work_reconstructed;
  std::vector<std::uint8_t> work_q_packed, work_q_scales;
  std::vector<std::uint16_t> work_weights_projected, work_weights_scaled;
  std::vector<std::uint16_t> work_k_row;
  std::vector<std::uint16_t> work_pool_score;
  std::vector<std::int32_t> work_pool_slots;
  std::vector<std::int32_t> work_selected;

  // Formal output.
  std::vector<std::int32_t> out_selected;

  // Observation buffers.
  std::vector<std::uint16_t> tr_q_projected, tr_q_rotated;
  std::vector<std::uint8_t> tr_q_packed, tr_q_scales;
  std::vector<std::uint16_t> tr_weights_projected, tr_weights_scaled;
  std::vector<std::uint16_t> tr_pool_score;
  std::vector<std::int32_t> tr_pool_slots;

  explicit ReindexArena(const ReindexInputs& inputs)
      : shape(inputs.shape),
        position(inputs.position),
        rows(inputs.rows()),
        capacity(inputs.capacity()),
        pool_size(inputs.pool_size()),
        block_count(inputs.block_count()),
        block_limit(inputs.block_limit()) {
    const std::size_t q_width = inputs.q_width();
    q_codes.assign(shape.q_rank + kPad, 0);
    q_input_scales.assign(shape.q_rank / 32 + kPad, 0);
    w_accum.assign(shape.heads + kPad, 0);
    w_rope.assign(kRope + kPad, 0);
    for (std::vector<std::uint16_t>* field :
         {&work_projected, &work_rotated, &work_reconstructed})
      field->assign(q_width + kPad, 0);
    work_q_packed.assign(q_width / 2 + kPad, 0);
    work_q_scales.assign(q_width / 32 + kPad, 0);
    work_weights_projected.assign(shape.heads + kPad, 0);
    work_weights_scaled.assign(shape.heads + kPad, 0);
    work_k_row.assign(shape.index_head_dim + kPad, 0);
    work_pool_score.assign(pool_size + kPad, 0);
    work_pool_slots.assign(pool_size + kPad, 0);
    work_selected.assign(capacity + kPad, 0);
    out_selected.assign(capacity + kPad, 0);
    tr_q_projected.assign(q_width + kPad, 0);
    tr_q_rotated.assign(q_width + kPad, 0);
    tr_q_packed.assign(q_width / 2 + kPad, 0);
    tr_q_scales.assign(q_width / 32 + kPad, 0);
    tr_weights_projected.assign(shape.heads + kPad, 0);
    tr_weights_scaled.assign(shape.heads + kPad, 0);
    tr_pool_score.assign(pool_size + kPad, 0);
    tr_pool_slots.assign(pool_size + kPad, 0);
    reset();
  }

  attn::ReindexIndexerWorkspace workspace() {
    attn::ReindexIndexerWorkspace result{};
    result.q_projection.input_codes = q_codes;
    result.q_projection.input_scales = q_input_scales;
    result.weights_projection.accumulator_bits = w_accum;
    result.q_rope.rotated_bits = w_rope;
    result.q_projected_bf16 = work_projected;
    result.q_rotated_bf16 = work_rotated;
    result.q_reconstructed_bf16 = work_reconstructed;
    result.q_packed = work_q_packed;
    result.q_scales = work_q_scales;
    result.weights_projected_bf16 = work_weights_projected;
    result.weights_scaled_bf16 = work_weights_scaled;
    result.k_row_bf16 = work_k_row;
    result.pool_score_bf16 = work_pool_score;
    result.pool_slots = work_pool_slots;
    result.selected = work_selected;
    return result;
  }

  attn::ReindexIndexerWorkspace workspace_exact() {
    attn::ReindexIndexerWorkspace result = workspace();
    const std::size_t q_width = shape.heads * shape.index_head_dim;
    result.q_projection.input_codes =
        result.q_projection.input_codes.first(shape.q_rank);
    result.q_projection.input_scales =
        result.q_projection.input_scales.first(shape.q_rank / 32);
    result.weights_projection.accumulator_bits =
        result.weights_projection.accumulator_bits.first(shape.heads);
    result.q_rope.rotated_bits = result.q_rope.rotated_bits.first(kRope);
    result.q_projected_bf16 = result.q_projected_bf16.first(q_width);
    result.q_rotated_bf16 = result.q_rotated_bf16.first(q_width);
    result.q_reconstructed_bf16 =
        result.q_reconstructed_bf16.first(q_width);
    result.q_packed = result.q_packed.first(q_width / 2);
    result.q_scales = result.q_scales.first(q_width / 32);
    result.weights_projected_bf16 =
        result.weights_projected_bf16.first(shape.heads);
    result.weights_scaled_bf16 =
        result.weights_scaled_bf16.first(shape.heads);
    result.k_row_bf16 = result.k_row_bf16.first(shape.index_head_dim);
    result.pool_score_bf16 = result.pool_score_bf16.first(pool_size);
    result.pool_slots = result.pool_slots.first(pool_size);
    result.selected = result.selected.first(capacity);
    return result;
  }

  std::span<std::int32_t> selected_out() { return out_selected; }
  std::span<std::int32_t> selected_out_exact() {
    return std::span<std::int32_t>(out_selected).first(capacity);
  }

  template <class Trace>
  Trace trace() {
    Trace result{};
    result.q_projected_bf16 = tr_q_projected;
    result.q_rotated_bf16 = tr_q_rotated;
    result.q_packed = tr_q_packed;
    result.q_scales = tr_q_scales;
    result.weights_projected_bf16 = tr_weights_projected;
    result.weights_scaled_bf16 = tr_weights_scaled;
    result.pool_slots = tr_pool_slots;
    result.pool_score_bf16 = tr_pool_score;
    return result;
  }

  template <class Trace>
  Trace trace_exact() {
    Trace result = trace<Trace>();
    const std::size_t q_width = shape.heads * shape.index_head_dim;
    result.q_projected_bf16 = result.q_projected_bf16.first(q_width);
    result.q_rotated_bf16 = result.q_rotated_bf16.first(q_width);
    result.q_packed = result.q_packed.first(q_width / 2);
    result.q_scales = result.q_scales.first(q_width / 32);
    result.weights_projected_bf16 =
        result.weights_projected_bf16.first(shape.heads);
    result.weights_scaled_bf16 =
        result.weights_scaled_bf16.first(shape.heads);
    result.pool_slots = result.pool_slots.first(pool_size);
    result.pool_score_bf16 = result.pool_score_bf16.first(pool_size);
    return result;
  }

  template <class ShapeT>
  ShapeT shape_value() const {
    ShapeT result{};
    result.dim = shape.dim;
    result.q_rank = shape.q_rank;
    result.heads = shape.heads;
    result.index_head_dim = shape.index_head_dim;
    return result;
  }

  void reset() {
    for (std::vector<std::uint8_t>* field :
         {&q_codes, &q_input_scales, &work_q_packed, &work_q_scales,
          &tr_q_packed, &tr_q_scales})
      std::fill(field->begin(), field->end(), kFill8);
    for (std::vector<std::uint32_t>* field : {&w_accum, &w_rope})
      std::fill(field->begin(), field->end(), kFill32);
    for (std::vector<std::uint16_t>* field :
         {&work_projected, &work_rotated, &work_reconstructed,
          &work_weights_projected, &work_weights_scaled, &work_k_row,
          &work_pool_score, &tr_q_projected, &tr_q_rotated,
          &tr_weights_projected, &tr_weights_scaled, &tr_pool_score})
      std::fill(field->begin(), field->end(), kFill16);
    for (std::vector<std::int32_t>* field :
         {&work_pool_slots, &work_selected, &out_selected, &tr_pool_slots})
      std::fill(field->begin(), field->end(),
                static_cast<std::int32_t>(kFill32));
  }

  bool tails_intact() const {
    const std::size_t q_width = shape.heads * shape.index_head_dim;
    return tail_is(q_codes, shape.q_rank, kFill8) &&
           tail_is(q_input_scales, shape.q_rank / 32, kFill8) &&
           tail_is(w_accum, shape.heads, kFill32) &&
           tail_is(w_rope, kRope, kFill32) &&
           tail_is(work_projected, q_width, kFill16) &&
           tail_is(work_rotated, q_width, kFill16) &&
           tail_is(work_reconstructed, q_width, kFill16) &&
           tail_is(work_q_packed, q_width / 2, kFill8) &&
           tail_is(work_q_scales, q_width / 32, kFill8) &&
           tail_is(work_weights_projected, shape.heads, kFill16) &&
           tail_is(work_weights_scaled, shape.heads, kFill16) &&
           tail_is(work_k_row, shape.index_head_dim, kFill16) &&
           tail_is(work_pool_score, pool_size, kFill16) &&
           tail_is(work_pool_slots, pool_size,
                   static_cast<std::int32_t>(kFill32)) &&
           tail_is(work_selected, capacity,
                   static_cast<std::int32_t>(kFill32)) &&
           tail_is(out_selected, capacity,
                   static_cast<std::int32_t>(kFill32)) &&
           tail_is(tr_q_projected, q_width, kFill16) &&
           tail_is(tr_q_rotated, q_width, kFill16) &&
           tail_is(tr_q_packed, q_width / 2, kFill8) &&
           tail_is(tr_q_scales, q_width / 32, kFill8) &&
           tail_is(tr_weights_projected, shape.heads, kFill16) &&
           tail_is(tr_weights_scaled, shape.heads, kFill16) &&
           tail_is(tr_pool_score, pool_size, kFill16) &&
           tail_is(tr_pool_slots, pool_size,
                   static_cast<std::int32_t>(kFill32));
  }

  bool workspace_equal(const ReindexArena& other) const {
    return q_codes == other.q_codes && q_input_scales == other.q_input_scales &&
           w_accum == other.w_accum && w_rope == other.w_rope &&
           work_projected == other.work_projected &&
           work_rotated == other.work_rotated &&
           work_reconstructed == other.work_reconstructed &&
           work_q_packed == other.work_q_packed &&
           work_q_scales == other.work_q_scales &&
           work_weights_projected == other.work_weights_projected &&
           work_weights_scaled == other.work_weights_scaled &&
           work_k_row == other.work_k_row &&
           work_pool_score == other.work_pool_score &&
           work_pool_slots == other.work_pool_slots &&
           work_selected == other.work_selected;
  }
  bool output_equal(const ReindexArena& other) const {
    return out_selected == other.out_selected;
  }
  bool trace_equal(const ReindexArena& other) const {
    return tr_q_projected == other.tr_q_projected &&
           tr_q_rotated == other.tr_q_rotated &&
           tr_q_packed == other.tr_q_packed &&
           tr_q_scales == other.tr_q_scales &&
           tr_weights_projected == other.tr_weights_projected &&
           tr_weights_scaled == other.tr_weights_scaled &&
           tr_pool_score == other.tr_pool_score &&
           tr_pool_slots == other.tr_pool_slots;
  }
  bool full_equal(const ReindexArena& other) const {
    return shape == other.shape && position == other.position &&
           workspace_equal(other) && output_equal(other) && trace_equal(other);
  }
};

using Arena = ReindexArena;

}  // namespace reindex_indexer_test
