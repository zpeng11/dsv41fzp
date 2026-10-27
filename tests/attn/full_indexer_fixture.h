#pragma once

#include "df/attn/full_indexer.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <xmmintrin.h>

// P0051 shared Full indexer fixture. Only the public production header is
// included; callers supply the private shape and trace through shape_value<>()
// and trace<>(). The default private shape is 32/32/2/64.
namespace full_indexer_test {

namespace attn = df::attn;

inline constexpr std::size_t kPad = 4;
inline constexpr std::size_t kTopK = 512;
inline constexpr std::size_t kRope = df::core::kRopeDim;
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

struct Shape {
  std::size_t dim = 32;
  std::size_t q_rank = 32;
  std::size_t heads = 2;
  std::size_t index_head_dim = 64;

  bool operator==(const Shape&) const = default;
};

inline constexpr std::array<std::uint16_t, 16> kAnchors = {
    0x3F80u, 0xBF00u, 0x3F40u, 0xBB00u, 0x4040u, 0xC020u, 0x3B00u, 0x8000u,
    0x0000u, 0x3E80u, 0xBE80u, 0x4120u, 0xC120u, 0x3D80u, 0xBD80u, 0x4000u};

inline constexpr std::array<std::uint8_t, 8> kFp8Anchors = {
    0x38u, 0xB8u, 0x30u, 0xB0u, 0x3Cu, 0xBCu, 0x40u, 0xC0u};

inline std::uint16_t anchor(std::size_t index, std::size_t offset = 0) {
  return kAnchors[(index * 5 + offset) % kAnchors.size()];
}

class Inputs {
 public:
  Shape shape;
  std::uint32_t position = 7;

  // Borrowed read-only material.
  std::vector<std::uint16_t> x, qr, weights_proj;
  std::vector<std::uint8_t> wq_codes, wq_scales;
  std::vector<std::uint8_t> history_packed, history_scales;

  Inputs() { reset(); }
  explicit Inputs(Shape value, std::uint32_t position_ = 7)
      : shape(value), position(position_) {
    reset();
  }

  std::size_t rows() const { return (position + 1) / 2; }
  std::size_t q_width() const { return shape.heads * shape.index_head_dim; }
  std::size_t capacity() const { return std::min(kTopK, rows()); }
  std::size_t history_packed_size() const {
    return rows() * shape.index_head_dim / 2;
  }
  std::size_t history_scale_size() const {
    return rows() * shape.index_head_dim / 32;
  }

  void reset() {
    x.assign(shape.dim, 0);
    for (std::size_t index = 0; index < shape.dim; ++index)
      x[index] = anchor(index, 0);
    qr.assign(shape.q_rank, 0);
    for (std::size_t index = 0; index < shape.q_rank; ++index)
      qr[index] = anchor(index, 7);
    weights_proj.assign(shape.heads * shape.dim, 0);
    for (std::size_t index = 0; index < weights_proj.size(); ++index)
      weights_proj[index] = anchor(index, 3);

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
      wq_scales[index] = static_cast<std::uint8_t>(118 + (index * 3) % 3);

    history_packed.assign(history_packed_size(), 0);
    for (std::size_t row = 0; row < rows(); ++row)
      for (std::size_t byte = 0; byte < shape.index_head_dim / 2; ++byte)
        history_packed[row * (shape.index_head_dim / 2) + byte] =
            static_cast<std::uint8_t>(
                ((row * 53 + byte * 29 + 5 * 7) ^ (byte * 11)) & 0xFF);
    history_scales.assign(history_scale_size(), 0);
    for (std::size_t row = 0; row < rows(); ++row)
      for (std::size_t group = 0; group < shape.index_head_dim / 32; ++group)
        history_scales[row * (shape.index_head_dim / 32) + group] =
            static_cast<std::uint8_t>(125 + (row * 3 + 5) % 5);
  }

  std::span<const std::uint16_t> x_span() const {
    return {x.data(), shape.dim};
  }
  std::span<const std::uint16_t> qr_span() const {
    return {qr.data(), shape.q_rank};
  }
  std::span<const std::uint16_t> weights_proj_span() const {
    return {weights_proj.data(), shape.heads * shape.dim};
  }

  attn::FullIndexerHistory history() const {
    return {history_packed, history_scales};
  }
  attn::FullIndexerParams params() const {
    return {df::quant::Fp8Matrix{q_width(), shape.q_rank, wq_codes, wq_scales},
            weights_proj_span()};
  }

  void zero_history() {
    std::fill(history_packed.begin(), history_packed.end(), std::uint8_t{0});
    std::fill(history_scales.begin(), history_scales.end(), std::uint8_t{127});
  }
  void zero_weights_proj() {
    std::fill(weights_proj.begin(), weights_proj.end(), std::uint16_t{0});
  }
  void set_x(std::span<const std::uint16_t> values) {
    std::fill(x.begin(), x.end(), std::uint16_t{0});
    std::copy(values.begin(), values.end(), x.begin());
  }
  void set_qr(std::span<const std::uint16_t> values) {
    std::fill(qr.begin(), qr.end(), std::uint16_t{0});
    std::copy(values.begin(), values.end(), qr.begin());
  }
  void set_weights_proj(std::span<const std::uint16_t> values) {
    std::fill(weights_proj.begin(), weights_proj.end(), std::uint16_t{0});
    std::copy(values.begin(), values.end(), weights_proj.begin());
  }

  bool readonly_equal(const Inputs& other) const {
    return shape == other.shape && position == other.position &&
           x == other.x && qr == other.qr &&
           weights_proj == other.weights_proj && wq_codes == other.wq_codes &&
           wq_scales == other.wq_scales &&
           history_packed == other.history_packed &&
           history_scales == other.history_scales;
  }
};

class Arena {
 public:
  explicit Arena(const Inputs& inputs)
      : shape(inputs.shape),
        position(inputs.position),
        rows(inputs.rows()),
        capacity(inputs.capacity()) {
    q_codes.assign(shape.q_rank + kPad, 0);
    q_input_scales.assign(shape.q_rank / 32 + kPad, 0);
    w_accum.assign(shape.heads + kPad, 0);
    w_rope.assign(kRope + kPad, 0);
    for (std::vector<std::uint16_t>* field :
         {&work_projected, &work_rotated, &work_reconstructed})
      field->assign(inputs.q_width() + kPad, 0);
    work_q_packed.assign(inputs.q_width() / 2 + kPad, 0);
    work_q_scales.assign(inputs.q_width() / 32 + kPad, 0);
    work_weights_projected.assign(shape.heads + kPad, 0);
    work_weights_scaled.assign(shape.heads + kPad, 0);
    work_k_row.assign(shape.index_head_dim + kPad, 0);
    work_score.assign(rows + kPad, 0);
    work_selected.assign(capacity + kPad, 0);
    out_selected.assign(capacity + kPad, 0);
    tr_q_projected.assign(inputs.q_width() + kPad, 0);
    tr_q_rotated.assign(inputs.q_width() + kPad, 0);
    tr_q_packed.assign(inputs.q_width() / 2 + kPad, 0);
    tr_q_scales.assign(inputs.q_width() / 32 + kPad, 0);
    tr_weights_projected.assign(shape.heads + kPad, 0);
    tr_weights_scaled.assign(shape.heads + kPad, 0);
    tr_score.assign(rows + kPad, 0);
    reset();
  }

  Shape shape;
  std::uint32_t position = 0;
  std::size_t rows = 0, capacity = 0;

  // Production workspace, one padded buffer per field.
  std::vector<std::uint8_t> q_codes, q_input_scales;
  std::vector<std::uint32_t> w_accum, w_rope;
  std::vector<std::uint16_t> work_projected, work_rotated, work_reconstructed;
  std::vector<std::uint8_t> work_q_packed, work_q_scales;
  std::vector<std::uint16_t> work_weights_projected, work_weights_scaled;
  std::vector<std::uint16_t> work_k_row, work_score;
  std::vector<std::int32_t> work_selected;

  // Formal output.
  std::vector<std::int32_t> out_selected;

  // Observation buffers.
  std::vector<std::uint16_t> tr_q_projected, tr_q_rotated;
  std::vector<std::uint8_t> tr_q_packed, tr_q_scales;
  std::vector<std::uint16_t> tr_weights_projected, tr_weights_scaled;
  std::vector<std::uint16_t> tr_score;

  attn::FullIndexerWorkspace workspace() {
    attn::FullIndexerWorkspace result{};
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
    result.score_bf16 = work_score;
    result.selected = work_selected;
    return result;
  }

  attn::FullIndexerWorkspace workspace_exact() {
    attn::FullIndexerWorkspace result = workspace();
    if (rows == 0) {
      result.q_projection.input_codes = {};
      result.q_projection.input_scales = {};
      result.weights_projection.accumulator_bits = {};
      result.q_rope.rotated_bits = {};
      result.q_projected_bf16 = {};
      result.q_rotated_bf16 = {};
      result.q_reconstructed_bf16 = {};
      result.q_packed = {};
      result.q_scales = {};
      result.weights_projected_bf16 = {};
      result.weights_scaled_bf16 = {};
      result.k_row_bf16 = {};
      result.score_bf16 = {};
      result.selected = {};
      return result;
    }
    result.q_projection.input_codes =
        result.q_projection.input_codes.first(shape.q_rank);
    result.q_projection.input_scales =
        result.q_projection.input_scales.first(shape.q_rank / 32);
    result.weights_projection.accumulator_bits =
        result.weights_projection.accumulator_bits.first(shape.heads);
    result.q_rope.rotated_bits = result.q_rope.rotated_bits.first(kRope);
    result.q_projected_bf16 =
        result.q_projected_bf16.first(shape.heads * shape.index_head_dim);
    result.q_rotated_bf16 =
        result.q_rotated_bf16.first(shape.heads * shape.index_head_dim);
    result.q_reconstructed_bf16 =
        result.q_reconstructed_bf16.first(shape.heads * shape.index_head_dim);
    result.q_packed =
        result.q_packed.first(shape.heads * shape.index_head_dim / 2);
    result.q_scales =
        result.q_scales.first(shape.heads * shape.index_head_dim / 32);
    result.weights_projected_bf16 =
        result.weights_projected_bf16.first(shape.heads);
    result.weights_scaled_bf16 =
        result.weights_scaled_bf16.first(shape.heads);
    result.k_row_bf16 = result.k_row_bf16.first(shape.index_head_dim);
    result.score_bf16 = result.score_bf16.first(rows);
    result.selected = result.selected.first(capacity);
    return result;
  }

  std::span<std::int32_t> out() { return out_selected; }
  std::span<std::int32_t> out_exact() {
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
    result.score_bf16 = tr_score;
    return result;
  }

  template <class Trace>
  Trace trace_exact() {
    Trace result = trace<Trace>();
    if (rows == 0) {
      result.q_projected_bf16 = {};
      result.q_rotated_bf16 = {};
      result.q_packed = {};
      result.q_scales = {};
      result.weights_projected_bf16 = {};
      result.weights_scaled_bf16 = {};
      result.score_bf16 = {};
      return result;
    }
    result.q_projected_bf16 =
        result.q_projected_bf16.first(shape.heads * shape.index_head_dim);
    result.q_rotated_bf16 =
        result.q_rotated_bf16.first(shape.heads * shape.index_head_dim);
    result.q_packed =
        result.q_packed.first(shape.heads * shape.index_head_dim / 2);
    result.q_scales =
        result.q_scales.first(shape.heads * shape.index_head_dim / 32);
    result.weights_projected_bf16 =
        result.weights_projected_bf16.first(shape.heads);
    result.weights_scaled_bf16 =
        result.weights_scaled_bf16.first(shape.heads);
    result.score_bf16 = result.score_bf16.first(rows);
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
    std::fill(q_codes.begin(), q_codes.end(), kFill8);
    std::fill(q_input_scales.begin(), q_input_scales.end(), kFill8);
    std::fill(w_accum.begin(), w_accum.end(), kFill32);
    std::fill(w_rope.begin(), w_rope.end(), kFill32);
    for (std::vector<std::uint16_t>* field :
         {&work_projected, &work_rotated, &work_reconstructed,
          &work_weights_projected, &work_weights_scaled, &work_k_row,
          &work_score, &tr_q_projected, &tr_q_rotated, &tr_weights_projected,
          &tr_weights_scaled, &tr_score})
      std::fill(field->begin(), field->end(), kFill16);
    for (std::vector<std::uint8_t>* field :
         {&work_q_packed, &work_q_scales, &tr_q_packed, &tr_q_scales})
      std::fill(field->begin(), field->end(), kFill8);
    std::fill(work_selected.begin(), work_selected.end(),
              static_cast<std::int32_t>(kFill32));
    std::fill(out_selected.begin(), out_selected.end(),
              static_cast<std::int32_t>(kFill32));
  }

  bool tails_intact() const {
    return tail_is(q_codes, rows ? shape.q_rank : 0) &&
           tail_is(q_input_scales, rows ? shape.q_rank / 32 : 0) &&
           tail_is(w_accum, rows ? shape.heads : 0) &&
           tail_is(w_rope, rows ? kRope : 0) &&
           tail_is(work_projected, rows ? shape.heads * shape.index_head_dim : 0) &&
           tail_is(work_rotated, rows ? shape.heads * shape.index_head_dim : 0) &&
           tail_is(work_reconstructed,
                   rows ? shape.heads * shape.index_head_dim : 0) &&
           tail_is(work_q_packed,
                   rows ? shape.heads * shape.index_head_dim / 2 : 0) &&
           tail_is(work_q_scales,
                   rows ? shape.heads * shape.index_head_dim / 32 : 0) &&
           tail_is(work_weights_projected, rows ? shape.heads : 0) &&
           tail_is(work_weights_scaled, rows ? shape.heads : 0) &&
           tail_is(work_k_row, rows ? shape.index_head_dim : 0) &&
           tail_is(work_score, rows) &&
           tail_is(work_selected, capacity) &&
           tail_is(out_selected, capacity) &&
           tail_is(tr_q_projected,
                   rows ? shape.heads * shape.index_head_dim : 0) &&
           tail_is(tr_q_rotated,
                   rows ? shape.heads * shape.index_head_dim : 0) &&
           tail_is(tr_q_packed,
                   rows ? shape.heads * shape.index_head_dim / 2 : 0) &&
           tail_is(tr_q_scales,
                   rows ? shape.heads * shape.index_head_dim / 32 : 0) &&
           tail_is(tr_weights_projected, rows ? shape.heads : 0) &&
           tail_is(tr_weights_scaled, rows ? shape.heads : 0) &&
           tail_is(tr_score, rows);
  }

  bool workspace_equal(const Arena& other) const {
    return q_codes == other.q_codes && q_input_scales == other.q_input_scales &&
           w_accum == other.w_accum && w_rope == other.w_rope &&
           work_projected == other.work_projected &&
           work_rotated == other.work_rotated &&
           work_reconstructed == other.work_reconstructed &&
           work_q_packed == other.work_q_packed &&
           work_q_scales == other.work_q_scales &&
           work_weights_projected == other.work_weights_projected &&
           work_weights_scaled == other.work_weights_scaled &&
           work_k_row == other.work_k_row && work_score == other.work_score &&
           work_selected == other.work_selected;
  }
  bool output_equal(const Arena& other) const {
    return out_selected == other.out_selected;
  }
  bool trace_equal(const Arena& other) const {
    return tr_q_projected == other.tr_q_projected &&
           tr_q_rotated == other.tr_q_rotated &&
           tr_q_packed == other.tr_q_packed &&
           tr_q_scales == other.tr_q_scales &&
           tr_weights_projected == other.tr_weights_projected &&
           tr_weights_scaled == other.tr_weights_scaled &&
           tr_score == other.tr_score;
  }
  bool full_equal(const Arena& other) const {
    return shape == other.shape && position == other.position &&
           workspace_equal(other) && output_equal(other) && trace_equal(other);
  }

  static bool tail_is(const std::vector<std::uint32_t>& values,
                      std::size_t used) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                       values.end(), [](std::uint32_t value) {
                         return value == kFill32;
                       });
  }
  static bool tail_is(const std::vector<std::uint16_t>& values,
                      std::size_t used) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                       values.end(), [](std::uint16_t value) {
                         return value == kFill16;
                       });
  }
  static bool tail_is(const std::vector<std::uint8_t>& values,
                      std::size_t used) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                       values.end(), [](std::uint8_t value) {
                         return value == kFill8;
                       });
  }
  static bool tail_is(const std::vector<std::int32_t>& values,
                      std::size_t used) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                       values.end(), [](std::int32_t value) {
                         return value == static_cast<std::int32_t>(kFill32);
                       });
  }
};

}  // namespace full_indexer_test
