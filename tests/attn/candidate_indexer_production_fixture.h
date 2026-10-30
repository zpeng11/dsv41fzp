#pragma once

#include "df/attn/candidate_indexer.h"
#include "df/attn/ratio1_index_k.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <xmmintrin.h>

// P0055 shared production fixture. Only the two public production headers are
// included; private shapes and traces are supplied by the caller through
// shape_value<>() and trace<>(). The row shape defaults to 32/64/64 and the
// retrieval shape to 32/32/2/64. Both ordinary and trace entries can reuse one
// arena; a trace never feeds production values.
namespace candidate_indexer_test {

namespace attn = df::attn;

inline constexpr std::size_t kPad = 4;
inline constexpr std::size_t kRope = df::core::kRopeDim;
inline constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
inline constexpr std::size_t kTopkBlocks = attn::kCandidateTopkBlocks;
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

struct Ratio1Shape {
  std::size_t dim = 32;
  std::size_t head_dim = 64;
  std::size_t index_head_dim = 64;

  bool operator==(const Ratio1Shape&) const = default;
};

struct CandidateShape {
  std::size_t dim = 32;
  std::size_t q_rank = 32;
  std::size_t heads = 2;
  std::size_t index_head_dim = 64;

  bool operator==(const CandidateShape&) const = default;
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

class Ratio1Inputs {
 public:
  Ratio1Shape shape;
  std::uint32_t position = 7;

  // Borrowed read-only material.
  std::vector<std::uint16_t> x, wkv, norm, wk, k_norm;

  Ratio1Inputs() { reset(); }
  explicit Ratio1Inputs(Ratio1Shape value, std::uint32_t position_ = 7)
      : shape(value), position(position_) {
    reset();
  }

  void reset() {
    x.assign(shape.dim, 0);
    for (std::size_t index = 0; index < shape.dim; ++index)
      x[index] = anchor(index, 0);
    wkv = matrix_material(shape.head_dim, shape.dim, 1);
    norm.assign(shape.head_dim, 0);
    for (std::size_t index = 0; index < shape.head_dim; ++index)
      norm[index] = kPositive[(index + 2) % kPositive.size()];
    wk = matrix_material(shape.index_head_dim, shape.head_dim, 3);
    k_norm.assign(shape.index_head_dim, 0);
    for (std::size_t index = 0; index < shape.index_head_dim; ++index)
      k_norm[index] = kPositive[(index + 4) % kPositive.size()];
  }

  void zero_material() {
    std::fill(x.begin(), x.end(), std::uint16_t{0});
    std::fill(wkv.begin(), wkv.end(), std::uint16_t{0});
    std::fill(norm.begin(), norm.end(), std::uint16_t{0});
    std::fill(wk.begin(), wk.end(), std::uint16_t{0});
    std::fill(k_norm.begin(), k_norm.end(), std::uint16_t{0});
  }

  std::span<const std::uint16_t> x_span() const {
    return {x.data(), shape.dim};
  }
  std::span<const std::uint16_t> wkv_span() const {
    return {wkv.data(), shape.head_dim * shape.dim};
  }
  std::span<const std::uint16_t> norm_span() const {
    return {norm.data(), shape.head_dim};
  }
  std::span<const std::uint16_t> wk_span() const {
    return {wk.data(), shape.index_head_dim * shape.head_dim};
  }
  std::span<const std::uint16_t> k_norm_span() const {
    return {k_norm.data(), shape.index_head_dim};
  }

  attn::Ratio1IndexKParams params() const {
    return {wkv_span(), norm_span(), wk_span(), k_norm_span()};
  }

  bool readonly_equal(const Ratio1Inputs& other) const {
    return shape == other.shape && position == other.position && x == other.x &&
           wkv == other.wkv && norm == other.norm && wk == other.wk &&
           k_norm == other.k_norm;
  }
};

class Ratio1Arena {
 public:
  Ratio1Shape shape;
  std::uint32_t position = 0;

  // Production workspace, one padded buffer per field.
  std::vector<std::uint32_t> w_projection, w_norm_normalized, w_norm_weighted;
  std::vector<std::uint32_t> w_index_projection, w_index_normalized,
      w_index_weighted;
  std::vector<std::uint32_t> w_rope;
  std::vector<std::uint16_t> work_projected, work_latent;
  std::vector<std::uint16_t> work_index_projected, work_index_normalized,
      work_index_rotated;
  std::vector<std::uint8_t> work_packed, work_scales;

  // Formal output and observation buffers.
  std::vector<std::uint8_t> out_packed, out_scales;
  std::vector<std::uint16_t> tr_projected, tr_latent;
  std::vector<std::uint16_t> tr_index_projected, tr_index_normalized,
      tr_index_rotated;

  explicit Ratio1Arena(const Ratio1Inputs& inputs)
      : shape(inputs.shape), position(inputs.position) {
    w_projection.assign(shape.head_dim + kPad, 0);
    w_norm_normalized.assign(shape.head_dim + kPad, 0);
    w_norm_weighted.assign(shape.head_dim + kPad, 0);
    w_index_projection.assign(shape.index_head_dim + kPad, 0);
    w_index_normalized.assign(shape.index_head_dim + kPad, 0);
    w_index_weighted.assign(shape.index_head_dim + kPad, 0);
    w_rope.assign(kRope + kPad, 0);
    work_projected.assign(shape.head_dim + kPad, 0);
    work_latent.assign(shape.head_dim + kPad, 0);
    work_index_projected.assign(shape.index_head_dim + kPad, 0);
    work_index_normalized.assign(shape.index_head_dim + kPad, 0);
    work_index_rotated.assign(shape.index_head_dim + kPad, 0);
    work_packed.assign(shape.index_head_dim / 2 + kPad, 0);
    work_scales.assign(shape.index_head_dim / 32 + kPad, 0);
    out_packed.assign(shape.index_head_dim / 2 + kPad, 0);
    out_scales.assign(shape.index_head_dim / 32 + kPad, 0);
    tr_projected.assign(shape.head_dim + kPad, 0);
    tr_latent.assign(shape.head_dim + kPad, 0);
    tr_index_projected.assign(shape.index_head_dim + kPad, 0);
    tr_index_normalized.assign(shape.index_head_dim + kPad, 0);
    tr_index_rotated.assign(shape.index_head_dim + kPad, 0);
    reset();
  }

  attn::Ratio1IndexKWorkspace workspace() {
    attn::Ratio1IndexKWorkspace result{};
    result.projection.accumulator_bits = w_projection;
    result.index_projection.accumulator_bits = w_index_projection;
    result.norm.normalized_bits = w_norm_normalized;
    result.norm.weighted_bits = w_norm_weighted;
    result.index_norm.normalized_bits = w_index_normalized;
    result.index_norm.weighted_bits = w_index_weighted;
    result.rope.rotated_bits = w_rope;
    result.projected_bf16 = work_projected;
    result.latent_bf16 = work_latent;
    result.index_projected_bf16 = work_index_projected;
    result.index_normalized_bf16 = work_index_normalized;
    result.index_rotated_bf16 = work_index_rotated;
    result.packed = work_packed;
    result.scales = work_scales;
    return result;
  }

  attn::Ratio1IndexKWorkspace workspace_exact() {
    attn::Ratio1IndexKWorkspace result = workspace();
    result.projection.accumulator_bits =
        result.projection.accumulator_bits.first(shape.head_dim);
    result.index_projection.accumulator_bits =
        result.index_projection.accumulator_bits.first(shape.index_head_dim);
    result.norm.normalized_bits =
        result.norm.normalized_bits.first(shape.head_dim);
    result.norm.weighted_bits =
        result.norm.weighted_bits.first(shape.head_dim);
    result.index_norm.normalized_bits =
        result.index_norm.normalized_bits.first(shape.index_head_dim);
    result.index_norm.weighted_bits =
        result.index_norm.weighted_bits.first(shape.index_head_dim);
    result.rope.rotated_bits = result.rope.rotated_bits.first(kRope);
    result.projected_bf16 = result.projected_bf16.first(shape.head_dim);
    result.latent_bf16 = result.latent_bf16.first(shape.head_dim);
    result.index_projected_bf16 =
        result.index_projected_bf16.first(shape.index_head_dim);
    result.index_normalized_bf16 =
        result.index_normalized_bf16.first(shape.index_head_dim);
    result.index_rotated_bf16 =
        result.index_rotated_bf16.first(shape.index_head_dim);
    result.packed = result.packed.first(shape.index_head_dim / 2);
    result.scales = result.scales.first(shape.index_head_dim / 32);
    return result;
  }

  std::span<std::uint8_t> packed_out() { return out_packed; }
  std::span<std::uint8_t> scales_out() { return out_scales; }
  std::span<std::uint8_t> packed_out_exact() {
    return std::span<std::uint8_t>(out_packed).first(shape.index_head_dim / 2);
  }
  std::span<std::uint8_t> scales_out_exact() {
    return std::span<std::uint8_t>(out_scales).first(shape.index_head_dim / 32);
  }

  template <class Trace>
  Trace trace() {
    Trace result{};
    result.projected_bf16 = tr_projected;
    result.latent_bf16 = tr_latent;
    result.index_projected_bf16 = tr_index_projected;
    result.index_normalized_bf16 = tr_index_normalized;
    result.index_rotated_bf16 = tr_index_rotated;
    return result;
  }

  template <class Trace>
  Trace trace_exact() {
    Trace result = trace<Trace>();
    result.projected_bf16 = result.projected_bf16.first(shape.head_dim);
    result.latent_bf16 = result.latent_bf16.first(shape.head_dim);
    result.index_projected_bf16 =
        result.index_projected_bf16.first(shape.index_head_dim);
    result.index_normalized_bf16 =
        result.index_normalized_bf16.first(shape.index_head_dim);
    result.index_rotated_bf16 =
        result.index_rotated_bf16.first(shape.index_head_dim);
    return result;
  }

  template <class ShapeT>
  ShapeT shape_value() const {
    ShapeT result{};
    result.dim = shape.dim;
    result.head_dim = shape.head_dim;
    result.index_head_dim = shape.index_head_dim;
    return result;
  }

  void reset() {
    for (std::vector<std::uint32_t>* field :
         {&w_projection, &w_norm_normalized, &w_norm_weighted,
          &w_index_projection, &w_index_normalized, &w_index_weighted,
          &w_rope})
      std::fill(field->begin(), field->end(), kFill32);
    for (std::vector<std::uint16_t>* field :
         {&work_projected, &work_latent, &work_index_projected,
          &work_index_normalized, &work_index_rotated, &tr_projected,
          &tr_latent, &tr_index_projected, &tr_index_normalized,
          &tr_index_rotated})
      std::fill(field->begin(), field->end(), kFill16);
    for (std::vector<std::uint8_t>* field :
         {&work_packed, &work_scales, &out_packed, &out_scales})
      std::fill(field->begin(), field->end(), kFill8);
  }

  bool tails_intact() const {
    return tail_is(w_projection, shape.head_dim, kFill32) &&
           tail_is(w_norm_normalized, shape.head_dim, kFill32) &&
           tail_is(w_norm_weighted, shape.head_dim, kFill32) &&
           tail_is(w_index_projection, shape.index_head_dim, kFill32) &&
           tail_is(w_index_normalized, shape.index_head_dim, kFill32) &&
           tail_is(w_index_weighted, shape.index_head_dim, kFill32) &&
           tail_is(w_rope, kRope, kFill32) &&
           tail_is(work_projected, shape.head_dim, kFill16) &&
           tail_is(work_latent, shape.head_dim, kFill16) &&
           tail_is(work_index_projected, shape.index_head_dim, kFill16) &&
           tail_is(work_index_normalized, shape.index_head_dim, kFill16) &&
           tail_is(work_index_rotated, shape.index_head_dim, kFill16) &&
           tail_is(work_packed, shape.index_head_dim / 2, kFill8) &&
           tail_is(work_scales, shape.index_head_dim / 32, kFill8) &&
           tail_is(out_packed, shape.index_head_dim / 2, kFill8) &&
           tail_is(out_scales, shape.index_head_dim / 32, kFill8) &&
           tail_is(tr_projected, shape.head_dim, kFill16) &&
           tail_is(tr_latent, shape.head_dim, kFill16) &&
           tail_is(tr_index_projected, shape.index_head_dim, kFill16) &&
           tail_is(tr_index_normalized, shape.index_head_dim, kFill16) &&
           tail_is(tr_index_rotated, shape.index_head_dim, kFill16);
  }

  bool workspace_equal(const Ratio1Arena& other) const {
    return w_projection == other.w_projection &&
           w_norm_normalized == other.w_norm_normalized &&
           w_norm_weighted == other.w_norm_weighted &&
           w_index_projection == other.w_index_projection &&
           w_index_normalized == other.w_index_normalized &&
           w_index_weighted == other.w_index_weighted &&
           w_rope == other.w_rope && work_projected == other.work_projected &&
           work_latent == other.work_latent &&
           work_index_projected == other.work_index_projected &&
           work_index_normalized == other.work_index_normalized &&
           work_index_rotated == other.work_index_rotated &&
           work_packed == other.work_packed &&
           work_scales == other.work_scales;
  }
  bool output_equal(const Ratio1Arena& other) const {
    return out_packed == other.out_packed && out_scales == other.out_scales;
  }
  bool trace_equal(const Ratio1Arena& other) const {
    return tr_projected == other.tr_projected && tr_latent == other.tr_latent &&
           tr_index_projected == other.tr_index_projected &&
           tr_index_normalized == other.tr_index_normalized &&
           tr_index_rotated == other.tr_index_rotated;
  }
  bool full_equal(const Ratio1Arena& other) const {
    return shape == other.shape && position == other.position &&
           workspace_equal(other) && output_equal(other) && trace_equal(other);
  }
};

class CandidateInputs {
 public:
  CandidateShape shape;
  std::uint32_t position = 7;

  // Borrowed read-only material.
  std::vector<std::uint16_t> x, qr, weights_proj;
  std::vector<std::uint8_t> wq_codes, wq_scales;
  std::vector<std::uint8_t> history_packed, history_scales;

  CandidateInputs() { reset(); }
  explicit CandidateInputs(CandidateShape value, std::uint32_t position_ = 7)
      : shape(value), position(position_) {
    reset();
  }

  std::size_t rows() const { return position + 1; }
  std::size_t q_width() const { return shape.heads * shape.index_head_dim; }
  std::size_t capacity() const {
    return std::min<std::size_t>(attn::kFullIndexerTopk, rows());
  }
  std::size_t block_count() const {
    return (rows() + kBlockSize - 1) / kBlockSize;
  }
  std::size_t block_limit() const {
    return std::min(kTopkBlocks, block_count());
  }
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
      wq_scales[index] = static_cast<std::uint8_t>(118 + (index * 3) % 5);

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
    return {df::quant::Fp8Matrix{q_width(), shape.q_rank, wq_codes,
                                 wq_scales},
            weights_proj_span()};
  }

  void zero_history() {
    std::fill(history_packed.begin(), history_packed.end(), std::uint8_t{0});
    std::fill(history_scales.begin(), history_scales.end(), std::uint8_t{127});
  }
  void zero_weights_proj() {
    std::fill(weights_proj.begin(), weights_proj.end(), std::uint16_t{0});
  }
  void zero_material() {
    std::fill(x.begin(), x.end(), std::uint16_t{0});
    std::fill(qr.begin(), qr.end(), std::uint16_t{0});
    std::fill(weights_proj.begin(), weights_proj.end(), std::uint16_t{0});
    std::fill(wq_codes.begin(), wq_codes.end(), std::uint8_t{0});
    std::fill(wq_scales.begin(), wq_scales.end(), std::uint8_t{127});
    zero_history();
  }

  bool readonly_equal(const CandidateInputs& other) const {
    return shape == other.shape && position == other.position &&
           x == other.x && qr == other.qr &&
           weights_proj == other.weights_proj && wq_codes == other.wq_codes &&
           wq_scales == other.wq_scales &&
           history_packed == other.history_packed &&
           history_scales == other.history_scales;
  }
};

class CandidateArena {
 public:
  CandidateShape shape;
  std::uint32_t position = 0;
  std::size_t rows = 0, capacity = 0;
  std::size_t block_count = 0, block_limit = 0;

  // Nested Full workspace, one padded buffer per field.
  std::vector<std::uint8_t> q_codes, q_input_scales;
  std::vector<std::uint32_t> w_accum, w_rope;
  std::vector<std::uint16_t> work_projected, work_rotated,
      work_reconstructed;
  std::vector<std::uint8_t> work_q_packed, work_q_scales;
  std::vector<std::uint16_t> work_weights_projected, work_weights_scaled;
  std::vector<std::uint16_t> work_k_row, work_score;
  std::vector<std::int32_t> work_selected;
  std::vector<std::uint16_t> work_block_score;
  std::vector<std::int32_t> work_candidate_blocks;

  // Formal outputs.
  std::vector<std::int32_t> out_selected, out_blocks;

  // Observation buffers.
  std::vector<std::uint16_t> tr_q_projected, tr_q_rotated;
  std::vector<std::uint8_t> tr_q_packed, tr_q_scales;
  std::vector<std::uint16_t> tr_weights_projected, tr_weights_scaled;
  std::vector<std::uint16_t> tr_score, tr_block_score;

  explicit CandidateArena(const CandidateInputs& inputs)
      : shape(inputs.shape),
        position(inputs.position),
        rows(inputs.rows()),
        capacity(inputs.capacity()),
        block_count(inputs.block_count()),
        block_limit(inputs.block_limit()) {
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
    work_block_score.assign(block_count + kPad, 0);
    work_candidate_blocks.assign(block_limit + kPad, 0);
    out_selected.assign(capacity + kPad, 0);
    out_blocks.assign(block_limit + kPad, 0);
    tr_q_projected.assign(inputs.q_width() + kPad, 0);
    tr_q_rotated.assign(inputs.q_width() + kPad, 0);
    tr_q_packed.assign(inputs.q_width() / 2 + kPad, 0);
    tr_q_scales.assign(inputs.q_width() / 32 + kPad, 0);
    tr_weights_projected.assign(shape.heads + kPad, 0);
    tr_weights_scaled.assign(shape.heads + kPad, 0);
    tr_score.assign(rows + kPad, 0);
    tr_block_score.assign(block_count + kPad, 0);
    reset();
  }

  attn::CandidateIndexerWorkspace workspace() {
    attn::CandidateIndexerWorkspace result{};
    result.indexer.q_projection.input_codes = q_codes;
    result.indexer.q_projection.input_scales = q_input_scales;
    result.indexer.weights_projection.accumulator_bits = w_accum;
    result.indexer.q_rope.rotated_bits = w_rope;
    result.indexer.q_projected_bf16 = work_projected;
    result.indexer.q_rotated_bf16 = work_rotated;
    result.indexer.q_reconstructed_bf16 = work_reconstructed;
    result.indexer.q_packed = work_q_packed;
    result.indexer.q_scales = work_q_scales;
    result.indexer.weights_projected_bf16 = work_weights_projected;
    result.indexer.weights_scaled_bf16 = work_weights_scaled;
    result.indexer.k_row_bf16 = work_k_row;
    result.indexer.score_bf16 = work_score;
    result.indexer.selected = work_selected;
    result.block_score_bf16 = work_block_score;
    result.candidate_blocks = work_candidate_blocks;
    return result;
  }

  attn::CandidateIndexerWorkspace workspace_exact() {
    attn::CandidateIndexerWorkspace result = workspace();
    const std::size_t q_width = shape.heads * shape.index_head_dim;
    result.indexer.q_projection.input_codes =
        result.indexer.q_projection.input_codes.first(shape.q_rank);
    result.indexer.q_projection.input_scales =
        result.indexer.q_projection.input_scales.first(shape.q_rank / 32);
    result.indexer.weights_projection.accumulator_bits =
        result.indexer.weights_projection.accumulator_bits.first(shape.heads);
    result.indexer.q_rope.rotated_bits =
        result.indexer.q_rope.rotated_bits.first(kRope);
    result.indexer.q_projected_bf16 =
        result.indexer.q_projected_bf16.first(q_width);
    result.indexer.q_rotated_bf16 =
        result.indexer.q_rotated_bf16.first(q_width);
    result.indexer.q_reconstructed_bf16 =
        result.indexer.q_reconstructed_bf16.first(q_width);
    result.indexer.q_packed = result.indexer.q_packed.first(q_width / 2);
    result.indexer.q_scales = result.indexer.q_scales.first(q_width / 32);
    result.indexer.weights_projected_bf16 =
        result.indexer.weights_projected_bf16.first(shape.heads);
    result.indexer.weights_scaled_bf16 =
        result.indexer.weights_scaled_bf16.first(shape.heads);
    result.indexer.k_row_bf16 =
        result.indexer.k_row_bf16.first(shape.index_head_dim);
    result.indexer.score_bf16 = result.indexer.score_bf16.first(rows);
    result.indexer.selected = result.indexer.selected.first(capacity);
    result.block_score_bf16 = result.block_score_bf16.first(block_count);
    result.candidate_blocks = result.candidate_blocks.first(block_limit);
    return result;
  }

  std::span<std::int32_t> selected_out() { return out_selected; }
  std::span<std::int32_t> blocks_out() { return out_blocks; }
  std::span<std::int32_t> selected_out_exact() {
    return std::span<std::int32_t>(out_selected).first(capacity);
  }
  std::span<std::int32_t> blocks_out_exact() {
    return std::span<std::int32_t>(out_blocks).first(block_limit);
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
    result.block_score_bf16 = tr_block_score;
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
    result.score_bf16 = result.score_bf16.first(rows);
    result.block_score_bf16 = result.block_score_bf16.first(block_count);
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
          &work_score, &work_block_score, &tr_q_projected, &tr_q_rotated,
          &tr_weights_projected, &tr_weights_scaled, &tr_score,
          &tr_block_score})
      std::fill(field->begin(), field->end(), kFill16);
    for (std::vector<std::int32_t>* field :
         {&work_selected, &work_candidate_blocks, &out_selected, &out_blocks})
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
           tail_is(work_score, rows, kFill16) &&
           tail_is(work_selected, capacity, static_cast<std::int32_t>(kFill32)) &&
           tail_is(work_block_score, block_count, kFill16) &&
           tail_is(work_candidate_blocks, block_limit,
                   static_cast<std::int32_t>(kFill32)) &&
           tail_is(out_selected, capacity, static_cast<std::int32_t>(kFill32)) &&
           tail_is(out_blocks, block_limit, static_cast<std::int32_t>(kFill32)) &&
           tail_is(tr_q_projected, q_width, kFill16) &&
           tail_is(tr_q_rotated, q_width, kFill16) &&
           tail_is(tr_q_packed, q_width / 2, kFill8) &&
           tail_is(tr_q_scales, q_width / 32, kFill8) &&
           tail_is(tr_weights_projected, shape.heads, kFill16) &&
           tail_is(tr_weights_scaled, shape.heads, kFill16) &&
           tail_is(tr_score, rows, kFill16) &&
           tail_is(tr_block_score, block_count, kFill16);
  }

  bool workspace_equal(const CandidateArena& other) const {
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
           work_selected == other.work_selected &&
           work_block_score == other.work_block_score &&
           work_candidate_blocks == other.work_candidate_blocks;
  }
  bool output_equal(const CandidateArena& other) const {
    return out_selected == other.out_selected && out_blocks == other.out_blocks;
  }
  bool trace_equal(const CandidateArena& other) const {
    return tr_q_projected == other.tr_q_projected &&
           tr_q_rotated == other.tr_q_rotated &&
           tr_q_packed == other.tr_q_packed &&
           tr_q_scales == other.tr_q_scales &&
           tr_weights_projected == other.tr_weights_projected &&
           tr_weights_scaled == other.tr_weights_scaled &&
           tr_score == other.tr_score &&
           tr_block_score == other.tr_block_score;
  }
  bool full_equal(const CandidateArena& other) const {
    return shape == other.shape && position == other.position &&
           workspace_equal(other) && output_equal(other) && trace_equal(other);
  }
};

// Pure block-selection fixture for large-N pool checks. It does not run the Q
// history path.
class PoolArena {
 public:
  std::size_t visible_rows = 0;
  std::size_t block_count = 0;
  std::size_t block_limit = 0;
  std::vector<std::uint16_t> scores;
  std::vector<std::uint16_t> block_score;
  std::vector<std::int32_t> blocks_out;

  explicit PoolArena(std::size_t rows) : visible_rows(rows) {
    block_count = (visible_rows + kBlockSize - 1) / kBlockSize;
    block_limit = std::min(kTopkBlocks, block_count);
    scores.assign(visible_rows, 0);
    block_score.assign(block_count + kPad, kFill16);
    blocks_out.assign(block_limit + kPad, static_cast<std::int32_t>(kFill32));
  }

  std::span<const std::uint16_t> score_span() const {
    return {scores.data(), visible_rows};
  }
  std::span<std::uint16_t> block_score_span() {
    return {block_score.data(), block_score.size()};
  }
  std::span<std::uint16_t> block_score_exact() {
    return std::span<std::uint16_t>(block_score).first(block_count);
  }
  std::span<std::int32_t> blocks_span() { return blocks_out; }
  std::span<std::int32_t> blocks_exact() {
    return std::span<std::int32_t>(blocks_out).first(block_limit);
  }

  void reset() {
    std::fill(block_score.begin(), block_score.end(), kFill16);
    std::fill(blocks_out.begin(), blocks_out.end(),
              static_cast<std::int32_t>(kFill32));
  }

  bool tails_intact() const {
    return tail_is(block_score, block_count, kFill16) &&
           tail_is(blocks_out, block_limit, static_cast<std::int32_t>(kFill32));
  }

  bool output_equal(const PoolArena& other) const {
    return block_score == other.block_score &&
           blocks_out == other.blocks_out;
  }
};

}  // namespace candidate_indexer_test
