#pragma once

#include "df/attn/ratio1_kv.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <xmmintrin.h>

// Public-only fixture keeps the consumer independent of private headers.
namespace ratio1_kv_fixture {

namespace attn = df::attn;

inline constexpr std::size_t kPad = 4;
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
  std::size_t head_dim = 96;
  std::size_t index_head_dim = 64;

  bool operator==(const Shape&) const = default;
};

inline constexpr std::array<std::uint16_t, 16> kAnchors = {
    0x3F80u, 0xBF00u, 0x3F40u, 0xBB00u, 0x4040u, 0xC020u, 0x3B00u, 0x8000u,
    0x0000u, 0x3E80u, 0xBE80u, 0x4120u, 0xC120u, 0x3D80u, 0xBD80u, 0x4000u};

inline constexpr std::array<std::uint16_t, 4> kPositive = {
    0x3F80u, 0x3F00u, 0x3E80u, 0x4000u};

inline std::uint16_t anchor(std::size_t index, std::size_t offset = 0) {
  return kAnchors[(index * 5 + offset) % kAnchors.size()];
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

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                     values.end(), [fill](T value) { return value == fill; });
}

template <class T>
bool all_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value == fill; });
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

class Inputs {
 public:
  Shape shape;
  std::uint32_t position = 7;
  std::size_t seed = 0;

  std::vector<std::uint16_t> x, wkv, norm, wk, k_norm;

  explicit Inputs(std::size_t dim = 32, std::size_t head = 96,
                  std::size_t index = 64, std::size_t seed_ = 0)
      : shape{dim, head, index}, seed(seed_) {
    reset();
  }

  void reset() {
    x.assign(shape.dim, 0);
    for (std::size_t index = 0; index < shape.dim; ++index)
      x[index] = anchor(index, seed);
    wkv = matrix_material(shape.head_dim, shape.dim, seed + 1);
    norm.assign(shape.head_dim, 0);
    for (std::size_t index = 0; index < shape.head_dim; ++index)
      norm[index] = kPositive[(index + seed + 2) % kPositive.size()];
    wk = matrix_material(shape.index_head_dim, shape.head_dim, seed + 3);
    k_norm.assign(shape.index_head_dim, 0);
    for (std::size_t index = 0; index < shape.index_head_dim; ++index)
      k_norm[index] = kPositive[(index + seed + 4) % kPositive.size()];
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

  attn::Ratio1KvParams params() const {
    return {wkv_span(), norm_span(), wk_span(), k_norm_span()};
  }

  template <class ShapeT>
  ShapeT shape_value() const {
    ShapeT result{};
    result.dim = shape.dim;
    result.head_dim = shape.head_dim;
    result.index_head_dim = shape.index_head_dim;
    return result;
  }

  bool readonly_equal(const Inputs& other) const {
    return shape == other.shape && position == other.position &&
           seed == other.seed && x == other.x && wkv == other.wkv &&
           norm == other.norm && wk == other.wk && k_norm == other.k_norm;
  }
};

inline std::size_t main_packed_size(std::size_t head_dim) {
  return head_dim / 2;
}
inline std::size_t main_scale_size(std::size_t head_dim) {
  return head_dim / 16;
}
inline std::size_t index_packed_size(std::size_t index_head_dim) {
  return index_head_dim / 2;
}
inline std::size_t index_scale_size(std::size_t index_head_dim) {
  return index_head_dim / 32;
}

class Arena {
 public:
  std::size_t head_dim;
  std::size_t index_head_dim;
  std::size_t padding;

  std::vector<std::uint32_t> w_projection, w_norm_normalized, w_norm_weighted;
  std::vector<std::uint32_t> w_index_projection, w_index_normalized,
      w_index_weighted;
  std::vector<std::uint32_t> w_index_rope, w_main_rope;
  std::vector<std::uint16_t> work_projected, work_latent;
  std::vector<std::uint16_t> work_index_projected, work_index_normalized;
  std::vector<std::uint16_t> work_index_rotated, work_main_rotated;
  std::vector<std::uint8_t> st_main_packed, st_main_scales;
  std::vector<std::uint8_t> st_index_packed, st_index_scales;

  std::vector<std::uint8_t> out_main_packed, out_main_scales;
  std::vector<std::uint8_t> out_index_packed, out_index_scales;

  std::vector<std::uint16_t> tr_latent, tr_main_rotated;
  std::vector<std::uint16_t> tr_index_projected, tr_index_normalized;
  std::vector<std::uint16_t> tr_index_rotated;

  explicit Arena(std::size_t head, std::size_t index,
                 std::size_t padding_ = kPad)
      : head_dim(head), index_head_dim(index), padding(padding_) {
    w_projection.assign(head_dim + padding, 0);
    w_norm_normalized.assign(head_dim + padding, 0);
    w_norm_weighted.assign(head_dim + padding, 0);
    w_index_projection.assign(index_head_dim + padding, 0);
    w_index_normalized.assign(index_head_dim + padding, 0);
    w_index_weighted.assign(index_head_dim + padding, 0);
    w_index_rope.assign(kRope + padding, 0);
    w_main_rope.assign(kRope + padding, 0);
    work_projected.assign(head_dim + padding, 0);
    work_latent.assign(head_dim + padding, 0);
    work_index_projected.assign(index_head_dim + padding, 0);
    work_index_normalized.assign(index_head_dim + padding, 0);
    work_index_rotated.assign(index_head_dim + padding, 0);
    work_main_rotated.assign(head_dim + padding, 0);
    st_main_packed.assign(main_packed_size(head_dim) + padding, 0);
    st_main_scales.assign(main_scale_size(head_dim) + padding, 0);
    st_index_packed.assign(index_packed_size(index_head_dim) + padding, 0);
    st_index_scales.assign(index_scale_size(index_head_dim) + padding, 0);
    out_main_packed.assign(main_packed_size(head_dim) + padding, 0);
    out_main_scales.assign(main_scale_size(head_dim) + padding, 0);
    out_index_packed.assign(index_packed_size(index_head_dim) + padding, 0);
    out_index_scales.assign(index_scale_size(index_head_dim) + padding, 0);
    tr_latent.assign(head_dim + padding, 0);
    tr_main_rotated.assign(head_dim + padding, 0);
    tr_index_projected.assign(index_head_dim + padding, 0);
    tr_index_normalized.assign(index_head_dim + padding, 0);
    tr_index_rotated.assign(index_head_dim + padding, 0);
    reset();
  }

  explicit Arena(const Inputs& inputs)
      : Arena(inputs.shape.head_dim, inputs.shape.index_head_dim) {}

  std::size_t main_packed_bytes() const {
    return main_packed_size(head_dim);
  }
  std::size_t main_scale_bytes() const { return main_scale_size(head_dim); }
  std::size_t index_packed_bytes() const {
    return index_packed_size(index_head_dim);
  }
  std::size_t index_scale_bytes() const {
    return index_scale_size(index_head_dim);
  }

  attn::Ratio1KvRows staged() {
    return {st_main_packed, st_main_scales, st_index_packed, st_index_scales};
  }
  attn::Ratio1KvRows staged_exact() {
    return {std::span<std::uint8_t>(st_main_packed).first(main_packed_bytes()),
            std::span<std::uint8_t>(st_main_scales).first(main_scale_bytes()),
            std::span<std::uint8_t>(st_index_packed)
                .first(index_packed_bytes()),
            std::span<std::uint8_t>(st_index_scales).first(index_scale_bytes())};
  }
  attn::Ratio1KvRows rows() {
    return {out_main_packed, out_main_scales, out_index_packed,
            out_index_scales};
  }
  attn::Ratio1KvRows rows_exact() {
    return {std::span<std::uint8_t>(out_main_packed).first(main_packed_bytes()),
            std::span<std::uint8_t>(out_main_scales).first(main_scale_bytes()),
            std::span<std::uint8_t>(out_index_packed)
                .first(index_packed_bytes()),
            std::span<std::uint8_t>(out_index_scales).first(index_scale_bytes())};
  }

  attn::Ratio1KvWorkspace workspace() {
    attn::Ratio1KvWorkspace result{};
    result.projection.accumulator_bits = w_projection;
    result.index_projection.accumulator_bits = w_index_projection;
    result.norm.normalized_bits = w_norm_normalized;
    result.norm.weighted_bits = w_norm_weighted;
    result.index_norm.normalized_bits = w_index_normalized;
    result.index_norm.weighted_bits = w_index_weighted;
    result.index_rope.rotated_bits = w_index_rope;
    result.main_rope.rotated_bits = w_main_rope;
    result.projected_bf16 = work_projected;
    result.latent_bf16 = work_latent;
    result.index_projected_bf16 = work_index_projected;
    result.index_normalized_bf16 = work_index_normalized;
    result.index_rotated_bf16 = work_index_rotated;
    result.main_rotated_bf16 = work_main_rotated;
    result.staged = staged();
    return result;
  }

  attn::Ratio1KvWorkspace workspace_exact() {
    attn::Ratio1KvWorkspace result = workspace();
    result.projection.accumulator_bits =
        result.projection.accumulator_bits.first(head_dim);
    result.index_projection.accumulator_bits =
        result.index_projection.accumulator_bits.first(index_head_dim);
    result.norm.normalized_bits =
        result.norm.normalized_bits.first(head_dim);
    result.norm.weighted_bits = result.norm.weighted_bits.first(head_dim);
    result.index_norm.normalized_bits =
        result.index_norm.normalized_bits.first(index_head_dim);
    result.index_norm.weighted_bits =
        result.index_norm.weighted_bits.first(index_head_dim);
    result.index_rope.rotated_bits =
        result.index_rope.rotated_bits.first(kRope);
    result.main_rope.rotated_bits =
        result.main_rope.rotated_bits.first(kRope);
    result.projected_bf16 = result.projected_bf16.first(head_dim);
    result.latent_bf16 = result.latent_bf16.first(head_dim);
    result.index_projected_bf16 =
        result.index_projected_bf16.first(index_head_dim);
    result.index_normalized_bf16 =
        result.index_normalized_bf16.first(index_head_dim);
    result.index_rotated_bf16 =
        result.index_rotated_bf16.first(index_head_dim);
    result.main_rotated_bf16 = result.main_rotated_bf16.first(head_dim);
    result.staged = staged_exact();
    return result;
  }

  template <class Trace>
  Trace trace() {
    return {tr_latent, tr_main_rotated, tr_index_projected,
            tr_index_normalized, tr_index_rotated};
  }

  template <class Trace>
  Trace trace_exact() {
    Trace result = trace<Trace>();
    result.latent_bf16 = result.latent_bf16.first(head_dim);
    result.main_rotated_bf16 = result.main_rotated_bf16.first(head_dim);
    result.index_projected_bf16 =
        result.index_projected_bf16.first(index_head_dim);
    result.index_normalized_bf16 =
        result.index_normalized_bf16.first(index_head_dim);
    result.index_rotated_bf16 =
        result.index_rotated_bf16.first(index_head_dim);
    return result;
  }

  void reset() {
    for (std::vector<std::uint32_t>* field :
         {&w_projection, &w_norm_normalized, &w_norm_weighted,
          &w_index_projection, &w_index_normalized, &w_index_weighted,
          &w_index_rope, &w_main_rope})
      std::fill(field->begin(), field->end(), kFill32);
    for (std::vector<std::uint16_t>* field :
         {&work_projected, &work_latent, &work_index_projected,
          &work_index_normalized, &work_index_rotated, &work_main_rotated,
          &tr_latent, &tr_main_rotated, &tr_index_projected,
          &tr_index_normalized, &tr_index_rotated})
      std::fill(field->begin(), field->end(), kFill16);
    for (std::vector<std::uint8_t>* field :
         {&st_main_packed, &st_main_scales, &st_index_packed, &st_index_scales,
          &out_main_packed, &out_main_scales, &out_index_packed,
          &out_index_scales})
      std::fill(field->begin(), field->end(), kFill8);
  }

  bool tails_intact() const {
    return tail_is(w_projection, head_dim, kFill32) &&
           tail_is(w_norm_normalized, head_dim, kFill32) &&
           tail_is(w_norm_weighted, head_dim, kFill32) &&
           tail_is(w_index_projection, index_head_dim, kFill32) &&
           tail_is(w_index_normalized, index_head_dim, kFill32) &&
           tail_is(w_index_weighted, index_head_dim, kFill32) &&
           tail_is(w_index_rope, kRope, kFill32) &&
           tail_is(w_main_rope, kRope, kFill32) &&
           tail_is(work_projected, head_dim, kFill16) &&
           tail_is(work_latent, head_dim, kFill16) &&
           tail_is(work_index_projected, index_head_dim, kFill16) &&
           tail_is(work_index_normalized, index_head_dim, kFill16) &&
           tail_is(work_index_rotated, index_head_dim, kFill16) &&
           tail_is(work_main_rotated, head_dim, kFill16) &&
           tail_is(st_main_packed, main_packed_bytes(), kFill8) &&
           tail_is(st_main_scales, main_scale_bytes(), kFill8) &&
           tail_is(st_index_packed, index_packed_bytes(), kFill8) &&
           tail_is(st_index_scales, index_scale_bytes(), kFill8) &&
           tail_is(out_main_packed, main_packed_bytes(), kFill8) &&
           tail_is(out_main_scales, main_scale_bytes(), kFill8) &&
           tail_is(out_index_packed, index_packed_bytes(), kFill8) &&
           tail_is(out_index_scales, index_scale_bytes(), kFill8) &&
           tail_is(tr_latent, head_dim, kFill16) &&
           tail_is(tr_main_rotated, head_dim, kFill16) &&
           tail_is(tr_index_projected, index_head_dim, kFill16) &&
           tail_is(tr_index_normalized, index_head_dim, kFill16) &&
           tail_is(tr_index_rotated, index_head_dim, kFill16);
  }

  bool workspace_equal(const Arena& other) const {
    return w_projection == other.w_projection &&
           w_norm_normalized == other.w_norm_normalized &&
           w_norm_weighted == other.w_norm_weighted &&
           w_index_projection == other.w_index_projection &&
           w_index_normalized == other.w_index_normalized &&
           w_index_weighted == other.w_index_weighted &&
           w_index_rope == other.w_index_rope &&
           w_main_rope == other.w_main_rope &&
           work_projected == other.work_projected &&
           work_latent == other.work_latent &&
           work_index_projected == other.work_index_projected &&
           work_index_normalized == other.work_index_normalized &&
           work_index_rotated == other.work_index_rotated &&
           work_main_rotated == other.work_main_rotated &&
           st_main_packed == other.st_main_packed &&
           st_main_scales == other.st_main_scales &&
           st_index_packed == other.st_index_packed &&
           st_index_scales == other.st_index_scales;
  }
  bool output_equal(const Arena& other) const {
    return out_main_packed == other.out_main_packed &&
           out_main_scales == other.out_main_scales &&
           out_index_packed == other.out_index_packed &&
           out_index_scales == other.out_index_scales;
  }
  bool trace_equal(const Arena& other) const {
    return tr_latent == other.tr_latent &&
           tr_main_rotated == other.tr_main_rotated &&
           tr_index_projected == other.tr_index_projected &&
           tr_index_normalized == other.tr_index_normalized &&
           tr_index_rotated == other.tr_index_rotated;
  }
  bool formal_equal(const Arena& other) const {
    return output_equal(other) && trace_equal(other);
  }
  bool full_equal(const Arena& other) const {
    return head_dim == other.head_dim &&
           index_head_dim == other.index_head_dim &&
           padding == other.padding && workspace_equal(other) &&
           formal_equal(other);
  }
};

}  // namespace ratio1_kv_fixture
