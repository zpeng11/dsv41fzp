#pragma once

#include "df/attn/compressed_kv.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <xmmintrin.h>

// P0050 shared compressed-KV fixture. Only the public production header is
// included; callers supply the private shape and trace through shape<>() and
// trace<>(). The default shape is L=96, I=64 with the fixed rotary width d=64.
namespace compressed_kv_test {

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

inline constexpr std::array<std::uint16_t, 16> kAnchors = {
    0x3F80u, 0xBF00u, 0x3FC0u, 0x0000u, 0x8000u, 0x3B00u, 0xBB00u, 0x4000u,
    0xC020u, 0x3F40u, 0x4040u, 0xC040u, 0x3C40u, 0xBC40u, 0x4080u, 0xC080u};

inline std::uint16_t anchor(std::size_t index, std::size_t offset = 0) {
  return kAnchors[(index + offset) % kAnchors.size()];
}

class Fixture {
 public:
  std::size_t head_dim, index_head_dim;
  std::uint32_t position = 7;

  // Borrowed read-only material.
  std::vector<std::uint16_t> latent, wk, norm;

  // Production workspace, one padded buffer per field.
  std::vector<std::uint32_t> w_acc, w_norm_normalized, w_norm_weighted;
  std::vector<std::uint32_t> w_index_rope, w_main_rope;
  std::vector<std::uint16_t> w_index_projected, w_index_normalized;
  std::vector<std::uint16_t> w_index_rotated, w_main_rotated;
  std::vector<std::uint8_t> st_main_packed, st_main_scales;
  std::vector<std::uint8_t> st_index_packed, st_index_scales;

  // Formal output, one padded buffer per field.
  std::vector<std::uint8_t> out_main_packed, out_main_scales;
  std::vector<std::uint8_t> out_index_packed, out_index_scales;

  // Observation buffers, one per trace field.
  std::vector<std::uint16_t> tr_index_projected, tr_index_normalized;
  std::vector<std::uint16_t> tr_index_rotated, tr_main_rotated;

  explicit Fixture(std::size_t head_dim_ = 96, std::size_t index_head_dim_ = 64)
      : head_dim(head_dim_), index_head_dim(index_head_dim_) {
    latent.assign(head_dim + kPad, 0);
    fill_sequence(latent, head_dim, 0);
    if (head_dim >= kRope) {
      const std::size_t tail = head_dim - kRope;
      latent[tail] = 0x8000u;
      latent[tail + 1] = 0x0000u;
      latent[tail + 2] = 0x8000u;
      latent[tail + 3] = 0x0001u;
    }
    wk.assign(head_dim * index_head_dim + kPad, 0);
    fill_sequence(wk, head_dim * index_head_dim, 1);
    norm.assign(index_head_dim + kPad, 0);
    fill_sequence(norm, index_head_dim, 2);
    for (auto* field : {&w_acc, &w_norm_normalized, &w_norm_weighted})
      field->resize(index_head_dim + kPad);
    for (auto* field : {&w_index_rope, &w_main_rope})
      field->resize(kRope + kPad);
    for (auto* field : {&w_index_projected, &w_index_normalized, &w_index_rotated,
                       &tr_index_projected, &tr_index_normalized, &tr_index_rotated})
      field->resize(index_head_dim + kPad);
    for (auto* field : {&w_main_rotated, &tr_main_rotated})
      field->resize(head_dim + kPad);
    for (auto* field : {&st_main_packed, &out_main_packed})
      field->resize(main_packed_size() + kPad);
    for (auto* field : {&st_main_scales, &out_main_scales})
      field->resize(main_scale_size() + kPad);
    for (auto* field : {&st_index_packed, &out_index_packed})
      field->resize(index_packed_size() + kPad);
    for (auto* field : {&st_index_scales, &out_index_scales})
      field->resize(index_scale_size() + kPad);
    reset_destinations();
  }

  std::size_t main_packed_size() const { return head_dim / 2; }
  std::size_t main_scale_size() const { return head_dim / 16; }
  std::size_t index_packed_size() const { return index_head_dim / 2; }
  std::size_t index_scale_size() const { return index_head_dim / 32; }

  std::span<const std::uint16_t> latent_span() const {
    return {latent.data(), head_dim};
  }
  std::span<const std::uint16_t> wk_span() const {
    return {wk.data(), head_dim * index_head_dim};
  }
  std::span<const std::uint16_t> norm_span() const {
    return {norm.data(), index_head_dim};
  }

  attn::CompressedKvParams params() const {
    return {wk_span(), norm_span()};
  }

  attn::CompressedKvRows rows() {
    return {out_main_packed, out_main_scales, out_index_packed,
            out_index_scales};
  }
  attn::CompressedKvRows rows_exact() {
    return {std::span<std::uint8_t>(out_main_packed).first(main_packed_size()),
            std::span<std::uint8_t>(out_main_scales).first(main_scale_size()),
            std::span<std::uint8_t>(out_index_packed).first(index_packed_size()),
            std::span<std::uint8_t>(out_index_scales).first(index_scale_size())};
  }
  attn::CompressedKvRows staged() {
    return {st_main_packed, st_main_scales, st_index_packed, st_index_scales};
  }
  attn::CompressedKvRows staged_exact() {
    return {std::span<std::uint8_t>(st_main_packed).first(main_packed_size()),
            std::span<std::uint8_t>(st_main_scales).first(main_scale_size()),
            std::span<std::uint8_t>(st_index_packed).first(index_packed_size()),
            std::span<std::uint8_t>(st_index_scales).first(index_scale_size())};
  }

  attn::CompressedKvWorkspace workspace() {
    attn::CompressedKvWorkspace result{};
    result.wk.accumulator_bits = w_acc;
    result.k_norm.normalized_bits = w_norm_normalized;
    result.k_norm.weighted_bits = w_norm_weighted;
    result.index_rope.rotated_bits = w_index_rope;
    result.main_rope.rotated_bits = w_main_rope;
    result.index_projected_bf16 = w_index_projected;
    result.index_normalized_bf16 = w_index_normalized;
    result.index_rotated_bf16 = w_index_rotated;
    result.main_rotated_bf16 = w_main_rotated;
    result.staged = staged();
    return result;
  }
  attn::CompressedKvWorkspace workspace_exact() {
    attn::CompressedKvWorkspace result = workspace();
    const std::size_t index = index_head_dim;
    result.wk.accumulator_bits =
        result.wk.accumulator_bits.first(index);
    result.k_norm.normalized_bits =
        result.k_norm.normalized_bits.first(index);
    result.k_norm.weighted_bits =
        result.k_norm.weighted_bits.first(index);
    result.index_rope.rotated_bits =
        result.index_rope.rotated_bits.first(kRope);
    result.main_rope.rotated_bits =
        result.main_rope.rotated_bits.first(kRope);
    result.index_projected_bf16 =
        result.index_projected_bf16.first(index);
    result.index_normalized_bf16 =
        result.index_normalized_bf16.first(index);
    result.index_rotated_bf16 =
        result.index_rotated_bf16.first(index);
    result.main_rotated_bf16 =
        result.main_rotated_bf16.first(head_dim);
    result.staged = staged_exact();
    return result;
  }

  template <class Trace>
  Trace trace() {
    return {.index_projected_bf16 = tr_index_projected,
            .index_normalized_bf16 = tr_index_normalized,
            .index_rotated_bf16 = tr_index_rotated,
            .main_rotated_bf16 = tr_main_rotated};
  }
  template <class Trace>
  Trace trace_exact() {
    Trace result = trace<Trace>();
    result.index_projected_bf16 =
        result.index_projected_bf16.first(index_head_dim);
    result.index_normalized_bf16 =
        result.index_normalized_bf16.first(index_head_dim);
    result.index_rotated_bf16 =
        result.index_rotated_bf16.first(index_head_dim);
    result.main_rotated_bf16 =
        result.main_rotated_bf16.first(head_dim);
    return result;
  }

  template <class Shape>
  Shape shape() const {
    return {head_dim, index_head_dim};
  }

  void zero_projection() { std::fill(wk.begin(), wk.end(), std::uint16_t{0}); }
  void set_projection_first_column(std::span<const std::uint16_t> values) {
    zero_projection();
    for (std::size_t row = 0; row < index_head_dim; ++row)
      wk[row * head_dim] = values[row];
  }
  void set_identity_projection() {
    zero_projection();
    for (std::size_t row = 0; row < index_head_dim; ++row)
      wk[row * head_dim] = 0x3F80u;
  }
  void set_norm(std::span<const std::uint16_t> values) {
    std::fill(norm.begin(), norm.end(), std::uint16_t{0});
    std::copy(values.begin(), values.end(), norm.begin());
  }
  void set_norm_uniform(std::uint16_t bits) {
    std::fill(norm.begin(), norm.end(), bits);
  }
  void set_latent_zero() {
    std::fill(latent.begin(), latent.end(), std::uint16_t{0});
  }
  void set_latent_one() {
    set_latent_zero();
    latent[0] = 0x3F80u;
  }
  void set_latent_prefix(std::uint16_t bits) {
    set_latent_zero();
    latent[0] = bits;
  }
  void set_latent_tail_pair(std::uint16_t first, std::uint16_t second) {
    set_latent_zero();
    latent[head_dim - kRope] = first;
    latent[head_dim - kRope + 1] = second;
  }
  void set_latent_uniform(std::uint16_t bits) {
    std::fill(latent.begin(), latent.end(), bits);
  }

  void reset_destinations() {
    for (std::vector<std::uint32_t>* field :
         {&w_acc, &w_norm_normalized, &w_norm_weighted, &w_index_rope,
          &w_main_rope})
      std::fill(field->begin(), field->end(), kFill32);
    for (std::vector<std::uint16_t>* field :
         {&w_index_projected, &w_index_normalized, &w_index_rotated,
          &w_main_rotated, &tr_index_projected, &tr_index_normalized,
          &tr_index_rotated, &tr_main_rotated})
      std::fill(field->begin(), field->end(), kFill16);
    for (std::vector<std::uint8_t>* field :
         {&st_main_packed, &st_main_scales, &st_index_packed,
          &st_index_scales, &out_main_packed, &out_main_scales,
          &out_index_packed, &out_index_scales})
      std::fill(field->begin(), field->end(), kFill8);
  }

  bool readonly_equal(const Fixture& other) const {
    return head_dim == other.head_dim && index_head_dim == other.index_head_dim &&
           position == other.position && latent == other.latent &&
           wk == other.wk && norm == other.norm;
  }
  bool workspace_equal(const Fixture& other) const {
    return w_acc == other.w_acc &&
           w_norm_normalized == other.w_norm_normalized &&
           w_norm_weighted == other.w_norm_weighted &&
           w_index_rope == other.w_index_rope &&
           w_main_rope == other.w_main_rope &&
           w_index_projected == other.w_index_projected &&
           w_index_normalized == other.w_index_normalized &&
           w_index_rotated == other.w_index_rotated &&
           w_main_rotated == other.w_main_rotated &&
           st_main_packed == other.st_main_packed &&
           st_main_scales == other.st_main_scales &&
           st_index_packed == other.st_index_packed &&
           st_index_scales == other.st_index_scales;
  }
  bool output_equal(const Fixture& other) const {
    return out_main_packed == other.out_main_packed &&
           out_main_scales == other.out_main_scales &&
           out_index_packed == other.out_index_packed &&
           out_index_scales == other.out_index_scales;
  }
  bool trace_equal(const Fixture& other) const {
    return tr_index_projected == other.tr_index_projected &&
           tr_index_normalized == other.tr_index_normalized &&
           tr_index_rotated == other.tr_index_rotated &&
           tr_main_rotated == other.tr_main_rotated;
  }
  bool formal_equal(const Fixture& other) const {
    return output_equal(other) && trace_equal(other);
  }
  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) &&
           formal_equal(other);
  }

  bool tails_intact() const {
    return tail_is(w_acc, index_head_dim) &&
           tail_is(w_norm_normalized, index_head_dim) &&
           tail_is(w_norm_weighted, index_head_dim) &&
           tail_is(w_index_rope, kRope) && tail_is(w_main_rope, kRope) &&
           tail_is(w_index_projected, index_head_dim) &&
           tail_is(w_index_normalized, index_head_dim) &&
           tail_is(w_index_rotated, index_head_dim) &&
           tail_is(w_main_rotated, head_dim) &&
           tail_is(st_main_packed, main_packed_size()) &&
           tail_is(st_main_scales, main_scale_size()) &&
           tail_is(st_index_packed, index_packed_size()) &&
           tail_is(st_index_scales, index_scale_size()) &&
           tail_is(out_main_packed, main_packed_size()) &&
           tail_is(out_main_scales, main_scale_size()) &&
           tail_is(out_index_packed, index_packed_size()) &&
           tail_is(out_index_scales, index_scale_size()) &&
           tail_is(tr_index_projected, index_head_dim) &&
           tail_is(tr_index_normalized, index_head_dim) &&
           tail_is(tr_index_rotated, index_head_dim) &&
           tail_is(tr_main_rotated, head_dim);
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

 private:
  static void fill_sequence(std::vector<std::uint16_t>& values,
                            std::size_t count, std::size_t offset) {
    for (std::size_t index = 0; index < count; ++index)
      values[index] = anchor(index, offset);
  }
};

}  // namespace compressed_kv_test
