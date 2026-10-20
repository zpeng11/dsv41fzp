#pragma once

#include "df/core/attention_projection.h"
#include "attention_projection_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0038 production ATTENTION fixture. The payload generator matches the accepted
// Python small-shape fixture (tests/core/test_attention_projection.py); every
// destination is padded so unused tails are observable. This fixture is for the
// synthetic 64/64/2/64 composition only; the public fixed-shape consumer builds
// its own model-sized storage.
namespace attention_test {

namespace core = df::core;
namespace quant = df::quant;

inline constexpr std::size_t kPad = 2;
inline constexpr std::uint8_t kFill8 = 0xA5u;
inline constexpr std::uint16_t kFill16 = 0xA5A5u;
inline constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;

inline constexpr std::array<std::uint16_t, 12> kInputAnchors = {
    0x3F81u, 0xBF42u, 0x3EA7u, 0x4001u, 0xBE93u, 0x3D81u,
    0x8000u, 0x0001u, 0x4123u, 0xC0A0u, 0x3F00u, 0xBF80u};
inline constexpr std::array<std::uint16_t, 12> kNormAnchors = {
    0x3F80u, 0xBF40u, 0x4040u, 0x3F00u, 0xBE80u, 0x3E80u,
    0x4080u, 0xC000u, 0x3FC0u, 0x4000u, 0xBF00u, 0x3F20u};

class Fixture {
 public:
  std::size_t d, r, heads, head_dim, qcount, l;

  std::vector<std::uint16_t> input, q_norm_weight, kv_norm_weight;
  std::vector<std::uint8_t> wq_a_codes, wq_a_scales;
  std::vector<std::uint8_t> wq_b_codes, wq_b_scales;
  std::vector<std::uint8_t> wkv_codes, wkv_scales;

  std::vector<std::uint8_t> qa_codes, qa_scales, qb_codes, qb_scales, kv_codes, kv_scales;
  std::vector<std::uint32_t> qnorm_normalized, qnorm_weighted, kvnorm_normalized, kvnorm_weighted;
  std::vector<std::uint16_t> qa_bf16, qr_bf16, kv_projected_bf16, q_bf16, kv_bf16;
  std::vector<std::uint16_t> q_out, kv_out;

  std::vector<std::uint8_t> t_qa_codes, t_qa_scales, t_qb_codes, t_qb_scales, t_kv_codes,
      t_kv_scales;
  std::vector<std::uint16_t> t_qa_bf16, t_qr_bf16, t_kv_projected_bf16;

  explicit Fixture(std::size_t d_ = 64, std::size_t r_ = 64, std::size_t heads_ = 2,
                   std::size_t head_dim_ = 64)
      : d(d_), r(r_), heads(heads_), head_dim(head_dim_), qcount(heads_ * head_dim_),
        l(head_dim_) {
    input = sequence(d, kInputAnchors, 0);
    q_norm_weight = sequence(r, kNormAnchors, 2);
    kv_norm_weight = sequence(l, kNormAnchors, 7);
    wq_a_codes.resize(r * d);
    wq_a_scales.resize((r / 32) * (d / 32));
    fill_matrix(wq_a_codes, wq_a_scales, r, d, 1);
    wq_b_codes.resize(qcount * r);
    wq_b_scales.resize((qcount / 32) * (r / 32));
    fill_matrix(wq_b_codes, wq_b_scales, qcount, r, 2);
    wkv_codes.resize(l * d);
    wkv_scales.resize((l / 32) * (d / 32));
    fill_matrix(wkv_codes, wkv_scales, l, d, 7);

    qa_codes.assign(d + kPad, kFill8);
    qa_scales.assign(d / 32 + kPad, kFill8);
    qb_codes.assign(r + kPad, kFill8);
    qb_scales.assign(r / 32 + kPad, kFill8);
    kv_codes.assign(d + kPad, kFill8);
    kv_scales.assign(d / 32 + kPad, kFill8);
    qnorm_normalized.assign(r + kPad, kFill32);
    qnorm_weighted.assign(r + kPad, kFill32);
    kvnorm_normalized.assign(l + kPad, kFill32);
    kvnorm_weighted.assign(l + kPad, kFill32);
    qa_bf16.assign(r + kPad, kFill16);
    qr_bf16.assign(r + kPad, kFill16);
    kv_projected_bf16.assign(l + kPad, kFill16);
    q_bf16.assign(qcount + kPad, kFill16);
    kv_bf16.assign(l + kPad, kFill16);
    q_out.assign(qcount + kPad, kFill16);
    kv_out.assign(l + kPad, kFill16);
    t_qa_codes.assign(d + kPad, kFill8);
    t_qa_scales.assign(d / 32 + kPad, kFill8);
    t_qb_codes.assign(r + kPad, kFill8);
    t_qb_scales.assign(r / 32 + kPad, kFill8);
    t_kv_codes.assign(d + kPad, kFill8);
    t_kv_scales.assign(d / 32 + kPad, kFill8);
    t_qa_bf16.assign(r + kPad, kFill16);
    t_qr_bf16.assign(r + kPad, kFill16);
    t_kv_projected_bf16.assign(l + kPad, kFill16);
  }

  static std::vector<std::uint16_t> sequence(std::size_t length,
                                             const std::array<std::uint16_t, 12>& anchors,
                                             std::size_t offset) {
    std::vector<std::uint16_t> result(length);
    for (std::size_t i = 0; i < length; ++i) result[i] = anchors[(i + offset) % anchors.size()];
    return result;
  }

  static std::uint8_t valid_code(std::size_t index) {
    index %= 254;
    return static_cast<std::uint8_t>(index < 127 ? index : index + 1);
  }

  static void fill_matrix(std::vector<std::uint8_t>& codes, std::vector<std::uint8_t>& scales,
                          std::size_t n, std::size_t k, std::size_t seed) {
    for (std::size_t row = 0; row < n; ++row) {
      for (std::size_t col = 0; col < k; ++col) {
        codes[row * k + col] = valid_code(row * 5 + col * 3 + col / 11 + seed);
      }
    }
    const std::size_t stride = k / 32;
    for (std::size_t band = 0; band < n / 32; ++band) {
      for (std::size_t block = 0; block < stride; ++block) {
        scales[band * stride + block] =
            static_cast<std::uint8_t>(0x7Au + (band * 3 + block + seed) % 4);
      }
    }
  }

  static void alternating(std::vector<std::uint8_t>& codes, std::vector<std::uint8_t>& scales,
                          std::size_t n, std::size_t k) {
    std::fill(codes.begin(), codes.end(), 0);
    for (std::size_t row = 0; row < n; ++row) {
      codes[row * k] = 0x38u;
      if (row % 2) codes[row * k + 1] = 0x04u;
    }
    std::fill(scales.begin(), scales.end(), 0x7Fu);
  }

  static void constant(std::vector<std::uint8_t>& codes, std::vector<std::uint8_t>& scales,
                       std::uint8_t code, std::uint8_t scale) {
    std::fill(codes.begin(), codes.end(), code);
    std::fill(scales.begin(), scales.end(), scale);
  }

  static void zero_linear(std::vector<std::uint8_t>& codes, std::vector<std::uint8_t>& scales) {
    constant(codes, scales, 0, 0x7F);
  }

  core::AttentionProjectionParams params() const {
    return {{r, d, wq_a_codes, wq_a_scales},
            {qcount, r, wq_b_codes, wq_b_scales},
            {l, d, wkv_codes, wkv_scales},
            q_norm_weight,
            kv_norm_weight};
  }

  core::AttentionProjectionWorkspace workspace() {
    return {{{qa_codes.data(), d}, {qa_scales.data(), d / 32}},
            {{qb_codes.data(), r}, {qb_scales.data(), r / 32}},
            {{kv_codes.data(), d}, {kv_scales.data(), d / 32}},
            {{qnorm_normalized.data(), r}, {qnorm_weighted.data(), r}},
            {{kvnorm_normalized.data(), l}, {kvnorm_weighted.data(), l}},
            {qa_bf16.data(), r},
            {qr_bf16.data(), r},
            {kv_projected_bf16.data(), l},
            {q_bf16.data(), qcount},
            {kv_bf16.data(), l}};
  }

  core::AttentionProjectionWorkspace workspace_full() {
    return {{{qa_codes.data(), d + kPad}, {qa_scales.data(), d / 32 + kPad}},
            {{qb_codes.data(), r + kPad}, {qb_scales.data(), r / 32 + kPad}},
            {{kv_codes.data(), d + kPad}, {kv_scales.data(), d / 32 + kPad}},
            {{qnorm_normalized.data(), r + kPad}, {qnorm_weighted.data(), r + kPad}},
            {{kvnorm_normalized.data(), l + kPad}, {kvnorm_weighted.data(), l + kPad}},
            {qa_bf16.data(), r + kPad},
            {qr_bf16.data(), r + kPad},
            {kv_projected_bf16.data(), l + kPad},
            {q_bf16.data(), qcount + kPad},
            {kv_bf16.data(), l + kPad}};
  }

  core::detail::AttentionProjectionTrace trace() {
    return {{t_qa_codes.data(), d},
            {t_qa_scales.data(), d / 32},
            {t_qa_bf16.data(), r},
            {t_qr_bf16.data(), r},
            {t_qb_codes.data(), r},
            {t_qb_scales.data(), r / 32},
            {t_kv_codes.data(), d},
            {t_kv_scales.data(), d / 32},
            {t_kv_projected_bf16.data(), l}};
  }

  core::detail::AttentionProjectionTrace trace_full() {
    return {{t_qa_codes.data(), d + kPad},
            {t_qa_scales.data(), d / 32 + kPad},
            {t_qa_bf16.data(), r + kPad},
            {t_qr_bf16.data(), r + kPad},
            {t_qb_codes.data(), r + kPad},
            {t_qb_scales.data(), r / 32 + kPad},
            {t_kv_codes.data(), d + kPad},
            {t_kv_scales.data(), d / 32 + kPad},
            {t_kv_projected_bf16.data(), l + kPad}};
  }

  core::detail::AttentionProjectionShape shape() const { return {d, r, heads, head_dim}; }
  std::span<std::uint16_t> qout() { return {q_out.data(), qcount}; }
  std::span<const std::uint16_t> qout() const { return {q_out.data(), qcount}; }
  std::span<std::uint16_t> kvout() { return {kv_out.data(), l}; }
  std::span<const std::uint16_t> kvout() const { return {kv_out.data(), l}; }
  std::span<std::uint16_t> qout_full() { return {q_out.data(), qcount + kPad}; }
  std::span<const std::uint16_t> qout_full() const { return {q_out.data(), qcount + kPad}; }
  std::span<std::uint16_t> kvout_full() { return {kv_out.data(), l + kPad}; }
  std::span<const std::uint16_t> kvout_full() const { return {kv_out.data(), l + kPad}; }

  void make_q_a_overflow() {
    std::fill(input.begin(), input.end(), 0x7F7Fu);
    constant(wq_a_codes, wq_a_scales, 0x7E, 0xFE);
  }

  void make_qr_overflow() {
    std::fill(input.begin(), input.end(), 0x3F80u);
    alternating(wq_a_codes, wq_a_scales, r, d);
    std::fill(q_norm_weight.begin(), q_norm_weight.end(), 0x7F7Fu);
  }

  void make_v_overflow() {
    std::fill(input.begin(), input.end(), 0x7F7Fu);
    zero_linear(wq_a_codes, wq_a_scales);
    std::fill(q_norm_weight.begin(), q_norm_weight.end(), 0x3F80u);
    zero_linear(wq_b_codes, wq_b_scales);
    constant(wkv_codes, wkv_scales, 0x7E, 0xFE);
  }

  void make_final_q_inf() {
    std::fill(input.begin(), input.end(), 0x3F80u);
    alternating(wq_a_codes, wq_a_scales, r, d);
    std::fill(q_norm_weight.begin(), q_norm_weight.end(), 0x3F80u);
    constant(wq_b_codes, wq_b_scales, 0x38, 0xFE);
  }

  void make_final_q_nan() {
    make_final_q_inf();
    std::fill(wq_b_codes.begin(), wq_b_codes.end(), 0x38u);
    for (std::size_t row = 0; row < qcount; ++row) wq_b_codes[row * r] = 0xFEu;
  }

  void make_final_kv_inf() {
    std::fill(input.begin(), input.end(), 0x3F80u);
    zero_linear(wq_a_codes, wq_a_scales);
    std::fill(q_norm_weight.begin(), q_norm_weight.end(), 0x3F80u);
    zero_linear(wq_b_codes, wq_b_scales);
    alternating(wkv_codes, wkv_scales, l, d);
    std::fill(kv_norm_weight.begin(), kv_norm_weight.end(), 0x7F7Fu);
  }

  bool readonly_equal(const Fixture& other) const {
    return d == other.d && r == other.r && heads == other.heads && head_dim == other.head_dim &&
           input == other.input && q_norm_weight == other.q_norm_weight &&
           kv_norm_weight == other.kv_norm_weight && wq_a_codes == other.wq_a_codes &&
           wq_a_scales == other.wq_a_scales && wq_b_codes == other.wq_b_codes &&
           wq_b_scales == other.wq_b_scales && wkv_codes == other.wkv_codes &&
           wkv_scales == other.wkv_scales;
  }

  bool workspace_equal(const Fixture& other) const {
    return qa_codes == other.qa_codes && qa_scales == other.qa_scales &&
           qb_codes == other.qb_codes && qb_scales == other.qb_scales &&
           kv_codes == other.kv_codes && kv_scales == other.kv_scales &&
           qnorm_normalized == other.qnorm_normalized &&
           qnorm_weighted == other.qnorm_weighted &&
           kvnorm_normalized == other.kvnorm_normalized &&
           kvnorm_weighted == other.kvnorm_weighted && qa_bf16 == other.qa_bf16 &&
           qr_bf16 == other.qr_bf16 && kv_projected_bf16 == other.kv_projected_bf16 &&
           q_bf16 == other.q_bf16 && kv_bf16 == other.kv_bf16;
  }

  bool formal_equal(const Fixture& other) const {
    return q_out == other.q_out && kv_out == other.kv_out && t_qa_codes == other.t_qa_codes &&
           t_qa_scales == other.t_qa_scales && t_qa_bf16 == other.t_qa_bf16 &&
           t_qr_bf16 == other.t_qr_bf16 && t_qb_codes == other.t_qb_codes &&
           t_qb_scales == other.t_qb_scales && t_kv_codes == other.t_kv_codes &&
           t_kv_scales == other.t_kv_scales &&
           t_kv_projected_bf16 == other.t_kv_projected_bf16;
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) && formal_equal(other);
  }

  template <class T, class F>
  static bool tail(const std::vector<T>& values, std::size_t prefix, F fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix), values.end(),
                       [fill](T value) { return value == fill; });
  }

  bool tails_intact() const {
    return tail(qa_codes, d, kFill8) && tail(qa_scales, d / 32, kFill8) &&
           tail(qb_codes, r, kFill8) && tail(qb_scales, r / 32, kFill8) &&
           tail(kv_codes, d, kFill8) && tail(kv_scales, d / 32, kFill8) &&
           tail(qnorm_normalized, r, kFill32) && tail(qnorm_weighted, r, kFill32) &&
           tail(kvnorm_normalized, l, kFill32) && tail(kvnorm_weighted, l, kFill32) &&
           tail(qa_bf16, r, kFill16) && tail(qr_bf16, r, kFill16) &&
           tail(kv_projected_bf16, l, kFill16) && tail(q_bf16, qcount, kFill16) &&
           tail(kv_bf16, l, kFill16) && tail(q_out, qcount, kFill16) &&
           tail(kv_out, l, kFill16) && tail(t_qa_codes, d, kFill8) &&
           tail(t_qa_scales, d / 32, kFill8) && tail(t_qb_codes, r, kFill8) &&
           tail(t_qb_scales, r / 32, kFill8) && tail(t_kv_codes, d, kFill8) &&
           tail(t_kv_scales, d / 32, kFill8) && tail(t_qa_bf16, r, kFill16) &&
           tail(t_qr_bf16, r, kFill16) && tail(t_kv_projected_bf16, l, kFill16);
  }
};

}  // namespace attention_test
