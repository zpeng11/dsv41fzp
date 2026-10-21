#pragma once

#include "df/core/attention_output_projection.h"
#include "attention_output_projection_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace attention_output_test {

namespace core = df::core;
namespace detail = df::core::detail;

inline constexpr std::size_t kPad = 2;
inline constexpr std::uint8_t kFill8 = 0xA5u;
inline constexpr std::uint16_t kFill16 = 0xA5A5u;
inline constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;

inline constexpr std::array<std::uint16_t, 12> kInputAnchors = {
    0x3F81u, 0xBF42u, 0x3EA7u, 0x4001u, 0xBE93u, 0x3D81u,
    0x8000u, 0x0001u, 0x4123u, 0xC0A0u, 0x3F00u, 0xBF80u};
inline constexpr std::array<std::uint16_t, 12> kWeightAnchors = {
    0x3F80u, 0xBF00u, 0x3E80u, 0xBE00u, 0x4000u, 0xBF80u,
    0x3D80u, 0xBD00u, 0x4080u, 0xC000u, 0x3F40u, 0xBE80u};
inline constexpr std::array<std::uint8_t, 12> kFp8Codes = {
    0x00u, 0x20u, 0x28u, 0x30u, 0x38u, 0x40u,
    0x80u, 0xA0u, 0xA8u, 0xB0u, 0xB8u, 0xC0u};

class Fixture {
 public:
  std::size_t d, g, n, k, m, input_count;
  std::vector<std::uint16_t> input, wo_a_weight;
  std::vector<std::uint8_t> wo_b_codes, wo_b_scales;
  std::vector<std::uint32_t> accumulator_bits;
  std::vector<std::uint16_t> middle_bf16, result_bf16, out;
  std::vector<std::uint8_t> quant_codes, quant_scales;
  std::vector<std::uint32_t> t_accumulator_bits;
  std::vector<std::uint16_t> t_middle_bf16;
  std::vector<std::uint8_t> t_quant_codes, t_quant_scales;

  explicit Fixture(std::size_t d_ = 64, std::size_t g_ = 2, std::size_t n_ = 32,
                   std::size_t k_ = 64)
      : d(d_), g(g_), n(n_), k(k_), m(g_ * n_), input_count(g_ * k_) {
    input.resize(input_count);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = kInputAnchors[i % kInputAnchors.size()];
    wo_a_weight.resize(g * n * k);
    for (std::size_t group = 0; group < g; ++group) {
      for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < k; ++column) {
          const std::size_t index = (group * n + row) * k + column;
          wo_a_weight[index] =
              kWeightAnchors[(group * 7 + row * 5 + column * 3 + column / 9 + 2) %
                             kWeightAnchors.size()];
        }
      }
    }
    wo_b_codes.resize(d * m);
    for (std::size_t row = 0; row < d; ++row) {
      for (std::size_t column = 0; column < m; ++column) {
        wo_b_codes[row * m + column] =
            kFp8Codes[(row * 5 + column * 3 + column / 11 + 3) % kFp8Codes.size()];
      }
    }
    wo_b_scales.resize((d / 32) * (m / 32));
    for (std::size_t row_band = 0; row_band < d / 32; ++row_band) {
      for (std::size_t block = 0; block < m / 32; ++block) {
        wo_b_scales[row_band * (m / 32) + block] =
            static_cast<std::uint8_t>(0x79u + (row_band * 3 + block + 3) % 5);
      }
    }
    accumulator_bits.assign(m + kPad, kFill32);
    middle_bf16.assign(m + kPad, kFill16);
    quant_codes.assign(m + kPad, kFill8);
    quant_scales.assign(m / 32 + kPad, kFill8);
    result_bf16.assign(d + kPad, kFill16);
    out.assign(d + kPad, kFill16);
    t_accumulator_bits.assign(m + kPad, kFill32);
    t_middle_bf16.assign(m + kPad, kFill16);
    t_quant_codes.assign(m + kPad, kFill8);
    t_quant_scales.assign(m / 32 + kPad, kFill8);
  }

  core::AttentionOutputProjectionParams params() const {
    return {{g, n, k, wo_a_weight}, {d, m, wo_b_codes, wo_b_scales}};
  }

  core::AttentionOutputProjectionWorkspace workspace() {
    return {{{accumulator_bits.data(), m}}, {middle_bf16.data(), m},
            {{quant_codes.data(), m}, {quant_scales.data(), m / 32}},
            {result_bf16.data(), d}};
  }

  core::AttentionOutputProjectionWorkspace workspace_full() {
    return {{{accumulator_bits.data(), m + kPad}}, {middle_bf16.data(), m + kPad},
            {{quant_codes.data(), m + kPad}, {quant_scales.data(), m / 32 + kPad}},
            {result_bf16.data(), d + kPad}};
  }

  detail::AttentionOutputProjectionTrace trace() {
    return {{t_accumulator_bits.data(), m}, {t_middle_bf16.data(), m},
            {t_quant_codes.data(), m}, {t_quant_scales.data(), m / 32}};
  }

  detail::AttentionOutputProjectionTrace trace_full() {
    return {{t_accumulator_bits.data(), m + kPad}, {t_middle_bf16.data(), m + kPad},
            {t_quant_codes.data(), m + kPad}, {t_quant_scales.data(), m / 32 + kPad}};
  }

  detail::AttentionOutputProjectionShape shape() const { return {d, g, n, k}; }
  std::span<std::uint16_t> output() { return {out.data(), d}; }
  std::span<std::uint16_t> output_full() { return out; }

  void make_product_overflow() {
    std::fill(input.begin(), input.end(), 0x4000u);
    std::fill(wo_a_weight.begin(), wo_a_weight.end(), 0u);
    std::fill_n(wo_a_weight.begin(), static_cast<std::ptrdiff_t>(k), 0x3F80u);
    wo_a_weight[k] = 0x7F7Fu;
  }

  void make_middle_inf() {
    std::fill(input.begin(), input.end(), 0x3F80u);
    std::fill(wo_a_weight.begin(), wo_a_weight.end(), 0u);
    for (std::size_t row = 0; row < m; ++row) {
      const std::size_t offset = row * k;
      wo_a_weight[offset] = 0x7F7Fu;
      wo_a_weight[offset + 1] = 0x7B00u;
    }
  }

  void make_identity_grouped() {
    std::fill(input.begin(), input.end(), 0x3F80u);
    std::fill(wo_a_weight.begin(), wo_a_weight.end(), 0u);
    for (std::size_t group = 0; group < g; ++group) {
      for (std::size_t row = 0; row < n; ++row) {
        wo_a_weight[(group * n + row) * k + (row % k)] = 0x3F80u;
      }
    }
  }

  void make_final_inf() {
    make_identity_grouped();
    std::fill(wo_b_codes.begin(), wo_b_codes.end(), 0x7Eu);
    std::fill(wo_b_scales.begin(), wo_b_scales.end(), 0xFEu);
  }

  void make_final_nan() {
    make_identity_grouped();
    std::fill(wo_b_codes.begin(), wo_b_codes.end(), 0u);
    for (std::size_t row = 0; row < d; ++row) {
      for (std::size_t column = 0; column < m; ++column) {
        wo_b_codes[row * m + column] = column < 32 ? 0x7Eu : 0xFEu;
      }
    }
    std::fill(wo_b_scales.begin(), wo_b_scales.end(), 0xFEu);
  }

  bool readonly_equal(const Fixture& other) const {
    return d == other.d && g == other.g && n == other.n && k == other.k &&
           input == other.input && wo_a_weight == other.wo_a_weight &&
           wo_b_codes == other.wo_b_codes && wo_b_scales == other.wo_b_scales;
  }

  bool workspace_equal(const Fixture& other) const {
    return accumulator_bits == other.accumulator_bits && middle_bf16 == other.middle_bf16 &&
           quant_codes == other.quant_codes && quant_scales == other.quant_scales &&
           result_bf16 == other.result_bf16;
  }

  bool formal_equal(const Fixture& other) const {
    return out == other.out && t_accumulator_bits == other.t_accumulator_bits &&
           t_middle_bf16 == other.t_middle_bf16 && t_quant_codes == other.t_quant_codes &&
           t_quant_scales == other.t_quant_scales;
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) && formal_equal(other);
  }

  template <class T>
  static bool tail(const std::vector<T>& values, std::size_t prefix, T fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix), values.end(),
                       [fill](T value) { return value == fill; });
  }

  bool tails_intact() const {
    return tail(accumulator_bits, m, kFill32) && tail(middle_bf16, m, kFill16) &&
           tail(quant_codes, m, kFill8) && tail(quant_scales, m / 32, kFill8) &&
           tail(result_bf16, d, kFill16) && tail(out, d, kFill16) &&
           tail(t_accumulator_bits, m, kFill32) && tail(t_middle_bf16, m, kFill16) &&
           tail(t_quant_codes, m, kFill8) && tail(t_quant_scales, m / 32, kFill8);
  }
};

}  // namespace attention_output_test
