#pragma once

#include "df/attn/engram.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0045 shared Engram fixture. Includes only the public production header; the
// private shape/trace aggregates are supplied by the caller through shape<>()
// and trace<>(). The small shape shrinks D, C and J while H and the table row
// count stay at their model values. The full shape is a sparse zero baseline:
// a complete model-sized wkv matrix whose codes are zero except a narrow band
// of value rows, so the public consumer exercises the real full-size cost
// without a dense synthetic weight generator.
namespace engram_test {

namespace attn = df::attn;
namespace quant = df::quant;

// Model specification: four residual copies. Kept local so the public header
// does not need a core dependency.
inline constexpr std::size_t kH = 4;
inline constexpr std::size_t kModelD = 5120;
inline constexpr std::size_t kModelC = 24;
inline constexpr std::size_t kModelJ = 256;
inline constexpr std::size_t kModelK = kModelC * kModelJ;
inline constexpr std::size_t kModelN = (kH + 1) * kModelD;
inline constexpr std::int64_t kTableRows = 384006168;

inline constexpr std::size_t kPad = 2;
inline constexpr std::uint8_t kFill8 = 0xA5u;
inline constexpr std::uint16_t kFill16 = 0xA5A5u;
inline constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;
inline constexpr std::uint8_t kScaleOne = 0x7Fu;

inline constexpr std::array<std::uint8_t, 12> kCodeAnchors = {
    0x30u, 0xB0u, 0x38u, 0xB8u, 0x40u, 0xC0u,
    0x28u, 0xA8u, 0x50u, 0xD0u, 0x00u, 0x80u};
inline constexpr std::array<std::uint16_t, 12> kResidualAnchors = {
    0x3F80u, 0xBF80u, 0x3F00u, 0xBF00u, 0x0000u, 0x8000u,
    0x4000u, 0xC000u, 0x3E80u, 0xBE80u, 0x4040u, 0xC040u};
inline constexpr std::array<std::uint16_t, 12> kGateAnchors = {
    0x3F80u, 0xBF80u, 0x3F00u, 0xBF00u, 0x3E00u, 0xBE00u,
    0x4000u, 0xC000u, 0x0000u, 0x8000u, 0x3D80u, 0xBD80u};

inline std::uint8_t row_scale(std::size_t column, std::size_t block) {
  return static_cast<std::uint8_t>(0x7Au + (column * 3 + block + 1) % 4);
}

inline std::uint8_t wkv_scale(std::size_t band, std::size_t block) {
  return static_cast<std::uint8_t>(0x7Au + (band * 3 + block + 1) % 4);
}

class Fixture {
 public:
  std::size_t h, d, c, j;
  std::int64_t t;

  // Borrowed read-only material.
  std::vector<std::uint16_t> residual;
  std::vector<std::int64_t> hash_ids;
  std::vector<std::uint8_t> row_codes, row_scales;
  std::vector<std::uint8_t> wkv_codes, wkv_scales;
  std::vector<std::uint16_t> q_weight, k_weight;

  // Production workspace, one buffer per contracted field.
  std::vector<std::uint16_t> rows_bf16;
  std::vector<std::uint8_t> wkv_input_codes, wkv_input_scales;
  std::vector<std::uint16_t> kv_bf16;
  std::vector<std::uint32_t> merged_bits;

  // Formal output.
  std::vector<std::uint16_t> out;

  // Observation buffers, one per trace field.
  std::vector<std::uint16_t> t_rows_bf16, t_kv_bf16;
  std::vector<std::uint32_t> t_h_mean, t_h_den, t_h_inv;
  std::vector<std::uint32_t> t_key_mean, t_key_den, t_key_inv;
  std::vector<std::uint32_t> t_rstd, t_dot_sum, t_dot_rstd, t_dot;
  std::vector<std::uint32_t> t_sqrt, t_gate, t_merged;

  explicit Fixture(std::size_t d_ = 32, std::size_t c_ = 3,
                   std::size_t j_ = 32, bool sparse_wkv = false)
      : h(kH), d(d_), c(c_), j(j_), t(kTableRows) {
    const std::size_t k = c * j;
    const std::size_t n = (h + 1) * d;

    residual.resize(h * d);
    for (std::size_t index = 0; index < h * d; ++index)
      residual[index] = kResidualAnchors[(index * 5 + 1) % kResidualAnchors.size()];

    hash_ids.resize(c);
    for (std::size_t index = 0; index < c; ++index)
      hash_ids[index] = std::array<std::int64_t, 3>{5, 1, 5}[index % 3];

    row_codes.resize(k);
    for (std::size_t index = 0; index < k; ++index)
      row_codes[index] = kCodeAnchors[(index * 5 + 1) % kCodeAnchors.size()];
    row_scales.resize(c * (j / 32));
    for (std::size_t column = 0; column < c; ++column)
      for (std::size_t block = 0; block < j / 32; ++block)
        row_scales[column * (j / 32) + block] = row_scale(column, block);

    if (sparse_wkv) {
      wkv_codes.assign(n * k, 0);
      wkv_scales.assign((n / 32) * (k / 32), kScaleOne);
      for (std::size_t row = h * d; row < n; ++row)
        for (std::size_t column = 0; column < std::min<std::size_t>(k, 64); ++column)
          wkv_codes[row * k + column] =
              kCodeAnchors[(row * 5 + column * 3 + column / 7 + 1) %
                           kCodeAnchors.size()];
    } else {
      wkv_codes.resize(n * k);
      for (std::size_t row = 0; row < n; ++row)
        for (std::size_t column = 0; column < k; ++column)
          wkv_codes[row * k + column] =
              kCodeAnchors[(row * 5 + column * 3 + column / 7 + 1) %
                           kCodeAnchors.size()];
      wkv_scales.resize((n / 32) * (k / 32));
      for (std::size_t band = 0; band < n / 32; ++band)
        for (std::size_t block = 0; block < k / 32; ++block)
          wkv_scales[band * (k / 32) + block] = wkv_scale(band, block);
    }

    q_weight.resize(h * d);
    k_weight.resize(h * d);
    for (std::size_t index = 0; index < h * d; ++index) {
      std::uint16_t q = kGateAnchors[(index * 7 + 1) % kGateAnchors.size()];
      if (((index / d) % 2) != 0) q ^= 0x8000u;
      q_weight[index] = q;
      k_weight[index] = kGateAnchors[(index * 11 + 2) % kGateAnchors.size()];
    }

    rows_bf16.assign(k + kPad, kFill16);
    wkv_input_codes.assign(k + kPad, kFill8);
    wkv_input_scales.assign(k / 32 + kPad, kFill8);
    kv_bf16.assign(n + kPad, kFill16);
    merged_bits.assign(h * d + kPad, kFill32);
    out.assign(h * d + kPad, kFill16);

    t_rows_bf16.assign(k + kPad, kFill16);
    t_kv_bf16.assign(n + kPad, kFill16);
    for (std::vector<std::uint32_t>* field :
         {&t_h_mean, &t_h_den, &t_h_inv, &t_key_mean, &t_key_den, &t_key_inv,
          &t_rstd, &t_dot_sum, &t_dot_rstd, &t_dot, &t_sqrt, &t_gate})
      field->assign(h + kPad, kFill32);
    t_merged.assign(h * d + kPad, kFill32);
  }

  attn::EngramParams params() const {
    quant::Fp8Matrix wkv{(h + 1) * d, c * j, wkv_codes, wkv_scales};
    return {.rows = {hash_ids, row_codes, row_scales},
            .wkv = wkv,
            .q_weight_bf16 = q_weight,
            .k_weight_bf16 = k_weight};
  }

  attn::EngramWorkspace workspace() {
    attn::EngramWorkspace result{};
    result.rows_bf16 = {rows_bf16.data(), c * j};
    result.wkv_linear = {{wkv_input_codes.data(), c * j},
                         {wkv_input_scales.data(), (c * j) / 32}};
    result.kv_bf16 = {kv_bf16.data(), (h + 1) * d};
    result.merged_bits = {merged_bits.data(), h * d};
    return result;
  }

  attn::EngramWorkspace workspace_full() {
    attn::EngramWorkspace result{};
    result.rows_bf16 = rows_bf16;
    result.wkv_linear = {wkv_input_codes, wkv_input_scales};
    result.kv_bf16 = kv_bf16;
    result.merged_bits = merged_bits;
    return result;
  }

  template <class Trace>
  Trace trace() {
    return Trace{.rows_bf16 = {t_rows_bf16.data(), c * j},
                 .kv_bf16 = {t_kv_bf16.data(), (h + 1) * d},
                 .h_mean_bits = {t_h_mean.data(), h},
                 .h_denominator_bits = {t_h_den.data(), h},
                 .h_inverse_bits = {t_h_inv.data(), h},
                 .key_mean_bits = {t_key_mean.data(), h},
                 .key_denominator_bits = {t_key_den.data(), h},
                 .key_inverse_bits = {t_key_inv.data(), h},
                 .rstd_bits = {t_rstd.data(), h},
                 .dot_accumulator_bits = {t_dot_sum.data(), h},
                 .dot_rstd_bits = {t_dot_rstd.data(), h},
                 .dot_bits = {t_dot.data(), h},
                 .sqrt_bits = {t_sqrt.data(), h},
                 .gate_bits = {t_gate.data(), h},
                 .merged_bits = {t_merged.data(), h * d}};
  }

  template <class Trace>
  Trace trace_full() {
    return Trace{.rows_bf16 = t_rows_bf16,
                 .kv_bf16 = t_kv_bf16,
                 .h_mean_bits = t_h_mean,
                 .h_denominator_bits = t_h_den,
                 .h_inverse_bits = t_h_inv,
                 .key_mean_bits = t_key_mean,
                 .key_denominator_bits = t_key_den,
                 .key_inverse_bits = t_key_inv,
                 .rstd_bits = t_rstd,
                 .dot_accumulator_bits = t_dot_sum,
                 .dot_rstd_bits = t_dot_rstd,
                 .dot_bits = t_dot,
                 .sqrt_bits = t_sqrt,
                 .gate_bits = t_gate,
                 .merged_bits = t_merged};
  }

  template <class Shape>
  Shape shape() const {
    return {d, c, j};
  }

  std::span<const std::uint16_t> residual_span() const { return residual; }
  std::span<const std::int64_t> hash_span() const { return hash_ids; }
  std::span<const std::uint8_t> row_code_span() const { return row_codes; }
  std::span<const std::uint8_t> row_scale_span() const { return row_scales; }
  std::span<const std::uint8_t> wkv_code_span() const { return wkv_codes; }
  std::span<const std::uint8_t> wkv_scale_span() const { return wkv_scales; }
  std::span<const std::uint16_t> q_span() const { return q_weight; }
  std::span<const std::uint16_t> k_span() const { return k_weight; }

  std::span<std::uint16_t> out_prefix() { return {out.data(), h * d}; }
  std::span<std::uint16_t> out_span() { return out; }
  const std::span<const std::uint16_t> out_prefix() const {
    return {out.data(), h * d};
  }
  std::span<const std::uint16_t> out_span() const { return out; }

  std::span<const std::uint16_t> rows_work_prefix() const {
    return {rows_bf16.data(), c * j};
  }
  std::span<const std::uint8_t> codes_work_prefix() const {
    return {wkv_input_codes.data(), c * j};
  }
  std::span<const std::uint8_t> scales_work_prefix() const {
    return {wkv_input_scales.data(), (c * j) / 32};
  }
  std::span<const std::uint16_t> kv_work_prefix() const {
    return {kv_bf16.data(), (h + 1) * d};
  }
  std::span<const std::uint32_t> merged_work_prefix() const {
    return {merged_bits.data(), h * d};
  }

  std::span<const std::uint16_t> t_rows_prefix() const {
    return {t_rows_bf16.data(), c * j};
  }
  std::span<const std::uint16_t> t_kv_prefix() const {
    return {t_kv_bf16.data(), (h + 1) * d};
  }
  std::span<const std::uint32_t> t_gate_prefix() const {
    return {t_gate.data(), h};
  }
  std::span<const std::uint32_t> t_merged_prefix() const {
    return {t_merged.data(), h * d};
  }

  void reset_destinations() {
    const auto fill16 = [](std::vector<std::uint16_t>& values) {
      std::fill(values.begin(), values.end(), kFill16);
    };
    const auto fill8 = [](std::vector<std::uint8_t>& values) {
      std::fill(values.begin(), values.end(), kFill8);
    };
    const auto fill32 = [](std::vector<std::uint32_t>& values) {
      std::fill(values.begin(), values.end(), kFill32);
    };
    fill16(rows_bf16);
    fill8(wkv_input_codes);
    fill8(wkv_input_scales);
    fill16(kv_bf16);
    fill32(merged_bits);
    fill16(out);
    fill16(t_rows_bf16);
    fill16(t_kv_bf16);
    for (std::vector<std::uint32_t>* field :
         {&t_h_mean, &t_h_den, &t_h_inv, &t_key_mean, &t_key_den, &t_key_inv,
          &t_rstd, &t_dot_sum, &t_dot_rstd, &t_dot, &t_sqrt, &t_gate})
      fill32(*field);
    fill32(t_merged);
  }

  bool readonly_equal(const Fixture& other) const {
    return h == other.h && d == other.d && c == other.c && j == other.j &&
           t == other.t && residual == other.residual &&
           hash_ids == other.hash_ids && row_codes == other.row_codes &&
           row_scales == other.row_scales && wkv_codes == other.wkv_codes &&
           wkv_scales == other.wkv_scales && q_weight == other.q_weight &&
           k_weight == other.k_weight;
  }

  bool workspace_equal(const Fixture& other) const {
    return rows_bf16 == other.rows_bf16 &&
           wkv_input_codes == other.wkv_input_codes &&
           wkv_input_scales == other.wkv_input_scales &&
           kv_bf16 == other.kv_bf16 && merged_bits == other.merged_bits;
  }

  bool formal_equal(const Fixture& other) const {
    return out == other.out && t_rows_bf16 == other.t_rows_bf16 &&
           t_kv_bf16 == other.t_kv_bf16 && t_h_mean == other.t_h_mean &&
           t_h_den == other.t_h_den && t_h_inv == other.t_h_inv &&
           t_key_mean == other.t_key_mean && t_key_den == other.t_key_den &&
           t_key_inv == other.t_key_inv && t_rstd == other.t_rstd &&
           t_dot_sum == other.t_dot_sum && t_dot_rstd == other.t_dot_rstd &&
           t_dot == other.t_dot && t_sqrt == other.t_sqrt &&
           t_gate == other.t_gate && t_merged == other.t_merged;
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) && formal_equal(other);
  }

  static bool tail_is(const std::vector<std::uint8_t>& values, std::size_t used,
                      std::uint8_t fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                       values.end(),
                       [fill](std::uint8_t value) { return value == fill; });
  }
  static bool tail_is(const std::vector<std::uint16_t>& values, std::size_t used,
                      std::uint16_t fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                       values.end(),
                       [fill](std::uint16_t value) { return value == fill; });
  }
  static bool tail_is(const std::vector<std::uint32_t>& values, std::size_t used,
                      std::uint32_t fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                       values.end(),
                       [fill](std::uint32_t value) { return value == fill; });
  }

  bool tails_intact() const {
    const std::size_t k = c * j;
    const std::size_t n = (h + 1) * d;
    return tail_is(rows_bf16, k, kFill16) &&
           tail_is(wkv_input_codes, k, kFill8) &&
           tail_is(wkv_input_scales, k / 32, kFill8) &&
           tail_is(kv_bf16, n, kFill16) &&
           tail_is(merged_bits, h * d, kFill32) &&
           tail_is(out, h * d, kFill16) &&
           tail_is(t_rows_bf16, k, kFill16) &&
           tail_is(t_kv_bf16, n, kFill16) &&
           tail_is(t_h_mean, h, kFill32) && tail_is(t_h_den, h, kFill32) &&
           tail_is(t_h_inv, h, kFill32) &&
           tail_is(t_key_mean, h, kFill32) &&
           tail_is(t_key_den, h, kFill32) &&
           tail_is(t_key_inv, h, kFill32) && tail_is(t_rstd, h, kFill32) &&
           tail_is(t_dot_sum, h, kFill32) &&
           tail_is(t_dot_rstd, h, kFill32) && tail_is(t_dot, h, kFill32) &&
           tail_is(t_sqrt, h, kFill32) && tail_is(t_gate, h, kFill32) &&
           tail_is(t_merged, h * d, kFill32);
  }

  // Legal finite materials whose row dequantization overflows BF16.
  void make_runtime_rows() {
    std::fill(row_codes.begin(), row_codes.end(), 0x7Eu);
    std::fill(row_scales.begin(), row_scales.end(), 0xFEu);
  }

  // Legal finite rows and a large finite wkv whose projection overflows BF16.
  void make_runtime_kv() {
    std::fill(row_codes.begin(), row_codes.end(), 0x7Eu);
    std::fill(row_scales.begin(), row_scales.end(), 0xF0u);
    std::fill(wkv_codes.begin(), wkv_codes.end(), 0x7Eu);
    std::fill(wkv_scales.begin(), wkv_scales.end(), 0xF0u);
  }

  // Legal finite q/k and residual whose FP32 gate stages overflow.
  void make_runtime_qk() {
    std::fill(residual.begin(), residual.end(), 0x7F7Eu);
    std::fill(q_weight.begin(), q_weight.end(), 0x7F7Eu);
    std::fill(k_weight.begin(), k_weight.end(), 0x7F7Eu);
  }
};

}  // namespace engram_test
