#pragma once

#include "df/attn/swa_sublayer.h"
#include "swa_attention_fixture.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0043 shared SWA-sublayer fixture. Includes only the public production
// headers; private shape/trace aggregates are supplied by the caller through
// shape<>() and trace<>(). The nested SWA materials, dimensions and workspace
// construction are reused from the accepted P0042 fixture. Heads and head_dim
// stay at the model values; only D, Q rank, groups and O rank may shrink.
namespace swa_sublayer_test {

namespace attn = df::attn;
namespace core = df::core;
namespace quant = df::quant;
namespace swa = swa_attention_test;

using BaseFixture = swa_attention_test::Fixture;

inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kMixCount = core::kMhcMixCount;
inline constexpr std::size_t kPad = 2;
inline constexpr std::uint16_t kFill16 = swa_attention_test::kFill16;
inline constexpr std::uint32_t kFill32 = swa_attention_test::kFill32;

inline std::uint32_t float_bits(float value) {
  return std::bit_cast<std::uint32_t>(value);
}

inline std::uint16_t bf16_bits(float value) {
  std::uint32_t bits = float_bits(value);
  const std::uint32_t round = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>((bits + round) >> 16);
}

class Fixture {
 public:
  BaseFixture swa;

  std::size_t d, l, position;

  // Borrowed read-only sublayer materials.
  std::vector<std::uint16_t> residual;
  std::vector<std::uint32_t> incoming_pre;
  std::vector<std::uint32_t> fn, scale, base;
  std::vector<std::uint16_t> norm_weight;

  // Sublayer workspace, one buffer per contracted field.
  std::vector<std::uint32_t> pre_collapsed;
  std::vector<std::uint32_t> norm_normalized, norm_weighted;
  std::vector<std::uint32_t> post_expanded, post_mixed, post_merged;
  std::vector<std::uint16_t> collapsed_bf16, normalized_bf16;
  std::vector<std::uint16_t> swa_hidden_bf16, current_kv_work;

  // Formal outputs.
  std::vector<std::uint16_t> out, current_kv_out;

  // Observation buffers, one per trace field.
  std::vector<std::uint32_t> t_post_bits, t_comb_bits;
  std::vector<std::uint16_t> t_collapsed_bf16, t_normalized_bf16;
  std::vector<std::uint16_t> t_swa_hidden_bf16;

  explicit Fixture(std::size_t d_ = 32, std::size_t q_rank_ = 32,
                   std::size_t heads_ = 64, std::size_t head_dim_ = 512,
                   std::size_t groups_ = 64, std::size_t o_rank_ = 1,
                   std::uint32_t position_ = 0)
      : swa(d_, q_rank_, heads_, head_dim_, groups_, o_rank_, position_),
        d(d_), l(head_dim_), position(position_) {
    residual.resize(kH * d);
    for (std::size_t h = 0; h < kH; ++h)
      for (std::size_t channel = 0; channel < d; ++channel)
        residual[h * d + channel] = bf16_bits(
            static_cast<float>(
                static_cast<std::ptrdiff_t>((h + 1) * (channel + 1)) - 8) /
            16.0f);

    fn.resize(kMixCount * kH * d);
    for (std::size_t row = 0; row < kMixCount; ++row)
      for (std::size_t k = 0; k < kH * d; ++k) {
        const std::ptrdiff_t numerator =
            2 * (static_cast<std::ptrdiff_t>(row % 7) - 3) +
            (static_cast<std::ptrdiff_t>((row + k) % 5) - 2);
        fn[row * kH * d + k] = float_bits(static_cast<float>(numerator) / 64.0f);
      }
    scale = {float_bits(1.5f), float_bits(1.0f), float_bits(-1.0f)};
    base.resize(kMixCount);
    for (std::size_t index = 0; index < kMixCount; ++index)
      base[index] = float_bits(
          static_cast<float>(static_cast<std::ptrdiff_t>(index % 5) - 2) / 2.0f);

    norm_weight = swa_attention_test::sequence(d, swa_attention_test::kNormAnchors, 1);
    set_incoming(position == 0);

    pre_collapsed.assign(d + kPad, kFill32);
    norm_normalized.assign(d + kPad, kFill32);
    norm_weighted.assign(d + kPad, kFill32);
    post_expanded.assign(kH * d + kPad, kFill32);
    post_mixed.assign(kH * d + kPad, kFill32);
    post_merged.assign(kH * d + kPad, kFill32);
    collapsed_bf16.assign(d + kPad, kFill16);
    normalized_bf16.assign(d + kPad, kFill16);
    swa_hidden_bf16.assign(d + kPad, kFill16);
    current_kv_work.assign(l + kPad, kFill16);
    out.assign(kH * d + kPad, kFill16);
    current_kv_out.assign(l + kPad, kFill16);
    t_post_bits.assign(kH + kPad, kFill32);
    t_comb_bits.assign(kH * kH + kPad, kFill32);
    t_collapsed_bf16.assign(d + kPad, kFill16);
    t_normalized_bf16.assign(d + kPad, kFill16);
    t_swa_hidden_bf16.assign(d + kPad, kFill16);
  }

  // First-layer one-hot pre or a caller-supplied non-default pre.
  void set_incoming(bool initial) {
    if (initial) {
      incoming_pre.assign(kH, float_bits(0.0f));
      incoming_pre[0] = float_bits(1.0f);
    } else {
      incoming_pre = {float_bits(0.5f), float_bits(-0.25f),
                      float_bits(1.25f), float_bits(0.75f)};
    }
  }

  attn::SwaSublayerParams params() const {
    return {.hc = {d, {fn.data(), kMixCount * kH * d}, {scale.data(), 3},
                   {base.data(), kMixCount}},
            .norm_weight = norm_weight,
            .attention = swa.params()};
  }

  attn::SwaSublayerWorkspace workspace() {
    attn::SwaSublayerWorkspace result{};
    result.pre = {{pre_collapsed.data(), d}};
    result.norm = {{norm_normalized.data(), d}, {norm_weighted.data(), d}};
    result.attention = swa.workspace();
    result.post = {{post_expanded.data(), kH * d},
                   {post_mixed.data(), kH * d},
                   {post_merged.data(), kH * d}};
    result.collapsed_bf16 = {collapsed_bf16.data(), d};
    result.normalized_bf16 = {normalized_bf16.data(), d};
    result.swa_hidden_bf16 = {swa_hidden_bf16.data(), d};
    result.current_kv_bf16 = {current_kv_work.data(), l};
    return result;
  }

  attn::SwaSublayerWorkspace workspace_full() {
    attn::SwaSublayerWorkspace result{};
    result.pre = {{pre_collapsed.data(), d + kPad}};
    result.norm = {{norm_normalized.data(), d + kPad},
                   {norm_weighted.data(), d + kPad}};
    result.attention = swa.workspace_full();
    result.post = {{post_expanded.data(), kH * d + kPad},
                   {post_mixed.data(), kH * d + kPad},
                   {post_merged.data(), kH * d + kPad}};
    result.collapsed_bf16 = collapsed_bf16;
    result.normalized_bf16 = normalized_bf16;
    result.swa_hidden_bf16 = swa_hidden_bf16;
    result.current_kv_bf16 = current_kv_work;
    return result;
  }

  template <class Trace>
  Trace trace() {
    return Trace{.post_bits = {t_post_bits.data(), kH},
                 .comb_bits = {t_comb_bits.data(), kH * kH},
                 .collapsed_bf16 = {t_collapsed_bf16.data(), d},
                 .normalized_bf16 = {t_normalized_bf16.data(), d},
                 .swa_hidden_bf16 = {t_swa_hidden_bf16.data(), d}};
  }

  template <class Trace>
  Trace trace_full() {
    return Trace{.post_bits = t_post_bits,
                 .comb_bits = t_comb_bits,
                 .collapsed_bf16 = t_collapsed_bf16,
                 .normalized_bf16 = t_normalized_bf16,
                 .swa_hidden_bf16 = t_swa_hidden_bf16};
  }

  template <class Shape>
  Shape shape() const {
    return {d, swa.q_rank, swa.heads, swa.head_dim, swa.groups, swa.o_rank};
  }

  std::span<const std::uint16_t> residual_span() const {
    return {residual.data(), kH * d};
  }
  std::span<const std::uint32_t> incoming_span() const {
    return {incoming_pre.data(), kH};
  }
  std::span<const std::uint16_t> history_span() const {
    return swa.history_span();
  }
  std::span<std::uint16_t> out_prefix() { return {out.data(), kH * d}; }
  std::span<std::uint16_t> out_span() { return out; }
  std::span<std::uint16_t> current_prefix() { return {current_kv_out.data(), l}; }
  std::span<std::uint16_t> current_span() { return current_kv_out; }
  const std::span<const std::uint16_t> out_prefix() const {
    return {out.data(), kH * d};
  }
  std::span<const std::uint16_t> out_span() const { return out; }
  std::span<const std::uint16_t> current_prefix() const {
    return {current_kv_out.data(), l};
  }
  std::span<const std::uint16_t> current_span() const { return current_kv_out; }
  std::span<const std::uint16_t> collapsed_prefix() const {
    return {collapsed_bf16.data(), d};
  }
  std::span<const std::uint16_t> normalized_prefix() const {
    return {normalized_bf16.data(), d};
  }
  std::span<const std::uint16_t> swa_hidden_prefix() const {
    return {swa_hidden_bf16.data(), d};
  }
  std::span<const std::uint16_t> current_work_prefix() const {
    return {current_kv_work.data(), l};
  }
  std::span<const std::uint32_t> pre_collapsed_prefix() const {
    return {pre_collapsed.data(), d};
  }
  std::span<const std::uint32_t> post_expanded_prefix() const {
    return {post_expanded.data(), kH * d};
  }
  std::span<const std::uint32_t> post_mixed_prefix() const {
    return {post_mixed.data(), kH * d};
  }
  std::span<const std::uint32_t> post_merged_prefix() const {
    return {post_merged.data(), kH * d};
  }

  void make_zero_weights() { swa.make_zero_weights(); }

  // Complete model-sized layout probe with real dimensions, no dense payload.
  void make_public_probe() {
    swa.make_zero_weights();
    std::fill(norm_weight.begin(), norm_weight.end(), 0x3F80u);
  }

  // Legal materials whose real output projection legitimately produces BF16
  // Inf hidden; the final hc_post then rejects it after SWA produced its KV.
  void make_hidden_overflow() {
    std::fill(swa.wo_b_codes.begin(), swa.wo_b_codes.end(), 0x7Eu);
    std::fill(swa.wo_b_scales.begin(), swa.wo_b_scales.end(), 0xFEu);
  }

  // Legal inputs whose real hc_pre lands just above the BF16 maximum: the
  // BF16 collapsed row becomes Inf and RMSNorm rejects its input domain. The
  // residual stays unit-scale so the hc_mixes statistics remain finite; only
  // the upstream pre coefficients are large.
  void make_collapsed_overflow() {
    std::fill(residual.begin(), residual.end(), 0x3F80u);
    incoming_pre = {float_bits(std::ldexp(1.0f, 127)),
                    float_bits(std::ldexp(0.998f, 127)),
                    float_bits(0.0f), float_bits(0.0f)};
  }

  // Legal inputs whose real RMSNorm output reaches BF16 Inf: one channel of
  // the collapsed row is a BF16 step above unity and every norm weight is the
  // second-largest finite BF16. The weighted row stays finite FP32 but lands
  // above the BF16 Inf midpoint, so SWA rejects its input domain.
  void make_normalized_overflow() {
    if (d != 32) return;
    std::fill(residual.begin(), residual.end(), 0);
    residual[0] = 0x3F81u;
    for (std::size_t channel = 1; channel < d; ++channel)
      residual[channel] = 0x3F80u;
    incoming_pre = {float_bits(1.0f), float_bits(0.0f), float_bits(0.0f),
                    float_bits(0.0f)};
    std::fill(norm_weight.begin(), norm_weight.end(), 0x7F7Eu);
  }

  void reset_destinations() {
    swa.reset_destinations();
    const auto fill16 = [](std::vector<std::uint16_t>& values) {
      std::fill(values.begin(), values.end(), kFill16);
    };
    const auto fill32 = [](std::vector<std::uint32_t>& values) {
      std::fill(values.begin(), values.end(), kFill32);
    };
    fill32(pre_collapsed);
    fill32(norm_normalized);
    fill32(norm_weighted);
    fill32(post_expanded);
    fill32(post_mixed);
    fill32(post_merged);
    fill16(collapsed_bf16);
    fill16(normalized_bf16);
    fill16(swa_hidden_bf16);
    fill16(current_kv_work);
    fill16(out);
    fill16(current_kv_out);
    fill32(t_post_bits);
    fill32(t_comb_bits);
    fill16(t_collapsed_bf16);
    fill16(t_normalized_bf16);
    fill16(t_swa_hidden_bf16);
  }

  bool readonly_equal(const Fixture& other) const {
    return swa.readonly_equal(other.swa) && d == other.d && l == other.l &&
           position == other.position && residual == other.residual &&
           incoming_pre == other.incoming_pre && fn == other.fn &&
           scale == other.scale && base == other.base &&
           norm_weight == other.norm_weight;
  }

  bool workspace_equal(const Fixture& other) const {
    return swa.workspace_equal(other.swa) &&
           pre_collapsed == other.pre_collapsed &&
           norm_normalized == other.norm_normalized &&
           norm_weighted == other.norm_weighted &&
           post_expanded == other.post_expanded &&
           post_mixed == other.post_mixed &&
           post_merged == other.post_merged &&
           collapsed_bf16 == other.collapsed_bf16 &&
           normalized_bf16 == other.normalized_bf16 &&
           swa_hidden_bf16 == other.swa_hidden_bf16 &&
           current_kv_work == other.current_kv_work;
  }

  bool formal_equal(const Fixture& other) const {
    return swa.formal_equal(other.swa) && out == other.out &&
           current_kv_out == other.current_kv_out &&
           t_post_bits == other.t_post_bits &&
           t_comb_bits == other.t_comb_bits &&
           t_collapsed_bf16 == other.t_collapsed_bf16 &&
           t_normalized_bf16 == other.t_normalized_bf16 &&
           t_swa_hidden_bf16 == other.t_swa_hidden_bf16;
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) && formal_equal(other);
  }

  bool tails_intact() const {
    return swa.tails_intact() &&
           swa_attention_test::Fixture::tail_is(pre_collapsed, d, kFill32) &&
           swa_attention_test::Fixture::tail_is(norm_normalized, d, kFill32) &&
           swa_attention_test::Fixture::tail_is(norm_weighted, d, kFill32) &&
           swa_attention_test::Fixture::tail_is(post_expanded, kH * d, kFill32) &&
           swa_attention_test::Fixture::tail_is(post_mixed, kH * d, kFill32) &&
           swa_attention_test::Fixture::tail_is(post_merged, kH * d, kFill32) &&
           swa_attention_test::Fixture::tail_is(collapsed_bf16, d, kFill16) &&
           swa_attention_test::Fixture::tail_is(normalized_bf16, d, kFill16) &&
           swa_attention_test::Fixture::tail_is(swa_hidden_bf16, d, kFill16) &&
           swa_attention_test::Fixture::tail_is(current_kv_work, l, kFill16) &&
           swa_attention_test::Fixture::tail_is(out, kH * d, kFill16) &&
           swa_attention_test::Fixture::tail_is(current_kv_out, l, kFill16) &&
           swa_attention_test::Fixture::tail_is(t_post_bits, kH, kFill32) &&
           swa_attention_test::Fixture::tail_is(t_comb_bits, kH * kH, kFill32) &&
           swa_attention_test::Fixture::tail_is(t_collapsed_bf16, d, kFill16) &&
           swa_attention_test::Fixture::tail_is(t_normalized_bf16, d, kFill16) &&
           swa_attention_test::Fixture::tail_is(t_swa_hidden_bf16, d, kFill16);
  }
};

}  // namespace swa_sublayer_test
