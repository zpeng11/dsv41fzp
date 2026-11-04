#pragma once

#include "df/attn/ratio1_attention_sublayer.h"
#include "ratio1_attention_runtime_production_fixture.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0064 caller-owned ratio-1 Full residual sublayer fixture. The accepted
// runtime fixture supplies attention state, workspace and parameters; this
// header adds only the outer mHC/RMSNorm material, the three observation
// seams, the new workspaces and the formal residual row. Private shape/trace
// aggregates stay with the caller through shape_value<>() and trace<>().
namespace ratio1_sublayer_test {

namespace attn = df::attn;
namespace core = df::core;
namespace rt = ratio1_runtime_test;

using Shape = rt::Shape;
using BaseFixture = rt::Fixture;
using State = attn::Ratio1AttentionRuntimeState;
using Params = attn::Ratio1AttentionSublayerParams;
using Workspace = attn::Ratio1AttentionSublayerWorkspace;
using Buffers = attn::Ratio1AttentionSublayerBuffers;
using Result = attn::Ratio1AttentionSublayerResult;

inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kMixCount = core::kMhcMixCount;
inline constexpr std::size_t kPad = rt::kPad;
inline constexpr std::uint16_t kFill16 = rt::kFill16;
inline constexpr std::uint32_t kFill32 = ratio1_attention_test::kFill32;
inline constexpr std::int32_t kFillI32 = rt::kFillI32;

inline std::uint32_t float_bits(float value) {
  return std::bit_cast<std::uint32_t>(value);
}

inline std::uint16_t bf16_bits(float value) {
  const std::uint32_t bits = float_bits(value);
  const std::uint32_t round = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>((bits + round) >> 16);
}

class Fixture {
 public:
  // The accepted runtime fixture stays directly available so executors can
  // resolve the committed state and the pre-existing attention parameters.
  BaseFixture base;

  std::size_t d, l;
  std::uint32_t position;

  // Borrowed read-only sublayer material.
  std::vector<std::uint16_t> residual;
  std::vector<std::uint32_t> incoming;
  std::vector<std::uint32_t> hc_fn, hc_scale, hc_base;
  std::vector<std::uint16_t> norm_weight;

  // Outer sublayer workspaces, one buffer per contracted field.
  std::vector<std::uint32_t> pre_collapsed;
  std::vector<std::uint32_t> norm_normalized, norm_weighted;
  std::vector<std::uint32_t> post_expanded, post_mixed, post_merged;
  std::vector<std::uint16_t> collapsed_work, normalized_work;

  // Formal residual row and the three observation seams.
  std::vector<std::uint16_t> residual_out;
  std::vector<std::uint16_t> trace_collapsed, trace_normalized, trace_hidden;

  explicit Fixture(Shape shape_ = Shape{}, std::uint32_t position_ = 3,
                   std::size_t capacity_rows_ = 0,
                   std::uint32_t arena_position_ = rt::kAutoArena)
      : base(shape_, position_, capacity_rows_, arena_position_),
        d(shape_.dim),
        l(shape_.head_dim),
        position(position_) {
    initialize();
  }

  explicit Fixture(rt::SharedZeroTag, Shape shape_ = Shape{},
                   std::uint32_t position_ = 0,
                   std::size_t capacity_rows_ = 0,
                   std::uint32_t arena_position_ = rt::kAutoArena)
      : base(rt::SharedZeroTag{}, shape_, position_, capacity_rows_,
             arena_position_),
        d(shape_.dim),
        l(shape_.head_dim),
        position(position_) {
    initialize();
  }

  Fixture(const Fixture&) = default;
  Fixture& operator=(const Fixture&) = default;

  Params params() const {
    Params result{};
    result.hc = {d,
                 {hc_fn.data(), hc_fn.size()},
                 {hc_scale.data(), hc_scale.size()},
                 {hc_base.data(), hc_base.size()}};
    result.norm_weight = norm_weight;
    result.attention = base.params();
    return result;
  }

  Workspace workspace() {
    Workspace result{};
    result.pre = {{pre_collapsed.data(), d}};
    result.norm = {{norm_normalized.data(), d}, {norm_weighted.data(), d}};
    result.post = {{post_expanded.data(), kH * d},
                   {post_mixed.data(), kH * d},
                   {post_merged.data(), kH * d}};
    result.collapsed_bf16 = {collapsed_work.data(), d};
    result.normalized_bf16 = {normalized_work.data(), d};
    result.attention = base.workspace();
    return result;
  }

  Workspace workspace_full() {
    Workspace result{};
    result.pre = {{pre_collapsed.data(), pre_collapsed.size()}};
    result.norm = {{norm_normalized.data(), norm_normalized.size()},
                   {norm_weighted.data(), norm_weighted.size()}};
    result.post = {{post_expanded.data(), post_expanded.size()},
                   {post_mixed.data(), post_mixed.size()},
                   {post_merged.data(), post_merged.size()}};
    result.collapsed_bf16 = collapsed_work;
    result.normalized_bf16 = normalized_work;
    result.attention = base.workspace_full();
    return result;
  }

  Buffers out() {
    Buffers result{};
    result.residual_bf16 = {residual_out.data(), kH * d};
    result.current_kv_bf16 = {base.current_kv_out.data(), l};
    result.selected = {base.selected_out.data(), base.selected_rows};
    result.candidate_blocks = {base.blocks_out.data(), base.block_limit};
    return result;
  }
  Buffers out_exact() { return out(); }
  Buffers buffers() { return out(); }

  Buffers out_full() {
    Buffers result{};
    result.residual_bf16 = residual_out;
    result.current_kv_bf16 = base.current_kv_out;
    result.selected = base.selected_out;
    result.candidate_blocks = base.blocks_out;
    return result;
  }
  Buffers buffers_full() { return out_full(); }

  template <class Trace>
  Trace trace() {
    Trace result{};
    result.collapsed_bf16 = {trace_collapsed.data(), d};
    result.normalized_bf16 = {trace_normalized.data(), d};
    result.attention_hidden_bf16 = {trace_hidden.data(), d};
    return result;
  }

  template <class Trace>
  Trace trace_full() {
    Trace result{};
    result.collapsed_bf16 = trace_collapsed;
    result.normalized_bf16 = trace_normalized;
    result.attention_hidden_bf16 = trace_hidden;
    return result;
  }

  template <class ShapeT>
  ShapeT shape_value() const {
    return base.template shape_value<ShapeT>();
  }

  std::span<const std::uint16_t> residual_span() const {
    return {residual.data(), kH * d};
  }
  std::span<const std::uint32_t> incoming_span() const {
    return {incoming.data(), kH};
  }
  std::span<std::uint16_t> residual_out_prefix() {
    return {residual_out.data(), kH * d};
  }
  std::span<const std::uint16_t> residual_out_prefix() const {
    return {residual_out.data(), kH * d};
  }

  // Ordinary public entry. The caller advances the fixture explicitly.
  Result run() {
    return attn::ratio1_attention_sublayer_step(
        residual_span(), incoming_span(), position, base.state, params(),
        workspace(), out());
  }

  State& state() { return base.state; }
  const State& state() const { return base.state; }

  void rebind_state() {
    position = base.p;
    base.rebind_state();
    base.state.next_position = position;
  }

  void advance() {
    base.advance();
    position = base.p;
  }

  // Zero attention weights while preserving real dimensions and the explicit
  // upstream pre material. Norm weights become one and hc becomes an identity
  // description so the public probe exercises wiring rather than trained data.
  void make_public_probe() {
    if (!base.shared_zero) base.attention_inputs.zero_weights();
    std::fill(hc_fn.begin(), hc_fn.end(), 0u);
    hc_scale = {float_bits(1.5f), float_bits(1.0f), float_bits(-1.0f)};
    std::fill(hc_base.begin(), hc_base.end(), 0u);
    std::fill(norm_weight.begin(), norm_weight.end(), std::uint16_t{0x3F80u});
  }

  // Legal material whose real output projection produces BF16 Inf hidden. The
  // attention runtime still succeeds; hc_post owns the hidden-domain rejection.
  void make_hidden_overflow() {
    std::fill(base.attention_inputs.wo_b_codes.begin(),
              base.attention_inputs.wo_b_codes.end(), std::uint8_t{0x7E});
    std::fill(base.attention_inputs.wo_b_scales.begin(),
              base.attention_inputs.wo_b_scales.end(), std::uint8_t{0xFE});
  }

  void reset_destinations() {
    base.reset_destinations();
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
    fill16(collapsed_work);
    fill16(normalized_work);
    fill16(residual_out);
    fill16(trace_collapsed);
    fill16(trace_normalized);
    fill16(trace_hidden);
  }

  bool external_equal(const Fixture& other) const {
    return base.external_equal(other.base) && d == other.d && l == other.l &&
           position == other.position && residual == other.residual &&
           incoming == other.incoming && hc_fn == other.hc_fn &&
           hc_scale == other.hc_scale && hc_base == other.hc_base &&
           norm_weight == other.norm_weight;
  }

  bool readonly_equal(const Fixture& other) const {
    return external_equal(other) && base.readonly_equal(other.base);
  }

  bool workspace_equal(const Fixture& other) const {
    return base.workspace_equal(other.base) &&
           pre_collapsed == other.pre_collapsed &&
           norm_normalized == other.norm_normalized &&
           norm_weighted == other.norm_weighted &&
           post_expanded == other.post_expanded &&
           post_mixed == other.post_mixed &&
           post_merged == other.post_merged &&
           collapsed_work == other.collapsed_work &&
           normalized_work == other.normalized_work;
  }

  bool output_equal(const Fixture& other) const {
    return base.output_equal(other.base) && residual_out == other.residual_out;
  }

  bool trace_equal(const Fixture& other) const {
    return base.trace_equal(other.base) &&
           trace_collapsed == other.trace_collapsed &&
           trace_normalized == other.trace_normalized &&
           trace_hidden == other.trace_hidden;
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) &&
           output_equal(other) && trace_equal(other);
  }

  bool state_equal(const Fixture& other) const { return base.state_equal(other.base); }

  bool tails_intact() const {
    return base.tails_intact() &&
           tail_is(pre_collapsed, d, kFill32) &&
           tail_is(norm_normalized, d, kFill32) &&
           tail_is(norm_weighted, d, kFill32) &&
           tail_is(post_expanded, kH * d, kFill32) &&
           tail_is(post_mixed, kH * d, kFill32) &&
           tail_is(post_merged, kH * d, kFill32) &&
           tail_is(collapsed_work, d, kFill16) &&
           tail_is(normalized_work, d, kFill16) &&
           tail_is(residual_out, kH * d, kFill16) &&
           tail_is(trace_collapsed, d, kFill16) &&
           tail_is(trace_normalized, d, kFill16) &&
           tail_is(trace_hidden, d, kFill16);
  }

  template <class T>
  static bool tail_is(const std::vector<T>& values, std::size_t prefix, T fill) {
    return rt::Fixture::tail_is(values, prefix, fill);
  }

 private:
  void initialize() {
    residual.resize(kH * d);
    for (std::size_t copy = 0; copy < kH; ++copy) {
      for (std::size_t channel = 0; channel < d; ++channel) {
        residual[copy * d + channel] = bf16_bits(
            static_cast<float>(
                static_cast<std::ptrdiff_t>((copy + 1) * (channel + 1)) - 8) /
            16.0f);
      }
    }

    // Explicit non-default upstream pre; the empty-state first step must not
    // substitute an omitted or re-injected pre.
    incoming = {float_bits(0.5f), float_bits(-0.25f), float_bits(1.25f),
                float_bits(0.75f)};

    hc_fn.resize(kMixCount * kH * d);
    for (std::size_t row = 0; row < kMixCount; ++row) {
      for (std::size_t column = 0; column < kH * d; ++column) {
        const std::ptrdiff_t numerator =
            2 * (static_cast<std::ptrdiff_t>(row % 7) - 3) +
            (static_cast<std::ptrdiff_t>((row + column) % 5) - 2);
        hc_fn[row * kH * d + column] =
            float_bits(static_cast<float>(numerator) / 64.0f);
      }
    }
    hc_scale = {float_bits(1.5f), float_bits(1.0f), float_bits(-1.0f)};
    hc_base.resize(kMixCount);
    for (std::size_t index = 0; index < kMixCount; ++index) {
      hc_base[index] = float_bits(
          static_cast<float>(static_cast<std::ptrdiff_t>(index % 5) - 2) /
          2.0f);
    }

    norm_weight = ratio1_attention_test::sequence(
        d, ratio1_attention_test::kNormAnchors, 1);

    pre_collapsed.assign(d + kPad, kFill32);
    norm_normalized.assign(d + kPad, kFill32);
    norm_weighted.assign(d + kPad, kFill32);
    post_expanded.assign(kH * d + kPad, kFill32);
    post_mixed.assign(kH * d + kPad, kFill32);
    post_merged.assign(kH * d + kPad, kFill32);
    collapsed_work.assign(d + kPad, kFill16);
    normalized_work.assign(d + kPad, kFill16);
    residual_out.assign(kH * d + kPad, kFill16);
    trace_collapsed.assign(d + kPad, kFill16);
    trace_normalized.assign(d + kPad, kFill16);
    trace_hidden.assign(d + kPad, kFill16);
  }
};

}  // namespace ratio1_sublayer_test
