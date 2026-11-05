#pragma once

#include "df/block/ratio1_block.h"

#include "../attn/ratio1_attention_sublayer_production_fixture.h"
#include "../core/ffn_fixture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

// P0065 caller-owned ratio-1 Full block fixture. The accepted ratio-1 Full
// sublayer fixture supplies the whole Attention half and its state; the FFN
// half is a fresh material/workspace binding over the accepted FFN fixture.
// Full-model shared-zero calls reuse the accepted read-only zero mapping for
// every FFN parameter and allocate only writable workspace and outputs.
namespace ratio1_block_test {

namespace attn = df::attn;
namespace core = df::core;
namespace block = df::block;
namespace rt = ratio1_runtime_test;

using Shape = ratio1_sublayer_test::Shape;
using AttentionFixture = ratio1_sublayer_test::Fixture;
using FfnMaterial = ffn_test::Fixture;
using State = attn::Ratio1AttentionRuntimeState;

inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kMixCount = core::kMhcMixCount;
inline constexpr std::size_t kPad = rt::kPad;
inline constexpr std::uint8_t kFill8 = rt::kFill8;
inline constexpr std::uint16_t kFill16 = rt::kFill16;
inline constexpr std::uint32_t kFill32 = ratio1_attention_test::kFill32;
inline constexpr std::int32_t kFillI32 = rt::kFillI32;

struct FfnShape {
  std::size_t intermediate = ffn_test::kI;
  std::size_t experts = ffn_test::kN;

  bool operator==(const FfnShape&) const = default;
};

class Fixture {
 public:
  // The accepted Attention fixture stays directly available so an executor can
  // bind the committed state, the Attention parameters and the nested workspace.
  AttentionFixture attention;

  Shape shape;
  FfnShape ffn_shape;
  std::size_t d, l, intermediate, expert_count;
  bool shared_zero;
  std::uint32_t position;

  // Real FFN material for the private chain. Full-model shared-zero calls use
  // the accepted read-only mapping instead.
  std::optional<FfnMaterial> ffn_material;
  std::vector<core::RoutedExpert> zero_experts;

  std::vector<std::uint32_t> ffn_pre;
  std::vector<std::uint32_t> ffn_norm_normalized, ffn_norm_weighted;
  std::vector<std::uint32_t> ffn_linear, ffn_temp, ffn_softplus, ffn_score,
      ffn_selection;
  std::vector<std::uint8_t> ffn_input_codes, ffn_input_scales;
  std::vector<std::uint16_t> ffn_expert_gate, ffn_expert_up, ffn_expert_hidden;
  std::vector<std::uint8_t> ffn_hidden_codes, ffn_hidden_scales;
  std::vector<std::uint16_t> ffn_expert_output;
  std::vector<std::uint32_t> ffn_accumulator;
  std::vector<std::uint8_t> ffn_shared_input_codes, ffn_shared_input_scales;
  std::vector<std::uint16_t> ffn_shared_gate, ffn_shared_up, ffn_shared_hidden;
  std::vector<std::uint8_t> ffn_shared_hidden_codes, ffn_shared_hidden_scales;
  std::vector<std::uint32_t> ffn_routed_bits, ffn_merged_bits;
  std::vector<std::uint16_t> ffn_shared_output;
  std::vector<std::uint32_t> ffn_post_expanded, ffn_post_mixed, ffn_post_merged;
  std::vector<std::uint16_t> ffn_collapsed_bf16, ffn_normalized_bf16,
      ffn_moe_bf16;

  // The only new block workspace: Attention's residual consumed by FFN. Formal
  // outputs, selection and trace retain independent storage.
  std::vector<std::uint16_t> attention_residual_work;

  std::vector<std::uint16_t> residual_out, current_kv_out;
  std::vector<std::int32_t> selected_out, blocks_out;
  std::vector<std::uint16_t> trace_residual;
  std::vector<std::uint32_t> trace_pre;

  explicit Fixture(Shape shape_ = Shape{}, FfnShape ffn_shape_ = {},
                   std::uint32_t position_ = 3,
                   std::size_t capacity_rows_ = 0,
                   std::uint32_t arena_position_ = rt::kAutoArena)
      : attention(shape_, position_, capacity_rows_, arena_position_),
        shape(shape_),
        ffn_shape(ffn_shape_),
        d(shape_.dim),
        l(shape_.head_dim),
        intermediate(ffn_shape_.intermediate),
        expert_count(ffn_shape_.experts),
        shared_zero(false),
        position(position_) {
    validate();
    ffn_material.emplace();
    initialize();
  }

  explicit Fixture(rt::SharedZeroTag, Shape shape_ = Shape{},
                   FfnShape ffn_shape_ = {}, std::uint32_t position_ = 0,
                   std::size_t capacity_rows_ = 0,
                   std::uint32_t arena_position_ = rt::kAutoArena)
      : attention(rt::SharedZeroTag{}, shape_, position_, capacity_rows_,
                  arena_position_),
        shape(shape_),
        ffn_shape(ffn_shape_),
        d(shape_.dim),
        l(shape_.head_dim),
        intermediate(ffn_shape_.intermediate),
        expert_count(ffn_shape_.experts),
        shared_zero(true),
        position(position_) {
    validate();
    initialize();
  }

  Fixture(const Fixture& other)
      : attention(other.attention),
        shape(other.shape),
        ffn_shape(other.ffn_shape),
        d(other.d),
        l(other.l),
        intermediate(other.intermediate),
        expert_count(other.expert_count),
        shared_zero(other.shared_zero),
        position(other.position),
        ffn_material(other.ffn_material),
        zero_experts(other.zero_experts),
        ffn_pre(other.ffn_pre),
        ffn_norm_normalized(other.ffn_norm_normalized),
        ffn_norm_weighted(other.ffn_norm_weighted),
        ffn_linear(other.ffn_linear),
        ffn_temp(other.ffn_temp),
        ffn_softplus(other.ffn_softplus),
        ffn_score(other.ffn_score),
        ffn_selection(other.ffn_selection),
        ffn_input_codes(other.ffn_input_codes),
        ffn_input_scales(other.ffn_input_scales),
        ffn_expert_gate(other.ffn_expert_gate),
        ffn_expert_up(other.ffn_expert_up),
        ffn_expert_hidden(other.ffn_expert_hidden),
        ffn_hidden_codes(other.ffn_hidden_codes),
        ffn_hidden_scales(other.ffn_hidden_scales),
        ffn_expert_output(other.ffn_expert_output),
        ffn_accumulator(other.ffn_accumulator),
        ffn_shared_input_codes(other.ffn_shared_input_codes),
        ffn_shared_input_scales(other.ffn_shared_input_scales),
        ffn_shared_gate(other.ffn_shared_gate),
        ffn_shared_up(other.ffn_shared_up),
        ffn_shared_hidden(other.ffn_shared_hidden),
        ffn_shared_hidden_codes(other.ffn_shared_hidden_codes),
        ffn_shared_hidden_scales(other.ffn_shared_hidden_scales),
        ffn_routed_bits(other.ffn_routed_bits),
        ffn_merged_bits(other.ffn_merged_bits),
        ffn_shared_output(other.ffn_shared_output),
        ffn_post_expanded(other.ffn_post_expanded),
        ffn_post_mixed(other.ffn_post_mixed),
        ffn_post_merged(other.ffn_post_merged),
        ffn_collapsed_bf16(other.ffn_collapsed_bf16),
        ffn_normalized_bf16(other.ffn_normalized_bf16),
        ffn_moe_bf16(other.ffn_moe_bf16),
        attention_residual_work(other.attention_residual_work),
        residual_out(other.residual_out),
        current_kv_out(other.current_kv_out),
        selected_out(other.selected_out),
        blocks_out(other.blocks_out),
        trace_residual(other.trace_residual),
        trace_pre(other.trace_pre) {
    rebuild_experts(other.ffn_material ? &*other.ffn_material : nullptr);
  }

  Fixture& operator=(const Fixture& other) {
    if (this != &other) {
      attention = other.attention;
      shape = other.shape;
      ffn_shape = other.ffn_shape;
      d = other.d;
      l = other.l;
      intermediate = other.intermediate;
      expert_count = other.expert_count;
      shared_zero = other.shared_zero;
      position = other.position;
      ffn_material = other.ffn_material;
      zero_experts = other.zero_experts;
      ffn_pre = other.ffn_pre;
      ffn_norm_normalized = other.ffn_norm_normalized;
      ffn_norm_weighted = other.ffn_norm_weighted;
      ffn_linear = other.ffn_linear;
      ffn_temp = other.ffn_temp;
      ffn_softplus = other.ffn_softplus;
      ffn_score = other.ffn_score;
      ffn_selection = other.ffn_selection;
      ffn_input_codes = other.ffn_input_codes;
      ffn_input_scales = other.ffn_input_scales;
      ffn_expert_gate = other.ffn_expert_gate;
      ffn_expert_up = other.ffn_expert_up;
      ffn_expert_hidden = other.ffn_expert_hidden;
      ffn_hidden_codes = other.ffn_hidden_codes;
      ffn_hidden_scales = other.ffn_hidden_scales;
      ffn_expert_output = other.ffn_expert_output;
      ffn_accumulator = other.ffn_accumulator;
      ffn_shared_input_codes = other.ffn_shared_input_codes;
      ffn_shared_input_scales = other.ffn_shared_input_scales;
      ffn_shared_gate = other.ffn_shared_gate;
      ffn_shared_up = other.ffn_shared_up;
      ffn_shared_hidden = other.ffn_shared_hidden;
      ffn_shared_hidden_codes = other.ffn_shared_hidden_codes;
      ffn_shared_hidden_scales = other.ffn_shared_hidden_scales;
      ffn_routed_bits = other.ffn_routed_bits;
      ffn_merged_bits = other.ffn_merged_bits;
      ffn_shared_output = other.ffn_shared_output;
      ffn_post_expanded = other.ffn_post_expanded;
      ffn_post_mixed = other.ffn_post_mixed;
      ffn_post_merged = other.ffn_post_merged;
      ffn_collapsed_bf16 = other.ffn_collapsed_bf16;
      ffn_normalized_bf16 = other.ffn_normalized_bf16;
      ffn_moe_bf16 = other.ffn_moe_bf16;
      attention_residual_work = other.attention_residual_work;
      residual_out = other.residual_out;
      current_kv_out = other.current_kv_out;
      selected_out = other.selected_out;
      blocks_out = other.blocks_out;
      trace_residual = other.trace_residual;
      trace_pre = other.trace_pre;
      rebuild_experts(other.ffn_material ? &*other.ffn_material : nullptr);
    }
    return *this;
  }

  block::Ratio1BlockParams params() const {
    block::Ratio1BlockParams result{};
    result.attention = attention.params();
    result.ffn = ffn_params();
    return result;
  }

  block::Ratio1BlockWorkspace workspace() {
    block::Ratio1BlockWorkspace result{};
    result.attention = attention.workspace();
    result.ffn = ffn_workspace(false);
    result.attention_residual_bf16 = {attention_residual_work.data(), kH * d};
    return result;
  }

  block::Ratio1BlockWorkspace workspace_full() {
    block::Ratio1BlockWorkspace result{};
    result.attention = attention.workspace_full();
    result.ffn = ffn_workspace(true);
    result.attention_residual_bf16 = attention_residual_work;
    return result;
  }

  block::Ratio1BlockBuffers out() {
    block::Ratio1BlockBuffers result{};
    result.residual_bf16 = {residual_out.data(), kH * d};
    result.current_kv_bf16 = {current_kv_out.data(), l};
    result.selected = {selected_out.data(), attention.base.selected_rows};
    result.candidate_blocks = {blocks_out.data(), attention.base.block_limit};
    return result;
  }

  block::Ratio1BlockBuffers out_full() {
    return {residual_out, current_kv_out, selected_out, blocks_out};
  }

  template <class Trace>
  Trace trace() {
    return Trace{.attention_residual_bf16 = {trace_residual.data(), kH * d},
                 .attention_pre_bits = {trace_pre.data(), kH}};
  }

  template <class Trace>
  Trace trace_full() {
    return Trace{.attention_residual_bf16 = trace_residual,
                 .attention_pre_bits = trace_pre};
  }

  template <class ShapeT>
  ShapeT attention_shape() const {
    return attention.template shape_value<ShapeT>();
  }

  std::span<const std::uint16_t> residual_span() const {
    return attention.residual_span();
  }
  std::span<const std::uint32_t> incoming_span() const {
    return attention.incoming_span();
  }
  std::span<const std::uint16_t> attention_residual_prefix() const {
    return {attention_residual_work.data(), kH * d};
  }
  std::span<const std::uint16_t> residual_prefix() const {
    return {residual_out.data(), kH * d};
  }
  std::span<const std::uint16_t> current_prefix() const {
    return {current_kv_out.data(), l};
  }
  std::span<const std::uint16_t> trace_residual_prefix() const {
    return {trace_residual.data(), kH * d};
  }
  std::span<const std::uint32_t> trace_pre_prefix() const {
    return {trace_pre.data(), kH};
  }

  State& state() { return attention.state(); }
  const State& state() const { return attention.state(); }

  void rebind_state() {
    attention.rebind_state();
    position = attention.position;
  }

  void advance() {
    attention.advance();
    position = attention.position;
  }

  // Zero Attention weights while keeping the real dimensions, an explicit
  // non-default upstream pre, identity mHC and unit norm weights.
  void make_public_probe() { attention.make_public_probe(); }

  // Finite FFN material whose mHC projection overflows after Attention has
  // completed; this is an FFN-stage numerical failure, not a rejected argument.
  void make_ffn_mhc_overflow() {
    if (!ffn_material.has_value()) {
      throw std::logic_error("FFN overflow controls require real material");
    }
    std::fill(ffn_material->fn.begin(), ffn_material->fn.end(), 0x7F7FFFFFu);
  }

  void reset_destinations() {
    attention.reset_destinations();
    const auto fill8 = [](std::vector<std::uint8_t>& values) {
      std::fill(values.begin(), values.end(), kFill8);
    };
    const auto fill16 = [](std::vector<std::uint16_t>& values) {
      std::fill(values.begin(), values.end(), kFill16);
    };
    const auto fill32 = [](std::vector<std::uint32_t>& values) {
      std::fill(values.begin(), values.end(), kFill32);
    };
    const auto fill_i32 = [](std::vector<std::int32_t>& values) {
      std::fill(values.begin(), values.end(), kFillI32);
    };
    fill32(ffn_pre);
    fill32(ffn_norm_normalized);
    fill32(ffn_norm_weighted);
    fill32(ffn_linear);
    fill32(ffn_temp);
    fill32(ffn_softplus);
    fill32(ffn_score);
    fill32(ffn_selection);
    fill8(ffn_input_codes);
    fill8(ffn_input_scales);
    fill16(ffn_expert_gate);
    fill16(ffn_expert_up);
    fill16(ffn_expert_hidden);
    fill8(ffn_hidden_codes);
    fill8(ffn_hidden_scales);
    fill16(ffn_expert_output);
    fill32(ffn_accumulator);
    fill8(ffn_shared_input_codes);
    fill8(ffn_shared_input_scales);
    fill16(ffn_shared_gate);
    fill16(ffn_shared_up);
    fill16(ffn_shared_hidden);
    fill8(ffn_shared_hidden_codes);
    fill8(ffn_shared_hidden_scales);
    fill32(ffn_routed_bits);
    fill16(ffn_shared_output);
    fill32(ffn_merged_bits);
    fill32(ffn_post_expanded);
    fill32(ffn_post_mixed);
    fill32(ffn_post_merged);
    fill16(ffn_collapsed_bf16);
    fill16(ffn_normalized_bf16);
    fill16(ffn_moe_bf16);
    fill16(attention_residual_work);
    fill16(residual_out);
    fill16(current_kv_out);
    fill_i32(selected_out);
    fill_i32(blocks_out);
    fill16(trace_residual);
    fill32(trace_pre);
  }

  bool external_equal(const Fixture& other) const {
    if (!attention.external_equal(other.attention) ||
        shape != other.shape || ffn_shape != other.ffn_shape ||
        d != other.d || l != other.l || intermediate != other.intermediate ||
        expert_count != other.expert_count ||
        shared_zero != other.shared_zero || position != other.position) {
      return false;
    }
    if (ffn_material.has_value() != other.ffn_material.has_value()) return false;
    if (ffn_material.has_value() &&
        !ffn_material->readonly_equal(*other.ffn_material)) {
      return false;
    }
    return descriptors_equal(
        ffn_material.has_value()
            ? std::span<const core::RoutedExpert>(ffn_material->experts)
            : std::span<const core::RoutedExpert>(zero_experts),
        other.ffn_material.has_value()
            ? std::span<const core::RoutedExpert>(other.ffn_material->experts)
            : std::span<const core::RoutedExpert>(other.zero_experts));
  }

  bool readonly_equal(const Fixture& other) const {
    if (!attention.readonly_equal(other.attention) || !external_equal(other))
      return false;
    if (ffn_material.has_value() != other.ffn_material.has_value()) return false;
    if (ffn_material.has_value() &&
        !ffn_material->readonly_equal(*other.ffn_material)) {
      return false;
    }
    return descriptors_equal(
        ffn_material.has_value()
            ? std::span<const core::RoutedExpert>(ffn_material->experts)
            : std::span<const core::RoutedExpert>(zero_experts),
        other.ffn_material.has_value()
            ? std::span<const core::RoutedExpert>(other.ffn_material->experts)
            : std::span<const core::RoutedExpert>(other.zero_experts));
  }

  bool workspace_equal(const Fixture& other) const {
    return attention.workspace_equal(other.attention) &&
           ffn_pre == other.ffn_pre &&
           ffn_norm_normalized == other.ffn_norm_normalized &&
           ffn_norm_weighted == other.ffn_norm_weighted &&
           ffn_linear == other.ffn_linear && ffn_temp == other.ffn_temp &&
           ffn_softplus == other.ffn_softplus && ffn_score == other.ffn_score &&
           ffn_selection == other.ffn_selection &&
           ffn_input_codes == other.ffn_input_codes &&
           ffn_input_scales == other.ffn_input_scales &&
           ffn_expert_gate == other.ffn_expert_gate &&
           ffn_expert_up == other.ffn_expert_up &&
           ffn_expert_hidden == other.ffn_expert_hidden &&
           ffn_hidden_codes == other.ffn_hidden_codes &&
           ffn_hidden_scales == other.ffn_hidden_scales &&
           ffn_expert_output == other.ffn_expert_output &&
           ffn_accumulator == other.ffn_accumulator &&
           ffn_shared_input_codes == other.ffn_shared_input_codes &&
           ffn_shared_input_scales == other.ffn_shared_input_scales &&
           ffn_shared_gate == other.ffn_shared_gate &&
           ffn_shared_up == other.ffn_shared_up &&
           ffn_shared_hidden == other.ffn_shared_hidden &&
           ffn_shared_hidden_codes == other.ffn_shared_hidden_codes &&
           ffn_shared_hidden_scales == other.ffn_shared_hidden_scales &&
           ffn_routed_bits == other.ffn_routed_bits &&
           ffn_shared_output == other.ffn_shared_output &&
           ffn_merged_bits == other.ffn_merged_bits &&
           ffn_post_expanded == other.ffn_post_expanded &&
           ffn_post_mixed == other.ffn_post_mixed &&
           ffn_post_merged == other.ffn_post_merged &&
           ffn_collapsed_bf16 == other.ffn_collapsed_bf16 &&
           ffn_normalized_bf16 == other.ffn_normalized_bf16 &&
           ffn_moe_bf16 == other.ffn_moe_bf16 &&
           attention_residual_work == other.attention_residual_work;
  }

  bool output_equal(const Fixture& other) const {
    return attention.output_equal(other.attention) &&
           residual_out == other.residual_out &&
           current_kv_out == other.current_kv_out &&
           selected_out == other.selected_out && blocks_out == other.blocks_out;
  }

  bool trace_equal(const Fixture& other) const {
    return attention.trace_equal(other.attention) &&
           trace_residual == other.trace_residual && trace_pre == other.trace_pre;
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) &&
           output_equal(other) && trace_equal(other);
  }

  bool state_equal(const Fixture& other) const {
    return attention.state_equal(other.attention);
  }

  bool tails_intact() const {
    return attention.tails_intact() &&
           rt::Fixture::tail_is(ffn_pre, d, kFill32) &&
           rt::Fixture::tail_is(ffn_norm_normalized, d, kFill32) &&
           rt::Fixture::tail_is(ffn_norm_weighted, d, kFill32) &&
           rt::Fixture::tail_is(ffn_linear, expert_count, kFill32) &&
           rt::Fixture::tail_is(ffn_temp, expert_count, kFill32) &&
           rt::Fixture::tail_is(ffn_softplus, expert_count, kFill32) &&
           rt::Fixture::tail_is(ffn_score, expert_count, kFill32) &&
           rt::Fixture::tail_is(ffn_selection, expert_count, kFill32) &&
           rt::Fixture::tail_is(ffn_input_codes, d, kFill8) &&
           rt::Fixture::tail_is(ffn_input_scales, d / 32, kFill8) &&
           rt::Fixture::tail_is(ffn_expert_gate, intermediate, kFill16) &&
           rt::Fixture::tail_is(ffn_expert_up, intermediate, kFill16) &&
           rt::Fixture::tail_is(ffn_expert_hidden, intermediate, kFill16) &&
           rt::Fixture::tail_is(ffn_hidden_codes, intermediate, kFill8) &&
           rt::Fixture::tail_is(ffn_hidden_scales, intermediate / 32, kFill8) &&
           rt::Fixture::tail_is(ffn_expert_output, d, kFill16) &&
           rt::Fixture::tail_is(ffn_accumulator, d, kFill32) &&
           rt::Fixture::tail_is(ffn_shared_input_codes, d, kFill8) &&
           rt::Fixture::tail_is(ffn_shared_input_scales, d / 32, kFill8) &&
           rt::Fixture::tail_is(ffn_shared_gate, intermediate, kFill16) &&
           rt::Fixture::tail_is(ffn_shared_up, intermediate, kFill16) &&
           rt::Fixture::tail_is(ffn_shared_hidden, intermediate, kFill16) &&
           rt::Fixture::tail_is(ffn_shared_hidden_codes, intermediate, kFill8) &&
           rt::Fixture::tail_is(ffn_shared_hidden_scales, intermediate / 32,
                                kFill8) &&
           rt::Fixture::tail_is(ffn_routed_bits, d, kFill32) &&
           rt::Fixture::tail_is(ffn_shared_output, d, kFill16) &&
           rt::Fixture::tail_is(ffn_merged_bits, d, kFill32) &&
           rt::Fixture::tail_is(ffn_post_expanded, kH * d, kFill32) &&
           rt::Fixture::tail_is(ffn_post_mixed, kH * d, kFill32) &&
           rt::Fixture::tail_is(ffn_post_merged, kH * d, kFill32) &&
           rt::Fixture::tail_is(ffn_collapsed_bf16, d, kFill16) &&
           rt::Fixture::tail_is(ffn_normalized_bf16, d, kFill16) &&
           rt::Fixture::tail_is(ffn_moe_bf16, d, kFill16) &&
           rt::Fixture::tail_is(attention_residual_work, kH * d, kFill16) &&
           rt::Fixture::tail_is(residual_out, kH * d, kFill16) &&
           rt::Fixture::tail_is(current_kv_out, l, kFill16) &&
           rt::Fixture::tail_is(selected_out, attention.base.selected_rows,
                                kFillI32) &&
           rt::Fixture::tail_is(blocks_out, attention.base.block_limit,
                                kFillI32) &&
           rt::Fixture::tail_is(trace_residual, kH * d, kFill16) &&
           rt::Fixture::tail_is(trace_pre, kH, kFill32);
  }

 private:
  static bool descriptors_equal(std::span<const core::RoutedExpert> left,
                                std::span<const core::RoutedExpert> right) {
    if (left.size() != right.size()) return false;
    const auto same = [](const auto& a, const auto& b) {
      return a.n == b.n && a.k == b.k &&
             a.w_packed.size() == b.w_packed.size() &&
             a.scale_b.size() == b.scale_b.size();
    };
    for (std::size_t index = 0; index < left.size(); ++index) {
      if (!same(left[index].w1, right[index].w1) ||
          !same(left[index].w2, right[index].w2) ||
          !same(left[index].w3, right[index].w3)) {
        return false;
      }
    }
    return true;
  }

  void rebuild_experts(const FfnMaterial* source = nullptr) {
    if (!ffn_material.has_value()) return;
    ffn_material->refresh_experts();
    if (source == nullptr) return;
    const auto apply = [](auto& target, const auto& original) {
      target.n = original.n;
      target.k = original.k;
      target.w_packed = target.w_packed.first(original.w_packed.size());
      target.scale_b = target.scale_b.first(original.scale_b.size());
    };
    for (std::size_t index = 0; index < expert_count; ++index) {
      apply(ffn_material->experts[index].w1, source->experts[index].w1);
      apply(ffn_material->experts[index].w2, source->experts[index].w2);
      apply(ffn_material->experts[index].w3, source->experts[index].w3);
    }
  }

  void validate() const {
    if (d == 0 || d % 32 != 0 || intermediate % 32 != 0 ||
        expert_count == 0 || intermediate == 0) {
      throw std::invalid_argument("ratio1 block fixture shape is invalid");
    }
    if (!shared_zero &&
        (d != ffn_test::kD || intermediate != ffn_test::kI ||
         expert_count != ffn_test::kN)) {
      throw std::invalid_argument(
          "real FFN material requires the accepted 32/32/8 fixture shape");
    }
    if (shared_zero && attention.base.zero_material == nullptr) {
      throw std::invalid_argument("shared-zero fixture has no zero mapping");
    }
  }

  core::FfnParams ffn_params() const {
    if (!shared_zero) return ffn_material->params(false, true);
    const rt::SharedZero& zero = *attention.base.zero_material;
    const auto bytes = [&zero](std::size_t count) { return zero.bytes(count); };
    const auto halves = [&zero](std::size_t count) { return zero.halves(count); };
    const auto words = [&zero](std::size_t count) { return zero.words(count); };
    core::FfnParams result{};
    result.hc = {d, words(kMixCount * kH * d), words(3), words(kMixCount)};
    result.norm_weight = halves(d);
    result.gate = {expert_count, d, halves(expert_count * d)};
    result.bias = words(expert_count);
    result.experts = zero_experts;
    result.shared_w1 = {intermediate, d, bytes(intermediate * d),
                        bytes((intermediate / 32) * (d / 32))};
    result.shared_w2 = {d, intermediate, bytes(d * intermediate),
                        bytes((d / 32) * (intermediate / 32))};
    result.shared_w3 = result.shared_w1;
    result.image_token = false;
    result.bias_vl = words(expert_count);
    return result;
  }

  core::FfnWorkspace ffn_workspace(bool full) {
    const std::size_t dd = full ? d + kPad : d;
    const std::size_t ee = full ? expert_count + kPad : expert_count;
    const std::size_t ii = full ? intermediate + kPad : intermediate;
    const std::size_t leftovers =
        full ? d / 32 + kPad : d / 32;
    const std::size_t hidden_groups =
        full ? intermediate / 32 + kPad : intermediate / 32;
    const std::size_t hd = full ? kH * d + kPad : kH * d;
    core::FfnWorkspace result{};
    result.pre = {{ffn_pre.data(), dd}};
    result.norm = {{ffn_norm_normalized.data(), dd},
                   {ffn_norm_weighted.data(), dd}};
    result.moe.routed.router = {
        {ffn_linear.data(), ee}, {ffn_temp.data(), ee},
        {ffn_softplus.data(), ee}, {ffn_score.data(), ee},
        {ffn_selection.data(), ee}};
    result.moe.routed.expert = {
        {ffn_input_codes.data(), dd},
        {ffn_input_scales.data(), leftovers},
        {ffn_expert_gate.data(), ii},
        {ffn_expert_up.data(), ii},
        {ffn_expert_hidden.data(), ii},
        {ffn_hidden_codes.data(), ii},
        {ffn_hidden_scales.data(), hidden_groups}};
    result.moe.routed.expert_output = {ffn_expert_output.data(), dd};
    result.moe.routed.accumulator_bits = {ffn_accumulator.data(), dd};
    result.moe.shared = {
        {ffn_shared_input_codes.data(), dd},
        {ffn_shared_input_scales.data(), leftovers},
        {ffn_shared_gate.data(), ii},
        {ffn_shared_up.data(), ii},
        {ffn_shared_hidden.data(), ii},
        {ffn_shared_hidden_codes.data(), ii},
        {ffn_shared_hidden_scales.data(), hidden_groups}};
    result.moe.routed_bits = {ffn_routed_bits.data(), dd};
    result.moe.shared_output = {ffn_shared_output.data(), dd};
    result.moe.merged_bits = {ffn_merged_bits.data(), dd};
    result.post = {{ffn_post_expanded.data(), hd},
                   {ffn_post_mixed.data(), hd},
                   {ffn_post_merged.data(), hd}};
    result.collapsed_bf16 = {ffn_collapsed_bf16.data(), dd};
    result.normalized_bf16 = {ffn_normalized_bf16.data(), dd};
    result.moe_bf16 = {ffn_moe_bf16.data(), dd};
    return result;
  }

  void initialize() {
    ffn_pre.assign(d + kPad, kFill32);
    ffn_norm_normalized.assign(d + kPad, kFill32);
    ffn_norm_weighted.assign(d + kPad, kFill32);
    ffn_linear.assign(expert_count + kPad, kFill32);
    ffn_temp.assign(expert_count + kPad, kFill32);
    ffn_softplus.assign(expert_count + kPad, kFill32);
    ffn_score.assign(expert_count + kPad, kFill32);
    ffn_selection.assign(expert_count + kPad, kFill32);
    ffn_input_codes.assign(d + kPad, kFill8);
    ffn_input_scales.assign(d / 32 + kPad, kFill8);
    ffn_expert_gate.assign(intermediate + kPad, kFill16);
    ffn_expert_up.assign(intermediate + kPad, kFill16);
    ffn_expert_hidden.assign(intermediate + kPad, kFill16);
    ffn_hidden_codes.assign(intermediate + kPad, kFill8);
    ffn_hidden_scales.assign(intermediate / 32 + kPad, kFill8);
    ffn_expert_output.assign(d + kPad, kFill16);
    ffn_accumulator.assign(d + kPad, kFill32);
    ffn_shared_input_codes.assign(d + kPad, kFill8);
    ffn_shared_input_scales.assign(d / 32 + kPad, kFill8);
    ffn_shared_gate.assign(intermediate + kPad, kFill16);
    ffn_shared_up.assign(intermediate + kPad, kFill16);
    ffn_shared_hidden.assign(intermediate + kPad, kFill16);
    ffn_shared_hidden_codes.assign(intermediate + kPad, kFill8);
    ffn_shared_hidden_scales.assign(intermediate / 32 + kPad, kFill8);
    ffn_routed_bits.assign(d + kPad, kFill32);
    ffn_shared_output.assign(d + kPad, kFill16);
    ffn_merged_bits.assign(d + kPad, kFill32);
    ffn_post_expanded.assign(kH * d + kPad, kFill32);
    ffn_post_mixed.assign(kH * d + kPad, kFill32);
    ffn_post_merged.assign(kH * d + kPad, kFill32);
    ffn_collapsed_bf16.assign(d + kPad, kFill16);
    ffn_normalized_bf16.assign(d + kPad, kFill16);
    ffn_moe_bf16.assign(d + kPad, kFill16);

    attention_residual_work.assign(kH * d + kPad, kFill16);
    residual_out.assign(kH * d + kPad, kFill16);
    current_kv_out.assign(l + kPad, kFill16);
    const std::size_t max_rows = attention.base.capacity_rows + 1;
    const std::size_t max_selected =
        std::min(attn::kRatio1AttentionTopk, max_rows);
    const std::size_t max_blocks = std::min(
        attn::kCandidateTopkBlocks,
        rt::div_ceil(max_rows, attn::kCandidateBlockSize));
    selected_out.assign(
        std::max(attention.base.selected_out.size(), max_selected + kPad),
        kFillI32);
    blocks_out.assign(
        std::max(attention.base.blocks_out.size(), max_blocks + kPad),
        kFillI32);
    trace_residual.assign(kH * d + kPad, kFill16);
    trace_pre.assign(kH + kPad, kFill32);

    zero_experts.clear();
    if (shared_zero) {
      const rt::SharedZero& zero = *attention.base.zero_material;
      const auto bytes = [&zero](std::size_t count) {
        return zero.bytes(count);
      };
      zero_experts.resize(expert_count);
      for (auto& expert : zero_experts) {
        expert = {{intermediate, d, bytes(intermediate * d / 2),
                   bytes(intermediate * (d / 32))},
                  {d, intermediate, bytes(d * intermediate / 2),
                   bytes(d * (intermediate / 32))},
                  {intermediate, d, bytes(intermediate * d / 2),
                   bytes(intermediate * (d / 32))}};
      }
    }
    reset_destinations();
  }
};

}  // namespace ratio1_block_test
