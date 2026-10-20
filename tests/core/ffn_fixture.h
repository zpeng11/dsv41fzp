#pragma once

#include "df/core/ffn.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace ffn_test {

namespace core = df::core;
namespace quant = df::quant;

inline constexpr std::size_t kD = 32;
inline constexpr std::size_t kI = 32;
inline constexpr std::size_t kN = 8;
inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kHD = kH * kD;
inline constexpr std::size_t kFn = core::kMhcMixCount * kHD;
inline constexpr std::size_t kComb = kH * kH;
inline constexpr std::size_t kPad = 2;
inline constexpr std::uint8_t kFill8 = 0xA5u;
inline constexpr std::uint16_t kFill16 = 0xA5A5u;
inline constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;

struct Fixture {
  std::array<std::uint16_t, kHD> residual{};
  std::array<std::uint32_t, kH> incoming_pre{};
  std::array<std::uint32_t, kFn> fn{};
  std::array<std::uint32_t, 3> scale{};
  std::array<std::uint32_t, core::kMhcMixCount> base{};
  std::array<std::uint16_t, kD> norm_weight{};
  std::array<std::uint16_t, kN * kD> gate_weight{};
  std::array<std::uint32_t, kN> bias{}, bias_vl{};

  std::array<std::uint8_t, kI * kD / 2> rw1{}, rw3{};
  std::array<std::uint8_t, kD * kI / 2> rw2{};
  std::array<std::uint8_t, kI * kD / 32> rs1{}, rs3{};
  std::array<std::uint8_t, kD * kI / 32> rs2{};
  std::array<std::uint8_t, kI * kD> sw1{}, sw3{};
  std::array<std::uint8_t, kD * kI> sw2{};
  std::array<std::uint8_t, (kI / 32) * (kD / 32)> ss1{}, ss3{};
  std::array<std::uint8_t, (kD / 32) * (kI / 32)> ss2{};
  std::array<core::RoutedExpert, kN> experts{};

  std::array<std::uint32_t, kD + kPad> pre_collapsed{};
  std::array<std::uint32_t, kD + kPad> norm_normalized{}, norm_weighted{};
  std::array<std::uint32_t, kN + kPad> linear{}, temp{}, softplus{}, score{}, selection{};
  std::array<std::uint8_t, kD + kPad> input_codes{};
  std::array<std::uint8_t, kD / 32 + kPad> input_scales{};
  std::array<std::uint16_t, kI + kPad> expert_gate{}, expert_up{}, expert_hidden{};
  std::array<std::uint8_t, kI + kPad> hidden_codes{};
  std::array<std::uint8_t, kI / 32 + kPad> hidden_scales{};
  std::array<std::uint16_t, kD + kPad> expert_output{};
  std::array<std::uint32_t, kD + kPad> accumulator{};
  std::array<std::uint8_t, kD + kPad> shared_input_codes{};
  std::array<std::uint8_t, kD / 32 + kPad> shared_input_scales{};
  std::array<std::uint16_t, kI + kPad> shared_gate{}, shared_up{}, shared_hidden{};
  std::array<std::uint8_t, kI + kPad> shared_hidden_codes{};
  std::array<std::uint8_t, kI / 32 + kPad> shared_hidden_scales{};
  std::array<std::uint32_t, kD + kPad> routed_bits{}, merged_bits{};
  std::array<std::uint16_t, kD + kPad> shared_output{};
  std::array<std::uint32_t, kHD + kPad> post_expanded{}, post_mixed{}, post_merged{};
  std::array<std::uint16_t, kD + kPad> collapsed_bf16{}, normalized_bf16{}, moe_bf16{};
  std::array<std::uint16_t, kHD + kD + kPad> out{};

  std::array<std::uint32_t, kH + kPad> trace_post{};
  std::array<std::uint32_t, kComb + kPad> trace_comb{};
  std::array<std::uint16_t, kD + kPad> trace_collapsed{}, trace_normalized{}, trace_moe{};

  Fixture() {
    for (std::size_t copy = 0; copy < kH; ++copy) {
      for (std::size_t column = 0; column < kD; ++column) {
        const std::size_t index = copy * kD + column;
        residual[index] = static_cast<std::uint16_t>(0x3F00u + ((copy * 3 + column) % 7) * 0x10u);
      }
    }
    incoming_pre = {0x3F000000u, 0xBE800000u, 0x3FA00000u, 0x3F400000u};
    scale = {0x3F800000u, 0x3F800000u, 0x3F800000u};
    norm_weight.fill(0x3F80u);
    for (std::size_t i = 0; i < 6; ++i) bias[i] = 0x3F800000u;
    for (std::size_t i = 2; i < kN; ++i) bias_vl[i] = 0x3F800000u;
    rs1.fill(127); rs2.fill(127); rs3.fill(127);
    ss1.fill(127); ss2.fill(127); ss3.fill(127);
    refresh_experts();
    fill_destinations();
  }

  void refresh_experts() {
    for (auto& expert : experts) {
      expert = {{kI, kD, rw1, rs1}, {kD, kI, rw2, rs2}, {kI, kD, rw3, rs3}};
    }
  }


  void fill_destinations() {
    pre_collapsed.fill(kFill32); norm_normalized.fill(kFill32); norm_weighted.fill(kFill32);
    linear.fill(kFill32); temp.fill(kFill32); softplus.fill(kFill32); score.fill(kFill32);
    selection.fill(kFill32); input_codes.fill(kFill8); input_scales.fill(kFill8);
    expert_gate.fill(kFill16); expert_up.fill(kFill16); expert_hidden.fill(kFill16);
    hidden_codes.fill(kFill8); hidden_scales.fill(kFill8); expert_output.fill(kFill16);
    accumulator.fill(kFill32); shared_input_codes.fill(kFill8); shared_input_scales.fill(kFill8);
    shared_gate.fill(kFill16); shared_up.fill(kFill16); shared_hidden.fill(kFill16);
    shared_hidden_codes.fill(kFill8); shared_hidden_scales.fill(kFill8);
    routed_bits.fill(kFill32); merged_bits.fill(kFill32); shared_output.fill(kFill16);
    post_expanded.fill(kFill32); post_mixed.fill(kFill32); post_merged.fill(kFill32);
    collapsed_bf16.fill(kFill16); normalized_bf16.fill(kFill16); moe_bf16.fill(kFill16);
    out.fill(kFill16); trace_post.fill(kFill32); trace_comb.fill(kFill32);
    trace_collapsed.fill(kFill16); trace_normalized.fill(kFill16); trace_moe.fill(kFill16);
  }

  core::HcParams hc() const { return {kD, fn, scale, base}; }
  core::GateMatrix gate() const { return {kN, kD, gate_weight}; }
  quant::SharedExpertMatrix shared1() const { return {kI, kD, sw1, ss1}; }
  quant::SharedExpertMatrix shared2() const { return {kD, kI, sw2, ss2}; }
  quant::SharedExpertMatrix shared3() const { return {kI, kD, sw3, ss3}; }
  core::FfnParams params(bool image = false, bool with_vl = true) const {
    return {hc(), norm_weight, gate(), bias, experts, shared1(), shared2(), shared3(), image,
            with_vl ? std::optional<std::span<const std::uint32_t>>(bias_vl) : std::nullopt};
  }
  core::FfnWorkspace workspace() {
    return {{{pre_collapsed.data(), kD}},
            {{norm_normalized.data(), kD}, {norm_weighted.data(), kD}},
            {{{{linear.data(), kN}, {temp.data(), kN}, {softplus.data(), kN},
                {score.data(), kN}, {selection.data(), kN}},
               {{input_codes.data(), kD}, {input_scales.data(), kD / 32},
                {expert_gate.data(), kI}, {expert_up.data(), kI},
                {expert_hidden.data(), kI}, {hidden_codes.data(), kI},
                {hidden_scales.data(), kI / 32}},
               {expert_output.data(), kD}, {accumulator.data(), kD}},
              {{shared_input_codes.data(), kD}, {shared_input_scales.data(), kD / 32},
               {shared_gate.data(), kI}, {shared_up.data(), kI}, {shared_hidden.data(), kI},
               {shared_hidden_codes.data(), kI}, {shared_hidden_scales.data(), kI / 32}},
              {routed_bits.data(), kD}, {shared_output.data(), kD}, {merged_bits.data(), kD}},
            {{post_expanded.data(), kHD}, {post_mixed.data(), kHD}, {post_merged.data(), kHD}},
            {collapsed_bf16.data(), kD}, {normalized_bf16.data(), kD}, {moe_bf16.data(), kD}};
  }
  core::FfnWorkspace workspace_full() {
    return {{pre_collapsed},
            {norm_normalized, norm_weighted},
            {{{linear, temp, softplus, score, selection},
              {input_codes, input_scales, expert_gate, expert_up, expert_hidden, hidden_codes,
               hidden_scales},
              expert_output, accumulator},
             {shared_input_codes, shared_input_scales, shared_gate, shared_up, shared_hidden,
              shared_hidden_codes, shared_hidden_scales},
             routed_bits, shared_output, merged_bits},
            {post_expanded, post_mixed, post_merged},
            collapsed_bf16, normalized_bf16, moe_bf16};
  }
  std::span<std::uint16_t> output() { return {out.data(), kHD}; }
  std::span<std::uint16_t> output_full() { return out; }

  bool readonly_equal(const Fixture& other) const {
    return residual == other.residual && incoming_pre == other.incoming_pre && fn == other.fn &&
           scale == other.scale && base == other.base && norm_weight == other.norm_weight &&
           gate_weight == other.gate_weight && bias == other.bias && bias_vl == other.bias_vl &&
           rw1 == other.rw1 && rw2 == other.rw2 && rw3 == other.rw3 && rs1 == other.rs1 &&
           rs2 == other.rs2 && rs3 == other.rs3 && sw1 == other.sw1 && sw2 == other.sw2 &&
           sw3 == other.sw3 && ss1 == other.ss1 && ss2 == other.ss2 && ss3 == other.ss3;
  }

  bool workspace_equal(const Fixture& other) const {
    return pre_collapsed == other.pre_collapsed && norm_normalized == other.norm_normalized &&
           norm_weighted == other.norm_weighted && linear == other.linear && temp == other.temp &&
           softplus == other.softplus && score == other.score && selection == other.selection &&
           input_codes == other.input_codes && input_scales == other.input_scales &&
           expert_gate == other.expert_gate && expert_up == other.expert_up &&
           expert_hidden == other.expert_hidden && hidden_codes == other.hidden_codes &&
           hidden_scales == other.hidden_scales && expert_output == other.expert_output &&
           accumulator == other.accumulator && shared_input_codes == other.shared_input_codes &&
           shared_input_scales == other.shared_input_scales && shared_gate == other.shared_gate &&
           shared_up == other.shared_up && shared_hidden == other.shared_hidden &&
           shared_hidden_codes == other.shared_hidden_codes &&
           shared_hidden_scales == other.shared_hidden_scales && routed_bits == other.routed_bits &&
           shared_output == other.shared_output && merged_bits == other.merged_bits &&
           post_expanded == other.post_expanded && post_mixed == other.post_mixed &&
           post_merged == other.post_merged && collapsed_bf16 == other.collapsed_bf16 &&
           normalized_bf16 == other.normalized_bf16 && moe_bf16 == other.moe_bf16;
  }

  bool formal_equal(const Fixture& other) const {
    return out == other.out && trace_post == other.trace_post && trace_comb == other.trace_comb &&
           trace_collapsed == other.trace_collapsed &&
           trace_normalized == other.trace_normalized && trace_moe == other.trace_moe;
  }

  static auto descriptor_state(std::span<const core::RoutedExpert> table) {
    std::array<std::array<std::uintptr_t, 6>, kN * 3> state{};
    std::size_t index = 0;
    for (const auto& expert : table) {
      for (const quant::ExpertMatrix matrix : {expert.w1, expert.w2, expert.w3}) {
        state[index++] = {matrix.n, matrix.k,
                          reinterpret_cast<std::uintptr_t>(matrix.w_packed.data()),
                          matrix.w_packed.size(),
                          reinterpret_cast<std::uintptr_t>(matrix.scale_b.data()),
                          matrix.scale_b.size()};
      }
    }
    return state;
  }

  template <class T, std::size_t N>
  static bool tail(const std::array<T, N>& values, std::size_t prefix, T fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix), values.end(),
                       [fill](T value) { return value == fill; });
  }

  bool tails_intact() const {
    return tail(pre_collapsed, kD, kFill32) && tail(norm_normalized, kD, kFill32) &&
           tail(norm_weighted, kD, kFill32) && tail(linear, kN, kFill32) &&
           tail(temp, kN, kFill32) && tail(softplus, kN, kFill32) &&
           tail(score, kN, kFill32) && tail(selection, kN, kFill32) &&
           tail(input_codes, kD, kFill8) && tail(input_scales, kD / 32, kFill8) &&
           tail(expert_gate, kI, kFill16) && tail(expert_up, kI, kFill16) &&
           tail(expert_hidden, kI, kFill16) && tail(hidden_codes, kI, kFill8) &&
           tail(hidden_scales, kI / 32, kFill8) && tail(expert_output, kD, kFill16) &&
           tail(accumulator, kD, kFill32) && tail(shared_input_codes, kD, kFill8) &&
           tail(shared_input_scales, kD / 32, kFill8) && tail(shared_gate, kI, kFill16) &&
           tail(shared_up, kI, kFill16) && tail(shared_hidden, kI, kFill16) &&
           tail(shared_hidden_codes, kI, kFill8) &&
           tail(shared_hidden_scales, kI / 32, kFill8) &&
           tail(routed_bits, kD, kFill32) && tail(shared_output, kD, kFill16) &&
           tail(merged_bits, kD, kFill32) && tail(post_expanded, kHD, kFill32) &&
           tail(post_mixed, kHD, kFill32) && tail(post_merged, kHD, kFill32) &&
           tail(collapsed_bf16, kD, kFill16) && tail(normalized_bf16, kD, kFill16) &&
           tail(moe_bf16, kD, kFill16) && tail(out, kHD, kFill16) &&
           tail(trace_post, kH, kFill32) && tail(trace_comb, kComb, kFill32) &&
           tail(trace_collapsed, kD, kFill16) && tail(trace_normalized, kD, kFill16) &&
           tail(trace_moe, kD, kFill16);
  }
};

}  // namespace ffn_test
