#pragma once

#include "df/block/swa_block.h"
#include "../attn/swa_sublayer_fixture.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

// P0044 shared SWA-Block fixture. It aggregates the accepted SWA-sublayer
// fixture (which already owns the attention half and the mHC residual/pre
// materials) with an FFN half whose D, I and expert count are parameters. The
// fixed ffn_fixture.h layout is generalized here because the Block contract
// allows the private expert count to differ from the old suite's fixed table.
//
// Only public production headers are included. Private shape/trace aggregates
// are supplied by the caller through shape_of<>() and trace<>(). Model heads,
// head_dim and the SWA window stay fixed; D, Q rank, groups, O rank, I and E
// may shrink. All buffers are caller-owned and copied with the fixture.
namespace swa_block_test {

namespace attn = df::attn;
namespace core = df::core;
namespace quant = df::quant;
namespace block = df::block;

using BaseFixture = swa_sublayer_test::Fixture;

inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kMixCount = core::kMhcMixCount;
inline constexpr std::size_t kPad = swa_sublayer_test::kPad;
inline constexpr std::uint8_t kFill8 = swa_attention_test::kFill8;
inline constexpr std::uint16_t kFill16 = swa_attention_test::kFill16;
inline constexpr std::uint32_t kFill32 = swa_attention_test::kFill32;

inline constexpr std::array<std::uint8_t, 12> kSharedCodes = {
    0x00, 0x20, 0x28, 0x30, 0x38, 0x40,
    0x80, 0xA0, 0xA8, 0xB0, 0xB8, 0xC0};
inline constexpr std::array<std::uint16_t, 9> kGateCodes = {
    0x3D00, 0x3D80, 0x3DC0, 0x3E00, 0x3E20, 0x3E40, 0x3E60, 0x3E80, 0x3E90};

struct Shape {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank, intermediate, experts;
};

inline constexpr Shape kTinyShape{32, 32, 64, 512, 64, 1, 32, 9};
inline constexpr Shape kPublicShape{5120, 1280, 64, 512, 8, 1024, 2304, 384};

inline std::uint32_t float_bits(float value) {
  return std::bit_cast<std::uint32_t>(value);
}

inline std::uint16_t bf16_bits(float value) {
  const std::uint32_t bits = float_bits(value);
  const std::uint32_t round = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>((bits + round) >> 16);
}

inline std::uint8_t valid_code(std::size_t index) {
  index %= 254;
  return static_cast<std::uint8_t>(index < 127 ? index : index + 1);
}

struct ExpertPayload {
  std::vector<std::uint8_t> w1_packed, w2_packed, w3_packed;
  std::vector<std::uint8_t> w1_scale, w2_scale, w3_scale;
};

inline void fill_fp4(ExpertPayload& payload, std::size_t intermediate,
                     std::size_t d, std::size_t seed, std::uint8_t scale_base) {
  const auto packed = [](std::size_t n, std::size_t k, std::size_t offset) {
    const std::size_t values = n * k;
    std::vector<std::uint8_t> result((values + 1) / 2, 0);
    for (std::size_t index = 0; index < values; ++index) {
      const std::size_t row = index / k;
      const std::size_t column = index % k;
      const std::uint8_t code = static_cast<std::uint8_t>(
          (row * 5 + column * 3 + column / 7 + offset) % 16);
      result[index / 2] = static_cast<std::uint8_t>(
          result[index / 2] + (index % 2 == 0 ? code : code * 16));
    }
    return result;
  };
  const auto scales = [](std::size_t n, std::size_t k, std::uint8_t base,
                         std::size_t offset) {
    std::vector<std::uint8_t> result(n * (k / 32));
    for (std::size_t row = 0; row < n; ++row)
      for (std::size_t group = 0; group < k / 32; ++group)
        result[row * (k / 32) + group] =
            static_cast<std::uint8_t>(base + (row + group + offset) % 3);
    return result;
  };
  payload.w1_packed = packed(intermediate, d, 1 + 3 * seed);
  payload.w3_packed = packed(intermediate, d, 7 + 7 * seed);
  payload.w2_packed = packed(d, intermediate, 2 + 5 * seed);
  payload.w1_scale = scales(intermediate, d, static_cast<std::uint8_t>(119 + seed), seed);
  payload.w2_scale = scales(d, intermediate, static_cast<std::uint8_t>(120 + seed), seed);
  payload.w3_scale = scales(intermediate, d, static_cast<std::uint8_t>(121 + seed), seed);
  (void)scale_base;
}

inline void fill_shared(std::vector<std::uint8_t>& codes,
                        std::vector<std::uint8_t>& scales, std::size_t n,
                        std::size_t k, std::size_t seed) {
  codes.resize(n * k);
  for (std::size_t row = 0; row < n; ++row)
    for (std::size_t column = 0; column < k; ++column)
      codes[row * k + column] =
          kSharedCodes[(row * 5 + column * 3 + column / 11 + seed) %
                       kSharedCodes.size()];
  scales.resize((n / 32) * (k / 32));
  for (std::size_t band = 0; band < n / 32; ++band)
    for (std::size_t group = 0; group < k / 32; ++group)
      scales[band * (k / 32) + group] =
          static_cast<std::uint8_t>(0x7A + (band * 3 + group + seed) % 4);
}

class Fixture {
 public:
  BaseFixture swa;
  Shape shape;

  std::size_t d, l, intermediate, expert_count, position;
  bool image_token;
  bool shared_experts = false;

  // FFN borrowed read-only material.
  std::vector<std::uint32_t> ffn_fn, ffn_scale, ffn_base;
  std::vector<std::uint16_t> ffn_norm_weight, gate_weight;
  std::vector<std::uint32_t> ffn_bias, ffn_bias_vl;
  std::vector<ExpertPayload> expert_payloads;
  std::vector<core::RoutedExpert> experts;
  std::array<std::vector<std::uint8_t>, 3> shared_codes, shared_scales;

  // FFN workspace, one buffer per contracted field.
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

  // Block seam workspace.
  std::vector<std::uint16_t> attention_residual_work, current_kv_work;

  // Formal outputs.
  std::vector<std::uint16_t> out, current_kv_out;

  // Block observations, one buffer per contracted seam.
  std::vector<std::uint16_t> t_attention_residual_bf16;
  std::vector<std::uint32_t> t_attention_pre_bits;

  explicit Fixture(Shape shape_ = kTinyShape, std::uint32_t position_ = 0,
                   bool image_token_ = true)
      : swa(shape_.d, shape_.q_rank, shape_.heads, shape_.head_dim,
            shape_.groups, shape_.o_rank, position_),
        shape(shape_),
        d(shape_.d),
        l(shape_.head_dim),
        intermediate(shape_.intermediate),
        expert_count(shape_.experts),
        position(position_),
        image_token(image_token_) {
    const std::size_t per_expert =
        intermediate * d / 2 * 3 + intermediate * d / 32 * 3;
    shared_experts =
        expert_count > 64 ||
        (expert_count != 0 &&
         per_expert > (std::size_t{1} << 27) / expert_count);

    ffn_fn = swa.fn;
    ffn_scale = swa.scale;
    ffn_base = swa.base;
    ffn_norm_weight.resize(d);
    for (std::size_t channel = 0; channel < d; ++channel) {
      const std::ptrdiff_t numerator =
          static_cast<std::ptrdiff_t>((channel * 5) % 13) - 6;
      ffn_norm_weight[channel] =
          bf16_bits(static_cast<float>(numerator) / 8.0f);
    }
    gate_weight.resize(expert_count * d);
    for (std::size_t row = 0; row < expert_count; ++row)
      for (std::size_t channel = 0; channel < d; ++channel)
        gate_weight[row * d + channel] = kGateCodes[row % kGateCodes.size()];
    ffn_bias.assign(expert_count, 0x41800000u);
    for (std::size_t index = 6; index < expert_count; ++index)
      ffn_bias[index] = 0xC1800000u;
    ffn_bias_vl.assign(expert_count, 0x41800000u);
    for (std::size_t index = 0; index < expert_count && index < 3; ++index)
      ffn_bias_vl[index] = 0xC1800000u;

    if (shared_experts) {
      expert_payloads.resize(1);
      fill_fp4(expert_payloads[0], intermediate, d, 0, 0x76u);
      experts.resize(expert_count);
      for (auto& expert : experts)
        expert = {{intermediate, d, expert_payloads[0].w1_packed,
                   expert_payloads[0].w1_scale},
                  {d, intermediate, expert_payloads[0].w2_packed,
                   expert_payloads[0].w2_scale},
                  {intermediate, d, expert_payloads[0].w3_packed,
                   expert_payloads[0].w3_scale}};
    } else {
      expert_payloads.resize(expert_count);
      for (std::size_t index = 0; index < expert_count; ++index)
        fill_fp4(expert_payloads[index], intermediate, d, index, 0x76u);
    }
    fill_shared(shared_codes[0], shared_scales[0], intermediate, d, 1);
    fill_shared(shared_codes[1], shared_scales[1], d, intermediate, 2);
    fill_shared(shared_codes[2], shared_scales[2], intermediate, d, 7);
    refresh_experts();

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
    current_kv_work.assign(l + kPad, kFill16);
    out.assign(kH * d + kPad, kFill16);
    current_kv_out.assign(l + kPad, kFill16);
    t_attention_residual_bf16.assign(kH * d + kPad, kFill16);
    t_attention_pre_bits.assign(kH + kPad, kFill32);
  }

  Fixture(const Fixture& other) : Fixture() { *this = other; }
  Fixture& operator=(const Fixture& other) {
    if (this != &other) {
      swa = other.swa;
      shape = other.shape;
      d = other.d;
      l = other.l;
      intermediate = other.intermediate;
      expert_count = other.expert_count;
      position = other.position;
      image_token = other.image_token;
      shared_experts = other.shared_experts;
      ffn_fn = other.ffn_fn;
      ffn_scale = other.ffn_scale;
      ffn_base = other.ffn_base;
      ffn_norm_weight = other.ffn_norm_weight;
      gate_weight = other.gate_weight;
      ffn_bias = other.ffn_bias;
      ffn_bias_vl = other.ffn_bias_vl;
      expert_payloads = other.expert_payloads;
      experts.clear();
      shared_codes = other.shared_codes;
      shared_scales = other.shared_scales;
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
      current_kv_work = other.current_kv_work;
      out = other.out;
      current_kv_out = other.current_kv_out;
      t_attention_residual_bf16 = other.t_attention_residual_bf16;
      t_attention_pre_bits = other.t_attention_pre_bits;
      refresh_experts();
    }
    return *this;
  }

  void refresh_experts() {
    experts.assign(expert_count, core::RoutedExpert{});
    if (expert_payloads.empty()) return;
    for (std::size_t index = 0; index < expert_count; ++index) {
      const ExpertPayload& payload = expert_payloads[index % expert_payloads.size()];
      experts[index] = {{intermediate, d, payload.w1_packed, payload.w1_scale},
                        {d, intermediate, payload.w2_packed, payload.w2_scale},
                        {intermediate, d, payload.w3_packed, payload.w3_scale}};
    }
  }

  void set_incoming(bool initial) { swa.set_incoming(initial); }

  block::SwaBlockParams params() const {
    block::SwaBlockParams result{};
    result.attention = swa.params();
    result.ffn.hc = {d, {ffn_fn.data(), kMixCount * kH * d},
                     {ffn_scale.data(), 3}, {ffn_base.data(), kMixCount}};
    result.ffn.norm_weight = ffn_norm_weight;
    result.ffn.gate = {expert_count, d, gate_weight};
    result.ffn.bias = ffn_bias;
    result.ffn.experts = experts;
    result.ffn.shared_w1 = {intermediate, d, shared_codes[0], shared_scales[0]};
    result.ffn.shared_w2 = {d, intermediate, shared_codes[1], shared_scales[1]};
    result.ffn.shared_w3 = {intermediate, d, shared_codes[2], shared_scales[2]};
    result.ffn.image_token = image_token;
    result.ffn.bias_vl = std::optional<std::span<const std::uint32_t>>(ffn_bias_vl);
    return result;
  }

  core::FfnWorkspace ffn_workspace() {
    core::FfnWorkspace result{};
    result.pre = {{ffn_pre.data(), d}};
    result.norm = {{ffn_norm_normalized.data(), d},
                   {ffn_norm_weighted.data(), d}};
    result.moe.routed.router = {{ffn_linear.data(), expert_count},
                                {ffn_temp.data(), expert_count},
                                {ffn_softplus.data(), expert_count},
                                {ffn_score.data(), expert_count},
                                {ffn_selection.data(), expert_count}};
    result.moe.routed.expert = {
        {ffn_input_codes.data(), d},
        {ffn_input_scales.data(), d / 32},
        {ffn_expert_gate.data(), intermediate},
        {ffn_expert_up.data(), intermediate},
        {ffn_expert_hidden.data(), intermediate},
        {ffn_hidden_codes.data(), intermediate},
        {ffn_hidden_scales.data(), intermediate / 32}};
    result.moe.routed.expert_output = {ffn_expert_output.data(), d};
    result.moe.routed.accumulator_bits = {ffn_accumulator.data(), d};
    result.moe.shared = {{ffn_shared_input_codes.data(), d},
                         {ffn_shared_input_scales.data(), d / 32},
                         {ffn_shared_gate.data(), intermediate},
                         {ffn_shared_up.data(), intermediate},
                         {ffn_shared_hidden.data(), intermediate},
                         {ffn_shared_hidden_codes.data(), intermediate},
                         {ffn_shared_hidden_scales.data(), intermediate / 32}};
    result.moe.routed_bits = {ffn_routed_bits.data(), d};
    result.moe.shared_output = {ffn_shared_output.data(), d};
    result.moe.merged_bits = {ffn_merged_bits.data(), d};
    result.post = {{ffn_post_expanded.data(), kH * d},
                   {ffn_post_mixed.data(), kH * d},
                   {ffn_post_merged.data(), kH * d}};
    result.collapsed_bf16 = {ffn_collapsed_bf16.data(), d};
    result.normalized_bf16 = {ffn_normalized_bf16.data(), d};
    result.moe_bf16 = {ffn_moe_bf16.data(), d};
    return result;
  }

  core::FfnWorkspace ffn_workspace_full() {
    core::FfnWorkspace result{};
    result.pre = {{ffn_pre.data(), d + kPad}};
    result.norm = {{ffn_norm_normalized.data(), d + kPad},
                   {ffn_norm_weighted.data(), d + kPad}};
    result.moe.routed.router = {{ffn_linear.data(), expert_count + kPad},
                                {ffn_temp.data(), expert_count + kPad},
                                {ffn_softplus.data(), expert_count + kPad},
                                {ffn_score.data(), expert_count + kPad},
                                {ffn_selection.data(), expert_count + kPad}};
    result.moe.routed.expert = {
        {ffn_input_codes.data(), d + kPad},
        {ffn_input_scales.data(), d / 32 + kPad},
        {ffn_expert_gate.data(), intermediate + kPad},
        {ffn_expert_up.data(), intermediate + kPad},
        {ffn_expert_hidden.data(), intermediate + kPad},
        {ffn_hidden_codes.data(), intermediate + kPad},
        {ffn_hidden_scales.data(), intermediate / 32 + kPad}};
    result.moe.routed.expert_output = {ffn_expert_output.data(), d + kPad};
    result.moe.routed.accumulator_bits = {ffn_accumulator.data(), d + kPad};
    result.moe.shared = {{ffn_shared_input_codes.data(), d + kPad},
                         {ffn_shared_input_scales.data(), d / 32 + kPad},
                         {ffn_shared_gate.data(), intermediate + kPad},
                         {ffn_shared_up.data(), intermediate + kPad},
                         {ffn_shared_hidden.data(), intermediate + kPad},
                         {ffn_shared_hidden_codes.data(), intermediate + kPad},
                         {ffn_shared_hidden_scales.data(),
                          intermediate / 32 + kPad}};
    result.moe.routed_bits = {ffn_routed_bits.data(), d + kPad};
    result.moe.shared_output = {ffn_shared_output.data(), d + kPad};
    result.moe.merged_bits = {ffn_merged_bits.data(), d + kPad};
    result.post = {{ffn_post_expanded.data(), kH * d + kPad},
                   {ffn_post_mixed.data(), kH * d + kPad},
                   {ffn_post_merged.data(), kH * d + kPad}};
    result.collapsed_bf16 = ffn_collapsed_bf16;
    result.normalized_bf16 = ffn_normalized_bf16;
    result.moe_bf16 = ffn_moe_bf16;
    return result;
  }

  block::SwaBlockWorkspace workspace() {
    block::SwaBlockWorkspace result{};
    result.attention = swa.workspace();
    result.ffn = ffn_workspace();
    result.attention_residual_bf16 = {attention_residual_work.data(), kH * d};
    result.current_kv_bf16 = {current_kv_work.data(), l};
    return result;
  }

  block::SwaBlockWorkspace workspace_full() {
    block::SwaBlockWorkspace result{};
    result.attention = swa.workspace_full();
    result.ffn = ffn_workspace_full();
    result.attention_residual_bf16 = attention_residual_work;
    result.current_kv_bf16 = current_kv_work;
    return result;
  }

  template <class Trace>
  Trace trace() {
    return Trace{.attention_residual_bf16 =
                     {t_attention_residual_bf16.data(), kH * d},
                 .attention_pre_bits = {t_attention_pre_bits.data(), kH}};
  }

  template <class Trace>
  Trace trace_full() {
    return Trace{.attention_residual_bf16 = t_attention_residual_bf16,
                 .attention_pre_bits = t_attention_pre_bits};
  }

  template <class ShapeT>
  ShapeT shape_of() const {
    return {{d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
             shape.o_rank},
            intermediate, expert_count};
  }

  std::span<const std::uint16_t> residual_span() const {
    return swa.residual_span();
  }
  std::span<const std::uint32_t> incoming_span() const {
    return swa.incoming_span();
  }
  std::span<const std::uint16_t> history_span() const {
    return swa.history_span();
  }
  std::span<std::uint16_t> out_prefix() { return {out.data(), kH * d}; }
  std::span<std::uint16_t> out_span() { return out; }
  const std::span<const std::uint16_t> out_prefix() const {
    return {out.data(), kH * d};
  }
  std::span<const std::uint16_t> out_span() const { return out; }
  std::span<std::uint16_t> current_prefix() { return {current_kv_out.data(), l}; }
  std::span<std::uint16_t> current_span() { return current_kv_out; }
  const std::span<const std::uint16_t> current_prefix() const {
    return {current_kv_out.data(), l};
  }
  std::span<const std::uint16_t> current_span() const { return current_kv_out; }
  std::span<const std::uint16_t> attention_residual_prefix() const {
    return {attention_residual_work.data(), kH * d};
  }
  std::span<const std::uint16_t> current_work_prefix() const {
    return {current_kv_work.data(), l};
  }
  std::span<const std::uint16_t> t_seam_residual_prefix() const {
    return {t_attention_residual_bf16.data(), kH * d};
  }
  std::span<const std::uint32_t> t_seam_pre_prefix() const {
    return {t_attention_pre_bits.data(), kH};
  }

  void make_zero_weights() {
    swa.make_zero_weights();
    std::fill(ffn_bias.begin(), ffn_bias.end(), 0);
    std::fill(ffn_bias_vl.begin(), ffn_bias_vl.end(), 0);
    for (auto& payload : expert_payloads) {
      std::fill(payload.w1_packed.begin(), payload.w1_packed.end(), 0);
      std::fill(payload.w2_packed.begin(), payload.w2_packed.end(), 0);
      std::fill(payload.w3_packed.begin(), payload.w3_packed.end(), 0);
      std::fill(payload.w1_scale.begin(), payload.w1_scale.end(), 127);
      std::fill(payload.w2_scale.begin(), payload.w2_scale.end(), 127);
      std::fill(payload.w3_scale.begin(), payload.w3_scale.end(), 127);
    }
    for (auto& codes : shared_codes)
      std::fill(codes.begin(), codes.end(), 0);
    for (auto& scales : shared_scales)
      std::fill(scales.begin(), scales.end(), 0x7F);
    refresh_experts();
  }

  void make_shared_zero_weights() {
    swa.make_zero_weights();
    ExpertPayload pool;
    pool.w1_packed.assign(intermediate * d / 2, 0);
    pool.w2_packed.assign(d * intermediate / 2, 0);
    pool.w3_packed.assign(intermediate * d / 2, 0);
    pool.w1_scale.assign(intermediate * d / 32, 127);
    pool.w2_scale.assign(d * intermediate / 32, 127);
    pool.w3_scale.assign(intermediate * d / 32, 127);
    expert_payloads.assign(1, std::move(pool));
    std::fill(ffn_bias.begin(), ffn_bias.end(), 0);
    std::fill(ffn_bias_vl.begin(), ffn_bias_vl.end(), 0);
    for (auto& codes : shared_codes)
      std::fill(codes.begin(), codes.end(), 0);
    for (auto& scales : shared_scales)
      std::fill(scales.begin(), scales.end(), 0x7F);
    shared_experts = true;
    refresh_experts();
  }

  void make_ffn_mhc_overflow() {
    std::fill(ffn_fn.begin(), ffn_fn.end(), 0x7F7FFFFFu);
  }

  void reset_destinations() {
    swa.reset_destinations();
    const auto fill8 = [](std::vector<std::uint8_t>& values) {
      std::fill(values.begin(), values.end(), kFill8);
    };
    const auto fill16 = [](std::vector<std::uint16_t>& values) {
      std::fill(values.begin(), values.end(), kFill16);
    };
    const auto fill32 = [](std::vector<std::uint32_t>& values) {
      std::fill(values.begin(), values.end(), kFill32);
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
    fill16(current_kv_work);
    fill16(out);
    fill16(current_kv_out);
    fill16(t_attention_residual_bf16);
    fill32(t_attention_pre_bits);
  }

  static bool payload_equal(const ExpertPayload& left, const ExpertPayload& right) {
    return left.w1_packed == right.w1_packed &&
           left.w2_packed == right.w2_packed &&
           left.w3_packed == right.w3_packed &&
           left.w1_scale == right.w1_scale &&
           left.w2_scale == right.w2_scale &&
           left.w3_scale == right.w3_scale;
  }

  bool readonly_equal(const Fixture& other) const {
    if (!swa.readonly_equal(other.swa) || d != other.d || l != other.l ||
        intermediate != other.intermediate ||
        expert_count != other.expert_count || position != other.position ||
        image_token != other.image_token || ffn_fn != other.ffn_fn ||
        ffn_scale != other.ffn_scale || ffn_base != other.ffn_base ||
        ffn_norm_weight != other.ffn_norm_weight ||
        gate_weight != other.gate_weight || ffn_bias != other.ffn_bias ||
        ffn_bias_vl != other.ffn_bias_vl ||
        expert_payloads.size() != other.expert_payloads.size())
      return false;
    for (std::size_t index = 0; index < expert_payloads.size(); ++index)
      if (!payload_equal(expert_payloads[index], other.expert_payloads[index]))
        return false;
    return shared_codes == other.shared_codes &&
           shared_scales == other.shared_scales;
  }

  bool workspace_equal(const Fixture& other) const {
    return swa.workspace_equal(other.swa) && ffn_pre == other.ffn_pre &&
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
           attention_residual_work == other.attention_residual_work &&
           current_kv_work == other.current_kv_work;
  }

  bool formal_equal(const Fixture& other) const {
    return swa.formal_equal(other.swa) && out == other.out &&
           current_kv_out == other.current_kv_out &&
           t_attention_residual_bf16 == other.t_attention_residual_bf16 &&
           t_attention_pre_bits == other.t_attention_pre_bits;
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) &&
           formal_equal(other);
  }

  bool tails_intact() const {
    const auto tail = [](const auto& values, std::size_t prefix, auto fill) {
      return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                         values.end(),
                         [fill](auto value) { return value == fill; });
    };
    return swa.tails_intact() && tail(ffn_pre, d, kFill32) &&
           tail(ffn_norm_normalized, d, kFill32) &&
           tail(ffn_norm_weighted, d, kFill32) &&
           tail(ffn_linear, expert_count, kFill32) &&
           tail(ffn_temp, expert_count, kFill32) &&
           tail(ffn_softplus, expert_count, kFill32) &&
           tail(ffn_score, expert_count, kFill32) &&
           tail(ffn_selection, expert_count, kFill32) &&
           tail(ffn_input_codes, d, kFill8) &&
           tail(ffn_input_scales, d / 32, kFill8) &&
           tail(ffn_expert_gate, intermediate, kFill16) &&
           tail(ffn_expert_up, intermediate, kFill16) &&
           tail(ffn_expert_hidden, intermediate, kFill16) &&
           tail(ffn_hidden_codes, intermediate, kFill8) &&
           tail(ffn_hidden_scales, intermediate / 32, kFill8) &&
           tail(ffn_expert_output, d, kFill16) &&
           tail(ffn_accumulator, d, kFill32) &&
           tail(ffn_shared_input_codes, d, kFill8) &&
           tail(ffn_shared_input_scales, d / 32, kFill8) &&
           tail(ffn_shared_gate, intermediate, kFill16) &&
           tail(ffn_shared_up, intermediate, kFill16) &&
           tail(ffn_shared_hidden, intermediate, kFill16) &&
           tail(ffn_shared_hidden_codes, intermediate, kFill8) &&
           tail(ffn_shared_hidden_scales, intermediate / 32, kFill8) &&
           tail(ffn_routed_bits, d, kFill32) &&
           tail(ffn_shared_output, d, kFill16) &&
           tail(ffn_merged_bits, d, kFill32) &&
           tail(ffn_post_expanded, kH * d, kFill32) &&
           tail(ffn_post_mixed, kH * d, kFill32) &&
           tail(ffn_post_merged, kH * d, kFill32) &&
           tail(ffn_collapsed_bf16, d, kFill16) &&
           tail(ffn_normalized_bf16, d, kFill16) &&
           tail(ffn_moe_bf16, d, kFill16) &&
           tail(attention_residual_work, kH * d, kFill16) &&
           tail(current_kv_work, l, kFill16) &&
           tail(out, kH * d, kFill16) &&
           tail(current_kv_out, l, kFill16) &&
           tail(t_attention_residual_bf16, kH * d, kFill16) &&
           tail(t_attention_pre_bits, kH, kFill32);
  }
};

}  // namespace swa_block_test
