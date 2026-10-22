#pragma once

#include "df/attn/swa_attention.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0042 shared SWA composition fixture. This header intentionally includes
// only the public production header so the public consumer can reuse it; the
// private shape/trace aggregates are supplied by the caller through shape<>()
// and trace<>(). Model heads and head_dim stay fixed; only D, Q rank, groups
// and O rank may shrink.
namespace swa_attention_test {

namespace attn = df::attn;
namespace core = df::core;
namespace quant = df::quant;

inline constexpr std::size_t kPad = 2;
inline constexpr std::uint8_t kFill8 = 0xA5u;
inline constexpr std::uint16_t kFill16 = 0xA5A5u;
inline constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;
inline constexpr std::int32_t kFillI32 = static_cast<std::int32_t>(0x5A5A5A5Au);

inline constexpr std::array<std::uint16_t, 12> kInputAnchors = {
    0x3F81u, 0xBF42u, 0x3EA7u, 0x4001u, 0xBE93u, 0x3D81u,
    0x8000u, 0x0001u, 0x4123u, 0xC0A0u, 0x3F00u, 0xBF80u};
inline constexpr std::array<std::uint16_t, 12> kNormAnchors = {
    0x3F80u, 0xBF40u, 0x4040u, 0x3F00u, 0xBE80u, 0x3E80u,
    0x4080u, 0xC000u, 0x3FC0u, 0x4000u, 0xBF00u, 0x3F20u};
inline constexpr std::array<std::uint16_t, 12> kGroupAnchors = {
    0x3F80u, 0xBF00u, 0x3E80u, 0xBE00u, 0x4000u, 0xBF80u,
    0x3D80u, 0xBD00u, 0x4080u, 0xC000u, 0x3F40u, 0xBE80u};
inline constexpr std::array<std::uint32_t, 4> kSinkAnchors = {
    0x3F800000u, 0xBF800000u, 0x3F000000u, 0xBF000000u};

inline std::uint8_t valid_code(std::size_t index) {
  index %= 254;
  return static_cast<std::uint8_t>(index < 127 ? index : index + 1);
}

inline std::vector<std::uint16_t> sequence(std::size_t length,
                                           const std::array<std::uint16_t, 12>& anchors,
                                           std::size_t offset) {
  std::vector<std::uint16_t> result(length);
  for (std::size_t index = 0; index < length; ++index)
    result[index] = anchors[(index + offset) % anchors.size()];
  return result;
}

inline std::vector<std::uint16_t> history_sequence(std::size_t rows,
                                                   std::size_t head_dim) {
  std::vector<std::uint16_t> result(rows * head_dim);
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t channel = 0; channel < head_dim; ++channel)
      result[row * head_dim + channel] =
          kInputAnchors[(channel + 7 + row * 5) % kInputAnchors.size()];
  return result;
}

inline void fill_matrix(std::vector<std::uint8_t>& codes,
                        std::vector<std::uint8_t>& scales, std::size_t n,
                        std::size_t k, std::size_t seed,
                        std::uint8_t scale_base = 0x7Au) {
  codes.resize(n * k);
  scales.resize((n / 32) * (k / 32));
  for (std::size_t row = 0; row < n; ++row)
    for (std::size_t column = 0; column < k; ++column)
      codes[row * k + column] =
          valid_code(row * 5 + column * 3 + column / 11 + seed);
  const std::size_t stride = k / 32;
  for (std::size_t band = 0; band < n / 32; ++band)
    for (std::size_t block = 0; block < stride; ++block)
      scales[band * stride + block] =
          static_cast<std::uint8_t>(scale_base + (band * 3 + block + seed) % 4);
}

inline void fill_grouped(std::vector<std::uint16_t>& weight, std::size_t groups,
                         std::size_t rows, std::size_t width,
                         std::size_t seed = 0) {
  weight.resize(groups * rows * width);
  for (std::size_t group = 0; group < groups; ++group)
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t column = 0; column < width; ++column)
        weight[(group * rows + row) * width + column] =
            kGroupAnchors[(group * 7 + row * 5 + column * 3 + column / 9 + seed) %
                          kGroupAnchors.size()];
}

class Fixture {
 public:
  std::size_t d, q_rank, heads, head_dim, groups, o_rank;
  std::size_t qcount, l, m, position, history_rows, window_rows, slots, blocks;

  // Borrowed read-only materials.
  std::vector<std::uint16_t> input, history;
  std::vector<std::uint16_t> q_norm_weight, kv_norm_weight;
  std::vector<std::uint32_t> sink;
  std::vector<std::uint8_t> wq_a_codes, wq_a_scales;
  std::vector<std::uint8_t> wq_b_codes, wq_b_scales;
  std::vector<std::uint8_t> wkv_codes, wkv_scales;
  std::vector<std::uint16_t> wo_a_weight;
  std::vector<std::uint8_t> wo_b_codes, wo_b_scales;

  // Nested projection workspace.
  std::vector<std::uint8_t> q_a_codes, q_a_scales, q_b_codes, q_b_scales;
  std::vector<std::uint8_t> kv_linear_codes, kv_linear_scales;
  std::vector<std::uint32_t> q_norm_normalized, q_norm_weighted;
  std::vector<std::uint32_t> kv_norm_normalized, kv_norm_weighted;
  std::vector<std::uint16_t> q_a_bf16, qr_bf16, kv_projected_bf16;
  std::vector<std::uint16_t> q_bf16, kv_bf16;

  // Top-level composition workspace.
  std::vector<std::uint16_t> projected_q_bf16, projected_kv_bf16;
  std::vector<std::uint32_t> forward_rope_bits, inverse_rope_bits;
  std::vector<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::vector<std::uint8_t> kv_codes, kv_scales;
  std::vector<std::uint16_t> work_current_kv_bf16;
  std::vector<std::uint16_t> window_bf16;
  std::vector<std::int32_t> indices;
  std::vector<std::uint32_t> score_bits, exp_bits, max_bits, rescale_bits;
  std::vector<std::uint32_t> block_sum_bits, running_sum_bits;
  std::vector<std::uint32_t> numerator_bits, normalized_bits;
  std::vector<std::uint32_t> sink_exp_bits, normalizer_bits;
  std::vector<std::uint16_t> weight_bf16;
  std::vector<std::uint16_t> attention_bf16, inverse_bf16;

  // Nested output-projection workspace.
  std::vector<std::uint32_t> wo_a_accumulator_bits;
  std::vector<std::uint16_t> wo_a_bf16;
  std::vector<std::uint8_t> wo_b_input_codes, wo_b_input_scales;
  std::vector<std::uint16_t> wo_b_result_bf16;
  std::vector<std::uint16_t> work_hidden_bf16;

  // Formal outputs.
  std::vector<std::uint16_t> hidden_out, current_kv_out;

  // Observation buffers, one per trace field.
  std::vector<std::uint16_t> t_projected_q_bf16, t_projected_kv_bf16;
  std::vector<std::uint16_t> t_rotated_q_bf16, t_rotated_kv_bf16;
  std::vector<std::uint8_t> t_kv_codes, t_kv_scales;
  std::vector<std::uint16_t> t_window_bf16;
  std::vector<std::int32_t> t_indices;
  std::vector<std::uint16_t> t_attention_bf16, t_inverse_bf16;

  explicit Fixture(std::size_t d_ = 32, std::size_t q_rank_ = 32,
                   std::size_t heads_ = 64, std::size_t head_dim_ = 512,
                   std::size_t groups_ = 1, std::size_t o_rank_ = 32,
                   std::uint32_t position_ = 0)
      : d(d_), q_rank(q_rank_), heads(heads_), head_dim(head_dim_),
        groups(groups_), o_rank(o_rank_), qcount(heads_ * head_dim_),
        l(head_dim_), m(groups_ * o_rank_),
        position(position_),
        history_rows(position_ == 0 ? 0
                                    : std::min<std::size_t>(position_, attn::kSwaWindow - 1)),
        window_rows(history_rows + 1),
        slots(position_ == 0 ? 1 : attn::kSwaWindow),
        blocks((slots + attn::kAttentionBlock - 1) / attn::kAttentionBlock) {
    input = sequence(d, kInputAnchors, 0);
    history = history_sequence(history_rows, head_dim);
    q_norm_weight = sequence(q_rank, kNormAnchors, 2);
    kv_norm_weight = sequence(head_dim, kNormAnchors, 7);
    sink.resize(heads);
    for (std::size_t head = 0; head < heads; ++head)
      sink[head] = kSinkAnchors[head % kSinkAnchors.size()];

    fill_matrix(wq_a_codes, wq_a_scales, q_rank, d, 1);
    fill_matrix(wq_b_codes, wq_b_scales, qcount, q_rank, 2, 0x74u);
    fill_matrix(wkv_codes, wkv_scales, head_dim, d, 7);
    fill_grouped(wo_a_weight, groups, o_rank, qcount / groups, 2);
    fill_matrix(wo_b_codes, wo_b_scales, d, m, 3);

    q_a_codes.assign(d + kPad, kFill8);
    q_a_scales.assign(d / 32 + kPad, kFill8);
    q_b_codes.assign(q_rank + kPad, kFill8);
    q_b_scales.assign(q_rank / 32 + kPad, kFill8);
    kv_linear_codes.assign(d + kPad, kFill8);
    kv_linear_scales.assign(d / 32 + kPad, kFill8);
    q_norm_normalized.assign(q_rank + kPad, kFill32);
    q_norm_weighted.assign(q_rank + kPad, kFill32);
    kv_norm_normalized.assign(l + kPad, kFill32);
    kv_norm_weighted.assign(l + kPad, kFill32);
    q_a_bf16.assign(q_rank + kPad, kFill16);
    qr_bf16.assign(q_rank + kPad, kFill16);
    kv_projected_bf16.assign(l + kPad, kFill16);
    q_bf16.assign(qcount + kPad, kFill16);
    kv_bf16.assign(l + kPad, kFill16);

    projected_q_bf16.assign(qcount + kPad, kFill16);
    projected_kv_bf16.assign(l + kPad, kFill16);
    forward_rope_bits.assign((heads + 1) * core::kRopeDim + kPad, kFill32);
    inverse_rope_bits.assign(heads * core::kRopeDim + kPad, kFill32);
    rotated_q_bf16.assign(qcount + kPad, kFill16);
    rotated_kv_bf16.assign(l + kPad, kFill16);
    kv_codes.assign(l + kPad, kFill8);
    kv_scales.assign(l / 32 + kPad, kFill8);
    work_current_kv_bf16.assign(l + kPad, kFill16);
    window_bf16.assign(window_rows * l + kPad, kFill16);
    indices.assign(slots + kPad, kFillI32);
    const std::size_t slot_count = heads * slots;
    const std::size_t block_count = heads * blocks;
    score_bits.assign(slot_count + kPad, kFill32);
    exp_bits.assign(slot_count + kPad, kFill32);
    weight_bf16.assign(slot_count + kPad, kFill16);
    max_bits.assign(block_count + kPad, kFill32);
    rescale_bits.assign(block_count + kPad, kFill32);
    block_sum_bits.assign(block_count + kPad, kFill32);
    running_sum_bits.assign(block_count + kPad, kFill32);
    numerator_bits.assign(qcount + kPad, kFill32);
    normalized_bits.assign(qcount + kPad, kFill32);
    sink_exp_bits.assign(heads + kPad, kFill32);
    normalizer_bits.assign(heads + kPad, kFill32);
    attention_bf16.assign(qcount + kPad, kFill16);
    inverse_bf16.assign(qcount + kPad, kFill16);

    wo_a_accumulator_bits.assign(m + kPad, kFill32);
    wo_a_bf16.assign(m + kPad, kFill16);
    wo_b_input_codes.assign(m + kPad, kFill8);
    wo_b_input_scales.assign(m / 32 + kPad, kFill8);
    wo_b_result_bf16.assign(d + kPad, kFill16);
    work_hidden_bf16.assign(d + kPad, kFill16);

    hidden_out.assign(d + kPad, kFill16);
    current_kv_out.assign(l + kPad, kFill16);

    t_projected_q_bf16.assign(qcount + kPad, kFill16);
    t_projected_kv_bf16.assign(l + kPad, kFill16);
    t_rotated_q_bf16.assign(qcount + kPad, kFill16);
    t_rotated_kv_bf16.assign(l + kPad, kFill16);
    t_kv_codes.assign(l + kPad, kFill8);
    t_kv_scales.assign(l / 32 + kPad, kFill8);
    t_window_bf16.assign(window_rows * l + kPad, kFill16);
    t_indices.assign(slots + kPad, kFillI32);
    t_attention_bf16.assign(qcount + kPad, kFill16);
    t_inverse_bf16.assign(qcount + kPad, kFill16);
  }

  attn::SwaAttentionParams params() const {
    return {.projection = {{q_rank, d, wq_a_codes, wq_a_scales},
                           {qcount, q_rank, wq_b_codes, wq_b_scales},
                           {head_dim, d, wkv_codes, wkv_scales},
                           q_norm_weight,
                           kv_norm_weight},
            .output_projection = {{groups, o_rank, qcount / groups, wo_a_weight},
                                  {d, m, wo_b_codes, wo_b_scales}},
            .sink = sink};
  }

  attn::SwaAttentionWorkspace workspace() {
    attn::SwaAttentionWorkspace result{};
    result.projection = projection_workspace(false);
    result.projected_q_bf16 = {projected_q_bf16.data(), qcount};
    result.projected_kv_bf16 = {projected_kv_bf16.data(), l};
    result.forward_rope = {.rotated_bits = {forward_rope_bits.data(),
                                            (heads + 1) * core::kRopeDim}};
    result.inverse_rope = {.rotated_bits = {inverse_rope_bits.data(),
                                            heads * core::kRopeDim}};
    result.rotated_q_bf16 = {rotated_q_bf16.data(), qcount};
    result.rotated_kv_bf16 = {rotated_kv_bf16.data(), l};
    result.kv_codes = {kv_codes.data(), l};
    result.kv_scales = {kv_scales.data(), l / 32};
    result.current_kv_bf16 = {work_current_kv_bf16.data(), l};
    result.window_bf16 = {window_bf16.data(), window_rows * l};
    result.indices = {indices.data(), slots};
    result.attention = attention_workspace(false);
    result.attention_bf16 = {attention_bf16.data(), qcount};
    result.inverse_bf16 = {inverse_bf16.data(), qcount};
    result.output_projection = output_projection_workspace(false);
    result.hidden_bf16 = {work_hidden_bf16.data(), d};
    return result;
  }

  attn::SwaAttentionWorkspace workspace_full() {
    attn::SwaAttentionWorkspace result{};
    result.projection = projection_workspace(true);
    result.projected_q_bf16 = projected_q_bf16;
    result.projected_kv_bf16 = projected_kv_bf16;
    result.forward_rope.rotated_bits = forward_rope_bits;
    result.inverse_rope.rotated_bits = inverse_rope_bits;
    result.rotated_q_bf16 = rotated_q_bf16;
    result.rotated_kv_bf16 = rotated_kv_bf16;
    result.kv_codes = kv_codes;
    result.kv_scales = kv_scales;
    result.current_kv_bf16 = work_current_kv_bf16;
    result.window_bf16 = window_bf16;
    result.indices = indices;
    result.attention = attention_workspace(true);
    result.attention_bf16 = attention_bf16;
    result.inverse_bf16 = inverse_bf16;
    result.output_projection = output_projection_workspace(true);
    result.hidden_bf16 = work_hidden_bf16;
    return result;
  }

  template <class Trace>
  Trace trace() {
    return Trace{.projected_q_bf16 = {t_projected_q_bf16.data(), qcount},
                 .projected_kv_bf16 = {t_projected_kv_bf16.data(), l},
                 .rotated_q_bf16 = {t_rotated_q_bf16.data(), qcount},
                 .rotated_kv_bf16 = {t_rotated_kv_bf16.data(), l},
                 .kv_codes = {t_kv_codes.data(), l},
                 .kv_scales = {t_kv_scales.data(), l / 32},
                 .window_bf16 = {t_window_bf16.data(), window_rows * l},
                 .indices = {t_indices.data(), slots},
                 .attention_bf16 = {t_attention_bf16.data(), qcount},
                 .inverse_bf16 = {t_inverse_bf16.data(), qcount}};
  }

  template <class Trace>
  Trace trace_full() {
    return Trace{.projected_q_bf16 = t_projected_q_bf16,
                 .projected_kv_bf16 = t_projected_kv_bf16,
                 .rotated_q_bf16 = t_rotated_q_bf16,
                 .rotated_kv_bf16 = t_rotated_kv_bf16,
                 .kv_codes = t_kv_codes,
                 .kv_scales = t_kv_scales,
                 .window_bf16 = t_window_bf16,
                 .indices = t_indices,
                 .attention_bf16 = t_attention_bf16,
                 .inverse_bf16 = t_inverse_bf16};
  }

  template <class Shape>
  Shape shape() const {
    return {d, q_rank, heads, head_dim, groups, o_rank};
  }

  std::span<std::uint16_t> hidden_prefix() { return {hidden_out.data(), d}; }
  std::span<std::uint16_t> current_prefix() { return {current_kv_out.data(), l}; }
  std::span<const std::uint16_t> hidden_prefix() const {
    return {hidden_out.data(), d};
  }
  std::span<const std::uint16_t> current_prefix() const {
    return {current_kv_out.data(), l};
  }
  std::span<std::uint16_t> hidden_span() { return hidden_out; }
  std::span<std::uint16_t> current_span() { return current_kv_out; }
  std::span<const std::uint16_t> hidden_span() const { return hidden_out; }
  std::span<const std::uint16_t> current_span() const { return current_kv_out; }
  std::span<const std::uint16_t> input_span() const { return input; }
  std::span<const std::uint16_t> history_span() const { return history; }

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
    fill8(q_a_codes); fill8(q_a_scales); fill8(q_b_codes); fill8(q_b_scales);
    fill8(kv_linear_codes); fill8(kv_linear_scales);
    fill32(q_norm_normalized); fill32(q_norm_weighted);
    fill32(kv_norm_normalized); fill32(kv_norm_weighted);
    fill16(q_a_bf16); fill16(qr_bf16); fill16(kv_projected_bf16);
    fill16(q_bf16); fill16(kv_bf16);
    fill16(projected_q_bf16); fill16(projected_kv_bf16);
    fill32(forward_rope_bits); fill32(inverse_rope_bits);
    fill16(rotated_q_bf16); fill16(rotated_kv_bf16);
    fill8(kv_codes); fill8(kv_scales);
    fill16(work_current_kv_bf16); fill16(window_bf16);
    std::fill(indices.begin(), indices.end(), kFillI32);
    fill32(score_bits); fill32(exp_bits); fill16(weight_bf16);
    fill32(max_bits); fill32(rescale_bits); fill32(block_sum_bits);
    fill32(running_sum_bits); fill32(numerator_bits); fill32(normalized_bits);
    fill32(sink_exp_bits); fill32(normalizer_bits);
    fill16(attention_bf16); fill16(inverse_bf16);
    fill32(wo_a_accumulator_bits); fill16(wo_a_bf16);
    fill8(wo_b_input_codes); fill8(wo_b_input_scales);
    fill16(wo_b_result_bf16); fill16(work_hidden_bf16);
    fill16(hidden_out); fill16(current_kv_out);
    fill16(t_projected_q_bf16); fill16(t_projected_kv_bf16);
    fill16(t_rotated_q_bf16); fill16(t_rotated_kv_bf16);
    fill8(t_kv_codes); fill8(t_kv_scales); fill16(t_window_bf16);
    std::fill(t_indices.begin(), t_indices.end(), kFillI32);
    fill16(t_attention_bf16); fill16(t_inverse_bf16);
  }

  // Zero every weight payload while keeping real dimensions and non-identity
  // norms. The public full-model consumer uses this to exercise the complete
  // model-sized path once without spending time on dense random weights.
  void make_zero_weights() {
    std::fill(wq_a_codes.begin(), wq_a_codes.end(), 0);
    std::fill(wq_a_scales.begin(), wq_a_scales.end(), 0x7F);
    std::fill(wq_b_codes.begin(), wq_b_codes.end(), 0);
    std::fill(wq_b_scales.begin(), wq_b_scales.end(), 0x7F);
    std::fill(wkv_codes.begin(), wkv_codes.end(), 0);
    std::fill(wkv_scales.begin(), wkv_scales.end(), 0x7F);
    std::fill(wo_a_weight.begin(), wo_a_weight.end(), 0);
    std::fill(wo_b_codes.begin(), wo_b_codes.end(), 0);
    std::fill(wo_b_scales.begin(), wo_b_scales.end(), 0x7F);
  }

  void make_public_probe() { make_zero_weights(); }

  // The nested output-projection result and the top-level hidden buffer are
  // distinct roles and must not alias.
  void make_writeback_materials() {
    std::fill(input.begin(), input.end(), 0);
    input[0] = 0x3F80u;
    std::fill(wkv_codes.begin(), wkv_codes.end(), 0);
    std::fill(wkv_scales.begin(), wkv_scales.end(), 0x7F);
    wkv_codes[0] = 0x38u;
    std::fill(kv_norm_weight.begin(), kv_norm_weight.end(), 0x3F80u);
  }

  // One factor above the successful write-back baseline: the first norm
  // weight scales channel zero to the max finite BF16 at the fixed 512-wide
  // head, and the real quantize/dequantize round trip lands on BF16 Inf.
  void make_writeback_overflow() {
    make_writeback_materials();
    kv_norm_weight[0] = 0x7D34u;
  }

  template <class T>
  static bool tail_is(const std::vector<T>& values, std::size_t prefix, T fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                       values.end(),
                       [fill](T value) { return value == fill; });
  }

  template <class T>
  static bool prefix_equal(const std::vector<T>& left, const std::vector<T>& right,
                           std::size_t count) {
    return std::equal(left.begin(),
                      left.begin() + static_cast<std::ptrdiff_t>(count),
                      right.begin());
  }

  bool readonly_equal(const Fixture& other) const {
    return d == other.d && q_rank == other.q_rank && heads == other.heads &&
           head_dim == other.head_dim && groups == other.groups &&
           o_rank == other.o_rank && position == other.position &&
           input == other.input && history == other.history &&
           q_norm_weight == other.q_norm_weight &&
           kv_norm_weight == other.kv_norm_weight && sink == other.sink &&
           wq_a_codes == other.wq_a_codes && wq_a_scales == other.wq_a_scales &&
           wq_b_codes == other.wq_b_codes && wq_b_scales == other.wq_b_scales &&
           wkv_codes == other.wkv_codes && wkv_scales == other.wkv_scales &&
           wo_a_weight == other.wo_a_weight && wo_b_codes == other.wo_b_codes &&
           wo_b_scales == other.wo_b_scales;
  }

  bool workspace_equal(const Fixture& other) const {
    return q_a_codes == other.q_a_codes && q_a_scales == other.q_a_scales &&
           q_b_codes == other.q_b_codes && q_b_scales == other.q_b_scales &&
           kv_linear_codes == other.kv_linear_codes &&
           kv_linear_scales == other.kv_linear_scales &&
           q_norm_normalized == other.q_norm_normalized &&
           q_norm_weighted == other.q_norm_weighted &&
           kv_norm_normalized == other.kv_norm_normalized &&
           kv_norm_weighted == other.kv_norm_weighted &&
           q_a_bf16 == other.q_a_bf16 && qr_bf16 == other.qr_bf16 &&
           kv_projected_bf16 == other.kv_projected_bf16 &&
           q_bf16 == other.q_bf16 && kv_bf16 == other.kv_bf16 &&
           projected_q_bf16 == other.projected_q_bf16 &&
           projected_kv_bf16 == other.projected_kv_bf16 &&
           forward_rope_bits == other.forward_rope_bits &&
           inverse_rope_bits == other.inverse_rope_bits &&
           rotated_q_bf16 == other.rotated_q_bf16 &&
           rotated_kv_bf16 == other.rotated_kv_bf16 &&
           kv_codes == other.kv_codes && kv_scales == other.kv_scales &&
           work_current_kv_bf16 == other.work_current_kv_bf16 &&
           window_bf16 == other.window_bf16 && indices == other.indices &&
           score_bits == other.score_bits && exp_bits == other.exp_bits &&
           max_bits == other.max_bits && rescale_bits == other.rescale_bits &&
           block_sum_bits == other.block_sum_bits &&
           running_sum_bits == other.running_sum_bits &&
           numerator_bits == other.numerator_bits &&
           normalized_bits == other.normalized_bits &&
           sink_exp_bits == other.sink_exp_bits &&
           normalizer_bits == other.normalizer_bits &&
           weight_bf16 == other.weight_bf16 &&
           attention_bf16 == other.attention_bf16 &&
           inverse_bf16 == other.inverse_bf16 &&
           wo_a_accumulator_bits == other.wo_a_accumulator_bits &&
           wo_a_bf16 == other.wo_a_bf16 &&
           wo_b_input_codes == other.wo_b_input_codes &&
           wo_b_input_scales == other.wo_b_input_scales &&
           wo_b_result_bf16 == other.wo_b_result_bf16 &&
           work_hidden_bf16 == other.work_hidden_bf16;
  }

  bool formal_equal(const Fixture& other) const {
    return hidden_out == other.hidden_out &&
           current_kv_out == other.current_kv_out &&
           t_projected_q_bf16 == other.t_projected_q_bf16 &&
           t_projected_kv_bf16 == other.t_projected_kv_bf16 &&
           t_rotated_q_bf16 == other.t_rotated_q_bf16 &&
           t_rotated_kv_bf16 == other.t_rotated_kv_bf16 &&
           t_kv_codes == other.t_kv_codes &&
           t_kv_scales == other.t_kv_scales &&
           t_window_bf16 == other.t_window_bf16 &&
           t_indices == other.t_indices &&
           t_attention_bf16 == other.t_attention_bf16 &&
           t_inverse_bf16 == other.t_inverse_bf16;
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) && formal_equal(other);
  }

  bool tails_intact() const {
    return tail_is(q_a_codes, d, kFill8) &&
           tail_is(q_a_scales, d / 32, kFill8) &&
           tail_is(q_b_codes, q_rank, kFill8) &&
           tail_is(q_b_scales, q_rank / 32, kFill8) &&
           tail_is(kv_linear_codes, d, kFill8) &&
           tail_is(kv_linear_scales, d / 32, kFill8) &&
           tail_is(q_norm_normalized, q_rank, kFill32) &&
           tail_is(q_norm_weighted, q_rank, kFill32) &&
           tail_is(kv_norm_normalized, l, kFill32) &&
           tail_is(kv_norm_weighted, l, kFill32) &&
           tail_is(q_a_bf16, q_rank, kFill16) &&
           tail_is(qr_bf16, q_rank, kFill16) &&
           tail_is(kv_projected_bf16, l, kFill16) &&
           tail_is(q_bf16, qcount, kFill16) &&
           tail_is(kv_bf16, l, kFill16) &&
           tail_is(projected_q_bf16, qcount, kFill16) &&
           tail_is(projected_kv_bf16, l, kFill16) &&
           tail_is(forward_rope_bits, (heads + 1) * core::kRopeDim, kFill32) &&
           tail_is(inverse_rope_bits, heads * core::kRopeDim, kFill32) &&
           tail_is(rotated_q_bf16, qcount, kFill16) &&
           tail_is(rotated_kv_bf16, l, kFill16) &&
           tail_is(kv_codes, l, kFill8) &&
           tail_is(kv_scales, l / 32, kFill8) &&
           tail_is(work_current_kv_bf16, l, kFill16) &&
           tail_is(window_bf16, window_rows * l, kFill16) &&
           tail_is(indices, slots, kFillI32) &&
           tail_is(score_bits, heads * slots, kFill32) &&
           tail_is(exp_bits, heads * slots, kFill32) &&
           tail_is(weight_bf16, heads * slots, kFill16) &&
           tail_is(max_bits, heads * blocks, kFill32) &&
           tail_is(rescale_bits, heads * blocks, kFill32) &&
           tail_is(block_sum_bits, heads * blocks, kFill32) &&
           tail_is(running_sum_bits, heads * blocks, kFill32) &&
           tail_is(numerator_bits, qcount, kFill32) &&
           tail_is(normalized_bits, qcount, kFill32) &&
           tail_is(sink_exp_bits, heads, kFill32) &&
           tail_is(normalizer_bits, heads, kFill32) &&
           tail_is(attention_bf16, qcount, kFill16) &&
           tail_is(inverse_bf16, qcount, kFill16) &&
           tail_is(wo_a_accumulator_bits, m, kFill32) &&
           tail_is(wo_a_bf16, m, kFill16) &&
           tail_is(wo_b_input_codes, m, kFill8) &&
           tail_is(wo_b_input_scales, m / 32, kFill8) &&
           tail_is(wo_b_result_bf16, d, kFill16) &&
           tail_is(work_hidden_bf16, d, kFill16) &&
           tail_is(hidden_out, d, kFill16) &&
           tail_is(current_kv_out, l, kFill16) &&
           tail_is(t_projected_q_bf16, qcount, kFill16) &&
           tail_is(t_projected_kv_bf16, l, kFill16) &&
           tail_is(t_rotated_q_bf16, qcount, kFill16) &&
           tail_is(t_rotated_kv_bf16, l, kFill16) &&
           tail_is(t_kv_codes, l, kFill8) &&
           tail_is(t_kv_scales, l / 32, kFill8) &&
           tail_is(t_window_bf16, window_rows * l, kFill16) &&
           tail_is(t_indices, slots, kFillI32) &&
           tail_is(t_attention_bf16, qcount, kFill16) &&
           tail_is(t_inverse_bf16, qcount, kFill16);
  }

 private:
  core::AttentionProjectionWorkspace projection_workspace(bool full) {
    const std::size_t dp = full ? d + kPad : d;
    const std::size_t rp = full ? q_rank + kPad : q_rank;
    const std::size_t lp = full ? l + kPad : l;
    const std::size_t qp = full ? qcount + kPad : qcount;
    return {{{q_a_codes.data(), dp}, {q_a_scales.data(), d / 32 + (full ? kPad : 0)}},
            {{q_b_codes.data(), rp}, {q_b_scales.data(), q_rank / 32 + (full ? kPad : 0)}},
            {{kv_linear_codes.data(), dp},
             {kv_linear_scales.data(), d / 32 + (full ? kPad : 0)}},
            {{q_norm_normalized.data(), rp}, {q_norm_weighted.data(), rp}},
            {{kv_norm_normalized.data(), lp}, {kv_norm_weighted.data(), lp}},
            {q_a_bf16.data(), rp},
            {qr_bf16.data(), rp},
            {kv_projected_bf16.data(), lp},
            {q_bf16.data(), qp},
            {kv_bf16.data(), lp}};
  }

  attn::SparseAttentionWorkspace attention_workspace(bool full) {
    const std::size_t pad = full ? kPad : 0;
    return {.score_bits = {score_bits.data(), heads * slots + pad},
            .exp_bits = {exp_bits.data(), heads * slots + pad},
            .weight_bf16 = {weight_bf16.data(), heads * slots + pad},
            .max_bits = {max_bits.data(), heads * blocks + pad},
            .rescale_bits = {rescale_bits.data(), heads * blocks + pad},
            .block_sum_bits = {block_sum_bits.data(), heads * blocks + pad},
            .running_sum_bits = {running_sum_bits.data(), heads * blocks + pad},
            .numerator_bits = {numerator_bits.data(), qcount + pad},
            .normalized_bits = {normalized_bits.data(), qcount + pad},
            .sink_exp_bits = {sink_exp_bits.data(), heads + pad},
            .normalizer_bits = {normalizer_bits.data(), heads + pad}};
  }

  core::AttentionOutputProjectionWorkspace output_projection_workspace(bool full) {
    const std::size_t pad = full ? kPad : 0;
    return {{{wo_a_accumulator_bits.data(), m + pad}},
            {wo_a_bf16.data(), m + pad},
            {{wo_b_input_codes.data(), m + pad},
             {wo_b_input_scales.data(), m / 32 + pad}},
            {wo_b_result_bf16.data(), d + pad}};
  }
};

}  // namespace swa_attention_test
