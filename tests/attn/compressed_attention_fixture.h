#pragma once

#include "df/attn/compressed_attention.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <xmmintrin.h>

// P0052 shared compressed-attention fixture. This header includes only the
// public production header so the public consumer can reuse it; private shape
// and trace aggregates are supplied through shape_value<>() and trace<>().
// The baseline private shape is 32/32/2/64/2/32/2/64 and the wide private shape
// is 32/32/2/96/2/32/2/96.
namespace compressed_attention_test {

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

class MxcsrRestore {
 public:
  MxcsrRestore() : saved_(_mm_getcsr()) {}
  ~MxcsrRestore() { _mm_setcsr(saved_); }
  MxcsrRestore(const MxcsrRestore&) = delete;
  MxcsrRestore& operator=(const MxcsrRestore&) = delete;

 private:
  unsigned saved_;
};

struct Shape {  std::size_t dim = 32;
  std::size_t q_rank = 32;
  std::size_t heads = 2;
  std::size_t head_dim = 64;
  std::size_t groups = 2;
  std::size_t o_rank = 32;
  std::size_t index_heads = 2;
  std::size_t index_head_dim = 64;

  bool operator==(const Shape&) const = default;
};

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

inline std::vector<std::uint16_t> local_history(std::size_t rows,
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
  std::size_t dim, q_rank, heads, head_dim, groups, o_rank, index_heads,
      index_head_dim;
  std::uint32_t position;
  std::size_t qcount, local_rows, source_rows, compressed_rows, selected_rows,
      candidate_rows, slots, blocks;

  // Borrowed read-only materials.
  std::vector<std::uint16_t> input, swa;
  std::vector<std::uint8_t> main_packed, main_scales;
  std::vector<std::uint8_t> index_packed, index_scales;
  std::vector<std::uint16_t> q_norm_weight, kv_norm_weight;
  std::vector<std::uint32_t> sink;
  std::vector<std::uint8_t> wq_a_codes, wq_a_scales;
  std::vector<std::uint8_t> wq_b_codes, wq_b_scales;
  std::vector<std::uint8_t> wkv_codes, wkv_scales;
  std::vector<std::uint16_t> wo_a_weight;
  std::vector<std::uint8_t> wo_b_codes, wo_b_scales;
  std::vector<std::uint8_t> index_wq_b_codes, index_wq_b_scales;
  std::vector<std::uint16_t> index_weights_proj;

  // Nested projection workspace.
  std::vector<std::uint8_t> q_a_codes, q_a_scales, q_b_codes, q_b_scales;
  std::vector<std::uint8_t> kv_linear_codes, kv_linear_scales;
  std::vector<std::uint32_t> q_norm_normalized, q_norm_weighted;
  std::vector<std::uint32_t> kv_norm_normalized, kv_norm_weighted;
  std::vector<std::uint16_t> q_a_bf16, inner_qr_bf16, kv_projected_bf16;
  std::vector<std::uint16_t> q_bf16, kv_bf16;

  // Top-level composition workspace.
  std::vector<std::uint16_t> qr_bf16, projected_q_bf16, projected_kv_bf16;
  std::vector<std::uint32_t> forward_rope_bits, inverse_rope_bits;
  std::vector<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::vector<std::uint8_t> kv_codes, kv_scales;
  std::vector<std::uint16_t> work_current_kv_bf16;

  // Nested Full indexer workspace.
  std::vector<std::uint8_t> index_q_codes, index_q_scales;
  std::vector<std::uint32_t> index_weights_accumulator;
  std::vector<std::uint32_t> index_q_rope_bits;
  std::vector<std::uint16_t> index_q_projected, index_q_rotated;
  std::vector<std::uint16_t> index_q_reconstructed;
  std::vector<std::uint8_t> index_q_packed, index_q_scales_packed;
  std::vector<std::uint16_t> index_weights_projected, index_weights_scaled;
  std::vector<std::uint16_t> index_k_row, index_score;
  std::vector<std::int32_t> index_selected, work_selected;

  // Sparse attention workspace.
  std::vector<std::uint16_t> candidates_bf16;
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
  std::vector<std::uint16_t> t_qr_bf16, t_projected_q_bf16, t_projected_kv_bf16;
  std::vector<std::uint16_t> t_rotated_q_bf16, t_rotated_kv_bf16;
  std::vector<std::uint8_t> t_kv_codes, t_kv_scales;
  std::vector<std::int32_t> t_selected;
  std::vector<std::uint16_t> t_candidates_bf16;
  std::vector<std::int32_t> t_indices;
  std::vector<std::uint16_t> t_attention_bf16, t_inverse_bf16;

  explicit Fixture(std::size_t dim_ = 32, std::size_t q_rank_ = 32,
                   std::size_t heads_ = 2, std::size_t head_dim_ = 64,
                   std::size_t groups_ = 2, std::size_t o_rank_ = 32,
                   std::size_t index_heads_ = 2,
                   std::size_t index_head_dim_ = 64,
                   std::uint32_t position_ = 3)
      : dim(dim_),
        q_rank(q_rank_),
        heads(heads_),
        head_dim(head_dim_),
        groups(groups_),
        o_rank(o_rank_),
        index_heads(index_heads_),
        index_head_dim(index_head_dim_),
        position(position_),
        qcount(heads_ * head_dim_),
        local_rows(std::min<std::size_t>(position_, attn::kCompressedAttentionWindow - 1)),
        source_rows(local_rows + 1),
        compressed_rows((static_cast<std::size_t>(position_) + 1) / 2),
        selected_rows(std::min(attn::kCompressedAttentionTopk, compressed_rows)),
        candidate_rows(source_rows + selected_rows),
        slots((position_ == 0 ? 1 : attn::kCompressedAttentionWindow) + selected_rows),
        blocks((slots + attn::kAttentionBlock - 1) / attn::kAttentionBlock) {
    input = sequence(dim, kInputAnchors, 0);
    swa = local_history(local_rows, head_dim);
    q_norm_weight = sequence(q_rank, kNormAnchors, 2);
    kv_norm_weight = sequence(head_dim, kNormAnchors, 7);
    sink.resize(heads);
    for (std::size_t head = 0; head < heads; ++head)
      sink[head] = kSinkAnchors[head % kSinkAnchors.size()];

    main_packed.assign(compressed_rows * head_dim / 2, 0);
    main_scales.assign(compressed_rows * head_dim / 16, 0);
    for (std::size_t row = 0; row < compressed_rows; ++row) {
      for (std::size_t byte = 0; byte < head_dim / 2; ++byte)
        main_packed[row * (head_dim / 2) + byte] =
            static_cast<std::uint8_t>(((row * 53 + byte * 29) ^ (byte * 11)) & 0xFF);
      for (std::size_t group = 0; group < head_dim / 16; ++group)
        main_scales[row * (head_dim / 16) + group] =
            static_cast<std::uint8_t>(118 + ((row * 3 + 1) % 5));
    }
    index_packed.assign(compressed_rows * index_head_dim / 2, 0);
    index_scales.assign(compressed_rows * index_head_dim / 32, 0);
    for (std::size_t row = 0; row < compressed_rows; ++row) {
      for (std::size_t byte = 0; byte < index_head_dim / 2; ++byte)
        index_packed[row * (index_head_dim / 2) + byte] =
            static_cast<std::uint8_t>(((row * 37 + byte * 17) ^ (byte * 5)) & 0xFF);
      for (std::size_t group = 0; group < index_head_dim / 32; ++group)
        index_scales[row * (index_head_dim / 32) + group] =
            static_cast<std::uint8_t>(125 + ((row * 3 + 1) % 4));
    }

    fill_matrix(wq_a_codes, wq_a_scales, q_rank, dim, 1);
    fill_matrix(wq_b_codes, wq_b_scales, qcount, q_rank, 2, 0x74u);
    fill_matrix(wkv_codes, wkv_scales, head_dim, dim, 7);
    fill_grouped(wo_a_weight, groups, o_rank, qcount / groups, 2);
    fill_matrix(wo_b_codes, wo_b_scales, dim, groups * o_rank, 3);
    fill_matrix(index_wq_b_codes, index_wq_b_scales,
                index_heads * index_head_dim, q_rank, 11, 0x74u);
    index_weights_proj = sequence(index_heads * dim, kInputAnchors, 3);

    allocate_workspace();
    reset_destinations();
  }

  attn::CompressedAttentionHistory history() const {
    return {swa, main_packed, main_scales, {index_packed, index_scales}};
  }

  attn::CompressedAttentionParams params() const {
    return {.projection = {{q_rank, dim, wq_a_codes, wq_a_scales},
                           {qcount, q_rank, wq_b_codes, wq_b_scales},
                           {head_dim, dim, wkv_codes, wkv_scales},
                           q_norm_weight,
                           kv_norm_weight},
            .indexer = {{index_heads * index_head_dim, q_rank,
                         index_wq_b_codes, index_wq_b_scales},
                        index_weights_proj},
            .output_projection = {{groups, o_rank, qcount / groups, wo_a_weight},
                                  {dim, groups * o_rank, wo_b_codes, wo_b_scales}},
            .sink = sink};
  }

  attn::CompressedAttentionWorkspace workspace() {
    attn::CompressedAttentionWorkspace result{};
    result.projection = projection_workspace(false);
    result.qr_bf16 = {qr_bf16.data(), q_rank};
    result.projected_q_bf16 = {projected_q_bf16.data(), qcount};
    result.projected_kv_bf16 = {projected_kv_bf16.data(), head_dim};
    result.forward_rope = {.rotated_bits = {forward_rope_bits.data(),
                                            (heads + 1) * core::kRopeDim}};
    result.inverse_rope = {.rotated_bits = {inverse_rope_bits.data(),
                                            heads * core::kRopeDim}};
    result.rotated_q_bf16 = {rotated_q_bf16.data(), qcount};
    result.rotated_kv_bf16 = {rotated_kv_bf16.data(), head_dim};
    result.kv_codes = {kv_codes.data(), head_dim};
    result.kv_scales = {kv_scales.data(), head_dim / 32};
    result.current_kv_bf16 = {work_current_kv_bf16.data(), head_dim};
    result.indexer = indexer_workspace(false);
    result.selected = {work_selected.data(), selected_rows};
    result.candidates_bf16 = {candidates_bf16.data(), candidate_rows * head_dim};
    result.indices = {indices.data(), slots};
    result.attention = attention_workspace(false);
    result.attention_bf16 = {attention_bf16.data(), qcount};
    result.inverse_bf16 = {inverse_bf16.data(), qcount};
    result.output_projection = output_projection_workspace(false);
    result.hidden_bf16 = {work_hidden_bf16.data(), dim};
    return result;
  }

  attn::CompressedAttentionWorkspace workspace_full() {
    attn::CompressedAttentionWorkspace result{};
    result.projection = projection_workspace(true);
    result.qr_bf16 = qr_bf16;
    result.projected_q_bf16 = projected_q_bf16;
    result.projected_kv_bf16 = projected_kv_bf16;
    result.forward_rope.rotated_bits = forward_rope_bits;
    result.inverse_rope.rotated_bits = inverse_rope_bits;
    result.rotated_q_bf16 = rotated_q_bf16;
    result.rotated_kv_bf16 = rotated_kv_bf16;
    result.kv_codes = kv_codes;
    result.kv_scales = kv_scales;
    result.current_kv_bf16 = work_current_kv_bf16;
    result.indexer = indexer_workspace(true);
    result.selected = work_selected;
    result.candidates_bf16 = candidates_bf16;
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
    return Trace{.qr_bf16 = {t_qr_bf16.data(), q_rank},
                 .projected_q_bf16 = {t_projected_q_bf16.data(), qcount},
                 .projected_kv_bf16 = {t_projected_kv_bf16.data(), head_dim},
                 .rotated_q_bf16 = {t_rotated_q_bf16.data(), qcount},
                 .rotated_kv_bf16 = {t_rotated_kv_bf16.data(), head_dim},
                 .kv_codes = {t_kv_codes.data(), head_dim},
                 .kv_scales = {t_kv_scales.data(), head_dim / 32},
                 .selected = {t_selected.data(), selected_rows},
                 .candidates_bf16 = {t_candidates_bf16.data(), candidate_rows * head_dim},
                 .indices = {t_indices.data(), slots},
                 .attention_bf16 = {t_attention_bf16.data(), qcount},
                 .inverse_bf16 = {t_inverse_bf16.data(), qcount}};
  }

  template <class Trace>
  Trace trace_full() {
    return Trace{.qr_bf16 = t_qr_bf16,
                 .projected_q_bf16 = t_projected_q_bf16,
                 .projected_kv_bf16 = t_projected_kv_bf16,
                 .rotated_q_bf16 = t_rotated_q_bf16,
                 .rotated_kv_bf16 = t_rotated_kv_bf16,
                 .kv_codes = t_kv_codes,
                 .kv_scales = t_kv_scales,
                 .selected = t_selected,
                 .candidates_bf16 = t_candidates_bf16,
                 .indices = t_indices,
                 .attention_bf16 = t_attention_bf16,
                 .inverse_bf16 = t_inverse_bf16};
  }

  template <class Shape>
  Shape shape_value() const {
    return {dim, q_rank, heads, head_dim, groups, o_rank, index_heads,
            index_head_dim};
  }

  std::span<std::uint16_t> hidden_prefix() { return {hidden_out.data(), dim}; }
  std::span<std::uint16_t> current_prefix() {
    return {current_kv_out.data(), head_dim};
  }
  std::span<const std::uint16_t> hidden_prefix() const {
    return {hidden_out.data(), dim};
  }
  std::span<const std::uint16_t> current_prefix() const {
    return {current_kv_out.data(), head_dim};
  }
  std::span<std::uint16_t> hidden_span() { return hidden_out; }
  std::span<std::uint16_t> current_span() { return current_kv_out; }
  std::span<const std::uint16_t> hidden_span() const { return hidden_out; }
  std::span<const std::uint16_t> current_span() const { return current_kv_out; }
  std::span<const std::uint16_t> input_span() const { return input; }

  // The public full-model consumer zeroes every weight payload while keeping
  // real dimensions, a non-empty two-way history and non-identity norms.
  void make_zero_weights() {
    const auto zero_fp8 = [](std::vector<std::uint8_t>& codes,
                             std::vector<std::uint8_t>& scales) {
      std::fill(codes.begin(), codes.end(), std::uint8_t{0});
      std::fill(scales.begin(), scales.end(), std::uint8_t{0x7F});
    };
    zero_fp8(wq_a_codes, wq_a_scales);
    zero_fp8(wq_b_codes, wq_b_scales);
    zero_fp8(wkv_codes, wkv_scales);
    zero_fp8(wo_b_codes, wo_b_scales);
    zero_fp8(index_wq_b_codes, index_wq_b_scales);
    std::fill(wo_a_weight.begin(), wo_a_weight.end(), std::uint16_t{0});
    std::fill(index_weights_proj.begin(), index_weights_proj.end(),
              std::uint16_t{0});
    std::fill(sink.begin(), sink.end(), std::uint32_t{0});
  }

  void make_public_probe() { make_zero_weights(); }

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
    fill16(q_a_bf16); fill16(inner_qr_bf16); fill16(kv_projected_bf16);
    fill16(q_bf16); fill16(kv_bf16);
    fill16(qr_bf16); fill16(projected_q_bf16); fill16(projected_kv_bf16);
    fill32(forward_rope_bits); fill32(inverse_rope_bits);
    fill16(rotated_q_bf16); fill16(rotated_kv_bf16);
    fill8(kv_codes); fill8(kv_scales); fill16(work_current_kv_bf16);
    fill8(index_q_codes); fill8(index_q_scales);
    fill32(index_weights_accumulator); fill32(index_q_rope_bits);
    fill16(index_q_projected); fill16(index_q_rotated);
    fill16(index_q_reconstructed);
    fill8(index_q_packed); fill8(index_q_scales_packed);
    fill16(index_weights_projected); fill16(index_weights_scaled);
    fill16(index_k_row); fill16(index_score);
    std::fill(index_selected.begin(), index_selected.end(), kFillI32);
    std::fill(work_selected.begin(), work_selected.end(), kFillI32);
    fill16(candidates_bf16);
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
    fill16(t_qr_bf16); fill16(t_projected_q_bf16); fill16(t_projected_kv_bf16);
    fill16(t_rotated_q_bf16); fill16(t_rotated_kv_bf16);
    fill8(t_kv_codes); fill8(t_kv_scales);
    std::fill(t_selected.begin(), t_selected.end(), kFillI32);
    fill16(t_candidates_bf16);
    std::fill(t_indices.begin(), t_indices.end(), kFillI32);
    fill16(t_attention_bf16); fill16(t_inverse_bf16);
  }

  template <class T>
  static bool tail_is(const std::vector<T>& values, std::size_t prefix, T fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                       values.end(),
                       [fill](T value) { return value == fill; });
  }

  bool readonly_equal(const Fixture& other) const {
    return dim == other.dim && q_rank == other.q_rank &&
           heads == other.heads && head_dim == other.head_dim &&
           groups == other.groups && o_rank == other.o_rank &&
           index_heads == other.index_heads &&
           index_head_dim == other.index_head_dim &&
           position == other.position && input == other.input &&
           swa == other.swa && main_packed == other.main_packed &&
           main_scales == other.main_scales &&
           index_packed == other.index_packed &&
           index_scales == other.index_scales &&
           q_norm_weight == other.q_norm_weight &&
           kv_norm_weight == other.kv_norm_weight && sink == other.sink &&
           wq_a_codes == other.wq_a_codes && wq_a_scales == other.wq_a_scales &&
           wq_b_codes == other.wq_b_codes && wq_b_scales == other.wq_b_scales &&
           wkv_codes == other.wkv_codes && wkv_scales == other.wkv_scales &&
           wo_a_weight == other.wo_a_weight && wo_b_codes == other.wo_b_codes &&
           wo_b_scales == other.wo_b_scales &&
           index_wq_b_codes == other.index_wq_b_codes &&
           index_wq_b_scales == other.index_wq_b_scales &&
           index_weights_proj == other.index_weights_proj;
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
           q_a_bf16 == other.q_a_bf16 && inner_qr_bf16 == other.inner_qr_bf16 &&
           kv_projected_bf16 == other.kv_projected_bf16 &&
           q_bf16 == other.q_bf16 && kv_bf16 == other.kv_bf16 &&
           qr_bf16 == other.qr_bf16 &&
           projected_q_bf16 == other.projected_q_bf16 &&
           projected_kv_bf16 == other.projected_kv_bf16 &&
           forward_rope_bits == other.forward_rope_bits &&
           inverse_rope_bits == other.inverse_rope_bits &&
           rotated_q_bf16 == other.rotated_q_bf16 &&
           rotated_kv_bf16 == other.rotated_kv_bf16 &&
           kv_codes == other.kv_codes && kv_scales == other.kv_scales &&
           work_current_kv_bf16 == other.work_current_kv_bf16 &&
           index_q_codes == other.index_q_codes &&
           index_q_scales == other.index_q_scales &&
           index_weights_accumulator == other.index_weights_accumulator &&
           index_q_rope_bits == other.index_q_rope_bits &&
           index_q_projected == other.index_q_projected &&
           index_q_rotated == other.index_q_rotated &&
           index_q_reconstructed == other.index_q_reconstructed &&
           index_q_packed == other.index_q_packed &&
           index_q_scales_packed == other.index_q_scales_packed &&
           index_weights_projected == other.index_weights_projected &&
           index_weights_scaled == other.index_weights_scaled &&
           index_k_row == other.index_k_row && index_score == other.index_score &&
           index_selected == other.index_selected &&
           work_selected == other.work_selected &&
           candidates_bf16 == other.candidates_bf16 &&
           indices == other.indices && score_bits == other.score_bits &&
           exp_bits == other.exp_bits && max_bits == other.max_bits &&
           rescale_bits == other.rescale_bits &&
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

  bool output_equal(const Fixture& other) const {
    return hidden_out == other.hidden_out &&
           current_kv_out == other.current_kv_out;
  }

  bool trace_equal(const Fixture& other) const {
    return t_qr_bf16 == other.t_qr_bf16 &&
           t_projected_q_bf16 == other.t_projected_q_bf16 &&
           t_projected_kv_bf16 == other.t_projected_kv_bf16 &&
           t_rotated_q_bf16 == other.t_rotated_q_bf16 &&
           t_rotated_kv_bf16 == other.t_rotated_kv_bf16 &&
           t_kv_codes == other.t_kv_codes &&
           t_kv_scales == other.t_kv_scales &&
           t_selected == other.t_selected &&
           t_candidates_bf16 == other.t_candidates_bf16 &&
           t_indices == other.t_indices &&
           t_attention_bf16 == other.t_attention_bf16 &&
           t_inverse_bf16 == other.t_inverse_bf16;
  }

  bool formal_equal(const Fixture& other) const {
    return output_equal(other) && trace_equal(other);
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) && formal_equal(other);
  }

  bool tails_intact() const {
    return tail_is(q_a_codes, dim, kFill8) &&
           tail_is(q_a_scales, dim / 32, kFill8) &&
           tail_is(q_b_codes, q_rank, kFill8) &&
           tail_is(q_b_scales, q_rank / 32, kFill8) &&
           tail_is(kv_linear_codes, dim, kFill8) &&
           tail_is(kv_linear_scales, dim / 32, kFill8) &&
           tail_is(q_norm_normalized, q_rank, kFill32) &&
           tail_is(q_norm_weighted, q_rank, kFill32) &&
           tail_is(kv_norm_normalized, head_dim, kFill32) &&
           tail_is(kv_norm_weighted, head_dim, kFill32) &&
           tail_is(q_a_bf16, q_rank, kFill16) &&
           tail_is(inner_qr_bf16, q_rank, kFill16) &&
           tail_is(kv_projected_bf16, head_dim, kFill16) &&
           tail_is(q_bf16, qcount, kFill16) &&
           tail_is(kv_bf16, head_dim, kFill16) &&
           tail_is(qr_bf16, q_rank, kFill16) &&
           tail_is(projected_q_bf16, qcount, kFill16) &&
           tail_is(projected_kv_bf16, head_dim, kFill16) &&
           tail_is(forward_rope_bits, (heads + 1) * core::kRopeDim, kFill32) &&
           tail_is(inverse_rope_bits, heads * core::kRopeDim, kFill32) &&
           tail_is(rotated_q_bf16, qcount, kFill16) &&
           tail_is(rotated_kv_bf16, head_dim, kFill16) &&
           tail_is(kv_codes, head_dim, kFill8) &&
           tail_is(kv_scales, head_dim / 32, kFill8) &&
           tail_is(work_current_kv_bf16, head_dim, kFill16) &&
           tail_is(index_q_codes, compressed_rows ? q_rank : 0, kFill8) &&
           tail_is(index_q_scales, compressed_rows ? q_rank / 32 : 0, kFill8) &&
           tail_is(index_weights_accumulator,
                   compressed_rows ? index_heads : 0, kFill32) &&
           tail_is(index_q_rope_bits, compressed_rows ? core::kRopeDim : 0,
                   kFill32) &&
           tail_is(index_q_projected,
                   compressed_rows ? index_heads * index_head_dim : 0, kFill16) &&
           tail_is(index_q_rotated,
                   compressed_rows ? index_heads * index_head_dim : 0, kFill16) &&
           tail_is(index_q_reconstructed,
                   compressed_rows ? index_heads * index_head_dim : 0, kFill16) &&
           tail_is(index_q_packed,
                   compressed_rows ? index_heads * index_head_dim / 2 : 0,
                   kFill8) &&
           tail_is(index_q_scales_packed,
                   compressed_rows ? index_heads * index_head_dim / 32 : 0,
                   kFill8) &&
           tail_is(index_weights_projected,
                   compressed_rows ? index_heads : 0, kFill16) &&
           tail_is(index_weights_scaled,
                   compressed_rows ? index_heads : 0, kFill16) &&
           tail_is(index_k_row, compressed_rows ? index_head_dim : 0, kFill16) &&
           tail_is(index_score, compressed_rows, kFill16) &&
           tail_is(index_selected, selected_rows, kFillI32) &&
           tail_is(work_selected, selected_rows, kFillI32) &&
           tail_is(candidates_bf16, candidate_rows * head_dim, kFill16) &&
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
           tail_is(wo_a_accumulator_bits, groups * o_rank, kFill32) &&
           tail_is(wo_a_bf16, groups * o_rank, kFill16) &&
           tail_is(wo_b_input_codes, groups * o_rank, kFill8) &&
           tail_is(wo_b_input_scales, groups * o_rank / 32, kFill8) &&
           tail_is(wo_b_result_bf16, dim, kFill16) &&
           tail_is(work_hidden_bf16, dim, kFill16) &&
           tail_is(hidden_out, dim, kFill16) &&
           tail_is(current_kv_out, head_dim, kFill16) &&
           tail_is(t_qr_bf16, q_rank, kFill16) &&
           tail_is(t_projected_q_bf16, qcount, kFill16) &&
           tail_is(t_projected_kv_bf16, head_dim, kFill16) &&
           tail_is(t_rotated_q_bf16, qcount, kFill16) &&
           tail_is(t_rotated_kv_bf16, head_dim, kFill16) &&
           tail_is(t_kv_codes, head_dim, kFill8) &&
           tail_is(t_kv_scales, head_dim / 32, kFill8) &&
           tail_is(t_selected, selected_rows, kFillI32) &&
           tail_is(t_candidates_bf16, candidate_rows * head_dim, kFill16) &&
           tail_is(t_indices, slots, kFillI32) &&
           tail_is(t_attention_bf16, qcount, kFill16) &&
           tail_is(t_inverse_bf16, qcount, kFill16);
  }

 private:
  void allocate_workspace() {
    q_a_codes.assign(dim + kPad, kFill8);
    q_a_scales.assign(dim / 32 + kPad, kFill8);
    q_b_codes.assign(q_rank + kPad, kFill8);
    q_b_scales.assign(q_rank / 32 + kPad, kFill8);
    kv_linear_codes.assign(dim + kPad, kFill8);
    kv_linear_scales.assign(dim / 32 + kPad, kFill8);
    q_norm_normalized.assign(q_rank + kPad, kFill32);
    q_norm_weighted.assign(q_rank + kPad, kFill32);
    kv_norm_normalized.assign(head_dim + kPad, kFill32);
    kv_norm_weighted.assign(head_dim + kPad, kFill32);
    q_a_bf16.assign(q_rank + kPad, kFill16);
    inner_qr_bf16.assign(q_rank + kPad, kFill16);
    kv_projected_bf16.assign(head_dim + kPad, kFill16);
    q_bf16.assign(qcount + kPad, kFill16);
    kv_bf16.assign(head_dim + kPad, kFill16);

    qr_bf16.assign(q_rank + kPad, kFill16);
    projected_q_bf16.assign(qcount + kPad, kFill16);
    projected_kv_bf16.assign(head_dim + kPad, kFill16);
    forward_rope_bits.assign((heads + 1) * core::kRopeDim + kPad, kFill32);
    inverse_rope_bits.assign(heads * core::kRopeDim + kPad, kFill32);
    rotated_q_bf16.assign(qcount + kPad, kFill16);
    rotated_kv_bf16.assign(head_dim + kPad, kFill16);
    kv_codes.assign(head_dim + kPad, kFill8);
    kv_scales.assign(head_dim / 32 + kPad, kFill8);
    work_current_kv_bf16.assign(head_dim + kPad, kFill16);

    const std::size_t index_width = index_heads * index_head_dim;
    index_q_codes.assign(q_rank + kPad, kFill8);
    index_q_scales.assign(q_rank / 32 + kPad, kFill8);
    index_weights_accumulator.assign(index_heads + kPad, kFill32);
    index_q_rope_bits.assign(core::kRopeDim + kPad, kFill32);
    index_q_projected.assign(index_width + kPad, kFill16);
    index_q_rotated.assign(index_width + kPad, kFill16);
    index_q_reconstructed.assign(index_width + kPad, kFill16);
    index_q_packed.assign(index_width / 2 + kPad, kFill8);
    index_q_scales_packed.assign(index_width / 32 + kPad, kFill8);
    index_weights_projected.assign(index_heads + kPad, kFill16);
    index_weights_scaled.assign(index_heads + kPad, kFill16);
    index_k_row.assign(index_head_dim + kPad, kFill16);
    index_score.assign(compressed_rows + kPad, kFill16);
    index_selected.assign(selected_rows + kPad, kFillI32);
    work_selected.assign(selected_rows + kPad, kFillI32);

    candidates_bf16.assign(candidate_rows * head_dim + kPad, kFill16);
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

    const std::size_t middle = groups * o_rank;
    wo_a_accumulator_bits.assign(middle + kPad, kFill32);
    wo_a_bf16.assign(middle + kPad, kFill16);
    wo_b_input_codes.assign(middle + kPad, kFill8);
    wo_b_input_scales.assign(middle / 32 + kPad, kFill8);
    wo_b_result_bf16.assign(dim + kPad, kFill16);
    work_hidden_bf16.assign(dim + kPad, kFill16);

    hidden_out.assign(dim + kPad, kFill16);
    current_kv_out.assign(head_dim + kPad, kFill16);

    t_qr_bf16.assign(q_rank + kPad, kFill16);
    t_projected_q_bf16.assign(qcount + kPad, kFill16);
    t_projected_kv_bf16.assign(head_dim + kPad, kFill16);
    t_rotated_q_bf16.assign(qcount + kPad, kFill16);
    t_rotated_kv_bf16.assign(head_dim + kPad, kFill16);
    t_kv_codes.assign(head_dim + kPad, kFill8);
    t_kv_scales.assign(head_dim / 32 + kPad, kFill8);
    t_selected.assign(selected_rows + kPad, kFillI32);
    t_candidates_bf16.assign(candidate_rows * head_dim + kPad, kFill16);
    t_indices.assign(slots + kPad, kFillI32);
    t_attention_bf16.assign(qcount + kPad, kFill16);
    t_inverse_bf16.assign(qcount + kPad, kFill16);
  }

  core::AttentionProjectionWorkspace projection_workspace(bool full) {
    const std::size_t dp = full ? dim + kPad : dim;
    const std::size_t rp = full ? q_rank + kPad : q_rank;
    const std::size_t lp = full ? head_dim + kPad : head_dim;
    const std::size_t qp = full ? qcount + kPad : qcount;
    return {{{q_a_codes.data(), dp}, {q_a_scales.data(), dim / 32 + (full ? kPad : 0)}},
            {{q_b_codes.data(), rp}, {q_b_scales.data(), q_rank / 32 + (full ? kPad : 0)}},
            {{kv_linear_codes.data(), dp},
             {kv_linear_scales.data(), dim / 32 + (full ? kPad : 0)}},
            {{q_norm_normalized.data(), rp}, {q_norm_weighted.data(), rp}},
            {{kv_norm_normalized.data(), lp}, {kv_norm_weighted.data(), lp}},
            {q_a_bf16.data(), rp},
            {inner_qr_bf16.data(), rp},
            {kv_projected_bf16.data(), lp},
            {q_bf16.data(), qp},
            {kv_bf16.data(), lp}};
  }

  attn::FullIndexerWorkspace indexer_workspace(bool full) {
    const std::size_t pad = full ? kPad : 0;
    const bool active = compressed_rows != 0;
    const std::size_t rp = active ? q_rank + pad : 0;
    const std::size_t index_width = index_heads * index_head_dim;
    const std::size_t wp = active ? index_width + pad : 0;
    attn::FullIndexerWorkspace result{};
    result.q_projection.input_codes = {index_q_codes.data(), rp};
    result.q_projection.input_scales = {
        index_q_scales.data(), active ? q_rank / 32 + pad : 0};
    result.weights_projection.accumulator_bits = {
        index_weights_accumulator.data(), active ? index_heads + pad : 0};
    result.q_rope.rotated_bits = {
        index_q_rope_bits.data(), active ? core::kRopeDim + pad : 0};
    result.q_projected_bf16 = {index_q_projected.data(), wp};
    result.q_rotated_bf16 = {index_q_rotated.data(), wp};
    result.q_reconstructed_bf16 = {index_q_reconstructed.data(), wp};
    result.q_packed = {index_q_packed.data(), active ? index_width / 2 + pad : 0};
    result.q_scales = {
        index_q_scales_packed.data(), active ? index_width / 32 + pad : 0};
    result.weights_projected_bf16 = {
        index_weights_projected.data(), active ? index_heads + pad : 0};
    result.weights_scaled_bf16 = {
        index_weights_scaled.data(), active ? index_heads + pad : 0};
    result.k_row_bf16 = {
        index_k_row.data(), active ? index_head_dim + pad : 0};
    result.score_bf16 = {
        index_score.data(), active ? compressed_rows + pad : 0};
    result.selected = {
        index_selected.data(), active ? selected_rows + pad : 0};
    return result;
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
    const std::size_t middle = groups * o_rank;
    return {{{wo_a_accumulator_bits.data(), middle + pad}},
            {wo_a_bf16.data(), middle + pad},
            {{wo_b_input_codes.data(), middle + pad},
             {wo_b_input_scales.data(), middle / 32 + pad}},
            {wo_b_result_bf16.data(), dim + pad}};
  }
};

}  // namespace compressed_attention_test
