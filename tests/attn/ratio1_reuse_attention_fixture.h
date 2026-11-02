#pragma once

#include "df/attn/ratio1_reuse_attention.h"
#include "df/attn/ratio1_reuse_selection.h"

#include "compressed_attention_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0060 shared ratio-1 Reuse fixture. The header includes only the new public
// Reuse/selections headers plus the accepted compressed-attention component
// fixture used for parameters and nested workspaces. The borrowed ratio-2
// indexer material is never consumed or exposed by the new public descriptors.
// Ratio-1 counts are rebuilt explicitly: N=p+1 main rows, n=min(p,127)+1 local
// sources, M=min(512,N) selected rows, candidate rows n+M and slots
// (p==0?1:128)+M. Every capacity tail carries a sentinel.
namespace ratio1_reuse_test {

namespace attn = df::attn;

inline constexpr std::size_t kPad = compressed_attention_test::kPad;
inline constexpr std::uint8_t kFill8 = compressed_attention_test::kFill8;
inline constexpr std::uint16_t kFill16 = compressed_attention_test::kFill16;
inline constexpr std::uint32_t kFill32 = compressed_attention_test::kFill32;
inline constexpr std::int32_t kFillI32 = compressed_attention_test::kFillI32;
inline constexpr std::size_t kWindow = attn::kRatio1ReuseAttentionWindow;
inline constexpr std::size_t kTopk = attn::kRatio1ReuseAttentionTopk;

static_assert(attn::kRatio1ReuseAttentionWindow == 128);
static_assert(attn::kRatio1ReuseAttentionTopk == 512);

struct Shape {
  std::size_t dim = 32;
  std::size_t q_rank = 32;
  std::size_t heads = 2;
  std::size_t head_dim = 64;
  std::size_t groups = 2;
  std::size_t o_rank = 32;

  bool operator==(const Shape&) const = default;
};

class Fixture {
 public:
  Shape shape;
  std::uint32_t p;
  std::size_t local_rows, rows, source_rows, selected_rows, slots,
      candidate_rows, q_count, middle, blocks;

  std::uint32_t selection_position;
  std::size_t selection_visible, selection_count;

  // Accepted component fixture: parameters and nested workspaces. Ratio-2
  // indexer/candidate payloads stay private and are never consumed.
  compressed_attention_test::Fixture base;

  // Borrowed read-only Reuse material.
  std::vector<std::uint16_t> input, swa;
  std::vector<std::uint8_t> main_packed, main_scales;
  std::vector<std::int32_t> selected;

  // Formal outputs.
  std::vector<std::uint16_t> hidden_out, current_kv_out;

  // Ratio-1 workspace ranges rebuilt with the new candidate/slot counts.
  std::vector<std::uint16_t> candidates_work;
  std::vector<std::int32_t> indices_work;
  std::vector<std::uint32_t> score_bits, exp_bits, max_bits, rescale_bits,
      block_sum_bits, running_sum_bits, numerator_bits, normalized_bits,
      sink_exp_bits, normalizer_bits;
  std::vector<std::uint16_t> weight_bf16;

  // Observation buffers.
  std::vector<std::uint16_t> t_rotated_q, t_candidates, t_attention, t_inverse;
  std::vector<std::int32_t> t_indices;

  explicit Fixture(Shape shape_ = Shape{}, std::uint32_t p_ = 3)
      : shape(shape_),
        p(p_),
        local_rows(std::min<std::size_t>(p_, kWindow - 1)),
        rows(static_cast<std::size_t>(p_) + 1),
        source_rows(local_rows + 1),
        selected_rows(std::min(kTopk, rows)),
        slots((p_ == 0 ? 1 : kWindow) + selected_rows),
        candidate_rows(source_rows + selected_rows),
        q_count(shape_.heads * shape_.head_dim),
        middle(shape_.groups * shape_.o_rank),
        blocks((slots + attn::kAttentionBlock - 1) / attn::kAttentionBlock),
        selection_position(p_),
        selection_visible(rows),
        selection_count(selected_rows),
        base(shape_.dim, shape_.q_rank, shape_.heads, shape_.head_dim,
             shape_.groups, shape_.o_rank, shape_.heads, 64, p_) {
    input = compressed_attention_test::sequence(
        shape.dim, compressed_attention_test::kInputAnchors,
        static_cast<std::size_t>(p) %
            compressed_attention_test::kInputAnchors.size());
    input.resize(shape.dim + kPad, kFill16);

    swa = compressed_attention_test::local_history(local_rows, shape.head_dim);
    swa.resize(local_rows * shape.head_dim + kPad, kFill16);

    main_packed.assign(rows * (shape.head_dim / 2) + kPad, kFill8);
    main_scales.assign(rows * (shape.head_dim / 16) + kPad, kFill8);
    for (std::size_t row = 0; row < rows; ++row) {
      for (std::size_t byte = 0; byte < shape.head_dim / 2; ++byte)
        main_packed[row * (shape.head_dim / 2) + byte] =
            static_cast<std::uint8_t>(
                ((row * 53 + byte * 29) ^ (byte * 11)) & 0xFF);
      for (std::size_t group = 0; group < shape.head_dim / 16; ++group)
        main_scales[row * (shape.head_dim / 16) + group] =
            static_cast<std::uint8_t>(118 + ((row * 3 + 1) % 5));
    }

    selected.assign(selected_rows + kPad, kFillI32);
    allocate_workspace();
    reset_destinations();
  }

  attn::Ratio1ReuseAttentionHistory history() const {
    return {std::span<const std::uint16_t>(swa.data(),
                                           local_rows * shape.head_dim),
            std::span<const std::uint8_t>(main_packed.data(),
                                          rows * (shape.head_dim / 2)),
            std::span<const std::uint8_t>(main_scales.data(),
                                          rows * (shape.head_dim / 16))};
  }

  attn::Ratio1ReuseAttentionHistory history_full() const {
    return {swa, main_packed, main_scales};
  }

  attn::Ratio1ReuseSelection selection() const {
    return {selection_position, selection_visible,
            std::span<const std::int32_t>(selected.data(), selection_count)};
  }

  attn::Ratio1ReuseSelection selection_full() const {
    return {selection_position, selection_visible, selected};
  }

  attn::Ratio1ReuseAttentionParams params() const {
    const auto nested = base.params();
    return {.projection = nested.projection,
            .output_projection = nested.output_projection,
            .sink = nested.sink};
  }

  attn::Ratio1ReuseAttentionWorkspace workspace() {
    return workspace_from(base.workspace(), false);
  }

  attn::Ratio1ReuseAttentionWorkspace workspace_full() {
    return workspace_from(base.workspace_full(), true);
  }

  template <class Trace>
  Trace trace() {
    return {.rotated_q_bf16 = {t_rotated_q.data(), q_count},
            .candidates_bf16 = {t_candidates.data(),
                                candidate_rows * shape.head_dim},
            .indices = {t_indices.data(), slots},
            .attention_bf16 = {t_attention.data(), q_count},
            .inverse_bf16 = {t_inverse.data(), q_count}};
  }

  template <class Trace>
  Trace trace_full() {
    return {.rotated_q_bf16 = t_rotated_q,
            .candidates_bf16 = t_candidates,
            .indices = t_indices,
            .attention_bf16 = t_attention,
            .inverse_bf16 = t_inverse};
  }

  template <class ShapeValue>
  ShapeValue shape_value() const {
    return {shape.dim, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
            shape.o_rank};
  }

  std::span<const std::uint16_t> input_span() const {
    return {input.data(), shape.dim};
  }
  std::span<std::uint16_t> hidden_prefix() {
    return {hidden_out.data(), shape.dim};
  }
  std::span<std::uint16_t> current_prefix() {
    return {current_kv_out.data(), shape.head_dim};
  }
  std::span<const std::uint16_t> hidden_prefix() const {
    return {hidden_out.data(), shape.dim};
  }
  std::span<const std::uint16_t> current_prefix() const {
    return {current_kv_out.data(), shape.head_dim};
  }
  std::span<std::uint16_t> hidden_full() { return hidden_out; }
  std::span<std::uint16_t> current_full() { return current_kv_out; }
  std::span<const std::uint16_t> hidden_span() const { return hidden_out; }
  std::span<const std::uint16_t> current_span() const { return current_kv_out; }
  std::span<std::uint16_t> hidden_span() { return hidden_out; }
  std::span<std::uint16_t> current_span() { return current_kv_out; }

  void make_public_probe() { base.make_public_probe(); }

  void reset_destinations() {
    base.reset_destinations();
    fill16(hidden_out);
    fill16(current_kv_out);
    fill16(candidates_work);
    fill_i32(indices_work);
    fill32(score_bits);
    fill32(exp_bits);
    fill32(max_bits);
    fill32(rescale_bits);
    fill32(block_sum_bits);
    fill32(running_sum_bits);
    fill32(numerator_bits);
    fill32(normalized_bits);
    fill32(sink_exp_bits);
    fill32(normalizer_bits);
    fill16(weight_bf16);
    fill16(t_rotated_q);
    fill16(t_candidates);
    fill16(t_attention);
    fill16(t_inverse);
    fill_i32(t_indices);
    reset_selection();
  }

  void reset_selection() {
    selected.assign(selected_rows + kPad, kFillI32);
    const std::size_t first =
        selection_visible > selection_count ? selection_visible - selection_count
                                            : 0;
    for (std::size_t index = 0; index < selection_count; ++index)
      selected[index] = static_cast<std::int32_t>(first + index);
  }

  template <class T>
  static bool tail_is(const std::vector<T>& values, std::size_t prefix,
                      T fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                       values.end(),
                       [fill](T value) { return value == fill; });
  }

  bool readonly_equal(const Fixture& other) const {
    return shape == other.shape && p == other.p &&
           selection_position == other.selection_position &&
           selection_visible == other.selection_visible &&
           selection_count == other.selection_count && input == other.input &&
           swa == other.swa && main_packed == other.main_packed &&
           main_scales == other.main_scales && selected == other.selected &&
           base.readonly_equal(other.base);
  }

  bool external_equal(const Fixture& other) const {
    return readonly_equal(other);
  }

  bool workspace_equal(const Fixture& other) const {
    return candidates_work == other.candidates_work &&
           indices_work == other.indices_work && score_bits == other.score_bits &&
           exp_bits == other.exp_bits && max_bits == other.max_bits &&
           rescale_bits == other.rescale_bits &&
           block_sum_bits == other.block_sum_bits &&
           running_sum_bits == other.running_sum_bits &&
           numerator_bits == other.numerator_bits &&
           normalized_bits == other.normalized_bits &&
           sink_exp_bits == other.sink_exp_bits &&
           normalizer_bits == other.normalizer_bits &&
           weight_bf16 == other.weight_bf16 &&
           base.workspace_equal(other.base);
  }

  bool output_equal(const Fixture& other) const {
    return hidden_out == other.hidden_out &&
           current_kv_out == other.current_kv_out;
  }

  bool trace_equal(const Fixture& other) const {
    return t_rotated_q == other.t_rotated_q &&
           t_candidates == other.t_candidates && t_indices == other.t_indices &&
           t_attention == other.t_attention && t_inverse == other.t_inverse;
  }

  bool formal_equal(const Fixture& other) const {
    return output_equal(other) && trace_equal(other);
  }

  bool full_equal(const Fixture& other) const {
    return external_equal(other) && workspace_equal(other) &&
           formal_equal(other);
  }

  bool workspace_tails_intact() const {
    return base.tails_intact() &&
           tail_is(candidates_work, candidate_rows * shape.head_dim, kFill16) &&
           tail_is(indices_work, slots, kFillI32) &&
           tail_is(score_bits, shape.heads * slots, kFill32) &&
           tail_is(exp_bits, shape.heads * slots, kFill32) &&
           tail_is(weight_bf16, shape.heads * slots, kFill16) &&
           tail_is(max_bits, shape.heads * blocks, kFill32) &&
           tail_is(rescale_bits, shape.heads * blocks, kFill32) &&
           tail_is(block_sum_bits, shape.heads * blocks, kFill32) &&
           tail_is(running_sum_bits, shape.heads * blocks, kFill32) &&
           tail_is(numerator_bits, q_count, kFill32) &&
           tail_is(normalized_bits, q_count, kFill32) &&
           tail_is(sink_exp_bits, shape.heads, kFill32) &&
           tail_is(normalizer_bits, shape.heads, kFill32) &&
           tail_is(hidden_out, shape.dim, kFill16) &&
           tail_is(current_kv_out, shape.head_dim, kFill16) &&
           tail_is(t_rotated_q, q_count, kFill16) &&
           tail_is(t_candidates, candidate_rows * shape.head_dim, kFill16) &&
           tail_is(t_indices, slots, kFillI32) &&
           tail_is(t_attention, q_count, kFill16) &&
           tail_is(t_inverse, q_count, kFill16);
  }

  bool tails_intact() const {
    return workspace_tails_intact() &&
           tail_is(input, shape.dim, kFill16) &&
           tail_is(swa, local_rows * shape.head_dim, kFill16) &&
           tail_is(main_packed, rows * (shape.head_dim / 2), kFill8) &&
           tail_is(main_scales, rows * (shape.head_dim / 16), kFill8) &&
           tail_is(selected, selection_count, kFillI32);
  }

 private:
  void allocate_workspace() {
    candidates_work.assign(candidate_rows * shape.head_dim + kPad, kFill16);
    indices_work.assign(slots + kPad, kFillI32);
    score_bits.assign(shape.heads * slots + kPad, kFill32);
    exp_bits.assign(shape.heads * slots + kPad, kFill32);
    weight_bf16.assign(shape.heads * slots + kPad, kFill16);
    max_bits.assign(shape.heads * blocks + kPad, kFill32);
    rescale_bits.assign(shape.heads * blocks + kPad, kFill32);
    block_sum_bits.assign(shape.heads * blocks + kPad, kFill32);
    running_sum_bits.assign(shape.heads * blocks + kPad, kFill32);
    numerator_bits.assign(q_count + kPad, kFill32);
    normalized_bits.assign(q_count + kPad, kFill32);
    sink_exp_bits.assign(shape.heads + kPad, kFill32);
    normalizer_bits.assign(shape.heads + kPad, kFill32);
    hidden_out.assign(shape.dim + kPad, kFill16);
    current_kv_out.assign(shape.head_dim + kPad, kFill16);
    t_rotated_q.assign(q_count + kPad, kFill16);
    t_candidates.assign(candidate_rows * shape.head_dim + kPad, kFill16);
    t_indices.assign(slots + kPad, kFillI32);
    t_attention.assign(q_count + kPad, kFill16);
    t_inverse.assign(q_count + kPad, kFill16);
  }

  attn::SparseAttentionWorkspace sparse_workspace(bool full) {
    const std::size_t pad = full ? kPad : 0;
    return {.score_bits = {score_bits.data(), shape.heads * slots + pad},
            .exp_bits = {exp_bits.data(), shape.heads * slots + pad},
            .weight_bf16 = {weight_bf16.data(), shape.heads * slots + pad},
            .max_bits = {max_bits.data(), shape.heads * blocks + pad},
            .rescale_bits = {rescale_bits.data(), shape.heads * blocks + pad},
            .block_sum_bits = {block_sum_bits.data(),
                               shape.heads * blocks + pad},
            .running_sum_bits = {running_sum_bits.data(),
                                 shape.heads * blocks + pad},
            .numerator_bits = {numerator_bits.data(), q_count + pad},
            .normalized_bits = {normalized_bits.data(), q_count + pad},
            .sink_exp_bits = {sink_exp_bits.data(), shape.heads + pad},
            .normalizer_bits = {normalizer_bits.data(), shape.heads + pad}};
  }

  attn::Ratio1ReuseAttentionWorkspace workspace_from(
      const attn::CompressedAttentionWorkspace& nested, bool full) {
    const std::size_t pad = full ? kPad : 0;
    attn::Ratio1ReuseAttentionWorkspace result{};
    result.projection = nested.projection;
    result.projected_q_bf16 = nested.projected_q_bf16;
    result.projected_kv_bf16 = nested.projected_kv_bf16;
    result.forward_rope = nested.forward_rope;
    result.inverse_rope = nested.inverse_rope;
    result.rotated_q_bf16 = nested.rotated_q_bf16;
    result.rotated_kv_bf16 = nested.rotated_kv_bf16;
    result.kv_codes = nested.kv_codes;
    result.kv_scales = nested.kv_scales;
    result.current_kv_bf16 = nested.current_kv_bf16;
    result.candidates_bf16 = {candidates_work.data(),
                              candidate_rows * shape.head_dim + pad};
    result.indices = {indices_work.data(), slots + pad};
    result.attention = sparse_workspace(full);
    result.attention_bf16 = nested.attention_bf16;
    result.inverse_bf16 = nested.inverse_bf16;
    result.output_projection = nested.output_projection;
    result.hidden_bf16 = nested.hidden_bf16;
    return result;
  }

  static void fill16(std::vector<std::uint16_t>& values) {
    std::fill(values.begin(), values.end(), kFill16);
  }
  static void fill32(std::vector<std::uint32_t>& values) {
    std::fill(values.begin(), values.end(), kFill32);
  }
  static void fill_i32(std::vector<std::int32_t>& values) {
    std::fill(values.begin(), values.end(), kFillI32);
  }
};

}  // namespace ratio1_reuse_test
