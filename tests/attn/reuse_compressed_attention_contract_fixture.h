#pragma once

#include "compressed_attention_fixture.h"
#include "df/attn/reuse_compressed_attention.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0054 Reuse contract fixture. It composes the accepted component fixture for
// parameters, nested workspaces and main/local payloads, and owns only the
// Reuse-specific observation, output and selection buffers. The header stays
// public-only so the public consumer can use it without a private include.
namespace reuse_contract_test {

namespace attn = df::attn;

inline constexpr std::size_t kPad = compressed_attention_test::kPad;
inline constexpr std::uint8_t kFill8 = compressed_attention_test::kFill8;
inline constexpr std::uint16_t kFill16 = compressed_attention_test::kFill16;
inline constexpr std::uint32_t kFill32 = compressed_attention_test::kFill32;
inline constexpr std::int32_t kFillI32 = compressed_attention_test::kFillI32;
inline constexpr std::size_t kRatio = 2;
inline constexpr std::size_t kWindow = attn::kCompressedAttentionWindow;
inline constexpr std::size_t kTopk = attn::kCompressedAttentionTopk;

using Shape = compressed_attention_test::Shape;

class Fixture {
 public:
  Shape shape;
  std::uint32_t p;
  std::size_t local_rows, compressed_rows, selected_rows, source_rows, slots,
      candidate_rows, q_count;

  // Parameters and nested workspaces come from the accepted component fixture.
  compressed_attention_test::Fixture base;

  // Reuse history: one exact local window and the exact committed main prefix.
  std::vector<std::uint16_t> swa;
  std::vector<std::uint8_t> main_packed, main_scales;
  std::vector<std::int32_t> selected;

  // Formal outputs.
  std::vector<std::uint16_t> hidden_out, current_kv_out;

  // Observation buffers.
  std::vector<std::uint16_t> t_rotated_q, t_candidates, t_attention, t_inverse;
  std::vector<std::int32_t> t_indices;

  explicit Fixture(Shape shape_ = Shape{32, 32, 1, 64, 1, 32, 1, 64},
                   std::uint32_t p_ = 1)
      : shape(shape_),
        p(p_),
        local_rows(std::min<std::size_t>(p_, kWindow - 1)),
        compressed_rows((static_cast<std::size_t>(p_) + 1) / kRatio),
        selected_rows(std::min(kTopk, compressed_rows)),
        source_rows(local_rows + 1),
        slots((p_ == 0 ? 1 : kWindow) + selected_rows),
        candidate_rows(source_rows + selected_rows),
        q_count(shape_.heads * shape_.head_dim),
        base(shape_.dim, shape_.q_rank, shape_.heads, shape_.head_dim,
             shape_.groups, shape_.o_rank, shape_.index_heads,
             shape_.index_head_dim, p_) {
    swa = base.swa;
    main_packed = base.main_packed;
    main_scales = base.main_scales;
    allocate_observation();
    reset_destinations();
  }

  attn::ReuseCompressedAttentionHistory history() const {
    return {std::span<const std::uint16_t>(swa),
            std::span<const std::uint8_t>(main_packed),
            std::span<const std::uint8_t>(main_scales)};
  }

  attn::CompressedAttentionSelection selection() const {
    return {.position = p,
            .visible_rows = compressed_rows,
            .selected = std::span<const std::int32_t>(selected)};
  }

  attn::ReuseCompressedAttentionParams params() const {
    const auto full = base.params();
    return {.projection = full.projection,
            .output_projection = full.output_projection,
            .sink = full.sink};
  }

  attn::ReuseCompressedAttentionWorkspace workspace() {
    return workspace_from(base.workspace());
  }

  attn::ReuseCompressedAttentionWorkspace workspace_full() {
    return workspace_from(base.workspace_full());
  }

  template <class Trace>
  Trace trace() {
    return Trace{.rotated_q_bf16 = {t_rotated_q.data(), q_count},
                 .candidates_bf16 = {t_candidates.data(),
                                     candidate_rows * shape.head_dim},
                 .indices = {t_indices.data(), slots},
                 .attention_bf16 = {t_attention.data(), q_count},
                 .inverse_bf16 = {t_inverse.data(), q_count}};
  }

  template <class Trace>
  Trace trace_full() {
    return Trace{.rotated_q_bf16 = t_rotated_q,
                 .candidates_bf16 = t_candidates,
                 .indices = t_indices,
                 .attention_bf16 = t_attention,
                 .inverse_bf16 = t_inverse};
  }

  template <class ShapeValue>
  ShapeValue shape_value() const {
    return {shape.dim, shape.q_rank, shape.heads, shape.head_dim,
            shape.groups, shape.o_rank};
  }

  std::span<const std::uint16_t> input_span() const { return base.input; }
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

  // Zero every weight through the accepted fixture; parameters and histories
  // keep their real dimensions.
  void make_public_probe() { base.make_public_probe(); }

  void reset_destinations() {
    base.reset_destinations();
    const auto fill16 = [](std::vector<std::uint16_t>& values) {
      std::fill(values.begin(), values.end(), kFill16);
    };
    fill16(hidden_out);
    fill16(current_kv_out);
    fill16(t_rotated_q);
    fill16(t_candidates);
    fill16(t_attention);
    fill16(t_inverse);
    std::fill(t_indices.begin(), t_indices.end(), kFillI32);
    reset_selection();
  }

  // A structurally valid, strictly ascending selection over visible rows.
  void reset_selection() {
    selected.assign(selected_rows, 0);
    const std::size_t first =
        compressed_rows > selected_rows ? compressed_rows - selected_rows : 0;
    for (std::size_t index = 0; index < selected_rows; ++index)
      selected[index] = static_cast<std::int32_t>(first + index);
  }

  template <class T>
  static bool tail_is(const std::vector<T>& values, std::size_t prefix,
                      T fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                       values.end(),
                       [fill](T value) { return value == fill; });
  }

  bool external_equal(const Fixture& other) const {
    return base.readonly_equal(other.base) && swa == other.swa &&
           main_packed == other.main_packed &&
           main_scales == other.main_scales && selected == other.selected &&
           p == other.p && shape == other.shape;
  }

  bool output_equal(const Fixture& other) const {
    return hidden_out == other.hidden_out &&
           current_kv_out == other.current_kv_out;
  }

  bool trace_equal(const Fixture& other) const {
    return t_rotated_q == other.t_rotated_q &&
           t_candidates == other.t_candidates &&
           t_indices == other.t_indices &&
           t_attention == other.t_attention &&
           t_inverse == other.t_inverse;
  }

  bool workspace_equal(const Fixture& other) const {
    return base.workspace_equal(other.base);
  }

  bool formal_equal(const Fixture& other) const {
    return output_equal(other) && trace_equal(other);
  }

  bool full_equal(const Fixture& other) const {
    return external_equal(other) && workspace_equal(other) &&
           formal_equal(other);
  }

  bool workspace_tails_intact() const {
    return base.tails_intact() && tail_is(hidden_out, shape.dim, kFill16) &&
           tail_is(current_kv_out, shape.head_dim, kFill16) &&
           tail_is(t_rotated_q, q_count, kFill16) &&
           tail_is(t_candidates, candidate_rows * shape.head_dim, kFill16) &&
           tail_is(t_indices, slots, kFillI32) &&
           tail_is(t_attention, q_count, kFill16) &&
           tail_is(t_inverse, q_count, kFill16);
  }

  bool tails_intact() const { return workspace_tails_intact(); }

 private:
  attn::ReuseCompressedAttentionWorkspace workspace_from(
      const attn::CompressedAttentionWorkspace& source) {
    return {.projection = source.projection,
            .projected_q_bf16 = source.projected_q_bf16,
            .projected_kv_bf16 = source.projected_kv_bf16,
            .forward_rope = source.forward_rope,
            .inverse_rope = source.inverse_rope,
            .rotated_q_bf16 = source.rotated_q_bf16,
            .rotated_kv_bf16 = source.rotated_kv_bf16,
            .kv_codes = source.kv_codes,
            .kv_scales = source.kv_scales,
            .current_kv_bf16 = source.current_kv_bf16,
            .candidates_bf16 = source.candidates_bf16,
            .indices = source.indices,
            .attention = source.attention,
            .attention_bf16 = source.attention_bf16,
            .inverse_bf16 = source.inverse_bf16,
            .output_projection = source.output_projection,
            .hidden_bf16 = source.hidden_bf16};
  }

  void allocate_observation() {
    hidden_out.assign(shape.dim + kPad, kFill16);
    current_kv_out.assign(shape.head_dim + kPad, kFill16);
    t_rotated_q.assign(q_count + kPad, kFill16);
    t_candidates.assign(candidate_rows * shape.head_dim + kPad, kFill16);
    t_indices.assign(slots + kPad, kFillI32);
    t_attention.assign(q_count + kPad, kFill16);
    t_inverse.assign(q_count + kPad, kFill16);
  }
};

}  // namespace reuse_contract_test
