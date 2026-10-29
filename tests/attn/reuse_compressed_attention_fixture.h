#pragma once

#include "df/attn/compressed_attention_selection.h"
#include "compressed_attention_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0054 shared Reuse fixture. The header includes only public production
// headers plus the accepted compressed-attention component fixture; private
// shape/trace aggregates are supplied through shape_value<>() and trace<>().
// The Reuse layer owns a caller-supplied local window, the exact committed
// shared main prefix and a passive selection descriptor. No indexer material is
// constructed. Capacity rows and padded tails carry sentinels.
namespace reuse_test {

namespace attn = df::attn;

inline constexpr std::size_t kPad = 2;
inline constexpr std::uint8_t kFill8 = 0xA5u;
inline constexpr std::uint16_t kFill16 = 0xA5A5u;
inline constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;
inline constexpr std::int32_t kFillI32 =
    static_cast<std::int32_t>(0x5A5A5A5Au);

struct Shape {
  std::size_t dim = 32;
  std::size_t q_rank = 32;
  std::size_t heads = 1;
  std::size_t head_dim = 64;
  std::size_t groups = 1;
  std::size_t o_rank = 32;

  bool operator==(const Shape&) const = default;
};

class Fixture {
 public:
  Shape shape;
  std::uint32_t p;
  std::size_t history_capacity_rows;
  std::size_t capacity_rows;
  std::size_t history_rows, next_rows;
  std::size_t local_rows_before, selected_rows;

  // Accepted component fixture: parameters, nested workspaces and trace
  // observation buffers. Its unused Full indexer material is never consumed.
  compressed_attention_test::Fixture attention;

  // Borrowed read-only Reuse material. capacity_rows covers the padded history
  // storage; only history_rows are logically visible.
  std::vector<std::uint16_t> input;
  std::vector<std::uint16_t> swa;
  std::vector<std::uint8_t> main_packed, main_scales;
  std::vector<std::int32_t> selected;

  std::uint32_t selection_position;
  std::size_t selection_visible;
  std::size_t selection_count;

  // Formal outputs and observation are owned by the component fixture:
  // attention.hidden_out/current_kv_out and attention.t_* buffers.

  explicit Fixture(Shape shape_ = Shape{}, std::uint32_t p_ = 3,
                   std::size_t history_capacity_rows_ = 0)
      : shape(shape_),
        p(p_),
        history_capacity_rows(history_capacity_rows_),
        capacity_rows(history_capacity_rows_ == 0
                          ? (static_cast<std::size_t>(p_) + 1) / 2
                          : history_capacity_rows_),
        history_rows((static_cast<std::size_t>(p_) + 1) / 2),
        next_rows((static_cast<std::size_t>(p_) + 1) / 2),
        local_rows_before(
            std::min<std::size_t>(p_, attn::kCompressedAttentionWindow - 1)),
        selected_rows(std::min(attn::kCompressedAttentionTopk, next_rows)),
        attention(shape_.dim, shape_.q_rank, shape_.heads, shape_.head_dim,
                  shape_.groups, shape_.o_rank, 1, 64, p_),
        selection_position(p_),
        selection_visible(next_rows),
        selection_count(selected_rows) {
    const std::size_t head_dim = shape.head_dim;

    input = compressed_attention_test::sequence(
        shape.dim, compressed_attention_test::kInputAnchors,
        static_cast<std::size_t>(p) %
            compressed_attention_test::kInputAnchors.size());
    input.resize(shape.dim + kPad, kFill16);

    main_packed.assign(capacity_rows * (head_dim / 2) + kPad, kFill8);
    main_scales.assign(capacity_rows * (head_dim / 16) + kPad, kFill8);
    const std::size_t valid_rows = std::min(history_rows, capacity_rows);
    for (std::size_t row = 0; row < valid_rows; ++row) {
      for (std::size_t byte = 0; byte < head_dim / 2; ++byte)
        main_packed[row * (head_dim / 2) + byte] =
            static_cast<std::uint8_t>(
                ((row * 53 + byte * 29) ^ (byte * 11)) & 0xFF);
      for (std::size_t group = 0; group < head_dim / 16; ++group)
        main_scales[row * (head_dim / 16) + group] =
            static_cast<std::uint8_t>(118 + ((row * 3 + 1) % 5));
    }

    swa = compressed_attention_test::local_history(local_rows_before, head_dim);
    swa.resize(local_rows_before * head_dim + kPad, kFill16);

    selected.resize(selected_rows + kPad, kFillI32);
    if (next_rows <= attn::kCompressedAttentionTopk) {
      for (std::size_t slot = 0; slot < selected_rows; ++slot)
        selected[slot] = static_cast<std::int32_t>(slot);
    } else {
      for (std::size_t slot = 0; slot < selected_rows; ++slot)
        selected[slot] = static_cast<std::int32_t>(
            next_rows - selected_rows + slot);
    }
  }

  attn::ReuseCompressedAttentionHistory history() const {
    const std::size_t rows = std::min(history_rows, capacity_rows);
    return {
        std::span<const std::uint16_t>(swa.data(),
                                       local_rows_before * shape.head_dim),
        std::span<const std::uint8_t>(main_packed.data(),
                                      rows * (shape.head_dim / 2)),
        std::span<const std::uint8_t>(main_scales.data(),
                                      rows * (shape.head_dim / 16)),
    };
  }

  attn::ReuseCompressedAttentionHistory history_full() const {
    return {swa, main_packed, main_scales};
  }

  attn::CompressedAttentionSelection selection() const {
    return {selection_position, selection_visible,
            std::span<const std::int32_t>(selected.data(), selection_count)};
  }

  attn::ReuseCompressedAttentionParams params() const {
    const auto nested = attention.params();
    return {.projection = nested.projection,
            .output_projection = nested.output_projection,
            .sink = nested.sink};
  }

  attn::ReuseCompressedAttentionWorkspace workspace() {
    const auto nested = attention.workspace();
    attn::ReuseCompressedAttentionWorkspace result{};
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
    result.candidates_bf16 = nested.candidates_bf16;
    result.indices = nested.indices;
    result.attention = nested.attention;
    result.attention_bf16 = nested.attention_bf16;
    result.inverse_bf16 = nested.inverse_bf16;
    result.output_projection = nested.output_projection;
    result.hidden_bf16 = nested.hidden_bf16;
    return result;
  }

  attn::ReuseCompressedAttentionWorkspace workspace_full() {
    const auto nested = attention.workspace_full();
    attn::ReuseCompressedAttentionWorkspace result{};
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
    result.candidates_bf16 = nested.candidates_bf16;
    result.indices = nested.indices;
    result.attention = nested.attention;
    result.attention_bf16 = nested.attention_bf16;
    result.inverse_bf16 = nested.inverse_bf16;
    result.output_projection = nested.output_projection;
    result.hidden_bf16 = nested.hidden_bf16;
    return result;
  }

  template <class Trace>
  Trace trace() {
    return {.rotated_q_bf16 = {attention.t_rotated_q_bf16.data(),
                               shape.heads * shape.head_dim},
            .candidates_bf16 = {attention.t_candidates_bf16.data(),
                                attention.candidate_rows * shape.head_dim},
            .indices = {attention.t_indices.data(), attention.slots},
            .attention_bf16 = {attention.t_attention_bf16.data(),
                               shape.heads * shape.head_dim},
            .inverse_bf16 = {attention.t_inverse_bf16.data(),
                             shape.heads * shape.head_dim}};
  }

  template <class Trace>
  Trace trace_full() {
    return {.rotated_q_bf16 = attention.t_rotated_q_bf16,
            .candidates_bf16 = attention.t_candidates_bf16,
            .indices = attention.t_indices,
            .attention_bf16 = attention.t_attention_bf16,
            .inverse_bf16 = attention.t_inverse_bf16};
  }

  template <class ShapeValue>
  ShapeValue shape_value() const {
    return {shape.dim, shape.q_rank, shape.heads, shape.head_dim,
            shape.groups, shape.o_rank};
  }

  std::span<const std::uint16_t> input_span() const {
    return {input.data(), shape.dim};
  }
  std::span<std::uint16_t> hidden_prefix() {
    return {attention.hidden_out.data(), shape.dim};
  }
  std::span<std::uint16_t> current_prefix() {
    return {attention.current_kv_out.data(), shape.head_dim};
  }
  std::span<const std::uint16_t> hidden_prefix() const {
    return {attention.hidden_out.data(), shape.dim};
  }
  std::span<const std::uint16_t> current_prefix() const {
    return {attention.current_kv_out.data(), shape.head_dim};
  }
  std::span<std::uint16_t> hidden_span() { return attention.hidden_out; }
  std::span<std::uint16_t> current_span() { return attention.current_kv_out; }
  std::span<const std::uint16_t> hidden_span() const {
    return attention.hidden_out;
  }
  std::span<const std::uint16_t> current_span() const {
    return attention.current_kv_out;
  }

  void reset_destinations() { attention.reset_destinations(); }

  bool external_equal(const Fixture& other) const {
    return shape == other.shape && p == other.p &&
           history_capacity_rows == other.history_capacity_rows &&
           input == other.input && swa == other.swa &&
           main_packed == other.main_packed &&
           main_scales == other.main_scales &&
           selected == other.selected &&
           selection_position == other.selection_position &&
           selection_visible == other.selection_visible &&
           selection_count == other.selection_count &&
           attention.readonly_equal(other.attention);
  }

  bool workspace_equal(const Fixture& other) const {
    return attention.workspace_equal(other.attention);
  }

  bool output_equal(const Fixture& other) const {
    return attention.output_equal(other.attention);
  }

  bool trace_equal(const Fixture& other) const {
    return attention.t_rotated_q_bf16 == other.attention.t_rotated_q_bf16 &&
           attention.t_candidates_bf16 == other.attention.t_candidates_bf16 &&
           attention.t_indices == other.attention.t_indices &&
           attention.t_attention_bf16 == other.attention.t_attention_bf16 &&
           attention.t_inverse_bf16 == other.attention.t_inverse_bf16;
  }

  bool formal_equal(const Fixture& other) const {
    return output_equal(other) && trace_equal(other);
  }

  bool work_tails_intact() const { return attention.tails_intact(); }

  bool tails_intact() const {
    return attention.tails_intact() &&
           tail_is(input, shape.dim, kFill16) &&
           tail_is(swa, local_rows_before * shape.head_dim, kFill16) &&
           tail_is(main_packed, history_rows * (shape.head_dim / 2), kFill8) &&
           tail_is(main_scales, history_rows * (shape.head_dim / 16), kFill8) &&
           tail_is(selected, selection_count, kFillI32);
  }

  template <class T>
  static bool tail_is(const std::vector<T>& values, std::size_t prefix,
                      T fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                       values.end(),
                       [fill](T value) { return value == fill; });
  }
};

}  // namespace reuse_test
