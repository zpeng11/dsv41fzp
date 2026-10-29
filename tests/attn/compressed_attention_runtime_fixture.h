#pragma once

#include "df/attn/compressed_attention_runtime.h"
#include "compressed_attention_fixture.h"
#include "compressed_kv_fixture.h"
#include "compressor_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0053 shared runtime fixture. This header depends on public production
// headers plus the accepted component fixtures, never on a private executor
// header. The state history has exactly p/2 committed rows; every unused
// capacity row and every padded tail carries a sentinel. Compressor,
// compressed-KV and attention materials/workspaces are independent.
namespace runtime_test {

namespace attn = df::attn;

inline constexpr std::size_t kPad = 2;
inline constexpr std::uint8_t kFill8 = 0xA5u;
inline constexpr std::uint16_t kFill16 = 0xA5A5u;
inline constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;
inline constexpr std::int32_t kFillI32 =
    static_cast<std::int32_t>(0x5A5A5A5Au);

using Shape = compressed_attention_test::Shape;

class Fixture {
 public:
  Shape shape;
  std::uint32_t p;
  std::size_t history_capacity_rows;
  std::size_t capacity_rows;
  std::size_t history_rows, next_rows;
  std::size_t local_rows_before, local_rows_after;
  std::size_t selected_rows;

  // Independent component fixtures own the accepted parameters and component
  // workspaces. The runtime fixture owns all cross-step materials below.
  compressed_attention_test::Fixture attention;
  compressor_test::Fixture compressor_work;
  compressed_kv_test::Fixture compressed_kv_work;

  // Borrowed read-only runtime material and the committed state payloads.
  std::vector<std::uint16_t> input;
  std::vector<std::uint32_t> pending_kv, pending_score;
  std::vector<std::uint8_t> main_packed, main_scales;
  std::vector<std::uint8_t> index_packed, index_scales;
  std::vector<std::uint16_t> swa;

  // Runtime staging/workspace, one padded buffer per field.
  std::vector<std::uint32_t> next_pending_kv, next_pending_score;
  std::vector<std::uint16_t> latent;
  std::vector<std::uint8_t> new_main_packed, new_main_scales;
  std::vector<std::uint8_t> new_index_packed, new_index_scales;
  std::vector<std::uint16_t> work_hidden, work_current;

  // Formal outputs.
  std::vector<std::uint16_t> hidden_out, current_kv_out;

  // Observation buffers.
  std::vector<std::uint16_t> t_latent;
  std::vector<std::int32_t> t_selected;

  // The caller-owned state descriptor. Its spans point at this fixture's
  // backing vectors and are rebound by the copy operations below.
  attn::CompressedAttentionRuntimeState state{};

  explicit Fixture(Shape shape_ = Shape{32, 32, 1, 64, 1, 32, 1, 64},
                   std::uint32_t p_ = 1,
                   std::size_t history_capacity_rows_ = 0)
      : shape(shape_),
        p(p_),
        history_capacity_rows(history_capacity_rows_),
        capacity_rows(history_capacity_rows_ == 0
                          ? (static_cast<std::size_t>(p_) + 1) / 2
                          : history_capacity_rows_),
        history_rows(static_cast<std::size_t>(p_) / 2),
        next_rows((static_cast<std::size_t>(p_) + 1) / 2),
        local_rows_before(
            std::min<std::size_t>(p_, attn::kCompressedAttentionWindow - 1)),
        local_rows_after(std::min<std::size_t>(
            static_cast<std::size_t>(p_) + 1,
            attn::kCompressedAttentionWindow - 1)),
        selected_rows(
            std::min(attn::kCompressedAttentionTopk, next_rows)),
        attention(shape_.dim, shape_.q_rank, shape_.heads, shape_.head_dim,
                  shape_.groups, shape_.o_rank, shape_.index_heads,
                  shape_.index_head_dim, p_),
        compressor_work(shape_.dim, shape_.head_dim),
        compressed_kv_work(shape_.head_dim, shape_.index_head_dim) {
    const std::size_t head_dim = shape.head_dim;
    const std::size_t index_dim = shape.index_head_dim;

    input = compressed_attention_test::sequence(
        shape.dim, compressed_attention_test::kInputAnchors,
        static_cast<std::size_t>(p) % compressed_attention_test::kInputAnchors.size());

    pending_kv.assign(head_dim + kPad, 0);
    pending_score.assign(head_dim + kPad, 0);
    if (p % 2 != 0) {
      for (std::size_t index = 0; index < head_dim; ++index) {
        pending_kv[index] = index % 3 == 0
                                ? 0x3F800000u
                                : (index % 3 == 1 ? 0xBF000000u : 0x3F000000u);
        pending_score[index] =
            index % 2 == 0 ? 0x3F800000u : 0xBF000000u;
      }
    }

    main_packed.assign(capacity_rows * (head_dim / 2) + kPad, kFill8);
    main_scales.assign(capacity_rows * (head_dim / 16) + kPad, kFill8);
    index_packed.assign(capacity_rows * (index_dim / 2) + kPad, kFill8);
    index_scales.assign(capacity_rows * (index_dim / 32) + kPad, kFill8);
    const std::size_t valid_rows =
        std::min<std::size_t>(history_rows, capacity_rows);
    for (std::size_t row = 0; row < valid_rows; ++row) {
      for (std::size_t byte = 0; byte < head_dim / 2; ++byte)
        main_packed[row * (head_dim / 2) + byte] =
            static_cast<std::uint8_t>(
                ((row * 53 + byte * 29) ^ (byte * 11)) & 0xFF);
      for (std::size_t group = 0; group < head_dim / 16; ++group)
        main_scales[row * (head_dim / 16) + group] =
            static_cast<std::uint8_t>(118 + ((row * 3 + 1) % 5));
      for (std::size_t byte = 0; byte < index_dim / 2; ++byte)
        index_packed[row * (index_dim / 2) + byte] =
            static_cast<std::uint8_t>(
                ((row * 37 + byte * 17) ^ (byte * 5)) & 0xFF);
      for (std::size_t group = 0; group < index_dim / 32; ++group)
        index_scales[row * (index_dim / 32) + group] =
            static_cast<std::uint8_t>(125 + ((row * 3 + 1) % 4));
    }

    swa.assign(local_rows_after * head_dim + kPad, kFill16);
    const auto history = compressed_attention_test::local_history(
        local_rows_before, head_dim);
    std::copy(history.begin(), history.end(), swa.begin());

    allocate_workspace();
    reset_destinations();
    rebind_state();
  }

  Fixture(const Fixture& other)
      : shape(other.shape),
        p(other.p),
        history_capacity_rows(other.history_capacity_rows),
        capacity_rows(other.capacity_rows),
        history_rows(other.history_rows),
        next_rows(other.next_rows),
        local_rows_before(other.local_rows_before),
        local_rows_after(other.local_rows_after),
        selected_rows(other.selected_rows),
        attention(other.attention),
        compressor_work(other.compressor_work),
        compressed_kv_work(other.compressed_kv_work),
        input(other.input),
        pending_kv(other.pending_kv),
        pending_score(other.pending_score),
        main_packed(other.main_packed),
        main_scales(other.main_scales),
        index_packed(other.index_packed),
        index_scales(other.index_scales),
        swa(other.swa),
        next_pending_kv(other.next_pending_kv),
        next_pending_score(other.next_pending_score),
        latent(other.latent),
        new_main_packed(other.new_main_packed),
        new_main_scales(other.new_main_scales),
        new_index_packed(other.new_index_packed),
        new_index_scales(other.new_index_scales),
        work_hidden(other.work_hidden),
        work_current(other.work_current),
        hidden_out(other.hidden_out),
        current_kv_out(other.current_kv_out),
        t_latent(other.t_latent),
        t_selected(other.t_selected) {
    rebind_state();
    state.next_position = other.state.next_position;
  }

  Fixture& operator=(const Fixture& other) {
    if (this == &other) return *this;
    shape = other.shape;
    p = other.p;
    history_capacity_rows = other.history_capacity_rows;
    capacity_rows = other.capacity_rows;
    history_rows = other.history_rows;
    next_rows = other.next_rows;
    local_rows_before = other.local_rows_before;
    local_rows_after = other.local_rows_after;
    selected_rows = other.selected_rows;
    attention = other.attention;
    compressor_work = other.compressor_work;
    compressed_kv_work = other.compressed_kv_work;
    input = other.input;
    pending_kv = other.pending_kv;
    pending_score = other.pending_score;
    main_packed = other.main_packed;
    main_scales = other.main_scales;
    index_packed = other.index_packed;
    index_scales = other.index_scales;
    swa = other.swa;
    next_pending_kv = other.next_pending_kv;
    next_pending_score = other.next_pending_score;
    latent = other.latent;
    new_main_packed = other.new_main_packed;
    new_main_scales = other.new_main_scales;
    new_index_packed = other.new_index_packed;
    new_index_scales = other.new_index_scales;
    work_hidden = other.work_hidden;
    work_current = other.work_current;
    hidden_out = other.hidden_out;
    current_kv_out = other.current_kv_out;
    t_latent = other.t_latent;
    t_selected = other.t_selected;
    rebind_state();
    state.next_position = other.state.next_position;
    return *this;
  }

  void rebind_state() {
    state.next_position = p;
    state.pending_kv_bits = {pending_kv.data(), shape.head_dim};
    state.pending_score_bits = {pending_score.data(), shape.head_dim};
    state.compressed = {std::span<std::uint8_t>(main_packed),
                        std::span<std::uint8_t>(main_scales),
                        std::span<std::uint8_t>(index_packed),
                        std::span<std::uint8_t>(index_scales)};
    state.swa_bf16 = std::span<std::uint16_t>(swa);
  }

  attn::CompressedAttentionRuntimeParams params() const {
    return {.compressor = compressor_work.params(),
            .compressed_kv = compressed_kv_work.params(),
            .attention = attention.params()};
  }

  attn::CompressedAttentionRuntimeWorkspace workspace() {
    attn::CompressedAttentionRuntimeWorkspace result{};
    result.compressor = compressor_work.workspace();
    result.compressed_kv = compressed_kv_work.workspace();
    result.attention = attention.workspace();
    result.next_pending_kv_bits = {next_pending_kv.data(), shape.head_dim};
    result.next_pending_score_bits = {next_pending_score.data(), shape.head_dim};
    result.latent_bf16 = {latent.data(), shape.head_dim};
    result.new_rows = new_rows_exact();
    result.hidden_bf16 = {work_hidden.data(), shape.dim};
    result.current_kv_bf16 = {work_current.data(), shape.head_dim};
    return result;
  }

  attn::CompressedAttentionRuntimeWorkspace workspace_full() {
    attn::CompressedAttentionRuntimeWorkspace result{};
    result.compressor = compressor_work.workspace_full();
    result.compressed_kv = compressed_kv_work.workspace();
    result.attention = attention.workspace_full();
    result.next_pending_kv_bits = {next_pending_kv.data(),
                                   shape.head_dim + kPad};
    result.next_pending_score_bits = {next_pending_score.data(),
                                      shape.head_dim + kPad};
    result.latent_bf16 = {latent.data(), shape.head_dim + kPad};
    result.new_rows = new_rows_full();
    result.hidden_bf16 = {work_hidden.data(), shape.dim + kPad};
    result.current_kv_bf16 = {work_current.data(), shape.head_dim + kPad};
    return result;
  }

  attn::CompressedKvRows new_rows_exact() {
    return {std::span<std::uint8_t>(new_main_packed).first(shape.head_dim / 2),
            std::span<std::uint8_t>(new_main_scales).first(shape.head_dim / 16),
            std::span<std::uint8_t>(new_index_packed)
                .first(shape.index_head_dim / 2),
            std::span<std::uint8_t>(new_index_scales)
                .first(shape.index_head_dim / 32)};
  }

  attn::CompressedKvRows new_rows_full() {
    return {new_main_packed, new_main_scales, new_index_packed,
            new_index_scales};
  }

  template <class Trace>
  Trace trace() {
    return {.latent_bf16 = {t_latent.data(), shape.head_dim},
            .selected = {t_selected.data(), selected_rows}};
  }

  template <class Trace>
  Trace trace_full() {
    return {.latent_bf16 = {t_latent.data(), shape.head_dim + kPad},
            .selected = {t_selected.data(), selected_rows + kPad}};
  }

  template <class ShapeValue>
  ShapeValue shape_value() const {
    return {shape.dim, shape.q_rank, shape.heads, shape.head_dim,
            shape.groups, shape.o_rank, shape.index_heads,
            shape.index_head_dim};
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

  void reset_destinations() {
    attention.reset_destinations();
    compressor_work.reset_destinations();
    compressed_kv_work.reset_destinations();
    const auto fill16 = [](std::vector<std::uint16_t>& values) {
      std::fill(values.begin(), values.end(), kFill16);
    };
    const auto fill32 = [](std::vector<std::uint32_t>& values) {
      std::fill(values.begin(), values.end(), kFill32);
    };
    const auto fill8 = [](std::vector<std::uint8_t>& values) {
      std::fill(values.begin(), values.end(), kFill8);
    };
    fill32(next_pending_kv);
    fill32(next_pending_score);
    fill16(latent);
    fill8(new_main_packed);
    fill8(new_main_scales);
    fill8(new_index_packed);
    fill8(new_index_scales);
    fill16(work_hidden);
    fill16(work_current);
    fill16(hidden_out);
    fill16(current_kv_out);
    fill16(t_latent);
    std::fill(t_selected.begin(), t_selected.end(), kFillI32);
  }

  template <class T>
  static bool tail_is(const std::vector<T>& values, std::size_t prefix,
                      T fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                       values.end(),
                       [fill](T value) { return value == fill; });
  }

  // Success keeps every external material unchanged; the committed state does
  // change, so use this (not readonly_equal) on a successful call.
  bool external_equal(const Fixture& other) const {
    return shape == other.shape && p == other.p &&
           history_capacity_rows == other.history_capacity_rows &&
           input == other.input && attention.readonly_equal(other.attention) &&
           compressor_work.readonly_equal(other.compressor_work) &&
           compressed_kv_work.readonly_equal(other.compressed_kv_work);
  }

  // Full pre-call snapshot including the state payload; intended for failure
  // atomicity checks. It is expected to differ after a successful step.
  bool readonly_equal(const Fixture& other) const {
    return shape == other.shape && p == other.p &&
           history_capacity_rows == other.history_capacity_rows &&
           input == other.input && pending_kv == other.pending_kv &&
           pending_score == other.pending_score &&
           main_packed == other.main_packed &&
           main_scales == other.main_scales &&
           index_packed == other.index_packed &&
           index_scales == other.index_scales && swa == other.swa;
  }

  bool state_equal(const Fixture& other) const {
    return state.next_position == other.state.next_position &&
           std::equal(state.pending_kv_bits.begin(), state.pending_kv_bits.end(),
                      other.state.pending_kv_bits.begin(),
                      other.state.pending_kv_bits.end()) &&
           std::equal(state.pending_score_bits.begin(),
                      state.pending_score_bits.end(),
                      other.state.pending_score_bits.begin(),
                      other.state.pending_score_bits.end()) &&
           std::equal(state.compressed.main_packed.begin(),
                      state.compressed.main_packed.end(),
                      other.state.compressed.main_packed.begin(),
                      other.state.compressed.main_packed.end()) &&
           std::equal(state.compressed.main_scales.begin(),
                      state.compressed.main_scales.end(),
                      other.state.compressed.main_scales.begin(),
                      other.state.compressed.main_scales.end()) &&
           std::equal(state.compressed.index_packed.begin(),
                      state.compressed.index_packed.end(),
                      other.state.compressed.index_packed.begin(),
                      other.state.compressed.index_packed.end()) &&
           std::equal(state.compressed.index_scales.begin(),
                      state.compressed.index_scales.end(),
                      other.state.compressed.index_scales.begin(),
                      other.state.compressed.index_scales.end()) &&
           std::equal(state.swa_bf16.begin(), state.swa_bf16.end(),
                      other.state.swa_bf16.begin(),
                      other.state.swa_bf16.end());
  }

  bool workspace_equal(const Fixture& other) const {
    return attention.workspace_equal(other.attention) &&
           compressor_work.workspace_equal(other.compressor_work) &&
           compressed_kv_work.workspace_equal(other.compressed_kv_work) &&
           next_pending_kv == other.next_pending_kv &&
           next_pending_score == other.next_pending_score &&
           latent == other.latent &&
           new_main_packed == other.new_main_packed &&
           new_main_scales == other.new_main_scales &&
           new_index_packed == other.new_index_packed &&
           new_index_scales == other.new_index_scales &&
           work_hidden == other.work_hidden &&
           work_current == other.work_current;
  }

  bool output_equal(const Fixture& other) const {
    return hidden_out == other.hidden_out &&
           current_kv_out == other.current_kv_out;
  }

  bool trace_equal(const Fixture& other) const {
    return t_latent == other.t_latent && t_selected == other.t_selected;
  }

  bool formal_equal(const Fixture& other) const {
    return output_equal(other) && trace_equal(other);
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && state_equal(other) &&
           workspace_equal(other) && formal_equal(other);
  }

  // Capacity rows beyond the valid next state plus padded tails must stay
  // untouched. The state's committed prefix is intentionally excluded.
  bool state_tail_intact() const {
    const std::size_t head_dim = shape.head_dim;
    const std::size_t index_dim = shape.index_head_dim;
    return next_rows * (head_dim / 2) <= main_packed.size() &&
           next_rows * (head_dim / 16) <= main_scales.size() &&
           next_rows * (index_dim / 2) <= index_packed.size() &&
           next_rows * (index_dim / 32) <= index_scales.size() &&
           local_rows_after * head_dim <= swa.size() &&
           tail_is(main_packed, next_rows * (head_dim / 2), kFill8) &&
           tail_is(main_scales, next_rows * (head_dim / 16), kFill8) &&
           tail_is(index_packed, next_rows * (index_dim / 2), kFill8) &&
           tail_is(index_scales, next_rows * (index_dim / 32), kFill8) &&
           tail_is(swa, local_rows_after * head_dim, kFill16);
  }

  bool work_tails_intact() const {
    return attention.tails_intact() && compressor_work.tails_intact() &&
           compressed_kv_work.tails_intact() &&
           tail_is(next_pending_kv, shape.head_dim, kFill32) &&
           tail_is(next_pending_score, shape.head_dim, kFill32) &&
           tail_is(latent, shape.head_dim, kFill16) &&
           tail_is(new_main_packed, shape.head_dim / 2, kFill8) &&
           tail_is(new_main_scales, shape.head_dim / 16, kFill8) &&
           tail_is(new_index_packed, shape.index_head_dim / 2, kFill8) &&
           tail_is(new_index_scales, shape.index_head_dim / 32, kFill8) &&
           tail_is(work_hidden, shape.dim, kFill16) &&
           tail_is(work_current, shape.head_dim, kFill16) &&
           tail_is(hidden_out, shape.dim, kFill16) &&
           tail_is(current_kv_out, shape.head_dim, kFill16) &&
           tail_is(t_latent, shape.head_dim, kFill16) &&
           tail_is(t_selected, selected_rows, kFillI32);
  }

  bool tails_intact() const {
    return work_tails_intact() && state_tail_intact() &&
           tail_is(pending_kv, shape.head_dim, 0u) &&
           tail_is(pending_score, shape.head_dim, 0u);
  }

 private:
  void allocate_workspace() {
    next_pending_kv.assign(shape.head_dim + kPad, kFill32);
    next_pending_score.assign(shape.head_dim + kPad, kFill32);
    latent.assign(shape.head_dim + kPad, kFill16);
    new_main_packed.assign(shape.head_dim / 2 + kPad, kFill8);
    new_main_scales.assign(shape.head_dim / 16 + kPad, kFill8);
    new_index_packed.assign(shape.index_head_dim / 2 + kPad, kFill8);
    new_index_scales.assign(shape.index_head_dim / 32 + kPad, kFill8);
    work_hidden.assign(shape.dim + kPad, kFill16);
    work_current.assign(shape.head_dim + kPad, kFill16);
    hidden_out.assign(shape.dim + kPad, kFill16);
    current_kv_out.assign(shape.head_dim + kPad, kFill16);
    t_latent.assign(shape.head_dim + kPad, kFill16);
    t_selected.assign(selected_rows + kPad, kFillI32);
  }
};

}  // namespace runtime_test
