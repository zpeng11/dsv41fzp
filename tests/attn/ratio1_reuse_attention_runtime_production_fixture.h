#pragma once

#include "df/attn/ratio1_reuse_attention_runtime.h"

#include "ratio1_reuse_attention_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

// P0063 caller-owned ratio-1 Reuse state fixture. Material, component
// parameters, workspaces and the two formal outputs come from the accepted
// P0060 Reuse fixture; this header adds only the cross-step window, the
// independent state object and geometry for the current step. Shared mode
// borrows the main rows of that same accepted material.
namespace ratio1_reuse_runtime_test {

namespace attn = df::attn;

using Shape = ratio1_reuse_test::Shape;
using Base = ratio1_reuse_test::Fixture;

inline constexpr std::size_t kPad = ratio1_reuse_test::kPad;
inline constexpr std::uint8_t kFill8 = ratio1_reuse_test::kFill8;
inline constexpr std::uint16_t kFill16 = ratio1_reuse_test::kFill16;
inline constexpr std::uint32_t kFill32 = ratio1_reuse_test::kFill32;
inline constexpr std::int32_t kFillI32 = ratio1_reuse_test::kFillI32;
inline constexpr std::size_t kWindow = attn::kRatio1ReuseAttentionWindow;
inline constexpr std::size_t kTopk = attn::kRatio1ReuseAttentionTopk;
inline constexpr std::uint32_t kAutoPosition =
    std::numeric_limits<std::uint32_t>::max();

class Fixture {
 public:
  Shape shape;
  std::uint32_t p;
  std::size_t capacity_rows;
  std::uint32_t max_position;
  bool shared_zero;

  std::size_t rows = 0, local_rows_before = 0, local_rows_after = 0,
              selected_rows = 0;

  Base base;
  std::vector<std::uint16_t> swa;
  attn::Ratio1ReuseAttentionRuntimeState state{};

  explicit Fixture(Shape shape_ = Shape{}, std::uint32_t p_ = 3,
                   std::size_t capacity_rows_ = 0,
                   std::uint32_t max_position_ = kAutoPosition)
      : shape(shape_),
        p(p_),
        capacity_rows(capacity_rows_),
        max_position(resolve_max(p_, max_position_)),
        shared_zero(false),
        base(shape_, resolve_max(p_, max_position_)) {
    if (capacity_rows == 0)
      capacity_rows = std::min<std::size_t>(
          static_cast<std::size_t>(max_position) + 1, kWindow - 1);
    refresh_geometry();
    allocate_window();
    rebind_state();
    sync_selection();
  }

  Fixture(const Fixture& other)
      : shape(other.shape),
        p(other.p),
        capacity_rows(other.capacity_rows),
        max_position(other.max_position),
        shared_zero(other.shared_zero),
        rows(other.rows),
        local_rows_before(other.local_rows_before),
        local_rows_after(other.local_rows_after),
        selected_rows(other.selected_rows),
        base(other.base),
        swa(other.swa) {
    rebind_state();
    state.next_position = other.state.next_position;
  }

  Fixture& operator=(const Fixture& other) {
    if (this != &other) {
      shape = other.shape;
      p = other.p;
      capacity_rows = other.capacity_rows;
      max_position = other.max_position;
      shared_zero = other.shared_zero;
      rows = other.rows;
      local_rows_before = other.local_rows_before;
      local_rows_after = other.local_rows_after;
      selected_rows = other.selected_rows;
      base = other.base;
      swa = other.swa;
      rebind_state();
      state.next_position = other.state.next_position;
    }
    return *this;
  }

  void refresh_geometry() {
    rows = static_cast<std::size_t>(p) + 1;
    local_rows_before = std::min<std::size_t>(p, kWindow - 1);
    local_rows_after =
        std::min<std::size_t>(static_cast<std::size_t>(p) + 1, kWindow - 1);
    selected_rows = std::min(kTopk, rows);
  }

  void rebind_state() {
    state.next_position = p;
    state.swa_bf16 = {swa.data(), capacity_rows * shape.head_dim};
  }

  // Harness-side selection repair for the current step geometry. The formal
  // selection is a read-only borrow during one call, never part of the state.
  void sync_selection() {
    std::fill(base.selected.begin(), base.selected.end(), kFillI32);
    const std::size_t first = rows > selected_rows ? rows - selected_rows : 0;
    for (std::size_t index = 0; index < selected_rows; ++index)
      base.selected[index] = static_cast<std::int32_t>(first + index);
  }

  void advance() {
    p = state.next_position;
    refresh_geometry();
    rebind_state();
    sync_selection();
  }

  attn::Ratio1ReuseAttentionSharedHistory shared() const {
    const std::size_t L = shape.head_dim;
    return {std::span<const std::uint8_t>(base.main_packed.data(),
                                          rows * (L / 2)),
            std::span<const std::uint8_t>(base.main_scales.data(),
                                          rows * (L / 16))};
  }

  attn::Ratio1ReuseSelection selection() const {
    return {p, rows,
            std::span<const std::int32_t>(base.selected.data(), selected_rows)};
  }

  attn::Ratio1ReuseAttentionParams params() const { return base.params(); }

  attn::Ratio1ReuseAttentionWorkspace workspace() { return base.workspace(); }

  template <class ShapeT>
  ShapeT shape_value() const {
    return base.template shape_value<ShapeT>();
  }

  std::span<const std::uint16_t> input_span() const {
    return base.input_span();
  }
  std::span<std::uint16_t> hidden_full() { return base.hidden_full(); }
  std::span<std::uint16_t> current_full() { return base.current_full(); }
  std::span<std::uint16_t> hidden_prefix() { return base.hidden_prefix(); }
  std::span<std::uint16_t> current_prefix() { return base.current_prefix(); }
  std::span<const std::uint16_t> hidden_prefix() const {
    return base.hidden_prefix();
  }
  std::span<const std::uint16_t> current_prefix() const {
    return base.current_prefix();
  }

  std::span<std::int32_t> selected_span() {
    return {base.selected.data(), selected_rows};
  }
  std::span<std::uint16_t> window_span() {
    return {swa.data(), capacity_rows * shape.head_dim};
  }
  std::span<const std::uint16_t> window_span() const {
    return {swa.data(), capacity_rows * shape.head_dim};
  }

  std::size_t window_used() const {
    return std::min<std::size_t>(state.next_position, kWindow - 1);
  }
  std::size_t old_rows() const { return local_rows_before; }

  void make_public_probe() { base.make_public_probe(); }

  void reset_destinations() {
    base.reset_destinations();
    sync_selection();
  }

  // Production-shape late output-projection overflow: the last row of every
  // wo_a group carries a large finite BF16 value.
  void late_overflow() {
    const std::size_t group_k = shape.heads * shape.head_dim / shape.groups;
    for (std::size_t group = 0; group < shape.groups; ++group) {
      const std::size_t begin =
          (group * shape.o_rank + (shape.o_rank - 1)) * group_k;
      std::fill(base.base.wo_a_weight.begin() +
                    static_cast<std::ptrdiff_t>(begin),
                base.base.wo_a_weight.begin() +
                    static_cast<std::ptrdiff_t>(begin + group_k),
                std::uint16_t{0x7F7F});
    }
  }

  bool state_equal(const Fixture& other) const {
    return state.next_position == other.state.next_position &&
           swa == other.swa;
  }

  bool external_equal(const Fixture& other) const {
    return shape == other.shape && p == other.p &&
           capacity_rows == other.capacity_rows &&
           max_position == other.max_position &&
           shared_zero == other.shared_zero && base.readonly_equal(other.base);
  }

  bool readonly_equal(const Fixture& other) const {
    return external_equal(other) && state_equal(other);
  }

  bool workspace_equal(const Fixture& other) const {
    return base.workspace_equal(other.base);
  }

  bool output_equal(const Fixture& other) const {
    return base.output_equal(other.base);
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) &&
           output_equal(other);
  }

  bool state_tail_intact() const {
    const std::size_t L = shape.head_dim;
    return state.swa_bf16.data() == swa.data() &&
           state.swa_bf16.size() == capacity_rows * L &&
           window_used() <= capacity_rows && window_used() * L <= swa.size() &&
           tail_is(swa, window_used() * L, kFill16);
  }

  bool work_tails_intact() const { return base.workspace_tails_intact(); }

  bool tails_intact() const {
    return state_tail_intact() && base.tails_intact();
  }

 private:
  static std::uint32_t resolve_max(std::uint32_t p_,
                                   std::uint32_t max_position_) {
    return max_position_ == kAutoPosition
               ? p_
               : std::max(p_, max_position_);
  }

  void allocate_window() {
    const std::size_t L = shape.head_dim;
    swa.assign(capacity_rows * L + kPad, kFill16);
    const std::size_t copy_rows = std::min(local_rows_before, capacity_rows);
    if (copy_rows > 0) {
      const std::vector<std::uint16_t> history =
          compressed_attention_test::local_history(copy_rows, L);
      std::copy(history.begin(), history.end(), swa.begin());
    }
  }

  template <class T>
  static bool tail_is(const std::vector<T>& values, std::size_t prefix,
                      T fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                       values.end(),
                       [fill](T value) { return value == fill; });
  }
};

}  // namespace ratio1_reuse_runtime_test
