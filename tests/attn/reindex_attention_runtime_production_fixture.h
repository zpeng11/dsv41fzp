#pragma once

#include "df/attn/reindex_attention_runtime.h"

#include "reindex_attention_production_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

// P0062 caller-owned Reindex state fixture. Encoded histories, pools, component
// parameters and the accepted private geometry come from the P0059 Reindex
// fixture; this header adds only the cross-step window, independent staged/out
// buffers and the single qr observation. Shared mode borrows every read-only
// descriptor from one accepted shared-material window.
namespace reindex_runtime_test {

namespace attn = df::attn;
using Shape = reindex_attention_test::Shape;
using Geometry = reindex_attention_test::Geometry;
using Inputs = reindex_attention_test::Inputs;
using Arena = reindex_attention_test::Arena;
using SharedReadonly = reindex_attention_test::SharedReadonly;

using reindex_attention_test::all_fill;
using reindex_attention_test::any_not_fill;
using reindex_attention_test::prefix_equal;
using reindex_attention_test::tail_is;

template <class T>
bool prefix_written(const std::vector<T>& values, std::size_t used, T fill) {
  return any_not_fill(values, used, fill);
}

inline constexpr std::size_t kPad = reindex_attention_test::kPad;
inline constexpr std::uint8_t kFill8 = reindex_attention_test::kFill8;
inline constexpr std::uint16_t kFill16 = reindex_attention_test::kFill16;
inline constexpr std::int32_t kFillI32 = reindex_attention_test::kFillI32;
inline constexpr std::uint32_t kAutoPosition =
    std::numeric_limits<std::uint32_t>::max();

struct SharedReadonlyTag {};

inline std::size_t buffer_required(const Shape& shape, const Geometry& geo,
                                   int role) {
  switch (role) {
    case 0: return shape.dim;
    case 1: return shape.head_dim;
    default: return geo.selected_rows;
  }
}

inline void shrink_buffers(attn::ReindexAttentionBuffers& buffers, int role,
                           std::size_t size) {
  switch (role) {
    case 0: buffers.hidden_bf16 = buffers.hidden_bf16.first(size); break;
    case 1: buffers.current_kv_bf16 = buffers.current_kv_bf16.first(size); break;
    default: buffers.selected = buffers.selected.first(size); break;
  }
}

class Fixture {
 public:
  Shape shape;
  std::uint32_t p;
  std::size_t capacity_rows;
  std::uint32_t max_position;
  bool shared_zero;

  std::size_t history_rows = 0, next_rows = 0;
  std::size_t local_rows_before = 0, local_rows_after = 0;
  std::size_t selected_rows = 0, block_count = 0, block_limit = 0;
  Geometry geo;

  Inputs material;
  Arena arena;
  std::shared_ptr<SharedReadonly> shared_material;
  std::vector<std::int32_t> blocks;
  std::vector<std::uint16_t> swa;

  std::vector<std::uint16_t> staged_hidden, staged_current;
  std::vector<std::int32_t> staged_selected;
  std::vector<std::uint16_t> out_hidden, out_current;
  std::vector<std::int32_t> out_selected;
  std::vector<std::uint16_t> trace_qr;

  attn::ReindexAttentionRuntimeState state{};

  explicit Fixture(Shape shape_ = Shape{}, std::uint32_t p_ = 7,
                   std::size_t capacity_rows_ = 0,
                   std::uint32_t max_position_ = kAutoPosition)
      : Fixture(false, shape_, p_, capacity_rows_, max_position_) {}

  explicit Fixture(SharedReadonlyTag, Shape shape_ = Shape{},
                   std::uint32_t p_ = 0, std::size_t capacity_rows_ = 0,
                   std::uint32_t max_position_ = kAutoPosition)
      : Fixture(true, shape_, p_, capacity_rows_, max_position_) {}

  Fixture(const Fixture& other)
      : shape(other.shape),
        p(other.p),
        capacity_rows(other.capacity_rows),
        max_position(other.max_position),
        shared_zero(other.shared_zero),
        history_rows(other.history_rows),
        next_rows(other.next_rows),
        local_rows_before(other.local_rows_before),
        local_rows_after(other.local_rows_after),
        selected_rows(other.selected_rows),
        block_count(other.block_count),
        block_limit(other.block_limit),
        geo(other.geo),
        material(other.material),
        arena(other.arena),
        shared_material(other.shared_material),
        blocks(other.blocks),
        swa(other.swa),
        staged_hidden(other.staged_hidden),
        staged_current(other.staged_current),
        staged_selected(other.staged_selected),
        out_hidden(other.out_hidden),
        out_current(other.out_current),
        out_selected(other.out_selected),
        trace_qr(other.trace_qr),
        custom_pool_(other.custom_pool_) {
    rebind_state();
    state.next_position = other.state.next_position;
  }

  Fixture& operator=(const Fixture& other) {
    if (this != &other) copy_from(other);
    return *this;
  }

  void rebind_state() {
    state.next_position = p;
    state.swa_bf16 = {swa.data(), capacity_rows * shape.head_dim};
  }

  void refresh_geometry() {
    history_rows = p;
    next_rows = static_cast<std::size_t>(p) + 1;
    local_rows_before =
        std::min<std::size_t>(p, attn::kReindexAttentionWindow - 1);
    local_rows_after = std::min<std::size_t>(
        static_cast<std::size_t>(p) + 1, attn::kReindexAttentionWindow - 1);
    if (!custom_pool_)
      blocks = reindex_attention_test::default_blocks(next_rows);
    geo = reindex_attention_test::make_geometry(shape, p, blocks.size());
    selected_rows = geo.selected_rows;
    block_count = geo.block_count;
    block_limit = geo.block_limit;
  }

  void set_pool_blocks(std::vector<std::int32_t> values) {
    custom_pool_ = true;
    blocks = std::move(values);
    refresh_geometry();
  }

  attn::ReindexAttentionParams params() const {
    if (shared_material) return shared_material->params();
    return material.params();
  }

  attn::ReindexAttentionSharedHistory shared() const {
    const std::size_t L = shape.head_dim, I = shape.index_head_dim;
    const std::size_t rows = next_rows;
    if (shared_material) {
      return {shared_material->bytes(rows * (L / 2)),
              shared_material->bytes(rows * (L / 16)),
              {shared_material->bytes(rows * (I / 2)),
               shared_material->bytes(rows * (I / 32))}};
    }
    return {span_of(material.main_packed).first(rows * (L / 2)),
            span_of(material.main_scales).first(rows * (L / 16)),
            {span_of(material.index_packed).first(rows * (I / 2)),
             span_of(material.index_scales).first(rows * (I / 32))}};
  }

  attn::CandidatePool pool() const {
    return {p, next_rows, std::span<const std::int32_t>(blocks)};
  }

  std::span<const std::uint16_t> input_span() const {
    if (shared_material) return shared_material->input_span();
    return material.input_span();
  }

  attn::ReindexAttentionRuntimeWorkspace workspace() {
    return {arena.workspace(), staged()};
  }

  attn::ReindexAttentionRuntimeWorkspace workspace_exact() {
    return {arena.workspace_exact(), staged_exact()};
  }

  attn::ReindexAttentionBuffers staged() {
    return {staged_hidden, staged_current, staged_selected};
  }

  attn::ReindexAttentionBuffers staged_exact() {
    return {std::span<std::uint16_t>(staged_hidden).first(shape.dim),
            std::span<std::uint16_t>(staged_current).first(shape.head_dim),
            std::span<std::int32_t>(staged_selected).first(selected_rows)};
  }

  attn::ReindexAttentionBuffers out() {
    return {out_hidden, out_current, out_selected};
  }

  attn::ReindexAttentionBuffers out_exact() {
    return {std::span<std::uint16_t>(out_hidden).first(shape.dim),
            std::span<std::uint16_t>(out_current).first(shape.head_dim),
            std::span<std::int32_t>(out_selected).first(selected_rows)};
  }

  template <class Trace>
  Trace trace() {
    return {std::span<std::uint16_t>(trace_qr).first(shape.q_rank)};
  }

  template <class Trace>
  Trace trace_full() {
    return {trace_qr};
  }

  template <class ShapeT>
  ShapeT shape_value() const {
    return {shape.dim, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
            shape.o_rank, shape.index_heads, shape.index_head_dim};
  }

  void reset_destinations() {
    arena.reset();
    for (std::vector<std::uint16_t>* values :
         {&staged_hidden, &staged_current, &out_hidden, &out_current,
          &trace_qr})
      std::fill(values->begin(), values->end(), kFill16);
    for (std::vector<std::int32_t>* values :
         {&staged_selected, &out_selected})
      std::fill(values->begin(), values->end(), kFillI32);
  }

  // Move the harness pointer after the runtime committed the state payload.
  void advance() {
    p = state.next_position;
    refresh_geometry();
    state.swa_bf16 = {swa.data(), capacity_rows * shape.head_dim};
  }

  bool state_equal(const Fixture& other) const {
    return state.next_position == other.state.next_position &&
           swa == other.swa;
  }

  bool external_equal(const Fixture& other) const {
    return shape == other.shape && p == other.p &&
           capacity_rows == other.capacity_rows &&
           max_position == other.max_position &&
           shared_zero == other.shared_zero && blocks == other.blocks &&
           material.readonly_equal(other.material);
  }

  bool readonly_equal(const Fixture& other) const {
    return external_equal(other) && state_equal(other);
  }

  bool workspace_equal(const Fixture& other) const {
    return arena.workspace_equal(other.arena) && staged_equal(other);
  }

  bool staged_equal(const Fixture& other) const {
    return staged_hidden == other.staged_hidden &&
           staged_current == other.staged_current &&
           staged_selected == other.staged_selected;
  }

  bool output_equal(const Fixture& other) const {
    return out_hidden == other.out_hidden &&
           out_current == other.out_current &&
           out_selected == other.out_selected;
  }

  bool trace_equal(const Fixture& other) const {
    return trace_qr == other.trace_qr;
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) &&
           output_equal(other) && trace_equal(other);
  }

  bool state_tail_intact() const {
    const std::size_t L = shape.head_dim;
    const std::size_t rows = std::min<std::size_t>(
        state.next_position, attn::kReindexAttentionWindow - 1);
    return rows <= capacity_rows && rows * L <= swa.size() &&
           tail_is(swa, rows * L, kFill16);
  }

  bool work_tails_intact() const {
    return arena.tails_intact() &&
           tail_is(staged_hidden, shape.dim, kFill16) &&
           tail_is(staged_current, shape.head_dim, kFill16) &&
           tail_is(staged_selected, selected_rows, kFillI32) &&
           tail_is(out_hidden, shape.dim, kFill16) &&
           tail_is(out_current, shape.head_dim, kFill16) &&
           tail_is(out_selected, selected_rows, kFillI32) &&
           tail_is(trace_qr, shape.q_rank, kFill16);
  }

  bool tails_intact() const {
    return work_tails_intact() && state_tail_intact();
  }

 private:
  static std::uint32_t resolve_max(std::uint32_t p_,
                                   std::uint32_t max_position_) {
    return max_position_ == kAutoPosition
               ? p_
               : std::max(p_, max_position_);
  }

  static Inputs make_light(Shape shape_, std::uint32_t position) {
    Inputs light;
    light.shape = shape_;
    light.position = position;
    light.blocks = reindex_attention_test::default_blocks(
        static_cast<std::size_t>(position) + 1);
    light.geo = reindex_attention_test::make_geometry(
        shape_, position, light.blocks.size());
    return light;
  }

  static Inputs geometry_inputs(Shape shape_, std::uint32_t position) {
    Inputs geometry;
    geometry.shape = shape_;
    geometry.position = position;
    geometry.blocks = reindex_attention_test::default_blocks(
        static_cast<std::size_t>(position) + 1);
    geometry.geo = reindex_attention_test::make_geometry(
        shape_, position, geometry.blocks.size());
    return geometry;
  }

  static std::span<const std::uint8_t> span_of(
      const std::vector<std::uint8_t>& values) {
    return {values.data(), values.size()};
  }

  Fixture(bool shared, Shape shape_, std::uint32_t p_,
          std::size_t capacity_rows_, std::uint32_t max_position_)
      : shape(shape_),
        p(p_),
        capacity_rows(capacity_rows_),
        max_position(resolve_max(p_, max_position_)),
        shared_zero(shared),
        material(shared ? make_light(shape_, resolve_max(p_, max_position_))
                        : Inputs(shape_, resolve_max(p_, max_position_))),
        arena(geometry_inputs(shape_, resolve_max(p_, max_position_))),
        shared_material(
            shared ? std::make_shared<SharedReadonly>(
                         shape_, resolve_max(p_, max_position_))
                   : nullptr) {
    if (capacity_rows == 0)
      capacity_rows = std::min<std::size_t>(
          static_cast<std::size_t>(max_position) + 1,
          attn::kReindexAttentionWindow - 1);
    refresh_geometry();
    allocate();
    rebind_state();
  }

  void allocate() {
    const std::size_t L = shape.head_dim;
    const std::size_t max_selected = std::min(
        attn::kReindexAttentionTopk,
        static_cast<std::size_t>(max_position) + 1);
    swa.assign(capacity_rows * L + kPad, kFill16);
    const std::size_t copy_rows =
        std::min(local_rows_before, capacity_rows);
    if (copy_rows > 0) {
      const std::vector<std::uint16_t> history =
          reindex_attention_test::local_history(copy_rows, L);
      std::copy(history.begin(), history.end(), swa.begin());
    }
    staged_hidden.assign(shape.dim + kPad, kFill16);
    staged_current.assign(shape.head_dim + kPad, kFill16);
    staged_selected.assign(max_selected + kPad, kFillI32);
    out_hidden.assign(shape.dim + kPad, kFill16);
    out_current.assign(shape.head_dim + kPad, kFill16);
    out_selected.assign(max_selected + kPad, kFillI32);
    trace_qr.assign(shape.q_rank + kPad, kFill16);
  }

  void copy_from(const Fixture& other) {
    shape = other.shape;
    p = other.p;
    capacity_rows = other.capacity_rows;
    max_position = other.max_position;
    shared_zero = other.shared_zero;
    history_rows = other.history_rows;
    next_rows = other.next_rows;
    local_rows_before = other.local_rows_before;
    local_rows_after = other.local_rows_after;
    selected_rows = other.selected_rows;
    block_count = other.block_count;
    block_limit = other.block_limit;
    geo = other.geo;
    material = other.material;
    arena = other.arena;
    shared_material = other.shared_material;
    blocks = other.blocks;
    swa = other.swa;
    staged_hidden = other.staged_hidden;
    staged_current = other.staged_current;
    staged_selected = other.staged_selected;
    out_hidden = other.out_hidden;
    out_current = other.out_current;
    out_selected = other.out_selected;
    trace_qr = other.trace_qr;
    custom_pool_ = other.custom_pool_;
    rebind_state();
    state.next_position = other.state.next_position;
  }

  bool custom_pool_ = false;
};

}  // namespace reindex_runtime_test
