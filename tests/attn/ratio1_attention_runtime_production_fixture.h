#pragma once

#include "df/attn/ratio1_attention_runtime.h"
#include "ratio1_attention_production_fixture.h"
#include "ratio1_kv_production_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

// P0061 caller-owned state/workspace fixture. Encoded histories and component
// parameters come from the accepted ratio-1 attention and KV fixtures; this
// header adds only the cross-step state, independent formal outputs and the
// shared all-zero full-model material.
namespace ratio1_runtime_test {

namespace attn = df::attn;
using Shape = ratio1_attention_test::Shape;
using AttentionInputs = ratio1_attention_test::Inputs;
using AttentionArena = ratio1_attention_test::Arena;
using KvInputs = ratio1_kv_fixture::Inputs;
using KvArena = ratio1_kv_fixture::Arena;

inline constexpr std::size_t kPad = 3;
inline constexpr std::uint8_t kFill8 = 0xA5u;
inline constexpr std::uint16_t kFill16 = 0xA5A5u;
inline constexpr std::int32_t kFillI32 =
    static_cast<std::int32_t>(0x5A5A5A5Au);
inline constexpr std::uint32_t kAutoArena = std::numeric_limits<std::uint32_t>::max();

inline std::size_t div_ceil(std::size_t value, std::size_t divisor) {
  return value / divisor + (value % divisor != 0);
}

// One anonymous zero mapping supplies every full-model read-only descriptor.
// Byte zero is a finite FP8 code, the legal positive UE8M0 scale 2^-127 and a
// finite BF16/FP32 value, so one range can safely back all four KV weights and
// every attention/index/output parameter without allocating model-sized arrays.
class SharedZero {
 public:
  explicit SharedZero(const Shape& shape) : shape_(shape) {
    const std::size_t d = shape.dim, q = shape.q_rank;
    const std::size_t hd = shape.head_dim, iw = shape.index_heads * shape.index_head_dim;
    const std::size_t qn = shape.heads * shape.head_dim;
    const std::size_t g = shape.groups, o = shape.o_rank;
    const std::size_t group_k = qn / g;
    const std::size_t middle = g * o;
    const std::size_t bytes = std::max(
        {q * d, (q / 32) * (d / 32), qn * q, (qn / 32) * (q / 32),
         hd * d, (hd / 32) * (d / 32), d * middle, (d / 32) * (middle / 32),
         iw * q, (iw / 32) * (q / 32)});
    const std::size_t halves = std::max(
        {d, q, hd, iw, hd * d, shape.index_head_dim * hd,
         shape.index_heads * d, g * o * group_k});
    const std::size_t words = shape.heads;
    const std::size_t needed = std::max(bytes, std::max(halves * 2, words * 4));
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0) throw std::runtime_error("fixture page size unavailable");
    length_ = (needed + static_cast<std::size_t>(page) - 1) /
              static_cast<std::size_t>(page) * static_cast<std::size_t>(page);
    void* mapping = ::mmap(nullptr, length_, PROT_READ,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) throw std::runtime_error("fixture mmap failed");
    base_ = static_cast<std::uint8_t*>(mapping);
  }

  ~SharedZero() {
    if (base_ != nullptr) ::munmap(base_, length_);
  }
  SharedZero(const SharedZero&) = delete;
  SharedZero& operator=(const SharedZero&) = delete;

  std::span<const std::uint8_t> bytes(std::size_t count) const {
    return {base_, count};
  }
  std::span<const std::uint16_t> halves(std::size_t count) const {
    return {reinterpret_cast<const std::uint16_t*>(base_), count};
  }
  std::span<const std::uint32_t> words(std::size_t count) const {
    return {reinterpret_cast<const std::uint32_t*>(base_), count};
  }

  attn::Ratio1AttentionRuntimeParams params() const {
    const std::size_t d = shape_.dim, q = shape_.q_rank;
    const std::size_t hd = shape_.head_dim, iw = shape_.index_heads * shape_.index_head_dim;
    const std::size_t qn = shape_.heads * shape_.head_dim;
    const std::size_t g = shape_.groups, o = shape_.o_rank;
    const std::size_t group_k = qn / g, middle = g * o;
    const auto fp8 = [this](std::size_t rows, std::size_t cols) {
      return df::quant::Fp8Matrix{rows, cols, bytes(rows * cols),
                                  bytes((rows / 32) * (cols / 32))};
    };
    return {
        {halves(hd * d), halves(hd), halves(shape_.index_head_dim * hd),
         halves(shape_.index_head_dim)},
        {{fp8(q, d), fp8(qn, q), fp8(hd, d), halves(q), halves(hd)},
         {fp8(iw, q), halves(shape_.index_heads * d)},
         {df::core::Bf16GroupedMatrix{g, o, group_k,
                                      halves(g * o * group_k)},
          fp8(d, middle)},
         words(shape_.heads)}};
  }

  std::span<const std::uint16_t> input() const { return halves(shape_.dim); }

 private:
  Shape shape_;
  std::uint8_t* base_ = nullptr;
  std::size_t length_ = 0;
};

struct SharedZeroTag {};

class Fixture {
 public:
  Shape shape;
  std::uint32_t p;
  std::size_t capacity_rows;
  std::uint32_t arena_position;
  bool shared_zero;

  std::size_t history_rows = 0, next_rows = 0;
  std::size_t local_rows_before = 0, local_rows_after = 0;
  std::size_t selected_rows = 0, block_count = 0, block_limit = 0;

  AttentionInputs attention_inputs;
  AttentionArena attention_arena;
  KvInputs kv_inputs;
  KvArena kv_arena;
  std::shared_ptr<SharedZero> zero_material;

  std::vector<std::uint8_t> main_packed, main_scales, index_packed, index_scales;
  std::vector<std::uint16_t> swa;
  std::vector<std::uint16_t> hidden_out, current_kv_out;
  std::vector<std::int32_t> selected_out, blocks_out;
  std::vector<std::uint16_t> t_qr_bf16;

  attn::Ratio1AttentionRuntimeState state{};

  explicit Fixture(Shape shape_ = Shape{}, std::uint32_t p_ = 3,
                   std::size_t capacity_rows_ = 0,
                   std::uint32_t arena_position_ = kAutoArena)
      : Fixture(shape_, p_, capacity_rows_, arena_position_, false, nullptr) {}

  explicit Fixture(SharedZeroTag, Shape shape_ = Shape{}, std::uint32_t p_ = 0,
                   std::size_t capacity_rows_ = 0,
                   std::uint32_t arena_position_ = kAutoArena)
      : Fixture(shape_, p_, capacity_rows_, arena_position_, true, nullptr) {}

  Fixture(const Fixture& other)
      : shape(other.shape),
        p(other.p),
        capacity_rows(other.capacity_rows),
        arena_position(other.arena_position),
        shared_zero(other.shared_zero),
        history_rows(other.history_rows),
        next_rows(other.next_rows),
        local_rows_before(other.local_rows_before),
        local_rows_after(other.local_rows_after),
        selected_rows(other.selected_rows),
        block_count(other.block_count),
        block_limit(other.block_limit),
        attention_inputs(other.attention_inputs),
        attention_arena(other.attention_arena),
        kv_inputs(other.kv_inputs),
        kv_arena(other.kv_arena),
        zero_material(other.zero_material),
        main_packed(other.main_packed),
        main_scales(other.main_scales),
        index_packed(other.index_packed),
        index_scales(other.index_scales),
        swa(other.swa),
        hidden_out(other.hidden_out),
        current_kv_out(other.current_kv_out),
        selected_out(other.selected_out),
        blocks_out(other.blocks_out),
        t_qr_bf16(other.t_qr_bf16) {
    rebind_state();
    state.next_position = other.state.next_position;
  }
  Fixture& operator=(const Fixture& other) {
    if (this != &other) { destroy_state_spans(); copy_from(other); }
    return *this;
  }

  void rebind_state() {
    state.next_position = p;
    state.compressed = {main_packed, main_scales, index_packed, index_scales};
    state.swa_bf16 = swa;
  }

  void refresh_geometry() {
    history_rows = p;
    next_rows = static_cast<std::size_t>(p) + 1;
    local_rows_before =
        std::min<std::size_t>(p, attn::kRatio1AttentionWindow - 1);
    local_rows_after = std::min<std::size_t>(
        static_cast<std::size_t>(p) + 1, attn::kRatio1AttentionWindow - 1);
    selected_rows = std::min(attn::kRatio1AttentionTopk, next_rows);
    block_count = div_ceil(next_rows, attn::kCandidateBlockSize);
    block_limit = std::min(attn::kCandidateTopkBlocks, block_count);
  }

  attn::Ratio1AttentionRuntimeParams params() const {
    if (shared_zero) return zero_material->params();
    return {kv_inputs.params(), attention_inputs.params()};
  }

  attn::Ratio1AttentionRuntimeWorkspace workspace() {
    return {kv_arena.workspace_exact(), attention_arena.workspace_exact(),
            kv_arena.rows_exact(), attention_arena.buffers_exact()};
  }

  attn::Ratio1AttentionRuntimeWorkspace workspace_full() {
    return {kv_arena.workspace(), attention_arena.workspace(),
            kv_arena.rows(), attention_arena.buffers()};
  }

  attn::Ratio1AttentionBuffers out_exact() {
    return {{hidden_out.data(), shape.dim},
            {current_kv_out.data(), shape.head_dim},
            {selected_out.data(), selected_rows},
            {blocks_out.data(), block_limit}};
  }
  attn::Ratio1AttentionBuffers out_full() {
    return {hidden_out, current_kv_out, selected_out, blocks_out};
  }
  attn::Ratio1AttentionBuffers out() { return out_exact(); }

  template <class Trace>
  Trace trace() {
    return {std::span<std::uint16_t>(t_qr_bf16).first(shape.q_rank)};
  }
  template <class Trace>
  Trace trace_full() {
    return {t_qr_bf16};
  }

  std::span<const std::uint16_t> input_span() const {
    if (shared_zero) return zero_material->input();
    return attention_inputs.input_span();
  }

  template <class ShapeT>
  ShapeT shape_value() const {
    return {shape.dim, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
            shape.o_rank, shape.index_heads, shape.index_head_dim};
  }

  void reset_destinations() {
    attention_arena.reset();
    kv_arena.reset();
    for (std::vector<std::uint16_t>* values : {&hidden_out, &current_kv_out, &t_qr_bf16})
      std::fill(values->begin(), values->end(), kFill16);
    for (std::vector<std::int32_t>* values : {&selected_out, &blocks_out})
      std::fill(values->begin(), values->end(), kFillI32);
  }

  // Move the fixture's step pointer only. The public/detail entry already
  // committed the state payload, so this never writes or re-commits it.
  void advance() {
    p = state.next_position;
    refresh_geometry();
    rebind_state();
  }

  bool state_equal(const Fixture& other) const {
    return state.next_position == other.state.next_position &&
           state.compressed.main_packed.size() == other.state.compressed.main_packed.size() &&
           std::equal(main_packed.begin(), main_packed.end(), other.main_packed.begin()) &&
           main_scales == other.main_scales && index_packed == other.index_packed &&
           index_scales == other.index_scales && swa == other.swa;
  }

  bool external_equal(const Fixture& other) const {
    return shape == other.shape && p == other.p &&
           capacity_rows == other.capacity_rows &&
           arena_position == other.arena_position &&
           shared_zero == other.shared_zero &&
           kv_inputs.readonly_equal(other.kv_inputs) &&
           attention_inputs.readonly_equal(other.attention_inputs);
  }

  bool readonly_equal(const Fixture& other) const {
    return external_equal(other) && state.next_position == other.state.next_position &&
           main_packed == other.main_packed && main_scales == other.main_scales &&
           index_packed == other.index_packed &&
           index_scales == other.index_scales && swa == other.swa;
  }

  bool workspace_equal(const Fixture& other) const {
    return kv_arena.workspace_equal(other.kv_arena) &&
           kv_arena.output_equal(other.kv_arena) &&
           attention_arena.workspace_equal(other.attention_arena) &&
           attention_arena.output_equal(other.attention_arena);
  }
  bool output_equal(const Fixture& other) const {
    return hidden_out == other.hidden_out &&
           current_kv_out == other.current_kv_out &&
           selected_out == other.selected_out && blocks_out == other.blocks_out;
  }
  bool trace_equal(const Fixture& other) const { return t_qr_bf16 == other.t_qr_bf16; }
  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) &&
           output_equal(other) && trace_equal(other);
  }

  bool state_tail_intact() const {
    const std::size_t L = shape.head_dim, I = shape.index_head_dim;
    const std::size_t committed = state.next_position;
    const std::size_t window_rows =
        std::min<std::size_t>(committed, attn::kRatio1AttentionWindow - 1);
    return committed <= capacity_rows &&
           committed * (L / 2) <= main_packed.size() &&
           tail_is(main_packed, committed * (L / 2), kFill8) &&
           tail_is(main_scales, committed * (L / 16), kFill8) &&
           tail_is(index_packed, committed * (I / 2), kFill8) &&
           tail_is(index_scales, committed * (I / 32), kFill8) &&
           window_rows * L <= swa.size() &&
           tail_is(swa, window_rows * L, kFill16);
  }

  bool work_tails_intact() const {
    return kv_arena.tails_intact() && attention_arena.tails_intact() &&
           tail_is(t_qr_bf16, shape.q_rank, kFill16);
  }

  bool tails_intact() const {
    return work_tails_intact() && state_tail_intact() &&
           tail_is(hidden_out, shape.dim, kFill16) &&
           tail_is(current_kv_out, shape.head_dim, kFill16) &&
           tail_is(selected_out, selected_rows, kFillI32) &&
           tail_is(blocks_out, block_limit, kFillI32);
  }

  template <class T>
  static bool tail_is(const std::vector<T>& values, std::size_t prefix, T fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                       values.end(), [fill](T value) { return value == fill; });
  }
  template <class T>
  static bool any_not_fill(const std::vector<T>& values, std::size_t used, T fill) {
    return std::any_of(values.begin(),
                       values.begin() + static_cast<std::ptrdiff_t>(used),
                       [fill](T value) { return value != fill; });
  }
  template <class T>
  static bool all_fill(const std::vector<T>& values, T fill) {
    return std::all_of(values.begin(), values.end(),
                       [fill](T value) { return value == fill; });
  }
  template <class T>
  static bool prefix_written(const std::vector<T>& values, std::size_t used, T fill) {
    return any_not_fill(values, used, fill);
  }

 private:
  Fixture(Shape shape_, std::uint32_t p_, std::size_t capacity_rows_,
          std::uint32_t arena_position_, bool shared, std::nullptr_t)
      : shape(shape_),
        p(p_),
        capacity_rows(capacity_rows_),
        arena_position(resolve_arena(p_, arena_position_)),
        shared_zero(shared),
        attention_inputs(make_attention_inputs(shared, shape_, arena_position)),
        attention_arena(attention_inputs),
        kv_inputs(make_kv_inputs(shared, shape_)),
        kv_arena(kv_inputs),
        zero_material(shared ? std::make_shared<SharedZero>(shape_) : nullptr) {
    if (capacity_rows == 0)
      capacity_rows = std::max<std::size_t>(
          static_cast<std::size_t>(p) + 1,
          static_cast<std::size_t>(arena_position) + 1);
    refresh_geometry();
    allocate_state();
    allocate_outputs();
    rebind_state();
  }

  static std::uint32_t resolve_arena(std::uint32_t p_,
                                     std::uint32_t arena_position_) {
    return arena_position_ == kAutoArena ? p_ : arena_position_;
  }

  static AttentionInputs make_attention_inputs(bool shared, const Shape& shape_,
                                               std::uint32_t position) {
    if (!shared) return AttentionInputs(shape_, position);
    AttentionInputs light;
    light.shape = shape_;
    light.position = position;
    light.geo = ratio1_attention_test::make_geometry(shape_, position);
    return light;
  }

  static KvInputs make_kv_inputs(bool shared, const Shape& shape_) {
    if (!shared)
      return KvInputs(shape_.dim, shape_.head_dim, shape_.index_head_dim, 0);
    KvInputs light;
    light.shape = {shape_.dim, shape_.head_dim, shape_.index_head_dim};
    return light;
  }

  void allocate_state() {
    const std::size_t L = shape.head_dim, I = shape.index_head_dim;
    main_packed.assign(capacity_rows * (L / 2) + kPad, kFill8);
    main_scales.assign(capacity_rows * (L / 16) + kPad, kFill8);
    index_packed.assign(capacity_rows * (I / 2) + kPad, kFill8);
    index_scales.assign(capacity_rows * (I / 32) + kPad, kFill8);
    const std::size_t swa_rows = std::min<std::size_t>(
        std::max<std::size_t>(p, arena_position) + 1,
        attn::kRatio1AttentionWindow - 1);
    swa.assign(swa_rows * L + kPad, kFill16);
    const std::size_t valid = std::min(history_rows, capacity_rows);
    if (!shared_zero) {
      std::copy_n(attention_inputs.main_packed.begin(), valid * (L / 2),
                  main_packed.begin());
      std::copy_n(attention_inputs.main_scales.begin(), valid * (L / 16),
                  main_scales.begin());
      std::copy_n(attention_inputs.index_packed.begin(), valid * (I / 2),
                  index_packed.begin());
      std::copy_n(attention_inputs.index_scales.begin(), valid * (I / 32),
                  index_scales.begin());
      const std::size_t local =
          std::min(local_rows_before, attention_inputs.geo.local_rows);
      std::copy_n(attention_inputs.swa.begin(), local * L, swa.begin());
    }
  }

  void allocate_outputs() {
    const std::size_t max_rows =
        std::max<std::size_t>(p, arena_position) + 1;
    const std::size_t max_selected =
        std::min(attn::kRatio1AttentionTopk, max_rows);
    const std::size_t max_blocks = std::min(
        attn::kCandidateTopkBlocks,
        div_ceil(max_rows, attn::kCandidateBlockSize));
    hidden_out.assign(shape.dim + kPad, kFill16);
    current_kv_out.assign(shape.head_dim + kPad, kFill16);
    selected_out.assign(max_selected + kPad, kFillI32);
    blocks_out.assign(max_blocks + kPad, kFillI32);
    t_qr_bf16.assign(shape.q_rank + kPad, kFill16);
  }

  void destroy_state_spans() { state = {}; }

  void copy_from(const Fixture& other) {
    shape = other.shape;
    p = other.p;
    capacity_rows = other.capacity_rows;
    arena_position = other.arena_position;
    shared_zero = other.shared_zero;
    history_rows = other.history_rows;
    next_rows = other.next_rows;
    local_rows_before = other.local_rows_before;
    local_rows_after = other.local_rows_after;
    selected_rows = other.selected_rows;
    block_count = other.block_count;
    block_limit = other.block_limit;
    attention_inputs = other.attention_inputs;
    attention_arena = other.attention_arena;
    kv_inputs = other.kv_inputs;
    kv_arena = other.kv_arena;
    zero_material = other.zero_material;
    main_packed = other.main_packed;
    main_scales = other.main_scales;
    index_packed = other.index_packed;
    index_scales = other.index_scales;
    swa = other.swa;
    hidden_out = other.hidden_out;
    current_kv_out = other.current_kv_out;
    selected_out = other.selected_out;
    blocks_out = other.blocks_out;
    t_qr_bf16 = other.t_qr_bf16;
    rebind_state();
    state.next_position = other.state.next_position;
  }
};

}  // namespace ratio1_runtime_test
