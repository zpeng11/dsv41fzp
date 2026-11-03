// P0062 public-header full-model Reindex runtime consumer. Two real consecutive
// steps at the complete model shape consume one shared read-only window, the
// caller-owned window/workspace fixture and the existing formal-result adapter.
// No private header, trace buffer or mock is used and no numeric parity is
// claimed for the full shape.

#include "df/attn/ratio1_reuse_attention_handoff.h"
#include "df/attn/reindex_attention_runtime.h"
#include "reindex_attention_runtime_production_fixture.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
using reindex_runtime_test::Fixture;
using reindex_runtime_test::Shape;
using reindex_runtime_test::SharedReadonlyTag;
using reindex_runtime_test::kFill16;
using reindex_runtime_test::kFillI32;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

template <class Call>
void without_allocations(Call call) {
  g_allocations.store(0, std::memory_order_relaxed);
  g_count_allocations.store(true, std::memory_order_relaxed);
  try {
    call();
  } catch (...) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    throw;
  }
  g_count_allocations.store(false, std::memory_order_relaxed);
  require(g_allocations.load(std::memory_order_relaxed) == 0,
          "public runtime step allocated storage");
}

void allocation_positive_controls() {
  bool ordinary = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t) = &::operator new;
      void (*volatile release)(void*) noexcept = &::operator delete;
      void* pointer = allocate(32);
      release(pointer);
    });
  } catch (const std::runtime_error&) {
    ordinary = true;
  }
  require(ordinary, "ordinary allocation positive control failed");

  bool array = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t) = &::operator new[];
      void (*volatile release)(void*) noexcept = &::operator delete[];
      void* pointer = allocate(48);
      release(pointer);
    });
  } catch (const std::runtime_error&) {
    array = true;
  }
  require(array, "array allocation positive control failed");

  bool aligned = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t, std::align_val_t) =
          static_cast<void* (*)(std::size_t, std::align_val_t)>(&::operator new);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(
              &::operator delete);
      void* pointer = allocate(64, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned = true;
  }
  require(aligned, "aligned allocation positive control failed");

  bool aligned_array = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t, std::align_val_t) =
          static_cast<void* (*)(std::size_t, std::align_val_t)>(
              &::operator new[]);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(
              &::operator delete[]);
      void* pointer = allocate(96, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned_array = true;
  }
  require(aligned_array, "aligned array allocation positive control failed");
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

template <class T>
bool prefix_written(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

void check_selection(const attn::ReindexAttentionResult& result,
                     const Fixture& fixture) {
  require(result.selection.position == fixture.p,
          "selection position is not the step position");
  require(result.selection.visible_rows == fixture.next_rows,
          "selection visible rows are not N");
  require(result.selection.selected.size() == fixture.selected_rows,
          "selected size is not M");
  const std::vector<std::int32_t> slots =
      reindex_attention_test::expand_blocks(fixture.blocks, fixture.next_rows);
  for (std::size_t index = 0; index < result.selection.selected.size();
       ++index) {
    const std::int32_t slot = result.selection.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < fixture.next_rows,
            "selected slot is outside visible rows");
    require(std::binary_search(slots.begin(), slots.end(), slot),
            "selected slot is outside the explicit pool");
    require(index == 0 || slot > result.selection.selected[index - 1],
            "selected slots are not strictly ascending");
  }
}

void check_result(const attn::ReindexAttentionResult& result,
                  const Fixture& fixture,
                  const attn::ReindexAttentionRuntimeWorkspace& work) {
  require(result.hidden_bf16.data() == fixture.out_hidden.data() &&
              result.hidden_bf16.size() == fixture.shape.dim,
          "hidden descriptor does not borrow the formal prefix");
  require(result.current_kv_bf16.data() == fixture.out_current.data() &&
              result.current_kv_bf16.size() == fixture.shape.head_dim,
          "current KV descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() == fixture.out_selected.data() &&
              result.selection.selected.size() == fixture.selected_rows,
          "selected descriptor does not borrow the formal prefix");
  require(result.hidden_bf16.data() != work.staged.hidden_bf16.data() &&
              result.current_kv_bf16.data() !=
                  work.staged.current_kv_bf16.data() &&
              result.selection.selected.data() != work.staged.selected.data() &&
              static_cast<const void*>(result.hidden_bf16.data()) !=
                  static_cast<const void*>(fixture.state.swa_bf16.data()),
          "a formal descriptor points into the workspace or state");
  check_selection(result, fixture);

  const attn::Ratio1ReuseSelection adapted =
      attn::make_ratio1_reuse_selection(result);
  require(adapted.position == result.selection.position &&
              adapted.visible_rows == result.selection.visible_rows &&
              adapted.selected.data() == result.selection.selected.data() &&
              adapted.selected.size() == result.selection.selected.size(),
          "formal selection is not adapter-compatible");
}

void public_full_model_shared_steps() {
  const Shape full{attn::kReindexAttentionDim, attn::kReindexAttentionQRank,
                   attn::kReindexAttentionHeads, attn::kReindexAttentionHeadDim,
                   attn::kReindexAttentionGroups, attn::kReindexAttentionORank,
                   attn::kReindexAttentionIndexHeads,
                   attn::kReindexAttentionIndexHeadDim};
  Fixture f(SharedReadonlyTag{}, full, 0, 2, 1);
  f.reset_destinations();
  const auto storage_before = f.shared_material->storage;
  const auto sink_before = f.shared_material->sink_storage;
  const auto blocks_before = f.shared_material->blocks;

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;

  attn::ReindexAttentionResult first{};
  _mm_setcsr(setting);
  try {
    without_allocations([&] {
      const auto params = f.params();
      const auto shared = f.shared();
      const auto pool = f.pool();
      auto work = f.workspace();
      auto out = f.out_exact();
      first = attn::reindex_attention_step(
          f.input_span(), 0, f.state, shared, pool, params, work, out);
      require(_mm_getcsr() == setting, "public runtime step changed MXCSR");
    });
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(f.state.next_position == 1,
          "empty step did not advance the runtime position");
  require(f.state.swa_bf16.data() == f.swa.data() &&
              f.state.swa_bf16.size() == 2 * full.head_dim,
          "runtime step rebound the state window descriptor");
  require(std::equal(f.swa.begin(),
                     f.swa.begin() + static_cast<std::ptrdiff_t>(full.head_dim),
                     first.current_kv_bf16.begin()),
          "empty step did not append the current KV row");
  require(std::all_of(first.current_kv_bf16.begin(),
                      first.current_kv_bf16.end(), finite_bf16),
          "empty step returned a nonfinite current KV row");
  check_result(first, f, f.workspace());
  require(prefix_written(f.out_hidden, full.dim, kFill16) &&
              prefix_written(f.out_current, full.head_dim, kFill16) &&
              prefix_written(f.out_selected, f.selected_rows, kFillI32) &&
              prefix_written(f.staged_hidden, full.dim, kFill16) &&
              prefix_written(f.staged_current, full.head_dim, kFill16) &&
              prefix_written(f.staged_selected, f.selected_rows, kFillI32),
          "first step did not write a formal or staged prefix");
  require(f.tails_intact(), "first step changed a protected tail");
  require(reindex_runtime_test::all_fill(f.trace_qr, f.trace_qr.size(),
                                         kFill16),
          "ordinary public entry wrote the trace observation");
  require(f.shared_material->storage == storage_before &&
              f.shared_material->sink_storage == sink_before &&
              f.shared_material->blocks == blocks_before,
          "first step changed shared read-only storage");

  const std::vector<std::uint16_t> first_current(
      first.current_kv_bf16.begin(), first.current_kv_bf16.end());
  f.advance();
  f.reset_destinations();

  attn::ReindexAttentionResult second{};
  _mm_setcsr(setting);
  try {
    without_allocations([&] {
      const auto params = f.params();
      const auto shared = f.shared();
      const auto pool = f.pool();
      auto work = f.workspace();
      auto out = f.out_exact();
      second = attn::reindex_attention_step(
          f.input_span(), 1, f.state, shared, pool, params, work, out);
      require(_mm_getcsr() == setting, "public runtime step changed MXCSR");
    });
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(f.state.next_position == 2,
          "second step did not advance the runtime position");
  require(std::equal(first_current.begin(), first_current.end(),
                     f.swa.begin()),
          "second step did not consume the committed window row");
  require(std::equal(second.current_kv_bf16.begin(),
                     second.current_kv_bf16.end(),
                     f.swa.begin() + static_cast<std::ptrdiff_t>(full.head_dim)),
          "second step did not append its current KV row");
  check_result(second, f, f.workspace());
  require(f.selected_rows == 2 && second.selection.visible_rows == 2,
          "second step did not expose the grown visible prefix");
  require(prefix_written(f.out_hidden, full.dim, kFill16) &&
              prefix_written(f.out_current, full.head_dim, kFill16) &&
              prefix_written(f.out_selected, f.selected_rows, kFillI32),
          "second step did not write the formal prefixes");
  require(f.tails_intact(), "second step changed a protected tail");
  require(f.shared_material->storage == storage_before &&
              f.shared_material->sink_storage == sink_before &&
              f.shared_material->blocks == blocks_before,
          "second step changed shared read-only storage");
}

void public_full_model_zero_step() {
  const Shape full{attn::kReindexAttentionDim, attn::kReindexAttentionQRank,
                   attn::kReindexAttentionHeads, attn::kReindexAttentionHeadDim,
                   attn::kReindexAttentionGroups, attn::kReindexAttentionORank,
                   attn::kReindexAttentionIndexHeads,
                   attn::kReindexAttentionIndexHeadDim};
  Fixture f(full, 0);
  f.material.zero_material();
  std::fill(f.swa.begin(),
            f.swa.begin() + static_cast<std::ptrdiff_t>(
                               f.state.swa_bf16.size()),
            std::uint16_t{0});
  f.reset_destinations();

  const auto input = f.input_span();
  require(std::all_of(input.begin(), input.end(),
                      [](std::uint16_t bits) { return bits == 0; }),
          "zero smoke input is not zero");
  require(std::all_of(f.material.main_packed.begin(),
                      f.material.main_packed.end(),
                      [](std::uint8_t value) { return value == 0; }),
          "zero smoke main packed is not zero");
  require(std::all_of(f.material.index_packed.begin(),
                      f.material.index_packed.end(),
                      [](std::uint8_t value) { return value == 0; }),
          "zero smoke index packed is not zero");
  require(std::all_of(f.material.main_scales.begin(),
                      f.material.main_scales.end(),
                      [](std::uint8_t value) { return value != 0; }) &&
              std::all_of(f.material.index_scales.begin(),
                          f.material.index_scales.end(),
                          [](std::uint8_t value) { return value != 0; }) &&
              std::all_of(f.material.wq_a_scales.begin(),
                          f.material.wq_a_scales.end(),
                          [](std::uint8_t value) { return value != 0; }),
          "zero smoke scales are not legal positive codes");
  require(f.material.wq_a_codes[0] == 0 &&
              f.material.wo_a_weight[0] == 0 && f.material.sink[0] == 0,
          "zero smoke weights are not zero");
  require(f.state.next_position == 0 &&
              f.state.swa_bf16.data() == f.swa.data() &&
              f.state.swa_bf16.size() == full.head_dim,
          "canonical empty state is not empty");

  attn::ReindexAttentionResult result{};
  without_allocations([&] {
    const auto params = f.params();
    const auto shared = f.shared();
    const auto pool = f.pool();
    auto work = f.workspace();
    auto out = f.out_exact();
    result = attn::reindex_attention_step(
        f.input_span(), 0, f.state, shared, pool, params, work, out);
  });

  require(f.state.next_position == 1,
          "zero smoke did not advance the runtime position");
  require(f.state.swa_bf16.data() == f.swa.data() &&
              f.state.swa_bf16.size() == full.head_dim,
          "zero smoke rebound the state window descriptor");
  require(std::equal(f.swa.begin(),
                     f.swa.begin() + static_cast<std::ptrdiff_t>(full.head_dim),
                     result.current_kv_bf16.begin()),
          "zero smoke did not append the current KV row");
  require(std::all_of(result.current_kv_bf16.begin(),
                      result.current_kv_bf16.end(), finite_bf16),
          "zero smoke returned a nonfinite current KV row");
  check_result(result, f, f.workspace());
  require(reindex_runtime_test::all_fill(f.trace_qr, f.trace_qr.size(),
                                        kFill16),
          "ordinary zero entry wrote the trace observation");
  require(prefix_written(f.out_hidden, full.dim, kFill16) &&
              prefix_written(f.out_current, full.head_dim, kFill16) &&
              prefix_written(f.out_selected, f.selected_rows, kFillI32) &&
              prefix_written(f.staged_hidden, full.dim, kFill16) &&
              prefix_written(f.staged_current, full.head_dim, kFill16) &&
              prefix_written(f.staged_selected, f.selected_rows, kFillI32),
          "zero smoke did not write a formal or staged prefix");
  require(f.tails_intact(), "zero smoke changed a protected tail");
  require(std::all_of(f.material.input.begin(), f.material.input.end(),
                      [](std::uint16_t bits) { return bits == 0; }) &&
              std::all_of(f.material.main_packed.begin(),
                          f.material.main_packed.end(),
                          [](std::uint8_t value) { return value == 0; }) &&
              std::all_of(f.material.index_packed.begin(),
                          f.material.index_packed.end(),
                          [](std::uint8_t value) { return value == 0; }) &&
              std::all_of(f.material.main_scales.begin(),
                          f.material.main_scales.end(),
                          [](std::uint8_t value) { return value != 0; }) &&
              std::all_of(f.material.index_scales.begin(),
                          f.material.index_scales.end(),
                          [](std::uint8_t value) { return value != 0; }),
          "zero smoke changed legal zero material");
}

}  // namespace

namespace {
[[gnu::noinline]] void free_storage(void* pointer) noexcept {
  std::free(pointer);
}
}  // namespace

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { free_storage(pointer); }
void operator delete[](void* pointer) noexcept { free_storage(pointer); }
void operator delete(void* pointer, std::size_t) noexcept {
  free_storage(pointer);
}
void operator delete[](void* pointer, std::size_t) noexcept {
  free_storage(pointer);
}
void* operator new(std::size_t size, std::align_val_t alignment) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  void* pointer = nullptr;
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment),
                       size == 0 ? 1 : size) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
  return ::operator new(size, alignment);
}
void operator delete(void* pointer, std::align_val_t) noexcept {
  free_storage(pointer);
}
void operator delete[](void* pointer, std::align_val_t) noexcept {
  free_storage(pointer);
}
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept {
  free_storage(pointer);
}
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept {
  free_storage(pointer);
}

int main() {
  try {
    static_assert(attn::kReindexAttentionDim == 5120);
    static_assert(attn::kReindexAttentionQRank == 1280);
    static_assert(attn::kReindexAttentionHeads == 64);
    static_assert(attn::kReindexAttentionHeadDim == 512);
    static_assert(attn::kReindexAttentionGroups == 8);
    static_assert(attn::kReindexAttentionORank == 1024);
    static_assert(attn::kReindexAttentionIndexHeads == 32);
    static_assert(attn::kReindexAttentionIndexHeadDim == 128);
    static_assert(attn::kReindexAttentionWindow == 128);
    static_assert(attn::kReindexAttentionTopk == 512);
    allocation_positive_controls();
    public_full_model_shared_steps();
    public_full_model_zero_step();
    std::cout << "P0062 public full-model Reindex runtime consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0062 public Reindex runtime consumer: " << error.what()
              << '\n';
    return 1;
  }
}
