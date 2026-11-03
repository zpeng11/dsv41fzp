// P0061 public-header full-model runtime consumer. One real p=0 step at the
// complete model shape uses a single shared zero read-only map, the accepted
// caller-owned state/workspace fixture and no private header, trace or mock.

#include "df/attn/ratio1_attention_runtime.h"
#include "ratio1_attention_runtime_production_fixture.h"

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
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
using ratio1_runtime_test::Fixture;
using ratio1_runtime_test::Shape;
using ratio1_runtime_test::kFill16;
using ratio1_runtime_test::kFill8;
using ratio1_runtime_test::kFillI32;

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

bool all_fill16(const std::vector<std::uint16_t>& values) {
  return std::all_of(values.begin(), values.end(),
                     [](std::uint16_t value) { return value == kFill16; });
}

void check_selection(const attn::Ratio1AttentionResult& result,
                     const Fixture& f) {
  require(result.selection.selected.size() == f.selected_rows,
          "selected size is not M");
  for (std::size_t index = 0; index < result.selection.selected.size(); ++index) {
    const std::int32_t slot = result.selection.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < f.next_rows,
            "selected slot is outside visible rows");
    require(index == 0 || slot > result.selection.selected[index - 1],
            "selected slots are not strictly ascending");
  }
  require(result.selection.pool.position == 0,
          "pool position is not the step position");
  require(result.selection.pool.visible_rows == 1,
          "pool visible rows are not N");
  require(result.selection.pool.blocks.size() == f.block_limit,
          "pool block count is not P");
  for (std::size_t index = 0; index < result.selection.pool.blocks.size();
       ++index) {
    const std::int32_t block = result.selection.pool.blocks[index];
    require(block >= 0 && static_cast<std::size_t>(block) < f.block_count,
            "pool block id is outside the block grid");
    require(index == 0 || block > result.selection.pool.blocks[index - 1],
            "pool block ids are not strictly ascending");
  }
}

void public_full_model_zero_step() {
  const Shape full{attn::kRatio1AttentionDim, attn::kRatio1AttentionQRank,
                   attn::kRatio1AttentionHeads, attn::kRatio1AttentionHeadDim,
                   attn::kRatio1AttentionGroups, attn::kRatio1AttentionORank,
                   attn::kRatio1AttentionIndexHeads,
                   attn::kRatio1AttentionIndexHeadDim};
  Fixture f(ratio1_runtime_test::SharedZeroTag{}, full, 0);
  f.reset_destinations();
  const auto input = f.input_span();
  require(std::all_of(input.begin(), input.end(),
                      [](std::uint16_t bits) { return bits == 0; }),
          "shared-zero input is not zero");
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out_exact();

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  _mm_setcsr(setting);
  attn::Ratio1AttentionResult result{};
  try {
    without_allocations([&] {
      result = attn::ratio1_attention_step(input, 0, f.state, params, work, out);
      require(_mm_getcsr() == setting, "public runtime step changed MXCSR");
    });
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(f.state.next_position == 1,
          "empty step did not advance the runtime position");
  require(f.state.compressed.main_packed.data() == f.main_packed.data() &&
              f.state.compressed.main_packed.size() == f.main_packed.size() &&
              f.state.compressed.main_scales.data() == f.main_scales.data() &&
              f.state.compressed.index_packed.data() == f.index_packed.data() &&
              f.state.compressed.index_scales.data() == f.index_scales.data() &&
              f.state.swa_bf16.data() == f.swa.data(),
          "runtime step rebound a state descriptor");

  const std::size_t L = full.head_dim, I = full.index_head_dim;
  require(Fixture::prefix_written(f.main_packed, L / 2, kFill8) &&
              Fixture::prefix_written(f.main_scales, L / 16, kFill8) &&
              Fixture::prefix_written(f.index_packed, I / 2, kFill8) &&
              Fixture::prefix_written(f.index_scales, I / 32, kFill8),
          "empty step did not commit the first compressed row");
  require(std::equal(f.swa.begin(),
                     f.swa.begin() + static_cast<std::ptrdiff_t>(L),
                     result.current_kv_bf16.begin()),
          "window did not append this step's current KV");

  require(result.hidden_bf16.data() == f.hidden_out.data() &&
              result.hidden_bf16.size() == full.dim,
          "hidden descriptor does not borrow the formal prefix");
  require(result.current_kv_bf16.data() == f.current_kv_out.data() &&
              result.current_kv_bf16.size() == L,
          "current KV descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() == f.selected_out.data() &&
              result.selection.selected.size() == f.selected_rows,
          "selected descriptor does not borrow the formal prefix");
  require(result.selection.pool.blocks.data() == f.blocks_out.data() &&
              result.selection.pool.blocks.size() == f.block_limit,
          "block descriptor does not borrow the formal prefix");
  require(result.hidden_bf16.data() != work.staged.hidden_bf16.data() &&
              result.current_kv_bf16.data() !=
                  work.staged.current_kv_bf16.data() &&
              result.selection.selected.data() != work.staged.selected.data() &&
              result.selection.pool.blocks.data() !=
                  work.staged.candidate_blocks.data() &&
              static_cast<const void*>(result.hidden_bf16.data()) !=
                  static_cast<const void*>(work.new_rows.main_packed.data()),
          "a formal descriptor points into the workspace");

  check_selection(result, f);
  require(Fixture::prefix_written(f.hidden_out, full.dim, kFill16) &&
              Fixture::prefix_written(f.current_kv_out, L, kFill16) &&
              Fixture::prefix_written(f.selected_out, f.selected_rows,
                                      kFillI32) &&
              Fixture::prefix_written(f.blocks_out, f.block_limit, kFillI32),
          "empty step did not write all four formal prefixes");
  require(std::all_of(f.current_kv_out.begin(),
                      f.current_kv_out.begin() + static_cast<std::ptrdiff_t>(L),
                      finite_bf16),
          "empty step returned a nonfinite current KV row");
  require(f.tails_intact(),
          "public runtime step changed a state, work or output tail");
  require(all_fill16(f.t_qr_bf16),
          "ordinary public entry wrote the trace observation");
  require(std::all_of(input.begin(), input.end(),
                      [](std::uint16_t bits) { return bits == 0; }),
          "public runtime step changed the read-only input");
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
    static_assert(attn::kRatio1AttentionDim == 5120);
    static_assert(attn::kRatio1AttentionQRank == 1280);
    static_assert(attn::kRatio1AttentionHeads == 64);
    static_assert(attn::kRatio1AttentionHeadDim == 512);
    static_assert(attn::kRatio1AttentionGroups == 8);
    static_assert(attn::kRatio1AttentionORank == 1024);
    static_assert(attn::kRatio1AttentionIndexHeads == 32);
    static_assert(attn::kRatio1AttentionIndexHeadDim == 128);
    static_assert(attn::kRatio1AttentionWindow == 128);
    static_assert(attn::kRatio1AttentionTopk == 512);
    allocation_positive_controls();
    public_full_model_zero_step();
    std::cout << "P0061 public full-model ratio-1 attention runtime consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0061 public ratio-1 attention runtime consumer: "
              << error.what() << '\n';
    return 1;
  }
}
