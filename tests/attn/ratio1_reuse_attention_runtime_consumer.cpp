// P0063 public-header full-model ratio-1 Reuse runtime consumer. Two real
// consecutive steps at the complete model shape consume the caller-owned state
// window and the accepted P0060 fixture with zero weight payloads. Only public
// headers are used; no private shape, trace or workspace is reached. This is a
// wiring/commit smoke, not a numeric parity claim for real weights.

#include "df/attn/ratio1_reuse_attention_runtime.h"

#include "ratio1_reuse_attention_runtime_production_fixture.h"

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
using ratio1_reuse_runtime_test::Fixture;
using ratio1_reuse_runtime_test::Shape;
using ratio1_reuse_runtime_test::kFill16;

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
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

bool all_zero_magnitude(std::span<const std::uint16_t> values) {
  return std::all_of(values.begin(), values.end(), [](std::uint16_t bits) {
    return (bits & 0x7FFFu) == 0;
  });
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t prefix, T fill) {
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                     values.end(), [fill](T value) { return value == fill; });
}

template <class T>
bool prefix_written(const std::vector<T>& values, std::size_t used, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

struct Descriptor {
  std::uint32_t next_position;
  const void* data;
  std::size_t size;
  bool operator==(const Descriptor&) const = default;
};

Descriptor describe(const attn::Ratio1ReuseAttentionRuntimeState& state) {
  return {state.next_position, state.swa_bf16.data(), state.swa_bf16.size()};
}

void check_step(const Fixture& f, std::uint32_t expected_next,
                std::span<const std::uint16_t> current,
                std::string_view label) {
  require(f.state.next_position == expected_next,
          std::string(label) + ": state position did not advance");
  require(f.state.swa_bf16.data() == f.swa.data() &&
              f.state.swa_bf16.size() == f.capacity_rows * f.shape.head_dim,
          std::string(label) + ": state window descriptor was rebound");
  const std::size_t rows = f.window_used();
  require(rows == std::min<std::size_t>(expected_next,
                                        attn::kRatio1ReuseAttentionWindow - 1),
          std::string(label) + ": committed window height is unexpected");
  require(std::equal(current.begin(), current.end(),
                     f.swa.begin() +
                         static_cast<std::ptrdiff_t>((rows - 1) *
                                                     f.shape.head_dim)),
          std::string(label) + ": current KV row was not appended");
  require(tail_is(f.swa, rows * f.shape.head_dim, kFill16),
          std::string(label) + ": state window tail changed");
  require(f.state_tail_intact(),
          std::string(label) + ": state object or window tail is inconsistent");
}

void public_full_model_zero_steps() {
  const Shape full{attn::kRatio1ReuseAttentionDim,
                   attn::kRatio1ReuseAttentionQRank,
                   attn::kRatio1ReuseAttentionHeads,
                   attn::kRatio1ReuseAttentionHeadDim,
                   attn::kRatio1ReuseAttentionGroups,
                   attn::kRatio1ReuseAttentionORank};
  Fixture f(full, 0, 3, 1);
  f.make_public_probe();
  f.reset_destinations();

  const auto input_before = f.base.input;
  const auto packed_before = f.base.main_packed;
  const auto scales_before = f.base.main_scales;
  const auto selected_before = f.base.selected;
  const Descriptor original = describe(f.state);
  require(original.size == 3 * full.head_dim,
          "consumer fixture did not expose the requested window capacity");

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;

  std::vector<std::uint16_t> first_current;
  _mm_setcsr(setting);
  try {
    without_allocations([&] {
      attn::ratio1_reuse_attention_step(
          f.input_span(), 0, f.state, f.shared(), f.selection(), f.params(),
          f.workspace(), f.hidden_full(), f.current_full());
      require(_mm_getcsr() == setting, "public runtime step changed MXCSR");
    });
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(describe(f.state).data == original.data &&
              describe(f.state).size == original.size,
          "first step rebound the original state window");
  check_step(f, 1, f.current_prefix(), "first");
  require(f.window_used() == 1,
          "first step from the canonical empty state did not use one row");
  require(std::equal(f.current_prefix().begin(), f.current_prefix().end(),
                     f.swa.begin()),
          "first step did not store its current KV row");
  first_current.assign(f.swa.begin(),
                       f.swa.begin() +
                           static_cast<std::ptrdiff_t>(full.head_dim));
  require(all_zero_magnitude(f.hidden_prefix()) &&
              all_zero_magnitude(f.current_prefix()),
          "zero-parameter first step did not produce zero outputs");
  require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(),
                      finite_bf16),
          "first step returned a nonfinite current KV row");
  require(tail_is(f.base.hidden_out, full.dim, kFill16) &&
              tail_is(f.base.current_kv_out, full.head_dim, kFill16),
          "first step changed an output tail");
  require(prefix_written(f.base.hidden_out, full.dim, kFill16) &&
              prefix_written(f.base.current_kv_out, full.head_dim, kFill16),
          "first step left a formal output untouched");
  require(f.base.input == input_before &&
              f.base.main_packed == packed_before &&
              f.base.main_scales == scales_before &&
              f.base.selected == selected_before,
          "first step changed read-only material");
  require(f.tails_intact(), "first step changed a protected tail");

  f.advance();
  f.reset_destinations();
  const auto selected_second = f.base.selected;
  require(f.p == 1 && f.rows == 2 && f.selected_rows == 2,
          "second-step geometry did not follow the committed state");

  _mm_setcsr(setting);
  try {
    without_allocations([&] {
      attn::ratio1_reuse_attention_step(
          f.input_span(), 1, f.state, f.shared(), f.selection(), f.params(),
          f.workspace(), f.hidden_full(), f.current_full());
      require(_mm_getcsr() == setting, "public runtime step changed MXCSR");
    });
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(describe(f.state).data == original.data &&
              describe(f.state).size == original.size,
          "second step rebound the original state window");
  check_step(f, 2, f.current_prefix(), "second");
  require(f.window_used() == 2, "second step did not extend the window");
  require(std::equal(first_current.begin(), first_current.end(), f.swa.begin()),
          "second step did not keep the committed window row");
  require(std::equal(
              f.current_prefix().begin(), f.current_prefix().end(),
              f.swa.begin() + static_cast<std::ptrdiff_t>(full.head_dim)),
          "second step did not append its current KV row");
  require(all_zero_magnitude(f.hidden_prefix()) &&
              all_zero_magnitude(f.current_prefix()),
          "zero-parameter second step did not produce zero outputs");
  require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(),
                      finite_bf16),
          "second step returned a nonfinite current KV row");
  require(tail_is(f.base.hidden_out, full.dim, kFill16) &&
              tail_is(f.base.current_kv_out, full.head_dim, kFill16) &&
              tail_is(f.swa, 2 * full.head_dim, kFill16),
          "second step changed a protected tail");
  require(prefix_written(f.base.hidden_out, full.dim, kFill16) &&
              prefix_written(f.base.current_kv_out, full.head_dim, kFill16),
          "second step left a formal output untouched");
  require(f.base.input == input_before &&
              f.base.main_packed == packed_before &&
              f.base.main_scales == scales_before &&
              f.base.selected == selected_second,
          "second step changed read-only material");
  require(f.tails_intact(), "second step changed a protected tail");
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
    static_assert(attn::kRatio1ReuseAttentionDim == 5120);
    static_assert(attn::kRatio1ReuseAttentionQRank == 1280);
    static_assert(attn::kRatio1ReuseAttentionHeads == 64);
    static_assert(attn::kRatio1ReuseAttentionHeadDim == 512);
    static_assert(attn::kRatio1ReuseAttentionGroups == 8);
    static_assert(attn::kRatio1ReuseAttentionORank == 1024);
    static_assert(attn::kRatio1ReuseAttentionWindow == 128);
    static_assert(attn::kRatio1ReuseAttentionTopk == 512);
    allocation_positive_controls();
    public_full_model_zero_steps();
    std::cout << "P0063 public full-model ratio-1 Reuse runtime consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0063 public ratio-1 Reuse runtime consumer: " << error.what()
              << '\n';
    return 1;
  }
}
