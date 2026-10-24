// P0044 public-header full-model SWA-Block consumer. One real model-sized
// call with complete zero payloads; no private header, no trace buffers and no
// mocks. The private contract and environment suites live separately.

#include "df/block/swa_block.h"
#include "swa_block_fixture.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string_view>
#include <xmmintrin.h>

namespace {

namespace core = df::core;
using swa_block_test::Fixture;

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
          "successful public SWA Block allocated storage");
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

bool finite_bf16(std::uint16_t value) { return (value & 0x7F80u) != 0x7F80u; }
bool finite_fp32(std::uint32_t value) {
  return (value & 0x7FFFFFFFu) < 0x7F800000u;
}

void public_full_model_call() {
  Fixture fixture(swa_block_test::kPublicShape, 0, false);
  fixture.make_shared_zero_weights();
  fixture.reset_destinations();
  const Fixture before = fixture;

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  _mm_setcsr(setting);
  std::array<std::uint32_t, core::kMhcCopies> next_pre{};
  try {
    without_allocations([&] {
      next_pre = df::block::swa_block(
          fixture.residual_span(), fixture.incoming_span(), fixture.position,
          fixture.history_span(), fixture.params(), fixture.workspace(),
          fixture.out_prefix(), fixture.current_prefix());
    });
    require(_mm_getcsr() == setting, "public SWA Block changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(fixture.readonly_equal(before),
          "public SWA Block changed read-only material");
  require(fixture.tails_intact(), "public SWA Block changed an unused tail");
  require(std::none_of(fixture.out_prefix().begin(),
                       fixture.out_prefix().end(),
                       [](std::uint16_t value) {
                         return value == swa_block_test::kFill16;
                       }),
          "public SWA Block did not write the complete residual prefix");
  require(std::none_of(fixture.current_prefix().begin(),
                       fixture.current_prefix().end(),
                       [](std::uint16_t value) {
                         return value == swa_block_test::kFill16;
                       }),
          "public SWA Block did not write the complete current KV prefix");
  require(std::all_of(fixture.out_prefix().begin(),
                      fixture.out_prefix().end(), finite_bf16),
          "public SWA Block returned a nonfinite residual row");
  require(std::all_of(fixture.current_prefix().begin(),
                      fixture.current_prefix().end(), finite_bf16),
          "public SWA Block returned a nonfinite current KV row");
  require(std::all_of(next_pre.begin(), next_pre.end(), finite_fp32),
          "public SWA Block returned a nonfinite next pre");
  require(std::any_of(next_pre.begin(), next_pre.end(),
                      [](std::uint32_t value) { return value != 0; }),
          "public SWA Block did not produce the next pre");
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
void operator delete(void* pointer, std::size_t) noexcept { free_storage(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { free_storage(pointer); }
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
    static_assert(df::attn::kAttentionHeads == 64);
    static_assert(df::attn::kAttentionHeadDim == 512);
    static_assert(df::attn::kSwaWindow == 128);
    static_assert(core::kMhcCopies == 4);
    allocation_positive_controls();
    public_full_model_call();
    std::cout << "P0044 public full-model SWA Block consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0044 public Block consumer: " << error.what() << '\n';
    return 1;
  }
}
