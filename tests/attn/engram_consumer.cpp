// P0045 public-header full-model Engram consumer. One real model-sized call
// with a complete sparse zero baseline weight payload; no private header, no
// trace buffers, no mocks.

#include "df/attn/engram.h"
#include "engram_fixture.h"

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
using engram_test::Fixture;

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
          "successful public Engram consumption allocated storage");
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
          static_cast<void (*)(void*, std::align_val_t) noexcept>(&::operator delete);
      void* pointer = allocate(64, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned = true;
  }
  require(aligned, "aligned allocation positive control failed");
}

template <class T>
std::uint64_t hash_values(std::uint64_t hash, const std::vector<T>& values) {
  for (const T value : values) {
    hash ^= static_cast<std::uint64_t>(value);
    hash *= 1099511628211ull;
  }
  return hash;
}

std::uint64_t readonly_hash(const Fixture& f) {
  std::uint64_t hash = 1469598103934665603ull;
  hash = hash_values(hash, f.residual);
  hash = hash_values(hash, f.hash_ids);
  hash = hash_values(hash, f.row_codes);
  hash = hash_values(hash, f.row_scales);
  hash = hash_values(hash, f.wkv_codes);
  hash = hash_values(hash, f.wkv_scales);
  hash = hash_values(hash, f.q_weight);
  hash = hash_values(hash, f.k_weight);
  return hash;
}

bool finite_bf16(std::uint16_t value) { return (value & 0x7F80u) != 0x7F80u; }

template <class T>
bool any_not_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

void public_full_model_call() {
  Fixture f(engram_test::kModelD, engram_test::kModelC, engram_test::kModelJ,
            true);
  f.reset_destinations();
  const std::uint64_t before = readonly_hash(f);

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  _mm_setcsr(setting);
  try {
    without_allocations([&] {
      attn::engram_consume(f.residual_span(), f.params(), f.workspace(),
                           f.out_prefix());
    });
    require(_mm_getcsr() == setting, "public Engram consumption changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(readonly_hash(f) == before,
          "public Engram consumption changed read-only material");
  require(f.tails_intact(), "public Engram consumption changed an unused tail");
  require(std::none_of(f.out_prefix().begin(), f.out_prefix().end(),
                       [](std::uint16_t value) {
                         return value == engram_test::kFill16;
                       }),
          "public Engram consumption did not write the complete residual prefix");
  require(std::all_of(f.out_prefix().begin(), f.out_prefix().end(), finite_bf16),
          "public Engram consumption returned a nonfinite residual row");
  require(std::equal(f.out_prefix().begin(), f.out_prefix().end(),
                     f.residual.begin()) == false,
          "public Engram consumption did not apply the gated value update");
  require(any_not_fill(f.rows_bf16, engram_test::kModelK,
                       engram_test::kFill16),
          "public Engram consumption did not write rows_bf16");
  require(any_not_fill(f.kv_bf16, engram_test::kModelN,
                       engram_test::kFill16),
          "public Engram consumption did not write kv_bf16");
  require(any_not_fill(f.merged_bits, engram_test::kH * engram_test::kModelD,
                       engram_test::kFill32),
          "public Engram consumption did not write merged_bits");
}

}  // namespace

namespace {
// Keep the counting delete out of inlined destructors so the compiler does not
// pair its std::free with an unrelated allocation function.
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
    static_assert(engram_test::kH == 4);
    static_assert(engram_test::kModelK == 6144);
    static_assert(engram_test::kModelN == 25600);
    allocation_positive_controls();
    public_full_model_call();
    std::cout << "P0045 public full-model Engram consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0045 public Engram consumer: " << error.what() << '\n';
    return 1;
  }
}
