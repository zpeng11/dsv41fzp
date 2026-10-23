// P0043 public-header full-model SWA-sublayer consumer. One real model-sized
// call with complete weight payloads; no private header, no trace buffers, no
// mocks.

#include "df/attn/swa_sublayer.h"
#include "swa_sublayer_fixture.h"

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
namespace core = df::core;
using swa_sublayer_test::Fixture;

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
          "successful public SWA sublayer allocated storage");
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
  hash = hash_values(hash, f.incoming_pre);
  hash = hash_values(hash, f.fn);
  hash = hash_values(hash, f.scale);
  hash = hash_values(hash, f.base);
  hash = hash_values(hash, f.norm_weight);
  hash = hash_values(hash, f.swa.input);
  hash = hash_values(hash, f.swa.history);
  hash = hash_values(hash, f.swa.q_norm_weight);
  hash = hash_values(hash, f.swa.kv_norm_weight);
  hash = hash_values(hash, f.swa.sink);
  hash = hash_values(hash, f.swa.wq_a_codes);
  hash = hash_values(hash, f.swa.wq_a_scales);
  hash = hash_values(hash, f.swa.wq_b_codes);
  hash = hash_values(hash, f.swa.wq_b_scales);
  hash = hash_values(hash, f.swa.wkv_codes);
  hash = hash_values(hash, f.swa.wkv_scales);
  hash = hash_values(hash, f.swa.wo_a_weight);
  hash = hash_values(hash, f.swa.wo_b_codes);
  hash = hash_values(hash, f.swa.wo_b_scales);
  return hash;
}

bool finite_bf16(std::uint16_t value) { return (value & 0x7F80u) != 0x7F80u; }
bool finite_fp32(std::uint32_t value) {
  return (value & 0x7FFFFFFFu) < 0x7F800000u;
}

void public_full_model_call() {
  Fixture f(5120, 1280, 64, 512, 8, 1024, 0);
  f.make_public_probe();
  const std::uint64_t before = readonly_hash(f);

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  _mm_setcsr(setting);
  std::array<std::uint32_t, core::kMhcCopies> next_pre{};
  try {
    without_allocations([&] {
      next_pre = attn::swa_sublayer(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          f.params(), f.workspace(), f.out_prefix(), f.current_prefix());
    });
    require(_mm_getcsr() == setting, "public SWA sublayer changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(readonly_hash(f) == before,
          "public SWA sublayer changed read-only material");
  require(f.tails_intact(), "public SWA sublayer changed an unused tail");
  require(std::none_of(f.out_prefix().begin(), f.out_prefix().end(),
                       [](std::uint16_t value) {
                         return value == swa_sublayer_test::kFill16;
                       }),
          "public SWA sublayer did not write the complete residual prefix");
  require(std::none_of(f.current_prefix().begin(), f.current_prefix().end(),
                       [](std::uint16_t value) {
                         return value == swa_sublayer_test::kFill16;
                       }),
          "public SWA sublayer did not write the complete current KV prefix");
  require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(),
                      finite_bf16),
          "public SWA sublayer returned a nonfinite current KV row");
  require(std::all_of(f.out_prefix().begin(), f.out_prefix().end(), finite_bf16),
          "public SWA sublayer returned a nonfinite residual row");
  require(std::all_of(next_pre.begin(), next_pre.end(), finite_fp32),
          "public SWA sublayer returned a nonfinite next pre");
  require(std::any_of(next_pre.begin(), next_pre.end(),
                      [](std::uint32_t value) { return value != 0; }),
          "public SWA sublayer did not produce the next pre");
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
    static_assert(attn::kAttentionHeads == 64);
    static_assert(attn::kAttentionHeadDim == 512);
    static_assert(attn::kSwaWindow == 128);
    static_assert(core::kMhcCopies == 4);
    allocation_positive_controls();
    public_full_model_call();
    std::cout << "P0043 public full-model SWA sublayer consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0043 public sublayer consumer: " << error.what() << '\n';
    return 1;
  }
}
