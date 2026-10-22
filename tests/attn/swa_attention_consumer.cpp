// P0042 public-header full-model SWA consumer. One real model-sized call with
// complete weight payloads; no private header, no trace buffers, no mocks.

#include "df/attn/swa_attention.h"
#include "swa_attention_fixture.h"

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
using swa_attention_test::Fixture;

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
          "successful public SWA attention allocated storage");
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

std::uint64_t readonly_hash(const Fixture& f);

void public_full_model_call() {
  Fixture f(5120, 1280, 64, 512, 8, 1024, 0);
  f.make_public_probe();
  const std::uint64_t before = readonly_hash(f);

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  _mm_setcsr(setting);
  try {
    without_allocations([&] {
      attn::swa_attention(f.input_span(), 0, f.history_span(), f.params(),
                          f.workspace(), f.hidden_prefix(), f.current_prefix());
    });
    require(_mm_getcsr() == setting, "public SWA attention changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(readonly_hash(f) == before,
          "public SWA attention changed read-only material");
  require(f.tails_intact(), "public SWA attention changed an unused tail");
  require(std::none_of(f.hidden_prefix().begin(), f.hidden_prefix().end(),
                       [](std::uint16_t value) {
                         return value == swa_attention_test::kFill16;
                       }),
          "public SWA attention did not write the complete hidden prefix");
  require(std::none_of(f.current_prefix().begin(), f.current_prefix().end(),
                       [](std::uint16_t value) {
                         return value == swa_attention_test::kFill16;
                       }),
          "public SWA attention did not write the complete current KV prefix");
  require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(),
                      [](std::uint16_t value) {
                        return (value & 0x7F80u) != 0x7F80u;
                      }),
          "public SWA attention returned a nonfinite current KV row");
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
  hash = hash_values(hash, f.input);
  hash = hash_values(hash, f.history);
  hash = hash_values(hash, f.q_norm_weight);
  hash = hash_values(hash, f.kv_norm_weight);
  hash = hash_values(hash, f.sink);
  hash = hash_values(hash, f.wq_a_codes);
  hash = hash_values(hash, f.wq_a_scales);
  hash = hash_values(hash, f.wq_b_codes);
  hash = hash_values(hash, f.wq_b_scales);
  hash = hash_values(hash, f.wkv_codes);
  hash = hash_values(hash, f.wkv_scales);
  hash = hash_values(hash, f.wo_a_weight);
  hash = hash_values(hash, f.wo_b_codes);
  hash = hash_values(hash, f.wo_b_scales);
  return hash;
}

}  // namespace

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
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
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept {
  std::free(pointer);
}

int main() {
  try {
    static_assert(attn::kAttentionHeads == 64);
    static_assert(attn::kAttentionHeadDim == 512);
    static_assert(attn::kSwaWindow == 128);
    allocation_positive_controls();
    public_full_model_call();
    std::cout << "P0042 public full-model SWA consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0042 public SWA consumer: " << error.what() << '\n';
    return 1;
  }
}
