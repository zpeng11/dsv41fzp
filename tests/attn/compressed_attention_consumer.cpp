// P0052 public-header full-model compressed-attention consumer. One real
// model-sized ordinary call with complete weight payloads and a non-empty
// explicit two-way history; no private header, trace buffers or mocks.

#include "df/attn/compressed_attention.h"
#include "compressed_attention_fixture.h"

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
using compressed_attention_test::Fixture;
using compressed_attention_test::Shape;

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
          "successful public compressed attention allocated storage");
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
      void* pointer = allocate(32);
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
  for (const auto value : values) {
    hash ^= static_cast<std::uint64_t>(value) + 0x9E3779B97F4A7C15ull +
            (hash << 6) + (hash >> 2);
  }
  return hash;
}

std::uint64_t readonly_hash(const Fixture& f) {
  std::uint64_t hash = 0xCBF29CE484222325ull;
  hash = hash_values(hash, f.input);
  hash = hash_values(hash, f.swa);
  hash = hash_values(hash, f.main_packed);
  hash = hash_values(hash, f.main_scales);
  hash = hash_values(hash, f.index_packed);
  hash = hash_values(hash, f.index_scales);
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
  hash = hash_values(hash, f.index_wq_b_codes);
  hash = hash_values(hash, f.index_wq_b_scales);
  hash = hash_values(hash, f.index_weights_proj);
  return hash;
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

void public_full_model_call() {
  Fixture f(attn::kCompressedAttentionDim, attn::kCompressedAttentionQRank,
            attn::kCompressedAttentionHeads, attn::kCompressedAttentionHeadDim,
            attn::kCompressedAttentionGroups, attn::kCompressedAttentionORank,
            attn::kCompressedAttentionIndexHeads,
            attn::kCompressedAttentionIndexHeadDim, 3);
  f.make_public_probe();
  require(!f.swa.empty() && !f.main_packed.empty() && !f.index_packed.empty(),
          "the public consumer requires a non-empty two-way history");
  const std::uint64_t before = readonly_hash(f);

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  _mm_setcsr(setting);
  try {
    without_allocations([&] {
      attn::compressed_attention(
          f.input_span(), f.position, f.history(), f.params(), f.workspace(),
          f.hidden_prefix(), f.current_prefix());
    });
    require(_mm_getcsr() == setting,
            "public compressed attention changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(readonly_hash(f) == before,
          "public compressed attention changed read-only material");
  require(f.tails_intact(),
          "public compressed attention changed an unused tail");
  require(std::none_of(f.hidden_prefix().begin(), f.hidden_prefix().end(),
                       [](std::uint16_t value) {
                         return value == compressed_attention_test::kFill16;
                       }),
          "public compressed attention did not write the complete hidden prefix");
  require(std::none_of(f.current_prefix().begin(), f.current_prefix().end(),
                       [](std::uint16_t value) {
                         return value == compressed_attention_test::kFill16;
                       }),
          "public compressed attention did not write the complete current KV prefix");
  require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(),
                      finite_bf16),
          "public compressed attention returned a nonfinite current KV row");
  require(std::any_of(f.work_selected.begin(),
                      f.work_selected.begin() +
                          static_cast<std::ptrdiff_t>(f.selected_rows),
                      [](std::int32_t slot) { return slot >= 0; }),
          "public compressed attention did not consume a compressed slot");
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
    static_assert(attn::kCompressedAttentionDim == 5120);
    static_assert(attn::kCompressedAttentionQRank == 1280);
    static_assert(attn::kCompressedAttentionHeads == 64);
    static_assert(attn::kCompressedAttentionHeadDim == 512);
    static_assert(attn::kCompressedAttentionGroups == 8);
    static_assert(attn::kCompressedAttentionORank == 1024);
    static_assert(attn::kCompressedAttentionIndexHeads == 32);
    static_assert(attn::kCompressedAttentionIndexHeadDim == 128);
    static_assert(attn::kCompressedAttentionWindow == 128);
    static_assert(attn::kCompressedAttentionTopk == 512);
    allocation_positive_controls();
    public_full_model_call();
    std::cout << "P0052 public full-model compressed attention consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0052 public compressed attention consumer: "
              << error.what() << '\n';
    return 1;
  }
}
