// P0050 public full-model compressed-KV consumer. One 512/128 call with a
// sparse single-unit column and uniform latent/norm rows; no private header,
// trace buffer or mock.

#include "df/attn/compressed_kv.h"
#include "compressed_kv_fixture.h"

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
using compressed_kv_test::Fixture;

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
          "successful public compressed-KV consumption allocated storage");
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
          static_cast<void (*)(void*, std::align_val_t) noexcept>(&::operator delete);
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
          static_cast<void* (*)(std::size_t, std::align_val_t)>(&::operator new[]);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(&::operator delete[]);
      void* pointer = allocate(96, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned_array = true;
  }
  require(aligned_array, "aligned array allocation positive control failed");
}

bool all_bytes(const std::vector<std::uint8_t>& values, std::size_t count,
               std::uint8_t bits) {
  return std::all_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(count),
                     [bits](std::uint8_t value) { return value == bits; });
}

void public_full_model_call() {
  Fixture f(attn::kCompressedKvHeadDim, attn::kCompressedKvIndexHeadDim);
  f.position = 1;
  f.set_identity_projection();
  f.set_latent_uniform(0x3F80u);
  f.set_norm_uniform(0x3F80u);
  f.reset_destinations();
  const auto latent_before = f.latent;
  const auto wk_before = f.wk;
  const auto norm_before = f.norm;

  const compressed_kv_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u;
  attn::CompressedKvLocation location{};
  _mm_setcsr(setting);
  try {
    without_allocations([&] {
      location = attn::compressed_kv(f.latent_span(), f.position, f.params(),
                                     f.workspace(), f.rows());
      require(_mm_getcsr() == setting,
              "public compressed KV changed MXCSR");
    });
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(location.group_start_position == 0 && location.cache_slot == 0,
          "position 1 did not map to group start 0 and slot 0");
  require(all_bytes(f.out_main_packed, f.main_packed_size(), 0x77u),
          "uniform unit main row did not pack as 0x77");
  require(all_bytes(f.out_main_scales, f.main_scale_size(), 0x23u),
          "unit main row did not select E4M3FN scale code 0x23");
  require(all_bytes(f.out_index_packed, f.index_packed_size(), 0x66u),
          "uniform unit index row did not pack as 0x66");
  require(all_bytes(f.out_index_scales, f.index_scale_size(), 125u),
          "unit index row did not select E8M0 scale code 125");
  require(f.tails_intact(), "public compressed KV changed a tail");
  require(f.latent == latent_before && f.wk == wk_before &&
              f.norm == norm_before,
          "public compressed KV changed read-only material");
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
    static_assert(attn::kCompressedKvHeadDim == 512);
    static_assert(attn::kCompressedKvIndexHeadDim == 128);
    static_assert(attn::kCompressedKvContext == 1'048'576);
    allocation_positive_controls();
    public_full_model_call();
    std::cout << "P0050 public full-model compressed-KV consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0050 public compressed-KV consumer: " << error.what() << '\n';
    return 1;
  }
}
