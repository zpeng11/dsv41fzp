// P0057 public ratio-1 consumer. Fixed model shape, zero/shared read-only
// material, positions 0/1, structural smoking only: descriptor borrowing,
// tails, read-only stability and allocation freedom. No large-weight parity.
// The fixture includes only the public production header.

#include "df/attn/ratio1_kv.h"
#include "ratio1_kv_production_fixture.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace attn = df::attn;
using ratio1_kv_fixture::Arena;
using ratio1_kv_fixture::Inputs;

constexpr std::size_t kDim = 5120;
constexpr std::size_t kHeadDim = 512;
constexpr std::size_t kIndexHeadDim = 128;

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
          "public ratio-1 consumption allocated storage");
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

void public_call(bool zero, bool shared, std::uint32_t position) {
  Inputs inputs(kDim, kHeadDim, kIndexHeadDim);
  inputs.position = position;
  if (zero) inputs.zero_material();
  if (shared)
    std::fill(inputs.x.begin(), inputs.x.end(), std::uint16_t{0x3F80u});

  std::vector<std::uint16_t> shared_material;
  if (shared)
    shared_material.assign(kHeadDim * kDim, std::uint16_t{0x3F80u});

  attn::Ratio1KvParams params = inputs.params();
  if (shared)
    params = {std::span<const std::uint16_t>(shared_material.data(),
                                             kHeadDim * kDim),
              std::span<const std::uint16_t>(shared_material.data(), kHeadDim),
              std::span<const std::uint16_t>(shared_material.data(),
                                             kIndexHeadDim * kHeadDim),
              std::span<const std::uint16_t>(shared_material.data(),
                                             kIndexHeadDim)};

  Arena arena(inputs);
  arena.reset();
  const Inputs before = inputs;
  const std::vector<std::uint16_t> shared_before = shared_material;

  attn::Ratio1KvResult result{};
  without_allocations([&] {
    result = attn::ratio1_kv(inputs.x_span(), inputs.position, params,
                             arena.workspace(), arena.rows());
  });

  require(inputs.readonly_equal(before),
          "public ratio-1 call changed read-only material");
  require(shared_material == shared_before,
          "public ratio-1 call changed shared read-only material");
  require(result.position == position,
          "public ratio-1 result position is unexpected");

  const std::size_t main_packed = ratio1_kv_fixture::main_packed_size(kHeadDim);
  const std::size_t main_scales = ratio1_kv_fixture::main_scale_size(kHeadDim);
  const std::size_t index_packed =
      ratio1_kv_fixture::index_packed_size(kIndexHeadDim);
  const std::size_t index_scales =
      ratio1_kv_fixture::index_scale_size(kIndexHeadDim);

  require(result.main_packed.data() == arena.out_main_packed.data() &&
              result.main_packed.size() == main_packed,
          "public main packed descriptor does not borrow the formal prefix");
  require(result.main_scales.data() == arena.out_main_scales.data() &&
              result.main_scales.size() == main_scales,
          "public main scale descriptor does not borrow the formal prefix");
  require(result.index_packed.data() == arena.out_index_packed.data() &&
              result.index_packed.size() == index_packed,
          "public index packed descriptor does not borrow the formal prefix");
  require(result.index_scales.data() == arena.out_index_scales.data() &&
              result.index_scales.size() == index_scales,
          "public index scale descriptor does not borrow the formal prefix");
  require(result.main_packed.data() != arena.st_main_packed.data() &&
              result.index_packed.data() != arena.st_index_packed.data(),
          "public descriptors point into the staged workspace");
  require(arena.tails_intact(),
          "public ratio-1 call changed an unused tail");
  require(ratio1_kv_fixture::any_not_fill(arena.out_main_packed, main_packed,
                                          ratio1_kv_fixture::kFill8) &&
              ratio1_kv_fixture::any_not_fill(arena.out_main_scales,
                                              main_scales,
                                              ratio1_kv_fixture::kFill8) &&
              ratio1_kv_fixture::any_not_fill(arena.out_index_packed,
                                              index_packed,
                                              ratio1_kv_fixture::kFill8) &&
              ratio1_kv_fixture::any_not_fill(arena.out_index_scales,
                                              index_scales,
                                              ratio1_kv_fixture::kFill8),
          "public ratio-1 call left a formal row untouched");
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
    static_assert(attn::kRatio1KvDim == 5120);
    static_assert(attn::kRatio1KvHeadDim == 512);
    static_assert(attn::kRatio1KvIndexHeadDim == 128);
    static_assert(attn::kRatio1KvContext == 1'048'576);
    allocation_positive_controls();
    for (const bool shared : {false, true})
      for (const std::uint32_t position : {0u, 1u})
        public_call(!shared, shared, position);
    std::cout << "P0057 public ratio-1 KV consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0057 public ratio-1 KV consumer: " << error.what() << '\n';
    return 1;
  }
}
