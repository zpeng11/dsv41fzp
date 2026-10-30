// P0056 public production consumer: complete model shapes and zero/shared
// materials at positions zero and one. Only the public production header (and
// the shared fixture that includes it) is used.
//
// These are structural scalar smoke calls. They check descriptor borrowing,
// protected tails, read-only stability and allocation freedom; they do not
// establish large-weight numerical parity.

#include "reindex_indexer_production_fixture.h"

#include "df/attn/reindex_indexer.h"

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
using reindex_indexer_test::ReindexArena;
using reindex_indexer_test::ReindexInputs;
using reindex_indexer_test::ReindexShape;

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
          "public consumption allocated storage");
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
bool any_not_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

void reindex_call(bool zero, std::uint32_t position) {
  ReindexInputs inputs(ReindexShape{attn::kFullIndexerDim,
                                    attn::kFullIndexerQRank,
                                    attn::kFullIndexerHeads,
                                    attn::kFullIndexerIndexHeadDim},
                       position);
  if (zero) inputs.zero_material();
  ReindexArena arena(inputs);
  arena.reset();
  const ReindexInputs before = inputs;

  std::span<const std::int32_t> result{};
  without_allocations([&] {
    result = attn::reindex_indexer(inputs.x_span(), inputs.qr_span(),
                                   inputs.position, inputs.history(),
                                   inputs.pool(), inputs.params(),
                                   arena.workspace(), arena.selected_out());
  });

  const std::size_t rows = inputs.rows();
  const std::size_t expected = std::min<std::size_t>(attn::kFullIndexerTopk,
                                                     rows);
  const std::size_t block_count = inputs.block_count();

  require(inputs.readonly_equal(before),
          "public reindex call changed read-only material");
  require(result.data() == arena.selected_out_exact().data() &&
              result.size() == expected,
          "public selected descriptor does not borrow the formal prefix");
  require(arena.tails_intact(),
          "public reindex call changed an unused tail");

  for (std::size_t index = 0; index < expected; ++index) {
    const std::int32_t slot = result[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < rows,
            "public selection contains an out-of-range slot");
    if (index != 0)
      require(result[index - 1] < slot,
              "public selection is not strictly ascending");
    require(slot == static_cast<std::int32_t>(index),
            "complete visible history was not returned in slot order");
  }
  require(inputs.pool().visible_rows == rows,
          "public pool visible rows are unexpected");
  require(inputs.pool().position == position,
          "public pool position is unexpected");
  require(!inputs.pool().blocks.empty() &&
              inputs.pool().blocks.back() ==
                  static_cast<std::int32_t>(block_count - 1),
          "public pool did not pin the latest visible block");

  require(any_not_fill(arena.work_pool_score, inputs.pool_size(),
                       reindex_indexer_test::kFill16),
          "public reindex call left every pool score untouched");
  for (std::size_t index = 0; index < inputs.pool_size(); ++index)
    require(finite_bf16(arena.work_pool_score[index]),
            "public reindex call produced a non-finite pool score");
  require(any_not_fill(arena.work_projected, inputs.q_width(),
                       reindex_indexer_test::kFill16),
          "public reindex call left the projection workspace untouched");
}

}  // namespace

namespace {
[[gnu::noinline]] void free_storage(void* pointer) noexcept { std::free(pointer); }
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
    allocation_positive_controls();
    static_assert(attn::kFullIndexerDim == 5120);
    static_assert(attn::kFullIndexerQRank == 1280);
    static_assert(attn::kFullIndexerHeads == 32);
    static_assert(attn::kFullIndexerIndexHeadDim == 128);
    static_assert(attn::kFullIndexerContext == 1'048'576);
    for (const bool zero : {true, false})
      for (const std::uint32_t position : {0u, 1u})
        reindex_call(zero, position);
    std::cout << "P0056 public reindex indexer consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P0056 public reindex indexer consumer: " << error.what()
              << '\n';
    return 1;
  }
}
