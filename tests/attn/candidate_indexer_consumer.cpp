// P0055 public production consumer: complete model shapes, zero/shared
// materials at positions zero and one, and only the public production headers
// or the shared fixture that includes them.
//
// These are structural scalar smoke calls. They check descriptor borrowing,
// protected tails, read-only stability and allocation freedom; they do not
// establish large-weight numerical parity.

#include "candidate_indexer_production_fixture.h"
#include "df/attn/candidate_indexer.h"
#include "df/attn/ratio1_index_k.h"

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
using candidate_indexer_test::CandidateArena;
using candidate_indexer_test::CandidateInputs;
using candidate_indexer_test::CandidateShape;
using candidate_indexer_test::Ratio1Arena;
using candidate_indexer_test::Ratio1Inputs;
using candidate_indexer_test::Ratio1Shape;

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

void ratio1_call(bool zero, std::uint32_t position) {
  Ratio1Inputs inputs(Ratio1Shape{attn::kRatio1IndexKDim,
                                  attn::kRatio1IndexKHeadDim,
                                  attn::kRatio1IndexKIndexHeadDim},
                      position);
  if (zero) inputs.zero_material();
  Ratio1Arena arena(inputs);
  arena.reset();
  const Ratio1Inputs before = inputs;

  attn::Ratio1IndexKRow row{};
  without_allocations([&] {
    row = attn::ratio1_index_k(inputs.x_span(), inputs.position, inputs.params(),
                               arena.workspace(), arena.packed_out(),
                               arena.scales_out());
  });

  require(inputs.readonly_equal(before),
          "public ratio-1 call changed read-only material");
  require(row.position == position,
          "public ratio-1 row position is unexpected");
  const std::size_t packed_size = attn::kRatio1IndexKIndexHeadDim / 2;
  const std::size_t scale_size = attn::kRatio1IndexKIndexHeadDim / 32;
  require(row.packed.data() == arena.packed_out_exact().data() &&
              row.packed.size() == packed_size,
          "public ratio-1 packed descriptor does not borrow the formal prefix");
  require(row.scales.data() == arena.scales_out_exact().data() &&
              row.scales.size() == scale_size,
          "public ratio-1 scale descriptor does not borrow the formal prefix");
  require(arena.tails_intact(),
          "public ratio-1 call changed an unused tail");
  require(any_not_fill(arena.work_projected,
                       attn::kRatio1IndexKHeadDim,
                       candidate_indexer_test::kFill16),
          "public ratio-1 call left the projection workspace untouched");
  require(any_not_fill(arena.out_packed, packed_size,
                       candidate_indexer_test::kFill8),
          "public ratio-1 call left the formal packing untouched");
}

void candidate_call(bool zero, std::uint32_t position) {
  CandidateInputs inputs(CandidateShape{attn::kFullIndexerDim,
                                        attn::kFullIndexerQRank,
                                        attn::kFullIndexerHeads,
                                        attn::kFullIndexerIndexHeadDim},
                         position);
  if (zero) inputs.zero_material();
  CandidateArena arena(inputs);
  arena.reset();
  const CandidateInputs before = inputs;

  attn::CandidateIndexerOutput output{};
  without_allocations([&] {
    output = attn::candidate_indexer(
        inputs.x_span(), inputs.qr_span(), inputs.position, inputs.history(),
        inputs.params(), arena.workspace(), arena.selected_out(),
        arena.blocks_out());
  });

  const std::size_t rows = inputs.rows();
  const std::size_t expected_selected = std::min<std::size_t>(
      attn::kFullIndexerTopk, rows);
  const std::size_t block_count =
      (rows + candidate_indexer_test::kBlockSize - 1) /
      candidate_indexer_test::kBlockSize;
  const std::size_t block_limit =
      std::min(candidate_indexer_test::kTopkBlocks, block_count);

  require(inputs.readonly_equal(before),
          "public candidate call changed read-only material");
  require(output.selected.data() == arena.selected_out_exact().data() &&
              output.selected.size() == expected_selected,
          "public selected descriptor does not borrow the formal prefix");
  require(output.pool.blocks.data() == arena.blocks_out_exact().data() &&
              output.pool.blocks.size() == block_limit,
          "public pool descriptor does not borrow the formal prefix");
  require(output.pool.position == position,
          "public pool position is unexpected");
  require(output.pool.visible_rows == rows,
          "public pool visible rows are unexpected");
  require(arena.tails_intact(),
          "public candidate call changed an unused tail");

  for (std::size_t index = 0; index < expected_selected; ++index) {
    const std::int32_t slot = output.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < rows,
            "public selection contains an out-of-range slot");
    if (index != 0)
      require(output.selected[index - 1] < slot,
              "public selection is not strictly ascending");
    require(slot == static_cast<std::int32_t>(index),
            "complete visible history was not returned in slot order");
  }
  for (std::size_t index = 0; index < block_limit; ++index) {
    const std::int32_t block = output.pool.blocks[index];
    require(block >= 0 && static_cast<std::size_t>(block) < block_count,
            "public pool contains an out-of-range block");
    if (index != 0)
      require(output.pool.blocks[index - 1] < block,
              "public pool is not strictly ascending");
  }
  require(std::find(output.pool.blocks.begin(), output.pool.blocks.end(),
                    static_cast<std::int32_t>(block_count - 1)) !=
              output.pool.blocks.end(),
          "public pool did not pin the latest visible block");

  require(any_not_fill(arena.work_score, rows,
                       candidate_indexer_test::kFill16),
          "public candidate call left every score untouched");
  for (std::size_t index = 0; index < rows; ++index)
    require(finite_bf16(arena.work_score[index]),
            "public candidate call produced a non-finite score");
  require(any_not_fill(arena.work_block_score, block_count,
                       candidate_indexer_test::kFill16),
          "public candidate call left every block score untouched");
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
    static_assert(attn::kRatio1IndexKDim == 5120);
    static_assert(attn::kRatio1IndexKHeadDim == 512);
    static_assert(attn::kRatio1IndexKIndexHeadDim == 128);
    static_assert(attn::kRatio1IndexKContext == 1'048'576);
    static_assert(attn::kFullIndexerDim == 5120);
    static_assert(attn::kFullIndexerQRank == 1280);
    static_assert(attn::kFullIndexerHeads == 32);
    static_assert(attn::kFullIndexerIndexHeadDim == 128);
    static_assert(attn::kFullIndexerContext == 1'048'576);
    for (const bool zero : {true, false})
      for (const std::uint32_t position : {0u, 1u}) {
        ratio1_call(zero, position);
        candidate_call(zero, position);
      }
    std::cout << "P0055 public candidate indexer consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P0055 public candidate indexer consumer: " << error.what()
              << '\n';
    return 1;
  }
}
