// P0058 public ratio-1 Full attention consumer. One real model shape only:
// zero or fully shared read-only material, positions 0/1, structural smoking
// of descriptor borrowing, pool position/visible rows, tail protection and
// allocation freedom. The fixture includes only the public production header;
// no private header, trace buffer or mock is used.

#include "df/attn/ratio1_attention.h"
#include "ratio1_attention_production_fixture.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
using ratio1_attention_test::Arena;
using ratio1_attention_test::Inputs;
using ratio1_attention_test::SharedReadonly;
using ratio1_attention_test::Shape;

constexpr Shape kModelShape{attn::kRatio1AttentionDim,
                            attn::kRatio1AttentionQRank,
                            attn::kRatio1AttentionHeads,
                            attn::kRatio1AttentionHeadDim,
                            attn::kRatio1AttentionGroups,
                            attn::kRatio1AttentionORank,
                            attn::kRatio1AttentionIndexHeads,
                            attn::kRatio1AttentionIndexHeadDim};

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
          "public ratio-1 attention allocated storage");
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

template <class T>
std::uint64_t hash_values(std::uint64_t hash, const std::vector<T>& values) {
  for (const auto value : values) {
    hash ^= static_cast<std::uint64_t>(value) + 0x9E3779B97F4A7C15ull +
            (hash << 6) + (hash >> 2);
  }
  return hash;
}

std::uint64_t readonly_hash(const Inputs& f) {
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

template <class T>
bool prefix_written(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

void check_selection(const attn::Ratio1AttentionResult& result,
                     const Arena& arena, std::uint32_t position,
                     std::string_view label) {
  const std::size_t rows = arena.geo.rows;
  const std::size_t selected = result.selection.selected.size();
  require(selected == arena.geo.selected_rows,
          std::string(label) + ": selected size is not M");
  for (std::size_t index = 0; index < selected; ++index) {
    const std::int32_t slot = result.selection.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < rows,
            std::string(label) + ": selected slot is outside visible rows");
    require(index == 0 || slot > result.selection.selected[index - 1],
            std::string(label) + ": selected slots are not strictly ascending");
  }
  require(result.selection.pool.position == position,
          std::string(label) + ": pool position is unexpected");
  require(result.selection.pool.visible_rows == rows,
          std::string(label) + ": pool visible rows are unexpected");
  const std::size_t blocks = result.selection.pool.blocks.size();
  require(blocks == arena.geo.block_limit,
          std::string(label) + ": pool block count is not P");
  for (std::size_t index = 0; index < blocks; ++index) {
    const std::int32_t block = result.selection.pool.blocks[index];
    require(block >= 0 &&
                static_cast<std::size_t>(block) < arena.geo.block_count,
            std::string(label) + ": pool block id is outside the block grid");
    require(index == 0 || block > result.selection.pool.blocks[index - 1],
            std::string(label) + ": pool block ids are not strictly ascending");
  }
}

void run_case(bool shared, std::uint32_t position) {
  Inputs inputs(kModelShape, position);
  if (!shared) inputs.zero_weights();
  std::optional<SharedReadonly> shared_material;
  if (shared) shared_material.emplace(kModelShape, position);
  Arena arena(inputs);
  arena.reset();

  std::span<const std::uint16_t> input = inputs.input_span();
  attn::Ratio1AttentionHistory history = inputs.history();
  attn::Ratio1AttentionParams params = inputs.params();
  std::vector<std::uint64_t> shared_before;
  std::uint64_t readonly_before = 0;
  if (shared) {
    input = shared_material->input_span();
    history = shared_material->history();
    params = shared_material->params();
    shared_before = shared_material->storage;
  } else {
    readonly_before = readonly_hash(inputs);
  }

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  _mm_setcsr(setting);
  attn::Ratio1AttentionResult result{};
  try {
    without_allocations([&] {
      result = attn::ratio1_attention(input, position, history, params,
                                      arena.workspace(), arena.buffers());
    });
    require(_mm_getcsr() == setting,
            "public ratio-1 attention changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  const std::string label = std::string(shared ? "shared" : "zero") +
                            " p=" + std::to_string(position);
  if (shared) {
    require(shared_material->storage == shared_before,
            label + ": public call changed shared read-only storage");
  } else {
    require(readonly_hash(inputs) == readonly_before,
            label + ": public call changed read-only material");
  }

  require(result.hidden_bf16.data() == arena.hidden_out.data() &&
              result.hidden_bf16.size() == kModelShape.dim,
          label + ": hidden descriptor does not borrow the formal prefix");
  require(result.current_kv_bf16.data() == arena.current_kv_out.data() &&
              result.current_kv_bf16.size() == kModelShape.head_dim,
          label + ": current KV descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() == arena.selected_out.data() &&
              result.selection.selected.size() == arena.geo.selected_rows,
          label + ": selected descriptor does not borrow the formal prefix");
  require(result.selection.pool.blocks.data() == arena.blocks_out.data() &&
              result.selection.pool.blocks.size() == arena.geo.block_limit,
          label + ": block descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() != arena.work_selected.data() &&
              result.selection.pool.blocks.data() !=
                  arena.work_candidate_blocks.data() &&
              result.hidden_bf16.data() != arena.work_hidden_bf16.data(),
          label + ": a formal descriptor points into the workspace");

  check_selection(result, arena, position, label);
  require(prefix_written(arena.hidden_out, kModelShape.dim,
                         ratio1_attention_test::kFill16),
          label + ": hidden prefix was not written");
  require(prefix_written(arena.current_kv_out, kModelShape.head_dim,
                         ratio1_attention_test::kFill16),
          label + ": current KV prefix was not written");
  require(prefix_written(arena.selected_out, arena.geo.selected_rows,
                         ratio1_attention_test::kFillI32),
          label + ": selected prefix was not written");
  require(prefix_written(arena.blocks_out, arena.geo.block_limit,
                         ratio1_attention_test::kFillI32),
          label + ": block prefix was not written");
  require(std::all_of(arena.current_kv_out.begin(),
                      arena.current_kv_out.begin() +
                          static_cast<std::ptrdiff_t>(kModelShape.head_dim),
                      finite_bf16),
          label + ": current KV row is not finite");
  require(arena.observation_fill(),
          label + ": the ordinary public entry wrote an observation");
  require(arena.tails_intact(),
          label + ": public ratio-1 attention changed a protected tail");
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
    static_assert(attn::kRatio1AttentionDim == 5120);
    static_assert(attn::kRatio1AttentionQRank == 1280);
    static_assert(attn::kRatio1AttentionHeads == 64);
    static_assert(attn::kRatio1AttentionHeadDim == 512);
    static_assert(attn::kRatio1AttentionGroups == 8);
    static_assert(attn::kRatio1AttentionORank == 1024);
    static_assert(attn::kRatio1AttentionIndexHeads == 32);
    static_assert(attn::kRatio1AttentionIndexHeadDim == 128);
    static_assert(attn::kRatio1AttentionWindow == 128);
    static_assert(attn::kRatio1AttentionTopk == 512);
    allocation_positive_controls();
    for (const std::uint32_t position : {0u, 1u})
      for (const bool shared : {false, true}) run_case(shared, position);
    std::cout << "P0058 public ratio-1 attention consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0058 public ratio-1 attention consumer: " << error.what()
              << '\n';
    return 1;
  }
}
