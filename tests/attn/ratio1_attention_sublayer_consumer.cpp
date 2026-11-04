// P0064 public-header full-model ratio-1 Full residual sublayer consumer. Two
// real model-sized calls (p=0 then p=1) use the shared all-zero weight mapping,
// complete state/work/output descriptors and no private header or trace. The
// zero material exercises wiring, capacities and borrow lifetimes only; it is
// not a trained-weight or activation claim.

#include "df/attn/ratio1_attention_sublayer.h"
#include "ratio1_attention_sublayer_production_fixture.h"

#include <algorithm>
#include <array>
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
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace core = df::core;
namespace sub = ratio1_sublayer_test;
using Fixture = sub::Fixture;
using Shape = sub::Shape;
using Result = attn::Ratio1AttentionSublayerResult;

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
          "successful public sublayer allocated storage");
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
          static_cast<void* (*)(std::size_t, std::align_val_t)>(
              &::operator new);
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

template <class T>
std::uint64_t hash_values(std::uint64_t hash, std::span<const T> values) {
  for (const T value : values) {
    hash ^= static_cast<std::uint64_t>(value);
    hash *= 1099511628211ull;
  }
  return hash;
}

std::uint64_t hash_matrix(std::uint64_t hash,
                          const df::quant::Fp8Matrix& matrix) {
  return hash_values(hash_values(hash, matrix.w_codes), matrix.scale_b);
}

std::uint64_t readonly_hash(const Fixture& f) {
  std::uint64_t hash = 1469598103934665603ull;
  hash = hash_values(hash, std::span<const std::uint16_t>(f.residual));
  hash = hash_values(hash, std::span<const std::uint32_t>(f.incoming));
  hash = hash_values(hash, std::span<const std::uint32_t>(f.hc_fn));
  hash = hash_values(hash, std::span<const std::uint32_t>(f.hc_scale));
  hash = hash_values(hash, std::span<const std::uint32_t>(f.hc_base));
  hash = hash_values(hash, std::span<const std::uint16_t>(f.norm_weight));

  const auto params = f.params();
  const auto& kv = params.attention.kv;
  hash = hash_values(hash, kv.wkv_weight_bf16);
  hash = hash_values(hash, kv.norm_weight_bf16);
  hash = hash_values(hash, kv.wk_weight_bf16);
  hash = hash_values(hash, kv.k_norm_weight_bf16);
  const auto& attention = params.attention.attention;
  hash = hash_values(hash, attention.projection.q_norm_weight);
  hash = hash_values(hash, attention.projection.kv_norm_weight);
  hash = hash_values(hash, attention.indexer.weights_proj_bf16);
  hash = hash_values(hash, attention.sink);
  hash = hash_matrix(hash, attention.projection.wq_a);
  hash = hash_matrix(hash, attention.projection.wq_b);
  hash = hash_matrix(hash, attention.projection.wkv);
  hash = hash_matrix(hash, attention.indexer.wq_b);
  hash = hash_matrix(hash, attention.output_projection.wo_b);
  hash = hash_values(hash, attention.output_projection.wo_a.weight_bf16);
  return hash;
}

bool finite_bf16(std::uint16_t value) {
  return (value & 0x7F80u) != 0x7F80u;
}

bool finite_fp32(std::uint32_t value) {
  return (value & 0x7FFFFFFFu) < 0x7F800000u;
}

void check_selection(const Fixture& f, const Result& result,
                     std::span<const std::int32_t> blocks) {
  require(result.selection.selected.data() == f.base.selected_out.data() &&
              result.selection.selected.size() == f.base.selected_rows,
          "selected descriptor does not borrow the formal prefix");
  require(result.selection.pool.blocks.data() == blocks.data() &&
              result.selection.pool.blocks.size() == f.base.block_limit,
          "pool descriptor does not borrow the formal prefix");
  require(result.selection.pool.position == f.base.p,
          "pool position is not the step position");
  require(result.selection.pool.visible_rows == f.base.next_rows,
          "pool visible rows are not N");
  for (std::size_t index = 0; index < result.selection.selected.size();
       ++index) {
    const std::int32_t slot = result.selection.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < f.base.next_rows,
            "selected slot is outside visible rows");
    require(index == 0 || slot > result.selection.selected[index - 1],
            "selected slots are not strictly ascending");
  }
  for (std::size_t index = 0; index < result.selection.pool.blocks.size();
       ++index) {
    const std::int32_t block = result.selection.pool.blocks[index];
    require(block >= 0 &&
                static_cast<std::size_t>(block) < f.base.block_count,
            "pool block id is outside the block grid");
    require(index == 0 || block > result.selection.pool.blocks[index - 1],
            "pool block ids are not strictly ascending");
  }
}

void public_full_model_call() {
  const Shape model{attn::kRatio1AttentionDim,
                    attn::kRatio1AttentionQRank,
                    attn::kRatio1AttentionHeads,
                    attn::kRatio1AttentionHeadDim,
                    attn::kRatio1AttentionGroups,
                    attn::kRatio1AttentionORank,
                    attn::kRatio1AttentionIndexHeads,
                    attn::kRatio1AttentionIndexHeadDim};
  Fixture f(ratio1_runtime_test::SharedZeroTag{}, model, 0, 2, 1);
  f.make_public_probe();
  require(f.base.shared_zero && f.base.zero_material != nullptr,
          "full-model consumer did not use the shared zero mapping");
  const std::uint64_t before = readonly_hash(f);
  const std::size_t L = f.l;
  const std::size_t d = f.d;

  std::vector<std::uint8_t> first_main, first_main_scales, first_index,
      first_index_scales;
  std::vector<std::uint16_t> first_current;

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  _mm_setcsr(setting);
  try {
    for (std::uint32_t step = 0; step < 2; ++step) {
      const std::uint32_t position = f.position;
      auto params = f.params();
      auto work = f.workspace();
      auto out = f.out_exact();
      Result result;
      without_allocations([&] {
        result = attn::ratio1_attention_sublayer_step(
            f.residual_span(), f.incoming_span(), position, f.state(), params,
            work, out);
      });
      require(_mm_getcsr() == setting,
              "public sublayer call changed MXCSR");

      require(result.current_kv_bf16.data() == out.current_kv_bf16.data() &&
                  result.current_kv_bf16.size() == L,
              "current KV descriptor does not borrow the formal prefix");
      require(result.selection.pool.blocks.data() ==
                  out.candidate_blocks.data(),
              "pool descriptor does not borrow the formal buffer");
      require(std::all_of(result.next_pre_bits.begin(),
                          result.next_pre_bits.end(), finite_fp32),
              "public sublayer returned nonfinite next pre");
      require(std::all_of(f.residual_out.begin(),
                          f.residual_out.begin() +
                              static_cast<std::ptrdiff_t>(core::kMhcCopies * d),
                          finite_bf16),
              "public sublayer returned nonfinite residual");
      require(std::none_of(f.residual_out.begin(),
                           f.residual_out.begin() +
                               static_cast<std::ptrdiff_t>(core::kMhcCopies * d),
                           [](std::uint16_t value) {
                             return value == sub::kFill16;
                           }),
              "public sublayer did not write the residual prefix");
      require(std::all_of(result.current_kv_bf16.begin(),
                          result.current_kv_bf16.end(), finite_bf16),
              "public sublayer returned nonfinite current KV");
      check_selection(f, result, out.candidate_blocks);

      const std::size_t rows = static_cast<std::size_t>(position) + 1;
      require(f.state().next_position == rows,
              "public sublayer did not advance the state by one");
      require(f.state().compressed.main_packed.size() >= rows * (L / 2) &&
                  f.state().compressed.main_scales.size() >= rows * (L / 16) &&
                  f.state().compressed.index_packed.size() >=
                      rows * (attn::kRatio1AttentionIndexHeadDim / 2) &&
                  f.state().compressed.index_scales.size() >=
                      rows * (attn::kRatio1AttentionIndexHeadDim / 32) &&
                  f.state().swa_bf16.size() >=
                      std::min<std::size_t>(rows,
                                            attn::kRatio1AttentionWindow - 1) *
                          L,
              "public sublayer committed state payloads smaller than progress");
      require(f.tails_intact(), "public sublayer changed an unused tail");

      if (step == 0) {
        first_main.assign(f.state().compressed.main_packed.begin(),
                          f.state().compressed.main_packed.begin() +
                              static_cast<std::ptrdiff_t>(L / 2));
        first_main_scales.assign(
            f.state().compressed.main_scales.begin(),
            f.state().compressed.main_scales.begin() +
                static_cast<std::ptrdiff_t>(L / 16));
        first_index.assign(f.state().compressed.index_packed.begin(),
                           f.state().compressed.index_packed.begin() +
                               static_cast<std::ptrdiff_t>(
                                   attn::kRatio1AttentionIndexHeadDim / 2));
        first_index_scales.assign(
            f.state().compressed.index_scales.begin(),
            f.state().compressed.index_scales.begin() +
                static_cast<std::ptrdiff_t>(
                    attn::kRatio1AttentionIndexHeadDim / 32));
        first_current.assign(result.current_kv_bf16.begin(),
                             result.current_kv_bf16.end());
      } else {
        require(std::equal(first_main.begin(), first_main.end(),
                           f.state().compressed.main_packed.begin()) &&
                    std::equal(first_main_scales.begin(),
                               first_main_scales.end(),
                               f.state().compressed.main_scales.begin()) &&
                    std::equal(first_index.begin(), first_index.end(),
                               f.state().compressed.index_packed.begin()) &&
                    std::equal(first_index_scales.begin(),
                               first_index_scales.end(),
                               f.state().compressed.index_scales.begin()),
                "second public step rewrote the first committed row");
        require(std::equal(first_current.begin(), first_current.end(),
                           f.state().swa_bf16.begin()) &&
                    std::equal(result.current_kv_bf16.begin(),
                               result.current_kv_bf16.end(),
                               f.state().swa_bf16.begin() +
                                   static_cast<std::ptrdiff_t>(L)),
                "second public step did not append the window row in order");
      }
      f.advance();
    }
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(_mm_getcsr() == saved, "public consumer changed MXCSR");
  require(readonly_hash(f) == before,
          "public sublayer changed read-only model material");
  require(f.position == 2, "public consumer did not reach the second position");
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
    static_assert(attn::kRatio1AttentionHeads == 64);
    static_assert(attn::kRatio1AttentionHeadDim == 512);
    static_assert(attn::kRatio1AttentionWindow == 128);
    static_assert(core::kMhcCopies == 4);
    allocation_positive_controls();
    public_full_model_call();
    std::cout << "P0064 public full-model ratio-1 sublayer consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0064 public sublayer consumer: " << error.what() << '\n';
    return 1;
  }
}
