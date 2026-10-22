// P0041 public-header full-model sparse-attention consumer.

#include "df/attn/sparse_attention.h"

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
#include <vector>
#include <xmmintrin.h>

namespace {
namespace attn = df::attn;

constexpr std::size_t kPad = 3;
constexpr std::uint16_t kFill16 = 0xA55Au;
constexpr std::uint32_t kFill32 = 0xA55AA55Au;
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
          "successful public sparse attention allocated storage");
}

struct Fixture {
  std::vector<std::uint16_t> q, kv, weight, out;
  std::vector<std::int32_t> indices;
  std::vector<std::uint32_t> sink, score, exponential, maximum, rescale;
  std::vector<std::uint32_t> block_sum, running_sum, numerator, normalized;
  std::vector<std::uint32_t> sink_exp, normalizer;

  Fixture() {
    q.assign(attn::kAttentionHeads * attn::kAttentionHeadDim + kPad, 0);
    kv.assign(2 * attn::kAttentionHeadDim + kPad, 0);
    for (std::size_t head = 0; head < attn::kAttentionHeads; ++head) {
      constexpr std::uint16_t first[] = {0x3F80u, 0x4000u, 0x4040u, 0x4080u};
      q[head * attn::kAttentionHeadDim] = first[head % 4];
    }
    for (std::size_t channel = 0; channel < attn::kAttentionHeadDim; ++channel) {
      kv[channel] = channel == 0 ? 0x3F80u : (channel % 3 ? 0xBF80u : 0x3F80u);
      kv[attn::kAttentionHeadDim + channel] =
          channel == 0 ? 0x3F80u : (channel % 5 ? 0x4000u : 0x3F00u);
    }
    indices = {1, -1, 0, 1};
    sink.resize(attn::kAttentionHeads + kPad, kFill32);
    for (std::size_t head = 0; head < attn::kAttentionHeads; ++head)
      sink[head] = head % 2 ? 0xBF800000u : 0x3F800000u;
    const std::size_t slots = attn::kAttentionHeads * indices.size();
    const std::size_t blocks = attn::kAttentionHeads;
    const std::size_t channels = attn::kAttentionHeads * attn::kAttentionHeadDim;
    score.assign(slots + kPad, kFill32);
    exponential.assign(slots + kPad, kFill32);
    weight.assign(slots + kPad, kFill16);
    maximum.assign(blocks + kPad, kFill32);
    rescale.assign(blocks + kPad, kFill32);
    block_sum.assign(blocks + kPad, kFill32);
    running_sum.assign(blocks + kPad, kFill32);
    numerator.assign(channels + kPad, kFill32);
    normalized.assign(channels + kPad, kFill32);
    sink_exp.assign(attn::kAttentionHeads + kPad, kFill32);
    normalizer.assign(attn::kAttentionHeads + kPad, kFill32);
    out.assign(channels + kPad, kFill16);
  }

  attn::SparseAttentionWorkspace workspace() {
    return {.score_bits = score, .exp_bits = exponential, .weight_bf16 = weight,
            .max_bits = maximum, .rescale_bits = rescale,
            .block_sum_bits = block_sum, .running_sum_bits = running_sum,
            .numerator_bits = numerator, .normalized_bits = normalized,
            .sink_exp_bits = sink_exp, .normalizer_bits = normalizer};
  }

  bool tails_intact() const {
    const auto tail = [](const auto& values, auto fill) {
      return std::all_of(values.end() - static_cast<std::ptrdiff_t>(kPad), values.end(),
                         [fill](auto value) { return value == fill; });
    };
    return tail(q, std::uint16_t{0}) && tail(kv, std::uint16_t{0}) &&
           tail(sink, kFill32) && tail(score, kFill32) &&
           tail(exponential, kFill32) && tail(weight, kFill16) &&
           tail(maximum, kFill32) && tail(rescale, kFill32) &&
           tail(block_sum, kFill32) && tail(running_sum, kFill32) &&
           tail(numerator, kFill32) && tail(normalized, kFill32) &&
           tail(sink_exp, kFill32) && tail(normalizer, kFill32) && tail(out, kFill16);
  }
};

void allocation_positive_control() {
  bool detected = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t) = &::operator new;
      void (*volatile release)(void*) noexcept = &::operator delete;
      void* pointer = allocate(32);
      release(pointer);
    });
  } catch (const std::runtime_error&) {
    detected = true;
  }
  require(detected, "allocation counter positive control failed");
}

void public_full_model_call() {
  Fixture f;
  const auto q_before = f.q;
  const auto kv_before = f.kv;
  const auto indices_before = f.indices;
  const auto sink_before = f.sink;
  const unsigned setting = (_mm_getcsr() & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  const unsigned saved = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    without_allocations([&] {
      attn::sparse_attention(
          std::span<const std::uint16_t>(f.q).first(attn::kAttentionHeads * attn::kAttentionHeadDim),
          std::span<const std::uint16_t>(f.kv).first(2 * attn::kAttentionHeadDim), 2,
          f.indices, std::span<const std::uint32_t>(f.sink).first(attn::kAttentionHeads),
          f.workspace(), f.out);
    });
    require(_mm_getcsr() == setting, "public sparse attention changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);
  require(f.q == q_before && f.kv == kv_before && f.indices == indices_before &&
              f.sink == sink_before,
          "public sparse attention changed a read-only input");
  require(f.tails_intact(), "public sparse attention changed an unused tail");
  require(std::none_of(f.out.begin(), f.out.begin() +
                         static_cast<std::ptrdiff_t>(attn::kAttentionHeads * attn::kAttentionHeadDim),
                       [](std::uint16_t value) { return value == kFill16; }),
          "public sparse attention did not write the complete output prefix");
  for (std::size_t head = 0; head < attn::kAttentionHeads; ++head) {
    const std::size_t base = head * attn::kAttentionHeadDim;
    require(std::any_of(f.out.begin() + static_cast<std::ptrdiff_t>(base),
                        f.out.begin() + static_cast<std::ptrdiff_t>(base + attn::kAttentionHeadDim),
                        [](std::uint16_t value) { return value != 0; }),
            "public sparse attention omitted a model head");
    require(f.out[base + attn::kAttentionHeadDim - 1] != kFill16,
            "public sparse attention omitted a tail channel");
  }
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
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), size == 0 ? 1 : size) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
  return ::operator new(size, alignment);
}
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }

int main() {
  try {
    static_assert(attn::kAttentionHeads == 64);
    static_assert(attn::kAttentionHeadDim == 512);
    static_assert(attn::kAttentionKvRows == 1'048'704);
    static_assert(attn::kAttentionSlots == 640);
    static_assert(attn::kAttentionBlock == 64);
    allocation_positive_control();
    public_full_model_call();
    std::cout << "P0041 public full-model sparse-attention consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0041 public sparse-attention consumer: " << error.what() << '\n';
    return 1;
  }
}
