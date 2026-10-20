// P0038 public-header model-shaped ATTENTION projection consumer.
//
// Uses only include/df/core/attention_projection.h and the production library.
// The fixed model shape is exercised with zero-valued FP8 weights so the dense
// 51 MB payload stays a legal all-zero projection, and both complete outputs are
// checked through the public entry without dynamic allocation.

#include "df/core/attention_projection.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace core = df::core;

constexpr std::size_t kPad = 2;
constexpr std::uint8_t kFill8 = 0xA5u;
constexpr std::uint16_t kFill16 = 0xA5A5u;
constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

template <class Call>
void without_allocations(Call call) {
  g_allocations.store(0, std::memory_order_relaxed);
  g_count.store(true, std::memory_order_relaxed);
  try {
    call();
  } catch (...) {
    g_count.store(false, std::memory_order_relaxed);
    throw;
  }
  g_count.store(false, std::memory_order_relaxed);
  require(g_allocations.load(std::memory_order_relaxed) == 0,
          "successful public ATTENTION allocated storage");
}

template <class Call>
void rejects(Call call) {
  bool rejected = false;
  try {
    call();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "expected std::invalid_argument");
}

class CsrGuard {
 public:
  CsrGuard() : saved_(_mm_getcsr()) {}
  CsrGuard(const CsrGuard&) = delete;
  CsrGuard& operator=(const CsrGuard&) = delete;
  ~CsrGuard() { _mm_setcsr(saved_); }

 private:
  unsigned saved_;
};

std::uint64_t hash_bytes(const void* data, std::size_t bytes, std::uint64_t hash) {
  const auto* values = static_cast<const std::uint8_t*>(data);
  for (std::size_t i = 0; i < bytes; ++i) {
    hash ^= values[i];
    hash *= 1099511628211ull;
  }
  return hash;
}

template <class T>
std::uint64_t hash_vector(const std::vector<T>& values, std::uint64_t hash) {
  return hash_bytes(values.data(), values.size() * sizeof(T), hash);
}

struct Model {
  std::vector<std::uint16_t> input, q_norm_weight, kv_norm_weight;
  std::vector<std::uint8_t> wq_a_codes, wq_a_scales, wq_b_codes, wq_b_scales, wkv_codes,
      wkv_scales;
  std::vector<std::uint8_t> qa_codes, qa_scales, qb_codes, qb_scales, kv_codes, kv_scales;
  std::vector<std::uint32_t> qnorm_normalized, qnorm_weighted, kvnorm_normalized,
      kvnorm_weighted;
  std::vector<std::uint16_t> qa_bf16, qr_bf16, kv_projected_bf16, q_bf16, kv_bf16, q_out,
      kv_out;

  Model()
      : input(core::kAttentionDim, 0x3F80u),
        q_norm_weight(core::kAttentionRank, 0x3F80u),
        kv_norm_weight(core::kAttentionHeadDim, 0x3F80u),
        wq_a_codes(core::kAttentionRank * core::kAttentionDim, 0x00u),
        wq_a_scales((core::kAttentionRank / 32) * (core::kAttentionDim / 32), 0x7Fu),
        wq_b_codes(core::kAttentionHeads * core::kAttentionHeadDim * core::kAttentionRank,
                   0x00u),
        wq_b_scales(((core::kAttentionHeads * core::kAttentionHeadDim) / 32) *
                        (core::kAttentionRank / 32),
                    0x7Fu),
        wkv_codes(core::kAttentionHeadDim * core::kAttentionDim, 0x00u),
        wkv_scales((core::kAttentionHeadDim / 32) * (core::kAttentionDim / 32), 0x7Fu),
        qa_codes(core::kAttentionDim + kPad, kFill8),
        qa_scales(core::kAttentionDim / 32 + kPad, kFill8),
        qb_codes(core::kAttentionRank + kPad, kFill8),
        qb_scales(core::kAttentionRank / 32 + kPad, kFill8),
        kv_codes(core::kAttentionDim + kPad, kFill8),
        kv_scales(core::kAttentionDim / 32 + kPad, kFill8),
        qnorm_normalized(core::kAttentionRank + kPad, kFill32),
        qnorm_weighted(core::kAttentionRank + kPad, kFill32),
        kvnorm_normalized(core::kAttentionHeadDim + kPad, kFill32),
        kvnorm_weighted(core::kAttentionHeadDim + kPad, kFill32),
        qa_bf16(core::kAttentionRank + kPad, kFill16),
        qr_bf16(core::kAttentionRank + kPad, kFill16),
        kv_projected_bf16(core::kAttentionHeadDim + kPad, kFill16),
        q_bf16(core::kAttentionHeads * core::kAttentionHeadDim + kPad, kFill16),
        kv_bf16(core::kAttentionHeadDim + kPad, kFill16),
        q_out(core::kAttentionHeads * core::kAttentionHeadDim + kPad, kFill16),
        kv_out(core::kAttentionHeadDim + kPad, kFill16) {}

  core::AttentionProjectionParams params() const {
    return {{core::kAttentionRank, core::kAttentionDim, wq_a_codes, wq_a_scales},
            {core::kAttentionHeads * core::kAttentionHeadDim, core::kAttentionRank,
             wq_b_codes, wq_b_scales},
            {core::kAttentionHeadDim, core::kAttentionDim, wkv_codes, wkv_scales},
            q_norm_weight,
            kv_norm_weight};
  }

  core::AttentionProjectionWorkspace workspace() {
    return {{{qa_codes.data(), qa_codes.size()}, {qa_scales.data(), qa_scales.size()}},
            {{qb_codes.data(), qb_codes.size()}, {qb_scales.data(), qb_scales.size()}},
            {{kv_codes.data(), kv_codes.size()}, {kv_scales.data(), kv_scales.size()}},
            {{qnorm_normalized.data(), qnorm_normalized.size()},
             {qnorm_weighted.data(), qnorm_weighted.size()}},
            {{kvnorm_normalized.data(), kvnorm_normalized.size()},
             {kvnorm_weighted.data(), kvnorm_weighted.size()}},
            {qa_bf16.data(), qa_bf16.size()},
            {qr_bf16.data(), qr_bf16.size()},
            {kv_projected_bf16.data(), kv_projected_bf16.size()},
            {q_bf16.data(), q_bf16.size()},
            {kv_bf16.data(), kv_bf16.size()}};
  }

  std::span<std::uint16_t> qout() { return {q_out.data(), q_out.size()}; }
  std::span<std::uint16_t> kvout() { return {kv_out.data(), kv_out.size()}; }

  std::uint64_t workspace_hash() const {
    std::uint64_t hash = 1469598103934665603ull;
    for (const auto* values : {&qa_codes, &qa_scales, &qb_codes, &qb_scales, &kv_codes, &kv_scales})
      hash = hash_vector(*values, hash);
    for (const auto* values : {&qnorm_normalized, &qnorm_weighted, &kvnorm_normalized, &kvnorm_weighted})
      hash = hash_vector(*values, hash);
    for (const auto* values : {&qa_bf16, &qr_bf16, &kv_projected_bf16, &q_bf16, &kv_bf16})
      hash = hash_vector(*values, hash);
    return hash;
  }

  std::uint64_t read_only_hash() const {
    std::uint64_t hash = 1469598103934665603ull;
    hash = hash_vector(input, hash);
    hash = hash_vector(q_norm_weight, hash);
    hash = hash_vector(kv_norm_weight, hash);
    hash = hash_vector(wq_a_codes, hash);
    hash = hash_vector(wq_a_scales, hash);
    hash = hash_vector(wq_b_codes, hash);
    hash = hash_vector(wq_b_scales, hash);
    hash = hash_vector(wkv_codes, hash);
    hash = hash_vector(wkv_scales, hash);
    return hash;
  }
};

template <class T>
bool tail_intact(const std::vector<T>& values, std::size_t prefix, T fill) {
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix), values.end(),
                     [fill](T value) { return value == fill; });
}

void allocation_probe() {
  for (bool aligned : {false, true}) {
    bool detected = false;
    try {
      without_allocations([&] {
        if (aligned) {
          void* (*volatile allocate)(std::size_t, std::align_val_t) = &::operator new;
          void (*volatile release)(void*, std::align_val_t) noexcept = &::operator delete;
          void* pointer = allocate(16, std::align_val_t{64});
          release(pointer, std::align_val_t{64});
        } else {
          void* (*volatile allocate)(std::size_t) = &::operator new;
          void (*volatile release)(void*) noexcept = &::operator delete;
          void* pointer = allocate(16);
          release(pointer);
        }
      });
    } catch (const std::runtime_error&) {
      detected = true;
    }
    require(detected, "allocation counter positive control failed");
  }
}

void public_full_model_success_is_allocation_free_and_preserves_inputs() {
  Model model;
  const std::uint64_t before_hash = model.read_only_hash();
  const unsigned saved = _mm_getcsr();
  const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;

  CsrGuard guard;
  _mm_setcsr(setting);
  without_allocations([&] {
    core::attention_projection(model.input, model.params(), model.workspace(), model.qout(),
                               model.kvout());
  });
  require(_mm_getcsr() == setting, "public ATTENTION success changed MXCSR");
  require(model.read_only_hash() == before_hash,
          "public ATTENTION success changed a read-only payload");

  const std::size_t qcount = core::kAttentionHeads * core::kAttentionHeadDim;
  require(qcount == 32768 && qcount != core::kAttentionHeadDim,
          "public output shape is not the full A*L routing");
  require(std::all_of(model.q_out.begin(), model.q_out.begin() + qcount,
                      [](std::uint16_t value) { return value == 0x0000u; }),
          "public q output prefix mismatch");
  require(std::all_of(model.kv_out.begin(), model.kv_out.begin() + core::kAttentionHeadDim,
                      [](std::uint16_t value) { return value == 0x0000u; }),
          "public kv output prefix mismatch");
  require(tail_intact(model.q_out, qcount, kFill16) &&
              tail_intact(model.kv_out, core::kAttentionHeadDim, kFill16),
          "public output tail changed");
  require(tail_intact(model.qa_codes, core::kAttentionDim, kFill8) &&
              tail_intact(model.qa_scales, core::kAttentionDim / 32, kFill8) &&
              tail_intact(model.qb_codes, core::kAttentionRank, kFill8) &&
              tail_intact(model.qb_scales, core::kAttentionRank / 32, kFill8) &&
              tail_intact(model.kv_codes, core::kAttentionDim, kFill8) &&
              tail_intact(model.kv_scales, core::kAttentionDim / 32, kFill8),
          "public workspace tail changed");
  require(tail_intact(model.qa_bf16, core::kAttentionRank, kFill16) &&
              tail_intact(model.qr_bf16, core::kAttentionRank, kFill16) &&
              tail_intact(model.kv_projected_bf16, core::kAttentionHeadDim, kFill16) &&
              tail_intact(model.q_bf16, qcount, kFill16) &&
              tail_intact(model.kv_bf16, core::kAttentionHeadDim, kFill16),
          "public BF16 workspace tail changed");
  require(tail_intact(model.qnorm_normalized, core::kAttentionRank, kFill32) &&
              tail_intact(model.qnorm_weighted, core::kAttentionRank, kFill32) &&
              tail_intact(model.kvnorm_normalized, core::kAttentionHeadDim, kFill32) &&
              tail_intact(model.kvnorm_weighted, core::kAttentionHeadDim, kFill32),
          "public norm workspace tail changed");
  require(model.qa_codes[0] != kFill8 && model.qa_scales[0] != kFill8 &&
              model.qnorm_normalized[0] != kFill32 && model.qnorm_weighted[0] != kFill32,
          "public workspace prefix was not written");
}

void public_rejection_is_atomic() {
  Model model;
  const std::uint64_t before_hash = model.read_only_hash();
  const auto workspace_before = model.workspace_hash();
  const auto q_before = model.q_out;
  const auto kv_before = model.kv_out;
  auto params = model.params();
  params.q_norm_weight = params.q_norm_weight.first(core::kAttentionRank - 1);
  const unsigned setting = (_mm_getcsr() & ~0xE07Fu) | 0x1F80u | 0x2000u | 0x0040u | 0x3Fu;
  CsrGuard guard;
  _mm_setcsr(setting);
  rejects([&] {
    core::attention_projection(model.input, params, model.workspace(), model.qout(),
                               model.kvout());
  });
  require(_mm_getcsr() == setting, "public ATTENTION rejection changed MXCSR");
  require(model.read_only_hash() == before_hash, "public ATTENTION rejection changed a payload");
  require(model.workspace_hash() == workspace_before, "public rejection changed workspace");
  require(model.q_out == q_before && model.kv_out == kv_before,
          "public ATTENTION rejection changed an output");
  require(tail_intact(model.qa_codes, core::kAttentionDim, kFill8) &&
              tail_intact(model.qa_bf16, core::kAttentionRank, kFill16),
          "public ATTENTION rejection changed a workspace tail");
}

}  // namespace

void* operator new(std::size_t size) {
  if (g_count.load(std::memory_order_relaxed))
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
  if (g_count.load(std::memory_order_relaxed))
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
    allocation_probe();
    public_full_model_success_is_allocation_free_and_preserves_inputs();
    public_rejection_is_atomic();
    std::cout << "P0038 public ATTENTION consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count.store(false, std::memory_order_relaxed);
    std::cerr << "P0038 public ATTENTION consumer: " << error.what() << '\n';
    return 1;
  }
}
