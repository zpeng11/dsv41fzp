// P0039 public-header full-model attention-output-projection consumer.

#include "df/core/attention_output_projection.h"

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
#include <xmmintrin.h>

namespace {
namespace core = df::core;

constexpr std::size_t kD = 5120;
constexpr std::size_t kG = 8;
constexpr std::size_t kN = 1024;
constexpr std::size_t kK = 4096;
constexpr std::size_t kM = kG * kN;
constexpr std::size_t kInput = kG * kK;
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
          "successful public output projection allocated storage");
}

template <class Call>
void rejects(Call call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("expected std::invalid_argument");
}

class CsrGuard {
 public:
  CsrGuard() : saved_(_mm_getcsr()) {}
  ~CsrGuard() { _mm_setcsr(saved_); }
  CsrGuard(const CsrGuard&) = delete;
  CsrGuard& operator=(const CsrGuard&) = delete;
 private:
  unsigned saved_;
};

template <class T>
bool tail_intact(const std::vector<T>& values, std::size_t prefix, T fill) {
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix), values.end(),
                     [fill](T value) { return value == fill; });
}

std::uint64_t hash_bytes(const void* pointer, std::size_t bytes, std::uint64_t hash) {
  const auto* data = static_cast<const std::uint8_t*>(pointer);
  for (std::size_t i = 0; i < bytes; ++i) {
    hash ^= data[i];
    hash *= 1099511628211ull;
  }
  return hash;
}

template <class T>
std::uint64_t hash_vector(const std::vector<T>& values, std::uint64_t hash) {
  return hash_bytes(values.data(), values.size() * sizeof(T), hash);
}

struct Model {
  std::vector<std::uint16_t> input, wo_a_weight, middle, result, out;
  std::vector<std::uint8_t> wo_b_codes, wo_b_scales, quant_codes, quant_scales;
  std::vector<std::uint32_t> accumulators;

  Model()
      : input(kInput, 0x3F80u), wo_a_weight(kG * kN * kK, 0u),
        middle(kM + kPad, kFill16), result(kD + kPad, kFill16),
        out(kD + kPad, kFill16), wo_b_codes(kD * kM, 0u),
        wo_b_scales((kD / 32) * (kM / 32), 0x7Fu),
        quant_codes(kM + kPad, kFill8), quant_scales(kM / 32 + kPad, kFill8),
        accumulators(kM + kPad, kFill32) {
    for (std::size_t group = 0; group < kG; ++group) {
      for (std::size_t row = 0; row < kN; ++row)
        wo_a_weight[(group * kN + row) * kK] = 0x3F80u;
    }
    for (std::size_t row = 0; row < kD; ++row) wo_b_codes[row * kM] = 0x38u;
  }

  core::AttentionOutputProjectionParams params() const {
    return {{kG, kN, kK, wo_a_weight}, {kD, kM, wo_b_codes, wo_b_scales}};
  }
  core::AttentionOutputProjectionWorkspace workspace() {
    return {{{accumulators.data(), accumulators.size()}}, {middle.data(), middle.size()},
            {{quant_codes.data(), quant_codes.size()}, {quant_scales.data(), quant_scales.size()}},
            {result.data(), result.size()}};
  }
  std::span<std::uint16_t> output() { return out; }

  std::uint64_t readonly_hash() const {
    std::uint64_t hash = 1469598103934665603ull;
    hash = hash_vector(input, hash); hash = hash_vector(wo_a_weight, hash);
    hash = hash_vector(wo_b_codes, hash); return hash_vector(wo_b_scales, hash);
  }
  std::uint64_t workspace_hash() const {
    std::uint64_t hash = 1469598103934665603ull;
    hash = hash_vector(accumulators, hash); hash = hash_vector(middle, hash);
    hash = hash_vector(quant_codes, hash); hash = hash_vector(quant_scales, hash);
    return hash_vector(result, hash);
  }
};

void allocation_positive_control() {
  for (bool aligned : {false, true}) {
    bool detected = false;
    try {
      without_allocations([&] {
        if (aligned) {
          void* (*volatile allocate)(std::size_t, std::align_val_t) = &::operator new;
          void (*volatile release)(void*, std::align_val_t) noexcept = &::operator delete;
          void* pointer = allocate(16, std::align_val_t{64}); release(pointer, std::align_val_t{64});
        } else {
          void* (*volatile allocate)(std::size_t) = &::operator new;
          void (*volatile release)(void*) noexcept = &::operator delete;
          void* pointer = allocate(16); release(pointer);
        }
      });
    } catch (const std::runtime_error&) { detected = true; }
    require(detected, "allocation counter positive control failed");
  }
}

void full_model_public_success() {
  Model model;
  const auto readonly_before = model.readonly_hash();
  const unsigned setting = (_mm_getcsr() & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  CsrGuard guard;
  _mm_setcsr(setting);
  without_allocations([&] {
    core::attention_output_projection(model.input, model.params(), model.workspace(), model.output());
  });
  require(_mm_getcsr() == setting, "public output projection changed MXCSR");
  require(model.readonly_hash() == readonly_before, "public output projection changed input or weights");
  require(std::all_of(model.out.begin(), model.out.begin() + kD,
                      [](std::uint16_t value) { return value == 0x3F80u; }),
          "public full output mismatch");
  require(std::all_of(model.accumulators.begin(), model.accumulators.begin() + kM,
                      [](std::uint32_t value) { return value == 0x3F800000u; }) &&
              std::all_of(model.middle.begin(), model.middle.begin() + kM,
                          [](std::uint16_t value) { return value == 0x3F80u; }),
          "public grouped stage did not evaluate every row");
  require(std::all_of(model.result.begin(), model.result.begin() + kD,
                      [](std::uint16_t value) { return value == 0x3F80u; }),
          "public staged result mismatch");
  require(std::none_of(model.quant_codes.begin(), model.quant_codes.begin() + kM,
                       [](std::uint8_t value) { return value == kFill8; }) &&
              std::none_of(model.quant_scales.begin(), model.quant_scales.begin() + kM / 32,
                           [](std::uint8_t value) { return value == kFill8; }),
          "public quantization workspace was not fully written");
  require(tail_intact(model.accumulators, kM, kFill32) &&
              tail_intact(model.middle, kM, kFill16) &&
              tail_intact(model.quant_codes, kM, kFill8) &&
              tail_intact(model.quant_scales, kM / 32, kFill8) &&
              tail_intact(model.result, kD, kFill16) && tail_intact(model.out, kD, kFill16),
          "public success changed a tail");
}

void public_rejection_is_atomic() {
  Model model;
  const auto readonly_before = model.readonly_hash();
  const auto workspace_before = model.workspace_hash();
  const auto output_before = model.out;
  auto params = model.params();
  params.wo_b.scale_b = params.wo_b.scale_b.first(params.wo_b.scale_b.size() - 1);
  const unsigned setting = (_mm_getcsr() & ~0xE07Fu) | 0x1F80u | 0x2000u | 0x0040u | 0x3Fu;
  CsrGuard guard; _mm_setcsr(setting);
  rejects([&] {
    core::attention_output_projection(model.input, params, model.workspace(), model.output());
  });
  require(_mm_getcsr() == setting, "public rejection changed MXCSR");
  require(model.readonly_hash() == readonly_before && model.workspace_hash() == workspace_before &&
              model.out == output_before,
          "public rejection changed caller storage");
}

}  // namespace

void* operator new(std::size_t size) {
  if (g_count.load(std::memory_order_relaxed)) g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void* operator new(std::size_t size, std::align_val_t alignment) {
  if (g_count.load(std::memory_order_relaxed)) g_allocations.fetch_add(1, std::memory_order_relaxed);
  void* pointer = nullptr;
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), size == 0 ? 1 : size) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) { return ::operator new(size, alignment); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }

int main() {
  try {
    allocation_positive_control();
    full_model_public_success();
    public_rejection_is_atomic();
    std::cout << "P0039 public attention output projection consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count.store(false, std::memory_order_relaxed);
    std::cerr << "P0039 public attention output projection consumer: " << error.what() << '\n';
    return 1;
  }
}
