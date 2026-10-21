// P0040 public-header full-model RoPE consumer and allocation boundary.

#include "df/core/rope.h"
#include "rope_fixture.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string_view>
#include <xmmintrin.h>

namespace {
namespace core = df::core;
using rope_test::Fixture;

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
          "successful public RoPE call allocated storage");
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

void allocation_positive_control() {
  for (bool aligned : {false, true}) {
    bool detected = false;
    try {
      without_allocations([&] {
        if (aligned) {
          void* (*volatile allocate)(std::size_t, std::align_val_t) = &::operator new;
          void (*volatile release)(void*, std::align_val_t) noexcept = &::operator delete;
          void* pointer = allocate(32, std::align_val_t{64});
          release(pointer, std::align_val_t{64});
        } else {
          void* (*volatile allocate)(std::size_t) = &::operator new;
          void (*volatile release)(void*) noexcept = &::operator delete;
          void* pointer = allocate(32);
          release(pointer);
        }
      });
    } catch (const std::runtime_error&) {
      detected = true;
    }
    require(detected, "allocation counter positive control failed");
  }
}

void check_full_model_qkv(core::RopeProfile profile) {
  Fixture f;
  const Fixture before = f;
  const unsigned setting = (_mm_getcsr() & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  CsrGuard guard;
  _mm_setcsr(setting);
  without_allocations([&] {
    core::rope_qkv(65536, profile, f.q_input(), f.kv_input(),
                   f.forward_workspace_full(), f.q_output_full(), f.kv_output_full());
  });
  require(_mm_getcsr() == setting, "public rope_qkv changed MXCSR");
  require(f.readonly_equal(before), "public rope_qkv changed an input");
  require(rope_test::prefixes_preserved(f.q, f.q_out, core::kRopeHeads),
          "public rope_qkv changed a Q prefix");
  require(rope_test::prefixes_preserved(f.kv, f.kv_out, 1),
          "public rope_qkv changed the KV prefix");
  for (std::size_t head = 0; head < core::kRopeHeads; ++head) {
    const std::size_t tail = head * core::kRopeHeadDim + rope_test::kPrefix;
    require(std::none_of(f.q_out.begin() + static_cast<std::ptrdiff_t>(tail),
                         f.q_out.begin() + static_cast<std::ptrdiff_t>(tail + core::kRopeDim),
                         [](std::uint16_t value) { return value == rope_test::kFill16; }),
            "public rope_qkv did not traverse a complete Q tail");
  }
  require(std::none_of(f.kv_out.begin() + static_cast<std::ptrdiff_t>(rope_test::kPrefix),
                       f.kv_out.begin() + static_cast<std::ptrdiff_t>(core::kRopeHeadDim),
                       [](std::uint16_t value) { return value == rope_test::kFill16; }),
          "public rope_qkv did not traverse the complete KV tail");
  require(std::none_of(f.work.begin(),
                       f.work.begin() + static_cast<std::ptrdiff_t>(rope_test::kForwardRotated),
                       [](std::uint32_t value) { return value == rope_test::kFill32; }),
          "public rope_qkv did not write the complete workspace prefix");
  require(f.forward_tails_intact(), "public rope_qkv changed an unused tail");
}

void check_full_model_inverse(core::RopeProfile profile) {
  Fixture f;
  const Fixture before = f;
  without_allocations([&] {
    core::rope_attention_inverse(core::kRopeContext - 1, profile, f.q_input(),
                                 f.inverse_workspace_full(), f.inverse_output_full());
  });
  require(f.readonly_equal(before), "public inverse changed an input");
  require(rope_test::prefixes_preserved(f.q, f.inverse_out, core::kRopeHeads),
          "public inverse changed a head prefix");
  for (std::size_t head = 0; head < core::kRopeHeads; ++head) {
    const std::size_t tail = head * core::kRopeHeadDim + rope_test::kPrefix;
    require(std::none_of(f.inverse_out.begin() + static_cast<std::ptrdiff_t>(tail),
                         f.inverse_out.begin() + static_cast<std::ptrdiff_t>(tail + core::kRopeDim),
                         [](std::uint16_t value) { return value == rope_test::kFill16; }),
            "public inverse did not traverse a complete head tail");
  }
  require(std::none_of(f.work.begin(),
                       f.work.begin() + static_cast<std::ptrdiff_t>(rope_test::kInverseRotated),
                       [](std::uint32_t value) { return value == rope_test::kFill32; }),
          "public inverse did not write the complete workspace prefix");
  require(f.inverse_tails_intact(), "public inverse changed an unused tail");
}

void position_zero_signed_zero_identity() {
  for (core::RopeProfile profile : {core::RopeProfile::kBase, core::RopeProfile::kYarn}) {
    Fixture f;
    std::fill(f.q.begin(), f.q.end(), 0u);
    std::fill(f.kv.begin(), f.kv.end(), 0u);
    const std::size_t q_tail = rope_test::kPrefix;
    const std::size_t kv_tail = rope_test::kPrefix;
    f.q[q_tail] = 0x8000u;
    f.q[q_tail + 1] = 0x0000u;
    f.q[q_tail + 2] = 0x0001u;
    f.q[q_tail + 3] = 0x8001u;
    f.kv[kv_tail] = 0x8000u;
    f.kv[kv_tail + 1] = 0x0000u;
    without_allocations([&] {
      core::rope_qkv(0, profile, f.q_input(), f.kv_input(), f.forward_workspace(),
                     f.q_output(), f.kv_output());
    });
    require(f.q_out[q_tail] == 0x8000u && f.q_out[q_tail + 1] == 0x0000u &&
                f.q_out[q_tail + 2] == 0x0001u && f.q_out[q_tail + 3] == 0x8001u,
            "position-zero forward signed-zero/identity anchors mismatch");
    require(f.kv_out[kv_tail] == 0x8000u && f.kv_out[kv_tail + 1] == 0x0000u,
            "position-zero KV signed-zero anchors mismatch");
    const auto forward = std::vector<std::uint16_t>(f.q_out.begin(), f.q_out.begin() + rope_test::kQCount);
    f.reset_destinations();
    without_allocations([&] {
      core::rope_attention_inverse(0, profile, forward, f.inverse_workspace(), f.inverse_output());
    });
    require(f.inverse_out[q_tail] == 0x0000u && f.inverse_out[q_tail + 1] == 0x0000u &&
                f.inverse_out[q_tail + 2] == 0x0001u && f.inverse_out[q_tail + 3] == 0x8001u,
            "position-zero inverse signed-zero/identity anchors mismatch");
    require(rope_test::prefixes_preserved(forward, f.inverse_out, core::kRopeHeads),
            "position-zero inverse changed a prefix");
  }
}

void profiles_are_distinct_on_nonzero_input() {
  Fixture base, yarn;
  core::rope_qkv(65536, core::RopeProfile::kBase, base.q_input(), base.kv_input(),
                 base.forward_workspace(), base.q_output(), base.kv_output());
  core::rope_qkv(65536, core::RopeProfile::kYarn, yarn.q_input(), yarn.kv_input(),
                 yarn.forward_workspace(), yarn.q_output(), yarn.kv_output());
  require(!rope_test::prefix_equal(base.q_out, yarn.q_out, rope_test::kQCount) ||
              !rope_test::prefix_equal(base.kv_out, yarn.kv_out, rope_test::kKvCount),
          "base and YaRN public outputs were not distinguished");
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
    allocation_positive_control();
    position_zero_signed_zero_identity();
    check_full_model_qkv(core::RopeProfile::kBase);
    check_full_model_qkv(core::RopeProfile::kYarn);
    check_full_model_inverse(core::RopeProfile::kBase);
    check_full_model_inverse(core::RopeProfile::kYarn);
    profiles_are_distinct_on_nonzero_input();
    std::cout << "P0040 public full-model RoPE consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0040 public full-model RoPE consumer: " << error.what() << '\n';
    return 1;
  }
}
