// P0037 public-header FFN consumer.

#include "df/core/ffn.h"
#include "ffn_fixture.h"

#include <atomic>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <xmmintrin.h>

namespace {

using ffn_test::Fixture;
namespace core = df::core;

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
  require(g_allocations.load(std::memory_order_relaxed) == 0, "successful FFN allocated storage");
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

void allocation_probe() {
  bool detected = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t) = &::operator new;
      void (*volatile release)(void*) noexcept = &::operator delete;
      void* pointer = allocate(16);
      release(pointer);
    });
  } catch (const std::runtime_error&) {
    detected = true;
  }
  require(detected, "allocation counter positive control failed");
}

void public_success_is_allocation_free_and_preserves_inputs() {
  Fixture fixture;
  const Fixture before = fixture;
  const auto descriptors = Fixture::descriptor_state(fixture.experts);
  const unsigned saved = _mm_getcsr();
  const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  _mm_setcsr(setting);
  std::array<std::uint32_t, core::kMhcCopies> next{};
  without_allocations([&] {
    next = core::ffn(fixture.residual, fixture.incoming_pre, fixture.params(true),
                     fixture.workspace(), fixture.output());
  });
  require(_mm_getcsr() == setting, "public FFN success changed MXCSR");
  _mm_setcsr(saved);
  require(fixture.readonly_equal(before), "public FFN success changed an input payload");
  require(Fixture::descriptor_state(fixture.experts) == descriptors,
          "public FFN success changed the expert table");
  require(fixture.tails_intact(), "public FFN success changed a destination tail");
  require(next != fixture.incoming_pre, "FFN returned incoming pre unchanged");
}

void public_rejection_is_atomic() {
  Fixture fixture;
  const Fixture before = fixture;
  auto params = fixture.params();
  params.norm_weight = params.norm_weight.first(ffn_test::kD - 1);
  const unsigned setting = (_mm_getcsr() & ~0xE07Fu) | 0x1F80u | 0x4000u | 0x8040u | 0x3Fu;
  _mm_setcsr(setting);
  rejects([&] {
    (void)core::ffn(fixture.residual, fixture.incoming_pre, params, fixture.workspace(),
                    fixture.output());
  });
  require(_mm_getcsr() == setting, "public FFN rejection changed MXCSR");
  require(fixture.readonly_equal(before) && fixture.tails_intact() && fixture.out == before.out &&
              fixture.collapsed_bf16 == before.collapsed_bf16 &&
              fixture.normalized_bf16 == before.normalized_bf16 && fixture.moe_bf16 == before.moe_bf16,
          "public FFN rejection changed caller storage");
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

int main() {
  try {
    allocation_probe();
    public_success_is_allocation_free_and_preserves_inputs();
    public_rejection_is_atomic();
    std::cout << "P0037 public FFN consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count.store(false, std::memory_order_relaxed);
    std::cerr << "P0037 public FFN consumer: " << error.what() << '\n';
    return 1;
  }
}
