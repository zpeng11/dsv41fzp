// P0039 public-header consumer for grouped single-vector BF16 projection.
#include "df/core/bf16_grouped_linear.h"

#include <algorithm>
#include <array>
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

namespace {

namespace core = df::core;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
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
          "successful public grouped BF16 call allocated storage");
}

void allocation_positive_control() {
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
  require(detected && g_allocations.load(std::memory_order_relaxed) != 0,
          "allocation counter positive control failed");
}

void public_success_is_allocation_free() {
  constexpr std::size_t g = 2, n = 3, k = 3, outputs = g * n;
  std::array<std::uint16_t, g * k> input{
      0x3F80u, 0x4000u, 0x4040u, 0x4080u, 0x40A0u, 0x40C0u};
  std::array<std::uint16_t, g * n * k> weights{
      0x3F80u, 0, 0, 0, 0x3F80u, 0, 0, 0, 0x3F80u,
      0x3F80u, 0x3F80u, 0, 0, 0x3F80u, 0x3F80u, 0x3F80u, 0, 0x3F80u};
  std::array<std::uint32_t, outputs + 2> work{};
  std::array<std::uint16_t, outputs + 2> out{};
  work.fill(0xA5A5A5A5u);
  out.fill(0xA5A5u);
  const auto input_before = input;
  const auto weights_before = weights;

  without_allocations([&] {
    core::bf16_grouped_linear(input, {g, n, k, weights}, {work}, out);
  });

  constexpr std::array<std::uint16_t, outputs> expected{
      0x3F80u, 0x4000u, 0x4040u, 0x4110u, 0x4130u, 0x4120u};
  require(std::equal(expected.begin(), expected.end(), out.begin()),
          "public grouped BF16 output mismatch");
  require(out[outputs] == 0xA5A5u && out[outputs + 1] == 0xA5A5u,
          "public grouped BF16 output tail changed");
  require(work[outputs] == 0xA5A5A5A5u && work[outputs + 1] == 0xA5A5A5A5u,
          "public grouped BF16 workspace tail changed");
  require(input == input_before && weights == weights_before,
          "public grouped BF16 success changed read-only material");
}

void public_rejection_is_atomic() {
  constexpr std::size_t g = 1, n = 2, k = 2;
  std::array<std::uint16_t, g * k> input{0x3F80u, 0x4000u};
  std::array<std::uint16_t, g * n * k> weights{0x3F80u, 0, 0, 0x3F80u};
  std::array<std::uint32_t, g * n + 1> work{};
  std::array<std::uint16_t, g * n + 1> out{};
  work.fill(0xA5A5A5A5u);
  out.fill(0xA5A5u);
  const auto input_before = input;
  const auto weights_before = weights;
  const auto work_before = work;
  const auto out_before = out;

  rejects([&] {
    core::bf16_grouped_linear(input, {g, n, k, weights},
                              {{work.data(), g * n - 1}}, out);
  });
  require(input == input_before && weights == weights_before && work == work_before &&
              out == out_before,
          "public grouped BF16 rejection changed storage");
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

int main() {
  try {
    allocation_positive_control();
    public_success_is_allocation_free();
    public_rejection_is_atomic();
    std::cout << "P0039 public grouped BF16 consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0039 public grouped BF16 consumer: " << error.what() << '\n';
    return 1;
  }
}
