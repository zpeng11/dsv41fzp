// P0038 public-header consumer for the FP8 matrix projection.
#include "df/quant/fp8_linear.h"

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

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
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

template <class Call>
std::size_t count_allocations(Call call) {
  g_allocations.store(0, std::memory_order_relaxed);
  g_count_allocations.store(true, std::memory_order_relaxed);
  try {
    call();
  } catch (...) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    throw;
  }
  g_count_allocations.store(false, std::memory_order_relaxed);
  return g_allocations.load(std::memory_order_relaxed);
}

void ordinary_call_is_allocation_free() {
  constexpr std::size_t kN = 64;
  constexpr std::size_t kK = 64;
  std::array<std::uint16_t, kK> input{};
  input.fill(0x3F80u);
  std::array<std::uint8_t, kN * kK> weights{};
  weights.fill(0x38u);
  std::array<std::uint8_t, (kN / 32) * (kK / 32)> scales{};
  scales.fill(0x7Fu);
  std::array<std::uint8_t, kK> work_codes{};
  std::array<std::uint8_t, kK / 32> work_scales{};
  work_codes.fill(0xA5u);
  work_scales.fill(0xA5u);
  std::array<std::uint16_t, kN + 3> out{};
  out.fill(0xA5A5u);

  const df::quant::Fp8Matrix matrix{kN, kK, weights, scales};
  const df::quant::Fp8LinearWorkspace work{work_codes, work_scales};
  const std::size_t allocations =
      count_allocations([&] { df::quant::fp8_linear(input, matrix, work, out); });
  require(allocations == 0, "successful public call allocated storage");
  for (std::size_t row = 0; row < kN; ++row) {
    require(out[row] == 0x4280u, "public output mismatch");
  }
  require(out[kN] == 0xA5A5u && out[kN + 1] == 0xA5A5u && out[kN + 2] == 0xA5A5u,
          "public output tail changed");
  require(work_codes[0] != 0xA5u && work_scales[0] != 0xA5u,
          "public workspace prefix was not written");
}

void read_only_sharing_is_legal() {
  constexpr std::size_t kN = 32;
  constexpr std::size_t kK = 32;
  std::array<std::uint16_t, kK> input{};
  input.fill(0x3F80u);
  std::array<std::uint8_t, kN * kK> shared_weights{};
  shared_weights.fill(0x38u);
  const std::span<const std::uint8_t> weights(shared_weights);
  const std::span<const std::uint8_t> scales = weights.first(kN / 32);
  std::array<std::uint8_t, kK> work_codes{};
  std::array<std::uint8_t, kK / 32> work_scales{};
  std::array<std::uint16_t, kN> out{};
  df::quant::fp8_linear(input, {kN, kK, weights, scales}, {work_codes, work_scales}, out);
  std::array<std::uint16_t, kN> baseline{};
  std::array<std::uint8_t, kN / 32> detached_scales{};
  std::copy(scales.begin(), scales.end(), detached_scales.begin());
  df::quant::fp8_linear(input, {kN, kK, weights, detached_scales},
                        {work_codes, work_scales}, baseline);
  require(out == baseline, "overlapping read-only input result mismatch");
}

void rejection_is_atomic() {
  constexpr std::size_t kN = 32;
  constexpr std::size_t kK = 32;
  std::array<std::uint16_t, kK> input{};
  input.fill(0x3F80u);
  std::array<std::uint8_t, kN * kK> weights{};
  weights.fill(0x38u);
  std::array<std::uint8_t, (kN / 32) * (kK / 32)> scales{0x7Fu};
  std::array<std::uint8_t, kK> work_codes{};
  std::array<std::uint8_t, kK / 32> work_scales{};
  std::array<std::uint16_t, kN + 1> out{};
  out.fill(0xA5A5u);
  const auto out_before = out;
  const auto codes_before = work_codes;
  const auto scales_before = work_scales;

  rejects([&] {
    df::quant::fp8_linear(input, {kN, kK, weights, scales},
                          {{work_codes.data(), kK - 1}, work_scales}, out);
  });
  require(out == out_before && work_codes == codes_before && work_scales == scales_before,
          "capacity rejection changed storage");

  weights.back() = 0x7Fu;
  rejects([&] {
    df::quant::fp8_linear(input, {kN, kK, weights, scales}, {work_codes, work_scales}, out);
  });
  require(out == out_before && work_codes == codes_before && work_scales == scales_before,
          "content rejection changed storage");

  weights.back() = 0x38u;
  rejects([&] {
    const std::span<std::uint8_t> aliased(reinterpret_cast<std::uint8_t*>(out.data()), kK);
    df::quant::fp8_linear(input, {kN, kK, weights, scales}, {aliased, work_scales}, out);
  });
  require(out == out_before, "overlap rejection changed output");
}

}  // namespace

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* pointer = std::malloc(size)) return pointer;
  throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

int main() {
  try {
    ordinary_call_is_allocation_free();
    read_only_sharing_is_legal();
    rejection_is_atomic();
    std::cout << "P0038 public FP8 matrix consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P0038 public FP8 matrix consumer: " << error.what() << '\n';
    return 1;
  }
}
