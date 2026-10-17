// P0036 public-header consumer and allocation boundary for all five mHC entries.
#include "df/core/mhc.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string_view>

namespace {
std::atomic<bool> counting{false};
std::atomic<std::size_t> allocations{0};

void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

template <class Call>
void no_allocation(Call call) {
  allocations = 0;
  counting = true;
  try {
    call();
  } catch (...) {
    counting = false;
    throw;
  }
  counting = false;
  require(allocations == 0, "successful mHC call allocated storage");
}

// Volatile calls keep allocation positive controls observable under optimization.
void allocation_controls() {
  void* (*volatile allocate)(std::size_t) = &::operator new;
  void (*volatile release)(void*) noexcept = &::operator delete;
  void* (*volatile allocate_aligned)(std::size_t, std::align_val_t) = &::operator new;
  void (*volatile release_aligned)(void*, std::align_val_t) noexcept = &::operator delete;
  for (bool aligned : {false, true}) {
    allocations = 0;
    counting = true;
    void* p = aligned ? allocate_aligned(64, std::align_val_t{64}) : allocate(16);
    if (aligned) release_aligned(p, std::align_val_t{64});
    else release(p);
    counting = false;
    require(allocations == 1, "allocation positive control failed");
  }
}

void consume() {
  namespace core = df::core;
  constexpr std::size_t d = 3;
  constexpr std::size_t width = core::kMhcCopies * d;
  constexpr std::uint32_t fill32 = 0xA5A5A5A5u;
  constexpr std::uint16_t fill16 = 0xA5A5u;
  std::array<std::uint16_t, d> x{0x3F80u, 0x3F80u, 0x3F80u};
  std::array<std::uint16_t, width> residual{};
  residual.fill(0x3F80u);
  std::array<std::uint32_t, core::kMhcMixCount * width> fn{};
  std::array<std::uint32_t, core::kMhcMixCount> base{}, logits{};
  std::array<std::uint32_t, 3> scale{0x3F800000u, 0x3F800000u, 0x3F800000u};
  std::array<std::uint32_t, 4> pre{0x3F800000u, 0, 0, 0}, post{};
  std::array<std::uint32_t, 16> comb{};
  for (std::size_t i = 0; i < core::kMhcCopies; ++i)
    comb[i * core::kMhcCopies + i] = 0x3F800000u;
  std::array<std::uint32_t, width + 1> first{}, second{}, third{};
  std::array<std::uint16_t, width + 1> out{};
  const auto reset = [&] {
    first.fill(fill32); second.fill(fill32); third.fill(fill32); out.fill(fill16);
  };
  reset();
  no_allocation([&] { core::rms_norm(x, x, {first, second}, out); });
  require(std::equal(x.begin(), x.end(), out.begin()), "RMSNorm unit input result");
  require(out[d] == fill16 && first[d] == fill32 && second[d] == fill32,
          "RMSNorm touched a tail");
  reset();
  no_allocation([&] { core::hc_pre(residual, pre, {first}, out); });
  require(std::equal(x.begin(), x.end(), out.begin()), "one-hot pre result");
  require(out[d] == fill16 && first[d] == fill32, "pre touched a tail");
  reset();
  no_allocation([&] { core::hc_post(x, residual, post, comb, {first, second, third}, out); });
  require(std::equal(residual.begin(), residual.end(), out.begin()), "identity post result");
  require(out[width] == fill16 && first[width] == fill32 && second[width] == fill32 &&
          third[width] == fill32, "post touched a tail");
  core::HcMixes mixes{}, split{};
  no_allocation([&] { mixes = core::hc_mixes(residual, {d, fn, scale, base}); });
  no_allocation([&] { split = core::hc_split_sinkhorn(logits, scale, base); });
  require(mixes.pre_bits == split.pre_bits && mixes.post_bits == split.post_bits &&
          mixes.comb_bits == split.comb_bits, "zero projection/split connectivity");
  require(std::all_of(mixes.post_bits.begin(), mixes.post_bits.end(),
                     [](auto bits) { return bits == 0x3F800000u; }), "zero-logit post result");

  for (std::size_t i = 0; i < base.size(); ++i)
    base[i] = i % 2 == 0 ? 0x3F000000u : 0xBFC00000u;
  no_allocation([&] { mixes = core::hc_mixes(residual, {d, fn, scale, base}); });
  no_allocation([&] { split = core::hc_split_sinkhorn(logits, scale, base); });
  require(mixes.pre_bits == split.pre_bits && mixes.comb_bits == split.comb_bits,
          "nontrivial certification connectivity");

  reset();
  const auto saved_out = out;
  const auto saved_work = first;
  const auto saved_second = second;
  auto weight = x;
  weight.back() = 0x7F80u;
  bool rejected = false;
  try {
    core::rms_norm(x, weight, {first, second}, out);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected && out == saved_out && first == saved_work && second == saved_second,
          "late parameter rejection");
  require(std::all_of(residual.begin(), residual.end(),
                     [](auto bits) { return bits == 0x3F80u; }), "consumer input changed");
}
}  // namespace

void* operator new(std::size_t size) {
  if (counting.load(std::memory_order_relaxed)) allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* p = std::malloc(size == 0 ? 1 : size)) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t size, std::align_val_t alignment) {
  if (counting.load(std::memory_order_relaxed)) allocations.fetch_add(1, std::memory_order_relaxed);
  void* p = nullptr;
  if (posix_memalign(&p, static_cast<std::size_t>(alignment), size == 0 ? 1 : size) == 0) return p;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
  return ::operator new(size, alignment);
}
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

int main() {
  try {
    allocation_controls();
    consume();
    std::cout << "P0036 public consumer: all five entries passed\n";
    return 0;
  } catch (const std::exception& error) {
    counting = false;
    std::cerr << "P0036 consumer: " << error.what() << '\n';
    return 1;
  }
}
