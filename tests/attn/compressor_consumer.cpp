// P0049 public-header full-model Compressor consumer. Two real model-sized
// steps with one shared zero projection matrix and a nonzero norm weight; no
// private header, trace buffers or mocks.

#include "df/attn/compressor.h"
#include "compressor_fixture.h"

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
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
using compressor_test::Fixture;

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
          "successful public Compressor consumption allocated storage");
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
          static_cast<void* (*)(std::size_t, std::align_val_t)>(&::operator new);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(&::operator delete);
      void* pointer = allocate(64, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned = true;
  }
  require(aligned, "aligned allocation positive control failed");
}

bool all_bits(const std::vector<std::uint32_t>& values, std::size_t count,
              std::uint32_t bits) {
  return std::all_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(count),
                     [bits](std::uint32_t value) { return value == bits; });
}

bool all_bits(const std::vector<std::uint16_t>& values, std::size_t count,
              std::uint16_t bits) {
  return std::all_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(count),
                     [bits](std::uint16_t value) { return value == bits; });
}

void public_full_model_call() {
  Fixture f(attn::kCompressorDim, attn::kCompressorHeadDim);
  f.set_shared_zero_weights();
  f.reset_destinations();
  const auto input_before = f.input;
  const auto norm_before = f.norm;
  const auto zero_before = f.shared_zero;

  const compressor_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x21u;
  attn::CompressorStep first{}, second{};
  _mm_setcsr(setting);
  try {
    without_allocations([&] {
      first = attn::compressor_step(
          f.input_span(), 0, f.state(), f.params(), f.next_state(),
          f.workspace(), f.latent_prefix());
    });
    require(_mm_getcsr() == setting, "public Compressor changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }

  require(first.next_position == 1 && !first.completed,
          "even position did not save one pending token");
  require(all_bits(f.next_kv, attn::kCompressorHeadDim, 0) &&
              all_bits(f.next_score, attn::kCompressorHeadDim, 0),
          "zero projection did not leave canonical zero pending rows");
  require(all_bits(f.latent, attn::kCompressorHeadDim,
                   compressor_test::kFill16),
          "even position wrote latent_out");
  require(all_bits(f.kv_work, attn::kCompressorHeadDim, 0) &&
              all_bits(f.score_work, attn::kCompressorHeadDim, 0),
          "even position did not stage both projections");
  require(f.tails_intact(), "even position changed a tail");

  f.accept_next_state();
  f.reset_destinations();
  try {
    without_allocations([&] {
      second = attn::compressor_step(
          f.input_span(), 1, f.state(), f.params(), f.next_state(),
          f.workspace(), f.latent_prefix());
    });
    require(_mm_getcsr() == setting, "public Compressor changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(second.next_position == 2 && second.completed,
          "odd position did not complete the group");
  require(all_bits(f.next_kv, attn::kCompressorHeadDim, 0) &&
              all_bits(f.next_score, attn::kCompressorHeadDim, 0),
          "completed group did not clear both canonical pending rows");
  for (std::size_t index = 0; index < attn::kCompressorHeadDim; ++index) {
    require(f.latent[index] == (f.norm[index] & 0x8000u),
            "zero pooled input did not preserve the norm weight zero sign");
  }
  require(all_bits(f.pooled_work, attn::kCompressorHeadDim, 0) &&
              all_bits(f.norm_input_work, attn::kCompressorHeadDim, 0),
          "completed group did not stage zero pooled/norm input");
  require(f.tails_intact(), "completed group changed a tail");
  require(f.input == input_before && f.norm == norm_before &&
              f.shared_zero == zero_before,
          "public Compressor changed read-only material");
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
void operator delete(void* pointer, std::size_t) noexcept { free_storage(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { free_storage(pointer); }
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
    static_assert(attn::kCompressorDim == 5120);
    static_assert(attn::kCompressorHeadDim == 512);
    static_assert(attn::kCompressorContext == 1'048'576);
    static_assert(attn::kCompressorRatio == 2);
    allocation_positive_controls();
    public_full_model_call();
    std::cout << "P0049 public full-model Compressor consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0049 public Compressor consumer: " << error.what() << '\n';
    return 1;
  }
}
