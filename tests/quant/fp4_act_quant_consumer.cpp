// P0048 public-header consumer for fixed-profile FP4 activation quantization.
#include "df/quant/fp4_act_quant.h"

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
#include <tuple>
#include <type_traits>

namespace {

namespace q = df::quant;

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

// Observes operator new and new[] only; malloc calls are outside this probe.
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

constexpr std::array<std::uint16_t, 48> kMainInput{
    0x3F80, 0xBF80, 0x0000, 0x8000, 0x0001, 0x8001, 0x3C00, 0xBC00,
    0,      0,      0,      0,      0,      0,      0,      0,
    0x3C41, 0xBC41, 0x40C0, 0xC0C0, 0,      0,      0,      0,
    0,      0,      0,      0,      0,      0,      0,      0,
    0x4528, 0xC528, 0x4148, 0xC148, 0x43E0, 0xC3E0, 0,      0,
    0,      0,      0,      0,      0,      0,      0,      0,
};

constexpr std::array<std::uint8_t, 24> kMainPacked{
    0xF7, 0x80, 0x80, 0x80, 0x00, 0x00, 0x00, 0x00,
    0x80, 0xF7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xF7, 0x80, 0xA2, 0x00, 0x00, 0x00, 0x00, 0x00,
};

constexpr std::array<std::uint8_t, 3> kMainScales{0x23, 0x38, 0x7E};

constexpr std::array<std::uint16_t, 64> kIndexInput{
    0x0000, 0x8000, 0x0001, 0x8001, 0x0080, 0x8080, 0x007F, 0x807F,
    0x3F80, 0xBF80, 0x3C00, 0xBC00, 0,      0,      0,      0,
    0,      0,      0,      0,      0,      0,      0,      0,
    0,      0,      0,      0,      0,      0,      0,      0,
    0x7F7F, 0xFF7F, 0x7F60, 0xFF60, 0x4528, 0xC528, 0x43E0, 0xC3E0,
    0,      0,      0,      0,      0,      0,      0,      0,
    0,      0,      0,      0,      0,      0,      0,      0,
    0,      0,      0,      0,      0,      0,      0,      0,
};

constexpr std::array<std::uint8_t, 32> kIndexPacked{
    0x80, 0x80, 0x80, 0x80, 0xE6, 0x80, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0xE6, 0xE6, 0x80, 0x80, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

constexpr std::array<std::uint8_t, 2> kIndexScales{0x7D, 0xFD};

void known_profile_constants() {
  std::array<std::uint8_t, kMainPacked.size()> packed{};
  std::array<std::uint8_t, kMainScales.size()> scales{};
  q::fp4_act_quant(kMainInput, q::Fp4QuantProfile::kMainKv, packed, scales);
  require(packed == kMainPacked, "main KV packed bytes mismatch");
  require(scales == kMainScales, "main KV scale bytes mismatch");

  std::array<std::uint8_t, kIndexPacked.size()> index_packed{};
  std::array<std::uint8_t, kIndexScales.size()> index_scales{};
  q::fp4_act_quant(kIndexInput, q::Fp4QuantProfile::kIndexQk, index_packed, index_scales);
  require(index_packed == kIndexPacked, "index Q/K packed bytes mismatch");
  require(index_scales == kIndexScales, "index Q/K scale bytes mismatch");
}

void tails_and_input_are_untouched() {
  const auto check = [](q::Fp4QuantProfile profile, std::size_t groups,
                        std::uint8_t packed_byte, std::uint8_t scale_byte) {
    std::array<std::uint16_t, 64> input{};
    input.fill(0x3F80);
    const auto input_before = input;
    std::array<std::uint8_t, 35> packed{};
    packed.fill(0xA5);
    std::array<std::uint8_t, 7> scales{};
    scales.fill(0xA5);

    q::fp4_act_quant(input, profile, packed, scales);
    require(input == input_before, "public call changed its input");
    require(std::all_of(packed.begin(), packed.begin() + 32,
                        [packed_byte](std::uint8_t value) { return value == packed_byte; }),
            "public packed prefix mismatch");
    require(std::all_of(scales.begin(), scales.begin() + static_cast<std::ptrdiff_t>(groups),
                        [scale_byte](std::uint8_t value) { return value == scale_byte; }),
            "public scale prefix mismatch");
    require(std::all_of(packed.begin() + 32, packed.end(),
                        [](std::uint8_t value) { return value == 0xA5; }),
            "public packed tail changed");
    require(std::all_of(scales.begin() + static_cast<std::ptrdiff_t>(groups), scales.end(),
                        [](std::uint8_t value) { return value == 0xA5; }),
            "public scale tail changed");
  };

  check(q::Fp4QuantProfile::kMainKv, 4, 0x77, 0x23);
  check(q::Fp4QuantProfile::kIndexQk, 2, 0x66, 0x7D);
}

struct LargeGroup {
  std::uint16_t anchor;
  std::uint8_t scale;
  std::uint8_t packed;
};

void large_k_stack_sample() {
  constexpr std::size_t kLargeK = 4096;
  std::array<std::uint16_t, kLargeK> input{};
  std::array<std::uint8_t, kLargeK / 2 + 4> packed{};
  std::array<std::uint8_t, 256 + 2> scales{};

  const auto check = [&](q::Fp4QuantProfile profile, std::size_t group,
                         std::size_t groups, const auto& table) {
    constexpr std::size_t kTable = std::tuple_size_v<std::decay_t<decltype(table)>>;
    for (std::size_t g = 0; g < groups; ++g) {
      const LargeGroup& entry = table[g % kTable];
      for (std::size_t i = 0; i < group; ++i) {
        input[g * group + i] =
            static_cast<std::uint16_t>(entry.anchor | ((i & 1) == 0 ? 0u : 0x8000u));
      }
    }
    const auto input_before = input;
    packed.fill(0xA5);
    scales.fill(0xA5);

    q::fp4_act_quant(input, profile, std::span<std::uint8_t>(packed.data(), kLargeK / 2),
                     std::span<std::uint8_t>(scales.data(), groups));
    require(input == input_before, "large public call changed its input");
    for (std::size_t g = 0; g < groups; ++g) {
      const LargeGroup& entry = table[g % kTable];
      const std::size_t begin = g * group / 2;
      require(std::all_of(packed.begin() + static_cast<std::ptrdiff_t>(begin),
                          packed.begin() + static_cast<std::ptrdiff_t>(begin + group / 2),
                          [&entry](std::uint8_t value) { return value == entry.packed; }),
              "large public packed group mismatch");
      require(scales[g] == entry.scale, "large public scale mismatch");
    }
    require(std::all_of(packed.begin() + kLargeK / 2, packed.end(),
                        [](std::uint8_t value) { return value == 0xA5; }),
            "large public packed tail changed");
    require(std::all_of(scales.begin() + static_cast<std::ptrdiff_t>(groups), scales.end(),
                        [](std::uint8_t value) { return value == 0xA5; }),
            "large public scale tail changed");
  };

  constexpr std::array<LargeGroup, 4> kMainGroups{{
      {0x0000, 0x01, 0x80},
      {0x3C41, 0x01, 0xF7},
      {0x3F80, 0x23, 0xF7},
      {0x4528, 0x7E, 0xF7},
  }};
  constexpr std::array<LargeGroup, 4> kIndexGroups{{
      {0x0000, 0x01, 0x80},
      {0x0080, 0x01, 0xA2},
      {0x3F80, 0x7D, 0xE6},
      {0x7F7F, 0xFD, 0xE6},
  }};

  check(q::Fp4QuantProfile::kMainKv, 16, kLargeK / 16, kMainGroups);
  check(q::Fp4QuantProfile::kIndexQk, 32, kLargeK / 32, kIndexGroups);
}

void rejection_is_atomic() {
  const auto check = [](q::Fp4QuantProfile profile, std::size_t groups) {
    std::array<std::uint16_t, 64> input{};
    std::array<std::uint8_t, 32> packed{};
    std::array<std::uint8_t, 4> scales{};

    const auto reset = [&] {
      input.fill(0x3F80);
      packed.fill(0xA5);
      scales.fill(0xA5);
    };
    const auto expect_rejection = [&](auto call) {
      const auto input_before = input;
      const auto packed_before = packed;
      const auto scales_before = scales;
      rejects(call);
      require(input == input_before, "rejection changed input storage");
      require(packed == packed_before, "rejection changed packed storage");
      require(scales == scales_before, "rejection changed scale storage");
    };

    reset();
    expect_rejection([&] {
      q::fp4_act_quant(input, static_cast<q::Fp4QuantProfile>(2), packed, scales);
    });
    expect_rejection([&] {
      q::fp4_act_quant(input, static_cast<q::Fp4QuantProfile>(255), packed, scales);
    });

    reset();
    input.back() = 0x7F80;
    expect_rejection([&] { q::fp4_act_quant(input, profile, packed, scales); });

    reset();
    if (profile == q::Fp4QuantProfile::kMainKv) {
      input.back() = 0x4529;
      expect_rejection([&] { q::fp4_act_quant(input, profile, packed, scales); });
    }

    reset();
    expect_rejection([&] {
      std::span<const std::uint16_t> empty;
      q::fp4_act_quant(empty, profile, packed, scales);
    });
    expect_rejection([&] {
      std::array<std::uint16_t, 63> short_input{};
      short_input.fill(0x3F80);
      q::fp4_act_quant(short_input, profile, packed, scales);
    });
    expect_rejection([&] {
      std::array<std::uint16_t, 65> long_input{};
      long_input.fill(0x3F80);
      q::fp4_act_quant(long_input, profile, packed, scales);
    });
    expect_rejection([&] {
      q::fp4_act_quant(input, profile, std::span<std::uint8_t>(packed.data(), 31),
                       std::span<std::uint8_t>(scales.data(), groups));
    });
    expect_rejection([&] {
      q::fp4_act_quant(input, profile, packed,
                       std::span<std::uint8_t>(scales.data(), groups - 1));
    });

    reset();
    const std::uint16_t boundary =
        profile == q::Fp4QuantProfile::kMainKv ? 0x4528 : 0x7F7F;
    input.back() = boundary;
    const auto boundary_input = input;
    q::fp4_act_quant(input, profile, packed, scales);
    require(input == boundary_input, "boundary acceptance changed its input");
    require(scales[groups - 1] == (profile == q::Fp4QuantProfile::kMainKv ? 0x7E : 0xFD),
            "boundary acceptance produced the wrong final scale");
  };

  check(q::Fp4QuantProfile::kMainKv, 4);
  check(q::Fp4QuantProfile::kIndexQk, 2);
}

void successful_calls_allocate_nothing() {
  std::array<std::uint16_t, 64> input{};
  input.fill(0x3F80);
  std::array<std::uint8_t, 32> packed{};
  std::array<std::uint8_t, 4> scales{};

  require(count_allocations([&] {
            q::fp4_act_quant(input, q::Fp4QuantProfile::kMainKv, packed, scales);
          }) == 0,
          "successful main KV call allocated through operator new");
  require(count_allocations([&] {
            q::fp4_act_quant(input, q::Fp4QuantProfile::kIndexQk, packed, scales);
          }) == 0,
          "successful index Q/K call allocated through operator new");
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
    known_profile_constants();
    tails_and_input_are_untouched();
    large_k_stack_sample();
    rejection_is_atomic();
    successful_calls_allocate_nothing();
    std::cout << "P0048 public FP4 activation quant consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P0048 public FP4 activation quant consumer: " << error.what() << '\n';
    return 1;
  }
}
