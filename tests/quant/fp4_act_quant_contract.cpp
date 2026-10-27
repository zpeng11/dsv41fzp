// P0048 FP4 activation quantization preflight, storage, observation and environment contract.
#include "df/quant/fp4_act_quant.h"
#include "fp4_act_quant_detail.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <xmmintrin.h>

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>
#elif defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

namespace q = df::quant;
namespace detail = df::quant::detail;

constexpr std::size_t kK = 64;
constexpr std::size_t kMainGroup = 16;
constexpr std::size_t kIndexGroup = 32;
constexpr std::uint8_t kSentinel = 0xA5;
constexpr std::uint32_t kSentinelWord = 0xDEADBEEFu;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

std::size_t group_size(q::Fp4QuantProfile profile) {
  return profile == q::Fp4QuantProfile::kMainKv ? kMainGroup : kIndexGroup;
}

std::size_t group_count(q::Fp4QuantProfile profile) { return kK / group_size(profile); }

constexpr std::size_t packed_bytes() { return kK / 2; }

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
          "successful call allocated through operator new");
}

struct Fixture {
  std::array<std::uint16_t, kK> input;
  std::array<std::uint8_t, kK / 2 + 4> packed;
  std::array<std::uint8_t, 4 + 4> scales;
  std::array<std::uint32_t, 4 + 2> amax_bits;
  std::array<std::uint32_t, 4 + 2> bounded_amax_bits;
  std::array<std::uint32_t, 4 + 2> scale_input_bits;
  std::array<std::uint32_t, kK + 2> quotient_bits;
  std::array<std::uint32_t, kK + 2> clamped_bits;

  Fixture() {
    input.fill(0x3F80u);
    packed.fill(kSentinel);
    scales.fill(kSentinel);
    amax_bits.fill(kSentinelWord);
    bounded_amax_bits.fill(kSentinelWord);
    scale_input_bits.fill(kSentinelWord);
    quotient_bits.fill(kSentinelWord);
    clamped_bits.fill(kSentinelWord);
  }

  bool same(const Fixture& other) const {
    return input == other.input && packed == other.packed && scales == other.scales &&
           amax_bits == other.amax_bits && bounded_amax_bits == other.bounded_amax_bits &&
           scale_input_bits == other.scale_input_bits && quotient_bits == other.quotient_bits &&
           clamped_bits == other.clamped_bits;
  }
};

std::span<std::uint8_t> packed_span(Fixture& fixture) {
  return {fixture.packed.data(), packed_bytes()};
}

std::span<std::uint8_t> scales_span(Fixture& fixture, q::Fp4QuantProfile profile) {
  return {fixture.scales.data(), group_count(profile)};
}

detail::Fp4QuantTrace exact_trace(Fixture& fixture, q::Fp4QuantProfile profile) {
  const std::size_t groups = group_count(profile);
  return {std::span<std::uint32_t>(fixture.amax_bits.data(), groups),
          std::span<std::uint32_t>(fixture.bounded_amax_bits.data(), groups),
          std::span<std::uint32_t>(fixture.scale_input_bits.data(), groups),
          std::span<std::uint32_t>(fixture.quotient_bits.data(), kK),
          std::span<std::uint32_t>(fixture.clamped_bits.data(), kK)};
}

void call_plain(Fixture& fixture, q::Fp4QuantProfile profile) {
  q::fp4_act_quant(fixture.input, profile, packed_span(fixture), scales_span(fixture, profile));
}

void call_traced(Fixture& fixture, q::Fp4QuantProfile profile) {
  detail::trace_fp4_act_quant(fixture.input, profile, packed_span(fixture),
                              scales_span(fixture, profile), exact_trace(fixture, profile));
}

template <class Call>
void atomic_rejection(std::string_view label, Fixture& fixture, Call call) {
  const Fixture before = fixture;
  try {
    rejects(call);
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(fixture.same(before), std::string(label) + " changed caller storage");
}

void verify_uniform(Fixture& fixture, q::Fp4QuantProfile profile, bool traced) {
  const std::uint8_t packed_byte =
      profile == q::Fp4QuantProfile::kMainKv ? 0x77u : 0x66u;
  const std::uint8_t scale_byte =
      profile == q::Fp4QuantProfile::kMainKv ? 0x23u : 0x7Du;
  const std::uint32_t quotient =
      profile == q::Fp4QuantProfile::kMainKv ? 0x40BA2E8Cu : 0x40800000u;
  for (std::size_t i = 0; i < packed_bytes(); ++i) {
    require(fixture.packed[i] == packed_byte, "uniform packed byte mismatch");
  }
  for (std::size_t group = 0; group < group_count(profile); ++group) {
    require(fixture.scales[group] == scale_byte, "uniform scale mismatch");
    if (traced) {
      require(fixture.amax_bits[group] == 0x3F800000u &&
                  fixture.bounded_amax_bits[group] == 0x3F800000u &&
                  fixture.scale_input_bits[group] == 0x3E2AAAABu,
              "uniform group observation mismatch");
    }
  }
  if (traced) {
    for (std::size_t i = 0; i < kK; ++i) {
      require(fixture.quotient_bits[i] == quotient && fixture.clamped_bits[i] == quotient,
              "uniform element observation mismatch");
    }
  }
}

void count_and_range_helpers() {
  using q::Fp4QuantProfile;
  require(detail::check_fp4_quant_counts(16, Fp4QuantProfile::kMainKv, false) == 1,
          "main count mismatch");
  require(detail::check_fp4_quant_counts(32, Fp4QuantProfile::kMainKv, false) == 2,
          "main count mismatch");
  require(detail::check_fp4_quant_counts(64, Fp4QuantProfile::kMainKv, true) == 4,
          "main traced count mismatch");
  require(detail::check_fp4_quant_counts(32, Fp4QuantProfile::kIndexQk, false) == 1,
          "index count mismatch");
  require(detail::check_fp4_quant_counts(96, Fp4QuantProfile::kIndexQk, false) == 3,
          "index count mismatch");
  require(detail::check_fp4_quant_counts(64, Fp4QuantProfile::kIndexQk, true) == 2,
          "index traced count mismatch");

  rejects([] { (void)detail::check_fp4_quant_counts(0, Fp4QuantProfile::kMainKv, false); });
  rejects([] { (void)detail::check_fp4_quant_counts(15, Fp4QuantProfile::kMainKv, false); });
  rejects([] { (void)detail::check_fp4_quant_counts(17, Fp4QuantProfile::kMainKv, false); });
  rejects([] { (void)detail::check_fp4_quant_counts(31, Fp4QuantProfile::kIndexQk, false); });
  rejects([] { (void)detail::check_fp4_quant_counts(33, Fp4QuantProfile::kIndexQk, false); });
  rejects([] {
    (void)detail::check_fp4_quant_counts(16, static_cast<Fp4QuantProfile>(2), false);
  });
  rejects([] {
    (void)detail::check_fp4_quant_counts(16, static_cast<Fp4QuantProfile>(255), true);
  });

  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  const std::size_t main_input_overflow =
      ((kMax / sizeof(std::uint16_t)) / kMainGroup + 1) * kMainGroup;
  const std::size_t index_input_overflow =
      ((kMax / sizeof(std::uint16_t)) / kIndexGroup + 1) * kIndexGroup;
  const std::size_t main_trace_overflow =
      ((kMax / sizeof(std::uint32_t)) / kMainGroup + 1) * kMainGroup;
  const std::size_t index_trace_overflow =
      ((kMax / sizeof(std::uint32_t)) / kIndexGroup + 1) * kIndexGroup;
  rejects([&] {
    (void)detail::check_fp4_quant_counts(main_input_overflow, Fp4QuantProfile::kMainKv, false);
  });
  rejects([&] {
    (void)detail::check_fp4_quant_counts(index_input_overflow, Fp4QuantProfile::kIndexQk, false);
  });
  rejects([&] {
    (void)detail::check_fp4_quant_counts(main_trace_overflow, Fp4QuantProfile::kMainKv, true);
  });
  rejects([&] {
    (void)detail::check_fp4_quant_counts(index_trace_overflow, Fp4QuantProfile::kIndexQk, true);
  });

  detail::check_fp4_quant_range(0, 0);
  detail::check_fp4_quant_range(1, 0);
  detail::check_fp4_quant_range(kMax, 0);
  detail::check_fp4_quant_range(1, 1);
  detail::check_fp4_quant_range(kMax - 1, 1);
  detail::check_fp4_quant_range(kMax - 7, 7);
  rejects([] { detail::check_fp4_quant_range(0, 1); });
  rejects([] { detail::check_fp4_quant_range(0, kMax); });
  rejects([] { detail::check_fp4_quant_range(kMax, 1); });
  rejects([] { detail::check_fp4_quant_range(kMax - 1, 2); });
  rejects([] { detail::check_fp4_quant_range(kMax - 7, 8); });

  Fixture fixture;
  atomic_rejection("null input", fixture, [&] {
    q::fp4_act_quant(std::span<const std::uint16_t>(static_cast<const std::uint16_t*>(nullptr), kK),
                     q::Fp4QuantProfile::kMainKv, packed_span(fixture),
                     scales_span(fixture, q::Fp4QuantProfile::kMainKv));
  });
  atomic_rejection("null packed", fixture, [&] {
    q::fp4_act_quant(fixture.input, q::Fp4QuantProfile::kMainKv,
                     std::span<std::uint8_t>(static_cast<std::uint8_t*>(nullptr), packed_bytes()),
                     scales_span(fixture, q::Fp4QuantProfile::kMainKv));
  });
  atomic_rejection("null scales", fixture, [&] {
    q::fp4_act_quant(
        fixture.input, q::Fp4QuantProfile::kMainKv, packed_span(fixture),
        std::span<std::uint8_t>(static_cast<std::uint8_t*>(nullptr),
                                group_count(q::Fp4QuantProfile::kMainKv)));
  });
  detail::Fp4QuantTrace null_trace = exact_trace(fixture, q::Fp4QuantProfile::kMainKv);
  null_trace.amax_bits =
      std::span<std::uint32_t>(static_cast<std::uint32_t*>(nullptr),
                               group_count(q::Fp4QuantProfile::kMainKv));
  atomic_rejection("null trace", fixture, [&] {
    detail::trace_fp4_act_quant(fixture.input, q::Fp4QuantProfile::kMainKv,
                                packed_span(fixture),
                                scales_span(fixture, q::Fp4QuantProfile::kMainKv), null_trace);
  });
}

void capacities_and_atomicity() {
  using q::Fp4QuantProfile;
  for (const Fp4QuantProfile profile : {Fp4QuantProfile::kMainKv, Fp4QuantProfile::kIndexQk}) {
    Fixture fixture;
    const std::size_t groups = group_count(profile);

    atomic_rejection("input short", fixture, [&] {
      q::fp4_act_quant(std::span<const std::uint16_t>(fixture.input).first(kK - 1), profile,
                       packed_span(fixture), scales_span(fixture, profile));
    });
    atomic_rejection("input empty", fixture, [&] {
      q::fp4_act_quant(std::span<const std::uint16_t>(), profile, packed_span(fixture),
                       scales_span(fixture, profile));
    });
    atomic_rejection("input long", fixture, [&] {
      std::array<std::uint16_t, kK + 1> input{};
      input.fill(0x3F80u);
      q::fp4_act_quant(input, profile, packed_span(fixture), scales_span(fixture, profile));
    });
    atomic_rejection("packed short", fixture, [&] {
      q::fp4_act_quant(fixture.input, profile,
                       packed_span(fixture).first(packed_bytes() - 1),
                       scales_span(fixture, profile));
    });
    atomic_rejection("scales short", fixture, [&] {
      q::fp4_act_quant(fixture.input, profile, packed_span(fixture),
                       scales_span(fixture, profile).first(groups - 1));
    });
    atomic_rejection("invalid enum", fixture, [&] {
      q::fp4_act_quant(fixture.input, static_cast<Fp4QuantProfile>(2), packed_span(fixture),
                       scales_span(fixture, profile));
    });
    atomic_rejection("invalid enum trace", fixture, [&] {
      detail::trace_fp4_act_quant(fixture.input, static_cast<Fp4QuantProfile>(255),
                                  packed_span(fixture), scales_span(fixture, profile),
                                  exact_trace(fixture, profile));
    });

    const auto trace_with = [&](int field, int delta) {
      const auto length = [&](int index, std::size_t base) {
        return index == field
                   ? static_cast<std::size_t>(static_cast<std::ptrdiff_t>(base) + delta)
                   : base;
      };
      return detail::Fp4QuantTrace{
          std::span<std::uint32_t>(fixture.amax_bits.data(), length(0, groups)),
          std::span<std::uint32_t>(fixture.bounded_amax_bits.data(), length(1, groups)),
          std::span<std::uint32_t>(fixture.scale_input_bits.data(), length(2, groups)),
          std::span<std::uint32_t>(fixture.quotient_bits.data(), length(3, kK)),
          std::span<std::uint32_t>(fixture.clamped_bits.data(), length(4, kK))};
    };
    for (int field = 0; field < 5; ++field) {
      for (const int delta : {-1, 1}) {
        atomic_rejection("trace length", fixture, [&] {
          detail::trace_fp4_act_quant(fixture.input, profile, packed_span(fixture),
                                      scales_span(fixture, profile),
                                      trace_with(field, delta));
        });
      }
    }

    Fixture exact;
    call_plain(exact, profile);
    verify_uniform(exact, profile, false);
    Fixture observed;
    call_traced(observed, profile);
    verify_uniform(observed, profile, true);
  }
}

constexpr std::size_t kArenaBytes = 4096;
constexpr std::size_t kInputOffset = 0;
constexpr std::size_t kPackedOffset = 512;
constexpr std::size_t kScalesOffset = 768;
constexpr std::size_t kTraceOffset = 1024;
constexpr std::size_t kTraceStride = 320;

struct Arena {
  alignas(64) std::array<std::uint8_t, kArenaBytes> bytes{};
  Arena() { bytes.fill(kSentinel); }
};

void fill_arena_input(Arena& arena) {
  auto* input = reinterpret_cast<std::uint16_t*>(arena.bytes.data() + kInputOffset);
  for (std::size_t i = 0; i < kK; ++i) input[i] = 0x3F80u;
}

std::span<const std::uint16_t> arena_input(const Arena& arena) {
  return {reinterpret_cast<const std::uint16_t*>(arena.bytes.data() + kInputOffset), kK};
}

std::span<std::uint32_t> trace_region(Arena& arena, int index, std::size_t count) {
  return {reinterpret_cast<std::uint32_t*>(arena.bytes.data() + kTraceOffset +
                                           static_cast<std::size_t>(index) * kTraceStride),
          count};
}

detail::Fp4QuantTrace trace_with_alias(Arena& arena, q::Fp4QuantProfile profile, int field,
                                       std::uint8_t* target, std::size_t count) {
  const std::size_t groups = group_count(profile);
  const auto span_for = [&](int index) {
    if (index == field) {
      return std::span<std::uint32_t>(reinterpret_cast<std::uint32_t*>(target), count);
    }
    return trace_region(arena, index, index < 3 ? groups : kK);
  };
  return {span_for(0), span_for(1), span_for(2), span_for(3), span_for(4)};
}

void call_arena_trace(Arena& arena, q::Fp4QuantProfile profile,
                      const detail::Fp4QuantTrace& trace) {
  detail::trace_fp4_act_quant(
      arena_input(arena), profile,
      std::span<std::uint8_t>(arena.bytes.data() + kPackedOffset, packed_bytes()),
      std::span<std::uint8_t>(arena.bytes.data() + kScalesOffset, group_count(profile)), trace);
}

void alias_checks() {
  using q::Fp4QuantProfile;
  for (const Fp4QuantProfile profile : {Fp4QuantProfile::kMainKv, Fp4QuantProfile::kIndexQk}) {
    const std::size_t groups = group_count(profile);

    const auto public_rejection = [&](std::string_view label, Arena& arena,
                                      std::span<std::uint8_t> packed,
                                      std::span<std::uint8_t> scales) {
      fill_arena_input(arena);
      const auto before = arena.bytes;
      try {
        rejects([&] { q::fp4_act_quant(arena_input(arena), profile, packed, scales); });
      } catch (const std::exception& error) {
        throw std::runtime_error(std::string(label) + ": " + error.what());
      }
      require(arena.bytes == before, std::string(label) + " changed external storage");
    };

    {
      Arena arena;
      public_rejection(
          "packed/input", arena,
          std::span<std::uint8_t>(arena.bytes.data() + kInputOffset, packed_bytes()),
          std::span<std::uint8_t>(arena.bytes.data() + kScalesOffset, groups));
    }
    {
      Arena arena;
      public_rejection(
          "packed/input tail", arena,
          std::span<std::uint8_t>(arena.bytes.data() + kK * sizeof(std::uint16_t) - 16,
                                  packed_bytes()),
          std::span<std::uint8_t>(arena.bytes.data() + kScalesOffset, groups));
    }
    {
      Arena arena;
      public_rejection("scales/input", arena,
                       std::span<std::uint8_t>(arena.bytes.data() + kPackedOffset, packed_bytes()),
                       std::span<std::uint8_t>(arena.bytes.data() + kInputOffset + 96, groups));
    }
    {
      Arena arena;
      public_rejection("packed/scales", arena,
                       std::span<std::uint8_t>(arena.bytes.data() + kPackedOffset, packed_bytes()),
                       std::span<std::uint8_t>(arena.bytes.data() + kPackedOffset, groups));
    }
    {
      Arena arena;
      public_rejection(
          "packed/scales end", arena,
          std::span<std::uint8_t>(arena.bytes.data() + kPackedOffset, packed_bytes()),
          std::span<std::uint8_t>(arena.bytes.data() + kPackedOffset + packed_bytes() - 1,
                                  groups));
    }
    {
      Arena arena;
      public_rejection(
          "all/input", arena,
          std::span<std::uint8_t>(arena.bytes.data() + kInputOffset, packed_bytes()),
          std::span<std::uint8_t>(arena.bytes.data() + kInputOffset, groups));
    }

    for (int field = 0; field < 5; ++field) {
      const std::size_t count = field < 3 ? groups : kK;
      for (const std::size_t offset : {kInputOffset, kPackedOffset, kScalesOffset}) {
        Arena arena;
        fill_arena_input(arena);
        const auto before = arena.bytes;
        const detail::Fp4QuantTrace trace =
            trace_with_alias(arena, profile, field, arena.bytes.data() + offset, count);
        try {
          rejects([&] { call_arena_trace(arena, profile, trace); });
        } catch (const std::exception& error) {
          throw std::runtime_error("trace/read or trace/output: " + std::string(error.what()));
        }
        require(arena.bytes == before, "trace/read or trace/output changed storage");
      }
      for (int other = 0; other < 5; ++other) {
        if (other == field) continue;
        Arena arena;
        fill_arena_input(arena);
        const auto before = arena.bytes;
        const detail::Fp4QuantTrace trace = trace_with_alias(
            arena, profile, field,
            arena.bytes.data() + kTraceOffset + static_cast<std::size_t>(other) * kTraceStride,
            count);
        try {
          rejects([&] { call_arena_trace(arena, profile, trace); });
        } catch (const std::exception& error) {
          throw std::runtime_error("trace/trace: " + std::string(error.what()));
        }
        require(arena.bytes == before, "trace/trace changed storage");
      }
    }
  }
}

void adjacency_and_tails() {
  using q::Fp4QuantProfile;
  for (const Fp4QuantProfile profile : {Fp4QuantProfile::kMainKv, Fp4QuantProfile::kIndexQk}) {
    const std::size_t groups = group_count(profile);
    const std::uint8_t packed_byte =
        profile == q::Fp4QuantProfile::kMainKv ? 0x77u : 0x66u;
    const std::uint8_t scale_byte =
        profile == q::Fp4QuantProfile::kMainKv ? 0x23u : 0x7Du;

    {
      alignas(64) std::array<std::uint8_t, kK * sizeof(std::uint16_t) + packed_bytes() + 8>
          bytes{};
      auto* input = reinterpret_cast<std::uint16_t*>(bytes.data());
      for (std::size_t i = 0; i < kK; ++i) input[i] = 0x3F80u;
      std::array<std::uint16_t, kK> input_before{};
      std::copy(input, input + kK, input_before.begin());
      q::fp4_act_quant(std::span<const std::uint16_t>(input, kK), profile,
                       std::span<std::uint8_t>(bytes.data() + kK * sizeof(std::uint16_t),
                                               packed_bytes()),
                       std::span<std::uint8_t>(
                           bytes.data() + kK * sizeof(std::uint16_t) + packed_bytes(), groups));
      require(std::equal(input, input + kK, input_before.begin()),
              "exact adjacency changed the input");
      require(std::all_of(bytes.begin() + kK * sizeof(std::uint16_t),
                          bytes.begin() + kK * sizeof(std::uint16_t) + packed_bytes(),
                          [packed_byte](std::uint8_t value) { return value == packed_byte; }),
              "exact adjacency packed prefix mismatch");
      require(std::all_of(bytes.begin() + kK * sizeof(std::uint16_t) + packed_bytes(),
                          bytes.begin() + kK * sizeof(std::uint16_t) + packed_bytes() + groups,
                          [scale_byte](std::uint8_t value) { return value == scale_byte; }),
              "exact adjacency scale prefix mismatch");
    }

    {
      alignas(64) std::array<std::uint8_t, 1024> bytes{};
      bytes.fill(kSentinel);
      auto* input = reinterpret_cast<std::uint16_t*>(bytes.data() + 400);
      for (std::size_t i = 0; i < kK; ++i) input[i] = 0x3F80u;
      std::array<std::uint16_t, kK> input_before{};
      std::copy(input, input + kK, input_before.begin());
      const std::span<std::uint8_t> packed(bytes.data() + 360, 48);
      const std::span<std::uint8_t> scales(bytes.data() + 395, 8);
      q::fp4_act_quant(std::span<const std::uint16_t>(input, kK), profile, packed, scales);
      require(std::equal(input, input + kK, input_before.begin()),
              "output tail/input overlap changed the input");
      require(std::all_of(packed.begin(), packed.begin() + packed_bytes(),
                          [packed_byte](std::uint8_t value) { return value == packed_byte; }),
              "output tail/input overlap packed prefix mismatch");
      require(std::all_of(scales.begin(), scales.begin() + static_cast<std::ptrdiff_t>(groups),
                          [scale_byte](std::uint8_t value) { return value == scale_byte; }),
              "output tail/input overlap scale prefix mismatch");
    }

    {
      alignas(64) std::array<std::uint8_t, 64> bytes{};
      bytes.fill(kSentinel);
      std::array<std::uint16_t, kK> input{};
      input.fill(0x3F80u);
      const std::span<std::uint8_t> packed(bytes.data(), 40);
      const std::span<std::uint8_t> scales(bytes.data() + packed_bytes(), 8);
      q::fp4_act_quant(input, profile, packed, scales);
      require(std::all_of(packed.begin(), packed.begin() + packed_bytes(),
                          [packed_byte](std::uint8_t value) { return value == packed_byte; }),
              "packed tail/scales prefix packed mismatch");
      require(std::all_of(scales.begin(), scales.begin() + static_cast<std::ptrdiff_t>(groups),
                          [scale_byte](std::uint8_t value) { return value == scale_byte; }),
              "packed tail/scales prefix scale mismatch");
    }

    {
      Fixture fixture;
      const std::size_t observed = groups;
      std::array<std::uint32_t, 3 * 4 + 2 * kK> words{};
      const detail::Fp4QuantTrace trace{
          std::span<std::uint32_t>(words.data(), observed),
          std::span<std::uint32_t>(words.data() + observed, observed),
          std::span<std::uint32_t>(words.data() + 2 * observed, observed),
          std::span<std::uint32_t>(words.data() + 3 * observed, kK),
          std::span<std::uint32_t>(words.data() + 3 * observed + kK, kK)};
      detail::trace_fp4_act_quant(fixture.input, profile, packed_span(fixture),
                                  scales_span(fixture, profile), trace);
      verify_uniform(fixture, profile, false);
      const std::uint32_t quotient =
          profile == q::Fp4QuantProfile::kMainKv ? 0x40BA2E8Cu : 0x40800000u;
      for (std::size_t group = 0; group < observed; ++group) {
        require(words[group] == 0x3F800000u &&
                    words[observed + group] == 0x3F800000u &&
                    words[2 * observed + group] == 0x3E2AAAABu,
                "adjacent trace group observation mismatch");
      }
      for (std::size_t i = 0; i < kK; ++i) {
        require(words[3 * observed + i] == quotient &&
                    words[3 * observed + kK + i] == quotient,
                "adjacent trace element observation mismatch");
      }
    }
  }
}

void content_preflight_precedes_writes() {
  using q::Fp4QuantProfile;
  for (const Fp4QuantProfile profile : {Fp4QuantProfile::kMainKv, Fp4QuantProfile::kIndexQk}) {
    for (const std::size_t position : {kK - 1, kK / 2 - 1}) {
      Fixture fixture;
      fixture.input[position] = 0x7F80u;
      atomic_rejection("nonfinite ordinary", fixture, [&] { call_plain(fixture, profile); });
      atomic_rejection("nonfinite traced", fixture, [&] { call_traced(fixture, profile); });
    }
    if (profile == Fp4QuantProfile::kMainKv) {
      Fixture fixture;
      fixture.input.back() = 0x4529u;
      atomic_rejection("main domain ordinary", fixture, [&] { call_plain(fixture, profile); });
      atomic_rejection("main domain traced", fixture, [&] { call_traced(fixture, profile); });
    }
    Fixture boundary;
    boundary.input.back() =
        profile == Fp4QuantProfile::kMainKv ? 0x4528u : 0x7F7Fu;
    call_plain(boundary, profile);
    require(boundary.scales[group_count(profile) - 1] ==
                (profile == Fp4QuantProfile::kMainKv ? 0x7Eu : 0xFDu),
            "profile domain boundary produced the wrong scale");
  }
}

void observation_and_allocation_guarantees() {
  bool detected = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t) = &::operator new;
      void (*volatile release)(void*) noexcept = &::operator delete;
      void* pointer = allocate(1);
      release(pointer);
    });
  } catch (const std::runtime_error&) {
    detected = true;
  }
  require(detected && g_allocations.load(std::memory_order_relaxed) >= 1,
          "allocation counter positive control failed");

  using q::Fp4QuantProfile;
  for (const Fp4QuantProfile profile : {Fp4QuantProfile::kMainKv, Fp4QuantProfile::kIndexQk}) {
    Fixture plain;
    Fixture traced;
    without_allocations([&] { call_plain(plain, profile); });
    without_allocations([&] { call_traced(traced, profile); });
    verify_uniform(plain, profile, false);
    verify_uniform(traced, profile, true);
    require(std::equal(plain.packed.begin(), plain.packed.begin() + packed_bytes(),
                       traced.packed.begin()),
            "observation changed packed output");
    require(std::equal(plain.scales.begin(),
                       plain.scales.begin() + static_cast<std::ptrdiff_t>(group_count(profile)),
                       traced.scales.begin()),
            "observation changed scale output");
    require(plain.packed[packed_bytes()] == kSentinel && traced.packed[packed_bytes()] == kSentinel,
            "successful call wrote a packed tail");
    require(plain.scales[group_count(profile)] == kSentinel &&
                traced.scales[group_count(profile)] == kSentinel,
            "successful call wrote a scale tail");
  }
}

void environment_preserved() {
  constexpr std::array<unsigned, 8> modes = {0u,     0x2000u, 0x4000u, 0x6000u,
                                             0x8000u, 0x0040u, 0x8040u, 0u};
  constexpr std::array<unsigned, 2> sticky = {0u, 0x3Fu};
  const unsigned saved = _mm_getcsr();
  struct Restore {
    unsigned value;
    ~Restore() { _mm_setcsr(value); }
  } restore{saved};

  using q::Fp4QuantProfile;
  for (std::size_t mode = 0; mode < modes.size(); ++mode) {
    for (const unsigned status : sticky) {
      unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | modes[mode] | status;
      if (mode == 7) setting &= ~0x400u;
      for (const Fp4QuantProfile profile : {Fp4QuantProfile::kMainKv,
                                            Fp4QuantProfile::kIndexQk}) {
        Fixture ordinary;
        _mm_setcsr(setting);
        call_plain(ordinary, profile);
        require(_mm_getcsr() == setting, "ordinary success changed MXCSR");
        verify_uniform(ordinary, profile, false);

        Fixture traced;
        _mm_setcsr(setting);
        call_traced(traced, profile);
        require(_mm_getcsr() == setting, "trace success changed MXCSR");
        verify_uniform(traced, profile, true);

        Fixture metadata;
        const auto packed = packed_span(metadata).first(packed_bytes() - 1);
        const Fixture metadata_before = metadata;
        _mm_setcsr(setting);
        rejects([&] {
          q::fp4_act_quant(metadata.input, profile, packed, scales_span(metadata, profile));
        });
        require(_mm_getcsr() == setting, "metadata rejection changed MXCSR");
        require(metadata.same(metadata_before), "metadata rejection changed storage");

        Fixture content;
        content.input.back() = 0x7F80u;
        const Fixture content_before = content;
        _mm_setcsr(setting);
        rejects([&] { call_traced(content, profile); });
        require(_mm_getcsr() == setting, "content rejection changed MXCSR");
        require(content.same(content_before), "content rejection changed storage");

        Fixture invalid;
        const Fixture invalid_before = invalid;
        _mm_setcsr(setting);
        rejects([&] {
          q::fp4_act_quant(invalid.input, static_cast<Fp4QuantProfile>(2),
                           packed_span(invalid), scales_span(invalid, profile));
        });
        require(_mm_getcsr() == setting, "enum rejection changed MXCSR");
        require(invalid.same(invalid_before), "enum rejection changed storage");
      }
    }
  }
  _mm_setcsr(saved);
}

void preflight_before_protected_reads() {
#if defined(__SANITIZE_ADDRESS__)
  Fixture fixture;
  struct Poison {
    void* address;
    std::size_t bytes;
    ~Poison() { __asan_unpoison_memory_region(address, bytes); }
  } poison{fixture.input.data(), sizeof(fixture.input)};
  __asan_poison_memory_region(poison.address, poison.bytes);
  require(__asan_address_is_poisoned(fixture.input.data()), "ASan input poison is inactive");

  rejects([&] {
    q::fp4_act_quant(fixture.input, q::Fp4QuantProfile::kMainKv,
                     packed_span(fixture).first(packed_bytes() - 1),
                     scales_span(fixture, q::Fp4QuantProfile::kMainKv));
  });
  detail::Fp4QuantTrace trace = exact_trace(fixture, q::Fp4QuantProfile::kMainKv);
  trace.amax_bits = trace.amax_bits.first(
      group_count(q::Fp4QuantProfile::kMainKv) - 1);
  rejects([&] {
    detail::trace_fp4_act_quant(fixture.input, q::Fp4QuantProfile::kMainKv,
                                packed_span(fixture),
                                scales_span(fixture, q::Fp4QuantProfile::kMainKv), trace);
  });
#elif defined(__linux__)
  const long page_value = sysconf(_SC_PAGESIZE);
  require(page_value > 0, "sysconf page size failed");
  const std::size_t page = static_cast<std::size_t>(page_value);
  const std::size_t input_bytes = kK * sizeof(std::uint16_t);
  require(page >= input_bytes, "page is too small for the protected input");

  void* region = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(region != MAP_FAILED, "mmap failed");
  struct Mapping {
    void* address;
    std::size_t bytes;
    ~Mapping() {
      if (address != MAP_FAILED) munmap(address, bytes);
    }
  } mapping{region, 2 * page};

  auto* base = static_cast<std::uint8_t*>(region);
  auto* input = reinterpret_cast<std::uint16_t*>(base + page - input_bytes);
  for (std::size_t i = 0; i < kK; ++i) input[i] = 0x3F80u;
  auto* packed = base + page;
  auto* scales = packed + 64;
  require(mprotect(base, page, PROT_NONE) == 0, "mprotect failed");

  rejects([&] {
    q::fp4_act_quant(std::span<const std::uint16_t>(input, kK),
                     q::Fp4QuantProfile::kMainKv,
                     std::span<std::uint8_t>(packed, packed_bytes() - 1),
                     std::span<std::uint8_t>(scales,
                                             group_count(q::Fp4QuantProfile::kMainKv)));
  });
  Fixture trace_arrays;
  detail::Fp4QuantTrace trace = exact_trace(trace_arrays, q::Fp4QuantProfile::kMainKv);
  trace.amax_bits = trace.amax_bits.first(
      group_count(q::Fp4QuantProfile::kMainKv) - 1);
  rejects([&] {
    detail::trace_fp4_act_quant(
        std::span<const std::uint16_t>(input, kK), q::Fp4QuantProfile::kMainKv,
        std::span<std::uint8_t>(packed, packed_bytes()),
        std::span<std::uint8_t>(scales, group_count(q::Fp4QuantProfile::kMainKv)), trace);
  });
  require(mprotect(base, page, PROT_READ | PROT_WRITE) == 0, "mprotect restore failed");
#endif
}

void run_contract() {
  const auto run = [](std::string_view name, auto call) {
    try {
      call();
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(name) + ": " + error.what());
    }
  };
  run("counts", count_and_range_helpers);
  run("capacities", capacities_and_atomicity);
  run("aliases", alias_checks);
  run("adjacency", adjacency_and_tails);
  run("content", content_preflight_precedes_writes);
  run("resources", observation_and_allocation_guarantees);
  run("pre-read", preflight_before_protected_reads);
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
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept {
  std::free(pointer);
}

int main(int argc, char** argv) {
  std::string_view suite;
  if (argc == 3 && std::string_view(argv[1]) == "--suite") {
    suite = std::string_view(argv[2]);
  } else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite=")) {
    suite = std::string_view(argv[1]).substr(8);
  } else {
    std::cerr << "usage: fp4_act_quant_contract --suite {contract|environment|all}\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      run_contract();
    } else if (suite == "environment") {
      environment_preserved();
    } else if (suite == "all") {
      run_contract();
      environment_preserved();
    } else {
      std::cerr << "unknown suite: " << suite << '\n';
      return 2;
    }
    std::cout << "P0048 FP4 activation quant " << suite
              << " suite passed (profiles=2)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P0048 FP4 activation quant " << suite << " suite: " << error.what()
              << '\n';
    return 1;
  }
}
