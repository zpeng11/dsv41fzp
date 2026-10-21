// P0039 grouped BF16 metadata, storage, resource and environment contract tests.
#include "df/core/bf16_grouped_linear.h"
#include "bf16_grouped_linear_detail.h"
#include "bf16_grouped_linear_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>
#endif

namespace {

using bf16_grouped_test::Fixture;
namespace core = df::core;
namespace detail = df::core::detail;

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
          "successful grouped BF16 call allocated storage");
}

void call_ordinary(Fixture& fixture) {
  core::bf16_grouped_linear(fixture.input, fixture.matrix(), fixture.workspace(), fixture.output());
}

void call_trace(Fixture& fixture) {
  detail::trace_bf16_grouped_linear(fixture.input, fixture.matrix(), fixture.workspace(),
                                    fixture.output(), fixture.trace());
}

template <class Call>
void atomic_rejection(std::string_view label, Fixture& fixture, Call call) {
  const Fixture before = fixture;
  try {
    rejects(call);
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(fixture.full_equal(before), std::string(label) + " changed caller storage");
}

void count_byte_and_address_arithmetic() {
  const auto counts = detail::check_bf16_grouped_counts(2, 3, 5);
  require(counts.input_count == 10 && counts.weight_count == 30 && counts.output_count == 6,
          "valid grouped count arithmetic mismatch");
  rejects([] { (void)detail::check_bf16_grouped_counts(0, 1, 1); });
  rejects([] { (void)detail::check_bf16_grouped_counts(1, 0, 1); });
  rejects([] { (void)detail::check_bf16_grouped_counts(1, 1, 0); });
  constexpr std::size_t maximum = std::numeric_limits<std::size_t>::max();
  rejects([=] { (void)detail::check_bf16_grouped_counts(maximum, 2, 1); });
  rejects([=] { (void)detail::check_bf16_grouped_counts(2, maximum, 1); });
  rejects([=] { (void)detail::check_bf16_grouped_counts(2, 2, maximum); });
  rejects([=] { (void)detail::check_bf16_grouped_counts(maximum / 2 + 1, 1, 2); });
  rejects([=] { (void)detail::check_bf16_grouped_counts(1, 1, maximum / 2 + 1); });
  rejects([=] { (void)detail::check_bf16_grouped_counts(maximum / 4 + 1, 1, 1); });

  detail::check_bf16_grouped_range(0x1000u, 4, sizeof(std::uint16_t));
  detail::check_bf16_grouped_range(maximum, 0, sizeof(std::uint32_t));
  rejects([] { detail::check_bf16_grouped_range(0x1000u, 4, 0); });
  rejects([=] { detail::check_bf16_grouped_range(0, maximum, sizeof(std::uint16_t)); });
  rejects([] {
    detail::check_bf16_grouped_range(std::numeric_limits<std::uintptr_t>::max() - 1, 2,
                                     sizeof(std::uint16_t));
  });

  Fixture fixture;
  atomic_rejection("zero metadata", fixture, [&] {
    auto matrix = fixture.matrix();
    matrix.g = 0;
    core::bf16_grouped_linear(fixture.input, matrix, fixture.workspace(), fixture.output());
  });
  atomic_rejection("weight count", fixture, [&] {
    auto matrix = fixture.matrix();
    matrix.weight_bf16 = matrix.weight_bf16.first(matrix.weight_bf16.size() - 1);
    core::bf16_grouped_linear(fixture.input, matrix, fixture.workspace(), fixture.output());
  });
  atomic_rejection("input count", fixture, [&] {
    core::bf16_grouped_linear(std::span<const std::uint16_t>(fixture.input).first(
                                  fixture.input.size() - 1),
                              fixture.matrix(), fixture.workspace(), fixture.output());
  });
}

void capacities_and_late_content_are_atomic() {
  Fixture work;
  atomic_rejection("short work", work, [&] {
    auto workspace = work.workspace();
    workspace.accumulator_bits = workspace.accumulator_bits.first(
        bf16_grouped_test::kOutputCount - 1);
    core::bf16_grouped_linear(work.input, work.matrix(), workspace, work.output());
  });
  Fixture out;
  atomic_rejection("short out", out, [&] {
    core::bf16_grouped_linear(out.input, out.matrix(), out.workspace(),
                              out.output().first(bf16_grouped_test::kOutputCount - 1));
  });
  Fixture trace;
  atomic_rejection("short trace", trace, [&] {
    auto observation = trace.trace();
    observation.accumulator_bits = observation.accumulator_bits.first(
        bf16_grouped_test::kOutputCount - 1);
    detail::trace_bf16_grouped_linear(trace.input, trace.matrix(), trace.workspace(),
                                      trace.output(), observation);
  });

  for (bool observed : {false, true}) {
    Fixture input;
    input.input.back() = 0x7F80u;
    atomic_rejection(observed ? "late input trace" : "late input ordinary", input, [&] {
      if (observed) call_trace(input);
      else call_ordinary(input);
    });
    Fixture weight;
    weight.weights.back() = 0x7FC1u;
    atomic_rejection(observed ? "late weight trace" : "late weight ordinary", weight, [&] {
      if (observed) call_trace(weight);
      else call_ordinary(weight);
    });
  }
}

void alias_pairs_and_full_formal_ranges_reject() {
  alignas(8) std::array<std::byte, 256> role_arena{};
  const auto check_arena = [&](std::string_view label, auto prepare, auto call) {
    role_arena.fill(std::byte{0xA5});
    Fixture fixture;
    prepare(fixture);
    const Fixture fixture_before = fixture;
    const auto arena_before = role_arena;
    rejects([&] { call(fixture); });
    require(fixture.full_equal(fixture_before), std::string(label) + " changed fixture storage");
    require(role_arena == arena_before, std::string(label) + " changed aliased arena");
  };
  const auto no_prepare = [](Fixture&) {};
  check_arena(
      "work/input",
      [&](Fixture& fixture) {
        std::memcpy(role_arena.data(), fixture.input.data(),
                    fixture.input.size() * sizeof(std::uint16_t));
      },
      [&](Fixture& fixture) {
        const auto input = std::span<const std::uint16_t>(
            reinterpret_cast<const std::uint16_t*>(role_arena.data()), fixture.input.size());
        const auto workspace = std::span<std::uint32_t>(
            reinterpret_cast<std::uint32_t*>(role_arena.data()),
            bf16_grouped_test::kOutputCount);
        core::bf16_grouped_linear(input, fixture.matrix(), {workspace}, fixture.output());
      });
  check_arena(
      "work/weight",
      [&](Fixture& fixture) {
        std::memcpy(role_arena.data(), fixture.weights.data(),
                    fixture.weights.size() * sizeof(std::uint16_t));
      },
      [&](Fixture& fixture) {
        auto matrix = fixture.matrix();
        matrix.weight_bf16 = {reinterpret_cast<const std::uint16_t*>(role_arena.data()),
                              fixture.weights.size()};
        const auto workspace = std::span<std::uint32_t>(
            reinterpret_cast<std::uint32_t*>(role_arena.data()),
            bf16_grouped_test::kOutputCount);
        core::bf16_grouped_linear(fixture.input, matrix, {workspace}, fixture.output());
      });
  check_arena(
      "out/input",
      [&](Fixture& fixture) {
        std::memcpy(role_arena.data(), fixture.input.data(),
                    fixture.input.size() * sizeof(std::uint16_t));
      },
      [&](Fixture& fixture) {
        const auto input = std::span<const std::uint16_t>(
            reinterpret_cast<const std::uint16_t*>(role_arena.data()), fixture.input.size());
        const auto output = std::span<std::uint16_t>(
            reinterpret_cast<std::uint16_t*>(role_arena.data()),
            bf16_grouped_test::kOutputCount);
        core::bf16_grouped_linear(input, fixture.matrix(), fixture.workspace(), output);
      });
  check_arena(
      "trace/weight",
      [&](Fixture& fixture) {
        std::memcpy(role_arena.data(), fixture.weights.data(),
                    fixture.weights.size() * sizeof(std::uint16_t));
      },
      [&](Fixture& fixture) {
        auto matrix = fixture.matrix();
        matrix.weight_bf16 = {reinterpret_cast<const std::uint16_t*>(role_arena.data()),
                              fixture.weights.size()};
        const auto observation = std::span<std::uint32_t>(
            reinterpret_cast<std::uint32_t*>(role_arena.data()),
            bf16_grouped_test::kOutputCount);
        detail::trace_bf16_grouped_linear(fixture.input, matrix, fixture.workspace(),
                                          fixture.output(), {observation});
      });
  check_arena("work/out", no_prepare, [&](Fixture& fixture) {
    const auto workspace = std::span<std::uint32_t>(
        reinterpret_cast<std::uint32_t*>(role_arena.data()), bf16_grouped_test::kOutputCount);
    const auto output = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(role_arena.data()),
        bf16_grouped_test::kOutputCount + bf16_grouped_test::kPad);
    core::bf16_grouped_linear(fixture.input, fixture.matrix(), {workspace}, output);
  });
  {
    Fixture fixture;
    atomic_rejection("work/trace", fixture, [&] {
      auto observation = fixture.trace();
      observation.accumulator_bits = fixture.work;
      detail::trace_bf16_grouped_linear(fixture.input, fixture.matrix(), fixture.workspace(),
                                        fixture.output(), observation);
    });
  }
  check_arena("out/trace", no_prepare, [&](Fixture& fixture) {
    const auto output = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(role_arena.data()),
        bf16_grouped_test::kOutputCount + bf16_grouped_test::kPad);
    const auto observation = std::span<std::uint32_t>(
        reinterpret_cast<std::uint32_t*>(role_arena.data()), bf16_grouped_test::kOutputCount);
    detail::trace_bf16_grouped_linear(fixture.input, fixture.matrix(), fixture.workspace(), output,
                                      {observation});
  });

  alignas(8) std::array<std::byte, 256> arena{};
  arena.fill(std::byte{0xA5});
  const auto arena_before = arena;
  Fixture output_tail;
  atomic_rejection("work/output complete tail", output_tail, [&] {
    auto output = std::span<std::uint16_t>(reinterpret_cast<std::uint16_t*>(arena.data()), 20);
    core::Bf16GroupedLinearWorkspace workspace{{
        reinterpret_cast<std::uint32_t*>(arena.data() + 16),
        bf16_grouped_test::kOutputCount}};
    core::bf16_grouped_linear(output_tail.input, output_tail.matrix(), workspace, output);
  });
  require(arena == arena_before, "output complete-tail alias changed arena");

  Fixture trace_tail;
  atomic_rejection("output/trace complete tails", trace_tail, [&] {
    auto output = std::span<std::uint16_t>(reinterpret_cast<std::uint16_t*>(arena.data()), 20);
    detail::Bf16GroupedLinearTrace observation{{
        reinterpret_cast<std::uint32_t*>(arena.data() + 16),
        bf16_grouped_test::kOutputCount + 5}};
    detail::trace_bf16_grouped_linear(trace_tail.input, trace_tail.matrix(),
                                      trace_tail.workspace(), output, observation);
  });
  require(arena == arena_before, "formal complete-tail alias changed arena");
}

void adjacency_tail_sharing_and_readonly_sharing_are_legal() {
  Fixture baseline;
  call_trace(baseline);

  Fixture adjacent;
  alignas(8) std::array<std::byte, 128> arena{};
  arena.fill(std::byte{0xA5});
  auto workspace = std::span<std::uint32_t>(
      reinterpret_cast<std::uint32_t*>(arena.data()), bf16_grouped_test::kOutputCount);
  auto output = std::span<std::uint16_t>(
      reinterpret_cast<std::uint16_t*>(arena.data() + workspace.size_bytes()),
      bf16_grouped_test::kOutputCount);
  auto observation = std::span<std::uint32_t>(
      reinterpret_cast<std::uint32_t*>(arena.data() + workspace.size_bytes() + output.size_bytes()),
      bf16_grouped_test::kOutputCount);
  detail::trace_bf16_grouped_linear(adjacent.input, adjacent.matrix(), {workspace}, output,
                                    {observation});
  require(std::equal(output.begin(), output.end(), baseline.out.begin()) &&
              std::equal(observation.begin(), observation.end(), baseline.observed.begin()),
          "exact adjacency changed grouped BF16 result");

  Fixture work_tail;
  alignas(8) std::array<std::byte, 128> shared{};
  shared.fill(std::byte{0xA5});
  const auto shared_before = shared;
  auto oversized_work = std::span<std::uint32_t>(
      reinterpret_cast<std::uint32_t*>(shared.data()),
      bf16_grouped_test::kOutputCount + 8);
  auto tail_output = std::span<std::uint16_t>(
      reinterpret_cast<std::uint16_t*>(shared.data() +
          bf16_grouped_test::kOutputCount * sizeof(std::uint32_t)),
      bf16_grouped_test::kOutputCount);
  core::bf16_grouped_linear(work_tail.input, work_tail.matrix(), {oversized_work}, tail_output);
  require(std::equal(tail_output.begin(), tail_output.end(), baseline.out.begin()),
          "workspace-tail/output sharing changed result");
  const std::size_t written = bf16_grouped_test::kOutputCount * sizeof(std::uint32_t) +
                              bf16_grouped_test::kOutputCount * sizeof(std::uint16_t);
  require(std::equal(shared.begin() + static_cast<std::ptrdiff_t>(written), shared.end(),
                     shared_before.begin() + static_cast<std::ptrdiff_t>(written)),
          "workspace-tail sharing changed bytes outside the valid write-prefix union");

  std::array<std::uint16_t, 2> shared_read{0x3F80u, 0x4000u};
  std::array<std::uint32_t, 1> read_work{};
  std::array<std::uint16_t, 1> read_out{};
  core::bf16_grouped_linear(shared_read, {1, 1, 2, shared_read}, {read_work}, read_out);
  require(read_out[0] == 0x40A0u, "read-only sharing changed grouped BF16 result");

  std::array<std::uint16_t, 4> formal_tail{0xA5A5u, 0xA5A5u, 0x3F80u, 0x4000u};
  std::array<std::uint16_t, 2> detached_weight{0x3F80u, 0x3F80u};
  std::array<std::uint32_t, 1> formal_work{};
  core::bf16_grouped_linear(std::span<const std::uint16_t>(formal_tail).subspan(2),
                            {1, 1, 2, detached_weight}, {formal_work}, formal_tail);
  require(formal_tail[0] == 0x4040u && formal_tail[2] == 0x3F80u &&
              formal_tail[3] == 0x4000u,
          "formal tail/read-only sharing changed protected input");
}

void runtime_failure_changes_only_workspace() {
  for (bool observed : {false, true}) {
    std::array<std::uint16_t, 3> input{0x3F80u, 0x3F80u, 0x3F80u};
    std::array<std::uint16_t, 6> weights{
        0x3F80u, 0, 0, 0x7F7Fu, 0x7F7Fu, 0xFF7Fu};
    std::array<std::uint32_t, 4> work{};
    std::array<std::uint16_t, 4> out{};
    std::array<std::uint32_t, 4> trace{};
    work.fill(bf16_grouped_test::kFill32);
    out.fill(bf16_grouped_test::kFill16);
    trace.fill(bf16_grouped_test::kFill32);
    const auto input_before = input;
    const auto weights_before = weights;
    const auto work_before = work;
    const auto out_before = out;
    const auto trace_before = trace;
    rejects([&] {
      if (observed) {
        detail::trace_bf16_grouped_linear(input, {1, 2, 3, weights}, {work}, out, {trace});
      } else {
        core::bf16_grouped_linear(input, {1, 2, 3, weights}, {work}, out);
      }
    });
    require(input == input_before && weights == weights_before,
            "runtime failure changed read-only material");
    require(work[0] == 0x3F800000u && work[1] == work_before[1],
            "prefix overflow did not preserve the late-row workspace boundary");
    require(std::equal(work.begin() + 2, work.end(), work_before.begin() + 2),
            "runtime failure changed the workspace invalid tail");
    require(out == out_before && trace == trace_before,
            "runtime failure committed output or observation");
  }
}

struct PoisonRegion {
  void* address;
  std::size_t bytes;
};

class PoisonGuard {
 public:
  explicit PoisonGuard(std::span<const PoisonRegion> regions) : regions_(regions) {
#if defined(__SANITIZE_ADDRESS__)
    for (const auto& region : regions_) ASAN_POISON_MEMORY_REGION(region.address, region.bytes);
#endif
  }
  ~PoisonGuard() {
#if defined(__SANITIZE_ADDRESS__)
    for (const auto& region : regions_) ASAN_UNPOISON_MEMORY_REGION(region.address, region.bytes);
#endif
  }

 private:
  std::span<const PoisonRegion> regions_;
};

void metadata_precedes_all_content_reads() {
#if defined(__SANITIZE_ADDRESS__)
  for (bool observed : {false, true}) {
    Fixture fixture;
    const std::array<PoisonRegion, 2> regions{{
        {fixture.input.data(), fixture.input.size() * sizeof(std::uint16_t)},
        {fixture.weights.data(), fixture.weights.size() * sizeof(std::uint16_t)}}};
    PoisonGuard poison(regions);
    auto matrix = fixture.matrix();
    matrix.weight_bf16 = matrix.weight_bf16.first(matrix.weight_bf16.size() - 1);
    if (observed) {
      rejects([&] {
        detail::trace_bf16_grouped_linear(fixture.input, matrix, fixture.workspace(),
                                          fixture.output(), fixture.trace());
      });
      auto trace = fixture.trace();
      trace.accumulator_bits = trace.accumulator_bits.first(trace.accumulator_bits.size() - 1);
      rejects([&] {
        detail::trace_bf16_grouped_linear(fixture.input, fixture.matrix(), fixture.workspace(),
                                          fixture.output(), trace);
      });
    } else {
      rejects([&] {
        core::bf16_grouped_linear(fixture.input, matrix, fixture.workspace(), fixture.output());
      });
      rejects([&] {
        core::bf16_grouped_linear(fixture.input, fixture.matrix(), fixture.workspace(),
                                  fixture.output().first(fixture.output().size() - 1));
      });
    }
  }
#endif
}

void success_prefixes_trace_identity_and_allocation() {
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
  require(detected, "allocation positive control failed");

  Fixture ordinary;
  const Fixture ordinary_before = ordinary;
  without_allocations([&] {
    core::bf16_grouped_linear(ordinary.input, ordinary.matrix(), ordinary.workspace_full(),
                              ordinary.output_full());
  });
  require(ordinary.read_only_equal(ordinary_before) && ordinary.tails_intact(),
          "ordinary success changed read-only material or tails");
  require(std::equal(bf16_grouped_test::kExpectedOutput.begin(),
                     bf16_grouped_test::kExpectedOutput.end(), ordinary.out.begin()) &&
              std::equal(bf16_grouped_test::kExpectedAccumulator.begin(),
                         bf16_grouped_test::kExpectedAccumulator.end(), ordinary.work.begin()),
          "ordinary success result mismatch");

  Fixture traced;
  const Fixture traced_before = traced;
  without_allocations([&] {
    detail::trace_bf16_grouped_linear(traced.input, traced.matrix(), traced.workspace_full(),
                                      traced.output_full(), traced.trace_full());
  });
  require(traced.read_only_equal(traced_before) && traced.tails_intact(),
          "trace success changed read-only material or tails");
  require(std::equal(ordinary.out.begin(), ordinary.out.begin() +
                     static_cast<std::ptrdiff_t>(bf16_grouped_test::kOutputCount),
                     traced.out.begin()) &&
              std::equal(traced.work.begin(), traced.work.begin() +
                         static_cast<std::ptrdiff_t>(bf16_grouped_test::kOutputCount),
                         traced.observed.begin()),
          "trace did not report the same execution accumulator");
}

struct Result {
  std::vector<std::uint16_t> out;
  std::vector<std::uint32_t> work, trace;
  bool operator==(const Result&) const = default;
};

Result success_case(std::size_t index, bool observed) {
  std::vector<std::uint16_t> input, weights;
  std::size_t g = 1, n = 1, k = 1;
  if (index == 0) {
    input = {0x3F80u, 0x3F80u, 0x3F80u};
    weights = {0x4B80u, 0x3F80u, 0xCB80u, 0x4B80u, 0xCB80u, 0x3F80u};
    n = 2;
    k = 3;
  } else if (index == 1) {
    input = {0x0001u, 0x0001u};
    weights = {0x3780u, 0x3700u};
    k = 2;
  } else {
    input = {0x3F80u, 0x3F80u};
    weights = {0x3F80u, 0x3B80u, 0x3F81u, 0x3B80u};
    n = 2;
    k = 2;
  }
  std::vector<std::uint32_t> work(g * n, bf16_grouped_test::kFill32);
  std::vector<std::uint16_t> out(g * n, bf16_grouped_test::kFill16);
  std::vector<std::uint32_t> trace(g * n, bf16_grouped_test::kFill32);
  if (observed) {
    detail::trace_bf16_grouped_linear(input, {g, n, k, weights}, {work}, out, {trace});
  } else {
    core::bf16_grouped_linear(input, {g, n, k, weights}, {work}, out);
    trace.clear();
  }
  return {out, work, trace};
}

void environment_preserves_complete_mxcsr() {
  const unsigned saved = _mm_getcsr();
  struct Restore {
    unsigned saved;
    ~Restore() { _mm_setcsr(saved); }
  } restore{saved};
  const unsigned canonical = (saved & ~0xE07Fu) | 0x1F80u;
  std::array<std::array<Result, 2>, 3> baseline{};
  _mm_setcsr(canonical);
  for (std::size_t sample = 0; sample < baseline.size(); ++sample) {
    baseline[sample][0] = success_case(sample, false);
    baseline[sample][1] = success_case(sample, true);
  }
  require(baseline[0][0].work == std::vector<std::uint32_t>({0, 0x3F800000u}),
          "rounding fixture missed its cancellation landing");
  require(baseline[1][0].work == std::vector<std::uint32_t>({1}),
          "underflow fixture missed its subnormal landing");
  require(baseline[2][0].out == std::vector<std::uint16_t>({0x3F80u, 0x3F82u}),
          "tie fixture missed RNE landing");

  constexpr std::array<unsigned, 4> rounding{0u, 0x2000u, 0x4000u, 0x6000u};
  constexpr std::array<unsigned, 4> flush{0u, 0x0040u, 0x8000u, 0x8040u};
  constexpr std::array<unsigned, 2> sticky{0u, 0x003Fu};
  for (const unsigned round : rounding) {
    for (const unsigned denormals : flush) {
      for (const unsigned flags : sticky) {
        const unsigned setting = canonical | round | denormals | flags;
        for (std::size_t sample = 0; sample < baseline.size(); ++sample) {
          for (bool observed : {false, true}) {
            _mm_setcsr(setting);
            const Result result = success_case(sample, observed);
            require(_mm_getcsr() == setting, "grouped BF16 success changed MXCSR");
            require(result == baseline[sample][observed ? 1 : 0],
                    "grouped BF16 result depends on MXCSR");
          }
        }

        for (bool observed : {false, true}) {
          Fixture parameter;
          const Fixture parameter_before = parameter;
          _mm_setcsr(setting);
          rejects([&] {
            auto matrix = parameter.matrix();
            matrix.weight_bf16 = matrix.weight_bf16.first(matrix.weight_bf16.size() - 1);
            if (observed) {
              detail::trace_bf16_grouped_linear(parameter.input, matrix, parameter.workspace(),
                                                parameter.output(), parameter.trace());
            } else {
              core::bf16_grouped_linear(parameter.input, matrix, parameter.workspace(),
                                        parameter.output());
            }
          });
          require(_mm_getcsr() == setting && parameter.full_equal(parameter_before),
                  "parameter rejection changed MXCSR or storage");

          std::array<std::uint16_t, 3> input{0x3F80u, 0x3F80u, 0x3F80u};
          std::array<std::uint16_t, 3> weights{0x7F7Fu, 0x7F7Fu, 0xFF7Fu};
          std::array<std::uint32_t, 3> work{bf16_grouped_test::kFill32,
                                            bf16_grouped_test::kFill32,
                                            bf16_grouped_test::kFill32};
          std::array<std::uint16_t, 3> out{bf16_grouped_test::kFill16,
                                          bf16_grouped_test::kFill16,
                                          bf16_grouped_test::kFill16};
          std::array<std::uint32_t, 3> trace{bf16_grouped_test::kFill32,
                                             bf16_grouped_test::kFill32,
                                             bf16_grouped_test::kFill32};
          const auto work_before = work;
          const auto out_before = out;
          const auto trace_before = trace;
          _mm_setcsr(setting);
          rejects([&] {
            if (observed) {
              detail::trace_bf16_grouped_linear(input, {1, 1, 3, weights}, {work}, out,
                                                {trace});
            } else {
              core::bf16_grouped_linear(input, {1, 1, 3, weights}, {work}, out);
            }
          });
          require(_mm_getcsr() == setting && work == work_before && out == out_before &&
                      trace == trace_before,
                  "prefix-overflow rejection changed MXCSR or committed storage");
        }
      }
    }
  }
}

void run_contract() {
  const auto run = [](std::string_view name, auto call) {
    try {
      call();
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(name) + ": " + error.what());
    }
  };
  run("counts", count_byte_and_address_arithmetic);
  run("capacity/content", capacities_and_late_content_are_atomic);
  run("aliases", alias_pairs_and_full_formal_ranges_reject);
  run("legal sharing", adjacency_tail_sharing_and_readonly_sharing_are_legal);
  run("runtime failure", runtime_failure_changes_only_workspace);
  run("metadata poison", metadata_precedes_all_content_reads);
  run("success/resource", success_prefixes_trace_identity_and_allocation);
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

int main(int argc, char** argv) {
  std::string_view suite;
  if (argc == 3 && std::string_view(argv[1]) == "--suite") suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite="))
    suite = std::string_view(argv[1]).substr(8);
  else {
    std::cerr << "usage: bf16_grouped_linear_contract --suite {contract|environment}\n";
    return 2;
  }
  try {
    if (suite == "contract") run_contract();
    else if (suite == "environment") environment_preserves_complete_mxcsr();
    else return 2;
    std::cout << "P0039 grouped BF16 " << suite << " suite passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0039 grouped BF16 " << suite << " suite: " << error.what() << '\n';
    return 1;
  }
}
