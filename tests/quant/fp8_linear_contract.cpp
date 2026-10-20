// P0038 FP8 matrix preflight, storage and environment contract tests.

#include "df/quant/fp8_linear.h"
#include "fp8_linear_detail.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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
#endif

namespace {

namespace q = df::quant;
namespace detail = df::quant::detail;

constexpr std::size_t kN = 64;
constexpr std::size_t kK = 96;
constexpr std::size_t kScaleCols = kK / 32;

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
          "successful matrix call allocated storage");
}

struct Fixture {
  std::array<std::uint16_t, kK> input{};
  std::array<std::uint8_t, kN * kK> weights{};
  std::array<std::uint8_t, (kN / 32) * kScaleCols> scales{};
  std::array<std::uint8_t, kK> work_codes{};
  std::array<std::uint8_t, kScaleCols> work_scales{};
  std::array<std::uint16_t, kN + 2> out{};
  std::array<std::uint8_t, kK + 2> trace_codes{};
  std::array<std::uint8_t, kScaleCols + 2> trace_scales{};

  Fixture() {
    input.fill(0x3F80u);
    weights.fill(0x38u);
    scales.fill(0x7Fu);
    work_codes.fill(0xA5u);
    work_scales.fill(0xA5u);
    out.fill(0xA5A5u);
    trace_codes.fill(0xA5u);
    trace_scales.fill(0xA5u);
  }

  q::Fp8Matrix matrix() const { return {kN, kK, weights, scales}; }
  q::Fp8LinearWorkspace work() { return {work_codes, work_scales}; }
  std::span<std::uint16_t> out_span() { return out; }
  detail::Fp8LinearTrace trace() { return {trace_codes, trace_scales}; }

  bool same(const Fixture& other) const {
    return input == other.input && weights == other.weights && scales == other.scales &&
           work_codes == other.work_codes && work_scales == other.work_scales &&
           out == other.out && trace_codes == other.trace_codes &&
           trace_scales == other.trace_scales;
  }
};

template <class Call>
void atomic_rejection(std::string_view label, Fixture& f, Call call) {
  const Fixture before = f;
  try {
    rejects(call);
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.same(before), std::string(label) + " changed caller storage");
}

void call_ordinary(Fixture& f) {
  q::fp8_linear(f.input, f.matrix(), f.work(), f.out_span());
}

void call_traced(Fixture& f) {
  detail::trace_fp8_linear(f.input, f.matrix(), f.work(), f.out_span(), f.trace());
}

void count_arithmetic_rejects_overflow() {
  constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
  constexpr std::size_t kBig = kMax - (kMax % 32);
  rejects([] { (void)detail::check_fp8_linear_counts(0, 32); });
  rejects([] { (void)detail::check_fp8_linear_counts(32, 0); });
  rejects([] { (void)detail::check_fp8_linear_counts(33, 32); });
  rejects([] { (void)detail::check_fp8_linear_counts(32, 33); });
  rejects([] { (void)detail::check_fp8_linear_counts(32, kBig); });
  rejects([] { (void)detail::check_fp8_linear_counts(kBig, 32); });
  rejects([] { detail::check_fp8_linear_range(0, 1, 0); });
  rejects([] { detail::check_fp8_linear_range(0, kMax, 2); });
  rejects([] { detail::check_fp8_linear_range(kMax - 1, 2, 1); });
  detail::check_fp8_linear_range(kMax, 0, 1);
  detail::check_fp8_linear_range(kMax - 2, 2, 1);

  const detail::Fp8LinearCounts counts = detail::check_fp8_linear_counts(kN, kK);
  require(counts.n == kN && counts.k == kK && counts.groups == kScaleCols,
          "valid count arithmetic mismatch");

  Fixture f;
  auto metadata_only = f.matrix();
  metadata_only.n = 0;
  rejects([&] { detail::validate_fp8_matrix(metadata_only); });
  metadata_only = f.matrix();
  metadata_only.w_codes = metadata_only.w_codes.first(metadata_only.w_codes.size() - 1);
  rejects([&] { detail::validate_fp8_matrix(metadata_only); });
  metadata_only = f.matrix();
  metadata_only.scale_b = metadata_only.scale_b.first(metadata_only.scale_b.size() - 1);
  rejects([&] { detail::validate_fp8_matrix(metadata_only); });
}

void capacity_and_content_failures_are_atomic() {
  Fixture f;
  atomic_rejection("work codes", f, [&] {
    auto work = f.work();
    work.input_codes = work.input_codes.first(kK - 1);
    q::fp8_linear(f.input, f.matrix(), work, f.out_span());
  });
  atomic_rejection("work scales", f, [&] {
    auto work = f.work();
    work.input_scales = work.input_scales.first(kScaleCols - 1);
    q::fp8_linear(f.input, f.matrix(), work, f.out_span());
  });
  atomic_rejection("out capacity", f, [&] {
    q::fp8_linear(f.input, f.matrix(), f.work(), f.out_span().first(kN - 1));
  });
  atomic_rejection("input length", f, [&] {
    q::fp8_linear(std::span<const std::uint16_t>(f.input).first(kK - 1), f.matrix(),
                  f.work(), f.out_span());
  });
  atomic_rejection("trace codes", f, [&] {
    auto trace = f.trace();
    trace.input_codes = trace.input_codes.first(kK - 1);
    detail::trace_fp8_linear(f.input, f.matrix(), f.work(), f.out_span(), trace);
  });
  atomic_rejection("trace scales", f, [&] {
    auto trace = f.trace();
    trace.input_scales = trace.input_scales.first(kScaleCols - 1);
    detail::trace_fp8_linear(f.input, f.matrix(), f.work(), f.out_span(), trace);
  });
  atomic_rejection("matrix weights", f, [&] {
    auto matrix = f.matrix();
    matrix.w_codes = matrix.w_codes.first(matrix.w_codes.size() - 1);
    q::fp8_linear(f.input, matrix, f.work(), f.out_span());
  });
  atomic_rejection("matrix scales", f, [&] {
    auto matrix = f.matrix();
    matrix.scale_b = matrix.scale_b.first(matrix.scale_b.size() - 1);
    q::fp8_linear(f.input, matrix, f.work(), f.out_span());
  });

  Fixture late;
  late.weights[(kN - 1) * kK + (kK - 1)] = 0x7Fu;
  atomic_rejection("last-row weight", late, [&] { call_ordinary(late); });
  atomic_rejection("last-row weight trace", late, [&] { call_traced(late); });
  late.weights[(kN - 1) * kK + (kK - 1)] = 0x38u;

  Fixture last_scale;
  last_scale.scales.back() = 0xFFu;
  atomic_rejection("last-row scale", last_scale, [&] { call_ordinary(last_scale); });

  Fixture last_input;
  last_input.input.back() = 0x7F80u;
  atomic_rejection("last input", last_input, [&] { call_traced(last_input); });
}

void alias_pairs_and_tails_reject() {
  Fixture f;
  std::array<std::uint16_t, kN + kK> arena{};
  arena.fill(0xA5A5u);
  const auto arena_before = arena;
  atomic_rejection("out/read-only", f, [&] {
    q::fp8_linear(f.input, f.matrix(), f.work(),
                   std::span<std::uint16_t>(f.input).first(kN));
  });
  atomic_rejection("trace/read-only", f, [&] {
    auto trace = f.trace();
    trace.input_codes = {reinterpret_cast<std::uint8_t*>(f.input.data()), kK};
    detail::trace_fp8_linear(f.input, f.matrix(), f.work(), f.out_span(), trace);
  });
  atomic_rejection("work/work", f, [&] {
    auto work = f.work();
    work.input_scales = {work.input_codes.data(), kScaleCols};
    q::fp8_linear(f.input, f.matrix(), work, f.out_span());
  });
  atomic_rejection("work/read-only", f, [&] {
    auto work = f.work();
    work.input_codes = {reinterpret_cast<std::uint8_t*>(f.input.data()), kK};
    q::fp8_linear(f.input, f.matrix(), work, f.out_span());
  });
  atomic_rejection("work/out full tail", f, [&] {
    auto bytes = std::span<std::uint8_t>(
        reinterpret_cast<std::uint8_t*>(arena.data()), arena.size() * sizeof(std::uint16_t));
    auto work = f.work();
    work.input_codes = bytes.subspan(kN * sizeof(std::uint16_t), kK);
    q::fp8_linear(f.input, f.matrix(), work,
                  std::span<std::uint16_t>(arena).first(kN + 2));
  });
  atomic_rejection("trace/work", f, [&] {
    auto trace = f.trace();
    trace.input_codes = f.work_codes;
    detail::trace_fp8_linear(f.input, f.matrix(), f.work(), f.out_span(), trace);
  });
  atomic_rejection("trace/trace", f, [&] {
    auto trace = f.trace();
    trace.input_scales = {trace.input_codes.data(), kScaleCols};
    detail::trace_fp8_linear(f.input, f.matrix(), f.work(), f.out_span(), trace);
  });
  {
    std::array<std::uint8_t, kK + kScaleCols + 4> arena{};
    arena.fill(0xA5u);
    const auto before = arena;
    atomic_rejection("trace tails only", f, [&] {
      detail::Fp8LinearTrace trace{{arena.data(), kK + 4},
                                   {arena.data() + kK, kScaleCols + 4}};
      detail::trace_fp8_linear(f.input, f.matrix(), f.work(), f.out_span(), trace);
    });
    require(arena == before, "trace overlap rejection changed external arena");
  }
  atomic_rejection("trace/out full tail", f, [&] {
    auto bytes = std::span<std::uint8_t>(
        reinterpret_cast<std::uint8_t*>(arena.data()), arena.size() * sizeof(std::uint16_t));
    auto trace = f.trace();
    trace.input_codes = bytes.subspan(kN * sizeof(std::uint16_t), kK);
    detail::trace_fp8_linear(f.input, f.matrix(), f.work(),
                             std::span<std::uint16_t>(arena).first(kN + 2), trace);
  });
  {
    std::array<std::uint8_t, 2 * kK> bytes{};
    bytes.fill(0xA5u);
    const auto before = bytes;
    atomic_rejection("work/trace full tail", f, [&] {
      auto trace = f.trace();
      trace.input_codes = bytes;
      auto work = f.work();
      work.input_codes = {bytes.data() + kK, kK};
      detail::trace_fp8_linear(f.input, f.matrix(), work, f.out_span(), trace);
    });
    require(bytes == before, "work/trace rejection changed external bytes");
  }
  atomic_rejection("out/trace full", f, [&] {
    auto trace = f.trace();
    trace.input_codes = {
        reinterpret_cast<std::uint8_t*>(arena.data() + kN), kK};
    detail::trace_fp8_linear(f.input, f.matrix(), f.work(),
                             std::span<std::uint16_t>(arena).first(kN + 2), trace);
  });
  require(arena == arena_before, "rejection changed external arena");
}

void adjacency_and_read_only_sharing_are_legal() {
  Fixture f;
  const Fixture before = f;
  std::array<std::uint16_t, kN + (kK + kScaleCols + 1) / 2> arena{};
  auto bytes = std::span<std::uint8_t>(
      reinterpret_cast<std::uint8_t*>(arena.data()), arena.size() * sizeof(std::uint16_t));
  const q::Fp8LinearWorkspace work{
      bytes.subspan(kN * sizeof(std::uint16_t), kK),
      bytes.subspan(kN * sizeof(std::uint16_t) + kK, kScaleCols)};
  const auto out = std::span<std::uint16_t>(arena).first(kN);
  q::fp8_linear(f.input, f.matrix(), work, out);
  require(std::all_of(out.begin(), out.end(), [](std::uint16_t value) {
            return value == 0x42C0u;
          }),
          "exact adjacency changed the result");
  require(f.same(before), "exact adjacency changed read-only or unused storage");

  alignas(std::uint16_t) std::array<std::uint8_t, kK + 16 + kN * sizeof(std::uint16_t)> tail_arena{};
  const q::Fp8LinearWorkspace tail_work{{tail_arena.data(), kK + 8}, f.work_scales};
  const auto tail_out = std::span<std::uint16_t>(
      reinterpret_cast<std::uint16_t*>(tail_arena.data() + kK), kN);
  q::fp8_linear(f.input, f.matrix(), tail_work, tail_out);
  require(std::all_of(tail_out.begin(), tail_out.end(), [](std::uint16_t value) {
            return value == 0x42C0u;
          }),
          "workspace tail overlap changed the result");

  std::array<std::uint16_t, kN + kK> formal_tail{};
  std::copy(f.input.begin(), f.input.end(), formal_tail.begin() + kN);
  q::fp8_linear(std::span<const std::uint16_t>(formal_tail).subspan(kN),
                 f.matrix(), f.work(), formal_tail);
  require(std::equal(f.input.begin(), f.input.end(), formal_tail.begin() + kN),
          "formal output tail/read-only overlap changed inputs");

  Fixture shared;
  shared.scales.fill(0x38u);
  const std::span<const std::uint8_t> shared_bytes(shared.weights);
  const q::Fp8Matrix sharing{kN, kK, shared.weights,
                             shared_bytes.first((kN / 32) * kScaleCols)};
  q::fp8_linear(shared.input, sharing, shared.work(), shared.out_span());
  std::array<std::uint16_t, kN + 2> expected{};
  expected.fill(0xA5A5u);
  q::fp8_linear(shared.input, shared.matrix(), shared.work(), expected);
  require(std::equal(expected.begin(), expected.begin() + kN, shared.out.begin()),
          "read-only sharing changed the result");
}

void allocation_counter_positive_control_and_success() {
  for (bool aligned : {false, true}) {
    bool detected = false;
    try {
      without_allocations([&] {
        if (aligned) {
          void* (*volatile allocate)(std::size_t, std::align_val_t) = &::operator new;
          void (*volatile release)(void*, std::align_val_t) noexcept = &::operator delete;
          void* pointer = allocate(16, std::align_val_t{64});
          release(pointer, std::align_val_t{64});
        } else {
          void* (*volatile allocate)(std::size_t) = &::operator new;
          void (*volatile release)(void*) noexcept = &::operator delete;
          void* pointer = allocate(16);
          release(pointer);
        }
      });
    } catch (const std::runtime_error&) {
      detected = true;
    }
    require(detected && g_allocations.load(std::memory_order_relaxed) >= 1,
            "allocation counter positive control failed");
  }

  Fixture ordinary;
  without_allocations([&] { call_ordinary(ordinary); });
  require(std::all_of(ordinary.out.begin(), ordinary.out.begin() + kN,
                      [](std::uint16_t value) { return value == 0x42C0u; }),
          "allocation-free ordinary success mismatch");
  Fixture traced;
  without_allocations([&] { call_traced(traced); });
  require(std::equal(ordinary.out.begin(), ordinary.out.begin() + kN,
                     traced.out.begin()),
          "allocation-free trace success mismatch");
}

void ordinary_and_trace_preserve_mxcsr_all_outcomes() {
  constexpr std::array<unsigned, 4> round = {0u, 0x2000u, 0x4000u, 0x6000u};
  constexpr std::array<unsigned, 4> flush = {0u, 0x0040u, 0x8000u, 0x8040u};
  constexpr std::array<unsigned, 2> sticky = {0u, 0x3Fu};
  const unsigned saved = _mm_getcsr();
  struct Restore {
    unsigned value;
    ~Restore() { _mm_setcsr(value); }
  } restore{saved};
  std::array<std::uint16_t, kN> baseline_out{};
  std::array<std::uint8_t, kK> baseline_codes{};
  std::array<std::uint8_t, kScaleCols> baseline_scales{};
  {
    Fixture baseline;
    _mm_setcsr((saved & ~0xE07Fu) | 0x1F80u);
    call_ordinary(baseline);
    std::copy_n(baseline.out.begin(), kN, baseline_out.begin());
    Fixture observed;
    call_traced(observed);
    std::copy_n(observed.trace_codes.begin(), kK, baseline_codes.begin());
    std::copy_n(observed.trace_scales.begin(), kScaleCols, baseline_scales.begin());
  }
  for (const unsigned r : round) {
    for (const unsigned fz : flush) {
      for (const unsigned st : sticky) {
        const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | r | fz | st;

        Fixture success;
        _mm_setcsr(setting);
        call_ordinary(success);
        require(_mm_getcsr() == setting, "ordinary success changed MXCSR");
        require(std::equal(baseline_out.begin(), baseline_out.end(), success.out.begin()),
                "ordinary result depends on MXCSR");
        require(success.out[kN] == 0xA5A5u && success.out[kN + 1] == 0xA5A5u,
                "ordinary success changed the output tail");

        Fixture observed;
        _mm_setcsr(setting);
        call_traced(observed);
        require(_mm_getcsr() == setting, "trace success changed MXCSR");
        require(std::equal(baseline_out.begin(), baseline_out.end(), observed.out.begin()) &&
                    std::equal(baseline_codes.begin(), baseline_codes.end(),
                               observed.trace_codes.begin()) &&
                    std::equal(baseline_scales.begin(), baseline_scales.end(),
                               observed.trace_scales.begin()),
                "trace result depends on MXCSR");
        require(observed.trace_codes[kK] == 0xA5u && observed.trace_scales[kScaleCols] == 0xA5u,
                "trace success changed an observation tail");

        Fixture rejected;
        auto work = rejected.work();
        work.input_codes = work.input_codes.first(kK - 1);
        const Fixture rejected_before = rejected;
        _mm_setcsr(setting);
        rejects([&] { q::fp8_linear(rejected.input, rejected.matrix(), work, rejected.out_span()); });
        require(_mm_getcsr() == setting, "parameter rejection changed MXCSR");
        require(rejected.same(rejected_before), "parameter rejection changed storage");

        Fixture external;
        external.input.back() = 0x7F80u;
        const Fixture external_before = external;
        _mm_setcsr(setting);
        rejects([&] { call_traced(external); });
        require(_mm_getcsr() == setting, "content rejection changed MXCSR");
        require(external.same(external_before), "content rejection changed storage");
      }
    }
  }
  _mm_setcsr(saved);
}

void metadata_rejection_precedes_poisoned_input_read() {
#if defined(__SANITIZE_ADDRESS__)
  Fixture f;
  struct Poison {
    void* address;
    std::size_t bytes;
    ~Poison() { __asan_unpoison_memory_region(address, bytes); }
  } poison{f.input.data(), sizeof(f.input)};
  __asan_poison_memory_region(poison.address, poison.bytes);
  require(__asan_address_is_poisoned(f.input.data()), "ASan input poison is inactive");
  auto matrix = f.matrix();
  matrix.scale_b = matrix.scale_b.first(matrix.scale_b.size() - 1);
  rejects([&] { q::fp8_linear(f.input, matrix, f.work(), f.out_span()); });
  rejects([&] {
    detail::trace_fp8_linear(f.input, f.matrix(), f.work(), f.out_span().first(kN - 1), f.trace());
  });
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
  run("counts", count_arithmetic_rejects_overflow);
  run("capacities", capacity_and_content_failures_are_atomic);
  run("aliases", alias_pairs_and_tails_reject);
  run("adjacency", adjacency_and_read_only_sharing_are_legal);
  run("allocation", allocation_counter_positive_control_and_success);
  run("pre-read metadata", metadata_rejection_precedes_poisoned_input_read);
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
    std::cerr << "usage: fp8_linear_contract --suite {contract|environment}\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      run_contract();
    } else if (suite == "environment") {
      ordinary_and_trace_preserve_mxcsr_all_outcomes();
    } else {
      return 2;
    }
    std::cout << "P0038 FP8 matrix " << suite << " suite passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P0038 FP8 matrix " << suite << " suite: " << error.what() << '\n';
    return 1;
  }
}
