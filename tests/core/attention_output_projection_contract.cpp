// P0039 attention-output-projection union-preflight, storage and environment tests.

#include "df/core/attention_output_projection.h"
#include "attention_output_projection_detail.h"
#include "attention_output_projection_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
using attention_output_test::Fixture;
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
          "successful output projection allocated storage");
}

class CsrGuard {
 public:
  CsrGuard() : saved_(_mm_getcsr()) {}
  ~CsrGuard() { _mm_setcsr(saved_); }
  unsigned saved() const { return saved_; }
  CsrGuard(const CsrGuard&) = delete;
  CsrGuard& operator=(const CsrGuard&) = delete;
 private:
  unsigned saved_;
};

void call_ordinary(Fixture& f, core::AttentionOutputProjectionWorkspace work,
                   std::span<std::uint16_t> out,
                   const core::AttentionOutputProjectionParams& params) {
  detail::attention_output_projection_for_shape(f.input, params, work, out, f.shape());
}
void call_ordinary(Fixture& f, core::AttentionOutputProjectionWorkspace work,
                   std::span<std::uint16_t> out) {
  call_ordinary(f, work, out, f.params());
}
void call_trace(Fixture& f, core::AttentionOutputProjectionWorkspace work,
                std::span<std::uint16_t> out, detail::AttentionOutputProjectionTrace trace,
                const core::AttentionOutputProjectionParams& params) {
  detail::trace_attention_output_projection_for_shape(f.input, params, work, out, trace, f.shape());
}
void call_trace(Fixture& f, core::AttentionOutputProjectionWorkspace work,
                std::span<std::uint16_t> out, detail::AttentionOutputProjectionTrace trace) {
  call_trace(f, work, out, trace, f.params());
}
void call_exact_ordinary(Fixture& f) { call_ordinary(f, f.workspace(), f.output()); }
void call_exact_trace(Fixture& f) { call_trace(f, f.workspace(), f.output(), f.trace()); }

template <class Call>
void atomic_rejection(std::string_view label, Fixture& f, Call call) {
  const Fixture before = f;
  try { rejects(call); }
  catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.full_equal(before), std::string(label) + " changed caller storage");
  require(f.tails_intact(), std::string(label) + " changed a tail");
}

template <class T>
bool prefix_equal(const std::vector<T>& a, const std::vector<T>& b, std::size_t count) {
  return std::equal(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(count), b.begin());
}

bool is_inf(std::uint16_t value) { return (value & 0x7FFFu) == 0x7F80u; }
bool is_nan(std::uint16_t value) {
  return (value & 0x7F80u) == 0x7F80u && (value & 0x007Fu) != 0;
}

void union_preflight_and_late_content_are_atomic() {
  struct MetadataCase {
    const char* name;
    void (*mutate)(core::AttentionOutputProjectionParams&);
  };
  const std::array<MetadataCase, 8> metadata = {{
      {"wo_a g", [](auto& p) { ++p.wo_a.g; }},
      {"wo_a n", [](auto& p) { ++p.wo_a.n; }},
      {"wo_a k", [](auto& p) { ++p.wo_a.k; }},
      {"wo_a length", [](auto& p) { p.wo_a.weight_bf16 = p.wo_a.weight_bf16.first(p.wo_a.weight_bf16.size() - 1); }},
      {"wo_b n", [](auto& p) { p.wo_b.n += 32; }},
      {"wo_b k", [](auto& p) { p.wo_b.k += 32; }},
      {"wo_b codes", [](auto& p) { p.wo_b.w_codes = p.wo_b.w_codes.first(p.wo_b.w_codes.size() - 1); }},
      {"wo_b scales", [](auto& p) { p.wo_b.scale_b = p.wo_b.scale_b.first(p.wo_b.scale_b.size() - 1); }},
  }};
  for (const auto& entry : metadata) {
    for (bool observed : {false, true}) {
      Fixture f;
      atomic_rejection(std::string(entry.name) + (observed ? " trace" : " ordinary"), f, [&] {
        auto params = f.params(); entry.mutate(params);
        if (observed) call_trace(f, f.workspace(), f.output(), f.trace(), params);
        else call_ordinary(f, f.workspace(), f.output(), params);
      });
    }
  }

  struct ContentCase { const char* name; void (*mutate)(Fixture&); };
  const std::array<ContentCase, 4> content = {{
      {"late input", [](Fixture& f) { f.input.back() = 0x7F80u; }},
      {"late wo_a", [](Fixture& f) { f.wo_a_weight.back() = 0x7FC1u; }},
      {"late code", [](Fixture& f) { f.wo_b_codes.back() = 0x7Fu; }},
      {"late scale", [](Fixture& f) { f.wo_b_scales.back() = 0xFFu; }},
  }};
  for (const auto& entry : content) {
    for (bool observed : {false, true}) {
      Fixture f; entry.mutate(f);
      atomic_rejection(std::string(entry.name) + (observed ? " trace" : " ordinary"), f, [&] {
        if (observed) call_exact_trace(f); else call_exact_ordinary(f);
      });
    }
  }
}

void capacities_and_shape_arithmetic_reject_safely() {
  const auto check_work = [](std::string_view name, auto mutate) {
    for (bool observed : {false, true}) {
      Fixture f;
      try {
        atomic_rejection(std::string(name) + (observed ? " trace" : " ordinary"), f, [&] {
          auto work = f.workspace(); mutate(work);
          if (observed) call_trace(f, work, f.output(), f.trace());
          else call_ordinary(f, work, f.output());
        });
      } catch (const std::exception& error) {
        throw std::runtime_error(std::string(name) + (observed ? " trace: " : " ordinary: ") +
                                 error.what());
      }
    }
  };
  check_work("accumulator capacity", [](auto& w) { w.wo_a.accumulator_bits = w.wo_a.accumulator_bits.first(w.wo_a.accumulator_bits.size() - 1); });
  check_work("middle capacity", [](auto& w) { w.wo_a_bf16 = w.wo_a_bf16.first(w.wo_a_bf16.size() - 1); });
  check_work("code capacity", [](auto& w) { w.wo_b.input_codes = w.wo_b.input_codes.first(w.wo_b.input_codes.size() - 1); });
  check_work("scale capacity", [](auto& w) { w.wo_b.input_scales = w.wo_b.input_scales.first(w.wo_b.input_scales.size() - 1); });
  check_work("result capacity", [](auto& w) { w.result_bf16 = w.result_bf16.first(w.result_bf16.size() - 1); });

  Fixture ordinary;
  try {
    atomic_rejection("output capacity", ordinary, [&] {
      call_ordinary(ordinary, ordinary.workspace(), ordinary.output().first(ordinary.d - 1));
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("output capacity: ") + error.what());
  }
  const auto check_trace = [](std::string_view name, auto mutate) {
    Fixture f;
    try {
      atomic_rejection(name, f, [&] {
        auto trace = f.trace(); mutate(trace); call_trace(f, f.workspace(), f.output(), trace);
      });
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(name) + ": " + error.what());
    }
  };
  check_trace("trace accumulators", [](auto& t) { t.wo_a_accumulator_bits = t.wo_a_accumulator_bits.first(t.wo_a_accumulator_bits.size() - 1); });
  check_trace("trace middle", [](auto& t) { t.wo_a_bf16 = t.wo_a_bf16.first(t.wo_a_bf16.size() - 1); });
  check_trace("trace codes", [](auto& t) { t.wo_b_codes = t.wo_b_codes.first(t.wo_b_codes.size() - 1); });
  check_trace("trace scales", [](auto& t) { t.wo_b_scales = t.wo_b_scales.first(t.wo_b_scales.size() - 1); });

  require(detail::check_attention_output_projection_shape({64, 2, 32, 64}) == 64,
          "small shape M mismatch");
  require(detail::check_attention_output_projection_shape({5120, 8, 1024, 4096}) == 8192,
          "model shape M mismatch");
  const auto bad = [](std::string_view name, detail::AttentionOutputProjectionShape shape) {
    try {
      rejects([&] { (void)detail::check_attention_output_projection_shape(shape); });
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(name) + ": " + error.what());
    }
  };
  bad("zero d", {0, 2, 32, 64}); bad("zero g", {64, 0, 32, 64});
  bad("zero n", {64, 2, 0, 64}); bad("zero k", {64, 2, 32, 0});
  bad("unaligned d", {63, 2, 32, 64}); bad("unaligned m", {64, 2, 31, 64});
  bad("g max", {64, std::numeric_limits<std::size_t>::max(), 32, 64});
  bad("g product", {64, std::numeric_limits<std::size_t>::max() / 16 + 1, 32, 64});
  bad("d bytes", {std::numeric_limits<std::size_t>::max() - 31, 2, 32, 64});
  bad("k bytes", {64, 2, 32, std::numeric_limits<std::size_t>::max() - 31});
  if constexpr (std::numeric_limits<std::size_t>::digits >= 64) {
    bad("wo_a weight bytes", {32, 1, 32, std::size_t{1} << 58});
  }
}

std::size_t work_bytes(const Fixture& f, std::size_t index) {
  switch (index) {
    case 0: return f.m * sizeof(std::uint32_t);
    case 1: return f.m * sizeof(std::uint16_t);
    case 2: return f.m;
    case 3: return f.m / 32;
    default: return f.d * sizeof(std::uint16_t);
  }
}

void set_work(const Fixture& f, core::AttentionOutputProjectionWorkspace& work,
              std::size_t index, void* pointer) {
  if (index == 0) work.wo_a.accumulator_bits = {static_cast<std::uint32_t*>(pointer), f.m};
  else if (index == 1) work.wo_a_bf16 = {static_cast<std::uint16_t*>(pointer), f.m};
  else if (index == 2) work.wo_b.input_codes = {static_cast<std::uint8_t*>(pointer), f.m};
  else if (index == 3) work.wo_b.input_scales = {static_cast<std::uint8_t*>(pointer), f.m / 32};
  else work.result_bf16 = {static_cast<std::uint16_t*>(pointer), f.d};
}

void scratch_union_aliases_reject_and_adjacent_prefixes_succeed() {
  alignas(16) std::array<std::byte, 1024> arena{};
  for (std::size_t i = 0; i < 5; ++i) {
    for (std::size_t j = i + 1; j < 5; ++j) {
      for (bool observed : {false, true}) {
        Fixture f; auto work = f.workspace(); arena.fill(std::byte{0xA5});
        set_work(f, work, i, arena.data()); set_work(f, work, j, arena.data());
        atomic_rejection("scratch alias", f, [&] {
          if (observed) call_trace(f, work, f.output(), f.trace());
          else call_ordinary(f, work, f.output());
        });
        require(std::all_of(arena.begin(), arena.end(), [](auto value) { return value == std::byte{0xA5}; }),
                "scratch alias wrote external arena");
      }
    }
  }
  for (std::size_t index = 0; index < 5; ++index) {
    for (bool observed : {false, true}) {
      Fixture f; auto work = f.workspace();
      void* reads[] = {f.input.data(), f.wo_a_weight.data(), f.wo_b_codes.data(), f.wo_b_scales.data()};
      const std::size_t read_bytes[] = {f.input.size() * 2, f.wo_a_weight.size() * 2,
                                       f.wo_b_codes.size(), f.wo_b_scales.size()};
      for (std::size_t read = 0; read < 4; ++read) {
        if (work_bytes(f, index) > read_bytes[read]) continue;
        auto candidate = work; set_work(f, candidate, index, reads[read]);
        atomic_rejection("scratch/read-only", f, [&] {
          if (observed) call_trace(f, candidate, f.output(), f.trace());
          else call_ordinary(f, candidate, f.output());
        });
      }
    }
  }

  Fixture reference; call_exact_ordinary(reference);
  Fixture packed;
  std::vector<std::byte> storage(work_bytes(packed, 0) + work_bytes(packed, 1) +
                                 work_bytes(packed, 2) + work_bytes(packed, 3) +
                                 work_bytes(packed, 4) + 16, std::byte{0xA5});
  auto work = packed.workspace();
  std::size_t at = 0;
  for (std::size_t index = 0; index < 5; ++index) {
    const std::size_t align = index == 0 ? alignof(std::uint32_t) :
                              (index == 1 || index == 4 ? alignof(std::uint16_t) : 1);
    at = (at + align - 1) & ~(align - 1);
    set_work(packed, work, index, storage.data() + at);
    if (index == 0) work.wo_a.accumulator_bits = {
        reinterpret_cast<std::uint32_t*>(storage.data() + at), packed.m + work_bytes(packed, 1) / 4};
    at += work_bytes(packed, index);
  }
  call_ordinary(packed, work, packed.output());
  require(prefix_equal(packed.out, reference.out, packed.d), "adjacent workspace changed result");
}

struct FormalSpans {
  std::span<std::uint16_t> out;
  detail::AttentionOutputProjectionTrace trace;
};

void set_formal(const Fixture& f, FormalSpans& spans, std::size_t index, void* pointer,
                bool full) {
  const std::size_t pad = full ? attention_output_test::kPad : 0;
  if (index == 0) spans.out = {static_cast<std::uint16_t*>(pointer), f.d + pad};
  else if (index == 1) spans.trace.wo_a_accumulator_bits = {static_cast<std::uint32_t*>(pointer), f.m + pad};
  else if (index == 2) spans.trace.wo_a_bf16 = {static_cast<std::uint16_t*>(pointer), f.m + pad};
  else if (index == 3) spans.trace.wo_b_codes = {static_cast<std::uint8_t*>(pointer), f.m + pad};
  else spans.trace.wo_b_scales = {static_cast<std::uint8_t*>(pointer), f.m / 32 + pad};
}

void full_output_trace_ranges_and_readonly_are_protected() {
  alignas(16) std::array<std::byte, 1024> arena{};
  for (std::size_t i = 0; i < 5; ++i) {
    for (std::size_t j = i + 1; j < 5; ++j) {
      Fixture f; FormalSpans spans{f.output(), f.trace()}; arena.fill(std::byte{0xA5});
      set_formal(f, spans, i, arena.data(), false); set_formal(f, spans, j, arena.data(), false);
      const auto arena_before = arena;
      atomic_rejection("formal alias", f, [&] { call_trace(f, f.workspace(), spans.out, spans.trace); });
      require(arena == arena_before, "formal alias rejection changed external arena");
    }
  }

  for (std::size_t index = 0; index < 5; ++index) {
    Fixture f; FormalSpans spans{f.output_full(), f.trace_full()};
    arena.fill(std::byte{0xA5});
    set_formal(f, spans, index, arena.data(), true);
    auto work = f.workspace();
    const std::size_t prefix = index == 0 ? f.d * 2 : index == 1 ? f.m * 4 :
                               index == 2 ? f.m * 2 : index == 3 ? f.m : f.m / 32;
    set_work(f, work, 3, arena.data() + prefix);
    const auto arena_before = arena;
    atomic_rejection("formal tail/work", f, [&] { call_trace(f, work, spans.out, spans.trace); });
    require(arena == arena_before, "formal tail/work rejection changed external arena");
  }

  for (std::size_t index = 0; index < 5; ++index) {
    Fixture f;
    FormalSpans spans{f.output(), f.trace()};
    set_formal(f, spans, index, f.wo_a_weight.data(), false);
    const auto before = f.wo_a_weight;
    atomic_rejection("formal/read-only", f, [&] {
      call_trace(f, f.workspace(), spans.out, spans.trace, f.params());
    });
    require(f.wo_a_weight == before, "formal/read-only rejection modified payload");
  }
}

void readonly_sharing_adjacency_and_descriptor_values_are_legal() {
  constexpr std::size_t g = 32, n = 1, k = 32, d = 32, m = 32;
  std::vector<std::uint16_t> shared(g * k, 0u);
  for (std::size_t group = 0; group < g; ++group) shared[group * k] = 0x3F80u;
  std::vector<std::uint8_t> weights(d * m, 0u), scales(1, 0x7Fu);
  for (std::size_t row = 0; row < d; ++row) weights[row * m] = 0x38u;
  std::vector<std::uint32_t> accum(m);
  std::vector<std::uint16_t> middle(m), result(d);
  std::vector<std::uint8_t> codes(m), input_scales(1);
  std::vector<std::uint16_t> adjacent(g * k + d, 0xA5A5u), shared_out(d, 0xA5A5u);
  std::copy(shared.begin(), shared.end(), adjacent.begin());
  const core::AttentionOutputProjectionParams params = {{g, n, k, shared}, {d, m, weights, scales}};
  const core::AttentionOutputProjectionWorkspace work = {
      {{accum}}, {middle}, {{codes}, {input_scales}}, {result}};
  detail::attention_output_projection_for_shape(shared, params, work, shared_out, {d, g, n, k});
  require(std::all_of(shared_out.begin(), shared_out.end(),
                      [](std::uint16_t value) { return value == 0x3F80u; }),
          "shared input and grouped weight changed the result");
  detail::attention_output_projection_for_shape(
      std::span<const std::uint16_t>(adjacent).first(g * k), params, work,
      std::span<std::uint16_t>(adjacent).subspan(g * k), {d, g, n, k});
  require(std::equal(adjacent.begin(), adjacent.begin() + static_cast<std::ptrdiff_t>(g * k), shared.begin()),
          "adjacent read-only input changed");
  require(std::all_of(adjacent.begin() + static_cast<std::ptrdiff_t>(g * k), adjacent.end(),
                      [](std::uint16_t value) { return value == 0x3F80u; }),
          "adjacent output failed");
  require(params.wo_a.g == g && params.wo_b.n == d && params.wo_b.k == m,
          "by-value descriptors changed");
}

void runtime_failures_preserve_formal_storage_with_stage_differences() {
  for (bool observed : {false, true}) {
    Fixture product; product.make_product_overflow(); const Fixture product_before = product;
    rejects([&] { if (observed) call_exact_trace(product); else call_exact_ordinary(product); });
    require(product.readonly_equal(product_before) && product.formal_equal(product_before) &&
                product.tails_intact(),
            "product failure committed protected storage or changed tails");
    require(product.accumulator_bits != product_before.accumulator_bits &&
                product.middle_bf16 == product_before.middle_bf16 &&
                product.result_bf16 == product_before.result_bf16,
            "product failure did not expose grouped-stage progress only");

    Fixture middle; middle.make_middle_inf(); const Fixture middle_before = middle;
    rejects([&] { if (observed) call_exact_trace(middle); else call_exact_ordinary(middle); });
    require(middle.readonly_equal(middle_before) && middle.formal_equal(middle_before) &&
                middle.tails_intact(),
            "middle Inf failure committed protected storage or changed tails");
    require(middle.accumulator_bits != middle_before.accumulator_bits &&
                middle.middle_bf16 != middle_before.middle_bf16 &&
                middle.result_bf16 == middle_before.result_bf16,
            "middle Inf failure did not stop before FP8 result");
  }
}

void final_inf_nan_are_successful_and_trace_matches_workspace() {
  for (bool observed : {false, true}) {
    Fixture inf; inf.make_final_inf();
    if (observed) call_exact_trace(inf); else call_exact_ordinary(inf);
    require(std::all_of(inf.out.begin(), inf.out.begin() + static_cast<std::ptrdiff_t>(inf.d), is_inf),
            "final Inf was not successful");
    Fixture nan; nan.make_final_nan();
    if (observed) call_exact_trace(nan); else call_exact_ordinary(nan);
    require(std::all_of(nan.out.begin(), nan.out.begin() + static_cast<std::ptrdiff_t>(nan.d), is_nan),
            "final NaN was not successful");
    if (observed) {
      require(prefix_equal(nan.accumulator_bits, nan.t_accumulator_bits, nan.m) &&
                  prefix_equal(nan.middle_bf16, nan.t_middle_bf16, nan.m) &&
                  prefix_equal(nan.quant_codes, nan.t_quant_codes, nan.m) &&
                  prefix_equal(nan.quant_scales, nan.t_quant_scales, nan.m / 32),
              "trace was not copied from the same execution workspace");
    }
    require(inf.tails_intact() && nan.tails_intact(), "special success changed tails");
  }
}

void exact_oversized_and_workspace_union_behave() {
  Fixture exact; call_exact_trace(exact);
  Fixture oversized; call_trace(oversized, oversized.workspace_full(), oversized.output_full(), oversized.trace_full());
  require(prefix_equal(exact.out, oversized.out, exact.d) &&
              prefix_equal(exact.t_accumulator_bits, oversized.t_accumulator_bits, exact.m) &&
              prefix_equal(exact.t_middle_bf16, oversized.t_middle_bf16, exact.m) &&
              prefix_equal(exact.t_quant_codes, oversized.t_quant_codes, exact.m) &&
              prefix_equal(exact.t_quant_scales, oversized.t_quant_scales, exact.m / 32),
          "oversized success differs from exact capacities");
  require(oversized.tails_intact(), "oversized success wrote union-external tails");
}

struct PoisonRegion { void* pointer; std::size_t bytes; };
class PoisonGuard {
 public:
  explicit PoisonGuard(std::span<const PoisonRegion> regions) : regions_(regions) {
    for (const auto& region : regions_) set(region, true);
  }
  ~PoisonGuard() { for (const auto& region : regions_) set(region, false); }
 private:
  static void set(const PoisonRegion& region, bool poison) {
#if defined(__SANITIZE_ADDRESS__)
    if (poison) ASAN_POISON_MEMORY_REGION(region.pointer, region.bytes);
    else ASAN_UNPOISON_MEMORY_REGION(region.pointer, region.bytes);
#else
    (void)region; (void)poison;
#endif
  }
  std::span<const PoisonRegion> regions_;
};

void metadata_rejects_before_poisoned_payload_reads() {
  for (bool observed : {false, true}) {
    Fixture f;
    const std::array<PoisonRegion, 4> regions = {{
        {f.input.data(), f.input.size() * 2}, {f.wo_a_weight.data(), f.wo_a_weight.size() * 2},
        {f.wo_b_codes.data(), f.wo_b_codes.size()}, {f.wo_b_scales.data(), f.wo_b_scales.size()}}};
    PoisonGuard poison(regions);
    auto params = f.params();
    params.wo_b.scale_b = params.wo_b.scale_b.first(params.wo_b.scale_b.size() - 1);
    if (observed) rejects([&] { call_trace(f, f.workspace(), f.output(), f.trace(), params); });
    else rejects([&] { call_ordinary(f, f.workspace(), f.output(), params); });
  }
}

void allocation_counter_positive_control_and_success() {
  for (bool aligned : {false, true}) {
    bool detected = false;
    try {
      without_allocations([&] {
        if (aligned) {
          void* (*volatile allocate)(std::size_t, std::align_val_t) = &::operator new;
          void (*volatile release)(void*, std::align_val_t) noexcept = &::operator delete;
          void* pointer = allocate(16, std::align_val_t{64}); release(pointer, std::align_val_t{64});
        } else {
          void* (*volatile allocate)(std::size_t) = &::operator new;
          void (*volatile release)(void*) noexcept = &::operator delete;
          void* pointer = allocate(16); release(pointer);
        }
      });
    } catch (const std::runtime_error&) { detected = true; }
    require(detected, "allocation positive control failed");
  }
  Fixture ordinary; without_allocations([&] { call_exact_ordinary(ordinary); });
  Fixture traced; without_allocations([&] { call_exact_trace(traced); });
  require(prefix_equal(ordinary.out, traced.out, ordinary.d), "allocation-free entries differ");
}

void all_outcomes_preserve_complete_mxcsr() {
  constexpr std::array<unsigned, 4> rounding = {0u, 0x2000u, 0x4000u, 0x6000u};
  constexpr std::array<unsigned, 4> denormals = {0u, 0x0040u, 0x8000u, 0x8040u};
  constexpr std::array<unsigned, 2> sticky = {0u, 0x3Fu};
  const CsrGuard guard; const unsigned saved = guard.saved();
  Fixture baseline; _mm_setcsr((saved & ~0xE07Fu) | 0x1F80u); call_exact_trace(baseline);
  for (unsigned r : rounding) for (unsigned f : denormals) for (unsigned s : sticky) {
    const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | r | f | s;
    for (bool observed : {false, true}) {
      Fixture success; _mm_setcsr(setting);
      if (observed) call_exact_trace(success); else call_exact_ordinary(success);
      require(_mm_getcsr() == setting, "success changed MXCSR");
      require(prefix_equal(success.out, baseline.out, success.d), "success depends on MXCSR");
      if (observed) {
        require(prefix_equal(success.t_accumulator_bits, baseline.t_accumulator_bits, success.m) &&
                    prefix_equal(success.t_middle_bf16, baseline.t_middle_bf16, success.m) &&
                    prefix_equal(success.t_quant_codes, baseline.t_quant_codes, success.m) &&
                    prefix_equal(success.t_quant_scales, baseline.t_quant_scales, success.m / 32),
                "trace depends on MXCSR");
      }

      Fixture external; const Fixture external_before = external; _mm_setcsr(setting);
      auto params = external.params(); params.wo_b.w_codes = params.wo_b.w_codes.first(params.wo_b.w_codes.size() - 1);
      rejects([&] { if (observed) call_trace(external, external.workspace(), external.output(), external.trace(), params);
                    else call_ordinary(external, external.workspace(), external.output(), params); });
      require(_mm_getcsr() == setting && external.full_equal(external_before),
              "parameter rejection changed MXCSR or storage");

      for (auto mutate : {&Fixture::make_product_overflow, &Fixture::make_middle_inf}) {
        Fixture runtime; (runtime.*mutate)(); const Fixture before = runtime; _mm_setcsr(setting);
        rejects([&] { if (observed) call_exact_trace(runtime); else call_exact_ordinary(runtime); });
        require(_mm_getcsr() == setting && runtime.readonly_equal(before) &&
                    runtime.formal_equal(before) && runtime.tails_intact(),
                "runtime failure changed MXCSR, protected storage or tails");
      }
      for (auto mutate : {&Fixture::make_final_inf, &Fixture::make_final_nan}) {
        Fixture special; (special.*mutate)(); _mm_setcsr(setting);
        if (observed) call_exact_trace(special); else call_exact_ordinary(special);
        require(_mm_getcsr() == setting, "special success changed MXCSR");
      }
    }
  }
  _mm_setcsr(saved); require(_mm_getcsr() == saved, "environment suite did not restore MXCSR");
}

void run_contract() {
  const auto run = [](std::string_view name, auto call) {
    try { call(); }
    catch (const std::exception& error) { throw std::runtime_error(std::string(name) + ": " + error.what()); }
  };
  run("union preflight", union_preflight_and_late_content_are_atomic);
  run("capacity and counts", capacities_and_shape_arithmetic_reject_safely);
  run("scratch union", scratch_union_aliases_reject_and_adjacent_prefixes_succeed);
  run("formal storage", full_output_trace_ranges_and_readonly_are_protected);
  run("read-only legal sharing", readonly_sharing_adjacency_and_descriptor_values_are_legal);
  run("runtime boundaries", runtime_failures_preserve_formal_storage_with_stage_differences);
  run("final classes", final_inf_nan_are_successful_and_trace_matches_workspace);
  run("exact oversized", exact_oversized_and_workspace_union_behave);
  run("poison metadata", metadata_rejects_before_poisoned_payload_reads);
  run("allocation", allocation_counter_positive_control_and_success);
}

}  // namespace

#if defined(__GNUC__) || defined(__clang__)
#define DF_TEST_NOINLINE __attribute__((noinline))
#else
#define DF_TEST_NOINLINE
#endif

DF_TEST_NOINLINE void* test_allocate(std::size_t size) { return std::malloc(size); }
DF_TEST_NOINLINE void test_deallocate(void* pointer) noexcept { std::free(pointer); }
DF_TEST_NOINLINE int test_aligned_allocate(void** pointer, std::size_t alignment,
                                          std::size_t size) {
  return ::posix_memalign(pointer, alignment, size);
}

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed)) g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* pointer = test_allocate(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { test_deallocate(pointer); }
void operator delete[](void* pointer) noexcept { test_deallocate(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { test_deallocate(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { test_deallocate(pointer); }
void* operator new(std::size_t size, std::align_val_t alignment) {
  if (g_count_allocations.load(std::memory_order_relaxed)) g_allocations.fetch_add(1, std::memory_order_relaxed);
  void* pointer = nullptr;
  if (test_aligned_allocate(&pointer, static_cast<std::size_t>(alignment), size == 0 ? 1 : size) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) { return ::operator new(size, alignment); }
void operator delete(void* pointer, std::align_val_t) noexcept { test_deallocate(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { test_deallocate(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { test_deallocate(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { test_deallocate(pointer); }

#undef DF_TEST_NOINLINE

int main(int argc, char** argv) {
  std::string_view suite;
  if (argc == 3 && std::string_view(argv[1]) == "--suite") suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite=")) suite = std::string_view(argv[1]).substr(8);
  else { std::cerr << "usage: attention_output_projection_contract --suite {contract|environment}\n"; return 2; }
  try {
    if (suite == "contract") run_contract();
    else if (suite == "environment") all_outcomes_preserve_complete_mxcsr();
    else return 2;
    std::cout << "P0039 attention output projection " << suite << " suite passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0039 attention output projection " << suite << " suite: " << error.what() << '\n';
    return 1;
  }
}
