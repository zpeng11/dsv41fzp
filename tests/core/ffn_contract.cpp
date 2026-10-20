// P0037 FFN union-preflight, storage and environment contract tests.

#include "df/core/ffn.h"
#include "ffn_detail.h"
#include "ffn_fixture.h"
#include "full_moe_detail.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <iostream>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <xmmintrin.h>

namespace {
using ffn_test::Fixture;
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
          "successful trace FFN allocated storage");
}

detail::FfnTrace trace(Fixture& f) {
  return {{f.trace_post.data(), ffn_test::kH}, {f.trace_comb.data(), ffn_test::kComb},
          {f.trace_collapsed.data(), ffn_test::kD},
          {f.trace_normalized.data(), ffn_test::kD}, {f.trace_moe.data(), ffn_test::kD}};
}

detail::FfnTrace trace_full(Fixture& f) {
  return {f.trace_post, f.trace_comb, f.trace_collapsed, f.trace_normalized, f.trace_moe};
}

template <class Call>
void atomic_rejection(std::string_view label, Fixture& f, Call call) {
  const Fixture before = f;
  const auto descriptors = Fixture::descriptor_state(f.experts);
  rejects(call);
  require(f.readonly_equal(before), std::string(label) + " changed a read-only payload");
  require(Fixture::descriptor_state(f.experts) == descriptors,
          std::string(label) + " changed the expert table");
  require(f.workspace_equal(before) && f.formal_equal(before),
          std::string(label) + " changed caller storage");
  require(f.tails_intact(), std::string(label) + " changed a storage tail");
}

void late_union_rejections_are_atomic() {
  Fixture f;
  atomic_rejection("unselected expert", f, [&] {
    auto experts = f.experts;
    experts.back().w2.scale_b = experts.back().w2.scale_b.first(experts.back().w2.scale_b.size() - 1);
    auto params = f.params(); params.experts = experts;
    (void)core::ffn(f.residual, f.incoming_pre, params, f.workspace(), f.output());
  });
  atomic_rejection("shared payload", f, [&] {
    auto params = f.params(); params.shared_w3.scale_b = {};
    (void)core::ffn(f.residual, f.incoming_pre, params, f.workspace(), f.output());
  });
  atomic_rejection("hc late", f, [&] {
    auto params = f.params(); params.hc.base_bits = params.hc.base_bits.first(params.hc.base_bits.size() - 1);
    (void)core::ffn(f.residual, f.incoming_pre, params, f.workspace(), f.output());
  });
  atomic_rejection("norm late", f, [&] {
    auto params = f.params(); params.norm_weight = params.norm_weight.first(ffn_test::kD - 1);
    (void)core::ffn(f.residual, f.incoming_pre, params, f.workspace(), f.output());
  });
  atomic_rejection("unused vision bias", f, [&] {
    auto invalid = f.bias_vl; invalid.back() = 0x7F800000u;
    auto params = f.params(false); params.bias_vl = invalid;
    (void)core::ffn(f.residual, f.incoming_pre, params, f.workspace(), f.output());
  });
  atomic_rejection("cross D", f, [&] {
    auto params = f.params(); params.gate.k = 64;
    (void)core::ffn(f.residual, f.incoming_pre, params, f.workspace(), f.output());
  });
  atomic_rejection("cross I", f, [&] {
    auto params = f.params(); params.shared_w1.n = 64;
    (void)core::ffn(f.residual, f.incoming_pre, params, f.workspace(), f.output());
  });
}

void complete_span_aliases_reject_and_adjacency_is_legal() {
  Fixture f;
  const auto descriptors = Fixture::descriptor_state(f.experts);
  atomic_rejection("workspace/out full span", f, [&] {
    auto work = f.workspace();
    work.collapsed_bf16 = {f.out.data() + ffn_test::kHD, ffn_test::kD};
    (void)core::ffn(f.residual, f.incoming_pre, f.params(), work,
                    std::span<std::uint16_t>(f.out));
  });
  atomic_rejection("trace full spans", f, [&] {
    std::array<std::uint16_t, 2 * ffn_test::kD + 4> arena{};
    auto observed = trace(f);
    observed.collapsed_bf16 = {arena.data(), ffn_test::kD + 4};
    observed.normalized_bf16 = {arena.data() + ffn_test::kD + 2, ffn_test::kD};
    (void)detail::trace_ffn(f.residual, f.incoming_pre, f.params(), f.workspace(), f.output(), observed);
  });
  atomic_rejection("workspace/read-only", f, [&] {
    auto work = f.workspace();
    work.collapsed_bf16 = {f.residual.data(), ffn_test::kD};
    (void)core::ffn(f.residual, f.incoming_pre, f.params(), work, f.output());
  });
  atomic_rejection("cross-stage work/work", f, [&] {
    auto work = f.workspace();
    work.norm.normalized_bits = work.pre.collapsed_bits;
    (void)core::ffn(f.residual, f.incoming_pre, f.params(), work, f.output());
  });
  atomic_rejection("out/trace", f, [&] {
    auto observed = trace(f);
    observed.collapsed_bf16 = {f.out.data(), ffn_test::kD};
    (void)detail::trace_ffn(f.residual, f.incoming_pre, f.params(), f.workspace(), f.output(), observed);
  });
  atomic_rejection("work/trace", f, [&] {
    auto observed = trace(f);
    observed.collapsed_bf16 = f.workspace().collapsed_bf16;
    (void)detail::trace_ffn(f.residual, f.incoming_pre, f.params(), f.workspace(), f.output(), observed);
  });
  atomic_rejection("expert descriptor/work", f, [&] {
    auto work = f.workspace();
    work.moe.shared.input_codes = {
        reinterpret_cast<std::uint8_t*>(f.experts.data()), ffn_test::kD};
    (void)core::ffn(f.residual, f.incoming_pre, f.params(), work, f.output());
  });

  std::array<std::uint16_t, ffn_test::kD * 4> adjacent{};
  auto work = f.workspace();
  work.collapsed_bf16 = {adjacent.data(), ffn_test::kD};
  work.normalized_bf16 = {adjacent.data() + ffn_test::kD, ffn_test::kD};
  work.moe_bf16 = {adjacent.data() + 2 * ffn_test::kD, ffn_test::kD};
  auto params = f.params();
  params.shared_w3.w_codes = params.shared_w1.w_codes;
  params.shared_w3.scale_b = params.shared_w1.scale_b;
  (void)core::ffn(f.residual, f.incoming_pre, params, work, f.output());
  require(f.tails_intact(), "legal adjacency or read-only sharing changed tails");
  require(Fixture::descriptor_state(f.experts) == descriptors,
          "successful FFN changed expert descriptors");

  Fixture exact;
  const auto exact_next = detail::trace_ffn(exact.residual, exact.incoming_pre, exact.params(),
                                             exact.workspace(), exact.output(), trace(exact));

  Fixture ordinary;
  const Fixture ordinary_before = ordinary;
  const auto ordinary_next = core::ffn(ordinary.residual, ordinary.incoming_pre, ordinary.params(),
                                        ordinary.workspace_full(), ordinary.output_full());
  require(ordinary_next == exact_next &&
              std::equal(exact.out.begin(), exact.out.begin() + ffn_test::kHD,
                         ordinary.out.begin()),
          "oversized ordinary success differs from the exact-capacity baseline");
  require(ordinary.readonly_equal(ordinary_before) && ordinary.tails_intact(),
          "oversized ordinary success changed read-only material or tails");

  Fixture observed;
  const Fixture observed_before = observed;
  const auto observed_next = detail::trace_ffn(
      observed.residual, observed.incoming_pre, observed.params(), observed.workspace_full(),
      observed.output_full(), trace_full(observed));
  require(observed_next == exact_next &&
              std::equal(exact.out.begin(), exact.out.begin() + ffn_test::kHD,
                         observed.out.begin()) &&
              std::equal(exact.trace_post.begin(), exact.trace_post.begin() + ffn_test::kH,
                         observed.trace_post.begin()) &&
              std::equal(exact.trace_comb.begin(), exact.trace_comb.begin() + ffn_test::kComb,
                         observed.trace_comb.begin()) &&
              std::equal(exact.trace_collapsed.begin(),
                         exact.trace_collapsed.begin() + ffn_test::kD,
                         observed.trace_collapsed.begin()) &&
              std::equal(exact.trace_normalized.begin(),
                         exact.trace_normalized.begin() + ffn_test::kD,
                         observed.trace_normalized.begin()) &&
              std::equal(exact.trace_moe.begin(), exact.trace_moe.begin() + ffn_test::kD,
                         observed.trace_moe.begin()),
          "oversized trace success differs from the exact-capacity baseline");
  require(observed.readonly_equal(observed_before) && observed.tails_intact(),
          "oversized trace success changed read-only material or tails");
  require(Fixture::descriptor_state(ordinary.experts) ==
              Fixture::descriptor_state(ordinary_before.experts) &&
              Fixture::descriptor_state(observed.experts) ==
                  Fixture::descriptor_state(observed_before.experts),
          "oversized success changed expert descriptors");
}

void incomplete_workspace_and_trace_capacities_are_atomic() {
  Fixture f;
  const auto check_work = [&](std::string_view label, auto mutate) {
    atomic_rejection(label, f, [&] {
      auto work = f.workspace();
      mutate(work);
      (void)core::ffn(f.residual, f.incoming_pre, f.params(), work, f.output());
    });
  };
  check_work("pre capacity", [](auto& work) { work.pre.collapsed_bits = work.pre.collapsed_bits.first(ffn_test::kD - 1); });
  check_work("norm capacity", [](auto& work) { work.norm.weighted_bits = work.norm.weighted_bits.first(ffn_test::kD - 1); });
  check_work("moe capacity", [](auto& work) { work.moe.merged_bits = work.moe.merged_bits.first(ffn_test::kD - 1); });
  check_work("post capacity", [](auto& work) { work.post.merged_bits = work.post.merged_bits.first(ffn_test::kHD - 1); });
  check_work("collapsed boundary capacity", [](auto& work) { work.collapsed_bf16 = work.collapsed_bf16.first(ffn_test::kD - 1); });
  check_work("normalized boundary capacity", [](auto& work) { work.normalized_bf16 = work.normalized_bf16.first(ffn_test::kD - 1); });
  check_work("moe boundary capacity", [](auto& work) { work.moe_bf16 = work.moe_bf16.first(ffn_test::kD - 1); });
  atomic_rejection("out capacity", f, [&] {
    (void)core::ffn(f.residual, f.incoming_pre, f.params(), f.workspace(),
                    f.output().first(ffn_test::kHD - 1));
  });
  atomic_rejection("trace capacity", f, [&] {
    auto observed = trace(f);
    observed.comb_bits = observed.comb_bits.first(ffn_test::kComb - 1);
    (void)detail::trace_ffn(f.residual, f.incoming_pre, f.params(), f.workspace(), f.output(), observed);
  });
}

void byte_range_overflows_reject() {
  detail::check_scratch_range(0x1000, 4, 4);
  rejects([] { detail::check_scratch_range(0x1000, 4, 0); });
  rejects([] {
    detail::check_scratch_range(0x1000, std::numeric_limits<std::size_t>::max(),
                                sizeof(std::uint32_t));
  });
  rejects([] {
    detail::check_scratch_range(std::numeric_limits<std::uintptr_t>::max(), 1,
                                sizeof(std::uint32_t));
  });
}

enum class RuntimeBoundary { collapsed, normalized, moe_inf };

void configure_runtime_failure(Fixture& f, RuntimeBoundary boundary) {
  f.residual.fill(0x3F80u);
  f.incoming_pre = {0x7F7FFFFFu, 0u, 0u, 0u};
  if (boundary == RuntimeBoundary::normalized) {
    f.residual.fill(0u);
    f.residual[0] = 0x3F80u;
    std::fill(f.residual.begin() + 1, f.residual.begin() + ffn_test::kD, 0x3F7Fu);
    f.incoming_pre = {0x3F800000u, 0u, 0u, 0u};
    f.norm_weight.fill(0x7F7Fu);
  } else if (boundary == RuntimeBoundary::moe_inf) {
    f.incoming_pre = {0x3F800000u, 0u, 0u, 0u};
    for (std::size_t row = 0; row < ffn_test::kI; ++row) {
      f.rw1[row * (ffn_test::kD / 2)] = 0x02u;
      f.rw3[row * (ffn_test::kD / 2)] = 0x04u;
    }
    for (std::size_t row = 0; row < ffn_test::kD; ++row) {
      f.rw2[row * (ffn_test::kI / 2)] = 0x02u;
    }
    f.rs2.fill(254u);
    f.refresh_experts();
  }
}

void runtime_failure_does_not_commit_output_or_trace() {
  for (const RuntimeBoundary boundary :
       {RuntimeBoundary::collapsed, RuntimeBoundary::normalized, RuntimeBoundary::moe_inf}) {
    for (bool observed : {false, true}) {
      Fixture f;
      configure_runtime_failure(f, boundary);
      const Fixture before = f;
      const auto descriptors = Fixture::descriptor_state(f.experts);
      try {
        rejects([&] {
          if (observed) {
            (void)detail::trace_ffn(f.residual, f.incoming_pre, f.params(), f.workspace(), f.output(),
                                    trace(f));
          } else {
            (void)core::ffn(f.residual, f.incoming_pre, f.params(), f.workspace(), f.output());
          }
        });
      } catch (const std::exception& error) {
        const char* name = boundary == RuntimeBoundary::collapsed ? "collapsed" :
                           boundary == RuntimeBoundary::normalized ? "normalized" : "moe-inf";
        throw std::runtime_error(std::string(name) + (observed ? " trace: " : " ordinary: ") +
                                 error.what());
      }
      require(f.readonly_equal(before), "runtime failure changed a read-only payload");
      require(Fixture::descriptor_state(f.experts) == descriptors,
              "runtime failure changed the expert table");
      require(f.formal_equal(before), "runtime failure committed output or trace");
      require(f.tails_intact(), "runtime failure changed a storage tail");
      if (boundary == RuntimeBoundary::collapsed) {
        require(f.pre_collapsed != before.pre_collapsed &&
                    f.norm_normalized == before.norm_normalized &&
                    f.routed_bits == before.routed_bits,
                "collapsed failure did not stop at the collapsed boundary");
      } else if (boundary == RuntimeBoundary::normalized) {
        require(f.collapsed_bf16 != before.collapsed_bf16 &&
                    std::find(f.normalized_bf16.begin(),
                              f.normalized_bf16.begin() + ffn_test::kD, 0x7F80u) !=
                        f.normalized_bf16.begin() + ffn_test::kD &&
                    f.routed_bits == before.routed_bits,
                "normalized failure did not produce the finite-FP32 to BF16 Inf boundary");
      } else {
        require(f.normalized_bf16 != before.normalized_bf16 &&
                    std::find(f.moe_bf16.begin(), f.moe_bf16.begin() + ffn_test::kD,
                              0x7F80u) != f.moe_bf16.begin() + ffn_test::kD &&
                    f.out == before.out,
                "MoE failure did not produce final-W2 BF16 Inf");
      }
    }
  }
}

void final_post_infinity_is_inherited_from_the_real_post_component() {
  Fixture f;
  std::array<std::uint16_t, ffn_test::kD> x{};
  x.fill(0x5F80u);
  std::array<std::uint32_t, ffn_test::kH> post{};
  post.fill(0x5F7FA0FCu);
  std::array<std::uint32_t, ffn_test::kComb> comb{};
  std::array<std::uint32_t, ffn_test::kHD> expanded{}, mixed{}, merged{};
  std::array<std::uint16_t, ffn_test::kHD> out{};
  core::hc_post(x, f.residual, post, comb, {expanded, mixed, merged}, out);
  require(std::all_of(out.begin(), out.end(), [](std::uint16_t value) { return value == 0x7F80u; }),
          "real hc_post did not inherit final BF16 infinity");
}

void allocation_counter_positive_control_and_trace_success() {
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
  Fixture f;
  without_allocations([&] {
    (void)detail::trace_ffn(f.residual, f.incoming_pre, f.params(), f.workspace(), f.output(),
                            trace(f));
  });
  require(f.tails_intact(), "allocation-free trace success changed tails");
}

void ordinary_and_trace_preserve_mxcsr_all_outcomes() {
  constexpr std::array<unsigned, 4> round = {0u, 0x2000u, 0x4000u, 0x6000u};
  constexpr std::array<unsigned, 4> flush = {0u, 0x0040u, 0x8000u, 0x8040u};
  constexpr std::array<unsigned, 2> sticky = {0u, 0x3Fu};
  const unsigned saved = _mm_getcsr();
  std::array<std::uint16_t, ffn_test::kHD> baseline_out{};
  std::array<std::uint32_t, ffn_test::kH> baseline_next{};
  std::array<std::uint32_t, ffn_test::kH> baseline_post{};
  std::array<std::uint32_t, ffn_test::kComb> baseline_comb{};
  std::array<std::uint16_t, ffn_test::kD> baseline_collapsed{}, baseline_normalized{}, baseline_moe{};
  {
    Fixture baseline;
    _mm_setcsr((saved & ~0xE07Fu) | 0x1F80u);
    baseline_next = detail::trace_ffn(baseline.residual, baseline.incoming_pre, baseline.params(),
                                      baseline.workspace(), baseline.output(), trace(baseline));
    std::copy_n(baseline.out.begin(), ffn_test::kHD, baseline_out.begin());
    std::copy_n(baseline.trace_post.begin(), ffn_test::kH, baseline_post.begin());
    std::copy_n(baseline.trace_comb.begin(), ffn_test::kComb, baseline_comb.begin());
    std::copy_n(baseline.trace_collapsed.begin(), ffn_test::kD, baseline_collapsed.begin());
    std::copy_n(baseline.trace_normalized.begin(), ffn_test::kD, baseline_normalized.begin());
    std::copy_n(baseline.trace_moe.begin(), ffn_test::kD, baseline_moe.begin());
  }
  for (unsigned r : round) for (unsigned fz : flush) for (unsigned st : sticky) {
    const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | r | fz | st;
    for (bool observed : {false, true}) {
      Fixture success;
      _mm_setcsr(setting);
      const auto next = observed
          ? detail::trace_ffn(success.residual, success.incoming_pre, success.params(),
                              success.workspace(), success.output(), trace(success))
          : core::ffn(success.residual, success.incoming_pre, success.params(),
                      success.workspace(), success.output());
      require(_mm_getcsr() == setting, "FFN success changed MXCSR");
      require(next == baseline_next &&
                  std::equal(baseline_out.begin(), baseline_out.end(), success.out.begin()),
              "FFN result depends on MXCSR");
      if (observed) {
        require(std::equal(baseline_post.begin(), baseline_post.end(), success.trace_post.begin()) &&
                    std::equal(baseline_comb.begin(), baseline_comb.end(), success.trace_comb.begin()) &&
                    std::equal(baseline_collapsed.begin(), baseline_collapsed.end(),
                               success.trace_collapsed.begin()) &&
                    std::equal(baseline_normalized.begin(), baseline_normalized.end(),
                               success.trace_normalized.begin()) &&
                    std::equal(baseline_moe.begin(), baseline_moe.end(), success.trace_moe.begin()),
                "FFN trace depends on MXCSR");
      }
      require(success.tails_intact(), "FFN success changed tails under MXCSR");

      Fixture reject;
      auto bad = reject.params(); bad.norm_weight = bad.norm_weight.first(ffn_test::kD - 1);
      _mm_setcsr(setting);
      rejects([&] {
        if (observed) {
          (void)detail::trace_ffn(reject.residual, reject.incoming_pre, bad, reject.workspace(),
                                  reject.output(), trace(reject));
        } else {
          (void)core::ffn(reject.residual, reject.incoming_pre, bad, reject.workspace(),
                          reject.output());
        }
      });
      require(_mm_getcsr() == setting, "FFN parameter rejection changed MXCSR");
      require(reject.workspace_equal(Fixture{}) && reject.formal_equal(Fixture{}) &&
                  reject.tails_intact(),
              "FFN parameter rejection changed storage under MXCSR");

      Fixture runtime;
      configure_runtime_failure(runtime, RuntimeBoundary::moe_inf);
      const Fixture runtime_before = runtime;
      _mm_setcsr(setting);
      rejects([&] {
        if (observed) {
          (void)detail::trace_ffn(runtime.residual, runtime.incoming_pre, runtime.params(),
                                  runtime.workspace(), runtime.output(), trace(runtime));
        } else {
          (void)core::ffn(runtime.residual, runtime.incoming_pre, runtime.params(),
                          runtime.workspace(), runtime.output());
        }
      });
      require(_mm_getcsr() == setting, "FFN runtime failure changed MXCSR");
      require(runtime.readonly_equal(runtime_before) && runtime.formal_equal(runtime_before) &&
                  runtime.tails_intact(),
              "FFN runtime failure changed protected storage under MXCSR");
    }
  }
  _mm_setcsr(saved);
}

void run_contract() {
  const auto run = [](std::string_view name, auto call) {
    try {
      call();
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(name) + ": " + error.what());
    }
  };
  run("late union", late_union_rejections_are_atomic);
  run("capacities", incomplete_workspace_and_trace_capacities_are_atomic);
  run("aliases", complete_span_aliases_reject_and_adjacency_is_legal);
  run("ranges", byte_range_overflows_reject);
  run("runtime boundaries", runtime_failure_does_not_commit_output_or_trace);
  run("final post", final_post_infinity_is_inherited_from_the_real_post_component);
  run("allocation", allocation_counter_positive_control_and_trace_success);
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
    std::cerr << "usage: ffn_contract --suite {contract|environment}\n";
    return 2;
  }
  try {
    if (suite == "contract") run_contract();
    else if (suite == "environment") ordinary_and_trace_preserve_mxcsr_all_outcomes();
    else return 2;
    std::cout << "P0037 FFN " << suite << " suite passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P0037 FFN " << suite << " suite: " << error.what() << '\n';
    return 1;
  }
}
