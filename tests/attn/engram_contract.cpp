// P0045 Engram metadata, storage, failure, resource and environment contract
// suite. Small private shapes keep H and the table identity fixed; the
// model-sized public path is exercised once by the public consumer.

#include "df/attn/engram.h"
#include "engram_detail.h"
#include "engram_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;
using engram_test::Fixture;

constexpr std::uint16_t kInf16 = 0x7F80u;
constexpr std::uint16_t kNan16 = 0x7FC1u;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0045 contract: " << name << '\n' << std::flush;
}

template <class Call>
void rejects(Call call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("expected invalid_argument: ") +
                             error.what());
  }
  throw std::runtime_error("expected std::invalid_argument");
}

template <class Call>
void rejects_runtime(Call call) {
  try {
    call();
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error(std::string("expected runtime_error: ") +
                             error.what());
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("expected std::runtime_error");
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
          "successful Engram consumption allocated storage");
}

Fixture cheap_fixture() { return Fixture(32, 3, 32); }

detail::EngramShape small_shape(const Fixture& f) {
  return f.template shape<detail::EngramShape>();
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned saved = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
    require(_mm_getcsr() == setting, "Engram consumption changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);
}

struct Inputs {
  std::span<const std::uint16_t> residual;
  std::span<std::uint16_t> out;
};

Inputs inputs(const Fixture& f) {
  return {f.residual_span(), const_cast<Fixture&>(f).out_prefix()};
}

void call(Fixture& f, bool observed, unsigned budget = 12288,
          detail::EngramShape shape = {0, 0, 0},
          std::span<std::uint16_t> out = {}) {
  if (out.empty()) out = f.out_prefix();
  if (shape.d == 0) shape = small_shape(f);
  auto params = f.params();
  auto work = f.workspace();
  auto trace = f.template trace<detail::EngramTrace>();
  detail::evaluate_engram(f.residual_span(), params, work, out,
                          observed ? &trace : nullptr, shape, budget);
}

void run_full(Fixture& f, bool observed) {
  auto params = f.params();
  auto work = f.workspace_full();
  auto trace = f.template trace_full<detail::EngramTrace>();
  detail::evaluate_engram(f.residual_span(), params, work, f.out_span(),
                          observed ? &trace : nullptr, small_shape(f));
}

bool finite_bf16(std::uint16_t value) { return (value & 0x7F80u) != 0x7F80u; }
bool finite_fp32(std::uint32_t value) {
  return (value & 0x7FFFFFFFu) < 0x7F800000u;
}

template <class T>
bool any_not_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

template <class T>
bool all_fill(std::span<const T> values, T fill) {
  return std::all_of(values.begin(), values.end(),
                     [fill](T value) { return value == fill; });
}

void require_success_shape(const Fixture& f) {
  const std::size_t k = f.c * f.j;
  const std::size_t n = (f.h + 1) * f.d;
  require(any_not_fill(f.out, f.h * f.d, engram_test::kFill16),
          "formal residual prefix was not written");
  require(std::none_of(f.out.begin(),
                       f.out.begin() + static_cast<std::ptrdiff_t>(f.h * f.d),
                       [](std::uint16_t value) {
                         return value == engram_test::kFill16;
                       }),
          "formal residual prefix has an unwritten element");
  require(std::all_of(f.out.begin(),
                      f.out.begin() + static_cast<std::ptrdiff_t>(f.h * f.d),
                      finite_bf16),
          "successful residual output must be finite");
  require(f.tails_intact(), "a destination or descriptor tail changed");
  require(any_not_fill(f.rows_bf16, k, engram_test::kFill16),
          "rows_bf16 was not written");
  require(any_not_fill(f.kv_bf16, n, engram_test::kFill16),
          "kv_bf16 was not written");
  require(any_not_fill(f.merged_bits, f.h * f.d, engram_test::kFill32),
          "merged_bits was not written");
}

void require_trace_matches(const Fixture& f) {
  const std::size_t k = f.c * f.j;
  const std::size_t n = (f.h + 1) * f.d;
  const auto same = [](const auto& left, const auto& right, std::size_t count) {
    return std::equal(left.begin(),
                      left.begin() + static_cast<std::ptrdiff_t>(count),
                      right.begin());
  };
  require(same(f.t_rows_bf16, f.rows_bf16, k),
          "trace rows differ from the same-call workspace");
  require(same(f.t_kv_bf16, f.kv_bf16, n),
          "trace kv differs from the same-call workspace");
  require(same(f.t_merged, f.merged_bits, f.h * f.d),
          "trace merged differs from the same-call workspace");
  require(any_not_fill(f.t_rows_bf16, k, engram_test::kFill16),
          "trace rows were not written");
  require(any_not_fill(f.t_kv_bf16, n, engram_test::kFill16),
          "trace kv was not written");
  const std::array<const std::vector<std::uint32_t>*, 12> fp32_fields = {
      &f.t_h_mean, &f.t_h_den, &f.t_h_inv, &f.t_key_mean, &f.t_key_den,
      &f.t_key_inv, &f.t_rstd, &f.t_dot_sum, &f.t_dot_rstd, &f.t_dot,
      &f.t_sqrt, &f.t_gate};
  for (const std::vector<std::uint32_t>* field : fp32_fields) {
    require(field->size() == f.h + engram_test::kPad,
            "a trace FP32 field has the wrong capacity");
    require(any_not_fill(*field, f.h, engram_test::kFill32),
            "a trace FP32 field was not written");
    require(std::all_of(field->begin(),
                        field->begin() + static_cast<std::ptrdiff_t>(f.h),
                        finite_fp32),
            "a trace FP32 field is not finite");
  }
  require(any_not_fill(f.t_merged, f.h * f.d, engram_test::kFill32),
          "trace merged was not written");
  require(std::all_of(f.t_merged.begin(),
                      f.t_merged.begin() +
                          static_cast<std::ptrdiff_t>(f.h * f.d),
                      finite_fp32),
          "trace merged is not finite");
}

void success_and_observation_contract() {
  Fixture ordinary = cheap_fixture();
  call(ordinary, false);
  require_success_shape(ordinary);

  Fixture traced = cheap_fixture();
  call(traced, true);
  require_success_shape(traced);
  require_trace_matches(traced);
  require(ordinary.out == traced.out,
          "ordinary and observed calls disagree on the formal result");

  Fixture full = cheap_fixture();
  run_full(full, true);
  require_success_shape(full);
  require(full.out == ordinary.out,
          "full-capacity descriptors changed the formal result");
  require_trace_matches(full);

  Fixture wrapper = cheap_fixture();
  auto wrapper_params = wrapper.params();
  auto wrapper_work = wrapper.workspace();
  auto wrapper_trace = wrapper.template trace<detail::EngramTrace>();
  detail::trace_engram_consume(wrapper.residual_span(), wrapper_params,
                               wrapper_work, wrapper.out_prefix(),
                               wrapper_trace, small_shape(wrapper));
  require(wrapper.out == traced.out,
          "trace_engram_consume disagrees with evaluate_engram");
  require(wrapper.full_equal(traced),
          "trace_engram_consume trace differs from evaluate_engram");

  require(!std::equal(ordinary.out.begin(),
                      ordinary.out.begin() +
                          static_cast<std::ptrdiff_t>(ordinary.h * ordinary.d),
                      ordinary.residual.begin()),
          "the gated value update did not change the residual");
}

template <class Mutate>
void rejected_unchanged(std::string_view label, bool observed, Mutate mutate) {
  Fixture f = cheap_fixture();
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto trace = f.template trace<detail::EngramTrace>();
  auto shape = small_shape(f);
  Inputs in = inputs(f);
  mutate(f, params, work, trace, shape, in);
  const Fixture before = f;
  try {
    rejects([&] {
      detail::evaluate_engram(in.residual, params, work, in.out,
                              observed ? &trace : nullptr, shape);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.full_equal(before), std::string(label) + " changed caller storage");
}

void metadata_contract() {
  for (bool observed : {false, true}) {
    rejected_unchanged("short residual", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.residual = in.residual.first(in.residual.size() - 1);
                       });
    rejected_unchanged("short hash", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.rows.hash_ids = params.rows.hash_ids.first(
                             params.rows.hash_ids.size() - 1);
                       });
    rejected_unchanged("short row codes", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.rows.w_codes = params.rows.w_codes.first(
                             params.rows.w_codes.size() - 1);
                       });
    rejected_unchanged("short row scales", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.rows.scales = params.rows.scales.first(
                             params.rows.scales.size() - 1);
                       });
    rejected_unchanged("short q", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.q_weight_bf16 = params.q_weight_bf16.first(
                             params.q_weight_bf16.size() - 1);
                       });
    rejected_unchanged("short k", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.k_weight_bf16 = params.k_weight_bf16.first(
                             params.k_weight_bf16.size() - 1);
                       });
    rejected_unchanged("short wkv codes", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.wkv.w_codes = params.wkv.w_codes.first(
                             params.wkv.w_codes.size() - 1);
                       });
    rejected_unchanged("short wkv scales", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.wkv.scale_b = params.wkv.scale_b.first(
                             params.wkv.scale_b.size() - 1);
                       });
    rejected_unchanged("wkv n too large", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.wkv.n += 32;
                       });
    rejected_unchanged("wkv k too large", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.wkv.k += 32;
                       });
    rejected_unchanged("shape d mismatch", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.d += 32;
                       });
    rejected_unchanged("shape d not multiple 32", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.d += 1;
                       });
    rejected_unchanged("shape c mismatch", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.c += 1;
                       });
    rejected_unchanged("shape j mismatch", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.j += 32;
                       });
    rejected_unchanged("shape j not multiple 32", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.j += 1;
                       });
    rejected_unchanged("shape zero d", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.d = 0;
                       });
    rejected_unchanged("shape zero c", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.c = 0;
                       });
    rejected_unchanged("shape zero j", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.j = 0;
                       });
    rejected_unchanged("shape D limit", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.d = (std::size_t{1} << 24) + 32;
                       });
    rejected_unchanged("shape count overflow", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.c = std::numeric_limits<std::size_t>::max() / 2;
                       });
    rejected_unchanged("hash negative", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.hash_ids.front() = -1;
                       });
    rejected_unchanged("hash at limit", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.hash_ids.front() = detail::kEngramTableRows;
                       });
    rejected_unchanged("row code NaN low", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.row_codes.back() = 0x7Fu;
                       });
    rejected_unchanged("row code NaN high", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.row_codes.back() = 0xFFu;
                       });
    rejected_unchanged("row scale NaN", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.row_scales.back() = 0xFFu;
                       });
    rejected_unchanged("wkv code NaN low", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.wkv_codes.back() = 0x7Fu;
                       });
    rejected_unchanged("wkv code NaN high", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.wkv_codes.back() = 0xFFu;
                       });
    rejected_unchanged("wkv scale NaN", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.wkv_scales.back() = 0xFFu;
                       });
    rejected_unchanged("nonfinite residual Inf", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.residual.back() = kInf16;
                       });
    rejected_unchanged("nonfinite residual NaN", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.residual.back() = kNan16;
                       });
    rejected_unchanged("nonfinite q", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.q_weight.back() = kNan16;
                       });
    rejected_unchanged("nonfinite k", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.k_weight.back() = kNan16;
                       });
  }
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                              &trace, small_shape(f), 1);
    });
    require(f.full_equal(before), "off-ladder budget changed storage");
  }
}

void capacity_contract() {
  using Shrink = std::function<void(attn::EngramWorkspace&)>;
  const auto shrink = [](auto& span) {
    if (!span.empty()) span = span.first(span.size() - 1);
  };
  const std::array<Shrink, 5> workspace = {
      [&](auto& w) { shrink(w.rows_bf16); },
      [&](auto& w) { shrink(w.wkv_linear.input_codes); },
      [&](auto& w) { shrink(w.wkv_linear.input_scales); },
      [&](auto& w) { shrink(w.kv_bf16); },
      [&](auto& w) { shrink(w.merged_bits); }};
  for (std::size_t index = 0; index < workspace.size(); ++index) {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    workspace[index](work);
    const Fixture before = f;
    try {
      rejects([&] {
        detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                                nullptr, small_shape(f));
      });
    } catch (const std::exception& error) {
      throw std::runtime_error("workspace capacity " + std::to_string(index) +
                               ": " + error.what());
    }
    require(f.full_equal(before), "capacity rejection changed caller storage");
  }

  using TraceShrink = std::function<void(detail::EngramTrace&)>;
  const std::array<TraceShrink, 15> traces = {
      [&](auto& t) { shrink(t.rows_bf16); },
      [&](auto& t) { shrink(t.kv_bf16); },
      [&](auto& t) { shrink(t.h_mean_bits); },
      [&](auto& t) { shrink(t.h_denominator_bits); },
      [&](auto& t) { shrink(t.h_inverse_bits); },
      [&](auto& t) { shrink(t.key_mean_bits); },
      [&](auto& t) { shrink(t.key_denominator_bits); },
      [&](auto& t) { shrink(t.key_inverse_bits); },
      [&](auto& t) { shrink(t.rstd_bits); },
      [&](auto& t) { shrink(t.dot_accumulator_bits); },
      [&](auto& t) { shrink(t.dot_rstd_bits); },
      [&](auto& t) { shrink(t.dot_bits); },
      [&](auto& t) { shrink(t.sqrt_bits); },
      [&](auto& t) { shrink(t.gate_bits); },
      [&](auto& t) { shrink(t.merged_bits); }};
  for (std::size_t index = 0; index < traces.size(); ++index) {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    traces[index](trace);
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                              &trace, small_shape(f));
    });
    require(f.full_equal(before), "trace capacity rejection changed storage");
  }

  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_engram(f.residual_span(), params, work,
                              f.out_prefix().first(f.h * f.d - 1), nullptr,
                              small_shape(f));
    });
    require(f.full_equal(before), "short residual output changed storage");
  }
}

void alias_rejection_contract() {
  using Setter = std::function<void(
      Fixture&, attn::EngramWorkspace&, detail::EngramTrace&,
      std::span<std::uint16_t>&, std::uint64_t*)>;
  constexpr std::size_t kWriteCount = 21;
  std::array<Setter, kWriteCount> setters = {
      [](auto& f, auto& w, auto&, auto&, auto* base) {
        w.rows_bf16 = {reinterpret_cast<std::uint16_t*>(base), f.c * f.j};
      },
      [](auto& f, auto& w, auto&, auto&, auto* base) {
        w.wkv_linear.input_codes = {reinterpret_cast<std::uint8_t*>(base),
                                    f.c * f.j};
      },
      [](auto& f, auto& w, auto&, auto&, auto* base) {
        w.wkv_linear.input_scales = {reinterpret_cast<std::uint8_t*>(base),
                                     (f.c * f.j) / 32};
      },
      [](auto& f, auto& w, auto&, auto&, auto* base) {
        w.kv_bf16 = {reinterpret_cast<std::uint16_t*>(base), (f.h + 1) * f.d};
      },
      [](auto& f, auto& w, auto&, auto&, auto* base) {
        w.merged_bits = {reinterpret_cast<std::uint32_t*>(base), f.h * f.d};
      },
      [](auto& f, auto&, auto&, auto& out, auto* base) {
        out = {reinterpret_cast<std::uint16_t*>(base), f.h * f.d};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.rows_bf16 = {reinterpret_cast<std::uint16_t*>(base), f.c * f.j};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.kv_bf16 = {reinterpret_cast<std::uint16_t*>(base), (f.h + 1) * f.d};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.h_mean_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.h_denominator_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.h_inverse_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.key_mean_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.key_denominator_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.key_inverse_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.rstd_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.dot_accumulator_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.dot_rstd_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.dot_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.sqrt_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.gate_bits = {reinterpret_cast<std::uint32_t*>(base), f.h};
      },
      [](auto& f, auto&, auto& t, auto&, auto* base) {
        t.merged_bits = {reinterpret_cast<std::uint32_t*>(base), f.h * f.d};
      }};

  for (std::size_t first = 0; first < kWriteCount; ++first) {
    for (std::size_t second = first + 1; second < kWriteCount; ++second) {
      Fixture f = cheap_fixture();
      auto params = f.params();
      auto work = f.workspace();
      auto trace = f.template trace<detail::EngramTrace>();
      std::span<std::uint16_t> out = f.out_prefix();
      alignas(64) std::array<std::uint64_t, 128> arena{};
      const auto arena_before = arena;
      setters[first](f, work, trace, out, arena.data());
      setters[second](f, work, trace, out, arena.data());
      const Fixture before = f;
      try {
        rejects([&] {
          detail::evaluate_engram(f.residual_span(), params, work, out, &trace,
                                  small_shape(f));
        });
      } catch (const std::exception& error) {
        throw std::runtime_error("write alias " + std::to_string(first) + "/" +
                                 std::to_string(second) + ": " + error.what());
      }
      require(f.full_equal(before), "write alias rejection changed caller storage");
      require(arena == arena_before, "write alias rejection wrote shared storage");
    }
  }

  // Workspace prefixes overlapping read-only material.
  const auto reject_read_alias =
      [](std::string_view label, auto& f, auto params, auto work, auto& trace,
         std::span<const std::uint16_t> residual, std::span<std::uint16_t> out) {
        const Fixture before = f;
        try {
          rejects([&] {
            detail::evaluate_engram(residual, params, work, out, &trace,
                                    small_shape(f));
          });
        } catch (const std::exception& error) {
          throw std::runtime_error(std::string(label) + ": " + error.what());
        }
        require(f.full_equal(before),
                std::string(label) + " changed caller storage");
      };
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    work.rows_bf16 = {const_cast<std::uint16_t*>(f.residual.data()), f.c * f.j};
    reject_read_alias("workspace/residual alias", f, params, work, trace,
                      f.residual_span(), f.out_prefix());
  }
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    work.wkv_linear.input_codes = {f.wkv_codes.data(), f.c * f.j};
    reject_read_alias("workspace/wkv code alias", f, params, work, trace,
                      f.residual_span(), f.out_prefix());
  }
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    work.wkv_linear.input_scales = {f.wkv_scales.data(), (f.c * f.j) / 32};
    reject_read_alias("workspace/wkv scale alias", f, params, work, trace,
                      f.residual_span(), f.out_prefix());
  }
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    work.wkv_linear.input_codes = {f.row_codes.data(), f.c * f.j};
    reject_read_alias("workspace/row code alias", f, params, work, trace,
                      f.residual_span(), f.out_prefix());
  }
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    auto* out = reinterpret_cast<std::uint16_t*>(f.q_weight.data());
    reject_read_alias("output/q alias", f, params, work, trace,
                      f.residual_span(), {out, f.h * f.d});
  }

  // Type-crossing aliases use one aligned arena so both spans stay valid.
  const auto arena_alias = [](std::string_view label, auto setup) {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    alignas(64) std::array<std::uint64_t, 128> arena{};
    setup(f, params, work, trace, arena);
    const Fixture before = f;
    const auto arena_before = arena;
    try {
      rejects([&] {
        detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                                &trace, small_shape(f));
      });
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(label) + ": " + error.what());
    }
    require(f.full_equal(before), std::string(label) + " changed caller storage");
    require(arena == arena_before,
            std::string(label) + " wrote shared read-only storage");
  };
  arena_alias("trace/k alias", [](auto& f, auto& params, auto&, auto& trace,
                                  auto& arena) {
    std::memcpy(arena.data(), f.k_weight.data(), f.h * f.d * sizeof(std::uint16_t));
    params.k_weight_bf16 = {
        reinterpret_cast<const std::uint16_t*>(arena.data()), f.h * f.d};
    trace.gate_bits = {reinterpret_cast<std::uint32_t*>(arena.data()), f.h};
  });
  arena_alias("trace/hash alias", [](auto& f, auto& params, auto&, auto& trace,
                                     auto& arena) {
    std::memcpy(arena.data(), f.hash_ids.data(),
                f.c * sizeof(std::int64_t));
    params.rows.hash_ids = {
        reinterpret_cast<const std::int64_t*>(arena.data()), f.c};
    trace.rows_bf16 = {reinterpret_cast<std::uint16_t*>(arena.data()),
                       f.c * f.j};
  });
  arena_alias("workspace/row scale alias",
              [](auto& f, auto& params, auto& work, auto&, auto& arena) {
    std::memcpy(arena.data(), f.row_scales.data(), f.c * (f.j / 32));
    params.rows.scales = {
        reinterpret_cast<const std::uint8_t*>(arena.data()), f.c * (f.j / 32)};
    work.merged_bits = {reinterpret_cast<std::uint32_t*>(arena.data()),
                        f.h * f.d};
  });

  // A workspace prefix in the unused tail of a complete formal span is an alias.
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    std::vector<std::uint16_t> shared(f.h * f.d + f.c * f.j, 0x3F80u);
    const auto before_shared = shared;
    work.rows_bf16 =
        std::span<std::uint16_t>(shared).subspan(f.h * f.d, f.c * f.j);
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_engram(f.residual_span(), params, work,
                              std::span<std::uint16_t>(shared), &trace,
                              small_shape(f));
    });
    require(f.full_equal(before) && shared == before_shared,
            "workspace/output-tail alias rejection changed storage");
  }
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    std::vector<std::uint16_t> shared(f.c * f.j + f.h * f.d, 0x3F80u);
    const auto before_shared = shared;
    trace.rows_bf16 =
        std::span<std::uint16_t>(shared).first(f.c * f.j + engram_test::kPad);
    work.rows_bf16 =
        std::span<std::uint16_t>(shared).subspan(f.c * f.j, f.c * f.j);
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                              &trace, small_shape(f));
    });
    require(f.full_equal(before) && shared == before_shared,
            "workspace/trace-tail alias rejection changed storage");
  }
  // Complete out and observation ranges must be disjoint.
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    std::vector<std::uint16_t> shared(f.h * f.d + f.c * f.j, 0x3F80u);
    const auto before_shared = shared;
    trace.rows_bf16 =
        std::span<std::uint16_t>(shared).subspan(f.h * f.d, f.c * f.j);
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_engram(f.residual_span(), params, work,
                              std::span<std::uint16_t>(shared), &trace,
                              small_shape(f));
    });
    require(f.full_equal(before) && shared == before_shared,
            "output/trace full-range alias rejection changed storage");
  }
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    std::vector<std::uint16_t> shared(f.c * f.j + (f.h + 1) * f.d, 0x3F80u);
    const auto before_shared = shared;
    trace.rows_bf16 =
        std::span<std::uint16_t>(shared).first(f.c * f.j + engram_test::kPad);
    trace.kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(f.c * f.j, (f.h + 1) * f.d);
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                              &trace, small_shape(f));
    });
    require(f.full_equal(before) && shared == before_shared,
            "observation/observation full-range alias rejection changed storage");
  }
}

void failure_atomicity_contract() {
  const auto run_runtime = [](Fixture& f, bool observed, bool rows) {
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                              observed ? &trace : nullptr, small_shape(f));
    });
    require(f.readonly_equal(before) && f.formal_equal(before),
            "runtime rejection changed read-only/formal storage");
    require(f.tails_intact(), "runtime rejection changed a tail");
    if (rows)
      require(any_not_fill(f.rows_bf16, f.c * f.j, engram_test::kFill16),
              "runtime row rejection did not reach the rows staging row");
    else
      require(any_not_fill(f.kv_bf16, (f.h + 1) * f.d, engram_test::kFill16),
              "runtime kv rejection did not reach the kv staging row");
  };
  for (bool observed : {false, true}) {
    {
      Fixture f = cheap_fixture();
      f.make_runtime_rows();
      run_runtime(f, observed, true);
    }
    {
      Fixture f = cheap_fixture();
      f.make_runtime_kv();
      run_runtime(f, observed, false);
    }
    {
      Fixture f = cheap_fixture();
      f.make_runtime_qk();
      run_runtime(f, observed, false);
    }
  }

  // Zero is a legal budget and exhausts the real certification after the same
  // material succeeds at the default.
  for (bool observed : {false, true}) {
    Fixture success = cheap_fixture();
    call(success, false);
    require_success_shape(success);

    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    const Fixture before = f;
    rejects_runtime([&] {
      detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                              observed ? &trace : nullptr, small_shape(f), 0);
    });
    require(f.readonly_equal(before) && f.formal_equal(before),
            "certification exhaustion changed read-only/formal storage");
    require(f.tails_intact(), "certification exhaustion changed a tail");
  }
}

void legal_storage_contract() {
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    params.rows.w_codes = {f.row_codes.data(), f.c * f.j};
    params.rows.scales = {f.row_codes.data(), f.c * (f.j / 32)};
    const Fixture before = f;
    detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                            nullptr, small_shape(f));
    require_success_shape(f);
    require(f.readonly_equal(before), "shared read-only call changed its payload");
  }
  {
    Fixture baseline = cheap_fixture();
    call(baseline, true);

    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::EngramTrace>();
    std::vector<std::uint16_t> shared(2 * f.h * f.d, engram_test::kFill16);
    std::copy(f.q_weight.begin(), f.q_weight.end(),
              shared.begin() + static_cast<std::ptrdiff_t>(f.h * f.d));
    const std::vector<std::uint16_t> q_before(
        shared.begin() + static_cast<std::ptrdiff_t>(f.h * f.d), shared.end());
    params.q_weight_bf16 =
        std::span<const std::uint16_t>(shared).subspan(f.h * f.d, f.h * f.d);
    detail::evaluate_engram(f.residual_span(), params, work,
                            std::span<std::uint16_t>(shared), &trace,
                            small_shape(f));
    require(std::equal(shared.begin(),
                       shared.begin() +
                           static_cast<std::ptrdiff_t>(f.h * f.d),
                       baseline.out.begin()),
            "formal-tail read-only call changed the committed prefix");
    require(std::equal(shared.begin() +
                           static_cast<std::ptrdiff_t>(f.h * f.d),
                       shared.end(), q_before.begin()),
            "formal output wrote its read-only tail");
    require(f.tails_intact(), "formal-tail call changed a protected trace tail");
  }
  {
    Fixture f = cheap_fixture();
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.c * f.j + (f.h + 1) * f.d, 0x3F80u);
    work.rows_bf16 = std::span<std::uint16_t>(shared).first(f.c * f.j);
    work.kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(f.c * f.j, (f.h + 1) * f.d);
    detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                            nullptr, small_shape(f));
    require(any_not_fill(f.out, f.h * f.d, engram_test::kFill16),
            "adjacent workspace call did not complete");
  }
  {
    Fixture f = cheap_fixture();
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.c * f.j + 1 + (f.h + 1) * f.d,
                                      0x3F80u);
    work.rows_bf16 = std::span<std::uint16_t>(shared).first(f.c * f.j + 1);
    work.kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(f.c * f.j, (f.h + 1) * f.d);
    detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                            nullptr, small_shape(f));
    require(any_not_fill(f.out, f.h * f.d, engram_test::kFill16),
            "tail-sharing workspace call did not complete");
  }
}

void range_contract() {
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    auto shape = small_shape(f);
    shape.d = std::size_t{1} << 62;
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                              nullptr, shape);
    });
    require(f.full_equal(before), "overflow shape changed storage");
  }
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    std::span<const std::uint16_t> residual(f.residual.data(),
                                            std::numeric_limits<std::size_t>::max());
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_engram(residual, params, work, f.out_prefix(), nullptr,
                              small_shape(f));
    });
    require(f.full_equal(before), "overflow residual span changed storage");
  }
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    std::span<std::uint16_t> out(f.out.data(),
                                 std::numeric_limits<std::size_t>::max());
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_engram(f.residual_span(), params, work, out, nullptr,
                              small_shape(f));
    });
    require(f.full_equal(before), "overflow output span changed storage");
  }
}

void preflight_contract() {
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  void* guarded = ::mmap(nullptr, static_cast<std::size_t>(page), PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  const auto* raw = static_cast<const std::uint16_t*>(guarded);
  auto* mutable_raw = static_cast<std::uint16_t*>(guarded);
  try {
    for (bool observed : {false, true}) {
      {
        Fixture f = cheap_fixture();
        auto params = f.params();
        auto work = f.workspace();
        auto trace = f.template trace<detail::EngramTrace>();
        const Fixture before = f;
        rejects([&] {
          detail::evaluate_engram({raw, f.h * f.d - 1}, params, work,
                                  f.out_prefix(),
                                  observed ? &trace : nullptr, small_shape(f));
        });
        require(f.full_equal(before),
                "short unreadable residual changed storage");
      }
      {
        Fixture f = cheap_fixture();
        auto params = f.params();
        auto work = f.workspace();
        auto trace = f.template trace<detail::EngramTrace>();
        work.rows_bf16 = {mutable_raw, f.c * f.j};
        const Fixture before = f;
        rejects([&] {
          detail::evaluate_engram({raw, f.h * f.d}, params, work,
                                  f.out_prefix(),
                                  observed ? &trace : nullptr, small_shape(f));
        });
        require(f.full_equal(before),
                "unreadable residual alias changed storage");
      }
      {
        Fixture f = cheap_fixture();
        auto params = f.params();
        auto work = f.workspace();
        auto trace = f.template trace<detail::EngramTrace>();
        work.merged_bits = work.merged_bits.first(work.merged_bits.size() - 1);
        const Fixture before = f;
        rejects([&] {
          detail::evaluate_engram({raw, f.h * f.d}, params, work,
                                  f.out_prefix(),
                                  observed ? &trace : nullptr, small_shape(f));
        });
        require(f.full_equal(before),
                "short capacity with unreadable payload changed storage");
      }
    }

    auto* near_max = reinterpret_cast<std::uint16_t*>(
        (std::numeric_limits<std::uintptr_t>::max() - 15) &
        ~std::uintptr_t{1});
    {
      Fixture f = cheap_fixture();
      auto params = f.params();
      auto work = f.workspace();
      const Fixture before = f;
      rejects([&] {
        detail::evaluate_engram(f.residual_span(), params, work,
                                {near_max, f.h * f.d}, nullptr,
                                small_shape(f));
      });
      require(f.full_equal(before), "wrapping output span changed storage");
    }
    {
      Fixture f = cheap_fixture();
      auto params = f.params();
      auto work = f.workspace();
      const Fixture before = f;
      rejects([&] {
        detail::evaluate_engram(
            {reinterpret_cast<const std::uint16_t*>(near_max), f.h * f.d},
            params, work, f.out_prefix(), nullptr, small_shape(f));
      });
      require(f.full_equal(before), "wrapping residual span changed storage");
    }
  } catch (...) {
    ::munmap(guarded, static_cast<std::size_t>(page));
    throw;
  }
  require(::munmap(guarded, static_cast<std::size_t>(page)) == 0,
          "guarded munmap failed");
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

void resource_contract() {
  allocation_positive_controls();
  Fixture ordinary = cheap_fixture();
  without_allocations([&] { call(ordinary, false); });
  require_success_shape(ordinary);
  Fixture traced = cheap_fixture();
  without_allocations([&] { call(traced, true); });
  require_success_shape(traced);
  require_trace_matches(traced);
}

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 4> kFlush = {0x0000u, 0x8000u, 0x0040u, 0x8040u};
  constexpr std::array<unsigned, 2> kSticky = {0x0000u, 0x003Fu};

  const unsigned saved = _mm_getcsr();
  Fixture base_ordinary = cheap_fixture();
  call(base_ordinary, false);
  Fixture base_traced = cheap_fixture();
  call(base_traced, true);

  Fixture reject_fixture = cheap_fixture();
  Fixture rows_fixture = cheap_fixture();
  rows_fixture.make_runtime_rows();
  Fixture kv_fixture = cheap_fixture();
  kv_fixture.make_runtime_kv();
  Fixture qk_fixture = cheap_fixture();
  qk_fixture.make_runtime_qk();
  Fixture cert_fixture = cheap_fixture();

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      for (const unsigned sticky : kSticky) {
        const unsigned setting =
            (saved & ~0xE07Fu) | 0x1F80u | rounding | flush | sticky;
        std::cout << "P0045 environment: rounding=" << std::hex << rounding
                  << " flush=" << flush << " sticky=" << sticky << std::dec
                  << '\n'
                  << std::flush;

        Fixture ordinary = cheap_fixture();
        with_csr(setting, [&] { call(ordinary, false); });
        require(ordinary.out == base_ordinary.out,
                "ordinary success depends on the floating-point environment");

        Fixture traced = cheap_fixture();
        with_csr(setting, [&] { call(traced, true); });
        require(traced.formal_equal(base_traced),
                "trace success depends on the floating-point environment");
        require(traced.workspace_equal(base_traced),
                "workspace depends on the floating-point environment");

        for (const bool observed : {false, true}) {
          reject_fixture.reset_destinations();
          auto params = reject_fixture.params();
          auto work = reject_fixture.workspace();
          auto trace = reject_fixture.template trace<detail::EngramTrace>();
          params.q_weight_bf16 = params.q_weight_bf16.first(
              params.q_weight_bf16.size() - 1);
          const Fixture before = reject_fixture;
          with_csr(setting, [&] {
            rejects([&] {
              detail::evaluate_engram(reject_fixture.residual_span(), params,
                                      work, reject_fixture.out_prefix(),
                                      observed ? &trace : nullptr,
                                      small_shape(reject_fixture));
            });
          });
          require(reject_fixture.full_equal(before),
                  "external rejection changed storage under an environment mode");
        }

        for (Fixture* fixture : {&rows_fixture, &kv_fixture, &qk_fixture}) {
          for (const bool observed : {false, true}) {
            fixture->reset_destinations();
            auto params = fixture->params();
            auto work = fixture->workspace();
            auto trace = fixture->template trace<detail::EngramTrace>();
            const Fixture before = *fixture;
            with_csr(setting, [&] {
              rejects([&] {
                detail::evaluate_engram(fixture->residual_span(), params, work,
                                        fixture->out_prefix(),
                                        observed ? &trace : nullptr,
                                        small_shape(*fixture));
              });
            });
            require(fixture->readonly_equal(before) &&
                        fixture->formal_equal(before) &&
                        fixture->tails_intact(),
                    "runtime rejection changed protected storage under an environment mode");
            require(any_not_fill(fixture->rows_bf16, fixture->c * fixture->j,
                                 engram_test::kFill16) ||
                        any_not_fill(fixture->kv_bf16,
                                     (fixture->h + 1) * fixture->d,
                                     engram_test::kFill16) ||
                        any_not_fill(fixture->merged_bits,
                                     fixture->h * fixture->d,
                                     engram_test::kFill32),
                    "runtime rejection fired before a staging row was produced");
          }
        }

        for (const bool observed : {false, true}) {
          cert_fixture.reset_destinations();
          auto cert_params = cert_fixture.params();
          auto cert_work = cert_fixture.workspace();
          auto cert_trace = cert_fixture.template trace<detail::EngramTrace>();
          const Fixture cert_before = cert_fixture;
          with_csr(setting, [&] {
            rejects_runtime([&] {
              detail::evaluate_engram(cert_fixture.residual_span(), cert_params,
                                      cert_work, cert_fixture.out_prefix(),
                                      observed ? &cert_trace : nullptr,
                                      small_shape(cert_fixture), 0);
            });
          });
          require(cert_fixture.readonly_equal(cert_before) &&
                      cert_fixture.formal_equal(cert_before) &&
                      cert_fixture.tails_intact(),
                  "certification exhaustion changed protected storage under an environment mode");
        }
      }
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

}  // namespace

namespace {
[[gnu::noinline]] void free_storage(void* pointer) noexcept { std::free(pointer); }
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

int main(int argc, char** argv) {
  std::string suite;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    if (argument.starts_with("--suite=")) suite = argument.substr(8);
    else if (argument == "--suite" && index + 1 < argc) suite = argv[++index];
    else {
      std::cerr << "engram_contract: unknown argument\n";
      return 2;
    }
  }
  if (suite.empty()) suite = "contract";
  try {
    if (suite == "contract") {
      metadata_contract();
      stage("capacity");
      capacity_contract();
      stage("alias");
      alias_rejection_contract();
      stage("failure atomicity");
      failure_atomicity_contract();
      stage("legal storage");
      legal_storage_contract();
      stage("range");
      range_contract();
      stage("preflight");
      preflight_contract();
      stage("success/observation");
      success_and_observation_contract();
      stage("resource");
      resource_contract();
    } else if (suite == "environment") {
      environment_contract();
    } else {
      std::cerr << "engram_contract: unknown suite\n";
      return 2;
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0045 contract: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
