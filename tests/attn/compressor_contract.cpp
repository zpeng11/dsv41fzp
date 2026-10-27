// P0049 Compressor metadata, storage, failure, range, resource and environment
// contract suite. The tiny D=4,L=3 shape performs real contracted arithmetic;
// the full public shape is covered once by the public consumer.

#include "df/attn/compressor.h"
#include "compressor_detail.h"
#include "compressor_fixture.h"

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
#include <pthread.h>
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
using compressor_test::Fixture;
using compressor_test::kFill16;
using compressor_test::kFill32;
using Shape = detail::CompressorShape;
using Trace = detail::CompressorTrace;

constexpr std::uint16_t kInf16 = 0x7F80u;
constexpr std::uint16_t kNan16 = 0x7FC1u;
constexpr std::uint32_t kInf32 = 0x7F800000u;
constexpr std::uint32_t kNan32 = 0x7FC00001u;
constexpr std::size_t kL = 3;
constexpr std::size_t kD = 4;

constexpr std::array<std::uint32_t, kL> kP0Kv = {0xC01969A0u, 0xBF989800u,
                                                 0xC053E000u};
constexpr std::array<std::uint32_t, kL> kP0Score = {0xBF989800u, 0xC053E000u,
                                                    0xC01969A0u};
constexpr std::array<std::uint32_t, kL> kP1Kv = {0xC01969A0u, 0xBF989800u,
                                                 0xC053E000u};
constexpr std::array<std::uint32_t, kL> kP1Score = {0xBF989800u, 0xC053E000u,
                                                    0xC01969A0u};
constexpr std::array<std::uint32_t, kL> kP1Pooled = {0xC01969A0u, 0xBF989800u,
                                                     0xC053E000u};
constexpr std::array<std::uint16_t, kL> kP1NormInput = {0xC019u, 0xBF99u,
                                                        0xC054u};
constexpr std::array<std::uint16_t, kL> kP1Latent = {0x3EF9u, 0xBCF9u, 0x3DADu};

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0049 contract: " << name << '\n' << std::flush;
}

template <class Call>
void rejects_invalid(Call call) {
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
          "successful Compressor consumption allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned saved = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
    require(_mm_getcsr() == setting, "Compressor changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);
}

Shape shape_of(const Fixture& f) { return f.template shape<Shape>(); }

attn::CompressorStep invoke(Fixture& f, bool observed,
                            unsigned budget = 12288,
                            Shape shape = Shape{0, 0},
                            bool full_capacity = false) {
  if (shape.dim == 0 && shape.head_dim == 0) shape = shape_of(f);
  auto params = f.params();
  auto work = full_capacity ? f.workspace_full() : f.workspace();
  auto state = f.state();
  auto next = f.next_state();
  auto trace = full_capacity ? f.trace_full<Trace>() : f.trace<Trace>();
  const unsigned before = _mm_getcsr();
  const auto result = detail::evaluate_compressor_step(
      f.input_span(), f.position, state, params, next, work,
      full_capacity ? f.latent_span() : f.latent_prefix(),
      observed ? &trace : nullptr, shape, budget);
  require(_mm_getcsr() == before, "one Compressor call changed MXCSR");
  return result;
}

bool equal(std::span<const std::uint32_t> left,
           const std::array<std::uint32_t, kL>& right) {
  return left.size() >= right.size() &&
         std::equal(right.begin(), right.end(), left.begin());
}
bool equal(std::span<const std::uint16_t> left,
           const std::array<std::uint16_t, kL>& right) {
  return left.size() >= right.size() &&
         std::equal(right.begin(), right.end(), left.begin());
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

void require_p0(const Fixture& f, const attn::CompressorStep& step) {
  require(step.next_position == 1 && !step.completed,
          "even position did not save the pending token");
  require(equal(std::span<const std::uint32_t>(f.next_kv), kP0Kv) &&
              equal(std::span<const std::uint32_t>(f.next_score), kP0Score),
          "even pending projection differs from the tiny contract");
  require(equal(std::span<const std::uint32_t>(f.kv_work), kP0Kv) &&
              equal(std::span<const std::uint32_t>(f.score_work), kP0Score),
          "even workspace projection differs from the tiny contract");
  require(all_fill(std::span<const std::uint16_t>(f.latent), kFill16),
          "even position wrote latent_out");
}

void require_p1(const Fixture& f, const attn::CompressorStep& step) {
  require(step.next_position == 2 && step.completed,
          "odd position did not complete the group");
  require(equal(std::span<const std::uint32_t>(f.next_kv), {0, 0, 0}) &&
              equal(std::span<const std::uint32_t>(f.next_score), {0, 0, 0}),
          "completed group did not clear both canonical pending rows");
  require(equal(std::span<const std::uint32_t>(f.kv_work), kP1Kv) &&
              equal(std::span<const std::uint32_t>(f.score_work), kP1Score),
          "odd workspace projection differs from the tiny contract");
  require(equal(std::span<const std::uint32_t>(f.pooled_work), kP1Pooled) &&
              equal(std::span<const std::uint16_t>(f.norm_input_work),
                    kP1NormInput),
          "pooled or BF16 landing differs from the tiny contract");
  require(equal(std::span<const std::uint16_t>(f.latent), kP1Latent),
          "latent differs from the tiny contract");
  require(f.tails_intact(), "a destination tail changed at completion");
}

void run_group(Fixture& f, bool observed, bool full_capacity = false) {
  f.reset_destinations();
  const auto p0 = invoke(f, observed, 12288, Shape{0, 0}, full_capacity);
  require_p0(f, p0);
  if (observed) {
    require(equal(std::span<const std::uint32_t>(f.t_kv), kP0Kv) &&
                equal(std::span<const std::uint32_t>(f.t_score), kP0Score),
            "even trace projections differ");
    require(all_fill(std::span<const std::uint32_t>(f.t_pooled), kFill32) &&
                all_fill(std::span<const std::uint16_t>(f.t_norm_input),
                         kFill16),
            "even trace wrote an unavailable pooling seam");
  }
  f.accept_next_state();
  f.reset_destinations();
  const auto p1 = invoke(f, observed, 12288, Shape{0, 0}, full_capacity);
  require_p1(f, p1);
  if (observed) {
    require(equal(std::span<const std::uint32_t>(f.t_kv), kP1Kv) &&
                equal(std::span<const std::uint32_t>(f.t_score), kP1Score) &&
                equal(std::span<const std::uint32_t>(f.t_pooled), kP1Pooled) &&
                equal(std::span<const std::uint16_t>(f.t_norm_input),
                      kP1NormInput),
            "odd trace differs from the same-call contract");
  }
}

void success_contract() {
  Fixture ordinary, traced;
  run_group(ordinary, false);
  run_group(traced, true);
  require(ordinary.next_kv == traced.next_kv &&
              ordinary.next_score == traced.next_score &&
              ordinary.latent == traced.latent &&
              ordinary.workspace_equal(traced),
          "ordinary and observed calls disagree");
  Fixture full = traced;
  full.reset_destinations();
  full.position = 0;
  full.set_pending(0, 0);
  run_group(full, true, true);
  require(full.formal_equal(traced), "full-capacity descriptors changed results");
}

template <class Mutate>
void rejected_unchanged(const char* label, bool observed, Mutate mutate) {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto state = f.state();
  auto next = f.next_state();
  auto trace = f.trace<Trace>();
  auto input = f.input_span();
  auto latent = f.latent_prefix();
  auto shape = shape_of(f);
  std::uint32_t position = f.position;
  mutate(f, params, work, state, next, trace, input, latent, shape, position);
  const Fixture before = f;
  try {
    rejects_invalid([&] {
      detail::evaluate_compressor_step(input, position, state, params, next,
                                       work, latent,
                                       observed ? &trace : nullptr, shape);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.full_equal(before), std::string(label) + " changed storage");
}

void metadata_contract() {
  const auto shrink16 = [](auto& span) {
    if (!span.empty()) span = span.first(span.size() - 1);
  };
  for (bool observed : {false, true}) {
    rejected_unchanged("short input", observed,
                       [&](auto&, auto&, auto&, auto&, auto&, auto&, auto& in,
                           auto&, auto&, auto&) { shrink16(in); });
    rejected_unchanged("short wkv", observed,
                       [&](auto&, auto& p, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto&) {
                         p.wkv_weight_bf16 =
                             p.wkv_weight_bf16.first(p.wkv_weight_bf16.size() - 1);
                       });
    rejected_unchanged("short wgate", observed,
                       [&](auto&, auto& p, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto&) {
                         p.wgate_weight_bf16 = p.wgate_weight_bf16.first(
                             p.wgate_weight_bf16.size() - 1);
                       });
    rejected_unchanged("short norm", observed,
                       [&](auto&, auto& p, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto&) {
                         p.norm_weight_bf16 = p.norm_weight_bf16.first(
                             p.norm_weight_bf16.size() - 1);
                       });
    rejected_unchanged("short pending kv", observed,
                       [&](auto&, auto&, auto&, auto& s, auto&, auto&, auto&,
                           auto&, auto&, auto&) {
                         s.pending_kv_bits =
                             s.pending_kv_bits.first(s.pending_kv_bits.size() - 1);
                       });
    rejected_unchanged("short next score", observed,
                       [&](auto&, auto&, auto&, auto&, auto& n, auto&, auto&,
                           auto&, auto&, auto&) {
                         n.pending_score_bits = n.pending_score_bits.first(
                             n.pending_score_bits.size() - 1);
                       });
    rejected_unchanged("long next kv", observed,
                       [&](auto& f, auto&, auto&, auto&, auto& n, auto&, auto&,
                           auto&, auto&, auto&) {
                         n.pending_kv_bits = {f.next_kv.data(), kL + 1};
                       });
    rejected_unchanged("short latent", observed,
                       [&](auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto& latent, auto&, auto&) {
                         latent = latent.first(kL - 1);
                       });
    rejected_unchanged("short kv workspace", observed,
                       [&](auto&, auto&, auto& w, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto&) {
                         w.kv_projected_bits =
                             w.kv_projected_bits.first(kL - 1);
                       });
    rejected_unchanged("short norm workspace", observed,
                       [&](auto&, auto&, auto& w, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto&) {
                         w.norm.weighted_bits =
                             w.norm.weighted_bits.first(kL - 1);
                       });
    if (observed)
      rejected_unchanged("short trace pooled", true,
                         [&](auto&, auto&, auto&, auto&, auto&, auto& t, auto&,
                             auto&, auto&, auto&) {
                           t.pooled_bits = t.pooled_bits.first(kL - 1);
                         });
    rejected_unchanged("position limit", observed,
                       [&](auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto& position) {
                         position = attn::kCompressorContext;
                       });
    rejected_unchanged("state position mismatch", observed,
                       [&](auto&, auto&, auto&, auto& s, auto&, auto&, auto&,
                           auto&, auto&, auto&) { s.next_position = 1; });
    rejected_unchanged("zero dim", observed,
                       [&](auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto& shape, auto&) { shape.dim = 0; });
    rejected_unchanged("zero head", observed,
                       [&](auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto& shape, auto&) { shape.head_dim = 0; });
    rejected_unchanged("head limit", observed,
                       [&](auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto& shape, auto&) {
                         shape.head_dim = (std::size_t{1} << 24) + 1;
                       });
    rejected_unchanged("count overflow", observed,
                       [&](auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto& shape, auto&) {
                         shape.dim = std::numeric_limits<std::size_t>::max() / 2;
                         shape.head_dim = 3;
                       });
    rejected_unchanged("nonfinite input", observed,
                       [&](auto& f, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto&) { f.input[kD - 1] = kNan16; });
    rejected_unchanged("nonfinite wgate", observed,
                       [&](auto& f, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto&) { f.wgate[kD * kL - 1] = kInf16; });
    rejected_unchanged("late nonfinite norm", observed,
                       [&](auto& f, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto&) { f.norm[kL - 1] = kNan16; });
    rejected_unchanged("nonfinite pending", observed,
                       [&](auto& f, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto&) { f.pending_kv[kL - 1] = kInf32; });
    rejected_unchanged("even pending kv", observed,
                       [&](auto& f, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto&) { f.pending_kv.front() = 1; });
    rejected_unchanged("even negative zero", observed,
                       [&](auto& f, auto&, auto&, auto&, auto&, auto&, auto&,
                           auto&, auto&, auto&) {
                         f.pending_score.front() = 0x80000000u;
                       });
  }
  {
    Fixture f;
    f.reset_destinations();
    const Fixture before = f;
    rejects_invalid([&] { invoke(f, true, 191); });
    require(f.full_equal(before), "off-ladder budget changed storage");
  }
}

void alias_contract() {
  alignas(64) std::array<std::uint64_t, 64> arena{};
  const auto arena_before = arena;
  const auto run = [&](std::string_view label, bool observed, auto setup) {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto state = f.state();
    auto next = f.next_state();
    auto trace = f.trace<Trace>();
    std::span<std::uint16_t> latent = f.latent_prefix();
    setup(f, params, work, state, next, trace, latent);
    const Fixture before = f;
    try {
      rejects_invalid([&] {
        detail::evaluate_compressor_step(
            f.input_span(), f.position, state, params, next, work, latent,
            observed ? &trace : nullptr, shape_of(f));
      });
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(label) + ": " + error.what());
    }
    require(f.full_equal(before),
            std::string(label) + " changed caller storage");
  };
  const auto base = [&] {
    return reinterpret_cast<std::uint8_t*>(arena.data());
  };
  run("next state rows", true,
      [&](auto&, auto&, auto&, auto&, auto& n, auto&, auto&) {
        n.pending_score_bits = n.pending_kv_bits;
      });
  run("next state/latent", true,
      [&](auto&, auto&, auto&, auto&, auto& n, auto&, auto& latent) {
        n.pending_kv_bits = {reinterpret_cast<std::uint32_t*>(base()), kL};
        latent = {reinterpret_cast<std::uint16_t*>(base()), kL};
      });
  run("latent/trace", true,
      [&](auto&, auto&, auto&, auto&, auto&, auto& t, auto& latent) {
        latent = {reinterpret_cast<std::uint16_t*>(base()), kL};
        t.norm_input_bf16 = {reinterpret_cast<std::uint16_t*>(base()), kL};
      });
  run("workspace pair", true,
      [&](auto&, auto&, auto& w, auto&, auto&, auto&, auto&) {
        w.score_projected_bits = {reinterpret_cast<std::uint32_t*>(base()),
                                  kL * 2};
        w.kv_projected_bits = {reinterpret_cast<std::uint32_t*>(base()), kL};
      });
  run("norm workspace pair", true,
      [&](auto&, auto&, auto& w, auto&, auto&, auto&, auto&) {
        w.norm.normalized_bits = {reinterpret_cast<std::uint32_t*>(base()),
                                  kL * 2};
        w.norm.weighted_bits = {reinterpret_cast<std::uint32_t*>(base()), kL};
      });
  run("workspace/trace tail", true,
      [&](auto&, auto&, auto& w, auto&, auto&, auto& t, auto&) {
        t.kv_projected_bits = {reinterpret_cast<std::uint32_t*>(base()),
                               kL + compressor_test::kPad};
        w.kv_projected_bits = {
            reinterpret_cast<std::uint32_t*>(base()) + kL, kL};
      });
  run("workspace/next state", true,
      [&](auto&, auto&, auto& w, auto&, auto& n, auto&, auto&) {
        n.pending_kv_bits = {reinterpret_cast<std::uint32_t*>(base()), kL};
        w.score_projected_bits = {reinterpret_cast<std::uint32_t*>(base()), kL};
      });
  run("input/workspace", true,
      [&](auto& f, auto&, auto& w, auto&, auto&, auto&, auto&) {
        w.kv_projected_bits = {
            const_cast<std::uint32_t*>(
                reinterpret_cast<const std::uint32_t*>(f.input.data())),
            kL};
      });
  run("wkv/next state", true,
      [&](auto& f, auto&, auto&, auto&, auto& n, auto&, auto&) {
        n.pending_score_bits = {
            const_cast<std::uint32_t*>(
                reinterpret_cast<const std::uint32_t*>(f.wkv.data())),
            kL};
      });
  run("pending/latent", true,
      [&](auto& f, auto&, auto&, auto&, auto&, auto&, auto& latent) {
        latent = {const_cast<std::uint16_t*>(
                      reinterpret_cast<const std::uint16_t*>(
                          f.pending_kv.data())),
                  kL};
      });

  // Read-only spans may share; exact adjacency is legal and unused workspace
  // tails may be shared.
  {
    Fixture f;
    f.reset_destinations();
    auto state = f.state();
    state.pending_score_bits = {
        const_cast<std::uint32_t*>(
            reinterpret_cast<const std::uint32_t*>(f.pending_kv.data())),
        kL};
    const auto step = detail::evaluate_compressor_step(
        f.input_span(), f.position, state, f.params(), f.next_state(),
        f.workspace(), f.latent_prefix(), nullptr, shape_of(f));
    require(step.next_position == 1, "read-only sharing was rejected");
  }
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto state = f.state();
  auto next = f.next_state();
  std::vector<std::uint32_t> shared(2 * kL, 0);
  next.pending_kv_bits = {shared.data(), kL};
  next.pending_score_bits = {shared.data() + kL, kL};
  auto work = f.workspace();
  std::vector<std::uint32_t> works(kL + compressor_test::kPad + kL, 0);
  work.kv_projected_bits = {works.data(), kL + compressor_test::kPad};
  work.score_projected_bits = {works.data() + kL, kL};
  auto trace = f.trace<Trace>();
  std::vector<std::uint16_t> shared16(2 * kL + compressor_test::kPad, 0);
  std::span<std::uint16_t> latent =
      std::span<std::uint16_t>(shared16).first(kL + compressor_test::kPad);
  trace.norm_input_bf16 =
      std::span<std::uint16_t>(shared16).subspan(kL + compressor_test::kPad, kL);
  const auto step = detail::evaluate_compressor_step(
      f.input_span(), f.position, state, params, next, work, latent, &trace,
      shape_of(f));
  require(step.next_position == 1, "adjacent legal storage did not complete");

  // A workspace prefix inside the unused tail of a complete formal range aliases.
  {
    Fixture g;
    g.reset_destinations();
    auto gparams = g.params();
    auto gstate = g.state();
    auto gnext = g.next_state();
    auto gwork = g.workspace();
    std::vector<std::uint16_t> shared(4 * kL, 0);
    auto glatent = std::span<std::uint16_t>(shared).first(kL + compressor_test::kPad);
    gwork.kv_projected_bits = {
        reinterpret_cast<std::uint32_t*>(shared.data() + 4), kL};
    const Fixture before = g;
    rejects_invalid([&] {
      detail::evaluate_compressor_step(
          g.input_span(), g.position, gstate, gparams, gnext, gwork, glatent,
          nullptr, shape_of(g));
    });
    require(g.full_equal(before) && shared == std::vector<std::uint16_t>(4 * kL, 0),
            "workspace/formal-tail alias rejection changed storage");
  }
  require(arena == arena_before,
          "alias rejection wrote shared read-only storage");
}

void runtime_contract() {
  const auto run = [](Fixture& f, bool observed, unsigned budget = 12288) {
    f.reset_destinations();
    const Fixture before = f;
    try {
      rejects_invalid([&] { invoke(f, observed, budget); });
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string("runtime: ") + error.what());
    }
    require(f.readonly_equal(before) && f.formal_equal(before),
            "runtime rejection changed read-only or formal storage");
    require(f.tails_intact(), "runtime rejection changed a tail");
    return before;
  };

  for (bool observed : {false, true}) {
    Fixture f;
    std::fill(f.input.begin(), f.input.end(), compressor_test::kMax16);
    std::fill(f.wkv.begin(), f.wkv.end(), compressor_test::kMax16);
    std::fill(f.wgate.begin(), f.wgate.end(), compressor_test::kMax16);
    run(f, observed);

    Fixture prefix;
    std::fill(prefix.input.begin(), prefix.input.end(), 0x7F00u);
    std::fill(prefix.wkv.begin(), prefix.wkv.end(), 0x3F80u);
    std::fill(prefix.wgate.begin(), prefix.wgate.end(), 0x3F80u);
    run(prefix, observed);

    Fixture score;
    score.position = 1;
    score.set_pending(0, 0xFF7FFFFFu);
    std::fill(score.input.begin(), score.input.end(), 0x7F00u);
    std::fill(score.wkv.begin(), score.wkv.end(), 0);
    for (std::size_t channel = 0; channel < kL; ++channel)
      for (std::size_t index = 0; index < kD; ++index)
        score.wgate[channel * kD + index] = index < 3 ? 0x3F00u : 0;
    run(score, observed);

    Fixture pooled;
    pooled.position = 1;
    pooled.set_pending(0x7F7FFFFFu, 0x3F800000u);
    std::fill(pooled.input.begin(), pooled.input.end(), 0);
    pooled.input[0] = 0x7F7Fu;
    std::fill(pooled.wkv.begin(), pooled.wkv.end(), 0);
    std::fill(pooled.wgate.begin(), pooled.wgate.end(), 0);
    for (std::size_t channel = 0; channel < kL; ++channel)
      pooled.wkv[channel * kD] = 0x3F80u;
    run(pooled, observed);

    Fixture rms;
    rms.position = 1;
    rms.set_pending(0x7F7F0000u, 0);
    std::fill(rms.input.begin(), rms.input.end(), 0);
    rms.input[0] = 0x7F7Fu;
    std::fill(rms.wkv.begin(), rms.wkv.end(), 0);
    std::fill(rms.wgate.begin(), rms.wgate.end(), 0);
    for (std::size_t channel = 0; channel < kL; ++channel)
      rms.wkv[channel * kD] = 0x3F80u;
    run(rms, observed);
  }

  // Zero and tail score differences need no certification budget; a nonzero
  // interior difference exhausts a zero budget.
  {
    Fixture zero;
    zero.position = 1;
    zero.set_pending(0, 0);
    zero.set_zero_projection();
    require(invoke(zero, false, 0).completed, "zero score difference needed budget");

    Fixture tail;
    tail.position = 1;
    tail.set_pending(0, 0xFF000000u);
    tail.set_zero_projection();
    require(invoke(tail, false, 0).completed, "score tail needed budget");

    for (bool observed : {false, true}) {
      Fixture interior;
      interior.position = 1;
      interior.set_pending(0, 0xBF800000u);
      interior.set_zero_projection();
      interior.reset_destinations();
      const Fixture before = interior;
      rejects_runtime([&] { invoke(interior, observed, 0); });
      require(interior.readonly_equal(before) &&
                  interior.formal_equal(before) && interior.tails_intact() &&
                  any_not_fill(interior.kv_work, kL, compressor_test::kFill32),
              "certification exhaustion changed protected storage or never evaluated");
    }
  }
}

void range_contract() {
  const auto near_max = (std::numeric_limits<std::uintptr_t>::max() - 7) &
                        ~std::uintptr_t{1};
  rejects_invalid([&] {
    detail::check_compressor_range(near_max, kD, sizeof(std::uint16_t));
  });
  rejects_invalid([&] {
    detail::check_compressor_range(
        0, std::numeric_limits<std::size_t>::max(), sizeof(std::uint32_t));
  });
  rejects_invalid([&] { detail::check_compressor_range(0, 1, 0); });
  detail::check_compressor_range(0, 0, sizeof(std::uint16_t));
  detail::check_compressor_range(reinterpret_cast<std::uintptr_t>(&kD), kL,
                                 sizeof(std::uint16_t));

}

void preflight_contract() {
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  void* guarded = ::mmap(nullptr, static_cast<std::size_t>(page), PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  const auto* raw = static_cast<const std::uint16_t*>(guarded);
  void* mutable_raw = const_cast<void*>(guarded);
  try {
    // Input, weight and latent addresses are unreadable; a later metadata
    // error must reject before reaching them.
    for (bool observed : {false, true}) {
      Fixture f;
      f.reset_destinations();
      auto work = f.workspace();
      auto state = f.state();
      auto next = f.next_state();
      next.pending_score_bits = next.pending_score_bits.first(kL - 1);
      auto trace = f.trace<Trace>();
      const Fixture before = f;
      rejects_invalid([&] {
        detail::evaluate_compressor_step(
            {raw, kD}, f.position, state,
            {.wkv_weight_bf16 = {raw, kD * kL},
             .wgate_weight_bf16 = {raw, kD * kL},
             .norm_weight_bf16 = {raw, kL}},
            next, work, {static_cast<std::uint16_t*>(mutable_raw), kL},
            observed ? &trace : nullptr, shape_of(f));
      });
      require(f.full_equal(before),
              "guarded payload changed storage before metadata rejection");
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

void* stack_probe(void* argument) {
  auto* result = static_cast<std::string*>(argument);
  try {
    Fixture f;
    run_group(f, true);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  allocation_positive_controls();
  Fixture ordinary;
  without_allocations([&] { run_group(ordinary, false); });
  Fixture traced;
  without_allocations([&] { run_group(traced, true); });

  // Representative bounded-stack probe, not a static automatic-storage proof.
  pthread_attr_t attributes;
  require(::pthread_attr_init(&attributes) == 0, "stack attributes failed");
  require(::pthread_attr_setstacksize(&attributes, 256 * 1024) == 0,
          "stack size failed");
  pthread_t thread;
  std::string error;
  const int created = ::pthread_create(&thread, &attributes, stack_probe, &error);
  require(::pthread_attr_destroy(&attributes) == 0,
          "stack attribute destroy failed");
  require(created == 0, "bounded-stack probe thread failed");
  require(::pthread_join(thread, nullptr) == 0, "bounded-stack probe join failed");
  require(error.empty(), "bounded-stack probe: " + error);
}

void requires_success(Fixture& f) {
  const auto step = invoke(f, true);
  require(step.completed, "expected a completed subnormal group");
}

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 4> kFlush = {0x0000u, 0x8000u, 0x0040u, 0x8040u};
  constexpr std::array<unsigned, 2> kSticky = {0x0000u, 0x003Fu};
  const compressor_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base_mode = (saved & ~0xE07Fu) | 0x1F80u;

  Fixture base_ordinary, base_traced;
  _mm_setcsr(base_mode);
  run_group(base_ordinary, false);
  run_group(base_traced, true);
  _mm_setcsr(saved);

  Fixture base_subnormal;
  base_subnormal.position = 1;
  base_subnormal.set_pending(0, 0xC2B40000u);  // exp(-90) is subnormal
  std::fill(base_subnormal.input.begin(), base_subnormal.input.end(), 0);
  base_subnormal.input[0] = 0x0008u;
  std::fill(base_subnormal.wkv.begin(), base_subnormal.wkv.end(), 0);
  std::fill(base_subnormal.wgate.begin(), base_subnormal.wgate.end(), 0);
  for (std::size_t channel = 0; channel < kL; ++channel)
    base_subnormal.wkv[channel * kD] = 0x3F80u;
  _mm_setcsr(base_mode);
  requires_success(base_subnormal);
  _mm_setcsr(saved);

  for (unsigned rounding : kRounding) {
    for (unsigned flush : kFlush) {
      for (unsigned sticky : kSticky) {
        const unsigned setting =
            (saved & ~0xE07Fu) | 0x1F80u | rounding | flush | sticky;
        std::cout << "P0049 environment: rounding=" << std::hex << rounding
                  << " flush=" << flush << " sticky=" << sticky << std::dec
                  << '\n' << std::flush;

        Fixture ordinary;
        with_csr(setting, [&] { run_group(ordinary, false); });
        require(ordinary.full_equal(base_ordinary),
                "ordinary success depends on the floating-point environment");
        Fixture traced;
        with_csr(setting, [&] { run_group(traced, true); });
        require(traced.full_equal(base_traced),
                "trace success depends on the floating-point environment");

        Fixture subnormal = base_subnormal;
        subnormal.reset_destinations();
        with_csr(setting, [&] { requires_success(subnormal); });
        require(subnormal.formal_equal(base_subnormal),
                "subnormal representative depends on the environment");

        for (bool observed : {false, true}) {
          Fixture reject;
          reject.reset_destinations();
          auto params = reject.params();
          params.norm_weight_bf16 = params.norm_weight_bf16.first(kL - 1);
          const Fixture before = reject;
          auto trace = reject.trace<Trace>();
          with_csr(setting, [&] {
            rejects_invalid([&] {
              detail::evaluate_compressor_step(
                  reject.input_span(), reject.position, reject.state(), params,
                  reject.next_state(), reject.workspace(), reject.latent_prefix(),
                  observed ? &trace : nullptr, shape_of(reject));
            });
          });
          require(reject.full_equal(before),
                  "parameter rejection changed storage under an environment mode");
        }

        for (bool observed : {false, true}) {
          Fixture runtime;
          runtime.position = 1;
          runtime.set_pending(0x7F7FFFFFu, 0x3F800000u);
          std::fill(runtime.input.begin(), runtime.input.end(), 0);
          runtime.input[0] = 0x7F7Fu;
          std::fill(runtime.wkv.begin(), runtime.wkv.end(), 0);
          std::fill(runtime.wgate.begin(), runtime.wgate.end(), 0);
          for (std::size_t channel = 0; channel < kL; ++channel)
            runtime.wkv[channel * kD] = 0x3F80u;
          runtime.reset_destinations();
          const Fixture before = runtime;
          with_csr(setting, [&] {
            rejects_invalid([&] { invoke(runtime, observed); });
          });
          require(runtime.readonly_equal(before) && runtime.formal_equal(before) &&
                      runtime.tails_intact(),
                  "runtime rejection changed protected storage under an environment mode");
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
void operator delete(void* pointer, std::align_val_t) noexcept { free_storage(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { free_storage(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { free_storage(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { free_storage(pointer); }

int main(int argc, char** argv) {
  std::string suite;
  if (argc == 3 && std::string_view(argv[1]) == "--suite") suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite="))
    suite = std::string_view(argv[1]).substr(8);
  else {
    std::cerr << "compressor_contract: expected --suite {contract|environment}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment") {
    std::cerr << "compressor_contract: unknown or empty suite\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      stage("success");
      success_contract();
      stage("metadata");
      metadata_contract();
      stage("alias");
      alias_contract();
      stage("runtime");
      runtime_contract();
      stage("range");
      range_contract();
      stage("preflight");
      preflight_contract();
      stage("resource");
      resource_contract();
    } else {
      environment_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0049 Compressor " << suite << ": " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0049 Compressor " << suite << " suite passed\n";
  return 0;
}
