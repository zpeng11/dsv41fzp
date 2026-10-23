// P0043 SWA sublayer metadata, storage, failure, resource and environment
// contract suite. Small private matrices keep the fixed model heads/head_dim;
// the model-sized public path is exercised once by the public consumer.

#include "df/attn/swa_sublayer.h"
#include "swa_sublayer_detail.h"
#include "swa_sublayer_fixture.h"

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

namespace {

namespace attn = df::attn;
namespace core = df::core;
namespace detail = df::attn::detail;
using swa_sublayer_test::Fixture;

constexpr std::uint16_t kInf16 = 0x7F80u;
constexpr std::uint16_t kNan16 = 0x7FC1u;
constexpr std::uint32_t kInf32 = 0x7F800000u;
constexpr std::uint32_t kNan32 = 0x7FC00001u;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0043 contract: " << name << '\n' << std::flush;
}

template <class Call>
void rejects(Call call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("expected invalid_argument: ") + error.what());
  }
  throw std::runtime_error("expected std::invalid_argument");
}

template <class Call>
void rejects_runtime(Call call) {
  try {
    call();
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error(std::string("expected runtime_error: ") + error.what());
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
          "successful SWA sublayer allocated storage");
}

detail::SwaAttentionShape small_shape(const Fixture& f) {
  return f.template shape<detail::SwaAttentionShape>();
}

Fixture cheap_fixture(std::uint32_t position = 0) {
  Fixture f(32, 32, 64, 512, 64, 1, position);
  f.make_zero_weights();
  return f;
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned saved = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
    require(_mm_getcsr() == setting, "SWA sublayer changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);
}

struct Inputs {
  std::span<const std::uint16_t> residual;
  std::span<const std::uint32_t> incoming;
  std::uint32_t position;
  std::span<const std::uint16_t> history;
  std::span<std::uint16_t> out;
  std::span<std::uint16_t> current;
};

Inputs inputs(Fixture& f) {
  return {f.residual_span(), f.incoming_span(),
          static_cast<std::uint32_t>(f.position), f.history_span(),
          f.out_prefix(), f.current_prefix()};
}

std::array<std::uint32_t, core::kMhcCopies> run(Fixture& f, bool observed,
                                               unsigned precision = 12288) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  const auto shape = small_shape(f);
  Inputs in = inputs(f);
  if (observed) {
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    return detail::evaluate_swa_sublayer(in.residual, in.incoming, in.position,
                                         in.history, params, work, in.out,
                                         in.current, &trace, shape, precision);
  }
  return detail::evaluate_swa_sublayer(in.residual, in.incoming, in.position,
                                       in.history, params, work, in.out,
                                       in.current, nullptr, shape, precision);
}

void run_full(Fixture& f, bool observed) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace_full();
  const auto shape = small_shape(f);
  Inputs in = inputs(f);
  in.out = f.out_span();
  in.current = f.current_span();
  if (observed) {
    auto trace = f.template trace_full<detail::SwaSublayerTrace>();
    detail::evaluate_swa_sublayer(in.residual, in.incoming, in.position, in.history,
                                  params, work, in.out, in.current, &trace, shape);
  } else {
    detail::evaluate_swa_sublayer(in.residual, in.incoming, in.position, in.history,
                                  params, work, in.out, in.current, nullptr, shape);
  }
}

bool all_nonfill(std::span<const std::uint16_t> values) {
  return std::none_of(values.begin(), values.end(),
                      [](std::uint16_t value) {
                        return value == swa_sublayer_test::kFill16;
                      });
}

bool finite_bf16(std::uint16_t value) { return (value & 0x7F80u) != 0x7F80u; }
bool nonfinite_bf16(std::uint16_t value) { return !finite_bf16(value); }
bool finite_fp32(std::uint32_t value) {
  return (value & 0x7FFFFFFFu) < 0x7F800000u;
}

void require_success_shape(const Fixture& f) {
  require(all_nonfill(f.out_prefix()), "formal residual prefix was not written");
  require(all_nonfill(f.current_prefix()), "formal current KV prefix was not written");
  require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(), finite_bf16),
          "successful current KV must be finite");
  require(std::all_of(f.out_prefix().begin(), f.out_prefix().end(), finite_bf16),
          "successful residual output must be finite");
  require(f.tails_intact(), "a destination or descriptor tail changed");
}

void require_trace_matches_workspace(const Fixture& f) {
  const auto same = [](const auto& left, const auto& right, std::size_t count) {
    return std::equal(left.begin(), left.begin() + static_cast<std::ptrdiff_t>(count),
                      right.begin());
  };
  require(same(f.t_collapsed_bf16, f.collapsed_bf16, f.d),
          "trace collapsed differs from the same-call workspace");
  require(same(f.t_normalized_bf16, f.normalized_bf16, f.d),
          "trace normalized differs from the same-call workspace");
  require(same(f.t_swa_hidden_bf16, f.swa_hidden_bf16, f.d),
          "trace SWA hidden differs from the same-call workspace");
  require(std::all_of(f.t_post_bits.begin(),
                      f.t_post_bits.begin() +
                          static_cast<std::ptrdiff_t>(core::kMhcCopies),
                      finite_fp32),
          "trace post is not finite FP32");
  require(std::all_of(f.t_comb_bits.begin(),
                      f.t_comb_bits.begin() +
                          static_cast<std::ptrdiff_t>(core::kMhcCopies *
                                                      core::kMhcCopies),
                      finite_fp32),
          "trace comb is not finite FP32");
}

void success_and_observation_contract() {
  for (std::uint32_t position : {0u, 1u, 65u, 127u}) {
    stage(std::string("success p=") + std::to_string(position));
    Fixture ordinary = cheap_fixture(position);
    run(ordinary, false);
    require_success_shape(ordinary);

    Fixture traced = cheap_fixture(position);
    run(traced, true);
    require_success_shape(traced);
    require(ordinary.out == traced.out &&
                ordinary.current_kv_out == traced.current_kv_out,
            "ordinary and observed calls disagree on formal results");
    require_trace_matches_workspace(traced);
    require(std::equal(traced.t_collapsed_bf16.begin(),
                       traced.t_collapsed_bf16.begin() +
                           static_cast<std::ptrdiff_t>(traced.d),
                       traced.collapsed_bf16.begin()),
            "observed collapsed is not the consumed staging row");
    require(std::equal(traced.t_normalized_bf16.begin(),
                       traced.t_normalized_bf16.begin() +
                           static_cast<std::ptrdiff_t>(traced.d),
                       traced.normalized_bf16.begin()),
            "observed normalized is not the consumed SWA input");

    Fixture full = cheap_fixture(position);
    run_full(full, true);
    require_success_shape(full);
    require(full.out == ordinary.out && full.current_kv_out == ordinary.current_kv_out,
            "full-capacity descriptors changed formal results");
    require_trace_matches_workspace(full);
  }

  // Non-default upstream pre and a distinct residual copy set at p=1.
  Fixture ordinary = Fixture(32, 32, 64, 512, 64, 1, 1);
  run(ordinary, false);
  require_success_shape(ordinary);
  Fixture initial = Fixture(32, 32, 64, 512, 64, 1, 1);
  initial.set_incoming(true);
  run(initial, false);
  require_success_shape(initial);
  require(ordinary.out != initial.out,
          "non-default pre did not reach the mHC collapse");
}

template <class Mutate>
void rejected_unchanged(std::string_view label, bool observed, Mutate mutate) {
  Fixture f(32, 32, 64, 512, 64, 1, 1);
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto trace = f.template trace<detail::SwaSublayerTrace>();
  auto shape = small_shape(f);
  Inputs in = inputs(f);
  mutate(f, params, work, trace, shape, in);
  const Fixture before = f;
  try {
    rejects([&] {
      detail::evaluate_swa_sublayer(
          in.residual, in.incoming, in.position, in.history, params, work,
          in.out, in.current, observed ? &trace : nullptr, shape);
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
    rejected_unchanged("short incoming", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.incoming = in.incoming.first(in.incoming.size() - 1);
                       });
    rejected_unchanged("short history", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.history = in.history.first(in.history.size() - 1);
                       });
    rejected_unchanged("position without history", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.position = 0;
                       });
    rejected_unchanged("position limit", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.position = core::kRopeContext;
                       });
    rejected_unchanged("hc dim", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.hc.dim += 1;
                       });
    rejected_unchanged("hc fn short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.hc.fn_bits = params.hc.fn_bits.first(
                             params.hc.fn_bits.size() - 1);
                       });
    rejected_unchanged("hc scale short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.hc.scale_bits = params.hc.scale_bits.first(2);
                       });
    rejected_unchanged("hc base short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.hc.base_bits = params.hc.base_bits.first(
                             params.hc.base_bits.size() - 1);
                       });
    rejected_unchanged("norm short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.norm_weight =
                             params.norm_weight.first(params.norm_weight.size() - 1);
                       });
    rejected_unchanged("attention input", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.attention.projection.wq_a.n += 32;
                       });
    rejected_unchanged("attention sink", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.attention.sink =
                             params.attention.sink.first(
                                 params.attention.sink.size() - 1);
                       });
    rejected_unchanged("attention wo_a payload", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.attention.output_projection.wo_a.weight_bf16 =
                             params.attention.output_projection.wo_a.weight_bf16
                                 .first(params.attention.output_projection.wo_a
                                            .weight_bf16.size() -
                                        1);
                       });
    rejected_unchanged("nonfinite residual", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.residual.back() = kInf16;
                       });
    rejected_unchanged("nonfinite incoming", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.incoming_pre.back() = kNan32;
                       });
    rejected_unchanged("nonfinite hc fn", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.fn.back() = kNan32;
                       });
    rejected_unchanged("nonfinite hc scale", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.scale.back() = kInf32;
                       });
    rejected_unchanged("nonfinite hc base", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.base.back() = kNan32;
                       });
    rejected_unchanged("nonfinite norm", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.norm_weight.back() = kNan16;
                       });
    rejected_unchanged("nonfinite history", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.history.back() = kInf16;
                       });
    rejected_unchanged("nonfinite sink", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.sink.back() = kNan32;
                       });
    rejected_unchanged("nonfinite q norm", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.q_norm_weight.back() = kNan16;
                       });
    rejected_unchanged("nonfinite kv norm", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.kv_norm_weight.back() = kNan16;
                       });
    rejected_unchanged("nonfinite wo_a", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.wo_a_weight.back() = kNan16;
                       });
    rejected_unchanged("late wo_b code", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.wo_b_codes.back() = 0x7Fu;
                       });
    rejected_unchanged("late wo_b scale", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.wo_b_scales.back() = 0xFFu;
                       });
  }
}

void capacity_contract() {
  using Shrink = std::function<void(attn::SwaSublayerWorkspace&)>;
  auto shrink = [](auto& span) {
    if (!span.empty()) span = span.first(span.size() - 1);
  };
  const std::array<Shrink, 55> shrinkers = {
      [&](auto& w) { shrink(w.pre.collapsed_bits); },
      [&](auto& w) { shrink(w.norm.normalized_bits); },
      [&](auto& w) { shrink(w.norm.weighted_bits); },
      [&](auto& w) { shrink(w.post.expanded_bits); },
      [&](auto& w) { shrink(w.post.mixed_bits); },
      [&](auto& w) { shrink(w.post.merged_bits); },
      [&](auto& w) { shrink(w.collapsed_bf16); },
      [&](auto& w) { shrink(w.normalized_bf16); },
      [&](auto& w) { shrink(w.swa_hidden_bf16); },
      [&](auto& w) { shrink(w.current_kv_bf16); },
      [&](auto& w) { shrink(w.attention.projection.q_a_linear.input_codes); },
      [&](auto& w) { shrink(w.attention.projection.q_a_linear.input_scales); },
      [&](auto& w) { shrink(w.attention.projection.q_b_linear.input_codes); },
      [&](auto& w) { shrink(w.attention.projection.q_b_linear.input_scales); },
      [&](auto& w) { shrink(w.attention.projection.kv_linear.input_codes); },
      [&](auto& w) { shrink(w.attention.projection.kv_linear.input_scales); },
      [&](auto& w) { shrink(w.attention.projection.q_norm.normalized_bits); },
      [&](auto& w) { shrink(w.attention.projection.q_norm.weighted_bits); },
      [&](auto& w) { shrink(w.attention.projection.kv_norm.normalized_bits); },
      [&](auto& w) { shrink(w.attention.projection.kv_norm.weighted_bits); },
      [&](auto& w) { shrink(w.attention.projection.q_a_bf16); },
      [&](auto& w) { shrink(w.attention.projection.qr_bf16); },
      [&](auto& w) { shrink(w.attention.projection.kv_projected_bf16); },
      [&](auto& w) { shrink(w.attention.projection.q_bf16); },
      [&](auto& w) { shrink(w.attention.projection.kv_bf16); },
      [&](auto& w) { shrink(w.attention.projected_q_bf16); },
      [&](auto& w) { shrink(w.attention.projected_kv_bf16); },
      [&](auto& w) { shrink(w.attention.forward_rope.rotated_bits); },
      [&](auto& w) { shrink(w.attention.inverse_rope.rotated_bits); },
      [&](auto& w) { shrink(w.attention.rotated_q_bf16); },
      [&](auto& w) { shrink(w.attention.rotated_kv_bf16); },
      [&](auto& w) { shrink(w.attention.kv_codes); },
      [&](auto& w) { shrink(w.attention.kv_scales); },
      [&](auto& w) { shrink(w.attention.current_kv_bf16); },
      [&](auto& w) { shrink(w.attention.window_bf16); },
      [&](auto& w) { shrink(w.attention.indices); },
      [&](auto& w) { shrink(w.attention.attention.score_bits); },
      [&](auto& w) { shrink(w.attention.attention.exp_bits); },
      [&](auto& w) { shrink(w.attention.attention.weight_bf16); },
      [&](auto& w) { shrink(w.attention.attention.max_bits); },
      [&](auto& w) { shrink(w.attention.attention.rescale_bits); },
      [&](auto& w) { shrink(w.attention.attention.block_sum_bits); },
      [&](auto& w) { shrink(w.attention.attention.running_sum_bits); },
      [&](auto& w) { shrink(w.attention.attention.numerator_bits); },
      [&](auto& w) { shrink(w.attention.attention.normalized_bits); },
      [&](auto& w) { shrink(w.attention.attention.sink_exp_bits); },
      [&](auto& w) { shrink(w.attention.attention.normalizer_bits); },
      [&](auto& w) { shrink(w.attention.attention_bf16); },
      [&](auto& w) { shrink(w.attention.inverse_bf16); },
      [&](auto& w) { shrink(w.attention.output_projection.wo_a.accumulator_bits); },
      [&](auto& w) { shrink(w.attention.output_projection.wo_a_bf16); },
      [&](auto& w) { shrink(w.attention.output_projection.wo_b.input_codes); },
      [&](auto& w) { shrink(w.attention.output_projection.wo_b.input_scales); },
      [&](auto& w) { shrink(w.attention.output_projection.result_bf16); },
      [&](auto& w) { shrink(w.attention.hidden_bf16); }};

  for (std::size_t index = 0; index < shrinkers.size(); ++index) {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    auto params = f.params();
    auto work = f.workspace();
    shrinkers[index](work);
    const Fixture before = f;
    try {
      rejects([&] {
        detail::evaluate_swa_sublayer(
            f.residual_span(), f.incoming_span(), f.position, f.history_span(),
            params, work, f.out_prefix(), f.current_prefix(), nullptr,
            small_shape(f));
      });
    } catch (const std::exception& error) {
      throw std::runtime_error("workspace capacity " + std::to_string(index) +
                               ": " + error.what());
    }
    require(f.full_equal(before), "capacity rejection changed caller storage");
  }

  for (std::size_t index = 0; index < 5; ++index) {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    switch (index) {
      case 0: shrink(trace.post_bits); break;
      case 1: shrink(trace.comb_bits); break;
      case 2: shrink(trace.collapsed_bf16); break;
      case 3: shrink(trace.normalized_bf16); break;
      default: shrink(trace.swa_hidden_bf16); break;
    }
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_sublayer(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), &trace,
          small_shape(f));
    });
    require(f.full_equal(before), "trace capacity rejection changed storage");
  }

  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_sublayer(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix().first(core::kMhcCopies * f.d - 1),
          f.current_prefix(), nullptr, small_shape(f));
    });
    require(f.full_equal(before), "short residual output changed storage");
  }
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_sublayer(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix().first(f.l - 1), nullptr,
          small_shape(f));
    });
    require(f.full_equal(before), "short current output changed storage");
  }
}

void alias_rejection_contract() {
  const auto reject_call = [](Fixture& f, attn::SwaSublayerParams params,
                              attn::SwaSublayerWorkspace work,
                              detail::SwaSublayerTrace* trace,
                              std::span<std::uint16_t> out = {},
                              std::span<std::uint16_t> current = {},
                              std::span<const std::uint16_t> residual = {},
                              std::span<const std::uint32_t> incoming = {}) {
    if (out.empty()) out = f.out_prefix();
    if (current.empty()) current = f.current_prefix();
    if (residual.empty()) residual = f.residual_span();
    if (incoming.empty()) incoming = f.incoming_span();
    rejects([&] {
      detail::evaluate_swa_sublayer(residual, incoming, f.position,
                                    f.history_span(), params, work, out, current,
                                    trace, small_shape(f));
    });
  };

  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.out.size() + f.l, 0x3F80u);
    const auto shared_before = shared;
    auto out = std::span<std::uint16_t>(shared).first(f.out.size() + f.l);
    auto current = std::span<std::uint16_t>(shared).subspan(f.out.size(), f.l);
    reject_call(f, params, work, nullptr, out, current);
    require(f.full_equal(before) && shared == shared_before,
            "output/output full-range alias rejection changed storage");
  }
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    std::vector<std::uint16_t> shared(f.out.size() + f.d, 0x3F80u);
    const auto shared_before = shared;
    trace.collapsed_bf16 = std::span<std::uint16_t>(shared).subspan(f.out.size(), f.d);
    auto out = std::span<std::uint16_t>(shared).first(f.out.size() + f.d);
    reject_call(f, params, work, &trace, out);
    require(f.full_equal(before) && shared == shared_before,
            "output/observation full-range alias rejection changed storage");
  }
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    std::vector<std::uint16_t> shared(f.l + f.d, 0x3F80u);
    const auto shared_before = shared;
    trace.normalized_bf16 = std::span<std::uint16_t>(shared).subspan(f.l, f.d);
    auto current = std::span<std::uint16_t>(shared).first(f.l + f.d);
    reject_call(f, params, work, &trace, {}, current);
    require(f.full_equal(before) && shared == shared_before,
            "output/observation current alias rejection changed storage");
  }
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.pre.collapsed_bits = work.norm.normalized_bits;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before), "workspace/workspace alias rejection changed storage");
  }
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.swa_hidden_bf16 = work.attention.hidden_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "staged hidden/nested hidden alias rejection changed storage");
  }
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.current_kv_bf16 = work.attention.current_kv_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "staged current/nested current alias rejection changed storage");
  }
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.post.expanded_bits = work.attention.attention.score_bits;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "cross-nested workspace alias rejection changed storage");
  }
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    trace.collapsed_bf16 = std::span<std::uint16_t>(
        const_cast<std::uint16_t*>(f.residual.data()), f.residual.size());
    reject_call(f, params, work, &trace);
    require(f.full_equal(before), "observation/read-only alias rejection changed storage");
  }
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.pre.collapsed_bits = std::span<std::uint32_t>(
        const_cast<std::uint32_t*>(f.fn.data()), f.d);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before), "read-only/workspace alias rejection changed storage");
  }
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto shared = f.residual;
    const auto shared_before = shared;
    reject_call(f, params, work, nullptr,
                std::span<std::uint16_t>(shared),
                {}, std::span<const std::uint16_t>(shared));
    require(f.full_equal(before) && shared == shared_before,
            "output/read-only alias rejection changed storage");
  }

  // A workspace effective prefix that lands in the unused tail of a formal
  // output span is a full-range alias.
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(core::kMhcCopies * f.d + f.d, 0x3F80u);
    const auto shared_before = shared;
    auto out = std::span<std::uint16_t>(shared);
    work.collapsed_bf16 =
        std::span<std::uint16_t>(shared).subspan(core::kMhcCopies * f.d, f.d);
    reject_call(f, params, work, nullptr, out);
    require(f.full_equal(before) && shared == shared_before,
            "workspace/formal-tail alias rejection changed storage");
  }
  // A workspace effective prefix that falls in the unused tail of a complete
  // observation span is a full-range alias.
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    std::vector<std::uint16_t> shared(2 * f.d, 0x3F80u);
    const auto shared_before = shared;
    trace.collapsed_bf16 = std::span<std::uint16_t>(shared).first(f.d + 1);
    work.normalized_bf16 = std::span<std::uint16_t>(shared).subspan(f.d, f.d);
    reject_call(f, params, work, &trace);
    require(f.full_equal(before) && shared == shared_before,
            "workspace/observation-tail alias rejection changed storage");
  }
  // Two observation effective prefixes stay disjoint while their full ranges
  // overlap in the added capacity.
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    std::vector<std::uint16_t> shared(2 * f.d, 0x3F80u);
    const auto shared_before = shared;
    trace.collapsed_bf16 = std::span<std::uint16_t>(shared).first(f.d + 1);
    trace.normalized_bf16 = std::span<std::uint16_t>(shared).subspan(f.d, f.d);
    reject_call(f, params, work, &trace);
    require(f.full_equal(before) && shared == shared_before,
            "observation/observation full-range alias rejection changed storage");
  }

  // Effective prefixes may be exactly adjacent, and workspace unused tails are
  // not write ranges. Both calls complete.
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(2 * f.d, 0x3F80u);
    work.collapsed_bf16 = std::span<std::uint16_t>(shared).first(f.d);
    work.normalized_bf16 = std::span<std::uint16_t>(shared).subspan(f.d, f.d);
    detail::evaluate_swa_sublayer(f.residual_span(), f.incoming_span(), f.position,
                                  f.history_span(), params, work, f.out_prefix(),
                                  f.current_prefix(), nullptr, small_shape(f));
    require(all_nonfill(f.out_prefix()), "adjacent workspace call did not complete");
  }
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(2 * f.d, 0x3F80u);
    work.collapsed_bf16 = std::span<std::uint16_t>(shared).first(f.d + 1);
    work.normalized_bf16 = std::span<std::uint16_t>(shared).subspan(f.d, f.d);
    detail::evaluate_swa_sublayer(f.residual_span(), f.incoming_span(), f.position,
                                  f.history_span(), params, work, f.out_prefix(),
                                  f.current_prefix(), nullptr, small_shape(f));
    require(all_nonfill(f.out_prefix()), "tail-sharing workspace call did not complete");
  }
}

void failure_atomicity_contract() {
  // Late payload rejection is a parameter rejection: no storage changes.
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    f.swa.wo_b_codes.back() = 0x7Fu;
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_sublayer(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), &trace,
          small_shape(f));
    });
    require(f.full_equal(before), "late payload rejection changed storage");
  }

  // Real collapsed row above the BF16 maximum: hc_pre delivers Inf and the
  // RMSNorm input-domain rejection fires before SWA.
  for (bool observed : {false, true}) {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    f.reset_destinations();
    f.make_collapsed_overflow();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_sublayer(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(),
          observed ? &trace : nullptr, small_shape(f));
    });
    require(f.readonly_equal(before) && f.formal_equal(before),
            "collapsed-domain failure changed read-only/formal storage");
    require(f.tails_intact(), "collapsed-domain failure changed a tail");
    require(std::any_of(f.collapsed_bf16.begin(),
                        f.collapsed_bf16.begin() +
                            static_cast<std::ptrdiff_t>(f.d),
                        nonfinite_bf16),
            "collapsed-domain failure did not reach the Inf staging row");
    require(std::all_of(f.swa_hidden_bf16.begin(),
                        f.swa_hidden_bf16.begin() +
                            static_cast<std::ptrdiff_t>(f.d),
                        [](std::uint16_t value) {
                          return value == swa_sublayer_test::kFill16;
                        }),
            "collapsed-domain failure reached SWA");
  }

  // Real output-projection overflow: SWA delivers a finite current KV and a
  // non-finite hidden; hc_post rejects it and no formal result is published.
  for (bool observed : {false, true}) {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    f.reset_destinations();
    f.make_hidden_overflow();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_sublayer(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(),
          observed ? &trace : nullptr, small_shape(f));
    });
    require(f.readonly_equal(before) && f.formal_equal(before),
            "hidden-domain failure changed read-only/formal storage");
    require(f.tails_intact(), "hidden-domain failure changed a tail");
    require(all_nonfill(f.current_work_prefix()),
            "hidden-domain failure did not reach a produced current KV row");
    require(std::any_of(f.swa_hidden_prefix().begin(),
                        f.swa_hidden_prefix().end(), nonfinite_bf16),
            "hidden-domain failure did not reach the non-finite SWA hidden row");
    require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(),
                        [](std::uint16_t value) {
                          return value == swa_sublayer_test::kFill16;
                        }),
            "current KV was published before the sublayer succeeded");
    require(std::all_of(f.out_prefix().begin(), f.out_prefix().end(),
                        [](std::uint16_t value) {
                          return value == swa_sublayer_test::kFill16;
                        }),
            "residual output was published before the sublayer succeeded");
    if (observed)
      require(std::all_of(f.t_post_bits.begin(),
                          f.t_post_bits.begin() +
                              static_cast<std::ptrdiff_t>(core::kMhcCopies),
                          [](std::uint32_t value) {
                            return value == swa_sublayer_test::kFill32;
                          }),
              "observations were published before the sublayer succeeded");
  }

  // Off-ladder precision is a metadata rejection before evaluation.
  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_sublayer(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), &trace,
          small_shape(f), 1);
    });
    require(f.full_equal(before), "off-ladder budget rejection changed storage");
  }

  // Zero is a legal budget and exhausts the real SWA certification after the
  // same material succeeds at 12288.
  {
    Fixture success(32, 32, 64, 512, 64, 1, 1);
    run(success, false, 12288);
    require_success_shape(success);

    Fixture f(32, 32, 64, 512, 64, 1, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    const Fixture before = f;
    rejects_runtime([&] {
      detail::evaluate_swa_sublayer(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), &trace,
          small_shape(f), 0);
    });
    require(f.readonly_equal(before) && f.formal_equal(before),
            "certification exhaustion changed read-only/formal storage");
    require(f.tails_intact(), "certification exhaustion changed a tail");
  }
}

void intermediate_domain_contract() {
  // Reachable normalized -> SWA seam: real RMSNorm emits a BF16 Inf from legal
  // inputs, and the SWA input-domain rejection fires before SWA writes.
  for (bool observed : {false, true}) {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    f.reset_destinations();
    f.make_normalized_overflow();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaSublayerTrace>();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_sublayer(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(),
          observed ? &trace : nullptr, small_shape(f));
    });
    require(f.readonly_equal(before) && f.formal_equal(before),
            "normalized-domain failure changed read-only/formal storage");
    require(f.tails_intact(), "normalized-domain failure changed a tail");
    require(all_nonfill(f.collapsed_prefix()),
            "normalized-domain failure skipped the collapsed staging row");
    require(std::any_of(f.normalized_prefix().begin(),
                        f.normalized_prefix().end(), nonfinite_bf16),
            "normalized-domain failure did not reach the Inf normalized row");
    require(std::all_of(f.swa_hidden_bf16.begin(),
                        f.swa_hidden_bf16.begin() +
                            static_cast<std::ptrdiff_t>(f.d),
                        [](std::uint16_t value) {
                          return value == swa_sublayer_test::kFill16;
                        }),
            "normalized-domain failure reached SWA");
    require(std::all_of(f.out_prefix().begin(), f.out_prefix().end(),
                        [](std::uint16_t value) {
                          return value == swa_sublayer_test::kFill16;
                        }),
            "normalized-domain failure published a residual output");
  }
}

void final_post_boundary_contract() {
  // Controlled component boundary: the final hc_post conversion permits BF16
  // Inf from a finite FP32 merge. The sublayer reuses this accepted entry
  // without an extra filter; this is not a full-chain reachability claim.
  constexpr std::size_t d = 32;
  std::vector<std::uint16_t> x(d, 0x7F00u);  // 2**127
  std::vector<std::uint16_t> residual(core::kMhcCopies * d, 0);
  std::vector<std::uint32_t> post(core::kMhcCopies,
                                  swa_sublayer_test::float_bits(1.998f));
  std::vector<std::uint32_t> comb(core::kMhcCopies * core::kMhcCopies, 0);
  std::vector<std::uint32_t> expanded(core::kMhcCopies * d),
      mixed(core::kMhcCopies * d), merged(core::kMhcCopies * d);
  std::vector<std::uint16_t> out(core::kMhcCopies * d);
  core::hc_post(x, residual, post, comb,
                {{expanded.data(), core::kMhcCopies * d},
                 {mixed.data(), core::kMhcCopies * d},
                 {merged.data(), core::kMhcCopies * d}},
                out);
  require(std::all_of(out.begin(), out.end(),
                      [](std::uint16_t value) { return value == kInf16; }),
          "final post must permit BF16 Inf from a finite FP32 merge");
  require(std::none_of(out.begin(), out.end(),
                       [](std::uint16_t value) { return value == kNan16; }),
          "final post produced a NaN");
}

void legal_storage_contract() {
  // Read-only payloads may share storage.
  {
    Fixture f = cheap_fixture(1);
    auto params = f.params();
    auto work = f.workspace();
    auto shared = f.history_span();
    std::vector<std::uint16_t> history(shared.begin(), shared.end());
    const auto history_before = history;
    detail::evaluate_swa_sublayer(
        std::span<const std::uint16_t>(history).first(core::kMhcCopies * f.d),
        f.incoming_span(), f.position,
        std::span<const std::uint16_t>(history), params, work,
        f.out_prefix(), f.current_prefix(), nullptr, small_shape(f));
    require(all_nonfill(f.out_prefix()), "shared read-only call did not complete");
    require(history == history_before, "shared read-only call changed its payload");
  }
  // A formal output span may carry a read-only payload in its unused tail; only
  // its effective prefix must stay separate from read-only material.
  {
    Fixture f = cheap_fixture(1);
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(core::kMhcCopies * f.d + f.d, 0x3F80u);
    const auto shared_before = shared;
    params.norm_weight =
        std::span<const std::uint16_t>(shared).subspan(core::kMhcCopies * f.d, f.d);
    detail::evaluate_swa_sublayer(
        f.residual_span(), f.incoming_span(), f.position, f.history_span(),
        params, work, std::span<std::uint16_t>(shared), f.current_prefix(),
        nullptr, small_shape(f));
    require(all_nonfill(std::span<const std::uint16_t>(shared.data(),
                                                       core::kMhcCopies * f.d)),
            "formal-tail read-only call did not complete");
    require(std::equal(shared.begin() +
                           static_cast<std::ptrdiff_t>(core::kMhcCopies * f.d),
                       shared.end(), shared_before.begin() +
                                         static_cast<std::ptrdiff_t>(
                                             core::kMhcCopies * f.d)),
            "formal output wrote its read-only tail");
  }
}

void range_contract() {
  detail::check_swa_sublayer_range(0x1000u, 0, sizeof(std::uint16_t));
  detail::check_swa_sublayer_range(0x1000u, 8, sizeof(std::uint32_t));
  rejects([] { detail::check_swa_sublayer_range(0x1000u, 1, 0); });
  rejects([] {
    detail::check_swa_sublayer_range(0, std::numeric_limits<std::size_t>::max(), 4);
  });
  rejects([] {
    detail::check_swa_sublayer_range(std::numeric_limits<std::uintptr_t>::max() - 1,
                                     2, 2);
  });

  {
    Fixture f(32, 32, 64, 512, 64, 1, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto shape = small_shape(f);
    shape.d = std::size_t{1} << 62;
    shape.d -= shape.d % 32;
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_sublayer(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), nullptr, shape);
    });
    require(f.full_equal(before), "overflow shape changed storage");
  }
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
  Fixture ordinary(32, 32, 64, 512, 64, 1, 1);
  without_allocations([&] { run(ordinary, false); });
  require_success_shape(ordinary);

  Fixture traced(32, 32, 64, 512, 64, 1, 1);
  without_allocations([&] { run(traced, true); });
  require_success_shape(traced);
}

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u, 0x6000u};
  constexpr std::array<unsigned, 4> kFlush = {0x0000u, 0x8000u, 0x0040u, 0x8040u};
  constexpr std::array<unsigned, 2> kSticky = {0x0000u, 0x003Fu};

  const unsigned saved = _mm_getcsr();
  Fixture base_ordinary(32, 32, 64, 512, 64, 1, 1);
  const auto base_ordinary_next = run(base_ordinary, false);
  Fixture base_traced(32, 32, 64, 512, 64, 1, 1);
  const auto base_traced_next = run(base_traced, true);
  Fixture reject_fixture(32, 32, 64, 512, 64, 1, 1);
  Fixture runtime_fixture(32, 32, 64, 512, 64, 1, 1);
  runtime_fixture.make_hidden_overflow();
  Fixture cert_fixture(32, 32, 64, 512, 64, 1, 1);

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      for (const unsigned sticky : kSticky) {
        const unsigned setting =
            (saved & ~0xE07Fu) | 0x1F80u | rounding | flush | sticky;
        std::cout << "P0043 environment: rounding=" << std::hex << rounding
                  << " flush=" << flush << " sticky=" << sticky << std::dec << '\n'
                  << std::flush;

        Fixture ordinary(32, 32, 64, 512, 64, 1, 1);
        std::array<std::uint32_t, core::kMhcCopies> ordinary_next{};
        with_csr(setting, [&] { ordinary_next = run(ordinary, false); });
        require(ordinary.out == base_ordinary.out &&
                    ordinary.current_kv_out == base_ordinary.current_kv_out &&
                    ordinary_next == base_ordinary_next,
                "ordinary success depends on the floating-point environment");

        Fixture traced(32, 32, 64, 512, 64, 1, 1);
        std::array<std::uint32_t, core::kMhcCopies> traced_next{};
        with_csr(setting, [&] { traced_next = run(traced, true); });
        require(traced.formal_equal(base_traced) &&
                    traced_next == base_traced_next,
                "trace success depends on the floating-point environment");

        for (const bool observed : {false, true}) {
          reject_fixture.reset_destinations();
          auto params = reject_fixture.params();
          auto work = reject_fixture.workspace();
          auto trace = reject_fixture.template trace<detail::SwaSublayerTrace>();
          params.norm_weight = params.norm_weight.first(params.norm_weight.size() - 1);
          const Fixture before = reject_fixture;
          with_csr(setting, [&] {
            rejects([&] {
              detail::evaluate_swa_sublayer(
                  reject_fixture.residual_span(), reject_fixture.incoming_span(),
                  reject_fixture.position, reject_fixture.history_span(), params,
                  work, reject_fixture.out_prefix(), reject_fixture.current_prefix(),
                  observed ? &trace : nullptr, small_shape(reject_fixture));
            });
          });
          require(reject_fixture.full_equal(before),
                  "external rejection changed storage under an environment mode");
        }

        for (const bool observed : {false, true}) {
          runtime_fixture.reset_destinations();
          auto params = runtime_fixture.params();
          auto work = runtime_fixture.workspace();
          auto trace = runtime_fixture.template trace<detail::SwaSublayerTrace>();
          const Fixture before = runtime_fixture;
          with_csr(setting, [&] {
            rejects([&] {
              detail::evaluate_swa_sublayer(
                  runtime_fixture.residual_span(), runtime_fixture.incoming_span(),
                  runtime_fixture.position, runtime_fixture.history_span(), params,
                  work, runtime_fixture.out_prefix(),
                  runtime_fixture.current_prefix(),
                  observed ? &trace : nullptr, small_shape(runtime_fixture));
            });
          });
          require(runtime_fixture.readonly_equal(before) &&
                      runtime_fixture.formal_equal(before) &&
                      runtime_fixture.tails_intact(),
                  "runtime rejection changed protected storage under an environment mode");
          require(all_nonfill(runtime_fixture.current_work_prefix()),
                  "runtime rejection fired before the current KV was produced");
          require(std::all_of(runtime_fixture.current_prefix().begin(),
                              runtime_fixture.current_prefix().end(),
                              [](std::uint16_t value) {
                                return value == swa_sublayer_test::kFill16;
                              }),
                  "runtime rejection published a current KV row");
        }

        for (const bool observed : {false, true}) {
          cert_fixture.reset_destinations();
          auto cert_params = cert_fixture.params();
          auto cert_work = cert_fixture.workspace();
          auto cert_trace =
              cert_fixture.template trace<detail::SwaSublayerTrace>();
          const Fixture cert_before = cert_fixture;
          std::array<std::uint32_t, core::kMhcCopies> cert_next{
              swa_sublayer_test::kFill32, swa_sublayer_test::kFill32,
              swa_sublayer_test::kFill32, swa_sublayer_test::kFill32};
          with_csr(setting, [&] {
            rejects_runtime([&] {
              cert_next = detail::evaluate_swa_sublayer(
                  cert_fixture.residual_span(), cert_fixture.incoming_span(),
                  cert_fixture.position, cert_fixture.history_span(),
                  cert_params, cert_work, cert_fixture.out_prefix(),
                  cert_fixture.current_prefix(), observed ? &cert_trace : nullptr,
                  small_shape(cert_fixture), 0);
            });
          });
          require(cert_fixture.readonly_equal(cert_before) &&
                      cert_fixture.formal_equal(cert_before) &&
                      cert_fixture.tails_intact(),
                  "certification exhaustion changed protected storage under an environment mode");
          require(std::all_of(cert_next.begin(), cert_next.end(),
                              [](std::uint32_t value) {
                                return value == swa_sublayer_test::kFill32;
                              }),
                  "certification exhaustion returned a next pre");
        }
      }
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

}  // namespace

namespace {
// Keep the counting delete out of inlined destructors so the compiler does not
// pair its std::free with an unrelated allocation function.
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

int main(int argc, char** argv) {
  std::string suite;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    if (argument.starts_with("--suite=")) suite = argument.substr(8);
    else if (argument == "--suite" && index + 1 < argc) suite = argv[++index];
    else {
      std::cerr << "swa_sublayer_contract: unknown argument\n";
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
      stage("intermediate domain");
      intermediate_domain_contract();
      stage("final post boundary");
      final_post_boundary_contract();
      stage("legal storage");
      legal_storage_contract();
      stage("range");
      range_contract();
      stage("success/observation");
      success_and_observation_contract();
      stage("resource");
      resource_contract();
    } else if (suite == "environment") {
      environment_contract();
    } else {
      std::cerr << "swa_sublayer_contract: unknown suite\n";
      return 2;
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0043 contract: " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0043 SWA sublayer contract suite passed: " << suite << '\n';
  return 0;
}
