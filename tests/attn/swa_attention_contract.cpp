// P0042 SWA composition metadata, storage, failure, resource and environment
// contract suite. Small private matrices keep the fixed model heads/head_dim;
// the model-sized path is exercised once by the public consumer.

#include "df/attn/swa_attention.h"
#include "swa_attention_detail.h"
#include "swa_attention_fixture.h"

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
using swa_attention_test::Fixture;

constexpr std::uint16_t kInf16 = 0x7F80u;
constexpr std::uint16_t kNan16 = 0x7FC1u;
constexpr std::uint32_t kNan32 = 0x7FC00001u;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0042 contract: " << name << '\n' << std::flush;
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
          "successful SWA attention allocated storage");
}

detail::SwaAttentionShape small_shape(const Fixture& f) {
  return f.template shape<detail::SwaAttentionShape>();
}

// Layout-only positive cases use the cheapest full A/L shape and zero weights;
// the separate exec drives the real non-zero numerical parity.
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
    require(_mm_getcsr() == setting, "SWA attention changed MXCSR");
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);
}

void run(Fixture& f, bool observed, unsigned precision = 12288) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  const auto shape = small_shape(f);
  if (observed) {
    auto trace = f.template trace<detail::SwaAttentionTrace>();
    detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                   params, work, f.hidden_prefix(), f.current_prefix(),
                                   &trace, shape, precision);
  } else {
    detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                   params, work, f.hidden_prefix(), f.current_prefix(),
                                   nullptr, shape, precision);
  }
}

void run_full(Fixture& f, bool observed) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace_full();
  const auto shape = small_shape(f);
  if (observed) {
    auto trace = f.template trace_full<detail::SwaAttentionTrace>();
    detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                   params, work, f.hidden_span(), f.current_span(),
                                   &trace, shape);
  } else {
    detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                   params, work, f.hidden_span(), f.current_span(),
                                   nullptr, shape);
  }
}

bool all_nonfill(std::span<const std::uint16_t> values) {
  return std::none_of(values.begin(), values.end(),
                      [](std::uint16_t value) {
                        return value == swa_attention_test::kFill16;
                      });
}

bool finite_bf16(std::uint16_t value) { return (value & 0x7F80u) != 0x7F80u; }

void require_success_shape(const Fixture& f) {
  require(all_nonfill(f.hidden_prefix()), "hidden prefix was not completely written");
  require(all_nonfill(f.current_prefix()), "current KV prefix was not completely written");
  require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(), finite_bf16),
          "successful current KV must be finite");
  require(f.tails_intact(), "a destination tail changed");
}

void require_trace_matches_workspace(const Fixture& f) {
  const auto& t = f;
  const auto same = [](const auto& left, const auto& right, std::size_t count) {
    return std::equal(left.begin(), left.begin() + static_cast<std::ptrdiff_t>(count),
                      right.begin());
  };
  require(same(t.t_projected_q_bf16, t.projected_q_bf16, t.qcount),
          "trace projected Q differs from the same-call workspace");
  require(same(t.t_projected_kv_bf16, t.projected_kv_bf16, t.l),
          "trace projected KV differs from the same-call workspace");
  require(same(t.t_rotated_q_bf16, t.rotated_q_bf16, t.qcount),
          "trace rotated Q differs from the same-call workspace");
  require(same(t.t_rotated_kv_bf16, t.rotated_kv_bf16, t.l),
          "trace rotated KV differs from the same-call workspace");
  require(same(t.t_kv_codes, t.kv_codes, t.l),
          "trace KV codes differ from the same-call workspace");
  require(same(t.t_kv_scales, t.kv_scales, t.l / 32),
          "trace KV scales differ from the same-call workspace");
  require(same(t.t_window_bf16, t.window_bf16, t.window_rows * t.l),
          "trace window differs from the same-call workspace");
  require(same(t.t_indices, t.indices, t.slots),
          "trace indices differ from the same-call workspace");
  require(same(t.t_attention_bf16, t.attention_bf16, t.qcount),
          "trace attention differs from the same-call workspace");
  require(same(t.t_inverse_bf16, t.inverse_bf16, t.qcount),
          "trace inverse differs from the same-call workspace");
  require(same(t.hidden_out, t.work_hidden_bf16, t.d),
          "hidden output differs from the work prefix");
  require(same(t.current_kv_out, t.work_current_kv_bf16, t.l),
          "current KV output differs from the work prefix");
  require(same(t.t_window_bf16, t.history, t.history.size()),
          "window does not start with the supplied history");
  require(std::equal(t.t_window_bf16.begin() +
                         static_cast<std::ptrdiff_t>((t.window_rows - 1) * t.l),
                     t.t_window_bf16.begin() +
                         static_cast<std::ptrdiff_t>(t.window_rows * t.l),
                     t.work_current_kv_bf16.begin()),
          "window last row is not the consumed current KV");
}

void require_indices(const Fixture& f) {
  std::span<const std::int32_t> selected(f.indices.data(), f.slots);
  if (f.position == 0) {
    require(selected.size() == 1 && selected[0] == 0,
            "position zero must select exactly slot zero");
  } else {
    require(selected.size() == attn::kSwaWindow,
            "windowed position must expose W slots");
    const std::size_t leading = attn::kSwaWindow - f.window_rows;
    for (std::size_t slot = 0; slot < leading; ++slot)
      require(selected[slot] == -1, "leading invalid slot must be -1");
    for (std::size_t row = 0; row < f.window_rows; ++row)
      require(selected[leading + row] == static_cast<std::int32_t>(row),
              "valid candidate order differs from the contract");
  }
  require(swa_attention_test::Fixture::tail_is(f.indices, f.slots,
                                               swa_attention_test::kFillI32),
          "production wrote the unused indices tail");
  require(swa_attention_test::Fixture::tail_is(f.t_indices, f.slots,
                                               swa_attention_test::kFillI32),
          "trace wrote the unused indices tail");
}

void success_and_observation_contract() {
  for (std::uint32_t position : {0u, 1u, 65u, 127u}) {
    std::cout << "P0042 contract: success p=" << position << '\n' << std::flush;
    Fixture ordinary = cheap_fixture(position);
    run(ordinary, false);
    require_success_shape(ordinary);

    Fixture traced = cheap_fixture(position);
    run(traced, true);
    require_success_shape(traced);
    require(ordinary.hidden_out == traced.hidden_out &&
                ordinary.current_kv_out == traced.current_kv_out,
            "ordinary and observed calls disagree on formal results");
    require_trace_matches_workspace(traced);
    require_indices(traced);
    require(traced.t_indices == traced.indices, "trace indices are not the call indices");

    Fixture full = cheap_fixture(position);
    run_full(full, true);
    require_success_shape(full);
    require(full.hidden_out == ordinary.hidden_out &&
                full.current_kv_out == ordinary.current_kv_out,
            "full-capacity descriptors changed formal results");
    require_trace_matches_workspace(full);
    require_indices(full);
  }
}

template <class Mutate>
void rejected_unchanged(std::string_view label, bool observed, Mutate mutate) {
  Fixture f;
  std::uint32_t position = f.position;
  auto params = f.params();
  auto work = f.workspace();
  auto trace = f.template trace<detail::SwaAttentionTrace>();
  auto shape = small_shape(f);
  auto input = f.input_span();
  auto history = f.history_span();
  auto hidden = f.hidden_span();
  auto current = f.current_span();
  mutate(f, params, work, trace, shape, input, history, hidden, current, position);
  const Fixture before = f;
  try {
    rejects([&] {
      detail::evaluate_swa_attention(input, position, history, params, work, hidden,
                                     current, observed ? &trace : nullptr, shape);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.full_equal(before), std::string(label) + " changed caller storage");
}

void metadata_contract() {
  for (bool observed : {false, true}) {
    rejected_unchanged("short input", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto& input, auto&, auto&,
                          auto&, auto&) { input = input.first(input.size() - 1); });
    rejected_unchanged("short sink", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&, auto&) { params.sink = params.sink.first(params.sink.size() - 1); });
    rejected_unchanged("short q norm", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&, auto&) {
                         params.projection.q_norm_weight =
                             params.projection.q_norm_weight.first(
                                 params.projection.q_norm_weight.size() - 1);
                       });
    rejected_unchanged("short kv norm", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&, auto&) {
                         params.projection.kv_norm_weight =
                             params.projection.kv_norm_weight.first(
                                 params.projection.kv_norm_weight.size() - 1);
                       });
    rejected_unchanged("position 1 without history", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto& position) { position = 1; });
    rejected_unchanged("position limit", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto& position) { position = core::kRopeContext; });
    rejected_unchanged("wq_a shape", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&, auto&) { params.projection.wq_a.n += 32; });
    rejected_unchanged("wq_b shape", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&, auto&) { params.projection.wq_b.k += 32; });
    rejected_unchanged("wkv shape", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&, auto&) { params.projection.wkv.n += 32; });
    rejected_unchanged("wo_a groups", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&, auto&) { params.output_projection.wo_a.g += 1; });
    rejected_unchanged("wo_a payload", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&, auto&) {
                         params.output_projection.wo_a.weight_bf16 =
                             params.output_projection.wo_a.weight_bf16.first(
                                 params.output_projection.wo_a.weight_bf16.size() - 1);
                       });
    rejected_unchanged("wo_b shape", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&, auto&) { params.output_projection.wo_b.n += 32; });
    rejected_unchanged("late wo_b code", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&) { f.wo_b_codes.back() = 0x7Fu; });
    rejected_unchanged("late wo_b scale", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&) { f.wo_b_scales.back() = 0xFFu; });
    rejected_unchanged("nonfinite input", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&) { f.input.back() = kInf16; });
    rejected_unchanged("nonfinite q norm", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&) { f.q_norm_weight.back() = kNan16; });
    rejected_unchanged("nonfinite kv norm", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&) { f.kv_norm_weight.back() = kInf16; });
    rejected_unchanged("nonfinite wo_a", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&) { f.wo_a_weight.back() = kNan16; });
    rejected_unchanged("nonfinite sink", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto&) { f.sink.back() = kNan32; });
    rejected_unchanged("heads above model", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, auto&, auto&, auto&,
                          auto&, auto&) { shape.heads = attn::kAttentionHeads - 1; });
    rejected_unchanged("head dim above model", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, auto&, auto&, auto&,
                          auto&, auto&) { shape.head_dim = attn::kAttentionHeadDim - 1; });
    rejected_unchanged("hidden not a multiple", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, auto&, auto&, auto&,
                          auto&, auto&) { shape.d += 1; });
    rejected_unchanged("rank not a multiple", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, auto&, auto&, auto&,
                          auto&, auto&) { shape.q_rank += 1; });
    rejected_unchanged("group mismatch", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, auto&, auto&, auto&,
                          auto&, auto&) { shape.groups = 2; });
    rejected_unchanged("middle not a multiple", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, auto&, auto&, auto&,
                          auto&, auto&) { shape.o_rank += 1; });
  }

  // Position/history relation in the other direction.
  {
    Fixture f(32, 32, 64, 512, 1, 32, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), 0, f.history_span(), params, work,
                                     f.hidden_prefix(), f.current_prefix(), nullptr,
                                     small_shape(f));
    });
    require(f.full_equal(before), "history/position mismatch changed storage");
  }
}

void history_content_contract() {
  for (bool observed : {false, true}) {
    for (std::uint16_t bad : {kInf16, kNan16}) {
      Fixture f(32, 32, 64, 512, 1, 32, 1);
      f.history.back() = bad;
      auto params = f.params();
      auto work = f.workspace();
      auto trace = f.trace<detail::SwaAttentionTrace>();
      const Fixture before = f;
      rejects([&] {
        detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                       params, work, f.hidden_prefix(),
                                       f.current_prefix(), observed ? &trace : nullptr,
                                       small_shape(f));
      });
      require(f.full_equal(before),
              "nonfinite history precheck changed caller storage");
    }
  }
}

void capacity_contract() {
  using Shrink = std::function<void(attn::SwaAttentionWorkspace&)>;
  auto shrink = [](auto& span) {
    if (!span.empty()) span = span.first(span.size() - 1);
  };
  const std::array<Shrink, 45> shrinkers = {
      [&](auto& w) { shrink(w.projection.q_a_linear.input_codes); },
      [&](auto& w) { shrink(w.projection.q_a_linear.input_scales); },
      [&](auto& w) { shrink(w.projection.q_b_linear.input_codes); },
      [&](auto& w) { shrink(w.projection.q_b_linear.input_scales); },
      [&](auto& w) { shrink(w.projection.kv_linear.input_codes); },
      [&](auto& w) { shrink(w.projection.kv_linear.input_scales); },
      [&](auto& w) { shrink(w.projection.q_norm.normalized_bits); },
      [&](auto& w) { shrink(w.projection.q_norm.weighted_bits); },
      [&](auto& w) { shrink(w.projection.kv_norm.normalized_bits); },
      [&](auto& w) { shrink(w.projection.kv_norm.weighted_bits); },
      [&](auto& w) { shrink(w.projection.q_a_bf16); },
      [&](auto& w) { shrink(w.projection.qr_bf16); },
      [&](auto& w) { shrink(w.projection.kv_projected_bf16); },
      [&](auto& w) { shrink(w.projection.q_bf16); },
      [&](auto& w) { shrink(w.projection.kv_bf16); },
      [&](auto& w) { shrink(w.projected_q_bf16); },
      [&](auto& w) { shrink(w.projected_kv_bf16); },
      [&](auto& w) { shrink(w.forward_rope.rotated_bits); },
      [&](auto& w) { shrink(w.inverse_rope.rotated_bits); },
      [&](auto& w) { shrink(w.rotated_q_bf16); },
      [&](auto& w) { shrink(w.rotated_kv_bf16); },
      [&](auto& w) { shrink(w.kv_codes); },
      [&](auto& w) { shrink(w.kv_scales); },
      [&](auto& w) { shrink(w.current_kv_bf16); },
      [&](auto& w) { shrink(w.window_bf16); },
      [&](auto& w) { shrink(w.indices); },
      [&](auto& w) { shrink(w.attention.score_bits); },
      [&](auto& w) { shrink(w.attention.exp_bits); },
      [&](auto& w) { shrink(w.attention.weight_bf16); },
      [&](auto& w) { shrink(w.attention.max_bits); },
      [&](auto& w) { shrink(w.attention.rescale_bits); },
      [&](auto& w) { shrink(w.attention.block_sum_bits); },
      [&](auto& w) { shrink(w.attention.running_sum_bits); },
      [&](auto& w) { shrink(w.attention.numerator_bits); },
      [&](auto& w) { shrink(w.attention.normalized_bits); },
      [&](auto& w) { shrink(w.attention.sink_exp_bits); },
      [&](auto& w) { shrink(w.attention.normalizer_bits); },
      [&](auto& w) { shrink(w.attention_bf16); },
      [&](auto& w) { shrink(w.inverse_bf16); },
      [&](auto& w) { shrink(w.output_projection.wo_a.accumulator_bits); },
      [&](auto& w) { shrink(w.output_projection.wo_a_bf16); },
      [&](auto& w) { shrink(w.output_projection.wo_b.input_codes); },
      [&](auto& w) { shrink(w.output_projection.wo_b.input_scales); },
      [&](auto& w) { shrink(w.output_projection.result_bf16); },
      [&](auto& w) { shrink(w.hidden_bf16); }};

  for (std::size_t index = 0; index < shrinkers.size(); ++index) {
    Fixture f;
    auto params = f.params();
    auto work = f.workspace();
    shrinkers[index](work);
    const Fixture before = f;
    try {
      rejects([&] {
        detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                       params, work, f.hidden_prefix(),
                                       f.current_prefix(), nullptr, small_shape(f));
      });
    } catch (const std::exception& error) {
      throw std::runtime_error("workspace capacity " + std::to_string(index) + ": " +
                               error.what());
    }
    require(f.full_equal(before), "capacity rejection changed caller storage");
  }

  const std::array<std::function<void(detail::SwaAttentionTrace&)>, 10> trace_shrinkers = {
      [&](auto& t) { shrink(t.projected_q_bf16); },
      [&](auto& t) { shrink(t.projected_kv_bf16); },
      [&](auto& t) { shrink(t.rotated_q_bf16); },
      [&](auto& t) { shrink(t.rotated_kv_bf16); },
      [&](auto& t) { shrink(t.kv_codes); },
      [&](auto& t) { shrink(t.kv_scales); },
      [&](auto& t) { shrink(t.window_bf16); },
      [&](auto& t) { shrink(t.indices); },
      [&](auto& t) { shrink(t.attention_bf16); },
      [&](auto& t) { shrink(t.inverse_bf16); }};
  for (std::size_t index = 0; index < trace_shrinkers.size(); ++index) {
    Fixture f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    trace_shrinkers[index](trace);
    const Fixture before = f;
    try {
      rejects([&] {
        detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                       params, work, f.hidden_prefix(),
                                       f.current_prefix(), &trace, small_shape(f));
      });
    } catch (const std::exception& error) {
      throw std::runtime_error("trace capacity " + std::to_string(index) + ": " +
                               error.what());
    }
    require(f.full_equal(before), "trace capacity rejection changed caller storage");
  }

  {
    Fixture f;
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix().first(f.d - 1),
                                     f.current_prefix(), nullptr, small_shape(f));
    });
    require(f.full_equal(before), "short hidden output changed storage");
  }
  {
    Fixture f;
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix().first(f.l - 1), nullptr,
                                     small_shape(f));
    });
    require(f.full_equal(before), "short current output changed storage");
  }
}

void alias_rejection_contract() {
  // Two write prefixes in different components.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.rotated_q_bf16 = work.projected_q_bf16;
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix(), nullptr, small_shape(f));
    });
    require(f.full_equal(before), "write/write alias rejection changed storage");
  }
  // Result versus result.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.qcount + swa_attention_test::kPad,
                                      swa_attention_test::kFill16);
    const auto shared_before = shared;
    rejects([&] {
      detail::evaluate_swa_attention(
          f.input_span(), f.position, f.history_span(), params, work,
          std::span<std::uint16_t>(shared).first(f.d),
          std::span<std::uint16_t>(shared).first(f.l), nullptr, small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "result/result alias rejection changed storage");
  }
  // Result versus observation.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    std::vector<std::uint16_t> shared(f.qcount + swa_attention_test::kPad,
                                      swa_attention_test::kFill16);
    const auto shared_before = shared;
    trace.projected_q_bf16 = shared;
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work,
                                     std::span<std::uint16_t>(shared).first(f.d),
                                     f.current_prefix(), &trace, small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "result/observation alias rejection changed storage");
  }
  // Observation versus workspace.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    trace.projected_q_bf16 = work.projected_q_bf16;
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix(), &trace, small_shape(f));
    });
    require(f.full_equal(before),
            "observation/workspace alias rejection changed storage");
  }
  // Observation full ranges are pairwise disjoint, including unused tails.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    std::vector<std::uint16_t> shared(f.qcount + swa_attention_test::kPad,
                                      swa_attention_test::kFill16);
    const auto shared_before = shared;
    trace.projected_q_bf16 = shared;
    trace.rotated_q_bf16 = std::span<std::uint16_t>(shared).first(f.qcount + 1);
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix(), &trace, small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "observation/observation alias rejection changed storage");
  }
  // Read-only payload versus a workspace write.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.qcount);
    for (std::size_t index = 0; index < shared.size(); ++index)
      shared[index] = f.input[index % f.input.size()];
    const auto shared_before = shared;
    work.projected_q_bf16 = shared;
    rejects([&] {
      detail::evaluate_swa_attention(std::span<const std::uint16_t>(shared).first(f.d),
                                     f.position, f.history_span(), params, work,
                                     f.hidden_prefix(), f.current_prefix(), nullptr,
                                     small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "read-only/workspace alias rejection changed storage");
  }
  // Read-only sink versus an attention workspace write.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint32_t> shared(f.heads * f.slots);
    for (std::size_t index = 0; index < shared.size(); ++index)
      shared[index] = f.sink[index % f.sink.size()];
    const auto shared_before = shared;
    work.attention.score_bits = shared;
    rejects([&] {
      detail::evaluate_swa_attention(
          f.input_span(), f.position, f.history_span(),
          {params.projection, params.output_projection,
           std::span<const std::uint32_t>(shared).first(f.heads)},
          work, f.hidden_prefix(), f.current_prefix(), nullptr, small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "sink/workspace alias rejection changed storage");
  }
  // Real effective prefixes disjoint, but the complete output spans overlap in
  // the unused tail.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    const std::size_t output_size = f.d + f.l;
    std::vector<std::uint16_t> shared(output_size, swa_attention_test::kFill16);
    const auto shared_before = shared;
    work.projected_kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(f.d, f.l);
    rejects([&] {
      detail::evaluate_swa_attention(
          f.input_span(), f.position, f.history_span(), params, work,
          std::span<std::uint16_t>(shared).first(output_size), f.current_prefix(),
          nullptr, small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "output-tail alias rejection changed storage");
  }
  // Real effective prefixes disjoint, but the complete observation spans
  // overlap in the unused tail.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    std::vector<std::uint16_t> shared(f.qcount + f.l,
                                      swa_attention_test::kFill16);
    const auto shared_before = shared;
    trace.projected_q_bf16 = shared;
    work.projected_kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(f.qcount, f.l);
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix(), &trace, small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "observation-tail alias rejection changed storage");
  }
  // Formal output full ranges overlap while both effective prefixes stay
  // disjoint (real uint16 storage, no fabricated spans).
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.d + f.l, swa_attention_test::kFill16);
    const auto shared_before = shared;
    rejects([&] {
      detail::evaluate_swa_attention(
          f.input_span(), f.position, f.history_span(), params, work,
          std::span<std::uint16_t>(shared).first(f.d + f.l),
          std::span<std::uint16_t>(shared).subspan(f.d, f.l), nullptr,
          small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "output/output full-range alias rejection changed storage");
  }
  // Formal output and observation full ranges overlap while effective prefixes
  // stay disjoint.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    std::vector<std::uint16_t> shared(f.d + f.qcount,
                                      swa_attention_test::kFill16);
    const auto shared_before = shared;
    trace.projected_q_bf16 =
        std::span<std::uint16_t>(shared).subspan(f.d, f.qcount);
    rejects([&] {
      detail::evaluate_swa_attention(
          f.input_span(), f.position, f.history_span(), params, work,
          std::span<std::uint16_t>(shared).first(f.d + f.qcount),
          f.current_prefix(), &trace, small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "output/observation full-range alias rejection changed storage");
  }
  // Two observations overlap in their full ranges while their prefixes stay
  // disjoint.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    std::vector<std::uint16_t> shared(2 * f.qcount,
                                      swa_attention_test::kFill16);
    const auto shared_before = shared;
    trace.projected_q_bf16 =
        std::span<std::uint16_t>(shared).first(f.qcount + 1);
    trace.rotated_q_bf16 =
        std::span<std::uint16_t>(shared).subspan(f.qcount, f.qcount);
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix(), &trace, small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "observation/observation full-range alias rejection changed storage");
  }
  // Formal output effective prefix overlaps a read-only payload.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared = f.input;
    const auto shared_before = shared;
    rejects([&] {
      detail::evaluate_swa_attention(
          std::span<const std::uint16_t>(shared), f.position, f.history_span(),
          params, work, std::span<std::uint16_t>(shared), f.current_prefix(),
          nullptr, small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "output/read-only prefix alias rejection changed storage");
  }
  // Observation effective prefix overlaps a read-only payload.
  {
    Fixture f;
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    std::vector<std::uint16_t> shared(f.qcount, 0x3F80u);
    const auto shared_before = shared;
    trace.projected_q_bf16 = shared;
    rejects([&] {
      detail::evaluate_swa_attention(
          std::span<const std::uint16_t>(shared).first(f.d), f.position,
          f.history_span(), params, work, f.hidden_prefix(), f.current_prefix(),
          &trace, small_shape(f));
    });
    require(f.full_equal(before) && shared == shared_before,
            "observation/read-only prefix alias rejection changed storage");
  }
  // Unused descriptor capacity is not a write range: nested effective prefixes
  // may share it.
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint8_t> shared(f.d + f.d / 32,
                                     swa_attention_test::kFill8);
    work.projection.q_a_linear.input_codes =
        std::span<std::uint8_t>(shared).first(f.d + 1);
    work.projection.q_a_linear.input_scales =
        std::span<std::uint8_t>(shared).subspan(f.d, f.d / 32);
    detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                   params, work, f.hidden_prefix(),
                                   f.current_prefix(), nullptr, small_shape(f));
    require(all_nonfill(f.hidden_prefix()), "nested tail-sharing call did not complete");
  }
  // Disjoint top-level effective prefixes may share unused descriptor capacity.
  {
    Fixture f = cheap_fixture();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(2 * f.qcount, swa_attention_test::kFill16);
    work.projected_q_bf16 =
        std::span<std::uint16_t>(shared).first(f.qcount + 8);
    work.attention_bf16 =
        std::span<std::uint16_t>(shared).subspan(f.qcount, f.qcount);
    detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                   params, work, f.hidden_prefix(),
                                   f.current_prefix(), nullptr, small_shape(f));
    require(all_nonfill(f.hidden_prefix()), "top-level tail-sharing call did not complete");
  }
}

void failure_atomicity_contract() {
  // A late payload failure is a parameter rejection: no storage changes.
  {
    Fixture f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    f.wo_b_codes.back() = 0x7Fu;
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix(), &trace, small_shape(f));
    });
    require(f.full_equal(before), "late payload rejection changed storage");
  }
  // Successful baseline for the real write-back path. Changing only the first
  // KV norm weight then reaches finite rotated KV, an Inf current row and the
  // sparse finite-input rejection.
  for (bool observed : {false, true}) {
    Fixture baseline = cheap_fixture();
    baseline.make_writeback_materials();
    run(baseline, observed);
    require_success_shape(baseline);

    Fixture f = cheap_fixture();
    f.make_writeback_overflow();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix(), observed ? &trace : nullptr,
                                     small_shape(f));
    });
    require(f.readonly_equal(before) && f.formal_equal(before),
            "runtime write-back failure changed read-only/formal storage");
    require(f.tails_intact(), "runtime write-back failure changed a tail");
    require(std::all_of(f.rotated_kv_bf16.begin(),
                        f.rotated_kv_bf16.begin() + static_cast<std::ptrdiff_t>(f.l),
                        finite_bf16),
            "runtime failure did not stop after a finite rotated KV row");
    require(std::any_of(f.work_current_kv_bf16.begin(),
                        f.work_current_kv_bf16.begin() + static_cast<std::ptrdiff_t>(f.l),
                        [](std::uint16_t value) { return !finite_bf16(value); }),
            "runtime failure did not reach the Inf current KV row");
  }
  // Off-ladder precision is metadata rejection before any evaluation.
  {
    Fixture f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix(), &trace, small_shape(f), 1);
    });
    require(f.full_equal(before), "off-ladder budget rejection changed storage");
  }
  // Zero is a legal budget and exhausts during the real exponential
  // certification, after the same material succeeds at 12288.
  {
    Fixture success = cheap_fixture();
    run(success, false, 12288);
    require_success_shape(success);

    Fixture f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.trace<detail::SwaAttentionTrace>();
    const Fixture before = f;
    rejects_runtime([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix(), &trace, small_shape(f), 0);
    });
    require(f.readonly_equal(before) && f.formal_equal(before),
            "budget exhaustion changed read-only/formal storage");
    require(f.tails_intact(), "budget exhaustion changed a tail");
  }
}

void overflow_contract() {
  detail::check_swa_attention_range(0x1000u, 0, sizeof(std::uint16_t));
  detail::check_swa_attention_range(0x1000u, 8, sizeof(std::uint32_t));
  rejects([] { detail::check_swa_attention_range(0x1000u, 1, 0); });
  rejects([] {
    detail::check_swa_attention_range(0, std::numeric_limits<std::size_t>::max(), 4);
  });
  rejects([] {
    detail::check_swa_attention_range(std::numeric_limits<std::uintptr_t>::max() - 1,
                                      2, 2);
  });

  // Huge declared shapes are rejected without fabricating spans.
  {
    Fixture f;
    auto params = f.params();
    auto work = f.workspace();
    auto shape = small_shape(f);
    shape.d = std::size_t{1} << 62;
    shape.d -= shape.d % 32;
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix(), nullptr, shape);
    });
    require(f.full_equal(before), "overflow shape changed storage");
  }
  {
    Fixture f;
    auto params = f.params();
    auto work = f.workspace();
    auto shape = small_shape(f);
    shape.q_rank = std::size_t{1} << 62;
    shape.q_rank -= shape.q_rank % 32;
    rejects([&] {
      detail::evaluate_swa_attention(f.input_span(), f.position, f.history_span(),
                                     params, work, f.hidden_prefix(),
                                     f.current_prefix(), nullptr, shape);
    });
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
  Fixture ordinary = cheap_fixture();
  without_allocations([&] { run(ordinary, false); });
  require_success_shape(ordinary);

  Fixture traced = cheap_fixture();
  without_allocations([&] { run(traced, true); });
  require_success_shape(traced);
}

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u, 0x6000u};
  constexpr std::array<unsigned, 4> kFlush = {0x0000u, 0x8000u, 0x0040u, 0x8040u};
  constexpr std::array<unsigned, 2> kSticky = {0x0000u, 0x003Fu};

  const unsigned saved = _mm_getcsr();
  Fixture base_ordinary = cheap_fixture();
  run(base_ordinary, false);
  Fixture base_traced = cheap_fixture();
  run(base_traced, true);

  Fixture reject_fixture = cheap_fixture();
  Fixture runtime_fixture = cheap_fixture();
  runtime_fixture.make_writeback_overflow();
  Fixture cert_fixture = cheap_fixture();

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      for (const unsigned sticky : kSticky) {
        const unsigned setting =
            (saved & ~0xE07Fu) | 0x1F80u | rounding | flush | sticky;
        std::cout << "P0042 environment: rounding=" << std::hex << rounding
                  << " flush=" << flush << " sticky=" << sticky << std::dec << '\n'
                  << std::flush;

        // Ordinary success.
        Fixture ordinary = cheap_fixture();
        with_csr(setting, [&] { run(ordinary, false); });
        require(ordinary.hidden_out == base_ordinary.hidden_out &&
                    ordinary.current_kv_out == base_ordinary.current_kv_out,
                "ordinary success depends on the floating-point environment");

        // Observed success, including every trace field.
        Fixture traced = cheap_fixture();
        with_csr(setting, [&] { run(traced, true); });
        require(traced.formal_equal(base_traced),
                "trace success depends on the floating-point environment");

        // External rejection in both ordinary and observed forms.
        for (const bool observed : {false, true}) {
          reject_fixture.reset_destinations();
          auto reject_params = reject_fixture.params();
          auto reject_work = reject_fixture.workspace();
          auto reject_trace = reject_fixture.trace<detail::SwaAttentionTrace>();
          reject_params.sink =
              reject_params.sink.first(reject_params.sink.size() - 1);
          const Fixture reject_before = reject_fixture;
          with_csr(setting, [&] {
            rejects([&] {
              detail::evaluate_swa_attention(
                  reject_fixture.input_span(), reject_fixture.position,
                  reject_fixture.history_span(), reject_params, reject_work,
                  reject_fixture.hidden_prefix(), reject_fixture.current_prefix(),
                  observed ? &reject_trace : nullptr, small_shape(reject_fixture));
            });
          });
          require(reject_fixture.full_equal(reject_before),
                  "external rejection changed storage under an environment mode");
        }

        // Runtime rejection in both ordinary and observed forms.
        for (const bool observed : {false, true}) {
          runtime_fixture.reset_destinations();
          auto runtime_params = runtime_fixture.params();
          auto runtime_work = runtime_fixture.workspace();
          auto runtime_trace =
              runtime_fixture.trace<detail::SwaAttentionTrace>();
          const Fixture runtime_before = runtime_fixture;
          with_csr(setting, [&] {
            rejects([&] {
              detail::evaluate_swa_attention(
                  runtime_fixture.input_span(), runtime_fixture.position,
                  runtime_fixture.history_span(), runtime_params, runtime_work,
                  runtime_fixture.hidden_prefix(), runtime_fixture.current_prefix(),
                  observed ? &runtime_trace : nullptr, small_shape(runtime_fixture));
            });
          });
          require(runtime_fixture.readonly_equal(runtime_before) &&
                      runtime_fixture.formal_equal(runtime_before) &&
                      runtime_fixture.tails_intact(),
                  "runtime rejection changed protected storage under an environment mode");
          require(std::all_of(
                      runtime_fixture.rotated_kv_bf16.begin(),
                      runtime_fixture.rotated_kv_bf16.begin() +
                          static_cast<std::ptrdiff_t>(runtime_fixture.l),
                      finite_bf16),
                  "runtime rejection fired before a finite rotated KV row");
          require(std::any_of(
                      runtime_fixture.work_current_kv_bf16.begin(),
                      runtime_fixture.work_current_kv_bf16.begin() +
                          static_cast<std::ptrdiff_t>(runtime_fixture.l),
                      [](std::uint16_t value) { return !finite_bf16(value); }),
                  "runtime rejection fired before the Inf current KV row");
        }

        // Legal zero budget exhaustion in both ordinary and observed forms.
        for (const bool observed : {false, true}) {
          cert_fixture.reset_destinations();
          auto cert_params = cert_fixture.params();
          auto cert_work = cert_fixture.workspace();
          auto cert_trace = cert_fixture.trace<detail::SwaAttentionTrace>();
          const Fixture cert_before = cert_fixture;
          with_csr(setting, [&] {
            rejects_runtime([&] {
              detail::evaluate_swa_attention(
                  cert_fixture.input_span(), cert_fixture.position,
                  cert_fixture.history_span(), cert_params, cert_work,
                  cert_fixture.hidden_prefix(), cert_fixture.current_prefix(),
                  observed ? &cert_trace : nullptr, small_shape(cert_fixture), 0);
            });
          });
          require(cert_fixture.readonly_equal(cert_before) &&
                      cert_fixture.formal_equal(cert_before) &&
                      cert_fixture.tails_intact(),
                  "budget exhaustion changed protected storage under an environment mode");
        }
      }
    }
  }
  require(_mm_getcsr() == saved, "environment matrix did not restore MXCSR");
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
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment),
                       size == 0 ? 1 : size) == 0)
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
  bool contract = true;
  bool environment = true;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument(argv[index]);
    if (argument == "--suite" && index + 1 < argc) {
      const std::string_view suite(argv[++index]);
      contract = suite == "contract" || suite == "all";
      environment = suite == "environment" || suite == "all";
      if (!contract && !environment) {
        std::cerr << "unknown suite: " << suite << '\n';
        return 2;
      }
    } else {
      std::cerr << "usage: " << argv[0] << " [--suite contract|environment|all]\n";
      return 2;
    }
  }
  try {
    if (contract) {
      stage("metadata start");
      metadata_contract();
      stage("history content start");
      history_content_contract();
      stage("capacity start");
      capacity_contract();
      stage("alias start");
      alias_rejection_contract();
      stage("failure atomicity start");
      failure_atomicity_contract();
      stage("overflow start");
      overflow_contract();
      stage("success and observation start");
      success_and_observation_contract();
      stage("resource start");
      resource_contract();
      stage("contract done");
    }
    if (environment) environment_contract();
    std::cout << "P0042 SWA attention contract suite passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0042 SWA attention contract: " << error.what() << '\n';
    return 1;
  }
}
