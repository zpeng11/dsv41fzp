// P0054 Reuse and Full-publish contract/environment suite. The private small
// shape performs real arithmetic through the shared core; the complete model
// shape is covered by the public consumer. Each category uses one
// representative instead of a combinatorial matrix. No test claims that Python
// offers the complete C++ MXCSR guarantee.

#include "df/attn/compressed_attention_runtime.h"
#include "df/attn/reuse_compressed_attention.h"

#include "compressed_attention_detail.h"
#include "compressed_attention_runtime_detail.h"
#include "compressed_attention_runtime_fixture.h"
#include "reuse_compressed_attention_contract_fixture.h"
#include "reuse_compressed_attention_detail.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <new>
#include <optional>
#include <pthread.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;
using ReuseFixture = reuse_contract_test::Fixture;
using ReuseShape = detail::ReuseCompressedAttentionShape;
using ReuseTrace = detail::ReuseCompressedAttentionTrace;
using ReuseParams = attn::ReuseCompressedAttentionParams;
using ReuseWork = attn::ReuseCompressedAttentionWorkspace;
using ReuseHistory = attn::ReuseCompressedAttentionHistory;
using Selection = attn::CompressedAttentionSelection;

using RuntimeFixture = runtime_test::Fixture;
using RuntimeShape = runtime_test::Shape;
using PrivateShape = detail::CompressedAttentionShape;
using PublishTrace = detail::CompressedAttentionPublishTrace;
using State = attn::CompressedAttentionRuntimeState;
using RuntimeParams = attn::CompressedAttentionRuntimeParams;
using RuntimeWork = attn::CompressedAttentionRuntimeWorkspace;

constexpr ReuseShape kReuseModelShape{
    attn::kCompressedAttentionDim,    attn::kCompressedAttentionQRank,
    attn::kCompressedAttentionHeads,  attn::kCompressedAttentionHeadDim,
    attn::kCompressedAttentionGroups, attn::kCompressedAttentionORank};
constexpr ReuseShape kReuseSmallShape{32, 32, 1, 64, 1, 32};
constexpr reuse_contract_test::Shape kFixtureSmallShape{32, 32, 1, 64, 1, 32,
                                                        1,  64};
constexpr RuntimeShape kRuntimeSmallShape{32, 32, 1, 64, 1, 32, 1, 64};

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0054 reuse contract: " << name << '\n' << std::flush;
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
          "successful entry allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned previous = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
    require(_mm_getcsr() == setting,
            "entry changed the floating-point environment");
  } catch (...) {
    require(_mm_getcsr() == setting,
            "entry changed the floating-point environment on failure");
    _mm_setcsr(previous);
    throw;
  }
  _mm_setcsr(previous);
}

template <class T>
std::vector<std::remove_const_t<T>> copy_span(std::span<T> values) {
  return {values.begin(), values.end()};
}

template <class T, class U>
void fill_span(std::span<T> values, U fill) {
  using Value = std::remove_const_t<T>;
  const Value converted = static_cast<Value>(fill);
  std::fill(const_cast<Value*>(values.data()),
            const_cast<Value*>(values.data()) + values.size(), converted);
}

template <class T, class U>
void poke(std::vector<T>& values, std::size_t index, U value) {
  values[index] = static_cast<T>(value);
}

template <class T, class U>
void poke(std::span<T> values, std::size_t index, U value) {
  using Value = std::remove_const_t<T>;
  const_cast<Value*>(values.data())[index] = static_cast<Value>(value);
}

template <class T>
void restore_span(std::span<const T> values, const std::vector<T>& saved) {
  std::copy(saved.begin(), saved.end(), const_cast<T*>(values.data()));
}

template <class Range, class T>
bool span_any_not(const Range& values, T fill) {
  return std::any_of(values.begin(), values.end(),
                     [fill](auto value) { return value != fill; });
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

ReuseShape reuse_shape(const ReuseFixture& f) {
  return f.template shape_value<ReuseShape>();
}

PrivateShape private_shape(const RuntimeFixture& f) {
  return f.template shape_value<PrivateShape>();
}

// ---------------------------------------------------------------- Reuse calls

void invoke_reuse_parts(std::span<const std::uint16_t> input,
                        std::uint32_t position, ReuseHistory history,
                        Selection selection, ReuseParams params, ReuseWork work,
                        std::span<std::uint16_t> hidden,
                        std::span<std::uint16_t> current,
                        const ReuseTrace* trace, ReuseShape shape,
                        unsigned budget = 12288) {
  const unsigned before = _mm_getcsr();
  try {
    detail::evaluate_reuse_compressed_attention(
        input, position, history, selection, params, work, hidden, current,
        trace, shape, budget);
    require(_mm_getcsr() == before, "one Reuse step changed MXCSR");
  } catch (...) {
    require(_mm_getcsr() == before, "Reuse failure changed MXCSR");
    throw;
  }
}

void invoke_reuse(ReuseFixture& f, bool observed, unsigned budget = 12288,
                  std::optional<ReuseShape> shape = std::nullopt) {
  auto params = f.params();
  auto work = f.workspace_full();
  ReuseTrace trace = f.trace_full<ReuseTrace>();
  invoke_reuse_parts(f.input_span(), f.p, f.history(), f.selection(), params,
                     work, f.hidden_full(), f.current_full(),
                     observed ? &trace : nullptr,
                     shape.value_or(reuse_shape(f)), budget);
}

template <class Trace>
void invoke_reuse_observed(ReuseFixture& f, Trace trace) {
  auto params = f.params();
  auto work = f.workspace_full();
  invoke_reuse_parts(f.input_span(), f.p, f.history(), f.selection(), params,
                     work, f.hidden_full(), f.current_full(), &trace,
                     reuse_shape(f));
}

// -------------------------------------------------------------- Publish calls

Selection invoke_publish_parts(
    std::span<const std::uint16_t> input, std::uint32_t position, State& state,
    RuntimeParams params, RuntimeWork work, std::span<std::uint16_t> hidden,
    std::span<std::uint16_t> current, std::span<std::int32_t> selected_out,
    const PublishTrace* trace, PrivateShape shape, unsigned budget = 12288) {
  const unsigned before = _mm_getcsr();
  try {
    Selection selection = detail::evaluate_compressed_attention_step_publish(
        input, position, state, params, work, hidden, current, selected_out,
        trace, shape, budget);
    require(_mm_getcsr() == before, "one publish step changed MXCSR");
    return selection;
  } catch (...) {
    require(_mm_getcsr() == before, "publish failure changed MXCSR");
    throw;
  }
}

Selection invoke_publish(RuntimeFixture& f, bool observed,
                         std::span<std::int32_t> selected_out,
                         unsigned budget = 12288,
                         std::optional<PrivateShape> shape = std::nullopt) {
  auto params = f.params();
  auto work = f.workspace_full();
  PublishTrace trace{.latent_bf16 = f.t_latent};
  return invoke_publish_parts(
      f.input_span(), f.p, f.state, params, work, f.hidden_out,
      f.current_kv_out, selected_out, observed ? &trace : nullptr,
      shape.value_or(private_shape(f)), budget);
}

void invoke_old_step(RuntimeFixture& f) {
  auto params = f.params();
  auto work = f.workspace_full();
  const unsigned before = _mm_getcsr();
  try {
    detail::evaluate_compressed_attention_step(
        f.input_span(), f.p, f.state, params, work, f.hidden_out,
        f.current_kv_out, nullptr, private_shape(f));
    require(_mm_getcsr() == before, "old runtime core changed MXCSR");
  } catch (...) {
    require(_mm_getcsr() == before, "old runtime core failure changed MXCSR");
    throw;
  }
}

// ------------------------------------------------------------ Failure checks

template <class Mutate>
void rejected_reuse_unchanged(std::string_view label, bool observed,
                              Mutate mutate) {
  ReuseFixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  ReuseTrace trace = f.trace<ReuseTrace>();
  auto hidden = std::span<std::uint16_t>(f.hidden_out);
  auto current = std::span<std::uint16_t>(f.current_kv_out);
  mutate(f, params, work, trace, hidden, current);
  const ReuseFixture before = f;
  try {
    rejects_invalid([&] {
      invoke_reuse_parts(f.input_span(), f.p, f.history(), f.selection(),
                         params, work, hidden, current,
                         observed ? &trace : nullptr, reuse_shape(f));
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) && f.workspace_equal(before) &&
              f.formal_equal(before) && f.tails_intact(),
          std::string(label) + " changed caller storage");
}

template <class Mutate>
void rejected_publish_unchanged(std::string_view label, bool observed,
                                Mutate mutate) {
  RuntimeFixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  PublishTrace trace{.latent_bf16 = f.t_latent};
  std::vector<std::int32_t> selected(f.selected_rows + runtime_test::kPad,
                                     runtime_test::kFillI32);
  mutate(f, params, work, trace, selected);
  const RuntimeFixture before = f;
  const std::vector<std::int32_t> selected_before = selected;
  try {
    rejects_invalid([&] {
      (void)invoke_publish_parts(
          f.input_span(), f.p, f.state, params, work, f.hidden_out,
          f.current_kv_out, selected, observed ? &trace : nullptr,
          private_shape(f));
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.readonly_equal(before) && f.state_equal(before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              selected == selected_before && f.tails_intact(),
          std::string(label) + " changed caller storage");
}

struct StateDesc {
  std::uint32_t next_position;
  std::array<const void*, 7> data;
  std::array<std::size_t, 7> size;

  bool operator==(const StateDesc&) const = default;
};

StateDesc state_desc(const State& state) {
  return {state.next_position,
          {state.pending_kv_bits.data(), state.pending_score_bits.data(),
           state.compressed.main_packed.data(),
           state.compressed.main_scales.data(),
           state.compressed.index_packed.data(),
           state.compressed.index_scales.data(), state.swa_bf16.data()},
          {state.pending_kv_bits.size(), state.pending_score_bits.size(),
           state.compressed.main_packed.size(),
           state.compressed.main_scales.size(),
           state.compressed.index_packed.size(),
           state.compressed.index_scales.size(), state.swa_bf16.size()}};
}

// --------------------------------------------------------------- Success

void reuse_success_contract() {
  ReuseFixture ordinary;
  ReuseFixture traced;
  ordinary.reset_destinations();
  traced.reset_destinations();
  const ReuseFixture ordinary_before = ordinary;
  const ReuseFixture traced_before = traced;
  invoke_reuse(ordinary, false);
  invoke_reuse(traced, true);

  require(ordinary.external_equal(ordinary_before) &&
              traced.external_equal(traced_before),
          "successful Reuse changed external read-only material");
  require(ordinary.output_equal(traced),
          "ordinary and traced Reuse entries disagree on the outputs");
  require(ordinary.tails_intact() && traced.tails_intact(),
          "successful Reuse changed a workspace or observation tail");
  require(span_any_not(traced.t_rotated_q, reuse_contract_test::kFill16) &&
              span_any_not(traced.t_candidates, reuse_contract_test::kFill16) &&
              span_any_not(traced.t_indices, reuse_contract_test::kFillI32) &&
              span_any_not(traced.t_attention, reuse_contract_test::kFill16) &&
              span_any_not(traced.t_inverse, reuse_contract_test::kFill16),
          "traced Reuse did not observe every contracted seam");
  require(std::all_of(traced.current_kv_out.begin(),
                      traced.current_kv_out.begin() +
                          static_cast<std::ptrdiff_t>(traced.shape.head_dim),
                      finite_bf16),
          "successful Reuse returned a nonfinite current KV row");

  // Empty compressed history still executes the local attention path.
  ReuseFixture empty(kFixtureSmallShape, 0);
  empty.reset_destinations();
  const ReuseFixture empty_before = empty;
  ReuseTrace empty_trace = empty.trace<ReuseTrace>();
  invoke_reuse_observed(empty, empty_trace);
  require(empty.external_equal(empty_before) && empty.tails_intact(),
          "empty-history Reuse changed caller storage");
  require(empty.selected.empty() && empty.compressed_rows == 0,
          "empty-history selection is not empty");
  require(span_any_not(empty.hidden_out, reuse_contract_test::kFill16) &&
              span_any_not(empty.current_kv_out, reuse_contract_test::kFill16),
          "empty-history Reuse did not write both outputs");
  require(span_any_not(empty_trace.candidates_bf16,
                       reuse_contract_test::kFill16),
          "empty-history Reuse did not build the local candidate row");

  // Full window and the first visible group beyond top-k.
  for (const std::uint32_t position : {std::uint32_t{127},
                                       std::uint32_t{1023},
                                       std::uint32_t{1025}}) {
    ReuseFixture f(kFixtureSmallShape, position);
    f.reset_destinations();
    const ReuseFixture before = f;
    invoke_reuse(f, false);
    require(f.external_equal(before) && f.tails_intact(),
            "window/top-k Reuse changed caller storage");
    require(f.selected_rows ==
                std::min(reuse_contract_test::kTopk, f.compressed_rows),
            "window/top-k selection length is inconsistent");
    require(std::all_of(f.current_kv_out.begin(),
                        f.current_kv_out.begin() +
                            static_cast<std::ptrdiff_t>(f.shape.head_dim),
                        finite_bf16),
            "window/top-k Reuse returned a nonfinite current KV row");
  }
}

void publish_success_contract() {
  // The old entry and the new publish entry consume identical fixtures; this is
  // the direct no-recompute regression for the unchanged old API.
  RuntimeFixture old_f(kRuntimeSmallShape, 3, 0);
  RuntimeFixture pub_f(kRuntimeSmallShape, 3, 0);
  old_f.reset_destinations();
  pub_f.reset_destinations();
  const RuntimeFixture pub_before = pub_f;
  std::vector<std::int32_t> selected(pub_f.selected_rows + runtime_test::kPad,
                                     runtime_test::kFillI32);
  invoke_old_step(old_f);
  auto pub_work = pub_f.workspace_full();
  const Selection published = invoke_publish(pub_f, false, selected);

  require(old_f.state_equal(pub_f) && old_f.output_equal(pub_f),
          "new publish changed the old step result or state");
  require(pub_f.external_equal(pub_before),
          "successful publish changed external read-only material");
  require(published.position == pub_f.p &&
              published.visible_rows == pub_f.next_rows,
          "publish returned the wrong position or visible rows");
  require(published.selected.data() == selected.data() &&
              published.selected.size() == pub_f.selected_rows,
          "publish did not return selected_out.first(M)");
  require(std::equal(published.selected.begin(), published.selected.end(),
                     pub_work.attention.selected.begin()),
          "published selection disagrees with the same-call attention core");
  require(std::is_sorted(published.selected.begin(), published.selected.end()) &&
              std::adjacent_find(published.selected.begin(),
                                 published.selected.end()) ==
                  published.selected.end(),
          "published slots are not strictly ascending");
  for (const std::int32_t slot : published.selected)
    require(slot >= 0 &&
                static_cast<std::size_t>(slot) < published.visible_rows,
            "published slot is outside the visible history");
  require(std::all_of(selected.begin() +
                          static_cast<std::ptrdiff_t>(published.selected.size()),
                      selected.end(),
                      [](std::int32_t value) {
                        return value == runtime_test::kFillI32;
                      }),
          "publish wrote past selected_out.first(M)");
  require(pub_f.tails_intact(), "publish changed a state/work/output tail");

  // Traced publish observes only this call's latent and returns the same
  // selection and formal result.
  RuntimeFixture traced_f(kRuntimeSmallShape, 3, 0);
  traced_f.reset_destinations();
  std::vector<std::int32_t> traced_selected(
      traced_f.selected_rows + runtime_test::kPad, runtime_test::kFillI32);
  auto traced_work = traced_f.workspace_full();
  const Selection traced_published =
      invoke_publish(traced_f, true, traced_selected);
  require(traced_published.selected.size() == published.selected.size() &&
              std::equal(traced_published.selected.begin(),
                         traced_published.selected.end(),
                         published.selected.begin()) &&
              traced_f.state_equal(pub_f) && traced_f.output_equal(pub_f),
          "traced publish disagrees with the ordinary publish result");
  require(std::equal(traced_f.t_latent.begin(),
                     traced_f.t_latent.begin() +
                         static_cast<std::ptrdiff_t>(traced_f.shape.head_dim),
                     traced_work.latent_bf16.begin()),
          "traced publish latent disagrees with the same-call work");
  require(traced_f.tails_intact(), "traced publish changed a tail");

  // M=0 still preflights the complete selected_out range and writes nothing.
  RuntimeFixture empty_f(kRuntimeSmallShape, 0, 0);
  empty_f.reset_destinations();
  std::vector<std::int32_t> empty_selected(runtime_test::kPad,
                                           runtime_test::kFillI32);
  const Selection empty = invoke_publish(empty_f, false, empty_selected);
  require(empty.position == 0 && empty.visible_rows == 0 &&
              empty.selected.empty(),
          "empty publish did not return an empty selection");
  require(std::all_of(empty_selected.begin(), empty_selected.end(),
                      [](std::int32_t value) {
                        return value == runtime_test::kFillI32;
                      }),
          "empty publish wrote selected_out");
  require(empty_f.tails_intact(), "empty publish changed a tail");
}

// --------------------------------------------------------------- Capacity

void reuse_capacity_contract() {
  const auto short_first = [](auto span) { return span.first(span.size() - 1); };

  rejected_reuse_unchanged("input short", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { f.base.input.pop_back(); });
  rejected_reuse_unchanged("input extra", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { f.base.input.push_back(0x3F80u); });
  rejected_reuse_unchanged("local history short", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { f.swa.pop_back(); });
  rejected_reuse_unchanged("local history extra", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { f.swa.push_back(0x3F80u); });
  rejected_reuse_unchanged("main packed short", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { f.main_packed.pop_back(); });
  rejected_reuse_unchanged("main packed extra", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { f.main_packed.push_back(0); });
  rejected_reuse_unchanged("main scales short", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { f.main_scales.pop_back(); });
  rejected_reuse_unchanged("main scales extra", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { f.main_scales.push_back(127); });
  rejected_reuse_unchanged("selection short", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { f.selected.pop_back(); });
  rejected_reuse_unchanged("selection extra", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { f.selected.push_back(0); });

  rejected_reuse_unchanged("projection q_a codes short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.q_a_linear.input_codes =
                                 short_first(work.projection.q_a_linear
                                                 .input_codes);
                           });
  rejected_reuse_unchanged("projection q_a scales short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.q_a_linear.input_scales =
                                 short_first(work.projection.q_a_linear
                                                 .input_scales);
                           });
  rejected_reuse_unchanged("projection q_b codes short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.q_b_linear.input_codes =
                                 short_first(work.projection.q_b_linear
                                                 .input_codes);
                           });
  rejected_reuse_unchanged("projection q_b scales short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.q_b_linear.input_scales =
                                 short_first(work.projection.q_b_linear
                                                 .input_scales);
                           });
  rejected_reuse_unchanged("projection kv codes short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.kv_linear.input_codes =
                                 short_first(work.projection.kv_linear
                                                 .input_codes);
                           });
  rejected_reuse_unchanged("projection kv scales short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.kv_linear.input_scales =
                                 short_first(work.projection.kv_linear
                                                 .input_scales);
                           });
  rejected_reuse_unchanged("q norm normalized short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.q_norm.normalized_bits =
                                 short_first(work.projection.q_norm
                                                 .normalized_bits);
                           });
  rejected_reuse_unchanged("q norm weighted short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.q_norm.weighted_bits =
                                 short_first(
                                     work.projection.q_norm.weighted_bits);
                           });
  rejected_reuse_unchanged("kv norm normalized short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.kv_norm.normalized_bits =
                                 short_first(work.projection.kv_norm
                                                 .normalized_bits);
                           });
  rejected_reuse_unchanged("kv norm weighted short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.kv_norm.weighted_bits =
                                 short_first(
                                     work.projection.kv_norm.weighted_bits);
                           });
  rejected_reuse_unchanged("projection q_a bf16 short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.q_a_bf16 =
                                 short_first(work.projection.q_a_bf16);
                           });
  rejected_reuse_unchanged("projection qr bf16 short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.qr_bf16 =
                                 short_first(work.projection.qr_bf16);
                           });
  rejected_reuse_unchanged("projection kv bf16 short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.kv_projected_bf16 =
                                 short_first(work.projection.kv_projected_bf16);
                           });
  rejected_reuse_unchanged("projection q bf16 short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.q_bf16 =
                                 short_first(work.projection.q_bf16);
                           });
  rejected_reuse_unchanged("projection kv output bf16 short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projection.kv_bf16 =
                                 short_first(work.projection.kv_bf16);
                           });
  rejected_reuse_unchanged("projected q short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projected_q_bf16 =
                                 short_first(work.projected_q_bf16);
                           });
  rejected_reuse_unchanged("projected kv short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.projected_kv_bf16 =
                                 short_first(work.projected_kv_bf16);
                           });
  rejected_reuse_unchanged("forward rope short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.forward_rope.rotated_bits =
                                 short_first(work.forward_rope.rotated_bits);
                           });
  rejected_reuse_unchanged("inverse rope short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.inverse_rope.rotated_bits =
                                 short_first(work.inverse_rope.rotated_bits);
                           });
  rejected_reuse_unchanged("rotated q short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.rotated_q_bf16 =
                                 short_first(work.rotated_q_bf16);
                           });
  rejected_reuse_unchanged("rotated kv short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.rotated_kv_bf16 =
                                 short_first(work.rotated_kv_bf16);
                           });
  rejected_reuse_unchanged("kv codes short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.kv_codes = short_first(work.kv_codes);
                           });
  rejected_reuse_unchanged("kv scales short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.kv_scales = short_first(work.kv_scales);
                           });
  rejected_reuse_unchanged("current kv workspace short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.current_kv_bf16 =
                                 short_first(work.current_kv_bf16);
                           });
  rejected_reuse_unchanged("candidate workspace short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.candidates_bf16 =
                                 short_first(work.candidates_bf16);
                           });
  rejected_reuse_unchanged("index workspace short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.indices = short_first(work.indices);
                           });
  rejected_reuse_unchanged("attention score short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention.score_bits =
                                 short_first(work.attention.score_bits);
                           });
  rejected_reuse_unchanged("attention exp short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention.exp_bits =
                                 short_first(work.attention.exp_bits);
                           });
  rejected_reuse_unchanged("attention weight short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention.weight_bf16 =
                                 short_first(work.attention.weight_bf16);
                           });
  rejected_reuse_unchanged("attention max short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention.max_bits =
                                 short_first(work.attention.max_bits);
                           });
  rejected_reuse_unchanged("attention rescale short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention.rescale_bits =
                                 short_first(work.attention.rescale_bits);
                           });
  rejected_reuse_unchanged("attention block sum short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention.block_sum_bits =
                                 short_first(work.attention.block_sum_bits);
                           });
  rejected_reuse_unchanged("attention running sum short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention.running_sum_bits =
                                 short_first(work.attention.running_sum_bits);
                           });
  rejected_reuse_unchanged("attention numerator short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention.numerator_bits =
                                 short_first(work.attention.numerator_bits);
                           });
  rejected_reuse_unchanged("attention normalized short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention.normalized_bits =
                                 short_first(work.attention.normalized_bits);
                           });
  rejected_reuse_unchanged("attention sink exp short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention.sink_exp_bits =
                                 short_first(work.attention.sink_exp_bits);
                           });
  rejected_reuse_unchanged("attention normalizer short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention.normalizer_bits =
                                 short_first(work.attention.normalizer_bits);
                           });
  rejected_reuse_unchanged("attention output short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.attention_bf16 =
                                 short_first(work.attention_bf16);
                           });
  rejected_reuse_unchanged("inverse output short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.inverse_bf16 =
                                 short_first(work.inverse_bf16);
                           });
  rejected_reuse_unchanged("wo_a accumulator short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.output_projection.wo_a.accumulator_bits =
                                 short_first(work.output_projection.wo_a
                                                 .accumulator_bits);
                           });
  rejected_reuse_unchanged("wo_a bf16 short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.output_projection.wo_a_bf16 =
                                 short_first(
                                     work.output_projection.wo_a_bf16);
                           });
  rejected_reuse_unchanged("wo_b codes short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.output_projection.wo_b.input_codes =
                                 short_first(work.output_projection.wo_b
                                                 .input_codes);
                           });
  rejected_reuse_unchanged("wo_b scales short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.output_projection.wo_b.input_scales =
                                 short_first(work.output_projection.wo_b
                                                 .input_scales);
                           });
  rejected_reuse_unchanged("wo_b result short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.output_projection.result_bf16 =
                                 short_first(
                                     work.output_projection.result_bf16);
                           });
  rejected_reuse_unchanged("hidden workspace short", false,
                           [&](ReuseFixture&, auto&, auto& work, auto&, auto&,
                               auto&) {
                             work.hidden_bf16 =
                                 short_first(work.hidden_bf16);
                           });
  rejected_reuse_unchanged("formal hidden short", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&,
                               std::span<std::uint16_t>& hidden, auto&) {
                             hidden = hidden.first(f.shape.dim - 1);
                           });
  rejected_reuse_unchanged("formal current short", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               std::span<std::uint16_t>& current) {
                             current = current.first(f.shape.head_dim - 1);
                           });

  rejected_reuse_unchanged("trace rotated q short", true,
                           [&](ReuseFixture&, auto&, auto&, auto& trace, auto&,
                               auto&) {
                             trace.rotated_q_bf16 =
                                 short_first(trace.rotated_q_bf16);
                           });
  rejected_reuse_unchanged("trace candidates short", true,
                           [&](ReuseFixture&, auto&, auto&, auto& trace, auto&,
                               auto&) {
                             trace.candidates_bf16 =
                                 short_first(trace.candidates_bf16);
                           });
  rejected_reuse_unchanged("trace indices short", true,
                           [&](ReuseFixture&, auto&, auto&, auto& trace, auto&,
                               auto&) {
                             trace.indices = short_first(trace.indices);
                           });
  rejected_reuse_unchanged("trace attention short", true,
                           [&](ReuseFixture&, auto&, auto&, auto& trace, auto&,
                               auto&) {
                             trace.attention_bf16 =
                                 short_first(trace.attention_bf16);
                           });
  rejected_reuse_unchanged("trace inverse short", true,
                           [&](ReuseFixture&, auto&, auto&, auto& trace, auto&,
                               auto&) {
                             trace.inverse_bf16 =
                                 short_first(trace.inverse_bf16);
                           });

  // Extra capacity in every Reuse work role and the formal outputs is legal and
  // its unused tail stays untouched.
  ReuseFixture full;
  full.reset_destinations();
  const ReuseFixture full_before = full;
  invoke_reuse(full, true);
  require(full.external_equal(full_before) && full.tails_intact(),
          "extra Reuse capacity was rejected or its tail changed");
}

void publish_capacity_contract() {
  rejected_publish_unchanged("selected_out short", false,
                             [&](RuntimeFixture& f, auto&, auto&, auto&,
                                 std::vector<std::int32_t>& selected) {
                               require(f.selected_rows > 0,
                                       "selected_out probe has no selection");
                               selected.clear();
                             });

  // M > 0 rejects an empty selected_out.
  RuntimeFixture f(kRuntimeSmallShape, 1, 0);
  f.reset_destinations();
  const RuntimeFixture before = f;
  std::vector<std::int32_t> empty;
  rejects_invalid([&] {
    (void)invoke_publish(f, false, empty);
  });
  require(f.readonly_equal(before) && f.state_equal(before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.tails_intact(),
          "short selected_out changed caller storage");

  // Extra selected_out capacity is legal and its tail stays untouched.
  RuntimeFixture extra(kRuntimeSmallShape, 3, 0);
  extra.reset_destinations();
  std::vector<std::int32_t> capacity(extra.selected_rows + 4,
                                     runtime_test::kFillI32);
  const Selection selection = invoke_publish(extra, false, capacity);
  require(selection.selected.size() == extra.selected_rows &&
              selection.selected.data() == capacity.data(),
          "publish did not use selected_out.first(M)");
  require(std::all_of(
              capacity.begin() +
                  static_cast<std::ptrdiff_t>(selection.selected.size()),
              capacity.end(),
              [](std::int32_t value) {
                return value == runtime_test::kFillI32;
              }),
          "publish wrote past selected_out.first(M)");
  require(extra.tails_intact(), "extra selected_out capacity changed a tail");
}

// --------------------------------------------------------------- Metadata

void reuse_metadata_contract() {
  ReuseFixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace_full();
  ReuseTrace trace = f.trace_full<ReuseTrace>();

  const auto reject_params = [&](std::string_view label,
                                 const ReuseParams& bad) {
    const ReuseFixture before = f;
    try {
      rejects_invalid([&] {
        invoke_reuse_parts(f.input_span(), f.p, f.history(), f.selection(), bad,
                           work, f.hidden_full(), f.current_full(), &trace,
                           reuse_shape(f));
      });
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(label) + ": " + error.what());
    }
    require(f.external_equal(before) && f.workspace_equal(before) &&
                f.formal_equal(before) && f.tails_intact(),
            std::string(label) + " changed caller storage");
  };

  {
    ReuseParams bad = params;
    bad.projection.wq_a.n += 1;
    reject_params("projection q_a rows", bad);
  }
  {
    ReuseParams bad = params;
    bad.projection.wq_b.k += 1;
    reject_params("projection q_b columns", bad);
  }
  {
    ReuseParams bad = params;
    bad.projection.wkv.n += 1;
    reject_params("projection kv rows", bad);
  }
  {
    ReuseParams bad = params;
    bad.projection.q_norm_weight = bad.projection.q_norm_weight.first(
        bad.projection.q_norm_weight.size() - 1);
    reject_params("q norm length", bad);
  }
  {
    ReuseParams bad = params;
    bad.projection.kv_norm_weight = bad.projection.kv_norm_weight.first(
        bad.projection.kv_norm_weight.size() - 1);
    reject_params("kv norm length", bad);
  }
  {
    ReuseParams bad = params;
    bad.output_projection.wo_a.g += 1;
    reject_params("wo_a groups", bad);
  }
  {
    ReuseParams bad = params;
    bad.output_projection.wo_b.k += 1;
    reject_params("wo_b columns", bad);
  }
  {
    ReuseParams bad = params;
    bad.sink = bad.sink.first(bad.sink.size() - 1);
    reject_params("sink length", bad);
  }

  const auto reject_selection = [&](std::string_view label,
                                    Selection bad) {
    const ReuseFixture before = f;
    try {
      rejects_invalid([&] {
        invoke_reuse_parts(f.input_span(), f.p, f.history(), bad, params, work,
                           f.hidden_full(), f.current_full(), &trace,
                           reuse_shape(f));
      });
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(label) + ": " + error.what());
    }
    require(f.external_equal(before) && f.workspace_equal(before) &&
                f.formal_equal(before) && f.tails_intact(),
            std::string(label) + " changed caller storage");
  };

  reject_selection("selection position", {.position = f.p + 1,
                                          .visible_rows = f.compressed_rows,
                                          .selected = f.selection().selected});
  reject_selection("selection visible rows",
                   {.position = f.p,
                    .visible_rows = f.compressed_rows + 1,
                    .selected = f.selection().selected});
  {
    std::vector<std::int32_t> slots = f.selected;
    slots[0] = -1;
    reject_selection("negative slot", {.position = f.p,
                                       .visible_rows = f.compressed_rows,
                                       .selected = slots});
  }
  {
    std::vector<std::int32_t> slots = f.selected;
    slots[0] = static_cast<std::int32_t>(f.compressed_rows);
    reject_selection("slot at visible rows", {.position = f.p,
                                              .visible_rows = f.compressed_rows,
                                              .selected = slots});
  }

  ReuseFixture ordered(kFixtureSmallShape, 3);
  ordered.reset_destinations();
  ordered.selected[0] = 0;
  ordered.selected[1] = 0;
  const ReuseFixture ordered_before = ordered;
  auto ordered_params = ordered.params();
  auto ordered_work = ordered.workspace_full();
  rejects_invalid([&] {
    invoke_reuse_parts(ordered.input_span(), ordered.p, ordered.history(),
                       ordered.selection(), ordered_params, ordered_work,
                       ordered.hidden_full(), ordered.current_full(), nullptr,
                       reuse_shape(ordered));
  });
  require(ordered.external_equal(ordered_before) &&
              ordered.workspace_equal(ordered_before) &&
              ordered.formal_equal(ordered_before) && ordered.tails_intact(),
          "nonascending slots changed caller storage");

  // Position outside the model context.
  {
    const ReuseFixture before = f;
    rejects_invalid([&] {
      invoke_reuse_parts(f.input_span(), df::core::kRopeContext, f.history(),
                         f.selection(), params, work, f.hidden_full(),
                         f.current_full(), &trace, reuse_shape(f));
    });
    require(f.external_equal(before) && f.workspace_equal(before) &&
                f.formal_equal(before) && f.tails_intact(),
            "terminal position changed caller storage");
  }

  // Metadata is checked before payload use: an inaccessible input page plus a
  // separate metadata error must reject without dereferencing the page.
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  void* guarded = ::mmap(nullptr, static_cast<std::size_t>(page), PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  const auto* raw16 = static_cast<const std::uint16_t*>(guarded);
  try {
    ReuseFixture probe;
    probe.reset_destinations();
    auto probe_params = probe.params();
    auto probe_work = probe.workspace_full();
    ReuseTrace probe_trace = probe.trace_full<ReuseTrace>();
    probe.main_packed.pop_back();
    const ReuseFixture probe_before = probe;
    rejects_invalid([&] {
      invoke_reuse_parts({raw16, probe.shape.dim}, probe.p, probe.history(),
                         probe.selection(), probe_params, probe_work,
                         probe.hidden_full(), probe.current_full(),
                         &probe_trace, reuse_shape(probe));
    });
    require(probe.external_equal(probe_before) &&
                probe.workspace_equal(probe_before) &&
                probe.formal_equal(probe_before) && probe.tails_intact(),
            "metadata error was not detected before payload access");

    ReuseFixture slot_probe;
    slot_probe.reset_destinations();
    auto slot_params = slot_probe.params();
    auto slot_work = slot_probe.workspace_full();
    const ReuseFixture slot_before = slot_probe;
    rejects_invalid([&] {
      invoke_reuse_parts(
          {raw16, slot_probe.shape.dim}, slot_probe.p, slot_probe.history(),
          {.position = slot_probe.p + 1,
           .visible_rows = slot_probe.compressed_rows,
           .selected = slot_probe.selection().selected},
          slot_params, slot_work, slot_probe.hidden_full(),
          slot_probe.current_full(), nullptr, reuse_shape(slot_probe));
    });
    require(slot_probe.external_equal(slot_before) &&
                slot_probe.workspace_equal(slot_before) &&
                slot_probe.formal_equal(slot_before) &&
                slot_probe.tails_intact(),
            "selection metadata was not checked before payload access");

    // A legal-length selected span points at an inaccessible page. A later
    // parameter-metadata or work-capacity error must reject before the contents
    // stage ever reads a slot, for both ordinary and traced entries.
    const auto* raw32 = reinterpret_cast<const std::int32_t*>(guarded);
    for (const bool observed : {false, true}) {
      {
        ReuseFixture f;
        f.reset_destinations();
        auto params = f.params();
        auto work = f.workspace();
        ReuseTrace trace = f.trace<ReuseTrace>();
        params.projection.wq_a.n += 1;
        const ReuseFixture before = f;
        const Selection guarded_selection{
            .position = f.p,
            .visible_rows = f.compressed_rows,
            .selected = std::span<const std::int32_t>(raw32, f.selected_rows)};
        rejects_invalid([&] {
          invoke_reuse_parts(f.input_span(), f.p, f.history(),
                             guarded_selection, params, work, f.hidden_full(),
                             f.current_full(), observed ? &trace : nullptr,
                             reuse_shape(f));
        });
        require(f.external_equal(before) && f.workspace_equal(before) &&
                    f.formal_equal(before) && f.tails_intact(),
                "parameter metadata did not reject before reading selection");
      }
      {
        ReuseFixture f;
        f.reset_destinations();
        auto params = f.params();
        auto work = f.workspace();
        ReuseTrace trace = f.trace<ReuseTrace>();
        work.projected_q_bf16 =
            work.projected_q_bf16.first(work.projected_q_bf16.size() - 1);
        const ReuseFixture before = f;
        const Selection guarded_selection{
            .position = f.p,
            .visible_rows = f.compressed_rows,
            .selected = std::span<const std::int32_t>(raw32, f.selected_rows)};
        rejects_invalid([&] {
          invoke_reuse_parts(f.input_span(), f.p, f.history(),
                             guarded_selection, params, work, f.hidden_full(),
                             f.current_full(), observed ? &trace : nullptr,
                             reuse_shape(f));
        });
        require(f.external_equal(before) && f.workspace_equal(before) &&
                    f.formal_equal(before) && f.tails_intact(),
                "work capacity did not reject before reading selection");
      }
    }
  } catch (...) {
    ::munmap(guarded, static_cast<std::size_t>(page));
    throw;
  }
  require(::munmap(guarded, static_cast<std::size_t>(page)) == 0,
          "guarded munmap failed");
}

void publish_metadata_contract() {
  rejected_publish_unchanged("state position mismatch", false,
                             [&](RuntimeFixture& f, auto&, auto&, auto&, auto&) {
                               f.state.next_position = f.p + 1;
                             });
  rejected_publish_unchanged("work hidden short", false,
                             [&](RuntimeFixture&, auto&, auto& work, auto&,
                                 auto&) {
                               work.hidden_bf16 =
                                   work.hidden_bf16.first(
                                       work.hidden_bf16.size() - 1);
                             });

  const long page = ::sysconf(_SC_PAGESIZE);
  void* guarded = ::mmap(nullptr, static_cast<std::size_t>(page), PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  const auto* raw16 = static_cast<const std::uint16_t*>(guarded);
  try {
    RuntimeFixture f(kRuntimeSmallShape, 1, 0);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::int32_t> selected(f.selected_rows + runtime_test::kPad,
                                       runtime_test::kFillI32);
    f.state.next_position = 0;
    const RuntimeFixture before = f;
    const StateDesc desc = state_desc(f.state);
    rejects_invalid([&] {
      (void)invoke_publish_parts({raw16, f.shape.dim}, 1, f.state, params, work,
                                 f.hidden_out, f.current_kv_out, selected,
                                 nullptr, private_shape(f));
    });
    require(f.readonly_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                state_desc(f.state) == desc && f.tails_intact(),
            "publish metadata was not checked before payload access");
  } catch (...) {
    ::munmap(guarded, static_cast<std::size_t>(page));
    throw;
  }
  require(::munmap(guarded, static_cast<std::size_t>(page)) == 0,
          "guarded munmap failed");
}

// ---------------------------------------------------------------- Contents

void reuse_content_contract() {
  rejected_reuse_unchanged("nonfinite input", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) {
                             poke(std::span<const std::uint16_t>(f.base.input),
                                  0, 0x7F80u);
                           });
  rejected_reuse_unchanged("nonfinite local history", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { poke(f.swa, 0, 0x7F80u); });
  rejected_reuse_unchanged("nonfinite q norm", false,
                           [&](ReuseFixture&, auto& params, auto&, auto&,
                               auto&, auto&) {
                             poke(params.projection.q_norm_weight, 0, 0x7F80u);
                           });
  rejected_reuse_unchanged("nonfinite kv norm", false,
                           [&](ReuseFixture&, auto& params, auto&, auto&,
                               auto&, auto&) {
                             poke(params.projection.kv_norm_weight, 0, 0x7F80u);
                           });
  rejected_reuse_unchanged("nonfinite wo_a", false,
                           [&](ReuseFixture&, auto& params, auto&, auto&,
                               auto&, auto&) {
                             poke(params.output_projection.wo_a.weight_bf16, 0,
                                  0x7F80u);
                           });
  rejected_reuse_unchanged("nonfinite sink", false,
                           [&](ReuseFixture&, auto& params, auto&, auto&,
                               auto&, auto&) {
                             poke(params.sink, 0, 0x7F800000u);
                           });
  rejected_reuse_unchanged("NaN projection code", false,
                           [&](ReuseFixture&, auto& params, auto&, auto&,
                               auto&, auto&) {
                             poke(params.projection.wq_a.w_codes, 0, 0x7Fu);
                           });
  rejected_reuse_unchanged("NaN late output code", false,
                           [&](ReuseFixture&, auto& params, auto&, auto&,
                               auto&, auto&) {
                             poke(params.output_projection.wo_b.w_codes, 0,
                                  0x7Fu);
                           });
  rejected_reuse_unchanged("nonpositive main scale", false,
                           [&](ReuseFixture& f, auto&, auto&, auto&, auto&,
                               auto&) { f.main_scales[0] = 0; });

  // A non-selected main row is still part of the external content check.
  ReuseFixture nonselected(kFixtureSmallShape, 1025);
  nonselected.reset_destinations();
  require(nonselected.selected.front() > 0,
          "the non-selected-row probe selects the first row");
  nonselected.main_scales[0] = 0;
  const ReuseFixture before = nonselected;
  auto params = nonselected.params();
  auto work = nonselected.workspace_full();
  rejects_invalid([&] {
    invoke_reuse_parts(nonselected.input_span(), nonselected.p,
                       nonselected.history(), nonselected.selection(), params,
                       work, nonselected.hidden_full(),
                       nonselected.current_full(), nullptr,
                       reuse_shape(nonselected));
  });
  require(nonselected.external_equal(before) &&
              nonselected.workspace_equal(before) &&
              nonselected.formal_equal(before) && nonselected.tails_intact(),
          "non-selected main scale was not validated");
}

void publish_content_contract() {
  rejected_publish_unchanged("nonfinite input", false,
                             [&](RuntimeFixture& f, auto&, auto&, auto&,
                                 auto&) { f.input[0] = 0x7F80u; });
  // p=1 has no committed main row yet, so its first slot is an unused tail.
  // Use p=2, whose pre-step history already contains the visible J0 row.
  {
    RuntimeFixture f(kRuntimeSmallShape, 2, 0);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::int32_t> selected(f.selected_rows + runtime_test::kPad,
                                       runtime_test::kFillI32);
    f.main_scales[0] = 0;
    const RuntimeFixture before = f;
    const StateDesc desc = state_desc(f.state);
    rejects_invalid([&] {
      (void)invoke_publish_parts(f.input_span(), f.p, f.state, params, work,
                                 f.hidden_out, f.current_kv_out, selected,
                                 nullptr, private_shape(f));
    });
    require(f.readonly_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                state_desc(f.state) == desc && f.tails_intact() &&
                std::all_of(selected.begin(), selected.end(),
                            [](std::int32_t value) {
                              return value == runtime_test::kFillI32;
                            }),
            "nonpositive visible main scale changed caller storage");
  }
  rejected_publish_unchanged("NaN attention code", false,
                             [&](RuntimeFixture&, auto& params, auto&, auto&,
                                 auto&) {
                               poke(params.attention.projection.wq_a.w_codes,
                                    0, 0x7Fu);
                             });
}

// ------------------------------------------------------------------- Alias

void reuse_alias_contract() {
  {
    ReuseFixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    const ReuseFixture before = f;
    work.hidden_bf16 = {
        reinterpret_cast<std::uint16_t*>(work.indices.data()),
        work.indices.size() * 2};
    rejects_invalid([&] {
      invoke_reuse_parts(f.input_span(), f.p, f.history(), f.selection(), params,
                         work, f.hidden_full(), f.current_full(), nullptr,
                         reuse_shape(f));
    });
    require(f.external_equal(before) && f.workspace_equal(before) &&
                f.formal_equal(before) && f.tails_intact(),
            "projected-work/indices alias rejection changed caller storage");
  }
  {
    ReuseFixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    ReuseTrace trace = f.trace<ReuseTrace>();
    // Make the aliased slot values themselves legal; only the role overlap is
    // then invalid.
    for (std::size_t index = 0; index < f.selected_rows; ++index)
      work.indices[index] = static_cast<std::int32_t>(index);
    const ReuseFixture before = f;
    Selection aliased = f.selection();
    aliased.selected = std::span<const std::int32_t>(work.indices.data(),
                                                     f.selected_rows);
    rejects_invalid([&] {
      invoke_reuse_parts(f.input_span(), f.p, f.history(), aliased, params,
                         work, f.hidden_full(), f.current_full(), &trace,
                         reuse_shape(f));
    });
    require(f.external_equal(before) && f.workspace_equal(before) &&
                f.formal_equal(before) && f.tails_intact(),
            "selected/work alias rejection changed caller storage");
  }
  {
    ReuseFixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace_full();
    const ReuseFixture before = f;
    auto history = f.history();
    history.main_packed = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(work.candidates_bf16.data()),
        f.compressed_rows * (f.shape.head_dim / 2));
    rejects_invalid([&] {
      invoke_reuse_parts(f.input_span(), f.p, history, f.selection(), params,
                         work, f.hidden_full(), f.current_full(), nullptr,
                         reuse_shape(f));
    });
    require(f.external_equal(before) && f.workspace_equal(before) &&
                f.formal_equal(before) && f.tails_intact(),
            "main/work alias rejection changed caller storage");
  }
  {
    ReuseFixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace_full();
    const ReuseFixture before = f;
    auto history = f.history();
    history.swa_bf16 = std::span<const std::uint16_t>(
        work.rotated_kv_bf16.data(), f.swa.size());
    rejects_invalid([&] {
      invoke_reuse_parts(f.input_span(), f.p, history, f.selection(), params,
                         work, f.hidden_full(), f.current_full(), nullptr,
                         reuse_shape(f));
    });
    require(f.external_equal(before) && f.workspace_equal(before) &&
                f.formal_equal(before) && f.tails_intact(),
            "local-history/work alias rejection changed caller storage");
  }
  {
    ReuseFixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace_full();
    const ReuseFixture before = f;
    work.hidden_bf16 = {f.hidden_out.data(), f.shape.dim};
    rejects_invalid([&] {
      invoke_reuse_parts(f.input_span(), f.p, f.history(), f.selection(), params,
                         work, f.hidden_full(), f.current_full(), nullptr,
                         reuse_shape(f));
    });
    require(f.external_equal(before) && f.workspace_equal(before) &&
                f.formal_equal(before) && f.tails_intact(),
            "work/output alias rejection changed caller storage");
  }
  {
    ReuseFixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace_full();
    const std::size_t candidate_values =
        f.candidate_rows * f.shape.head_dim;
    std::vector<std::uint16_t> shared(candidate_values + 1,
                                      reuse_contract_test::kFill16);
    work.candidates_bf16 = {shared.data(), candidate_values};
    work.rotated_q_bf16 = {shared.data(), f.q_count};
    const ReuseFixture before = f;
    rejects_invalid([&] {
      invoke_reuse_parts(f.input_span(), f.p, f.history(), f.selection(), params,
                         work, f.hidden_full(), f.current_full(), nullptr,
                         reuse_shape(f));
    });
    require(f.external_equal(before) && f.workspace_equal(before) &&
                f.formal_equal(before) && f.tails_intact(),
            "overlapping work prefixes rejection changed caller storage");
  }

  // Exact adjacency of two effective write prefixes is legal.
  {
    ReuseFixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace_full();
    std::vector<std::uint16_t> adjacent(
        f.q_count + f.shape.head_dim + 1, reuse_contract_test::kFill16);
    work.projected_q_bf16 = {adjacent.data(), f.q_count};
    work.projected_kv_bf16 = {adjacent.data() + f.q_count, f.shape.head_dim};
    invoke_reuse_parts(f.input_span(), f.p, f.history(), f.selection(), params,
                       work, f.hidden_full(), f.current_full(), nullptr,
                       reuse_shape(f));
    require(f.tails_intact(),
            "exact work adjacency changed an unrelated tail");
  }

  // Exact adjacency of the two formal outputs is legal.
  {
    ReuseFixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace_full();
    std::vector<std::uint16_t> outputs(
        f.shape.dim + f.shape.head_dim + 1, reuse_contract_test::kFill16);
    const auto hidden = std::span<std::uint16_t>(outputs.data(), f.shape.dim);
    const auto current =
        std::span<std::uint16_t>(outputs.data() + f.shape.dim,
                                 f.shape.head_dim);
    invoke_reuse_parts(f.input_span(), f.p, f.history(), f.selection(), params,
                       work, hidden, current, nullptr, reuse_shape(f));
    require(span_any_not(hidden, reuse_contract_test::kFill16) &&
                span_any_not(current, reuse_contract_test::kFill16),
            "exact formal-output adjacency was rejected");
  }

  // An unused work tail may carry another legal role.
  {
    ReuseFixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace_full();
    std::vector<std::uint16_t> shared(f.shape.dim + f.shape.head_dim + 1,
                                      reuse_contract_test::kFill16);
    work.hidden_bf16 = shared;
    work.current_kv_bf16 = {shared.data() + f.shape.dim, f.shape.head_dim};
    invoke_reuse_parts(f.input_span(), f.p, f.history(), f.selection(), params,
                       work, f.hidden_full(), f.current_full(), nullptr,
                       reuse_shape(f));
    require(f.tails_intact(), "reused work tail changed a tail");
  }
}

void publish_alias_contract() {
  // selected_out is a formal output: its complete range must be separate from
  // the other formal outputs and from every effective work prefix.
  {
    RuntimeFixture f(kRuntimeSmallShape, 3, 0);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    const RuntimeFixture before = f;
    const StateDesc desc = state_desc(f.state);
    const auto selected_out = std::span<std::int32_t>(
        reinterpret_cast<std::int32_t*>(f.hidden_out.data()),
        f.selected_rows);
    rejects_invalid([&] {
      (void)invoke_publish_parts(f.input_span(), f.p, f.state, params, work,
                                 f.hidden_out, f.current_kv_out, selected_out,
                                 nullptr, private_shape(f));
    });
    require(f.readonly_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                state_desc(f.state) == desc && f.tails_intact(),
            "selected_out/output alias rejection changed caller storage");
  }
  {
    RuntimeFixture f(kRuntimeSmallShape, 3, 0);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    const RuntimeFixture before = f;
    const StateDesc desc = state_desc(f.state);
    const auto selected_out = std::span<std::int32_t>(
        work.attention.selected.data(), f.selected_rows);
    rejects_invalid([&] {
      (void)invoke_publish_parts(f.input_span(), f.p, f.state, params, work,
                                 f.hidden_out, f.current_kv_out, selected_out,
                                 nullptr, private_shape(f));
    });
    require(f.readonly_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                state_desc(f.state) == desc && f.tails_intact(),
            "selected_out/work alias rejection changed caller storage");
  }

  // A placed state object whose span overlaps the object's own storage.
  {
    RuntimeFixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::int32_t> selected(f.selected_rows + runtime_test::kPad,
                                       runtime_test::kFillI32);
    const std::size_t words = f.shape.head_dim;
    std::vector<std::uint64_t> storage(
        (sizeof(State) + words * sizeof(std::uint32_t)) / 8 + 8, 0);
    auto* raw = reinterpret_cast<std::byte*>(storage.data());
    auto* placed = new (raw) State(f.state);
    placed->pending_kv_bits = {reinterpret_cast<std::uint32_t*>(raw), words};
    const RuntimeFixture before = f;
    const StateDesc desc = state_desc(*placed);
    rejects_invalid([&] {
      (void)invoke_publish_parts(f.input_span(), f.p, *placed, params, work,
                                 f.hidden_out, f.current_kv_out, selected,
                                 nullptr, private_shape(f));
    });
    require(f.readonly_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                state_desc(*placed) == desc && f.tails_intact(),
            "state-object alias rejection changed caller storage");
  }

  // The complete state range, including unused capacity tails, is protected.
  {
    RuntimeFixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::int32_t> selected(f.selected_rows + runtime_test::kPad,
                                       runtime_test::kFillI32);
    work.hidden_bf16 = {f.state.swa_bf16.data() +
                            f.local_rows_before * f.shape.head_dim,
                        f.shape.dim};
    const RuntimeFixture before = f;
    const StateDesc desc = state_desc(f.state);
    rejects_invalid([&] {
      (void)invoke_publish_parts(f.input_span(), f.p, f.state, params, work,
                                 f.hidden_out, f.current_kv_out, selected,
                                 nullptr, private_shape(f));
    });
    require(f.readonly_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                state_desc(f.state) == desc && f.tails_intact(),
            "state tail/work alias rejection changed caller storage");
  }

  // Only the padded tail of a formal output is overlapped; the complete formal
  // output range is still protected even though the effective prefix is not.
  {
    RuntimeFixture f(kRuntimeSmallShape, 1, 0);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::int32_t> selected(f.selected_rows + runtime_test::kPad,
                                       runtime_test::kFillI32);
    const RuntimeFixture before = f;
    const StateDesc desc = state_desc(f.state);
    const auto selected_out = std::span<std::int32_t>(
        reinterpret_cast<std::int32_t*>(f.hidden_out.data() + f.shape.dim), 1);
    rejects_invalid([&] {
      (void)invoke_publish_parts(f.input_span(), f.p, f.state, params, work,
                                 f.hidden_out, f.current_kv_out, selected_out,
                                 nullptr, private_shape(f));
    });
    require(f.readonly_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                state_desc(f.state) == desc && f.tails_intact(),
            "selected_out/formal-tail alias rejection changed storage");
  }

  // M=0 still preflights the complete non-empty selected_out range.
  {
    RuntimeFixture f(kRuntimeSmallShape, 0, 0);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::int32_t> unused(runtime_test::kPad,
                                     runtime_test::kFillI32);
    const RuntimeFixture before = f;
    const StateDesc desc = state_desc(f.state);
    const auto selected_out = std::span<std::int32_t>(
        reinterpret_cast<std::int32_t*>(f.hidden_out.data()), 2);
    rejects_invalid([&] {
      (void)invoke_publish_parts(f.input_span(), f.p, f.state, params, work,
                                 f.hidden_out, f.current_kv_out, selected_out,
                                 nullptr, private_shape(f));
    });
    require(f.readonly_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                state_desc(f.state) == desc && f.tails_intact(),
            "M=0 selected_out range preflight changed storage");
  }

  // selected_out is separate from the complete state payload, read-only input
  // material and trace observation.
  {
    RuntimeFixture f(kRuntimeSmallShape, 3, 0);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::int32_t> selected(f.selected_rows + runtime_test::kPad,
                                       runtime_test::kFillI32);
    const RuntimeFixture before = f;
    const StateDesc desc = state_desc(f.state);
    const auto selected_out = std::span<std::int32_t>(
        reinterpret_cast<std::int32_t*>(f.state.pending_kv_bits.data()),
        f.selected_rows);
    rejects_invalid([&] {
      (void)invoke_publish_parts(f.input_span(), f.p, f.state, params, work,
                                 f.hidden_out, f.current_kv_out, selected_out,
                                 nullptr, private_shape(f));
    });
    require(f.readonly_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                state_desc(f.state) == desc && f.tails_intact(),
            "selected_out/state payload alias rejection changed storage");
  }
  {
    RuntimeFixture f(kRuntimeSmallShape, 3, 0);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::int32_t> selected(f.selected_rows + runtime_test::kPad,
                                       runtime_test::kFillI32);
    const RuntimeFixture before = f;
    const StateDesc desc = state_desc(f.state);
    const auto selected_out = std::span<std::int32_t>(
        reinterpret_cast<std::int32_t*>(
            const_cast<std::uint16_t*>(f.input.data())),
        f.selected_rows);
    rejects_invalid([&] {
      (void)invoke_publish_parts(f.input_span(), f.p, f.state, params, work,
                                 f.hidden_out, f.current_kv_out, selected_out,
                                 nullptr, private_shape(f));
    });
    require(f.readonly_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                state_desc(f.state) == desc && f.tails_intact(),
            "selected_out/read-only alias rejection changed storage");
  }
  {
    RuntimeFixture f(kRuntimeSmallShape, 3, 0);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    PublishTrace trace{.latent_bf16 = f.t_latent};
    std::vector<std::int32_t> selected(f.selected_rows + runtime_test::kPad,
                                       runtime_test::kFillI32);
    const RuntimeFixture before = f;
    const StateDesc desc = state_desc(f.state);
    const auto selected_out = std::span<std::int32_t>(
        reinterpret_cast<std::int32_t*>(f.t_latent.data()),
        f.selected_rows);
    rejects_invalid([&] {
      (void)invoke_publish_parts(f.input_span(), f.p, f.state, params, work,
                                 f.hidden_out, f.current_kv_out, selected_out,
                                 &trace, private_shape(f));
    });
    require(f.readonly_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                f.trace_equal(before) && state_desc(f.state) == desc &&
                f.tails_intact(),
            "selected_out/trace alias rejection changed storage");
  }

  // Exact adjacency of hidden and current outputs is legal.
  RuntimeFixture f(kRuntimeSmallShape, 3, 0);
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  std::vector<std::int32_t> selected(f.selected_rows + runtime_test::kPad,
                                     runtime_test::kFillI32);
  std::vector<std::uint16_t> outputs(
      f.shape.dim + f.shape.head_dim + 1, runtime_test::kFill16);
  const auto selection = invoke_publish_parts(
      f.input_span(), f.p, f.state, params, work,
      std::span<std::uint16_t>(outputs.data(), f.shape.dim),
      std::span<std::uint16_t>(outputs.data() + f.shape.dim, f.shape.head_dim),
      selected, nullptr, private_shape(f));
  require(selection.selected.size() == f.selected_rows &&
              std::any_of(outputs.begin(),
                          outputs.begin() +
                              static_cast<std::ptrdiff_t>(f.shape.dim),
                          [](std::uint16_t value) {
                            return value != runtime_test::kFill16;
                          }),
          "exact publish output adjacency was rejected");
}

// ---------------------------------------------------------------- Runtime

void make_reuse_overflow(ReuseParams& params) {
  fill_span(params.projection.wq_a.scale_b, std::uint8_t{0xFE});
  fill_span(params.projection.wq_a.w_codes, std::uint8_t{0x7E});
}

void make_publish_overflow(RuntimeParams& params) {
  fill_span(params.attention.projection.wq_a.scale_b, std::uint8_t{0xFE});
  fill_span(params.attention.projection.wq_a.w_codes, std::uint8_t{0x7E});
}

void reuse_runtime_contract() {
  ReuseFixture failed;
  failed.reset_destinations();
  auto failed_params = failed.params();
  auto failed_work = failed.workspace_full();
  ReuseTrace failed_trace = failed.trace_full<ReuseTrace>();
  const auto saved_codes =
      copy_span(failed_params.projection.wq_a.w_codes);
  const auto saved_scales =
      copy_span(failed_params.projection.wq_a.scale_b);
  make_reuse_overflow(failed_params);
  const ReuseFixture before = failed;
  try {
    rejects_invalid([&] {
      invoke_reuse_parts(failed.input_span(), failed.p, failed.history(),
                         failed.selection(), failed_params, failed_work,
                         failed.hidden_full(), failed.current_full(),
                         &failed_trace, reuse_shape(failed));
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("Reuse runtime failure: ") +
                             error.what());
  }
  require(failed.external_equal(before) && failed.formal_equal(before) &&
              failed.tails_intact(),
          "Reuse runtime failure changed protected storage");

  restore_span(failed_params.projection.wq_a.w_codes, saved_codes);
  restore_span(failed_params.projection.wq_a.scale_b, saved_scales);

  ReuseFixture expected;
  expected.reset_destinations();
  auto expected_params = expected.params();
  auto expected_work = expected.workspace_full();
  ReuseTrace expected_trace = expected.trace_full<ReuseTrace>();
  invoke_reuse_parts(expected.input_span(), expected.p, expected.history(),
                     expected.selection(), expected_params, expected_work,
                     expected.hidden_full(), expected.current_full(),
                     &expected_trace, reuse_shape(expected));

  auto retry_work = failed.workspace_full();
  ReuseTrace retry_trace = failed.trace_full<ReuseTrace>();
  invoke_reuse_parts(failed.input_span(), failed.p, failed.history(),
                     failed.selection(), failed_params, retry_work,
                     failed.hidden_full(), failed.current_full(), &retry_trace,
                     reuse_shape(failed));
  require(failed.output_equal(expected) && failed.trace_equal(expected),
          "Reuse retry after runtime failure differs from the no-failure path");

  // A reduced certification budget fails inside the shared RoPE core.
  ReuseFixture exhausted;
  exhausted.reset_destinations();
  auto exhausted_params = exhausted.params();
  auto exhausted_work = exhausted.workspace_full();
  ReuseTrace exhausted_trace = exhausted.trace_full<ReuseTrace>();
  const ReuseFixture exhausted_before = exhausted;
  try {
    rejects_runtime([&] {
      invoke_reuse_parts(exhausted.input_span(), exhausted.p,
                         exhausted.history(), exhausted.selection(),
                         exhausted_params, exhausted_work,
                         exhausted.hidden_full(), exhausted.current_full(),
                         &exhausted_trace, reuse_shape(exhausted), 1);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("Reuse exhaustion: ") +
                             error.what());
  }
  require(exhausted.external_equal(exhausted_before) &&
              exhausted.formal_equal(exhausted_before) &&
              exhausted.tails_intact(),
          "Reuse exhaustion changed protected storage");

  ReuseFixture exhausted_expected;
  exhausted_expected.reset_destinations();
  auto exhausted_expected_params = exhausted_expected.params();
  auto exhausted_expected_work = exhausted_expected.workspace_full();
  ReuseTrace exhausted_expected_trace =
      exhausted_expected.trace_full<ReuseTrace>();
  invoke_reuse_parts(
      exhausted_expected.input_span(), exhausted_expected.p,
      exhausted_expected.history(), exhausted_expected.selection(),
      exhausted_expected_params, exhausted_expected_work,
      exhausted_expected.hidden_full(), exhausted_expected.current_full(),
      &exhausted_expected_trace, reuse_shape(exhausted_expected));

  auto exhausted_retry_work = exhausted.workspace_full();
  ReuseTrace exhausted_retry_trace = exhausted.trace_full<ReuseTrace>();
  invoke_reuse_parts(exhausted.input_span(), exhausted.p, exhausted.history(),
                     exhausted.selection(), exhausted_params,
                     exhausted_retry_work, exhausted.hidden_full(),
                     exhausted.current_full(), &exhausted_retry_trace,
                     reuse_shape(exhausted));
  require(exhausted.output_equal(exhausted_expected) &&
              exhausted.trace_equal(exhausted_expected),
          "Reuse retry after exhaustion differs from the no-failure path");
}

void publish_runtime_contract() {
  RuntimeFixture failed(kRuntimeSmallShape, 1, 0);
  failed.reset_destinations();
  auto failed_params = failed.params();
  auto failed_work = failed.workspace_full();
  PublishTrace failed_trace{.latent_bf16 = failed.t_latent};
  std::vector<std::int32_t> failed_selected(
      failed.selected_rows + runtime_test::kPad, runtime_test::kFillI32);
  const auto saved_codes =
      copy_span(failed_params.attention.projection.wq_a.w_codes);
  const auto saved_scales =
      copy_span(failed_params.attention.projection.wq_a.scale_b);
  make_publish_overflow(failed_params);
  const RuntimeFixture before = failed;
  const StateDesc desc = state_desc(failed.state);
  const std::vector<std::int32_t> selected_before = failed_selected;
  try {
    rejects_invalid([&] {
      (void)invoke_publish_parts(
          failed.input_span(), failed.p, failed.state, failed_params,
          failed_work, failed.hidden_out, failed.current_kv_out,
          failed_selected, &failed_trace, private_shape(failed));
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("publish runtime failure: ") +
                             error.what());
  }
  require(failed.external_equal(before) && failed.readonly_equal(before) &&
              failed.output_equal(before) && state_desc(failed.state) == desc &&
              failed_selected == selected_before && failed.tails_intact(),
          "publish runtime failure changed protected storage");

  restore_span(failed_params.attention.projection.wq_a.w_codes, saved_codes);
  restore_span(failed_params.attention.projection.wq_a.scale_b, saved_scales);

  RuntimeFixture expected(kRuntimeSmallShape, 1, 0);
  expected.reset_destinations();
  auto expected_params = expected.params();
  auto expected_work = expected.workspace_full();
  std::vector<std::int32_t> expected_selected(
      expected.selected_rows + runtime_test::kPad, runtime_test::kFillI32);
  const Selection expected_selection = invoke_publish_parts(
      expected.input_span(), expected.p, expected.state, expected_params,
      expected_work, expected.hidden_out, expected.current_kv_out,
      expected_selected, nullptr, private_shape(expected));

  auto retry_work = failed.workspace_full();
  std::vector<std::int32_t> retry_selected =
      std::vector<std::int32_t>(failed.selected_rows + runtime_test::kPad,
                                runtime_test::kFillI32);
  const Selection retry_selection = invoke_publish_parts(
      failed.input_span(), failed.p, failed.state, failed_params, retry_work,
      failed.hidden_out, failed.current_kv_out, retry_selected, nullptr,
      private_shape(failed));
  require(failed.state_equal(expected) && failed.output_equal(expected) &&
              retry_selection.position == expected_selection.position &&
              retry_selection.visible_rows ==
                  expected_selection.visible_rows &&
              std::equal(retry_selection.selected.begin(),
                         retry_selection.selected.end(),
                         expected_selection.selected.begin()),
          "publish retry after runtime failure differs from the no-failure path");

  RuntimeFixture exhausted(kRuntimeSmallShape, 2, 0);
  exhausted.reset_destinations();
  auto exhausted_params = exhausted.params();
  auto exhausted_work = exhausted.workspace_full();
  std::vector<std::int32_t> exhausted_selected(
      exhausted.selected_rows + runtime_test::kPad, runtime_test::kFillI32);
  const RuntimeFixture exhausted_before = exhausted;
  const StateDesc exhausted_desc = state_desc(exhausted.state);
  const std::vector<std::int32_t> exhausted_selected_before =
      exhausted_selected;
  try {
    rejects_runtime([&] {
      (void)invoke_publish_parts(
          exhausted.input_span(), exhausted.p, exhausted.state,
          exhausted_params, exhausted_work, exhausted.hidden_out,
          exhausted.current_kv_out, exhausted_selected, nullptr,
          private_shape(exhausted), 1);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("publish exhaustion: ") +
                             error.what());
  }
  require(exhausted.external_equal(exhausted_before) &&
              exhausted.readonly_equal(exhausted_before) &&
              exhausted.output_equal(exhausted_before) &&
              exhausted_selected == exhausted_selected_before &&
              state_desc(exhausted.state) == exhausted_desc &&
              exhausted.tails_intact(),
          "publish exhaustion changed protected storage");

  RuntimeFixture expected_exhausted(kRuntimeSmallShape, 2, 0);
  expected_exhausted.reset_destinations();
  auto expected_exhausted_params = expected_exhausted.params();
  auto expected_exhausted_work = expected_exhausted.workspace_full();
  std::vector<std::int32_t> expected_exhausted_selected(
      expected_exhausted.selected_rows + runtime_test::kPad,
      runtime_test::kFillI32);
  const Selection expected_exhausted_selection = invoke_publish_parts(
      expected_exhausted.input_span(), expected_exhausted.p,
      expected_exhausted.state, expected_exhausted_params,
      expected_exhausted_work, expected_exhausted.hidden_out,
      expected_exhausted.current_kv_out, expected_exhausted_selected, nullptr,
      private_shape(expected_exhausted));

  auto exhausted_retry_work = exhausted.workspace_full();
  std::vector<std::int32_t> exhausted_retry_selected(
      exhausted.selected_rows + runtime_test::kPad, runtime_test::kFillI32);
  const Selection exhausted_retry_selection = invoke_publish_parts(
      exhausted.input_span(), exhausted.p, exhausted.state, exhausted_params,
      exhausted_retry_work, exhausted.hidden_out, exhausted.current_kv_out,
      exhausted_retry_selected, nullptr, private_shape(exhausted));
  require(exhausted.state_equal(expected_exhausted) &&
              exhausted.output_equal(expected_exhausted) &&
              exhausted_retry_selection.position ==
                  expected_exhausted_selection.position &&
              exhausted_retry_selection.visible_rows ==
                  expected_exhausted_selection.visible_rows &&
              std::equal(exhausted_retry_selection.selected.begin(),
                         exhausted_retry_selection.selected.end(),
                         expected_exhausted_selection.selected.begin()),
          "publish retry after exhaustion differs from the no-failure path");
}

// ------------------------------------------------------------------ Range

void range_contract() {
  const auto near_max = std::numeric_limits<std::uintptr_t>::max() - 3;
  rejects_invalid([&] {
    detail::check_compressed_attention_range(near_max, 4,
                                             sizeof(std::uint16_t));
  });
  rejects_invalid([&] {
    detail::check_compressed_attention_range(
        0, std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) + 1,
        sizeof(std::uint16_t));
  });
  rejects_invalid(
      [&] { detail::check_compressed_attention_range(0, 1, 0); });

  ReuseFixture f;
  f.reset_destinations();
  const ReuseFixture before = f;
  detail::check_compressed_attention_range(
      reinterpret_cast<std::uintptr_t>(f.base.input.data()),
      f.base.input.size(), sizeof(std::uint16_t));
  require(f.full_equal(before), "metadata-only range probe changed storage");
}

// --------------------------------------------------------------- Resource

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

  bool array = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t) = &::operator new[];
      void (*volatile release)(void*) noexcept = &::operator delete[];
      void* pointer = allocate(48);
      release(pointer);
    });
  } catch (const std::runtime_error&) {
    array = true;
  }
  require(array, "array allocation positive control failed");

  bool aligned = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t, std::align_val_t) =
          static_cast<void* (*)(std::size_t, std::align_val_t)>(&::operator new);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(
              &::operator delete);
      void* pointer = allocate(64, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned = true;
  }
  require(aligned, "aligned allocation positive control failed");

  bool aligned_array = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t, std::align_val_t) =
          static_cast<void* (*)(std::size_t, std::align_val_t)>(
              &::operator new[]);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(
              &::operator delete[]);
      void* pointer = allocate(96, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned_array = true;
  }
  require(aligned_array, "aligned array allocation positive control failed");
}

void* stack_probe(void* argument) {
  auto* result = static_cast<std::string*>(argument);
  try {
    ReuseFixture ordinary;
    ordinary.reset_destinations();
    invoke_reuse(ordinary, false);
    ReuseFixture traced;
    traced.reset_destinations();
    invoke_reuse(traced, true);

    RuntimeFixture publish(kRuntimeSmallShape, 3, 0);
    publish.reset_destinations();
    std::vector<std::int32_t> selected(
        publish.selected_rows + runtime_test::kPad, runtime_test::kFillI32);
    (void)invoke_publish(publish, false, selected);

    RuntimeFixture traced_publish(kRuntimeSmallShape, 3, 0);
    traced_publish.reset_destinations();
    std::vector<std::int32_t> traced_selected(
        traced_publish.selected_rows + runtime_test::kPad,
        runtime_test::kFillI32);
    (void)invoke_publish(traced_publish, true, traced_selected);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  allocation_positive_controls();

  ReuseFixture ordinary;
  ordinary.reset_destinations();
  auto ordinary_params = ordinary.params();
  auto ordinary_work = ordinary.workspace_full();
  without_allocations([&] {
    invoke_reuse_parts(ordinary.input_span(), ordinary.p, ordinary.history(),
                       ordinary.selection(), ordinary_params, ordinary_work,
                       ordinary.hidden_full(), ordinary.current_full(), nullptr,
                       reuse_shape(ordinary));
  });

  ReuseFixture traced;
  traced.reset_destinations();
  auto traced_params = traced.params();
  auto traced_work = traced.workspace_full();
  ReuseTrace trace = traced.trace_full<ReuseTrace>();
  without_allocations([&] {
    invoke_reuse_parts(traced.input_span(), traced.p, traced.history(),
                       traced.selection(), traced_params, traced_work,
                       traced.hidden_full(), traced.current_full(), &trace,
                       reuse_shape(traced));
  });

  RuntimeFixture publish(kRuntimeSmallShape, 3, 0);
  publish.reset_destinations();
  auto publish_params = publish.params();
  auto publish_work = publish.workspace_full();
  std::vector<std::int32_t> selected(publish.selected_rows +
                                         runtime_test::kPad,
                                     runtime_test::kFillI32);
  without_allocations([&] {
    (void)invoke_publish_parts(
        publish.input_span(), publish.p, publish.state, publish_params,
        publish_work, publish.hidden_out, publish.current_kv_out, selected,
        nullptr, private_shape(publish));
  });

  RuntimeFixture traced_publish(kRuntimeSmallShape, 3, 0);
  traced_publish.reset_destinations();
  auto traced_publish_params = traced_publish.params();
  auto traced_publish_work = traced_publish.workspace_full();
  PublishTrace publish_trace{.latent_bf16 = traced_publish.t_latent};
  std::vector<std::int32_t> traced_selected(
      traced_publish.selected_rows + runtime_test::kPad,
      runtime_test::kFillI32);
  without_allocations([&] {
    (void)invoke_publish_parts(
        traced_publish.input_span(), traced_publish.p, traced_publish.state,
        traced_publish_params, traced_publish_work, traced_publish.hidden_out,
        traced_publish.current_kv_out, traced_selected, &publish_trace,
        private_shape(traced_publish));
  });

  pthread_attr_t attributes;
  require(::pthread_attr_init(&attributes) == 0, "stack attributes failed");
  require(::pthread_attr_setstacksize(&attributes, 256 * 1024) == 0,
          "stack size failed");
  pthread_t thread;
  std::string error;
  const int created = ::pthread_create(&thread, &attributes, stack_probe,
                                       &error);
  require(::pthread_attr_destroy(&attributes) == 0,
          "stack attribute destroy failed");
  require(created == 0, "bounded-stack probe thread failed");
  require(::pthread_join(thread, nullptr) == 0,
          "bounded-stack probe join failed");
  require(error.empty(), "bounded-stack probe: " + error);
}

// ------------------------------------------------------------ Environment

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 2> kFlush = {0x0000u, 0x8040u};
  const compressed_attention_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base = (saved & ~0xE07Fu) | 0x1F80u | 0x8040u | 0x3Fu;

  ReuseFixture base_ordinary;
  base_ordinary.reset_destinations();
  with_csr(base, [&] { invoke_reuse(base_ordinary, false); });
  ReuseFixture base_traced;
  base_traced.reset_destinations();
  with_csr(base, [&] { invoke_reuse(base_traced, true); });

  RuntimeFixture base_publish(kRuntimeSmallShape, 3, 0);
  base_publish.reset_destinations();
  std::vector<std::int32_t> base_selected(
      base_publish.selected_rows + runtime_test::kPad,
      runtime_test::kFillI32);
  Selection base_publication{};
  with_csr(base, [&] {
    base_publication = invoke_publish(base_publish, false, base_selected);
  });
  RuntimeFixture base_publish_traced(kRuntimeSmallShape, 3, 0);
  base_publish_traced.reset_destinations();
  std::vector<std::int32_t> base_traced_selected(
      base_publish_traced.selected_rows + runtime_test::kPad,
      runtime_test::kFillI32);
  Selection base_traced_publication{};
  with_csr(base, [&] {
    base_traced_publication =
        invoke_publish(base_publish_traced, true, base_traced_selected);
  });

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      const unsigned setting =
          (saved & ~0xE07Fu) | 0x1F80u | rounding | flush | 0x3Fu;
      std::cout << "P0054 environment: rounding=" << std::hex << rounding
                << " flush=" << flush << std::dec << '\n'
                << std::flush;

      for (const bool observed : {false, true}) {
        ReuseFixture success;
        success.reset_destinations();
        with_csr(setting, [&] { invoke_reuse(success, observed); });
        require(success.output_equal(base_ordinary) &&
                    (!observed || success.trace_equal(base_traced)),
                "Reuse success depends on the floating-point environment");

        ReuseFixture invalid;
        invalid.reset_destinations();
        auto invalid_params = invalid.params();
        auto invalid_work = invalid.workspace_full();
        ReuseTrace invalid_trace = invalid.trace_full<ReuseTrace>();
        invalid.selected[0] = -1;
        const ReuseFixture invalid_before = invalid;
        with_csr(setting, [&] {
          rejects_invalid([&] {
            invoke_reuse_parts(invalid.input_span(), invalid.p,
                               invalid.history(), invalid.selection(),
                               invalid_params, invalid_work,
                               invalid.hidden_full(), invalid.current_full(),
                               observed ? &invalid_trace : nullptr,
                               reuse_shape(invalid));
          });
        });
        require(invalid.external_equal(invalid_before) &&
                    invalid.formal_equal(invalid_before) &&
                    invalid.tails_intact(),
                "Reuse rejection changed storage under an environment mode");

        ReuseFixture numeric;
        numeric.reset_destinations();
        auto numeric_params = numeric.params();
        auto numeric_work = numeric.workspace_full();
        ReuseTrace numeric_trace = numeric.trace_full<ReuseTrace>();
        make_reuse_overflow(numeric_params);
        const ReuseFixture numeric_before = numeric;
        with_csr(setting, [&] {
          rejects_invalid([&] {
            invoke_reuse_parts(numeric.input_span(), numeric.p,
                               numeric.history(), numeric.selection(),
                               numeric_params, numeric_work,
                               numeric.hidden_full(), numeric.current_full(),
                               observed ? &numeric_trace : nullptr,
                               reuse_shape(numeric));
          });
        });
        require(numeric.external_equal(numeric_before) &&
                    numeric.formal_equal(numeric_before) &&
                    numeric.tails_intact(),
                "Reuse runtime failure changed storage under an environment mode");

        ReuseFixture exhausted;
        exhausted.reset_destinations();
        auto exhausted_params = exhausted.params();
        auto exhausted_work = exhausted.workspace_full();
        ReuseTrace exhausted_trace = exhausted.trace_full<ReuseTrace>();
        const ReuseFixture exhausted_before = exhausted;
        with_csr(setting, [&] {
          rejects_runtime([&] {
            invoke_reuse_parts(exhausted.input_span(), exhausted.p,
                               exhausted.history(), exhausted.selection(),
                               exhausted_params, exhausted_work,
                               exhausted.hidden_full(),
                               exhausted.current_full(),
                               observed ? &exhausted_trace : nullptr,
                               reuse_shape(exhausted), 1);
          });
        });
        require(exhausted.external_equal(exhausted_before) &&
                    exhausted.formal_equal(exhausted_before) &&
                    exhausted.tails_intact(),
                "Reuse exhaustion changed storage under an environment mode");
      }

      for (const bool observed : {false, true}) {
        RuntimeFixture success(kRuntimeSmallShape, 3, 0);
        success.reset_destinations();
        std::vector<std::int32_t> selected(
            success.selected_rows + runtime_test::kPad,
            runtime_test::kFillI32);
        Selection publication{};
        with_csr(setting, [&] {
          publication = invoke_publish(success, observed, selected);
        });
        const Selection& reference =
            observed ? base_traced_publication : base_publication;
        const RuntimeFixture& reference_fixture =
            observed ? base_publish_traced : base_publish;
        require(success.state_equal(reference_fixture) &&
                    success.output_equal(reference_fixture) &&
                    publication.position == reference.position &&
                    publication.visible_rows == reference.visible_rows &&
                    std::equal(publication.selected.begin(),
                               publication.selected.end(),
                               reference.selected.begin()),
                "publish success depends on the floating-point environment");

        RuntimeFixture invalid(kRuntimeSmallShape, 3, 0);
        invalid.reset_destinations();
        auto invalid_params = invalid.params();
        auto invalid_work = invalid.workspace_full();
        PublishTrace invalid_trace{.latent_bf16 = invalid.t_latent};
        std::vector<std::int32_t> invalid_selected(
            invalid.selected_rows + runtime_test::kPad,
            runtime_test::kFillI32);
        invalid.state.next_position = invalid.p + 1;
        const RuntimeFixture invalid_before = invalid;
        const StateDesc invalid_desc = state_desc(invalid.state);
        const std::vector<std::int32_t> invalid_selected_before =
            invalid_selected;
        with_csr(setting, [&] {
          rejects_invalid([&] {
            (void)invoke_publish_parts(
                invalid.input_span(), invalid.p, invalid.state, invalid_params,
                invalid_work, invalid.hidden_out, invalid.current_kv_out,
                invalid_selected, observed ? &invalid_trace : nullptr,
                private_shape(invalid));
          });
        });
        require(invalid.readonly_equal(invalid_before) &&
                    invalid.workspace_equal(invalid_before) &&
                    invalid.output_equal(invalid_before) &&
                    invalid.trace_equal(invalid_before) &&
                    state_desc(invalid.state) == invalid_desc &&
                    invalid_selected == invalid_selected_before &&
                    invalid.tails_intact(),
                "publish rejection changed storage under an environment mode");

        RuntimeFixture numeric(kRuntimeSmallShape, 3, 0);
        numeric.reset_destinations();
        auto numeric_params = numeric.params();
        auto numeric_work = numeric.workspace_full();
        PublishTrace numeric_trace{.latent_bf16 = numeric.t_latent};
        std::vector<std::int32_t> numeric_selected(
            numeric.selected_rows + runtime_test::kPad,
            runtime_test::kFillI32);
        make_publish_overflow(numeric_params);
        const RuntimeFixture numeric_before = numeric;
        const StateDesc numeric_desc = state_desc(numeric.state);
        const std::vector<std::int32_t> numeric_selected_before =
            numeric_selected;
        with_csr(setting, [&] {
          rejects_invalid([&] {
            (void)invoke_publish_parts(
                numeric.input_span(), numeric.p, numeric.state, numeric_params,
                numeric_work, numeric.hidden_out, numeric.current_kv_out,
                numeric_selected, observed ? &numeric_trace : nullptr,
                private_shape(numeric));
          });
        });
        require(numeric.readonly_equal(numeric_before) &&
                    numeric.output_equal(numeric_before) &&
                    numeric.trace_equal(numeric_before) &&
                    state_desc(numeric.state) == numeric_desc &&
                    numeric_selected == numeric_selected_before &&
                    numeric.tails_intact(),
                "publish runtime failure changed protected storage under an environment mode");

        RuntimeFixture exhausted(kRuntimeSmallShape, 2, 0);
        exhausted.reset_destinations();
        auto exhausted_params = exhausted.params();
        auto exhausted_work = exhausted.workspace_full();
        PublishTrace exhausted_trace{.latent_bf16 = exhausted.t_latent};
        std::vector<std::int32_t> exhausted_selected(
            exhausted.selected_rows + runtime_test::kPad,
            runtime_test::kFillI32);
        const RuntimeFixture exhausted_before = exhausted;
        const StateDesc exhausted_desc = state_desc(exhausted.state);
        const std::vector<std::int32_t> exhausted_selected_before =
            exhausted_selected;
        with_csr(setting, [&] {
          rejects_runtime([&] {
            (void)invoke_publish_parts(
                exhausted.input_span(), exhausted.p, exhausted.state,
                exhausted_params, exhausted_work, exhausted.hidden_out,
                exhausted.current_kv_out, exhausted_selected,
                observed ? &exhausted_trace : nullptr, private_shape(exhausted),
                1);
          });
        });
        require(exhausted.readonly_equal(exhausted_before) &&
                    exhausted.output_equal(exhausted_before) &&
                    exhausted.trace_equal(exhausted_before) &&
                    state_desc(exhausted.state) == exhausted_desc &&
                    exhausted_selected == exhausted_selected_before &&
                    exhausted.tails_intact(),
                "publish exhaustion changed protected storage under an environment mode");
      }
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

}  // namespace

namespace {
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
void operator delete(void* pointer, std::size_t) noexcept {
  free_storage(pointer);
}
void operator delete[](void* pointer, std::size_t) noexcept {
  free_storage(pointer);
}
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
  if (argc == 3 && std::string_view(argv[1]) == "--suite") suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite="))
    suite = std::string_view(argv[1]).substr(8);
  else {
    std::cerr << "reuse_compressed_attention_contract: expected --suite "
                 "{contract|environment}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment") {
    std::cerr << "reuse_compressed_attention_contract: unknown or empty suite\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      stage("success");
      reuse_success_contract();
      publish_success_contract();
      stage("capacity");
      reuse_capacity_contract();
      publish_capacity_contract();
      stage("metadata");
      reuse_metadata_contract();
      publish_metadata_contract();
      stage("content");
      reuse_content_contract();
      publish_content_contract();
      stage("alias");
      reuse_alias_contract();
      publish_alias_contract();
      stage("runtime");
      reuse_runtime_contract();
      publish_runtime_contract();
      stage("range");
      range_contract();
      stage("resource");
      resource_contract();
    } else {
      environment_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0054 reuse " << suite << ": " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0054 reuse " << suite << " suite passed\n";
  return 0;
}
