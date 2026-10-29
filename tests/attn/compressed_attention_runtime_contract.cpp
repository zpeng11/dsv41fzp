// P0053 runtime contract and environment suite. The private 64/96 head shape
// performs real arithmetic through the shared core; the public model shape is
// covered by the public consumer. Each category uses one representative rather
// than a combinatorial matrix.

#include "df/attn/compressed_attention_runtime.h"
#include "compressed_attention_runtime_detail.h"
#include "compressed_attention_runtime_fixture.h"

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
using runtime_test::Fixture;
using runtime_test::Shape;
using PrivateShape = detail::CompressedAttentionShape;
using State = attn::CompressedAttentionRuntimeState;
using Params = attn::CompressedAttentionRuntimeParams;
using Work = attn::CompressedAttentionRuntimeWorkspace;
using Trace = detail::CompressedAttentionRuntimeTrace;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0053 runtime contract: " << name << '\n' << std::flush;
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
          "successful runtime step allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned previous = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
    require(_mm_getcsr() == setting,
            "runtime step changed the floating-point environment");
  } catch (...) {
    require(_mm_getcsr() == setting,
            "runtime step changed the floating-point environment on failure");
    _mm_setcsr(previous);
    throw;
  }
  _mm_setcsr(previous);
}

PrivateShape private_shape(const Fixture& f) {
  return f.template shape_value<PrivateShape>();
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
void poke(std::span<T> values, std::size_t index, U value) {
  using Value = std::remove_const_t<T>;
  const_cast<Value*>(values.data())[index] = static_cast<Value>(value);
}

template <class T>
void restore_span(std::span<const T> values, const std::vector<T>& saved) {
  std::copy(saved.begin(), saved.end(), const_cast<T*>(values.data()));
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

struct StateSnapshot {
  StateDesc desc;
  std::vector<std::uint32_t> pending_kv, pending_score;
  std::vector<std::uint8_t> main_packed, main_scales, index_packed, index_scales;
  std::vector<std::uint16_t> swa;
};

StateSnapshot snapshot_state(const State& state) {
  return {state_desc(state), copy_span(state.pending_kv_bits),
          copy_span(state.pending_score_bits),
          copy_span(state.compressed.main_packed),
          copy_span(state.compressed.main_scales),
          copy_span(state.compressed.index_packed),
          copy_span(state.compressed.index_scales),
          copy_span(state.swa_bf16)};
}

bool state_snapshot_equal(const State& state, const StateSnapshot& saved) {
  return state_desc(state) == saved.desc &&
         std::equal(state.pending_kv_bits.begin(), state.pending_kv_bits.end(),
                    saved.pending_kv.begin(), saved.pending_kv.end()) &&
         std::equal(state.pending_score_bits.begin(),
                    state.pending_score_bits.end(), saved.pending_score.begin(),
                    saved.pending_score.end()) &&
         std::equal(state.compressed.main_packed.begin(),
                    state.compressed.main_packed.end(),
                    saved.main_packed.begin(), saved.main_packed.end()) &&
         std::equal(state.compressed.main_scales.begin(),
                    state.compressed.main_scales.end(),
                    saved.main_scales.begin(), saved.main_scales.end()) &&
         std::equal(state.compressed.index_packed.begin(),
                    state.compressed.index_packed.end(),
                    saved.index_packed.begin(), saved.index_packed.end()) &&
         std::equal(state.compressed.index_scales.begin(),
                    state.compressed.index_scales.end(),
                    saved.index_scales.begin(), saved.index_scales.end()) &&
         std::equal(state.swa_bf16.begin(), state.swa_bf16.end(),
                    saved.swa.begin(), saved.swa.end());
}

void invoke_parts(std::span<const std::uint16_t> input, State& state,
                  std::uint32_t position, Params params, Work work,
                  std::span<std::uint16_t> hidden,
                  std::span<std::uint16_t> current, const Trace* trace,
                  PrivateShape shape, unsigned budget = 12288) {
  const unsigned before = _mm_getcsr();
  try {
    detail::evaluate_compressed_attention_step(
        input, position, state, params, work, hidden, current, trace, shape,
        budget);
    require(_mm_getcsr() == before, "one runtime step changed MXCSR");
  } catch (...) {
    require(_mm_getcsr() == before, "runtime failure changed MXCSR");
    throw;
  }
}

void invoke_std(Fixture& f, bool observed, unsigned budget = 12288,
                std::optional<PrivateShape> shape = std::nullopt) {
  auto params = f.params();
  auto work = f.workspace();
  Trace trace = f.trace<Trace>();
  invoke_parts(f.input_span(), f.state, f.p, params, work, f.hidden_out,
               f.current_kv_out, observed ? &trace : nullptr,
               shape.value_or(private_shape(f)), budget);
}

std::span<std::uint16_t> hidden_full(Fixture& f) {
  return {f.hidden_out.data(), f.hidden_out.size()};
}

std::span<std::uint16_t> current_full(Fixture& f) {
  return {f.current_kv_out.data(), f.current_kv_out.size()};
}

template <class Mutate>
void rejected_unchanged(std::string_view label, bool observed, Mutate mutate) {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  Trace trace = f.trace<Trace>();
  auto hidden = hidden_full(f);
  auto current = current_full(f);
  mutate(f, params, work, trace, hidden, current);
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state);
  try {
    rejects_invalid([&] {
      invoke_parts(f.input_span(), f.state, f.p, params, work, hidden, current,
                   observed ? &trace : nullptr, private_shape(f));
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) && state_snapshot_equal(f.state, state_before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.trace_equal(before) && f.state_tail_intact() &&
              f.tails_intact(),
          std::string(label) + " changed caller storage");
}

void check_window_roll(const std::vector<std::uint16_t>& before,
                       const std::vector<std::uint16_t>& after,
                       std::span<const std::uint16_t> current,
                       std::size_t head_dim, std::size_t rows) {
  for (std::size_t row = 0; row + 1 < rows; ++row) {
    const auto old = std::span<const std::uint16_t>(before)
                         .subspan((row + 1) * head_dim, head_dim);
    const auto kept = std::span<const std::uint16_t>(after)
                          .subspan(row * head_dim, head_dim);
    require(std::equal(old.begin(), old.end(), kept.begin()),
            "runtime window did not roll by one row in order");
  }
  const auto newest = std::span<const std::uint16_t>(after)
                          .subspan((rows - 1) * head_dim, head_dim);
  require(std::equal(newest.begin(), newest.end(), current.begin()),
          "runtime window did not append the current KV row");
}

void success_contract() {
  Fixture ordinary, traced;
  ordinary.reset_destinations();
  traced.reset_destinations();
  const Fixture ordinary_before = ordinary;
  const Fixture traced_before = traced;
  auto ordinary_params = ordinary.params();
  auto ordinary_work = ordinary.workspace();
  auto traced_params = traced.params();
  auto traced_work = traced.workspace();
  Trace traced_trace = traced.trace<Trace>();
  invoke_parts(ordinary.input_span(), ordinary.state, ordinary.p,
               ordinary_params, ordinary_work, ordinary.hidden_out,
               ordinary.current_kv_out, nullptr, private_shape(ordinary));
  invoke_parts(traced.input_span(), traced.state, traced.p, traced_params,
               traced_work, traced.hidden_out, traced.current_kv_out,
               &traced_trace, private_shape(traced));

  require(ordinary.state.next_position == ordinary.p + 1 &&
              traced.state.next_position == traced.p + 1,
          "successful step did not commit position + 1");
  require(ordinary.state_equal(traced) && ordinary.output_equal(traced),
          "ordinary and traced entries disagree on state or outputs");
  require(ordinary.external_equal(ordinary_before) &&
              traced.external_equal(traced_before),
          "successful step changed external read-only material");
  require(ordinary.tails_intact() && traced.tails_intact(),
          "successful step changed a state or work tail");
  require(std::equal(traced_trace.latent_bf16.begin(),
                     traced_trace.latent_bf16.end(),
                     traced_work.latent_bf16.begin()),
          "traced latent disagrees with the same-call workspace");
  require(std::equal(traced_trace.selected.begin(),
                     traced_trace.selected.end(),
                     traced_work.attention.selected.begin()),
          "traced selection disagrees with the same-call attention core");
  require(std::all_of(traced.current_prefix().begin(),
                      traced.current_prefix().end(), [](std::uint16_t bits) {
                        return (bits & 0x7F80u) != 0x7F80u;
                      }),
          "successful step returned a nonfinite current KV row");

  // p=127 crosses the first full-window eviction; p=128 is the even step. The
  // fixture's p=127 attention workspace covers both because local and selected
  // row counts are unchanged at the window boundary.
  const Shape shape{32, 32, 1, 64, 1, 32, 1, 64};
  Fixture f(shape, 127, 0);
  f.reset_destinations();
  const std::vector<std::uint8_t> main_before = f.main_packed;
  const std::vector<std::uint8_t> main_scale_before = f.main_scales;
  const std::vector<std::uint8_t> index_before = f.index_packed;
  const std::vector<std::uint8_t> index_scale_before = f.index_scales;
  const std::vector<std::uint16_t> swa_before = f.swa;
  auto params = f.params();
  auto work = f.workspace();
  Trace trace = f.trace_full<Trace>();
  invoke_parts(f.input_span(), f.state, f.p, params, work, f.hidden_out,
               f.current_kv_out, &trace, private_shape(f));
  const std::size_t head_dim = f.shape.head_dim;
  const std::size_t index_dim = f.shape.index_head_dim;
  const std::size_t main_stride = head_dim / 2;
  const std::size_t main_scale_stride = head_dim / 16;
  const std::size_t index_stride = index_dim / 2;
  const std::size_t index_scale_stride = index_dim / 32;
  require(f.state.next_position == 128,
          "window-boundary step did not advance to p+1");
  require(std::equal(main_before.begin(),
                     main_before.begin() +
                         static_cast<std::ptrdiff_t>(63 * main_stride),
                     f.main_packed.begin()) &&
              std::equal(main_scale_before.begin(),
                         main_scale_before.begin() +
                             static_cast<std::ptrdiff_t>(63 * main_scale_stride),
                         f.main_scales.begin()) &&
              std::equal(index_before.begin(),
                         index_before.begin() +
                             static_cast<std::ptrdiff_t>(63 * index_stride),
                         f.index_packed.begin()) &&
              std::equal(index_scale_before.begin(),
                         index_scale_before.begin() +
                             static_cast<std::ptrdiff_t>(63 *
                                                         index_scale_stride),
                         f.index_scales.begin()),
          "completing step rewrote the committed compressed prefix");
  check_window_roll(swa_before, f.swa, f.work_current, head_dim, 127);
  require(std::any_of(trace.latent_bf16.begin(), trace.latent_bf16.end(),
                      [](std::uint16_t bits) {
                        return bits != runtime_test::kFill16;
                      }),
          "odd step did not observe the latent");
  require(std::any_of(trace.selected.begin(), trace.selected.end(),
                      [](std::int32_t slot) {
                        return slot != runtime_test::kFillI32;
                      }),
          "odd step did not observe the selected slots");
  require(f.tails_intact(), "odd window step changed a tail");

  f.reset_destinations();
  const std::vector<std::uint16_t> latent_before = f.t_latent;
  const std::vector<std::uint8_t> main_after_odd = f.main_packed;
  const std::vector<std::uint8_t> main_scale_after_odd = f.main_scales;
  const std::vector<std::uint8_t> index_after_odd = f.index_packed;
  const std::vector<std::uint8_t> index_scale_after_odd = f.index_scales;
  const std::vector<std::uint16_t> swa_after_odd = f.swa;
  auto even_params = f.params();
  auto even_work = f.workspace();
  Trace even_trace = f.trace_full<Trace>();
  invoke_parts(f.input_span(), f.state, f.state.next_position, even_params,
               even_work, f.hidden_out, f.current_kv_out, &even_trace,
               private_shape(f));
  require(f.state.next_position == 129,
          "even step did not advance the runtime position");
  require(f.t_latent == latent_before,
          "even step changed the complete latent observation range");
  require(f.main_packed == main_after_odd &&
              f.main_scales == main_scale_after_odd &&
              f.index_packed == index_after_odd &&
              f.index_scales == index_scale_after_odd,
          "even step changed the committed compressed prefix");
  check_window_roll(swa_after_odd, f.swa, f.work_current, head_dim, 127);
  require(std::any_of(even_trace.selected.begin(), even_trace.selected.end(),
                      [](std::int32_t slot) {
                        return slot != runtime_test::kFillI32;
                      }),
          "even step did not observe selected slots");
  require(f.tails_intact(), "even window step changed a tail");
}

void capacity_contract() {
  const Shape shape{32, 32, 1, 64, 1, 32, 1, 64};
  const std::size_t L = shape.head_dim;
  const std::size_t I = shape.index_head_dim;
  const std::size_t D = shape.dim;

  using Span = std::span<std::uint16_t>;
  rejected_unchanged("pending kv short", false,
                     [&](Fixture& f, Params&, Work&, Trace&, Span&, Span&) {
                       f.state.pending_kv_bits =
                           f.state.pending_kv_bits.first(L - 1);
                     });
  rejected_unchanged("pending score short", false,
                     [&](Fixture& f, Params&, Work&, Trace&, Span&, Span&) {
                       f.state.pending_score_bits =
                           f.state.pending_score_bits.first(L - 1);
                     });
  rejected_unchanged("pending extra capacity", false,
                     [&](Fixture& f, Params&, Work&, Trace&, Span&, Span&) {
                       f.state.pending_kv_bits = {f.pending_kv.data(), L + 1};
                     });
  rejected_unchanged("state main packed short", false,
                     [&](Fixture& f, Params&, Work&, Trace&, Span&, Span&) {
                       f.state.compressed.main_packed =
                           f.state.compressed.main_packed.first(
                               f.next_rows * (L / 2) - 1);
                     });
  rejected_unchanged("state main scales short", false,
                     [&](Fixture& f, Params&, Work&, Trace&, Span&, Span&) {
                       f.state.compressed.main_scales =
                           f.state.compressed.main_scales.first(
                               f.next_rows * (L / 16) - 1);
                     });
  rejected_unchanged("state index packed short", false,
                     [&](Fixture& f, Params&, Work&, Trace&, Span&, Span&) {
                       f.state.compressed.index_packed =
                           f.state.compressed.index_packed.first(
                               f.next_rows * (I / 2) - 1);
                     });
  rejected_unchanged("state index scales short", false,
                     [&](Fixture& f, Params&, Work&, Trace&, Span&, Span&) {
                       f.state.compressed.index_scales =
                           f.state.compressed.index_scales.first(
                               f.next_rows * (I / 32) - 1);
                     });
  rejected_unchanged("state swa short", false,
                     [&](Fixture& f, Params&, Work&, Trace&, Span&, Span&) {
                       f.state.swa_bf16 = f.state.swa_bf16.first(
                           f.local_rows_after * L - 1);
                     });
  rejected_unchanged("compressor workspace short", false,
                     [&](Fixture& f, Params&, Work& work, Trace&, Span&,
                         Span&) {
                       (void)f;
                       work.compressor.kv_projected_bits =
                           work.compressor.kv_projected_bits.first(L - 1);
                     });
  rejected_unchanged("compressed-kv workspace short", false,
                     [&](Fixture& f, Params&, Work& work, Trace&, Span&,
                         Span&) {
                       (void)f;
                       work.compressed_kv.wk.accumulator_bits =
                           work.compressed_kv.wk.accumulator_bits.first(I - 1);
                     });
  rejected_unchanged("attention workspace short", false,
                     [&](Fixture&, Params&, Work& work, Trace&, Span&,
                         Span&) {
                       work.attention.selected =
                           work.attention.selected.first(
                               work.attention.selected.size() - 1);
                     });
  rejected_unchanged("next pending short", false,
                     [&](Fixture&, Params&, Work& work, Trace&, Span&,
                         Span&) {
                       work.next_pending_kv_bits =
                           work.next_pending_kv_bits.first(L - 1);
                     });
  rejected_unchanged("next pending score short", false,
                     [&](Fixture&, Params&, Work& work, Trace&, Span&,
                         Span&) {
                       work.next_pending_score_bits =
                           work.next_pending_score_bits.first(L - 1);
                     });
  rejected_unchanged("latent short", false,
                     [&](Fixture&, Params&, Work& work, Trace&, Span&,
                         Span&) {
                       work.latent_bf16 = work.latent_bf16.first(L - 1);
                     });
  rejected_unchanged("new row short", false,
                     [&](Fixture&, Params&, Work& work, Trace&, Span&,
                         Span&) {
                       work.new_rows.main_packed =
                           work.new_rows.main_packed.first(L / 2 - 1);
                     });
  rejected_unchanged("work hidden short", false,
                     [&](Fixture&, Params&, Work& work, Trace&, Span&,
                         Span&) {
                       work.hidden_bf16 = work.hidden_bf16.first(D - 1);
                     });
  rejected_unchanged("work current short", false,
                     [&](Fixture&, Params&, Work& work, Trace&, Span&,
                         Span&) {
                       work.current_kv_bf16 =
                           work.current_kv_bf16.first(L - 1);
                     });
  rejected_unchanged("formal hidden short", false,
                     [&](Fixture&, Params&, Work&, Trace&, Span& hidden,
                         Span&) { hidden = hidden.first(D - 1); });
  rejected_unchanged("formal current short", false,
                     [&](Fixture&, Params&, Work&, Trace&, Span&,
                         Span& current) { current = current.first(L - 1); });
  rejected_unchanged("trace latent short", true,
                     [&](Fixture&, Params&, Work&, Trace& trace, Span&, Span&) {
                       trace.latent_bf16 = trace.latent_bf16.first(L - 1);
                     });
  rejected_unchanged("trace selected short", true,
                     [&](Fixture&, Params&, Work&, Trace& trace, Span&, Span&) {
                       trace.selected =
                           trace.selected.first(trace.selected.size() - 1);
                     });

  Fixture f(shape, 1, 2);
  f.reset_destinations();
  const std::vector<std::uint8_t> extra_main = f.main_packed;
  auto params = f.params();
  auto work = f.workspace();
  Trace trace = f.trace<Trace>();
  invoke_parts(f.input_span(), f.state, f.p, params, work, f.hidden_out,
               f.current_kv_out, &trace, private_shape(f));
  require(f.state.next_position == 2 && f.state_tail_intact(),
          "extra state capacity was rejected or its unused row changed");
  const std::size_t extra_offset = f.next_rows * (L / 2);
  require(std::equal(f.main_packed.begin() +
                         static_cast<std::ptrdiff_t>(extra_offset),
                     f.main_packed.end(),
                     extra_main.begin() +
                         static_cast<std::ptrdiff_t>(extra_offset)),
          "unused state capacity row changed");
}

void metadata_contract() {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  const Fixture before = f;

  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, 0, params, work, f.hidden_out,
                 f.current_kv_out, nullptr, private_shape(f));
  });
  require(f.full_equal(before), "position mismatch changed storage");

  Fixture terminal = f;
  auto terminal_params = terminal.params();
  auto terminal_work = terminal.workspace();
  terminal.state.next_position = attn::kCompressedKvContext;
  const Fixture terminal_before = terminal;
  rejects_invalid([&] {
    invoke_parts(terminal.input_span(), terminal.state,
                 attn::kCompressedKvContext, terminal_params, terminal_work,
                 terminal.hidden_out, terminal.current_kv_out, nullptr,
                 private_shape(terminal));
  });
  require(terminal.full_equal(terminal_before),
          "terminal context position changed storage");
  terminal.state.next_position = attn::kCompressedKvContext + 1;
  const StateSnapshot terminal_state = snapshot_state(terminal.state);
  rejects_invalid([&] {
    invoke_parts(terminal.input_span(), terminal.state,
                 attn::kCompressedKvContext + 1, terminal_params,
                 terminal_work, terminal.hidden_out, terminal.current_kv_out,
                 nullptr, private_shape(terminal));
  });
  require(state_snapshot_equal(terminal.state, terminal_state) &&
              terminal.external_equal(terminal_before) &&
              terminal.workspace_equal(terminal_before) &&
              terminal.output_equal(terminal_before),
          "past-context position changed protected storage");

  Fixture even(Shape{32, 32, 1, 64, 1, 32, 1, 64}, 2, 0);
  even.reset_destinations();
  auto even_params = even.params();
  auto even_work = even.workspace();
  poke(even.state.pending_kv_bits, 0, std::uint32_t{1});
  const Fixture even_before = even;
  rejects_invalid([&] {
    invoke_parts(even.input_span(), even.state, even.p, even_params, even_work,
                 even.hidden_out, even.current_kv_out, nullptr,
                 private_shape(even));
  });
  require(even.full_equal(even_before),
          "nonzero even-step pending changed storage");

  const auto shape_rejects = [&](PrivateShape bad, std::string_view label) {
    Fixture probe;
    probe.reset_destinations();
    auto probe_params = probe.params();
    auto probe_work = probe.workspace();
    Trace probe_trace = probe.trace<Trace>();
    const Fixture probe_before = probe;
    rejects_invalid([&] {
      invoke_parts(probe.input_span(), probe.state, probe.p, probe_params,
                   probe_work, probe.hidden_out, probe.current_kv_out,
                   &probe_trace, bad);
    });
    require(probe.full_equal(probe_before),
            std::string(label) + " changed storage");
  };
  PrivateShape bad = private_shape(f);
  bad.heads = 0;
  shape_rejects(bad, "invalid head count");
  bad = private_shape(f);
  bad.index_head_dim = 80;
  shape_rejects(bad, "invalid index head width");
  bad = private_shape(f);
  bad.head_dim = 48;
  shape_rejects(bad, "invalid rotary head width");

  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  void* guarded = ::mmap(nullptr, static_cast<std::size_t>(page), PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  const auto* raw = static_cast<const std::uint16_t*>(guarded);
  try {
    Fixture input_probe;
    input_probe.reset_destinations();
    auto input_params = input_probe.params();
    auto input_work = input_probe.workspace();
    Trace input_trace = input_probe.trace<Trace>();
    input_probe.state.pending_kv_bits =
        input_probe.state.pending_kv_bits.first(
            input_probe.shape.head_dim - 1);
    const Fixture input_before = input_probe;
    const StateDesc input_desc = state_desc(input_probe.state);
    rejects_invalid([&] {
      invoke_parts({raw, input_probe.shape.dim}, input_probe.state,
                   input_probe.p, input_params, input_work,
                   input_probe.hidden_out, input_probe.current_kv_out,
                   &input_trace, private_shape(input_probe));
    });
    require(input_probe.external_equal(input_before) &&
                input_probe.readonly_equal(input_before) &&
                input_probe.workspace_equal(input_before) &&
                input_probe.output_equal(input_before) &&
                input_probe.trace_equal(input_before) &&
                state_desc(input_probe.state) == input_desc,
            "input metadata was not checked before payload use");

    Fixture weight_probe;
    weight_probe.reset_destinations();
    auto weight_params = weight_probe.params();
    auto weight_work = weight_probe.workspace();
    Trace weight_trace = weight_probe.trace<Trace>();
    weight_params.compressor.wkv_weight_bf16 = {
        raw, weight_probe.shape.dim * weight_probe.shape.head_dim};
    weight_probe.state.swa_bf16 = weight_probe.state.swa_bf16.first(0);
    const Fixture weight_before = weight_probe;
    const StateDesc weight_desc = state_desc(weight_probe.state);
    rejects_invalid([&] {
      invoke_parts(weight_probe.input_span(), weight_probe.state,
                   weight_probe.p, weight_params, weight_work,
                   weight_probe.hidden_out, weight_probe.current_kv_out,
                   &weight_trace, private_shape(weight_probe));
    });
    require(weight_probe.external_equal(weight_before) &&
                weight_probe.readonly_equal(weight_before) &&
                weight_probe.workspace_equal(weight_before) &&
                weight_probe.output_equal(weight_before) &&
                weight_probe.trace_equal(weight_before) &&
                state_desc(weight_probe.state) == weight_desc,
            "parameter metadata was not checked before payload use");
  } catch (...) {
    ::munmap(guarded, static_cast<std::size_t>(page));
    throw;
  }
  require(::munmap(guarded, static_cast<std::size_t>(page)) == 0,
          "guarded munmap failed");
}

void content_contract() {
  rejected_unchanged("nonfinite input", false,
                     [&](Fixture& f, Params&, Work&, Trace&, auto&, auto&) {
                       poke(std::span<const std::uint16_t>(f.input), 0,
                            0x7F80u);
                     });
  rejected_unchanged("nonfinite pending", false,
                     [&](Fixture& f, Params&, Work&, Trace&, auto&, auto&) {
                       poke(f.state.pending_kv_bits, 0, 0x7F800000u);
                     });
  rejected_unchanged("nonfinite local history", false,
                     [&](Fixture& f, Params&, Work&, Trace&, auto&, auto&) {
                       poke(f.state.swa_bf16, 0, 0x7F80u);
                     });
  rejected_unchanged("nonfinite compressor weight", false,
                     [&](Fixture&, Params& params, Work&, Trace&, auto&,
                         auto&) {
                       poke(params.compressor.wkv_weight_bf16, 0, 0x7F80u);
                     });
  rejected_unchanged("nonfinite attention norm", false,
                     [&](Fixture&, Params& params, Work&, Trace&, auto&,
                         auto&) {
                       poke(params.attention.projection.q_norm_weight, 0,
                            0x7F80u);
                     });
  rejected_unchanged("nonfinite sink", false,
                     [&](Fixture&, Params& params, Work&, Trace&, auto&,
                         auto&) {
                       poke(params.attention.sink, 0, 0x7F800000u);
                     });
  rejected_unchanged("nonfinite late output weight", false,
                     [&](Fixture&, Params& params, Work&, Trace&, auto&,
                         auto&) {
                       poke(params.attention.output_projection.wo_a
                                .weight_bf16,
                            0, 0x7F80u);
                     });
  rejected_unchanged("NaN late output code", false,
                     [&](Fixture&, Params& params, Work&, Trace&, auto&,
                         auto&) {
                       poke(params.attention.output_projection.wo_b.w_codes, 0,
                            0x7Fu);
                     });

  // Even positions never execute compressed-KV, but its parameters are still
  // part of the immutable external snapshot.
  Fixture even(Shape{32, 32, 1, 64, 1, 32, 1, 64}, 2, 0);
  even.reset_destinations();
  auto even_params = even.params();
  auto even_work = even.workspace();
  poke(even_params.compressed_kv.wk_weight_bf16, 0, 0x7F80u);
  const Fixture even_before = even;
  rejects_invalid([&] {
    invoke_parts(even.input_span(), even.state, even.p, even_params, even_work,
                 even.hidden_out, even.current_kv_out, nullptr,
                 private_shape(even));
  });
  require(even.external_equal(even_before) && even.state_equal(even_before) &&
              even.workspace_equal(even_before) &&
              even.output_equal(even_before) &&
              even.state_tail_intact(),
          "unused even-step parameter rejection changed caller storage");

  Fixture index(Shape{32, 32, 1, 64, 1, 32, 1, 64}, 2, 0);
  index.reset_destinations();
  auto index_params = index.params();
  auto index_work = index.workspace();
  poke(index.state.compressed.index_scales, 0, std::uint8_t{0xFE});
  poke(index.state.compressed.index_packed, 0, std::uint8_t{0x07});
  const Fixture index_before = index;
  rejects_invalid([&] {
    invoke_parts(index.input_span(), index.state, index.p, index_params,
                 index_work, index.hidden_out, index.current_kv_out, nullptr,
                 private_shape(index));
  });
  require(index.external_equal(index_before) && index.state_equal(index_before) &&
              index.workspace_equal(index_before) &&
              index.output_equal(index_before) &&
              index.state_tail_intact(),
          "nonfinite reconstructed index changed caller storage");

  Fixture main_scale(Shape{32, 32, 1, 64, 1, 32, 1, 64}, 2, 0);
  main_scale.reset_destinations();
  auto main_params = main_scale.params();
  auto main_work = main_scale.workspace();
  poke(main_scale.state.compressed.main_scales, 0, std::uint8_t{0});
  const Fixture main_before = main_scale;
  rejects_invalid([&] {
    invoke_parts(main_scale.input_span(), main_scale.state, main_scale.p,
                 main_params, main_work, main_scale.hidden_out,
                 main_scale.current_kv_out, nullptr, private_shape(main_scale));
  });
  require(main_scale.external_equal(main_before) &&
              main_scale.state_equal(main_before) &&
              main_scale.workspace_equal(main_before) &&
              main_scale.output_equal(main_before) &&
              main_scale.state_tail_intact(),
          "nonpositive main scale changed caller storage");
}

void aliased_output_trace() {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  Trace trace = f.trace_full<Trace>();
  std::vector<std::uint16_t> output(
      f.shape.dim + f.shape.head_dim + runtime_test::kPad,
      runtime_test::kFill16);
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  trace.latent_bf16 = {output.data() + f.shape.dim, f.shape.head_dim};
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p, params, work, output,
                 f.current_kv_out, &trace, private_shape(f));
  });
  require(f.readonly_equal(before) && f.output_equal(before) &&
              f.trace_equal(before) && state_desc(f.state) == desc &&
              std::all_of(output.begin(), output.end(),
                          [](std::uint16_t bits) {
                            return bits == runtime_test::kFill16;
                          }),
          "output/trace tail alias rejection changed caller storage");
}

void aliased_output_work() {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  Trace trace = f.trace_full<Trace>();
  work.hidden_bf16 = {f.current_kv_out.data(), f.shape.dim};
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p, params, work, f.hidden_out,
                 f.current_kv_out, &trace, private_shape(f));
  });
  require(f.readonly_equal(before) && f.output_equal(before) &&
              f.trace_equal(before) && state_desc(f.state) == desc,
          "work/output tail alias rejection changed caller storage");
}

void alias_contract() {
  aliased_output_trace();
  aliased_output_work();

  // State object overlaps its own pending payload.
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  Trace trace = f.trace_full<Trace>();
  const std::size_t words = f.shape.head_dim;
  std::vector<std::uint64_t> storage(
      (std::max(sizeof(State), words * sizeof(std::uint32_t)) + 63) / 64 * 8 +
          8,
     0);
  auto* raw = reinterpret_cast<std::byte*>(storage.data());
  auto* placed = new (raw) State(f.state);
  placed->pending_kv_bits = {reinterpret_cast<std::uint32_t*>(raw), words};
  const Fixture before = f;
  const StateDesc desc = state_desc(*placed);
  rejects_invalid([&] {
    invoke_parts(f.input_span(), *placed, f.p, params, work, f.hidden_out,
                 f.current_kv_out, &trace, private_shape(f));
  });
  require(f.readonly_equal(before) && f.output_equal(before) &&
              f.trace_equal(before) && state_desc(*placed) == desc,
          "state-object alias rejection changed caller storage");

  // The complete state range, including unused tails, is protected from work,
  // formal outputs and read-only material.
  rejected_unchanged("state tail aliases work", false,
                     [&](Fixture& f, Params&, Work& work, Trace&, auto&,
                         auto&) {
                       work.hidden_bf16 = {
                           f.state.swa_bf16.data() + f.local_rows_before *
                                                           f.shape.head_dim,
                           f.shape.dim};
                     });
  rejected_unchanged("state tail aliases output", false,
                     [&](Fixture& f, Params&, Work&, Trace&,
                         std::span<std::uint16_t>& hidden, auto&) {
                       hidden = {f.state.swa_bf16.data() +
                                     f.local_rows_before * f.shape.head_dim,
                                 f.shape.dim};
                     });
  rejected_unchanged("state tail aliases read-only material", false,
                     [&](Fixture& f, Params& params, Work&, Trace&, auto&,
                         auto&) {
                       f.state.swa_bf16 = {
                           const_cast<std::uint16_t*>(
                               params.compressor.wkv_weight_bf16.data()),
                           f.local_rows_before * f.shape.head_dim};
                     });

  // Two nested work fields cannot share an effective write prefix.
  rejected_unchanged("nested work prefixes overlap", false,
                     [&](Fixture&, Params&, Work& work, Trace&, auto&,
                         auto&) {
                       work.compressed_kv.wk.accumulator_bits =
                           work.compressor.kv_projected_bits;
                     });

  // Exact adjacency and an unused work tail carrying another role are legal.
  Fixture adjacent;
  adjacent.reset_destinations();
  auto adjacent_params = adjacent.params();
  auto adjacent_work = adjacent.workspace();
  Trace adjacent_trace = adjacent.trace<Trace>();
  std::vector<std::uint32_t> shared(
      adjacent.shape.head_dim + adjacent.shape.index_head_dim + 1, 0);
  adjacent_work.next_pending_kv_bits = {
      shared.data(), adjacent.shape.head_dim + adjacent.shape.index_head_dim};
  adjacent_work.compressed_kv.wk.accumulator_bits = {
      shared.data() + adjacent.shape.head_dim, adjacent.shape.index_head_dim};
  invoke_parts(adjacent.input_span(), adjacent.state, adjacent.p,
               adjacent_params, adjacent_work, adjacent.hidden_out,
               adjacent.current_kv_out, &adjacent_trace,
               private_shape(adjacent));
  require(adjacent.state.next_position == adjacent.p + 1,
          "exact adjacency or unused work tail was rejected");
}

void make_attention_overflow(Params& params) {
  fill_span(params.attention.projection.wq_a.scale_b, std::uint8_t{0xFE});
  fill_span(params.attention.projection.wq_a.w_codes, std::uint8_t{0x7E});
}

void runtime_contract() {
  Fixture failed;
  failed.reset_destinations();
  auto failed_params = failed.params();
  auto failed_work = failed.workspace();
  Trace failed_trace = failed.trace_full<Trace>();
  const auto saved_scales =
      copy_span(failed_params.attention.projection.wq_a.scale_b);
  const auto saved_codes =
      copy_span(failed_params.attention.projection.wq_a.w_codes);
  make_attention_overflow(failed_params);
  const Fixture before = failed;
  const StateDesc desc = state_desc(failed.state);
  try {
    rejects_invalid([&] {
      invoke_parts(failed.input_span(), failed.state, failed.p, failed_params,
                   failed_work, failed.hidden_out, failed.current_kv_out,
                   &failed_trace, private_shape(failed));
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("runtime failure: ") + error.what());
  }
  require(failed.external_equal(before) && failed.readonly_equal(before) &&
              failed.output_equal(before) && failed.trace_equal(before) &&
              state_desc(failed.state) == desc && failed.state_tail_intact(),
          "attention runtime failure changed protected storage");

  restore_span(failed_params.attention.projection.wq_a.scale_b, saved_scales);
  restore_span(failed_params.attention.projection.wq_a.w_codes, saved_codes);

  Fixture expected;
  expected.reset_destinations();
  auto expected_params = expected.params();
  auto expected_work = expected.workspace();
  Trace expected_trace = expected.trace_full<Trace>();
  invoke_parts(expected.input_span(), expected.state, expected.p,
               expected_params, expected_work, expected.hidden_out,
               expected.current_kv_out, &expected_trace,
               private_shape(expected));

  auto retry_work = failed.workspace();
  Trace retry_trace = failed.trace_full<Trace>();
  invoke_parts(failed.input_span(), failed.state, failed.p, failed_params,
               retry_work, failed.hidden_out, failed.current_kv_out,
               &retry_trace, private_shape(failed));
  require(failed.state_equal(expected) && failed.output_equal(expected) &&
              failed.trace_equal(expected),
          "retry after runtime failure differs from the no-failure path");

  // Certification exhaustion on an even position reaches the attention core
  // after the Compressor has run; protected storage stays put and retry agrees.
  Fixture exhausted(Shape{32, 32, 1, 64, 1, 32, 1, 64}, 2, 0);
  exhausted.reset_destinations();
  auto exhausted_params = exhausted.params();
  auto exhausted_work = exhausted.workspace();
  Trace exhausted_trace = exhausted.trace_full<Trace>();
  const Fixture exhausted_before = exhausted;
  const StateDesc exhausted_desc = state_desc(exhausted.state);
  try {
    rejects_runtime([&] {
      invoke_parts(exhausted.input_span(), exhausted.state, exhausted.p,
                   exhausted_params, exhausted_work, exhausted.hidden_out,
                   exhausted.current_kv_out, &exhausted_trace,
                   private_shape(exhausted), 1);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("budget exhaustion: ") +
                             error.what());
  }
  require(exhausted.external_equal(exhausted_before) &&
              exhausted.readonly_equal(exhausted_before) &&
              exhausted.output_equal(exhausted_before) &&
              exhausted.trace_equal(exhausted_before) &&
              state_desc(exhausted.state) == exhausted_desc &&
              exhausted.state_tail_intact(),
          "budget exhaustion changed protected storage");

  Fixture exhausted_expected(Shape{32, 32, 1, 64, 1, 32, 1, 64}, 2, 0);
  exhausted_expected.reset_destinations();
  auto exhausted_expected_params = exhausted_expected.params();
  auto exhausted_expected_work = exhausted_expected.workspace();
  Trace exhausted_expected_trace = exhausted_expected.trace_full<Trace>();
  invoke_parts(exhausted_expected.input_span(), exhausted_expected.state,
               exhausted_expected.p, exhausted_expected_params,
               exhausted_expected_work, exhausted_expected.hidden_out,
               exhausted_expected.current_kv_out, &exhausted_expected_trace,
               private_shape(exhausted_expected));

  auto exhaustion_retry_work = exhausted.workspace();
  Trace exhaustion_retry_trace = exhausted.trace_full<Trace>();
  invoke_parts(exhausted.input_span(), exhausted.state, exhausted.p,
               exhausted_params, exhaustion_retry_work,
               exhausted.hidden_out, exhausted.current_kv_out,
               &exhaustion_retry_trace, private_shape(exhausted));
  require(exhausted.state_equal(exhausted_expected) &&
              exhausted.output_equal(exhausted_expected) &&
              exhausted.trace_equal(exhausted_expected),
          "retry after exhaustion differs from the no-failure path");
}

void range_contract() {
  const auto near_max = std::numeric_limits<std::uintptr_t>::max() - 3;
  rejects_invalid([&] {
    detail::check_compressed_attention_range(near_max, 4, sizeof(std::uint16_t));
  });
  rejects_invalid([&] {
    detail::check_compressed_attention_range(
        0, std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) + 1,
        sizeof(std::uint16_t));
  });
  rejects_invalid(
      [&] { detail::check_compressed_attention_range(0, 1, 0); });

  Fixture f;
  f.reset_destinations();
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);

  detail::check_compressed_attention_range(
      reinterpret_cast<std::uintptr_t>(f.input.data()), f.input.size(),
      sizeof(std::uint16_t));
  require(f.full_equal(before) && state_desc(f.state) == desc,
          "metadata-only range probe changed storage");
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
          static_cast<void (*)(void*, std::align_val_t) noexcept>(&::operator delete);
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
          static_cast<void* (*)(std::size_t, std::align_val_t)>(&::operator new[]);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(&::operator delete[]);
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
    Fixture f;
    f.reset_destinations();
    invoke_std(f, false);
    Fixture traced;
    traced.reset_destinations();
    invoke_std(traced, true);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  allocation_positive_controls();

  Fixture ordinary;
  ordinary.reset_destinations();
  auto ordinary_params = ordinary.params();
  auto ordinary_work = ordinary.workspace();
  without_allocations([&] {
    invoke_parts(ordinary.input_span(), ordinary.state, ordinary.p,
                 ordinary_params, ordinary_work, ordinary.hidden_out,
                 ordinary.current_kv_out, nullptr, private_shape(ordinary));
  });

  Fixture traced;
  traced.reset_destinations();
  auto traced_params = traced.params();
  auto traced_work = traced.workspace();
  Trace trace = traced.trace<Trace>();
  without_allocations([&] {
    invoke_parts(traced.input_span(), traced.state, traced.p, traced_params,
                 traced_work, traced.hidden_out, traced.current_kv_out, &trace,
                 private_shape(traced));
  });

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

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 2> kFlush = {0x0000u, 0x8040u};
  const compressed_attention_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base = (saved & ~0xE07Fu) | 0x1F80u | 0x8040u | 0x3Fu;

  Fixture base_ordinary;
  base_ordinary.reset_destinations();
  with_csr(base, [&] { invoke_std(base_ordinary, false); });
  Fixture base_traced;
  base_traced.reset_destinations();
  with_csr(base, [&] { invoke_std(base_traced, true); });

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      const unsigned setting =
          (saved & ~0xE07Fu) | 0x1F80u | rounding | flush | 0x3Fu;
      std::cout << "P0053 environment: rounding=" << std::hex << rounding
                << " flush=" << flush << std::dec << '\n'
                << std::flush;

      Fixture ordinary;
      ordinary.reset_destinations();
      Fixture traced;
      traced.reset_destinations();

      Fixture invalid;
      invalid.reset_destinations();
      auto invalid_params = invalid.params();
      auto invalid_work = invalid.workspace();
      Trace invalid_trace = invalid.trace<Trace>();
      invalid.state.pending_kv_bits =
          invalid.state.pending_kv_bits.first(invalid.shape.head_dim - 1);
      const Fixture invalid_before = invalid;
      const StateDesc invalid_desc = state_desc(invalid.state);

      Fixture numeric;
      numeric.reset_destinations();
      auto numeric_params = numeric.params();
      auto numeric_work = numeric.workspace();
      Trace numeric_trace = numeric.trace_full<Trace>();
      make_attention_overflow(numeric_params);
      const Fixture numeric_before = numeric;
      const StateDesc numeric_desc = state_desc(numeric.state);

      Fixture exhausted(Shape{32, 32, 1, 64, 1, 32, 1, 64}, 2, 0);
      exhausted.reset_destinations();
      auto exhausted_params = exhausted.params();
      auto exhausted_work = exhausted.workspace();
      Trace exhausted_trace = exhausted.trace_full<Trace>();
      const Fixture exhausted_before = exhausted;
      const StateDesc exhausted_desc = state_desc(exhausted.state);

      with_csr(setting, [&] {
        invoke_std(ordinary, false);
        require(ordinary.state_equal(base_ordinary) &&
                    ordinary.output_equal(base_ordinary),
                "ordinary success depends on the floating-point environment");

        invoke_std(traced, true);
        require(traced.state_equal(base_traced) &&
                    traced.output_equal(base_traced) &&
                    traced.trace_equal(base_traced),
                "traced success depends on the floating-point environment");

        rejects_invalid([&] {
          invoke_parts(invalid.input_span(), invalid.state, invalid.p,
                       invalid_params, invalid_work, invalid.hidden_out,
                       invalid.current_kv_out, &invalid_trace,
                       private_shape(invalid));
        });
        require(invalid.readonly_equal(invalid_before) &&
                    invalid.workspace_equal(invalid_before) &&
                    invalid.output_equal(invalid_before) &&
                    invalid.trace_equal(invalid_before) &&
                    state_desc(invalid.state) == invalid_desc &&
                    invalid.state_tail_intact(),
                "parameter rejection changed storage under an environment mode");

        rejects_invalid([&] {
          invoke_parts(numeric.input_span(), numeric.state, numeric.p,
                       numeric_params, numeric_work, numeric.hidden_out,
                       numeric.current_kv_out, &numeric_trace,
                       private_shape(numeric));
        });
        require(numeric.external_equal(numeric_before) &&
                    numeric.readonly_equal(numeric_before) &&
                    numeric.output_equal(numeric_before) &&
                    numeric.trace_equal(numeric_before) &&
                    state_desc(numeric.state) == numeric_desc &&
                    numeric.state_tail_intact(),
                "numeric failure changed protected storage under an environment mode");

        rejects_runtime([&] {
          invoke_parts(exhausted.input_span(), exhausted.state, exhausted.p,
                       exhausted_params, exhausted_work, exhausted.hidden_out,
                       exhausted.current_kv_out, &exhausted_trace,
                       private_shape(exhausted), 1);
        });
        require(exhausted.external_equal(exhausted_before) &&
                    exhausted.readonly_equal(exhausted_before) &&
                    exhausted.output_equal(exhausted_before) &&
                    exhausted.trace_equal(exhausted_before) &&
                    state_desc(exhausted.state) == exhausted_desc &&
                    exhausted.state_tail_intact(),
                "exhaustion changed protected storage under an environment mode");
      });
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
  if (argc == 3 && std::string_view(argv[1]) == "--suite") suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite="))
    suite = std::string_view(argv[1]).substr(8);
  else {
    std::cerr << "compressed_attention_runtime_contract: expected --suite "
                 "{contract|environment}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment") {
    std::cerr << "compressed_attention_runtime_contract: unknown or empty suite\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      stage("success");
      success_contract();
      stage("capacity");
      capacity_contract();
      stage("metadata");
      metadata_contract();
      stage("content");
      content_contract();
      stage("alias");
      alias_contract();
      stage("runtime");
      runtime_contract();
      stage("range");
      range_contract();
      stage("resource");
      resource_contract();
    } else {
      environment_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0053 runtime " << suite << ": " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0053 runtime " << suite << " suite passed\n";
  return 0;
}
