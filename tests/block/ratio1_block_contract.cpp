// P0065 ratio-1 Full block contract, environment and certification suites.
// One private 32/64-element shape executes the real Attention/FFN chain; the
// public consumer covers the full-model shared-zero path. Each category uses
// representative cases rather than a combinatorial matrix.

#include "df/block/ratio1_block.h"
#include "ratio1_attention_sublayer_detail.h"
#include "ratio1_block_detail.h"
#include "ratio1_block_production_fixture.h"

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
#include <pthread.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace core = df::core;
namespace block = df::block;
namespace detail = df::block::detail;
namespace adetail = df::attn::detail;
namespace sub = ratio1_block_test;
using Fixture = sub::Fixture;
using Shape = sub::Shape;
using FfnShape = sub::FfnShape;
using State = sub::State;
using Params = block::Ratio1BlockParams;
using Work = block::Ratio1BlockWorkspace;
using Buffers = block::Ratio1BlockBuffers;
using Result = block::Ratio1BlockResult;
using Trace = detail::Ratio1BlockTrace;
using PrivateShape = adetail::Ratio1AttentionShape;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0065 block contract: " << name << '\n' << std::flush;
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
  } catch (const std::invalid_argument&) {
    return;
  } catch (const std::overflow_error&) {
    return;
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("expected a numerical failure");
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
          "successful block step allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned previous = _mm_getcsr();
  _mm_setcsr(setting);
  const auto check = [&] {
    const bool unchanged = _mm_getcsr() == setting;
    _mm_setcsr(previous);
    require(unchanged, "block step changed MXCSR");
  };
  try {
    call();
  } catch (...) {
    check();
    throw;
  }
  check();
}

template <class T>
std::vector<std::remove_const_t<T>> copy_span(std::span<T> values) {
  return {values.begin(), values.end()};
}

template <class T, class U>
void poke(std::span<T> values, std::size_t index, U value) {
  using Value = std::remove_const_t<T>;
  const_cast<Value*>(values.data())[index] = static_cast<Value>(value);
}

template <class T>
bool prefix_written(std::span<const T> values, std::size_t count, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(count),
                     [fill](T value) { return value != fill; });
}

template <class T>
bool all_fill(std::span<const T> values, T fill) {
  return std::all_of(values.begin(), values.end(),
                     [fill](T value) { return value == fill; });
}

bool finite_bf16(std::uint16_t bits) { return (bits & 0x7F80u) != 0x7F80u; }
bool nan_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) == 0x7F80u && (bits & 0x007Fu) != 0;
}
bool finite_fp32(std::uint32_t bits) {
  return (bits & 0x7FFFFFFFu) < 0x7F800000u;
}

struct StateDesc {
  std::uint32_t next_position;
  std::array<const void*, 5> data;
  std::array<std::size_t, 5> size;
  bool operator==(const StateDesc&) const = default;
};

StateDesc state_desc(const State& state) {
  return {state.next_position,
          {state.compressed.main_packed.data(),
           state.compressed.main_scales.data(),
           state.compressed.index_packed.data(),
           state.compressed.index_scales.data(), state.swa_bf16.data()},
          {state.compressed.main_packed.size(),
           state.compressed.main_scales.size(),
           state.compressed.index_packed.size(),
           state.compressed.index_scales.size(), state.swa_bf16.size()}};
}

struct StateSnapshot {
  StateDesc desc;
  std::vector<std::uint8_t> main_packed, main_scales, index_packed,
      index_scales;
  std::vector<std::uint16_t> swa;
};

StateSnapshot snapshot_state(const State& state) {
  return {state_desc(state),
          copy_span(state.compressed.main_packed),
          copy_span(state.compressed.main_scales),
          copy_span(state.compressed.index_packed),
          copy_span(state.compressed.index_scales),
          copy_span(state.swa_bf16)};
}

bool state_snapshot_equal(const State& state, const StateSnapshot& saved) {
  return state_desc(state) == saved.desc &&
         std::equal(state.compressed.main_packed.begin(),
                    state.compressed.main_packed.end(),
                    saved.main_packed.begin()) &&
         std::equal(state.compressed.main_scales.begin(),
                    state.compressed.main_scales.end(),
                    saved.main_scales.begin()) &&
         std::equal(state.compressed.index_packed.begin(),
                    state.compressed.index_packed.end(),
                    saved.index_packed.begin()) &&
         std::equal(state.compressed.index_scales.begin(),
                    state.compressed.index_scales.end(),
                    saved.index_scales.begin()) &&
         std::equal(state.swa_bf16.begin(), state.swa_bf16.end(),
                    saved.swa.begin());
}

bool storage_equal(const Fixture& after, const Fixture& before) {
  return after.external_equal(before) && after.workspace_equal(before) &&
         after.output_equal(before) && after.trace_equal(before);
}

using FfnDescriptorState = decltype(sub::FfnMaterial::descriptor_state(
    std::span<const core::RoutedExpert>{}));

FfnDescriptorState descriptor_state(const Fixture& f) {
  if (f.ffn_material.has_value()) {
    return sub::FfnMaterial::descriptor_state(f.ffn_material->experts);
  }
  return sub::FfnMaterial::descriptor_state(
      std::span<const core::RoutedExpert>{});
}

Result invoke_state(State& state, std::span<const std::uint16_t> residual,
                    std::span<const std::uint32_t> incoming,
                    std::uint32_t position, Params params, Work work,
                    Buffers out, Trace* trace, PrivateShape shape,
                    std::size_t intermediate, std::size_t experts,
                    unsigned budget = 12288) {
  return detail::evaluate_ratio1_block_step(
      residual, incoming, position, state, params, work, out, trace, shape,
      intermediate, experts, budget);
}

Result invoke_at(Fixture& f, Params params, Work work, Buffers out,
                 Trace* trace, unsigned budget = 12288) {
  return invoke_state(f.state(), f.residual_span(), f.incoming_span(),
                      f.position, params, work, out, trace,
                      f.template attention_shape<PrivateShape>(),
                      f.intermediate, f.expert_count, budget);
}

Result run_plain(Fixture& f) {
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out();
  return invoke_at(f, params, work, out, nullptr);
}

Result run_traced(Fixture& f, Trace& trace) {
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out();
  return invoke_at(f, params, work, out, &trace);
}

struct Seam {
  std::array<std::uint32_t, core::kMhcCopies> pre{};
  std::vector<std::uint16_t> residual;
};

// The accepted Attention sublayer on a copy of the same state, parameters and
// inputs. The block must hand exactly this residual and pre to FFN.
Seam expected_seam(const Fixture& source) {
  Fixture copy = source;
  copy.reset_destinations();
  auto params = copy.params().attention;
  auto work = copy.attention.workspace();
  auto out = copy.attention.out_exact();
  const auto result = adetail::evaluate_ratio1_attention_sublayer_step(
      copy.residual_span(), copy.incoming_span(), copy.position, copy.state(),
      params, work, out, nullptr,
      copy.template attention_shape<PrivateShape>());
  Seam seam;
  seam.pre = result.next_pre_bits;
  seam.residual.assign(out.residual_bf16.begin(),
                       out.residual_bf16.begin() +
                           static_cast<std::ptrdiff_t>(sub::kH * source.d));
  return seam;
}

void check_selection(const Fixture& f, const Result& result) {
  require(result.selection.selected.size() == f.attention.base.selected_rows,
          "selected size is not M");
  for (std::size_t index = 0; index < result.selection.selected.size();
       ++index) {
    const std::int32_t slot = result.selection.selected[index];
    require(slot >= 0 &&
                static_cast<std::size_t>(slot) < f.attention.base.next_rows,
            "selected slot is outside visible rows");
    require(index == 0 || slot > result.selection.selected[index - 1],
            "selected slots are not strictly ascending");
  }
  require(result.selection.pool.position == f.attention.base.p,
          "pool position is not the step position");
  require(result.selection.pool.visible_rows == f.attention.base.next_rows,
          "pool visible rows are not N");
  require(result.selection.pool.blocks.size() ==
              f.attention.base.block_limit,
          "pool block count is not P");
  for (std::size_t index = 0; index < result.selection.pool.blocks.size();
       ++index) {
    const std::int32_t block = result.selection.pool.blocks[index];
    require(block >= 0 && static_cast<std::size_t>(block) <
                              f.attention.base.block_count,
            "pool block id is outside the block grid");
    require(index == 0 || block > result.selection.pool.blocks[index - 1],
            "pool block ids are not strictly ascending");
  }
}

void check_result(const Fixture& f, const Result& result, const Work& work,
                  const Buffers& out) {
  require(result.current_kv_bf16.data() == out.current_kv_bf16.data() &&
              result.current_kv_bf16.size() == f.l,
          "current KV descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() == out.selected.data() &&
              result.selection.selected.size() ==
                  f.attention.base.selected_rows,
          "selected descriptor does not borrow the formal prefix");
  require(result.selection.pool.blocks.data() ==
                  out.candidate_blocks.data() &&
              result.selection.pool.blocks.size() ==
                  f.attention.base.block_limit,
          "block descriptor does not borrow the formal prefix");
  require(result.current_kv_bf16.data() !=
                  work.attention.attention.staged.current_kv_bf16.data() &&
              result.selection.selected.data() !=
                  work.attention.attention.staged.selected.data() &&
              result.selection.pool.blocks.data() !=
                  work.attention.attention.staged.candidate_blocks.data(),
          "a formal descriptor points into the runtime workspace");
  require(std::all_of(result.next_pre_bits.begin(), result.next_pre_bits.end(),
                      finite_fp32),
          "successful block returned nonfinite next pre");
  require(std::none_of(out.residual_bf16.begin(),
                       out.residual_bf16.begin() +
                           static_cast<std::ptrdiff_t>(sub::kH * f.d),
                       nan_bf16),
          "successful block returned a NaN residual");
  require(prefix_written(
              std::span<const std::uint16_t>(out.residual_bf16.data(),
                                             sub::kH * f.d),
              sub::kH * f.d, sub::kFill16),
          "successful block did not write the complete residual prefix");
  require(std::all_of(result.current_kv_bf16.begin(),
                      result.current_kv_bf16.end(), finite_bf16),
          "successful block returned nonfinite current KV");
  check_selection(f, result);
}

void check_window(const std::vector<std::uint16_t>& before,
                  const std::vector<std::uint16_t>& after,
                  std::span<const std::uint16_t> current,
                  std::size_t head_dim, std::size_t rows_before,
                  std::size_t rows_after) {
  if (rows_after > rows_before) {
    for (std::size_t row = 0; row < rows_before; ++row) {
      require(std::equal(before.begin() +
                             static_cast<std::ptrdiff_t>(row * head_dim),
                         before.begin() +
                             static_cast<std::ptrdiff_t>((row + 1) * head_dim),
                         after.begin() +
                             static_cast<std::ptrdiff_t>(row * head_dim)),
              "block window did not keep an existing row");
    }
    require(std::equal(current.begin(), current.end(),
                       after.begin() +
                           static_cast<std::ptrdiff_t>(rows_before * head_dim)),
            "block window did not append the current KV row");
    return;
  }
  require(rows_after == rows_before && rows_before > 0,
          "block window roll metadata is inconsistent");
  for (std::size_t row = 0; row + 1 < rows_before; ++row) {
    require(std::equal(before.begin() +
                           static_cast<std::ptrdiff_t>((row + 1) * head_dim),
                       before.begin() +
                           static_cast<std::ptrdiff_t>((row + 2) * head_dim),
                       after.begin() +
                           static_cast<std::ptrdiff_t>(row * head_dim)),
            "block window did not roll by one row in order");
  }
  require(std::equal(current.begin(), current.end(),
                     after.begin() +
                         static_cast<std::ptrdiff_t>((rows_before - 1) *
                                                     head_dim)),
          "block window did not append the current KV row");
}

void check_commit(const Fixture& before, Fixture& after,
                  const Result& result) {
  const std::size_t L = before.l;
  const std::size_t I =
      before.template attention_shape<PrivateShape>().index_head_dim;
  const std::size_t slot = before.attention.base.history_rows;
  require(after.state().next_position == before.position + 1,
          "successful block did not commit position + 1");
  const auto rows_equal = [slot](const std::vector<std::uint8_t>& old_values,
                                 const std::vector<std::uint8_t>& new_values,
                                 std::size_t width) {
    return std::equal(old_values.begin(),
                      old_values.begin() +
                          static_cast<std::ptrdiff_t>(slot * width),
                      new_values.begin());
  };
  require(rows_equal(before.attention.base.main_packed,
                     after.attention.base.main_packed, L / 2) &&
              rows_equal(before.attention.base.main_scales,
                         after.attention.base.main_scales, L / 16) &&
              rows_equal(before.attention.base.index_packed,
                         after.attention.base.index_packed, I / 2) &&
              rows_equal(before.attention.base.index_scales,
                         after.attention.base.index_scales, I / 32),
          "successful block rewrote the committed compressed prefix");
  require(
      std::equal(after.attention.base.main_packed.begin() +
                     static_cast<std::ptrdiff_t>(slot * (L / 2)),
                 after.attention.base.main_packed.begin() +
                     static_cast<std::ptrdiff_t>((slot + 1) * (L / 2)),
                 after.attention.base.kv_arena.out_main_packed.begin()) &&
          std::equal(after.attention.base.main_scales.begin() +
                         static_cast<std::ptrdiff_t>(slot * (L / 16)),
                     after.attention.base.main_scales.begin() +
                         static_cast<std::ptrdiff_t>((slot + 1) * (L / 16)),
                     after.attention.base.kv_arena.out_main_scales.begin()) &&
          std::equal(after.attention.base.index_packed.begin() +
                         static_cast<std::ptrdiff_t>(slot * (I / 2)),
                     after.attention.base.index_packed.begin() +
                         static_cast<std::ptrdiff_t>((slot + 1) * (I / 2)),
                     after.attention.base.kv_arena.out_index_packed.begin()) &&
          std::equal(after.attention.base.index_scales.begin() +
                         static_cast<std::ptrdiff_t>(slot * (I / 32)),
                     after.attention.base.index_scales.begin() +
                         static_cast<std::ptrdiff_t>((slot + 1) * (I / 32)),
                     after.attention.base.kv_arena.out_index_scales.begin()),
      "successful block did not commit this step's new row");
  check_window(before.attention.base.swa, after.attention.base.swa,
               result.current_kv_bf16, L,
               before.attention.base.local_rows_before,
               before.attention.base.local_rows_after);
}

void check_trace(const Fixture& f, const Trace& trace, const Seam& seam,
                 bool observed) {
  if (!observed) {
    require(all_fill(std::span<const std::uint16_t>(f.trace_residual),
                     sub::kFill16) &&
                all_fill(std::span<const std::uint32_t>(f.trace_pre),
                         sub::kFill32),
            "ordinary entry wrote an observation seam");
    return;
  }
  const std::size_t length = sub::kH * f.d;
  require(std::equal(trace.attention_residual_bf16.begin(),
                     trace.attention_residual_bf16.begin() +
                         static_cast<std::ptrdiff_t>(length),
                     f.attention_residual_work.begin()),
          "trace residual disagrees with the FFN input staging row");
  require(std::equal(trace.attention_residual_bf16.begin(),
                     trace.attention_residual_bf16.begin() +
                         static_cast<std::ptrdiff_t>(length),
                     seam.residual.begin()),
          "trace residual is not the accepted Attention residual");
  require(std::equal(trace.attention_pre_bits.begin(),
                     trace.attention_pre_bits.begin() +
                         static_cast<std::ptrdiff_t>(core::kMhcCopies),
                     seam.pre.begin()),
          "trace pre is not the accepted Attention pre");
  require(std::all_of(trace.attention_residual_bf16.begin(),
                      trace.attention_residual_bf16.begin() +
                          static_cast<std::ptrdiff_t>(length),
                      finite_bf16),
          "successful trace returned a nonfinite residual seam");
  require(std::all_of(trace.attention_pre_bits.begin(),
                      trace.attention_pre_bits.begin() +
                          static_cast<std::ptrdiff_t>(core::kMhcCopies),
                      finite_fp32),
          "successful trace returned a nonfinite pre seam");
}

void success_contract() {
  for (const std::uint32_t position : {0u, 3u, 127u, 128u}) {
    stage(std::string("success p=") + std::to_string(position));
    Fixture ordinary(Shape{}, FfnShape{}, position);
    ordinary.reset_destinations();
    Fixture traced = ordinary;
    traced.reset_destinations();
    const Fixture ordinary_before = ordinary;
    const Fixture traced_before = traced;
    const Seam seam = expected_seam(ordinary);

    auto params = ordinary.params();
    auto work = ordinary.workspace();
    auto out = ordinary.out();
    const Result plain =
        invoke_at(ordinary, params, work, out, nullptr);
    check_commit(ordinary_before, ordinary, plain);
    check_result(ordinary, plain, work, out);

    auto traced_params = traced.params();
    auto traced_work = traced.workspace();
    auto traced_out = traced.out();
    Trace trace = traced.trace_full<Trace>();
    const Result observed =
        invoke_at(traced, traced_params, traced_work, traced_out, &trace);
    check_commit(traced_before, traced, observed);
    check_result(traced, observed, traced_work, traced_out);
    check_trace(traced, trace, seam, true);
    check_trace(ordinary, Trace{}, seam, false);

    require(ordinary.state_equal(traced) && ordinary.output_equal(traced),
            "ordinary and observing entries disagree on state or outputs");
    require(plain.next_pre_bits == observed.next_pre_bits,
            "ordinary and observing entries disagree on next pre");
    require(ordinary.external_equal(ordinary_before) &&
                traced.external_equal(traced_before),
            "successful block changed external read-only material");
    require(ordinary.tails_intact() && traced.tails_intact(),
            "successful block changed an unused storage tail");
  }

  {
    stage("three-step committed chain");
    Fixture chain(Shape{}, FfnShape{}, 0, 3, 2);
    chain.reset_destinations();
    for (std::uint32_t step = 0; step < 3u; ++step) {
      const Fixture before = chain;
      const Seam seam = expected_seam(chain);
      auto params = chain.params();
      auto work = chain.workspace();
      auto out = chain.out();
      Trace trace = chain.trace_full<Trace>();
      const Result result = invoke_at(chain, params, work, out, &trace);
      check_commit(before, chain, result);
      check_result(chain, result, work, out);
      check_trace(chain, trace, seam, true);
      require(chain.state().next_position == step + 1,
              "continuous chain did not advance by one");
      chain.advance();
      require(chain.position == step + 1 && chain.tails_intact(),
              "continuous chain did not consume the committed state");
    }
  }

  {
    stage("explicit upstream pre");
    Fixture with_pre(Shape{}, FfnShape{}, 0);
    with_pre.reset_destinations();
    Fixture zero_pre = with_pre;
    std::fill(zero_pre.attention.incoming.begin(),
              zero_pre.attention.incoming.end(), std::uint32_t{0});
    zero_pre.reset_destinations();
    Trace first_trace = with_pre.trace_full<Trace>();
    Trace second_trace = zero_pre.trace_full<Trace>();
    run_traced(with_pre, first_trace);
    run_traced(zero_pre, second_trace);
    const std::size_t length = sub::kH * with_pre.d;
    require(!std::equal(with_pre.residual_out.begin(),
                        with_pre.residual_out.begin() +
                            static_cast<std::ptrdiff_t>(length),
                        zero_pre.residual_out.begin()) ||
                !std::equal(with_pre.attention.normalized_work.begin(),
                            with_pre.attention.normalized_work.begin() +
                                static_cast<std::ptrdiff_t>(with_pre.d),
                            zero_pre.attention.normalized_work.begin()),
            "explicit upstream pre did not reach the block");
  }

  {
    stage("extra state capacity");
    Fixture extra(Shape{}, FfnShape{}, 3, 6);
    extra.reset_destinations();
    const Fixture before = extra;
    const Seam seam = expected_seam(extra);
    auto params = extra.params();
    auto work = extra.workspace();
    auto out = extra.out();
    Trace trace = extra.trace_full<Trace>();
    const Result result = invoke_at(extra, params, work, out, &trace);
    check_commit(before, extra, result);
    check_result(extra, result, work, out);
    check_trace(extra, trace, seam, true);
    require(extra.state().next_position == 4 && extra.tails_intact(),
            "extra state capacity was rejected or its unused rows changed");
  }
}

template <class Mutate>
void rejected_unchanged(std::string_view label, bool observed, Mutate mutate) {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out();
  Trace trace = f.trace_full<Trace>();
  mutate(f, params, work, out, trace);
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  const FfnDescriptorState descriptors_before = descriptor_state(f);
  try {
    rejects_invalid([&] {
      invoke_at(f, params, work, out, observed ? &trace : nullptr);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(storage_equal(f, before) &&
              state_snapshot_equal(f.state(), state_before) &&
              descriptor_state(f) == descriptors_before,
          std::string(label) + " changed caller storage");
}

void capacity_contract() {
  const auto shrink16 = [](auto& values) {
    if (!values.empty()) values = values.first(values.size() - 1);
  };
  const auto shrink32 = [](auto& values) {
    if (!values.empty()) values = values.first(values.size() - 1);
  };
  const auto shrink_i32 = [](auto& values) {
    if (!values.empty()) values = values.first(values.size() - 1);
  };

  rejected_unchanged("outer normalized short", false,
                     [&](Fixture& f, Params&, Work& work, Buffers&, Trace&) {
                       shrink16(work.attention.normalized_bf16);
                       (void)f;
                     });
  rejected_unchanged("outer post short", false,
                     [&](Fixture&, Params&, Work& work, Buffers&, Trace&) {
                       shrink32(work.attention.post.merged_bits);
                     });
  rejected_unchanged("runtime staged hidden short", false,
                     [&](Fixture& f, Params&, Work& work, Buffers&, Trace&) {
                       shrink16(work.attention.attention.staged.hidden_bf16);
                       (void)f;
                     });
  rejected_unchanged("runtime new row short", false,
                     [&](Fixture& f, Params&, Work& work, Buffers&, Trace&) {
                       work.attention.attention.new_rows.main_packed =
                           work.attention.attention.new_rows.main_packed.first(
                               f.l / 2 - 1);
                     });
  rejected_unchanged("ffn norm short", false,
                     [&](Fixture&, Params&, Work& work, Buffers&, Trace&) {
                       shrink32(work.ffn.norm.weighted_bits);
                     });
  rejected_unchanged("ffn post short", false,
                     [&](Fixture& f, Params&, Work& work, Buffers&, Trace&) {
                       shrink32(work.ffn.post.expanded_bits);
                       (void)f;
                     });
  rejected_unchanged("ffn merge short", false,
                     [&](Fixture&, Params&, Work& work, Buffers&, Trace&) {
                       shrink32(work.ffn.moe.merged_bits);
                     });
  rejected_unchanged("ffn boundary short", false,
                     [&](Fixture&, Params&, Work& work, Buffers&, Trace&) {
                       shrink16(work.ffn.collapsed_bf16);
                     });
  rejected_unchanged("attention residual seam short", false,
                     [&](Fixture&, Params&, Work& work, Buffers&, Trace&) {
                       shrink16(work.attention_residual_bf16);
                     });
  rejected_unchanged("formal residual short", false,
                     [&](Fixture&, Params&, Work&, Buffers& out, Trace&) {
                       shrink16(out.residual_bf16);
                     });
  rejected_unchanged("formal current short", false,
                     [&](Fixture&, Params&, Work&, Buffers& out, Trace&) {
                       shrink16(out.current_kv_bf16);
                     });
  rejected_unchanged("formal selected short", false,
                     [&](Fixture&, Params&, Work&, Buffers& out, Trace&) {
                       shrink_i32(out.selected);
                     });
  rejected_unchanged("formal blocks short", false,
                     [&](Fixture&, Params&, Work&, Buffers& out, Trace&) {
                       shrink_i32(out.candidate_blocks);
                     });
  rejected_unchanged("trace residual short", true,
                     [&](Fixture& f, Params&, Work&, Buffers&, Trace& trace) {
                       trace.attention_residual_bf16 =
                           trace.attention_residual_bf16.first(sub::kH * f.d -
                                                              1);
                     });
  rejected_unchanged("trace pre short", true,
                     [&](Fixture&, Params&, Work&, Buffers&, Trace& trace) {
                       trace.attention_pre_bits =
                           trace.attention_pre_bits.first(core::kMhcCopies - 1);
                     });
  rejected_unchanged("state main packed short", false,
                     [&](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       f.state().compressed.main_packed =
                           f.state().compressed.main_packed.first(
                               f.attention.base.next_rows * (f.l / 2) - 1);
                     });

  rejected_unchanged("zero-length ffn pre", false,
                     [&](Fixture&, Params&, Work& work, Buffers&, Trace&) {
                       work.ffn.pre.collapsed_bits =
                           std::span<std::uint32_t>(
                               static_cast<std::uint32_t*>(nullptr), 0);
                     });
}

void reject_position(std::uint32_t position, std::string_view label) {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out();
  Trace trace = f.trace_full<Trace>();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  try {
    rejects_invalid([&] {
      invoke_state(f.state(), f.residual_span(), f.incoming_span(), position,
                   params, work, out, &trace,
                   f.template attention_shape<PrivateShape>(), f.intermediate,
                   f.expert_count);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(storage_equal(f, before) &&
              state_snapshot_equal(f.state(), state_before),
          std::string(label) + " changed caller storage");
}

void reject_shape(PrivateShape shape, std::size_t intermediate,
                  std::size_t experts, std::string_view label) {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out();
  Trace trace = f.trace_full<Trace>();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  try {
    rejects_invalid([&] {
      invoke_state(f.state(), f.residual_span(), f.incoming_span(), f.position,
                   params, work, out, &trace, shape, intermediate, experts);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(storage_equal(f, before) &&
              state_snapshot_equal(f.state(), state_before),
          std::string(label) + " changed caller storage");
}

void reject_empty_inputs() {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  rejects_invalid([&] {
    invoke_state(f.state(), {}, {}, f.position, params, work, out, nullptr,
                 f.template attention_shape<PrivateShape>(), f.intermediate,
                 f.expert_count);
  });
  require(storage_equal(f, before) &&
              state_snapshot_equal(f.state(), state_before),
          "empty inputs changed caller storage");
}

void reject_address_wrap(std::uintptr_t address, std::size_t count, int kind,
                         std::string_view label) {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out();
  Trace trace = f.trace_full<Trace>();
  if (kind == 0) {
    params.ffn.experts = std::span<const core::RoutedExpert>(
        reinterpret_cast<const core::RoutedExpert*>(address), f.expert_count);
  } else if (kind == 1) {
    work.attention_residual_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(address), count);
  } else if (kind == 2) {
    out.residual_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(address), count);
  } else {
    trace.attention_pre_bits = std::span<std::uint32_t>(
        reinterpret_cast<std::uint32_t*>(address), count);
  }
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  try {
    rejects_invalid([&] {
      invoke_at(f, params, work, out, &trace);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(storage_equal(f, before) &&
              state_snapshot_equal(f.state(), state_before),
          std::string(label) + " changed caller storage");
}

void metadata_contract() {
  reject_position(4, "position mismatch");
  {
    Fixture f;
    f.reset_destinations();
    f.state().next_position = attn::kRatio1KvContext;
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    Trace trace = f.trace_full<Trace>();
    const Fixture before = f;
    const StateSnapshot state_before = snapshot_state(f.state());
    rejects_invalid([&] {
      invoke_state(f.state(), f.residual_span(), f.incoming_span(),
                   attn::kRatio1KvContext, params, work, out, &trace,
                   f.template attention_shape<PrivateShape>(), f.intermediate,
                   f.expert_count);
    });
    require(storage_equal(f, before) &&
                state_snapshot_equal(f.state(), state_before),
            "terminal context position changed caller storage");
  }
  {
    Fixture f;
    f.reset_destinations();
    f.state().next_position = attn::kRatio1KvContext + 1;
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    const Fixture before = f;
    const StateSnapshot state_before = snapshot_state(f.state());
    rejects_invalid([&] {
      invoke_state(f.state(), f.residual_span(), f.incoming_span(),
                   attn::kRatio1KvContext + 1, params, work, out, nullptr,
                   f.template attention_shape<PrivateShape>(), f.intermediate,
                   f.expert_count);
    });
    require(storage_equal(f, before) &&
                state_snapshot_equal(f.state(), state_before),
            "past context position changed caller storage");
  }

  Fixture probe;
  PrivateShape shape = probe.template attention_shape<PrivateShape>();
  const std::size_t intermediate = FfnShape{}.intermediate;
  const std::size_t experts = FfnShape{}.experts;
  PrivateShape bad = shape;
  bad.heads = 0;
  reject_shape(bad, intermediate, experts, "invalid head count");
  bad = shape;
  bad.head_dim = 48;
  reject_shape(bad, intermediate, experts, "invalid head width");
  bad = shape;
  bad.index_head_dim = 80;
  reject_shape(bad, intermediate, experts, "invalid index head width");
  reject_shape(shape, intermediate + 1, experts, "intermediate mismatch");
  reject_shape(shape, intermediate, experts + 1, "expert count mismatch");
  reject_empty_inputs();

  rejected_unchanged("attention hc dim mismatch", false,
                     [&](Fixture& f, Params& params, Work&, Buffers&, Trace&) {
                       params.attention.hc.dim = f.d + 1;
                     });
  rejected_unchanged("ffn hc dim mismatch", false,
                     [&](Fixture& f, Params& params, Work&, Buffers&, Trace&) {
                       params.ffn.hc.dim = f.d + 1;
                     });
  rejected_unchanged("gate expert count mismatch", false,
                     [&](Fixture&, Params& params, Work&, Buffers&, Trace&) {
                       params.ffn.gate.n += 1;
                     });
  rejected_unchanged("expert table short", false,
                     [&](Fixture&, Params& params, Work&, Buffers&, Trace&) {
                       params.ffn.experts = params.ffn.experts.first(
                           params.ffn.experts.size() - 1);
                     });

  for (const unsigned budget : {0u, 12289u}) {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    Trace trace = f.trace_full<Trace>();
    const Fixture before = f;
    const StateSnapshot state_before = snapshot_state(f.state());
    rejects_invalid([&] {
      invoke_at(f, params, work, out, &trace, budget);
    });
    require(storage_equal(f, before) &&
                state_snapshot_equal(f.state(), state_before),
            "invalid certification budget changed caller storage");
  }

  constexpr std::uintptr_t kNearMax =
      std::numeric_limits<std::uintptr_t>::max() - 1;
  reject_address_wrap(kNearMax, FfnShape{}.experts, 0,
                      "expert table address wrap");
  reject_address_wrap(kNearMax, sub::kH * FfnShape{}.intermediate, 1,
                      "attention residual address wrap");
  reject_address_wrap(kNearMax, sub::kH * 32, 2,
                      "formal output address wrap");
  reject_address_wrap(kNearMax, core::kMhcCopies, 3,
                      "trace address wrap");
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    const Fixture before = f;
    const StateSnapshot state_before = snapshot_state(f.state());
    out.residual_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(0x1000),
        std::numeric_limits<std::size_t>::max());
    rejects_invalid([&] { invoke_at(f, params, work, out, nullptr); });
    require(storage_equal(f, before) &&
                state_snapshot_equal(f.state(), state_before),
            "byte-count overflow changed caller storage");
  }
}

void content_contract() {
  rejected_unchanged("nonfinite residual", false,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       poke(std::span<const std::uint16_t>(f.attention.residual),
                            0, 0x7F80u);
                     });
  rejected_unchanged("nonfinite incoming pre", false,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       poke(std::span<const std::uint32_t>(f.attention.incoming),
                            0, 0x7F800000u);
                     });
  rejected_unchanged("nonfinite attention hc fn", false,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       poke(std::span<const std::uint32_t>(f.attention.hc_fn),
                            0, 0x7FC00001u);
                     });
  rejected_unchanged("nonfinite attention norm", true,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       poke(std::span<const std::uint16_t>(
                                f.attention.norm_weight),
                            0, 0x7F80u);
                     });
  rejected_unchanged("zero old main scale", false,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       poke(f.state().compressed.main_scales, 0,
                            std::uint8_t{0});
                     });
  rejected_unchanged("nonfinite old swa", false,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       poke(f.state().swa_bf16, 0, std::uint16_t{0x7F80u});
                     });
  rejected_unchanged("nonfinite late attention weight", true,
                     [](Fixture&, Params& params, Work&, Buffers&, Trace&) {
                       poke(params.attention.attention.attention.output_projection
                                .wo_a.weight_bf16,
                            0, std::uint16_t{0x7F80u});
                     });
  rejected_unchanged("nonfinite ffn hc fn", true,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       f.ffn_material->fn[0] = 0x7FC00001u;
                     });
  rejected_unchanged("nonfinite ffn norm", true,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       f.ffn_material->norm_weight[0] = 0x7F80u;
                     });
  rejected_unchanged("nonfinite gate", false,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       f.ffn_material->gate_weight[0] = 0x7F80u;
                     });
  rejected_unchanged("nonfinite bias", false,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       f.ffn_material->bias[0] = 0x7FC00001u;
                     });
  rejected_unchanged("nonfinite provided vision bias", true,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       f.ffn_material->bias_vl[0] = 0x7FC00001u;
                     });
  rejected_unchanged("nonfinite unselected expert scale", true,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       f.ffn_material->rs2.back() = 0xFFu;
                     });
  rejected_unchanged("nonfinite unselected expert payload", false,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       f.ffn_material->rw1.back() = 0xFFu;
                       f.ffn_material->rs1.back() = 0xFFu;
                     });
  rejected_unchanged("nonfinite shared payload", true,
                     [](Fixture& f, Params&, Work&, Buffers&, Trace&) {
                       f.ffn_material->sw2.back() = 0x7Fu;
                     });
  rejected_unchanged("late expert descriptor short", true,
                     [](Fixture& f, Params& params, Work&, Buffers&, Trace&) {
                       f.ffn_material->experts.back().w2.scale_b =
                           f.ffn_material->experts.back().w2.scale_b.first(
                               f.ffn_material->experts.back().w2.scale_b.size() -
                               1);
                       params.ffn.experts = std::span<const core::RoutedExpert>(f.ffn_material->experts);
                     });

  // Joint external preflight: attention old history, outer norm and a late FFN
  // expert table defect arrive together; no workspace cell may be evaluated.
  rejected_unchanged("joint old, outer and FFN defects", true,
                     [](Fixture& f, Params& params, Work&, Buffers&, Trace&) {
                       poke(std::span<const std::uint16_t>(
                                f.attention.norm_weight),
                            0, 0x7F80u);
                       poke(f.state().swa_bf16, 0, std::uint16_t{0x7F80u});
                       f.ffn_material->experts.back().w2.scale_b =
                           f.ffn_material->experts.back().w2.scale_b.first(
                               f.ffn_material->experts.back().w2.scale_b.size() -
                               1);
                       params.ffn.experts = std::span<const core::RoutedExpert>(f.ffn_material->experts);
                     });
}

void check_rejected_store(Fixture& f, Params params, Work work, Buffers out,
                          Trace* trace, std::string_view label) {
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  const FfnDescriptorState descriptors_before = descriptor_state(f);
  rejects_invalid([&] { invoke_at(f, params, work, out, trace); });
  require(storage_equal(f, before) &&
              state_snapshot_equal(f.state(), state_before) &&
              descriptor_state(f) == descriptors_before,
          std::string(label) + " changed caller storage");
}

void alias_contract() {
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    work.ffn.normalized_bf16 = work.attention.normalized_bf16;
    check_rejected_store(f, params, work, out, nullptr,
                         "attention-write/FFN-write alias");
  }
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    params.ffn.norm_weight = work.attention.collapsed_bf16;
    check_rejected_store(f, params, work, out, nullptr,
                         "attention-write/FFN-read alias");
  }
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    params.attention.norm_weight = work.ffn.collapsed_bf16;
    check_rejected_store(f, params, work, out, nullptr,
                         "FFN-write/attention-read alias");
  }
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    work.ffn.pre.collapsed_bits = work.attention.pre.collapsed_bits;
    check_rejected_store(f, params, work, out, nullptr,
                         "cross-half mHC workspace alias");
  }
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    work.attention_residual_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(work.ffn.post.expanded_bits.data()),
        sub::kH * f.d);
    check_rejected_store(f, params, work, out, nullptr,
                         "block seam/FFN-write alias");
  }
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    out.residual_bf16 = {
        const_cast<std::uint16_t*>(f.attention.residual.data()), sub::kH * f.d};
    check_rejected_store(f, params, work, out, nullptr,
                         "formal residual/attention-read alias");
  }
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    Trace trace = f.trace_full<Trace>();
    trace.attention_residual_bf16 = {f.residual_out.data(), sub::kH * f.d};
    check_rejected_store(f, params, work, out, &trace,
                         "trace/formal residual alias");
  }
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    Trace trace = f.trace_full<Trace>();
    trace.attention_pre_bits = work.ffn.collapsed_bf16.size() >= core::kMhcCopies
                                   ? std::span<std::uint32_t>(
                                         reinterpret_cast<std::uint32_t*>(
                                             work.ffn.collapsed_bf16.data()),
                                         core::kMhcCopies)
                                   : std::span<std::uint32_t>{};
    check_rejected_store(f, params, work, out, &trace,
                         "trace/FFN-write alias");
  }
  {
    Fixture f(Shape{}, FfnShape{}, 3, 40);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    params.ffn.experts = std::span<const core::RoutedExpert>(
        reinterpret_cast<const core::RoutedExpert*>(
            f.state().compressed.main_packed.data()),
        f.expert_count);
    check_rejected_store(f, params, work, out, nullptr,
                         "FFN expert table/state alias");
  }
  {
    Fixture f(Shape{}, FfnShape{}, 3, 20);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    const std::size_t used =
        f.attention.base.next_rows * (f.l / 2);
    params.ffn.norm_weight = std::span<const std::uint16_t>(
        reinterpret_cast<const std::uint16_t*>(
            f.state().compressed.main_packed.data() + used),
        f.d);
    check_rejected_store(f, params, work, out, nullptr,
                         "FFN read/state full-capacity tail alias");
  }
  {
    Fixture f(Shape{}, FfnShape{}, 3, 20);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    const std::size_t used =
        f.attention.base.next_rows * (f.l / 2);
    out.residual_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(
            f.state().compressed.main_packed.data() + used),
        sub::kH * f.d);
    check_rejected_store(f, params, work, out, nullptr,
                         "formal residual/state full-capacity tail alias");
  }
  {
    Fixture f(Shape{}, FfnShape{}, 3, 40);
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    const std::size_t used =
        f.attention.base.next_rows * (f.l / 2);
    params.ffn.experts = std::span<const core::RoutedExpert>(
        reinterpret_cast<const core::RoutedExpert*>(
            f.state().compressed.main_packed.data() + used),
        f.expert_count);
    check_rejected_store(f, params, work, out, nullptr,
                         "expert table/state full-capacity tail alias");
  }

  // Legal positive controls: shared read-only material, exactly adjacent
  // effective workspace prefixes and exactly adjacent formal output fields.
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    params.attention.norm_weight = params.ffn.norm_weight;
    const Result result = invoke_at(f, params, work, out, nullptr);
    check_result(f, result, work, out);
  }
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    std::vector<std::uint16_t> shared(2 * sub::kH * f.d + 1, 0x3F80u);
    work.attention_residual_bf16 =
        std::span<std::uint16_t>(shared).first(sub::kH * f.d + 1);
    work.ffn.collapsed_bf16 =
        std::span<std::uint16_t>(shared).subspan(sub::kH * f.d, f.d);
    const std::size_t used = sub::kH * f.d;
    const Result result = invoke_at(f, params, work, out, nullptr);
    check_result(f, result, work, out);
    require(prefix_written(std::span<const std::uint16_t>(shared).first(used),
                           used, sub::kFill16) &&
                prefix_written(
                    std::span<const std::uint16_t>(shared).subspan(used, f.d),
                    f.d, sub::kFill16),
            "adjacent workspace call did not complete");
  }
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> halves(sub::kH * f.d + f.l, 0);
    std::vector<std::int32_t> slots(f.attention.base.selected_rows +
                                        f.attention.base.block_limit,
                                    0);
    Buffers out{};
    out.residual_bf16 =
        std::span<std::uint16_t>(halves).first(sub::kH * f.d);
    out.current_kv_bf16 =
        std::span<std::uint16_t>(halves).subspan(sub::kH * f.d, f.l);
    out.selected = std::span<std::int32_t>(slots).first(
        f.attention.base.selected_rows);
    out.candidate_blocks = std::span<std::int32_t>(slots).subspan(
        f.attention.base.selected_rows, f.attention.base.block_limit);
    const Result result = invoke_at(f, params, work, out, nullptr);
    check_result(f, result, work, out);
  }
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    std::vector<std::uint16_t> shared(2 * sub::kH * f.d + 1, 0x3F80u);
    work.attention_residual_bf16 =
        std::span<std::uint16_t>(shared).first(sub::kH * f.d);
    Trace trace = f.trace_full<Trace>();
    trace.attention_residual_bf16 =
        std::span<std::uint16_t>(shared).subspan(sub::kH * f.d,
                                                 sub::kH * f.d);
    const Result result = invoke_at(f, params, work, out, &trace);
    check_result(f, result, work, out);
  }
}

Result run_traced_or_plain(Fixture& f, bool observed, Trace& trace);

void check_late_failure(Fixture& f, bool observed) {
  f.reset_destinations();
  const Seam seam = expected_seam(f);
  const auto saved_fn = f.ffn_material->fn;
  f.make_ffn_mhc_overflow();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out();
  Trace trace = f.trace_full<Trace>();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  const FfnDescriptorState descriptors_before = descriptor_state(f);
  rejects_runtime([&] {
    invoke_at(f, params, work, out, observed ? &trace : nullptr);
  });
  require(f.readonly_equal(before) && f.output_equal(before) &&
              f.trace_equal(before),
          "FFN-stage failure changed read-only, formal or observation storage");
  require(state_snapshot_equal(f.state(), state_before) &&
              descriptor_state(f) == descriptors_before,
          "FFN-stage failure committed or changed the state");
  require(f.tails_intact(), "FFN-stage failure changed an unused tail");

  const std::size_t length = sub::kH * f.d;
  require(prefix_written(f.attention_residual_prefix(), length, sub::kFill16),
          "FFN-stage failure did not receive a completed Attention residual");
  require(std::equal(f.attention_residual_prefix().begin(),
                     f.attention_residual_prefix().end(),
                     seam.residual.begin()),
          "FFN-stage failure did not receive the accepted Attention residual");
  require(prefix_written(
              std::span<const std::uint16_t>(f.attention.collapsed_work),
              f.d, sub::kFill16) &&
              prefix_written(
                  std::span<const std::uint16_t>(f.attention.normalized_work),
                  f.d, sub::kFill16),
          "FFN-stage failure did not reach the outer Attention staging rows");
  require(prefix_written(std::span<const std::uint16_t>(
                             f.attention.base.attention_arena.hidden_out),
                         f.d, sub::kFill16) &&
              prefix_written(std::span<const std::uint16_t>(
                                 f.attention.base.attention_arena
                                     .current_kv_out),
                             f.l, sub::kFill16),
          "FFN-stage failure did not reach the runtime staged results");
  require(all_fill(f.residual_prefix(), sub::kFill16) &&
              all_fill(f.current_prefix(), sub::kFill16) &&
              all_fill(std::span<const std::int32_t>(f.selected_out),
                       sub::kFillI32) &&
              all_fill(std::span<const std::int32_t>(f.blocks_out),
                       sub::kFillI32),
          "FFN-stage failure published a formal result");
  if (observed) {
    require(all_fill(std::span<const std::uint16_t>(f.trace_residual),
                     sub::kFill16) &&
                all_fill(std::span<const std::uint32_t>(f.trace_pre),
                         sub::kFill32),
            "FFN-stage failure published observations");
  }

  f.ffn_material->fn = saved_fn;
  Fixture expected;
  expected.reset_destinations();
  Trace expected_trace = expected.trace_full<Trace>();
  const Result expected_result = run_traced_or_plain(expected, observed,
                                                     expected_trace);
  auto retry_params = f.params();
  auto retry_work = f.workspace();
  auto retry_out = f.out();
  Trace retry_trace = f.trace_full<Trace>();
  const Result retry_result = observed
                                  ? invoke_at(f, retry_params, retry_work,
                                              retry_out, &retry_trace)
                                  : invoke_at(f, retry_params, retry_work,
                                              retry_out, nullptr);
  require(f.state_equal(expected) && f.output_equal(expected) &&
              f.trace_equal(expected),
          "retry after FFN-stage failure differs from the no-failure path");
  require(retry_result.next_pre_bits == expected_result.next_pre_bits,
          "retry after FFN-stage failure produced a different next pre");
}

Result run_traced_or_plain(Fixture& f, bool observed, Trace& trace) {
  return observed ? run_traced(f, trace) : run_plain(f);
}

void check_exhaustion(Fixture& f, bool observed) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out();
  Trace trace = f.trace_full<Trace>();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  const FfnDescriptorState descriptors_before = descriptor_state(f);
  rejects_runtime([&] {
    invoke_at(f, params, work, out, observed ? &trace : nullptr, 1);
  });
  require(f.readonly_equal(before) && f.output_equal(before) &&
              f.trace_equal(before),
          "certification exhaustion changed protected storage");
  require(state_snapshot_equal(f.state(), state_before) &&
              descriptor_state(f) == descriptors_before,
          "certification exhaustion committed or changed the state");
  require(f.tails_intact(), "certification exhaustion changed an unused tail");
  require(all_fill(f.residual_prefix(), sub::kFill16) &&
              all_fill(f.current_prefix(), sub::kFill16),
          "certification exhaustion published a formal result");

  Fixture expected;
  expected.reset_destinations();
  Trace expected_trace = expected.trace_full<Trace>();
  const Result expected_result =
      run_traced_or_plain(expected, observed, expected_trace);
  auto retry_params = f.params();
  auto retry_work = f.workspace();
  auto retry_out = f.out();
  Trace retry_trace = f.trace_full<Trace>();
  const Result retry_result = observed
                                  ? invoke_at(f, retry_params, retry_work,
                                              retry_out, &retry_trace)
                                  : invoke_at(f, retry_params, retry_work,
                                              retry_out, nullptr);
  require(f.state_equal(expected) && f.output_equal(expected) &&
              f.trace_equal(expected),
          "retry after certification exhaustion differs from the no-failure path");
  require(retry_result.next_pre_bits == expected_result.next_pre_bits,
          "retry after exhaustion produced a different next pre");
}

// Controlled component boundary: a real hc_post output with legal BF16 Inf is
// rejected by the real FFN finite-input domain. This is not a claim that the
// current full-block material reaches that seam naturally.
void finite_domain_seam_contract() {
  Fixture f;
  f.reset_destinations();
  const std::size_t length = sub::kH * f.d;
  std::vector<std::uint16_t> hidden(f.d, 0x7F00u), residual(length, 0),
      generated(length, 0);
  std::vector<std::uint32_t> expanded(length), mixed(length), merged(length);
  const std::array<std::uint32_t, core::kMhcCopies> post{
      0x3FFFC000u, 0x3FFFC000u, 0x3FFFC000u, 0x3FFFC000u};
  const std::array<std::uint32_t, core::kMhcCopies * core::kMhcCopies> comb{};
  core::hc_post(hidden, residual, post, comb, {expanded, mixed, merged},
                generated);
  require(std::all_of(generated.begin(), generated.end(),
                      [](std::uint16_t value) {
                        return value == std::uint16_t{0x7F80u};
                      }),
          "real hc_post did not generate the contracted BF16 Inf residual");

  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  rejects_invalid([&] {
    (void)core::ffn(generated, f.incoming_span(), params.ffn, work.ffn,
                    out.residual_bf16.first(length));
  });
  require(storage_equal(f, before) &&
              state_snapshot_equal(f.state(), state_before),
          "FFN finite-domain seam rejection changed caller storage");
  require(std::all_of(generated.begin(), generated.end(),
                      [](std::uint16_t value) {
                        return value == std::uint16_t{0x7F80u};
                      }),
          "FFN finite-domain seam rejection changed the real hc_post result");

  std::vector<std::uint16_t> finite(length, 0);
  Fixture expected;
  expected.reset_destinations();
  auto expected_params = expected.params();
  auto expected_work = expected.workspace();
  auto expected_out = expected.out();
  const auto expected_pre = core::ffn(
      finite, expected.incoming_span(), expected_params.ffn, expected_work.ffn,
      expected_out.residual_bf16.first(length));
  auto retry_params = f.params();
  auto retry_work = f.workspace();
  auto retry_out = f.out();
  const auto retry_pre = core::ffn(
      finite, f.incoming_span(), retry_params.ffn, retry_work.ffn,
      retry_out.residual_bf16.first(length));
  require(f.output_equal(expected) && retry_pre == expected_pre &&
              state_snapshot_equal(f.state(), state_before),
          "finite-domain seam retry differs from the no-failure path");
  require(f.tails_intact(),
          "finite-domain seam retry changed an unused storage tail");
}

void runtime_contract() {
  for (const bool observed : {false, true}) {
    stage(observed ? "FFN-stage failure (trace)" : "FFN-stage failure");
    Fixture f;
    check_late_failure(f, observed);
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
          static_cast<void* (*)(std::size_t, std::align_val_t)>(
              &::operator new);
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
    Fixture plain;
    plain.reset_destinations();
    run_plain(plain);
    Fixture traced;
    traced.reset_destinations();
    Trace trace = traced.trace_full<Trace>();
    run_traced(traced, trace);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  allocation_positive_controls();
  Fixture plain;
  plain.reset_destinations();
  auto plain_params = plain.params();
  auto plain_work = plain.workspace();
  auto plain_out = plain.out();
  without_allocations([&] {
    invoke_at(plain, plain_params, plain_work, plain_out, nullptr);
  });

  Fixture traced;
  traced.reset_destinations();
  auto traced_params = traced.params();
  auto traced_work = traced.workspace();
  auto traced_out = traced.out();
  Trace trace = traced.trace_full<Trace>();
  without_allocations([&] {
    invoke_at(traced, traced_params, traced_work, traced_out, &trace);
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
  require(::pthread_join(thread, nullptr) == 0,
          "bounded-stack probe join failed");
  require(error.empty(), "bounded-stack probe: " + error);
}

struct Baseline {
  Fixture plain;
  Fixture traced;
  std::array<std::uint32_t, core::kMhcCopies> plain_pre{};
  std::array<std::uint32_t, core::kMhcCopies> traced_pre{};
};

Baseline make_baseline() {
  Baseline result{Fixture{}, Fixture{}};
  result.plain.reset_destinations();
  result.traced.reset_destinations();
  result.plain_pre = run_plain(result.plain).next_pre_bits;
  Trace trace = result.traced.trace_full<Trace>();
  result.traced_pre = run_traced(result.traced, trace).next_pre_bits;
  return result;
}

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 2> kFlush = {0x0000u, 0x8040u};
  const unsigned saved = _mm_getcsr();
  const Baseline baseline = make_baseline();

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | rounding | flush;
      std::cout << "P0065 environment: rounding=" << std::hex << rounding
                << " flush=" << flush << std::dec << '\n' << std::flush;

      with_csr(setting, [&] {
        stage("ordinary success");
        Fixture plain;
        plain.reset_destinations();
        const auto plain_pre = run_plain(plain).next_pre_bits;
        require(plain.state_equal(baseline.plain) &&
                    plain.output_equal(baseline.plain),
                "ordinary success depends on the floating-point environment");
        require(plain_pre == baseline.plain_pre,
                "ordinary next pre depends on the floating-point environment");

        stage("traced success");
        Fixture traced;
        traced.reset_destinations();
        Trace trace = traced.trace_full<Trace>();
        const auto traced_pre = run_traced(traced, trace).next_pre_bits;
        require(traced.state_equal(baseline.traced) &&
                    traced.output_equal(baseline.traced) &&
                    traced.trace_equal(baseline.traced),
                "trace success depends on the floating-point environment");
        require(traced_pre == baseline.traced_pre,
                "traced next pre depends on the floating-point environment");

        stage("ordinary external rejection");
        Fixture reject;
        reject.reset_destinations();
        auto reject_params = reject.params();
        auto reject_work = reject.workspace();
        auto reject_out = reject.out();
        reject_params.ffn.norm_weight =
            reject_params.ffn.norm_weight.first(
                reject_params.ffn.norm_weight.size() - 1);
        const Fixture reject_before = reject;
        const StateSnapshot reject_state = snapshot_state(reject.state());
        rejects_invalid([&] {
          invoke_at(reject, reject_params, reject_work, reject_out, nullptr);
        });
        require(storage_equal(reject, reject_before) &&
                    state_snapshot_equal(reject.state(), reject_state),
                "external rejection changed storage under an environment mode");

        stage("traced external rejection");
        Fixture reject_traced;
        reject_traced.reset_destinations();
        auto reject_traced_params = reject_traced.params();
        auto reject_traced_work = reject_traced.workspace();
        auto reject_traced_out = reject_traced.out();
        Trace reject_trace = reject_traced.trace_full<Trace>();
        reject_traced_params.ffn.norm_weight =
            reject_traced_params.ffn.norm_weight.first(
                reject_traced_params.ffn.norm_weight.size() - 1);
        const Fixture reject_traced_before = reject_traced;
        const StateSnapshot reject_traced_state =
            snapshot_state(reject_traced.state());
        rejects_invalid([&] {
          invoke_at(reject_traced, reject_traced_params, reject_traced_work,
                    reject_traced_out, &reject_trace);
        });
        require(storage_equal(reject_traced, reject_traced_before) &&
                    state_snapshot_equal(reject_traced.state(),
                                         reject_traced_state),
                "traced external rejection changed storage");

        stage("ordinary FFN-stage failure and retry");
        Fixture late;
        check_late_failure(late, false);
        stage("traced FFN-stage failure and retry");
        Fixture late_traced;
        check_late_failure(late_traced, true);

        stage("ordinary exhaustion and retry");
        Fixture exhausted;
        check_exhaustion(exhausted, false);
        stage("traced exhaustion and retry");
        Fixture exhausted_traced;
        check_exhaustion(exhausted_traced, true);
      });
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

void certification_contract() {
  stage("private budget exhaustion and retry");
  for (const bool observed : {false, true}) {
    Fixture f;
    check_exhaustion(f, observed);
  }
  stage("invalid budget rejection");
  for (const unsigned budget : {0u, 12289u}) {
    Fixture f;
    f.reset_destinations();
    const Fixture before = f;
    const StateSnapshot state_before = snapshot_state(f.state());
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out();
    Trace trace = f.trace_full<Trace>();
    rejects_invalid([&] { invoke_at(f, params, work, out, &trace, budget); });
    require(storage_equal(f, before) &&
                state_snapshot_equal(f.state(), state_before),
            "invalid certification budget changed caller storage");
  }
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
  else if (argc == 5 && std::string_view(argv[1]) == "--suite" &&
           std::string_view(argv[2]) == "contract" &&
           std::string_view(argv[3]) == "--from" &&
           std::string_view(argv[4]) == "capacity")
    suite = "contract-from-capacity";
  else {
    std::cerr << "ratio1_block_contract: expected --suite "
                 "{contract|environment|certification}\n";
    return 2;
  }
  if (suite != "contract" && suite != "contract-from-capacity" &&
      suite != "environment" && suite != "certification") {
    std::cerr << "ratio1_block_contract: unknown or empty suite\n";
    return 2;
  }
  try {
    if (suite == "contract" || suite == "contract-from-capacity") {
      if (suite == "contract") {
        stage("success");
        success_contract();
      }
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
      stage("finite-domain component seam");
      finite_domain_seam_contract();
      stage("resource");
      resource_contract();
    } else if (suite == "environment") {
      environment_contract();
    } else {
      certification_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0065 block " << suite << ": " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0065 block " << suite << " suite passed\n";
  return 0;
}
