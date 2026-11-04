// P0064 ratio-1 Full residual sublayer contract, environment and certification
// suites. A private 32/64-element shape executes the real composed arithmetic;
// the full model shape is covered by the public consumer. Each category uses
// one representative rather than a combinatorial matrix.

#include "df/attn/ratio1_attention_sublayer.h"
#include "ratio1_attention_sublayer_detail.h"
#include "ratio1_attention_sublayer_production_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
namespace detail = df::attn::detail;
namespace sub = ratio1_sublayer_test;
using Fixture = sub::Fixture;
using Shape = sub::Shape;
using PrivateShape = detail::Ratio1AttentionShape;
using State = attn::Ratio1AttentionRuntimeState;
using Params = attn::Ratio1AttentionSublayerParams;
using Workspace = attn::Ratio1AttentionSublayerWorkspace;
using Buffers = attn::Ratio1AttentionSublayerBuffers;
using Result = attn::Ratio1AttentionSublayerResult;
using Trace = detail::Ratio1AttentionSublayerTrace;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0064 sublayer contract: " << name << '\n' << std::flush;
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
          "successful sublayer step allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned previous = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
    require(_mm_getcsr() == setting,
            "sublayer step changed the floating-point environment");
  } catch (...) {
    require(_mm_getcsr() == setting,
            "sublayer failure changed the floating-point environment");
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
void poke(std::span<T> values, std::size_t index, U value) {
  using Value = std::remove_const_t<T>;
  const_cast<Value*>(values.data())[index] = static_cast<Value>(value);
}

template <class T>
void restore_span(std::span<const T> values, const std::vector<T>& saved) {
  std::copy(saved.begin(), saved.end(), const_cast<T*>(values.data()));
}

bool nonfinite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) == 0x7F80u;
}

bool finite_bf16(std::uint16_t bits) { return !nonfinite_bf16(bits); }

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
  std::vector<std::uint8_t> main_packed, main_scales, index_packed, index_scales;
  std::vector<std::uint16_t> swa;
};

StateSnapshot snapshot_state(const State& state) {
  return {state_desc(state), copy_span(state.compressed.main_packed),
          copy_span(state.compressed.main_scales),
          copy_span(state.compressed.index_packed),
          copy_span(state.compressed.index_scales), copy_span(state.swa_bf16)};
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

Result invoke_parts(std::span<const std::uint16_t> residual,
                    std::span<const std::uint32_t> incoming,
                    std::uint32_t position, State& state, Params params,
                    Workspace work, Buffers out, const Trace* trace,
                    PrivateShape shape, unsigned budget = 12288) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before, "one sublayer step changed MXCSR");
  };
  try {
    Result result = detail::evaluate_ratio1_attention_sublayer_step(
        residual, incoming, position, state, params, work, out, trace, shape,
        budget);
    unchanged();
    return result;
  } catch (...) {
    unchanged();
    throw;
  }
}

Result invoke_std(Fixture& f, bool observed, unsigned budget = 12288,
                  Trace* trace = nullptr) {
  Trace local = f.template trace_full<Trace>();
  return invoke_parts(f.residual_span(), f.incoming_span(), f.position,
                      f.state(), f.params(), f.workspace(), f.out_exact(),
                      observed ? (trace == nullptr ? &local : trace) : nullptr,
                      f.template shape_value<PrivateShape>(), budget);
}

void check_selection(const Fixture& f, const Result& result) {
  require(result.selection.selected.size() == f.base.selected_rows,
          "selected size is not M");
  for (std::size_t index = 0; index < result.selection.selected.size();
       ++index) {
    const std::int32_t slot = result.selection.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < f.base.next_rows,
            "selected slot is outside visible rows");
    require(index == 0 || slot > result.selection.selected[index - 1],
            "selected slots are not strictly ascending");
  }
  require(result.selection.pool.position == f.base.p,
          "pool position is not the step position");
  require(result.selection.pool.visible_rows == f.base.next_rows,
          "pool visible rows are not N");
  require(result.selection.pool.blocks.size() == f.base.block_limit,
          "pool block count is not P");
  for (std::size_t index = 0; index < result.selection.pool.blocks.size();
       ++index) {
    const std::int32_t block = result.selection.pool.blocks[index];
    require(block >= 0 &&
                static_cast<std::size_t>(block) < f.base.block_count,
            "pool block id is outside the block grid");
    require(index == 0 || block > result.selection.pool.blocks[index - 1],
            "pool block ids are not strictly ascending");
  }
}

void check_result(Fixture& f, const Result& result, const Workspace& work,
                  const Buffers& out) {
  require(result.current_kv_bf16.data() == out.current_kv_bf16.data() &&
              result.current_kv_bf16.size() == f.l,
          "current KV descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() == out.selected.data() &&
              result.selection.selected.size() == f.base.selected_rows,
          "selected descriptor does not borrow the formal prefix");
  require(result.selection.pool.blocks.data() ==
                  out.candidate_blocks.data() &&
              result.selection.pool.blocks.size() == f.base.block_limit,
          "block descriptor does not borrow the formal prefix");
  require(result.current_kv_bf16.data() !=
                  work.attention.staged.current_kv_bf16.data() &&
              result.selection.selected.data() !=
                  work.attention.staged.selected.data() &&
              result.selection.pool.blocks.data() !=
                  work.attention.staged.candidate_blocks.data(),
          "a formal descriptor points into the attention workspace");
  require(std::all_of(result.next_pre_bits.begin(), result.next_pre_bits.end(),
                      finite_fp32),
          "successful step returned nonfinite next pre");
  require(std::all_of(out.residual_bf16.begin(),
                      out.residual_bf16.begin() +
                          static_cast<std::ptrdiff_t>(sub::kH * f.d),
                      finite_bf16),
          "successful step returned nonfinite residual");
  require(std::none_of(out.residual_bf16.begin(),
                       out.residual_bf16.begin() +
                           static_cast<std::ptrdiff_t>(sub::kH * f.d),
                       [](std::uint16_t value) {
                         return value == sub::kFill16;
                       }),
          "successful step did not write the complete residual prefix");
  require(std::all_of(result.current_kv_bf16.begin(),
                      result.current_kv_bf16.end(), finite_bf16),
          "successful step returned nonfinite current KV");
  check_selection(f, result);
}

void check_window(const std::vector<std::uint16_t>& before,
                  const std::vector<std::uint16_t>& after,
                  std::span<const std::uint16_t> current, std::size_t head_dim,
                  std::size_t rows_before, std::size_t rows_after) {
  if (rows_after > rows_before) {
    for (std::size_t row = 0; row < rows_before; ++row) {
      require(std::equal(before.begin() +
                             static_cast<std::ptrdiff_t>(row * head_dim),
                         before.begin() +
                             static_cast<std::ptrdiff_t>((row + 1) * head_dim),
                         after.begin() +
                             static_cast<std::ptrdiff_t>(row * head_dim)),
              "sublayer window did not keep an existing row");
    }
    require(std::equal(current.begin(), current.end(),
                       after.begin() +
                           static_cast<std::ptrdiff_t>(rows_before * head_dim)),
            "sublayer window did not append the current KV row");
    return;
  }
  require(rows_after == rows_before && rows_before > 0,
          "sublayer window roll metadata is inconsistent");
  for (std::size_t row = 0; row + 1 < rows_before; ++row) {
    require(std::equal(before.begin() +
                           static_cast<std::ptrdiff_t>((row + 1) * head_dim),
                       before.begin() +
                           static_cast<std::ptrdiff_t>((row + 2) * head_dim),
                       after.begin() +
                           static_cast<std::ptrdiff_t>(row * head_dim)),
            "sublayer window did not roll by one row in order");
  }
  require(std::equal(current.begin(), current.end(),
                     after.begin() +
                         static_cast<std::ptrdiff_t>((rows_before - 1) *
                                                     head_dim)),
          "sublayer window did not append the current KV row");
}

void check_commit(const Fixture& before, Fixture& after,
                  const Result& result) {
  const std::size_t L = before.l, I = before.shape_value<PrivateShape>().index_head_dim;
  const std::size_t slot = before.base.history_rows;
  require(after.state().next_position == before.base.p + 1,
          "successful step did not commit position + 1");
  const auto rows_equal = [slot](const std::vector<std::uint8_t>& old_values,
                                 const std::vector<std::uint8_t>& new_values,
                                 std::size_t width) {
    return std::equal(old_values.begin(),
                      old_values.begin() +
                          static_cast<std::ptrdiff_t>(slot * width),
                      new_values.begin());
  };
  require(rows_equal(before.base.main_packed, after.base.main_packed, L / 2) &&
              rows_equal(before.base.main_scales, after.base.main_scales,
                         L / 16) &&
              rows_equal(before.base.index_packed, after.base.index_packed,
                         I / 2) &&
              rows_equal(before.base.index_scales, after.base.index_scales,
                         I / 32),
          "successful step rewrote the committed compressed prefix");
  require(std::equal(after.base.main_packed.begin() +
                         static_cast<std::ptrdiff_t>(slot * (L / 2)),
                     after.base.main_packed.begin() +
                         static_cast<std::ptrdiff_t>((slot + 1) * (L / 2)),
                     after.base.kv_arena.out_main_packed.begin()) &&
              std::equal(after.base.main_scales.begin() +
                             static_cast<std::ptrdiff_t>(slot * (L / 16)),
                         after.base.main_scales.begin() +
                             static_cast<std::ptrdiff_t>((slot + 1) * (L / 16)),
                         after.base.kv_arena.out_main_scales.begin()) &&
              std::equal(after.base.index_packed.begin() +
                             static_cast<std::ptrdiff_t>(slot * (I / 2)),
                         after.base.index_packed.begin() +
                             static_cast<std::ptrdiff_t>((slot + 1) * (I / 2)),
                         after.base.kv_arena.out_index_packed.begin()) &&
              std::equal(after.base.index_scales.begin() +
                             static_cast<std::ptrdiff_t>(slot * (I / 32)),
                         after.base.index_scales.begin() +
                             static_cast<std::ptrdiff_t>((slot + 1) *
                                                         (I / 32)),
                         after.base.kv_arena.out_index_scales.begin()),
          "successful step did not commit this step's new row");
  check_window(before.base.swa, after.base.swa, result.current_kv_bf16, L,
               before.base.local_rows_before, before.base.local_rows_after);
}

void check_trace(Fixture& f, const Trace& trace, const Workspace& work,
                 bool observed) {
  if (!observed) {
    require(std::all_of(f.trace_collapsed.begin(), f.trace_collapsed.end(),
                        [](std::uint16_t value) {
                          return value == sub::kFill16;
                        }) &&
                std::all_of(f.trace_normalized.begin(),
                            f.trace_normalized.end(),
                            [](std::uint16_t value) {
                              return value == sub::kFill16;
                            }) &&
                std::all_of(f.trace_hidden.begin(), f.trace_hidden.end(),
                            [](std::uint16_t value) {
                              return value == sub::kFill16;
                            }),
            "ordinary entry wrote an observation seam");
    return;
  }
  require(std::equal(trace.collapsed_bf16.begin(),
                     trace.collapsed_bf16.begin() +
                         static_cast<std::ptrdiff_t>(f.d),
                     work.collapsed_bf16.begin()),
          "trace collapsed seam disagrees with the same-call workspace");
  require(std::equal(trace.normalized_bf16.begin(),
                     trace.normalized_bf16.begin() +
                         static_cast<std::ptrdiff_t>(f.d),
                     work.normalized_bf16.begin()),
          "trace normalized seam disagrees with the same-call workspace");
  require(std::equal(trace.attention_hidden_bf16.begin(),
                     trace.attention_hidden_bf16.begin() +
                         static_cast<std::ptrdiff_t>(f.d),
                     work.attention.staged.hidden_bf16.begin()),
          "trace hidden seam disagrees with the staged Full result");
  require(std::all_of(trace.collapsed_bf16.begin(),
                      trace.collapsed_bf16.begin() +
                          static_cast<std::ptrdiff_t>(f.d),
                      finite_bf16) &&
              std::all_of(trace.normalized_bf16.begin(),
                          trace.normalized_bf16.begin() +
                              static_cast<std::ptrdiff_t>(f.d),
                          finite_bf16) &&
              std::all_of(trace.attention_hidden_bf16.begin(),
                          trace.attention_hidden_bf16.begin() +
                              static_cast<std::ptrdiff_t>(f.d),
                          finite_bf16),
          "successful trace returned a nonfinite seam");
}

void success_contract() {
  Fixture ordinary, traced;
  ordinary.reset_destinations();
  traced.reset_destinations();
  const Fixture ordinary_before = ordinary;
  const Fixture traced_before = traced;
  auto ordinary_params = ordinary.params();
  auto ordinary_work = ordinary.workspace_full();
  auto ordinary_out = ordinary.out_full();
  auto traced_params = traced.params();
  auto traced_work = traced.workspace_full();
  auto traced_out = traced.out_full();
  Trace traced_trace = traced.template trace_full<Trace>();
  const Result ordinary_result = invoke_parts(
      ordinary.residual_span(), ordinary.incoming_span(), ordinary.position,
      ordinary.state(), ordinary_params, ordinary_work, ordinary_out, nullptr,
      ordinary.template shape_value<PrivateShape>());
  const Result traced_result = invoke_parts(
      traced.residual_span(), traced.incoming_span(), traced.position,
      traced.state(), traced_params, traced_work, traced_out, &traced_trace,
      traced.template shape_value<PrivateShape>());

  check_commit(ordinary_before, ordinary, ordinary_result);
  check_commit(traced_before, traced, traced_result);
  check_result(ordinary, ordinary_result, ordinary_work, ordinary_out);
  check_result(traced, traced_result, traced_work, traced_out);
  check_trace(ordinary, Trace{}, ordinary_work, false);
  check_trace(traced, traced_trace, traced_work, true);
  require(ordinary.state_equal(traced) && ordinary.output_equal(traced),
          "ordinary and traced entries disagree on state or outputs");
  require(ordinary.external_equal(ordinary_before) &&
              traced.external_equal(traced_before),
          "successful step changed external read-only material");
  require(ordinary.tails_intact() && traced.tails_intact(),
          "successful step changed an unused state, work, output or trace tail");

  // Canonical empty state advances through three consecutive steps, consuming
  // exactly the payload committed by the previous call.
  Fixture chain(Shape{}, 0, 3, 2);
  chain.reset_destinations();
  for (std::uint32_t step = 0; step < 3; ++step) {
    const Fixture before = chain;
    auto params = chain.params();
    auto work = chain.workspace();
    auto out = chain.out_exact();
    Trace trace = chain.template trace_full<Trace>();
    const Result result = invoke_parts(
        chain.residual_span(), chain.incoming_span(), chain.position,
        chain.state(), params, work, out, &trace,
        chain.template shape_value<PrivateShape>());
    check_commit(before, chain, result);
    check_result(chain, result, work, out);
    check_trace(chain, trace, work, true);
    require(chain.state().next_position == step + 1,
            "continuous empty chain did not advance by one");
    chain.advance();
    require(chain.position == step + 1 && chain.tails_intact(),
            "continuous empty chain did not consume the committed state");
  }

  for (const std::uint32_t position : {127u, 128u}) {
    Fixture f(Shape{}, position, 0);
    f.reset_destinations();
    const Fixture before = f;
    const Result result = invoke_std(f, true);
    check_commit(before, f, result);
    check_result(f, result, f.workspace(), f.out_exact());
    require(f.base.local_rows_before == 127 && f.base.local_rows_after == 127,
            "window-boundary geometry is unexpected");
    require(f.tails_intact(), "window-boundary step changed a tail");
  }

  Fixture wide(Shape{}, 512, 0);
  wide.reset_destinations();
  const Fixture wide_before = wide;
  const Result wide_result = invoke_std(wide, false);
  check_commit(wide_before, wide, wide_result);
  check_result(wide, wide_result, wide.workspace(), wide.out_exact());
  require(wide.base.next_rows == 513 && wide.base.selected_rows == 512 &&
              wide.base.block_limit == 65,
          "N=513 synthetic prefix geometry is unexpected");
  require(wide.tails_intact(), "N=513 synthetic prefix step changed a tail");
}

template <class Mutate>
void rejected_unchanged(std::string_view label, bool observed, Mutate mutate) {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  Trace trace = f.template trace_full<Trace>();
  Buffers out = f.out_exact();
  mutate(f, params, work, trace, out);
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  try {
    rejects_invalid([&] {
      invoke_parts(f.residual_span(), f.incoming_span(), f.position, f.state(),
                   params, work, out, observed ? &trace : nullptr,
                   f.template shape_value<PrivateShape>());
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) &&
              state_snapshot_equal(f.state(), state_before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.trace_equal(before),
          std::string(label) + " changed caller storage");
}

void capacity_contract() {
  rejected_unchanged("hc fn short", false,
                     [](Fixture& f, Params& params, Workspace&, Trace&,
                        Buffers&) {
                       params.hc.fn_bits = params.hc.fn_bits.first(
                           sub::kMixCount * sub::kH * f.d - 1);
                     });
  rejected_unchanged("hc scale short", false,
                     [](Fixture&, Params& params, Workspace&, Trace&,
                        Buffers&) {
                       params.hc.scale_bits =
                           params.hc.scale_bits.first(2);
                     });
  rejected_unchanged("hc base short", false,
                     [](Fixture&, Params& params, Workspace&, Trace&,
                        Buffers&) {
                       params.hc.base_bits =
                           params.hc.base_bits.first(sub::kMixCount - 1);
                     });
  rejected_unchanged("norm weight short", false,
                     [](Fixture& f, Params& params, Workspace&, Trace&,
                        Buffers&) {
                       params.norm_weight = params.norm_weight.first(f.d - 1);
                     });
  rejected_unchanged("pre workspace short", false,
                     [](Fixture& f, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.pre.collapsed_bits =
                           work.pre.collapsed_bits.first(f.d - 1);
                     });
  rejected_unchanged("norm normalized short", false,
                     [](Fixture& f, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.norm.normalized_bits =
                           work.norm.normalized_bits.first(f.d - 1);
                     });
  rejected_unchanged("norm weighted short", false,
                     [](Fixture& f, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.norm.weighted_bits =
                           work.norm.weighted_bits.first(f.d - 1);
                     });
  rejected_unchanged("post expanded short", false,
                     [](Fixture& f, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.post.expanded_bits =
                           work.post.expanded_bits.first(sub::kH * f.d - 1);
                     });
  rejected_unchanged("post mixed short", false,
                     [](Fixture& f, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.post.mixed_bits =
                           work.post.mixed_bits.first(sub::kH * f.d - 1);
                     });
  rejected_unchanged("post merged short", false,
                     [](Fixture& f, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.post.merged_bits =
                           work.post.merged_bits.first(sub::kH * f.d - 1);
                     });
  rejected_unchanged("collapsed work short", false,
                     [](Fixture& f, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.collapsed_bf16 =
                           work.collapsed_bf16.first(f.d - 1);
                     });
  rejected_unchanged("normalized work short", false,
                     [](Fixture& f, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.normalized_bf16 =
                           work.normalized_bf16.first(f.d - 1);
                     });
  rejected_unchanged("staged hidden short", false,
                     [](Fixture& f, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.attention.staged.hidden_bf16 =
                           work.attention.staged.hidden_bf16.first(f.d - 1);
                     });
  rejected_unchanged("state main packed short", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers&) {
                       f.state().compressed.main_packed =
                           f.state().compressed.main_packed.first(
                               f.base.next_rows * (f.l / 2) - 1);
                     });
  rejected_unchanged("formal residual short", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers& out) {
                       out.residual_bf16 =
                           out.residual_bf16.first(sub::kH * f.d - 1);
                     });
  rejected_unchanged("formal current short", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers& out) {
                       out.current_kv_bf16 =
                           out.current_kv_bf16.first(f.l - 1);
                     });
  rejected_unchanged("formal selected short", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers& out) {
                       out.selected = out.selected.first(f.base.selected_rows - 1);
                     });
  rejected_unchanged("formal blocks short", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers& out) {
                       out.candidate_blocks =
                           out.candidate_blocks.first(f.base.block_limit - 1);
                     });
  rejected_unchanged("trace collapsed short", true,
                     [](Fixture& f, Params&, Workspace&, Trace& trace,
                        Buffers&) {
                       trace.collapsed_bf16 =
                           trace.collapsed_bf16.first(f.d - 1);
                     });
  rejected_unchanged("trace normalized short", true,
                     [](Fixture& f, Params&, Workspace&, Trace& trace,
                        Buffers&) {
                       trace.normalized_bf16 =
                           trace.normalized_bf16.first(f.d - 1);
                     });
  rejected_unchanged("trace hidden short", true,
                     [](Fixture& f, Params&, Workspace&, Trace& trace,
                        Buffers&) {
                       trace.attention_hidden_bf16 =
                           trace.attention_hidden_bf16.first(f.d - 1);
                     });

  Fixture extra(Shape{}, 3, 6);
  extra.reset_destinations();
  const Result result = invoke_std(extra, true);
  check_result(extra, result, extra.workspace(), extra.out_exact());
  require(extra.state().next_position == 4 && extra.tails_intact(),
          "extra state capacity was rejected or its unused rows changed");
}

void metadata_contract() {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out_exact();
  Trace trace = f.template trace_full<Trace>();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());

  rejects_invalid([&] {
    invoke_parts(f.residual_span(), f.incoming_span(), f.position + 1,
                 f.state(), params, work, out, &trace,
                 f.template shape_value<PrivateShape>());
  });
  require(f.external_equal(before) &&
              state_snapshot_equal(f.state(), state_before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.trace_equal(before),
          "position mismatch changed caller storage");

  f.state().next_position = attn::kRatio1KvContext;
  const Fixture terminal = f;
  const StateSnapshot terminal_state = snapshot_state(f.state());
  rejects_invalid([&] {
    invoke_parts(f.residual_span(), f.incoming_span(),
                 attn::kRatio1KvContext, f.state(), params, work, out, &trace,
                 f.template shape_value<PrivateShape>());
  });
  require(f.external_equal(terminal) &&
              state_snapshot_equal(f.state(), terminal_state) &&
              f.workspace_equal(terminal) && f.output_equal(terminal) &&
              f.trace_equal(terminal),
          "terminal context position changed caller storage");
  f.state().next_position = attn::kRatio1KvContext + 1;
  const Fixture past = f;
  const StateSnapshot past_state = snapshot_state(f.state());
  rejects_invalid([&] {
    invoke_parts(f.residual_span(), f.incoming_span(),
                 attn::kRatio1KvContext + 1, f.state(), params, work, out,
                 &trace, f.template shape_value<PrivateShape>());
  });
  require(f.external_equal(past) &&
              state_snapshot_equal(f.state(), past_state) &&
              f.workspace_equal(past) && f.output_equal(past) &&
              f.trace_equal(past),
          "past-context position changed caller storage");

  const auto shape_rejects = [](PrivateShape bad, std::string_view label) {
    Fixture probe;
    probe.reset_destinations();
    auto probe_params = probe.params();
    auto probe_work = probe.workspace();
    auto probe_out = probe.out_exact();
    Trace probe_trace = probe.template trace_full<Trace>();
    const Fixture probe_before = probe;
    const StateSnapshot probe_state = snapshot_state(probe.state());
    rejects_invalid([&] {
      invoke_parts(probe.residual_span(), probe.incoming_span(), probe.position,
                   probe.state(), probe_params, probe_work, probe_out,
                   &probe_trace, bad);
    });
    require(probe.full_equal(probe_before) &&
                state_snapshot_equal(probe.state(), probe_state),
            std::string(label) + " changed caller storage");
  };
  PrivateShape bad = f.template shape_value<PrivateShape>();
  bad.heads = 0;
  shape_rejects(bad, "invalid head count");
  bad = f.template shape_value<PrivateShape>();
  bad.head_dim = 48;
  shape_rejects(bad, "invalid head width");
  bad = f.template shape_value<PrivateShape>();
  bad.index_head_dim = 80;
  shape_rejects(bad, "invalid index head width");

  rejected_unchanged("hc dim mismatch", true,
                     [](Fixture& f, Params& params, Workspace&, Trace&,
                        Buffers&) {
                       params.hc.dim = f.d + 1;
                     });

  {
    Fixture empty;
    empty.reset_destinations();
    auto empty_params = empty.params();
    auto empty_work = empty.workspace();
    auto empty_out = empty.out_exact();
    const Fixture empty_before = empty;
    const StateSnapshot empty_state = snapshot_state(empty.state());
    rejects_invalid([&] {
      invoke_parts({}, {}, empty.position, empty.state(), empty_params,
                   empty_work, empty_out, nullptr,
                   empty.template shape_value<PrivateShape>());
    });
    require(empty.full_equal(empty_before) &&
                state_snapshot_equal(empty.state(), empty_state),
            "empty input rejection changed caller storage");
  }

  for (const unsigned budget : {0u, 12289u}) {
    Fixture probe;
    probe.reset_destinations();
    auto probe_params = probe.params();
    auto probe_work = probe.workspace();
    auto probe_out = probe.out_exact();
    Trace probe_trace = probe.template trace_full<Trace>();
    const Fixture probe_before = probe;
    rejects_invalid([&] {
      invoke_parts(probe.residual_span(), probe.incoming_span(), probe.position,
                   probe.state(), probe_params, probe_work, probe_out,
                   &probe_trace, probe.template shape_value<PrivateShape>(),
                   budget);
    });
    require(probe.full_equal(probe_before),
            "invalid certification budget changed caller storage");
  }
}

void content_contract() {
  rejected_unchanged("nonfinite residual", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers&) {
                       poke(std::span<const std::uint16_t>(f.residual), 0,
                            0x7F80u);
                     });
  rejected_unchanged("nonfinite incoming pre", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers&) {
                       poke(std::span<const std::uint32_t>(f.incoming), 0,
                            0x7F800000u);
                     });
  rejected_unchanged("nonfinite hc fn", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers&) {
                       poke(std::span<const std::uint32_t>(f.hc_fn), 0,
                            0x7FC00001u);
                     });
  rejected_unchanged("nonfinite hc scale", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers&) {
                       poke(std::span<const std::uint32_t>(f.hc_scale), 0,
                            0x7F800000u);
                     });
  rejected_unchanged("nonfinite hc base", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers&) {
                       poke(std::span<const std::uint32_t>(f.hc_base), 0,
                            0x7FC00001u);
                     });
  rejected_unchanged("nonfinite norm weight", true,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers&) {
                       poke(std::span<const std::uint16_t>(f.norm_weight), 0,
                            0x7F80u);
                     });
  rejected_unchanged("zero old main scale", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers&) {
                       poke(f.state().compressed.main_scales, 0,
                            std::uint8_t{0});
                     });
  rejected_unchanged("nonfinite old swa", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers&) {
                       poke(f.state().swa_bf16, 0, std::uint16_t{0x7F80u});
                     });
  rejected_unchanged("nonfinite late output weight", true,
                     [](Fixture&, Params& params, Workspace&, Trace&,
                        Buffers&) {
                       poke(params.attention.attention.output_projection.wo_a
                                .weight_bf16,
                            0, std::uint16_t{0x7F80u});
                     });
  // Joint external preflight: an old-prefix defect, an outer norm defect and a
  // late Full weight arrive together; no workspace cell may be evaluated.
  rejected_unchanged("joint old, outer and late defects", true,
                     [](Fixture& f, Params& params, Workspace&, Trace&,
                        Buffers&) {
                       poke(f.state().swa_bf16, 0, std::uint16_t{0x7F80u});
                       poke(std::span<const std::uint16_t>(f.norm_weight), 0,
                            std::uint16_t{0x7F80u});
                       poke(params.attention.attention.output_projection.wo_a
                                .weight_bf16,
                            0, std::uint16_t{0x7F80u});
                     });
}

void alias_contract() {
  rejected_unchanged("pre workspace aliases read-only hc", false,
                     [](Fixture& f, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.pre.collapsed_bits = {
                           f.hc_fn.data(), f.d};
                     });
  rejected_unchanged("collapsed work aliases read-only norm", true,
                     [](Fixture& f, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.collapsed_bf16 = {
                           const_cast<std::uint16_t*>(f.norm_weight.data()),
                           f.d};
                     });
  rejected_unchanged("nested work prefixes overlap", false,
                     [](Fixture&, Params&, Workspace& work, Trace&,
                        Buffers&) {
                       work.normalized_bf16 = work.collapsed_bf16;
                     });
  rejected_unchanged("state payload aliases read-only norm", false,
                     [](Fixture& f, Params& params, Workspace&, Trace&,
                        Buffers&) {
                       params.norm_weight = f.state().swa_bf16.first(f.d);
                     });
  rejected_unchanged("formal residual aliases state payload", false,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers& out) {
                       out.residual_bf16 = {
                           f.state().swa_bf16.data(), sub::kH * f.d};
                     });
  rejected_unchanged("formal residual aliases read-only residual", true,
                     [](Fixture& f, Params&, Workspace&, Trace&, Buffers& out) {
                       out.residual_bf16 = {
                           const_cast<std::uint16_t*>(f.residual.data()),
                           sub::kH * f.d};
                     });
  rejected_unchanged("trace aliases formal residual", true,
                     [](Fixture& f, Params&, Workspace&, Trace& trace,
                        Buffers&) {
                       trace.collapsed_bf16 = {f.residual_out.data(), f.d};
                     });
  rejected_unchanged("trace aliases workspace write prefix", true,
                     [](Fixture&, Params&, Workspace& work, Trace& trace,
                        Buffers&) {
                       trace.normalized_bf16 = work.normalized_bf16;
                     });

  // The state object itself must not sit inside its own payload range.
  {
    Fixture self;
    self.reset_destinations();
    auto params = self.params();
    auto work = self.workspace();
    auto out = self.out_exact();
    Trace trace = self.template trace_full<Trace>();
    std::vector<std::uint64_t> storage(
        (sizeof(State) + self.base.next_rows * self.l / 2 + 63) / 64 * 8 + 8,
        0);
    auto* raw = reinterpret_cast<std::byte*>(storage.data());
    auto* placed = new (raw) State(self.state());
    placed->compressed.main_packed = {
        reinterpret_cast<std::uint8_t*>(raw),
        self.base.next_rows * (self.l / 2)};
    const Fixture before = self;
    const StateDesc placed_desc = state_desc(*placed);
    rejects_invalid([&] {
      invoke_parts(self.residual_span(), self.incoming_span(), self.position,
                   *placed, params, work, out, &trace,
                   self.template shape_value<PrivateShape>());
    });
    require(self.external_equal(before) && self.output_equal(before) &&
                self.trace_equal(before) &&
                self.workspace_equal(before) &&
                state_desc(*placed) == placed_desc,
            "state-object self alias rejection changed caller storage");
  }

  // Read-only payloads may share storage exactly.
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    params.norm_weight = {f.residual.data(), f.d};
    auto work = f.workspace();
    auto out = f.out_exact();
    const Result result = invoke_parts(
        f.residual_span(), f.incoming_span(), f.position, f.state(), params,
        work, out, nullptr, f.template shape_value<PrivateShape>());
    check_result(f, result, work, out);
  }

  // Workspace effective prefixes may be exactly adjacent.
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out_exact();
    std::vector<std::uint16_t> shared(2 * f.d + 1, std::uint16_t{0x3F80u});
    work.collapsed_bf16 = std::span<std::uint16_t>(shared).first(f.d + 1);
    work.normalized_bf16 = std::span<std::uint16_t>(shared).subspan(f.d, f.d);
    const Result result = invoke_parts(
        f.residual_span(), f.incoming_span(), f.position, f.state(), params,
        work, out, nullptr, f.template shape_value<PrivateShape>());
    check_result(f, result, work, out);
  }

  // Formal output fields may be exactly adjacent; only their effective
  // prefixes are written and the returned descriptors keep those lengths.
  {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> halves(sub::kH * f.d + f.l, 0);
    std::vector<std::int32_t> slots(f.base.selected_rows + f.base.block_limit,
                                    0);
    Buffers out{};
    out.residual_bf16 = std::span<std::uint16_t>(halves).first(sub::kH * f.d);
    out.current_kv_bf16 =
        std::span<std::uint16_t>(halves).subspan(sub::kH * f.d, f.l);
    out.selected = std::span<std::int32_t>(slots).first(f.base.selected_rows);
    out.candidate_blocks =
        std::span<std::int32_t>(slots).subspan(f.base.selected_rows,
                                               f.base.block_limit);
    const Result result = invoke_parts(
        f.residual_span(), f.incoming_span(), f.position, f.state(), params,
        work, out, nullptr, f.template shape_value<PrivateShape>());
    check_result(f, result, work, out);
  }
}

bool prefix_written(std::span<const std::uint16_t> values, std::size_t count) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(count),
                     [](std::uint16_t value) {
                       return value != sub::kFill16;
                     });
}

void check_late_rejection(Fixture& f, bool observed) {
  f.reset_destinations();
  const auto saved_codes = f.base.attention_inputs.wo_b_codes;
  const auto saved_scales = f.base.attention_inputs.wo_b_scales;
  f.make_hidden_overflow();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out_exact();
  Trace trace = f.template trace_full<Trace>();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  rejects_invalid([&] {
    invoke_parts(f.residual_span(), f.incoming_span(), f.position, f.state(),
                 params, work, out, observed ? &trace : nullptr,
                 f.template shape_value<PrivateShape>());
  });
  require(f.external_equal(before) &&
              state_snapshot_equal(f.state(), state_before) &&
              f.output_equal(before) && f.trace_equal(before) &&
              f.base.state_tail_intact(),
          "late hidden-domain failure changed read-only material, state, output "
          "or trace");
  require(prefix_written(f.collapsed_work, f.d) &&
              prefix_written(f.normalized_work, f.d),
          "late hidden-domain failure did not reach the outer staging rows");
  require(std::any_of(f.base.attention_arena.hidden_out.begin(),
                      f.base.attention_arena.hidden_out.begin() +
                          static_cast<std::ptrdiff_t>(f.d),
                      nonfinite_bf16),
          "late hidden-domain failure did not produce a nonfinite Full hidden");
  require(prefix_written(
              std::span<const std::uint16_t>(
                  f.base.attention_arena.current_kv_out)
                  .first(f.l),
              f.l),
          "late hidden-domain failure did not produce the attention current KV");
  require(std::all_of(f.residual_out.begin(), f.residual_out.end(),
                      [](std::uint16_t value) {
                        return value == sub::kFill16;
                      }) &&
              std::all_of(f.base.current_kv_out.begin(),
                          f.base.current_kv_out.end(),
                          [](std::uint16_t value) {
                            return value == sub::kFill16;
                          }),
          "late failure published a formal residual or current KV");
  if (observed) {
    require(std::all_of(f.trace_collapsed.begin(), f.trace_collapsed.end(),
                        [](std::uint16_t value) {
                          return value == sub::kFill16;
                        }) &&
                std::all_of(f.trace_normalized.begin(),
                            f.trace_normalized.end(),
                            [](std::uint16_t value) {
                              return value == sub::kFill16;
                            }) &&
                std::all_of(f.trace_hidden.begin(), f.trace_hidden.end(),
                            [](std::uint16_t value) {
                              return value == sub::kFill16;
                            }),
            "late failure published trace observations");
  }

  f.base.attention_inputs.wo_b_codes = saved_codes;
  f.base.attention_inputs.wo_b_scales = saved_scales;
  Fixture expected;
  expected.reset_destinations();
  invoke_std(expected, observed);
  auto retry_params = f.params();
  auto retry_work = f.workspace();
  auto retry_out = f.out_exact();
  Trace retry_trace = f.template trace_full<Trace>();
  invoke_parts(f.residual_span(), f.incoming_span(), f.position, f.state(),
               retry_params, retry_work, retry_out,
               observed ? &retry_trace : nullptr,
               f.template shape_value<PrivateShape>());
  require(f.state_equal(expected) && f.output_equal(expected) &&
              f.trace_equal(expected),
          "retry after late hidden-domain failure differs from the no-failure "
          "path");
}

void check_exhaustion(Fixture& f, bool observed) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out_exact();
  Trace trace = f.template trace_full<Trace>();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  rejects_runtime([&] {
    invoke_parts(f.residual_span(), f.incoming_span(), f.position, f.state(),
                 params, work, out, observed ? &trace : nullptr,
                 f.template shape_value<PrivateShape>(), 1);
  });
  require(f.external_equal(before) &&
              state_snapshot_equal(f.state(), state_before) &&
              f.output_equal(before) && f.trace_equal(before) &&
              f.base.state_tail_intact(),
          "certification exhaustion changed protected storage");
}

void check_invalid_rejection(Fixture& f, bool observed) {
  f.reset_destinations();
  poke(std::span<const std::uint16_t>(f.norm_weight), 0,
       std::uint16_t{0x7F80u});
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out_exact();
  Trace trace = f.template trace_full<Trace>();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state());
  rejects_invalid([&] {
    invoke_parts(f.residual_span(), f.incoming_span(), f.position, f.state(),
                 params, work, out, observed ? &trace : nullptr,
                 f.template shape_value<PrivateShape>());
  });
  require(f.external_equal(before) &&
              state_snapshot_equal(f.state(), state_before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.trace_equal(before),
          "external rejection changed caller storage");
}

void runtime_contract() {
  for (const bool observed : {false, true}) {
    Fixture late;
    check_late_rejection(late, observed);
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
    Fixture ordinary;
    ordinary.reset_destinations();
    invoke_std(ordinary, false);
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
  auto ordinary_out = ordinary.out_exact();
  without_allocations([&] {
    invoke_parts(ordinary.residual_span(), ordinary.incoming_span(),
                 ordinary.position, ordinary.state(), ordinary_params,
                 ordinary_work, ordinary_out, nullptr,
                 ordinary.template shape_value<PrivateShape>());
  });
  Fixture traced;
  traced.reset_destinations();
  auto traced_params = traced.params();
  auto traced_work = traced.workspace();
  auto traced_out = traced.out_exact();
  Trace trace = traced.template trace_full<Trace>();
  without_allocations([&] {
    invoke_parts(traced.residual_span(), traced.incoming_span(), traced.position,
                 traced.state(), traced_params, traced_work, traced_out,
                 &trace, traced.template shape_value<PrivateShape>());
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
  constexpr unsigned kSetting = 0x1F80u | 0x6000u | 0x8040u | 0x3Fu;
  const ratio1_attention_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned setting = (saved & ~0xE07Fu) | kSetting;
  with_csr(setting, [&] {
    stage("ordinary success");
    Fixture ordinary;
    ordinary.reset_destinations();
    invoke_std(ordinary, false);
    stage("traced success");
    Fixture traced;
    traced.reset_destinations();
    invoke_std(traced, true);
    stage("ordinary external rejection");
    Fixture invalid_ordinary;
    check_invalid_rejection(invalid_ordinary, false);
    stage("traced external rejection");
    Fixture invalid_traced;
    check_invalid_rejection(invalid_traced, true);
    stage("ordinary runtime failure");
    Fixture late_ordinary;
    check_late_rejection(late_ordinary, false);
    stage("traced runtime failure");
    Fixture late_traced;
    check_late_rejection(late_traced, true);
    stage("ordinary exhaustion");
    Fixture exhausted_ordinary;
    check_exhaustion(exhausted_ordinary, false);
    stage("traced exhaustion");
    Fixture exhausted_traced;
    check_exhaustion(exhausted_traced, true);
  });
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

void certification_contract() {
  stage("private runtime budget exhaustion and retry");
  for (const bool observed : {false, true}) {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out_exact();
    Trace trace = f.template trace_full<Trace>();
    const Fixture before = f;
    const StateSnapshot state_before = snapshot_state(f.state());
    rejects_runtime([&] {
      invoke_parts(f.residual_span(), f.incoming_span(), f.position, f.state(),
                   params, work, out, observed ? &trace : nullptr,
                   f.template shape_value<PrivateShape>(), 1);
    });
    require(f.external_equal(before) &&
                state_snapshot_equal(f.state(), state_before) &&
                f.output_equal(before) && f.trace_equal(before) &&
                f.base.state_tail_intact(),
            "certification exhaustion changed protected storage");
    Fixture expected;
    expected.reset_destinations();
    invoke_std(expected, observed);
    invoke_std(f, observed);
    require(f.state_equal(expected) && f.output_equal(expected) &&
                f.trace_equal(expected),
            "retry after exhaustion differs from the no-failure path");
  }
  for (const unsigned budget : {0u, 12289u}) {
    Fixture invalid;
    invalid.reset_destinations();
    const Fixture invalid_before = invalid;
    auto params = invalid.params();
    auto work = invalid.workspace();
    auto out = invalid.out_exact();
    Trace trace = invalid.template trace_full<Trace>();
    rejects_invalid([&] {
      invoke_parts(invalid.residual_span(), invalid.incoming_span(),
                   invalid.position, invalid.state(), params, work, out, &trace,
                   invalid.template shape_value<PrivateShape>(), budget);
    });
    require(invalid.full_equal(invalid_before),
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
  else {
    std::cerr << "ratio1_attention_sublayer_contract: expected --suite "
                 "{contract|environment|certification}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment" &&
      suite != "certification") {
    std::cerr << "ratio1_attention_sublayer_contract: unknown or empty suite\n";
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
      stage("resource");
      resource_contract();
    } else if (suite == "environment") {
      environment_contract();
    } else {
      certification_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0064 sublayer " << suite << ": " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0064 sublayer " << suite << " suite passed\n";
  return 0;
}
