// P0061 runtime contract, environment and certification suites. The private
// 64/96 head shape executes real arithmetic through the new same-core entry;
// the full model shape is covered by the public consumer. Each category uses
// one representative rather than a combinatorial matrix.

#include "df/attn/ratio1_attention_runtime.h"
#include "ratio1_attention_runtime_detail.h"
#include "ratio1_attention_runtime_production_fixture.h"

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
namespace rt = ratio1_runtime_test;
using Fixture = rt::Fixture;
using Shape = rt::Shape;
using PrivateShape = detail::Ratio1AttentionShape;
using State = attn::Ratio1AttentionRuntimeState;
using Params = attn::Ratio1AttentionRuntimeParams;
using Work = attn::Ratio1AttentionRuntimeWorkspace;
using Buffers = attn::Ratio1AttentionBuffers;
using Result = attn::Ratio1AttentionResult;
using Trace = detail::Ratio1AttentionRuntimeTrace;
using AttentionInputs = rt::AttentionInputs;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0061 contract: " << name << '\n' << std::flush;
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
            "runtime failure changed the floating-point environment");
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
                    state.compressed.main_packed.end(), saved.main_packed.begin()) &&
         std::equal(state.compressed.main_scales.begin(),
                    state.compressed.main_scales.end(), saved.main_scales.begin()) &&
         std::equal(state.compressed.index_packed.begin(),
                    state.compressed.index_packed.end(), saved.index_packed.begin()) &&
         std::equal(state.compressed.index_scales.begin(),
                    state.compressed.index_scales.end(), saved.index_scales.begin()) &&
         std::equal(state.swa_bf16.begin(), state.swa_bf16.end(),
                    saved.swa.begin());
}

Result invoke_parts(std::span<const std::uint16_t> input, State& state,
                    std::uint32_t position, Params params, Work work,
                    Buffers out, const Trace* trace, PrivateShape shape,
                    unsigned budget = 12288) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before, "one runtime step changed MXCSR");
  };
  try {
    Result result = detail::evaluate_ratio1_attention_step(
        input, position, state, params, work, out, trace, shape, budget);
    unchanged();
    return result;
  } catch (...) {
    unchanged();
    throw;
  }
}

Result invoke_std(Fixture& f, bool observed, unsigned budget = 12288,
                  Trace* trace = nullptr) {
  Trace local = f.trace_full<Trace>();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out_exact();
  return invoke_parts(f.input_span(), f.state, f.p, params, work, out,
                      observed ? (trace == nullptr ? &local : trace) : nullptr,
                      f.shape_value<PrivateShape>(), budget);
}

void check_selection(const Fixture& f, const Result& result) {
  require(result.selection.selected.size() == f.selected_rows,
          "selected size is not M");
  for (std::size_t index = 0; index < result.selection.selected.size(); ++index) {
    const std::int32_t slot = result.selection.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < f.next_rows,
            "selected slot is outside visible rows");
    require(index == 0 || slot > result.selection.selected[index - 1],
            "selected slots are not strictly ascending");
  }
  require(result.selection.pool.position == f.p,
          "pool position is not the step position");
  require(result.selection.pool.visible_rows == f.next_rows,
          "pool visible rows are not N");
  require(result.selection.pool.blocks.size() == f.block_limit,
          "pool block count is not P");
  for (std::size_t index = 0; index < result.selection.pool.blocks.size();
       ++index) {
    const std::int32_t block = result.selection.pool.blocks[index];
    require(block >= 0 && static_cast<std::size_t>(block) < f.block_count,
            "pool block id is outside the block grid");
    require(index == 0 || block > result.selection.pool.blocks[index - 1],
            "pool block ids are not strictly ascending");
  }
}

void check_result(Fixture& f, const Result& result, const Work& work) {
  require(result.hidden_bf16.data() == f.hidden_out.data() &&
              result.hidden_bf16.size() == f.shape.dim,
          "hidden descriptor does not borrow the formal prefix");
  require(result.current_kv_bf16.data() == f.current_kv_out.data() &&
              result.current_kv_bf16.size() == f.shape.head_dim,
          "current KV descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() == f.selected_out.data() &&
              result.selection.selected.size() == f.selected_rows,
          "selected descriptor does not borrow the formal prefix");
  require(result.selection.pool.blocks.data() == f.blocks_out.data() &&
              result.selection.pool.blocks.size() == f.block_limit,
          "block descriptor does not borrow the formal prefix");
  require(result.hidden_bf16.data() != work.staged.hidden_bf16.data() &&
              result.current_kv_bf16.data() !=
                  work.staged.current_kv_bf16.data() &&
              result.selection.selected.data() != work.staged.selected.data() &&
              result.selection.pool.blocks.data() !=
                  work.staged.candidate_blocks.data() &&
              result.hidden_bf16.data() != work.attention.hidden_bf16.data() &&
              static_cast<const void*>(result.hidden_bf16.data()) !=
                  static_cast<const void*>(work.new_rows.main_packed.data()),
          "a formal descriptor points into the workspace");
  check_selection(f, result);
}

void check_window(const std::vector<std::uint16_t>& before,
                  const std::vector<std::uint16_t>& after,
                  std::span<const std::uint16_t> current, std::size_t head_dim,
                  std::size_t rows_before, std::size_t rows_after) {
  if (rows_after > rows_before) {
    for (std::size_t row = 0; row < rows_before; ++row)
      require(std::equal(before.begin() + static_cast<std::ptrdiff_t>(row * head_dim),
                         before.begin() +
                             static_cast<std::ptrdiff_t>((row + 1) * head_dim),
                         after.begin() +
                             static_cast<std::ptrdiff_t>(row * head_dim)),
              "runtime window did not keep an existing row");
    require(std::equal(current.begin(), current.end(),
                       after.begin() +
                           static_cast<std::ptrdiff_t>(rows_before * head_dim)),
            "runtime window did not append the current KV row");
    return;
  }
  require(rows_after == rows_before && rows_before > 0,
          "runtime window roll metadata is inconsistent");
  for (std::size_t row = 0; row + 1 < rows_before; ++row)
    require(std::equal(before.begin() +
                           static_cast<std::ptrdiff_t>((row + 1) * head_dim),
                       before.begin() +
                           static_cast<std::ptrdiff_t>((row + 2) * head_dim),
                       after.begin() +
                           static_cast<std::ptrdiff_t>(row * head_dim)),
            "runtime window did not roll by one row in order");
  require(std::equal(current.begin(), current.end(),
                     after.begin() +
                         static_cast<std::ptrdiff_t>((rows_before - 1) * head_dim)),
          "runtime window did not append the current KV row");
}

void check_commit(const Fixture& before, const Fixture& after,
                  const Result& result) {
  const std::size_t L = before.shape.head_dim, I = before.shape.index_head_dim;
  const std::size_t slot = before.history_rows;
  require(after.state.next_position == before.p + 1,
          "successful step did not commit position + 1");
  const auto rows_equal = [slot](const std::vector<std::uint8_t>& old_values,
                                 const std::vector<std::uint8_t>& new_values,
                                 std::size_t width) {
    return std::equal(old_values.begin(),
                      old_values.begin() +
                          static_cast<std::ptrdiff_t>(slot * width),
                      new_values.begin());
  };
  require(rows_equal(before.main_packed, after.main_packed, L / 2) &&
              rows_equal(before.main_scales, after.main_scales, L / 16) &&
              rows_equal(before.index_packed, after.index_packed, I / 2) &&
              rows_equal(before.index_scales, after.index_scales, I / 32),
          "successful step rewrote the committed compressed prefix");
  require(std::equal(after.main_packed.begin() +
                         static_cast<std::ptrdiff_t>(slot * (L / 2)),
                     after.main_packed.begin() +
                         static_cast<std::ptrdiff_t>((slot + 1) * (L / 2)),
                     after.kv_arena.out_main_packed.begin()) &&
              std::equal(after.main_scales.begin() +
                             static_cast<std::ptrdiff_t>(slot * (L / 16)),
                         after.main_scales.begin() +
                             static_cast<std::ptrdiff_t>((slot + 1) * (L / 16)),
                         after.kv_arena.out_main_scales.begin()) &&
              std::equal(after.index_packed.begin() +
                             static_cast<std::ptrdiff_t>(slot * (I / 2)),
                         after.index_packed.begin() +
                             static_cast<std::ptrdiff_t>((slot + 1) * (I / 2)),
                         after.kv_arena.out_index_packed.begin()) &&
              std::equal(after.index_scales.begin() +
                             static_cast<std::ptrdiff_t>(slot * (I / 32)),
                         after.index_scales.begin() +
                             static_cast<std::ptrdiff_t>((slot + 1) * (I / 32)),
                         after.kv_arena.out_index_scales.begin()),
          "successful step did not commit this step's new row");
  check_window(before.swa, after.swa, result.current_kv_bf16, L,
               before.local_rows_before, before.local_rows_after);
  require(after.state_tail_intact(),
          "successful step changed a state capacity tail");
}

template <class Mutate>
void rejected_unchanged(std::string_view label, bool observed, Mutate mutate) {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  Trace trace = f.trace_full<Trace>();
  Buffers out = f.out_exact();
  mutate(f, params, work, trace, out);
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state);
  try {
    rejects_invalid([&] {
      invoke_parts(f.input_span(), f.state, f.p, params, work, out,
                   observed ? &trace : nullptr,
                   f.shape_value<PrivateShape>());
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) &&
              state_snapshot_equal(f.state, state_before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.trace_equal(before) && f.state_tail_intact() &&
              f.tails_intact(),
          std::string(label) + " changed caller storage");
}

void success_contract() {
  Fixture ordinary, traced;
  ordinary.reset_destinations();
  traced.reset_destinations();
  const Fixture ordinary_before = ordinary;
  const Fixture traced_before = traced;
  auto ordinary_params = ordinary.params();
  auto ordinary_work = ordinary.workspace();
  auto ordinary_out = ordinary.out_exact();
  auto traced_params = traced.params();
  auto traced_work = traced.workspace();
  auto traced_out = traced.out_exact();
  Trace traced_trace = traced.trace_full<Trace>();
  const Result ordinary_result = invoke_parts(
      ordinary.input_span(), ordinary.state, ordinary.p, ordinary_params,
      ordinary_work, ordinary_out, nullptr, ordinary.shape_value<PrivateShape>());
  const Result traced_result = invoke_parts(
      traced.input_span(), traced.state, traced.p, traced_params, traced_work,
      traced_out, &traced_trace, traced.shape_value<PrivateShape>());

  check_commit(ordinary_before, ordinary, ordinary_result);
  check_commit(traced_before, traced, traced_result);
  check_result(ordinary, ordinary_result, ordinary_work);
  check_result(traced, traced_result, traced_work);
  require(ordinary.state_equal(traced) && ordinary.output_equal(traced),
          "ordinary and traced entries disagree on state or outputs");
  require(ordinary.external_equal(ordinary_before) &&
              traced.external_equal(traced_before),
          "successful step changed external read-only material");
  require(ordinary.tails_intact() && traced.tails_intact(),
          "successful step changed a state or work tail");
  require(std::equal(traced_trace.qr_bf16.begin(), traced_trace.qr_bf16.end(),
                     traced_work.attention.qr_bf16.begin()),
          "traced qr disagrees with the same-call projection workspace");
  require(Fixture::all_fill(ordinary.t_qr_bf16, rt::kFill16),
          "ordinary entry wrote the trace observation");
  require(std::all_of(traced.current_kv_out.begin(),
                      traced.current_kv_out.begin() +
                          static_cast<std::ptrdiff_t>(traced.shape.head_dim),
                      [](std::uint16_t bits) {
                        return (bits & 0x7F80u) != 0x7F80u;
                      }),
          "successful step returned a nonfinite current KV row");

  // Canonical empty p=0 state advances through four consecutive steps; each
  // next call consumes exactly the payload committed by the previous one.
  Fixture chain(Shape{}, 0, 4, 3);
  chain.reset_destinations();
  const std::vector<std::uint16_t> chain_input = chain.attention_inputs.input;
  for (std::uint32_t step = 0; step < 4; ++step) {
    const Fixture before = chain;
    auto params = chain.params();
    auto work = chain.workspace();
    auto out = chain.out_exact();
    Trace trace = chain.trace_full<Trace>();
    const Result result = invoke_parts(
        chain.input_span(), chain.state, chain.p, params, work, out, &trace,
        chain.shape_value<PrivateShape>());
    check_commit(before, chain, result);
    check_result(chain, result, work);
    require(chain.state.next_position == step + 1,
            "continuous empty chain did not advance by one");
    chain.advance();
    require(chain.p == step + 1 && chain.tails_intact(),
            "continuous empty chain did not consume the committed state");
  }
  require(chain.attention_inputs.input == chain_input,
          "continuous chain changed the read-only input");

  for (const std::uint32_t position : {127u, 128u}) {
    Fixture f(Shape{}, position, 0);
    f.reset_destinations();
    const Fixture before = f;
    const Result result = invoke_std(f, true);
    check_commit(before, f, result);
    check_result(f, result, f.workspace());
    require(f.local_rows_before == 127 && f.local_rows_after == 127,
            "window-boundary geometry is unexpected");
    require(f.tails_intact(), "window-boundary step changed a tail");
  }

  Fixture wide(Shape{}, 512, 0);
  wide.reset_destinations();
  const Fixture wide_before = wide;
  const Result wide_result = invoke_std(wide, true);
  check_commit(wide_before, wide, wide_result);
  check_result(wide, wide_result, wide.workspace());
  require(wide.next_rows == 513 && wide.selected_rows == 512 &&
              wide.block_limit == 65,
          "N=513 synthetic prefix geometry is unexpected");
  require(wide.tails_intact(), "N=513 synthetic prefix step changed a tail");
}

void capacity_contract() {
  using Span = std::span<std::uint16_t>;
  rejected_unchanged("state main packed short", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       f.state.compressed.main_packed =
                           f.state.compressed.main_packed.first(
                               f.next_rows * (f.shape.head_dim / 2) - 1);
                     });
  rejected_unchanged("state main scales short", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       f.state.compressed.main_scales =
                           f.state.compressed.main_scales.first(
                               f.next_rows * (f.shape.head_dim / 16) - 1);
                     });
  rejected_unchanged("state index packed short", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       f.state.compressed.index_packed =
                           f.state.compressed.index_packed.first(
                               f.next_rows * (f.shape.index_head_dim / 2) - 1);
                     });
  rejected_unchanged("state index scales short", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       f.state.compressed.index_scales =
                           f.state.compressed.index_scales.first(
                               f.next_rows * (f.shape.index_head_dim / 32) - 1);
                     });
  rejected_unchanged("state swa short", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       f.state.swa_bf16 = f.state.swa_bf16.first(
                           f.local_rows_after * f.shape.head_dim - 1);
                     });
  rejected_unchanged("kv workspace short", false,
                     [](Fixture& f, Params&, Work& work, Trace&, Buffers&) {
                       work.kv.projection.accumulator_bits =
                           work.kv.projection.accumulator_bits.first(
                               f.shape.head_dim - 1);
                     });
  rejected_unchanged("attention workspace short", false,
                     [](Fixture& f, Params&, Work& work, Trace&, Buffers&) {
                       work.attention.selected =
                           work.attention.selected.first(f.selected_rows - 1);
                     });
  rejected_unchanged("new main packed short", false,
                     [](Fixture& f, Params&, Work& work, Trace&, Buffers&) {
                       work.new_rows.main_packed =
                           work.new_rows.main_packed.first(
                               f.shape.head_dim / 2 - 1);
                     });
  rejected_unchanged("new main scales short", false,
                     [](Fixture& f, Params&, Work& work, Trace&, Buffers&) {
                       work.new_rows.main_scales =
                           work.new_rows.main_scales.first(
                               f.shape.head_dim / 16 - 1);
                     });
  rejected_unchanged("new index packed short", false,
                     [](Fixture& f, Params&, Work& work, Trace&, Buffers&) {
                       work.new_rows.index_packed =
                           work.new_rows.index_packed.first(
                               f.shape.index_head_dim / 2 - 1);
                     });
  rejected_unchanged("new index scales short", false,
                     [](Fixture& f, Params&, Work& work, Trace&, Buffers&) {
                       work.new_rows.index_scales =
                           work.new_rows.index_scales.first(
                               f.shape.index_head_dim / 32 - 1);
                     });
  rejected_unchanged("staged hidden short", false,
                     [](Fixture& f, Params&, Work& work, Trace&, Buffers&) {
                       work.staged.hidden_bf16 =
                           work.staged.hidden_bf16.first(f.shape.dim - 1);
                     });
  rejected_unchanged("staged current short", false,
                     [](Fixture& f, Params&, Work& work, Trace&, Buffers&) {
                       work.staged.current_kv_bf16 =
                           work.staged.current_kv_bf16.first(
                               f.shape.head_dim - 1);
                     });
  rejected_unchanged("staged selected short", false,
                     [](Fixture& f, Params&, Work& work, Trace&, Buffers&) {
                       work.staged.selected =
                           work.staged.selected.first(f.selected_rows - 1);
                     });
  rejected_unchanged("staged blocks short", false,
                     [](Fixture& f, Params&, Work& work, Trace&, Buffers&) {
                       work.staged.candidate_blocks =
                           work.staged.candidate_blocks.first(f.block_limit - 1);
                     });
  rejected_unchanged("formal hidden short", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers& out) {
                       out.hidden_bf16 = out.hidden_bf16.first(f.shape.dim - 1);
                     });
  rejected_unchanged("formal current short", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers& out) {
                       out.current_kv_bf16 =
                           out.current_kv_bf16.first(f.shape.head_dim - 1);
                     });
  rejected_unchanged("formal selected short", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers& out) {
                       out.selected = out.selected.first(f.selected_rows - 1);
                     });
  rejected_unchanged("formal blocks short", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers& out) {
                       out.candidate_blocks =
                           out.candidate_blocks.first(f.block_limit - 1);
                     });
  rejected_unchanged("trace qr short", true,
                     [](Fixture& f, Params&, Work&, Trace& trace, Buffers&) {
                       trace.qr_bf16 =
                           trace.qr_bf16.first(f.shape.q_rank - 1);
                     });
  (void)sizeof(Span);

  Fixture extra(Shape{}, 3, 6);
  extra.reset_destinations();
  (void)invoke_std(extra, true);
  require(extra.state.next_position == 4 && extra.state_tail_intact(),
          "extra state capacity was rejected or its unused rows changed");
}

void metadata_contract() {
  Fixture f;
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out_exact();
  Trace trace = f.trace_full<Trace>();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state);

  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p + 1, params, work, out, &trace,
                 f.shape_value<PrivateShape>());
  });
  require(f.full_equal(before) && state_snapshot_equal(f.state, state_before),
          "position mismatch changed caller storage");

  f.state.next_position = attn::kRatio1KvContext;
  const Fixture terminal = f;
  const StateSnapshot terminal_state = snapshot_state(f.state);
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, attn::kRatio1KvContext, params, work,
                 out, &trace, f.shape_value<PrivateShape>());
  });
  require(f.full_equal(terminal) &&
              state_snapshot_equal(f.state, terminal_state),
          "terminal context position changed caller storage");
  f.state.next_position = attn::kRatio1KvContext + 1;
  const Fixture past_before = f;
  const StateSnapshot past_state = snapshot_state(f.state);
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, attn::kRatio1KvContext + 1, params,
                 work, out, &trace, f.shape_value<PrivateShape>());
  });
  require(f.full_equal(past_before) && state_snapshot_equal(f.state, past_state),
          "past-context position changed caller storage");

  const auto shape_rejects = [&](PrivateShape bad, std::string_view label) {
    Fixture probe;
    probe.reset_destinations();
    auto probe_params = probe.params();
    auto probe_work = probe.workspace();
    auto probe_out = probe.out_exact();
    Trace probe_trace = probe.trace_full<Trace>();
    const Fixture probe_before = probe;
    const StateSnapshot probe_state = snapshot_state(probe.state);
    rejects_invalid([&] {
      invoke_parts(probe.input_span(), probe.state, probe.p, probe_params,
                   probe_work, probe_out, &probe_trace, bad);
    });
    require(probe.full_equal(probe_before) &&
                state_snapshot_equal(probe.state, probe_state),
            std::string(label) + " changed caller storage");
  };
  PrivateShape bad = f.shape_value<PrivateShape>();
  bad.heads = 0;
  shape_rejects(bad, "invalid head count");
  bad = f.shape_value<PrivateShape>();
  bad.index_head_dim = 80;
  shape_rejects(bad, "invalid index head width");
  bad = f.shape_value<PrivateShape>();
  bad.head_dim = 48;
  shape_rejects(bad, "invalid rotary head width");
}

void content_contract() {
  rejected_unchanged("nonfinite input", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       poke(std::span<const std::uint16_t>(f.attention_inputs.input),
                            0, 0x7F80u);
                     });
  rejected_unchanged("nonfinite old swa", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       poke(f.state.swa_bf16, 0, 0x7F80u);
                     });
  rejected_unchanged("nonfinite old main scale", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       poke(f.state.compressed.main_scales, 0, std::uint8_t{0x7F});
                     });
  rejected_unchanged("zero old main scale", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       poke(f.state.compressed.main_scales, 0, std::uint8_t{0});
                     });
  rejected_unchanged("nonfinite old index reconstruction", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       poke(f.state.compressed.index_scales, 0, std::uint8_t{0xFE});
                       poke(f.state.compressed.index_packed, 0, std::uint8_t{0x07});
                     });
  rejected_unchanged("nonfinite kv weight", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       poke(std::span<const std::uint16_t>(f.kv_inputs.wkv), 0,
                            0x7F80u);
                     });
  rejected_unchanged("nonfinite q norm", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       poke(std::span<const std::uint16_t>(
                                f.attention_inputs.q_norm_weight),
                            0, 0x7F80u);
                     });
  rejected_unchanged("nonfinite sink", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       poke(std::span<const std::uint32_t>(
                                f.attention_inputs.sink),
                            0, 0x7F800000u);
                     });
  rejected_unchanged("nonfinite late output weight", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers&) {
                       poke(std::span<const std::uint16_t>(
                                f.attention_inputs.wo_a_weight),
                            0, 0x7F80u);
                     });
  // Joint external preflight: an old-prefix defect and a late finite weight
  // arrive together and must reject before any workspace cell is evaluated.
  rejected_unchanged("bad old prefix with bad late weight", true,
                     [](Fixture& f, Params& params, Work&, Trace& trace,
                        Buffers& out) {
                       poke(f.state.swa_bf16, 0, 0x7F80u);
                       poke(params.attention.output_projection.wo_a.weight_bf16,
                            0, 0x7F80u);
                       (void)trace;
                       (void)out;
                     });
}

void alias_contract() {
  rejected_unchanged("trace aliases formal output", true,
                     [](Fixture& f, Params&, Work&, Trace& trace, Buffers& out) {
                       trace.qr_bf16 =
                           {out.hidden_bf16.data(), f.shape.q_rank};
                     });
  rejected_unchanged("nested work prefixes overlap", false,
                     [](Fixture&, Params&, Work& work, Trace&, Buffers&) {
                       work.staged.hidden_bf16 = work.attention.hidden_bf16;
                     });
  rejected_unchanged("cross-component new-row alias", false,
                     [](Fixture&, Params&, Work& work, Trace&, Buffers&) {
                       work.new_rows.main_packed = work.kv.staged.main_packed;
                     });
  rejected_unchanged("state tail aliases staged output", false,
                     [](Fixture& f, Params&, Work& work, Trace&, Buffers&) {
                       work.staged.hidden_bf16 = {
                           f.state.swa_bf16.data() +
                               f.local_rows_before * f.shape.head_dim,
                           f.shape.dim};
                     });
  rejected_unchanged("state tail aliases formal output", false,
                     [](Fixture& f, Params&, Work&, Trace&, Buffers& out) {
                       out.hidden_bf16 = {
                           f.state.swa_bf16.data() +
                               f.local_rows_before * f.shape.head_dim,
                           f.shape.dim};
                     });
  rejected_unchanged("state payload aliases read-only material", false,
                     [](Fixture& f, Params& params, Work&, Trace&, Buffers&) {
                       f.state.swa_bf16 = {
                           const_cast<std::uint16_t*>(
                               params.kv.wkv_weight_bf16.data()),
                           f.local_rows_after * f.shape.head_dim};
                     });

  Fixture self;
  self.reset_destinations();
  auto self_params = self.params();
  auto self_work = self.workspace();
  auto self_out = self.out_exact();
  Trace self_trace = self.trace_full<Trace>();
  std::vector<std::uint64_t> storage(
      (sizeof(State) + self.next_rows * self.shape.head_dim / 2 + 63) / 64 * 8 + 8,
      0);
  auto* raw = reinterpret_cast<std::byte*>(storage.data());
  auto* placed = new (raw) State(self.state);
  placed->compressed.main_packed = {
      reinterpret_cast<std::uint8_t*>(raw),
      self.next_rows * (self.shape.head_dim / 2)};
  const Fixture self_before = self;
  const StateDesc placed_desc = state_desc(*placed);
  rejects_invalid([&] {
    invoke_parts(self.input_span(), *placed, self.p, self_params, self_work,
                 self_out, &self_trace, self.shape_value<PrivateShape>());
  });
  require(self.readonly_equal(self_before) && self.output_equal(self_before) &&
              self.trace_equal(self_before) && state_desc(*placed) == placed_desc,
          "state-object self alias rejection changed caller storage");

  Fixture adjacent;
  adjacent.reset_destinations();
  auto adjacent_params = adjacent.params();
  auto adjacent_work = adjacent.workspace();
  auto adjacent_out = adjacent.out_exact();
  Trace adjacent_trace = adjacent.trace_full<Trace>();
  std::vector<std::uint8_t> shared(
      adjacent.shape.head_dim / 2 + adjacent.shape.head_dim / 16 + 1, 0);
  adjacent_work.new_rows.main_packed = {
      shared.data(), adjacent.shape.head_dim / 2};
  adjacent_work.new_rows.main_scales = {
      shared.data() + adjacent.shape.head_dim / 2,
      adjacent.shape.head_dim / 16};
  invoke_parts(adjacent.input_span(), adjacent.state, adjacent.p,
               adjacent_params, adjacent_work, adjacent_out, &adjacent_trace,
               adjacent.shape_value<PrivateShape>());
  require(adjacent.state.next_position == adjacent.p + 1,
          "exact adjacency or unused work tail was rejected");
}

void make_attention_overflow(AttentionInputs& inputs) {
  std::fill(inputs.wq_a_scales.begin(), inputs.wq_a_scales.end(),
            std::uint8_t{0xFE});
  std::fill(inputs.wq_a_codes.begin(), inputs.wq_a_codes.end(),
            std::uint8_t{0x7E});
}

void make_late_failure(AttentionInputs& inputs) {
  const std::size_t group_k = inputs.geo.group_k;
  const std::size_t rows = inputs.shape.o_rank;
  for (std::size_t group = 0; group < inputs.shape.groups; ++group) {
    const std::size_t base = (group * rows + (rows - 1)) * group_k;
    std::fill(inputs.wo_a_weight.begin() + static_cast<std::ptrdiff_t>(base),
              inputs.wo_a_weight.begin() +
                  static_cast<std::ptrdiff_t>(base + group_k),
              std::uint16_t{0x7F7F});
  }
}

void check_late_rejection(Fixture& f) {
  make_late_failure(f.attention_inputs);
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out_exact();
  Trace trace = f.trace_full<Trace>();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state);
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p, params, work, out, &trace,
                 f.shape_value<PrivateShape>());
  });
  require(f.external_equal(before) &&
              state_snapshot_equal(f.state, state_before) &&
              f.output_equal(before) && f.trace_equal(before) &&
              f.state_tail_intact(),
          "late failure changed read-only material, state, output or trace");
  require(Fixture::all_fill(f.attention_arena.hidden_out, rt::kFill16) &&
              Fixture::all_fill(f.attention_arena.current_kv_out, rt::kFill16) &&
              Fixture::all_fill(f.attention_arena.selected_out, rt::kFillI32) &&
              Fixture::all_fill(f.attention_arena.blocks_out, rt::kFillI32),
          "late failure wrote a staged formal buffer");
  const auto& geo = f.attention_arena.geo;
  require(Fixture::prefix_written(f.attention_arena.work_selected,
                                  geo.selected_rows, rt::kFillI32) &&
              Fixture::prefix_written(f.attention_arena.work_candidate_blocks,
                                      geo.block_limit, rt::kFillI32) &&
              Fixture::prefix_written(f.attention_arena.candidates_bf16,
                                      geo.candidate_rows * f.shape.head_dim,
                                      rt::kFill16) &&
              Fixture::prefix_written(f.attention_arena.indices, geo.slots,
                                      rt::kFillI32) &&
              Fixture::prefix_written(f.attention_arena.attention_bf16,
                                      geo.q_count, rt::kFill16) &&
              Fixture::prefix_written(f.attention_arena.inverse_bf16,
                                      geo.q_count, rt::kFill16) &&
              Fixture::any_not_fill(f.attention_arena.wo_a_accumulator_bits,
                                    geo.middle, ratio1_attention_test::kFill32),
          "late failure did not reach the output-projection stage");
}

void check_exhaustion(Fixture& f) {
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out_exact();
  Trace trace = f.trace_full<Trace>();
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state);
  rejects_runtime([&] {
    invoke_parts(f.input_span(), f.state, f.p, params, work, out, &trace,
                 f.shape_value<PrivateShape>(), 1);
  });
  require(f.external_equal(before) &&
              state_snapshot_equal(f.state, state_before) &&
              f.output_equal(before) && f.trace_equal(before) &&
              f.state_tail_intact(),
          "certification exhaustion changed protected storage");
}

void check_invalid_rejection(Fixture& f) {
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out_exact();
  Trace trace = f.trace_full<Trace>();
  f.state.compressed.main_packed =
      f.state.compressed.main_packed.first(
          f.next_rows * (f.shape.head_dim / 2) - 1);
  const Fixture before = f;
  const StateSnapshot state_before = snapshot_state(f.state);
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p, params, work, out, &trace,
                 f.shape_value<PrivateShape>());
  });
  require(f.external_equal(before) &&
              state_snapshot_equal(f.state, state_before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.trace_equal(before) && f.state_tail_intact(),
          "capacity rejection changed caller storage");
}

void runtime_contract() {
  Fixture failed;
  failed.reset_destinations();
  const std::vector<std::uint8_t> saved_codes = failed.attention_inputs.wq_a_codes;
  const std::vector<std::uint8_t> saved_scales = failed.attention_inputs.wq_a_scales;
  make_attention_overflow(failed.attention_inputs);
  auto failed_params = failed.params();
  auto failed_work = failed.workspace();
  auto failed_out = failed.out_exact();
  Trace failed_trace = failed.trace_full<Trace>();
  const Fixture before = failed;
  const StateSnapshot state_before = snapshot_state(failed.state);
  rejects_invalid([&] {
    invoke_parts(failed.input_span(), failed.state, failed.p, failed_params,
                 failed_work, failed_out, &failed_trace,
                 failed.shape_value<PrivateShape>());
  });
  require(failed.external_equal(before) &&
              state_snapshot_equal(failed.state, state_before) &&
              failed.output_equal(before) && failed.trace_equal(before) &&
              failed.state_tail_intact(),
          "attention runtime failure changed protected storage");
  require(!failed.workspace_equal(before),
          "attention runtime failure never evaluated the workspace");

  restore_span(
      std::span<const std::uint8_t>(failed.attention_inputs.wq_a_codes),
      saved_codes);
  restore_span(
      std::span<const std::uint8_t>(failed.attention_inputs.wq_a_scales),
      saved_scales);
  Fixture expected;
  expected.reset_destinations();
  invoke_std(expected, true);
  auto retry_work = failed.workspace();
  auto retry_out = failed.out_exact();
  Trace retry_trace = failed.trace_full<Trace>();
  invoke_parts(failed.input_span(), failed.state, failed.p, failed.params(),
               retry_work, retry_out, &retry_trace,
               failed.shape_value<PrivateShape>());
  require(failed.state_equal(expected) && failed.output_equal(expected) &&
              failed.trace_equal(expected),
          "retry after runtime failure differs from the no-failure path");

  Fixture late;
  late.reset_destinations();
  check_late_rejection(late);

  Fixture exhausted(Shape{}, 2, 0);
  exhausted.reset_destinations();
  check_exhaustion(exhausted);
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
    invoke_parts(ordinary.input_span(), ordinary.state, ordinary.p,
                 ordinary_params, ordinary_work, ordinary_out, nullptr,
                 ordinary.shape_value<PrivateShape>());
  });
  Fixture traced;
  traced.reset_destinations();
  auto traced_params = traced.params();
  auto traced_work = traced.workspace();
  auto traced_out = traced.out_exact();
  Trace trace = traced.trace_full<Trace>();
  without_allocations([&] {
    invoke_parts(traced.input_span(), traced.state, traced.p, traced_params,
                 traced_work, traced_out, &trace,
                 traced.shape_value<PrivateShape>());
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

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 2> kFlush = {0x0000u, 0x8040u};
  const ratio1_attention_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base = (saved & ~0xE07Fu) | 0x1F80u | 0x8040u | 0x3Fu;
  Fixture base_ordinary, base_traced;
  base_ordinary.reset_destinations();
  base_traced.reset_destinations();
  with_csr(base, [&] {
    invoke_std(base_ordinary, false);
    invoke_std(base_traced, true);
  });
  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      const unsigned setting =
          (saved & ~0xE07Fu) | 0x1F80u | rounding | flush | 0x3Fu;
      std::cout << "P0061 environment: rounding=" << std::hex << rounding
                << " flush=" << flush << std::dec << '\n' << std::flush;
      Fixture ordinary, traced, invalid, late, exhausted;
      ordinary.reset_destinations();
      traced.reset_destinations();
      invalid.reset_destinations();
      late.reset_destinations();
      exhausted.reset_destinations();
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
        check_invalid_rejection(invalid);
        check_late_rejection(late);
        check_exhaustion(exhausted);
      });
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

void certification_contract() {
  stage("certification exhaustion and budget boundaries");
  for (const bool observed : {false, true}) {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.out_exact();
    Trace trace = f.trace_full<Trace>();
    const Fixture before = f;
    const StateSnapshot state_before = snapshot_state(f.state);
    rejects_runtime([&] {
      invoke_parts(f.input_span(), f.state, f.p, params, work, out,
                   observed ? &trace : nullptr, f.shape_value<PrivateShape>(),
                   1);
    });
    require(f.external_equal(before) &&
                state_snapshot_equal(f.state, state_before) &&
                f.output_equal(before) && f.trace_equal(before) &&
                f.state_tail_intact(),
            "certification exhaustion changed protected storage");
    Fixture expected;
    expected.reset_destinations();
    invoke_std(expected, observed);
    invoke_std(f, observed);
    require(f.state_equal(expected) && f.output_equal(expected) &&
                f.trace_equal(expected),
            "retry after exhaustion differs from the no-failure path");
    for (const unsigned budget : {0u, 12289u}) {
      Fixture invalid;
      invalid.reset_destinations();
      const Fixture invalid_before = invalid;
      auto invalid_params = invalid.params();
      auto invalid_work = invalid.workspace();
      auto invalid_out = invalid.out_exact();
      Trace invalid_trace = invalid.trace_full<Trace>();
      rejects_invalid([&] {
        invoke_parts(invalid.input_span(), invalid.state, invalid.p,
                     invalid_params, invalid_work, invalid_out,
                     observed ? &invalid_trace : nullptr,
                     invalid.shape_value<PrivateShape>(), budget);
      });
      require(invalid.full_equal(invalid_before),
              "invalid certification budget changed caller storage");
    }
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
    std::cerr << "ratio1_attention_runtime_contract: expected --suite "
                 "{contract|environment|certification}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment" &&
      suite != "certification") {
    std::cerr << "ratio1_attention_runtime_contract: unknown or empty suite\n";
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
    std::cerr << "P0061 runtime " << suite << ": " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0061 runtime " << suite << " suite passed\n";
  return 0;
}
