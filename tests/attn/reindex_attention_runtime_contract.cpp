// P0062 Reindex runtime contract, environment and certification suites. The
// private 32/32 small shape executes real arithmetic through the same-core
// detail entry; the full model shape is covered by the public consumer. Each
// category keeps one representative per protection role rather than a
// combinatorial matrix.

#include "df/attn/reindex_attention_runtime.h"

#include "reindex_attention_detail.h"
#include "reindex_attention_runtime_detail.h"
#include "reindex_attention_runtime_production_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
#include <numeric>
#include <pthread.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;
namespace rt = reindex_runtime_test;
using Fixture = rt::Fixture;
using Shape = rt::Shape;
using Geometry = rt::Geometry;
using PrivateShape = detail::ReindexAttentionShape;
using State = attn::ReindexAttentionRuntimeState;
using Shared = attn::ReindexAttentionSharedHistory;
using Params = attn::ReindexAttentionParams;
using Pool = attn::CandidatePool;
using Work = attn::ReindexAttentionRuntimeWorkspace;
using Buffers = attn::ReindexAttentionBuffers;
using Result = attn::ReindexAttentionResult;
using Trace = detail::ReindexAttentionRuntimeTrace;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};
std::size_t g_checks = 0;

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
  ++g_checks;
}

void stage(std::string_view name) {
  std::cout << "P0062 runtime contract: " << name << '\n' << std::flush;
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
  } catch (const std::overflow_error& error) {
    throw std::runtime_error(std::string("expected certification runtime_error, "
                                         "got overflow_error: ") +
                             error.what());
  } catch (const std::runtime_error&) {
    return;
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("expected runtime_error: ") +
                             error.what());
  }
  throw std::runtime_error("expected std::runtime_error");
}

template <class Call>
void rejects_overflow(Call call) {
  try {
    call();
  } catch (const std::overflow_error&) {
    return;
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("expected overflow_error: ") +
                             error.what());
  }
  throw std::runtime_error("expected std::overflow_error");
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
  const void* data;
  std::size_t size;
  bool operator==(const StateDesc&) const = default;
};

StateDesc state_desc(const State& state) {
  return {state.next_position, state.swa_bf16.data(), state.swa_bf16.size()};
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

Result invoke_parts(std::span<const std::uint16_t> input, State& state,
                    std::uint32_t position, Shared shared, Pool pool,
                    Params params, Work work, Buffers out,
                    const Trace* trace, PrivateShape shape,
                    unsigned budget = 12288) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before, "one runtime step changed MXCSR");
  };
  try {
    Result result = detail::evaluate_reindex_attention_step(
        input, position, state, shared, pool, params, work, out, trace, shape,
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
  Trace local = f.trace_full<Trace>();
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace();
  Buffers out = f.out();
  return invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work,
                      out, observed ? (trace == nullptr ? &local : trace)
                                    : nullptr,
                      f.shape_value<PrivateShape>(), budget);
}

Result invoke_exact(Fixture& f, bool observed) {
  Trace local = f.trace<Trace>();
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace_exact();
  Buffers out = f.out_exact();
  return invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work,
                      out, observed ? &local : nullptr,
                      f.shape_value<PrivateShape>());
}

Result invoke_trace_value(Fixture& f) {
  Trace trace = f.trace_full<Trace>();
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace();
  Buffers out = f.out();
  const unsigned before = _mm_getcsr();
  try {
    Result result = detail::trace_reindex_attention_step(
        f.input_span(), f.p, f.state, shared, pool, params, work, out, trace,
        f.shape_value<PrivateShape>());
    require(_mm_getcsr() == before,
            "by-value trace step changed the floating-point environment");
    return result;
  } catch (...) {
    require(_mm_getcsr() == before,
            "by-value trace failure changed the floating-point environment");
    throw;
  }
}

void check_selection(const Fixture& f, const Result& result,
                     std::string_view label) {
  require(result.selection.position == f.p,
          std::string(label) + ": selection position is unexpected");
  require(result.selection.visible_rows == f.next_rows,
          std::string(label) + ": selection visible rows are not N");
  require(result.selection.selected.size() == f.selected_rows,
          std::string(label) + ": selected size is not M");
  const std::vector<std::int32_t> slots =
      reindex_attention_test::expand_blocks(f.blocks, f.next_rows);
  for (std::size_t index = 0; index < result.selection.selected.size();
       ++index) {
    const std::int32_t slot = result.selection.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < f.next_rows,
            std::string(label) + ": selected slot is outside visible rows");
    require(std::binary_search(slots.begin(), slots.end(), slot),
            std::string(label) + ": selected slot is outside the pool");
    require(index == 0 || slot > result.selection.selected[index - 1],
            std::string(label) + ": selected slots are not strictly ascending");
  }
}

void check_result(const Fixture& f, const Result& result, const Work& work,
                  std::string_view label) {
  require(result.hidden_bf16.data() == f.out_hidden.data() &&
              result.hidden_bf16.size() == f.shape.dim,
          std::string(label) +
              ": hidden descriptor does not borrow the formal prefix");
  require(result.current_kv_bf16.data() == f.out_current.data() &&
              result.current_kv_bf16.size() == f.shape.head_dim,
          std::string(label) +
              ": current KV descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() == f.out_selected.data() &&
              result.selection.selected.size() == f.selected_rows,
          std::string(label) +
              ": selected descriptor does not borrow the formal prefix");
  require(result.hidden_bf16.data() != work.staged.hidden_bf16.data() &&
              result.current_kv_bf16.data() !=
                  work.staged.current_kv_bf16.data() &&
              result.selection.selected.data() != work.staged.selected.data() &&
              result.hidden_bf16.data() != work.attention.hidden_bf16.data() &&
              result.current_kv_bf16.data() !=
                  work.attention.current_kv_bf16.data() &&
              result.selection.selected.data() != work.attention.selected.data(),
          std::string(label) + ": a formal descriptor points into the workspace");
  require(std::equal(result.hidden_bf16.begin(), result.hidden_bf16.end(),
                     f.staged_hidden.begin()) &&
              std::equal(result.current_kv_bf16.begin(),
                         result.current_kv_bf16.end(),
                         f.staged_current.begin()) &&
              std::equal(result.selection.selected.begin(),
                         result.selection.selected.end(),
                         f.staged_selected.begin()),
          std::string(label) +
              ": a formal prefix differs from its same-call staging");
  check_selection(f, result, label);
}

void check_trace(const Fixture& f, bool observed, const Work& work,
                 std::string_view label) {
  if (!observed) {
    require(reindex_runtime_test::all_fill(f.trace_qr, f.trace_qr.size(),
                                           rt::kFill16),
            std::string(label) + ": ordinary entry wrote an observation");
    return;
  }
  require(std::equal(f.trace_qr.begin(),
                     f.trace_qr.begin() +
                         static_cast<std::ptrdiff_t>(f.shape.q_rank),
                     work.attention.qr_bf16.begin()),
          std::string(label) + ": trace qr differs from the same-call qr");
  require(reindex_runtime_test::any_not_fill(f.trace_qr, f.shape.q_rank,
                                              rt::kFill16),
          std::string(label) + ": traced entry left qr untouched");
}

void check_window(const std::vector<std::uint16_t>& before,
                  const std::vector<std::uint16_t>& after,
                  std::span<const std::uint16_t> current, std::size_t head_dim,
                  std::size_t rows_before, std::size_t rows_after,
                  std::string_view label) {
  require(rows_after == rows_before + 1 || rows_after == rows_before,
          std::string(label) + ": window row count is inconsistent");
  if (rows_after > rows_before) {
    for (std::size_t row = 0; row < rows_before; ++row)
      require(std::equal(before.begin() +
                             static_cast<std::ptrdiff_t>(row * head_dim),
                         before.begin() +
                             static_cast<std::ptrdiff_t>((row + 1) * head_dim),
                         after.begin() +
                             static_cast<std::ptrdiff_t>(row * head_dim)),
              std::string(label) + ": window did not keep an existing row");
    require(std::equal(current.begin(), current.end(),
                       after.begin() +
                           static_cast<std::ptrdiff_t>(rows_before * head_dim)),
            std::string(label) + ": window did not append the current row");
    return;
  }
  require(rows_before > 0,
          std::string(label) + ": full window eviction has no old row");
  for (std::size_t row = 0; row + 1 < rows_before; ++row)
    require(std::equal(before.begin() +
                           static_cast<std::ptrdiff_t>((row + 1) * head_dim),
                       before.begin() +
                           static_cast<std::ptrdiff_t>((row + 2) * head_dim),
                       after.begin() +
                           static_cast<std::ptrdiff_t>(row * head_dim)),
            std::string(label) + ": window did not roll in order");
  require(std::equal(current.begin(), current.end(),
                     after.begin() +
                         static_cast<std::ptrdiff_t>((rows_before - 1) *
                                                     head_dim)),
          std::string(label) + ": window did not append the current row");
}

void check_commit(const Fixture& before, const Fixture& after,
                  const Result& result, std::string_view label) {
  require(after.state.next_position == before.p + 1,
          std::string(label) + ": successful step did not commit position + 1");
  require(after.local_rows_after ==
              std::min<std::size_t>(before.p + 1,
                                    attn::kReindexAttentionWindow - 1),
          std::string(label) + ": committed window geometry is unexpected");
  check_window(before.swa, after.swa, result.current_kv_bf16,
               before.shape.head_dim, before.local_rows_before,
               after.local_rows_after, label);
  require(after.state_tail_intact(),
          std::string(label) + ": successful step changed the state tail");
  require(std::all_of(result.current_kv_bf16.begin(),
                      result.current_kv_bf16.end(), finite_bf16),
          std::string(label) + ": current KV row is not finite");
}

template <class Mutate>
void rejected_on(Fixture f, std::string_view label, bool observed,
                 Mutate mutate) {
  f.reset_destinations();
  std::span<const std::uint16_t> input = f.input_span();
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace();
  Trace trace = f.trace_full<Trace>();
  Buffers out = f.out();
  mutate(f, input, params, shared, pool, work, trace, out);
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  try {
    rejects_invalid([&] {
      invoke_parts(input, f.state, f.p, shared, pool, params, work, out,
                   observed ? &trace : nullptr,
                   f.shape_value<PrivateShape>());
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) && f.state_equal(before) &&
              state_desc(f.state) == desc && f.workspace_equal(before) &&
              f.output_equal(before) && f.trace_equal(before) &&
              f.work_tails_intact(),
          std::string(label) + " changed caller storage");
}

template <class Mutate>
void rejected_with(std::string_view label, bool observed, Mutate mutate) {
  rejected_on(Fixture{}, label, observed, mutate);
}

void success_contract() {
  stage("ordinary and traced success");
  Fixture ordinary, traced;
  ordinary.reset_destinations();
  traced.reset_destinations();
  const Fixture ordinary_before = ordinary;
  const Fixture traced_before = traced;
  Params ordinary_params = ordinary.params();
  Shared ordinary_shared = ordinary.shared();
  Pool ordinary_pool = ordinary.pool();
  Work ordinary_work = ordinary.workspace();
  Buffers ordinary_out = ordinary.out();
  Params traced_params = traced.params();
  Shared traced_shared = traced.shared();
  Pool traced_pool = traced.pool();
  Work traced_work = traced.workspace();
  Buffers traced_out = traced.out();
  Trace traced_trace = traced.trace_full<Trace>();
  const Result ordinary_result = invoke_parts(
      ordinary.input_span(), ordinary.state, ordinary.p, ordinary_shared,
      ordinary_pool, ordinary_params, ordinary_work, ordinary_out, nullptr,
      ordinary.shape_value<PrivateShape>());
  const Result traced_result = invoke_parts(
      traced.input_span(), traced.state, traced.p, traced_shared, traced_pool,
      traced_params, traced_work, traced_out, &traced_trace,
      traced.shape_value<PrivateShape>());

  check_commit(ordinary_before, ordinary, ordinary_result, "ordinary");
  check_commit(traced_before, traced, traced_result, "traced");
  check_result(ordinary, ordinary_result, ordinary_work, "ordinary");
  check_result(traced, traced_result, traced_work, "traced");
  check_trace(ordinary, false, ordinary_work, "ordinary");
  check_trace(traced, true, traced_work, "traced");
  require(ordinary.state_equal(traced) && ordinary.output_equal(traced) &&
              ordinary.staged_equal(traced),
          "ordinary and traced entries disagree on state or results");
  require(ordinary.external_equal(ordinary_before) &&
              traced.external_equal(traced_before),
          "successful step changed external read-only material");
  require(ordinary.tails_intact() && traced.tails_intact(),
          "successful step changed a state, work or output tail");

  stage("exact-capacity descriptors and by-value trace");
  Fixture exact;
  exact.reset_destinations();
  const Fixture exact_before = exact;
  const Result exact_result = invoke_exact(exact, true);
  check_commit(exact_before, exact, exact_result, "exact");
  check_result(exact, exact_result, exact.workspace_exact(), "exact");
  check_trace(exact, true, exact.workspace_exact(), "exact");
  require(exact.tails_intact(), "exact-capacity step changed a tail");

  Fixture by_value;
  by_value.reset_destinations();
  const Fixture by_value_before = by_value;
  const Result by_value_result = invoke_trace_value(by_value);
  check_commit(by_value_before, by_value, by_value_result, "by-value");
  check_result(by_value, by_value_result, by_value.workspace(), "by-value");
  check_trace(by_value, true, by_value.workspace(), "by-value");
  require(by_value.tails_intact(), "by-value trace step changed a tail");

  stage("second private shape");
  {
    Fixture second(Shape{32, 32, 2, 96, 2, 32, 2, 96}, 7);
    second.reset_destinations();
    const Fixture before = second;
    const Result result = invoke_std(second, true);
    check_commit(before, second, result, "second");
    check_result(second, result, second.workspace(), "second");
    check_trace(second, true, second.workspace(), "second");
    require(second.tails_intact(), "second shape step changed a tail");
  }

  stage("continuous empty progression");
  Fixture chain(Shape{}, 0, 6, 5);
  chain.reset_destinations();
  for (std::uint32_t step = 0; step < 6; ++step) {
    const Fixture before = chain;
    Params params = chain.params();
    Shared shared = chain.shared();
    Pool pool = chain.pool();
    Work work = chain.workspace();
    Buffers out = chain.out();
    Trace trace = chain.trace_full<Trace>();
    const Result result = invoke_parts(
        chain.input_span(), chain.state, chain.p, shared, pool, params, work,
        out, &trace, chain.shape_value<PrivateShape>());
    check_commit(before, chain, result, "chain");
    check_result(chain, result, work, "chain");
    check_trace(chain, true, work, "chain");
    require(chain.state.next_position == step + 1,
            "continuous chain did not advance by one");
    chain.advance();
    require(chain.p == step + 1 && chain.tails_intact(),
            "continuous chain did not consume the committed state");
  }

  stage("window boundaries and full-window eviction");
  Fixture window(Shape{}, 126, 127, 128);
  window.reset_destinations();
  for (const std::uint32_t expected : {126u, 127u, 128u}) {
    require(window.p == expected && window.local_rows_before ==
                                        std::min<std::size_t>(
                                            expected,
                                            attn::kReindexAttentionWindow - 1),
            "window-boundary fixture lost its step position");
    const Fixture before = window;
    const Result result = invoke_std(window, true);
    check_commit(before, window, result, "window");
    check_result(window, result, window.workspace(), "window");
    check_trace(window, true, window.workspace(), "window");
    require(window.tails_intact(), "window-boundary step changed a tail");
    if (expected == 126) {
      require(before.local_rows_before == 126 &&
                  window.local_rows_after == 127,
              "first window fill geometry is unexpected");
    } else {
      require(before.local_rows_before == 127 &&
                  window.local_rows_after == 127,
              "full-window eviction geometry is unexpected");
    }
    window.advance();
    if (expected < 128)
      require(window.p == expected + 1,
              "window chain did not consume the committed state");
  }
}

void capacity_contract() {
  stage("state and formal buffers one short");
  rejected_with("state swa short", false,
                [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                   Shared&, Pool&, Work&, Trace&, Buffers&) {
                  f.state.swa_bf16 = f.state.swa_bf16.first(
                      f.local_rows_after * f.shape.head_dim - 1);
                });
  rejected_with("state swa empty", false,
                [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                   Shared&, Pool&, Work&, Trace&, Buffers&) {
                  f.state.swa_bf16 = f.state.swa_bf16.first(0);
                });
  for (int role = 0; role < 3; ++role) {
    for (const int mode : {0, 1}) {
      rejected_with("staged role " + std::to_string(role), false,
                    [role, mode](Fixture& f, std::span<const std::uint16_t>&,
                                 Params&, Shared&, Pool&, Work& work, Trace&,
                                 Buffers&) {
                      const std::size_t required =
                          rt::buffer_required(f.shape, f.geo, role);
                      rt::shrink_buffers(work.staged, role,
                                         mode == 0 ? 0 : required - 1);
                    });
      rejected_with("formal role " + std::to_string(role), false,
                    [role, mode](Fixture& f, std::span<const std::uint16_t>&,
                                 Params&, Shared&, Pool&, Work&, Trace&,
                                 Buffers& out) {
                      const std::size_t required =
                          rt::buffer_required(f.shape, f.geo, role);
                      rt::shrink_buffers(out, role,
                                         mode == 0 ? 0 : required - 1);
                    });
    }
  }
  rejected_with("trace qr short", true,
                [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                   Shared&, Pool&, Work&, Trace& trace, Buffers&) {
                  trace.qr_bf16 = trace.qr_bf16.first(f.shape.q_rank - 1);
                });

  stage("every work prefix one short or empty");
  for (const bool observed : {false, true}) {
    for (int role = 0; role < reindex_attention_test::kWorkRoleCount; ++role) {
      for (const int mode : {0, 1}) {
        rejected_with("work role " + std::to_string(role), observed,
                      [role, mode](Fixture& f,
                                   std::span<const std::uint16_t>&, Params&,
                                   Shared&, Pool&, Work& work, Trace&, Buffers&) {
                        const std::size_t required =
                            reindex_attention_test::work_required(f.shape, f.geo,
                                                                  role);
                        reindex_attention_test::shrink_work(
                            work.attention, role,
                            mode == 0 ? 0 : required - 1);
                      });
      }
    }
  }

  stage("extra state capacity remains untouched");
  Fixture extra(Shape{}, 7, 12, 7);
  extra.reset_destinations();
  (void)invoke_std(extra, true);
  require(extra.state.next_position == 8 && extra.state_tail_intact(),
          "extra state capacity was rejected or its unused rows changed");
}

void rejected_position(std::string_view label, Fixture& f,
                       std::uint32_t position) {
  f.reset_destinations();
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace();
  Trace trace = f.trace_full<Trace>();
  Buffers out = f.out();
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  try {
    rejects_invalid([&] {
      invoke_parts(f.input_span(), f.state, position, shared, pool, params,
                   work, out, &trace, f.shape_value<PrivateShape>());
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) && f.state_equal(before) &&
              state_desc(f.state) == desc && f.workspace_equal(before) &&
              f.output_equal(before) && f.trace_equal(before) &&
              f.work_tails_intact(),
          std::string(label) + " changed caller storage");
}

void rejected_shape(std::string_view label, PrivateShape shape,
                    bool overflow = false) {
  Fixture f;
  f.reset_destinations();
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace();
  Trace trace = f.trace_full<Trace>();
  Buffers out = f.out();
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  try {
    const auto call = [&] {
      invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work,
                   out, &trace, shape);
    };
    if (overflow) rejects_overflow(call);
    else rejects_invalid(call);
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) && f.state_equal(before) &&
              state_desc(f.state) == desc && f.workspace_equal(before) &&
              f.output_equal(before) && f.trace_equal(before) &&
              f.work_tails_intact(),
          std::string(label) + " changed caller storage");
}

void rejected_budget(std::string_view label, bool observed, unsigned budget) {
  Fixture f;
  f.reset_destinations();
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace();
  Trace trace = f.trace_full<Trace>();
  Buffers out = f.out();
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  try {
    rejects_invalid([&] {
      invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work,
                   out, observed ? &trace : nullptr,
                   f.shape_value<PrivateShape>(), budget);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) && f.state_equal(before) &&
              state_desc(f.state) == desc && f.workspace_equal(before) &&
              f.output_equal(before) && f.trace_equal(before) &&
              f.work_tails_intact(),
          std::string(label) + " changed caller storage");
}

void metadata_contract() {
  stage("exact read-only lengths");
  for (const bool observed : {false, true}) {
    rejected_with("short input", observed,
                  [](Fixture&, std::span<const std::uint16_t>& input, Params&,
                     Shared&, Pool&, Work&, Trace&, Buffers&) {
                    input = input.first(0);
                  });
    rejected_with("short shared main packed", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params&,
                     Shared& shared, Pool&, Work&, Trace&, Buffers&) {
                    shared.main_packed = shared.main_packed.first(
                        shared.main_packed.size() - 1);
                  });
    rejected_with("short shared main scales", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params&,
                     Shared& shared, Pool&, Work&, Trace&, Buffers&) {
                    shared.main_scales = shared.main_scales.first(
                        shared.main_scales.size() - 1);
                  });
    rejected_with("short shared index packed", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params&,
                     Shared& shared, Pool&, Work&, Trace&, Buffers&) {
                    shared.index.packed = shared.index.packed.first(
                        shared.index.packed.size() - 1);
                  });
    rejected_with("short shared index scales", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params&,
                     Shared& shared, Pool&, Work&, Trace&, Buffers&) {
                    shared.index.scales = shared.index.scales.first(
                        shared.index.scales.size() - 1);
                  });
    rejected_with("short q norm", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params& params,
                     Shared&, Pool&, Work&, Trace&, Buffers&) {
                    params.projection.q_norm_weight =
                        params.projection.q_norm_weight.first(
                            params.projection.q_norm_weight.size() - 1);
                  });
    rejected_with("short kv norm", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params& params,
                     Shared&, Pool&, Work&, Trace&, Buffers&) {
                    params.projection.kv_norm_weight =
                        params.projection.kv_norm_weight.first(
                            params.projection.kv_norm_weight.size() - 1);
                  });
    rejected_with("short sink", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params& params,
                     Shared&, Pool&, Work&, Trace&, Buffers&) {
                    params.sink = params.sink.first(params.sink.size() - 1);
                  });
    rejected_with("short index weights", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params& params,
                     Shared&, Pool&, Work&, Trace&, Buffers&) {
                    params.indexer.weights_proj_bf16 =
                        params.indexer.weights_proj_bf16.first(
                            params.indexer.weights_proj_bf16.size() - 1);
                  });
    rejected_with("short wo_a weight", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params& params,
                     Shared&, Pool&, Work&, Trace&, Buffers&) {
                    params.output_projection.wo_a.weight_bf16 =
                        params.output_projection.wo_a.weight_bf16.first(
                            params.output_projection.wo_a.weight_bf16.size() -
                            1);
                  });
  }

  std::vector<std::uint16_t> long_input(Shape{}.dim + 1, 0);
  std::vector<std::uint8_t> long_packed(Fixture{}.shared().main_packed.size() + 1,
                                        0);
  std::vector<std::uint8_t> long_scales(Fixture{}.shared().main_scales.size() + 1,
                                        0);
  std::vector<std::uint8_t> long_index_packed(
      Fixture{}.shared().index.packed.size() + 1, 0);
  std::vector<std::uint8_t> long_index_scales(
      Fixture{}.shared().index.scales.size() + 1, 0);
  std::vector<std::int32_t> long_blocks = Fixture{}.blocks;
  long_blocks.push_back(0);
  for (const bool observed : {false, true}) {
    rejected_with("long input", observed,
                  [&](Fixture&, std::span<const std::uint16_t>& input, Params&,
                      Shared&, Pool&, Work&, Trace&, Buffers&) {
                    input = {long_input.data(), long_input.size()};
                  });
    rejected_with("long shared main packed", observed,
                  [&](Fixture&, std::span<const std::uint16_t>&, Params&,
                      Shared& shared, Pool&, Work&, Trace&, Buffers&) {
                    shared.main_packed = {long_packed.data(),
                                          long_packed.size()};
                  });
    rejected_with("long shared main scales", observed,
                  [&](Fixture&, std::span<const std::uint16_t>&, Params&,
                      Shared& shared, Pool&, Work&, Trace&, Buffers&) {
                    shared.main_scales = {long_scales.data(),
                                          long_scales.size()};
                  });
    rejected_with("long shared index packed", observed,
                  [&](Fixture&, std::span<const std::uint16_t>&, Params&,
                      Shared& shared, Pool&, Work&, Trace&, Buffers&) {
                    shared.index.packed = {long_index_packed.data(),
                                           long_index_packed.size()};
                  });
    rejected_with("long shared index scales", observed,
                  [&](Fixture&, std::span<const std::uint16_t>&, Params&,
                      Shared& shared, Pool&, Work&, Trace&, Buffers&) {
                    shared.index.scales = {long_index_scales.data(),
                                           long_index_scales.size()};
                  });
    rejected_with("long pool blocks", observed,
                  [&](Fixture&, std::span<const std::uint16_t>&, Params&,
                      Shared&, Pool& pool, Work&, Trace&, Buffers&) {
                    pool.blocks = {long_blocks.data(), long_blocks.size()};
                  });
  }

  stage("pool metadata and structure");
  Fixture pool_fixture(Shape{}, 1023);
  for (const bool observed : {false, true}) {
    rejected_with("pool position", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool& pool, Work&, Trace&, Buffers&) {
                    pool.position += 1;
                  });
    rejected_with("pool visible rows", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool& pool, Work&, Trace&, Buffers&) {
                    pool.visible_rows -= 1;
                  });
    rejected_on(pool_fixture, "short pool blocks", observed,
                [](Fixture&, std::span<const std::uint16_t>&, Params&,
                   Shared&, Pool& pool, Work&, Trace&, Buffers&) {
                  pool.blocks = pool.blocks.first(pool.blocks.size() - 1);
                });
    rejected_on(pool_fixture, "unordered pool blocks", observed,
                [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                   Shared&, Pool& pool, Work&, Trace&, Buffers&) {
                  std::swap(f.blocks[0], f.blocks[1]);
                  pool.blocks = std::span<const std::int32_t>(f.blocks);
                });
    rejected_on(pool_fixture, "duplicate pool block", observed,
                [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                   Shared&, Pool& pool, Work&, Trace&, Buffers&) {
                  f.blocks[1] = f.blocks[0];
                  pool.blocks = std::span<const std::int32_t>(f.blocks);
                });
    rejected_on(pool_fixture, "negative pool block", observed,
                [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                   Shared&, Pool& pool, Work&, Trace&, Buffers&) {
                  f.blocks[0] = -1;
                  pool.blocks = std::span<const std::int32_t>(f.blocks);
                });
    rejected_on(pool_fixture, "pool block outside grid", observed,
                [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                   Shared&, Pool& pool, Work&, Trace&, Buffers&) {
                  f.blocks.back() =
                      static_cast<std::int32_t>(f.block_count);
                  pool.blocks = std::span<const std::int32_t>(f.blocks);
                });
  }

  {
    Fixture crop(Shape{}, 16392);
    std::vector<std::int32_t> blocks(2048);
    std::iota(blocks.begin(), blocks.end(), std::int32_t{0});
    crop.set_pool_blocks(std::move(blocks));
    require(crop.blocks.back() !=
                static_cast<std::int32_t>((crop.next_rows - 1) /
                                          attn::kCandidateBlockSize),
            "crop fixture unexpectedly contains the latest block");
    for (const bool observed : {false, true})
      rejected_on(crop, "pool without latest block", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work&, Trace&, Buffers&) {});
  }

  stage("shape, position and certification metadata");
  PrivateShape bad = Fixture{}.shape_value<PrivateShape>();
  bad.d = 0;
  rejected_shape("zero dim", bad);
  bad = Fixture{}.shape_value<PrivateShape>();
  bad.q_rank = 0;
  rejected_shape("zero q_rank", bad);
  bad = Fixture{}.shape_value<PrivateShape>();
  bad.heads = 0;
  rejected_shape("zero heads", bad);
  bad = Fixture{}.shape_value<PrivateShape>();
  bad.head_dim = df::core::kRopeDim - 1;
  rejected_shape("head below rotary width", bad);
  bad = Fixture{}.shape_value<PrivateShape>();
  bad.head_dim = df::core::kRopeDim + 1;
  rejected_shape("head misaligned", bad);
  bad = Fixture{}.shape_value<PrivateShape>();
  bad.groups = 0;
  rejected_shape("zero groups", bad);
  bad = Fixture{}.shape_value<PrivateShape>();
  bad.groups = 3;
  rejected_shape("groups not dividing width", bad);
  bad = Fixture{}.shape_value<PrivateShape>();
  bad.o_rank = 0;
  rejected_shape("zero o_rank", bad);
  bad = Fixture{}.shape_value<PrivateShape>();
  bad.index_heads = 0;
  rejected_shape("zero index heads", bad);
  bad = Fixture{}.shape_value<PrivateShape>();
  bad.index_head_dim = 0;
  rejected_shape("zero index width", bad);
  bad = Fixture{}.shape_value<PrivateShape>();
  bad.index_head_dim = df::core::kRopeDim + 1;
  rejected_shape("index width misaligned", bad);
  bad = Fixture{}.shape_value<PrivateShape>();
  bad.index_head_dim = 160;
  rejected_shape("private index row capacity", bad, true);

  {
    Fixture f;
    rejected_position("position mismatch", f, f.p + 1);
    rejected_position("position at context", f, df::core::kRopeContext);
    rejected_position("position past context", f, df::core::kRopeContext + 1);
    Fixture terminal;
    terminal.state.next_position = df::core::kRopeContext;
    rejected_position("terminal state", terminal, df::core::kRopeContext - 1);
    Fixture past;
    past.state.next_position = df::core::kRopeContext + 1;
    rejected_position("past-context state", past, df::core::kRopeContext);
  }

  for (const bool observed : {false, true})
    for (const unsigned budget : {0u, 12289u})
      rejected_budget("invalid certification budget", observed, budget);
}

void content_contract() {
  stage("external content domain");
  const auto content = [](std::string_view label, bool observed, auto mutate) {
    rejected_with(label, observed, mutate);
  };
  for (const bool observed : {false, true}) {
    content("input infinity", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) { f.material.input[0] = 0x7F80u; });
    content("input NaN", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) { f.material.input[0] = 0x7FC1u; });
    content("old window infinity", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              poke(f.state.swa_bf16, 0, 0x7F80u);
            });
    content("old window NaN", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              poke(f.state.swa_bf16, 0, 0x7FC1u);
            });
    content("main scale zero", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              f.material.main_scales[0] = 0;
            });
    content("main scale NaN", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              f.material.main_scales[0] = 0x7Fu;
            });
    content("main scale negative", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              f.material.main_scales[0] = 0x80u;
            });
    content("index scale NaN", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              f.material.index_scales[0] = 0xFFu;
            });
    content("index reconstruction infinity", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              f.material.index_scales[0] = 0xFEu;
              f.material.index_packed[0] = 0xFFu;
            });
    content("sink infinity", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) { f.material.sink[0] = 0x7F800000u; });
    content("q norm NaN", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              f.material.q_norm_weight[0] = 0x7FC1u;
            });
    content("kv norm NaN", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              f.material.kv_norm_weight[0] = 0x7F80u;
            });
    content("wq_a code NaN", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) { f.material.wq_a_codes[0] = 0x7Fu; });
    content("wq_a scale NaN", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              f.material.wq_a_scales[0] = 0xFFu;
            });
    content("wkv code NaN", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) { f.material.wkv_codes[0] = 0xFFu; });
    content("wo_a weight infinity", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              f.material.wo_a_weight[0] = 0x7F80u;
            });
    content("wo_b scale NaN", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              f.material.wo_b_scales[0] = 0xFFu;
            });
    content("index weights NaN", observed,
            [](Fixture& f, std::span<const std::uint16_t>&, Params&, Shared&,
               Pool&, Work&, Trace&, Buffers&) {
              f.material.index_weights_proj[0] = 0x7F80u;
            });
  }
}

void apply_unselected_pattern(Fixture& f, std::uint8_t high_code) {
  auto& material = f.material;
  for (auto* values : {&material.input, &material.q_norm_weight,
                       &material.kv_norm_weight, &material.index_weights_proj,
                       &material.wo_a_weight}) {
    std::fill(values->begin(), values->end(), std::uint16_t{0x3F80u});
  }
  for (auto* values : {&material.wq_a_codes, &material.wq_b_codes,
                       &material.wkv_codes, &material.index_wq_b_codes,
                       &material.wo_b_codes}) {
    std::fill(values->begin(), values->end(), std::uint8_t{0x38u});
  }
  for (auto* values : {&material.wq_a_scales, &material.wq_b_scales,
                       &material.wkv_scales, &material.index_wq_b_scales,
                       &material.wo_b_scales}) {
    std::fill(values->begin(), values->end(), std::uint8_t{0x7Fu});
  }
  std::fill(material.sink.begin(), material.sink.end(), std::uint32_t{0});
  const std::size_t low_rows = 512;
  const std::size_t stride = f.shape.index_head_dim / 2;
  std::fill(f.material.index_packed.begin(), f.material.index_packed.end(),
            std::uint8_t{0});
  std::fill(f.material.index_packed.begin() +
                static_cast<std::ptrdiff_t>(low_rows * stride),
            f.material.index_packed.end(), high_code);
  std::fill(f.material.index_scales.begin(), f.material.index_scales.end(),
            std::uint8_t{0x7F});
  std::fill(f.material.main_packed.begin(), f.material.main_packed.end(),
            std::uint8_t{0});
  std::fill(f.material.main_scales.begin(), f.material.main_scales.end(),
            std::uint8_t{0x38});
}

void unselected_pool_contract() {
  stage("pooled but unselected scale/index rejection and packed read guard");
  const Shape shape{32, 32, 1, 512, 1, 32, 1, 64};
  const std::uint32_t position = 1023;
  const std::array<std::uint8_t, 6> patterns = {0x11u, 0x22u, 0x33u,
                                                0x44u, 0x55u, 0x66u};
  std::uint8_t pattern = 0;
  bool positive = false;
  for (const std::uint8_t candidate : patterns) {
    Fixture probe(shape, position);
    apply_unselected_pattern(probe, candidate);
    probe.reset_destinations();
    (void)invoke_std(probe, false);
    const std::uint16_t score = probe.arena.index_pool_score[512];
    if (finite_bf16(score) && (score & 0x7FFFu) != 0) {
      pattern = candidate;
      positive = (score & 0x8000u) == 0;
      break;
    }
  }
  require(pattern != 0, "retrieval probe did not produce a nonzero score");
  const std::uint8_t high_code =
      positive ? pattern
               : static_cast<std::uint8_t>(
                     ((pattern & 0x0Fu) | 0x08u) |
                     ((((pattern >> 4) & 0x0Fu) | 0x08u) << 4));

  Fixture baseline(shape, position);
  apply_unselected_pattern(baseline, high_code);
  baseline.reset_destinations();
  const Fixture baseline_before = baseline;
  const Result result = invoke_std(baseline, true);
  check_commit(baseline_before, baseline, result, "unselected");
  check_result(baseline, result, baseline.workspace(), "unselected");
  check_trace(baseline, true, baseline.workspace(), "unselected");
  require(result.selection.selected.size() == 512,
          "unselected-pool baseline did not emit M");
  for (const std::int32_t slot : result.selection.selected)
    require(slot >= 512, "a zero-score lower-half row entered the selection");

  Fixture bad_scale(shape, position);
  apply_unselected_pattern(bad_scale, high_code);
  bad_scale.material.main_scales[0] = 0;
  rejected_on(std::move(bad_scale), "pooled unselected main scale", true,
              [](Fixture&, std::span<const std::uint16_t>&, Params&, Shared&,
                 Pool&, Work&, Trace&, Buffers&) {});

  Fixture bad_index(shape, position);
  apply_unselected_pattern(bad_index, high_code);
  bad_index.material.index_scales[0] = 0xFFu;
  rejected_on(std::move(bad_index), "pooled unselected index row", true,
              [](Fixture&, std::span<const std::uint16_t>&, Params&, Shared&,
                 Pool&, Work&, Trace&, Buffers&) {});

  const long page_value = ::sysconf(_SC_PAGESIZE);
  require(page_value > 0, "page size is unavailable");
  const std::size_t page = static_cast<std::size_t>(page_value);
  Fixture guarded(shape, position);
  apply_unselected_pattern(guarded, high_code);
  guarded.reset_destinations();
  const std::size_t packed_bytes =
      guarded.next_rows * (shape.head_dim / 2);
  require(page == 16 * (shape.head_dim / 2),
          "guarded packed page does not cover only low unselected rows");
  const std::size_t mapping = (packed_bytes + page - 1) / page * page;
  void* raw = ::mmap(nullptr, mapping, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(raw != MAP_FAILED, "guarded packed mmap failed");
  auto* packed = static_cast<std::uint8_t*>(raw);
  try {
    std::copy(guarded.material.main_packed.begin(),
              guarded.material.main_packed.end(), packed);
    require(::mprotect(packed, page, PROT_NONE) == 0,
            "guarded packed mprotect failed");
    Shared shared = guarded.shared();
    shared.main_packed = {packed, packed_bytes};
    Params params = guarded.params();
    Work work = guarded.workspace();
    Buffers out = guarded.out();
    Trace trace = guarded.trace_full<Trace>();
    const Fixture before = guarded;
    const Result observed = invoke_parts(
        guarded.input_span(), guarded.state, guarded.p, shared, guarded.pool(),
        params, work, out, &trace, guarded.shape_value<PrivateShape>());
    check_commit(before, guarded, observed, "guarded");
    check_result(guarded, observed, work, "guarded");
    check_trace(guarded, true, work, "guarded");
    require(std::equal(result.selection.selected.begin(),
                       result.selection.selected.end(),
                       observed.selection.selected.begin()),
            "guarded unselected packed changed the selection");
  } catch (...) {
    ::mprotect(packed, page, PROT_READ | PROT_WRITE);
    ::munmap(raw, mapping);
    throw;
  }
  require(::mprotect(packed, page, PROT_READ | PROT_WRITE) == 0,
          "guarded packed restore failed");
  require(::munmap(raw, mapping) == 0, "guarded packed munmap failed");
}

void read_domain_contract() {
  stage("non-contiguous cropped pool with guarded pool-external payloads");
  const Shape shape{32, 32, 1, 64, 1, 32, 1, 64};
  const std::uint32_t position = 18424;
  const std::size_t rows = static_cast<std::size_t>(position) + 1;
  const std::size_t block_count = (rows + attn::kCandidateBlockSize - 1) /
                                  attn::kCandidateBlockSize;
  const std::size_t limit = attn::kCandidateTopkBlocks;
  const std::size_t latest = (rows - 1) / attn::kCandidateBlockSize;
  require(rows >= 16385 && block_count == 2304 && limit == 2048 &&
              latest == 2303 && rows - latest * attn::kCandidateBlockSize == 1,
          "large-pool grid metadata is unexpected");
  std::vector<std::int32_t> blocks;
  blocks.reserve(limit);
  for (std::size_t block = 0; block < block_count; ++block)
    if (block < 1024 || block >= 1280)
      blocks.push_back(static_cast<std::int32_t>(block));
  require(blocks.size() == limit,
          "large-pool block count is not P");
  require(blocks.back() == static_cast<std::int32_t>(latest),
          "large-pool pool does not end with the latest block");

  Fixture f(shape, position);
  f.set_pool_blocks(blocks);
  f.reset_destinations();
  const Fixture before = f;

  const long page_value = ::sysconf(_SC_PAGESIZE);
  require(page_value > 0, "page size is unavailable");
  const std::size_t page = static_cast<std::size_t>(page_value);
  const std::size_t packed_stride = shape.head_dim / 2;
  const std::size_t main_scale_stride = shape.head_dim / 16;
  const std::size_t index_packed_stride = shape.index_head_dim / 2;
  const std::size_t index_scale_stride = shape.index_head_dim / 32;
  const std::size_t main_packed_bytes = rows * packed_stride;
  const std::size_t main_scale_bytes = rows * main_scale_stride;
  const std::size_t index_packed_bytes = rows * index_packed_stride;
  const std::size_t index_scale_bytes = rows * index_scale_stride;
  const std::size_t excluded_blocks = 256;
  const std::size_t main_packed_begin = 1024 * 8 * packed_stride;
  const std::size_t main_scale_begin = 1024 * 8 * main_scale_stride;
  const std::size_t index_packed_begin = 1024 * 8 * index_packed_stride;
  const std::size_t index_scale_begin = 1024 * 8 * index_scale_stride;
  const std::size_t main_packed_len = excluded_blocks * 8 * packed_stride;
  const std::size_t main_scale_len = excluded_blocks * 8 * main_scale_stride;
  const std::size_t index_packed_len =
      excluded_blocks * 8 * index_packed_stride;
  const std::size_t index_scale_len =
      excluded_blocks * 8 * index_scale_stride;
  require(main_packed_begin % page == 0 && main_packed_len % page == 0 &&
              main_scale_begin % page == 0 && main_scale_len % page == 0 &&
              index_packed_begin % page == 0 && index_packed_len % page == 0 &&
              index_scale_begin % page == 0 && index_scale_len % page == 0,
          "large-pool excluded ranges are not page aligned");

  const auto map_bytes = [page](std::size_t bytes) {
    const std::size_t mapping =
        (bytes + page - 1) / page * page;
    void* raw = ::mmap(nullptr, mapping, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED)
      throw std::runtime_error("large-pool history mmap failed");
    return std::pair<void*, std::size_t>{raw, mapping};
  };
  const auto main_packed_map = map_bytes(main_packed_bytes);
  const auto main_scale_map = map_bytes(main_scale_bytes);
  const auto index_packed_map = map_bytes(index_packed_bytes);
  const auto index_scale_map = map_bytes(index_scale_bytes);
  auto* main_packed = static_cast<std::uint8_t*>(main_packed_map.first);
  auto* main_scales = static_cast<std::uint8_t*>(main_scale_map.first);
  auto* index_packed = static_cast<std::uint8_t*>(index_packed_map.first);
  auto* index_scales = static_cast<std::uint8_t*>(index_scale_map.first);
  const auto cleanup = [&] {
    ::mprotect(main_packed + main_packed_begin, main_packed_len,
               PROT_READ | PROT_WRITE);
    ::mprotect(main_scales + main_scale_begin, main_scale_len,
               PROT_READ | PROT_WRITE);
    ::mprotect(index_packed + index_packed_begin, index_packed_len,
               PROT_READ | PROT_WRITE);
    ::mprotect(index_scales + index_scale_begin, index_scale_len,
               PROT_READ | PROT_WRITE);
    ::munmap(main_packed, main_packed_map.second);
    ::munmap(main_scales, main_scale_map.second);
    ::munmap(index_packed, index_packed_map.second);
    ::munmap(index_scales, index_scale_map.second);
  };
  try {
    std::copy(f.material.main_packed.begin(), f.material.main_packed.end(),
              main_packed);
    std::copy(f.material.main_scales.begin(), f.material.main_scales.end(),
              main_scales);
    std::copy(f.material.index_packed.begin(), f.material.index_packed.end(),
              index_packed);
    std::copy(f.material.index_scales.begin(), f.material.index_scales.end(),
              index_scales);
    std::fill(main_packed + main_packed_begin,
              main_packed + main_packed_begin + main_packed_len,
              std::uint8_t{0xFF});
    std::fill(main_scales + main_scale_begin,
              main_scales + main_scale_begin + main_scale_len,
              std::uint8_t{0x00});
    std::fill(index_packed + index_packed_begin,
              index_packed + index_packed_begin + index_packed_len,
              std::uint8_t{0xFF});
    std::fill(index_scales + index_scale_begin,
              index_scales + index_scale_begin + index_scale_len,
              std::uint8_t{0xFF});
    require(::mprotect(main_packed + main_packed_begin, main_packed_len,
                       PROT_NONE) == 0 &&
                ::mprotect(main_scales + main_scale_begin, main_scale_len,
                           PROT_NONE) == 0 &&
                ::mprotect(index_packed + index_packed_begin,
                           index_packed_len, PROT_NONE) == 0 &&
                ::mprotect(index_scales + index_scale_begin, index_scale_len,
                           PROT_NONE) == 0,
            "large-pool mprotect failed");
    Shared shared = f.shared();
    shared.main_packed = {main_packed, main_packed_bytes};
    shared.main_scales = {main_scales, main_scale_bytes};
    shared.index.packed = {index_packed, index_packed_bytes};
    shared.index.scales = {index_scales, index_scale_bytes};
    Params params = f.params();
    Work work = f.workspace();
    Buffers out = f.out();
    Trace trace = f.trace_full<Trace>();
    const Result result = invoke_parts(
        f.input_span(), f.state, f.p, shared, f.pool(), params, work, out,
        &trace, f.shape_value<PrivateShape>());
    check_commit(before, f, result, "crop");
    check_result(f, result, work, "crop");
    check_trace(f, true, work, "crop");
    for (const std::int32_t slot : result.selection.selected)
      require(slot < 1024 * 8 || slot >= 1280 * 8,
              "cropped-pool selection entered an excluded block");
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

void alias_contract() {
  stage("state object, staged and output separation");
  for (const bool observed : {false, true}) {
    rejected_with("staged aliases nested hidden", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work& work, Trace&, Buffers&) {
                    work.staged.hidden_bf16 = work.attention.hidden_bf16;
                  });
    rejected_with("staged partially aliases nested hidden", observed,
                  [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work& work, Trace&, Buffers&) {
                    work.staged.hidden_bf16 = {
                        work.attention.hidden_bf16.data() + 1,
                        f.shape.dim};
                  });
    rejected_with("staged exact aliases nested current", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work& work, Trace&, Buffers&) {
                    work.staged.current_kv_bf16 =
                        work.attention.current_kv_bf16;
                  });
    rejected_with("staged partially aliases nested current", observed,
                  [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work& work, Trace&, Buffers&) {
                    work.staged.current_kv_bf16 = {
                        work.attention.current_kv_bf16.data() + 1,
                        f.shape.head_dim};
                  });
    rejected_with("staged aliases formal current", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work& work, Trace&, Buffers& out) {
                    work.staged.current_kv_bf16 = out.current_kv_bf16;
                  });
    rejected_with("nested hidden aliases formal", observed,
                  [](Fixture&, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work& work, Trace&, Buffers& out) {
                    work.attention.hidden_bf16 = out.hidden_bf16;
                  });
    rejected_with("work partial alias", observed,
                  [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work& work, Trace&, Buffers&) {
                    work.attention.qr_bf16 = {
                        work.attention.projected_q_bf16.data() + 1,
                        f.shape.q_rank};
                  });
    rejected_with("formal hidden aliases current", observed,
                  [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work&, Trace&, Buffers& out) {
                    out.hidden_bf16 = {out.current_kv_bf16.data(),
                                       f.shape.dim};
                  });
    rejected_with("state tail aliases staged", observed,
                  [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work& work, Trace&, Buffers&) {
                    work.staged.hidden_bf16 = {
                        f.state.swa_bf16.data() +
                            f.local_rows_before * f.shape.head_dim,
                        f.shape.dim};
                  });
    rejected_with("state tail aliases formal", observed,
                  [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work&, Trace&, Buffers& out) {
                    out.hidden_bf16 = {
                        f.state.swa_bf16.data() +
                            f.local_rows_before * f.shape.head_dim,
                        f.shape.dim};
                  });
    rejected_with("state payload aliases read-only", observed,
                  [](Fixture& f, std::span<const std::uint16_t>&, Params& params,
                     Shared&, Pool&, Work&, Trace&, Buffers&) {
                    f.state.swa_bf16 = {
                        const_cast<std::uint16_t*>(
                            params.output_projection.wo_a.weight_bf16.data()),
                        f.state.swa_bf16.size()};
                  });
    rejected_with("formal aliases shared window", observed,
                  [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                     Shared& shared, Pool&, Work&, Trace&, Buffers& out) {
                    out.hidden_bf16 = {
                        reinterpret_cast<std::uint16_t*>(
                            const_cast<std::uint8_t*>(shared.main_packed.data())),
                        f.shape.dim};
                  });
    rejected_with("staged aliases shared window", observed,
                  [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                     Shared& shared, Pool&, Work& work, Trace&, Buffers&) {
                    work.staged.hidden_bf16 = {
                        reinterpret_cast<std::uint16_t*>(
                            const_cast<std::uint8_t*>(shared.main_packed.data())),
                        f.shape.dim};
                  });
    rejected_with("state window aliases read-only weights", observed,
                  [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool&, Work&, Trace&, Buffers&) {
                    f.state.swa_bf16 = {
                        const_cast<std::uint16_t*>(f.material.wo_a_weight.data()),
                        f.state.swa_bf16.size()};
                  });
    rejected_with("pool blocks alias workspace", observed,
                  [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                     Shared&, Pool& pool, Work& work, Trace&, Buffers&) {
                    pool.blocks = {work.attention.indices.data(),
                                   f.blocks.size()};
                  });
    if (observed) {
      rejected_with("trace aliases formal", observed,
                    [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                       Shared&, Pool&, Work&, Trace& trace, Buffers& out) {
                      trace.qr_bf16 = {out.hidden_bf16.data(), f.shape.q_rank};
                    });
      rejected_with("trace aliases staged", observed,
                    [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                       Shared&, Pool&, Work& work, Trace& trace, Buffers&) {
                      trace.qr_bf16 = {work.staged.hidden_bf16.data(),
                                       f.shape.q_rank};
                    });
      rejected_with("trace aliases state", observed,
                    [](Fixture& f, std::span<const std::uint16_t>&, Params&,
                       Shared&, Pool&, Work&, Trace& trace, Buffers&) {
                      trace.qr_bf16 = {f.state.swa_bf16.data(),
                                       f.shape.q_rank};
                    });
    }
  }

  {
    Fixture f;
    f.reset_destinations();
    Params params = f.params();
    Shared shared = f.shared();
    Pool pool = f.pool();
    Work work = f.workspace();
    Buffers out = f.out();
    Trace trace = f.trace_full<Trace>();
    std::vector<std::uint64_t> storage(
        (sizeof(State) + f.state.swa_bf16.size() * sizeof(std::uint16_t) + 63) /
                64 +
            2,
        0);
    auto* raw = reinterpret_cast<std::byte*>(storage.data());
    auto* placed = new (raw) State(f.state);
    placed->swa_bf16 = {
        reinterpret_cast<std::uint16_t*>(raw),
        f.local_rows_after * f.shape.head_dim};
    const Fixture before = f;
    const StateDesc placed_desc = state_desc(*placed);
    rejects_invalid([&] {
      invoke_parts(f.input_span(), *placed, f.p, shared, pool, params, work,
                   out, &trace, f.shape_value<PrivateShape>());
    });
    require(f.external_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                f.trace_equal(before) && state_desc(*placed) == placed_desc,
            "state-object self alias rejection changed caller storage");
  }

  stage("exact adjacency remains legal");
  {
    Fixture f;
    f.reset_destinations();
    std::vector<std::uint16_t> shared_staged(
        f.shape.dim + f.shape.head_dim, rt::kFill16);
    Params params = f.params();
    Shared shared = f.shared();
    Pool pool = f.pool();
    Work work = f.workspace();
    Buffers out = f.out();
    Trace trace = f.trace_full<Trace>();
    work.staged.hidden_bf16 = {shared_staged.data(), f.shape.dim};
    work.staged.current_kv_bf16 = {
        shared_staged.data() + f.shape.dim, f.shape.head_dim};
    const Result result = invoke_parts(
        f.input_span(), f.state, f.p, shared, pool, params, work, out, &trace,
        f.shape_value<PrivateShape>());
    require(f.state.next_position == f.p + 1,
            "adjacent staged prefixes were rejected");
    require(rt::prefix_written(shared_staged,
                                                   shared_staged.size(),
                                                   rt::kFill16),
            "adjacent staged prefixes were not written");
    (void)result;
  }
  {
    Fixture f;
    f.reset_destinations();
    std::vector<std::uint16_t> shared_work(
        f.shape.q_rank + f.geo.q_count, rt::kFill16);
    Params params = f.params();
    Shared shared = f.shared();
    Pool pool = f.pool();
    Work work = f.workspace();
    Buffers out = f.out();
    work.attention.qr_bf16 = {shared_work.data(), f.shape.q_rank};
    work.attention.projected_q_bf16 = {
        shared_work.data() + f.shape.q_rank, f.geo.q_count};
    (void)invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work,
                       out, nullptr, f.shape_value<PrivateShape>());
    require(f.state.next_position == f.p + 1,
            "adjacent attention prefixes were rejected");
    require(rt::prefix_written(shared_work,
                                                   shared_work.size(),
                                                   rt::kFill16),
            "adjacent attention prefixes were not written");
  }
  {
    Fixture f;
    f.reset_destinations();
    std::vector<std::uint16_t> shared_out(
        f.shape.dim + f.shape.head_dim, rt::kFill16);
    Params params = f.params();
    Shared shared = f.shared();
    Pool pool = f.pool();
    Work work = f.workspace();
    Buffers out = f.out();
    out.hidden_bf16 = {shared_out.data(), f.shape.dim};
    out.current_kv_bf16 = {shared_out.data() + f.shape.dim,
                           f.shape.head_dim};
    (void)invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work,
                       out, nullptr, f.shape_value<PrivateShape>());
    require(f.state.next_position == f.p + 1,
            "adjacent formal outputs were rejected");
    require(rt::prefix_written(shared_out,
                                                   shared_out.size(),
                                                   rt::kFill16),
            "adjacent formal outputs were not written");
  }

  stage("shared read-only window overlap remains legal");
  {
    Fixture f(rt::SharedReadonlyTag{}, Shape{}, 7, 0, 7);
    f.reset_destinations();
    const auto storage_before = f.shared_material->storage;
    const auto sink_before = f.shared_material->sink_storage;
    const auto blocks_before = f.shared_material->blocks;
    const Fixture before = f;
    const Result result = invoke_std(f, true);
    check_commit(before, f, result, "shared-window");
    check_result(f, result, f.workspace(), "shared-window");
    check_trace(f, true, f.workspace(), "shared-window");
    require(f.shared_material->storage == storage_before &&
                f.shared_material->sink_storage == sink_before &&
                f.shared_material->blocks == blocks_before,
            "shared read-only overlap was changed");
  }
}

void preflight_contract() {
  stage("metadata precedes guarded payload content");
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  const std::size_t page_bytes = static_cast<std::size_t>(page);
  const std::size_t mapping_bytes = 8 * page_bytes;
  void* guarded = ::mmap(nullptr, mapping_bytes, PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  const auto* raw8 = static_cast<const std::uint8_t*>(guarded);
  const auto* raw16 = static_cast<const std::uint16_t*>(guarded);
  const auto* raw32 = static_cast<const std::uint32_t*>(guarded);
  const auto* rawi32 = static_cast<const std::int32_t*>(guarded);
  try {
    for (const bool observed : {false, true}) {
      const auto guard_and_reject = [&](std::string_view label, auto mutate) {
        Fixture f;
        f.reset_destinations();
        std::span<const std::uint16_t> input = f.input_span();
        Params params = f.params();
        Shared shared = f.shared();
        Pool pool = f.pool();
        Work work = f.workspace();
        Trace trace = f.trace_full<Trace>();
        Buffers out = f.out();
        State state = f.state;
        mutate(f, state, input, params, shared, pool, work, trace, out);
        out.selected = out.selected.first(f.selected_rows - 1);
        const Fixture before = f;
        try {
          rejects_invalid([&] {
            invoke_parts(input, state, f.p, shared, pool, params, work, out,
                         observed ? &trace : nullptr,
                         f.shape_value<PrivateShape>());
          });
        } catch (const std::exception& error) {
          throw std::runtime_error(std::string(label) + ": " + error.what());
        }
        require(f.external_equal(before) && f.state_equal(before) &&
                    f.workspace_equal(before) && f.output_equal(before) &&
                    f.trace_equal(before) && f.tails_intact(),
                std::string(label) +
                    " read guarded content before a later metadata check");
      };

      guard_and_reject("guarded input", [&](Fixture&, State&,
                                             std::span<const std::uint16_t>&
                                                 input,
                                             Params&, Shared&, Pool&, Work&,
                                             Trace&, Buffers&) {
        input = {raw16, Shape{}.dim};
      });
      guard_and_reject("guarded state window",
                       [&](Fixture&, State& state, std::span<const std::uint16_t>&,
                           Params&, Shared&, Pool&, Work&, Trace&, Buffers&) {
                         state.swa_bf16 = {const_cast<std::uint16_t*>(raw16),
                                           state.swa_bf16.size()};
                       });
      guard_and_reject("guarded shared main packed",
                       [&](Fixture&, State&, std::span<const std::uint16_t>&,
                           Params&, Shared& shared, Pool&, Work&, Trace&,
                           Buffers&) {
                         shared.main_packed = {raw8, shared.main_packed.size()};
                       });
      guard_and_reject("guarded shared index scales",
                       [&](Fixture&, State&, std::span<const std::uint16_t>&,
                           Params&, Shared& shared, Pool&, Work&, Trace&,
                           Buffers&) {
                         shared.index.scales = {raw8,
                                                shared.index.scales.size()};
                       });
      guard_and_reject("guarded q norm",
                       [&](Fixture&, State&, std::span<const std::uint16_t>&,
                           Params& params, Shared&, Pool&, Work&, Trace&,
                           Buffers&) {
                         params.projection.q_norm_weight = {
                             raw16, params.projection.q_norm_weight.size()};
                       });
      guard_and_reject("guarded sink",
                       [&](Fixture&, State&, std::span<const std::uint16_t>&,
                           Params& params, Shared&, Pool&, Work&, Trace&,
                           Buffers&) {
                         params.sink = {raw32, params.sink.size()};
                       });
      guard_and_reject("guarded wq_a codes",
                       [&](Fixture&, State&, std::span<const std::uint16_t>&,
                           Params& params, Shared&, Pool&, Work&, Trace&,
                           Buffers&) {
                         params.projection.wq_a.w_codes = {
                             raw8, params.projection.wq_a.w_codes.size()};
                       });
      guard_and_reject("guarded index weights",
                       [&](Fixture&, State&, std::span<const std::uint16_t>&,
                           Params& params, Shared&, Pool&, Work&, Trace&,
                           Buffers&) {
                         params.indexer.weights_proj_bf16 = {
                             raw16,
                             params.indexer.weights_proj_bf16.size()};
                       });
      guard_and_reject("guarded wo_a weight",
                       [&](Fixture&, State&, std::span<const std::uint16_t>&,
                           Params& params, Shared&, Pool&, Work&, Trace&,
                           Buffers&) {
                         params.output_projection.wo_a.weight_bf16 = {
                             raw16,
                             params.output_projection.wo_a.weight_bf16.size()};
                       });
      guard_and_reject("guarded pool blocks",
                       [&](Fixture& f, State&,
                           std::span<const std::uint16_t>&, Params&, Shared&,
                           Pool& pool, Work& work, Trace&, Buffers&) {
                         work.staged.selected =
                             work.staged.selected.first(f.selected_rows - 1);
                         pool.blocks = {rawi32, f.blocks.size()};
                       });
    }
  } catch (...) {
    ::munmap(guarded, mapping_bytes);
    throw;
  }
  require(::munmap(guarded, mapping_bytes) == 0, "guarded munmap failed");
}

void make_early_failure(Fixture& f) {
  std::fill(f.material.input.begin(), f.material.input.end(),
            std::uint16_t{0x7F7Fu});
  std::fill(f.material.q_norm_weight.begin(), f.material.q_norm_weight.end(),
            std::uint16_t{0x7F7Fu});
  std::fill(f.material.kv_norm_weight.begin(), f.material.kv_norm_weight.end(),
            std::uint16_t{0x7F7Fu});
  std::fill(f.material.wq_a_codes.begin(), f.material.wq_a_codes.end(),
            std::uint8_t{0x7E});
  std::fill(f.material.wq_a_scales.begin(), f.material.wq_a_scales.end(),
            std::uint8_t{0xFE});
  std::fill(f.material.wkv_codes.begin(), f.material.wkv_codes.end(),
            std::uint8_t{0x7E});
  std::fill(f.material.wkv_scales.begin(), f.material.wkv_scales.end(),
            std::uint8_t{0xFE});
}

void make_late_failure(Fixture& f) {
  const std::size_t group_k = f.geo.group_k;
  const std::size_t rows = f.shape.o_rank;
  for (std::size_t group = 0; group < f.shape.groups; ++group) {
    const std::size_t base = (group * rows + (rows - 1)) * group_k;
    std::fill(f.material.wo_a_weight.begin() +
                  static_cast<std::ptrdiff_t>(base),
              f.material.wo_a_weight.begin() +
                  static_cast<std::ptrdiff_t>(base + group_k),
              std::uint16_t{0x7F7F});
  }
}

void check_early_rejection(Fixture& f) {
  make_early_failure(f);
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace();
  Buffers out = f.out();
  Trace trace = f.trace_full<Trace>();
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work, out,
                 &trace, f.shape_value<PrivateShape>());
  });
  require(f.external_equal(before) && f.state_equal(before) &&
              state_desc(f.state) == desc && f.output_equal(before) &&
              f.trace_equal(before) && f.state_tail_intact(),
          "early runtime failure changed protected storage");
  require(!f.arena.workspace_equal(before.arena),
          "early runtime failure never evaluated the workspace");
}

void check_late_rejection(Fixture& f) {
  make_late_failure(f);
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace();
  Buffers out = f.out();
  Trace trace = f.trace_full<Trace>();
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work, out,
                 &trace, f.shape_value<PrivateShape>());
  });
  require(f.external_equal(before) && f.state_equal(before) &&
              state_desc(f.state) == desc && f.output_equal(before) &&
              f.trace_equal(before) && f.state_tail_intact(),
          "late failure changed read-only material, state, output or trace");
  require(!f.arena.workspace_equal(before.arena),
          "late failure never evaluated the workspace");
  require(reindex_attention_test::any_not_fill(
              f.arena.wo_a_accumulator_bits, f.geo.middle,
              reindex_attention_test::kFill32),
          "late failure did not start the wo_a accumulator stage");
}

void check_exhaustion(Fixture& f) {
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace();
  Buffers out = f.out();
  Trace trace = f.trace_full<Trace>();
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  rejects_runtime([&] {
    invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work, out,
                 &trace, f.shape_value<PrivateShape>(), 1);
  });
  require(f.external_equal(before) && f.state_equal(before) &&
              state_desc(f.state) == desc && f.output_equal(before) &&
              f.trace_equal(before) && f.state_tail_intact(),
          "certification exhaustion changed protected storage");
}

void check_invalid_rejection(Fixture& f) {
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace();
  Buffers out = f.out();
  Trace trace = f.trace_full<Trace>();
  f.state.swa_bf16 =
      f.state.swa_bf16.first(f.local_rows_after * f.shape.head_dim - 1);
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work, out,
                 &trace, f.shape_value<PrivateShape>());
  });
  require(f.external_equal(before) && f.state_equal(before) &&
              state_desc(f.state) == desc && f.workspace_equal(before) &&
              f.output_equal(before) && f.trace_equal(before) &&
              f.work_tails_intact(),
          "capacity rejection changed caller storage");
}

void range_contract() {
  stage("address and count overflow");
  std::uint64_t valid[8] = {};
  const auto address = reinterpret_cast<std::uintptr_t>(valid);
  detail::check_reindex_attention_range(address, 8, sizeof(std::uint64_t));
  detail::check_reindex_attention_range(address, 0, 4);
  rejects_invalid([] {
    detail::check_reindex_attention_range(
        std::numeric_limits<std::uintptr_t>::max() - 1, 2, 1);
  });
  rejects_invalid([] {
    detail::check_reindex_attention_range(
        std::numeric_limits<std::uintptr_t>::max() / 2,
        std::numeric_limits<std::size_t>::max() / 2, 4);
  });
  rejects_invalid([address] {
    detail::check_reindex_attention_range(
        address, std::numeric_limits<std::size_t>::max(),
        sizeof(std::uint16_t));
  });
  rejects_invalid([address] {
    detail::check_reindex_attention_range(
        address, std::numeric_limits<std::size_t>::max() / 4 + 1,
        sizeof(std::uint32_t));
  });
  rejects_invalid([address] {
    detail::check_reindex_attention_range(address, 1, 0);
  });

  Fixture f;
  f.reset_destinations();
  Params params = f.params();
  Shared shared = f.shared();
  Pool pool = f.pool();
  Work work = f.workspace();
  Buffers out = f.out();
  Trace trace = f.trace_full<Trace>();
  const Fixture before = f;

  f.state.swa_bf16 = {f.swa.data(),
                      std::numeric_limits<std::size_t>::max()};
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work, out,
                 &trace, f.shape_value<PrivateShape>());
  });
  require(f.external_equal(before) && f.state_equal(before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.trace_equal(before) && f.work_tails_intact(),
          "state address overflow changed caller storage");

  f.rebind_state();
  out.hidden_bf16 = {f.out_hidden.data(),
                     std::numeric_limits<std::size_t>::max()};
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work, out,
                 &trace, f.shape_value<PrivateShape>());
  });
  require(f.external_equal(before) && f.state_equal(before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.trace_equal(before) && f.work_tails_intact(),
          "output address overflow changed caller storage");
}

void runtime_contract() {
  stage("actual early failure and retry");
  Fixture failed;
  failed.reset_destinations();
  const std::vector<std::uint8_t> saved_wq_a_codes =
      failed.material.wq_a_codes;
  const std::vector<std::uint8_t> saved_wq_a_scales =
      failed.material.wq_a_scales;
  const std::vector<std::uint8_t> saved_wkv_codes =
      failed.material.wkv_codes;
  const std::vector<std::uint8_t> saved_wkv_scales =
      failed.material.wkv_scales;
  const std::vector<std::uint16_t> saved_input = failed.material.input;
  const std::vector<std::uint16_t> saved_q_norm =
      failed.material.q_norm_weight;
  const std::vector<std::uint16_t> saved_kv_norm =
      failed.material.kv_norm_weight;
  check_early_rejection(failed);
  restore_span(std::span<const std::uint8_t>(failed.material.wq_a_codes),
               saved_wq_a_codes);
  restore_span(std::span<const std::uint8_t>(failed.material.wq_a_scales),
               saved_wq_a_scales);
  restore_span(std::span<const std::uint8_t>(failed.material.wkv_codes),
               saved_wkv_codes);
  restore_span(std::span<const std::uint8_t>(failed.material.wkv_scales),
               saved_wkv_scales);
  restore_span(std::span<const std::uint16_t>(failed.material.input),
               saved_input);
  restore_span(std::span<const std::uint16_t>(failed.material.q_norm_weight),
               saved_q_norm);
  restore_span(std::span<const std::uint16_t>(failed.material.kv_norm_weight),
               saved_kv_norm);
  Fixture expected;
  expected.reset_destinations();
  (void)invoke_std(expected, true);
  Params retry_params = failed.params();
  Shared retry_shared = failed.shared();
  Pool retry_pool = failed.pool();
  Work retry_work = failed.workspace();
  Buffers retry_out = failed.out();
  Trace retry_trace = failed.trace_full<Trace>();
  invoke_parts(failed.input_span(), failed.state, failed.p, retry_shared,
               retry_pool, retry_params, retry_work, retry_out, &retry_trace,
               failed.shape_value<PrivateShape>());
  require(failed.state_equal(expected) && failed.output_equal(expected) &&
              failed.staged_equal(expected) && failed.trace_equal(expected),
          "retry after early failure differs from the no-failure path");

  stage("real late wo_a failure and retry");
  Fixture late;
  late.reset_destinations();
  const std::vector<std::uint16_t> saved_wo_a = late.material.wo_a_weight;
  check_late_rejection(late);
  restore_span(std::span<const std::uint16_t>(late.material.wo_a_weight),
               saved_wo_a);
  Params late_params = late.params();
  Shared late_shared = late.shared();
  Pool late_pool = late.pool();
  Work late_work = late.workspace();
  Buffers late_out = late.out();
  Trace late_trace = late.trace_full<Trace>();
  invoke_parts(late.input_span(), late.state, late.p, late_shared, late_pool,
               late_params, late_work, late_out, &late_trace,
               late.shape_value<PrivateShape>());
  require(late.state_equal(expected) && late.output_equal(expected) &&
              late.staged_equal(expected) && late.trace_equal(expected),
          "retry after late failure differs from the no-failure path");

  stage("private certification budget exhaustion");
  Fixture exhausted;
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
    (void)invoke_std(ordinary, false);
    Fixture traced;
    traced.reset_destinations();
    (void)invoke_std(traced, true);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  stage("allocation freedom and a representative bounded stack");
  allocation_positive_controls();
  Fixture ordinary;
  ordinary.reset_destinations();
  without_allocations([&] { (void)invoke_std(ordinary, false); });
  Fixture traced;
  traced.reset_destinations();
  without_allocations([&] { (void)invoke_std(traced, true); });

  pthread_attr_t attributes;
  require(::pthread_attr_init(&attributes) == 0, "stack attributes failed");
  require(::pthread_attr_setstacksize(&attributes, 256 * 1024) == 0,
          "stack size failed");
  pthread_t thread;
  std::string error;
  const int created =
      ::pthread_create(&thread, &attributes, stack_probe, &error);
  require(::pthread_attr_destroy(&attributes) == 0,
          "stack attribute destroy failed");
  require(created == 0, "bounded-stack probe thread failed");
  require(::pthread_join(thread, nullptr) == 0,
          "bounded-stack probe join failed");
  require(error.empty(), "bounded-stack probe: " + error);
}

void prepare_environment(Fixture& f) {
  std::fill(f.material.input.begin(), f.material.input.end(),
            std::uint16_t{0x3F80u});
  std::fill(f.material.q_norm_weight.begin(), f.material.q_norm_weight.end(),
            std::uint16_t{0x3F80u});
  std::fill(f.material.kv_norm_weight.begin(), f.material.kv_norm_weight.end(),
            std::uint16_t{0x3F80u});
}

void environment_contract() {
  stage("eight MXCSR modes: success, rejection, late failure, exhaustion");
  constexpr std::array<unsigned, 8> kModes = {
      0x0000u, 0x2000u, 0x4000u, 0x6000u,
      0x8040u, 0x203Fu, 0x403Fu, 0xE03Fu};
  const reindex_attention_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base_mode = (saved & ~0xE07Fu) | 0x1F80u;

  Fixture base_ordinary;
  prepare_environment(base_ordinary);
  base_ordinary.reset_destinations();
  with_csr(base_mode, [&] { (void)invoke_std(base_ordinary, false); });
  Fixture base_traced;
  prepare_environment(base_traced);
  base_traced.reset_destinations();
  with_csr(base_mode, [&] { (void)invoke_std(base_traced, true); });
  require(base_ordinary.state_equal(base_traced) &&
              base_ordinary.output_equal(base_traced),
          "ordinary and traced baselines disagree");

  for (const unsigned mode : kModes) {
    const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | mode;
    std::cout << "P0062 environment: mxcsr=" << std::hex << setting << std::dec
              << '\n' << std::flush;

    Fixture ordinary;
    prepare_environment(ordinary);
    ordinary.reset_destinations();
    with_csr(setting, [&] { (void)invoke_std(ordinary, false); });
    require(ordinary.full_equal(base_ordinary),
            "ordinary success depends on the floating-point environment");

    Fixture traced;
    prepare_environment(traced);
    traced.reset_destinations();
    with_csr(setting, [&] { (void)invoke_std(traced, true); });
    require(traced.full_equal(base_traced),
            "traced success depends on the floating-point environment");

    Fixture invalid;
    prepare_environment(invalid);
    invalid.reset_destinations();
    with_csr(setting, [&] { check_invalid_rejection(invalid); });

    Fixture late;
    prepare_environment(late);
    late.reset_destinations();
    with_csr(setting, [&] { check_late_rejection(late); });

    Fixture exhausted;
    prepare_environment(exhausted);
    exhausted.reset_destinations();
    with_csr(setting, [&] { check_exhaustion(exhausted); });
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

void certification_contract() {
  stage("certification exhaustion, retry and budget boundaries");
  for (const bool observed : {false, true}) {
    Fixture f;
    f.reset_destinations();
    Params params = f.params();
    Shared shared = f.shared();
    Pool pool = f.pool();
    Work work = f.workspace();
    Buffers out = f.out();
    Trace trace = f.trace_full<Trace>();
    const Fixture before = f;
    const StateDesc desc = state_desc(f.state);
    rejects_runtime([&] {
      invoke_parts(f.input_span(), f.state, f.p, shared, pool, params, work,
                   out, observed ? &trace : nullptr,
                   f.shape_value<PrivateShape>(), 1);
    });
    require(f.external_equal(before) && f.state_equal(before) &&
                state_desc(f.state) == desc && f.output_equal(before) &&
                f.trace_equal(before) && f.state_tail_intact(),
            "certification exhaustion changed protected storage");
    Fixture expected;
    expected.reset_destinations();
    (void)invoke_std(expected, observed);
    (void)invoke_std(f, observed);
    require(f.state_equal(expected) && f.output_equal(expected) &&
                f.staged_equal(expected) && f.trace_equal(expected),
            "retry after exhaustion differs from the no-failure path");
    for (const unsigned budget : {0u, 12289u})
      rejected_budget("invalid certification budget", observed, budget);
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
void operator delete(void* pointer, const std::nothrow_t&) noexcept {
  free_storage(pointer);
}
void operator delete[](void* pointer, const std::nothrow_t&) noexcept {
  free_storage(pointer);
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  return std::malloc(size == 0 ? 1 : size);
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
  return ::operator new(size, std::nothrow);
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
  std::string first_stage;
  bool has_first_stage = false;
  if (argc == 5 && std::string_view(argv[1]) == "--suite" &&
      std::string_view(argv[3]) == "--from-stage") {
    suite = argv[2];
    first_stage = argv[4];
    has_first_stage = true;
  }
  else if (argc == 3 && std::string_view(argv[1]) == "--suite") suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite="))
    suite = std::string_view(argv[1]).substr(8);
  else {
    std::cerr << "reindex_attention_runtime_contract: expected --suite "
                 "{contract|environment|certification}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment" &&
      suite != "certification") {
    std::cerr << "reindex_attention_runtime_contract: unknown or empty suite\n";
    return 2;
  }
  const std::array<std::pair<std::string_view, void (*)()>, 11> stages = {{
      {"success", success_contract}, {"capacity", capacity_contract},
      {"metadata", metadata_contract}, {"content", content_contract},
      {"unselected-pool", unselected_pool_contract},
      {"read-domain", read_domain_contract}, {"alias", alias_contract},
      {"preflight", preflight_contract}, {"range", range_contract},
      {"runtime", runtime_contract}, {"resource", resource_contract}}};
  const auto first = std::find_if(stages.begin(), stages.end(),
      [&](const auto& entry) { return entry.first == first_stage; });
  if (has_first_stage && (suite != "contract" || first == stages.end())) {
    std::cerr << "reindex_attention_runtime_contract: invalid starting stage\n";
    return 2;
  }
  try {
    static_assert(std::is_standard_layout_v<Trace>);
    static_assert(sizeof(Trace) == sizeof(std::span<std::uint16_t>));
    if (suite == "contract") {
      const auto begin = has_first_stage ? first : stages.begin();
      for (auto entry = begin; entry != stages.end(); ++entry) {
        stage(entry->first.data());
        entry->second();
      }
    } else if (suite == "environment") {
      environment_contract();
    } else {
      certification_contract();
    }
    require(g_checks > 0, "suite executed no check");
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0062 runtime " << suite << ": " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0062 runtime " << suite << " suite passed (" << g_checks
            << " checks)\n";
  return 0;
}
