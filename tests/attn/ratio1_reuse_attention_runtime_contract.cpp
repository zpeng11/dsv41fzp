// P0063 ratio-1 Reuse runtime contract, environment and certification suites.
// The accepted P0060 private small shape executes real arithmetic through the
// same-core runtime entry; the full model shape is covered by the public
// consumer. Each protection role keeps one representative: state object and
// full window, old valid prefix/next capacity/tail, formal outputs, effective
// workspace prefixes, external read-only material and unselected history.

#include "df/attn/ratio1_reuse_attention_runtime.h"

#include "ratio1_reuse_attention_detail.h"
#include "ratio1_reuse_attention_runtime_detail.h"
#include "ratio1_reuse_attention_runtime_production_fixture.h"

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
#include <sys/mman.h>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;
namespace rt = ratio1_reuse_runtime_test;
namespace core = df::core;

using Fixture = rt::Fixture;
using Shape = rt::Shape;
using ShapeValue = detail::Ratio1ReuseAttentionShape;
using State = attn::Ratio1ReuseAttentionRuntimeState;
using Shared = attn::Ratio1ReuseAttentionSharedHistory;
using Selection = attn::Ratio1ReuseSelection;
using Params = attn::Ratio1ReuseAttentionParams;
using Work = attn::Ratio1ReuseAttentionWorkspace;

constexpr Shape kSmallShape{32, 32, 2, 64, 2, 32};
constexpr ShapeValue kSmallValue{32, 32, 2, 64, 2, 32};

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};
std::size_t g_checks = 0;

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
  ++g_checks;
}

void stage(std::string_view name) {
  std::cout << "P0063 reuse runtime contract: " << name << '\n' << std::flush;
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
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("expected runtime_error: ") +
                             error.what());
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
void fill_span(std::span<T> values, std::uint16_t value) {
  using Value = std::remove_const_t<T>;
  std::fill(const_cast<Value*>(values.data()),
            const_cast<Value*>(values.data()) + values.size(),
            static_cast<Value>(value));
}

template <class T, class U>
void poke(std::span<T> values, std::size_t index, U value) {
  using Value = std::remove_const_t<T>;
  const_cast<Value*>(values.data())[index] = static_cast<Value>(value);
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t prefix, T fill) {
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                     values.end(), [fill](T value) { return value == fill; });
}

template <class T>
bool prefix_written(const std::vector<T>& values, std::size_t used, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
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

void invoke_parts(std::span<const std::uint16_t> input, State& state,
                  std::uint32_t position, Shared shared, Selection selection,
                  Params params, Work work, std::span<std::uint16_t> hidden,
                  std::span<std::uint16_t> current, ShapeValue shape,
                  unsigned budget = 12288) {
  const unsigned before = _mm_getcsr();
  try {
    detail::evaluate_ratio1_reuse_attention_step(
        input, position, state, shared, selection, params, work, hidden,
        current, shape, budget);
    require(_mm_getcsr() == before, "one runtime step changed MXCSR");
  } catch (...) {
    require(_mm_getcsr() == before, "runtime failure changed MXCSR");
    throw;
  }
}

void invoke_std(Fixture& f, unsigned budget = 12288) {
  invoke_parts(f.input_span(), f.state, f.p, f.shared(), f.selection(),
               f.params(), f.workspace(), f.hidden_full(), f.current_full(),
               f.shape_value<ShapeValue>(), budget);
}

// Previous verified level: the same-core P0060 stateless evaluation with the
// same state window prefix and borrowed main rows, at the private shape.
void invoke_reference(Fixture& f) {
  const std::size_t L = f.shape.head_dim;
  const attn::Ratio1ReuseAttentionHistory history{
      std::span<const std::uint16_t>(f.swa.data(), f.local_rows_before * L),
      f.shared().main_packed, f.shared().main_scales};
  detail::evaluate_ratio1_reuse_attention(
      f.input_span(), f.p, history, f.selection(), f.params(), f.workspace(),
      f.hidden_full(), f.current_full(), nullptr,
      f.shape_value<ShapeValue>());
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
              std::string(label) + ": window did not keep an old row");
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
                  std::string_view label) {
  require(after.state.next_position == before.p + 1,
          std::string(label) + ": successful step did not commit position + 1");
  require(after.state.swa_bf16.data() == after.swa.data() &&
              after.state.swa_bf16.size() == before.state.swa_bf16.size(),
          std::string(label) + ": successful step rebound the state descriptor");
  require(after.local_rows_after ==
              std::min<std::size_t>(before.p + 1, attn::kRatio1ReuseAttentionWindow - 1),
          std::string(label) + ": committed window geometry is unexpected");
  check_window(before.swa, after.swa, after.current_prefix(),
               before.shape.head_dim, before.local_rows_before,
               after.local_rows_after, label);
  require(after.state_tail_intact(),
          std::string(label) + ": successful step changed the state tail");
  require(std::all_of(after.current_prefix().begin(),
                      after.current_prefix().end(), finite_bf16),
          std::string(label) + ": current KV row is not finite");
}

void check_outputs(const Fixture& f, std::string_view label) {
  require(prefix_written(f.base.hidden_out, f.shape.dim, rt::kFill16) &&
              prefix_written(f.base.current_kv_out, f.shape.head_dim,
                             rt::kFill16),
          std::string(label) + ": a formal output prefix is untouched");
  require(tail_is(f.base.hidden_out, f.shape.dim, rt::kFill16) &&
              tail_is(f.base.current_kv_out, f.shape.head_dim, rt::kFill16),
          std::string(label) + ": a formal output tail changed");
}

void check_parity(Fixture& runtime, Fixture& old, std::string_view label) {
  runtime.reset_destinations();
  old.reset_destinations();
  const Fixture before = runtime;
  invoke_std(runtime);
  invoke_reference(old);
  check_commit(before, runtime, label);
  check_outputs(runtime, label);
  require(std::equal(runtime.current_prefix().begin(),
                     runtime.current_prefix().end(),
                     old.current_prefix().begin()) &&
              std::equal(runtime.hidden_prefix().begin(),
                         runtime.hidden_prefix().end(),
                         old.hidden_prefix().begin()),
          std::string(label) + ": runtime outputs differ from the old entry");
  require(std::equal(old.current_prefix().begin(), old.current_prefix().end(),
                     runtime.swa.begin() +
                         static_cast<std::ptrdiff_t>(
                             runtime.local_rows_before * runtime.shape.head_dim)),
          std::string(label) + ": committed window row differs from the old result");
}

void success_empty_contract() {
  stage("canonical empty first step");
  {
    Fixture empty(kSmallShape, 0);
    empty.reset_destinations();
    const Fixture before = empty;
    invoke_std(empty);
    check_commit(before, empty, "empty");
    check_outputs(empty, "empty");
    require(empty.window_used() == 1 &&
                std::equal(empty.current_prefix().begin(),
                           empty.current_prefix().end(), empty.swa.begin()),
            "empty step did not write exactly one window row");
    require(empty.external_equal(before),
            "empty step changed read-only material");
    require(empty.tails_intact(), "empty step changed a protected tail");
  }
}

void success_parity_contract() {
  stage("old same-core entry parity at p=3");
  {
    Fixture runtime_parity(kSmallShape, 3);
    Fixture old_parity(kSmallShape, 3);
    check_parity(runtime_parity, old_parity, "parity");
  }
  {
    Fixture runtime_parity(kSmallShape, 0);
    Fixture old_parity(kSmallShape, 0);
    check_parity(runtime_parity, old_parity, "empty parity");
  }
}

void success_second_shape_contract() {
  stage("second private shape");
  {
    Fixture second(Shape{32, 32, 2, 96, 2, 32}, 7);
    second.reset_destinations();
    const Fixture before = second;
    invoke_std(second);
    check_commit(before, second, "second");
    check_outputs(second, "second");
    require(second.tails_intact(), "second shape step changed a tail");
  }
}

void success_chain_contract() {
  stage("continuous empty progression");
  {
    Fixture chain(kSmallShape, 0, 0, 6);
    chain.reset_destinations();
    for (std::uint32_t step = 0; step < 6; ++step) {
      const Fixture before = chain;
      invoke_std(chain);
      check_commit(before, chain, "chain");
      check_outputs(chain, "chain");
      require(chain.state.next_position == step + 1,
              "continuous chain did not advance by one");
      chain.advance();
      require(chain.p == step + 1 && chain.tails_intact(),
              "continuous chain did not consume the committed state");
    }
  }
}

void success_window_contract() {
  stage("window boundaries, full-window eviction and extra capacity");
  {
    Fixture window(kSmallShape, 126, 0, 129);
    window.reset_destinations();
    for (const std::uint32_t expected : {126u, 127u, 128u}) {
      require(window.p == expected &&
                  window.local_rows_before ==
                      std::min<std::size_t>(
                          expected, attn::kRatio1ReuseAttentionWindow - 1),
              "window fixture lost its step position");
      const Fixture before = window;
      invoke_std(window);
      check_commit(before, window, "window");
      check_outputs(window, "window");
      require(window.tails_intact(), "window step changed a tail");
      if (expected == 126)
        require(before.local_rows_before == 126 &&
                    window.local_rows_after == 127,
                "first window fill geometry is unexpected");
      else
        require(before.local_rows_before == 127 &&
                    window.local_rows_after == 127,
                "full-window eviction geometry is unexpected");
      window.advance();
    }
  }
  {
    Fixture extra(kSmallShape, 3, 8);
    extra.reset_destinations();
    const Fixture before = extra;
    invoke_std(extra);
    check_commit(before, extra, "extra");
    require(extra.state.swa_bf16.size() == 8 * extra.shape.head_dim &&
                tail_is(extra.swa, 4 * extra.shape.head_dim, rt::kFill16),
            "extra state capacity was rejected or its tail changed");
  }
}

template <class Mutate>
void rejected_on(Fixture f, std::string_view label, Mutate mutate) {
  f.reset_destinations();
  auto input = f.input_span();
  Shared shared = f.shared();
  Selection selection = f.selection();
  Params params = f.params();
  Work work = f.workspace();
  auto hidden = f.hidden_full();
  auto current = f.current_full();
  mutate(f, input, shared, selection, params, work, hidden, current);
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  try {
    rejects_invalid([&] {
      invoke_parts(input, f.state, f.p, shared, selection, params, work,
                   hidden, current, f.shape_value<ShapeValue>());
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) && f.state_equal(before) &&
              desc == state_desc(f.state) && f.workspace_equal(before) &&
              f.output_equal(before) && f.work_tails_intact(),
          std::string(label) + " changed caller storage");
}

template <class Mutate>
void rejected_with(std::string_view label, Mutate mutate) {
  rejected_on(Fixture(kSmallShape, 3), label, mutate);
}

void capacity_contract() {
  stage("input, shared, selection and formal output lengths");
  rejected_with("short input", [](Fixture&, std::span<const std::uint16_t>& input,
                                  Shared&, Selection&, Params&, Work&,
                                  std::span<std::uint16_t>&,
                                  std::span<std::uint16_t>&) {
    input = input.first(input.size() - 1);
  });
  rejected_with("missing input", [](Fixture&,
                                    std::span<const std::uint16_t>& input,
                                    Shared&, Selection&, Params&, Work&,
                                    std::span<std::uint16_t>&,
                                    std::span<std::uint16_t>&) { input = {}; });
  rejected_with("short shared packed",
                [](Fixture&, std::span<const std::uint16_t>&, Shared& shared,
                   Selection&, Params&, Work&, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  shared.main_packed = shared.main_packed.first(
                      shared.main_packed.size() - 1);
                });
  rejected_with("short shared scales",
                [](Fixture&, std::span<const std::uint16_t>&, Shared& shared,
                   Selection&, Params&, Work&, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  shared.main_scales = shared.main_scales.first(
                      shared.main_scales.size() - 1);
                });
  rejected_with("short selection",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection& selection, Params&, Work&,
                   std::span<std::uint16_t>&, std::span<std::uint16_t>&) {
                  selection.selected = selection.selected.first(
                      selection.selected.size() - 1);
                });
  rejected_with("empty selection",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection& selection, Params&, Work&,
                   std::span<std::uint16_t>&, std::span<std::uint16_t>&) {
                  selection.selected = {};
                });
  rejected_with("short formal hidden",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work&,
                   std::span<std::uint16_t>& hidden,
                   std::span<std::uint16_t>&) {
                  hidden = hidden.first(f.shape.dim - 1);
                });
  rejected_with("short formal current",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work&, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>& current) {
                  current = current.first(f.shape.head_dim - 1);
                });
  rejected_with("missing formal current",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work&, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>& current) { current = {}; });

  stage("state old prefix and next capacity");
  rejected_with("state window one short",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work&, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  f.state.swa_bf16 = f.state.swa_bf16.first(
                      f.local_rows_after * f.shape.head_dim - 1);
                });
  rejected_with("state window empty",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work&, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  f.state.swa_bf16 = f.state.swa_bf16.first(0);
                });
  {
    Fixture f(kSmallShape, 126, 126);
    f.reset_destinations();
    const Fixture before = f;
    rejects_invalid([&] { invoke_std(f); });
    require(f.external_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                f.work_tails_intact(),
            "state window without next-row capacity was accepted");
  }
  {
    Fixture f(kSmallShape, 0);
    f.reset_destinations();
    f.state.swa_bf16 = {f.swa.data(), 0};
    const Fixture before = f;
    const StateDesc desc = state_desc(f.state);
    rejects_invalid([&] { invoke_std(f); });
    require(f.external_equal(before) && f.state_equal(before) &&
                desc == state_desc(f.state) && f.workspace_equal(before) &&
                f.output_equal(before) && f.work_tails_intact(),
            "empty state window at p=0 was accepted");
  }

  stage("every effective work prefix one short");
  rejected_with("q_a input codes short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.projection.q_a_linear.input_codes =
                      work.projection.q_a_linear.input_codes.first(
                          work.projection.q_a_linear.input_codes.size() - 1);
                });
  rejected_with("q norm normalized short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.projection.q_norm.normalized_bits =
                      work.projection.q_norm.normalized_bits.first(
                          work.projection.q_norm.normalized_bits.size() - 1);
                });
  rejected_with("projected q short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.projected_q_bf16 = work.projected_q_bf16.first(
                      work.projected_q_bf16.size() - 1);
                });
  rejected_with("forward rope short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.forward_rope.rotated_bits =
                      work.forward_rope.rotated_bits.first(
                          work.forward_rope.rotated_bits.size() - 1);
                });
  rejected_with("rotated kv short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.rotated_kv_bf16 = work.rotated_kv_bf16.first(
                      work.rotated_kv_bf16.size() - 1);
                });
  rejected_with("kv codes short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.kv_codes = work.kv_codes.first(work.kv_codes.size() - 1);
                });
  rejected_with("current work short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.current_kv_bf16 = work.current_kv_bf16.first(
                      work.current_kv_bf16.size() - 1);
                });
  rejected_with("candidates short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.candidates_bf16 = work.candidates_bf16.first(
                      work.candidates_bf16.size() - 1);
                });
  rejected_with("indices short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.indices = work.indices.first(work.indices.size() - 1);
                });
  rejected_with("attention score short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.attention.score_bits =
                      work.attention.score_bits.first(
                          work.attention.score_bits.size() - 1);
                });
  rejected_with("attention normalizer short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.attention.normalizer_bits =
                      work.attention.normalizer_bits.first(
                          work.attention.normalizer_bits.size() - 1);
                });
  rejected_with("attention output short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.attention_bf16 = work.attention_bf16.first(
                      work.attention_bf16.size() - 1);
                });
  rejected_with("inverse short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.inverse_bf16 = work.inverse_bf16.first(
                      work.inverse_bf16.size() - 1);
                });
  rejected_with("wo_a accumulator short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.output_projection.wo_a.accumulator_bits =
                      work.output_projection.wo_a.accumulator_bits.first(
                          work.output_projection.wo_a.accumulator_bits.size() -
                          1);
                });
  rejected_with("wo_b input codes short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.output_projection.wo_b.input_codes =
                      work.output_projection.wo_b.input_codes.first(
                          work.output_projection.wo_b.input_codes.size() - 1);
                });
  rejected_with("worked hidden short",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  work.hidden_bf16 =
                      work.hidden_bf16.first(work.hidden_bf16.size() - 1);
                });
}

void rejected_position(std::string_view label, Fixture f,
                       std::uint32_t position) {
  f.reset_destinations();
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  try {
    rejects_invalid([&] {
      invoke_parts(f.input_span(), f.state, position, f.shared(), f.selection(),
                   f.params(), f.workspace(), f.hidden_full(), f.current_full(),
                   f.shape_value<ShapeValue>());
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) && f.state_equal(before) &&
              desc == state_desc(f.state) && f.workspace_equal(before) &&
              f.output_equal(before) && f.work_tails_intact(),
          std::string(label) + " changed caller storage");
}

void rejected_shape(std::string_view label, ShapeValue shape) {
  Fixture f(kSmallShape, 3);
  f.reset_destinations();
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  try {
    rejects_invalid([&] {
      invoke_parts(f.input_span(), f.state, f.p, f.shared(), f.selection(),
                   f.params(), f.workspace(), f.hidden_full(), f.current_full(),
                   shape);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) && f.state_equal(before) &&
              desc == state_desc(f.state) && f.workspace_equal(before) &&
              f.output_equal(before) && f.work_tails_intact(),
          std::string(label) + " changed caller storage");
}

void rejected_budget(std::string_view label, unsigned budget) {
  Fixture f(kSmallShape, 3);
  f.reset_destinations();
  const Fixture before = f;
  const StateDesc desc = state_desc(f.state);
  try {
    rejects_invalid([&] { invoke_std(f, budget); });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) && f.state_equal(before) &&
              desc == state_desc(f.state) && f.workspace_equal(before) &&
              f.output_equal(before) && f.work_tails_intact(),
          std::string(label) + " changed caller storage");
}

void metadata_contract() {
  stage("position and next_position: one fault at a time");
  {
    Fixture f(kSmallShape, 0);
    rejected_position("position before state at p=0", f, 1);
    rejected_position("position at context", f, core::kRopeContext);
    rejected_position("position past context", f, core::kRopeContext + 1);
  }
  {
    Fixture f(kSmallShape, 3);
    rejected_position("position ahead of state", f, 4);
    rejected_position("position behind state", f, 2);
  }
  {
    Fixture f(kSmallShape, 3);
    f.state.next_position = 4;
    rejected_position("state ahead of position", f, 3);
    f.state.next_position = 2;
    rejected_position("state behind position", f, 3);
  }
  {
    Fixture terminal(kSmallShape, 3);
    terminal.state.next_position = core::kRopeContext;
    rejected_position("terminal state", terminal, core::kRopeContext - 1);
    rejected_position("terminal position", terminal, core::kRopeContext);
    terminal.state.next_position = core::kRopeContext + 1;
    rejected_position("past-context state", terminal, core::kRopeContext);
  }

  stage("selection metadata");
  rejected_with("selection position", [](Fixture&,
                                         std::span<const std::uint16_t>&,
                                         Shared&, Selection& selection,
                                         Params&, Work&,
                                         std::span<std::uint16_t>&,
                                         std::span<std::uint16_t>&) {
    selection.position += 1;
  });
  rejected_with("selection visible short", [](Fixture&,
                                              std::span<const std::uint16_t>&,
                                              Shared&, Selection& selection,
                                              Params&, Work&,
                                              std::span<std::uint16_t>&,
                                              std::span<std::uint16_t>&) {
    selection.visible_rows -= 1;
  });
  rejected_with("selection visible long", [](Fixture&,
                                             std::span<const std::uint16_t>&,
                                             Shared&, Selection& selection,
                                             Params&, Work&,
                                             std::span<std::uint16_t>&,
                                             std::span<std::uint16_t>&) {
    selection.visible_rows += 1;
  });
  rejected_with("selection long", [](Fixture& f,
                                     std::span<const std::uint16_t>&, Shared&,
                                     Selection& selection, Params&, Work&,
                                     std::span<std::uint16_t>&,
                                     std::span<std::uint16_t>&) {
    selection.selected = {selection.selected.data(),
                          f.selected_rows + 1};
  });
  rejected_with("negative slot", [](Fixture&,
                                    std::span<const std::uint16_t>&, Shared&,
                                    Selection& selection, Params&, Work&,
                                    std::span<std::uint16_t>&,
                                    std::span<std::uint16_t>&) {
    poke(selection.selected, 0, -1);
  });
  rejected_with("slot at visible rows", [](Fixture&,
                                           std::span<const std::uint16_t>&,
                                           Shared&, Selection& selection,
                                           Params&, Work&,
                                           std::span<std::uint16_t>&,
                                           std::span<std::uint16_t>&) {
    poke(selection.selected, 0,
         static_cast<std::int32_t>(selection.visible_rows));
  });
  rejected_with("duplicate slot", [](Fixture&,
                                     std::span<const std::uint16_t>&, Shared&,
                                     Selection& selection, Params&, Work&,
                                     std::span<std::uint16_t>&,
                                     std::span<std::uint16_t>&) {
    require(selection.selected.size() > 2, "duplicate probe needs two slots");
    poke(selection.selected, 1, selection.selected[0]);
  });
  rejected_with("decreasing slot", [](Fixture&,
                                      std::span<const std::uint16_t>&, Shared&,
                                      Selection& selection, Params&, Work&,
                                      std::span<std::uint16_t>&,
                                      std::span<std::uint16_t>&) {
    require(selection.selected.size() > 2, "decreasing probe needs two slots");
    poke(selection.selected, 1, selection.selected[0] - 1);
  });

  stage("shape, sink and budget metadata");
  ShapeValue bad = kSmallValue;
  bad.d = 0;
  rejected_shape("zero dim", bad);
  bad = kSmallValue;
  bad.q_rank = 0;
  rejected_shape("zero q_rank", bad);
  bad = kSmallValue;
  bad.heads = 0;
  rejected_shape("zero heads", bad);
  bad = kSmallValue;
  bad.head_dim = core::kRopeDim - 1;
  rejected_shape("head below rotary width", bad);
  bad = kSmallValue;
  bad.head_dim = core::kRopeDim + 1;
  rejected_shape("head misaligned", bad);
  bad = kSmallValue;
  bad.groups = 0;
  rejected_shape("zero groups", bad);
  bad = kSmallValue;
  bad.groups = 3;
  rejected_shape("groups not dividing width", bad);
  bad = kSmallValue;
  bad.o_rank = 0;
  rejected_shape("zero o_rank", bad);
  for (const unsigned budget : {0u, 12289u})
    rejected_budget("invalid certification budget", budget);
}

void content_contract() {
  stage("external content domain");
  rejected_with("input infinity", [](Fixture& f,
                                     std::span<const std::uint16_t>&,
                                     Shared&, Selection&, Params&, Work&,
                                     std::span<std::uint16_t>&,
                                     std::span<std::uint16_t>&) {
    f.base.input[0] = 0x7F80u;
  });
  rejected_with("input NaN", [](Fixture& f,
                                std::span<const std::uint16_t>&, Shared&,
                                Selection&, Params&, Work&,
                                std::span<std::uint16_t>&,
                                std::span<std::uint16_t>&) {
    f.base.input[0] = 0x7FC1u;
  });
  rejected_with("old window infinity", [](Fixture& f,
                                          std::span<const std::uint16_t>&,
                                          Shared&, Selection&, Params&, Work&,
                                          std::span<std::uint16_t>&,
                                          std::span<std::uint16_t>&) {
    poke(f.state.swa_bf16, 0, 0x7F80u);
  });
  rejected_with("old window NaN", [](Fixture& f,
                                     std::span<const std::uint16_t>&, Shared&,
                                     Selection&, Params&, Work&,
                                     std::span<std::uint16_t>&,
                                     std::span<std::uint16_t>&) {
    poke(f.state.swa_bf16, 0, 0x7FC1u);
  });
  rejected_with("q norm NaN", [](Fixture&,
                                 std::span<const std::uint16_t>&, Shared&,
                                 Selection&, Params& params, Work&,
                                 std::span<std::uint16_t>&,
                                 std::span<std::uint16_t>&) {
    poke(params.projection.q_norm_weight, 0, 0x7FC1u);
  });
  rejected_with("kv norm infinity", [](Fixture&,
                                       std::span<const std::uint16_t>&,
                                       Shared&, Selection&, Params& params,
                                       Work&, std::span<std::uint16_t>&,
                                       std::span<std::uint16_t>&) {
    poke(params.projection.kv_norm_weight, 0, 0x7F80u);
  });
  rejected_with("sink infinity", [](Fixture&,
                                    std::span<const std::uint16_t>&, Shared&,
                                    Selection&, Params& params, Work&,
                                    std::span<std::uint16_t>&,
                                    std::span<std::uint16_t>&) {
    poke(params.sink, 0, 0x7F800000u);
  });
  rejected_with("wo_a infinity", [](Fixture&,
                                    std::span<const std::uint16_t>&, Shared&,
                                    Selection&, Params& params, Work&,
                                    std::span<std::uint16_t>&,
                                    std::span<std::uint16_t>&) {
    poke(params.output_projection.wo_a.weight_bf16, 0, 0x7F80u);
  });

  stage("selected illegal scales reject before evaluation");
  for (const std::uint8_t code : {std::uint8_t{0}, std::uint8_t{0x7F},
                                  std::uint8_t{0xFF}}) {
    Fixture f(kSmallShape, 3);
    f.reset_destinations();
    const std::size_t stride = f.shape.head_dim / 16;
    const std::int32_t selected = f.selection().selected.front();
    f.base.main_scales[static_cast<std::size_t>(selected) * stride] = code;
    const Fixture before = f;
    const StateDesc desc = state_desc(f.state);
    rejects_invalid([&] { invoke_std(f); });
    require(f.external_equal(before) && f.state_equal(before) &&
                desc == state_desc(f.state) && f.workspace_equal(before) &&
                f.output_equal(before) && f.work_tails_intact(),
            "selected illegal scale was read or changed caller storage");
  }

  stage("unselected history is never read");
  {
    constexpr std::uint32_t kLarge = 520;
    Fixture f(kSmallShape, kLarge);
    f.reset_destinations();
    require(f.rows == 521 && f.selected_rows == 512 &&
                f.selected_span().front() == 9,
            "large-history probe geometry is wrong");
    const long page_value = ::sysconf(_SC_PAGESIZE);
    require(page_value > 0, "page size is unavailable");
    const std::size_t page = static_cast<std::size_t>(page_value);
    const std::size_t unselected = f.rows - f.selected_rows;
    const std::size_t packed_stride = f.shape.head_dim / 2;
    const std::size_t scale_stride = f.shape.head_dim / 16;
    const std::size_t unselected_packed = unselected * packed_stride;
    const std::size_t unselected_scales = unselected * scale_stride;
    const std::size_t selected_packed = f.selected_rows * packed_stride;
    const std::size_t selected_scales = f.selected_rows * scale_stride;
    require(unselected_packed <= page && unselected_scales <= page,
            "guarded unselected prefix exceeds one page");
    const auto round_up = [page](std::size_t value) {
      return (value + page - 1) / page * page;
    };
    const auto map_guarded = [&](const std::vector<std::uint8_t>& source,
                                 std::size_t stride, std::size_t selected_bytes,
                                 void*& mapping, std::size_t& mapping_bytes) {
      mapping_bytes = page + round_up(selected_bytes);
      mapping = ::mmap(nullptr, mapping_bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      require(mapping != MAP_FAILED, "guarded mmap failed");
      require(::mprotect(mapping, page, PROT_NONE) == 0,
              "guarded mprotect failed");
      const auto* begin = source.data() + unselected * stride;
      std::copy(begin, begin + selected_bytes,
                static_cast<std::uint8_t*>(mapping) + page);
      return std::span<const std::uint8_t>(
          static_cast<const std::uint8_t*>(mapping) + page - unselected * stride,
          f.rows * stride);
    };
    void* packed_map = nullptr;
    void* scales_map = nullptr;
    std::size_t packed_bytes = 0, scales_bytes = 0;
    const auto packed_span =
        map_guarded(f.base.main_packed, packed_stride, selected_packed,
                    packed_map, packed_bytes);
    const auto scales_span =
        map_guarded(f.base.main_scales, scale_stride, selected_scales,
                    scales_map, scales_bytes);
    try {
      Shared shared = f.shared();
      shared.main_packed = packed_span;
      shared.main_scales = scales_span;
      const Fixture before = f;
      invoke_parts(f.input_span(), f.state, f.p, shared, f.selection(),
                   f.params(), f.workspace(), f.hidden_full(),
                   f.current_full(), f.shape_value<ShapeValue>());
      check_commit(before, f, "unselected");
      check_outputs(f, "unselected");
      require(f.external_equal(before),
              "unselected guarded history changed read-only storage");
    } catch (...) {
      ::munmap(packed_map, packed_bytes);
      ::munmap(scales_map, scales_bytes);
      throw;
    }
    require(::munmap(packed_map, packed_bytes) == 0 &&
                ::munmap(scales_map, scales_bytes) == 0,
            "guarded munmap failed");
  }
}

void alias_contract() {
  stage("state window versus every read and write role");
  rejected_with("window aliases input",
                [](Fixture& f, std::span<const std::uint16_t>& input, Shared&,
                   Selection&, Params&, Work&, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  f.state.swa_bf16 = {
                      const_cast<std::uint16_t*>(input.data()),
                      f.capacity_rows * f.shape.head_dim};
                });
  rejected_with("window aliases shared packed",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared& shared,
                   Selection&, Params&, Work&, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>&) {
                  f.state.swa_bf16 = {
                      reinterpret_cast<std::uint16_t*>(
                          const_cast<std::uint8_t*>(shared.main_packed.data())),
                      f.capacity_rows * f.shape.head_dim};
                });
  rejected_with("window aliases selection",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection& selection, Params&, Work&,
                   std::span<std::uint16_t>&, std::span<std::uint16_t>&) {
                  f.state.swa_bf16 = {
                      reinterpret_cast<std::uint16_t*>(
                          const_cast<std::int32_t*>(selection.selected.data())),
                      f.capacity_rows * f.shape.head_dim};
                });
  rejected_with("window aliases wo_a",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params& params, Work&,
                   std::span<std::uint16_t>&, std::span<std::uint16_t>&) {
                  f.state.swa_bf16 = {
                      const_cast<std::uint16_t*>(
                          params.output_projection.wo_a.weight_bf16.data()),
                      f.capacity_rows * f.shape.head_dim};
                });
  rejected_with("window tail aliases formal hidden",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work&,
                   std::span<std::uint16_t>& hidden,
                   std::span<std::uint16_t>&) {
                  hidden = {f.state.swa_bf16.data() +
                                f.local_rows_before * f.shape.head_dim,
                            f.shape.dim};
                });
  rejected_with("window tail aliases work hidden",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work,
                   std::span<std::uint16_t>&, std::span<std::uint16_t>&) {
                  work.hidden_bf16 = {
                      f.state.swa_bf16.data() +
                          f.local_rows_before * f.shape.head_dim,
                      f.shape.dim};
                });

  stage("formal outputs versus state, reads and workspace");
  rejected_with("formal hidden aliases formal current",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work&,
                   std::span<std::uint16_t>& hidden,
                   std::span<std::uint16_t>& current) {
                  hidden = {current.data(), f.shape.dim};
                });
  rejected_with("formal hidden aliases window",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work&,
                   std::span<std::uint16_t>& hidden,
                   std::span<std::uint16_t>&) {
                  hidden = {f.state.swa_bf16.data(), f.shape.dim};
                });
  rejected_with("formal hidden aliases shared packed",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared& shared,
                   Selection&, Params&, Work&,
                   std::span<std::uint16_t>& hidden,
                   std::span<std::uint16_t>&) {
                  hidden = {
                      reinterpret_cast<std::uint16_t*>(
                          const_cast<std::uint8_t*>(shared.main_packed.data())),
                      f.shape.dim};
                });
  rejected_with("formal hidden aliases selection",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection& selection, Params&, Work&,
                   std::span<std::uint16_t>& hidden,
                   std::span<std::uint16_t>&) {
                  hidden = {reinterpret_cast<std::uint16_t*>(
                                const_cast<std::int32_t*>(
                                    selection.selected.data())),
                            f.shape.dim};
                });
  rejected_with("formal hidden exactly aliases work hidden",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work,
                   std::span<std::uint16_t>& hidden,
                   std::span<std::uint16_t>&) {
                  hidden = work.hidden_bf16;
                });
  rejected_with("formal hidden partially aliases work hidden",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work,
                   std::span<std::uint16_t>& hidden,
                   std::span<std::uint16_t>&) {
                  hidden = {work.hidden_bf16.data() + 1, f.shape.dim};
                });
  rejected_with("formal current exactly aliases work current",
                [](Fixture&, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work, std::span<std::uint16_t>&,
                   std::span<std::uint16_t>& current) {
                  current = work.current_kv_bf16;
                });

  stage("effective workspace prefixes and read-only borrows");
  rejected_with("work hidden aliases work current",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work,
                   std::span<std::uint16_t>&, std::span<std::uint16_t>&) {
                  work.hidden_bf16 = {
                      work.current_kv_bf16.data() + 1, f.shape.dim};
                });
  rejected_with("work hidden aliases projected q",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection&, Params&, Work& work,
                   std::span<std::uint16_t>&, std::span<std::uint16_t>&) {
                  work.hidden_bf16 = {
                      work.projected_q_bf16.data() + 1, f.shape.dim};
                });
  rejected_with("work hidden aliases shared packed",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared& shared,
                   Selection&, Params&, Work& work,
                   std::span<std::uint16_t>&, std::span<std::uint16_t>&) {
                  work.hidden_bf16 = {
                      reinterpret_cast<std::uint16_t*>(
                          const_cast<std::uint8_t*>(shared.main_packed.data())),
                      f.shape.dim};
                });
  rejected_with("selection aliases work indices",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                   Selection& selection, Params&, Work& work,
                   std::span<std::uint16_t>&, std::span<std::uint16_t>&) {
                  selection.selected = {work.indices.data(), f.selected_rows};
                });
  rejected_with("shared packed aliases work candidates",
                [](Fixture& f, std::span<const std::uint16_t>&, Shared& shared,
                   Selection&, Params&, Work& work,
                   std::span<std::uint16_t>&, std::span<std::uint16_t>&) {
                  shared.main_packed = {
                      reinterpret_cast<const std::uint8_t*>(
                          work.candidates_bf16.data()),
                      f.rows * (f.shape.head_dim / 2)};
                });

  stage("state object itself is protected");
  {
    Fixture f(kSmallShape, 3);
    f.reset_destinations();
    std::vector<std::uint64_t> storage(
        (sizeof(State) + f.capacity_rows * f.shape.head_dim *
                             sizeof(std::uint16_t) + 63) /
                64 +
            2,
        0);
    auto* raw = reinterpret_cast<std::byte*>(storage.data());
    auto* placed = new (raw) State(f.state);
    placed->swa_bf16 = {
        reinterpret_cast<std::uint16_t*>(raw),
        f.capacity_rows * f.shape.head_dim};
    const Fixture before = f;
    const StateDesc desc = state_desc(*placed);
    rejects_invalid([&] {
      invoke_parts(f.input_span(), *placed, f.p, f.shared(), f.selection(),
                   f.params(), f.workspace(), f.hidden_full(),
                   f.current_full(), f.shape_value<ShapeValue>());
    });
    require(f.external_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                desc == state_desc(*placed) && f.work_tails_intact(),
            "state-object self alias changed caller storage");
    placed->~State();
  }
  {
    Fixture f(kSmallShape, 3);
    f.reset_destinations();
    std::vector<std::uint64_t> storage(
        (sizeof(State) + f.capacity_rows * f.shape.head_dim *
                             sizeof(std::uint16_t) + 63) /
                64 +
            2,
        0);
    auto* raw = reinterpret_cast<std::byte*>(storage.data());
    auto* placed = new (raw) State(f.state);
    placed->swa_bf16 = {
        reinterpret_cast<std::uint16_t*>(raw + 64),
        f.capacity_rows * f.shape.head_dim};
    const auto input = std::span<const std::uint16_t>(
        reinterpret_cast<const std::uint16_t*>(raw), kSmallShape.dim);
    const Fixture before = f;
    rejects_invalid([&] {
      invoke_parts(input, *placed, f.p, f.shared(), f.selection(), f.params(),
                   f.workspace(), f.hidden_full(), f.current_full(),
                   f.shape_value<ShapeValue>());
    });
    require(f.external_equal(before) && f.state_equal(before) &&
                f.workspace_equal(before) && f.output_equal(before) &&
                f.work_tails_intact(),
            "state object overlapping an input read was accepted");
    placed->~State();
  }

  stage("read-only sharing and exact adjacency remain legal");
  {
    Fixture f(kSmallShape, 3);
    f.reset_destinations();
    std::vector<std::uint16_t> shared_out(
        f.capacity_rows * f.shape.head_dim + f.shape.dim + f.shape.head_dim +
            rt::kPad,
        rt::kFill16);
    std::copy(f.swa.begin(), f.swa.begin() +
                                static_cast<std::ptrdiff_t>(
                                    f.capacity_rows * f.shape.head_dim),
              shared_out.begin());
    f.state.swa_bf16 = {shared_out.data(),
                        f.capacity_rows * f.shape.head_dim};
    const auto hidden = std::span<std::uint16_t>(
        shared_out.data() + f.capacity_rows * f.shape.head_dim, f.shape.dim);
    const auto current = std::span<std::uint16_t>(
        shared_out.data() + f.capacity_rows * f.shape.head_dim + f.shape.dim,
        f.shape.head_dim);
    invoke_parts(f.input_span(), f.state, f.p, f.shared(), f.selection(),
                 f.params(), f.workspace(), hidden, current,
                 f.shape_value<ShapeValue>());
    require(f.state.next_position == f.p + 1,
            "adjacent state window and formal outputs were rejected");
    const std::size_t used = f.local_rows_after * f.shape.head_dim;
    require(std::equal(current.begin(), current.end(),
                       shared_out.begin() +
                           static_cast<std::ptrdiff_t>(used -
                                                       f.shape.head_dim)) &&
                prefix_written(
                    std::vector<std::uint16_t>(hidden.begin(), hidden.end()),
                    f.shape.dim, rt::kFill16) &&
                prefix_written(
                    std::vector<std::uint16_t>(current.begin(), current.end()),
                    f.shape.head_dim, rt::kFill16) &&
                tail_is(shared_out,
                        f.capacity_rows * f.shape.head_dim + f.shape.dim +
                            f.shape.head_dim,
                        rt::kFill16),
            "adjacent outputs were not written or a tail changed");
  }
  {
    Fixture f(kSmallShape, 3);
    f.reset_destinations();
    require(f.shape.dim == f.shape.q_rank,
            "read-only overlap probe needs matching input and q_norm lengths");
    std::vector<std::uint16_t> shared_read(f.shape.dim);
    std::copy(f.base.input.begin(),
              f.base.input.begin() +
                  static_cast<std::ptrdiff_t>(f.shape.dim),
              shared_read.begin());
    const auto input = std::span<const std::uint16_t>(shared_read);
    Params params = f.params();
    params.projection.q_norm_weight = shared_read;
    invoke_parts(input, f.state, f.p, f.shared(), f.selection(), params,
                 f.workspace(), f.hidden_full(), f.current_full(),
                 f.shape_value<ShapeValue>());
    require(f.state.next_position == f.p + 1,
            "overlapping read-only roles were rejected");
  }
}

void preflight_contract() {
  stage("metadata and alias checks precede guarded content");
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
    const auto guard_and_reject = [&](std::string_view label, auto mutate) {
      Fixture f(kSmallShape, 3);
      f.reset_destinations();
      auto input = f.input_span();
      Shared shared = f.shared();
      Selection selection = f.selection();
      Params params = f.params();
      Work work = f.workspace();
      auto hidden = f.hidden_full();
      auto current = f.current_full();
      mutate(f, input, shared, selection, params, work, hidden, current);
      current = current.first(f.shape.head_dim - 1);
      const Fixture before = f;
      const StateDesc desc = state_desc(f.state);
      try {
        rejects_invalid([&] {
          invoke_parts(input, f.state, f.p, shared, selection, params, work,
                       hidden, current, f.shape_value<ShapeValue>());
        });
      } catch (const std::exception& error) {
        throw std::runtime_error(std::string(label) + ": " + error.what());
      }
      require(f.external_equal(before) && f.state_equal(before) &&
                  desc == state_desc(f.state) && f.workspace_equal(before) &&
                  f.output_equal(before) && f.work_tails_intact(),
              std::string(label) +
                  " read guarded content before a metadata check");
    };

    guard_and_reject("guarded input", [&](Fixture&,
                                          std::span<const std::uint16_t>& input,
                                          Shared&, Selection&, Params&, Work&,
                                          std::span<std::uint16_t>&,
                                          std::span<std::uint16_t>&) {
      input = {raw16, kSmallShape.dim};
    });
    guard_and_reject("guarded state window",
                     [&](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                         Selection&, Params&, Work&, std::span<std::uint16_t>&,
                         std::span<std::uint16_t>&) {
                       f.state.swa_bf16 = {
                           const_cast<std::uint16_t*>(raw16),
                           f.capacity_rows * f.shape.head_dim};
                     });
    guard_and_reject("guarded shared packed",
                     [&](Fixture&, std::span<const std::uint16_t>&,
                         Shared& shared, Selection&, Params&, Work&,
                         std::span<std::uint16_t>&,
                         std::span<std::uint16_t>&) {
                       shared.main_packed = {raw8, shared.main_packed.size()};
                     });
    guard_and_reject("guarded selection",
                     [&](Fixture&, std::span<const std::uint16_t>&, Shared&,
                         Selection& selection, Params&, Work&,
                         std::span<std::uint16_t>&,
                         std::span<std::uint16_t>&) {
                       selection.selected = {rawi32,
                                             selection.selected.size()};
                     });
    guard_and_reject("guarded q norm",
                     [&](Fixture&, std::span<const std::uint16_t>&, Shared&,
                         Selection&, Params& params, Work&,
                         std::span<std::uint16_t>&,
                         std::span<std::uint16_t>&) {
                       params.projection.q_norm_weight = {
                           raw16, params.projection.q_norm_weight.size()};
                     });
    guard_and_reject("guarded sink",
                     [&](Fixture&, std::span<const std::uint16_t>&, Shared&,
                         Selection&, Params& params, Work&,
                         std::span<std::uint16_t>&,
                         std::span<std::uint16_t>&) {
                       params.sink = {raw32, params.sink.size()};
                     });
    guard_and_reject("guarded wq_a codes",
                     [&](Fixture&, std::span<const std::uint16_t>&, Shared&,
                         Selection&, Params& params, Work&,
                         std::span<std::uint16_t>&,
                         std::span<std::uint16_t>&) {
                       params.projection.wq_a.w_codes = {
                           raw8, params.projection.wq_a.w_codes.size()};
                     });
    guard_and_reject("guarded wo_a weight",
                     [&](Fixture&, std::span<const std::uint16_t>&, Shared&,
                         Selection&, Params& params, Work&,
                         std::span<std::uint16_t>&,
                         std::span<std::uint16_t>&) {
                       params.output_projection.wo_a.weight_bf16 = {
                           raw16,
                           params.output_projection.wo_a.weight_bf16.size()};
                     });
    guard_and_reject("guarded work alias",
                     [&](Fixture& f, std::span<const std::uint16_t>&, Shared&,
                         Selection&, Params&, Work& work,
                         std::span<std::uint16_t>&,
                         std::span<std::uint16_t>&) {
                       work.hidden_bf16 = {
                           reinterpret_cast<std::uint16_t*>(
                               const_cast<std::uint16_t*>(raw16)),
                           f.shape.dim};
                     });

    {
      Fixture f(kSmallShape, 3);
      f.reset_destinations();
      f.state.swa_bf16 = {const_cast<std::uint16_t*>(raw16),
                          f.capacity_rows * f.shape.head_dim};
      auto current = f.current_full().first(f.shape.head_dim - 1);
      const Fixture before = f;
      const StateDesc desc = state_desc(f.state);
      rejects_invalid([&] {
        invoke_parts(f.input_span(), f.state, f.p, f.shared(), f.selection(),
                     f.params(), f.workspace(), f.hidden_full(), current,
                     f.shape_value<ShapeValue>());
      });
      require(f.external_equal(before) && f.state_equal(before) &&
                  desc == state_desc(f.state) && f.workspace_equal(before) &&
                  f.output_equal(before) && f.work_tails_intact(),
              "guarded state window was read before capacity rejection");
    }
    {
      Fixture f(kSmallShape, 3);
      f.reset_destinations();
      f.state.next_position = f.p + 1;
      f.state.swa_bf16 = {const_cast<std::uint16_t*>(raw16),
                          f.capacity_rows * f.shape.head_dim};
      const Fixture before = f;
      const StateDesc desc = state_desc(f.state);
      rejects_invalid([&] {
        invoke_parts(f.input_span(), f.state, f.p, f.shared(), f.selection(),
                     f.params(), f.workspace(), f.hidden_full(),
                     f.current_full(), f.shape_value<ShapeValue>());
      });
      require(f.external_equal(before) && f.state_equal(before) &&
                  desc == state_desc(f.state) && f.workspace_equal(before) &&
                  f.output_equal(before) && f.work_tails_intact(),
              "guarded state window was read before position rejection");
    }
  } catch (...) {
    ::munmap(guarded, mapping_bytes);
    throw;
  }
  require(::munmap(guarded, mapping_bytes) == 0, "guarded munmap failed");
}

void range_contract() {
  stage("address and count overflow");
  std::uint64_t valid[8] = {};
  const auto address = reinterpret_cast<std::uintptr_t>(valid);
  detail::check_ratio1_reuse_attention_range(address, 8,
                                             sizeof(std::uint64_t));
  detail::check_ratio1_reuse_attention_range(address, 0, 4);
  rejects_invalid([] {
    detail::check_ratio1_reuse_attention_range(
        std::numeric_limits<std::uintptr_t>::max() - 1, 2, 1);
  });
  rejects_invalid([] {
    detail::check_ratio1_reuse_attention_range(
        std::numeric_limits<std::uintptr_t>::max() / 2,
        std::numeric_limits<std::size_t>::max() / 2, 4);
  });
  rejects_invalid([address] {
    detail::check_ratio1_reuse_attention_range(
        address, std::numeric_limits<std::size_t>::max(),
        sizeof(std::uint16_t));
  });
  rejects_invalid([address] {
    detail::check_ratio1_reuse_attention_range(
        address, std::numeric_limits<std::size_t>::max() / 4 + 1,
        sizeof(std::uint32_t));
  });
  rejects_invalid([address] {
    detail::check_ratio1_reuse_attention_range(address, 1, 0);
  });

  Fixture f(kSmallShape, 3);
  f.reset_destinations();
  const Fixture before = f;
  f.state.swa_bf16 = {f.swa.data(), std::numeric_limits<std::size_t>::max()};
  rejects_invalid([&] { invoke_std(f); });
  require(f.external_equal(before) && f.state_equal(before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.work_tails_intact(),
          "state window address overflow changed caller storage");

  f.rebind_state();
  auto hidden = std::span<std::uint16_t>(
      f.base.hidden_out.data(), std::numeric_limits<std::size_t>::max());
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p, f.shared(), f.selection(),
                 f.params(), f.workspace(), hidden, f.current_full(),
                 f.shape_value<ShapeValue>());
  });
  require(f.external_equal(before) && f.state_equal(before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.work_tails_intact(),
          "formal output address overflow changed caller storage");

  Work work = f.workspace();
  work.candidates_bf16 = {work.candidates_bf16.data(),
                          std::numeric_limits<std::size_t>::max()};
  rejects_invalid([&] {
    invoke_parts(f.input_span(), f.state, f.p, f.shared(), f.selection(),
                 f.params(), work, f.hidden_full(), f.current_full(),
                 f.shape_value<ShapeValue>());
  });
  require(f.external_equal(before) && f.state_equal(before) &&
              f.workspace_equal(before) && f.output_equal(before) &&
              f.work_tails_intact(),
          "workspace address overflow changed caller storage");
}

void make_early_failure(Fixture& f) {
  std::fill(f.base.input.begin(), f.base.input.end(), std::uint16_t{0x7F7Fu});
  std::fill(f.base.base.q_norm_weight.begin(), f.base.base.q_norm_weight.end(),
            std::uint16_t{0x7F7Fu});
  std::fill(f.base.base.kv_norm_weight.begin(), f.base.base.kv_norm_weight.end(),
            std::uint16_t{0x7F7Fu});
  std::fill(f.base.base.wq_a_codes.begin(), f.base.base.wq_a_codes.end(),
            std::uint8_t{0x7E});
  std::fill(f.base.base.wq_a_scales.begin(), f.base.base.wq_a_scales.end(),
            std::uint8_t{0xFE});
  std::fill(f.base.base.wkv_codes.begin(), f.base.base.wkv_codes.end(),
            std::uint8_t{0x7E});
  std::fill(f.base.base.wkv_scales.begin(), f.base.base.wkv_scales.end(),
            std::uint8_t{0xFE});
}

void check_failure_protected(Fixture& f, const Fixture& before,
                             const StateDesc& desc, std::string_view label) {
  require(f.external_equal(before) && f.state_equal(before) &&
              desc == state_desc(f.state) && f.output_equal(before) &&
              f.work_tails_intact(),
          std::string(label) + " changed state, reads or formal outputs");
}

void runtime_contract() {
  stage("actual early failure and retry");
  {
    Fixture failed(kSmallShape, 3);
    failed.reset_destinations();
    const auto saved_input = failed.base.input;
    const auto saved_q_norm = failed.base.base.q_norm_weight;
    const auto saved_kv_norm = failed.base.base.kv_norm_weight;
    const auto saved_wq_a_codes = failed.base.base.wq_a_codes;
    const auto saved_wq_a_scales = failed.base.base.wq_a_scales;
    const auto saved_wkv_codes = failed.base.base.wkv_codes;
    const auto saved_wkv_scales = failed.base.base.wkv_scales;
    make_early_failure(failed);
    const Fixture before = failed;
    const StateDesc desc = state_desc(failed.state);
    try {
      rejects_invalid([&] { invoke_std(failed); });
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string("early failure: ") + error.what());
    }
    check_failure_protected(failed, before, desc, "early failure");
    require(!failed.workspace_equal(before),
            "early failure never evaluated the workspace");

    std::copy(saved_input.begin(), saved_input.end(),
              failed.base.input.begin());
    std::copy(saved_q_norm.begin(), saved_q_norm.end(),
              failed.base.base.q_norm_weight.begin());
    std::copy(saved_kv_norm.begin(), saved_kv_norm.end(),
              failed.base.base.kv_norm_weight.begin());
    std::copy(saved_wq_a_codes.begin(), saved_wq_a_codes.end(),
              failed.base.base.wq_a_codes.begin());
    std::copy(saved_wq_a_scales.begin(), saved_wq_a_scales.end(),
              failed.base.base.wq_a_scales.begin());
    std::copy(saved_wkv_codes.begin(), saved_wkv_codes.end(),
              failed.base.base.wkv_codes.begin());
    std::copy(saved_wkv_scales.begin(), saved_wkv_scales.end(),
              failed.base.base.wkv_scales.begin());
    Fixture expected(kSmallShape, 3);
    expected.reset_destinations();
    invoke_std(expected);
    invoke_std(failed);
    require(failed.full_equal(expected),
            "retry after early failure differs from the no-failure path");
  }

  stage("real late wo_a failure and retry");
  {
    Fixture failed(kSmallShape, 3);
    failed.reset_destinations();
    const auto saved_wo_a = failed.base.base.wo_a_weight;
    failed.late_overflow();
    const Fixture before = failed;
    const StateDesc desc = state_desc(failed.state);
    try {
      rejects_invalid([&] { invoke_std(failed); });
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string("late failure: ") + error.what());
    }
    check_failure_protected(failed, before, desc, "late failure");
    Work work = failed.workspace();
    require(prefix_written(
                std::vector<std::uint32_t>(
                    work.output_projection.wo_a.accumulator_bits.begin(),
                    work.output_projection.wo_a.accumulator_bits.end()),
                failed.base.middle, rt::kFill32),
            "late failure did not start the wo_a accumulator stage");

    std::copy(saved_wo_a.begin(), saved_wo_a.end(),
              failed.base.base.wo_a_weight.begin());
    Fixture expected(kSmallShape, 3);
    expected.reset_destinations();
    invoke_std(expected);
    invoke_std(failed);
    require(failed.full_equal(expected),
            "retry after late failure differs from the no-failure path");
  }
}

void prepare_environment(Fixture& f) {
  std::fill(f.base.input.begin(), f.base.input.end(), std::uint16_t{0x3F80u});
  std::fill(f.base.base.q_norm_weight.begin(), f.base.base.q_norm_weight.end(),
            std::uint16_t{0x3F80u});
  std::fill(f.base.base.kv_norm_weight.begin(), f.base.base.kv_norm_weight.end(),
            std::uint16_t{0x3F80u});
}

void environment_contract() {
  stage("eight MXCSR modes: success, rejection, late failure, exhaustion");
  constexpr std::array<unsigned, 8> kModes = {
      0x0000u, 0x2000u, 0x4000u, 0x6000u,
      0x8040u, 0x203Fu, 0x403Fu, 0xE03Fu};
  const compressed_attention_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base_mode = (saved & ~0xE07Fu) | 0x1F80u;

  Fixture base_ordinary(kSmallShape, 3);
  prepare_environment(base_ordinary);
  base_ordinary.reset_destinations();
  with_csr(base_mode, [&] { invoke_std(base_ordinary); });

  for (const unsigned mode : kModes) {
    const unsigned setting = base_mode | mode;
    std::cout << "P0063 environment: mxcsr=" << std::hex << setting << std::dec
              << '\n' << std::flush;

    Fixture ordinary(kSmallShape, 3);
    prepare_environment(ordinary);
    ordinary.reset_destinations();
    with_csr(setting, [&] { invoke_std(ordinary); });
    require(ordinary.full_equal(base_ordinary),
            "ordinary success depends on the floating-point environment");

    Fixture invalid(kSmallShape, 3);
    prepare_environment(invalid);
    invalid.reset_destinations();
    {
      const Fixture before = invalid;
      with_csr(setting, [&] {
        auto current = invalid.current_full().first(invalid.shape.head_dim - 1);
        rejects_invalid([&] {
          invoke_parts(invalid.input_span(), invalid.state, invalid.p,
                       invalid.shared(), invalid.selection(), invalid.params(),
                       invalid.workspace(), invalid.hidden_full(), current,
                       invalid.shape_value<ShapeValue>());
        });
      });
      require(invalid.external_equal(before) && invalid.state_equal(before) &&
                  invalid.workspace_equal(before) &&
                  invalid.output_equal(before) && invalid.work_tails_intact(),
              "rejection changed storage under an environment mode");
    }

    Fixture late(kSmallShape, 3);
    prepare_environment(late);
    late.reset_destinations();
    late.late_overflow();
    {
      const Fixture before = late;
      const StateDesc desc = state_desc(late.state);
      with_csr(setting, [&] { rejects_invalid([&] { invoke_std(late); }); });
      check_failure_protected(late, before, desc, "late environment");
    }

    Fixture exhausted(kSmallShape, 3);
    prepare_environment(exhausted);
    exhausted.reset_destinations();
    {
      const Fixture before = exhausted;
      const StateDesc desc = state_desc(exhausted.state);
      with_csr(setting,
               [&] { rejects_runtime([&] { invoke_std(exhausted, 1); }); });
      check_failure_protected(exhausted, before, desc, "exhaustion environment");
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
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
}

void* stack_probe(void* argument) {
  auto* result = static_cast<std::string*>(argument);
  try {
    Fixture ordinary(kSmallShape, 3);
    ordinary.reset_destinations();
    invoke_std(ordinary);
    Fixture empty(kSmallShape, 0);
    empty.reset_destinations();
    invoke_std(empty);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void certification_contract() {
  stage("allocation freedom and bounded stack for the new entry");
  allocation_positive_controls();
  Fixture ordinary(kSmallShape, 3);
  ordinary.reset_destinations();
  without_allocations([&] { invoke_std(ordinary); });
  Fixture empty(kSmallShape, 0);
  empty.reset_destinations();
  without_allocations([&] { invoke_std(empty); });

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

  stage("budget exhaustion, protected storage and retry");
  Fixture exhausted(kSmallShape, 3);
  exhausted.reset_destinations();
  const Fixture before = exhausted;
  const StateDesc desc = state_desc(exhausted.state);
  try {
    rejects_runtime([&] { invoke_std(exhausted, 1); });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("exhaustion: ") + error.what());
  }
  check_failure_protected(exhausted, before, desc, "exhaustion");
  Fixture expected(kSmallShape, 3);
  expected.reset_destinations();
  invoke_std(expected);
  invoke_std(exhausted);
  require(exhausted.full_equal(expected),
          "retry after exhaustion differs from the no-failure path");
  for (const unsigned budget : {0u, 12289u})
    rejected_budget("invalid certification budget", budget);
}

void capacity_stage() {
  stage("capacity");
  capacity_contract();
}

void metadata_stage() {
  stage("metadata");
  metadata_contract();
}

void content_stage() {
  stage("content");
  content_contract();
}

void alias_stage() {
  stage("alias");
  alias_contract();
}

void preflight_stage() {
  stage("preflight");
  preflight_contract();
}

void range_stage() {
  stage("range");
  range_contract();
}

void runtime_stage() {
  stage("runtime");
  runtime_contract();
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
  } else if (argc == 3 && std::string_view(argv[1]) == "--suite") {
    suite = argv[2];
  } else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite=")) {
    suite = std::string_view(argv[1]).substr(8);
  } else {
    std::cerr << "ratio1_reuse_attention_runtime_contract: expected --suite "
                 "{contract|environment|certification} [--from-stage <name>]\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment" &&
      suite != "certification") {
    std::cerr << "ratio1_reuse_attention_runtime_contract: unknown or empty "
                 "suite\n";
    return 2;
  }
  const std::array<std::pair<std::string_view, void (*)()>, 12> stages = {{
      {"success-empty", success_empty_contract},
      {"success-parity", success_parity_contract},
      {"success-second-shape", success_second_shape_contract},
      {"success-chain", success_chain_contract},
      {"success-window", success_window_contract},
      {"capacity", capacity_stage},
      {"metadata", metadata_stage},
      {"content", content_stage},
      {"alias", alias_stage},
      {"preflight", preflight_stage},
      {"range", range_stage},
      {"runtime", runtime_stage}}};
  const auto first = std::find_if(
      stages.begin(), stages.end(), [&](const auto& entry) {
        return entry.first == first_stage;
      });
  if (has_first_stage && (suite != "contract" || first == stages.end())) {
    std::cerr << "ratio1_reuse_attention_runtime_contract: invalid "
                 "--from-stage for this suite\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      const auto begin = has_first_stage ? first : stages.begin();
      for (auto entry = begin; entry != stages.end(); ++entry)
        entry->second();
    } else if (suite == "environment") {
      environment_contract();
    } else {
      certification_contract();
    }
    require(g_checks > 0, "suite executed no check");
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0063 reuse runtime " << suite << ": " << error.what()
              << '\n';
    return 1;
  }
  std::cout << "P0063 reuse runtime " << suite << " suite passed (" << g_checks
            << " checks)\n";
  return 0;
}
