// P0059 Reindex main-attention metadata, storage, failure, pool-domain, resource
// and environment contract suite. The private 32/32/2/64 shape performs real
// arithmetic; the public model shape is covered by the public consumer. Two
// synthetic pool cases exercise the new read domain: a non-contiguous cropped
// pool at N>=16385 with a partial latest block and guarded pool-external
// payloads, and a pool whose rows 0..511 are provably unselected so their main
// packed pages can be guarded while every pooled main scale and index row is
// still validated.

#include "reindex_attention_detail.h"
#include "reindex_attention_production_fixture.h"

#include "df/attn/reindex_attention.h"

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
#include <utility>
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;
using reindex_attention_test::Arena;
using reindex_attention_test::Geometry;
using reindex_attention_test::Inputs;
using reindex_attention_test::SharedReadonly;
using reindex_attention_test::Shape;
using reindex_attention_test::kFill16;
using reindex_attention_test::kFill32;
using reindex_attention_test::kFill8;
using reindex_attention_test::kFillI32;
using reindex_attention_test::kPad;
using reindex_attention_test::kRope;
using ReindexTrace = detail::ReindexAttentionTrace;
using ReindexDetailShape = detail::ReindexAttentionShape;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

struct TestFailure : std::logic_error {
  using std::logic_error::logic_error;
};

void require(bool condition, std::string_view message) {
  if (!condition) throw TestFailure(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0059 contract: " << name << '\n' << std::flush;
}

template <class Call>
void rejects_invalid(Call call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  } catch (const TestFailure&) {
    throw;
  } catch (const std::exception& error) {
    throw TestFailure(std::string("expected invalid_argument: ") +
                      error.what());
  }
  throw TestFailure("expected std::invalid_argument");
}

template <class Call>
void rejects_runtime(Call call) {
  try {
    call();
  } catch (const std::overflow_error& error) {
    throw TestFailure(std::string("expected runtime_error, got overflow_error: ") +
                      error.what());
  } catch (const std::invalid_argument& error) {
    throw TestFailure(std::string("expected runtime_error, got "
                                  "invalid_argument: ") +
                      error.what());
  } catch (const TestFailure&) {
    throw;
  } catch (const std::runtime_error&) {
    return;
  } catch (const std::exception& error) {
    throw TestFailure(std::string("expected runtime_error, got exception: ") +
                      error.what());
  }
  throw TestFailure("expected std::runtime_error");
}

template <class Call>
void rejects_overflow(Call call) {
  try {
    call();
  } catch (const std::overflow_error&) {
    return;
  } catch (const TestFailure&) {
    throw;
  } catch (const std::exception& error) {
    throw TestFailure(std::string("expected overflow_error: ") + error.what());
  }
  throw TestFailure("expected std::overflow_error");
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
          "successful reindex consumption allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned previous = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
  } catch (...) {
    _mm_setcsr(previous);
    throw;
  }
  require(_mm_getcsr() == setting, "one reindex call changed MXCSR");
  _mm_setcsr(previous);
}

template <class T>
bool prefix_written(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

struct Parts {
  std::span<const std::uint16_t> input;
  attn::ReindexAttentionHistory history;
  attn::CandidatePool pool;
  attn::ReindexAttentionParams params;
  attn::ReindexAttentionWorkspace work;
  attn::ReindexAttentionBuffers out;
  ReindexTrace trace;
  ReindexDetailShape shape;
  std::uint32_t position = 0;
};

Parts make_parts(Inputs& inputs, Arena& arena) {
  Parts parts;
  parts.input = inputs.input_span();
  parts.history = inputs.history();
  parts.pool = inputs.pool();
  parts.params = inputs.params();
  parts.work = arena.workspace();
  parts.out = arena.buffers();
  parts.trace = arena.trace<ReindexTrace>();
  parts.shape = inputs.shape_value<ReindexDetailShape>();
  parts.position = inputs.position;
  return parts;
}

attn::ReindexAttentionResult invoke(Parts& parts, bool observed,
                                    unsigned budget = 12288) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before,
            "one reindex attention call changed MXCSR");
  };
  try {
    attn::ReindexAttentionResult result = detail::evaluate_reindex_attention(
        parts.input, parts.position, parts.history, parts.pool, parts.params,
        parts.work, parts.out, observed ? &parts.trace : nullptr, parts.shape,
        budget);
    unchanged();
    return result;
  } catch (...) {
    unchanged();
    throw;
  }
}

void check_indices(const Arena& arena, std::uint32_t position) {
  const std::size_t window = attn::kReindexAttentionWindow;
  const std::size_t local_slots = position == 0 ? 1 : window;
  const std::size_t local = arena.geo.source_rows;
  const std::size_t selected = arena.geo.selected_rows;
  require(arena.geo.slots == local_slots + selected,
          "slot count is not S_w + M");
  require(local <= local_slots, "local source exceeds the local slot window");
  const std::size_t prelude = local_slots - local;
  for (std::size_t index = 0; index < prelude; ++index)
    require(arena.indices[index] == -1,
            "local prelude slot was not left invalid");
  for (std::size_t index = 0; index < local; ++index)
    require(arena.indices[prelude + index] ==
                static_cast<std::int32_t>(index),
            "local slot mapping is wrong");
  for (std::size_t index = 0; index < selected; ++index)
    require(arena.indices[local_slots + index] ==
                static_cast<std::int32_t>(local + index),
            "global slot is not mapped to n+t");
}

void check_result(const Parts& parts, const Arena& arena,
                  const attn::ReindexAttentionResult& result) {
  require(result.hidden_bf16.data() == parts.out.hidden_bf16.data() &&
              result.hidden_bf16.size() == parts.shape.d,
          "hidden descriptor does not borrow the formal prefix");
  require(result.current_kv_bf16.data() == parts.out.current_kv_bf16.data() &&
              result.current_kv_bf16.size() == parts.shape.head_dim,
          "current KV descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() == parts.out.selected.data() &&
              result.selection.selected.size() == arena.geo.selected_rows,
          "selected descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() != parts.work.selected.data(),
          "the selection descriptor points into the workspace");
  require(result.selection.position == parts.position,
          "selection position is unexpected");
  require(result.selection.visible_rows == arena.geo.rows,
          "selection visible rows do not equal N");

  const std::vector<std::int32_t> slots =
      reindex_attention_test::expand_blocks(arena.blocks, arena.geo.rows);
  require(slots.size() == arena.geo.pool_slots,
          "fixture pool expansion does not match U");
  for (std::size_t index = 0; index < arena.geo.selected_rows; ++index) {
    const std::int32_t slot = result.selection.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < arena.geo.rows,
            "selected slot is outside visible rows");
    require(std::binary_search(slots.begin(), slots.end(), slot),
            "selected slot is outside the explicit pool");
    require(index == 0 || slot > result.selection.selected[index - 1],
            "selected slots are not strictly ascending");
  }
  const auto out_matches = [](auto output, auto staged, std::size_t used) {
    return std::equal(output.begin(),
                      output.begin() + static_cast<std::ptrdiff_t>(used),
                      staged.begin());
  };
  require(out_matches(parts.out.hidden_bf16, parts.work.hidden_bf16,
                      parts.shape.d) &&
              out_matches(parts.out.current_kv_bf16,
                          parts.work.current_kv_bf16, parts.shape.head_dim) &&
              out_matches(parts.out.selected, parts.work.selected,
                          arena.geo.selected_rows),
          "a formal output prefix differs from its same-call staging");
}

void check_trace(const Parts& parts, bool observed, const Arena& arena) {
  if (!observed) {
    require(arena.observation_fill(), "ordinary call wrote an observation");
    return;
  }
  const std::size_t candidates =
      arena.geo.candidate_rows * parts.shape.head_dim;
  require(reindex_attention_test::prefix_equal(
              arena.t_qr_bf16, arena.qr_bf16, parts.shape.q_rank) &&
              reindex_attention_test::prefix_equal(
                  arena.t_rotated_q_bf16, arena.rotated_q_bf16,
                  arena.geo.q_count) &&
              reindex_attention_test::prefix_equal(
                  arena.t_candidates_bf16, arena.candidates_bf16,
                  candidates) &&
              reindex_attention_test::prefix_equal(
                  arena.t_indices, arena.indices, arena.geo.slots) &&
              reindex_attention_test::prefix_equal(
                  arena.t_attention_bf16, arena.attention_bf16,
                  arena.geo.q_count) &&
              reindex_attention_test::prefix_equal(
                  arena.t_inverse_bf16, arena.inverse_bf16,
                  arena.geo.q_count),
          "trace seams differ from the same-call workspace");
  require(reindex_attention_test::any_not_fill(
              arena.t_qr_bf16, parts.shape.q_rank, kFill16) &&
              reindex_attention_test::any_not_fill(
                  arena.t_rotated_q_bf16, arena.geo.q_count, kFill16) &&
              reindex_attention_test::any_not_fill(
                  arena.t_candidates_bf16, candidates, kFill16) &&
              reindex_attention_test::any_not_fill(
                  arena.t_indices, arena.geo.slots, kFillI32) &&
              reindex_attention_test::any_not_fill(
                  arena.t_attention_bf16, arena.geo.q_count, kFill16) &&
              reindex_attention_test::any_not_fill(
                  arena.t_inverse_bf16, arena.geo.q_count, kFill16),
          "traced call left an observation untouched");
}

void check_success_storage(const Arena& arena) {
  const std::size_t selected = arena.geo.selected_rows;
  const std::size_t pool = arena.geo.pool_slots;
  const std::vector<std::int32_t> slots =
      reindex_attention_test::expand_blocks(arena.blocks, arena.geo.rows);
  require(reindex_attention_test::prefix_equal(
              arena.index_pool_slots, slots, pool),
          "workspace global-slot map differs from the explicit pool");
  require(reindex_attention_test::prefix_equal(
              arena.index_selected, arena.work_selected, selected),
          "top-level staged selection differs from the retrieval selection");
  require(reindex_attention_test::prefix_equal(
              arena.work_selected, arena.selected_out, selected),
          "formal selected prefix differs from the same-call staging");
  require(reindex_attention_test::any_not_fill(
              arena.index_pool_slots, pool, kFillI32) &&
              reindex_attention_test::any_not_fill(
                  arena.index_pool_score, pool, kFill16) &&
              reindex_attention_test::any_not_fill(
                  arena.index_selected, selected, kFillI32) &&
              reindex_attention_test::any_not_fill(
                  arena.work_selected, selected, kFillI32) &&
              reindex_attention_test::any_not_fill(
                  arena.selected_out, selected, kFillI32),
          "a pool or selection staging prefix was left untouched");
}

void success_pair(std::uint32_t position, Shape shape = Shape{}) {
  Inputs ordinary_input(shape, position);
  Inputs traced_input(shape, position);
  Arena ordinary(ordinary_input);
  Arena traced(traced_input);
  ordinary.reset();
  traced.reset();
  const Inputs ordinary_before = ordinary_input;
  const Inputs traced_before = traced_input;

  Parts ordinary_parts = make_parts(ordinary_input, ordinary);
  Parts traced_parts = make_parts(traced_input, traced);
  const attn::ReindexAttentionResult ordinary_result =
      invoke(ordinary_parts, false);
  const attn::ReindexAttentionResult traced_result =
      invoke(traced_parts, true);

  check_result(ordinary_parts, ordinary, ordinary_result);
  check_result(traced_parts, traced, traced_result);
  check_trace(ordinary_parts, false, ordinary);
  check_trace(traced_parts, true, traced);
  check_indices(ordinary, position);
  check_indices(traced, position);
  check_success_storage(ordinary);
  check_success_storage(traced);

  require(ordinary_input.readonly_equal(ordinary_before) &&
              traced_input.readonly_equal(traced_before),
          "successful call changed read-only material");
  require(ordinary.workspace_equal(traced) && ordinary.output_equal(traced),
          "ordinary and traced calls disagree");
  require(ordinary.tails_intact() && traced.tails_intact(),
          "successful call changed an unused tail");
}

void success_contract() {
  stage("success positions and seams");
  for (const std::uint32_t position : {0u, 7u, 128u, 131u, 1024u, 16384u})
    success_pair(position);

  stage("second private shape");
  success_pair(7, Shape{32, 32, 2, 96, 2, 32, 2, 96});

  stage("all-zero material");
  {
    Inputs inputs;
    inputs.zero_material();
    Arena arena(inputs);
    arena.reset();
    const Inputs before = inputs;
    Parts parts = make_parts(inputs, arena);
    const attn::ReindexAttentionResult result = invoke(parts, true);
    check_result(parts, arena, result);
    check_trace(parts, true, arena);
    check_indices(arena, inputs.position);
    check_success_storage(arena);
    require(inputs.readonly_equal(before),
            "zero-material call changed read-only material");
    require(arena.tails_intact(), "zero-material call changed a tail");
  }

  stage("exact-capacity descriptors");
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.out = arena.buffers_exact();
    parts.trace = arena.trace_exact<ReindexTrace>();
    const attn::ReindexAttentionResult result = invoke(parts, true);
    check_result(parts, arena, result);
    check_trace(parts, true, arena);
    check_success_storage(arena);
    require(arena.tails_intact(),
            "exact-capacity call changed a physical tail");
  }

  stage("by-value private trace entry");
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    const Inputs before = inputs;
    Parts parts = make_parts(inputs, arena);
    const attn::ReindexAttentionResult result =
        detail::trace_reindex_attention(
            parts.input, parts.position, parts.history, parts.pool,
            parts.params, parts.work, parts.out, parts.trace, parts.shape);
    check_result(parts, arena, result);
    check_trace(parts, true, arena);
    check_success_storage(arena);
    require(inputs.readonly_equal(before),
            "by-value trace call changed read-only material");
    require(arena.tails_intact(), "by-value trace call changed a tail");
  }

  stage("shared read-only success and retry");
  {
    SharedReadonly shared(Shape{}, 7);
    const auto storage_before = shared.storage;
    const auto sink_before = shared.sink_storage;
    const auto blocks_before = shared.blocks;
    Inputs geometry;
    Arena arena(geometry);
    arena.reset();
    Parts parts = make_parts(geometry, arena);
    parts.input = shared.input_span();
    parts.history = shared.history();
    parts.pool = shared.pool();
    parts.params = shared.params();
    const attn::ReindexAttentionResult first = invoke(parts, true);
    check_result(parts, arena, first);
    check_trace(parts, true, arena);
    check_success_storage(arena);
    const std::vector<std::uint16_t> first_hidden(first.hidden_bf16.begin(),
                                                  first.hidden_bf16.end());
    const std::vector<std::uint16_t> first_current(
        first.current_kv_bf16.begin(), first.current_kv_bf16.end());
    const std::vector<std::int32_t> first_selected(
        first.selection.selected.begin(), first.selection.selected.end());

    arena.reset();
    std::fill_n(parts.out.hidden_bf16.begin(), parts.shape.d,
                std::uint16_t{0x5A5A});
    std::fill_n(parts.out.current_kv_bf16.begin(), parts.shape.head_dim,
                std::uint16_t{0x5A5A});
    std::fill_n(parts.out.selected.begin(), arena.geo.selected_rows,
                std::int32_t{-12345});
    const attn::ReindexAttentionResult repeated = invoke(parts, true);
    check_result(parts, arena, repeated);
    check_trace(parts, true, arena);
    check_success_storage(arena);
    require(std::equal(first_hidden.begin(), first_hidden.end(),
                       repeated.hidden_bf16.begin()) &&
                std::equal(first_current.begin(), first_current.end(),
                           repeated.current_kv_bf16.begin()) &&
                std::equal(first_selected.begin(), first_selected.end(),
                           repeated.selection.selected.begin()),
            "shared material results depend on formal buffer initial values");
    require(arena.tails_intact(), "shared material call changed a tail");
    require(shared.storage == storage_before &&
                shared.sink_storage == sink_before &&
                shared.blocks == blocks_before,
            "shared read-only descriptors were changed");
  }
}

template <class Mutate>
void rejected_with(std::string_view label, bool observed, Mutate mutate) {
  Inputs inputs;
  Arena arena(inputs);
  inputs.reset();
  arena.reset();
  Parts parts = make_parts(inputs, arena);
  mutate(inputs, arena, parts);
  const Inputs input_before = inputs;
  const Arena arena_before = arena;
  try {
    rejects_invalid([&] { invoke(parts, observed); });
  } catch (const std::exception& error) {
    throw TestFailure(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(input_before),
          std::string(label) + " changed read-only material");
  require(arena.full_equal(arena_before),
          std::string(label) + " changed caller storage before evaluation");
}

template <class Mutate>
void rejected_at(std::uint32_t position, std::string_view label,
                 bool observed, Mutate mutate) {
  Inputs inputs(Shape{}, position);
  Arena arena(inputs);
  inputs.reset();
  arena.reset();
  Parts parts = make_parts(inputs, arena);
  mutate(inputs, arena, parts);
  const Inputs input_before = inputs;
  const Arena arena_before = arena;
  try {
    rejects_invalid([&] { invoke(parts, observed); });
  } catch (const std::exception& error) {
    throw TestFailure(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(input_before),
          std::string(label) + " changed read-only material");
  require(arena.full_equal(arena_before),
          std::string(label) + " changed caller storage before evaluation");
}

template <class Mutate>
void rejected_custom(std::uint32_t position, std::vector<std::int32_t> blocks,
                     std::string_view label, bool observed, Mutate mutate) {
  Inputs inputs(Shape{}, position, std::move(blocks));
  Arena arena(inputs);
  inputs.reset();
  arena.reset();
  Parts parts = make_parts(inputs, arena);
  mutate(inputs, arena, parts);
  const Inputs input_before = inputs;
  const Arena arena_before = arena;
  try {
    rejects_invalid([&] { invoke(parts, observed); });
  } catch (const std::exception& error) {
    throw TestFailure(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(input_before),
          std::string(label) + " changed read-only material");
  require(arena.full_equal(arena_before),
          std::string(label) + " changed caller storage before evaluation");
}

template <class Mutate>
void rejected_overflow_with(std::string_view label, bool observed,
                            Mutate mutate) {
  Inputs inputs;
  Arena arena(inputs);
  inputs.reset();
  arena.reset();
  Parts parts = make_parts(inputs, arena);
  mutate(inputs, arena, parts);
  const Inputs input_before = inputs;
  const Arena arena_before = arena;
  try {
    rejects_overflow([&] { invoke(parts, observed); });
  } catch (const std::exception& error) {
    throw TestFailure(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(input_before),
          std::string(label) + " changed read-only material");
  require(arena.full_equal(arena_before),
          std::string(label) + " changed caller storage before evaluation");
}

void rejected_budget(std::string_view label, bool observed, unsigned budget) {
  Inputs inputs;
  Arena arena(inputs);
  inputs.reset();
  arena.reset();
  Parts parts = make_parts(inputs, arena);
  const Inputs input_before = inputs;
  const Arena arena_before = arena;
  try {
    rejects_invalid([&] { invoke(parts, observed, budget); });
  } catch (const std::exception& error) {
    throw TestFailure(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(input_before) &&
              arena.full_equal(arena_before),
          std::string(label) + " changed caller storage");
}

void metadata_contract() {
  stage("exact read-only lengths");
  for (const bool observed : {false, true}) {
    for (const int mode : {0, 1}) {
      rejected_with("short input", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.input = parts.input.first(
                          mode == 0 ? 0 : parts.input.size() - 1);
                    });
      rejected_with("short local history", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.history.swa_bf16 = parts.history.swa_bf16.first(
                          mode == 0 ? 0 : parts.history.swa_bf16.size() - 1);
                    });
      rejected_with("short main packed", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.history.main_packed =
                          parts.history.main_packed.first(
                              mode == 0
                                  ? 0
                                  : parts.history.main_packed.size() - 1);
                    });
      rejected_with("short main scales", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.history.main_scales =
                          parts.history.main_scales.first(
                              mode == 0
                                  ? 0
                                  : parts.history.main_scales.size() - 1);
                    });
      rejected_with("short index packed", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.history.index.packed =
                          parts.history.index.packed.first(
                              mode == 0
                                  ? 0
                                  : parts.history.index.packed.size() - 1);
                    });
      rejected_with("short index scales", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.history.index.scales =
                          parts.history.index.scales.first(
                              mode == 0
                                  ? 0
                                  : parts.history.index.scales.size() - 1);
                    });
      rejected_with("short q norm", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.params.projection.q_norm_weight =
                          parts.params.projection.q_norm_weight.first(
                              mode == 0
                                  ? 0
                                  : parts.params.projection.q_norm_weight.size() -
                                        1);
                    });
      rejected_with("short kv norm", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.params.projection.kv_norm_weight =
                          parts.params.projection.kv_norm_weight.first(
                              mode == 0
                                  ? 0
                                  : parts.params.projection.kv_norm_weight
                                            .size() -
                                        1);
                    });
      rejected_with("short sink", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.params.sink = parts.params.sink.first(
                          mode == 0 ? 0 : parts.params.sink.size() - 1);
                    });
      rejected_with("short index weights projection", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.params.indexer.weights_proj_bf16 =
                          parts.params.indexer.weights_proj_bf16.first(
                              mode == 0
                                  ? 0
                                  : parts.params.indexer.weights_proj_bf16
                                            .size() -
                                        1);
                    });
      rejected_with("short wo_a weight", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.params.output_projection.wo_a.weight_bf16 =
                          parts.params.output_projection.wo_a.weight_bf16.first(
                              mode == 0
                                  ? 0
                                  : parts.params.output_projection.wo_a
                                            .weight_bf16.size() -
                                        1);
                    });
    }
    rejected_with("long input", observed, [](Inputs& inputs, Arena&, Parts& parts) {
      inputs.input.push_back(0);
      parts.input = {inputs.input.data(), inputs.input.size()};
    });
    rejected_with("long local history", observed,
                  [](Inputs& inputs, Arena&, Parts& parts) {
                    inputs.swa.push_back(0);
                    parts.history.swa_bf16 = {inputs.swa.data(),
                                              inputs.swa.size()};
                  });
    rejected_with("long main packed", observed,
                  [](Inputs& inputs, Arena&, Parts& parts) {
                    inputs.main_packed.push_back(0);
                    parts.history.main_packed = {inputs.main_packed.data(),
                                                 inputs.main_packed.size()};
                  });
    rejected_with("long main scales", observed,
                  [](Inputs& inputs, Arena&, Parts& parts) {
                    inputs.main_scales.push_back(0);
                    parts.history.main_scales = {inputs.main_scales.data(),
                                                 inputs.main_scales.size()};
                  });
    rejected_with("long index packed", observed,
                  [](Inputs& inputs, Arena&, Parts& parts) {
                    inputs.index_packed.push_back(0);
                    parts.history.index.packed = {inputs.index_packed.data(),
                                                  inputs.index_packed.size()};
                  });
    rejected_with("long index scales", observed,
                  [](Inputs& inputs, Arena&, Parts& parts) {
                    inputs.index_scales.push_back(0);
                    parts.history.index.scales = {inputs.index_scales.data(),
                                                  inputs.index_scales.size()};
                  });
  }

  stage("pool metadata and structure");
  for (const bool observed : {false, true}) {
    rejected_at(1023, "pool position", observed,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.pool.position += 1;
                });
    rejected_at(1023, "pool visible rows", observed,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.pool.visible_rows -= 1;
                });
    rejected_at(1023, "short pool blocks", observed,
                [](Inputs& inputs, Arena&, Parts& parts) {
                  inputs.blocks.pop_back();
                  parts.pool = {parts.pool.position, parts.pool.visible_rows,
                                inputs.blocks};
                });
    rejected_at(1023, "long pool blocks", observed,
                [](Inputs& inputs, Arena&, Parts& parts) {
                  inputs.blocks.push_back(inputs.blocks.back() + 1);
                  parts.pool = {parts.pool.position, parts.pool.visible_rows,
                                inputs.blocks};
                });
    rejected_at(1023, "unordered pool blocks", observed,
                [](Inputs& inputs, Arena&, Parts& parts) {
                  std::swap(inputs.blocks[0], inputs.blocks[1]);
                  parts.pool = {parts.pool.position, parts.pool.visible_rows,
                                inputs.blocks};
                });
    rejected_at(1023, "duplicate pool block", observed,
                [](Inputs& inputs, Arena&, Parts& parts) {
                  inputs.blocks[1] = inputs.blocks[0];
                  parts.pool = {parts.pool.position, parts.pool.visible_rows,
                                inputs.blocks};
                });
    rejected_at(1023, "negative pool block", observed,
                [](Inputs& inputs, Arena&, Parts& parts) {
                  inputs.blocks[0] = -1;
                  parts.pool = {parts.pool.position, parts.pool.visible_rows,
                                inputs.blocks};
                });
    rejected_at(1023, "pool block outside grid", observed,
                [](Inputs& inputs, Arena&, Parts& parts) {
                  inputs.blocks.back() =
                      static_cast<std::int32_t>(inputs.geo.block_count);
                  parts.pool = {parts.pool.position, parts.pool.visible_rows,
                                inputs.blocks};
                });
  }

  {
    const std::uint32_t position = 16392;
    std::vector<std::int32_t> blocks(2048);
    std::iota(blocks.begin(), blocks.end(), std::int32_t{0});
    for (const bool observed : {false, true})
      rejected_custom(position, blocks, "pool without latest block", observed,
                      [](Inputs&, Arena&, Parts&) {});
  }

  stage("parameter metadata");
  for (const bool observed : {false, true}) {
    rejected_with("wq_a rows", observed, [](Inputs&, Arena&, Parts& parts) {
      parts.params.projection.wq_a.n -= 32;
    });
    rejected_with("wq_a width", observed, [](Inputs&, Arena&, Parts& parts) {
      parts.params.projection.wq_a.k -= 32;
    });
    rejected_with("wq_b rows", observed, [](Inputs&, Arena&, Parts& parts) {
      parts.params.projection.wq_b.n -= 32;
    });
    rejected_with("wq_b width", observed, [](Inputs&, Arena&, Parts& parts) {
      parts.params.projection.wq_b.k -= 32;
    });
    rejected_with("wkv rows", observed, [](Inputs&, Arena&, Parts& parts) {
      parts.params.projection.wkv.n -= 32;
    });
    rejected_with("index wq_b rows", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.params.indexer.wq_b.n -= 32;
                  });
    rejected_with("index wq_b width", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.params.indexer.wq_b.k -= 32;
                  });
    rejected_with("wo_a groups", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.params.output_projection.wo_a.g -= 1;
                  });
    rejected_with("wo_a rows", observed, [](Inputs&, Arena&, Parts& parts) {
      parts.params.output_projection.wo_a.n -= 1;
    });
    rejected_with("wo_a width", observed, [](Inputs&, Arena&, Parts& parts) {
      parts.params.output_projection.wo_a.k -= 32;
    });
    rejected_with("wo_b rows", observed, [](Inputs&, Arena&, Parts& parts) {
      parts.params.output_projection.wo_b.n -= 32;
    });
    rejected_with("wo_b width", observed, [](Inputs&, Arena&, Parts& parts) {
      parts.params.output_projection.wo_b.k -= 32;
    });
  }

  stage("shape and position metadata");
  rejected_with("zero dim", false, [](Inputs&, Arena&, Parts& parts) {
    parts.shape.d = 0;
  });
  rejected_with("zero q_rank", false, [](Inputs&, Arena&, Parts& parts) {
    parts.shape.q_rank = 0;
  });
  rejected_with("zero heads", false, [](Inputs&, Arena&, Parts& parts) {
    parts.shape.heads = 0;
  });
  rejected_with("head below rotary width", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.head_dim = df::core::kRopeDim - 1;
                });
  rejected_with("head misaligned", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.head_dim = df::core::kRopeDim + 1;
                });
  rejected_with("zero groups", false, [](Inputs&, Arena&, Parts& parts) {
    parts.shape.groups = 0;
  });
  rejected_with("groups not dividing width", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.groups = 3;
                });
  rejected_with("zero o_rank", false, [](Inputs&, Arena&, Parts& parts) {
    parts.shape.o_rank = 0;
  });
  rejected_with("zero index heads", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.index_heads = 0;
                });
  rejected_with("zero index width", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.index_head_dim = 0;
                });
  rejected_with("index width misaligned", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.index_head_dim = df::core::kRopeDim + 1;
                });
  rejected_with("position at context", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.position = df::core::kRopeContext;
                });
  rejected_with("position at context traced", true,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.position = df::core::kRopeContext;
                });
  rejected_overflow_with("private index row capacity", false,
                         [](Inputs&, Arena&, Parts& parts) {
                           parts.shape.index_head_dim = 160;
                         });

  stage("workspace capacity for every role");
  for (const bool observed : {false, true}) {
    for (int role = 0; role < reindex_attention_test::kWorkRoleCount; ++role) {
      for (const int mode : {0, 1}) {
        rejected_with("work capacity " + std::to_string(role), observed,
                      [role, mode](Inputs& inputs, Arena&, Parts& parts) {
                        const std::size_t required =
                            reindex_attention_test::work_required(
                                inputs.shape, inputs.geo, role);
                        reindex_attention_test::shrink_work(
                            parts.work, role,
                            mode == 0 ? 0 : required - 1);
                      });
      }
    }
    for (int role = 0; role < reindex_attention_test::kOutRoleCount; ++role) {
      for (const int mode : {0, 1}) {
        rejected_with("out capacity " + std::to_string(role), observed,
                      [role, mode](Inputs& inputs, Arena&, Parts& parts) {
                        const std::size_t required =
                            reindex_attention_test::out_required(
                                inputs.shape, inputs.geo, role);
                        reindex_attention_test::shrink_out(
                            parts.out, role,
                            mode == 0 ? 0 : required - 1);
                      });
      }
    }
    if (observed) {
      for (int role = 0; role < reindex_attention_test::kTraceRoleCount;
           ++role) {
        for (const int mode : {0, 1}) {
          rejected_with("trace capacity " + std::to_string(role), observed,
                        [role, mode](Inputs& inputs, Arena&, Parts& parts) {
                          const std::size_t required =
                              reindex_attention_test::trace_required(
                                  inputs.shape, inputs.geo, role);
                          reindex_attention_test::shrink_trace(
                              parts.trace, role,
                              mode == 0 ? 0 : required - 1);
                        });
        }
      }
    }
  }

  stage("certification budget metadata");
  for (const bool observed : {false, true})
    for (const unsigned budget : {0u, 12289u})
      rejected_budget("invalid certification budget", observed, budget);
}

void content_contract() {
  const auto check = [](std::string_view label, bool observed, auto mutate) {
    Inputs inputs;
    Arena arena(inputs);
    inputs.reset();
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    mutate(inputs);
    const Inputs input_before = inputs;
    const Arena arena_before = arena;
    try {
      rejects_invalid([&] { invoke(parts, observed); });
    } catch (const std::exception& error) {
      throw TestFailure(std::string(label) + ": " + error.what());
    }
    require(inputs.readonly_equal(input_before),
            std::string(label) + " changed read-only material");
    require(arena.full_equal(arena_before),
            std::string(label) + " changed caller storage");
  };

  for (const bool observed : {false, true}) {
    check("input infinity", observed,
          [](Inputs& f) { f.input[0] = 0x7F80u; });
    check("input NaN", observed, [](Inputs& f) { f.input[0] = 0x7FC1u; });
    check("local history NaN", observed,
          [](Inputs& f) { f.swa[0] = 0xFF80u; });
    check("main scale zero", observed,
          [](Inputs& f) { f.main_scales[0] = 0; });
    check("main scale NaN", observed,
          [](Inputs& f) { f.main_scales[0] = 0x7Fu; });
    check("main scale negative", observed,
          [](Inputs& f) { f.main_scales[0] = 0x80u; });
    check("index scale NaN", observed,
          [](Inputs& f) { f.index_scales[0] = 0xFFu; });
    check("index reconstruction infinity", observed, [](Inputs& f) {
      f.index_scales[0] = 0xFEu;
      f.index_packed[0] = 0xFFu;
    });
    check("sink infinity", observed,
          [](Inputs& f) { f.sink[0] = 0x7F800000u; });
    check("sink NaN", observed, [](Inputs& f) { f.sink[0] = 0x7FC00000u; });
    check("q norm NaN", observed,
          [](Inputs& f) { f.q_norm_weight[0] = 0x7F80u; });
    check("kv norm NaN", observed,
          [](Inputs& f) { f.kv_norm_weight[0] = 0x7FC1u; });
    check("wq_a code NaN", observed,
          [](Inputs& f) { f.wq_a_codes[0] = 0x7Fu; });
    check("wq_a scale NaN", observed,
          [](Inputs& f) { f.wq_a_scales[0] = 0xFFu; });
    check("wq_b code NaN", observed,
          [](Inputs& f) { f.wq_b_codes[0] = 0x7Fu; });
    check("wkv code NaN", observed,
          [](Inputs& f) { f.wkv_codes[0] = 0xFFu; });
    check("wo_a weight infinity", observed,
          [](Inputs& f) { f.wo_a_weight[0] = 0x7F80u; });
    check("wo_b scale NaN", observed,
          [](Inputs& f) { f.wo_b_scales[0] = 0xFFu; });
    check("index weights projection NaN", observed,
          [](Inputs& f) { f.index_weights_proj[0] = 0x7F80u; });
  }

  // UE8M0 code 0 is the legal positive scale 2^-127. Zero E2M1 codes keep the
  // reconstructed index rows finite (exact zero) while exercising that domain.
  {
    Inputs inputs;
    inputs.reset();
    std::fill(inputs.index_packed.begin(), inputs.index_packed.end(),
              std::uint8_t{0});
    std::fill(inputs.index_scales.begin(), inputs.index_scales.end(),
              std::uint8_t{0});
    Arena arena(inputs);
    arena.reset();
    const Inputs before = inputs;
    const Arena workspace_before = arena;
    Parts parts = make_parts(inputs, arena);
    const attn::ReindexAttentionResult result = invoke(parts, true);
    check_result(parts, arena, result);
    check_trace(parts, true, arena);
    check_success_storage(arena);
    require(inputs.readonly_equal(before),
            "UE8M0 code-zero success changed read-only material");
    require(!arena.workspace_equal(workspace_before) &&
                arena.tails_intact(),
            "UE8M0 code-zero success did not evaluate or changed a tail");
  }
}

void prepare_positive(Inputs& inputs) {
  std::fill(inputs.input.begin(), inputs.input.end(), std::uint16_t{0x3F80u});
  std::fill(inputs.swa.begin(), inputs.swa.end(), std::uint16_t{0x3F80u});
  std::fill(inputs.q_norm_weight.begin(), inputs.q_norm_weight.end(),
            std::uint16_t{0x3F80u});
  std::fill(inputs.kv_norm_weight.begin(), inputs.kv_norm_weight.end(),
            std::uint16_t{0x3F80u});
  std::fill(inputs.wq_a_codes.begin(), inputs.wq_a_codes.end(),
            std::uint8_t{0x38u});
  std::fill(inputs.wq_a_scales.begin(), inputs.wq_a_scales.end(),
            std::uint8_t{0x7Fu});
  std::fill(inputs.wq_b_codes.begin(), inputs.wq_b_codes.end(),
            std::uint8_t{0x38u});
  std::fill(inputs.wq_b_scales.begin(), inputs.wq_b_scales.end(),
            std::uint8_t{0x7Fu});
  std::fill(inputs.wkv_codes.begin(), inputs.wkv_codes.end(),
            std::uint8_t{0x38u});
  std::fill(inputs.wkv_scales.begin(), inputs.wkv_scales.end(),
            std::uint8_t{0x7Fu});
  std::fill(inputs.index_wq_b_codes.begin(), inputs.index_wq_b_codes.end(),
            std::uint8_t{0x38u});
  std::fill(inputs.index_wq_b_scales.begin(),
            inputs.index_wq_b_scales.end(), std::uint8_t{0x7Fu});
  std::fill(inputs.wo_a_weight.begin(), inputs.wo_a_weight.end(),
            std::uint16_t{0x3F80u});
  std::fill(inputs.wo_b_codes.begin(), inputs.wo_b_codes.end(),
            std::uint8_t{0x38u});
  std::fill(inputs.wo_b_scales.begin(), inputs.wo_b_scales.end(),
            std::uint8_t{0x7Fu});
  std::fill(inputs.index_weights_proj.begin(),
            inputs.index_weights_proj.end(), std::uint16_t{0x3F80u});
  std::fill(inputs.sink.begin(), inputs.sink.end(), std::uint32_t{0});
  std::fill(inputs.main_packed.begin(), inputs.main_packed.end(),
            std::uint8_t{0});
  std::fill(inputs.main_scales.begin(), inputs.main_scales.end(),
            std::uint8_t{0x38u});
  std::fill(inputs.index_scales.begin(), inputs.index_scales.end(),
            std::uint8_t{0x7Fu});
}

// A non-contiguous cropped pool at N=18425: blocks 1024..1279 are omitted,
// blocks 0..1023 and 1280..2303 remain, and the latest block 2303 holds one
// row. Every full main/index span is registered while the four excluded payload
// ranges are page-aligned and PROT_NONE, so any pool-external read faults.
void large_crop_pool_contract() {
  stage("non-contiguous cropped pool, guarded pool-external payloads");
  const Shape shape{32, 32, 1, 64, 1, 32, 1, 64};
  const std::uint32_t position = 18424;
  const std::size_t rows = static_cast<std::size_t>(position) + 1;
  const std::size_t block_count = (rows + 7) / 8;
  const std::size_t limit = attn::kCandidateTopkBlocks;
  const std::size_t latest = (rows - 1) / 8;
  require(rows >= 16385, "large-pool fixture is below N=16385");
  require(block_count == 2304 && limit == 2048 && latest == 2303,
          "large-pool grid metadata is unexpected");
  require(rows - latest * 8 == 1,
          "large-pool latest block is not partially filled");

  std::vector<std::int32_t> blocks;
  blocks.reserve(limit);
  for (std::size_t block = 0; block < block_count; ++block)
    if (block < 1024 || block >= 1280)
      blocks.push_back(static_cast<std::int32_t>(block));
  require(blocks.size() == limit, "large-pool block count is not P");
  require(blocks.back() == static_cast<std::int32_t>(latest),
          "large-pool pool does not end with the latest block");

  Inputs inputs(shape, position, blocks);
  require(inputs.geo.pool_slots == 16377,
          "large-pool expanded slot count is unexpected");
  Arena arena(inputs);
  arena.reset();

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

  const auto map_bytes = [](std::size_t bytes, std::size_t page_bytes) {
    const std::size_t mapping =
        (bytes + page_bytes - 1) / page_bytes * page_bytes;
    void* raw = ::mmap(nullptr, mapping, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED)
      throw TestFailure("large-pool history mmap failed");
    return std::pair<void*, std::size_t>{raw, mapping};
  };

  const auto main_packed_map = map_bytes(main_packed_bytes, page);
  const auto main_scale_map = map_bytes(main_scale_bytes, page);
  const auto index_packed_map = map_bytes(index_packed_bytes, page);
  const auto index_scale_map = map_bytes(index_scale_bytes, page);
  auto* main_packed = static_cast<std::uint8_t*>(main_packed_map.first);
  auto* main_scales = static_cast<std::uint8_t*>(main_scale_map.first);
  auto* index_packed = static_cast<std::uint8_t*>(index_packed_map.first);
  auto* index_scales = static_cast<std::uint8_t*>(index_scale_map.first);
  const auto cleanup = [&] {
    if (main_packed != nullptr) {
      ::mprotect(main_packed + main_packed_begin, main_packed_len,
                 PROT_READ | PROT_WRITE);
      ::munmap(main_packed, main_packed_map.second);
    }
    if (main_scales != nullptr) {
      ::mprotect(main_scales + main_scale_begin, main_scale_len,
                 PROT_READ | PROT_WRITE);
      ::munmap(main_scales, main_scale_map.second);
    }
    if (index_packed != nullptr) {
      ::mprotect(index_packed + index_packed_begin, index_packed_len,
                 PROT_READ | PROT_WRITE);
      ::munmap(index_packed, index_packed_map.second);
    }
    if (index_scales != nullptr) {
      ::mprotect(index_scales + index_scale_begin, index_scale_len,
                 PROT_READ | PROT_WRITE);
      ::munmap(index_scales, index_scale_map.second);
    }
  };

  try {
    std::copy(inputs.main_packed.begin(), inputs.main_packed.end(),
              main_packed);
    std::copy(inputs.main_scales.begin(), inputs.main_scales.end(),
              main_scales);
    std::copy(inputs.index_packed.begin(), inputs.index_packed.end(),
              index_packed);
    std::copy(inputs.index_scales.begin(), inputs.index_scales.end(),
              index_scales);
    require(main_packed_begin % page == 0 && main_packed_len % page == 0 &&
                main_scale_begin % page == 0 && main_scale_len % page == 0 &&
                index_packed_begin % page == 0 && index_packed_len % page == 0 &&
                index_scale_begin % page == 0 && index_scale_len % page == 0,
            "large-pool excluded ranges are not page aligned");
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

    Parts parts = make_parts(inputs, arena);
    parts.history.main_packed = {main_packed, main_packed_bytes};
    parts.history.main_scales = {main_scales, main_scale_bytes};
    parts.history.index.packed = {index_packed, index_packed_bytes};
    parts.history.index.scales = {index_scales, index_scale_bytes};
    const attn::ReindexAttentionResult result = invoke(parts, false);
    check_result(parts, arena, result);
    check_trace(parts, false, arena);
    check_indices(arena, position);
    check_success_storage(arena);
    for (const std::int32_t slot : result.selection.selected)
      require(slot < 1024 * 8 || slot >= 1280 * 8,
              "large-pool selection entered an excluded block");
  } catch (...) {
    cleanup();
    throw;
  }
  cleanup();
}

// Rows 0..511 are assigned zero retrieval score and rows 512..1023 a strictly
// positive score, so the M=512 formal selection is exactly the upper half. The
// first main-packed page (rows 0..15) is then PROT_NONE while every pooled main
// scale and index row remains validated.
void unselected_pool_packed_contract() {
  stage("pool-internal unselected packed is never prescanned");
  const Shape shape{32, 32, 1, 512, 1, 32, 1, 64};
  const std::uint32_t position = 1023;
  Inputs inputs(shape, position);
  prepare_positive(inputs);
  require(inputs.geo.rows == 1024 && inputs.geo.selected_rows == 512 &&
              inputs.geo.pool_slots == 1024,
          "unselected-pool fixture metadata is unexpected");

  const std::array<std::uint8_t, 6> patterns = {0x11u, 0x22u, 0x33u,
                                                0x44u, 0x55u, 0x66u};
  std::uint8_t pattern = 0;
  bool positive = false;
  for (const std::uint8_t candidate : patterns) {
    std::fill(inputs.index_packed.begin(), inputs.index_packed.end(),
              candidate);
    Arena probe_arena(inputs);
    probe_arena.reset();
    Parts probe_parts = make_parts(inputs, probe_arena);
    invoke(probe_parts, false);
    const std::uint16_t score = probe_arena.index_pool_score[0];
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

  std::fill(inputs.index_packed.begin(), inputs.index_packed.end(),
            std::uint8_t{0});
  const std::size_t low_rows = 512;
  std::fill(inputs.index_packed.begin(),
            inputs.index_packed.begin() +
                static_cast<std::ptrdiff_t>(low_rows *
                                           (shape.index_head_dim / 2)),
            std::uint8_t{0});
  std::fill(inputs.index_packed.begin() +
                static_cast<std::ptrdiff_t>(low_rows *
                                           (shape.index_head_dim / 2)),
            inputs.index_packed.end(), high_code);
  std::fill(inputs.index_scales.begin(), inputs.index_scales.end(),
            std::uint8_t{0x7Fu});
  std::fill(inputs.main_packed.begin(), inputs.main_packed.end(),
            std::uint8_t{0});
  std::fill(inputs.main_scales.begin(), inputs.main_scales.end(),
            std::uint8_t{0x38u});

  Arena arena(inputs);
  arena.reset();
  Parts parts = make_parts(inputs, arena);
  const attn::ReindexAttentionResult baseline = invoke(parts, true);
  check_result(parts, arena, baseline);
  check_trace(parts, true, arena);
  check_success_storage(arena);
  require(baseline.selection.selected.size() == 512,
          "unselected-pool baseline did not emit M");
  for (const std::int32_t slot : baseline.selection.selected)
    require(slot >= static_cast<std::int32_t>(low_rows),
            "a zero-score lower-half row entered the formal selection");

  const long page_value = ::sysconf(_SC_PAGESIZE);
  require(page_value > 0, "page size is unavailable");
  const std::size_t page = static_cast<std::size_t>(page_value);
  const std::size_t packed_stride = shape.head_dim / 2;
  const std::size_t packed_bytes = inputs.geo.rows * packed_stride;
  require(page == 16 * packed_stride,
          "guarded packed page is not one 16-row span");
  const std::size_t mapping = (packed_bytes + page - 1) / page * page;
  void* packed_raw =
      ::mmap(nullptr, mapping, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(packed_raw != MAP_FAILED, "guarded packed mmap failed");
  auto* packed = static_cast<std::uint8_t*>(packed_raw);
  try {
    std::copy(inputs.main_packed.begin(), inputs.main_packed.end(), packed);
    require(::mprotect(packed, page, PROT_NONE) == 0,
            "guarded packed mprotect failed");
    Arena guarded_arena(inputs);
    guarded_arena.reset();
    Parts guarded = make_parts(inputs, guarded_arena);
    guarded.history.main_packed = {packed, packed_bytes};
    const attn::ReindexAttentionResult result = invoke(guarded, false);
    check_result(guarded, guarded_arena, result);
    check_trace(guarded, false, guarded_arena);
    check_success_storage(guarded_arena);
    require(std::equal(baseline.selection.selected.begin(),
                       baseline.selection.selected.end(),
                       result.selection.selected.begin()),
            "guarded unselected packed changed the formal selection");
  } catch (...) {
    ::mprotect(packed, page, PROT_READ | PROT_WRITE);
    ::munmap(packed_raw, mapping);
    throw;
  }
  require(::mprotect(packed, page, PROT_READ | PROT_WRITE) == 0,
          "guarded packed mprotect restore failed");
  require(::munmap(packed_raw, mapping) == 0,
          "guarded packed munmap failed");

  stage("pooled but unselected bad scale and index row");
  for (const bool observed : {false, true}) {
    {
      Inputs bad = inputs;
      bad.main_scales[0] = 0;
      Arena bad_arena(bad);
      bad_arena.reset();
      const Inputs before_input = bad;
      const Arena before_arena = bad_arena;
      Parts bad_parts = make_parts(bad, bad_arena);
      rejects_invalid([&] { invoke(bad_parts, observed); });
      require(bad.readonly_equal(before_input) &&
                  bad_arena.full_equal(before_arena),
              "pooled unselected main scale was not rejected before storage");
    }
    {
      Inputs bad = inputs;
      bad.index_scales[0] = 0xFFu;
      Arena bad_arena(bad);
      bad_arena.reset();
      const Inputs before_input = bad;
      const Arena before_arena = bad_arena;
      Parts bad_parts = make_parts(bad, bad_arena);
      rejects_invalid([&] { invoke(bad_parts, observed); });
      require(bad.readonly_equal(before_input) &&
                  bad_arena.full_equal(before_arena),
              "pooled unselected index row was not rejected before storage");
    }
  }
}

void preflight_contract() {
  stage("metadata precedes guarded payload content");
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  const std::size_t page_bytes = static_cast<std::size_t>(page);
  const std::size_t mapping_bytes = 4 * page_bytes;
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
        Inputs inputs;
        Arena arena(inputs);
        inputs.reset();
        arena.reset();
        Parts parts = make_parts(inputs, arena);
        mutate(inputs, parts);
        parts.out.selected =
            parts.out.selected.first(inputs.geo.selected_rows - 1);
        const Arena before = arena;
        try {
          rejects_invalid([&] { invoke(parts, observed); });
        } catch (const std::exception& error) {
          throw TestFailure(std::string(label) + ": " + error.what());
        }
        require(arena.full_equal(before),
                std::string(label) +
                    " read guarded content before a later metadata check");
      };

      guard_and_reject("guarded input", [&](Inputs& inputs, Parts& parts) {
        parts.input = {raw16, inputs.shape.dim};
      });
      guard_and_reject("guarded local history",
                       [&](Inputs& inputs, Parts& parts) {
                         parts.history.swa_bf16 = {
                             raw16,
                             inputs.geo.local_rows * inputs.shape.head_dim};
                       });
      guard_and_reject("guarded main packed",
                       [&](Inputs& inputs, Parts& parts) {
                         parts.history.main_packed = {
                             raw8,
                             inputs.geo.rows * (inputs.shape.head_dim / 2)};
                       });
      guard_and_reject("guarded main scales",
                       [&](Inputs& inputs, Parts& parts) {
                         parts.history.main_scales = {
                             raw8,
                             inputs.geo.rows * (inputs.shape.head_dim / 16)};
                       });
      guard_and_reject("guarded index packed",
                       [&](Inputs& inputs, Parts& parts) {
                         parts.history.index.packed = {
                             raw8, inputs.geo.rows *
                                       (inputs.shape.index_head_dim / 2)};
                       });
      guard_and_reject("guarded index scales",
                       [&](Inputs& inputs, Parts& parts) {
                         parts.history.index.scales = {
                             raw8, inputs.geo.rows *
                                       (inputs.shape.index_head_dim / 32)};
                       });
      guard_and_reject("guarded q norm", [&](Inputs& inputs, Parts& parts) {
        parts.params.projection.q_norm_weight = {raw16, inputs.shape.q_rank};
      });
      guard_and_reject("guarded kv norm", [&](Inputs& inputs, Parts& parts) {
        parts.params.projection.kv_norm_weight = {raw16, inputs.shape.head_dim};
      });
      guard_and_reject("guarded sink", [&](Inputs& inputs, Parts& parts) {
        parts.params.sink = {raw32, inputs.shape.heads};
      });
      guard_and_reject("guarded wq_a codes",
                       [&](Inputs& inputs, Parts& parts) {
                         parts.params.projection.wq_a.w_codes = {
                             raw8, inputs.shape.q_rank * inputs.shape.dim};
                       });
      guard_and_reject("guarded index weights",
                       [&](Inputs& inputs, Parts& parts) {
                         parts.params.indexer.weights_proj_bf16 = {
                             raw16, inputs.shape.index_heads * inputs.shape.dim};
                       });
      guard_and_reject("guarded wo_a weight",
                       [&](Inputs& inputs, Parts& parts) {
                         parts.params.output_projection.wo_a.weight_bf16 = {
                             raw16, inputs.shape.groups * inputs.shape.o_rank *
                                        inputs.geo.group_k};
                       });
      guard_and_reject("guarded pool blocks",
                       [&](Inputs& inputs, Parts& parts) {
                         parts.pool.blocks = {rawi32, inputs.blocks.size()};
                       });
    }
  } catch (...) {
    ::munmap(guarded, mapping_bytes);
    throw;
  }
  require(::munmap(guarded, mapping_bytes) == 0, "guarded munmap failed");
}

void alias_contract() {
  stage("storage aliasing and legal adjacency");
  std::vector<std::uint64_t> cross(4096, 0);
  const auto cross_before = cross;

  for (const bool observed : {false, true}) {
    rejected_with("work/work same type", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.work.qr_bf16 = parts.work.projected_q_bf16;
                  });
    rejected_with("work/work cross type", observed,
                  [&](Inputs&, Arena&, Parts& parts) {
                    parts.work.qr_bf16 = {
                        reinterpret_cast<std::uint16_t*>(cross.data()), 32};
                    parts.work.selected = {
                        reinterpret_cast<std::int32_t*>(cross.data()), 8};
                  });
    rejected_with("work/read-only", observed,
                  [](Inputs& inputs, Arena&, Parts& parts) {
                    parts.work.qr_bf16 = {
                        const_cast<std::uint16_t*>(inputs.input.data()),
                        inputs.shape.dim};
                  });
    rejected_with("work/out hidden", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.work.hidden_bf16 = parts.out.hidden_bf16;
                  });
    rejected_with("work/out selected", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.work.selected = parts.out.selected;
                  });
    rejected_with("out/out hidden and current", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.out.hidden_bf16 = parts.out.current_kv_bf16;
                  });
    rejected_with("outer/inner selected", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.work.indexer.selected = parts.work.selected;
                  });
    rejected_with("pool slots and indices alias", observed,
                  [](Inputs& inputs, Arena&, Parts& parts) {
                    parts.work.indexer.pool_slots =
                        parts.work.indices.first(inputs.geo.pool_slots);
                  });
    const auto reject_pool_block_alias = [&](bool traced) {
      Inputs inputs;
      Arena arena(inputs);
      inputs.reset();
      arena.reset();
      Parts parts = make_parts(inputs, arena);
      std::copy(inputs.blocks.begin(), inputs.blocks.end(),
                parts.work.indices.begin());
      parts.pool.blocks = {parts.work.indices.data(), inputs.blocks.size()};
      const Inputs input_before = inputs;
      const Arena arena_before = arena;
      try {
        invoke(parts, traced);
      } catch (const std::invalid_argument& error) {
        require(std::string_view(error.what()).find("overlap") !=
                    std::string_view::npos,
                "pool block alias diagnostic: " + std::string(error.what()));
        require(inputs.readonly_equal(input_before) &&
                    arena.full_equal(arena_before),
                "pool block alias rejection changed caller storage");
        return;
      } catch (const std::exception& error) {
        throw TestFailure(std::string("pool block alias: ") + error.what());
      }
      throw TestFailure("pool block alias was not rejected");
    };
    reject_pool_block_alias(observed);
    if (observed) {
      rejected_with("out/trace selected", observed,
                    [](Inputs&, Arena&, Parts& parts) {
                      parts.out.selected = parts.trace.indices;
                    });
      rejected_with("work/trace selected", observed,
                    [](Inputs&, Arena&, Parts& parts) {
                      parts.work.selected = parts.trace.indices;
                    });
      rejected_with("trace/trace", observed,
                    [](Inputs&, Arena&, Parts& parts) {
                      parts.trace.qr_bf16 = parts.trace.rotated_q_bf16;
                    });
      rejected_with("trace/read-only", observed,
                    [](Inputs& inputs, Arena&, Parts& parts) {
                      parts.trace.qr_bf16 = {
                          const_cast<std::uint16_t*>(inputs.input.data()),
                          inputs.shape.q_rank};
                    });
      rejected_with("trace/work", observed,
                    [](Inputs&, Arena&, Parts& parts) {
                      parts.trace.candidates_bf16 = parts.work.candidates_bf16;
                    });
    }
  }
  require(cross == cross_before, "alias rejection changed external storage");

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    std::vector<std::int32_t> shared(inputs.geo.selected_rows * 2, kFillI32);
    parts.work.indexer.selected = {shared.data(), inputs.geo.selected_rows};
    parts.work.selected = {shared.data() + inputs.geo.selected_rows,
                           inputs.geo.selected_rows};
    const attn::ReindexAttentionResult result = invoke(parts, false);
    check_result(parts, arena, result);
    require(prefix_written(shared, shared.size(), kFillI32),
            "adjacent inner/outer selection prefixes were not written");
  }
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    std::vector<std::uint16_t> shared(inputs.shape.q_rank + inputs.geo.q_count,
                                      kFill16);
    parts.work.qr_bf16 = {shared.data(), inputs.shape.q_rank};
    parts.work.projected_q_bf16 = {shared.data() + inputs.shape.q_rank,
                                   inputs.geo.q_count};
    const attn::ReindexAttentionResult result = invoke(parts, false);
    check_result(parts, arena, result);
    require(prefix_written(shared, shared.size(), kFill16),
            "adjacent workspace prefixes were not written");
  }
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    std::vector<std::uint16_t> shared(inputs.shape.dim + inputs.shape.head_dim,
                                      kFill16);
    parts.out.hidden_bf16 = {shared.data(), inputs.shape.dim};
    parts.out.current_kv_bf16 = {shared.data() + inputs.shape.dim,
                                 inputs.shape.head_dim};
    const attn::ReindexAttentionResult result = invoke(parts, false);
    check_result(parts, arena, result);
    require(prefix_written(shared, shared.size(), kFill16),
            "adjacent formal output prefixes were not written");
  }
}

void runtime_contract() {
  stage("actual numeric failure and staged workspace");
  const auto prepare = [](Inputs& inputs) {
    std::fill(inputs.input.begin(), inputs.input.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(inputs.q_norm_weight.begin(), inputs.q_norm_weight.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(inputs.kv_norm_weight.begin(), inputs.kv_norm_weight.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(inputs.wq_a_codes.begin(), inputs.wq_a_codes.end(),
              std::uint8_t{0x7E});
    std::fill(inputs.wq_a_scales.begin(), inputs.wq_a_scales.end(),
              std::uint8_t{0xFE});
    std::fill(inputs.wkv_codes.begin(), inputs.wkv_codes.end(),
              std::uint8_t{0x7E});
    std::fill(inputs.wkv_scales.begin(), inputs.wkv_scales.end(),
              std::uint8_t{0xFE});
  };
  for (const bool observed : {false, true}) {
    Inputs inputs;
    Arena arena(inputs);
    inputs.reset();
    arena.reset();
    prepare(inputs);
    const Inputs input_before = inputs;
    const Arena arena_before = arena;
    Parts parts = make_parts(inputs, arena);
    rejects_invalid([&] { invoke(parts, observed); });
    require(inputs.readonly_equal(input_before),
            "runtime failure changed read-only material");
    require(arena.output_equal(arena_before) &&
                arena.trace_equal(arena_before) && arena.tails_intact(),
            "runtime failure changed formal output, trace or a tail");
    require(!arena.workspace_equal(arena_before),
            "runtime failure never evaluated the workspace");
  }
}

void late_failure_contract() {
  stage("real late output-projection failure and arrival proof");
  const auto prepare = [](Inputs& inputs) {
    const std::size_t group_k = inputs.geo.group_k;
    const std::size_t rows = inputs.shape.o_rank;
    for (std::size_t group = 0; group < inputs.shape.groups; ++group) {
      const std::size_t base = (group * rows + (rows - 1)) * group_k;
      std::fill(inputs.wo_a_weight.begin() + static_cast<std::ptrdiff_t>(base),
                inputs.wo_a_weight.begin() +
                    static_cast<std::ptrdiff_t>(base + group_k),
                std::uint16_t{0x7F7F});
    }
  };
  for (const bool observed : {false, true}) {
    Inputs inputs;
    Arena arena(inputs);
    inputs.reset();
    arena.reset();
    prepare(inputs);
    const Inputs input_before = inputs;
    const Arena arena_before = arena;
    Parts parts = make_parts(inputs, arena);
    rejects_invalid([&] { invoke(parts, observed); });

    require(inputs.readonly_equal(input_before),
            "late failure changed read-only material");
    require(arena.output_equal(arena_before) &&
                arena.trace_equal(arena_before) && arena.tails_intact(),
            "late failure changed a formal output, trace or a tail");

    const std::size_t selected = inputs.geo.selected_rows;
    const std::size_t pool = inputs.geo.pool_slots;
    const std::size_t candidate_values =
        inputs.geo.candidate_rows * inputs.shape.head_dim;
    require(prefix_written(arena.index_selected, selected, kFillI32) &&
                prefix_written(arena.work_selected, selected, kFillI32) &&
                reindex_attention_test::prefix_equal(
                    arena.index_selected, arena.work_selected, selected),
            "late failure did not prove both selection staging buffers");
    require(prefix_written(arena.index_pool_score, pool, kFill16) &&
                prefix_written(arena.index_pool_slots, pool, kFillI32) &&
                prefix_written(arena.candidates_bf16, candidate_values,
                               kFill16) &&
                prefix_written(arena.indices, inputs.geo.slots, kFillI32) &&
                prefix_written(arena.attention_bf16, inputs.geo.q_count,
                               kFill16) &&
                prefix_written(arena.inverse_bf16, inputs.geo.q_count,
                               kFill16),
            "late failure did not reach the pool, candidates, indices, "
            "attention and inverse");
    require(reindex_attention_test::any_not_fill(arena.wo_a_accumulator_bits,
                                                inputs.geo.middle, kFill32),
            "late failure did not start the wo_a accumulator stage");
  }
}

void range_contract() {
  stage("address, byte and count metadata");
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
  } catch (const TestFailure&) {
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
  } catch (const TestFailure&) {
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
  } catch (const TestFailure&) {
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
  } catch (const TestFailure&) {
    aligned_array = true;
  }
  require(aligned_array, "aligned array allocation positive control failed");
}

void* stack_probe(void* argument) {
  auto* result = static_cast<std::string*>(argument);
  try {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    invoke(parts, false);
    Inputs traced_inputs;
    Arena traced_arena(traced_inputs);
    traced_arena.reset();
    Parts traced = make_parts(traced_inputs, traced_arena);
    invoke(traced, true);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  stage("allocation freedom and a representative bounded stack");
  allocation_positive_controls();

  for (const bool observed : {false, true}) {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    without_allocations([&] { invoke(parts, observed); });
  }
  {
    Inputs inputs(Shape{}, 0);
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    without_allocations([&] { invoke(parts, true); });
  }
  {
    Inputs inputs(Shape{32, 32, 2, 96, 2, 32, 2, 96}, 7);
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    without_allocations([&] { invoke(parts, false); });
  }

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

void prepare_environment_material(Inputs& inputs) {
  std::fill(inputs.input.begin(), inputs.input.end(), std::uint16_t{0x3F80u});
  std::fill(inputs.q_norm_weight.begin(), inputs.q_norm_weight.end(),
            std::uint16_t{0x3F80u});
  std::fill(inputs.kv_norm_weight.begin(), inputs.kv_norm_weight.end(),
            std::uint16_t{0x3F80u});
}

void prepare_environment_failure(Inputs& inputs) {
  std::fill(inputs.input.begin(), inputs.input.end(), std::uint16_t{0x7F7Fu});
  std::fill(inputs.q_norm_weight.begin(), inputs.q_norm_weight.end(),
            std::uint16_t{0x7F7Fu});
  std::fill(inputs.kv_norm_weight.begin(), inputs.kv_norm_weight.end(),
            std::uint16_t{0x7F7Fu});
  std::fill(inputs.wq_a_codes.begin(), inputs.wq_a_codes.end(),
            std::uint8_t{0x7E});
  std::fill(inputs.wq_a_scales.begin(), inputs.wq_a_scales.end(),
            std::uint8_t{0xFE});
  std::fill(inputs.wkv_codes.begin(), inputs.wkv_codes.end(),
            std::uint8_t{0x7E});
  std::fill(inputs.wkv_scales.begin(), inputs.wkv_scales.end(),
            std::uint8_t{0xFE});
}

void environment_contract() {
  stage("eight representative MXCSR modes with sticky flags");
  constexpr std::array<unsigned, 8> kModes = {
      0x0000u, 0x2000u, 0x4000u, 0x6000u,
      0x8040u, 0x203Fu, 0x403Fu, 0xE03Fu};
  const reindex_attention_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base_mode = (saved & ~0xE07Fu) | 0x1F80u;

  Inputs base_ordinary_input;
  prepare_environment_material(base_ordinary_input);
  Arena base_ordinary(base_ordinary_input);
  base_ordinary.reset();
  Parts base_ordinary_parts = make_parts(base_ordinary_input, base_ordinary);
  with_csr(base_mode, [&] { invoke(base_ordinary_parts, false); });

  Inputs base_traced_input;
  prepare_environment_material(base_traced_input);
  Arena base_traced(base_traced_input);
  base_traced.reset();
  Parts base_traced_parts = make_parts(base_traced_input, base_traced);
  with_csr(base_mode, [&] { invoke(base_traced_parts, true); });
  require(base_ordinary.workspace_equal(base_traced) &&
              base_ordinary.output_equal(base_traced),
          "ordinary and traced baselines disagree");
  require(reindex_attention_test::any_not_fill(
              base_ordinary.hidden_out, base_ordinary_input.shape.dim,
              kFill16) &&
              reindex_attention_test::any_not_fill(
                  base_traced.hidden_out, base_traced_input.shape.dim,
                  kFill16),
          "baseline formal outputs are not all non-sentinel");

  for (const unsigned mode : kModes) {
    const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | mode;
    std::cout << "P0059 environment: mxcsr=" << std::hex << setting << std::dec
              << '\n' << std::flush;

    for (const bool observed : {false, true}) {
      {
        Inputs inputs;
        prepare_environment_material(inputs);
        Arena arena(inputs);
        arena.reset();
        Parts parts = make_parts(inputs, arena);
        with_csr(setting, [&] { invoke(parts, observed); });
        const Arena& expected = observed ? base_traced : base_ordinary;
        require(arena.full_equal(expected),
                "success depends on the floating-point environment");
      }
      {
        Inputs inputs;
        Arena arena(inputs);
        inputs.reset();
        arena.reset();
        Parts parts = make_parts(inputs, arena);
        parts.out.selected =
            parts.out.selected.first(inputs.geo.selected_rows - 1);
        const Arena before = arena;
        with_csr(setting, [&] {
          rejects_invalid([&] { invoke(parts, observed); });
        });
        require(arena.full_equal(before),
                "external rejection changed storage under an environment mode");
      }
      {
        Inputs inputs;
        Arena arena(inputs);
        inputs.reset();
        arena.reset();
        prepare_environment_failure(inputs);
        const Inputs input_before = inputs;
        const Arena before = arena;
        Parts parts = make_parts(inputs, arena);
        with_csr(setting, [&] {
          rejects_invalid([&] { invoke(parts, observed); });
        });
        require(inputs.readonly_equal(input_before) &&
                    arena.output_equal(before) && arena.trace_equal(before) &&
                    arena.tails_intact(),
                "numeric failure changed protected storage under a mode");
        require(!arena.workspace_equal(before),
                "numeric failure did not evaluate the workspace under a mode");
      }
      {
        Inputs inputs;
        Arena arena(inputs);
        arena.reset();
        const Inputs input_before = inputs;
        const Arena before = arena;
        Parts parts = make_parts(inputs, arena);
        with_csr(setting, [&] {
          rejects_runtime([&] { invoke(parts, observed, 1); });
        });
        require(inputs.readonly_equal(input_before) &&
                    arena.output_equal(before) && arena.trace_equal(before) &&
                    arena.tails_intact(),
                "exhaustion changed protected storage under an environment "
                "mode");
        require(!arena.workspace_equal(before),
                "exhaustion did not evaluate the workspace under a mode");
      }
    }
  }

  {
    const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | 0x3Fu;
    Inputs inputs;
    prepare_environment_material(inputs);
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    with_csr(setting, [&] { invoke(parts, true); });
    require(arena.full_equal(base_traced),
            "sticky exception flags changed a successful traced result");
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

void certification_contract() {
  stage("certification exhaustion and budget boundaries");
  for (const bool observed : {false, true}) {
    Inputs inputs;
    Arena arena(inputs);
    inputs.reset();
    arena.reset();
    const Inputs input_before = inputs;
    const Arena arena_before = arena;
    Parts parts = make_parts(inputs, arena);
    rejects_runtime([&] { invoke(parts, observed, 1); });
    require(inputs.readonly_equal(input_before),
            "budget exhaustion changed read-only material");
    require(arena.output_equal(arena_before) &&
                arena.trace_equal(arena_before) && arena.tails_intact(),
            "budget exhaustion changed formal output, trace or a tail");
    require(!arena.workspace_equal(arena_before),
            "budget exhaustion never evaluated the workspace");
  }

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    const attn::ReindexAttentionResult result = invoke(parts, true, 12288);
    check_result(parts, arena, result);
    check_trace(parts, true, arena);
    check_success_storage(arena);
  }

  for (const bool observed : {false, true})
    for (const unsigned budget : {0u, 12289u})
      rejected_budget("invalid certification budget", observed, budget);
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
  if (argc == 3 && std::string_view(argv[1]) == "--suite")
    suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite="))
    suite = std::string_view(argv[1]).substr(8);
  else {
    std::cerr << "reindex_attention_contract: expected --suite "
                 "{contract|environment|certification}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment" &&
      suite != "certification") {
    std::cerr << "reindex_attention_contract: unknown or empty suite\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      stage("success");
      success_contract();
      stage("metadata");
      metadata_contract();
      stage("content");
      content_contract();
      stage("large-crop-pool");
      large_crop_pool_contract();
      stage("unselected-pool-packed");
      unselected_pool_packed_contract();
      stage("preflight");
      preflight_contract();
      stage("alias");
      alias_contract();
      stage("runtime");
      runtime_contract();
      stage("late-failure");
      late_failure_contract();
      stage("range");
      range_contract();
      stage("resource");
      resource_contract();
    } else if (suite == "environment") {
      environment_contract();
    } else {
      certification_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0059 reindex attention " << suite << ": " << error.what()
              << '\n';
    return 1;
  }
  std::cout << "P0059 reindex attention " << suite << " suite passed\n";
  return 0;
}
