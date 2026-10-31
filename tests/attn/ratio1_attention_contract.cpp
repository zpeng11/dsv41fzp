// P0058 ratio-1 Full attention contract. Private D=32,L=64 index=64 performs
// real arithmetic under zero or generated material; the public model shape is
// covered by the consumer. Suites cover success/seam borrowing, metadata and
// every capacity role, content domains, PROT_NONE ordering, aliases including
// selected and both candidate_blocks roles, range metadata, runtime/budget
// failure ordering, resource freedom and eight MXCSR modes.

#include "df/attn/ratio1_attention.h"
#include "ratio1_attention_detail.h"
#include "ratio1_attention_production_fixture.h"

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
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace core = df::core;
namespace detail = df::attn::detail;
namespace fx = ratio1_attention_test;

using Inputs = fx::Inputs;
using Arena = fx::Arena;
using FixtureShape = fx::Shape;
using DetailShape = detail::Ratio1AttentionShape;
using Trace = detail::Ratio1AttentionTrace;
using Work = attn::Ratio1AttentionWorkspace;
using Buffers = attn::Ratio1AttentionBuffers;
using Result = attn::Ratio1AttentionResult;

constexpr std::uint16_t kFill16 = fx::kFill16;
constexpr std::int32_t kFillI32 = fx::kFillI32;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

struct TestFailure : std::logic_error {
  using std::logic_error::logic_error;
};

void require(bool condition, std::string_view message) {
  if (!condition) throw TestFailure(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0058 contract: " << name << '\n' << std::flush;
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
    throw TestFailure(std::string("expected invalid_argument: ") + error.what());
  }
  throw TestFailure("expected std::invalid_argument");
}

template <class Call>
void rejects_runtime(Call call) {
  try {
    call();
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
          "successful ratio-1 attention allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned previous = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
  } catch (...) {
    const bool unchanged = _mm_getcsr() == setting;
    _mm_setcsr(previous);
    require(unchanged,
            "ratio-1 attention changed the floating-point environment on "
            "failure");
    throw;
  }
  const bool unchanged = _mm_getcsr() == setting;
  _mm_setcsr(previous);
  require(unchanged, "ratio-1 attention changed the floating-point environment");
}

template <class T>
bool prefix_written(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

struct Parts {
  std::span<const std::uint16_t> input;
  attn::Ratio1AttentionHistory history;
  attn::Ratio1AttentionParams params;
  Work work;
  Buffers out;
  Trace trace;
  DetailShape shape;
  std::uint32_t position = 0;
};

Parts make_parts(Inputs& inputs, Arena& arena) {
  Parts parts;
  parts.input = inputs.input_span();
  parts.history = inputs.history();
  parts.params = inputs.params();
  parts.work = arena.workspace();
  parts.out = arena.buffers();
  parts.trace = arena.trace<Trace>();
  parts.shape = inputs.shape_value<DetailShape>();
  parts.position = inputs.position;
  return parts;
}

Result invoke(Parts& parts, bool observed, unsigned budget = 12288) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before,
            "one ratio-1 attention call changed MXCSR");
  };
  try {
    Result result = detail::evaluate_ratio1_attention(
        parts.input, parts.position, parts.history, parts.params, parts.work,
        parts.out, observed ? &parts.trace : nullptr, parts.shape, budget);
    unchanged();
    return result;
  } catch (...) {
    unchanged();
    throw;
  }
}

void check_indices(const Arena& arena, std::uint32_t position) {
  const std::size_t window = attn::kRatio1AttentionWindow;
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

void check_result(const Parts& parts, const Arena& arena, const Result& result) {
  require(result.hidden_bf16.data() == parts.out.hidden_bf16.data() &&
              result.hidden_bf16.size() == parts.shape.d,
          "hidden descriptor does not borrow the formal prefix");
  require(result.current_kv_bf16.data() == parts.out.current_kv_bf16.data() &&
              result.current_kv_bf16.size() == parts.shape.head_dim,
          "current KV descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() == parts.out.selected.data() &&
              result.selection.selected.size() == arena.geo.selected_rows,
          "selected descriptor does not borrow the formal prefix");
  require(result.selection.pool.blocks.data() ==
                  parts.out.candidate_blocks.data() &&
              result.selection.pool.blocks.size() == arena.geo.block_limit,
          "block descriptor does not borrow the formal prefix");
  require(result.selection.selected.data() != parts.work.selected.data() &&
              result.selection.pool.blocks.data() !=
                  parts.work.candidate_blocks.data(),
          "a selection descriptor points into the workspace");
  require(result.selection.pool.position == parts.position,
          "pool position is unexpected");
  require(result.selection.pool.visible_rows == arena.geo.rows,
          "pool visible rows do not equal N");
  for (std::size_t index = 0; index < arena.geo.selected_rows; ++index) {
    const std::int32_t slot = result.selection.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < arena.geo.rows,
            "selected slot is outside visible rows");
    require(index == 0 || slot > result.selection.selected[index - 1],
            "selected slots are not strictly ascending");
  }
  for (std::size_t index = 0; index < arena.geo.block_limit; ++index) {
    const std::int32_t block = result.selection.pool.blocks[index];
    require(block >= 0 &&
                static_cast<std::size_t>(block) < arena.geo.block_count,
            "block id is outside the block grid");
    require(index == 0 || block > result.selection.pool.blocks[index - 1],
            "block ids are not strictly ascending");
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
                          arena.geo.selected_rows) &&
              out_matches(parts.out.candidate_blocks,
                          parts.work.candidate_blocks, arena.geo.block_limit),
          "a formal output prefix differs from its same-call staging");
}

void check_trace(const Parts& parts, bool observed, const Arena& arena) {
  if (!observed) {
    require(arena.observation_fill(), "ordinary call wrote an observation");
    return;
  }
  const std::size_t candidates = arena.geo.candidate_rows * parts.shape.head_dim;
  require(fx::prefix_equal(arena.t_qr_bf16, arena.qr_bf16, parts.shape.q_rank) &&
              fx::prefix_equal(arena.t_rotated_q_bf16, arena.rotated_q_bf16,
                               arena.geo.q_count) &&
              fx::prefix_equal(arena.t_candidates_bf16, arena.candidates_bf16,
                               candidates) &&
              fx::prefix_equal(arena.t_indices, arena.indices, arena.geo.slots) &&
              fx::prefix_equal(arena.t_attention_bf16, arena.attention_bf16,
                               arena.geo.q_count) &&
              fx::prefix_equal(arena.t_inverse_bf16, arena.inverse_bf16,
                               arena.geo.q_count),
          "trace seams differ from the same-call workspace");
  require(fx::any_not_fill(arena.t_qr_bf16, parts.shape.q_rank, kFill16) &&
              fx::any_not_fill(arena.t_rotated_q_bf16, arena.geo.q_count,
                               kFill16) &&
              fx::any_not_fill(arena.t_candidates_bf16, candidates, kFill16) &&
              fx::any_not_fill(arena.t_indices, arena.geo.slots, kFillI32) &&
              fx::any_not_fill(arena.t_attention_bf16, arena.geo.q_count,
                               kFill16) &&
              fx::any_not_fill(arena.t_inverse_bf16, arena.geo.q_count,
                               kFill16),
          "traced call left an observation untouched");
}

void check_success_storage(const Arena& arena) {
  const std::size_t selected = arena.geo.selected_rows;
  const std::size_t blocks = arena.geo.block_limit;
  require(arena.index_candidate_blocks.data() !=
              arena.work_candidate_blocks.data(),
          "nested and top-level candidate_blocks alias");
  require(fx::prefix_equal(arena.index_candidate_blocks,
                           arena.work_candidate_blocks, blocks),
          "top-level staged blocks differ from the retrieval pool");
  require(fx::prefix_equal(arena.work_selected, arena.selected_out, selected),
          "formal selected prefix differs from the same-call staging");
  require(fx::prefix_equal(arena.work_candidate_blocks, arena.blocks_out,
                           blocks),
          "formal block prefix differs from the same-call staging");
  require(fx::any_not_fill(arena.index_candidate_blocks, blocks, kFillI32) &&
              fx::any_not_fill(arena.work_candidate_blocks, blocks,
                               kFillI32) &&
              fx::any_not_fill(arena.work_selected, selected, kFillI32) &&
              fx::any_not_fill(arena.selected_out, selected, kFillI32),
          "a selection staging prefix was left untouched");
}

void success_pair(std::uint32_t position, FixtureShape shape = FixtureShape{}) {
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
  const Result ordinary_result = invoke(ordinary_parts, false);
  const Result traced_result = invoke(traced_parts, true);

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
  success_pair(7, FixtureShape{32, 32, 2, 96, 2, 32, 2, 96});

  stage("all-zero material");
  {
    Inputs inputs;
    inputs.zero_material();
    Arena arena(inputs);
    arena.reset();
    const Inputs before = inputs;
    Parts parts = make_parts(inputs, arena);
    const Result result = invoke(parts, true);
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
    parts.trace = arena.trace_exact<Trace>();
    const Result result = invoke(parts, true);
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
    const Result result = detail::trace_ratio1_attention(
        parts.input, parts.position, parts.history, parts.params, parts.work,
        parts.out, parts.trace, parts.shape);
    check_result(parts, arena, result);
    check_trace(parts, true, arena);
    check_success_storage(arena);
    require(inputs.readonly_equal(before),
            "by-value trace call changed read-only material");
    require(arena.tails_intact(), "by-value trace call changed a tail");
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
                              mode == 0 ? 0
                                        : parts.history.main_packed.size() - 1);
                    });
      rejected_with("short main scales", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.history.main_scales =
                          parts.history.main_scales.first(
                              mode == 0 ? 0
                                        : parts.history.main_scales.size() - 1);
                    });
      rejected_with("short index packed", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.history.index.packed =
                          parts.history.index.packed.first(
                              mode == 0 ? 0
                                        : parts.history.index.packed.size() - 1);
                    });
      rejected_with("short index scales", observed,
                    [mode](Inputs&, Arena&, Parts& parts) {
                      parts.history.index.scales =
                          parts.history.index.scales.first(
                              mode == 0 ? 0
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
                                  : parts.params.projection.kv_norm_weight.size() -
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
                                  : parts.params.indexer.weights_proj_bf16.size() -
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
    rejected_with("long index packed", observed,
                  [](Inputs& inputs, Arena&, Parts& parts) {
                    inputs.index_packed.push_back(0);
                    parts.history.index.packed = {inputs.index_packed.data(),
                                                  inputs.index_packed.size()};
                  });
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
                  parts.shape.head_dim = core::kRopeDim - 1;
                });
  rejected_with("head misaligned", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.head_dim = core::kRopeDim + 1;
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
                  parts.shape.index_head_dim = core::kRopeDim + 1;
                });
  rejected_with("position at context", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.position = core::kRopeContext;
                });
  rejected_with("position at context traced", true,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.position = core::kRopeContext;
                });

  stage("workspace capacity for every role");
  for (const bool observed : {false, true}) {
    for (int role = 0; role < fx::kWorkRoleCount; ++role) {
      for (const int mode : {0, 1}) {
        rejected_with("work capacity " + std::to_string(role), observed,
                      [role, mode](Inputs& inputs, Arena&, Parts& parts) {
                        const std::size_t required =
                            fx::work_required(inputs.shape, inputs.geo, role);
                        fx::shrink_work(parts.work, role,
                                        mode == 0 ? 0 : required - 1);
                      });
      }
    }
    for (int role = 0; role < fx::kOutRoleCount; ++role) {
      for (const int mode : {0, 1}) {
        rejected_with("out capacity " + std::to_string(role), observed,
                      [role, mode](Inputs& inputs, Arena&, Parts& parts) {
                        const std::size_t required =
                            fx::out_required(inputs.shape, inputs.geo, role);
                        fx::shrink_out(parts.out, role,
                                       mode == 0 ? 0 : required - 1);
                      });
      }
    }
    if (observed) {
      for (int role = 0; role < fx::kTraceRoleCount; ++role) {
        for (const int mode : {0, 1}) {
          rejected_with("trace capacity " + std::to_string(role), observed,
                        [role, mode](Inputs& inputs, Arena&, Parts& parts) {
                          const std::size_t required = fx::trace_required(
                              inputs.shape, inputs.geo, role);
                          fx::shrink_trace(parts.trace, role,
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
    const Result result = invoke(parts, true);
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
    }
  } catch (...) {
    ::munmap(guarded, mapping_bytes);
    throw;
  }
  require(::munmap(guarded, mapping_bytes) == 0, "guarded munmap failed");
}

void alias_contract() {
  stage("storage aliasing, selected/blocks and legal adjacency");
  std::vector<std::uint64_t> cross(4096, 0);
  const auto cross_before = cross;
  std::vector<std::int32_t> tail_shared(64, 0);
  const auto tail_before = tail_shared;

  for (const bool observed : {false, true}) {
    rejected_with("work/work same type", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.work.qr_bf16 = parts.work.projected_q_bf16;
                  });
    rejected_with("work/work cross type", observed,
                  [&](Inputs&, Arena&, Parts& parts) {
                    parts.work.qr_bf16 = {
                        reinterpret_cast<std::uint16_t*>(cross.data()),
                        32};
                    parts.work.selected = {
                        reinterpret_cast<std::int32_t*>(cross.data()), 8};
                    parts.work.candidate_blocks = {
                        reinterpret_cast<std::int32_t*>(cross.data()), 1};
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
    rejected_with("work/out candidate blocks", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.work.candidate_blocks = parts.out.candidate_blocks;
                  });
    rejected_with("out/out hidden and current", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.out.hidden_bf16 = parts.out.current_kv_bf16;
                  });
    rejected_with("out/out selected and blocks", observed,
                  [&](Inputs&, Arena&, Parts& parts) {
                    parts.out.selected = {
                        reinterpret_cast<std::int32_t*>(cross.data()), 8};
                    parts.out.candidate_blocks = {
                        reinterpret_cast<std::int32_t*>(cross.data()), 1};
                  });
    rejected_with("out full range and blocks tail", observed,
                  [&](Inputs& inputs, Arena&, Parts& parts) {
                    const std::size_t selected = inputs.geo.selected_rows;
                    parts.out.selected = {tail_shared.data(), selected + 3};
                    parts.out.candidate_blocks = {tail_shared.data() + selected,
                                                 inputs.geo.block_limit};
                  });
    rejected_with("out/read-only", observed,
                  [&](Inputs& inputs, Arena&, Parts& parts) {
                    parts.out.selected = {
                        reinterpret_cast<std::int32_t*>(cross.data()),
                        inputs.geo.selected_rows};
                    parts.input = {
                        reinterpret_cast<const std::uint16_t*>(cross.data()),
                        inputs.shape.dim};
                  });
    rejected_with("nested/top candidate blocks", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.work.indexer.candidate_blocks =
                        parts.work.candidate_blocks;
                  });
    rejected_with("nested selected/top staging", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.work.indexer.indexer.selected = parts.work.selected;
                  });
    if (observed) {
      rejected_with("work/trace selected/indices", observed,
                    [](Inputs&, Arena&, Parts& parts) {
                      parts.work.selected = parts.trace.indices;
                    });
      rejected_with("out/trace selected", observed,
                    [](Inputs&, Arena&, Parts& parts) {
                      parts.out.selected = parts.trace.indices;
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
    }
  }
  require(cross == cross_before && tail_shared == tail_before,
          "alias rejection changed external storage");

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    std::vector<std::int32_t> shared(inputs.geo.selected_rows +
                                     inputs.geo.block_limit, kFillI32);
    parts.work.selected = {shared.data(), inputs.geo.selected_rows};
    parts.work.candidate_blocks = {shared.data() + inputs.geo.selected_rows,
                                   inputs.geo.block_limit};
    const Result result = invoke(parts, false);
    check_result(parts, arena, result);
    require(prefix_written(shared, shared.size(), kFillI32),
            "adjacent work selection prefixes were not written");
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
    const Result result = invoke(parts, false);
    check_result(parts, arena, result);
    require(prefix_written(shared, shared.size(), kFill16),
            "adjacent workspace prefixes were not written");
  }
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    std::vector<std::int32_t> shared(inputs.geo.selected_rows +
                                     inputs.geo.block_limit, kFillI32);
    parts.out.selected = {shared.data(), inputs.geo.selected_rows};
    parts.out.candidate_blocks = {shared.data() + inputs.geo.selected_rows,
                                  inputs.geo.block_limit};
    const Result result = invoke(parts, false);
    check_result(parts, arena, result);
    require(prefix_written(shared, shared.size(), kFillI32),
            "adjacent formal selection prefixes were not written");
  }
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    std::vector<std::uint16_t> shared(inputs.shape.dim * 2 +
                                      inputs.shape.head_dim,
                                      kFill16);
    parts.work.hidden_bf16 = {shared.data(), inputs.shape.dim};
    parts.out.hidden_bf16 = {shared.data() + inputs.shape.dim,
                             inputs.shape.dim};
    parts.out.current_kv_bf16 = {shared.data() + 2 * inputs.shape.dim,
                                 inputs.shape.head_dim};
    const Result result = invoke(parts, false);
    check_result(parts, arena, result);
  }

  stage("shared and exactly adjacent read-only material");
  {
    fx::SharedReadonly shared(FixtureShape{}, 7);
    const auto before = shared.storage;
    Inputs geometry_inputs;
    Arena arena(geometry_inputs);
    arena.reset();
    Parts parts = make_parts(geometry_inputs, arena);
    parts.input = shared.input_span();
    parts.history = shared.history();
    parts.params = shared.params();
    const Result result = invoke(parts, true);
    check_result(parts, arena, result);
    const std::vector<std::uint16_t> first_hidden(result.hidden_bf16.begin(),
                                                 result.hidden_bf16.end());
    const std::vector<std::uint16_t> first_current(
        result.current_kv_bf16.begin(), result.current_kv_bf16.end());
    const std::vector<std::int32_t> first_selected(
        result.selection.selected.begin(), result.selection.selected.end());
    const std::vector<std::int32_t> first_blocks(
        result.selection.pool.blocks.begin(), result.selection.pool.blocks.end());
    arena.reset();
    std::fill_n(parts.out.hidden_bf16.begin(), parts.shape.d,
                std::uint16_t{0x5A5A});
    std::fill_n(parts.out.current_kv_bf16.begin(), parts.shape.head_dim,
                std::uint16_t{0x5A5A});
    std::fill_n(parts.out.selected.begin(), arena.geo.selected_rows,
                std::int32_t{-12345});
    std::fill_n(parts.out.candidate_blocks.begin(), arena.geo.block_limit,
                std::int32_t{-12345});
    const Result repeated = invoke(parts, true);
    check_result(parts, arena, repeated);
    require(std::equal(first_hidden.begin(), first_hidden.end(),
                       repeated.hidden_bf16.begin()) &&
                std::equal(first_current.begin(), first_current.end(),
                           repeated.current_kv_bf16.begin()) &&
                std::equal(first_selected.begin(), first_selected.end(),
                           repeated.selection.selected.begin()) &&
                std::equal(first_blocks.begin(), first_blocks.end(),
                           repeated.selection.pool.blocks.begin()),
            "shared material results depend on formal buffer initial values");
    check_trace(parts, true, arena);
    require(arena.tails_intact(), "shared material call changed a tail");
    require(shared.storage == before,
            "shared read-only descriptors were changed");
  }
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    const std::size_t half_input = inputs.shape.dim;
    const std::size_t half_local =
        inputs.geo.local_rows * inputs.shape.head_dim;
    const std::size_t half_q_norm = inputs.shape.q_rank;
    const std::size_t half_kv_norm = inputs.shape.head_dim;
    const std::size_t half_wo_a =
        inputs.shape.groups * inputs.shape.o_rank * inputs.geo.group_k;
    const std::size_t half_index_weights =
        inputs.shape.index_heads * inputs.shape.dim;
    std::vector<std::uint16_t> read16(half_input + half_local + half_q_norm +
                                          half_kv_norm + half_wo_a +
                                          half_index_weights,
                                      0x3F80u);
    const auto read16_before = read16;
    std::size_t offset = 0;
    parts.input = {read16.data() + offset, half_input};
    offset += half_input;
    parts.history.swa_bf16 = {read16.data() + offset, half_local};
    offset += half_local;
    parts.params.projection.q_norm_weight = {read16.data() + offset,
                                             half_q_norm};
    offset += half_q_norm;
    parts.params.projection.kv_norm_weight = {read16.data() + offset,
                                              half_kv_norm};
    offset += half_kv_norm;
    parts.params.output_projection.wo_a.weight_bf16 = {read16.data() + offset,
                                                       half_wo_a};
    offset += half_wo_a;
    parts.params.indexer.weights_proj_bf16 = {read16.data() + offset,
                                              half_index_weights};

    const std::size_t bytes_main =
        inputs.geo.rows * (inputs.shape.head_dim / 2);
    const std::size_t bytes_main_scales =
        inputs.geo.rows * (inputs.shape.head_dim / 16);
    const std::size_t bytes_index =
        inputs.geo.rows * (inputs.shape.index_head_dim / 2);
    const std::size_t bytes_index_scales =
        inputs.geo.rows * (inputs.shape.index_head_dim / 32);
    const std::size_t bytes_wq_a = inputs.shape.q_rank * inputs.shape.dim;
    const std::size_t bytes_wq_a_scales =
        (inputs.shape.q_rank / 32) * (inputs.shape.dim / 32);
    const std::size_t bytes_wq_b = inputs.geo.q_count * inputs.shape.q_rank;
    const std::size_t bytes_wq_b_scales =
        (inputs.geo.q_count / 32) * (inputs.shape.q_rank / 32);
    const std::size_t bytes_wkv = inputs.shape.head_dim * inputs.shape.dim;
    const std::size_t bytes_wkv_scales =
        (inputs.shape.head_dim / 32) * (inputs.shape.dim / 32);
    const std::size_t bytes_wo_b = inputs.shape.dim * inputs.geo.middle;
    const std::size_t bytes_wo_b_scales =
        (inputs.shape.dim / 32) * (inputs.geo.middle / 32);
    const std::size_t bytes_index_wq_b =
        inputs.geo.index_width * inputs.shape.q_rank;
    const std::size_t bytes_index_wq_b_scales =
        (inputs.geo.index_width / 32) * (inputs.shape.q_rank / 32);
    std::vector<std::uint8_t> read8(
        bytes_main + bytes_main_scales + bytes_index + bytes_index_scales +
            bytes_wq_a + bytes_wq_a_scales + bytes_wq_b + bytes_wq_b_scales +
            bytes_wkv + bytes_wkv_scales + bytes_wo_b + bytes_wo_b_scales +
            bytes_index_wq_b + bytes_index_wq_b_scales,
        0x3Fu);
    const auto read8_before = read8;
    std::size_t byte_offset = 0;
    parts.history.main_packed = {read8.data() + byte_offset, bytes_main};
    byte_offset += bytes_main;
    parts.history.main_scales = {read8.data() + byte_offset,
                                 bytes_main_scales};
    byte_offset += bytes_main_scales;
    parts.history.index.packed = {read8.data() + byte_offset, bytes_index};
    byte_offset += bytes_index;
    parts.history.index.scales = {read8.data() + byte_offset,
                                  bytes_index_scales};
    byte_offset += bytes_index_scales;
    parts.params.projection.wq_a.w_codes = {read8.data() + byte_offset,
                                            bytes_wq_a};
    byte_offset += bytes_wq_a;
    parts.params.projection.wq_a.scale_b = {read8.data() + byte_offset,
                                            bytes_wq_a_scales};
    byte_offset += bytes_wq_a_scales;
    parts.params.projection.wq_b.w_codes = {read8.data() + byte_offset,
                                            bytes_wq_b};
    byte_offset += bytes_wq_b;
    parts.params.projection.wq_b.scale_b = {read8.data() + byte_offset,
                                            bytes_wq_b_scales};
    byte_offset += bytes_wq_b_scales;
    parts.params.projection.wkv.w_codes = {read8.data() + byte_offset,
                                           bytes_wkv};
    byte_offset += bytes_wkv;
    parts.params.projection.wkv.scale_b = {read8.data() + byte_offset,
                                           bytes_wkv_scales};
    byte_offset += bytes_wkv_scales;
    parts.params.output_projection.wo_b.w_codes = {read8.data() + byte_offset,
                                                   bytes_wo_b};
    byte_offset += bytes_wo_b;
    parts.params.output_projection.wo_b.scale_b = {read8.data() + byte_offset,
                                                   bytes_wo_b_scales};
    byte_offset += bytes_wo_b_scales;
    parts.params.indexer.wq_b.w_codes = {read8.data() + byte_offset,
                                         bytes_index_wq_b};
    byte_offset += bytes_index_wq_b;
    parts.params.indexer.wq_b.scale_b = {read8.data() + byte_offset,
                                         bytes_index_wq_b_scales};
    std::vector<std::uint32_t> read32(inputs.shape.heads, 0x3F800000u);
    const auto read32_before = read32;
    parts.params.sink = read32;

    const Result result = invoke(parts, true);
    check_result(parts, arena, result);
    require(read16 == read16_before && read8 == read8_before &&
                read32 == read32_before,
            "adjacent read-only material was changed");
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
    const std::size_t blocks = inputs.geo.block_limit;
    const std::size_t candidate_values =
        inputs.geo.candidate_rows * inputs.shape.head_dim;
    require(prefix_written(arena.work_selected, selected, kFillI32) &&
                prefix_written(arena.work_candidate_blocks, blocks,
                               kFillI32) &&
                fx::prefix_equal(arena.index_selected, arena.work_selected,
                                 selected) &&
                fx::prefix_equal(arena.index_candidate_blocks,
                                 arena.work_candidate_blocks, blocks),
            "late failure did not prove both selection staging buffers");
    require(prefix_written(arena.candidates_bf16, candidate_values, kFill16) &&
                prefix_written(arena.indices, inputs.geo.slots, kFillI32) &&
                prefix_written(arena.attention_bf16, inputs.geo.q_count,
                               kFill16) &&
                prefix_written(arena.inverse_bf16, inputs.geo.q_count,
                               kFill16),
            "late failure did not reach candidates, indices, attention and "
            "inverse");
    require(fx::any_not_fill(arena.wo_a_accumulator_bits, inputs.geo.middle,
                             fx::kFill32),
            "late failure did not start the wo_a accumulator stage");
  }
}

void range_contract() {
  stage("address, byte and count metadata");
  std::uint64_t valid[8] = {};
  const auto address = reinterpret_cast<std::uintptr_t>(valid);
  detail::check_ratio1_attention_range(address, 8, sizeof(std::uint64_t));
  detail::check_ratio1_attention_range(address, 0, 4);
  rejects_invalid([] {
    detail::check_ratio1_attention_range(
        std::numeric_limits<std::uintptr_t>::max() - 1, 2, 1);
  });
  rejects_invalid([] {
    detail::check_ratio1_attention_range(
        std::numeric_limits<std::uintptr_t>::max() / 2,
        std::numeric_limits<std::size_t>::max() / 2, 4);
  });
  rejects_invalid([address] {
    detail::check_ratio1_attention_range(
        address, std::numeric_limits<std::size_t>::max(), sizeof(std::uint16_t));
  });
  rejects_invalid([address] {
    detail::check_ratio1_attention_range(
        address, std::numeric_limits<std::size_t>::max() / 4 + 1,
        sizeof(std::uint32_t));
  });
  rejects_invalid([address] {
    detail::check_ratio1_attention_range(address, 1, 0);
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
    Inputs inputs(FixtureShape{}, 0);
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    without_allocations([&] { invoke(parts, true); });
  }
  {
    Inputs inputs(FixtureShape{32, 32, 2, 96, 2, 32, 2, 96}, 7);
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
  const fx::MxcsrRestore restore;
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
  require(fx::any_not_fill(base_ordinary.hidden_out,
                           base_ordinary_input.shape.dim, kFill16) &&
              fx::any_not_fill(base_traced.hidden_out,
                               base_traced_input.shape.dim, kFill16),
          "baseline formal outputs are not all non-sentinel");

  for (const unsigned mode : kModes) {
    const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | mode;
    std::cout << "P0058 environment: mxcsr=" << std::hex << setting << std::dec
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
    const Result result = invoke(parts, true, 12288);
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
    std::cerr << "ratio1_attention_contract: expected --suite "
                 "{contract|environment|certification}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment" &&
      suite != "certification") {
    std::cerr << "ratio1_attention_contract: unknown or empty suite\n";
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
    std::cerr << "P0058 ratio-1 attention " << suite << ": " << error.what()
              << '\n';
    return 1;
  }
  std::cout << "P0058 ratio-1 attention " << suite << " suite passed\n";
  return 0;
}
