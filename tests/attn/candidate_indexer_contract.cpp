// P0055 candidate indexer metadata, storage, failure, range, resource and
// environment contract suite. The private 32/64/64 row and 32/32/2/64
// retrieval shapes perform real arithmetic; the public model shape is covered
// by the public consumer. The pure block helper is exercised directly on large
// synthetic score vectors without rerunning the Q history.

#include "candidate_indexer_detail.h"
#include "candidate_indexer_production_fixture.h"
#include "df/attn/candidate_indexer.h"
#include "df/attn/ratio1_index_k.h"
#include "ratio1_index_k_detail.h"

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
namespace detail = df::attn::detail;
using candidate_indexer_test::CandidateArena;
using candidate_indexer_test::CandidateInputs;
using candidate_indexer_test::CandidateShape;
using candidate_indexer_test::PoolArena;
using candidate_indexer_test::Ratio1Arena;
using candidate_indexer_test::Ratio1Inputs;
using candidate_indexer_test::Ratio1Shape;
using candidate_indexer_test::kBlockSize;
using candidate_indexer_test::kFill16;
using candidate_indexer_test::kFill32;
using candidate_indexer_test::kFill8;
using candidate_indexer_test::kPad;
using candidate_indexer_test::kRope;
using candidate_indexer_test::kTopkBlocks;
using Ratio1Trace = detail::Ratio1IndexKTrace;
using CandidateTrace = detail::CandidateIndexerTrace;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

struct TestFailure : std::logic_error {
  using std::logic_error::logic_error;
};

void require(bool condition, std::string_view message) {
  if (!condition) throw TestFailure(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0055 contract: " << name << '\n' << std::flush;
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
          "successful candidate-indexer consumption allocated storage");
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
            "candidate indexer changed the floating-point environment on failure");
    throw;
  }
  const bool unchanged = _mm_getcsr() == setting;
  _mm_setcsr(previous);
  require(unchanged,
          "candidate indexer changed the floating-point environment");
}

struct Ratio1Parts {
  std::span<const std::uint16_t> x;
  attn::Ratio1IndexKParams params;
  attn::Ratio1IndexKWorkspace work;
  std::span<std::uint8_t> packed, scales;
  Ratio1Trace trace;
  detail::Ratio1IndexKShape shape;
  std::uint32_t position = 0;
};

Ratio1Parts make_parts(const Ratio1Inputs& inputs, Ratio1Arena& arena) {
  Ratio1Parts parts;
  parts.x = inputs.x_span();
  parts.params = inputs.params();
  parts.work = arena.workspace();
  parts.packed = arena.packed_out();
  parts.scales = arena.scales_out();
  parts.trace = arena.trace<Ratio1Trace>();
  parts.shape = arena.shape_value<detail::Ratio1IndexKShape>();
  parts.position = inputs.position;
  return parts;
}

attn::Ratio1IndexKRow invoke_ratio1(const Ratio1Parts& parts,
                                    const Ratio1Trace* trace,
                                    unsigned budget = 12288,
                                    bool by_value = true) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before, "one ratio-1 call changed MXCSR");
  };
  try {
    attn::Ratio1IndexKRow result{};
    if (trace != nullptr && by_value)
      result = detail::trace_ratio1_index_k(
          parts.x, parts.position, parts.params, parts.work, parts.packed,
          parts.scales, *trace, parts.shape, budget);
    else
      result = detail::evaluate_ratio1_index_k(
          parts.x, parts.position, parts.params, parts.work, parts.packed,
          parts.scales, trace, parts.shape, budget);
    unchanged();
    return result;
  } catch (...) {
    unchanged();
    throw;
  }
}

struct CandidateParts {
  std::span<const std::uint16_t> x, qr;
  attn::FullIndexerHistory history;
  attn::FullIndexerParams params;
  attn::CandidateIndexerWorkspace work;
  std::span<std::int32_t> selected, blocks;
  CandidateTrace trace;
  detail::CandidateIndexerShape shape;
  std::uint32_t position = 0;
};

CandidateParts make_parts(const CandidateInputs& inputs,
                          CandidateArena& arena) {
  CandidateParts parts;
  parts.x = inputs.x_span();
  parts.qr = inputs.qr_span();
  parts.history = inputs.history();
  parts.params = inputs.params();
  parts.work = arena.workspace();
  parts.selected = arena.selected_out();
  parts.blocks = arena.blocks_out();
  parts.trace = arena.trace<CandidateTrace>();
  parts.shape = arena.shape_value<detail::CandidateIndexerShape>();
  parts.position = inputs.position;
  return parts;
}

attn::CandidateIndexerOutput invoke_candidate(const CandidateParts& parts,
                                              const CandidateTrace* trace,
                                              unsigned budget = 12288,
                                              bool by_value = true) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before, "one candidate call changed MXCSR");
  };
  try {
    attn::CandidateIndexerOutput result{};
    if (trace != nullptr && by_value)
      result = detail::trace_candidate_indexer(
          parts.x, parts.qr, parts.position, parts.history, parts.params,
          parts.work, parts.selected, parts.blocks, *trace, parts.shape,
          budget);
    else
      result = detail::evaluate_candidate_indexer(
          parts.x, parts.qr, parts.position, parts.history, parts.params,
          parts.work, parts.selected, parts.blocks, trace, parts.shape,
          budget);
    unchanged();
    return result;
  } catch (...) {
    unchanged();
    throw;
  }
}

void check_ratio1_success(const Ratio1Inputs& inputs, const Ratio1Arena& arena,
                          const attn::Ratio1IndexKRow& row) {
  require(row.position == inputs.position,
          "private ratio-1 row position is unexpected");
  require(row.packed.data() == arena.out_packed.data() &&
              row.packed.size() == inputs.shape.index_head_dim / 2,
          "private ratio-1 packed descriptor does not borrow the formal prefix");
  require(row.scales.data() == arena.out_scales.data() &&
              row.scales.size() == inputs.shape.index_head_dim / 32,
          "private ratio-1 scale descriptor does not borrow the formal prefix");
  require(candidate_indexer_test::prefix_equal(
              arena.out_packed, arena.work_packed,
              inputs.shape.index_head_dim / 2) &&
              candidate_indexer_test::prefix_equal(
                  arena.out_scales, arena.work_scales,
                  inputs.shape.index_head_dim / 32),
          "ratio-1 formal prefix differs from the same-call workspace");
}

void check_both_ratio1(const Ratio1Inputs& ordinary_input,
                       const Ratio1Inputs& traced_input, Ratio1Arena& ordinary,
                       Ratio1Arena& traced, std::size_t expected_budget) {
  const Ratio1Inputs ordinary_before = ordinary_input;
  const Ratio1Inputs traced_before = traced_input;
  Ratio1Parts ordinary_parts = make_parts(ordinary_input, ordinary);
  Ratio1Parts traced_parts = make_parts(traced_input, traced);
  const auto ordinary_row = invoke_ratio1(ordinary_parts, nullptr);
  const auto traced_row =
      invoke_ratio1(traced_parts, &traced_parts.trace, expected_budget);
  check_ratio1_success(ordinary_input, ordinary, ordinary_row);
  check_ratio1_success(traced_input, traced, traced_row);
  require(ordinary_input.readonly_equal(ordinary_before) &&
              traced_input.readonly_equal(traced_before),
          "successful ratio-1 call changed read-only material");
  require(ordinary.workspace_equal(traced) && ordinary.output_equal(traced),
          "ordinary and traced ratio-1 calls disagree");
  require(ordinary.tails_intact() && traced.tails_intact(),
          "successful ratio-1 call changed an unused tail");
  require(!candidate_indexer_test::any_not_fill(
              ordinary.tr_projected, ordinary.shape.head_dim, kFill16) &&
              !candidate_indexer_test::any_not_fill(
                  ordinary.tr_latent, ordinary.shape.head_dim, kFill16) &&
              !candidate_indexer_test::any_not_fill(
                  ordinary.tr_index_projected, ordinary.shape.index_head_dim,
                  kFill16) &&
              !candidate_indexer_test::any_not_fill(
                  ordinary.tr_index_normalized,
                  ordinary.shape.index_head_dim, kFill16) &&
              !candidate_indexer_test::any_not_fill(
                  ordinary.tr_index_rotated, ordinary.shape.index_head_dim,
                  kFill16),
          "ordinary ratio-1 call wrote an observation");
  require(candidate_indexer_test::prefix_equal(
              traced.tr_projected, traced.work_projected,
              traced.shape.head_dim) &&
              candidate_indexer_test::prefix_equal(
                  traced.tr_latent, traced.work_latent,
                  traced.shape.head_dim) &&
              candidate_indexer_test::prefix_equal(
                  traced.tr_index_projected, traced.work_index_projected,
                  traced.shape.index_head_dim) &&
              candidate_indexer_test::prefix_equal(
                  traced.tr_index_normalized, traced.work_index_normalized,
                  traced.shape.index_head_dim) &&
              candidate_indexer_test::prefix_equal(
                  traced.tr_index_rotated, traced.work_index_rotated,
                  traced.shape.index_head_dim),
          "ratio-1 trace seams differ from the same-call workspace");
  require(candidate_indexer_test::any_not_fill(
              ordinary.work_projected, ordinary.shape.head_dim, kFill16),
          "successful ratio-1 call left the projection untouched");
}

void check_candidate_pool(const CandidateInputs& inputs,
                          const CandidateArena& arena,
                          const attn::CandidateIndexerOutput& output) {
  const std::size_t rows = inputs.rows();
  const std::size_t expected_selected = std::min<std::size_t>(attn::kFullIndexerTopk, rows);
  const std::size_t block_count = inputs.block_count();
  const std::size_t block_limit = inputs.block_limit();
  require(output.selected.data() == arena.out_selected.data() &&
              output.selected.size() == expected_selected,
          "selected descriptor does not borrow the formal prefix");
  require(output.pool.blocks.data() == arena.out_blocks.data() &&
              output.pool.blocks.size() == block_limit,
          "pool descriptor does not borrow the formal prefix");
  require(output.pool.position == inputs.position,
          "pool position is unexpected");
  require(output.pool.visible_rows == rows,
          "pool visible rows are unexpected");
  for (std::size_t index = 0; index < expected_selected; ++index) {
    const std::int32_t slot = output.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < rows,
            "selection contains an out-of-range slot");
    if (index != 0)
      require(output.selected[index - 1] < slot,
              "selection is not strictly ascending");
  }
  if (rows <= attn::kFullIndexerTopk)
    for (std::size_t index = 0; index < expected_selected; ++index)
      require(output.selected[index] == static_cast<std::int32_t>(index),
              "complete visible history was not returned in slot order");
  for (std::size_t index = 0; index < block_limit; ++index) {
    const std::int32_t block = output.pool.blocks[index];
    require(block >= 0 && static_cast<std::size_t>(block) < block_count,
            "pool contains an out-of-range block");
    if (index != 0)
      require(output.pool.blocks[index - 1] < block,
              "pool is not strictly ascending");
  }
  require(std::find(output.pool.blocks.begin(), output.pool.blocks.end(),
                    static_cast<std::int32_t>(block_count - 1)) !=
              output.pool.blocks.end(),
          "pool did not pin the latest visible block");
  require(candidate_indexer_test::any_not_fill(arena.work_score, rows, kFill16),
          "successful candidate call left every score untouched");
  require(candidate_indexer_test::prefix_equal(
              arena.out_selected, arena.work_selected, expected_selected) &&
              candidate_indexer_test::prefix_equal(
                  arena.out_blocks, arena.work_candidate_blocks, block_limit),
          "candidate formal prefix differs from the same-call workspace");
}

void check_both_candidate(const CandidateInputs& ordinary_input,
                          const CandidateInputs& traced_input,
                          CandidateArena& ordinary, CandidateArena& traced) {
  const CandidateInputs ordinary_before = ordinary_input;
  const CandidateInputs traced_before = traced_input;
  CandidateParts ordinary_parts = make_parts(ordinary_input, ordinary);
  CandidateParts traced_parts = make_parts(traced_input, traced);
  const auto ordinary_output = invoke_candidate(ordinary_parts, nullptr);
  const auto traced_output =
      invoke_candidate(traced_parts, &traced_parts.trace);
  check_candidate_pool(ordinary_input, ordinary, ordinary_output);
  check_candidate_pool(traced_input, traced, traced_output);
  require(ordinary_input.readonly_equal(ordinary_before) &&
              traced_input.readonly_equal(traced_before),
          "successful candidate call changed read-only material");
  require(ordinary.workspace_equal(traced) && ordinary.output_equal(traced),
          "ordinary and traced candidate calls disagree");
  require(ordinary.tails_intact() && traced.tails_intact(),
          "successful candidate call changed an unused tail");
  const std::size_t q_width =
      traced.shape.heads * traced.shape.index_head_dim;
  require(!candidate_indexer_test::any_not_fill(
              ordinary.tr_q_projected, q_width, kFill16) &&
              !candidate_indexer_test::any_not_fill(
                  ordinary.tr_q_rotated, q_width, kFill16) &&
              !candidate_indexer_test::any_not_fill(
                  ordinary.tr_q_packed, q_width / 2, kFill8) &&
              !candidate_indexer_test::any_not_fill(
                  ordinary.tr_q_scales, q_width / 32, kFill8) &&
              !candidate_indexer_test::any_not_fill(
                  ordinary.tr_weights_projected, ordinary.shape.heads,
                  kFill16) &&
              !candidate_indexer_test::any_not_fill(
                  ordinary.tr_weights_scaled, ordinary.shape.heads, kFill16) &&
              !candidate_indexer_test::any_not_fill(
                  ordinary.tr_score, ordinary.rows, kFill16) &&
              !candidate_indexer_test::any_not_fill(
                  ordinary.tr_block_score, ordinary.block_count, kFill16),
          "ordinary candidate call wrote an observation");
  require(candidate_indexer_test::prefix_equal(
              traced.tr_q_projected, traced.work_projected, q_width) &&
              candidate_indexer_test::prefix_equal(
                  traced.tr_q_rotated, traced.work_rotated, q_width) &&
              candidate_indexer_test::prefix_equal(
                  traced.tr_q_packed, traced.work_q_packed, q_width / 2) &&
              candidate_indexer_test::prefix_equal(
                  traced.tr_q_scales, traced.work_q_scales, q_width / 32) &&
              candidate_indexer_test::prefix_equal(
                  traced.tr_weights_projected, traced.work_weights_projected,
                  traced.shape.heads) &&
              candidate_indexer_test::prefix_equal(
                  traced.tr_weights_scaled, traced.work_weights_scaled,
                  traced.shape.heads) &&
              candidate_indexer_test::prefix_equal(
                  traced.tr_score, traced.work_score, traced.rows) &&
              candidate_indexer_test::prefix_equal(
                  traced.tr_block_score, traced.work_block_score,
                  traced.block_count),
          "candidate trace seams differ from the same-call workspace");
}

void success_contract() {
  for (const std::uint32_t position : {0u, 7u, 131u}) {
    Ratio1Inputs ordinary_input(Ratio1Shape{}, position);
    Ratio1Inputs traced_input(Ratio1Shape{}, position);
    Ratio1Arena ordinary(ordinary_input), traced(traced_input);
    ordinary.reset();
    traced.reset();
    check_both_ratio1(ordinary_input, traced_input, ordinary, traced, 12288);
  }
  for (const std::uint32_t position : {0u, 1u, 7u, 131u}) {
    CandidateInputs ordinary_input(CandidateShape{}, position);
    CandidateInputs traced_input(CandidateShape{}, position);
    CandidateArena ordinary(ordinary_input), traced(traced_input);
    ordinary.reset();
    traced.reset();
    check_both_candidate(ordinary_input, traced_input, ordinary, traced);
  }

  for (const std::size_t index_head_dim : {std::size_t{64},
                                           std::size_t{96}}) {
    Ratio1Inputs ordinary_input(Ratio1Shape{32, 64, index_head_dim});
    Ratio1Inputs traced_input(Ratio1Shape{32, 64, index_head_dim});
    Ratio1Arena ordinary(ordinary_input), traced(traced_input);
    ordinary.reset();
    traced.reset();
    check_both_ratio1(ordinary_input, traced_input, ordinary, traced, 12288);

    CandidateInputs candidate_ordinary(CandidateShape{32, 32, 2, index_head_dim});
    CandidateInputs candidate_traced(CandidateShape{32, 32, 2, index_head_dim});
    CandidateArena candidate_arena(candidate_ordinary);
    CandidateArena candidate_traced_arena(candidate_traced);
    candidate_arena.reset();
    candidate_traced_arena.reset();
    check_both_candidate(candidate_ordinary, candidate_traced, candidate_arena,
                         candidate_traced_arena);
  }

  {
    Ratio1Inputs inputs;
    Ratio1Arena arena(inputs);
    arena.reset();
    Ratio1Parts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.packed = arena.packed_out_exact();
    parts.scales = arena.scales_out_exact();
    parts.trace = arena.trace_exact<Ratio1Trace>();
    const auto row = invoke_ratio1(parts, &parts.trace);
    check_ratio1_success(inputs, arena, row);
    require(arena.tails_intact(),
            "exact-capacity row descriptors changed a tail");
  }
  {
    CandidateInputs inputs;
    CandidateArena arena(inputs);
    arena.reset();
    CandidateParts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.selected = arena.selected_out_exact();
    parts.blocks = arena.blocks_out_exact();
    parts.trace = arena.trace_exact<CandidateTrace>();
    const auto output = invoke_candidate(parts, &parts.trace);
    check_candidate_pool(inputs, arena, output);
    require(arena.tails_intact(),
            "exact-capacity candidate descriptors changed a tail");
  }
  {
    Ratio1Inputs pointer_input, value_input;
    Ratio1Arena pointer_arena(pointer_input), value_arena(value_input);
    pointer_arena.reset();
    value_arena.reset();
    Ratio1Parts pointer_parts = make_parts(pointer_input, pointer_arena);
    Ratio1Parts value_parts = make_parts(value_input, value_arena);
    const auto pointer_row =
        invoke_ratio1(pointer_parts, &pointer_parts.trace, 12288, false);
    const auto value_row =
        invoke_ratio1(value_parts, &value_parts.trace, 12288, true);
    check_ratio1_success(pointer_input, pointer_arena, pointer_row);
    check_ratio1_success(value_input, value_arena, value_row);
    require(pointer_arena.full_equal(value_arena),
            "pointer and by-value ratio-1 trace entries disagree");
  }
  {
    CandidateInputs pointer_input, value_input;
    CandidateArena pointer_arena(pointer_input), value_arena(value_input);
    pointer_arena.reset();
    value_arena.reset();
    CandidateParts pointer_parts = make_parts(pointer_input, pointer_arena);
    CandidateParts value_parts = make_parts(value_input, value_arena);
    const auto pointer_output =
        invoke_candidate(pointer_parts, &pointer_parts.trace, 12288, false);
    const auto value_output =
        invoke_candidate(value_parts, &value_parts.trace, 12288, true);
    check_candidate_pool(pointer_input, pointer_arena, pointer_output);
    check_candidate_pool(value_input, value_arena, value_output);
    require(pointer_arena.full_equal(value_arena),
            "pointer and by-value candidate trace entries disagree");
  }
  {
    Ratio1Inputs inputs(Ratio1Shape{32, 64, 96});
    Ratio1Arena arena(inputs);
    arena.reset();
    Ratio1Parts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.packed = arena.packed_out_exact();
    parts.scales = arena.scales_out_exact();
    const auto row = invoke_ratio1(parts, nullptr);
    check_ratio1_success(inputs, arena, row);
  }
  {
    CandidateInputs inputs(CandidateShape{}, 1025);
    CandidateArena arena(inputs);
    arena.reset();
    CandidateParts parts = make_parts(inputs, arena);
    const auto output = invoke_candidate(parts, nullptr);
    require(output.selected.size() == attn::kFullIndexerTopk,
            "over-top-k candidate call returned the wrong count");
    check_candidate_pool(inputs, arena, output);
  }
  {
    Ratio1Inputs ordinary_input(Ratio1Shape{32, 64, 160});
    Ratio1Inputs traced_input(Ratio1Shape{32, 64, 160});
    Ratio1Arena ordinary(ordinary_input), traced(traced_input);
    ordinary.reset();
    traced.reset();
    check_both_ratio1(ordinary_input, traced_input, ordinary, traced, 12288);
  }
  {
    CandidateInputs candidate_inputs(CandidateShape{32, 32, 2, 64});
    CandidateArena candidate_arena(candidate_inputs);
    candidate_arena.reset();
    CandidateParts candidate_parts = make_parts(candidate_inputs,
                                                candidate_arena);
    candidate_parts.shape.index_head_dim = 160;
    rejects_overflow([&] { invoke_candidate(candidate_parts,
                                            &candidate_parts.trace); });
  }
}

template <class Mutate>
void rejected_ratio1_with(std::string_view label, bool observed,
                          Mutate mutate) {
  Ratio1Inputs inputs;
  Ratio1Arena arena(inputs);
  inputs.reset();
  arena.reset();
  Ratio1Parts parts = make_parts(inputs, arena);
  mutate(inputs, arena, parts);
  const Ratio1Inputs before_input = inputs;
  const Ratio1Arena before_arena = arena;
  try {
    rejects_invalid(
        [&] { invoke_ratio1(parts, observed ? &parts.trace : nullptr); });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(before_input),
          std::string(label) + " changed read-only input");
  require(arena.full_equal(before_arena),
          std::string(label) + " changed caller storage");
}

template <class Mutate>
void rejected_candidate_with(std::string_view label, bool observed,
                             Mutate mutate) {
  CandidateInputs inputs;
  CandidateArena arena(inputs);
  inputs.reset();
  arena.reset();
  CandidateParts parts = make_parts(inputs, arena);
  mutate(inputs, arena, parts);
  const CandidateInputs before_input = inputs;
  const CandidateArena before_arena = arena;
  try {
    rejects_invalid(
        [&] { invoke_candidate(parts, observed ? &parts.trace : nullptr); });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(before_input),
          std::string(label) + " changed read-only input");
  require(arena.full_equal(before_arena),
          std::string(label) + " changed caller storage");
}

void rejected_ratio1_budget(std::string_view label, bool observed,
                            unsigned budget) {
  Ratio1Inputs inputs;
  Ratio1Arena arena(inputs);
  inputs.reset();
  arena.reset();
  Ratio1Parts parts = make_parts(inputs, arena);
  const Ratio1Inputs before_input = inputs;
  const Ratio1Arena before_arena = arena;
  try {
    rejects_invalid([&] {
      invoke_ratio1(parts, observed ? &parts.trace : nullptr, budget);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(before_input) &&
              arena.full_equal(before_arena),
          std::string(label) + " changed caller storage");
}

void rejected_candidate_budget(std::string_view label, bool observed,
                               unsigned budget) {
  CandidateInputs inputs;
  CandidateArena arena(inputs);
  inputs.reset();
  arena.reset();
  CandidateParts parts = make_parts(inputs, arena);
  const CandidateInputs before_input = inputs;
  const CandidateArena before_arena = arena;
  try {
    rejects_invalid([&] {
      invoke_candidate(parts, observed ? &parts.trace : nullptr, budget);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(before_input) &&
              arena.full_equal(before_arena),
          std::string(label) + " changed caller storage");
}

void ratio1_metadata_contract(bool observed) {
  rejected_ratio1_with("short x", observed,
                       [](Ratio1Inputs&, Ratio1Arena&, Ratio1Parts& p) {
                         p.x = p.x.first(p.x.size() - 1);
                       });
  rejected_ratio1_with("long x", observed,
                       [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
                         in.x.push_back(0);
                         p.x = {in.x.data(), in.x.size()};
                       });
  rejected_ratio1_with("short wkv", observed,
                       [](Ratio1Inputs&, Ratio1Arena&, Ratio1Parts& p) {
                         p.params.wkv_weight_bf16 =
                             p.params.wkv_weight_bf16.first(
                                 p.params.wkv_weight_bf16.size() - 1);
                       });
  rejected_ratio1_with("long wkv", observed,
                       [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
                         in.wkv.push_back(0);
                         p.params.wkv_weight_bf16 = {
                             in.wkv.data(), in.wkv.size()};
                       });
  rejected_ratio1_with("short norm", observed,
                       [](Ratio1Inputs&, Ratio1Arena&, Ratio1Parts& p) {
                         p.params.norm_weight_bf16 =
                             p.params.norm_weight_bf16.first(
                                 p.params.norm_weight_bf16.size() - 1);
                       });
  rejected_ratio1_with("long norm", observed,
                       [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
                         in.norm.push_back(0);
                         p.params.norm_weight_bf16 = {
                             in.norm.data(), in.norm.size()};
                       });
  rejected_ratio1_with("short wk", observed,
                       [](Ratio1Inputs&, Ratio1Arena&, Ratio1Parts& p) {
                         p.params.wk_weight_bf16 =
                             p.params.wk_weight_bf16.first(
                                 p.params.wk_weight_bf16.size() - 1);
                       });
  rejected_ratio1_with("long wk", observed,
                       [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
                         in.wk.push_back(0);
                         p.params.wk_weight_bf16 = {in.wk.data(), in.wk.size()};
                       });
  rejected_ratio1_with("short k_norm", observed,
                       [](Ratio1Inputs&, Ratio1Arena&, Ratio1Parts& p) {
                         p.params.k_norm_weight_bf16 =
                             p.params.k_norm_weight_bf16.first(
                                 p.params.k_norm_weight_bf16.size() - 1);
                       });
  rejected_ratio1_with("long k_norm", observed,
                       [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
                         in.k_norm.push_back(0);
                         p.params.k_norm_weight_bf16 = {
                             in.k_norm.data(), in.k_norm.size()};
                       });
  rejected_ratio1_with("short packed out", observed,
                       [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
                         p.packed = p.packed.first(
                             in.shape.index_head_dim / 2 - 1);
                       });
  rejected_ratio1_with("short scale out", observed,
                       [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
                         p.scales = p.scales.first(
                             in.shape.index_head_dim / 32 - 1);
                       });
  for (const int role : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}) {
    rejected_ratio1_with("short work", observed,
                         [role](Ratio1Inputs& in, Ratio1Arena&,
                                Ratio1Parts& p) {
                           switch (role) {
                             case 0:
                               p.work.projection.accumulator_bits =
                                   p.work.projection.accumulator_bits.first(
                                       in.shape.head_dim - 1);
                               break;
                             case 1:
                               p.work.norm.normalized_bits =
                                   p.work.norm.normalized_bits.first(
                                       in.shape.head_dim - 1);
                               break;
                             case 2:
                               p.work.norm.weighted_bits =
                                   p.work.norm.weighted_bits.first(
                                       in.shape.head_dim - 1);
                               break;
                             case 3:
                               p.work.index_projection.accumulator_bits =
                                   p.work.index_projection.accumulator_bits
                                       .first(in.shape.index_head_dim - 1);
                               break;
                             case 4:
                               p.work.index_norm.normalized_bits =
                                   p.work.index_norm.normalized_bits.first(
                                       in.shape.index_head_dim - 1);
                               break;
                             case 5:
                               p.work.index_norm.weighted_bits =
                                   p.work.index_norm.weighted_bits.first(
                                       in.shape.index_head_dim - 1);
                               break;
                             case 6:
                               p.work.rope.rotated_bits =
                                   p.work.rope.rotated_bits.first(kRope - 1);
                               break;
                             case 7:
                               p.work.projected_bf16 =
                                   p.work.projected_bf16.first(
                                       in.shape.head_dim - 1);
                               break;
                             case 8:
                               p.work.latent_bf16 =
                                   p.work.latent_bf16.first(
                                       in.shape.head_dim - 1);
                               break;
                             case 9:
                               p.work.index_projected_bf16 =
                                   p.work.index_projected_bf16.first(
                                       in.shape.index_head_dim - 1);
                               break;
                             case 10:
                               p.work.index_normalized_bf16 =
                                   p.work.index_normalized_bf16.first(
                                       in.shape.index_head_dim - 1);
                               break;
                             case 11:
                               p.work.index_rotated_bf16 =
                                   p.work.index_rotated_bf16.first(
                                       in.shape.index_head_dim - 1);
                               break;
                             case 12:
                               p.work.packed = p.work.packed.first(
                                   in.shape.index_head_dim / 2 - 1);
                               break;
                             default:
                               p.work.scales = p.work.scales.first(
                                   in.shape.index_head_dim / 32 - 1);
                               break;
                           }
                         });
  }
  if (observed) {
    rejected_ratio1_with(
        "short trace projected", observed,
        [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
          p.trace.projected_bf16 = p.trace.projected_bf16.first(
              in.shape.head_dim - 1);
        });
    rejected_ratio1_with(
        "short trace latent", observed,
        [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
          p.trace.latent_bf16 =
              p.trace.latent_bf16.first(in.shape.head_dim - 1);
        });
    rejected_ratio1_with(
        "short trace index projected", observed,
        [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
          p.trace.index_projected_bf16 =
              p.trace.index_projected_bf16.first(
                  in.shape.index_head_dim - 1);
        });
    rejected_ratio1_with(
        "short trace index normalized", observed,
        [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
          p.trace.index_normalized_bf16 =
              p.trace.index_normalized_bf16.first(
                  in.shape.index_head_dim - 1);
        });
    rejected_ratio1_with(
        "short trace index rotated", observed,
        [](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
          p.trace.index_rotated_bf16 =
              p.trace.index_rotated_bf16.first(in.shape.index_head_dim - 1);
        });
  }
  rejected_ratio1_with("position context", observed,
                       [](Ratio1Inputs&, Ratio1Arena&, Ratio1Parts& p) {
                         p.position = attn::kRatio1IndexKContext;
                       });
  rejected_ratio1_with("zero dim", observed,
                       [](Ratio1Inputs&, Ratio1Arena&, Ratio1Parts& p) {
                         p.shape.dim = 0;
                       });
  rejected_ratio1_with("zero head width", observed,
                       [](Ratio1Inputs&, Ratio1Arena&, Ratio1Parts& p) {
                         p.shape.head_dim = 0;
                       });
  rejected_ratio1_with("index head below rotary tail", observed,
                       [](Ratio1Inputs&, Ratio1Arena&, Ratio1Parts& p) {
                         p.shape.index_head_dim = 32;
                       });
  rejected_ratio1_with("misaligned index head", observed,
                       [](Ratio1Inputs&, Ratio1Arena&, Ratio1Parts& p) {
                         p.shape.index_head_dim = 65;
                       });
  for (const std::uint16_t bits :
       {std::uint16_t{0x7F80u}, std::uint16_t{0x7FC1u}}) {
    rejected_ratio1_with("late x nonfinite", observed,
                         [bits](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts&) {
                           in.x.back() = bits;
                         });
    rejected_ratio1_with("late wkv nonfinite", observed,
                         [bits](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts&) {
                           in.wkv.back() = bits;
                         });
    rejected_ratio1_with("late norm nonfinite", observed,
                         [bits](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts&) {
                           in.norm.back() = bits;
                         });
    rejected_ratio1_with("late wk nonfinite", observed,
                         [bits](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts&) {
                           in.wk.back() = bits;
                         });
    rejected_ratio1_with("late k_norm nonfinite", observed,
                         [bits](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts&) {
                           in.k_norm.back() = bits;
                         });
  }
  for (const unsigned budget : {0u, 12289u})
    rejected_ratio1_budget("invalid certification budget", observed, budget);
}

void candidate_metadata_contract(bool observed) {
  rejected_candidate_with("short x", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.x = p.x.first(p.x.size() - 1);
                          });
  rejected_candidate_with("long x", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts& p) {
                            in.x.push_back(0);
                            p.x = {in.x.data(), in.x.size()};
                          });
  rejected_candidate_with("short qr", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.qr = p.qr.first(p.qr.size() - 1);
                          });
  rejected_candidate_with("long qr", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts& p) {
                            in.qr.push_back(0);
                            p.qr = {in.qr.data(), in.qr.size()};
                          });
  rejected_candidate_with("short weights_proj", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.params.weights_proj_bf16 =
                                p.params.weights_proj_bf16.first(
                                    p.params.weights_proj_bf16.size() - 1);
                          });
  rejected_candidate_with("long weights_proj", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts& p) {
                            in.weights_proj.push_back(0);
                            p.params.weights_proj_bf16 = {
                                in.weights_proj.data(),
                                in.weights_proj.size()};
                          });
  rejected_candidate_with("short wq_codes", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.params.wq_b.w_codes =
                                p.params.wq_b.w_codes.first(
                                    p.params.wq_b.w_codes.size() - 1);
                          });
  rejected_candidate_with("long wq_codes", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts& p) {
                            in.wq_codes.push_back(0);
                            p.params.wq_b.w_codes = {
                                in.wq_codes.data(), in.wq_codes.size()};
                          });
  rejected_candidate_with("short wq_scales", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.params.wq_b.scale_b =
                                p.params.wq_b.scale_b.first(
                                    p.params.wq_b.scale_b.size() - 1);
                          });
  rejected_candidate_with("long wq_scales", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts& p) {
                            in.wq_scales.push_back(127);
                            p.params.wq_b.scale_b = {
                                in.wq_scales.data(), in.wq_scales.size()};
                          });
  rejected_candidate_with("short history packed", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.history.packed =
                                p.history.packed.first(
                                    p.history.packed.size() - 1);
                          });
  rejected_candidate_with("long history packed", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts& p) {
                            in.history_packed.push_back(0);
                            p.history.packed = {
                                in.history_packed.data(),
                                in.history_packed.size()};
                          });
  rejected_candidate_with("short history scales", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.history.scales =
                                p.history.scales.first(
                                    p.history.scales.size() - 1);
                          });
  rejected_candidate_with("long history scales", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts& p) {
                            in.history_scales.push_back(127);
                            p.history.scales = {
                                in.history_scales.data(),
                                in.history_scales.size()};
                          });
  rejected_candidate_with("wq row count", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.params.wq_b.n -= 32;
                          });
  rejected_candidate_with("wq column count", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.params.wq_b.k += 32;
                          });
  rejected_candidate_with("wq row count overflow", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.params.wq_b.n =
                                std::numeric_limits<std::size_t>::max();
                          });
  rejected_candidate_with("wq column count overflow", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.params.wq_b.k =
                                std::numeric_limits<std::size_t>::max();
                          });
  rejected_candidate_with("short selected out", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts& p) {
                            p.selected =
                                p.selected.first(in.capacity() - 1);
                          });
  rejected_candidate_with("short blocks out", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts& p) {
                            p.blocks =
                                p.blocks.first(in.block_limit() - 1);
                          });
  for (const int role : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
                         15}) {
    rejected_candidate_with("short work", observed,
                            [role](CandidateInputs& in, CandidateArena&,
                                   CandidateParts& p) {
                              const std::size_t q_width =
                                  in.shape.heads * in.shape.index_head_dim;
                              switch (role) {
                                case 0:
                                  p.work.indexer.q_projection.input_codes =
                                      p.work.indexer.q_projection.input_codes
                                          .first(in.shape.q_rank - 1);
                                  break;
                                case 1:
                                  p.work.indexer.q_projection.input_scales =
                                      p.work.indexer.q_projection.input_scales
                                          .first(in.shape.q_rank / 32 - 1);
                                  break;
                                case 2:
                                  p.work.indexer.weights_projection
                                      .accumulator_bits =
                                      p.work.indexer.weights_projection
                                          .accumulator_bits.first(
                                              in.shape.heads - 1);
                                  break;
                                case 3:
                                  p.work.indexer.q_rope.rotated_bits =
                                      p.work.indexer.q_rope.rotated_bits
                                          .first(kRope - 1);
                                  break;
                                case 4:
                                  p.work.indexer.q_projected_bf16 =
                                      p.work.indexer.q_projected_bf16.first(
                                          q_width - 1);
                                  break;
                                case 5:
                                  p.work.indexer.q_rotated_bf16 =
                                      p.work.indexer.q_rotated_bf16.first(
                                          q_width - 1);
                                  break;
                                case 6:
                                  p.work.indexer.q_reconstructed_bf16 =
                                      p.work.indexer.q_reconstructed_bf16
                                          .first(q_width - 1);
                                  break;
                                case 7:
                                  p.work.indexer.q_packed =
                                      p.work.indexer.q_packed.first(
                                          q_width / 2 - 1);
                                  break;
                                case 8:
                                  p.work.indexer.q_scales =
                                      p.work.indexer.q_scales.first(
                                          q_width / 32 - 1);
                                  break;
                                case 9:
                                  p.work.indexer.weights_projected_bf16 =
                                      p.work.indexer.weights_projected_bf16
                                          .first(in.shape.heads - 1);
                                  break;
                                case 10:
                                  p.work.indexer.weights_scaled_bf16 =
                                      p.work.indexer.weights_scaled_bf16
                                          .first(in.shape.heads - 1);
                                  break;
                                case 11:
                                  p.work.indexer.k_row_bf16 =
                                      p.work.indexer.k_row_bf16.first(
                                          in.shape.index_head_dim - 1);
                                  break;
                                case 12:
                                  p.work.indexer.score_bf16 =
                                      p.work.indexer.score_bf16.first(
                                          in.rows() - 1);
                                  break;
                                case 13:
                                  p.work.indexer.selected =
                                      p.work.indexer.selected.first(
                                          in.capacity() - 1);
                                  break;
                                case 14:
                                  p.work.block_score_bf16 =
                                      p.work.block_score_bf16.first(
                                          in.block_count() - 1);
                                  break;
                                default:
                                  p.work.candidate_blocks =
                                      p.work.candidate_blocks.first(
                                          in.block_limit() - 1);
                                  break;
                              }
                            });
  }
  if (observed) {
    rejected_candidate_with(
        "short trace q_projected", observed,
        [](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
          p.trace.q_projected_bf16 = p.trace.q_projected_bf16.first(
              in.shape.heads * in.shape.index_head_dim - 1);
        });
    rejected_candidate_with(
        "short trace q_rotated", observed,
        [](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
          p.trace.q_rotated_bf16 = p.trace.q_rotated_bf16.first(
              in.shape.heads * in.shape.index_head_dim - 1);
        });
    rejected_candidate_with(
        "short trace q_packed", observed,
        [](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
          p.trace.q_packed = p.trace.q_packed.first(
              in.shape.heads * in.shape.index_head_dim / 2 - 1);
        });
    rejected_candidate_with(
        "short trace q_scales", observed,
        [](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
          p.trace.q_scales = p.trace.q_scales.first(
              in.shape.heads * in.shape.index_head_dim / 32 - 1);
        });
    rejected_candidate_with("short trace weights", observed,
                            [](CandidateInputs& in, CandidateArena&,
                               CandidateParts& p) {
                              p.trace.weights_projected_bf16 =
                                  p.trace.weights_projected_bf16.first(
                                      in.shape.heads - 1);
                            });
    rejected_candidate_with("short trace scaled weights", observed,
                            [](CandidateInputs& in, CandidateArena&,
                               CandidateParts& p) {
                              p.trace.weights_scaled_bf16 =
                                  p.trace.weights_scaled_bf16.first(
                                      in.shape.heads - 1);
                            });
    rejected_candidate_with("short trace score", observed,
                            [](CandidateInputs& in, CandidateArena&,
                               CandidateParts& p) {
                              p.trace.score_bf16 =
                                  p.trace.score_bf16.first(in.rows() - 1);
                            });
    rejected_candidate_with("short trace block score", observed,
                            [](CandidateInputs& in, CandidateArena&,
                               CandidateParts& p) {
                              p.trace.block_score_bf16 =
                                  p.trace.block_score_bf16.first(
                                      in.block_count() - 1);
                            });
  }
  rejected_candidate_with("position context", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.position = attn::kFullIndexerContext;
                          });
  rejected_candidate_with("zero dim", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) { p.shape.dim = 0; });
  rejected_candidate_with("misaligned q_rank", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) { p.shape.q_rank = 31; });
  rejected_candidate_with("zero heads", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) { p.shape.heads = 0; });
  rejected_candidate_with("index head below rotary tail", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.shape.index_head_dim = 32;
                          });
  rejected_candidate_with("misaligned index head", observed,
                          [](CandidateInputs&, CandidateArena&,
                             CandidateParts& p) {
                            p.shape.index_head_dim = 65;
                          });
  for (const std::uint16_t bits :
       {std::uint16_t{0x7F80u}, std::uint16_t{0x7FC1u}}) {
    rejected_candidate_with("late x nonfinite", observed,
                            [bits](CandidateInputs& in, CandidateArena&,
                                   CandidateParts&) { in.x.back() = bits; });
    rejected_candidate_with("late qr nonfinite", observed,
                            [bits](CandidateInputs& in, CandidateArena&,
                                   CandidateParts&) { in.qr.back() = bits; });
    rejected_candidate_with("late weights nonfinite", observed,
                            [bits](CandidateInputs& in, CandidateArena&,
                                   CandidateParts&) {
                              in.weights_proj.back() = bits;
                            });
  }
  for (const std::uint8_t code : {std::uint8_t{0x7Fu},
                                  std::uint8_t{0xFFu}}) {
    rejected_candidate_with("late wq code NaN", observed,
                            [code](CandidateInputs& in, CandidateArena&,
                                   CandidateParts&) {
                              in.wq_codes.back() = code;
                            });
  }
  rejected_candidate_with("late wq scale NaN", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts&) { in.wq_scales.back() = 0xFFu; });
  rejected_candidate_with("late history scale NaN", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts&) {
                            in.history_scales.back() = 0xFFu;
                          });
  rejected_candidate_with("late history reconstructs Inf", observed,
                          [](CandidateInputs& in, CandidateArena&,
                             CandidateParts&) {
                            in.history_packed[0] = 0x77u;
                            in.history_scales[0] = 0xFEu;
                          });
  for (const unsigned budget : {0u, 12289u})
    rejected_candidate_budget("invalid certification budget", observed, budget);
}

void metadata_contract() {
  for (const bool observed : {false, true}) {
    ratio1_metadata_contract(observed);
    candidate_metadata_contract(observed);
  }
}

void preflight_contract() {
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  const std::size_t page_bytes = static_cast<std::size_t>(page);
  const std::size_t mapping_bytes = 4 * page_bytes;
  void* guarded = ::mmap(nullptr, mapping_bytes, PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  const auto* raw16 = static_cast<const std::uint16_t*>(guarded);
  const auto* raw8 = static_cast<const std::uint8_t*>(guarded);

  try {
    for (const bool observed : {false, true}) {
      for (const int role : {0, 1, 2, 3, 4, 5}) {
        Ratio1Inputs inputs;
        Ratio1Arena arena(inputs);
        inputs.reset();
        arena.reset();
        Ratio1Parts parts = make_parts(inputs, arena);
        parts.x = {raw16, inputs.shape.dim};
        parts.params.wkv_weight_bf16 = {
            raw16, inputs.shape.head_dim * inputs.shape.dim};
        parts.params.norm_weight_bf16 = {raw16, inputs.shape.head_dim};
        parts.params.wk_weight_bf16 = {
            raw16, inputs.shape.index_head_dim * inputs.shape.head_dim};
        parts.params.k_norm_weight_bf16 = {
            raw16, inputs.shape.index_head_dim};
        const Ratio1Arena before = arena;
        switch (role) {
          case 0:
            parts.packed = parts.packed.first(
                inputs.shape.index_head_dim / 2 - 1);
            break;
          case 1:
            parts.work.projected_bf16 =
                parts.work.projected_bf16.first(
                    inputs.shape.head_dim - 1);
            break;
          case 2:
            parts.shape.index_head_dim = 0;
            break;
          case 3:
            parts.scales = parts.scales.first(
                inputs.shape.index_head_dim / 32 - 1);
            break;
          case 4:
            parts.params.wk_weight_bf16 =
                parts.params.wk_weight_bf16.first(
                    parts.params.wk_weight_bf16.size() - 1);
            break;
          default:
            if (observed)
              parts.trace.projected_bf16 =
                  parts.trace.projected_bf16.first(
                      inputs.shape.head_dim - 1);
            else
              parts.position = attn::kRatio1IndexKContext;
            break;
        }
        rejects_invalid([&] {
          invoke_ratio1(parts, observed ? &parts.trace : nullptr);
        });
        require(arena.full_equal(before),
                "ratio-1 metadata was not checked before payload content");
      }
    }
    for (const bool observed : {false, true}) {
      for (const int role : {0, 1, 2, 3, 4, 5, 6}) {
        CandidateInputs inputs;
        CandidateArena arena(inputs);
        inputs.reset();
        arena.reset();
        CandidateParts parts = make_parts(inputs, arena);
        const std::size_t q_width =
            inputs.shape.heads * inputs.shape.index_head_dim;
        parts.x = {raw16, inputs.shape.dim};
        parts.qr = {raw16, inputs.shape.q_rank};
        parts.params.weights_proj_bf16 = {
            raw16, inputs.shape.heads * inputs.shape.dim};
        parts.params.wq_b.w_codes = {raw8, inputs.wq_codes.size()};
        parts.params.wq_b.scale_b = {raw8, inputs.wq_scales.size()};
        parts.history.packed = {raw8, inputs.history_packed.size()};
        parts.history.scales = {raw8, inputs.history_scales.size()};
        const CandidateArena before = arena;
        switch (role) {
          case 0:
            parts.selected =
                parts.selected.first(inputs.capacity() - 1);
            break;
          case 1:
            parts.work.indexer.q_projected_bf16 =
                parts.work.indexer.q_projected_bf16.first(q_width - 1);
            break;
          case 2:
            parts.shape.index_head_dim = 0;
            break;
          case 3:
            parts.history.scales = parts.history.scales.first(
                parts.history.scales.size() - 1);
            break;
          case 4:
            parts.params.wq_b.n -= 32;
            break;
          case 5:
            parts.blocks = parts.blocks.first(inputs.block_limit() - 1);
            break;
          default:
            if (observed)
              parts.trace.q_projected_bf16 =
                  parts.trace.q_projected_bf16.first(q_width - 1);
            else
              parts.params.wq_b.k += 32;
            break;
        }
        rejects_invalid([&] {
          invoke_candidate(parts, observed ? &parts.trace : nullptr);
        });
        require(arena.full_equal(before),
                "candidate metadata was not checked before payload content");
      }
    }
  } catch (...) {
    ::munmap(guarded, mapping_bytes);
    throw;
  }
  require(::munmap(guarded, mapping_bytes) == 0, "guarded munmap failed");
}

void alias_contract() {
  {
    Ratio1Inputs sizes;
    const std::size_t h = sizes.shape.head_dim;
    const std::size_t i = sizes.shape.index_head_dim;
    std::vector<std::uint16_t> ext16(h + sizes.shape.dim + i * h, 0);
    for (std::size_t index = 0; index < ext16.size(); ++index)
      ext16[index] = candidate_indexer_test::anchor(index, 4);
    std::vector<std::uint8_t> ext8(4 * (i / 2) + 8, 0x30u);
    std::vector<std::uint16_t> byte_backing(std::max(sizes.shape.dim, i), 0);
    for (std::size_t index = 0; index < byte_backing.size(); ++index)
      byte_backing[index] = candidate_indexer_test::anchor(index, 6);
    const auto ext16_before = ext16;
    const auto ext8_before = ext8;
    const auto byte_backing_before = byte_backing;
    const auto byte_out = [](std::vector<std::uint16_t>& values,
                             std::size_t bytes) {
      return std::span<std::uint8_t>(
          reinterpret_cast<std::uint8_t*>(values.data()), bytes);
    };

    for (const bool observed : {false, true}) {
      rejected_ratio1_with("work/work overlap", observed,
                           [](Ratio1Inputs&, Ratio1Arena&, Ratio1Parts& p) {
                             p.work.projected_bf16 = p.work.latent_bf16;
                           });
      rejected_ratio1_with(
          "work/read-only overlap", observed,
          [&](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
            p.x = {ext16.data(), in.shape.dim};
            p.work.projected_bf16 = {ext16.data(), in.shape.head_dim};
          });
      rejected_ratio1_with(
          "work/out overlap", observed,
          [&](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
            p.work.packed = {ext8.data(), in.shape.index_head_dim / 2};
            p.packed = {ext8.data(), in.shape.index_head_dim / 2};
          });
      rejected_ratio1_with(
          "out/read-only overlap", observed,
          [&](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
            p.packed = byte_out(byte_backing, in.shape.index_head_dim / 2);
            p.x = {byte_backing.data(), in.shape.dim};
          });
      if (observed) {
        rejected_ratio1_with(
            "work/trace overlap", observed,
            [&](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
              p.work.projected_bf16 = {ext16.data(), in.shape.head_dim};
              p.trace.projected_bf16 = {ext16.data(), in.shape.head_dim};
            });
        rejected_ratio1_with(
            "out/trace overlap", observed,
            [&](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
              p.packed = byte_out(byte_backing, in.shape.index_head_dim / 2);
              p.trace.index_rotated_bf16 = {
                  byte_backing.data(), in.shape.index_head_dim};
            });
        rejected_ratio1_with("trace/trace overlap", observed,
                             [](Ratio1Inputs&, Ratio1Arena&,
                                Ratio1Parts& p) {
                               p.trace.latent_bf16 = p.trace.projected_bf16;
                             });
        rejected_ratio1_with(
            "trace/read-only overlap", observed,
            [&](Ratio1Inputs& in, Ratio1Arena&, Ratio1Parts& p) {
              p.trace.projected_bf16 = {ext16.data(), in.shape.head_dim};
              p.x = {ext16.data(), in.shape.dim};
            });
      }
    }
    require(ext16 == ext16_before && ext8 == ext8_before &&
                byte_backing == byte_backing_before,
            "ratio-1 alias rejection changed external storage");

    {
      Ratio1Inputs inputs;
      Ratio1Arena arena(inputs);
      arena.reset();
      Ratio1Parts parts = make_parts(inputs, arena);
      parts.work = arena.workspace_exact();
      parts.packed = arena.packed_out_exact();
      parts.scales = arena.scales_out_exact();
      std::vector<std::uint8_t> shared(2 * (inputs.shape.index_head_dim / 2),
                                       0xA5u);
      parts.work.packed = {shared.data(), inputs.shape.index_head_dim / 2};
      parts.packed = {shared.data() + inputs.shape.index_head_dim / 2,
                      inputs.shape.index_head_dim / 2};
      require(parts.packed.data() ==
                  parts.work.packed.data() + parts.work.packed.size(),
              "ratio-1 work/out spans are not exactly adjacent");
      const auto row = invoke_ratio1(parts, nullptr);
      require(row.packed.data() == parts.packed.data() &&
                  row.packed.size() == parts.packed.size() &&
                  row.scales.data() == parts.scales.data() &&
                  row.scales.size() == parts.scales.size(),
              "adjacent ratio-1 work/out descriptors were not borrowed");
    }
    {
      Ratio1Inputs inputs;
      Ratio1Arena arena(inputs);
      arena.reset();
      Ratio1Parts parts = make_parts(inputs, arena);
      parts.work = arena.workspace_exact();
      parts.packed = arena.packed_out_exact();
      parts.scales = arena.scales_out_exact();
      parts.trace = arena.trace_exact<Ratio1Trace>();
      std::vector<std::uint16_t> shared(2 * inputs.shape.head_dim, kFill16);
      parts.trace.projected_bf16 = {shared.data(), inputs.shape.head_dim};
      parts.trace.latent_bf16 = {shared.data() + inputs.shape.head_dim,
                                 inputs.shape.head_dim};
      require(parts.trace.latent_bf16.data() ==
                  parts.trace.projected_bf16.data() +
                      parts.trace.projected_bf16.size(),
              "ratio-1 trace/trace spans are not exactly adjacent");
      const auto row = invoke_ratio1(parts, &parts.trace);
      check_ratio1_success(inputs, arena, row);
    }
    {
      Ratio1Inputs inputs;
      Ratio1Arena arena(inputs);
      arena.reset();
      const std::size_t h = inputs.shape.head_dim;
      const std::size_t i = inputs.shape.index_head_dim;
      std::vector<std::uint16_t> shared16(h + inputs.shape.dim + i * h, 0);
      for (std::size_t index = 0; index < shared16.size(); ++index)
        shared16[index] = candidate_indexer_test::anchor(index, 5);
      std::vector<std::uint8_t> shared8(4 * (i / 2) + 8, 0x30u);
      const auto shared16_before = shared16;
      const auto shared8_before = shared8;
      Ratio1Parts parts = make_parts(inputs, arena);
      parts.x = {shared16.data(), inputs.shape.dim};
      parts.params.wkv_weight_bf16 = {
          shared16.data(), inputs.shape.head_dim * inputs.shape.dim};
      parts.params.norm_weight_bf16 = {
          shared16.data(), inputs.shape.head_dim};
      parts.params.wk_weight_bf16 = {
          shared16.data(), inputs.shape.index_head_dim * inputs.shape.head_dim};
      parts.params.k_norm_weight_bf16 = {
          shared16.data(), inputs.shape.index_head_dim};
      parts.work = arena.workspace_exact();
      parts.packed = arena.packed_out_exact();
      parts.scales = arena.scales_out_exact();
      parts.trace = arena.trace_exact<Ratio1Trace>();
      const auto row = invoke_ratio1(parts, &parts.trace);
      check_ratio1_success(inputs, arena, row);
      require(shared16 == shared16_before && shared8 == shared8_before,
              "successful ratio-1 call changed shared read-only storage");
    }
    {
      Ratio1Inputs inputs;
      Ratio1Arena arena(inputs);
      arena.reset();
      Ratio1Parts parts = make_parts(inputs, arena);
      const std::size_t h = inputs.shape.head_dim;
      std::vector<std::uint16_t> shared(2 * h + kPad, kFill16);
      const auto shared_before = shared;
      parts.trace.projected_bf16 = {shared.data(), h + kPad};
      parts.trace.latent_bf16 = {shared.data() + h, h + kPad};
      require(parts.trace.projected_bf16.data() + h ==
                  parts.trace.latent_bf16.data(),
              "ratio-1 observation tails do not overlap locally");
      const Ratio1Arena before = arena;
      rejects_invalid([&] { invoke_ratio1(parts, &parts.trace); });
      require(arena.full_equal(before) && shared == shared_before,
              "formal/trace-only tail overlap changed caller storage");
    }
    {
      Ratio1Inputs inputs;
      Ratio1Arena arena(inputs);
      arena.reset();
      Ratio1Parts parts = make_parts(inputs, arena);
      parts.work = arena.workspace_exact();
      parts.packed = arena.packed_out_exact();
      parts.scales = arena.scales_out_exact();
      const std::size_t h = inputs.shape.head_dim;
      std::vector<std::uint16_t> shared(2 * h + kPad, kFill16);
      parts.work.projected_bf16 = {shared.data(), h + kPad};
      parts.work.latent_bf16 = {shared.data() + h, h + kPad};
      require(parts.work.projected_bf16.data() + h ==
                  parts.work.latent_bf16.data(),
              "ratio-1 workspace tails do not overlap locally");
      const auto row = invoke_ratio1(parts, nullptr);
      check_ratio1_success(inputs, arena, row);
    }
  }

  {
    CandidateInputs sizes;
    const std::size_t q_width = sizes.q_width();
    const std::size_t rows = sizes.rows();
    std::vector<std::uint16_t> ext16(q_width + sizes.shape.dim +
                                     sizes.shape.heads * sizes.shape.dim,
                                     0);
    for (std::size_t index = 0; index < ext16.size(); ++index)
      ext16[index] = candidate_indexer_test::anchor(index, 4);
    std::vector<std::int32_t> ext32(
        4 * std::max({rows, sizes.capacity(), sizes.block_count()}) + q_width,
        0);
    std::vector<std::uint8_t> ext8(
        2 * (sizes.wq_codes.size() + sizes.history_packed.size()) + 8, 0x30u);
    const auto ext16_before = ext16;
    const auto ext32_before = ext32;
    const auto ext8_before = ext8;
    const auto byte_read = [](const std::vector<std::int32_t>& values,
                              std::size_t bytes) {
      return std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t*>(values.data()), bytes);
    };
    const auto byte_write = [](std::vector<std::int32_t>& values,
                               std::size_t bytes) {
      return std::span<std::uint8_t>(
          reinterpret_cast<std::uint8_t*>(values.data()), bytes);
    };

    for (const bool observed : {false, true}) {
      rejected_candidate_with(
          "work/work overlap", observed,
          [](CandidateInputs&, CandidateArena&, CandidateParts& p) {
            p.work.indexer.q_projected_bf16 =
                p.work.indexer.q_rotated_bf16;
          });
      rejected_candidate_with(
          "work/read-only overlap", observed,
          [&](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
            p.x = {ext16.data(), in.shape.dim};
            p.work.indexer.q_projected_bf16 = {ext16.data(), q_width};
          });
      rejected_candidate_with(
          "work/out overlap", observed,
          [&](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
            p.work.indexer.selected = {ext32.data(), in.capacity()};
            p.selected = {ext32.data(), in.capacity()};
          });
      rejected_candidate_with(
          "work/block score overlap", observed,
          [](CandidateInputs&, CandidateArena&, CandidateParts& p) {
            p.work.block_score_bf16 = p.work.indexer.score_bf16.first(
                p.work.block_score_bf16.size());
          });
      rejected_candidate_with(
          "candidate blocks/selected overlap", observed,
          [&](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
            p.work.candidate_blocks = {ext32.data(), in.block_limit()};
            p.work.indexer.selected = {ext32.data(), in.capacity()};
          });
      rejected_candidate_with(
          "out/read-only overlap", observed,
          [&](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
            p.selected = {ext32.data(), in.capacity()};
            p.history.scales =
                byte_read(ext32, in.history_scales.size());
          });
      rejected_candidate_with(
          "selected/blocks overlap", observed,
          [&](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
            p.selected = {ext32.data(), in.capacity()};
            p.blocks = {ext32.data(), in.block_limit()};
          });
      if (observed) {
        rejected_candidate_with(
            "work/trace overlap", observed,
            [&](CandidateInputs&, CandidateArena&, CandidateParts& p) {
              p.work.indexer.q_projected_bf16 = {ext16.data(), q_width};
              p.trace.q_projected_bf16 = {ext16.data(), q_width};
            });
        rejected_candidate_with(
            "out/trace overlap", observed,
            [&](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
              p.selected = {ext32.data(), in.capacity()};
              p.trace.q_scales = byte_write(ext32, q_width / 32);
            });
        rejected_candidate_with(
            "trace/trace overlap", observed,
            [](CandidateInputs&, CandidateArena&, CandidateParts& p) {
              p.trace.q_rotated_bf16 = p.trace.q_projected_bf16;
            });
        rejected_candidate_with(
            "trace/read-only overlap", observed,
            [&](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
              p.trace.q_projected_bf16 = {ext16.data(), q_width};
              p.x = {ext16.data(), in.shape.dim};
            });
        rejected_candidate_with(
            "block score trace/out overlap", observed,
            [&](CandidateInputs& in, CandidateArena&, CandidateParts& p) {
              p.trace.block_score_bf16 = {ext16.data(), in.block_count()};
              p.work.block_score_bf16 = {ext16.data(), in.block_count()};
            });
      }
    }
    require(ext16 == ext16_before && ext32 == ext32_before &&
                ext8 == ext8_before,
            "candidate alias rejection changed external storage");

    {
      CandidateInputs inputs;
      CandidateArena arena(inputs);
      arena.reset();
      CandidateParts parts = make_parts(inputs, arena);
      parts.work = arena.workspace_exact();
      parts.selected = arena.selected_out_exact();
      parts.blocks = arena.blocks_out_exact();
      std::vector<std::int32_t> shared(2 * inputs.capacity(),
                                       static_cast<std::int32_t>(kFill32));
      parts.work.indexer.selected = {shared.data(), inputs.capacity()};
      parts.selected = {shared.data() + inputs.capacity(), inputs.capacity()};
      require(parts.selected.data() ==
                  parts.work.indexer.selected.data() +
                      parts.work.indexer.selected.size(),
              "candidate work/out spans are not exactly adjacent");
      const auto output = invoke_candidate(parts, nullptr);
      require(output.selected.data() == parts.selected.data() &&
                  output.selected.size() == parts.selected.size() &&
                  output.pool.blocks.data() == parts.blocks.data() &&
                  output.pool.blocks.size() == parts.blocks.size(),
              "adjacent candidate work/out descriptors were not borrowed");
    }
    {
      CandidateInputs inputs;
      CandidateArena arena(inputs);
      arena.reset();
      CandidateParts parts = make_parts(inputs, arena);
      parts.work = arena.workspace_exact();
      parts.selected = arena.selected_out_exact();
      parts.blocks = arena.blocks_out_exact();
      parts.trace = arena.trace_exact<CandidateTrace>();
      std::vector<std::uint16_t> shared(2 * inputs.block_count(), kFill16);
      parts.work.block_score_bf16 = {shared.data(), inputs.block_count()};
      parts.trace.block_score_bf16 = {shared.data() + inputs.block_count(),
                                      inputs.block_count()};
      require(parts.trace.block_score_bf16.data() ==
                  parts.work.block_score_bf16.data() +
                      parts.work.block_score_bf16.size(),
              "candidate work/trace spans are not exactly adjacent");
      const auto output = invoke_candidate(parts, &parts.trace);
      check_candidate_pool(inputs, arena, output);
    }
    {
      CandidateInputs inputs;
      CandidateArena arena(inputs);
      arena.reset();
      const std::size_t q_width = inputs.q_width();
      std::vector<std::uint16_t> shared16(q_width + inputs.shape.dim +
                                          inputs.shape.heads * inputs.shape.dim,
                                          0);
      for (std::size_t index = 0; index < shared16.size(); ++index)
        shared16[index] = candidate_indexer_test::anchor(index, 5);
      const auto shared16_before = shared16;
      const auto shared8_before = ext8;
      CandidateParts parts = make_parts(inputs, arena);
      parts.x = {shared16.data(), inputs.shape.dim};
      parts.qr = {shared16.data(), inputs.shape.q_rank};
      parts.params.weights_proj_bf16 = {
          shared16.data(), inputs.shape.heads * inputs.shape.dim};
      parts.params.wq_b.w_codes = {ext8.data(), inputs.wq_codes.size()};
      parts.params.wq_b.scale_b = {
          ext8.data() + inputs.wq_codes.size(), inputs.wq_scales.size()};
      parts.history.packed = {
          ext8.data() + inputs.wq_codes.size() + inputs.wq_scales.size(),
          inputs.history_packed.size()};
      parts.history.scales = {
          ext8.data() + inputs.wq_codes.size() + inputs.wq_scales.size() +
              inputs.history_packed.size(),
          inputs.history_scales.size()};
      parts.work = arena.workspace_exact();
      parts.selected = arena.selected_out_exact();
      parts.blocks = arena.blocks_out_exact();
      parts.trace = arena.trace_exact<CandidateTrace>();
      const auto output = invoke_candidate(parts, &parts.trace);
      check_candidate_pool(inputs, arena, output);
      require(shared16 == shared16_before && ext8 == shared8_before,
              "successful candidate call changed shared read-only storage");
    }
  }
}

void runtime_contract() {
  const auto prepare_ratio1_overflow = [](Ratio1Inputs& inputs) {
    std::fill(inputs.x.begin(), inputs.x.end(), std::uint16_t{0});
    inputs.x[0] = 0x7F7Fu;
    std::fill(inputs.wkv.begin(), inputs.wkv.end(), std::uint16_t{0});
    inputs.wkv[0] = 0x7F7Fu;
  };
  const auto prepare_candidate_weights_overflow = [](CandidateInputs& inputs) {
    std::fill(inputs.x.begin(), inputs.x.end(), std::uint16_t{0});
    inputs.x[0] = 0x7F7Fu;
    std::fill(inputs.weights_proj.begin(), inputs.weights_proj.end(),
              std::uint16_t{0});
    inputs.weights_proj[0] = 0x7F7Fu;
  };
  const auto prepare_candidate_q_overflow = [](CandidateInputs& inputs) {
    std::fill(inputs.qr.begin(), inputs.qr.end(), std::uint16_t{0});
    inputs.qr[0] = 0x7F7Fu;
    std::fill(inputs.wq_codes.begin(), inputs.wq_codes.end(),
              std::uint8_t{0});
    inputs.wq_codes[0] = 0x7Eu;
    std::fill(inputs.wq_scales.begin(), inputs.wq_scales.end(),
              std::uint8_t{0xFEu});
  };

  for (const bool observed : {false, true}) {
    {
      Ratio1Inputs inputs;
      Ratio1Arena arena(inputs);
      inputs.reset();
      arena.reset();
      prepare_ratio1_overflow(inputs);
      const Ratio1Inputs before_input = inputs;
      const Ratio1Arena before = arena;
      Ratio1Parts parts = make_parts(inputs, arena);
      rejects_invalid(
          [&] { invoke_ratio1(parts, observed ? &parts.trace : nullptr); });
      require(inputs.readonly_equal(before_input),
              "ratio-1 numeric failure changed read-only material");
      require(arena.output_equal(before) && arena.trace_equal(before) &&
                  arena.tails_intact(),
              "ratio-1 numeric failure changed formal output or a tail");
    }
    {
      CandidateInputs inputs;
      CandidateArena arena(inputs);
      inputs.reset();
      arena.reset();
      prepare_candidate_weights_overflow(inputs);
      const CandidateInputs before_input = inputs;
      const CandidateArena before = arena;
      CandidateParts parts = make_parts(inputs, arena);
      rejects_invalid(
          [&] { invoke_candidate(parts, observed ? &parts.trace : nullptr); });
      require(inputs.readonly_equal(before_input),
              "candidate weight failure changed read-only material");
      require(arena.output_equal(before) && arena.trace_equal(before) &&
                  arena.tails_intact(),
              "candidate weight failure changed formal output or a tail");
    }
    {
      CandidateInputs inputs;
      CandidateArena arena(inputs);
      inputs.reset();
      arena.reset();
      prepare_candidate_q_overflow(inputs);
      const CandidateInputs before_input = inputs;
      const CandidateArena before = arena;
      CandidateParts parts = make_parts(inputs, arena);
      rejects_invalid(
          [&] { invoke_candidate(parts, observed ? &parts.trace : nullptr); });
      require(inputs.readonly_equal(before_input),
              "candidate Q failure changed read-only material");
      require(arena.output_equal(before) && arena.trace_equal(before) &&
                  arena.tails_intact(),
              "candidate Q failure changed formal output or a tail");
    }

    {
      Ratio1Inputs inputs;
      Ratio1Arena arena(inputs);
      inputs.reset();
      arena.reset();
      const Ratio1Inputs before_input = inputs;
      const Ratio1Arena before = arena;
      Ratio1Parts parts = make_parts(inputs, arena);
      rejects_runtime([&] {
        invoke_ratio1(parts, observed ? &parts.trace : nullptr, 1);
      });
      require(inputs.readonly_equal(before_input) &&
                  arena.output_equal(before) && arena.trace_equal(before) &&
                  arena.tails_intact(),
              "ratio-1 exhaustion changed protected storage");
    }
    {
      CandidateInputs inputs;
      CandidateArena arena(inputs);
      inputs.reset();
      arena.reset();
      const CandidateInputs before_input = inputs;
      const CandidateArena before = arena;
      CandidateParts parts = make_parts(inputs, arena);
      rejects_runtime([&] {
        invoke_candidate(parts, observed ? &parts.trace : nullptr, 1);
      });
      require(inputs.readonly_equal(before_input) &&
                  arena.output_equal(before) && arena.trace_equal(before) &&
                  arena.tails_intact(),
              "candidate exhaustion changed protected storage");
    }
  }

  {
    Ratio1Inputs first_input, second_input;
    Ratio1Arena first(first_input), second(second_input);
    first_input.reset();
    second_input.reset();
    first.reset();
    second.reset();
    prepare_ratio1_overflow(first_input);
    prepare_ratio1_overflow(second_input);
    Ratio1Parts first_parts = make_parts(first_input, first);
    Ratio1Parts second_parts = make_parts(second_input, second);
    rejects_invalid([&] { invoke_ratio1(first_parts, nullptr); });
    rejects_invalid([&] { invoke_ratio1(second_parts, nullptr); });
    require(first.workspace_equal(second),
            "repeated ratio-1 numeric failure is not deterministic");
    first_input.x[0] = 0;
    first_input.wkv[0] = 0;
    Ratio1Parts retry_parts = make_parts(first_input, first);
    const auto retry_row = invoke_ratio1(retry_parts, nullptr);
    Ratio1Inputs fresh_input = first_input;
    Ratio1Arena fresh(fresh_input);
    fresh.reset();
    Ratio1Parts fresh_parts = make_parts(fresh_input, fresh);
    const auto fresh_row = invoke_ratio1(fresh_parts, nullptr);
    check_ratio1_success(fresh_input, fresh, fresh_row);
    require(retry_row.position == fresh_row.position &&
                first.output_equal(fresh) && first.tails_intact(),
            "ratio-1 retry after failure differs from a fresh success");
  }
  {
    CandidateInputs first_input, second_input;
    CandidateArena first(first_input), second(second_input);
    first_input.reset();
    second_input.reset();
    first.reset();
    second.reset();
    prepare_candidate_weights_overflow(first_input);
    prepare_candidate_weights_overflow(second_input);
    CandidateParts first_parts = make_parts(first_input, first);
    CandidateParts second_parts = make_parts(second_input, second);
    rejects_invalid([&] { invoke_candidate(first_parts, nullptr); });
    rejects_invalid([&] { invoke_candidate(second_parts, nullptr); });
    require(first.workspace_equal(second),
            "repeated candidate numeric failure is not deterministic");
    first_input.x[0] = 0;
    first_input.weights_proj[0] = 0;
    CandidateParts retry_parts = make_parts(first_input, first);
    invoke_candidate(retry_parts, nullptr);
    CandidateInputs fresh_input = first_input;
    CandidateArena fresh(fresh_input);
    fresh.reset();
    CandidateParts fresh_parts = make_parts(fresh_input, fresh);
    const auto fresh_output = invoke_candidate(fresh_parts, nullptr);
    check_candidate_pool(fresh_input, fresh, fresh_output);
    require(first.output_equal(fresh) && first.tails_intact(),
            "candidate retry after failure differs from a fresh success");
  }
}

int numeric_key(std::uint16_t bits) {
  if ((bits & 0x7FFFu) == 0) return 0;
  if ((bits & 0x8000u) != 0) return -(bits & 0x7FFFu);
  return bits & 0x7FFFu;
}

std::vector<std::uint16_t> expected_block_scores(
    std::span<const std::uint16_t> scores) {
  const std::size_t count =
      (scores.size() + kBlockSize - 1) / kBlockSize;
  std::vector<std::uint16_t> result(count, 0);
  for (std::size_t block = 0; block < count; ++block) {
    const std::size_t start = block * kBlockSize;
    const std::size_t stop = std::min(start + kBlockSize, scores.size());
    std::uint16_t chosen = scores[start];
    int best = numeric_key(chosen);
    for (std::size_t slot = start + 1; slot < stop; ++slot) {
      const int key = numeric_key(scores[slot]);
      if (key > best) {
        chosen = scores[slot];
        best = key;
      }
    }
    result[block] = chosen;
  }
  return result;
}

std::vector<std::int32_t> expected_blocks(
    std::span<const std::uint16_t> block_scores) {
  const std::size_t count = block_scores.size();
  const std::size_t limit = std::min(kTopkBlocks, count);
  const std::size_t latest = count - 1;
  std::vector<std::size_t> others;
  others.reserve(count - 1);
  for (std::size_t block = 0; block < count; ++block)
    if (block != latest) others.push_back(block);
  std::sort(others.begin(), others.end(), [&](std::size_t left,
                                              std::size_t right) {
    const int left_key = numeric_key(block_scores[left]);
    const int right_key = numeric_key(block_scores[right]);
    if (left_key != right_key) return left_key > right_key;
    return left < right;
  });
  std::vector<std::int32_t> chosen;
  chosen.reserve(limit);
  chosen.push_back(static_cast<std::int32_t>(latest));
  for (std::size_t index = 0; index + 1 < limit; ++index)
    chosen.push_back(static_cast<std::int32_t>(others[index]));
  std::sort(chosen.begin(), chosen.end());
  return chosen;
}

std::size_t call_pool(std::span<const std::uint16_t> scores,
                      std::span<std::uint16_t> block_scores,
                      std::span<std::int32_t> blocks) {
  return detail::select_candidate_blocks(scores, block_scores, blocks);
}

void check_pool_case(std::span<const std::uint16_t> scores) {
  PoolArena arena(scores.size());
  std::copy(scores.begin(), scores.end(), arena.scores.begin());
  const auto expected_scores = expected_block_scores(scores);
  const auto expected_ids = expected_blocks(expected_scores);
  const std::size_t returned =
      call_pool(arena.score_span(), arena.block_score_exact(),
                arena.blocks_exact());
  require(returned == arena.block_limit,
          "pool returned the wrong fixed block count");
  require(expected_ids.size() == returned,
          "independent block expectation length is inconsistent");
  require(candidate_indexer_test::prefix_equal(arena.block_score,
                                               expected_scores,
                                               expected_scores.size()),
          "pool block score differs from the independent maximum");
  for (std::size_t index = 0; index < returned; ++index)
    require(arena.blocks_out[index] == expected_ids[index],
            "pool block id differs from the independent choice");
  require(arena.tails_intact(), "pool call wrote a protected tail");
  require(std::find(arena.blocks_out.begin(),
                    arena.blocks_out.begin() +
                        static_cast<std::ptrdiff_t>(returned),
                    static_cast<std::int32_t>(arena.block_count - 1)) !=
              arena.blocks_out.begin() +
                  static_cast<std::ptrdiff_t>(returned),
          "pool did not pin the latest block");
  for (std::size_t index = 0; index < returned; ++index) {
    require(arena.blocks_out[index] >= 0 &&
                static_cast<std::size_t>(arena.blocks_out[index]) <
                    arena.block_count,
            "pool block is out of range");
    if (index != 0)
      require(arena.blocks_out[index - 1] < arena.blocks_out[index],
              "pool block ids are not strictly ascending");
  }
}

void pool_contract() {
  const auto make_scores = [](std::size_t rows, std::size_t seed) {
    std::vector<std::uint16_t> scores(rows, 0);
    for (std::size_t index = 0; index < rows; ++index) {
      const std::size_t block = index / kBlockSize;
      const std::size_t step = index % kBlockSize;
      const std::uint16_t value =
          static_cast<std::uint16_t>(0x3F80u + ((block * 3 + step + seed) % 4));
      scores[index] = value;
    }
    return scores;
  };

  for (const std::size_t rows : {std::size_t{1}, std::size_t{5},
                                 std::size_t{7}, std::size_t{8},
                                 std::size_t{9}, std::size_t{15},
                                 std::size_t{16}, std::size_t{17}}) {
    const auto scores = make_scores(rows, 0);
    check_pool_case(scores);
  }

  {
    std::vector<std::uint16_t> scores(8, 0x0000u);
    scores[0] = 0x8000u;
    check_pool_case(scores);
  }
  {
    std::vector<std::uint16_t> scores(8, 0x3F80u);
    scores[3] = 0x4000u;
    check_pool_case(scores);
  }
  {
    std::vector<std::uint16_t> scores(9, 0x0000u);
    scores[8] = 0x8000u;
    check_pool_case(scores);
  }
  for (const std::size_t rows :
       {std::size_t{16383}, std::size_t{16384}, std::size_t{16385}}) {
    const auto scores = make_scores(rows, 1);
    check_pool_case(scores);
    if (rows == 16385) {
      PoolArena arena(rows);
      std::copy(scores.begin(), scores.end(), arena.scores.begin());
      const std::size_t returned =
          call_pool(arena.score_span(), arena.block_score_exact(),
                    arena.blocks_exact());
      require(returned == kTopkBlocks,
              "large pool did not return the fixed top-k blocks");
    }
  }
  {
    std::vector<std::uint16_t> scores(8 * (kTopkBlocks + 1), 0x3F80u);
    scores.back() = 0x0000u;
    check_pool_case(scores);
  }
  {
    std::vector<std::uint16_t> scores(8 * (kTopkBlocks + 1), 0x3F80u);
    scores[0] = 0x7F80u;
    PoolArena arena(scores.size());
    std::copy(scores.begin(), scores.end(), arena.scores.begin());
    const PoolArena before = arena;
    rejects_invalid([&] {
      call_pool(arena.score_span(), arena.block_score_exact(),
                arena.blocks_exact());
    });
    require(arena.block_score == before.block_score &&
                arena.blocks_out == before.blocks_out,
            "pool non-finite rejection changed caller storage");
  }
  {
    PoolArena arena(16);
    std::fill(arena.scores.begin(), arena.scores.end(), 0x3F80u);
    const PoolArena before = arena;
    auto blocks = arena.blocks_exact();
    blocks = blocks.first(blocks.size() - 1);
    rejects_invalid([&] {
      call_pool(arena.score_span(), arena.block_score_exact(), blocks);
    });
    require(arena.block_score == before.block_score &&
                arena.blocks_out == before.blocks_out,
            "pool short capacity changed caller storage");
  }
  {
    PoolArena arena(16);
    std::fill(arena.scores.begin(), arena.scores.end(), 0x3F80u);
    const PoolArena before = arena;
    auto block_score = arena.block_score_exact();
    block_score = block_score.first(block_score.size() - 1);
    rejects_invalid([&] {
      call_pool(arena.score_span(), block_score, arena.blocks_exact());
    });
    require(arena.block_score == before.block_score &&
                arena.blocks_out == before.blocks_out,
            "pool short block-score capacity changed caller storage");
  }
  {
    PoolArena arena(16);
    std::fill(arena.scores.begin(), arena.scores.end(), 0x3F80u);
    const auto before_scores = arena.scores;
    const PoolArena before = arena;
    std::span<std::uint16_t> alias_scores{arena.scores.data(),
                                          arena.scores.size()};
    rejects_invalid([&] {
      call_pool(arena.score_span(), alias_scores, arena.blocks_exact());
    });
    require(arena.scores == before_scores && arena.block_score == before.block_score &&
                arena.blocks_out == before.blocks_out,
            "pool alias rejection changed caller storage");
  }
  PoolArena large_pool(16385);
  std::fill(large_pool.scores.begin(), large_pool.scores.end(), 0x3F80u);
  without_allocations([&] {
    call_pool(large_pool.score_span(), large_pool.block_score_exact(),
              large_pool.blocks_exact());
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
    Ratio1Inputs ratio_input;
    Ratio1Arena ratio_arena(ratio_input);
    ratio_input.reset();
    ratio_arena.reset();
    Ratio1Parts ratio_parts = make_parts(ratio_input, ratio_arena);
    invoke_ratio1(ratio_parts, nullptr);
    invoke_ratio1(ratio_parts, &ratio_parts.trace);

    CandidateInputs candidate_input(CandidateShape{}, 513);
    CandidateArena candidate_arena(candidate_input);
    candidate_input.reset();
    candidate_arena.reset();
    CandidateParts candidate_parts =
        make_parts(candidate_input, candidate_arena);
    invoke_candidate(candidate_parts, nullptr);
    invoke_candidate(candidate_parts, &candidate_parts.trace);

    PoolArena pool(16385);
    std::fill(pool.scores.begin(), pool.scores.end(), 0x3F80u);
    call_pool(pool.score_span(), pool.block_score_exact(), pool.blocks_exact());
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  allocation_positive_controls();

  {
    Ratio1Inputs inputs(Ratio1Shape{32, 64, 96});
    Ratio1Arena arena(inputs);
    arena.reset();
    Ratio1Parts parts = make_parts(inputs, arena);
    without_allocations([&] { invoke_ratio1(parts, nullptr); });
    without_allocations([&] { invoke_ratio1(parts, &parts.trace); });
  }
  {
    CandidateInputs inputs(CandidateShape{}, 513);
    CandidateArena arena(inputs);
    arena.reset();
    CandidateParts parts = make_parts(inputs, arena);
    without_allocations([&] { invoke_candidate(parts, nullptr); });
    without_allocations([&] { invoke_candidate(parts, &parts.trace); });
  }
  {
    Ratio1Inputs inputs;
    Ratio1Arena arena(inputs);
    arena.reset();
    Ratio1Parts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.packed = arena.packed_out_exact();
    parts.scales = arena.scales_out_exact();
    without_allocations([&] { invoke_ratio1(parts, nullptr); });
  }
  {
    CandidateInputs inputs;
    CandidateArena arena(inputs);
    arena.reset();
    CandidateParts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.selected = arena.selected_out_exact();
    parts.blocks = arena.blocks_out_exact();
    without_allocations([&] { invoke_candidate(parts, nullptr); });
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

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 2> kFlush = {0x0000u, 0x8040u};
  const candidate_indexer_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base_mode = (saved & ~0xE07Fu) | 0x1F80u;

  Ratio1Inputs ratio_base_input;
  Ratio1Arena ratio_base(ratio_base_input);
  ratio_base.reset();
  Ratio1Parts ratio_base_parts = make_parts(ratio_base_input, ratio_base);
  with_csr(base_mode, [&] { invoke_ratio1(ratio_base_parts, nullptr); });

  Ratio1Inputs ratio_traced_input;
  Ratio1Arena ratio_traced(ratio_traced_input);
  ratio_traced.reset();
  Ratio1Parts ratio_traced_parts = make_parts(ratio_traced_input, ratio_traced);
  with_csr(base_mode, [&] {
    invoke_ratio1(ratio_traced_parts, &ratio_traced_parts.trace);
  });
  require(ratio_base.workspace_equal(ratio_traced) &&
              ratio_base.output_equal(ratio_traced),
          "ordinary and traced ratio-1 baselines disagree");

  CandidateInputs candidate_base_input;
  CandidateArena candidate_base(candidate_base_input);
  candidate_base.reset();
  CandidateParts candidate_base_parts =
      make_parts(candidate_base_input, candidate_base);
  with_csr(base_mode, [&] { invoke_candidate(candidate_base_parts, nullptr); });

  CandidateInputs candidate_traced_input;
  CandidateArena candidate_traced(candidate_traced_input);
  candidate_traced.reset();
  CandidateParts candidate_traced_parts =
      make_parts(candidate_traced_input, candidate_traced);
  with_csr(base_mode, [&] {
    invoke_candidate(candidate_traced_parts, &candidate_traced_parts.trace);
  });
  require(candidate_base.workspace_equal(candidate_traced) &&
              candidate_base.output_equal(candidate_traced),
          "ordinary and traced candidate baselines disagree");

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      const unsigned setting =
          (saved & ~0xE07Fu) | 0x1F80u | rounding | flush;
      std::cout << "P0055 environment: rounding=" << std::hex << rounding
                << " flush=" << flush << std::dec << '\n' << std::flush;

      for (const bool observed : {false, true}) {
        {
          Ratio1Inputs inputs;
          Ratio1Arena arena(inputs);
          inputs.reset();
          arena.reset();
          Ratio1Parts parts = make_parts(inputs, arena);
          with_csr(setting, [&] {
            invoke_ratio1(parts, observed ? &parts.trace : nullptr);
          });
          const Ratio1Arena& expected = observed ? ratio_traced : ratio_base;
          require(arena.workspace_equal(expected) &&
                      arena.output_equal(expected) &&
                      arena.trace_equal(expected),
                  "ratio-1 success depends on the floating-point environment");
        }
        {
          CandidateInputs inputs;
          CandidateArena arena(inputs);
          inputs.reset();
          arena.reset();
          CandidateParts parts = make_parts(inputs, arena);
          with_csr(setting, [&] {
            invoke_candidate(parts, observed ? &parts.trace : nullptr);
          });
          const CandidateArena& expected =
              observed ? candidate_traced : candidate_base;
          require(arena.workspace_equal(expected) &&
                      arena.output_equal(expected) &&
                      arena.trace_equal(expected),
                  "candidate success depends on the floating-point environment");
        }
        {
          Ratio1Inputs inputs;
          Ratio1Arena arena(inputs);
          inputs.reset();
          arena.reset();
          Ratio1Parts parts = make_parts(inputs, arena);
          parts.packed = parts.packed.first(
              inputs.shape.index_head_dim / 2 - 1);
          const Ratio1Arena before = arena;
          with_csr(setting, [&] {
            rejects_invalid([&] {
              invoke_ratio1(parts, observed ? &parts.trace : nullptr);
            });
          });
          require(arena.full_equal(before),
                  "ratio-1 rejection changed storage under a mode");
        }
        {
          CandidateInputs inputs;
          CandidateArena arena(inputs);
          inputs.reset();
          arena.reset();
          CandidateParts parts = make_parts(inputs, arena);
          parts.params.wq_b.scale_b = parts.params.wq_b.scale_b.first(
              parts.params.wq_b.scale_b.size() - 1);
          const CandidateArena before = arena;
          with_csr(setting, [&] {
            rejects_invalid([&] {
              invoke_candidate(parts, observed ? &parts.trace : nullptr);
            });
          });
          require(arena.full_equal(before),
                  "candidate rejection changed storage under a mode");
        }
        {
          Ratio1Inputs inputs;
          Ratio1Arena arena(inputs);
          inputs.reset();
          arena.reset();
          std::fill(inputs.x.begin(), inputs.x.end(), std::uint16_t{0});
          inputs.x[0] = 0x7F7Fu;
          std::fill(inputs.wkv.begin(), inputs.wkv.end(), std::uint16_t{0});
          inputs.wkv[0] = 0x7F7Fu;
          const Ratio1Inputs before_input = inputs;
          const Ratio1Arena before = arena;
          Ratio1Parts parts = make_parts(inputs, arena);
          with_csr(setting, [&] {
            rejects_invalid([&] {
              invoke_ratio1(parts, observed ? &parts.trace : nullptr);
            });
          });
          require(inputs.readonly_equal(before_input) &&
                      arena.output_equal(before) && arena.trace_equal(before) &&
                      arena.tails_intact(),
                  "ratio-1 numeric failure changed protected storage under a mode");
        }
        {
          CandidateInputs inputs;
          CandidateArena arena(inputs);
          inputs.reset();
          arena.reset();
          std::fill(inputs.x.begin(), inputs.x.end(), std::uint16_t{0});
          inputs.x[0] = 0x7F7Fu;
          std::fill(inputs.weights_proj.begin(), inputs.weights_proj.end(),
                    std::uint16_t{0});
          inputs.weights_proj[0] = 0x7F7Fu;
          const CandidateInputs before_input = inputs;
          const CandidateArena before = arena;
          CandidateParts parts = make_parts(inputs, arena);
          with_csr(setting, [&] {
            rejects_invalid([&] {
              invoke_candidate(parts, observed ? &parts.trace : nullptr);
            });
          });
          require(inputs.readonly_equal(before_input) &&
                      arena.output_equal(before) && arena.trace_equal(before) &&
                      arena.tails_intact(),
                  "candidate numeric failure changed protected storage under a mode");
        }
        {
          Ratio1Inputs inputs;
          Ratio1Arena arena(inputs);
          inputs.reset();
          arena.reset();
          const Ratio1Inputs before_input = inputs;
          const Ratio1Arena before = arena;
          Ratio1Parts parts = make_parts(inputs, arena);
          with_csr(setting, [&] {
            rejects_runtime([&] {
              invoke_ratio1(parts, observed ? &parts.trace : nullptr, 1);
            });
          });
          require(inputs.readonly_equal(before_input) &&
                      arena.output_equal(before) && arena.trace_equal(before) &&
                      arena.tails_intact(),
                  "ratio-1 exhaustion changed protected storage under a mode");
        }
        {
          CandidateInputs inputs;
          CandidateArena arena(inputs);
          inputs.reset();
          arena.reset();
          const CandidateInputs before_input = inputs;
          const CandidateArena before = arena;
          CandidateParts parts = make_parts(inputs, arena);
          with_csr(setting, [&] {
            rejects_runtime([&] {
              invoke_candidate(parts, observed ? &parts.trace : nullptr, 1);
            });
          });
          require(inputs.readonly_equal(before_input) &&
                      arena.output_equal(before) && arena.trace_equal(before) &&
                      arena.tails_intact(),
                  "candidate exhaustion changed protected storage under a mode");
        }
      }
    }
  }

  {
    const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | 0x3Fu;
    Ratio1Inputs inputs;
    Ratio1Arena arena(inputs);
    inputs.reset();
    arena.reset();
    Ratio1Parts parts = make_parts(inputs, arena);
    with_csr(setting, [&] { invoke_ratio1(parts, &parts.trace); });
    require(arena.workspace_equal(ratio_traced) &&
                arena.output_equal(ratio_traced) &&
                arena.trace_equal(ratio_traced),
            "sticky exception flags changed a successful ratio-1 result");

    CandidateInputs candidate_inputs;
    CandidateArena candidate(candidate_inputs);
    candidate_inputs.reset();
    candidate.reset();
    CandidateParts candidate_parts =
        make_parts(candidate_inputs, candidate);
    with_csr(setting, [&] {
      invoke_candidate(candidate_parts, &candidate_parts.trace);
    });
    require(candidate.workspace_equal(candidate_traced) &&
                candidate.output_equal(candidate_traced) &&
                candidate.trace_equal(candidate_traced),
            "sticky exception flags changed a successful candidate result");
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
    std::cerr << "candidate_indexer_contract: expected --suite {contract|environment}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment") {
    std::cerr << "candidate_indexer_contract: unknown or empty suite\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      stage("success");
      success_contract();
      stage("metadata");
      metadata_contract();
      stage("preflight");
      preflight_contract();
      stage("alias");
      alias_contract();
      stage("runtime");
      runtime_contract();
      stage("pool");
      pool_contract();
      stage("resource");
      resource_contract();
    } else {
      environment_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0055 candidate indexer " << suite << ": " << error.what()
              << '\n';
    return 1;
  }
  std::cout << "P0055 candidate indexer " << suite << " suite passed\n";
  return 0;
}
