// P0056 Reindex indexer metadata, storage, failure, pool-domain, resource and
// environment contract suite. The private 32/32/2/64 shape performs real
// arithmetic; the public model shape is covered by the public consumer. The
// shared pool selection helper is exercised directly on large synthetic score
// vectors without rerunning the Q history.

#include "reindex_indexer_detail.h"
#include "reindex_indexer_production_fixture.h"

#include "df/attn/reindex_indexer.h"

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
using reindex_indexer_test::kBlockSize;
using reindex_indexer_test::kContext;
using reindex_indexer_test::kFill16;
using reindex_indexer_test::kFill32;
using reindex_indexer_test::kFill8;
using reindex_indexer_test::kPad;
using reindex_indexer_test::kTopk;
using reindex_indexer_test::kTopkBlocks;
using reindex_indexer_test::ReindexArena;
using reindex_indexer_test::ReindexInputs;
using reindex_indexer_test::ReindexShape;
using ReindexTrace = detail::ReindexIndexerTrace;
using ReindexDetailShape = detail::FullIndexerShape;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

struct TestFailure : std::logic_error {
  using std::logic_error::logic_error;
};

void require(bool condition, std::string_view message) {
  if (!condition) throw TestFailure(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0056 contract: " << name << '\n' << std::flush;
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
    const bool unchanged = _mm_getcsr() == setting;
    _mm_setcsr(previous);
    require(unchanged,
            "reindex indexer changed the floating-point environment on failure");
    throw;
  }
  const bool unchanged = _mm_getcsr() == setting;
  _mm_setcsr(previous);
  require(unchanged, "reindex indexer changed the floating-point environment");
}

struct ReindexParts {
  std::span<const std::uint16_t> x, qr;
  attn::FullIndexerHistory history;
  attn::FullIndexerParams params;
  attn::CandidatePool pool;
  attn::ReindexIndexerWorkspace work;
  std::span<std::int32_t> selected;
  ReindexTrace trace;
  ReindexDetailShape shape;
  std::uint32_t position = 0;
};

ReindexParts make_parts(const ReindexInputs& inputs, ReindexArena& arena) {
  ReindexParts parts;
  parts.x = inputs.x_span();
  parts.qr = inputs.qr_span();
  parts.history = inputs.history();
  parts.params = inputs.params();
  parts.pool = inputs.pool();
  parts.work = arena.workspace();
  parts.selected = arena.selected_out();
  parts.trace = arena.trace<ReindexTrace>();
  parts.shape = arena.shape_value<ReindexDetailShape>();
  parts.position = inputs.position;
  return parts;
}

std::span<const std::int32_t> invoke_reindex(const ReindexParts& parts,
                                             const ReindexTrace* trace,
                                             unsigned budget = 12288,
                                             bool by_value = true) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before, "one reindex call changed MXCSR");
  };
  try {
    std::span<const std::int32_t> result;
    if (trace != nullptr && by_value)
      result = detail::trace_reindex_indexer(
          parts.x, parts.qr, parts.position, parts.history, parts.pool,
          parts.params, parts.work, parts.selected, *trace, parts.shape,
          budget);
    else
      result = detail::evaluate_reindex_indexer(
          parts.x, parts.qr, parts.position, parts.history, parts.pool,
          parts.params, parts.work, parts.selected, trace, parts.shape,
          budget);
    unchanged();
    return result;
  } catch (...) {
    unchanged();
    throw;
  }
}

int numeric_key(std::uint16_t bits) {
  if ((bits & 0x7FFFu) == 0) return 0;
  if ((bits & 0x8000u) != 0) return -(bits & 0x7FFFu);
  return bits & 0x7FFFu;
}

std::vector<std::int32_t> expected_selection(
    std::span<const std::uint16_t> scores,
    std::span<const std::int32_t> slots, std::size_t limit) {
  require(scores.size() == slots.size(),
          "independent selection lengths differ");
  std::vector<std::size_t> order(scores.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t left, std::size_t right) {
                     const int left_key = numeric_key(scores[left]);
                     const int right_key = numeric_key(scores[right]);
                     if (left_key != right_key) return left_key > right_key;
                     return left < right;
                   });
  std::vector<std::int32_t> result;
  result.reserve(limit);
  for (std::size_t index = 0; index < limit; ++index)
    result.push_back(slots[order[index]]);
  std::sort(result.begin(), result.end());
  return result;
}

template <class T>
std::vector<T> to_vector(std::span<const T> values) {
  return {values.begin(), values.end()};
}

void check_success(const ReindexInputs& inputs, const ReindexArena& arena,
                   std::span<const std::int32_t> result, bool observed) {
  const std::size_t rows = inputs.rows();
  const std::size_t emitted = inputs.capacity();
  const std::size_t pool = inputs.pool_size();
  const std::size_t q_width = inputs.q_width();

  require(result.data() == arena.out_selected.data() &&
              result.size() == emitted,
          "selected descriptor does not borrow the formal prefix");
  require(arena.tails_intact(), "successful reindex call changed a tail");

  const auto actual_slots = inputs.pool_slots();
  require(actual_slots.size() == pool &&
              reindex_indexer_test::prefix_equal(arena.work_pool_slots,
                                                 actual_slots, pool),
          "pool slots do not expand the explicit block ids");
  const auto expected = expected_selection(
      std::span<const std::uint16_t>(arena.work_pool_score.data(), pool),
      std::span<const std::int32_t>(arena.work_pool_slots.data(), pool),
      emitted);
  require(result.size() == expected.size() &&
              std::equal(result.begin(), result.end(), expected.begin()),
          "selection differs from the independent pool choice");

  for (std::size_t index = 0; index < result.size(); ++index) {
    const std::int32_t slot = result[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < rows,
            "selection contains an out-of-range slot");
    if (index != 0)
      require(result[index - 1] < slot,
              "selection is not strictly ascending");
  }
  if (rows <= kTopk) {
    require(result.size() == rows, "small history did not select every row");
    for (std::size_t index = 0; index < rows; ++index)
      require(result[index] == static_cast<std::int32_t>(index),
              "complete visible history was not returned in slot order");
  }

  if (observed) {
    require(reindex_indexer_test::prefix_equal(
                arena.tr_pool_slots, arena.work_pool_slots, pool) &&
                reindex_indexer_test::prefix_equal(
                    arena.tr_pool_score, arena.work_pool_score, pool) &&
                reindex_indexer_test::prefix_equal(
                    arena.tr_q_projected, arena.work_projected, q_width) &&
                reindex_indexer_test::prefix_equal(
                    arena.tr_q_rotated, arena.work_rotated, q_width) &&
                reindex_indexer_test::prefix_equal(
                    arena.tr_q_packed, arena.work_q_packed, q_width / 2) &&
                reindex_indexer_test::prefix_equal(
                    arena.tr_q_scales, arena.work_q_scales, q_width / 32) &&
                reindex_indexer_test::prefix_equal(
                    arena.tr_weights_projected, arena.work_weights_projected,
                    inputs.shape.heads) &&
                reindex_indexer_test::prefix_equal(
                    arena.tr_weights_scaled, arena.work_weights_scaled,
                    inputs.shape.heads),
            "trace seams differ from the same-call workspace");
  } else {
    require(!reindex_indexer_test::any_not_fill(
                arena.tr_pool_score, pool, kFill16) &&
                !reindex_indexer_test::any_not_fill(
                    arena.tr_pool_slots, pool,
                    static_cast<std::int32_t>(kFill32)) &&
                !reindex_indexer_test::any_not_fill(
                    arena.tr_q_projected, q_width, kFill16) &&
                !reindex_indexer_test::any_not_fill(
                    arena.tr_q_rotated, q_width, kFill16) &&
                !reindex_indexer_test::any_not_fill(
                    arena.tr_q_packed, q_width / 2, kFill8) &&
                !reindex_indexer_test::any_not_fill(
                    arena.tr_q_scales, q_width / 32, kFill8) &&
                !reindex_indexer_test::any_not_fill(
                    arena.tr_weights_projected, inputs.shape.heads, kFill16) &&
                !reindex_indexer_test::any_not_fill(
                    arena.tr_weights_scaled, inputs.shape.heads, kFill16),
            "ordinary reindex call wrote an observation");
  }
}

void check_both(const ReindexInputs& ordinary_input,
                const ReindexInputs& traced_input, ReindexArena& ordinary,
                ReindexArena& traced) {
  const ReindexInputs ordinary_before = ordinary_input;
  const ReindexInputs traced_before = traced_input;
  ReindexParts ordinary_parts = make_parts(ordinary_input, ordinary);
  ReindexParts traced_parts = make_parts(traced_input, traced);
  const auto ordinary_result = invoke_reindex(ordinary_parts, nullptr);
  const auto traced_result =
      invoke_reindex(traced_parts, &traced_parts.trace);
  check_success(ordinary_input, ordinary, ordinary_result, false);
  check_success(traced_input, traced, traced_result, true);
  require(ordinary_input.readonly_equal(ordinary_before) &&
              traced_input.readonly_equal(traced_before),
          "successful reindex call changed read-only material");
  require(ordinary.workspace_equal(traced) && ordinary.output_equal(traced),
          "ordinary and traced reindex calls disagree");
}

template <class Mutate>
void rejected_with(std::string_view label, bool observed, Mutate mutate) {
  ReindexInputs inputs;
  ReindexArena arena(inputs);
  inputs.reset();
  arena.reset();
  ReindexParts parts = make_parts(inputs, arena);
  mutate(inputs, arena, parts);
  const ReindexInputs before_input = inputs;
  const ReindexArena before_arena = arena;
  try {
    rejects_invalid(
        [&] { invoke_reindex(parts, observed ? &parts.trace : nullptr); });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(before_input),
          std::string(label) + " changed read-only input");
  require(arena.full_equal(before_arena),
          std::string(label) + " changed caller storage");
}

template <class Mutate>
void rejected_at(std::uint32_t position, std::string_view label, bool observed,
                 Mutate mutate) {
  ReindexInputs inputs(ReindexShape{}, position);
  ReindexArena arena(inputs);
  inputs.reset();
  arena.reset();
  ReindexParts parts = make_parts(inputs, arena);
  mutate(inputs, arena, parts);
  const ReindexInputs before_input = inputs;
  const ReindexArena before_arena = arena;
  try {
    rejects_invalid(
        [&] { invoke_reindex(parts, observed ? &parts.trace : nullptr); });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(before_input),
          std::string(label) + " changed read-only input");
  require(arena.full_equal(before_arena),
          std::string(label) + " changed caller storage");
}

template <class Mutate>
void rejected_overflow_with(std::string_view label, bool observed,
                            Mutate mutate) {
  ReindexInputs inputs;
  ReindexArena arena(inputs);
  inputs.reset();
  arena.reset();
  ReindexParts parts = make_parts(inputs, arena);
  mutate(inputs, arena, parts);
  const ReindexInputs before_input = inputs;
  const ReindexArena before_arena = arena;
  try {
    rejects_overflow(
        [&] { invoke_reindex(parts, observed ? &parts.trace : nullptr); });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(before_input) &&
              arena.full_equal(before_arena),
          std::string(label) + " changed caller storage");
}

void rejected_budget(std::string_view label, bool observed, unsigned budget) {
  ReindexInputs inputs;
  ReindexArena arena(inputs);
  inputs.reset();
  arena.reset();
  ReindexParts parts = make_parts(inputs, arena);
  const ReindexInputs before_input = inputs;
  const ReindexArena before_arena = arena;
  try {
    rejects_invalid([&] {
      invoke_reindex(parts, observed ? &parts.trace : nullptr, budget);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(before_input) &&
              arena.full_equal(before_arena),
          std::string(label) + " changed caller storage");
}

void success_contract() {
  for (const std::uint32_t position : {0u, 1u, 7u, 8u, 9u, 131u}) {
    ReindexInputs ordinary_input(ReindexShape{}, position);
    ReindexInputs traced_input(ReindexShape{}, position);
    ReindexArena ordinary(ordinary_input), traced(traced_input);
    ordinary.reset();
    traced.reset();
    check_both(ordinary_input, traced_input, ordinary, traced);
  }
  for (const std::size_t index_head_dim :
       {std::size_t{64}, std::size_t{96}}) {
    ReindexInputs ordinary_input(ReindexShape{32, 32, 2, index_head_dim});
    ReindexInputs traced_input(ReindexShape{32, 32, 2, index_head_dim});
    ReindexArena ordinary(ordinary_input), traced(traced_input);
    ordinary.reset();
    traced.reset();
    check_both(ordinary_input, traced_input, ordinary, traced);
  }
  {
    ReindexInputs inputs(ReindexShape{}, 23);
    inputs.zero_material();
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    const auto result = invoke_reindex(parts, nullptr);
    check_success(inputs, arena, result, false);
    for (std::size_t index = 0; index < inputs.pool_size(); ++index)
      require(arena.work_pool_score[index] == 0,
              "zero material did not produce zero pool scores");
    for (std::size_t index = 0; index < inputs.capacity(); ++index)
      require(result[index] == static_cast<std::int32_t>(index),
              "zero ties did not keep the lowest global slots");
  }
  {
    const std::uint32_t position = 16392;
    const std::size_t rows = static_cast<std::size_t>(position) + 1;
    const std::size_t count = (rows + kBlockSize - 1) / kBlockSize;
    std::vector<std::int32_t> cropped;
    cropped.reserve(count - 2);
    for (std::size_t block = 0; block < count; ++block)
      if (block != 0 && block != 1000)
        cropped.push_back(static_cast<std::int32_t>(block));
    require(cropped.size() == kTopkBlocks,
            "cropped pool did not retain the block limit");
    require(cropped.back() == static_cast<std::int32_t>(count - 1),
            "cropped pool did not retain the latest block");
    ReindexInputs ordinary_input(ReindexShape{}, position, cropped);
    ReindexInputs traced_input(ReindexShape{}, position, cropped);
    ReindexArena ordinary(ordinary_input), traced(traced_input);
    ordinary.reset();
    traced.reset();
    check_both(ordinary_input, traced_input, ordinary, traced);
    require(std::find(ordinary.work_pool_slots.begin(),
                      ordinary.work_pool_slots.begin() +
                          static_cast<std::ptrdiff_t>(
                              ordinary_input.pool_size()),
                      static_cast<std::int32_t>(position)) !=
                ordinary.work_pool_slots.begin() +
                    static_cast<std::ptrdiff_t>(ordinary_input.pool_size()),
            "current row is not visible in the cropped pool");
  }
  {
    ReindexInputs inputs;
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.selected = arena.selected_out_exact();
    parts.trace = arena.trace_exact<ReindexTrace>();
    const auto result = invoke_reindex(parts, &parts.trace);
    check_success(inputs, arena, result, true);
    require(arena.tails_intact(),
            "exact-capacity descriptors changed a tail");
  }
  {
    ReindexInputs pointer_input, value_input;
    ReindexArena pointer_arena(pointer_input), value_arena(value_input);
    pointer_arena.reset();
    value_arena.reset();
    ReindexParts pointer_parts = make_parts(pointer_input, pointer_arena);
    ReindexParts value_parts = make_parts(value_input, value_arena);
    const auto pointer_result =
        invoke_reindex(pointer_parts, &pointer_parts.trace, 12288, false);
    const auto value_result =
        invoke_reindex(value_parts, &value_parts.trace, 12288, true);
    check_success(pointer_input, pointer_arena, pointer_result, true);
    check_success(value_input, value_arena, value_result, true);
    require(pointer_arena.full_equal(value_arena),
            "pointer and by-value trace entries disagree");
  }
}

void selection_contract() {
  const long page_size = sysconf(_SC_PAGESIZE);
  require(page_size > 0, "page size unavailable");
  const auto page = static_cast<std::size_t>(page_size);
  void* guarded = mmap(nullptr, page, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "selection guard mapping failed");
  try {
    const auto protected_scores = std::span<const std::uint16_t>(
        static_cast<const std::uint16_t*>(guarded), 1);
    const auto protected_slots = std::span<const std::int32_t>(
        static_cast<const std::int32_t*>(guarded), 1);
    const std::array<std::uint16_t, 1> score{0};
    const std::array<std::int32_t, 1> slot{0};
    rejects_invalid([&] {
      detail::select_reindex_pool(protected_scores, slot, {});
    });
    rejects_invalid([&] {
      detail::select_reindex_pool(score, protected_slots, {});
    });
    rejects_invalid([&] {
      detail::select_reindex_pool(protected_scores, slot,
          std::span<std::int32_t>(static_cast<std::int32_t*>(guarded), 1));
    });
    rejects_invalid([&] {
      detail::select_reindex_pool(score, protected_slots,
          std::span<std::int32_t>(static_cast<std::int32_t*>(guarded), 1));
    });
  } catch (...) {
    munmap(guarded, page);
    throw;
  }
  require(munmap(guarded, page) == 0, "selection guard unmap failed");
  constexpr std::size_t kLimit = kTopk;
  const std::size_t slot_capacity = std::max<std::size_t>(kLimit + 1, 1024);
  std::vector<std::int32_t> slots(slot_capacity);
  std::iota(slots.begin(), slots.end(), std::int32_t{10});

  const auto run_case = [&](std::span<const std::uint16_t> scores,
                            std::size_t limit) {
    std::vector<std::int32_t> selected(kLimit + kPad,
                                       static_cast<std::int32_t>(kFill32));
    const auto used_slots =
        std::span<const std::int32_t>(slots).first(scores.size());
    const std::size_t returned = detail::select_reindex_pool(
        scores, used_slots, std::span<std::int32_t>(selected).first(limit));
    require(returned == limit,
            "pool selection returned the wrong fixed count");
    const auto expected = expected_selection(scores, used_slots, limit);
    require(expected.size() == returned,
            "independent selection length is inconsistent");
    require(std::equal(selected.begin(),
                       selected.begin() + static_cast<std::ptrdiff_t>(returned),
                       expected.begin()),
            "pool selection differs from the independent choice");
    require(reindex_indexer_test::tail_is(
                selected, returned, std::int32_t(kFill32)),
            "pool selection wrote a protected tail");
  };

  {
    std::vector<std::uint16_t> scores(kLimit + 1, 0x0000u);
    scores.back() = 0x8000u;
    run_case(scores, kLimit);
  }
  {
    std::vector<std::uint16_t> scores(kLimit + 1, 0xBF80u);
    run_case(scores, kLimit);
  }
  {
    std::vector<std::uint16_t> scores(kLimit + 1, 0x0000u);
    for (std::size_t index = 0; index < scores.size(); ++index)
      scores[index] = (index % 2 == 0) ? 0x0000u : 0x8000u;
    run_case(scores, kLimit);
  }
  {
    std::vector<std::uint16_t> scores(kLimit + 1, 0xBF80u);
    scores.back() = 0x3F80u;
    run_case(scores, kLimit);
  }
  {
    std::vector<std::uint16_t> scores(1024, 0x3F80u);
    for (std::size_t index = 0; index < scores.size(); ++index)
      scores[index] = static_cast<std::uint16_t>(
          0x3F80u + static_cast<std::uint16_t>(index % 8));
    run_case(scores, kLimit);
  }
  {
    std::vector<std::uint16_t> scores(511, 0x3F80u);
    run_case(scores, scores.size());
  }
  {
    std::vector<std::uint16_t> scores(512, 0x3F80u);
    run_case(scores, scores.size());
  }

  {
    std::vector<std::uint16_t> scores(kLimit, 0x3F80u);
    std::vector<std::int32_t> selected(kLimit + kPad, 0);
    std::vector<std::int32_t> bad_slots(slots.begin(), slots.begin() + kLimit);
    std::swap(bad_slots[0], bad_slots[1]);
    rejects_invalid([&] {
      detail::select_reindex_pool(
          scores, bad_slots,
          std::span<std::int32_t>(selected).first(kLimit));
    });
    require(reindex_indexer_test::tail_is(
                selected, 0, std::int32_t{0}),
            "pool slot rejection changed caller storage");
  }
  {
    std::vector<std::uint16_t> scores(kLimit, 0x3F80u);
    std::vector<std::int32_t> selected(kLimit + kPad, 0);
    rejects_invalid([&] {
      detail::select_reindex_pool(
          scores, std::span<const std::int32_t>(slots).first(kLimit - 1),
          std::span<std::int32_t>(selected).first(kLimit));
    });
  }
  {
    std::vector<std::uint16_t> scores(kLimit, 0x3F80u);
    scores[3] = 0x7F80u;
    std::vector<std::int32_t> selected(kLimit + kPad, 0);
    rejects_invalid([&] {
      detail::select_reindex_pool(
          scores, std::span<const std::int32_t>(slots).first(kLimit),
          std::span<std::int32_t>(selected).first(kLimit));
    });
  }
  {
    std::vector<std::uint16_t> scores(kLimit, 0x3F80u);
    std::vector<std::int32_t> selected(kLimit + kPad, 0);
    rejects_invalid([&] {
      detail::select_reindex_pool(
          scores, std::span<const std::int32_t>(slots).first(kLimit),
          std::span<std::int32_t>(selected).first(kLimit - 1));
    });
  }
  {
    std::vector<std::uint16_t> scores(kLimit, 0x3F80u);
    std::vector<std::int32_t> selected(kLimit + kPad, 0);
    rejects_invalid([&] {
      detail::select_reindex_pool(
          std::span<const std::uint16_t>{},
          std::span<const std::int32_t>{},
          std::span<std::int32_t>(selected).first(kLimit));
    });
  }
  {
    std::vector<std::int32_t> shared(2 * kLimit + kPad, 0);
    const auto before = shared;
    const auto scores = std::span<const std::uint16_t>(
        reinterpret_cast<const std::uint16_t*>(shared.data()), kLimit);
    rejects_invalid([&] {
      detail::select_reindex_pool(
          scores, std::span<const std::int32_t>(slots).first(kLimit),
          std::span<std::int32_t>(shared).first(kLimit));
    });
    require(shared == before,
            "pool alias rejection changed caller storage");
  }
}

void metadata_contract(bool observed) {
  for (const bool empty : {false, true}) {
    for (std::size_t role = 0; role < 24; ++role) {
      if (!observed && role >= 16) continue;
      rejected_with("independent capacity gate", observed,
          [role, empty](ReindexInputs&, ReindexArena&, ReindexParts& p) {
            const auto shorten = [empty](auto& values, std::size_t used) {
              values = values.first(empty ? 0 : used - 1);
            };
            const auto r = p.shape.q_rank;
            const auto h = p.shape.heads;
            const auto i = p.shape.index_head_dim;
            const auto q = h * i;
            const auto n = static_cast<std::size_t>(p.position) + 1;
            const auto blocks = (n + kBlockSize - 1) / kBlockSize;
            const auto a = (std::min(kTopkBlocks, blocks) - 1) * kBlockSize +
                           (n - (blocks - 1) * kBlockSize);
            const auto m = std::min(kTopk, n);
            switch (role) {
              case 0: shorten(p.work.q_projection.input_codes, r); break;
              case 1: shorten(p.work.q_projection.input_scales, r / 32); break;
              case 2: shorten(p.work.weights_projection.accumulator_bits, h); break;
              case 3: shorten(p.work.q_rope.rotated_bits, std::size_t{64}); break;
              case 4: shorten(p.work.q_projected_bf16, q); break;
              case 5: shorten(p.work.q_rotated_bf16, q); break;
              case 6: shorten(p.work.q_reconstructed_bf16, q); break;
              case 7: shorten(p.work.q_packed, q / 2); break;
              case 8: shorten(p.work.q_scales, q / 32); break;
              case 9: shorten(p.work.weights_projected_bf16, h); break;
              case 10: shorten(p.work.weights_scaled_bf16, h); break;
              case 11: shorten(p.work.k_row_bf16, i); break;
              case 12: shorten(p.work.pool_score_bf16, a); break;
              case 13: shorten(p.work.pool_slots, a); break;
              case 14: shorten(p.work.selected, m); break;
              case 15: shorten(p.selected, m); break;
              case 16: shorten(p.trace.q_projected_bf16, q); break;
              case 17: shorten(p.trace.q_rotated_bf16, q); break;
              case 18: shorten(p.trace.q_packed, q / 2); break;
              case 19: shorten(p.trace.q_scales, q / 32); break;
              case 20: shorten(p.trace.weights_projected_bf16, h); break;
              case 21: shorten(p.trace.weights_scaled_bf16, h); break;
              case 22: shorten(p.trace.pool_slots, a); break;
              default: shorten(p.trace.pool_score_bf16, a); break;
            }
          });
    }
  }
  rejected_with("short x", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.x = p.x.first(p.x.size() - 1);
                });
  rejected_with("long x", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                  in.x.push_back(0);
                  p.x = {in.x.data(), in.x.size()};
                });
  rejected_with("short qr", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.qr = p.qr.first(p.qr.size() - 1);
                });
  rejected_with("long qr", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                  in.qr.push_back(0);
                  p.qr = {in.qr.data(), in.qr.size()};
                });
  rejected_with("short weights", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.params.weights_proj_bf16 =
                      p.params.weights_proj_bf16.first(
                          p.params.weights_proj_bf16.size() - 1);
                });
  rejected_with("long weights", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                  in.weights.push_back(0);
                  p.params.weights_proj_bf16 = {in.weights.data(),
                                                in.weights.size()};
                });
  rejected_with("short wq codes", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.params.wq_b.w_codes =
                      p.params.wq_b.w_codes.first(
                          p.params.wq_b.w_codes.size() - 1);
                });
  rejected_with("long wq codes", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                  in.wq_codes.push_back(0);
                  p.params.wq_b.w_codes = {in.wq_codes.data(),
                                           in.wq_codes.size()};
                });
  rejected_with("short wq scales", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.params.wq_b.scale_b =
                      p.params.wq_b.scale_b.first(
                          p.params.wq_b.scale_b.size() - 1);
                });
  rejected_with("long wq scales", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                  in.wq_scales.push_back(0);
                  p.params.wq_b.scale_b = {in.wq_scales.data(),
                                           in.wq_scales.size()};
                });
  rejected_with("short history packed", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.history.packed =
                      p.history.packed.first(p.history.packed.size() - 1);
                });
  rejected_with("long history packed", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                  in.history_packed.push_back(0);
                  p.history = {in.history_packed, in.history_scales};
                });
  rejected_with("short history scales", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.history.scales =
                      p.history.scales.first(p.history.scales.size() - 1);
                });
  rejected_with("long history scales", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                  in.history_scales.push_back(0);
                  p.history = {in.history_packed, in.history_scales};
                });
  rejected_with("matrix n mismatch", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.params.wq_b.n += 32;
                });
  rejected_with("matrix k mismatch", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.params.wq_b.k += 32;
                });
  rejected_with("position outside context", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.position = static_cast<std::uint32_t>(kContext);
                });
  for (const std::size_t bad : {std::size_t{0}, std::size_t{32},
                                std::size_t{65}}) {
    rejected_with("invalid index head dim", observed,
                  [bad](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                    p.shape.index_head_dim = bad;
                  });
  }
  rejected_with("zero dim", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.shape.dim = 0;
                });
  rejected_with("zero q_rank", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.shape.q_rank = 0;
                });
  rejected_with("zero heads", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.shape.heads = 0;
                });
  rejected_overflow_with(
      "private index head capacity", observed,
      [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
        p.shape.index_head_dim = 160;
      });

  rejected_with("pool position mismatch", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.pool.position += 1;
                });
  rejected_with("pool visible rows mismatch", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.pool.visible_rows += 1;
                });
  rejected_with("pool block count short", observed,
                [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                  p.pool.blocks =
                      p.pool.blocks.first(p.pool.blocks.size() - 1);
                });
  rejected_with("pool block count long", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                  in.blocks.push_back(static_cast<std::int32_t>(
                      in.block_count()));
                  p.pool = {in.position, in.rows(),
                            {in.blocks.data(), in.blocks.size()}};
                });
  rejected_with("pool block negative", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                  in.blocks[0] = -1;
                  p.pool.blocks = {in.blocks.data(), in.blocks.size()};
                });
  rejected_with("pool block outside", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                  in.blocks[0] =
                      static_cast<std::int32_t>(in.block_count());
                  p.pool.blocks = {in.blocks.data(), in.blocks.size()};
                });
  rejected_at(8, "pool block duplicate", observed,
              [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                in.blocks[0] = in.blocks[1];
                p.pool.blocks = {in.blocks.data(), in.blocks.size()};
              });
  rejected_at(8, "pool block descending", observed,
              [](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
                std::swap(in.blocks[0], in.blocks[1]);
                p.pool.blocks = {in.blocks.data(), in.blocks.size()};
              });
  {
    const std::uint32_t position = 16392;
    const std::size_t rows = static_cast<std::size_t>(position) + 1;
    const std::size_t count = (rows + kBlockSize - 1) / kBlockSize;
    std::vector<std::int32_t> blocks(kTopkBlocks);
    std::iota(blocks.begin(), blocks.end(), std::int32_t{0});
    require(blocks.back() < static_cast<std::int32_t>(count - 1),
            "missing-latest fixture unexpectedly contains the latest block");
    ReindexInputs inputs(ReindexShape{}, position, blocks);
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    const ReindexInputs before_input = inputs;
    const ReindexArena before_arena = arena;
    rejects_invalid(
        [&] { invoke_reindex(parts, observed ? &parts.trace : nullptr); });
    require(inputs.readonly_equal(before_input) &&
                arena.full_equal(before_arena),
            "missing latest block changed caller storage");
  }

  for (const std::uint16_t bits :
       {std::uint16_t{0x7F80u}, std::uint16_t{0x7FC1u}}) {
    rejected_with("late x nonfinite", observed,
                  [bits](ReindexInputs& in, ReindexArena&,
                         ReindexParts&) { in.x.back() = bits; });
    rejected_with("late qr nonfinite", observed,
                  [bits](ReindexInputs& in, ReindexArena&,
                         ReindexParts&) { in.qr.back() = bits; });
    rejected_with("late weights nonfinite", observed,
                  [bits](ReindexInputs& in, ReindexArena&,
                         ReindexParts&) { in.weights.back() = bits; });
  }
  for (const std::uint8_t code : {std::uint8_t{0x7Fu},
                                  std::uint8_t{0xFFu}}) {
    rejected_with("late wq code NaN", observed,
                  [code](ReindexInputs& in, ReindexArena&,
                         ReindexParts&) { in.wq_codes.back() = code; });
  }
  rejected_with("late wq scale NaN", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts&) {
                  in.wq_scales.back() = 0xFFu;
                });
  rejected_with("late history scale NaN", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts&) {
                  in.history_scales.back() = 0xFFu;
                });
  rejected_with("late history reconstructs Inf", observed,
                [](ReindexInputs& in, ReindexArena&, ReindexParts&) {
                  in.history_packed[0] = 0x77u;
                  in.history_scales[0] = 0xFEu;
                });

  for (const unsigned budget : {0u, 12289u})
    rejected_budget("invalid certification budget", observed, budget);
}

void pool_external_content_contract() {
  const std::uint32_t position = 16392;
  const std::size_t rows = static_cast<std::size_t>(position) + 1;
  const std::size_t count = (rows + kBlockSize - 1) / kBlockSize;
  std::vector<std::int32_t> blocks;
  blocks.reserve(count - 2);
  for (std::size_t block = 0; block < count; ++block)
    if (block != 0 && block != 1000)
      blocks.push_back(static_cast<std::int32_t>(block));

  for (const bool observed : {false, true}) {
    ReindexInputs inputs(ReindexShape{32, 32, 1, 64}, position, blocks);
    std::fill(inputs.history_packed.begin(),
              inputs.history_packed.begin() + 8 * 32, std::uint8_t{0x77});
    std::fill(inputs.history_scales.begin(),
              inputs.history_scales.begin() + 8 * 2, std::uint8_t{0xFF});
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    const ReindexInputs before_input = inputs;
    const auto result =
        invoke_reindex(parts, observed ? &parts.trace : nullptr);
    check_success(inputs, arena, result, observed);
    require(inputs.readonly_equal(before_input),
            "pool-external payload was modified");
    require(std::find(arena.work_pool_slots.begin(),
                      arena.work_pool_slots.begin() +
                          static_cast<std::ptrdiff_t>(inputs.pool_size()),
                      std::int32_t{0}) ==
                arena.work_pool_slots.begin() +
                    static_cast<std::ptrdiff_t>(inputs.pool_size()),
            "pool-external slot entered the consumed pool");
  }
}

void preflight_contract() {
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  const std::size_t page_bytes = static_cast<std::size_t>(page);
  const std::size_t largest_payload = std::size_t{16393} * 64 / 2;
  const std::size_t mapping_bytes =
      (largest_payload + page_bytes - 1) / page_bytes * page_bytes;
  void* guarded = ::mmap(nullptr, mapping_bytes, PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  const auto* raw16 = static_cast<const std::uint16_t*>(guarded);
  const auto* raw8 = static_cast<const std::uint8_t*>(guarded);
  const auto* raw32 = static_cast<const std::int32_t*>(guarded);

  try {
    for (const bool observed : {false, true}) {
      for (const int role : {0, 1, 2, 3, 4, 5, 6, 7}) {
        ReindexInputs inputs;
        ReindexArena arena(inputs);
        inputs.reset();
        arena.reset();
        ReindexParts parts = make_parts(inputs, arena);
        const std::size_t pool = inputs.pool_size();
        parts.x = {raw16, inputs.x.size()};
        parts.qr = {raw16, inputs.qr.size()};
        parts.params.weights_proj_bf16 = {raw16, inputs.weights.size()};
        parts.params.wq_b.w_codes = {raw8, inputs.wq_codes.size()};
        parts.params.wq_b.scale_b = {raw8, inputs.wq_scales.size()};
        parts.history.packed = {raw8, inputs.history_packed.size()};
        parts.history.scales = {raw8, inputs.history_scales.size()};
        parts.pool.blocks = {raw32, inputs.blocks.size()};
        const ReindexArena before = arena;
        switch (role) {
          case 0:
            parts.selected =
                parts.selected.first(inputs.capacity() - 1);
            break;
          case 1:
            parts.work.q_projected_bf16 =
                parts.work.q_projected_bf16.first(inputs.q_width() - 1);
            break;
          case 2:
            parts.shape.index_head_dim = 0;
            break;
          case 3:
            parts.history.scales =
                parts.history.scales.first(parts.history.scales.size() - 1);
            break;
          case 4:
            parts.params.wq_b.n -= 32;
            break;
          case 5:
            parts.pool.blocks =
                parts.pool.blocks.first(parts.pool.blocks.size() - 1);
            break;
          case 6:
            parts.pool.position += 1;
            break;
          default:
            if (observed)
              parts.trace.pool_score_bf16 =
                  parts.trace.pool_score_bf16.first(pool - 1);
            else
              parts.work.pool_slots =
                  parts.work.pool_slots.first(pool - 1);
            break;
        }
        rejects_invalid([&] {
          invoke_reindex(parts, observed ? &parts.trace : nullptr);
        });
        require(arena.full_equal(before),
                "reindex metadata was not checked before payload content");
      }
    }

    for (const bool observed : {false, true}) {
      ReindexInputs inputs(ReindexShape{}, 8);
      ReindexArena arena(inputs);
      inputs.reset();
      arena.reset();
      ReindexParts parts = make_parts(inputs, arena);
      parts.x = {raw16, inputs.x.size()};
      parts.qr = {raw16, inputs.qr.size()};
      parts.params.weights_proj_bf16 = {raw16, inputs.weights.size()};
      parts.params.wq_b.w_codes = {raw8, inputs.wq_codes.size()};
      parts.params.wq_b.scale_b = {raw8, inputs.wq_scales.size()};
      parts.history.packed = {raw8, inputs.history_packed.size()};
      parts.history.scales = {raw8, inputs.history_scales.size()};
      auto bad_blocks = inputs.blocks;
      std::swap(bad_blocks[0], bad_blocks[1]);
      parts.pool.blocks = bad_blocks;
      rejects_invalid([&] {
        invoke_reindex(parts, observed ? &parts.trace : nullptr);
      });
    }

    for (const bool observed : {false, true}) {
      const std::uint32_t position = 16392;
      const std::size_t rows = static_cast<std::size_t>(position) + 1;
      std::vector<std::int32_t> blocks(kTopkBlocks);
      std::iota(blocks.begin(), blocks.end(), std::int32_t{0});
      ReindexInputs inputs(ReindexShape{}, position, blocks);
      ReindexArena arena(inputs);
      arena.reset();
      ReindexParts parts = make_parts(inputs, arena);
      parts.x = {raw16, inputs.x.size()};
      parts.qr = {raw16, inputs.qr.size()};
      parts.params.weights_proj_bf16 = {raw16, inputs.weights.size()};
      parts.params.wq_b.w_codes = {raw8, inputs.wq_codes.size()};
      parts.params.wq_b.scale_b = {raw8, inputs.wq_scales.size()};
      parts.history.packed = {raw8, inputs.history_packed.size()};
      parts.history.scales = {raw8, inputs.history_scales.size()};
      rejects_invalid([&] {
        invoke_reindex(parts, observed ? &parts.trace : nullptr);
      });
      require(rows > kTopk,
              "missing-latest preflight fixture is not a long history");
    }
  } catch (...) {
    ::munmap(guarded, mapping_bytes);
    throw;
  }
  require(::munmap(guarded, mapping_bytes) == 0, "guarded munmap failed");
}

void mmap_pool_guard_contract() {
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  const std::size_t page_bytes = static_cast<std::size_t>(page);

  const ReindexShape shape{32, 32, 1, 128};
  const std::uint32_t position = 32767;
  const std::size_t rows = static_cast<std::size_t>(position) + 1;
  const std::size_t blocks_total = rows / kBlockSize;
  require(blocks_total == 4096, "mmap guard requires the fixed 4096 blocks");
  const std::size_t exclude_begin = 1024, exclude_end = 3072;
  std::vector<std::int32_t> blocks;
  blocks.reserve(kTopkBlocks);
  for (std::size_t block = 0; block < blocks_total; ++block)
    if (block < exclude_begin || block >= exclude_end)
      blocks.push_back(static_cast<std::int32_t>(block));
  require(blocks.size() == kTopkBlocks,
          "mmap guard did not retain the block limit");
  require(blocks.back() == static_cast<std::int32_t>(blocks_total - 1),
          "mmap guard did not retain the latest block");

  const std::size_t packed_bytes = rows * shape.index_head_dim / 2;
  const std::size_t scale_bytes = rows * shape.index_head_dim / 32;
  const std::size_t packed_map =
      (packed_bytes + page_bytes - 1) / page_bytes * page_bytes;
  const std::size_t scale_map =
      (scale_bytes + page_bytes - 1) / page_bytes * page_bytes;
  void* packed_raw = ::mmap(nullptr, packed_map, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(packed_raw != MAP_FAILED, "packed history mmap failed");
  void* scale_raw = ::mmap(nullptr, scale_map, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (scale_raw == MAP_FAILED) {
    ::munmap(packed_raw, packed_map);
    require(false, "scale history mmap failed");
  }
  auto* packed = static_cast<std::uint8_t*>(packed_raw);
  auto* scales = static_cast<std::uint8_t*>(scale_raw);
  std::fill(packed, packed + packed_bytes, std::uint8_t{0});
  std::fill(scales, scales + scale_bytes, std::uint8_t{127});
  require(reinterpret_cast<std::uintptr_t>(packed) % page_bytes == 0 &&
              reinterpret_cast<std::uintptr_t>(scales) % page_bytes == 0,
          "history mappings are not page aligned");

  const std::size_t packed_exclude_begin =
      exclude_begin * kBlockSize * (shape.index_head_dim / 2);
  const std::size_t packed_exclude_bytes =
      (exclude_end - exclude_begin) * kBlockSize * (shape.index_head_dim / 2);
  const std::size_t scale_exclude_begin =
      exclude_begin * kBlockSize * (shape.index_head_dim / 32);
  const std::size_t scale_exclude_bytes =
      (exclude_end - exclude_begin) * kBlockSize * (shape.index_head_dim / 32);
  require(packed_exclude_begin % page_bytes == 0 &&
              packed_exclude_bytes % page_bytes == 0 &&
              scale_exclude_begin % page_bytes == 0 &&
              scale_exclude_bytes % page_bytes == 0,
          "excluded history range is not page aligned");
  require(::mprotect(packed + packed_exclude_begin, packed_exclude_bytes,
                     PROT_NONE) == 0,
          "packed history mprotect failed");
  require(::mprotect(scales + scale_exclude_begin, scale_exclude_bytes,
                     PROT_NONE) == 0,
          "scale history mprotect failed");

  try {
    ReindexInputs inputs(shape, position, blocks);
    inputs.x.assign(shape.dim, 0);
    inputs.qr.assign(shape.q_rank, 0);
    inputs.weights.assign(shape.heads * shape.dim, 0);
    inputs.wq_codes.assign(inputs.q_width() * shape.q_rank, 0);
    inputs.wq_scales.assign((inputs.q_width() / 32) * (shape.q_rank / 32), 127);
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    parts.history.packed = {packed, packed_bytes};
    parts.history.scales = {scales, scale_bytes};
    const auto result = invoke_reindex(parts, nullptr);
    check_success(inputs, arena, result, false);
  } catch (...) {
    ::mprotect(packed + packed_exclude_begin, packed_exclude_bytes,
               PROT_READ | PROT_WRITE);
    ::mprotect(scales + scale_exclude_begin, scale_exclude_bytes,
               PROT_READ | PROT_WRITE);
    ::munmap(packed_raw, packed_map);
    ::munmap(scale_raw, scale_map);
    throw;
  }
  require(::mprotect(packed + packed_exclude_begin, packed_exclude_bytes,
                     PROT_READ | PROT_WRITE) == 0,
          "packed history mprotect restore failed");
  require(::mprotect(scales + scale_exclude_begin, scale_exclude_bytes,
                     PROT_READ | PROT_WRITE) == 0,
          "scale history mprotect restore failed");
  require(::munmap(packed_raw, packed_map) == 0, "packed history munmap failed");
  require(::munmap(scale_raw, scale_map) == 0, "scale history munmap failed");
}

void alias_contract() {
  ReindexInputs sizes;
  const std::size_t q_width = sizes.q_width();
  std::vector<std::uint16_t> ext16(q_width + sizes.shape.dim +
                                       sizes.shape.heads * sizes.shape.dim,
                                   0);
  for (std::size_t index = 0; index < ext16.size(); ++index)
    ext16[index] = reindex_indexer_test::anchor(index, 4);
  std::vector<std::uint8_t> ext8(
      2 * (sizes.wq_codes.size() + sizes.history_packed.size()) + 8, 0x30u);
  std::vector<std::int32_t> ext32(
      4 * std::max({sizes.rows(), sizes.capacity(), sizes.pool_size(),
                    sizes.block_count()}) +
          q_width + 64,
      0);
  const auto ext16_before = ext16;
  const auto ext8_before = ext8;
  const auto ext32_before = ext32;
  const auto byte_read = [](const std::vector<std::int32_t>& values,
                            std::size_t bytes) {
    return std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(values.data()), bytes);
  };

  for (const bool observed : {false, true}) {
    rejected_with("work/work overlap", observed,
                  [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                    p.work.q_projected_bf16 = p.work.q_rotated_bf16;
                  });
    rejected_with(
        "work/read-only overlap", observed,
        [&](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
          p.x = {ext16.data(), in.x.size()};
          p.work.q_projected_bf16 = {ext16.data(), in.q_width()};
        });
    rejected_with(
        "work/out overlap", observed,
        [&](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
          p.work.selected = {ext32.data(), in.capacity()};
          p.selected = {ext32.data(), in.capacity()};
        });
    rejected_with(
        "work/pool blocks overlap", observed,
        [&](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
          p.work.pool_slots = {ext32.data(), in.pool_size()};
          p.pool.blocks = {ext32.data(), in.blocks.size()};
        });
    rejected_with(
        "out/read-only overlap", observed,
        [&](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
          p.selected = {ext32.data(), in.capacity()};
          p.history.scales =
              byte_read(ext32, in.history_scales.size());
        });
    rejected_with(
        "out/pool blocks overlap", observed,
        [&](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
          p.selected = {ext32.data(), in.capacity()};
          p.pool.blocks = {ext32.data(), in.blocks.size()};
        });
    if (observed) {
      rejected_with(
          "work/trace overlap", observed,
          [&](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
            p.work.q_projected_bf16 = {ext16.data(), in.q_width()};
            p.trace.q_projected_bf16 = {ext16.data(), in.q_width()};
          });
      rejected_with(
          "work/pool trace overlap", observed,
          [&](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
            p.work.pool_score_bf16 = {ext16.data(), in.pool_size()};
            p.trace.pool_score_bf16 = {ext16.data(), in.pool_size()};
          });
      rejected_with(
          "out/trace overlap", observed,
          [&](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
            p.selected = {ext32.data(), in.capacity()};
            p.trace.pool_slots = {ext32.data(), in.pool_size()};
          });
      rejected_with("trace/trace overlap", observed,
                    [](ReindexInputs&, ReindexArena&, ReindexParts& p) {
                      p.trace.q_rotated_bf16 = p.trace.q_projected_bf16;
                    });
      rejected_with(
          "trace/read-only overlap", observed,
          [&](ReindexInputs& in, ReindexArena&, ReindexParts& p) {
            p.trace.q_projected_bf16 = {ext16.data(), in.q_width()};
            p.x = {ext16.data(), in.x.size()};
          });
    }
  }
  require(ext16 == ext16_before && ext8 == ext8_before &&
              ext32 == ext32_before,
          "reindex alias rejection changed external storage");

  {
    ReindexInputs inputs;
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.selected = arena.selected_out_exact();
    std::vector<std::int32_t> shared(2 * inputs.capacity(),
                                     static_cast<std::int32_t>(kFill32));
    parts.work.selected = {shared.data(), inputs.capacity()};
    parts.selected = {shared.data() + inputs.capacity(), inputs.capacity()};
    require(parts.selected.data() ==
                parts.work.selected.data() + parts.work.selected.size(),
            "reindex work/out spans are not exactly adjacent");
    const auto result = invoke_reindex(parts, nullptr);
    require(result.data() == parts.selected.data() &&
                result.size() == parts.selected.size(),
            "adjacent work/out descriptor was not borrowed");
    const std::size_t pool = inputs.pool_size();
    const auto expected = expected_selection(
        std::span<const std::uint16_t>(arena.work_pool_score.data(), pool),
        std::span<const std::int32_t>(arena.work_pool_slots.data(), pool),
        inputs.capacity());
    require(std::equal(result.begin(), result.end(), expected.begin()),
            "adjacent work/out selection differs from the pool choice");
  }
  {
    ReindexInputs inputs;
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.selected = arena.selected_out_exact();
    parts.trace = arena.trace_exact<ReindexTrace>();
    const std::size_t width = inputs.q_width();
    std::vector<std::uint16_t> shared(2 * width, kFill16);
    parts.trace.q_projected_bf16 = {shared.data(), width};
    parts.trace.q_rotated_bf16 = {shared.data() + width, width};
    require(parts.trace.q_rotated_bf16.data() ==
                parts.trace.q_projected_bf16.data() + width,
            "reindex trace spans are not exactly adjacent");
    const auto result = invoke_reindex(parts, &parts.trace);
    require(result.data() == arena.out_selected.data() &&
                result.size() == inputs.capacity(),
            "adjacent trace descriptor changed the formal output");
    require(reindex_indexer_test::prefix_equal(
                shared, arena.work_projected, width) &&
                reindex_indexer_test::prefix_equal(
                    std::vector<std::uint16_t>(
                        shared.begin() + static_cast<std::ptrdiff_t>(width),
                        shared.end()),
                    arena.work_rotated, width),
            "adjacent trace spans did not receive the same-call seams");
  }
  {
    ReindexInputs inputs;
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    const std::size_t width = inputs.q_width();
    std::vector<std::uint16_t> shared(2 * width + kPad, kFill16);
    parts.work.q_projected_bf16 = {shared.data(), width + kPad};
    parts.work.q_rotated_bf16 = {shared.data() + width, width + kPad};
    require(parts.work.q_projected_bf16.data() + width ==
                parts.work.q_rotated_bf16.data(),
            "reindex workspace tails do not overlap locally");
    const auto result = invoke_reindex(parts, nullptr);
    check_success(inputs, arena, result, false);
  }
  {
    ReindexInputs inputs;
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    const std::size_t width = inputs.q_width();
    std::vector<std::uint16_t> shared(2 * width + kPad, kFill16);
    const auto before = shared;
    parts.trace.q_projected_bf16 = {shared.data(), width + kPad};
    parts.trace.q_rotated_bf16 = {shared.data() + width, width + kPad};
    const ReindexArena arena_before = arena;
    rejects_invalid([&] { invoke_reindex(parts, &parts.trace); });
    require(arena.full_equal(arena_before) && shared == before,
            "observation-only tail overlap changed caller storage");
  }
  {
    ReindexInputs inputs;
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.selected = arena.selected_out_exact();
    std::vector<std::int32_t> shared(2 * inputs.capacity() + kPad,
                                     static_cast<std::int32_t>(kFill32));
    const auto before = shared;
    parts.selected = {shared.data(), inputs.capacity() + kPad};
    parts.work.selected = {shared.data() + inputs.capacity(),
                           inputs.capacity()};
    const ReindexArena arena_before = arena;
    rejects_invalid([&] { invoke_reindex(parts, nullptr); });
    require(arena.full_equal(arena_before) && shared == before,
            "formal-output tail overlap changed caller storage");
  }
  {
    ReindexInputs inputs;
    ReindexArena arena(inputs);
    arena.reset();
    const std::size_t h = inputs.shape.heads;
    std::vector<std::uint16_t> shared16(
        inputs.x.size() + inputs.qr.size() + h * inputs.shape.dim, 0);
    for (std::size_t index = 0; index < shared16.size(); ++index)
      shared16[index] = reindex_indexer_test::anchor(index, 5);
    const auto shared16_before = shared16;
    ReindexParts parts = make_parts(inputs, arena);
    parts.x = {shared16.data(), inputs.x.size()};
    parts.qr = {shared16.data(), inputs.qr.size()};
    parts.params.weights_proj_bf16 = {shared16.data() + inputs.x.size(),
                                      h * inputs.shape.dim};
    parts.work = arena.workspace_exact();
    parts.selected = arena.selected_out_exact();
    parts.trace = arena.trace_exact<ReindexTrace>();
    const auto result = invoke_reindex(parts, &parts.trace);
    check_success(inputs, arena, result, true);
    require(shared16 == shared16_before,
            "successful reindex call changed shared read-only storage");
  }
}

void runtime_contract() {
  const auto prepare_weights_overflow = [](ReindexInputs& inputs) {
    std::fill(inputs.x.begin(), inputs.x.end(), std::uint16_t{0});
    inputs.x[0] = 0x7F7Fu;
    std::fill(inputs.weights.begin(), inputs.weights.end(),
              std::uint16_t{0});
    inputs.weights[0] = 0x7F7Fu;
  };
  const auto prepare_q_overflow = [](ReindexInputs& inputs) {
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
      ReindexInputs inputs;
      ReindexArena arena(inputs);
      inputs.reset();
      arena.reset();
      prepare_weights_overflow(inputs);
      const ReindexInputs before_input = inputs;
      const ReindexArena before = arena;
      ReindexParts parts = make_parts(inputs, arena);
      rejects_invalid(
          [&] { invoke_reindex(parts, observed ? &parts.trace : nullptr); });
      require(inputs.readonly_equal(before_input),
              "weight numeric failure changed read-only material");
      require(arena.output_equal(before) && arena.trace_equal(before) &&
                  arena.tails_intact(),
              "weight numeric failure changed formal output or a tail");
    }
    {
      ReindexInputs inputs;
      ReindexArena arena(inputs);
      inputs.reset();
      arena.reset();
      prepare_q_overflow(inputs);
      const ReindexInputs before_input = inputs;
      const ReindexArena before = arena;
      ReindexParts parts = make_parts(inputs, arena);
      rejects_invalid(
          [&] { invoke_reindex(parts, observed ? &parts.trace : nullptr); });
      require(inputs.readonly_equal(before_input),
              "Q numeric failure changed read-only material");
      require(arena.output_equal(before) && arena.trace_equal(before) &&
                  arena.tails_intact(),
              "Q numeric failure changed formal output or a tail");
    }
    {
      ReindexInputs inputs;
      ReindexArena arena(inputs);
      inputs.reset();
      arena.reset();
      const ReindexInputs before_input = inputs;
      const ReindexArena before = arena;
      ReindexParts parts = make_parts(inputs, arena);
      rejects_runtime([&] {
        invoke_reindex(parts, observed ? &parts.trace : nullptr, 1);
      });
      require(inputs.readonly_equal(before_input) &&
                  arena.output_equal(before) && arena.trace_equal(before) &&
                  arena.tails_intact(),
              "budget exhaustion changed protected storage");
    }
  }

  {
    ReindexInputs first_input, second_input;
    ReindexArena first(first_input), second(second_input);
    first_input.reset();
    second_input.reset();
    first.reset();
    second.reset();
    prepare_weights_overflow(first_input);
    prepare_weights_overflow(second_input);
    ReindexParts first_parts = make_parts(first_input, first);
    ReindexParts second_parts = make_parts(second_input, second);
    rejects_invalid([&] { invoke_reindex(first_parts, nullptr); });
    rejects_invalid([&] { invoke_reindex(second_parts, nullptr); });
    require(first.workspace_equal(second),
            "repeated numeric failure is not deterministic");
    first_input.x[0] = 0;
    first_input.weights[0] = 0;
    ReindexParts retry_parts = make_parts(first_input, first);
    const auto retry = invoke_reindex(retry_parts, nullptr);
    ReindexInputs fresh_input = first_input;
    ReindexArena fresh(fresh_input);
    fresh.reset();
    ReindexParts fresh_parts = make_parts(fresh_input, fresh);
    const auto expected = invoke_reindex(fresh_parts, nullptr);
    check_success(fresh_input, fresh, expected, false);
    require(retry.size() == expected.size() &&
                first.output_equal(fresh) && first.tails_intact(),
            "retry after failure differs from a fresh success");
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
    ReindexInputs inputs(ReindexShape{}, 513);
    ReindexArena arena(inputs);
    inputs.reset();
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    invoke_reindex(parts, nullptr);
    invoke_reindex(parts, &parts.trace);

    std::vector<std::int32_t> slots(16385);
    std::iota(slots.begin(), slots.end(), std::int32_t{0});
    std::vector<std::uint16_t> scores(16385, 0x3F80u);
    std::vector<std::int32_t> selected(kTopk, 0);
    const std::size_t returned = detail::select_reindex_pool(
        scores, slots, selected);
    if (returned != kTopk) result->assign("selection stack probe failed");
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  allocation_positive_controls();

  {
    ReindexInputs inputs(ReindexShape{}, 513);
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    without_allocations([&] { invoke_reindex(parts, nullptr); });
    without_allocations([&] { invoke_reindex(parts, &parts.trace); });
  }
  {
    ReindexInputs inputs;
    ReindexArena arena(inputs);
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.selected = arena.selected_out_exact();
    without_allocations([&] { invoke_reindex(parts, nullptr); });
  }
  {
    std::vector<std::int32_t> slots(16385);
    std::iota(slots.begin(), slots.end(), std::int32_t{0});
    std::vector<std::uint16_t> scores(16385, 0x3F80u);
    std::vector<std::int32_t> selected(kTopk, 0);
    without_allocations([&] {
      const std::size_t returned = detail::select_reindex_pool(
          scores, slots, selected);
      require(returned == kTopk, "large pool returned the wrong count");
    });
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
  const reindex_indexer_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base_mode = (saved & ~0xE07Fu) | 0x1F80u;

  ReindexInputs base_input(ReindexShape{}, 513);
  ReindexArena base(base_input);
  base.reset();
  ReindexParts base_parts = make_parts(base_input, base);
  with_csr(base_mode, [&] { invoke_reindex(base_parts, nullptr); });

  ReindexInputs traced_input(ReindexShape{}, 513);
  ReindexArena traced(traced_input);
  traced.reset();
  ReindexParts traced_parts = make_parts(traced_input, traced);
  with_csr(base_mode, [&] {
    invoke_reindex(traced_parts, &traced_parts.trace);
  });
  require(base.workspace_equal(traced) && base.output_equal(traced),
          "ordinary and traced baselines disagree");
  require(traced_input.capacity() < traced_input.rows() &&
              traced.work_pool_score.size() > traced_input.capacity(),
          "environment baseline does not exercise a non-full selection");

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      const unsigned setting =
          (saved & ~0xE07Fu) | 0x1F80u | rounding | flush;
      std::cout << "P0056 environment: rounding=" << std::hex << rounding
                << " flush=" << flush << std::dec << '\n' << std::flush;

      for (const bool observed : {false, true}) {
        {
          ReindexInputs inputs(ReindexShape{}, 513);
          ReindexArena arena(inputs);
          inputs.reset();
          arena.reset();
          ReindexParts parts = make_parts(inputs, arena);
          with_csr(setting, [&] {
            invoke_reindex(parts, observed ? &parts.trace : nullptr);
          });
          const ReindexArena& expected = observed ? traced : base;
          require(arena.workspace_equal(expected) &&
                      arena.output_equal(expected) &&
                      arena.trace_equal(expected),
                  "success depends on the floating-point environment");
        }
        {
          ReindexInputs inputs;
          ReindexArena arena(inputs);
          inputs.reset();
          arena.reset();
          ReindexParts parts = make_parts(inputs, arena);
          parts.pool.blocks =
              parts.pool.blocks.first(parts.pool.blocks.size() - 1);
          const ReindexArena before = arena;
          with_csr(setting, [&] {
            rejects_invalid([&] {
              invoke_reindex(parts, observed ? &parts.trace : nullptr);
            });
          });
          require(arena.full_equal(before),
                  "rejection changed storage under a mode");
        }
        {
          ReindexInputs inputs;
          ReindexArena arena(inputs);
          inputs.reset();
          arena.reset();
          std::fill(inputs.x.begin(), inputs.x.end(), std::uint16_t{0});
          inputs.x[0] = 0x7F7Fu;
          std::fill(inputs.weights.begin(), inputs.weights.end(),
                    std::uint16_t{0});
          inputs.weights[0] = 0x7F7Fu;
          const ReindexInputs before_input = inputs;
          const ReindexArena before = arena;
          ReindexParts parts = make_parts(inputs, arena);
          with_csr(setting, [&] {
            rejects_invalid([&] {
              invoke_reindex(parts, observed ? &parts.trace : nullptr);
            });
          });
          require(inputs.readonly_equal(before_input) &&
                      arena.output_equal(before) && arena.trace_equal(before) &&
                      arena.tails_intact(),
                  "numeric failure changed protected storage under a mode");
        }
        {
          ReindexInputs inputs;
          ReindexArena arena(inputs);
          inputs.reset();
          arena.reset();
          const ReindexInputs before_input = inputs;
          const ReindexArena before = arena;
          ReindexParts parts = make_parts(inputs, arena);
          with_csr(setting, [&] {
            rejects_runtime([&] {
              invoke_reindex(parts, observed ? &parts.trace : nullptr, 1);
            });
          });
          require(inputs.readonly_equal(before_input) &&
                      arena.output_equal(before) && arena.trace_equal(before) &&
                      arena.tails_intact(),
                  "exhaustion changed protected storage under a mode");
        }
      }
    }
  }

  {
    const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | 0x3Fu;
    ReindexInputs inputs(ReindexShape{}, 513);
    ReindexArena arena(inputs);
    inputs.reset();
    arena.reset();
    ReindexParts parts = make_parts(inputs, arena);
    with_csr(setting, [&] { invoke_reindex(parts, &parts.trace); });
    require(arena.workspace_equal(traced) && arena.output_equal(traced) &&
                arena.trace_equal(traced),
            "sticky exception flags changed a successful result");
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
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
  return ::operator new(size, std::nothrow);
}
void operator delete(void* pointer, const std::nothrow_t&) noexcept {
  free_storage(pointer);
}
void operator delete[](void* pointer, const std::nothrow_t&) noexcept {
  free_storage(pointer);
}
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
    std::cerr << "reindex_indexer_contract: expected --suite {contract|environment}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment") {
    std::cerr << "reindex_indexer_contract: unknown or empty suite\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      stage("success");
      success_contract();
      stage("selection");
      selection_contract();
      stage("metadata");
      for (const bool observed : {false, true}) metadata_contract(observed);
      stage("pool-external");
      pool_external_content_contract();
      stage("preflight");
      preflight_contract();
      stage("mmap-guard");
      mmap_pool_guard_contract();
      stage("alias");
      alias_contract();
      stage("runtime");
      runtime_contract();
      stage("resource");
      resource_contract();
    } else {
      environment_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0056 reindex indexer " << suite << ": " << error.what()
              << '\n';
    return 1;
  }
  std::cout << "P0056 reindex indexer " << suite << " suite passed\n";
  return 0;
}
