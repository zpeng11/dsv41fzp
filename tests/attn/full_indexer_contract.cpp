// P0051 Full indexer metadata, storage, failure, range, resource and
// environment contract suite. The private 32/32/2/64 shape performs real
// arithmetic; the public model shape is covered by the public consumer.

#include "df/attn/full_indexer.h"
#include "full_indexer_detail.h"
#include "full_indexer_fixture.h"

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
using full_indexer_test::Arena;
using full_indexer_test::Inputs;
using full_indexer_test::Shape;
using full_indexer_test::kFill16;
using full_indexer_test::kFill32;
using full_indexer_test::kFill8;
using full_indexer_test::kRope;
using Trace = detail::FullIndexerTrace;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0051 contract: " << name << '\n' << std::flush;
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
          "successful Full indexer consumption allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned previous = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
    require(_mm_getcsr() == setting,
            "Full indexer changed the floating-point environment");
  } catch (...) {
    require(_mm_getcsr() == setting,
            "Full indexer changed the floating-point environment on failure");
    _mm_setcsr(previous);
    throw;
  }
  _mm_setcsr(previous);
}

struct Parts {
  std::span<const std::uint16_t> x, qr;
  attn::FullIndexerHistory history;
  attn::FullIndexerParams params;
  attn::FullIndexerWorkspace work;
  std::span<std::int32_t> out;
  Trace trace;
  detail::FullIndexerShape shape;
  std::uint32_t position = 0;
};

Parts make_parts(const Inputs& inputs, Arena& arena) {
  Parts parts;
  parts.x = inputs.x_span();
  parts.qr = inputs.qr_span();
  parts.history = inputs.history();
  parts.params = inputs.params();
  parts.work = arena.workspace();
  parts.out = arena.out();
  parts.trace = arena.trace<Trace>();
  parts.shape = arena.shape_value<detail::FullIndexerShape>();
  parts.position = inputs.position;
  return parts;
}

std::size_t invoke_parts(const Parts& parts, const Trace* trace,
                         unsigned budget = 12288, bool by_value = true) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before, "one Full indexer call changed MXCSR");
  };
  try {
    std::size_t result = 0;
    if (trace != nullptr && by_value)
      result = detail::trace_full_indexer(
          parts.x, parts.qr, parts.position, parts.history, parts.params,
          parts.work, parts.out, *trace, parts.shape, budget);
    else
      result = detail::evaluate_full_indexer(
          parts.x, parts.qr, parts.position, parts.history, parts.params,
          parts.work, parts.out, trace, parts.shape, budget);
    unchanged();
    return result;
  } catch (...) {
    unchanged();
    throw;
  }
}

template <class T>
bool all_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value == fill; });
}

template <class T>
bool any_not_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

template <class T>
bool prefix_equal(const std::vector<T>& left, const std::vector<T>& right,
                  std::size_t count) {
  return std::equal(left.begin(),
                    left.begin() + static_cast<std::ptrdiff_t>(count),
                    right.begin());
}

std::size_t expected_result(const Inputs& inputs) {
  return std::min(full_indexer_test::kTopK, inputs.rows());
}

void check_selection(const Arena& arena, std::size_t returned) {
  require(returned == std::min(full_indexer_test::kTopK, arena.rows),
          "private result length does not match min(top-k, visible slots)");
  for (std::size_t index = 0; index < returned; ++index) {
    const std::int32_t slot = arena.out_selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < arena.rows,
            "private result contains an out-of-range slot");
    if (index != 0)
      require(arena.out_selected[index - 1] < slot,
              "private result is not strictly ascending");
  }
  if (arena.rows <= full_indexer_test::kTopK)
    for (std::size_t index = 0; index < returned; ++index)
      require(arena.out_selected[index] == static_cast<std::int32_t>(index),
              "complete visible history was not returned in slot order");
}

void success_contract() {
  for (const std::uint32_t position : {1u, 7u, 131u}) {
    Inputs ordinary_input(Shape{}, position);
    Inputs traced_input(Shape{}, position);
    Arena ordinary(ordinary_input);
    Arena traced(traced_input);
    ordinary.reset();
    traced.reset();
    const Inputs ordinary_before = ordinary_input;
    const Inputs traced_before = traced_input;

    Parts ordinary_parts = make_parts(ordinary_input, ordinary);
    Parts traced_parts = make_parts(traced_input, traced);
    const std::size_t ordinary_result = invoke_parts(ordinary_parts, nullptr);
    const std::size_t traced_result =
        invoke_parts(traced_parts, &traced_parts.trace);
    const std::size_t expected = expected_result(ordinary_input);
    require(ordinary_result == expected && traced_result == expected,
            "successful private result length is unexpected");
    require(ordinary_input.readonly_equal(ordinary_before) &&
                traced_input.readonly_equal(traced_before),
            "successful call changed read-only material");
    require(ordinary.workspace_equal(traced) &&
                ordinary.output_equal(traced),
            "ordinary and traced calls disagree");
    require(ordinary.tails_intact() && traced.tails_intact(),
            "successful call changed an unused tail");
    check_selection(ordinary, ordinary_result);
    check_selection(traced, traced_result);

    const std::size_t q_width =
        ordinary.shape.heads * ordinary.shape.index_head_dim;
    require(all_fill(ordinary.tr_q_projected, q_width, kFill16) &&
                all_fill(ordinary.tr_q_rotated, q_width, kFill16) &&
                all_fill(ordinary.tr_q_packed, q_width / 2, kFill8) &&
                all_fill(ordinary.tr_q_scales, q_width / 32, kFill8) &&
                all_fill(ordinary.tr_weights_projected, ordinary.shape.heads,
                         kFill16) &&
                all_fill(ordinary.tr_weights_scaled, ordinary.shape.heads,
                         kFill16) &&
                all_fill(ordinary.tr_score, ordinary.rows, kFill16),
            "ordinary call wrote an observation");

    require(prefix_equal(traced.tr_q_projected, traced.work_projected,
                         q_width) &&
                prefix_equal(traced.tr_q_rotated, traced.work_rotated,
                             q_width) &&
                prefix_equal(traced.tr_q_packed, traced.work_q_packed,
                             q_width / 2) &&
                prefix_equal(traced.tr_q_scales, traced.work_q_scales,
                             q_width / 32) &&
                prefix_equal(traced.tr_weights_projected,
                             traced.work_weights_projected,
                             traced.shape.heads) &&
                prefix_equal(traced.tr_weights_scaled,
                             traced.work_weights_scaled, traced.shape.heads) &&
                prefix_equal(traced.tr_score, traced.work_score,
                             traced.rows),
            "trace seams differ from the same-call workspace");
    require(any_not_fill(ordinary.work_score, ordinary.rows, kFill16),
            "successful call left the score workspace untouched");
  }

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.out = arena.out_exact();
    parts.trace = arena.trace_exact<Trace>();
    const std::size_t result = invoke_parts(parts, &parts.trace);
    require(result == expected_result(inputs),
            "exact-capacity descriptors changed the result");
    require(any_not_fill(arena.out_selected, result,
                         static_cast<std::int32_t>(kFill32)),
            "exact-capacity descriptors did not produce output");
    require(arena.tails_intact(), "exact-capacity descriptors changed a tail");
  }

  {
    Inputs pointer_input, value_input;
    Arena pointer_arena(pointer_input), value_arena(value_input);
    pointer_arena.reset();
    value_arena.reset();
    Parts pointer_parts = make_parts(pointer_input, pointer_arena);
    Parts value_parts = make_parts(value_input, value_arena);
    const std::size_t pointer_result =
        invoke_parts(pointer_parts, &pointer_parts.trace, 12288, false);
    const std::size_t value_result =
        invoke_parts(value_parts, &value_parts.trace, 12288, true);
    require(pointer_result == value_result &&
                pointer_arena.full_equal(value_arena),
            "pointer and by-value trace entries disagree");
  }

  {
    Inputs inputs(Shape{}, 1025);
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    const std::size_t result = invoke_parts(parts, nullptr);
    require(inputs.rows() == 513 && result == full_indexer_test::kTopK,
            "over-top-k private call returned the wrong count");
    check_selection(arena, result);
    require(arena.tails_intact(),
            "over-top-k private call changed an unused tail");
  }

  for (const std::size_t index_head_dim : {std::size_t{96},
                                           std::size_t{128}}) {
    Inputs inputs(Shape{32, 32, 2, index_head_dim});
    Arena arena(inputs);
    arena.reset();
    const Inputs before = inputs;
    Parts parts = make_parts(inputs, arena);
    const std::size_t result = invoke_parts(parts, &parts.trace);
    require(result == expected_result(inputs),
            "private index head width changed the result length");
    require(inputs.readonly_equal(before),
            "private index head width changed read-only material");
    check_selection(arena, result);
    require(arena.tails_intact(),
            "private index head width changed an unused tail");
    require(prefix_equal(arena.tr_score, arena.work_score, arena.rows),
            "private index head width trace differs from its workspace");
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
  const Inputs before_input = inputs;
  const Arena before_arena = arena;
  try {
    rejects_invalid([&] {
      invoke_parts(parts, observed ? &parts.trace : nullptr);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(before_input),
          std::string(label) + " changed read-only input");
  require(arena.full_equal(before_arena),
          std::string(label) + " changed caller storage");
}

void rejected_budget(std::string_view label, bool observed, unsigned budget) {
  Inputs inputs;
  Arena arena(inputs);
  inputs.reset();
  arena.reset();
  Parts parts = make_parts(inputs, arena);
  const Inputs before_input = inputs;
  const Arena before_arena = arena;
  try {
    rejects_invalid([&] {
      invoke_parts(parts, observed ? &parts.trace : nullptr, budget);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(before_input) &&
              arena.full_equal(before_arena),
          std::string(label) + " changed caller storage");
}

void metadata_contract() {
  for (const bool observed : {false, true}) {
    rejected_with("short x", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.x = p.x.first(p.x.size() - 1);
                  });
    rejected_with("long x", observed,
                  [](Inputs& in, Arena&, Parts& p) {
                    in.x.push_back(0);
                    p.x = {in.x.data(), in.x.size()};
                  });
    rejected_with("short qr", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.qr = p.qr.first(p.qr.size() - 1);
                  });
    rejected_with("long qr", observed,
                  [](Inputs& in, Arena&, Parts& p) {
                    in.qr.push_back(0);
                    p.qr = {in.qr.data(), in.qr.size()};
                  });
    rejected_with("short weights_proj", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.params.weights_proj_bf16 =
                        p.params.weights_proj_bf16.first(
                            p.params.weights_proj_bf16.size() - 1);
                  });
    rejected_with("long weights_proj", observed,
                  [](Inputs& in, Arena&, Parts& p) {
                    in.weights_proj.push_back(0);
                    p.params.weights_proj_bf16 = {
                        in.weights_proj.data(), in.weights_proj.size()};
                  });
    rejected_with("short wq_codes", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.params.wq_b.w_codes =
                        p.params.wq_b.w_codes.first(
                            p.params.wq_b.w_codes.size() - 1);
                  });
    rejected_with("long wq_codes", observed,
                  [](Inputs& in, Arena&, Parts& p) {
                    in.wq_codes.push_back(0);
                    p.params.wq_b.w_codes = {
                        in.wq_codes.data(), in.wq_codes.size()};
                  });
    rejected_with("short wq_scales", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.params.wq_b.scale_b =
                        p.params.wq_b.scale_b.first(
                            p.params.wq_b.scale_b.size() - 1);
                  });
    rejected_with("long wq_scales", observed,
                  [](Inputs& in, Arena&, Parts& p) {
                    in.wq_scales.push_back(127);
                    p.params.wq_b.scale_b = {
                        in.wq_scales.data(), in.wq_scales.size()};
                  });
    rejected_with("short history packed", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.history.packed =
                        p.history.packed.first(p.history.packed.size() - 1);
                  });
    rejected_with("long history packed", observed,
                  [](Inputs& in, Arena&, Parts& p) {
                    in.history_packed.push_back(0);
                    p.history.packed = {
                        in.history_packed.data(), in.history_packed.size()};
                  });
    rejected_with("short history scales", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.history.scales =
                        p.history.scales.first(p.history.scales.size() - 1);
                  });
    rejected_with("long history scales", observed,
                  [](Inputs& in, Arena&, Parts& p) {
                    in.history_scales.push_back(127);
                    p.history.scales = {
                        in.history_scales.data(), in.history_scales.size()};
                  });
    rejected_with("wq row count", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.params.wq_b.n -= 32;
                  });
    rejected_with("wq column count", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.params.wq_b.k += 32;
                  });

    rejected_with("short out", observed,
                  [](Inputs& in, Arena&, Parts& p) {
                    p.out = p.out.first(in.rows() - 1);
                  });
    for (const int role : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}) {
      rejected_with("short work", observed,
                    [role](Inputs& in, Arena&, Parts& p) {
                      const std::size_t q_width =
                          in.shape.heads * in.shape.index_head_dim;
                      switch (role) {
                        case 0:
                          p.work.q_projection.input_codes =
                              p.work.q_projection.input_codes.first(
                                  in.shape.q_rank - 1);
                          break;
                        case 1:
                          p.work.q_projection.input_scales =
                              p.work.q_projection.input_scales.first(
                                  in.shape.q_rank / 32 - 1);
                          break;
                        case 2:
                          p.work.weights_projection.accumulator_bits =
                              p.work.weights_projection.accumulator_bits
                                  .first(in.shape.heads - 1);
                          break;
                        case 3:
                          p.work.q_rope.rotated_bits =
                              p.work.q_rope.rotated_bits.first(kRope - 1);
                          break;
                        case 4:
                          p.work.q_projected_bf16 =
                              p.work.q_projected_bf16.first(q_width - 1);
                          break;
                        case 5:
                          p.work.q_rotated_bf16 =
                              p.work.q_rotated_bf16.first(q_width - 1);
                          break;
                        case 6:
                          p.work.q_reconstructed_bf16 =
                              p.work.q_reconstructed_bf16.first(q_width - 1);
                          break;
                        case 7:
                          p.work.q_packed =
                              p.work.q_packed.first(q_width / 2 - 1);
                          break;
                        case 8:
                          p.work.q_scales =
                              p.work.q_scales.first(q_width / 32 - 1);
                          break;
                        case 9:
                          p.work.weights_projected_bf16 =
                              p.work.weights_projected_bf16.first(
                                  in.shape.heads - 1);
                          break;
                        case 10:
                          p.work.weights_scaled_bf16 =
                              p.work.weights_scaled_bf16.first(
                                  in.shape.heads - 1);
                          break;
                        case 11:
                          p.work.k_row_bf16 =
                              p.work.k_row_bf16.first(
                                  in.shape.index_head_dim - 1);
                          break;
                        case 12:
                          p.work.score_bf16 =
                              p.work.score_bf16.first(in.rows() - 1);
                          break;
                        default:
                          p.work.selected =
                              p.work.selected.first(in.rows() - 1);
                          break;
                      }
                    });
    }
    if (observed) {
      rejected_with("short trace q_projected", observed,
                    [](Inputs& in, Arena&, Parts& p) {
                      p.trace.q_projected_bf16 =
                          p.trace.q_projected_bf16.first(
                              in.shape.heads * in.shape.index_head_dim - 1);
                    });
      rejected_with("short trace q_rotated", observed,
                    [](Inputs& in, Arena&, Parts& p) {
                      p.trace.q_rotated_bf16 =
                          p.trace.q_rotated_bf16.first(
                              in.shape.heads * in.shape.index_head_dim - 1);
                    });
      rejected_with("short trace q_packed", observed,
                    [](Inputs& in, Arena&, Parts& p) {
                      p.trace.q_packed = p.trace.q_packed.first(
                          in.shape.heads * in.shape.index_head_dim / 2 - 1);
                    });
      rejected_with("short trace q_scales", observed,
                    [](Inputs& in, Arena&, Parts& p) {
                      p.trace.q_scales = p.trace.q_scales.first(
                          in.shape.heads * in.shape.index_head_dim / 32 - 1);
                    });
      rejected_with("short trace weights", observed,
                    [](Inputs& in, Arena&, Parts& p) {
                      p.trace.weights_projected_bf16 =
                          p.trace.weights_projected_bf16.first(
                              in.shape.heads - 1);
                    });
      rejected_with("short trace scaled weights", observed,
                    [](Inputs& in, Arena&, Parts& p) {
                      p.trace.weights_scaled_bf16 =
                          p.trace.weights_scaled_bf16.first(
                              in.shape.heads - 1);
                    });
      rejected_with("short trace score", observed,
                    [](Inputs& in, Arena&, Parts& p) {
                      p.trace.score_bf16 =
                          p.trace.score_bf16.first(in.rows() - 1);
                    });
    }

    rejected_with("position context", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.position = attn::kFullIndexerContext;
                  });
    rejected_with("zero dim", observed,
                  [](Inputs&, Arena&, Parts& p) { p.shape.dim = 0; });
    rejected_with("misaligned q_rank", observed,
                  [](Inputs&, Arena&, Parts& p) { p.shape.q_rank = 31; });
    rejected_with("zero heads", observed,
                  [](Inputs&, Arena&, Parts& p) { p.shape.heads = 0; });
    rejected_with("index head below rotary tail", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.shape.index_head_dim = 32;
                  });
    rejected_with("misaligned index head", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.shape.index_head_dim = 65;
                  });

    for (const std::uint16_t bits : {std::uint16_t{0x7F80u},
                                     std::uint16_t{0x7FC1u}}) {
      rejected_with("late x nonfinite", observed,
                    [bits](Inputs& in, Arena&, Parts&) {
                      in.x.back() = bits;
                    });
      rejected_with("late qr nonfinite", observed,
                    [bits](Inputs& in, Arena&, Parts&) {
                      in.qr.back() = bits;
                    });
      rejected_with("late weights nonfinite", observed,
                    [bits](Inputs& in, Arena&, Parts&) {
                      in.weights_proj.back() = bits;
                    });
    }
    for (const std::uint8_t code : {std::uint8_t{0x7Fu},
                                    std::uint8_t{0xFFu}}) {
      rejected_with("late wq code NaN", observed,
                    [code](Inputs& in, Arena&, Parts&) {
                      in.wq_codes.back() = code;
                    });
    }
    rejected_with("late wq scale NaN", observed,
                  [](Inputs& in, Arena&, Parts&) {
                    in.wq_scales.back() = 0xFFu;
                  });
    rejected_with("late history scale NaN", observed,
                  [](Inputs& in, Arena&, Parts&) {
                    in.history_scales.back() = 0xFFu;
                  });
    rejected_with("late history reconstructs Inf", observed,
                  [](Inputs& in, Arena&, Parts&) {
                    in.history_packed[0] = 0x77u;
                    in.history_scales[0] = 0xFEu;
                  });

    for (const unsigned budget : {0u, 12289u})
      rejected_budget("invalid certification budget", observed, budget);
  }
}

void preflight_contract() {
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  const std::size_t page_bytes = static_cast<std::size_t>(page);
  const std::size_t mapping_bytes = 2 * page_bytes;
  void* guarded = ::mmap(nullptr, mapping_bytes, PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  const auto* raw16 = static_cast<const std::uint16_t*>(guarded);
  const auto* raw8 = static_cast<const std::uint8_t*>(guarded);

  try {
    for (const bool observed : {false, true}) {
      for (const int role : {0, 1, 2, 3, 4, 5}) {
        Inputs inputs;
        Arena arena(inputs);
        inputs.reset();
        arena.reset();
        Parts parts = make_parts(inputs, arena);
        const std::size_t q_width =
            inputs.shape.heads * inputs.shape.index_head_dim;
        parts.x = {raw16, inputs.shape.dim};
        parts.qr = {raw16, inputs.shape.q_rank};
        parts.params.weights_proj_bf16 = {raw16,
                                          inputs.shape.heads * inputs.shape.dim};
        parts.params.wq_b.w_codes = {
            raw8, inputs.wq_codes.size()};
        parts.params.wq_b.scale_b = {raw8, inputs.wq_scales.size()};
        parts.history.packed = {raw8, inputs.history_packed.size()};
        parts.history.scales = {raw8, inputs.history_scales.size()};
        const Arena before = arena;
        switch (role) {
          case 0:
            parts.out = parts.out.first(inputs.rows() - 1);
            break;
          case 1:
            parts.work.q_projected_bf16 =
                parts.work.q_projected_bf16.first(q_width - 1);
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
          default:
            if (observed)
              parts.trace.q_projected_bf16 =
                  parts.trace.q_projected_bf16.first(q_width - 1);
            else
              parts.params.wq_b.k += 32;
            break;
        }
        rejects_invalid([&] {
          invoke_parts(parts, observed ? &parts.trace : nullptr);
        });
        require(arena.full_equal(before),
                "external metadata was not checked before payload content");
      }
    }
  } catch (...) {
    ::munmap(guarded, mapping_bytes);
    throw;
  }
  require(::munmap(guarded, mapping_bytes) == 0, "guarded munmap failed");
}

void alias_contract() {
  Inputs sizes;
  const std::size_t q_width = sizes.shape.heads * sizes.shape.index_head_dim;
  const std::size_t rows = sizes.rows();
  std::vector<std::uint16_t> ext16(q_width + sizes.shape.dim, 0);
  for (std::size_t index = 0; index < ext16.size(); ++index)
    ext16[index] = full_indexer_test::anchor(index, 4);
  std::vector<std::int32_t> ext32(512, static_cast<std::int32_t>(kFill32));
  const auto ext16_before = ext16;
  const auto ext32_before = ext32;

  for (const bool observed : {false, true}) {
    rejected_with("work/work overlap", observed,
                  [](Inputs&, Arena&, Parts& p) {
                    p.work.q_projected_bf16 = p.work.q_rotated_bf16;
                  });
    rejected_with("work/read-only overlap", observed,
                  [&](Inputs& in, Arena&, Parts& p) {
                    p.x = {ext16.data(), in.shape.dim};
                    p.work.q_projected_bf16 = {ext16.data(), q_width};
                  });
    rejected_with("work/out overlap", observed,
                  [&](Inputs&, Arena&, Parts& p) {
                    p.work.q_projected_bf16 = {
                        reinterpret_cast<std::uint16_t*>(ext32.data()),
                        q_width};
                    p.out = {ext32.data(), rows};
                  });
    if (observed) {
      rejected_with("work/trace overlap", observed,
                    [&](Inputs&, Arena&, Parts& p) {
                      p.work.q_projected_bf16 = {
                          reinterpret_cast<std::uint16_t*>(ext32.data()),
                          q_width};
                      p.trace.q_projected_bf16 = {
                          reinterpret_cast<std::uint16_t*>(ext32.data()),
                          q_width};
                    });
    }
    rejected_with("out/read-only overlap", observed,
                  [&](Inputs&, Arena&, Parts& p) {
                    p.out = {ext32.data(), rows};
                    p.x = {reinterpret_cast<const std::uint16_t*>(ext32.data()),
                           sizes.shape.dim};
                  });
    if (observed) {
      rejected_with("out/trace overlap", observed,
                    [&](Inputs&, Arena&, Parts& p) {
                      p.out = {ext32.data(), rows};
                      p.trace.q_projected_bf16 = {
                          reinterpret_cast<std::uint16_t*>(ext32.data()),
                          q_width};
                    });
      rejected_with("trace/trace overlap", observed,
                    [](Inputs&, Arena&, Parts& p) {
                      p.trace.q_rotated_bf16 = p.trace.q_projected_bf16;
                    });
      rejected_with("trace/read-only overlap", observed,
                    [&](Inputs&, Arena&, Parts& p) {
                      p.trace.q_projected_bf16 = {
                          reinterpret_cast<std::uint16_t*>(ext32.data()),
                          q_width};
                      p.x = {
                          reinterpret_cast<const std::uint16_t*>(ext32.data()),
                          sizes.shape.dim};
                    });
    }
  }
  require(ext16 == ext16_before && ext32 == ext32_before,
          "alias rejection changed external storage");

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.out = arena.out_exact();
    std::vector<std::int32_t> shared(2 * inputs.rows(),
                                     static_cast<std::int32_t>(kFill32));
    parts.work.selected = {shared.data(), inputs.rows()};
    parts.out = {shared.data() + inputs.rows(), inputs.rows()};
    require(parts.out.data() ==
                parts.work.selected.data() + parts.work.selected.size(),
            "work/out spans are not exactly adjacent");
    const std::size_t result = invoke_parts(parts, nullptr);
    require(result == expected_result(inputs),
            "adjacent work/out descriptors did not complete");
  }

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.out = arena.out_exact();
    parts.trace = arena.trace_exact<Trace>();
    std::vector<std::uint16_t> shared(2 * q_width, kFill16);
    parts.work.q_projected_bf16 = {shared.data(), q_width};
    parts.work.q_rotated_bf16 = {shared.data() + q_width, q_width};
    require(parts.work.q_rotated_bf16.data() ==
                parts.work.q_projected_bf16.data() +
                    parts.work.q_projected_bf16.size(),
            "work/work spans are not exactly adjacent");
    const std::size_t result = invoke_parts(parts, nullptr);
    require(result == expected_result(inputs),
            "adjacent work/work descriptors did not complete");
  }

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.out = arena.out_exact();
    parts.trace = arena.trace_exact<Trace>();
    std::vector<std::uint16_t> shared(2 * q_width, kFill16);
    parts.trace.q_projected_bf16 = {shared.data(), q_width};
    parts.trace.q_rotated_bf16 = {shared.data() + q_width, q_width};
    require(parts.trace.q_rotated_bf16.data() ==
                parts.trace.q_projected_bf16.data() +
                    parts.trace.q_projected_bf16.size(),
            "trace/trace spans are not exactly adjacent");
    const std::size_t result = invoke_parts(parts, &parts.trace);
    require(result == expected_result(inputs),
            "adjacent trace/trace descriptors did not complete");
  }

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    const std::size_t packed_size = inputs.history_packed.size();
    const std::size_t history_scale_size = inputs.history_scales.size();
    const std::size_t code_size = inputs.wq_codes.size();
    const std::size_t scale_size = inputs.wq_scales.size();
    std::vector<std::uint16_t> shared16(
        std::max({inputs.shape.dim, inputs.shape.q_rank,
                  inputs.shape.heads * inputs.shape.dim}),
        0);
    for (std::size_t index = 0; index < shared16.size(); ++index)
      shared16[index] = full_indexer_test::anchor(index, 5);
    std::vector<std::uint8_t> shared8(
        std::max({code_size, scale_size, packed_size, history_scale_size}),
        0x30u);
    const auto shared16_before = shared16;
    const auto shared8_before = shared8;
    Parts parts = make_parts(inputs, arena);
    parts.x = {shared16.data(), inputs.shape.dim};
    parts.qr = {shared16.data(), inputs.shape.q_rank};
    parts.params.weights_proj_bf16 = {
        shared16.data(), inputs.shape.heads * inputs.shape.dim};
    parts.params.wq_b.w_codes = {shared8.data(), code_size};
    parts.params.wq_b.scale_b = {shared8.data(), scale_size};
    parts.history.packed = {shared8.data(), packed_size};
    parts.history.scales = {shared8.data(), history_scale_size};
    parts.work = arena.workspace_exact();
    parts.out = arena.out_exact();
    parts.trace = arena.trace_exact<Trace>();
    const std::size_t result = invoke_parts(parts, &parts.trace);
    require(result == expected_result(inputs),
            "shared read-only descriptors did not complete");
    require(shared16 == shared16_before && shared8 == shared8_before,
            "successful call changed shared read-only storage");
  }

  {
    Inputs inputs(Shape{}, 3);
    Arena arena(inputs);
    arena.reset();
    const std::size_t packed_size = inputs.history_packed.size();
    const std::size_t history_scale_size = inputs.history_scales.size();
    const std::size_t code_size = inputs.wq_codes.size();
    const std::size_t scale_size = inputs.wq_scales.size();
    const std::size_t weights_size =
        inputs.shape.heads * inputs.shape.dim;
    std::vector<std::uint16_t> read16(inputs.shape.dim + inputs.shape.q_rank +
                                      weights_size,
                                      0);
    for (std::size_t index = 0; index < read16.size(); ++index)
      read16[index] = full_indexer_test::anchor(index, 6);
    std::vector<std::uint8_t> read8(
        code_size + scale_size + packed_size + history_scale_size, 0x30u);
    Parts parts = make_parts(inputs, arena);
    parts.x = {read16.data(), inputs.shape.dim};
    parts.qr = {read16.data() + inputs.shape.dim, inputs.shape.q_rank};
    parts.params.weights_proj_bf16 = {
        read16.data() + inputs.shape.dim + inputs.shape.q_rank, weights_size};
    const std::size_t code_offset = 0;
    const std::size_t scale_offset = code_offset + code_size;
    const std::size_t packed_offset = scale_offset + scale_size;
    const std::size_t history_scale_offset = packed_offset + packed_size;
    parts.params.wq_b.w_codes = {read8.data() + code_offset, code_size};
    parts.params.wq_b.scale_b = {read8.data() + scale_offset, scale_size};
    parts.history.packed = {read8.data() + packed_offset, packed_size};
    parts.history.scales = {
        read8.data() + history_scale_offset, history_scale_size};
    parts.work = arena.workspace_exact();
    parts.out = arena.out_exact();
    const std::size_t result = invoke_parts(parts, nullptr);
    require(result == expected_result(inputs),
            "adjacent read-only descriptors did not complete");
  }
}

void n0_contract() {
  const auto empty_parts = [](Inputs& inputs, Arena& arena) {
    Parts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.out = arena.out_exact();
    parts.trace = arena.trace_exact<Trace>();
    return parts;
  };

  for (const bool observed : {false, true}) {
    Inputs inputs(Shape{}, 0);
    Arena arena(inputs);
    arena.reset();
    const Inputs input_before = inputs;
    const Arena arena_before = arena;
    Parts parts = empty_parts(inputs, arena);
    const std::size_t result =
        invoke_parts(parts, observed ? &parts.trace : nullptr);
    require(result == 0, "empty history returned a nonzero result");
    require(inputs.readonly_equal(input_before) &&
                arena.full_equal(arena_before),
            "empty history changed caller storage");
    require(arena.tails_intact(), "empty history changed an unused tail");

    Inputs padded_inputs(Shape{}, 0);
    Arena padded(padded_inputs);
    padded.reset();
    const Arena padded_before = padded;
    Parts padded_parts = make_parts(padded_inputs, padded);
    const std::size_t padded_result =
        invoke_parts(padded_parts, observed ? &padded_parts.trace : nullptr);
    require(padded_result == 0 &&
                padded.full_equal(padded_before),
            "empty history with padded capacity wrote storage");

    for (const int role : {0, 1, 2, 3, 4}) {
      Inputs bad(Shape{}, 0);
      Arena bad_arena(bad);
      bad_arena.reset();
      switch (role) {
        case 0:
          bad.x.back() = 0x7F80u;
          break;
        case 1:
          bad.qr.back() = 0x7F80u;
          break;
        case 2:
          bad.weights_proj.back() = 0x7F80u;
          break;
        case 3:
          bad.wq_codes.back() = 0x7Fu;
          break;
        default:
          bad.wq_scales.back() = 0xFFu;
          break;
      }
      const Inputs bad_before = bad;
      const Arena bad_arena_before = bad_arena;
      Parts bad_parts = empty_parts(bad, bad_arena);
      rejects_invalid([&] {
        invoke_parts(bad_parts, observed ? &bad_parts.trace : nullptr);
      });
      require(bad.readonly_equal(bad_before) &&
                  bad_arena.full_equal(bad_arena_before),
              "empty-history content rejection changed caller storage");
    }
  }

  {
    Inputs inputs(Shape{}, 0);
    Arena arena(inputs);
    arena.reset();
    std::vector<std::int32_t> arena_words(64, static_cast<std::int32_t>(kFill32));
    const auto arena_before = arena_words;
    Parts parts = empty_parts(inputs, arena);
    parts.out = {arena_words.data(), 4};
    parts.trace.q_projected_bf16 = {
        reinterpret_cast<std::uint16_t*>(arena_words.data()), 128};
    rejects_invalid([&] { invoke_parts(parts, &parts.trace); });
    require(arena_words == arena_before,
            "empty-history out/trace overlap changed external storage");
  }

  {
    Inputs inputs(Shape{}, 0);
    Arena arena(inputs);
    arena.reset();
    std::vector<std::uint16_t> shared(128, 0x3F80u);
    const auto shared_before = shared;
    Parts parts = empty_parts(inputs, arena);
    parts.x = {shared.data(), inputs.shape.dim};
    parts.out = {reinterpret_cast<std::int32_t*>(shared.data()), 4};
    const std::size_t result = invoke_parts(parts, nullptr);
    require(result == 0, "empty-history unused out overlap did not complete");
    require(shared == shared_before,
            "empty-history unused out overlap wrote read-only storage");
  }
}

void runtime_contract() {
  const auto prepare_weights_overflow = [](Inputs& inputs) {
    std::fill(inputs.x.begin(), inputs.x.end(), std::uint16_t{0});
    inputs.x[0] = 0x7F7Fu;
    std::fill(inputs.weights_proj.begin(), inputs.weights_proj.end(),
              std::uint16_t{0});
    inputs.weights_proj[0] = 0x7F7Fu;
  };
  const auto prepare_q_overflow = [](Inputs& inputs) {
    std::fill(inputs.qr.begin(), inputs.qr.end(), std::uint16_t{0});
    inputs.qr[0] = 0x7F7Fu;
    std::fill(inputs.wq_codes.begin(), inputs.wq_codes.end(),
              std::uint8_t{0});
    inputs.wq_codes[0] = 0x7Eu;
    std::fill(inputs.wq_scales.begin(), inputs.wq_scales.end(),
              std::uint8_t{0xFEu});
  };

  const auto runtime_case = [](std::string_view label, bool observed,
                               const auto& prepare) {
    Inputs inputs;
    Arena arena(inputs);
    inputs.reset();
    arena.reset();
    prepare(inputs);
    const Inputs input_before = inputs;
    const Arena arena_before = arena;
    Parts parts = make_parts(inputs, arena);
    try {
      rejects_invalid([&] {
        invoke_parts(parts, observed ? &parts.trace : nullptr);
      });
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(label) + ": " + error.what());
    }
    require(inputs.readonly_equal(input_before),
            std::string(label) + " changed read-only material");
    require(arena.output_equal(arena_before) &&
                arena.trace_equal(arena_before) &&
                arena.tails_intact(),
            std::string(label) + " changed formal output or a tail");
    require(!arena.workspace_equal(arena_before),
            std::string(label) + " never evaluated the workspace");
  };

  for (const bool observed : {false, true}) {
    runtime_case("BF16 weights product overflow", observed,
                 prepare_weights_overflow);
    runtime_case("FP8 Q projection overflow", observed,
                 prepare_q_overflow);

    Inputs inputs;
    Arena arena(inputs);
    inputs.reset();
    arena.reset();
    const Inputs inputs_before = inputs;
    const Arena before = arena;
    Parts parts = make_parts(inputs, arena);
    rejects_runtime([&] {
      invoke_parts(parts, observed ? &parts.trace : nullptr, 1);
    });
    require(inputs.readonly_equal(inputs_before) &&
                arena.output_equal(before) && arena.trace_equal(before) &&
                arena.tails_intact(),
            "certification exhaustion changed protected storage");

  }
}

void range_contract() {
  for (const std::size_t index_head_dim : {std::size_t{160}}) {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    const Arena before = arena;
    Parts parts = make_parts(inputs, arena);
    parts.shape.index_head_dim = index_head_dim;
    rejects_overflow([&] { invoke_parts(parts, &parts.trace); });
    require(arena.full_equal(before),
            "private static-capacity rejection changed storage");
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
    Inputs inputs(Shape{}, 1025);
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    invoke_parts(parts, nullptr);
    invoke_parts(parts, &parts.trace);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  allocation_positive_controls();

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    without_allocations([&] { invoke_parts(parts, nullptr); });
    without_allocations([&] { invoke_parts(parts, &parts.trace); });
  }
  {
    Inputs inputs(Shape{}, 0);
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.out = arena.out_exact();
    parts.trace = arena.trace_exact<Trace>();
    without_allocations([&] {
      require(invoke_parts(parts, nullptr) == 0,
              "empty history did not return zero");
    });
  }
  {
    Inputs inputs(Shape{}, 1025);
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    without_allocations([&] {
      require(invoke_parts(parts, nullptr) == full_indexer_test::kTopK,
              "over-top-k history returned the wrong count");
    });
    without_allocations([&] {
      require(invoke_parts(parts, &parts.trace) == full_indexer_test::kTopK,
              "over-top-k traced history returned the wrong count");
    });
  }

  // Representative bounded-stack probe, not a static automatic-storage proof.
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
  const full_indexer_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base_mode = (saved & ~0xE07Fu) | 0x1F80u;

  Inputs base_ordinary_input;
  Arena base_ordinary(base_ordinary_input);
  base_ordinary.reset();
  Parts base_ordinary_parts =
      make_parts(base_ordinary_input, base_ordinary);
  with_csr(base_mode, [&] { invoke_parts(base_ordinary_parts, nullptr); });

  Inputs base_traced_input;
  Arena base_traced(base_traced_input);
  base_traced.reset();
  Parts base_traced_parts = make_parts(base_traced_input, base_traced);
  with_csr(base_mode, [&] {
    invoke_parts(base_traced_parts, &base_traced_parts.trace);
  });
  require(base_ordinary.workspace_equal(base_traced) &&
              base_ordinary.output_equal(base_traced),
          "ordinary and traced baselines disagree");

  const auto prepare_weights_overflow = [](Inputs& inputs) {
    std::fill(inputs.x.begin(), inputs.x.end(), std::uint16_t{0});
    inputs.x[0] = 0x7F7Fu;
    std::fill(inputs.weights_proj.begin(), inputs.weights_proj.end(),
              std::uint16_t{0});
    inputs.weights_proj[0] = 0x7F7Fu;
  };

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      const unsigned setting =
          (saved & ~0xE07Fu) | 0x1F80u | rounding | flush;
      std::cout << "P0051 environment: rounding=" << std::hex << rounding
                << " flush=" << flush << std::dec << '\n' << std::flush;

      Inputs ordinary_input;
      Arena ordinary(ordinary_input);
      ordinary.reset();
      Parts ordinary_parts = make_parts(ordinary_input, ordinary);
      with_csr(setting, [&] { invoke_parts(ordinary_parts, nullptr); });
      require(ordinary.full_equal(base_ordinary),
              "ordinary success depends on the floating-point environment");

      Inputs traced_input;
      Arena traced(traced_input);
      traced.reset();
      Parts traced_parts = make_parts(traced_input, traced);
      with_csr(setting, [&] {
        invoke_parts(traced_parts, &traced_parts.trace);
      });
      require(traced.full_equal(base_traced),
              "traced success depends on the floating-point environment");
      require(ordinary.workspace_equal(traced) &&
                  ordinary.output_equal(traced),
              "ordinary and traced calls disagree under a mode");

      for (const bool observed : {false, true}) {
        Inputs reject_input;
        Arena reject(reject_input);
        reject.reset();
        Parts reject_parts = make_parts(reject_input, reject);
        reject_parts.params.wq_b.scale_b =
            reject_parts.params.wq_b.scale_b.first(
                reject_parts.params.wq_b.scale_b.size() - 1);
        const Arena reject_before = reject;
        with_csr(setting, [&] {
          rejects_invalid([&] {
            invoke_parts(reject_parts,
                         observed ? &reject_parts.trace : nullptr);
          });
        });
        require(reject.full_equal(reject_before),
                "parameter rejection changed storage under a mode");

        Inputs numeric_input;
        Arena numeric(numeric_input);
        numeric.reset();
        prepare_weights_overflow(numeric_input);
        const Inputs numeric_input_before = numeric_input;
        const Arena numeric_before = numeric;
        Parts numeric_parts = make_parts(numeric_input, numeric);
        with_csr(setting, [&] {
          rejects_invalid([&] {
            invoke_parts(numeric_parts,
                         observed ? &numeric_parts.trace : nullptr);
          });
        });
        require(numeric_input.readonly_equal(numeric_input_before) &&
                    numeric.output_equal(numeric_before) &&
                    numeric.trace_equal(numeric_before) &&
                    numeric.tails_intact(),
                "numeric failure changed protected storage under a mode");
        require(!numeric.workspace_equal(numeric_before),
                "numeric failure did not evaluate the workspace");

        Inputs exhausted_input;
        Arena exhausted(exhausted_input);
        exhausted.reset();
        const Inputs exhausted_input_before = exhausted_input;
        const Arena exhausted_before = exhausted;
        Parts exhausted_parts = make_parts(exhausted_input, exhausted);
        with_csr(setting, [&] {
          rejects_runtime([&] {
            invoke_parts(exhausted_parts,
                         observed ? &exhausted_parts.trace : nullptr, 1);
          });
        });
        require(exhausted_input.readonly_equal(exhausted_input_before) &&
                    exhausted.output_equal(exhausted_before) &&
                    exhausted.trace_equal(exhausted_before) &&
                    exhausted.tails_intact(),
                "exhaustion changed protected storage under a mode");

      }
    }
  }

  {
    const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | 0x3Fu;
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    with_csr(setting, [&] { invoke_parts(parts, &parts.trace); });
    require(arena.full_equal(base_traced),
            "sticky exception flags changed a successful traced result");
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
    std::cerr << "full_indexer_contract: expected --suite {contract|environment}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment") {
    std::cerr << "full_indexer_contract: unknown or empty suite\n";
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
      stage("empty history");
      n0_contract();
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
    std::cerr << "P0051 Full indexer " << suite << ": " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0051 Full indexer " << suite << " suite passed\n";
  return 0;
}
