// P0060 ratio-1 Reuse contract/environment/certification suites. A private
// small shape performs real arithmetic over nonzero material; the complete
// model shape is covered by the consumer. Representatives cover metadata
// ordering (including guarded pages), storage/capacity/alias/tail rules,
// selected-only content domains, non-contiguous large history, real late
// output-projection overflow, budget exhaustion and eight MXCSR modes.

#include "df/attn/ratio1_reuse_attention.h"
#include "df/attn/ratio1_reuse_selection.h"
#include "ratio1_reuse_attention_detail.h"
#include "ratio1_reuse_attention_fixture.h"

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
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;
namespace fx = ratio1_reuse_test;

using Fixture = fx::Fixture;
using ShapeValue = detail::Ratio1ReuseAttentionShape;
using Trace = detail::Ratio1ReuseAttentionTrace;
using Params = attn::Ratio1ReuseAttentionParams;
using Work = attn::Ratio1ReuseAttentionWorkspace;
using History = attn::Ratio1ReuseAttentionHistory;
using Selection = attn::Ratio1ReuseSelection;

constexpr ShapeValue kSmallShape{32, 32, 2, 64, 2, 32};
constexpr fx::Shape kFixtureShape{32, 32, 2, 64, 2, 32};
constexpr std::uint16_t kFill16 = fx::kFill16;
constexpr std::uint32_t kFill32 = fx::kFill32;
constexpr std::int32_t kFillI32 = fx::kFillI32;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0060 reuse contract: " << name << '\n' << std::flush;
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
          "successful Reuse entry allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned previous = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
    require(_mm_getcsr() == setting,
            "Reuse entry changed the floating-point environment");
  } catch (...) {
    require(_mm_getcsr() == setting,
            "Reuse entry changed the floating-point environment on failure");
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

template <class T>
bool span_prefix_written(std::span<T> values, std::size_t used, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

struct Parts {
  std::span<const std::uint16_t> input;
  History history;
  Selection selection;
  Params params;
  Work work;
  std::span<std::uint16_t> hidden, current;
  Trace trace;
  ShapeValue shape = kSmallShape;
  std::uint32_t position = 0;
};

Parts make_parts(Fixture& f, bool) {
  Parts parts;
  parts.input = f.input_span();
  parts.history = f.history();
  parts.selection = f.selection();
  parts.params = f.params();
  parts.work = f.workspace();
  parts.hidden = f.hidden_full();
  parts.current = f.current_full();
  parts.trace = f.trace<Trace>();
  parts.shape = f.shape_value<ShapeValue>();
  parts.position = f.p;
  return parts;
}

void invoke(Parts& parts, bool observed, unsigned budget = 12288) {
  const unsigned before = _mm_getcsr();
  try {
    detail::evaluate_ratio1_reuse_attention(
        parts.input, parts.position, parts.history, parts.selection,
        parts.params, parts.work, parts.hidden, parts.current,
        observed ? &parts.trace : nullptr, parts.shape, budget);
    require(_mm_getcsr() == before, "one Reuse call changed MXCSR");
  } catch (...) {
    require(_mm_getcsr() == before, "Reuse failure changed MXCSR");
    throw;
  }
}

template <class Mutate>
void rejected_unchanged(std::string_view label, bool observed, Mutate mutate) {
  Fixture f(kFixtureShape);
  f.reset_destinations();
  Parts parts = make_parts(f, observed);
  mutate(parts);
  const Fixture before = f;
  try {
    rejects_invalid([&] { invoke(parts, observed); });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.external_equal(before) && f.workspace_equal(before) &&
              f.formal_equal(before) && f.tails_intact(),
          std::string(label) + " changed caller storage");
}

// --------------------------------------------------------------- Success

void success_contract() {
  for (const std::uint32_t position : {std::uint32_t{0}, std::uint32_t{3}}) {
    Fixture ordinary(kFixtureShape, position);
    Fixture traced(kFixtureShape, position);
    ordinary.reset_destinations();
    traced.reset_destinations();
    const Fixture ordinary_before = ordinary;
    const Fixture traced_before = traced;
    Parts ordinary_parts = make_parts(ordinary, false);
    Parts traced_parts = make_parts(traced, true);
    invoke(ordinary_parts, false);
    invoke(traced_parts, true);

    require(ordinary.external_equal(ordinary_before) &&
                traced.external_equal(traced_before),
            "successful Reuse changed read-only material");
    require(ordinary.output_equal(traced),
            "ordinary and traced Reuse entries disagree on both outputs");
    require(ordinary.tails_intact() && traced.tails_intact(),
            "successful Reuse changed a capacity tail");
    require(prefix_written(ordinary.hidden_out, ordinary.shape.dim, kFill16) &&
                prefix_written(ordinary.current_kv_out,
                               ordinary.shape.head_dim, kFill16),
            "successful Reuse left a formal output untouched");
    require(std::all_of(ordinary.current_kv_out.begin(),
                        ordinary.current_kv_out.begin() +
                            static_cast<std::ptrdiff_t>(
                                ordinary.shape.head_dim),
                        finite_bf16),
            "successful Reuse returned a nonfinite current KV row");
    require(tail_is(ordinary.t_rotated_q, 0, kFill16) &&
                tail_is(ordinary.t_candidates, 0, kFill16) &&
                tail_is(ordinary.t_indices, 0, kFillI32) &&
                tail_is(ordinary.t_attention, 0, kFill16) &&
                tail_is(ordinary.t_inverse, 0, kFill16) &&
                span_prefix_written(ordinary_parts.work.rotated_q_bf16,
                                    ordinary.q_count, kFill16) &&
                span_prefix_written(traced_parts.work.candidates_bf16,
                                    traced.candidate_rows * traced.shape.head_dim,
                                    kFill16) &&
                span_prefix_written(traced_parts.work.attention_bf16,
                                    traced.q_count, kFill16) &&
                span_prefix_written(traced_parts.work.inverse_bf16,
                                    traced.q_count, kFill16),
            "successful Reuse did not evaluate every consumption stage");
    require(prefix_written(traced.t_rotated_q, traced.q_count, kFill16) &&
                prefix_written(traced.t_candidates,
                               traced.candidate_rows * traced.shape.head_dim,
                               kFill16) &&
                prefix_written(traced.t_indices, traced.slots, kFillI32) &&
                prefix_written(traced.t_attention, traced.q_count, kFill16) &&
                prefix_written(traced.t_inverse, traced.q_count, kFill16),
            "traced Reuse did not observe every contracted seam");
    require(std::equal(traced.t_rotated_q.begin(),
                       traced.t_rotated_q.begin() +
                           static_cast<std::ptrdiff_t>(traced.q_count),
                       traced_parts.work.rotated_q_bf16.begin()) &&
                std::equal(traced.t_candidates.begin(),
                           traced.t_candidates.begin() +
                               static_cast<std::ptrdiff_t>(
                                   traced.candidate_rows *
                                   traced.shape.head_dim),
                           traced_parts.work.candidates_bf16.begin()) &&
                std::equal(traced.t_indices.begin(),
                           traced.t_indices.begin() +
                               static_cast<std::ptrdiff_t>(traced.slots),
                           traced_parts.work.indices.begin()) &&
                std::equal(traced.t_attention.begin(),
                           traced.t_attention.begin() +
                               static_cast<std::ptrdiff_t>(traced.q_count),
                           traced_parts.work.attention_bf16.begin()) &&
                std::equal(traced.t_inverse.begin(),
                           traced.t_inverse.begin() +
                               static_cast<std::ptrdiff_t>(traced.q_count),
                           traced_parts.work.inverse_bf16.begin()),
            "trace seams differ from the same-call workspace");
  }
}

// ------------------------------------------------- Capacity/storage/alias

void storage_contract() {
  const auto short_span = [](auto span) {
    return span.first(span.size() - 1);
  };

  rejected_unchanged("input short", false,
                     [](Parts& p) { p.input = p.input.first(p.input.size() - 1); });
  rejected_unchanged("input missing", false, [](Parts& p) { p.input = {}; });
  rejected_unchanged("local history short", false,
                     [](Parts& p) { p.history.swa_bf16 =
                                        p.history.swa_bf16.first(
                                            p.history.swa_bf16.size() - 1); });
  rejected_unchanged("main packed short", false,
                     [](Parts& p) { p.history.main_packed =
                                        p.history.main_packed.first(
                                            p.history.main_packed.size() - 1); });
  rejected_unchanged("main scales short", false,
                     [](Parts& p) { p.history.main_scales =
                                        p.history.main_scales.first(
                                            p.history.main_scales.size() - 1); });
  rejected_unchanged("selection short", false,
                     [](Parts& p) { p.selection.selected =
                                        p.selection.selected.first(
                                            p.selection.selected.size() - 1); });
  rejected_unchanged("selection extra", false,
                     [](Parts& p) {
                       p.selection.selected = {p.selection.selected.data(),
                                               p.selection.selected.size() + 1};
                     });
  rejected_unchanged("selection missing", false,
                     [](Parts& p) { p.selection.selected = {}; });
  rejected_unchanged("projection q_a short", false,
                     [&](Parts& p) { p.work.projection.q_a_linear.input_codes =
                                         short_span(p.work.projection.q_a_linear
                                                        .input_codes); });
  rejected_unchanged("projected q short", false,
                     [&](Parts& p) { p.work.projected_q_bf16 =
                                         short_span(p.work.projected_q_bf16); });
  rejected_unchanged("candidate work short", false,
                     [&](Parts& p) { p.work.candidates_bf16 =
                                         short_span(p.work.candidates_bf16); });
  rejected_unchanged("indices short", false,
                     [&](Parts& p) {
                       p.work.indices = short_span(p.work.indices);
                     });
  rejected_unchanged("attention score short", false,
                     [&](Parts& p) { p.work.attention.score_bits =
                                         short_span(p.work.attention.score_bits); });
  rejected_unchanged("attention normalizer short", false,
                     [&](Parts& p) {
                       p.work.attention.normalizer_bits =
                           short_span(p.work.attention.normalizer_bits);
                     });
  rejected_unchanged("wo_b work short", false,
                     [&](Parts& p) {
                       p.work.output_projection.wo_b.input_codes = short_span(
                           p.work.output_projection.wo_b.input_codes);
                     });
  rejected_unchanged("hidden work short", false,
                     [&](Parts& p) {
                       p.work.hidden_bf16 = short_span(p.work.hidden_bf16);
                     });
  rejected_unchanged("formal hidden short", false,
                     [](Parts& p) {
                       p.hidden = p.hidden.first(p.shape.d - 1);
                     });
  rejected_unchanged("formal current short", false,
                     [](Parts& p) {
                       p.current = p.current.first(p.shape.head_dim - 1);
                     });
  rejected_unchanged("formal current missing", false,
                     [](Parts& p) { p.current = {}; });
  rejected_unchanged("trace candidates short", true, [](Parts& p) {
    p.trace.candidates_bf16 = p.trace.candidates_bf16.first(
        p.trace.candidates_bf16.size() - 1);
  });
  rejected_unchanged("trace indices short", true, [](Parts& p) {
    p.trace.indices = p.trace.indices.first(p.trace.indices.size() - 1);
  });

  // The complete read-only main range may not double as a workspace or output.
  rejected_unchanged("main used as hidden work", false, [](Parts& p) {
    p.work.hidden_bf16 = {
        reinterpret_cast<std::uint16_t*>(
            const_cast<std::uint8_t*>(p.history.main_packed.data())),
        p.shape.d};
  });
  rejected_unchanged("selection used as indices", false, [](Parts& p) {
    p.selection.selected = {
        const_cast<std::int32_t*>(p.work.indices.data()),
        p.selection.selected.size()};
  });
  rejected_unchanged("hidden aliases indices work", false, [](Parts& p) {
    p.hidden = {reinterpret_cast<std::uint16_t*>(p.work.indices.data()),
                p.shape.d};
  });

  // Exact adjacency of the two formal outputs is legal and their tails stay.
  Fixture adjacent(kFixtureShape);
  adjacent.reset_destinations();
  Parts parts = make_parts(adjacent, false);
  std::vector<std::uint16_t> outputs(
      adjacent.shape.dim + adjacent.shape.head_dim + fx::kPad, kFill16);
  parts.hidden = {outputs.data(), adjacent.shape.dim};
  parts.current = {outputs.data() + adjacent.shape.dim,
                   adjacent.shape.head_dim};
  const Fixture adjacent_before = adjacent;
  invoke(parts, false);
  require(prefix_written(outputs, adjacent.shape.dim, kFill16) &&
              std::any_of(
                  outputs.begin() +
                      static_cast<std::ptrdiff_t>(adjacent.shape.dim),
                  outputs.begin() + static_cast<std::ptrdiff_t>(
                                        adjacent.shape.dim +
                                        adjacent.shape.head_dim),
                  [](std::uint16_t value) { return value != kFill16; }) &&
              tail_is(outputs, adjacent.shape.dim + adjacent.shape.head_dim,
                      kFill16) &&
              adjacent.external_equal(adjacent_before) &&
              adjacent.tails_intact(),
          "exact formal-output adjacency was rejected or changed a tail");
}

// --------------------------------------------------------------- Metadata

void metadata_contract() {
  rejected_unchanged("position mismatch", false, [](Parts& p) {
    p.selection.position = p.position + 1;
  });
  rejected_unchanged("visible prefix short", false, [](Parts& p) {
    p.selection.visible_rows = p.selection.visible_rows - 1;
  });
  rejected_unchanged("visible prefix long", false, [](Parts& p) {
    p.selection.visible_rows = p.selection.visible_rows + 1;
  });
  rejected_unchanged("slot negative", false, [](Parts& p) {
    const_cast<std::int32_t*>(p.selection.selected.data())[0] = -1;
  });
  rejected_unchanged("slot at visible rows", false, [](Parts& p) {
    const_cast<std::int32_t*>(p.selection.selected.data())[0] =
        static_cast<std::int32_t>(p.selection.visible_rows);
  });
  rejected_unchanged("slots not ascending", false, [](Parts& p) {
    require(p.selection.selected.size() > 2, "ascending probe needs two slots");
    const_cast<std::int32_t*>(p.selection.selected.data())[1] =
        p.selection.selected[0];
  });
  rejected_unchanged("slots decreasing", false, [](Parts& p) {
    require(p.selection.selected.size() > 2, "decreasing probe needs two slots");
    const_cast<std::int32_t*>(p.selection.selected.data())[1] =
        p.selection.selected[0] - 1;
  });

  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  void* guard = ::mmap(nullptr, static_cast<std::size_t>(page), PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guard != MAP_FAILED, "guarded mmap failed");
  const auto* raw16 = static_cast<const std::uint16_t*>(guard);
  const auto* raw32 = static_cast<const std::int32_t*>(guard);
  const auto* raw8 = static_cast<const std::uint8_t*>(guard);
  try {
    // Metadata error before the input page is ever dereferenced.
    {
      Fixture f(kFixtureShape);
      Parts p = make_parts(f, false);
      p.input = {raw16, f.shape.dim};
      p.history.main_packed = p.history.main_packed.first(
          p.history.main_packed.size() - 1);
      const Fixture before = f;
      rejects_invalid([&] { invoke(p, false); });
      require(f.external_equal(before) && f.workspace_equal(before) &&
                  f.formal_equal(before) && f.tails_intact(),
              "input payload was read before metadata rejection");
    }
    // A guarded selection plus a work-capacity error must reject before slots
    // are read, for both entries.
    for (const bool observed : {false, true}) {
      Fixture f(kFixtureShape);
      Parts p = make_parts(f, observed);
      p.selection.selected = {raw32, f.selection_count};
      p.work.projected_q_bf16 =
          p.work.projected_q_bf16.first(p.work.projected_q_bf16.size() - 1);
      const Fixture before = f;
      rejects_invalid([&] { invoke(p, observed); });
      require(f.external_equal(before) && f.workspace_equal(before) &&
                  f.formal_equal(before) && f.tails_intact(),
              "selection payload was read before capacity rejection");
    }
    // A guarded late weight page plus a work-capacity error must reject before
    // the output-projection payload is read.
    {
      Fixture f(kFixtureShape);
      Parts p = make_parts(f, false);
      p.params.output_projection.wo_b.w_codes = {
          raw8, f.shape.dim * f.middle};
      p.work.output_projection.wo_b.input_codes =
          p.work.output_projection.wo_b.input_codes.first(
              p.work.output_projection.wo_b.input_codes.size() - 1);
      const Fixture before = f;
      rejects_invalid([&] { invoke(p, false); });
      require(f.external_equal(before) && f.workspace_equal(before) &&
                  f.formal_equal(before) && f.tails_intact(),
              "late weight payload was read before capacity rejection");
    }
  } catch (...) {
    ::munmap(guard, static_cast<std::size_t>(page));
    throw;
  }
  require(::munmap(guard, static_cast<std::size_t>(page)) == 0,
          "guarded munmap failed");
}

// ---------------------------------------------------------------- Contents

void contents_contract() {
  rejected_unchanged("nonfinite input", false,
                     [](Parts& p) { poke(p.input, 0, 0x7F80u); });
  rejected_unchanged("nonfinite local history", false,
                     [](Parts& p) { poke(p.history.swa_bf16, 0, 0x7F80u); });
  rejected_unchanged("nonfinite q norm", false, [](Parts& p) {
    poke(p.params.projection.q_norm_weight, 0, 0x7F80u);
  });
  rejected_unchanged("nonfinite kv norm", false, [](Parts& p) {
    poke(p.params.projection.kv_norm_weight, 0, 0x7F80u);
  });
  rejected_unchanged("nonfinite sink", false,
                     [](Parts& p) { poke(p.params.sink, 0, 0x7F800000u); });
  rejected_unchanged("nonfinite wo_a", false, [](Parts& p) {
    poke(p.params.output_projection.wo_a.weight_bf16, 0, 0x7F80u);
  });

  // Only selected main rows are validated or decoded. Row 0 is unselected when
  // N=521 > M=512, so its guarded packed/scales pages must never be read.
  constexpr std::uint32_t kLarge = 520;  // N=521, M=512, first selected=9
  Fixture large(kFixtureShape, kLarge);
  large.reset_destinations();
  require(large.rows == 521 && large.selected_rows == 512 &&
              large.selected.front() == 9,
          "large-history probe geometry is wrong");

  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  const auto round_up = [page](std::size_t value) {
    const std::size_t width = static_cast<std::size_t>(page);
    return (value + width - 1) / width * width;
  };
  const std::size_t unselected = large.rows - large.selected_rows;
  const auto guard_span = [&](const std::vector<std::uint8_t>& source,
                              std::size_t stride, std::size_t selected_bytes,
                              void*& mapping, std::size_t& mapping_bytes) {
    const std::size_t unselected_bytes = unselected * stride;
    require(unselected_bytes <= static_cast<std::size_t>(page),
            "guarded unselected prefix exceeds one page");
    mapping_bytes = static_cast<std::size_t>(page) + round_up(selected_bytes);
    mapping = ::mmap(nullptr, mapping_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    require(mapping != MAP_FAILED, "guarded mmap failed");
    require(::mprotect(mapping, static_cast<std::size_t>(page), PROT_NONE) == 0,
            "guarded mprotect failed");
    const auto* begin = source.data() + unselected * stride;
    std::copy(begin, begin + selected_bytes,
              static_cast<std::uint8_t*>(mapping) + page);
    return std::span<const std::uint8_t>(
        static_cast<const std::uint8_t*>(mapping) + page - unselected_bytes,
        unselected_bytes + selected_bytes);
  };

  const std::size_t packed_stride = large.shape.head_dim / 2;
  const std::size_t scale_stride = large.shape.head_dim / 16;
  void* packed_map = nullptr;
  void* scale_map = nullptr;
  std::size_t packed_bytes = 0, scale_bytes = 0;
  const auto packed_span =
      guard_span(large.main_packed, packed_stride,
                 large.selected_rows * packed_stride, packed_map, packed_bytes);
  const auto scale_span =
      guard_span(large.main_scales, scale_stride,
                 large.selected_rows * scale_stride, scale_map, scale_bytes);
  try {
    Parts parts = make_parts(large, true);
    parts.history.main_packed = packed_span;
    parts.history.main_scales = scale_span;
    const Fixture before = large;
    invoke(parts, true);
    require(large.external_equal(before) &&
                prefix_written(large.hidden_out, large.shape.dim, kFill16) &&
                prefix_written(large.current_kv_out, large.shape.head_dim,
                               kFill16) &&
                large.tails_intact(),
            "unselected guarded main pages changed storage or were read");

    // The complete main address range is still a read-only role: bytes of an
    // unselected row cannot be borrowed as a workspace range.
    Parts alias_parts = make_parts(large, false);
    alias_parts.work.hidden_bf16 = {
        reinterpret_cast<std::uint16_t*>(large.main_packed.data()),
        large.shape.dim};
    const Fixture alias_before = large;
    rejects_invalid([&] { invoke(alias_parts, false); });
    require(large.external_equal(alias_before) &&
                large.workspace_equal(alias_before) &&
                large.formal_equal(alias_before) && large.tails_intact(),
            "unselected main bytes were borrowable as workspace");
  } catch (...) {
    ::munmap(packed_map, packed_bytes);
    ::munmap(scale_map, scale_bytes);
    throw;
  }
  require(::munmap(packed_map, packed_bytes) == 0 &&
              ::munmap(scale_map, scale_bytes) == 0,
          "guarded munmap failed");

  // Selected illegal scales are rejected before any numeric stage.
  for (const std::uint8_t code : {std::uint8_t{0}, std::uint8_t{0x7F}}) {
    Fixture bad(kFixtureShape, kLarge);
    bad.reset_destinations();
    bad.main_scales[bad.selected.front() * scale_stride] = code;
    Parts parts = make_parts(bad, true);
    const Fixture before = bad;
    rejects_invalid([&] { invoke(parts, true); });
    require(bad.external_equal(before) && bad.workspace_equal(before) &&
                bad.formal_equal(before) && bad.tails_intact(),
            "selected illegal scale changed caller storage");
  }

  // A large non-contiguous selection maps local slots to n and selected slots
  // to n+t while keeping strictly ascending global slots.
  Fixture spread(kFixtureShape, kLarge);
  spread.reset_destinations();
  for (std::size_t index = 0; index < spread.selected_rows; ++index)
    spread.selected[index] = static_cast<std::int32_t>(
        index * (spread.rows - 1) / (spread.selected_rows - 1));
  Parts spread_parts = make_parts(spread, true);
  const Fixture spread_before = spread;
  invoke(spread_parts, true);
  require(spread.external_equal(spread_before) && spread.tails_intact(),
          "non-contiguous selection changed caller storage");
  const std::size_t local_slots = kLarge == 0 ? 1 : fx::kWindow;
  const std::size_t local = spread.source_rows;
  const std::size_t prelude = local_slots - local;
  for (std::size_t index = 0; index < prelude; ++index)
    require(spread.t_indices[index] == -1,
            "local prelude slot was not left invalid");
  for (std::size_t index = 0; index < local; ++index)
    require(spread.t_indices[prelude + index] ==
                static_cast<std::int32_t>(index),
            "local slot mapping is wrong");
  for (std::size_t index = 0; index < spread.selected_rows; ++index)
    require(spread.t_indices[local_slots + index] ==
                static_cast<std::int32_t>(local + index),
            "selected global slot was not mapped to n+t");
  require(std::adjacent_find(spread.selected.begin(),
                             spread.selected.begin() +
                                 static_cast<std::ptrdiff_t>(
                                     spread.selected_rows),
                             [](std::int32_t a, std::int32_t b) {
                               return b - a > 1;
                             }) != spread.selected.begin() +
                                       static_cast<std::ptrdiff_t>(
                                           spread.selected_rows),
          "large selection is contiguous");
}

// ---------------------------------------------------------------- Runtime

void make_late_overflow(Fixture& f) {
  auto params = f.params();
  const std::size_t group_k = f.q_count / f.shape.groups;
  auto weight = params.output_projection.wo_a.weight_bf16;
  for (std::size_t group = 0; group < f.shape.groups; ++group) {
    const std::size_t base = (group * f.shape.o_rank + (f.shape.o_rank - 1)) *
                             group_k;
    fill_span(weight.subspan(base, group_k), 0x7F7F);
  }
}

void late_failure_contract() {
  for (const bool observed : {false, true}) {
    Fixture f(kFixtureShape);
    f.reset_destinations();
    make_late_overflow(f);
    Parts parts = make_parts(f, observed);
    const Fixture before = f;
    rejects_invalid([&] { invoke(parts, observed); });
    require(f.external_equal(before),
            "late failure changed read-only material");
    require(f.output_equal(before) && f.trace_equal(before) &&
                f.tails_intact(),
            "late failure changed a formal output, trace or tail");
    require(span_prefix_written(parts.work.rotated_q_bf16, f.q_count, kFill16) &&
                span_prefix_written(parts.work.candidates_bf16,
                                    f.candidate_rows * f.shape.head_dim,
                                    kFill16) &&
                span_prefix_written(parts.work.indices, f.slots, kFillI32) &&
                span_prefix_written(parts.work.attention_bf16, f.q_count,
                                    kFill16) &&
                span_prefix_written(parts.work.inverse_bf16, f.q_count,
                                    kFill16) &&
                span_prefix_written(
                    parts.work.output_projection.wo_a.accumulator_bits,
                    f.middle, kFill32),
            "late failure did not reach inverse and the wo_a stage");
  }

  for (const bool observed : {false, true}) {
    Fixture f(kFixtureShape);
    f.reset_destinations();
    Parts parts = make_parts(f, observed);
    const Fixture before = f;
    rejects_runtime([&] { invoke(parts, observed, 1); });
    require(f.external_equal(before) && f.output_equal(before) &&
                f.trace_equal(before) && f.tails_intact(),
            "budget exhaustion changed protected storage");
  }
}

void range_contract() {
  std::uint64_t storage[8] = {};
  const auto address = reinterpret_cast<std::uintptr_t>(storage);
  detail::check_ratio1_reuse_attention_range(address, 8, sizeof(std::uint64_t));
  detail::check_ratio1_reuse_attention_range(address, 0, 4);
  rejects_invalid([] {
    detail::check_ratio1_reuse_attention_range(
        std::numeric_limits<std::uintptr_t>::max() - 1, 2, 1);
  });
  rejects_invalid([] {
    detail::check_ratio1_reuse_attention_range(
        0, std::numeric_limits<std::size_t>::max(), sizeof(std::uint16_t));
  });
  rejects_invalid([address] {
    detail::check_ratio1_reuse_attention_range(
        address, std::numeric_limits<std::size_t>::max(), 1);
  });
  rejects_invalid([address] {
    detail::check_ratio1_reuse_attention_range(address, 1, 0);
  });
}

// ------------------------------------------------------------- Environment

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 2> kFlush = {0x0000u, 0x8040u};
  const compressed_attention_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned control = 0x1F80u | 0x3Fu;

  Fixture base_ordinary(kFixtureShape);
  Fixture base_traced(kFixtureShape);
  const unsigned base_setting =
      (saved & ~0xE07Fu) | control | 0x8040u;
  with_csr(base_setting, [&] {
    Parts p = make_parts(base_ordinary, false);
    invoke(p, false);
  });
  with_csr(base_setting, [&] {
    Parts p = make_parts(base_traced, true);
    invoke(p, true);
  });

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      const unsigned setting = (saved & ~0xE07Fu) | control | rounding | flush;
      std::cout << "P0060 environment: rounding=" << std::hex << rounding
                << " flush=" << flush << std::dec << '\n'
                << std::flush;
      for (const bool observed : {false, true}) {
        Fixture success(kFixtureShape);
        Parts success_parts = make_parts(success, observed);
        with_csr(setting, [&] { invoke(success_parts, observed); });
        require(success.output_equal(base_ordinary) &&
                    (!observed || success.trace_equal(base_traced)),
                "success depends on the floating-point environment");

        Fixture invalid(kFixtureShape);
        Parts invalid_parts = make_parts(invalid, observed);
        const_cast<std::int32_t*>(invalid_parts.selection.selected.data())[0] =
            -1;
        const Fixture invalid_before = invalid;
        with_csr(setting, [&] {
          rejects_invalid([&] { invoke(invalid_parts, observed); });
        });
        require(invalid.external_equal(invalid_before) &&
                    invalid.workspace_equal(invalid_before) &&
                    invalid.formal_equal(invalid_before) &&
                    invalid.tails_intact(),
                "rejection changed storage under an environment mode");

        Fixture late(kFixtureShape);
        make_late_overflow(late);
        Parts late_parts = make_parts(late, observed);
        const Fixture late_before = late;
        with_csr(setting, [&] {
          rejects_invalid([&] { invoke(late_parts, observed); });
        });
        require(late.external_equal(late_before) &&
                    late.output_equal(late_before) &&
                    late.trace_equal(late_before) && late.tails_intact(),
                "late failure changed storage under an environment mode");

        Fixture exhausted(kFixtureShape);
        Parts exhausted_parts = make_parts(exhausted, observed);
        const Fixture exhausted_before = exhausted;
        with_csr(setting, [&] {
          rejects_runtime([&] { invoke(exhausted_parts, observed, 1); });
        });
        require(exhausted.external_equal(exhausted_before) &&
                    exhausted.output_equal(exhausted_before) &&
                    exhausted.trace_equal(exhausted_before) &&
                    exhausted.tails_intact(),
                "exhaustion changed storage under an environment mode");
      }
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

// ---------------------------------------------------------- Certification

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
    Fixture ordinary(kFixtureShape);
    Parts ordinary_parts = make_parts(ordinary, false);
    invoke(ordinary_parts, false);
    Fixture traced(kFixtureShape);
    Parts traced_parts = make_parts(traced, true);
    invoke(traced_parts, true);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void certification_contract() {
  allocation_positive_controls();
  for (const bool observed : {false, true}) {
    Fixture f(kFixtureShape);
    Parts parts = make_parts(f, observed);
    without_allocations([&] { invoke(parts, observed); });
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
    std::cerr << "ratio1_reuse_attention_contract: expected --suite "
                 "{contract|environment|certification}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment" &&
      suite != "certification") {
    std::cerr << "ratio1_reuse_attention_contract: unknown or empty suite\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      stage("success");
      success_contract();
      stage("storage");
      storage_contract();
      stage("metadata");
      metadata_contract();
      stage("contents");
      contents_contract();
      stage("runtime");
      late_failure_contract();
      stage("range");
      range_contract();
    } else if (suite == "environment") {
      environment_contract();
    } else {
      certification_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0060 reuse " << suite << ": " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0060 reuse " << suite << " suite passed\n";
  return 0;
}
