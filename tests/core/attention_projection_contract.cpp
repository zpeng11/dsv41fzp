// P0038 ATTENTION union-preflight, storage and environment contract tests.

#include "df/core/attention_projection.h"
#include "attention_projection_detail.h"
#include "attention_projection_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>
#endif

namespace {
using attention_test::Fixture;
namespace core = df::core;
namespace detail = df::core::detail;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

template <class Call>
void rejects(Call call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("expected std::invalid_argument");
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
          "successful ATTENTION allocated storage");
}

// Saves the complete MXCSR at construction and restores it on every exit path.
class CsrGuard {
 public:
  CsrGuard() : saved_(_mm_getcsr()) {}
  CsrGuard(const CsrGuard&) = delete;
  CsrGuard& operator=(const CsrGuard&) = delete;
  ~CsrGuard() { _mm_setcsr(saved_); }
  unsigned saved() const { return saved_; }

 private:
  unsigned saved_;
};

void call_ordinary(Fixture& f, core::AttentionProjectionWorkspace work,
                   std::span<std::uint16_t> qout, std::span<std::uint16_t> kvout,
                   const core::AttentionProjectionParams& params) {
  detail::attention_projection_for_shape(f.input, params, work, qout, kvout, f.shape());
}

void call_ordinary(Fixture& f, core::AttentionProjectionWorkspace work,
                   std::span<std::uint16_t> qout, std::span<std::uint16_t> kvout) {
  call_ordinary(f, work, qout, kvout, f.params());
}

void call_trace(Fixture& f, core::AttentionProjectionWorkspace work,
                std::span<std::uint16_t> qout, std::span<std::uint16_t> kvout,
                detail::AttentionProjectionTrace trace,
                const core::AttentionProjectionParams& params) {
  detail::trace_attention_projection_for_shape(f.input, params, work, qout, kvout, trace,
                                               f.shape());
}

void call_trace(Fixture& f, core::AttentionProjectionWorkspace work,
                std::span<std::uint16_t> qout, std::span<std::uint16_t> kvout,
                detail::AttentionProjectionTrace trace) {
  call_trace(f, work, qout, kvout, trace, f.params());
}

void call_exact_ordinary(Fixture& f) {
  call_ordinary(f, f.workspace(), f.qout(), f.kvout());
}

void call_exact_trace(Fixture& f) {
  call_trace(f, f.workspace(), f.qout(), f.kvout(), f.trace());
}

template <class Call>
void atomic_rejection(std::string_view label, Fixture& f, Call call) {
  const Fixture before = f;
  try {
    rejects(call);
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.readonly_equal(before), std::string(label) + " changed a read-only payload");
  require(f.workspace_equal(before), std::string(label) + " changed workspace storage");
  require(f.formal_equal(before), std::string(label) + " changed output or trace storage");
  require(f.tails_intact(), std::string(label) + " changed a storage tail");
}

bool all_sentinel(std::span<const std::byte> arena) {
  return std::all_of(arena.begin(), arena.end(),
                     [](std::byte value) { return value == std::byte{0xA5}; });
}

template <class T>
bool prefix_equal(const std::vector<T>& left, const std::vector<T>& right, std::size_t size) {
  return left.size() >= size && right.size() >= size &&
         std::equal(left.begin(), left.begin() + static_cast<std::ptrdiff_t>(size),
                    right.begin());
}

bool is_nan(std::uint16_t value) {
  return (value & 0x7F80u) == 0x7F80u && (value & 0x007Fu) != 0;
}

bool is_inf(std::uint16_t value) { return (value & 0x7FFFu) == 0x7F80u; }

template <class Predicate>
bool prefix_all(const std::vector<std::uint16_t>& values, std::size_t size, Predicate predicate) {
  return std::all_of(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(size),
                     predicate);
}

template <class Predicate>
bool prefix_any(const std::vector<std::uint16_t>& values, std::size_t size, Predicate predicate) {
  return std::any_of(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(size),
                     predicate);
}

void late_union_rejections_are_atomic() {
  struct ContentCase {
    const char* name;
    void (*mutate)(Fixture&);
  };
  const std::array<ContentCase, 8> content = {{
      {"wq_a late code", [](Fixture& f) { f.wq_a_codes.back() = 0x7F; }},
      {"wq_a late scale", [](Fixture& f) { f.wq_a_scales.back() = 0xFF; }},
      {"wq_b late code", [](Fixture& f) { f.wq_b_codes.back() = 0xFF; }},
      {"wq_b late scale", [](Fixture& f) { f.wq_b_scales.back() = 0xFF; }},
      {"wkv late code", [](Fixture& f) { f.wkv_codes.back() = 0x7F; }},
      {"wkv late scale", [](Fixture& f) { f.wkv_scales.back() = 0xFF; }},
      {"q norm late", [](Fixture& f) { f.q_norm_weight.back() = 0x7FC1; }},
      {"kv norm late", [](Fixture& f) { f.kv_norm_weight.back() = 0x7F80; }},
  }};
  for (const auto& entry : content) {
    for (const bool observed : {false, true}) {
      Fixture f;
      entry.mutate(f);
      atomic_rejection(std::string(entry.name) + (observed ? " trace" : " ordinary"), f, [&] {
        if (observed) {
          call_trace(f, f.workspace(), f.qout(), f.kvout(), f.trace());
        } else {
          call_ordinary(f, f.workspace(), f.qout(), f.kvout());
        }
      });
    }
  }

  struct MetadataCase {
    const char* name;
    void (*mutate)(core::AttentionProjectionParams&);
  };
  const std::array<MetadataCase, 4> metadata = {{
      {"truncated wq_b codes",
       [](core::AttentionProjectionParams& p) {
         p.wq_b.w_codes = p.wq_b.w_codes.first(p.wq_b.w_codes.size() - 1);
       }},
      {"truncated wkv scales",
       [](core::AttentionProjectionParams& p) {
         p.wkv.scale_b = p.wkv.scale_b.first(p.wkv.scale_b.size() - 1);
       }},
      {"cross wq_a rows", [](core::AttentionProjectionParams& p) { p.wq_a.n += 32; }},
      {"cross wq_b columns", [](core::AttentionProjectionParams& p) { p.wq_b.k += 32; }},
  }};
  for (const auto& entry : metadata) {
    for (const bool observed : {false, true}) {
      Fixture f;
      atomic_rejection(std::string(entry.name) + (observed ? " trace" : " ordinary"), f, [&] {
        auto params = f.params();
        entry.mutate(params);
        if (observed) {
          call_trace(f, f.workspace(), f.qout(), f.kvout(), f.trace(), params);
        } else {
          call_ordinary(f, f.workspace(), f.qout(), f.kvout(), params);
        }
      });
    }
  }

  Fixture short_input;
  short_input.input.pop_back();
  atomic_rejection("short input ordinary", short_input, [&] {
    call_ordinary(short_input, short_input.workspace(), short_input.qout(), short_input.kvout());
  });
  atomic_rejection("short input trace", short_input, [&] {
    call_trace(short_input, short_input.workspace(), short_input.qout(), short_input.kvout(),
               short_input.trace());
  });
}

std::size_t scratch_bytes(const Fixture& f, std::size_t index) {
  switch (index) {
    case 0: return f.d;
    case 1: return f.d / 32;
    case 2: return f.r;
    case 3: return f.r / 32;
    case 4: return f.d;
    case 5: return f.d / 32;
    case 6: return f.r * sizeof(std::uint32_t);
    case 7: return f.r * sizeof(std::uint32_t);
    case 8: return f.l * sizeof(std::uint32_t);
    case 9: return f.l * sizeof(std::uint32_t);
    case 10: return f.r * sizeof(std::uint16_t);
    case 11: return f.r * sizeof(std::uint16_t);
    case 12: return f.l * sizeof(std::uint16_t);
    case 13: return f.qcount * sizeof(std::uint16_t);
    default: return f.l * sizeof(std::uint16_t);
  }
}

void set_scratch(const Fixture& f, core::AttentionProjectionWorkspace& work, std::size_t index,
                 void* base) {
  auto* bytes = static_cast<std::uint8_t*>(base);
  auto* words = static_cast<std::uint32_t*>(base);
  auto* halves = static_cast<std::uint16_t*>(base);
  switch (index) {
    case 0: work.q_a_linear.input_codes = {bytes, f.d}; break;
    case 1: work.q_a_linear.input_scales = {bytes, f.d / 32}; break;
    case 2: work.q_b_linear.input_codes = {bytes, f.r}; break;
    case 3: work.q_b_linear.input_scales = {bytes, f.r / 32}; break;
    case 4: work.kv_linear.input_codes = {bytes, f.d}; break;
    case 5: work.kv_linear.input_scales = {bytes, f.d / 32}; break;
    case 6: work.q_norm.normalized_bits = {words, f.r}; break;
    case 7: work.q_norm.weighted_bits = {words, f.r}; break;
    case 8: work.kv_norm.normalized_bits = {words, f.l}; break;
    case 9: work.kv_norm.weighted_bits = {words, f.l}; break;
    case 10: work.q_a_bf16 = {halves, f.r}; break;
    case 11: work.qr_bf16 = {halves, f.r}; break;
    case 12: work.kv_projected_bf16 = {halves, f.l}; break;
    case 13: work.q_bf16 = {halves, f.qcount}; break;
    default: work.kv_bf16 = {halves, f.l}; break;
  }
}

void all_scratch_prefix_pairs_reject() {
  alignas(16) std::array<std::byte, 4096> arena{};
  for (std::size_t i = 0; i < 15; ++i) {
    for (std::size_t j = i + 1; j < 15; ++j) {
      const std::string label = "scratch " + std::to_string(i) + "/" + std::to_string(j);
      for (const bool observed : {false, true}) {
        arena.fill(std::byte{0xA5});
        Fixture f;
        auto work = f.workspace();
        set_scratch(f, work, i, arena.data());
        set_scratch(f, work, j, arena.data());
        atomic_rejection(label + (observed ? " trace" : " ordinary"), f, [&] {
          if (observed) {
            call_trace(f, work, f.qout(), f.kvout(), f.trace());
          } else {
            call_ordinary(f, work, f.qout(), f.kvout());
          }
        });
        require(all_sentinel(arena), label + " wrote an aliased external arena");
      }
    }
  }
}

void readonly_and_scratch_separation_rejects() {
  const auto check = [](std::string_view name, auto get, std::size_t bytes, std::size_t slot) {
    Fixture f;
    require(scratch_bytes(f, slot) <= bytes,
            std::string("fixture material too small for ") + std::string(name));
    auto work = f.workspace();
    set_scratch(f, work, slot, static_cast<void*>(get(f)));
    atomic_rejection(std::string("read-only/") + std::string(name) + " ordinary", f, [&] {
      call_ordinary(f, work, f.qout(), f.kvout());
    });
    Fixture observed;
    auto observed_work = observed.workspace();
    set_scratch(observed, observed_work, slot, static_cast<void*>(get(observed)));
    atomic_rejection(std::string("read-only/") + std::string(name) + " trace", observed, [&] {
      call_trace(observed, observed_work, observed.qout(), observed.kvout(), observed.trace());
    });
  };
  check("input", [](Fixture& f) { return f.input.data(); }, 64 * 2, 0);
  check("wq_a codes", [](Fixture& f) { return f.wq_a_codes.data(); }, 64 * 64, 0);
  check("wq_a scales", [](Fixture& f) { return f.wq_a_scales.data(); }, 2 * 2, 3);
  check("q norm", [](Fixture& f) { return f.q_norm_weight.data(); }, 64 * 2, 0);
  check("wq_b codes", [](Fixture& f) { return f.wq_b_codes.data(); }, 128 * 64, 0);
  check("wq_b scales", [](Fixture& f) { return f.wq_b_scales.data(); }, 4 * 2, 3);
  check("wkv codes", [](Fixture& f) { return f.wkv_codes.data(); }, 64 * 64, 0);
  check("wkv scales", [](Fixture& f) { return f.wkv_scales.data(); }, 2 * 2, 3);
  check("kv norm", [](Fixture& f) { return f.kv_norm_weight.data(); }, 64 * 2, 0);
}

struct Observed {
  std::span<std::uint16_t> q, kv;
  detail::AttentionProjectionTrace trace;
};

Observed observed(Fixture& f, bool full) {
  return {full ? f.qout_full() : f.qout(), full ? f.kvout_full() : f.kvout(),
          full ? f.trace_full() : f.trace()};
}

std::size_t span_prefix_bytes(const Fixture& f, std::size_t index) {
  switch (index) {
    case 0: return f.qcount * sizeof(std::uint16_t);
    case 1: return f.l * sizeof(std::uint16_t);
    case 2: return f.d;
    case 3: return f.d / 32;
    case 4: return f.r * sizeof(std::uint16_t);
    case 5: return f.r * sizeof(std::uint16_t);
    case 6: return f.r;
    case 7: return f.r / 32;
    case 8: return f.d;
    case 9: return f.d / 32;
    default: return f.l * sizeof(std::uint16_t);
  }
}

std::size_t span_full_bytes(const Fixture& f, std::size_t index) {
  const std::size_t element =
      (index == 2 || index == 3 || index == 6 || index == 7 || index == 8 || index == 9)
          ? sizeof(std::uint8_t)
          : sizeof(std::uint16_t);
  return span_prefix_bytes(f, index) + attention_test::kPad * element;
}

void set_observed_span(const Fixture& f, Observed& o, std::size_t index, void* base,
                       bool full) {
  const std::size_t pad = full ? attention_test::kPad : 0;
  auto* halves = static_cast<std::uint16_t*>(base);
  auto* bytes = static_cast<std::uint8_t*>(base);
  switch (index) {
    case 0: o.q = {halves, f.qcount + pad}; break;
    case 1: o.kv = {halves, f.l + pad}; break;
    case 2: o.trace.q_a_codes = {bytes, f.d + pad}; break;
    case 3: o.trace.q_a_scales = {bytes, f.d / 32 + pad}; break;
    case 4: o.trace.q_a_bf16 = {halves, f.r + pad}; break;
    case 5: o.trace.qr_bf16 = {halves, f.r + pad}; break;
    case 6: o.trace.q_b_codes = {bytes, f.r + pad}; break;
    case 7: o.trace.q_b_scales = {bytes, f.r / 32 + pad}; break;
    case 8: o.trace.kv_codes = {bytes, f.d + pad}; break;
    case 9: o.trace.kv_scales = {bytes, f.d / 32 + pad}; break;
    default: o.trace.kv_projected_bf16 = {halves, f.l + pad}; break;
  }
}

void full_formal_and_trace_spans_are_separated() {
  alignas(16) std::array<std::byte, 4096> arena{};
  for (std::size_t i = 0; i < 11; ++i) {
    for (std::size_t j = i + 1; j < 11; ++j) {
      arena.fill(std::byte{0xA5});
      Fixture f;
      auto o = observed(f, false);
      set_observed_span(f, o, i, arena.data(), false);
      set_observed_span(f, o, j, arena.data(), false);
      atomic_rejection("formal/trace " + std::to_string(i) + "/" + std::to_string(j), f, [&] {
        call_trace(f, f.workspace(), o.q, o.kv, o.trace);
      });
      require(all_sentinel(arena), "formal/trace alias wrote the external arena");
      set_observed_span(f, o, i, arena.data(), true);
      set_observed_span(f, o, j, arena.data() + span_prefix_bytes(f, i), true);
      atomic_rejection("formal tail-only " + std::to_string(i) + "/" + std::to_string(j), f, [&] {
        call_trace(f, f.workspace(), o.q, o.kv, o.trace);
      });
      require(all_sentinel(arena), "formal tail-only alias wrote the external arena");
    }
  }
  // A workspace write inside the unused tail of a complete formal/observation
  // range is still an overlap; only the valid prefix may be ignored.
  for (std::size_t i = 0; i < 11; ++i) {
    arena.fill(std::byte{0xA5});
    Fixture f;
    auto o = observed(f, true);
    set_observed_span(f, o, i, arena.data(), true);
    auto work = f.workspace();
    require(span_full_bytes(f, i) - span_prefix_bytes(f, i) >= scratch_bytes(f, 3),
            "fixture tail is too small for the tail probe");
    set_scratch(f, work, 3, arena.data() + span_prefix_bytes(f, i));
    atomic_rejection("full span tail " + std::to_string(i), f, [&] {
      call_trace(f, work, o.q, o.kv, o.trace);
    });
    require(all_sentinel(arena), "full span tail probe wrote the external arena");
  }
}

void formal_readonly_aliases_reject() {
  for (std::size_t index = 0; index < 11; ++index) {
    Fixture f;
    std::vector<std::uint16_t> arena(f.qcount + attention_test::kPad, 0x3F80u);
    const auto before = arena;
    auto params = f.params();
    params.q_norm_weight = std::span<const std::uint16_t>(arena).first(f.r);
    auto o = observed(f, false);
    set_observed_span(f, o, index, arena.data(), false);
    atomic_rejection("formal/read " + std::to_string(index), f, [&] {
      detail::trace_attention_projection_for_shape(f.input, params, f.workspace(),
                                                   o.q, o.kv, o.trace, f.shape());
    });
    require(arena == before, "formal/read rejection modified shared payload");
    if (index < 2) {
      atomic_rejection("ordinary formal/read", f, [&] {
        detail::attention_projection_for_shape(f.input, params, f.workspace(),
                                               o.q, o.kv, f.shape());
      });
      require(arena == before, "ordinary formal/read changed payload");
    }
  }
}

void cross_q_kv_aliases_reject() {
  Fixture f;
  atomic_rejection("q/kv linear", f, [&] {
    auto work = f.workspace();
    work.kv_linear = work.q_a_linear;
    call_ordinary(f, work, f.qout(), f.kvout());
  });
  atomic_rejection("q/kv norm", f, [&] {
    auto work = f.workspace();
    work.kv_norm = work.q_norm;
    call_ordinary(f, work, f.qout(), f.kvout());
  });
  atomic_rejection("q/kv projected", f, [&] {
    auto work = f.workspace();
    work.kv_projected_bf16 = work.q_a_bf16;
    call_ordinary(f, work, f.qout(), f.kvout());
  });
  atomic_rejection("q/kv staged", f, [&] {
    auto work = f.workspace();
    work.kv_bf16 = work.q_bf16;
    call_ordinary(f, work, f.qout(), f.kvout());
  });
  atomic_rejection("q/kv outputs", f, [&] {
    auto kv = std::span<std::uint16_t>(f.q_out.data(), f.l);
    call_ordinary(f, f.workspace(), f.qout(), kv);
  });
  atomic_rejection("trace q/kv codes", f, [&] {
    auto trace = f.trace();
    trace.kv_codes = trace.q_a_codes;
    call_trace(f, f.workspace(), f.qout(), f.kvout(), trace);
  });
  atomic_rejection("trace q/kv bf16", f, [&] {
    auto trace = f.trace();
    trace.kv_projected_bf16 = trace.q_a_bf16;
    call_trace(f, f.workspace(), f.qout(), f.kvout(), trace);
  });
  atomic_rejection("trace q/kv scales", f, [&] {
    auto trace = f.trace();
    trace.kv_scales = trace.q_a_scales;
    call_trace(f, f.workspace(), f.qout(), f.kvout(), trace);
  });
}

void incomplete_capacities_reject() {
  const auto check_work = [](std::string_view label, auto mutate) {
    Fixture f;
    atomic_rejection(label, f, [&] {
      auto work = f.workspace();
      mutate(work);
      call_ordinary(f, work, f.qout(), f.kvout());
    });
  };
  check_work("q_a codes", [](auto& w) { w.q_a_linear.input_codes = w.q_a_linear.input_codes.first(w.q_a_linear.input_codes.size() - 1); });
  check_work("q_a scales", [](auto& w) { w.q_a_linear.input_scales = w.q_a_linear.input_scales.first(w.q_a_linear.input_scales.size() - 1); });
  check_work("q_b codes", [](auto& w) { w.q_b_linear.input_codes = w.q_b_linear.input_codes.first(w.q_b_linear.input_codes.size() - 1); });
  check_work("q_b scales", [](auto& w) { w.q_b_linear.input_scales = w.q_b_linear.input_scales.first(w.q_b_linear.input_scales.size() - 1); });
  check_work("kv codes", [](auto& w) { w.kv_linear.input_codes = w.kv_linear.input_codes.first(w.kv_linear.input_codes.size() - 1); });
  check_work("kv scales", [](auto& w) { w.kv_linear.input_scales = w.kv_linear.input_scales.first(w.kv_linear.input_scales.size() - 1); });
  check_work("q norm normalized", [](auto& w) { w.q_norm.normalized_bits = w.q_norm.normalized_bits.first(w.q_norm.normalized_bits.size() - 1); });
  check_work("q norm weighted", [](auto& w) { w.q_norm.weighted_bits = w.q_norm.weighted_bits.first(w.q_norm.weighted_bits.size() - 1); });
  check_work("kv norm normalized", [](auto& w) { w.kv_norm.normalized_bits = w.kv_norm.normalized_bits.first(w.kv_norm.normalized_bits.size() - 1); });
  check_work("kv norm weighted", [](auto& w) { w.kv_norm.weighted_bits = w.kv_norm.weighted_bits.first(w.kv_norm.weighted_bits.size() - 1); });
  check_work("q_a bf16", [](auto& w) { w.q_a_bf16 = w.q_a_bf16.first(w.q_a_bf16.size() - 1); });
  check_work("qr bf16", [](auto& w) { w.qr_bf16 = w.qr_bf16.first(w.qr_bf16.size() - 1); });
  check_work("kv projected bf16", [](auto& w) { w.kv_projected_bf16 = w.kv_projected_bf16.first(w.kv_projected_bf16.size() - 1); });
  check_work("q staged", [](auto& w) { w.q_bf16 = w.q_bf16.first(w.q_bf16.size() - 1); });
  check_work("kv staged", [](auto& w) { w.kv_bf16 = w.kv_bf16.first(w.kv_bf16.size() - 1); });

  Fixture qout;
  atomic_rejection("q output", qout, [&] {
    call_ordinary(qout, qout.workspace(), qout.qout().first(qout.qcount - 1), qout.kvout());
  });
  Fixture kvout;
  atomic_rejection("kv output", kvout, [&] {
    call_ordinary(kvout, kvout.workspace(), kvout.qout(), kvout.kvout().first(kvout.l - 1));
  });

  const auto check_trace = [](std::string_view label, auto mutate) {
    Fixture f;
    atomic_rejection(label, f, [&] {
      auto trace = f.trace();
      mutate(trace);
      call_trace(f, f.workspace(), f.qout(), f.kvout(), trace);
    });
  };
  check_trace("trace q_a codes", [](auto& t) { t.q_a_codes = t.q_a_codes.first(t.q_a_codes.size() - 1); });
  check_trace("trace q_a scales", [](auto& t) { t.q_a_scales = t.q_a_scales.first(t.q_a_scales.size() - 1); });
  check_trace("trace q_a bf16", [](auto& t) { t.q_a_bf16 = t.q_a_bf16.first(t.q_a_bf16.size() - 1); });
  check_trace("trace qr", [](auto& t) { t.qr_bf16 = t.qr_bf16.first(t.qr_bf16.size() - 1); });
  check_trace("trace q_b codes", [](auto& t) { t.q_b_codes = t.q_b_codes.first(t.q_b_codes.size() - 1); });
  check_trace("trace q_b scales", [](auto& t) { t.q_b_scales = t.q_b_scales.first(t.q_b_scales.size() - 1); });
  check_trace("trace kv codes", [](auto& t) { t.kv_codes = t.kv_codes.first(t.kv_codes.size() - 1); });
  check_trace("trace kv scales", [](auto& t) { t.kv_scales = t.kv_scales.first(t.kv_scales.size() - 1); });
  check_trace("trace kv projected", [](auto& t) { t.kv_projected_bf16 = t.kv_projected_bf16.first(t.kv_projected_bf16.size() - 1); });
}

void shape_helper_rejects_invalid_and_overflow() {
  require(detail::check_attention_projection_shape({64, 64, 2, 64}) == 128,
          "fixture shape count");
  require(detail::check_attention_projection_shape(
              {core::kAttentionDim, core::kAttentionRank, core::kAttentionHeads,
               core::kAttentionHeadDim}) == core::kAttentionHeads * core::kAttentionHeadDim,
          "model shape count");
  const auto bad = [](detail::AttentionProjectionShape shape) {
    rejects([&] { (void)detail::check_attention_projection_shape(shape); });
  };
  bad({0, 64, 2, 64});
  bad({64, 0, 2, 64});
  bad({64, 64, 0, 64});
  bad({64, 64, 2, 0});
  bad({63, 64, 2, 64});
  bad({64, 33, 2, 64});
  bad({64, 64, 2, 33});
  bad({64, (std::size_t{1} << 24) + 32, 2, 64});
  bad({64, 64, 2, (std::size_t{1} << 24) + 32});
  bad({64, 64, std::numeric_limits<std::size_t>::max(), 32});
  bad({std::numeric_limits<std::size_t>::max() - 31, 32, 1, 32});
  bad({32, 32, std::numeric_limits<std::size_t>::max() / 16, 32});
}

void runtime_failures_leave_formal_storage_unchanged() {
  enum class Boundary { q_a, qr, v };
  for (const Boundary boundary : {Boundary::q_a, Boundary::qr, Boundary::v}) {
    for (bool observed : {false, true}) {
      Fixture f;
      if (boundary == Boundary::q_a) f.make_q_a_overflow();
      else if (boundary == Boundary::qr) f.make_qr_overflow();
      else f.make_v_overflow();
      const Fixture before = f;
      rejects([&] {
        if (observed) call_trace(f, f.workspace(), f.qout(), f.kvout(), f.trace());
        else call_ordinary(f, f.workspace(), f.qout(), f.kvout());
      });
      require(f.readonly_equal(before), "runtime failure changed a read-only payload");
      require(f.formal_equal(before), "runtime failure committed output or trace");
      require(f.tails_intact(), "runtime failure changed a storage tail");
      if (boundary == Boundary::q_a) {
        require(f.qa_bf16 != before.qa_bf16 && f.qr_bf16 == before.qr_bf16 &&
                    f.q_bf16 == before.q_bf16 && f.q_out == before.q_out,
                "q_a overflow did not stop at the normalization boundary");
      } else if (boundary == Boundary::qr) {
        require(f.qr_bf16 != before.qr_bf16 && f.q_bf16 == before.q_bf16 &&
                    f.q_out == before.q_out,
                "qr overflow did not reject at the second quantization boundary");
      } else {
        require(f.kv_projected_bf16 != before.kv_projected_bf16 &&
                    f.q_bf16 != before.q_bf16 && f.q_out == before.q_out &&
                    f.kv_out == before.kv_out,
                "v overflow did not stop before committing staged outputs");
      }
    }
  }
}

void final_inf_nan_results_are_successes() {
  for (bool observed : {false, true}) {
    Fixture inf;
    inf.make_final_q_inf();
    if (observed) call_trace(inf, inf.workspace(), inf.qout(), inf.kvout(), inf.trace());
    else call_ordinary(inf, inf.workspace(), inf.qout(), inf.kvout());
    require(prefix_all(inf.q_out, inf.qcount, is_inf),
            "final q infinity was not a successful result");
    require(inf.tails_intact(), "final q infinity changed a tail");

    Fixture nan;
    nan.make_final_q_nan();
    if (observed) call_trace(nan, nan.workspace(), nan.qout(), nan.kvout(), nan.trace());
    else call_ordinary(nan, nan.workspace(), nan.qout(), nan.kvout());
    require(prefix_all(nan.q_out, nan.qcount, is_nan),
            "final q NaN was not a successful result");
    require(prefix_all(nan.qr_bf16, nan.r,
                       [](std::uint16_t value) { return !is_nan(value) && !is_inf(value); }),
            "final NaN probe was not finite before the last projection");
    require(nan.tails_intact(), "final q NaN changed a tail");

    Fixture kv;
    kv.make_final_kv_inf();
    if (observed) call_trace(kv, kv.workspace(), kv.qout(), kv.kvout(), kv.trace());
    else call_ordinary(kv, kv.workspace(), kv.qout(), kv.kvout());
    require(prefix_any(kv.kv_out, kv.l, is_inf), "final kv infinity was not produced");
    require(!prefix_any(kv.kv_out, kv.l, is_nan), "final kv produced a successful NaN");
    require(kv.tails_intact(), "final kv infinity changed a tail");
  }
}

void exact_and_oversized_success_are_identical() {
  Fixture exact;
  call_exact_trace(exact);
  const std::vector<std::uint16_t> q_bits(exact.q_out.begin(), exact.q_out.begin() + exact.qcount);
  const std::vector<std::uint16_t> kv_bits(exact.kv_out.begin(), exact.kv_out.begin() + exact.l);
  const std::vector<std::uint16_t> trace_qa(exact.t_qa_bf16.begin(),
                                            exact.t_qa_bf16.begin() + exact.r);
  const std::vector<std::uint16_t> trace_qr(exact.t_qr_bf16.begin(),
                                            exact.t_qr_bf16.begin() + exact.r);
  const std::vector<std::uint16_t> trace_v(exact.t_kv_projected_bf16.begin(),
                                           exact.t_kv_projected_bf16.begin() + exact.l);

  Fixture ordinary;
  const Fixture ordinary_before = ordinary;
  call_ordinary(ordinary, ordinary.workspace_full(), ordinary.qout_full(), ordinary.kvout_full());
  require(ordinary.readonly_equal(ordinary_before) && ordinary.tails_intact(),
          "oversized ordinary success changed read-only material or tails");
  require(std::equal(q_bits.begin(), q_bits.end(), ordinary.q_out.begin()) &&
              std::equal(kv_bits.begin(), kv_bits.end(), ordinary.kv_out.begin()),
          "oversized ordinary success differs from exact trace");

  Fixture observed;
  const Fixture observed_before = observed;
  call_trace(observed, observed.workspace_full(), observed.qout_full(), observed.kvout_full(),
             observed.trace_full());
  require(observed.readonly_equal(observed_before) && observed.tails_intact(),
          "oversized trace success changed read-only material or tails");
  require(std::equal(q_bits.begin(), q_bits.end(), observed.q_out.begin()) &&
              std::equal(kv_bits.begin(), kv_bits.end(), observed.kv_out.begin()) &&
              std::equal(trace_qa.begin(), trace_qa.end(), observed.t_qa_bf16.begin()) &&
              std::equal(trace_qr.begin(), trace_qr.end(), observed.t_qr_bf16.begin()) &&
              std::equal(trace_v.begin(), trace_v.end(), observed.t_kv_projected_bf16.begin()),
          "oversized trace success differs from exact capacities");
}

void readonly_sharing_and_adjacency_are_legal() {
  Fixture reference;
  call_exact_ordinary(reference);

  Fixture f;
  const Fixture before = f;
  auto params = f.params();
  params.kv_norm_weight = params.q_norm_weight;
  params.wkv.w_codes = params.wq_a.w_codes;
  params.wkv.scale_b = params.wq_a.scale_b;
  Fixture duplicate;
  duplicate.kv_norm_weight = duplicate.q_norm_weight;
  duplicate.wkv_codes = duplicate.wq_a_codes;
  duplicate.wkv_scales = duplicate.wq_a_scales;
  call_exact_ordinary(duplicate);
  call_ordinary(f, f.workspace(), f.qout(), f.kvout(), params);
  require(f.readonly_equal(before), "shared read-only payloads were modified");
  require(f.tails_intact(), "shared read-only success changed a tail");
  require(prefix_equal(f.q_out, duplicate.q_out, f.qcount) &&
              prefix_equal(f.kv_out, duplicate.kv_out, f.l),
          "shared read-only payloads changed the result");

  Fixture adjacent;
  const Fixture adjacent_before = adjacent;
  std::vector<std::uint16_t> arena(adjacent.d + adjacent.qcount, 0xA5A5u);
  std::copy(adjacent.input.begin(), adjacent.input.end(), arena.begin());
  auto input = std::span<const std::uint16_t>(arena.data(), adjacent.d);
  auto qout = std::span<std::uint16_t>(arena.data() + adjacent.d, adjacent.qcount);
  detail::attention_projection_for_shape(input, adjacent.params(), adjacent.workspace(), qout,
                                         adjacent.kvout(), adjacent.shape());
  require(std::equal(adjacent.input.begin(), adjacent.input.end(), arena.begin()),
          "adjacent input was modified");
  require(std::equal(qout.begin(), qout.end(), reference.q_out.begin()),
          "adjacent input/output changed the result");
  require(adjacent.readonly_equal(adjacent_before) && adjacent.tails_intact(),
          "input/output adjacency changed fixture storage");

  Fixture tails;
  std::vector<std::uint16_t> tail_arena(tails.qcount + tails.r, 0x3F80u);
  auto tail_params = tails.params();
  tail_params.q_norm_weight = std::span<const std::uint16_t>(tail_arena).subspan(tails.qcount);
  detail::attention_projection_for_shape(tails.input, tail_params, tails.workspace(),
                                         tail_arena, tails.kvout(), tails.shape());
  require(std::all_of(tail_arena.begin() + static_cast<std::ptrdiff_t>(tails.qcount),
                      tail_arena.end(), [](auto value) { return value == 0x3F80u; }),
          "formal tail/read-only sharing modified a read-only tail");

  // All 15 effective workspace prefixes packed adjacently in three arenas.
  Fixture packed;
  const Fixture packed_before = packed;
  std::vector<std::uint8_t> byte_arena(packed.d + packed.d / 32 + packed.r + packed.r / 32 +
                                           packed.d + packed.d / 32,
                                       0xA5u);
  std::vector<std::uint32_t> word_arena(2 * packed.r + 2 * packed.l, 0xA5A5A5A5u);
  std::vector<std::uint16_t> half_arena(2 * packed.r + 2 * packed.l + packed.qcount, 0xA5A5u);
  auto work = packed.workspace();
  std::size_t byte_at = 0, word_at = 0, half_at = 0;
  const auto take_bytes = [&](std::size_t size) {
    auto result = std::span<std::uint8_t>(byte_arena.data() + byte_at, size);
    byte_at += size;
    return result;
  };
  const auto take_words = [&](std::size_t size) {
    auto result = std::span<std::uint32_t>(word_arena.data() + word_at, size);
    word_at += size;
    return result;
  };
  const auto take_halves = [&](std::size_t size) {
    auto result = std::span<std::uint16_t>(half_arena.data() + half_at, size);
    half_at += size;
    return result;
  };
  work.q_a_linear = {take_bytes(packed.d), take_bytes(packed.d / 32)};
  work.q_b_linear = {take_bytes(packed.r), take_bytes(packed.r / 32)};
  work.kv_linear = {take_bytes(packed.d), take_bytes(packed.d / 32)};
  work.q_norm = {take_words(packed.r), take_words(packed.r)};
  work.kv_norm = {take_words(packed.l), take_words(packed.l)};
  work.q_a_bf16 = take_halves(packed.r);
  work.qr_bf16 = take_halves(packed.r);
  work.kv_projected_bf16 = take_halves(packed.l);
  work.q_bf16 = take_halves(packed.qcount);
  work.kv_bf16 = take_halves(packed.l);
  require(byte_at == byte_arena.size() && word_at == word_arena.size() &&
              half_at == half_arena.size(),
          "packed arena accounting mismatch");
  work.q_a_linear.input_codes = {byte_arena.data(), packed.d + packed.d / 32};
  call_ordinary(packed, work, packed.qout(), packed.kvout());
  require(prefix_equal(packed.q_out, reference.q_out, packed.qcount) &&
              prefix_equal(packed.kv_out, reference.kv_out, packed.l),
          "packed adjacent workspace changed the result");
  require(packed.readonly_equal(packed_before) && packed.tails_intact(),
          "packed adjacent workspace success changed read-only material or tails");
}

struct PoisonRegion {
  void* pointer;
  std::size_t bytes;
};

class PoisonGuard {
 public:
  explicit PoisonGuard(std::span<const PoisonRegion> regions) : regions_(regions) {
    for (const auto& region : regions_) poison_region(region, true);
  }
  PoisonGuard(const PoisonGuard&) = delete;
  PoisonGuard& operator=(const PoisonGuard&) = delete;
  ~PoisonGuard() {
    for (const auto& region : regions_) poison_region(region, false);
  }

 private:
  static void poison_region(const PoisonRegion& region, bool enable) {
#if defined(__SANITIZE_ADDRESS__)
    if (enable) {
      ASAN_POISON_MEMORY_REGION(region.pointer, region.bytes);
    } else {
      ASAN_UNPOISON_MEMORY_REGION(region.pointer, region.bytes);
    }
#else
    (void)region;
    (void)enable;
#endif
  }

  std::span<const PoisonRegion> regions_;
};

void poisoned_payload_precheck_probe() {
  // Every external read is poisoned while late metadata or capacity errors are
  // supplied. The entry must reject before content is inspected; a read would
  // turn the whole contract suite into an ASan failure.
  for (const bool observed : {false, true}) {
    Fixture f;
    const std::array<PoisonRegion, 9> regions = {{
        {f.input.data(), f.input.size() * sizeof(std::uint16_t)},
        {f.wq_a_codes.data(), f.wq_a_codes.size()},
        {f.wq_a_scales.data(), f.wq_a_scales.size()},
        {f.q_norm_weight.data(), f.q_norm_weight.size() * sizeof(std::uint16_t)},
        {f.wq_b_codes.data(), f.wq_b_codes.size()},
        {f.wq_b_scales.data(), f.wq_b_scales.size()},
        {f.wkv_codes.data(), f.wkv_codes.size()},
        {f.wkv_scales.data(), f.wkv_scales.size()},
        {f.kv_norm_weight.data(), f.kv_norm_weight.size() * sizeof(std::uint16_t)},
    }};
    PoisonGuard poison(regions);

    auto params = f.params();
    params.kv_norm_weight = params.kv_norm_weight.first(params.kv_norm_weight.size() - 1);
    if (observed) {
      rejects([&] { call_trace(f, f.workspace(), f.qout(), f.kvout(), f.trace(), params); });
      auto trace = f.trace();
      trace.kv_projected_bf16 = trace.kv_projected_bf16.first(trace.kv_projected_bf16.size() - 1);
      rejects([&] {
        call_trace(f, f.workspace(), f.qout(), f.kvout(), trace, f.params());
      });
    } else {
      rejects([&] { call_ordinary(f, f.workspace(), f.qout(), f.kvout(), params); });
      rejects([&] {
        call_ordinary(f, f.workspace(), f.qout().first(f.qcount - 1), f.kvout(),
                      f.params());
      });
    }
  }
}

void allocation_counter_positive_control_and_success() {  for (bool aligned : {false, true}) {
    bool detected = false;
    try {
      without_allocations([&] {
        if (aligned) {
          void* (*volatile allocate)(std::size_t, std::align_val_t) = &::operator new;
          void (*volatile release)(void*, std::align_val_t) noexcept = &::operator delete;
          void* pointer = allocate(16, std::align_val_t{64});
          release(pointer, std::align_val_t{64});
        } else {
          void* (*volatile allocate)(std::size_t) = &::operator new;
          void (*volatile release)(void*) noexcept = &::operator delete;
          void* pointer = allocate(16);
          release(pointer);
        }
      });
    } catch (const std::runtime_error&) {
      detected = true;
    }
    require(detected, "allocation counter positive control failed");
  }
  Fixture ordinary;
  without_allocations([&] { call_exact_ordinary(ordinary); });
  Fixture observed;
  without_allocations([&] { call_exact_trace(observed); });
  require(ordinary.tails_intact() && observed.tails_intact(),
          "allocation-free success changed a tail");
  require(prefix_equal(ordinary.q_out, observed.q_out, ordinary.qcount) &&
              prefix_equal(ordinary.kv_out, observed.kv_out, ordinary.l),
          "allocation-free ordinary and trace differ");
}

void ordinary_and_trace_preserve_mxcsr_all_outcomes() {
  constexpr std::array<unsigned, 4> round = {0u, 0x2000u, 0x4000u, 0x6000u};
  constexpr std::array<unsigned, 4> flush = {0u, 0x0040u, 0x8000u, 0x8040u};
  constexpr std::array<unsigned, 2> sticky = {0u, 0x3Fu};
  const CsrGuard guard;
  const unsigned saved = guard.saved();
  std::vector<std::uint16_t> baseline_q, baseline_kv, baseline_qa, baseline_qr, baseline_v;
  {
    Fixture baseline;
    _mm_setcsr((saved & ~0xE07Fu) | 0x1F80u);
    call_exact_trace(baseline);
    baseline_q.assign(baseline.q_out.begin(), baseline.q_out.begin() + baseline.qcount);
    baseline_kv.assign(baseline.kv_out.begin(), baseline.kv_out.begin() + baseline.l);
    baseline_qa.assign(baseline.t_qa_bf16.begin(), baseline.t_qa_bf16.begin() + baseline.r);
    baseline_qr.assign(baseline.t_qr_bf16.begin(), baseline.t_qr_bf16.begin() + baseline.r);
    baseline_v.assign(baseline.t_kv_projected_bf16.begin(),
                      baseline.t_kv_projected_bf16.begin() + baseline.l);
  }
  for (const unsigned r : round) {
    for (const unsigned fz : flush) {
      for (const unsigned st : sticky) {
        const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | r | fz | st;
        for (const bool observed : {false, true}) {
          Fixture success;
          _mm_setcsr(setting);
          if (observed) {
            call_trace(success, success.workspace(), success.qout(), success.kvout(),
                       success.trace());
          } else {
            call_exact_ordinary(success);
          }
          require(_mm_getcsr() == setting, "ATTENTION success changed MXCSR");
          require(prefix_equal(baseline_q, success.q_out, success.qcount) &&
                      prefix_equal(baseline_kv, success.kv_out, success.l),
                  "ATTENTION result depends on MXCSR");
          if (observed) {
            require(prefix_equal(baseline_qa, success.t_qa_bf16, success.r) &&
                        prefix_equal(baseline_qr, success.t_qr_bf16, success.r) &&
                        prefix_equal(baseline_v, success.t_kv_projected_bf16, success.l),
                    "ATTENTION trace depends on MXCSR");
          }
          require(success.tails_intact(), "ATTENTION success changed tails under MXCSR");

          Fixture external;
          const Fixture external_before = external;
          _mm_setcsr(setting);
          rejects([&] {
            auto params = external.params();
            params.q_norm_weight = params.q_norm_weight.first(external.r - 1);
            if (observed) {
              call_trace(external, external.workspace(), external.qout(), external.kvout(),
                         external.trace(), params);
            } else {
              call_ordinary(external, external.workspace(), external.qout(), external.kvout(),
                            params);
            }
          });
          require(_mm_getcsr() == setting, "ATTENTION external rejection changed MXCSR");
          require(external.full_equal(external_before) && external.tails_intact(),
                  "ATTENTION external rejection changed storage under MXCSR");

          for (auto mutate : {&Fixture::make_q_a_overflow, &Fixture::make_qr_overflow,
                              &Fixture::make_v_overflow}) {
            Fixture runtime;
            (runtime.*mutate)();
            const Fixture runtime_before = runtime;
            _mm_setcsr(setting);
            rejects([&] {
              if (observed) call_exact_trace(runtime);
              else call_exact_ordinary(runtime);
            });
            const unsigned after = _mm_getcsr();
            require(after == setting, "ATTENTION runtime failure changed MXCSR");
            require(runtime.readonly_equal(runtime_before) &&
                        runtime.formal_equal(runtime_before) && runtime.tails_intact(),
                    "ATTENTION runtime failure changed protected storage under MXCSR");
          }
          for (auto mutate : {&Fixture::make_final_q_inf, &Fixture::make_final_q_nan,
                              &Fixture::make_final_kv_inf}) {
            Fixture special;
            (special.*mutate)();
            const Fixture before = special;
            _mm_setcsr(setting);
            if (observed) call_exact_trace(special);
            else call_exact_ordinary(special);
            const unsigned after = _mm_getcsr();
            require(after == setting, "ATTENTION special result changed MXCSR");
            require(special.readonly_equal(before) && special.tails_intact(),
                    "ATTENTION special result changed protected storage");
            if (mutate == &Fixture::make_final_q_inf) {
              require(prefix_all(special.q_out, special.qcount, is_inf), "expected final Q Inf");
            } else if (mutate == &Fixture::make_final_q_nan) {
              require(prefix_all(special.q_out, special.qcount, is_nan), "expected final Q NaN");
            } else {
              require(std::any_of(special.kv_out.begin(), special.kv_out.begin() + special.l,
                                  is_inf), "expected final KV Inf");
            }
          }
        }
      }
    }
  }
  _mm_setcsr(saved);
  require(_mm_getcsr() == saved, "ATTENTION environment suite did not restore MXCSR");
}

void run_contract() {
  const auto run = [](std::string_view name, auto call) {
    try {
      call();
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(name) + ": " + error.what());
    }
  };
  run("late union", late_union_rejections_are_atomic);
  run("scratch pairs", all_scratch_prefix_pairs_reject);
  run("readonly separation", readonly_and_scratch_separation_rejects);
  run("formal spans", full_formal_and_trace_spans_are_separated);
  run("formal read-only", formal_readonly_aliases_reject);
  run("cross q/kv", cross_q_kv_aliases_reject);
  run("capacities", incomplete_capacities_reject);
  run("shape", shape_helper_rejects_invalid_and_overflow);
  run("runtime boundaries", runtime_failures_leave_formal_storage_unchanged);
  run("final classes", final_inf_nan_results_are_successes);
  run("exact/oversized", exact_and_oversized_success_are_identical);
  run("readonly sharing", readonly_sharing_and_adjacency_are_legal);
  run("poisoned precheck", poisoned_payload_precheck_probe);
  run("allocation", allocation_counter_positive_control_and_success);
}
}  // namespace

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }
void* operator new(std::size_t size, std::align_val_t alignment) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  void* pointer = nullptr;
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), size == 0 ? 1 : size) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
  return ::operator new(size, alignment);
}
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }

int main(int argc, char** argv) {
  std::string_view suite;
  if (argc == 3 && std::string_view(argv[1]) == "--suite") suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite="))
    suite = std::string_view(argv[1]).substr(8);
  else {
    std::cerr << "usage: attention_projection_contract --suite {contract|environment}\n";
    return 2;
  }
  try {
    if (suite == "contract") run_contract();
    else if (suite == "environment") ordinary_and_trace_preserve_mxcsr_all_outcomes();
    else return 2;
    std::cout << "P0038 ATTENTION " << suite << " suite passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P0038 ATTENTION " << suite << " suite: " << error.what() << '\n';
    return 1;
  }
}
