// P0052 compressed-attention metadata, storage, failure, range, resource and
// environment contract suite. The private 32/32/2/64 and 32/32/2/96 shapes
// perform real arithmetic; the public model shape is covered by the consumer.

#include "df/attn/compressed_attention.h"
#include "compressed_attention_detail.h"
#include "compressed_attention_fixture.h"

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
using compressed_attention_test::Fixture;
using compressed_attention_test::Shape;
using compressed_attention_test::kFill16;
using Trace = detail::CompressedAttentionTrace;
using DetailShape = detail::CompressedAttentionShape;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0052 contract: " << name << '\n' << std::flush;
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
    throw std::runtime_error(std::string("expected certification runtime_error: ") +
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
          "successful compressed attention allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned previous = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
    require(_mm_getcsr() == setting,
            "compressed attention changed the floating-point environment");
  } catch (...) {
    require(_mm_getcsr() == setting,
            "compressed attention changed the environment on failure");
    _mm_setcsr(previous);
    throw;
  }
  _mm_setcsr(previous);
}

struct Parts {
  std::span<const std::uint16_t> input;
  attn::CompressedAttentionHistory history;
  attn::CompressedAttentionParams params;
  attn::CompressedAttentionWorkspace work;
  std::span<std::uint16_t> hidden;
  std::span<std::uint16_t> current;
  Trace trace;
  DetailShape shape;
  std::uint32_t position = 0;
};

Parts make_parts(Fixture& fixture) {
  Parts parts;
  parts.input = fixture.input_span();
  parts.history = fixture.history();
  parts.params = fixture.params();
  parts.work = fixture.workspace();
  parts.hidden = fixture.hidden_prefix();
  parts.current = fixture.current_prefix();
  parts.trace = fixture.template trace<Trace>();
  parts.shape = fixture.template shape_value<DetailShape>();
  parts.position = fixture.position;
  return parts;
}

void invoke(Parts& parts, bool observed, unsigned budget = 12288) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before, "one compressed-attention call changed MXCSR");
  };
  try {
    detail::evaluate_compressed_attention(
        parts.input, parts.position, parts.history, parts.params, parts.work,
        parts.hidden, parts.current, observed ? &parts.trace : nullptr,
        parts.shape, budget);
    unchanged();
  } catch (...) {
    unchanged();
    throw;
  }
}

void success_contract() {
  for (const bool observed : {false, true}) {
    Fixture fixture;
    fixture.reset_destinations();
    const Fixture before = fixture;
    Parts parts = make_parts(fixture);
    invoke(parts, observed);
    require(fixture.readonly_equal(before),
            "success changed read-only materials");
    require(fixture.output_equal(before) == false,
            "success did not write both formal outputs");
    require(fixture.tails_intact(), "success changed a protected tail");
    require(std::none_of(fixture.hidden_prefix().begin(),
                         fixture.hidden_prefix().end(),
                         [](std::uint16_t value) { return value == kFill16; }),
            "success did not write the complete hidden prefix");
    require(std::none_of(fixture.current_prefix().begin(),
                         fixture.current_prefix().end(),
                         [](std::uint16_t value) { return value == kFill16; }),
            "success did not write the complete current KV prefix");
    if (observed) {
      require(fixture.trace_equal(before) == false,
              "trace did not write every observation");
      require(parts.trace.selected.size() == fixture.selected_rows,
              "trace selected length is wrong");
      require(parts.trace.indices.size() == fixture.slots,
              "trace indices length is wrong");
      require(parts.trace.candidates_bf16.size() ==
                  fixture.candidate_rows * fixture.head_dim,
              "trace candidate length is wrong");
      for (std::size_t index = 0; index < fixture.selected_rows; ++index) {
        const std::int32_t slot = parts.trace.selected[index];
        require(slot >= 0 &&
                    static_cast<std::size_t>(slot) < fixture.compressed_rows,
                "trace selected slot is out of range");
        require(parts.trace.indices[fixture.slots - fixture.selected_rows + index] ==
                    static_cast<std::int32_t>(fixture.source_rows + index),
                "compact source offset was not preserved");
      }
    }
  }

  // The 96-wide shape exercises a non-rotary prefix and wider head/index groups.
  Fixture wide(32, 32, 2, 96, 2, 32, 2, 96, 3);
  wide.reset_destinations();
  Parts wide_parts = make_parts(wide);
  invoke(wide_parts, true);
  require(wide.tails_intact() && wide_parts.trace.qr_bf16.size() == 32,
          "wide private shape failed");

  // Empty compressed history still validates every parameter and computes the
  // local-only attention branch.
  Fixture empty(32, 32, 2, 64, 2, 32, 2, 64, 0);
  empty.reset_destinations();
  Parts empty_parts = make_parts(empty);
  invoke(empty_parts, true);
  require(empty_parts.trace.selected.empty(), "empty history selected slots");
  require(empty_parts.trace.indices.size() == 1 &&
              empty_parts.trace.indices[0] == 0,
          "empty history local slot is wrong");

  // A complete group is visible in the same call, and the window boundary
  // keeps the compact branch after the full local block.
  Fixture odd(32, 32, 2, 64, 2, 32, 2, 64, 1);
  odd.reset_destinations();
  Parts odd_parts = make_parts(odd);
  invoke(odd_parts, true);
  require(odd_parts.trace.selected.size() == 1 &&
              odd_parts.trace.selected[0] == 0,
          "pending/complete group visibility is wrong");
  require(odd_parts.trace.indices.size() == attn::kCompressedAttentionWindow + 1,
          "window plus compressed slots size is wrong");

  Fixture boundary(32, 32, 2, 64, 2, 32, 2, 64, 128);
  boundary.reset_destinations();
  Parts boundary_parts = make_parts(boundary);
  invoke(boundary_parts, true);
  require(boundary_parts.trace.indices.size() ==
              attn::kCompressedAttentionWindow + boundary.selected_rows,
          "full-window slot count is wrong");

  // More visible groups than top-k: selection truncates to the fixed budget.
  Fixture over(32, 32, 2, 64, 2, 32, 2, 64, 1025);
  over.reset_destinations();
  require(over.compressed_rows > attn::kCompressedAttentionTopk,
          "over-top-k fixture is too small");
  Parts over_parts = make_parts(over);
  invoke(over_parts, true);
  require(over_parts.trace.selected.size() == attn::kCompressedAttentionTopk,
          "over-top-k selection was not truncated");
}

template <class Mutate>
void metadata_rejected(Mutate mutate) {
  Fixture fixture;
  fixture.reset_destinations();
  const Fixture before = fixture;
  Parts parts = make_parts(fixture);
  mutate(parts);
  rejects_invalid([&] { invoke(parts, false); });
  require(fixture.full_equal(before),
          "metadata rejection changed caller storage");
}

void metadata_contract() {
  metadata_rejected([](Parts& p) { p.input = p.input.first(p.input.size() - 1); });
  metadata_rejected([](Parts& p) { p.history.swa_bf16 = p.history.swa_bf16.first(p.history.swa_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.history.main_packed = p.history.main_packed.first(p.history.main_packed.size() - 1); });
  metadata_rejected([](Parts& p) { p.history.main_scales = p.history.main_scales.first(p.history.main_scales.size() - 1); });
  metadata_rejected([](Parts& p) { p.history.index.packed = p.history.index.packed.first(p.history.index.packed.size() - 1); });
  metadata_rejected([](Parts& p) { p.history.index.scales = p.history.index.scales.first(p.history.index.scales.size() - 1); });
  metadata_rejected([](Parts& p) { p.params.sink = p.params.sink.first(p.params.sink.size() - 1); });
  metadata_rejected([](Parts& p) { p.params.projection.q_norm_weight = p.params.projection.q_norm_weight.first(p.params.projection.q_norm_weight.size() - 1); });
  metadata_rejected([](Parts& p) { p.params.projection.kv_norm_weight = p.params.projection.kv_norm_weight.first(p.params.projection.kv_norm_weight.size() - 1); });
  metadata_rejected([](Parts& p) { p.params.projection.wq_a.n -= 32; });
  metadata_rejected([](Parts& p) { p.params.projection.wq_b.k -= 32; });
  metadata_rejected([](Parts& p) { p.params.projection.wkv.n -= 32; });
  metadata_rejected([](Parts& p) { p.params.indexer.wq_b.n -= 32; });
  metadata_rejected([](Parts& p) { p.params.output_projection.wo_a.g -= 1; });
  metadata_rejected([](Parts& p) { p.params.output_projection.wo_b.k -= 32; });
  metadata_rejected([](Parts& p) { p.shape.heads += 1; });
  metadata_rejected([](Parts& p) { p.shape.index_head_dim = 0; });

  metadata_rejected([](Parts& p) { p.work.qr_bf16 = p.work.qr_bf16.first(p.work.qr_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.projected_q_bf16 = p.work.projected_q_bf16.first(p.work.projected_q_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.projected_kv_bf16 = p.work.projected_kv_bf16.first(p.work.projected_kv_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.forward_rope.rotated_bits = p.work.forward_rope.rotated_bits.first(p.work.forward_rope.rotated_bits.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.inverse_rope.rotated_bits = p.work.inverse_rope.rotated_bits.first(p.work.inverse_rope.rotated_bits.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.rotated_q_bf16 = p.work.rotated_q_bf16.first(p.work.rotated_q_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.rotated_kv_bf16 = p.work.rotated_kv_bf16.first(p.work.rotated_kv_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.kv_codes = p.work.kv_codes.first(p.work.kv_codes.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.kv_scales = p.work.kv_scales.first(p.work.kv_scales.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.current_kv_bf16 = p.work.current_kv_bf16.first(p.work.current_kv_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.indexer.score_bf16 = p.work.indexer.score_bf16.first(p.work.indexer.score_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.selected = p.work.selected.first(p.work.selected.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.candidates_bf16 = p.work.candidates_bf16.first(p.work.candidates_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.indices = p.work.indices.first(p.work.indices.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.attention.score_bits = p.work.attention.score_bits.first(p.work.attention.score_bits.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.attention_bf16 = p.work.attention_bf16.first(p.work.attention_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.inverse_bf16 = p.work.inverse_bf16.first(p.work.inverse_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.output_projection.wo_a_bf16 = p.work.output_projection.wo_a_bf16.first(p.work.output_projection.wo_a_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.work.hidden_bf16 = p.work.hidden_bf16.first(p.work.hidden_bf16.size() - 1); });
  metadata_rejected([](Parts& p) { p.hidden = p.hidden.first(p.hidden.size() - 1); });
  metadata_rejected([](Parts& p) { p.current = p.current.first(p.current.size() - 1); });

  {
    Fixture fixture;
    fixture.reset_destinations();
    const Fixture before = fixture;
    Parts parts = make_parts(fixture);
    parts.trace.qr_bf16 = parts.trace.qr_bf16.first(parts.trace.qr_bf16.size() - 1);
    rejects_invalid([&] { invoke(parts, true); });
    require(fixture.full_equal(before),
            "trace capacity rejection changed caller storage");
  }

  // Late metadata checks must reject before reading payload or writing output.
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  void* guarded = ::mmap(nullptr, static_cast<std::size_t>(page) * 2,
                         PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  try {
    Fixture fixture;
    fixture.reset_destinations();
    const Fixture before = fixture;
    Parts parts = make_parts(fixture);
    parts.input = {static_cast<const std::uint16_t*>(guarded),
                   fixture.dim};
    parts.params.projection.q_norm_weight =
        parts.params.projection.q_norm_weight.first(
            parts.params.projection.q_norm_weight.size() - 1);
    rejects_invalid([&] { invoke(parts, false); });
    require(fixture.full_equal(before),
            "preflight did not reject before reading payload");
  } catch (...) {
    ::munmap(guarded, static_cast<std::size_t>(page) * 2);
    throw;
  }
  require(::munmap(guarded, static_cast<std::size_t>(page) * 2) == 0,
          "guarded munmap failed");
}

void content_contract() {
  const auto check = [](std::string_view name, bool observed,
                        auto mutate) {
    Fixture fixture;
    fixture.reset_destinations();
    mutate(fixture);
    const Fixture before = fixture;
    Parts parts = make_parts(fixture);
    rejects_invalid([&] { invoke(parts, observed); });
    require(fixture.full_equal(before),
            std::string(name) + " rejection changed caller storage");
  };

  check("input", false,
        [](Fixture& f) { f.input[0] = 0x7F80u; });
  check("history", true,
        [](Fixture& f) { f.swa[0] = 0x7F80u; });
  check("main scale", false,
        [](Fixture& f) { f.main_scales[0] = 0; });
  check("index reconstruction", false,
        [](Fixture& f) { f.index_scales[0] = 0xFFu; });
  check("sink", false,
        [](Fixture& f) { f.sink[0] = 0x7F800000u; });
  check("FP8 weight", false,
        [](Fixture& f) { f.wq_a_codes[0] = 0x7Fu; });
  check("index weight", true,
        [](Fixture& f) { f.index_weights_proj[0] = 0x7F80u; });
}

void alias_contract() {
  Fixture fixture;
  fixture.reset_destinations();
  const Fixture before = fixture;
  std::vector<std::uint64_t> cross(4096, 0);
  const auto cross_before = cross;

  {
    Parts parts = make_parts(fixture);
    parts.work.qr_bf16 = {
        reinterpret_cast<std::uint16_t*>(cross.data()), fixture.q_rank};
    parts.work.selected = {
        reinterpret_cast<std::int32_t*>(cross.data()), fixture.selected_rows};
    rejects_invalid([&] { invoke(parts, true); });
    require(cross == cross_before, "work/work cross-type alias wrote storage");
  }
  {
    Parts parts = make_parts(fixture);
    parts.work.qr_bf16 = {
        reinterpret_cast<std::uint16_t*>(cross.data()), fixture.q_rank};
    parts.work.indices = {
        reinterpret_cast<std::int32_t*>(cross.data()), fixture.slots};
    rejects_invalid([&] { invoke(parts, false); });
    require(cross == cross_before, "work/work cross-type alias wrote storage");
  }
  {
    Parts parts = make_parts(fixture);
    parts.work.qr_bf16 = {
        const_cast<std::uint16_t*>(fixture.input.data()), fixture.dim};
    rejects_invalid([&] { invoke(parts, false); });
  }
  {
    Parts parts = make_parts(fixture);
    parts.work.hidden_bf16 = fixture.hidden_prefix();
    rejects_invalid([&] { invoke(parts, false); });
  }
  {
    Parts parts = make_parts(fixture);
    parts.hidden = parts.current;
    rejects_invalid([&] { invoke(parts, false); });
  }
  {
    Parts parts = make_parts(fixture);
    parts.hidden = {
        const_cast<std::uint16_t*>(fixture.input.data()), fixture.dim};
    rejects_invalid([&] { invoke(parts, false); });
  }
  {
    Parts parts = make_parts(fixture);
    parts.trace.qr_bf16 = parts.work.qr_bf16;
    rejects_invalid([&] { invoke(parts, true); });
  }
  {
    Parts parts = make_parts(fixture);
    parts.trace.projected_q_bf16 = parts.work.projected_q_bf16;
    rejects_invalid([&] { invoke(parts, true); });
  }
  {
    Parts parts = make_parts(fixture);
    parts.trace.qr_bf16 = parts.hidden;
    rejects_invalid([&] { invoke(parts, true); });
  }
  {
    Parts parts = make_parts(fixture);
    parts.trace.qr_bf16 = parts.trace.projected_q_bf16;
    rejects_invalid([&] { invoke(parts, true); });
  }
  require(fixture.full_equal(before), "alias rejection changed caller storage");

  // Shared read-only descriptors are legal.
  {
    Fixture shared;
    shared.reset_destinations();
    std::vector<std::uint16_t> read16(
        std::max(shared.local_rows * shared.head_dim, shared.dim), 0);
    for (std::size_t index = 0; index < read16.size(); ++index)
      read16[index] =
          compressed_attention_test::kInputAnchors[
              index % compressed_attention_test::kInputAnchors.size()];
    const auto read_before = read16;
    Parts parts = make_parts(shared);
    parts.input = {read16.data(), shared.dim};
    parts.history.swa_bf16 = {read16.data(),
                              shared.local_rows * shared.head_dim};
    invoke(parts, true);
    require(read16 == read_before, "shared read-only descriptors were changed");
  }

  // Exactly adjacent workspace/output spans remain disjoint and succeed.
  {
    Fixture adjacent;
    adjacent.reset_destinations();
    Parts parts = make_parts(adjacent);
    std::vector<std::uint16_t> q_shared(
        adjacent.q_rank + adjacent.qcount, kFill16);
    parts.work.qr_bf16 = {q_shared.data(), adjacent.q_rank};
    parts.work.projected_q_bf16 = {q_shared.data() + adjacent.q_rank,
                                   adjacent.qcount};
    require(parts.work.projected_q_bf16.data() ==
                parts.work.qr_bf16.data() + parts.work.qr_bf16.size(),
            "workspace spans are not exactly adjacent");
    invoke(parts, true);
    require(adjacent.tails_intact(),
            "adjacent workspace spans changed a tail");
  }
  {
    Fixture adjacent;
    adjacent.reset_destinations();
    Parts parts = make_parts(adjacent);
    std::vector<std::uint16_t> output_shared(
        2 * adjacent.dim + adjacent.head_dim, kFill16);
    parts.work.hidden_bf16 = {output_shared.data(), adjacent.dim};
    parts.hidden = {output_shared.data() + adjacent.dim, adjacent.dim};
    parts.current = {output_shared.data() + adjacent.dim + adjacent.dim,
                     adjacent.head_dim};
    require(parts.hidden.data() ==
                parts.work.hidden_bf16.data() + parts.work.hidden_bf16.size(),
            "workspace/formal spans are not exactly adjacent");
    invoke(parts, false);
  }

  // An inactive indexer tail may host another legal workspace role.
  {
    Fixture empty(32, 32, 2, 64, 2, 32, 2, 64, 0);
    empty.reset_destinations();
    Parts parts = make_parts(empty);
    require(parts.work.indexer.score_bf16.empty(),
            "empty history indexer score is not empty");
    parts.work.indexer.score_bf16 =
        std::span<std::uint16_t>(parts.work.indexer.k_row_bf16.data(),
                                 parts.work.indexer.k_row_bf16.size());
    invoke(parts, true);
    require(empty.tails_intact(), "reused inactive tail changed a tail");
  }
}

void runtime_contract() {
  for (const bool observed : {false, true}) {
    Fixture fixture;
    fixture.reset_destinations();
    std::fill(fixture.input.begin(), fixture.input.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(fixture.q_norm_weight.begin(), fixture.q_norm_weight.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(fixture.kv_norm_weight.begin(), fixture.kv_norm_weight.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(fixture.wq_a_codes.begin(), fixture.wq_a_codes.end(),
              std::uint8_t{0x7E});
    std::fill(fixture.wq_a_scales.begin(), fixture.wq_a_scales.end(),
              std::uint8_t{0xFE});
    std::fill(fixture.wkv_codes.begin(), fixture.wkv_codes.end(),
              std::uint8_t{0x7E});
    std::fill(fixture.wkv_scales.begin(), fixture.wkv_scales.end(),
              std::uint8_t{0xFE});
    const Fixture before = fixture;
    Parts parts = make_parts(fixture);
    rejects_invalid([&] { invoke(parts, observed); });
    require(fixture.readonly_equal(before) && fixture.output_equal(before) &&
                fixture.trace_equal(before) && fixture.tails_intact(),
            "runtime failure changed protected storage");
    require(!fixture.workspace_equal(before),
            "runtime failure did not evaluate the workspace");
  }
}

void range_contract() {
  rejects_invalid([&] {
    detail::check_compressed_attention_range(
        std::numeric_limits<std::uintptr_t>::max() - 1, 2, 1);
  });
  rejects_invalid([&] {
    detail::check_compressed_attention_range(
        std::numeric_limits<std::uintptr_t>::max() / 2,
        std::numeric_limits<std::size_t>::max() / 2, 4);
  });
}

void allocation_positive_controls() {
  const auto control = [](auto allocate, auto release, std::string_view name) {
    bool allocated = false;
    try {
      without_allocations([&] {
        void* pointer = allocate();
        release(pointer);
      });
    } catch (const std::runtime_error&) {
      allocated = true;
    }
    require(allocated, std::string(name) + " positive control failed");
  };
  control([] { return ::operator new(32); },
          [](void* p) { ::operator delete(p); }, "ordinary allocation");
  control([] { return ::operator new[](32); },
          [](void* p) { ::operator delete[](p); }, "array allocation");
  control([] { return ::operator new(64, std::align_val_t{64}); },
          [](void* p) { ::operator delete(p, std::align_val_t{64}); },
          "aligned allocation");
  control([] { return ::operator new[](96, std::align_val_t{64}); },
          [](void* p) { ::operator delete[](p, std::align_val_t{64}); },
          "aligned array allocation");
}

void* stack_probe(void* argument) {
  auto* result = static_cast<std::string*>(argument);
  try {
    Fixture fixture;
    fixture.reset_destinations();
    Parts ordinary = make_parts(fixture);
    invoke(ordinary, false);
    Fixture traced_fixture;
    traced_fixture.reset_destinations();
    Parts traced = make_parts(traced_fixture);
    invoke(traced, true);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  allocation_positive_controls();

  for (const bool observed : {false, true}) {
    Fixture fixture;
    fixture.reset_destinations();
    Parts parts = make_parts(fixture);
    without_allocations([&] { invoke(parts, observed); });
  }
  {
    Fixture empty(32, 32, 2, 64, 2, 32, 2, 64, 0);
    empty.reset_destinations();
    Parts parts = make_parts(empty);
    without_allocations([&] { invoke(parts, true); });
  }
  {
    Fixture boundary(32, 32, 2, 64, 2, 32, 2, 64, 128);
    boundary.reset_destinations();
    Parts parts = make_parts(boundary);
    without_allocations([&] { invoke(parts, false); });
  }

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
  require(::pthread_join(thread, nullptr) == 0, "bounded-stack join failed");
  require(error.empty(), "bounded-stack probe: " + error);
}

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 2> kFlush = {0x0000u, 0x8040u};
  const compressed_attention_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base_mode = (saved & ~0xE07Fu) | 0x1F80u;

  Fixture base_ordinary;
  base_ordinary.reset_destinations();
  Parts base_ordinary_parts = make_parts(base_ordinary);
  with_csr(base_mode, [&] { invoke(base_ordinary_parts, false); });

  Fixture base_traced;
  base_traced.reset_destinations();
  Parts base_traced_parts = make_parts(base_traced);
  with_csr(base_mode, [&] { invoke(base_traced_parts, true); });
  require(base_ordinary.workspace_equal(base_traced) &&
              base_ordinary.output_equal(base_traced),
          "ordinary and traced baselines disagree");

  const auto prepare_runtime = [](Fixture& fixture) {
    std::fill(fixture.input.begin(), fixture.input.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(fixture.q_norm_weight.begin(), fixture.q_norm_weight.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(fixture.kv_norm_weight.begin(), fixture.kv_norm_weight.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(fixture.wq_a_codes.begin(), fixture.wq_a_codes.end(),
              std::uint8_t{0x7E});
    std::fill(fixture.wq_a_scales.begin(), fixture.wq_a_scales.end(),
              std::uint8_t{0xFE});
    std::fill(fixture.wkv_codes.begin(), fixture.wkv_codes.end(),
              std::uint8_t{0x7E});
    std::fill(fixture.wkv_scales.begin(), fixture.wkv_scales.end(),
              std::uint8_t{0xFE});
  };

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      const unsigned setting =
          (saved & ~0xE07Fu) | 0x1F80u | rounding | flush;
      std::cout << "P0052 environment: rounding=" << std::hex << rounding
                << " flush=" << flush << std::dec << '\n' << std::flush;

      Fixture ordinary;
      ordinary.reset_destinations();
      Parts ordinary_parts = make_parts(ordinary);
      with_csr(setting, [&] { invoke(ordinary_parts, false); });
      require(ordinary.full_equal(base_ordinary),
              "ordinary success depends on the floating-point environment");

      Fixture traced;
      traced.reset_destinations();
      Parts traced_parts = make_parts(traced);
      with_csr(setting, [&] { invoke(traced_parts, true); });
      require(traced.full_equal(base_traced),
              "traced success depends on the floating-point environment");
      require(ordinary.workspace_equal(traced) &&
                  ordinary.output_equal(traced),
              "ordinary and traced calls disagree under a mode");

      for (const bool observed : {false, true}) {
        Fixture reject;
        reject.reset_destinations();
        const Fixture reject_before = reject;
        Parts reject_parts = make_parts(reject);
        reject_parts.params.sink =
            reject_parts.params.sink.first(reject_parts.params.sink.size() - 1);
        with_csr(setting, [&] {
          rejects_invalid([&] { invoke(reject_parts, observed); });
        });
        require(reject.full_equal(reject_before),
                "external rejection changed storage under a mode");

        Fixture numeric;
        numeric.reset_destinations();
        prepare_runtime(numeric);
        const Fixture numeric_before = numeric;
        Parts numeric_parts = make_parts(numeric);
        with_csr(setting, [&] {
          rejects_invalid([&] { invoke(numeric_parts, observed); });
        });
        require(numeric.readonly_equal(numeric_before) &&
                    numeric.output_equal(numeric_before) &&
                    numeric.trace_equal(numeric_before) &&
                    numeric.tails_intact(),
                "runtime failure changed protected storage under a mode");
        require(!numeric.workspace_equal(numeric_before),
                "runtime failure did not evaluate the workspace");

        Fixture exhausted;
        exhausted.reset_destinations();
        const Fixture exhausted_before = exhausted;
        Parts exhausted_parts = make_parts(exhausted);
        with_csr(setting, [&] {
          rejects_runtime([&] { invoke(exhausted_parts, observed, 1); });
        });
        require(exhausted.readonly_equal(exhausted_before) &&
                    exhausted.output_equal(exhausted_before) &&
                    exhausted.trace_equal(exhausted_before) &&
                    exhausted.tails_intact(),
                "exhaustion changed protected storage under a mode");
      }
    }
  }

  {
    const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | 0x3Fu;
    Fixture sticky;
    sticky.reset_destinations();
    Parts sticky_parts = make_parts(sticky);
    with_csr(setting, [&] { invoke(sticky_parts, true); });
    require(sticky.full_equal(base_traced),
            "sticky exception flags changed a successful traced result");
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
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
    std::cerr << "compressed_attention_contract: expected --suite "
                 "{contract|environment}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment") {
    std::cerr << "compressed_attention_contract: unknown or empty suite\n";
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
      stage("alias");
      alias_contract();
      stage("runtime");
      runtime_contract();
      stage("range");
      range_contract();
      stage("resource");
      resource_contract();
    } else {
      stage("environment");
      environment_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0052 compressed attention " << suite << ": "
              << error.what() << '\n';
    return 1;
  }
  std::cout << "P0052 compressed attention " << suite << " suite passed\n";
  return 0;
}
