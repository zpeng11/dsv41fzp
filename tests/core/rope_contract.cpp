// P0040 fixed-model RoPE storage, failure, numeric-anchor and environment tests.

#include "df/core/rope.h"
#include "rope_detail.h"
#include "rope_fixture.h"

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

namespace {
namespace core = df::core;
namespace detail = df::core::detail;
using rope_test::Fixture;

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
void exhausts(Call call) {
  try {
    call();
  } catch (const std::overflow_error&) {
    throw;
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("expected certification exhaustion");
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
          "successful traced RoPE call allocated storage");
}

detail::RopeTrace forward_trace(Fixture& f) {
  return {{f.frequency.data(), f.frequency.size()}, {f.phase.data(), f.phase.size()},
          {f.cosine.data(), f.cosine.size()}, {f.sine.data(), f.sine.size()},
          {f.rotated.data(), f.rotated.size()}};
}

detail::RopeTrace inverse_trace(Fixture& f) {
  return {{f.frequency.data(), f.frequency.size()}, {f.phase.data(), f.phase.size()},
          {f.cosine.data(), f.cosine.size()}, {f.sine.data(), f.sine.size()},
          {f.rotated.data(), rope_test::kInverseRotated + rope_test::kPad}};
}

void call_forward(Fixture& f, bool observed, std::uint32_t position = 777,
                  core::RopeProfile profile = core::RopeProfile::kBase,
                  unsigned precision = 12288) {
  if (observed) {
    detail::trace_rope_qkv(position, profile, f.q_input(), f.kv_input(),
                           f.forward_workspace_full(), f.q_output_full(),
                           f.kv_output_full(), forward_trace(f), precision);
  } else {
    core::rope_qkv(position, profile, f.q_input(), f.kv_input(),
                   f.forward_workspace_full(), f.q_output_full(), f.kv_output_full());
  }
}

void call_inverse(Fixture& f, bool observed, std::uint32_t position = 777,
                  core::RopeProfile profile = core::RopeProfile::kBase,
                  unsigned precision = 12288) {
  if (observed) {
    detail::trace_rope_attention_inverse(position, profile, f.q_input(),
                                         f.inverse_workspace_full(), f.inverse_output_full(),
                                         inverse_trace(f), precision);
  } else {
    core::rope_attention_inverse(position, profile, f.q_input(),
                                 f.inverse_workspace_full(), f.inverse_output_full());
  }
}

template <class Call>
void atomic_rejection(std::string_view label, Fixture& f, Call call) {
  const Fixture before = f;
  try {
    rejects(call);
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.full_equal(before), std::string(label) + " changed caller storage");
}

void exact_lengths_capacities_and_late_inputs() {
  for (bool observed : {false, true}) {
    {
      Fixture f;
      atomic_rejection("short Q", f, [&] {
        if (observed)
          detail::trace_rope_qkv(1, core::RopeProfile::kBase, f.q_input().first(rope_test::kQCount - 1),
                                 f.kv_input(), f.forward_workspace(), f.q_output(), f.kv_output(),
                                 forward_trace(f));
        else
          core::rope_qkv(1, core::RopeProfile::kBase, f.q_input().first(rope_test::kQCount - 1),
                         f.kv_input(), f.forward_workspace(), f.q_output(), f.kv_output());
      });
    }
    {
      Fixture f;
      f.q.push_back(0u);
      atomic_rejection("long Q", f, [&] {
        if (observed) call_forward(f, true, 1); else call_forward(f, false, 1);
      });
    }
    {
      Fixture f;
      atomic_rejection("short KV", f, [&] {
        if (observed)
          detail::trace_rope_qkv(1, core::RopeProfile::kBase, f.q_input(),
                                 f.kv_input().first(rope_test::kKvCount - 1),
                                 f.forward_workspace(), f.q_output(), f.kv_output(), forward_trace(f));
        else
          core::rope_qkv(1, core::RopeProfile::kBase, f.q_input(),
                         f.kv_input().first(rope_test::kKvCount - 1),
                         f.forward_workspace(), f.q_output(), f.kv_output());
      });
    }
    {
      Fixture f;
      atomic_rejection("short workspace", f, [&] {
        core::RopeWorkspace work{{f.work.data(), rope_test::kForwardRotated - 1}};
        if (observed)
          detail::trace_rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(), work,
                                 f.q_output(), f.kv_output(), forward_trace(f));
        else
          core::rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(), work,
                         f.q_output(), f.kv_output());
      });
    }
    {
      Fixture f;
      atomic_rejection("short Q output", f, [&] {
        auto out = f.q_output().first(rope_test::kQCount - 1);
        if (observed)
          detail::trace_rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                                 f.forward_workspace(), out, f.kv_output(), forward_trace(f));
        else
          core::rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                         f.forward_workspace(), out, f.kv_output());
      });
    }
    {
      Fixture f;
      atomic_rejection("short KV output", f, [&] {
        auto out = f.kv_output().first(rope_test::kKvCount - 1);
        if (observed)
          detail::trace_rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                                 f.forward_workspace(), f.q_output(), out, forward_trace(f));
        else
          core::rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                         f.forward_workspace(), f.q_output(), out);
      });
    }
    {
      Fixture f;
      f.q.back() = 0x7F80u;
      atomic_rejection("late Q head Inf", f, [&] { call_forward(f, observed, 1); });
    }
    {
      Fixture f;
      f.q[rope_test::kQCount - core::kRopeDim - 1] = 0x7FC1u;
      atomic_rejection("late Q prefix NaN", f, [&] { call_forward(f, observed, 1); });
    }
    {
      Fixture f;
      f.kv.back() = 0x7FC1u;
      atomic_rejection("late KV NaN", f, [&] { call_forward(f, observed, 1); });
    }
    {
      Fixture f;
      f.q.back() = 0x7F80u;
      atomic_rejection("late inverse input Inf", f, [&] { call_inverse(f, observed, 1); });
    }
  }

  Fixture f;
  const auto check_trace = [&](std::string_view label, auto mutate, bool inverse) {
    f.reset_destinations();
    const Fixture before = f;
    auto trace = inverse ? inverse_trace(f) : forward_trace(f);
    mutate(trace);
    const detail::RopeTrace descriptor = trace;
    rejects([&] {
      if (inverse)
        detail::trace_rope_attention_inverse(1, core::RopeProfile::kBase, f.q_input(),
                                             f.inverse_workspace(), f.inverse_output(), trace);
      else
        detail::trace_rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                               f.forward_workspace(), f.q_output(), f.kv_output(), trace);
    });
    require(f.full_equal(before), std::string(label) + " changed caller storage");
    require(std::memcmp(&trace, &descriptor, sizeof(trace)) == 0,
            std::string(label) + " rewrote its descriptor");
  };
  check_trace("short frequency trace", [](auto& t) { t.frequency_bits = t.frequency_bits.first(core::kRopePairs - 1); }, false);
  check_trace("short phase trace", [](auto& t) { t.phase_bits = t.phase_bits.first(core::kRopePairs - 1); }, false);
  check_trace("short cosine trace", [](auto& t) { t.cos_bits = t.cos_bits.first(core::kRopePairs - 1); }, false);
  check_trace("short sine trace", [](auto& t) { t.sin_bits = t.sin_bits.first(core::kRopePairs - 1); }, false);
  check_trace("short rotated trace", [](auto& t) { t.rotated_bits = t.rotated_bits.first(rope_test::kForwardRotated - 1); }, false);
  check_trace("short inverse rotated trace", [](auto& t) { t.rotated_bits = t.rotated_bits.first(rope_test::kInverseRotated - 1); }, true);
}

void positions_profiles_range_and_precheck_order() {
  for (bool observed : {false, true}) {
    Fixture position;
    atomic_rejection("position limit", position, [&] {
      call_forward(position, observed, core::kRopeContext);
    });
    Fixture profile;
    atomic_rejection("invalid profile", profile, [&] {
      call_forward(profile, observed, 1, static_cast<core::RopeProfile>(0xFFu));
    });
  }

  detail::check_rope_range(0x1000u, 0, sizeof(std::uint16_t));
  detail::check_rope_range(0x1000u, 8, sizeof(std::uint16_t));
  rejects([] { detail::check_rope_range(0x1000u, 1, 0); });
  rejects([] {
    detail::check_rope_range(0, std::numeric_limits<std::size_t>::max(),
                             sizeof(std::uint32_t));
  });
  rejects([] {
    detail::check_rope_range(std::numeric_limits<std::uintptr_t>::max(), 1,
                             sizeof(std::uint16_t));
  });
  rejects([] {
    detail::check_rope_range(std::numeric_limits<std::uintptr_t>::max() - 3, 2,
                             sizeof(std::uint32_t));
  });
}

void private_storage_helper_accepts_readonly_in_unused_workspace_tail() {
  constexpr std::size_t kWorkspaceWrite = 32;
  constexpr std::size_t kReadonlyBytes = 24;
  constexpr std::size_t kOutputWrite = 16;
  alignas(8) std::array<std::byte, 128> arena{};
  arena.fill(std::byte{0xA5});
  const auto before = arena;

  const std::span<std::byte> workspace(arena.data() + 8, 64);
  const std::span<const std::byte> readonly_payload(arena.data() + 8 + kWorkspaceWrite,
                                                    kReadonlyBytes);
  const std::span<std::byte> output(arena.data() + 80, 24);
  const std::array<std::span<const std::byte>, 1> reads = {readonly_payload};
  const std::array<std::span<std::byte>, 1> outputs = {output};
  const std::array<std::size_t, 1> output_write_bytes = {kOutputWrite};

  detail::check_rope_storage(reads, workspace, kWorkspaceWrite, outputs,
                             output_write_bytes);
  require(arena == before,
          "private storage helper changed bytes for legal read-only/workspace-tail sharing");

  const std::array<std::size_t, 0> missing_output_write_bytes{};
  rejects([&] {
    detail::check_rope_storage(reads, workspace, kWorkspaceWrite, outputs,
                               missing_output_write_bytes);
  });
  require(arena == before,
          "private storage helper metadata-length rejection changed bytes");

  rejects([&] {
    detail::check_rope_storage(reads, workspace, workspace.size() + 1, outputs,
                               output_write_bytes);
  });
  require(arena == before,
          "private storage helper workspace-prefix overlength rejection changed bytes");

  const std::array<std::size_t, 1> oversized_output_write_bytes = {output.size() + 1};
  rejects([&] {
    detail::check_rope_storage(reads, workspace, kWorkspaceWrite, outputs,
                               oversized_output_write_bytes);
  });
  require(arena == before,
          "private storage helper output-prefix overlength rejection changed bytes");
}

void aliases_full_ranges_and_public_adjacency() {
  for (bool observed : {false, true}) {
    {
      Fixture f;
      atomic_rejection("Q/KV outputs alias", f, [&] {
        auto kv_out = std::span<std::uint16_t>(f.q_out.data(), rope_test::kKvCount);
        if (observed)
          detail::trace_rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                                 f.forward_workspace(), f.q_output(), kv_out, forward_trace(f));
        else
          core::rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                         f.forward_workspace(), f.q_output(), kv_out);
      });
    }
    {
      Fixture f;
      atomic_rejection("output/input alias", f, [&] {
        auto out = std::span<std::uint16_t>(f.q.data(), f.q.size());
        if (observed)
          detail::trace_rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                                 f.forward_workspace(), out, f.kv_output(), forward_trace(f));
        else
          core::rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                         f.forward_workspace(), out, f.kv_output());
      });
    }
  }

  {
    Fixture f;
    const Fixture before = f;
    auto trace = forward_trace(f);
    trace.phase_bits = trace.frequency_bits;
    rejects([&] {
      detail::trace_rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                             f.forward_workspace(), f.q_output(), f.kv_output(), trace);
    });
    require(f.full_equal(before), "trace/trace alias changed storage");
  }
  {
    Fixture f;
    const Fixture before = f;
    std::vector<std::uint32_t> shared(rope_test::kForwardRotated, rope_test::kFill32);
    auto trace = forward_trace(f);
    trace.rotated_bits = shared;
    rejects([&] {
      detail::trace_rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                             {shared}, f.q_output(), f.kv_output(), trace);
    });
    require(f.full_equal(before) &&
                std::all_of(shared.begin(), shared.end(),
                            [](std::uint32_t value) { return value == rope_test::kFill32; }),
            "workspace/trace alias changed caller storage");
  }
  {
    Fixture f;
    const Fixture before = f;
    std::array<std::uint32_t, 2 * core::kRopePairs + rope_test::kPad> arena{};
    arena.fill(rope_test::kFill32);
    const auto arena_before = arena;
    auto trace = forward_trace(f);
    trace.frequency_bits = {arena.data(), core::kRopePairs + rope_test::kPad};
    trace.phase_bits = {arena.data() + core::kRopePairs, core::kRopePairs + rope_test::kPad};
    rejects([&] {
      detail::trace_rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                             f.forward_workspace(), f.q_output(), f.kv_output(), trace);
    });
    require(f.full_equal(before) && arena == arena_before,
            "overlapping complete trace spans changed storage");
  }
  {
    Fixture f;
    std::vector<std::uint16_t> adjacent(rope_test::kQCount + rope_test::kKvCount,
                                       rope_test::kFill16);
    core::rope_qkv(1, core::RopeProfile::kBase, f.q_input(), f.kv_input(),
                   f.forward_workspace(),
                   {adjacent.data(), rope_test::kQCount},
                   {adjacent.data() + rope_test::kQCount, rope_test::kKvCount});
    require(std::none_of(adjacent.begin(), adjacent.end(),
                         [](std::uint16_t value) { return value == rope_test::kFill16; }),
            "exactly adjacent formal outputs failed");
  }
  {
    Fixture f;
    std::copy_n(f.q.begin(), rope_test::kKvCount, f.kv.begin());
    core::rope_qkv(1, core::RopeProfile::kBase, f.q_input(),
                   std::span<const std::uint16_t>(f.q.data(), rope_test::kKvCount),
                   f.forward_workspace(), f.q_output(), f.kv_output());
    require(std::equal(f.q_out.begin(), f.q_out.begin() + rope_test::kKvCount, f.kv_out.begin()),
            "shared read-only Q/KV payload changed the result");
  }
}

void oversized_success_tails_snapshot_and_trace_match() {
  for (core::RopeProfile profile : {core::RopeProfile::kBase, core::RopeProfile::kYarn}) {
    Fixture ordinary;
    call_forward(ordinary, false, 65536, profile);
    Fixture traced;
    auto trace = forward_trace(traced);
    const detail::RopeTrace snapshot = trace;
    without_allocations([&] {
      detail::trace_rope_qkv(65536, profile, traced.q_input(), traced.kv_input(),
                             traced.forward_workspace_full(), traced.q_output_full(),
                             traced.kv_output_full(), trace);
    });
    require(std::memcmp(&trace, &snapshot, sizeof(trace)) == 0,
            "forward trace descriptor was rewritten");
    require(rope_test::prefix_equal(ordinary.q_out, traced.q_out, rope_test::kQCount) &&
                rope_test::prefix_equal(ordinary.kv_out, traced.kv_out, rope_test::kKvCount),
            "ordinary and traced forward outputs differ");
    require(std::equal(traced.work.begin(),
                       traced.work.begin() + static_cast<std::ptrdiff_t>(rope_test::kForwardRotated),
                       traced.rotated.begin()),
            "forward trace rotated bits differ from the execution workspace");
    require(traced.forward_tails_intact(), "forward success changed a tail");

    Fixture ordinary_inverse;
    call_inverse(ordinary_inverse, false, core::kRopeContext - 1, profile);
    Fixture traced_inverse;
    auto inverse = inverse_trace(traced_inverse);
    const detail::RopeTrace inverse_snapshot = inverse;
    without_allocations([&] {
      detail::trace_rope_attention_inverse(core::kRopeContext - 1, profile,
                                           traced_inverse.q_input(),
                                           traced_inverse.inverse_workspace_full(),
                                           traced_inverse.inverse_output_full(), inverse);
    });
    require(std::memcmp(&inverse, &inverse_snapshot, sizeof(inverse)) == 0,
            "inverse trace descriptor was rewritten");
    require(rope_test::prefix_equal(ordinary_inverse.inverse_out,
                                    traced_inverse.inverse_out, rope_test::kQCount),
            "ordinary and traced inverse outputs differ");
    require(std::equal(traced_inverse.work.begin(),
                       traced_inverse.work.begin() + static_cast<std::ptrdiff_t>(rope_test::kInverseRotated),
                       traced_inverse.rotated.begin()),
            "inverse trace rotated bits differ from the execution workspace");
    require(traced_inverse.inverse_tails_intact(), "inverse success changed a tail");
  }
}

void runtime_failures_and_exhaustion_commit_nothing_formal() {
  for (bool inverse : {false, true}) {
    for (bool observed : {false, true}) {
      Fixture f;
      std::fill(f.q.begin(), f.q.end(), 0u);
      if (!inverse) std::fill(f.kv.begin(), f.kv.end(), 0u);
      const std::size_t tail = rope_test::kQCount - core::kRopeDim;
      f.q[tail] = 0x7F7Fu;
      f.q[tail + 1] = 0xFF7Fu;
      const Fixture before = f;
      rejects([&] {
        if (inverse) call_inverse(f, observed, 1);
        else call_forward(f, observed, 1);
      });
      require(f.readonly_equal(before), "numeric failure changed an input");
      require(f.formal_equal(before), "numeric failure committed output or trace");
      require(f.work != before.work, "numeric failure exposed no valid workspace progress");
      require(inverse ? f.inverse_tails_intact() : f.forward_tails_intact(),
              "numeric failure changed an unused tail");
    }
  }
  for (bool observed : {false, true}) {
    Fixture f;
    std::fill(f.q.begin(), f.q.end(), 0u);
    std::fill(f.kv.begin(), f.kv.end(), 0u);
    f.kv[rope_test::kPrefix] = 0x7F7Fu;
    f.kv[rope_test::kPrefix + 1] = 0xFF7Fu;
    const Fixture before = f;
    rejects([&] { call_forward(f, observed, 1); });
    require(f.readonly_equal(before), "late KV numeric failure changed an input");
    require(f.formal_equal(before), "late KV numeric failure committed output or trace");
    require(std::any_of(f.work.begin(),
                        f.work.begin() + static_cast<std::ptrdiff_t>(core::kRopeHeads * core::kRopeDim),
                        [](std::uint32_t value) { return value != rope_test::kFill32; }),
            "late KV numeric failure did not evaluate the complete Q branch first");
    require(f.forward_tails_intact(), "late KV numeric failure changed an unused tail");
  }

  for (bool inverse : {false, true}) {
    Fixture f;
    const Fixture before = f;
    exhausts([&] {
      if (inverse)
        detail::trace_rope_attention_inverse(999979, core::RopeProfile::kYarn, f.q_input(),
                                             f.inverse_workspace(), f.inverse_output(),
                                             inverse_trace(f), 1);
      else
        detail::trace_rope_qkv(999979, core::RopeProfile::kYarn, f.q_input(), f.kv_input(),
                               f.forward_workspace(), f.q_output(), f.kv_output(),
                               forward_trace(f), 1);
    });
    require(f.formal_equal(before), "certification exhaustion committed formal storage");
    require(f.readonly_equal(before), "certification exhaustion changed input storage");
    require(f.work == before.work, "certification exhaustion wrote workspace before factors completed");
  }
}

void numeric_anchors_and_final_bf16_inf() {
  struct Anchors {
    core::RopeProfile profile;
    std::array<std::uint32_t, 4> frequency, phase, cosine, sine;
  };
  constexpr std::array<std::size_t, 4> index = {0, 15, 25, 31};
  constexpr std::array<Anchors, 2> anchors = {{
      {core::RopeProfile::kBase,
       {0x3F800000u, 0x3C5A7BF2u, 0x3A44948Cu, 0x390BD472u},
       {0x47800000u, 0x445A7BF2u, 0x4244948Cu, 0x410BD472u},
       {0xBF38CA2Au, 0x3F56FCE9u, 0x3EDEE08Du, 0xBF462F43u},
       {0x3F312B34u, 0x3F0AFB91u, 0xBF6678E3u, 0x3F220BBCu}},
      {core::RopeProfile::kYarn,
       {0x3F800000u, 0x3B6E4237u, 0x36B443D0u, 0x35187C4Du},
       {0x47800000u, 0x436E4237u, 0x3EB443D0u, 0x3D187C4Du},
       {0xBF38CA2Au, 0x3F605DFFu, 0x3F704BDCu, 0x3F7FD297u},
       {0x3F312B34u, 0xBEF689FEu, 0x3EB0904Au, 0x3D187349u}},
  }};
  for (const auto& wanted : anchors) {
    Fixture f;
    call_forward(f, true, 65536, wanted.profile);
    for (std::size_t item = 0; item < index.size(); ++item) {
      const auto at = index[item];
      require(f.frequency[at] == wanted.frequency[item], "frequency anchor mismatch");
      require(f.phase[at] == wanted.phase[item], "phase anchor mismatch");
      require(f.cosine[at] == wanted.cosine[item], "cosine anchor mismatch");
      require(f.sine[at] == wanted.sine[item], "sine anchor mismatch");
    }
  }

  for (bool inverse : {false, true}) {
    Fixture f;
    std::fill(f.q.begin(), f.q.end(), 0u);
    std::fill(f.kv.begin(), f.kv.end(), 0u);
    const std::size_t tail = rope_test::kQCount - core::kRopeDim;
    f.q[tail] = 0x7F7Fu;
    f.q[tail + 1] = inverse ? 0xFE99u : 0xFF0Cu;
    if (inverse) call_inverse(f, true, 1, core::RopeProfile::kBase);
    else call_forward(f, true, 1, core::RopeProfile::kBase);
    const auto& out = inverse ? f.inverse_out : f.q_out;
    require((out[tail] & 0x7FFFu) == 0x7F80u ||
                (out[tail + 1] & 0x7FFFu) == 0x7F80u,
            "finite FP32 did not successfully round to BF16 Inf");
    const std::size_t rotated_at = (core::kRopeHeads - 1) * core::kRopeDim;
    require((f.rotated[rotated_at] & 0x7FFFFFFFu) < 0x7F800000u &&
                (f.rotated[rotated_at + 1] & 0x7FFFFFFFu) < 0x7F800000u,
            "BF16 Inf boundary did not retain finite FP32 trace values");
  }
}

void allocation_controls() {
  for (bool aligned : {false, true}) {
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
    require(detected, "allocation positive control failed");
  }
}

class CsrGuard {
 public:
  CsrGuard() : saved_(_mm_getcsr()) {}
  ~CsrGuard() { _mm_setcsr(saved_); }
  unsigned saved() const { return saved_; }
  CsrGuard(const CsrGuard&) = delete;
  CsrGuard& operator=(const CsrGuard&) = delete;
 private:
  unsigned saved_;
};

void all_outcomes_preserve_complete_mxcsr() {
  constexpr std::array<unsigned, 4> rounding = {0u, 0x2000u, 0x4000u, 0x6000u};
  constexpr std::array<unsigned, 4> flush = {0u, 0x0040u, 0x8000u, 0x8040u};
  constexpr std::array<unsigned, 2> sticky = {0u, 0x3Fu};
  const CsrGuard guard;
  const unsigned saved = guard.saved();

  Fixture baseline;
  _mm_setcsr((saved & ~0xE07Fu) | 0x1F80u);
  call_forward(baseline, true, 1, core::RopeProfile::kYarn);

  for (unsigned round : rounding) {
    for (unsigned denormal : flush) {
      for (unsigned flags : sticky) {
        const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | round | denormal | flags;
        for (bool inverse : {false, true}) {
          for (bool observed : {false, true}) {
            Fixture success;
            _mm_setcsr(setting);
            if (inverse) call_inverse(success, observed, 1, core::RopeProfile::kYarn);
            else call_forward(success, observed, 1, core::RopeProfile::kYarn);
            require(_mm_getcsr() == setting, "RoPE success changed MXCSR");
            if (!inverse) {
              require(rope_test::prefix_equal(success.q_out, baseline.q_out, rope_test::kQCount) &&
                          rope_test::prefix_equal(success.kv_out, baseline.kv_out, rope_test::kKvCount),
                      "forward result depends on MXCSR");
              if (observed)
                require(rope_test::prefix_equal(success.frequency, baseline.frequency, core::kRopePairs) &&
                            rope_test::prefix_equal(success.phase, baseline.phase, core::kRopePairs) &&
                            rope_test::prefix_equal(success.cosine, baseline.cosine, core::kRopePairs) &&
                            rope_test::prefix_equal(success.sine, baseline.sine, core::kRopePairs) &&
                            rope_test::prefix_equal(success.rotated, baseline.rotated, rope_test::kForwardRotated),
                        "forward trace depends on MXCSR");
            }

            Fixture invalid;
            const Fixture invalid_before = invalid;
            _mm_setcsr(setting);
            rejects([&] {
              if (inverse)
                call_inverse(invalid, observed, core::kRopeContext);
              else
                call_forward(invalid, observed, core::kRopeContext);
            });
            require(_mm_getcsr() == setting && invalid.full_equal(invalid_before),
                    "precheck rejection changed MXCSR or storage");

            Fixture overflow;
            std::fill(overflow.q.begin(), overflow.q.end(), 0u);
            std::fill(overflow.kv.begin(), overflow.kv.end(), 0u);
            const std::size_t tail = rope_test::kQCount - core::kRopeDim;
            overflow.q[tail] = 0x7F7Fu;
            overflow.q[tail + 1] = 0xFF7Fu;
            const Fixture overflow_before = overflow;
            _mm_setcsr(setting);
            rejects([&] {
              if (inverse) call_inverse(overflow, observed, 1);
              else call_forward(overflow, observed, 1);
            });
            require(_mm_getcsr() == setting && overflow.readonly_equal(overflow_before) &&
                        overflow.formal_equal(overflow_before),
                    "numeric failure changed MXCSR or protected storage");

            if (observed) {
              Fixture budget;
              const Fixture budget_before = budget;
              _mm_setcsr(setting);
              exhausts([&] {
                if (inverse)
                  detail::trace_rope_attention_inverse(999979, core::RopeProfile::kYarn,
                                                       budget.q_input(), budget.inverse_workspace(),
                                                       budget.inverse_output(), inverse_trace(budget), 1);
                else
                  detail::trace_rope_qkv(999979, core::RopeProfile::kYarn,
                                         budget.q_input(), budget.kv_input(),
                                         budget.forward_workspace(), budget.q_output(),
                                         budget.kv_output(), forward_trace(budget), 1);
              });
              require(_mm_getcsr() == setting && budget.full_equal(budget_before),
                      "certification exhaustion changed MXCSR or storage");
            }
          }
        }
      }
    }
  }
}

void run_contract() {
  const auto run = [](std::string_view name, auto call) {
    try {
      call();
    } catch (const std::exception& error) {
      throw std::runtime_error(std::string(name) + ": " + error.what());
    }
  };
  run("lengths and late inputs", exact_lengths_capacities_and_late_inputs);
  run("domains and ranges", positions_profiles_range_and_precheck_order);
  run("private workspace-tail sharing",
      private_storage_helper_accepts_readonly_in_unused_workspace_tail);
  run("aliases and public adjacency", aliases_full_ranges_and_public_adjacency);
  run("success tails", oversized_success_tails_snapshot_and_trace_match);
  run("failure commit", runtime_failures_and_exhaustion_commit_nothing_formal);
  run("allocation", allocation_controls);
}

}  // namespace

__attribute__((noinline)) void* test_allocate(std::size_t size) { return std::malloc(size); }
__attribute__((noinline)) void test_deallocate(void* pointer) noexcept { std::free(pointer); }
__attribute__((noinline)) int test_aligned_allocate(void** pointer, std::size_t alignment,
                                                 std::size_t size) {
  return ::posix_memalign(pointer, alignment, size);
}

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* pointer = test_allocate(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { test_deallocate(pointer); }
void operator delete[](void* pointer) noexcept { test_deallocate(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { test_deallocate(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { test_deallocate(pointer); }
void* operator new(std::size_t size, std::align_val_t alignment) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  void* pointer = nullptr;
  if (test_aligned_allocate(&pointer, static_cast<std::size_t>(alignment), size == 0 ? 1 : size) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
  return ::operator new(size, alignment);
}
void operator delete(void* pointer, std::align_val_t) noexcept { test_deallocate(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { test_deallocate(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { test_deallocate(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { test_deallocate(pointer); }

int main(int argc, char** argv) {
  std::string_view suite;
  if (argc == 3 && std::string_view(argv[1]) == "--suite") suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite="))
    suite = std::string_view(argv[1]).substr(8);
  else {
    std::cerr << "usage: rope_contract --suite {contract|environment|numeric|all}\n";
    return 2;
  }
  try {
    if (suite == "contract") run_contract();
    else if (suite == "environment") all_outcomes_preserve_complete_mxcsr();
    else if (suite == "numeric") numeric_anchors_and_final_bf16_inf();
    else if (suite == "all") {
      run_contract();
      numeric_anchors_and_final_bf16_inf();
      all_outcomes_preserve_complete_mxcsr();
    } else {
      std::cerr << "rope_contract: unknown suite '" << suite << "'\n";
      return 2;
    }
    std::cout << "P0040 production RoPE " << suite << " suite passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0040 production RoPE " << suite << " suite: " << error.what() << '\n';
    return 1;
  }
}
