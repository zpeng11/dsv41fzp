// P0054 public full-model smoke consumer. A zero/shared-weight Full publish
// sequence establishes the committed main prefix and the same-step selection;
// the new Reuse entry then consumes that explicit handoff at the complete model
// shape, continuing its own p=0 current row. The complete shape and zero weights
// make this a wiring smoke, not a numerical-validity or nondegenerate-weight
// claim; small-shape parity and source variants carry the numerical evidence.
// Only public production headers and the public-only test fixture are included.

#include "df/attn/compressed_attention_runtime.h"
#include "df/attn/reuse_compressed_attention.h"

#include "compressed_attention_runtime_fixture.h"
#include "reuse_compressed_attention_contract_fixture.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
using runtime_test::Fixture;
using runtime_test::Shape;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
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
          "successful public entry allocated storage");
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
      void* pointer = allocate(32);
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
  } catch (const std::runtime_error&) {
    aligned_array = true;
  }
  require(aligned_array, "aligned array allocation positive control failed");
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

// The zero/shared-weight smoke path has an independently derivable result: every
// BF16 output must be a zero magnitude (either signed zero).
bool all_zero_magnitude(std::span<const std::uint16_t> values) {
  return std::all_of(values.begin(), values.end(),
                     [](std::uint16_t bits) {
                       return (bits & 0x7FFFu) == 0;
                     });
}

// p=0 has its own effective counts (one local source row, one slot and one
// sparse block); the p=1 fixture capacities must not be used as a proxy.
bool p0_work_prefix_tails_intact(const Fixture& f) {
  const std::size_t head_dim = f.shape.head_dim;
  const std::size_t q_count = f.shape.heads * head_dim;
  const std::size_t q_rank = f.shape.q_rank;
  const std::size_t dim = f.shape.dim;
  const std::size_t middle = f.shape.groups * f.shape.o_rank;
  const std::size_t heads = f.shape.heads;
  const std::size_t slots = 1;
  const std::size_t blocks = 1;
  return Fixture::tail_is(f.attention.projected_q_bf16, q_count,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.projected_kv_bf16, head_dim,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.rotated_q_bf16, q_count,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.rotated_kv_bf16, head_dim,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.kv_codes, head_dim, runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.kv_scales, head_dim / 32, runtime_test::kFill8) &&
         Fixture::tail_is(f.work_current, head_dim,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.work_hidden, dim, runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.candidates_bf16, head_dim,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.indices, slots, runtime_test::kFillI32) &&
         Fixture::tail_is(f.attention.score_bits, heads * slots,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.exp_bits, heads * slots,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.weight_bf16, heads * slots,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.max_bits, heads * blocks,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.rescale_bits, heads * blocks,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.block_sum_bits, heads * blocks,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.running_sum_bits, heads * blocks,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.numerator_bits, q_count,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.normalized_bits, q_count,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.sink_exp_bits, heads, runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.normalizer_bits, heads, runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.attention_bf16, q_count,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.inverse_bf16, q_count,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.inner_qr_bf16, q_rank,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.q_a_bf16, q_rank,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.kv_projected_bf16, head_dim,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.q_bf16, q_count,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.kv_bf16, head_dim,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.q_a_codes, dim,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.q_a_scales, dim / 32,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.q_b_codes, q_rank,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.q_b_scales, q_rank / 32,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.kv_linear_codes, dim,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.kv_linear_scales, dim / 32,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.q_norm_normalized, q_rank,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.q_norm_weighted, q_rank,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.kv_norm_normalized, head_dim,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.kv_norm_weighted, head_dim,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.wo_a_accumulator_bits, middle,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.wo_a_bf16, middle,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.wo_b_input_codes, middle,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.wo_b_input_scales, middle / 32,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.wo_b_result_bf16, dim,
                          runtime_test::kFill16);
}

// p=0 executes neither the Indexer, the dual compressed-KV stage, nor either
// one's latent/new-row staging; those complete ranges stay untouched.
bool p0_inactive_ranges_intact(const Fixture& f) {
  return Fixture::tail_is(f.latent, 0, runtime_test::kFill16) &&
         Fixture::tail_is(f.new_main_packed, 0, runtime_test::kFill8) &&
         Fixture::tail_is(f.new_main_scales, 0, runtime_test::kFill8) &&
         Fixture::tail_is(f.new_index_packed, 0, runtime_test::kFill8) &&
         Fixture::tail_is(f.new_index_scales, 0, runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.index_q_codes, 0,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.index_q_scales, 0,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.index_weights_accumulator, 0,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.index_q_rope_bits, 0,
                          runtime_test::kFill32) &&
         Fixture::tail_is(f.attention.index_q_projected, 0,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.index_q_rotated, 0,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.index_q_reconstructed, 0,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.index_q_packed, 0,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.index_q_scales_packed, 0,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.attention.index_weights_projected, 0,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.index_weights_scaled, 0,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.index_k_row, 0,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.index_score, 0,
                          runtime_test::kFill16) &&
         Fixture::tail_is(f.attention.index_selected, 0,
                          runtime_test::kFillI32) &&
         Fixture::tail_is(f.attention.work_selected, 0,
                          runtime_test::kFillI32) &&
         Fixture::tail_is(f.compressed_kv_work.w_acc, 0,
                          compressed_kv_test::kFill32) &&
         Fixture::tail_is(f.compressed_kv_work.w_norm_normalized, 0,
                          compressed_kv_test::kFill32) &&
         Fixture::tail_is(f.compressed_kv_work.w_norm_weighted, 0,
                          compressed_kv_test::kFill32) &&
         Fixture::tail_is(f.compressed_kv_work.w_index_rope, 0,
                          compressed_kv_test::kFill32) &&
         Fixture::tail_is(f.compressed_kv_work.w_main_rope, 0,
                          compressed_kv_test::kFill32) &&
         Fixture::tail_is(f.compressed_kv_work.w_index_projected, 0,
                          compressed_kv_test::kFill16) &&
         Fixture::tail_is(f.compressed_kv_work.w_index_normalized, 0,
                          compressed_kv_test::kFill16) &&
         Fixture::tail_is(f.compressed_kv_work.w_index_rotated, 0,
                          compressed_kv_test::kFill16) &&
         Fixture::tail_is(f.compressed_kv_work.w_main_rotated, 0,
                          compressed_kv_test::kFill16) &&
         Fixture::tail_is(f.compressed_kv_work.st_main_packed, 0,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.compressed_kv_work.st_main_scales, 0,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.compressed_kv_work.st_index_packed, 0,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.compressed_kv_work.st_index_scales, 0,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.compressed_kv_work.out_main_packed, 0,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.compressed_kv_work.out_main_scales, 0,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.compressed_kv_work.out_index_packed, 0,
                          runtime_test::kFill8) &&
         Fixture::tail_is(f.compressed_kv_work.out_index_scales, 0,
                          runtime_test::kFill8);
}

bool state_bindings_intact(const Fixture& f) {
  return f.state.pending_kv_bits.data() == f.pending_kv.data() &&
         f.state.pending_kv_bits.size() == f.shape.head_dim &&
         f.state.pending_score_bits.data() == f.pending_score.data() &&
         f.state.pending_score_bits.size() == f.shape.head_dim &&
         f.state.compressed.main_packed.data() == f.main_packed.data() &&
         f.state.compressed.main_packed.size() == f.main_packed.size() &&
         f.state.compressed.main_scales.data() == f.main_scales.data() &&
         f.state.compressed.main_scales.size() == f.main_scales.size() &&
         f.state.compressed.index_packed.data() == f.index_packed.data() &&
         f.state.compressed.index_packed.size() == f.index_packed.size() &&
         f.state.compressed.index_scales.data() == f.index_scales.data() &&
         f.state.compressed.index_scales.size() == f.index_scales.size() &&
         f.state.swa_bf16.data() == f.swa.data() &&
         f.state.swa_bf16.size() == f.swa.size();
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t prefix, T fill) {
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                     values.end(),
                     [fill](T value) { return value == fill; });
}

void make_zero_shared_weights(Fixture& f) {
  f.attention.make_public_probe();
  f.compressor_work.set_shared_zero_weights();
  std::fill(f.compressed_kv_work.wk.begin(), f.compressed_kv_work.wk.end(),
            std::uint16_t{0});
  std::fill(f.compressed_kv_work.norm.begin(),
            f.compressed_kv_work.norm.end(), std::uint16_t{0});
}

struct Handoff {
  std::vector<std::uint8_t> main_packed, main_scales;
  std::vector<std::int32_t> selected;
  std::uint32_t position = 0;
  std::size_t visible_rows = 0;
};

// Two real Full publish steps from the canonical empty state. The p=0 step has
// an empty selection; the p=1 completion publishes exactly one raw slot.
Handoff publish_full_model() {
  const Shape full{attn::kCompressedAttentionDim,
                   attn::kCompressedAttentionQRank,
                   attn::kCompressedAttentionHeads,
                   attn::kCompressedAttentionHeadDim,
                   attn::kCompressedAttentionGroups,
                   attn::kCompressedAttentionORank,
                   attn::kCompressedAttentionIndexHeads,
                   attn::kCompressedAttentionIndexHeadDim};
  Fixture f(full, 1, 1);
  make_zero_shared_weights(f);
  f.state.next_position = 0;
  std::fill(f.pending_kv.begin(), f.pending_kv.end(), std::uint32_t{0});
  std::fill(f.pending_score.begin(), f.pending_score.end(), std::uint32_t{0});
  f.reset_destinations();

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x1Fu;
  _mm_setcsr(setting);
  try {
    // M is zero at p=0, but the complete non-empty selected_out range is still
    // preflighted and must stay untouched.
    std::vector<std::int32_t> sentinel(2, runtime_test::kFillI32);
    attn::CompressedAttentionSelection empty;
    without_allocations([&] {
      empty = attn::compressed_attention_step_publish(
          f.input_span(), 0, f.state, f.params(), f.workspace_full(),
          f.hidden_out, f.current_kv_out, sentinel);
      require(_mm_getcsr() == setting, "empty publish changed MXCSR");
    });
    require(empty.position == 0 && empty.visible_rows == 0 &&
                empty.selected.empty() &&
                empty.selected.data() == sentinel.data(),
            "empty Full publish did not return selected_out.first(0)");
    require(std::all_of(sentinel.begin(), sentinel.end(),
                        [](std::int32_t value) {
                          return value == runtime_test::kFillI32;
                        }),
            "empty Full publish wrote the selected_out sentinel");
    require(f.state.next_position == 1,
            "empty Full publish did not advance the runtime position");
    require(tail_is(f.hidden_out, f.shape.dim, runtime_test::kFill16) &&
                tail_is(f.current_kv_out, f.shape.head_dim,
                        runtime_test::kFill16),
            "empty Full publish changed an output tail");
    require(all_zero_magnitude(std::span<const std::uint16_t>(f.hidden_out)
                                   .first(f.shape.dim)) &&
                all_zero_magnitude(std::span<const std::uint16_t>(
                                       f.current_kv_out)
                                       .first(f.shape.head_dim)),
            "zero-weight Full p=0 did not produce the derivable zero outputs");
    require(f.tails_intact() && p0_work_prefix_tails_intact(f) &&
                p0_inactive_ranges_intact(f) &&
                state_bindings_intact(f),
            "empty Full publish changed a p=0 work prefix tail or inactive range");
    require(std::all_of(f.main_packed.begin(), f.main_packed.end(),
                        [](std::uint8_t value) {
                          return value == runtime_test::kFill8;
                        }) &&
                std::all_of(f.main_scales.begin(), f.main_scales.end(),
                            [](std::uint8_t value) {
                              return value == runtime_test::kFill8;
                            }) &&
                std::all_of(f.index_packed.begin(), f.index_packed.end(),
                            [](std::uint8_t value) {
                              return value == runtime_test::kFill8;
                            }) &&
                std::all_of(f.index_scales.begin(), f.index_scales.end(),
                            [](std::uint8_t value) {
                              return value == runtime_test::kFill8;
                            }),
            "even Full publish committed a compressed row");
    require(tail_is(f.swa, f.shape.head_dim, runtime_test::kFill16) &&
                std::equal(f.current_kv_out.begin(),
                           f.current_kv_out.begin() +
                               static_cast<std::ptrdiff_t>(
                                   f.shape.head_dim),
                           f.swa.begin()),
            "empty Full publish did not append exactly one local row");

    f.reset_destinations();
    std::vector<std::int32_t> selected(f.selected_rows + runtime_test::kPad,
                                       runtime_test::kFillI32);
    auto work = f.workspace_full();
    attn::CompressedAttentionSelection published;
    without_allocations([&] {
      published = attn::compressed_attention_step_publish(
          f.input_span(), 1, f.state, f.params(), work, f.hidden_out,
          f.current_kv_out, selected);
      require(_mm_getcsr() == setting, "publish changed MXCSR");
    });
    _mm_setcsr(saved);

    require(published.position == 1 && published.visible_rows == 1 &&
                published.selected.size() == 1,
            "Full publish returned the wrong selection metadata");
    require(published.selected.data() == selected.data(),
            "published selection does not borrow selected_out.first(M)");
    require(static_cast<const void*>(published.selected.data()) !=
                static_cast<const void*>(work.attention.selected.data()) &&
                static_cast<const void*>(published.selected.data()) !=
                    static_cast<const void*>(work.hidden_bf16.data()) &&
                static_cast<const void*>(published.selected.data()) !=
                    static_cast<const void*>(work.current_kv_bf16.data()) &&
                static_cast<const void*>(published.selected.data()) !=
                    static_cast<const void*>(f.state.pending_kv_bits.data()) &&
                static_cast<const void*>(published.selected.data()) !=
                    static_cast<const void*>(
                        f.state.compressed.main_packed.data()),
            "published selection points into a work or state range");
    require(published.selected[0] == 0,
            "single visible row did not publish its only slot");
    require(tail_is(selected, published.selected.size(),
                    runtime_test::kFillI32),
            "publish wrote past selected_out.first(M)");
    require(f.state.next_position == 2,
            "completing Full publish did not advance the runtime position");
    require(all_zero_magnitude(std::span<const std::uint16_t>(f.hidden_out)
                                   .first(f.shape.dim)) &&
                all_zero_magnitude(std::span<const std::uint16_t>(
                                       f.current_kv_out)
                                       .first(f.shape.head_dim)) &&
                tail_is(f.hidden_out, f.shape.dim, runtime_test::kFill16) &&
                tail_is(f.current_kv_out, f.shape.head_dim,
                        runtime_test::kFill16),
            "completing Full publish did not write both derivable zero prefixes");
    require(std::all_of(f.current_kv_out.begin(),
                        f.current_kv_out.begin() +
                            static_cast<std::ptrdiff_t>(f.shape.head_dim),
                        finite_bf16),
            "Full publish returned a nonfinite current KV row");
    require(std::any_of(
                f.main_packed.begin(),
                f.main_packed.begin() +
                    static_cast<std::ptrdiff_t>(f.shape.head_dim / 2),
                [](std::uint8_t value) {
                  return value != runtime_test::kFill8;
                }),
            "Full publish did not commit the first main row");
    require(f.tails_intact() && state_bindings_intact(f),
            "completing Full publish changed a state/work tail or binding");

    Handoff handoff;
    handoff.main_packed.assign(
        f.main_packed.begin(),
        f.main_packed.begin() +
            static_cast<std::ptrdiff_t>(f.shape.head_dim / 2));
    handoff.main_scales.assign(
        f.main_scales.begin(),
        f.main_scales.begin() +
            static_cast<std::ptrdiff_t>(f.shape.head_dim / 16));
    handoff.selected.assign(published.selected.begin(),
                            published.selected.end());
    handoff.position = published.position;
    handoff.visible_rows = published.visible_rows;
    return handoff;
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
}

void reuse_full_model(const Handoff& handoff) {
  const reuse_contract_test::Shape full{
      attn::kCompressedAttentionDim,      attn::kCompressedAttentionQRank,
      attn::kCompressedAttentionHeads,    attn::kCompressedAttentionHeadDim,
      attn::kCompressedAttentionGroups,   attn::kCompressedAttentionORank,
      attn::kCompressedAttentionIndexHeads,
      attn::kCompressedAttentionIndexHeadDim};
  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x1Fu;

  std::vector<std::uint16_t> first_current;
  // Step p=0 starts from the canonical empty Reuse history: no local window,
  // no shared main rows and an empty selection.
  {
    reuse_contract_test::Fixture f(full, 0);
    f.make_public_probe();
    f.reset_destinations();
    const std::vector<std::uint16_t> input_before = f.base.input;
    const std::vector<std::uint8_t> main_before = f.main_packed;
    const std::vector<std::uint8_t> main_scale_before = f.main_scales;
    const std::vector<std::int32_t> selected_before = f.selected;
    require(f.swa.empty() && f.main_packed.empty() &&
                f.main_scales.empty() && f.selected.empty(),
            "canonical empty Reuse history is not empty");

    _mm_setcsr(setting);
    try {
      without_allocations([&] {
        attn::reuse_compressed_attention(
            f.input_span(), 0, f.history(), f.selection(), f.params(),
            f.workspace_full(), f.hidden_full(), f.current_full());
        require(_mm_getcsr() == setting, "empty Reuse entry changed MXCSR");
      });
    } catch (...) {
      _mm_setcsr(saved);
      throw;
    }
    _mm_setcsr(saved);

    require(f.base.input == input_before && f.main_packed == main_before &&
                f.main_scales == main_scale_before &&
                f.selected == selected_before,
            "empty Reuse changed the source material");
    const auto hidden = std::span<const std::uint16_t>(f.hidden_out)
                            .first(f.shape.dim);
    const auto current = std::span<const std::uint16_t>(f.current_kv_out)
                             .first(f.shape.head_dim);
    require(all_zero_magnitude(hidden) && all_zero_magnitude(current),
            "zero-weight Reuse p=0 did not produce the derivable zero outputs");
    require(tail_is(f.hidden_out, f.shape.dim, reuse_contract_test::kFill16) &&
                tail_is(f.current_kv_out, f.shape.head_dim,
                        reuse_contract_test::kFill16),
            "empty Reuse changed an output tail");
    require(f.workspace_tails_intact(),
            "empty Reuse changed a workspace or observation tail");
    first_current.assign(current.begin(), current.end());
  }

  // Step p=1 consumes the p=0 formal current row as this layer's own local
  // window (no source-layer SWA was borrowed) plus the published handoff.
  {
    reuse_contract_test::Fixture f(full, 1);
    f.make_public_probe();
    f.reset_destinations();
    require(f.swa.size() == f.shape.head_dim,
            "p=1 local window does not hold the p=0 current row");
    std::copy(first_current.begin(), first_current.end(), f.swa.begin());
    require(f.compressed_rows == handoff.visible_rows &&
                f.selected_rows == handoff.selected.size(),
            "Reuse fixture rows disagree with the published handoff");
    std::copy(handoff.main_packed.begin(), handoff.main_packed.end(),
              f.main_packed.begin());
    std::copy(handoff.main_scales.begin(), handoff.main_scales.end(),
              f.main_scales.begin());
    std::copy(handoff.selected.begin(), handoff.selected.end(),
              f.selected.begin());

    const std::vector<std::uint16_t> input_before = f.base.input;
    const std::vector<std::uint16_t> swa_before = f.swa;
    const std::vector<std::uint8_t> main_before = f.main_packed;
    const std::vector<std::uint8_t> main_scale_before = f.main_scales;
    const std::vector<std::int32_t> selected_before = f.selected;
    _mm_setcsr(setting);
    try {
      without_allocations([&] {
        attn::reuse_compressed_attention(
            f.input_span(), 1, f.history(), f.selection(), f.params(),
            f.workspace_full(), f.hidden_full(), f.current_full());
        require(_mm_getcsr() == setting, "public Reuse entry changed MXCSR");
      });
    } catch (...) {
      _mm_setcsr(saved);
      throw;
    }
    _mm_setcsr(saved);

    require(f.base.input == input_before && f.swa == swa_before &&
                f.main_packed == main_before &&
                f.main_scales == main_scale_before &&
                f.selected == selected_before,
            "public Reuse entry changed the shared or local source material");
    const auto hidden = std::span<const std::uint16_t>(f.hidden_out)
                            .first(f.shape.dim);
    const auto current = std::span<const std::uint16_t>(f.current_kv_out)
                             .first(f.shape.head_dim);
    require(all_zero_magnitude(hidden) && all_zero_magnitude(current),
            "zero-weight Reuse p=1 did not produce the derivable zero outputs");
    require(tail_is(f.hidden_out, f.shape.dim, reuse_contract_test::kFill16) &&
                tail_is(f.current_kv_out, f.shape.head_dim,
                        reuse_contract_test::kFill16),
            "public Reuse entry changed an output tail");
    require(f.workspace_tails_intact(),
            "public Reuse entry changed a workspace or observation tail");
  }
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

int main() {
  try {
    static_assert(attn::kCompressedAttentionDim == 5120);
    static_assert(attn::kCompressedAttentionQRank == 1280);
    static_assert(attn::kCompressedAttentionHeads == 64);
    static_assert(attn::kCompressedAttentionHeadDim == 512);
    static_assert(attn::kCompressedAttentionGroups == 8);
    static_assert(attn::kCompressedAttentionORank == 1024);
    allocation_positive_controls();
    const Handoff handoff = publish_full_model();
    reuse_full_model(handoff);
    std::cout << "P0054 public full-model Reuse smoke consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0054 public Reuse consumer: " << error.what() << '\n';
    return 1;
  }
}
