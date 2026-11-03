#include "df/attn/reindex_attention_runtime.h"

#include "attn_preflight.h"
#include "compressed_attention_core.h"
#include "reindex_attention_detail.h"
#include "reindex_attention_runtime_detail.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

// P0062 single-step transaction. State, complete window, shared borrows, pool,
// staged workspace and the formal outputs are checked together before contents;
// the existing Reindex core runs once into staged and only the no-fail commit
// advances state and writes the caller's outputs.
namespace df::attn {
namespace {

using detail::AttentionCoreCounts;
using detail::ByteRange;
using detail::RangeCollector;
using detail::ReindexAttentionRuntimeTrace;
using detail::ReindexAttentionShape;

constexpr const char* kOverlap =
    "reindex attention runtime storage ranges overlap";
constexpr const char* kCapacity =
    "reindex attention runtime capacity is too small";
constexpr const char* kCount = "reindex attention runtime count overflows size_t";

std::size_t product(std::size_t left, std::size_t right) {
  return detail::checked_product(left, right, kCount);
}

template <class T>
void require_capacity(std::span<T> values, std::size_t count) {
  (void)detail::checked_byte_range(values, kCapacity);
  if (values.size() < count) {
    throw std::invalid_argument(kCapacity);
  }
}

AttentionCoreCounts core_counts(ReindexAttentionShape shape,
                                std::uint32_t position) {
  return detail::attention_core_counts_rows(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position, static_cast<std::size_t>(position) + 1);
}

// External read material may not alias any part of the complete state window;
// the collector deliberately lets the old window prefix be a read.
void check_external_alias(std::span<const std::uint16_t> input,
                          ReindexAttentionSharedHistory shared,
                          CandidatePool pool,
                          const ReindexAttentionParams& params,
                          ByteRange state) {
  const auto check = [&](auto values) {
    if (detail::overlaps(detail::checked_byte_range(values, kOverlap), state)) {
      throw std::invalid_argument(kOverlap);
    }
  };
  check(input);
  check(shared.main_packed);
  check(shared.main_scales);
  check(shared.index.packed);
  check(shared.index.scales);
  check(pool.blocks);
  const auto& projection = params.projection;
  check(projection.q_norm_weight);
  check(projection.kv_norm_weight);
  check(projection.wq_a.w_codes);
  check(projection.wq_a.scale_b);
  check(projection.wq_b.w_codes);
  check(projection.wq_b.scale_b);
  check(projection.wkv.w_codes);
  check(projection.wkv.scale_b);
  const auto& indexer = params.indexer;
  check(indexer.wq_b.w_codes);
  check(indexer.wq_b.scale_b);
  check(indexer.weights_proj_bf16);
  const auto& output = params.output_projection;
  check(output.wo_a.weight_bf16);
  check(output.wo_b.w_codes);
  check(output.wo_b.scale_b);
  check(params.sink);
}

ReindexAttentionResult commit(
    ReindexAttentionRuntimeState& state,
    const ReindexAttentionWorkspace& work, ReindexAttentionBuffers out,
    const ReindexAttentionResult& staged,
    const ReindexAttentionRuntimeTrace* trace, std::size_t local,
    std::size_t next_local, std::size_t head_dim, std::size_t q_rank,
    std::uint32_t position) noexcept {
  if (local == kReindexAttentionWindow - 1) {
    std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + head_dim,
                 (local - 1) * head_dim * sizeof(std::uint16_t));
  }
  std::copy_n(staged.current_kv_bf16.begin(), head_dim,
              state.swa_bf16.begin() + (next_local - 1) * head_dim);
  std::copy_n(staged.hidden_bf16.begin(), staged.hidden_bf16.size(),
              out.hidden_bf16.begin());
  std::copy_n(staged.current_kv_bf16.begin(), head_dim,
              out.current_kv_bf16.begin());
  std::copy_n(staged.selection.selected.begin(),
              staged.selection.selected.size(), out.selected.begin());
  if (trace != nullptr) {
    std::copy_n(work.qr_bf16.begin(), q_rank, trace->qr_bf16.begin());
  }
  state.next_position = position + 1u;
  return {out.hidden_bf16.first(staged.hidden_bf16.size()),
          out.current_kv_bf16.first(head_dim),
          {position, staged.selection.visible_rows,
           out.selected.first(staged.selection.selected.size())}};
}

}  // namespace

namespace detail {

ReindexAttentionResult evaluate_reindex_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionRuntimeState& state, ReindexAttentionSharedHistory shared,
    CandidatePool pool, ReindexAttentionParams params,
    ReindexAttentionRuntimeWorkspace work, ReindexAttentionBuffers out,
    const ReindexAttentionRuntimeTrace* trace, ReindexAttentionShape shape,
    unsigned max_precision) {
  const ReindexAttentionRuntimeState snapshot = state;
  const ReindexAttentionRuntimeTrace trace_snapshot =
      trace != nullptr ? *trace : ReindexAttentionRuntimeTrace{};
  const ReindexAttentionRuntimeTrace* observation =
      trace != nullptr ? &trace_snapshot : nullptr;
  if (position >= df::core::kRopeContext ||
      snapshot.next_position > df::core::kRopeContext ||
      snapshot.next_position != position) {
    throw std::invalid_argument(
        "reindex attention runtime position does not match valid progress");
  }
  if (max_precision == 0 || max_precision > 12288) {
    throw std::invalid_argument(
        "reindex attention runtime precision must be in [1,12288]");
  }
  const AttentionCoreCounts core = core_counts(shape, position);
  const std::size_t local = core.local_rows;
  const std::size_t rows = core.compressed_rows;
  const std::size_t next_local =
      std::min(rows, kReindexAttentionWindow - 1);
  require_capacity(snapshot.swa_bf16, product(next_local, core.head_dim));
  const ReindexAttentionHistory history{
      snapshot.swa_bf16.first(product(local, core.head_dim)),
      shared.main_packed, shared.main_scales, shared.index};

  RangeCollector ranges;
  ranges.add_protected(
      std::span<const ReindexAttentionRuntimeState>(&state, 1), kOverlap);
  const ByteRange state_full =
      detail::checked_byte_range(snapshot.swa_bf16, kOverlap);
  ranges.add_state_full(snapshot.swa_bf16, kOverlap);
  check_external_alias(input_bf16, shared, pool, params, state_full);
  detail::preflight_reindex_attention_metadata(
      input_bf16, position, history, pool, params, work.attention, work.staged,
      nullptr, shape, max_precision, ranges, true);

  require_capacity(out.hidden_bf16, core.d);
  require_capacity(out.current_kv_bf16, core.head_dim);
  require_capacity(out.selected, core.selected);
  ranges.add_strict_output(out.hidden_bf16, kOverlap);
  ranges.add_strict_output(out.current_kv_bf16, kOverlap);
  ranges.add_strict_output(out.selected, kOverlap);
  if (observation != nullptr) {
    require_capacity(observation->qr_bf16, core.q_rank);
    ranges.add_strict_observation(observation->qr_bf16, kOverlap);
  }
  if (work.staged.hidden_bf16.data() == work.attention.hidden_bf16.data() ||
      work.staged.current_kv_bf16.data() ==
          work.attention.current_kv_bf16.data()) {
    throw std::invalid_argument(kOverlap);
  }

  detail::validate_reindex_attention_contents(
      input_bf16, position, history, pool, params, shape, max_precision);
  const ReindexAttentionResult staged = detail::run_reindex_attention(
      input_bf16, position, history, pool, params, work.attention, work.staged,
      nullptr, shape, max_precision);
  return commit(state, work.attention, out, staged, observation, local,
                next_local, core.head_dim, core.q_rank, position);
}

ReindexAttentionResult trace_reindex_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionRuntimeState& state, ReindexAttentionSharedHistory shared,
    CandidatePool pool, ReindexAttentionParams params,
    ReindexAttentionRuntimeWorkspace work, ReindexAttentionBuffers out,
    ReindexAttentionRuntimeTrace trace, ReindexAttentionShape shape,
    unsigned max_precision) {
  return evaluate_reindex_attention_step(input_bf16, position, state, shared,
                                         pool, params, work, out, &trace,
                                         shape, max_precision);
}

}  // namespace detail

ReindexAttentionResult reindex_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionRuntimeState& state, ReindexAttentionSharedHistory shared,
    CandidatePool pool, ReindexAttentionParams params,
    ReindexAttentionRuntimeWorkspace work, ReindexAttentionBuffers out) {
  return detail::evaluate_reindex_attention_step(
      input_bf16, position, state, shared, pool, params, work, out);
}

}  // namespace df::attn
