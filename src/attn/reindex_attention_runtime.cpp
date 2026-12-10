#include "df/attn/reindex_attention_runtime.h"

#include "reindex_attention_detail.h"
#include "reindex_attention_runtime_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>

// P0062 single ratio-1 Reindex step. The Reindex core writes the caller's
// outputs over the local window and the shared borrows; the window then slides
// by the new current KV row and progress advances.
namespace df::attn {
namespace detail {

ReindexAttentionResult evaluate_reindex_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionRuntimeState& state, ReindexAttentionSharedHistory shared,
    CandidatePool pool, ReindexAttentionParams params,
    ReindexAttentionRuntimeWorkspace work, ReindexAttentionBuffers out,
    const ReindexAttentionRuntimeTrace* trace, ReindexAttentionShape shape,
    unsigned max_precision, std::optional<std::size_t> local_rows_override) {
  assert(position < df::core::kRopeContext && state.next_position == position);
  const std::size_t head_dim = shape.head_dim;
  const std::size_t max_local =
      std::min<std::size_t>(position, kReindexAttentionWindow - 1);
  if (local_rows_override.has_value()) {
    assert(*local_rows_override <= max_local);
  }
  const std::size_t local = local_rows_override.value_or(max_local);
  const std::size_t next_local =
      std::min<std::size_t>(local + 1, kReindexAttentionWindow - 1);
  assert(state.swa_bf16.size() >= next_local * head_dim);
  const ReindexAttentionHistory history{state.swa_bf16.first(local * head_dim),
                                        shared.main_packed, shared.main_scales,
                                        shared.index};
  const ReindexAttentionResult result =
      evaluate_reindex_attention(input_bf16, position, history, pool, params,
                                 work.attention, out, nullptr, shape,
                                 max_precision, local_rows_override);

  if (local == kReindexAttentionWindow - 1) {
    std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + head_dim,
                 (local - 1) * head_dim * sizeof(std::uint16_t));
  }
  std::copy_n(result.current_kv_bf16.begin(), head_dim,
              state.swa_bf16.begin() + (next_local - 1) * head_dim);
  state.next_position = position + 1u;
  if (trace != nullptr) {
    assert(trace->qr_bf16.size() >= shape.q_rank);
    std::copy_n(work.attention.qr_bf16.begin(), shape.q_rank,
                trace->qr_bf16.begin());
  }
  return result;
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
