#include "df/attn/ratio1_reuse_attention_runtime.h"

#include "ratio1_reuse_attention_runtime_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

// P0063 single ratio-1 Reuse step. The Reuse core writes the caller's outputs
// over the local window and the shared main rows; the window then slides by the
// new current KV row and progress advances.
namespace df::attn {
namespace detail {

void advance_ratio1_reuse_runtime_window(
    Ratio1ReuseAttentionRuntimeState& state,
    std::span<const std::uint16_t> current_kv, std::size_t head_dim,
    std::uint32_t position) noexcept {
  const std::size_t local = std::min<std::size_t>(position,
      kRatio1ReuseAttentionWindow - 1);
  const std::size_t next = std::min<std::size_t>(position + 1u,
      kRatio1ReuseAttentionWindow - 1);
  if (local == kRatio1ReuseAttentionWindow - 1) {
    std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + head_dim,
                 (local - 1) * head_dim * sizeof(std::uint16_t));
  }
  std::copy_n(current_kv.begin(), head_dim,
              state.swa_bf16.begin() + (next - 1) * head_dim);
  state.next_position = position + 1u;
}

void evaluate_ratio1_reuse_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out, Ratio1ReuseAttentionShape shape,
    unsigned max_precision) {
  assert(position < df::core::kRopeContext && state.next_position == position);
  const std::size_t local = std::min<std::size_t>(position,
      kRatio1ReuseAttentionWindow - 1);
  assert(state.swa_bf16.size() >=
         std::min<std::size_t>(position + 1u, kRatio1ReuseAttentionWindow - 1) *
             shape.head_dim);
  const Ratio1ReuseAttentionHistory history{
      state.swa_bf16.first(local * shape.head_dim), shared.main_packed,
      shared.main_scales};
  evaluate_ratio1_reuse_attention(input_bf16, position, history, selection,
                                  params, work, hidden_out, current_kv_out,
                                  nullptr, shape, max_precision);
  advance_ratio1_reuse_runtime_window(state, current_kv_out, shape.head_dim,
                                      position);
}

}  // namespace detail

void ratio1_reuse_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionRuntimeState& state,
    Ratio1ReuseAttentionSharedHistory shared, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out) {
  detail::evaluate_ratio1_reuse_attention_step(
      input_bf16, position, state, shared, selection, params, work, hidden_out,
      current_kv_out);
}

}  // namespace df::attn
