#include "df/attn/ratio1_reuse_attention_runtime.h"

#include "compressed_attention_core.h"
#include "ratio1_reuse_attention_runtime_detail.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

// P0063 local single-step commit. Every state, read, workspace and formal-output
// capacity is checked before content or numerical work; the existing Reuse core
// retains its final values in the original workspace until no-fail commitment.
namespace df::attn {
namespace {

constexpr const char* kCapacity =
    "ratio1 reuse attention runtime capacity is too small";
constexpr const char* kCount =
    "ratio1 reuse attention runtime count overflows size_t";

std::size_t product(std::size_t left, std::size_t right) {
  return detail::checked_product(left, right, kCount);
}

void commit(Ratio1ReuseAttentionRuntimeState& state,
            const Ratio1ReuseAttentionWorkspace& work,
            std::span<std::uint16_t> hidden_out,
            std::span<std::uint16_t> current_kv_out,
            const detail::AttentionCoreCounts& size,
            std::size_t next_local, std::uint32_t position) noexcept {
  (void)next_local;
  detail::commit_ratio1_reuse_runtime_state(
      state, work, {size.d, 0, 0, size.head_dim, 0, 0}, position);
  std::copy_n(work.hidden_bf16.begin(), size.d, hidden_out.begin());
  std::copy_n(work.current_kv_bf16.begin(), size.head_dim,
              current_kv_out.begin());
  state.next_position = position + 1u;
}

}  // namespace

namespace detail {

void commit_ratio1_reuse_runtime_state(
    Ratio1ReuseAttentionRuntimeState& state,
    const Ratio1ReuseAttentionWorkspace& work,
    Ratio1ReuseAttentionShape shape, std::uint32_t position) noexcept {
  const std::size_t local = std::min<std::size_t>(position,
      kRatio1ReuseAttentionWindow - 1);
  const std::size_t next = std::min<std::size_t>(position + 1u,
      kRatio1ReuseAttentionWindow - 1);
  if (local == kRatio1ReuseAttentionWindow - 1) {
    std::memmove(state.swa_bf16.data(), state.swa_bf16.data() + shape.head_dim,
                 (local - 1) * shape.head_dim * sizeof(std::uint16_t));
  }
  std::copy_n(work.current_kv_bf16.begin(), shape.head_dim,
              state.swa_bf16.begin() + (next - 1) * shape.head_dim);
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
  const Ratio1ReuseAttentionRuntimeState snapshot = state;
  if (position >= df::core::kRopeContext ||
      snapshot.next_position > df::core::kRopeContext ||
      snapshot.next_position != position) {
    throw std::invalid_argument(
        "ratio1 reuse attention runtime position does not match valid progress");
  }
  const AttentionCoreCounts size = attention_core_counts_rows(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position, static_cast<std::size_t>(position) + 1);
  const std::size_t next_local = std::min(
      static_cast<std::size_t>(position) + 1, kRatio1ReuseAttentionWindow - 1);
  if (snapshot.swa_bf16.size() < product(next_local, size.head_dim)) {
    throw std::invalid_argument(kCapacity);
  }
  const Ratio1ReuseAttentionHistory history{
      snapshot.swa_bf16.first(product(size.local_rows, size.head_dim)),
      shared.main_packed, shared.main_scales};

  preflight_ratio1_reuse_attention_metadata(
      input_bf16, position, history, selection, params, work, hidden_out,
      current_kv_out, nullptr, shape, max_precision);
  validate_ratio1_reuse_attention_contents(
      input_bf16, position, history, selection, params, shape, max_precision);
  run_ratio1_reuse_attention_uncommitted(
      input_bf16, position, history, selection, params, work, shape,
      max_precision);
  commit(state, work, hidden_out, current_kv_out, size, next_local, position);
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
