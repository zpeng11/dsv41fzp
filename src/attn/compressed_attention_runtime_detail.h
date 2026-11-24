#pragma once

#include "df/attn/compressed_attention_runtime.h"
#include "df/attn/compressed_attention_selection.h"

#include "compressed_attention_detail.h"

#include <cstdint>
#include <span>

// P0053 private same-core observation boundary. The runtime trace reports only
// the latent produced by this step's Compressor (empty on even positions) and
// the slots actually selected by this step's attention core.
namespace df::attn::detail {

struct CompressedAttentionRuntimeTrace {
  std::span<std::uint16_t> latent_bf16;
  std::span<std::int32_t> selected;
};

// P0054 publish observation: the formal selection is a return value, so only
// the latent is observed.
struct CompressedAttentionPublishTrace {
  std::span<std::uint16_t> latent_bf16;
};

// P0077 local commit seam. The staged step writes only these buffers; the
// caller commits them into the state after its FFN half succeeds. new_rows is
// one row and is read only on odd positions.
struct CompressedAttentionRuntimeStaging {
  std::span<std::uint32_t> pending_kv_bits, pending_score_bits;
  CompressedKvRows new_rows;
  std::span<std::uint16_t> hidden_bf16, current_kv_bf16;
  std::span<std::int32_t> selected;
};

// Runs one token into staging without changing the state. The commit entry then
// copies the already-computed pending projection, generated row and local
// window into the state.
void run_compressed_attention_runtime_uncommitted(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    const CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    CompressedAttentionRuntimeStaging staging,
    CompressedAttentionShape shape = kCompressedAttentionModelShape,
    unsigned max_precision = 12288, bool parameters_bound = true);

void commit_compressed_attention_runtime(
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeStaging staging,
    CompressedAttentionShape shape, std::uint32_t position) noexcept;

// Copies the staged current KV and selection to the formal outputs and returns
// the selection descriptor for this position.
CompressedAttentionSelection publish_compressed_attention_runtime(
    CompressedAttentionRuntimeStaging staging,
    std::span<std::uint16_t> current_kv_out,
    std::span<std::int32_t> selected_out,
    CompressedAttentionShape shape, std::uint32_t position) noexcept;

// Ordinary and observing entries share one core. max_precision accepts 1
// through 12288; the public entry passes 12288.
void evaluate_compressed_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const CompressedAttentionRuntimeTrace* trace = nullptr,
    CompressedAttentionShape shape = kCompressedAttentionModelShape,
    unsigned max_precision = 12288);

void trace_compressed_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    CompressedAttentionRuntimeTrace trace,
    CompressedAttentionShape shape = kCompressedAttentionModelShape,
    unsigned max_precision = 12288);

// P0054 published step. selected_out has capacity at least M; only its first M
// entries are written, by the indexer. The returned descriptor borrows
// selected_out.first(M) and reports position and visible rows by value.
CompressedAttentionSelection evaluate_compressed_attention_step_publish(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    std::span<std::int32_t> selected_out,
    const CompressedAttentionPublishTrace* trace = nullptr,
    CompressedAttentionShape shape = kCompressedAttentionModelShape,
    unsigned max_precision = 12288);

CompressedAttentionSelection trace_compressed_attention_step_publish(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    std::span<std::int32_t> selected_out,
    CompressedAttentionPublishTrace trace,
    CompressedAttentionShape shape = kCompressedAttentionModelShape,
    unsigned max_precision = 12288);

}  // namespace df::attn::detail
