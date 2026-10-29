#pragma once

#include "df/attn/compressed_attention_runtime.h"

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

}  // namespace df::attn::detail
