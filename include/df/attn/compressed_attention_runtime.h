#pragma once

#include "df/attn/compressed_attention.h"
#include "df/attn/compressed_attention_selection.h"
#include "df/attn/compressed_kv.h"
#include "df/attn/compressor.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0053 single-sequence cross-step state for full compressed attention under
// docs/COMPRESSED_ATTENTION_RUNTIME.md. One call advances exactly one token:
// it runs Compressor, completes a compressed row on odd positions, consumes the
// visible history through the shared attention core, and commits the next state
// only after every external and storage check has passed. All payloads are
// caller-owned raw bits; the ordinary entry fixes the complete model shape.
namespace df::attn {

struct CompressedAttentionRuntimeState {
  std::uint32_t next_position;
  std::span<std::uint32_t> pending_kv_bits, pending_score_bits;
  CompressedKvRows compressed;
  std::span<std::uint16_t> swa_bf16;
};

struct CompressedAttentionRuntimeParams {
  CompressorParams compressor;
  CompressedKvParams compressed_kv;
  CompressedAttentionParams attention;
};

struct CompressedAttentionRuntimeWorkspace {
  CompressorWorkspace compressor;
  CompressedKvWorkspace compressed_kv;
  CompressedAttentionWorkspace attention;
  std::span<std::uint32_t> next_pending_kv_bits, next_pending_score_bits;
  std::span<std::uint16_t> latent_bf16;
  CompressedKvRows new_rows;
  std::span<std::uint16_t> hidden_bf16, current_kv_bf16;
};

// Advances one token. On success state.next_position == position + 1 and
// hidden_out/current_kv_out receive the D- and L-element formal prefixes.
// External rejection throws std::invalid_argument and leaves caller storage
// unchanged; a numerical-domain failure may change only effective workspace
// prefixes; certification exhaustion throws std::runtime_error.
void compressed_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out);

// P0054 published variant. On success the returned descriptor reports this
// step's position, its visible compressed row count and the first M entries of
// selected_out, which must have capacity at least M. The old entry is unchanged.
CompressedAttentionSelection compressed_attention_step_publish(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    std::span<std::int32_t> selected_out);

}  // namespace df::attn
