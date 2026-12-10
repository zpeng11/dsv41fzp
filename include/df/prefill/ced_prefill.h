#pragma once

#include "df/attn/engram_lookup.h"
#include "df/block/model_forward.h"

#include <array>
#include <cstdint>
#include <span>

// CED encoder-only prefill and decoder SWA bounded replay (D0069).
// Validates public configuration and session preconditions at entry.
namespace df::prefill {

enum class CedPrefillPhase : std::uint8_t {
  exact,
  prefix_kv_only,
  replay_warmup,
  replay_tail,
};

struct CedPrefillConfig {
  bool enabled = false;
  std::uint32_t replay_window = 128;
  std::uint32_t chunk_size = 64;
};

struct CedPrefillStats {
  bool used_ced = false;
  std::uint32_t replay_window = 0;
  std::uint32_t skipped_tokens = 0;
  std::uint32_t replayed_tokens = 0;
  std::uint32_t logits_start_step = 0;
  std::uint64_t prefix_nanos = 0;
  std::uint64_t replay_nanos = 0;
};

struct CedPrefillStepEvent {
  std::uint32_t prompt_index = 0;
  std::uint32_t position = 0;
  std::uint32_t token_id = 0;
  CedPrefillPhase phase = CedPrefillPhase::exact;
  std::array<df::attn::EngramRows, 2> engram_rows{};
  const df::block::ModelStepResult* result = nullptr;
  std::uint64_t lookup_nanos = 0;
  std::uint64_t model_nanos = 0;
};

struct CedPrefillCallbacks {
  void* context = nullptr;
  bool (*should_cancel)(void* context, std::uint32_t prompt_index) = nullptr;
  void (*wrap_step)(void* context, std::uint32_t prompt_index,
                    CedPrefillPhase phase, void (*run)(void*),
                    void* step_ctx) = nullptr;
  bool (*after_step)(void* context, const CedPrefillStepEvent& event) = nullptr;
};

struct CedPrefillResult {
  bool completed = false;
  bool cancelled = false;
  df::block::ModelStepResult last_step{};
  CedPrefillStats stats{};
};

// Reads DF_CED_PREFILL, DF_CED_REPLAY_WINDOW and DF_CED_CHUNK_SIZE.
CedPrefillConfig ced_prefill_config_from_env();

// Executes prompt prefill in chunks. When enabled and tokens.size() exceeds
// replay_window, prefix tokens run encoder 0..19 + layer-20 KV-only projection
// and only the trailing replay_window tokens run decoder layers 20..39.
CedPrefillResult ced_prefill(df::block::ModelSession& session,
                             df::attn::EngramLookup& lookup,
                             std::span<const std::uint32_t> tokens,
                             CedPrefillConfig config,
                             CedPrefillCallbacks callbacks = {});

}  // namespace df::prefill
