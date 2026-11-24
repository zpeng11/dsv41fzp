#pragma once

#include "df/attn/compressed_attention_runtime.h"
#include "df/attn/reuse_compressed_attention.h"
#include "df/core/weights.h"

#include <span>

// P0077 read-only ratio-2 residual-sublayer weight descriptors. Data
// descriptions only; the compute entries live with the internal Blocks.
namespace df::attn {

struct Ratio2AttentionSublayerParams {
  df::core::HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  CompressedAttentionRuntimeParams attention;
};

struct Ratio2ReuseAttentionSublayerParams {
  df::core::HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  ReuseCompressedAttentionParams attention;
};

}  // namespace df::attn
