#pragma once

#include "df/core/weights.h"
#include "df/quant/weights.h"

#include <span>

// Read-only ratio-1 and Reindex attention weight descriptors. Every payload is
// borrowed and stays stable for the lifetime of its consumer.
namespace df::attn {

struct Ratio1KvParams {
  std::span<const std::uint16_t> wkv_weight_bf16, norm_weight_bf16;
  std::span<const std::uint16_t> wk_weight_bf16, k_norm_weight_bf16;
};

struct FullIndexerParams {
  df::quant::Fp8Matrix wq_b;
  std::span<const std::uint16_t> weights_proj_bf16;
};

struct Ratio1AttentionParams {
  df::core::AttentionProjectionParams projection;
  FullIndexerParams indexer;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};

struct Ratio1AttentionRuntimeParams {
  Ratio1KvParams kv;
  Ratio1AttentionParams attention;
};

struct Ratio1AttentionSublayerParams {
  df::core::HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  Ratio1AttentionRuntimeParams attention;
};

struct Ratio1ReuseAttentionParams {
  df::core::AttentionProjectionParams projection;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};

struct Ratio1ReuseAttentionSublayerParams {
  df::core::HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  Ratio1ReuseAttentionParams attention;
};

struct ReindexAttentionParams {
  df::core::AttentionProjectionParams projection;
  FullIndexerParams indexer;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};

struct ReindexAttentionSublayerParams {
  df::core::HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  ReindexAttentionParams attention;
};

}  // namespace df::attn
