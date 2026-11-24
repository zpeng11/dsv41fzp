#pragma once

#include "df/attn/ratio2_weights.h"
#include "df/attn/weights.h"
#include "df/core/ffn.h"

// Read-only ratio-1, Reindex and ratio-2 complete-block weight descriptors.
namespace df::block {

struct Ratio1BlockParams {
  df::attn::Ratio1AttentionSublayerParams attention;
  df::core::FfnParams ffn;
};

struct Ratio1ReuseBlockParams {
  df::attn::Ratio1ReuseAttentionSublayerParams attention;
  df::core::FfnParams ffn;
};

struct ReindexBlockParams {
  df::attn::ReindexAttentionSublayerParams attention;
  df::core::FfnParams ffn;
};

struct Ratio2BlockParams {
  df::attn::Ratio2AttentionSublayerParams attention;
  df::core::FfnParams ffn;
};

struct Ratio2ReuseBlockParams {
  df::attn::Ratio2ReuseAttentionSublayerParams attention;
  df::core::FfnParams ffn;
};

}  // namespace df::block
