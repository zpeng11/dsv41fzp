#pragma once

#include "df/attn/weights.h"
#include "df/core/weights.h"

// Read-only ratio-1 complete-block weight descriptors.
namespace df::block {

struct Ratio1BlockParams {
  df::attn::Ratio1AttentionSublayerParams attention;
  df::core::FfnParams ffn;
};

struct Ratio1ReuseBlockParams {
  df::attn::Ratio1ReuseAttentionSublayerParams attention;
  df::core::FfnParams ffn;
};

}  // namespace df::block
