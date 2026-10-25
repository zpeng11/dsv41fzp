#pragma once

#include "df/quant/fp8_linear.h"

#include <cstdint>
#include <span>

// P0045 fixed layer.1 single-token Engram consumption under docs/ENGRAM.md.
// Descriptors are copied by value and payloads are borrowed. Caller-owned
// workspaces cover row dequantization, the wkv projection and the FP32 merge;
// only the H*D BF16 residual prefix of out is written. Failures reject before
// writing caller storage, or leave only workspace prefixes changed.
namespace df::attn {

struct EngramRows {
  std::span<const std::int64_t> hash_ids;
  std::span<const std::uint8_t> w_codes;
  std::span<const std::uint8_t> scales;
};

struct EngramParams {
  EngramRows rows;
  df::quant::Fp8Matrix wkv;
  std::span<const std::uint16_t> q_weight_bf16;
  std::span<const std::uint16_t> k_weight_bf16;
};

struct EngramWorkspace {
  std::span<std::uint16_t> rows_bf16;
  df::quant::Fp8LinearWorkspace wkv_linear;
  std::span<std::uint16_t> kv_bf16;
  std::span<std::uint32_t> merged_bits;
};

void engram_consume(std::span<const std::uint16_t> residual_bf16,
                    EngramParams params, EngramWorkspace work,
                    std::span<std::uint16_t> out);

}  // namespace df::attn
