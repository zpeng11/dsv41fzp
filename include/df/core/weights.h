#pragma once

#include "df/quant/weights.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// Read-only core weight descriptors. Every payload is borrowed and stays stable
// for the lifetime of its consumer.
namespace df::core {

struct HcParams {
  std::size_t dim;
  std::span<const std::uint32_t> fn_bits;
  std::span<const std::uint32_t> scale_bits;
  std::span<const std::uint32_t> base_bits;
};

struct GateMatrix {
  std::size_t n;
  std::size_t k;
  std::span<const std::uint16_t> weight_bf16;
};

struct RoutedExpert {
  df::quant::ExpertMatrix w1;
  df::quant::ExpertMatrix w2;
  df::quant::ExpertMatrix w3;
};

struct Bf16GroupedMatrix {
  std::size_t g, n, k;
  std::span<const std::uint16_t> weight_bf16;
};

struct AttentionProjectionParams {
  df::quant::Fp8Matrix wq_a, wq_b, wkv;
  std::span<const std::uint16_t> q_norm_weight, kv_norm_weight;
};

struct AttentionOutputProjectionParams {
  Bf16GroupedMatrix wo_a;
  df::quant::Fp8Matrix wo_b;
};

struct FfnParams {
  HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  GateMatrix gate;
  std::span<const std::uint32_t> bias;
  std::span<const RoutedExpert> experts;
  df::quant::SharedExpertMatrix shared_w1;
  df::quant::SharedExpertMatrix shared_w2;
  df::quant::SharedExpertMatrix shared_w3;
  bool image_token = false;
  std::optional<std::span<const std::uint32_t>> bias_vl = std::nullopt;
};

}  // namespace df::core
