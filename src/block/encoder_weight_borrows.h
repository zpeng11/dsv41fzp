#pragma once

#include "df/block/encoder_group.h"

#include <cstddef>
#include <span>
#include <stdexcept>

// P0077 encoder weight-borrow preflight. It checks only nonempty payload
// pointers and the expert descriptor count before the session binds weights;
// shapes and encodings stay with validate_binding.
namespace df::block::detail {

template <class T>
inline void require_weight_payload(std::span<T> values) {
  if (!values.empty() && values.data() == nullptr)
    throw std::invalid_argument("encoder group weight payload is null");
}

inline void require_weight_payload(const df::quant::ExpertMatrix& matrix) {
  require_weight_payload(matrix.w_packed);
  require_weight_payload(matrix.scale_b);
}

inline void require_weight_payload(const df::quant::SharedExpertMatrix& matrix) {
  require_weight_payload(matrix.w_codes);
  require_weight_payload(matrix.scale_b);
}

inline void require_hc(const df::core::HcParams& params) {
  require_weight_payload(params.fn_bits);
  require_weight_payload(params.scale_bits);
  require_weight_payload(params.base_bits);
}

inline void require_norms(
    const df::core::AttentionProjectionParams& projection) {
  require_weight_payload(projection.q_norm_weight);
  require_weight_payload(projection.kv_norm_weight);
}

inline void require_output_bf16(
    const df::core::AttentionOutputProjectionParams& projection) {
  require_weight_payload(projection.wo_a.weight_bf16);
}

inline void require_ffn(const df::core::FfnParams& params,
                        std::size_t expert_count) {
  require_hc(params.hc);
  require_weight_payload(params.norm_weight);
  require_weight_payload(params.gate.weight_bf16);
  require_weight_payload(params.bias);
  if (params.bias_vl) require_weight_payload(*params.bias_vl);
  require_weight_payload(params.shared_w1);
  require_weight_payload(params.shared_w2);
  require_weight_payload(params.shared_w3);
  if (params.experts.size() != expert_count || params.experts.data() == nullptr)
    throw std::invalid_argument("encoder group expert descriptor count is wrong");
  for (const auto& expert : params.experts) {
    require_weight_payload(expert.w1);
    require_weight_payload(expert.w2);
    require_weight_payload(expert.w3);
  }
}

inline void require_swa(const df::block::SwaBlockParams& params,
                        std::size_t expert_count) {
  require_hc(params.attention.hc);
  require_weight_payload(params.attention.norm_weight);
  require_norms(params.attention.attention.projection);
  require_output_bf16(params.attention.attention.output_projection);
  require_weight_payload(params.attention.attention.sink);
  require_ffn(params.ffn, expert_count);
}

inline void require_full(const df::block::Ratio2BlockParams& params,
                         std::size_t expert_count) {
  const auto& runtime = params.attention.attention;
  require_hc(params.attention.hc);
  require_weight_payload(params.attention.norm_weight);
  require_weight_payload(runtime.compressor.wkv_weight_bf16);
  require_weight_payload(runtime.compressor.wgate_weight_bf16);
  require_weight_payload(runtime.compressor.norm_weight_bf16);
  require_weight_payload(runtime.compressed_kv.wk_weight_bf16);
  require_weight_payload(runtime.compressed_kv.k_norm_weight_bf16);
  require_norms(runtime.attention.projection);
  require_weight_payload(runtime.attention.indexer.weights_proj_bf16);
  require_output_bf16(runtime.attention.output_projection);
  require_weight_payload(runtime.attention.sink);
  require_ffn(params.ffn, expert_count);
}

inline void require_reuse(const df::block::Ratio2ReuseBlockParams& params,
                          std::size_t expert_count) {
  require_hc(params.attention.hc);
  require_weight_payload(params.attention.norm_weight);
  require_norms(params.attention.attention.projection);
  require_output_bf16(params.attention.attention.output_projection);
  require_weight_payload(params.attention.attention.sink);
  require_ffn(params.ffn, expert_count);
}

// The pair layout binds only layer.14 Full and layer.15 Reuse; the all layout
// binds every layer's block weights. Engram borrows stay with
// validate_engram_weights.
inline void validate_encoder_weight_borrows(
    const df::block::EncoderGroupWeights& weights, bool pair14,
    std::size_t expert_count) {
  if (pair14) {
    require_full(weights.full[2], expert_count);
    require_reuse(weights.reuse[10], expert_count);
    return;
  }
  for (const auto& swa : weights.swa) require_swa(swa, expert_count);
  for (const auto& full : weights.full) require_full(full, expert_count);
  for (const auto& reuse : weights.reuse) require_reuse(reuse, expert_count);
}

}  // namespace df::block::detail
