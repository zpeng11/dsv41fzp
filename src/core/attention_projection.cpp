#include "df/core/attention_projection.h"

#include "../profile.h"
#include "attention_projection_detail.h"
#include "../quant/fp8_linear_detail.h"
#include "mhc_detail.h"

#include <algorithm>
#include <cassert>
#include <stdexcept>

namespace df::core {
namespace {

using Shape = detail::AttentionProjectionShape;
using Trace = detail::AttentionProjectionTrace;
constexpr Shape kModelShape{kAttentionDim, kAttentionRank, kAttentionHeads, kAttentionHeadDim};

template <class T>
bool holds(std::span<T> values, std::size_t required) {
  return values.size() >= required;
}

// Each FP8 linear and RMSNorm stage checks the encodings it consumes; the formal
// outputs are written only after both branches succeed.
void evaluate(std::span<const std::uint16_t> input, AttentionProjectionParams params,
              AttentionProjectionWorkspace work, std::span<std::uint16_t> q_out,
              std::span<std::uint16_t> kv_out, std::span<std::uint16_t>* qr_out,
              const Trace* trace, Shape shape, bool parameters_bound) {
  const std::size_t q_count = shape.heads * shape.head_dim;
  assert(input.size() == shape.d && params.q_norm_weight.size() == shape.r &&
         params.kv_norm_weight.size() == shape.head_dim);
  assert(params.wq_a.n == shape.r && params.wq_a.k == shape.d && params.wq_b.n == q_count &&
         params.wq_b.k == shape.r && params.wkv.n == shape.head_dim && params.wkv.k == shape.d);
  assert(holds(work.q_a_linear.input_codes, shape.d) &&
         holds(work.q_a_linear.input_scales, shape.d / 32) &&
         holds(work.q_b_linear.input_codes, shape.r) &&
         holds(work.q_b_linear.input_scales, shape.r / 32) &&
         holds(work.kv_linear.input_codes, shape.d) &&
         holds(work.kv_linear.input_scales, shape.d / 32) &&
         holds(work.q_norm.normalized_bits, shape.r) && holds(work.q_norm.weighted_bits, shape.r) &&
         holds(work.kv_norm.normalized_bits, shape.head_dim) &&
         holds(work.kv_norm.weighted_bits, shape.head_dim));
  assert(holds(work.q_a_bf16, shape.r) && holds(work.qr_bf16, shape.r) &&
         holds(work.kv_projected_bf16, shape.head_dim) && holds(work.q_bf16, q_count) &&
         holds(work.kv_bf16, shape.head_dim));
  assert(holds(q_out, q_count) && holds(kv_out, shape.head_dim) &&
         (qr_out == nullptr || holds(*qr_out, shape.r)));
  assert(trace == nullptr ||
         (holds(trace->q_a_codes, shape.d) && holds(trace->q_a_scales, shape.d / 32) &&
          holds(trace->q_a_bf16, shape.r) && holds(trace->qr_bf16, shape.r) &&
          holds(trace->q_b_codes, shape.r) && holds(trace->q_b_scales, shape.r / 32) &&
          holds(trace->kv_codes, shape.d) && holds(trace->kv_scales, shape.d / 32) &&
          holds(trace->kv_projected_bf16, shape.head_dim)));

  const auto q_a = work.q_a_bf16.first(shape.r);
  const auto qr = work.qr_bf16.first(shape.r);
  const auto v = work.kv_projected_bf16.first(shape.head_dim);
  const auto q = work.q_bf16.first(q_count);
  const auto kv = work.kv_bf16.first(shape.head_dim);
  const auto linear_work = [](df::quant::Fp8LinearWorkspace value, std::size_t size) {
    return df::quant::Fp8LinearWorkspace{value.input_codes.first(size),
                                        value.input_scales.first(size / 32)};
  };
  const auto norm_work = [](RmsNormWorkspace value, std::size_t size) {
    return RmsNormWorkspace{value.normalized_bits.first(size), value.weighted_bits.first(size)};
  };
  // P0077 construction-bound seam: bound callers validated the fixed matrices,
  // scales and norm weights once at construction, so these stages take the narrow
  // leaves. Both paths run the same core and publish q/kv/qr only after success.
  const auto fp8_stage = [parameters_bound](std::span<const std::uint16_t> stage_input,
                                            df::quant::Fp8Matrix matrix,
                                            df::quant::Fp8LinearWorkspace stage_work,
                                            std::span<std::uint16_t> stage_out) {
    if (parameters_bound) {
      df::quant::detail::run_fp8_linear(stage_input, matrix, stage_work, stage_out);
    } else {
      df::quant::fp8_linear(stage_input, matrix, stage_work, stage_out);
    }
  };
  const auto norm_stage = [parameters_bound](std::span<const std::uint16_t> stage_input,
                                             std::span<const std::uint16_t> weight,
                                             RmsNormWorkspace stage_work,
                                             std::span<std::uint16_t> stage_out) {
    if (parameters_bound) {
      detail::run_rms_norm(stage_input, weight, stage_work, stage_out);
    } else {
      rms_norm(stage_input, weight, stage_work, stage_out);
    }
  };
  {
    profile::Scope scope(profile::Component::attention_projection);
    fp8_stage(input, params.wq_a, linear_work(work.q_a_linear, shape.d), q_a);
    norm_stage(q_a, params.q_norm_weight, norm_work(work.q_norm, shape.r), qr);
    fp8_stage(qr, params.wq_b, linear_work(work.q_b_linear, shape.r), q);
    fp8_stage(input, params.wkv, linear_work(work.kv_linear, shape.d), v);
    norm_stage(v, params.kv_norm_weight, norm_work(work.kv_norm, shape.head_dim), kv);
  }

  std::copy(q.begin(), q.end(), q_out.begin());
  std::copy(kv.begin(), kv.end(), kv_out.begin());
  if (qr_out != nullptr) {
    std::copy(qr.begin(), qr.end(), qr_out->begin());
  }
  if (trace != nullptr) {
    std::copy_n(work.q_a_linear.input_codes.begin(), shape.d, trace->q_a_codes.begin());
    std::copy_n(work.q_a_linear.input_scales.begin(), shape.d / 32, trace->q_a_scales.begin());
    std::copy(q_a.begin(), q_a.end(), trace->q_a_bf16.begin());
    std::copy(qr.begin(), qr.end(), trace->qr_bf16.begin());
    std::copy_n(work.q_b_linear.input_codes.begin(), shape.r, trace->q_b_codes.begin());
    std::copy_n(work.q_b_linear.input_scales.begin(), shape.r / 32, trace->q_b_scales.begin());
    std::copy_n(work.kv_linear.input_codes.begin(), shape.d, trace->kv_codes.begin());
    std::copy_n(work.kv_linear.input_scales.begin(), shape.d / 32, trace->kv_scales.begin());
    std::copy(v.begin(), v.end(), trace->kv_projected_bf16.begin());
  }
}

}  // namespace

namespace detail {

std::size_t check_attention_projection_shape(AttentionProjectionShape shape) {
  constexpr std::size_t statistic_limit = std::size_t{1} << 24;
  if (shape.d == 0 || shape.r == 0 || shape.head_dim == 0 || shape.heads == 0 ||
      shape.d % 32 != 0 || shape.r % 32 != 0 || shape.head_dim % 32 != 0 ||
      shape.r > statistic_limit || shape.head_dim > statistic_limit) {
    throw std::invalid_argument("attention projection shape is invalid");
  }
  return shape.heads * shape.head_dim;
}

void trace_attention_projection(std::span<const std::uint16_t> input,
                                AttentionProjectionParams params,
                                AttentionProjectionWorkspace work,
                                std::span<std::uint16_t> q_out,
                                std::span<std::uint16_t> kv_out,
                                AttentionProjectionTrace trace) {
  evaluate(input, params, work, q_out, kv_out, nullptr, &trace, kModelShape, false);
}

void attention_projection_for_shape(std::span<const std::uint16_t> input,
                                    AttentionProjectionParams params,
                                    AttentionProjectionWorkspace work,
                                    std::span<std::uint16_t> q_out,
                                    std::span<std::uint16_t> kv_out,
                                    AttentionProjectionShape shape,
                                    bool parameters_bound) {
  evaluate(input, params, work, q_out, kv_out, nullptr, nullptr, shape, parameters_bound);
}

void attention_projection_with_qr_for_shape(std::span<const std::uint16_t> input,
                                            AttentionProjectionParams params,
                                            AttentionProjectionWorkspace work,
                                            std::span<std::uint16_t> q_out,
                                            std::span<std::uint16_t> kv_out,
                                            std::span<std::uint16_t> qr_out,
                                            AttentionProjectionShape shape,
                                            bool parameters_bound) {
  evaluate(input, params, work, q_out, kv_out, &qr_out, nullptr, shape, parameters_bound);
}

void trace_attention_projection_for_shape(std::span<const std::uint16_t> input,
                                          AttentionProjectionParams params,
                                          AttentionProjectionWorkspace work,
                                          std::span<std::uint16_t> q_out,
                                          std::span<std::uint16_t> kv_out,
                                          AttentionProjectionTrace trace,
                                          AttentionProjectionShape shape) {
  evaluate(input, params, work, q_out, kv_out, nullptr, &trace, shape, false);
}

}  // namespace detail

void attention_projection(std::span<const std::uint16_t> input,
                          AttentionProjectionParams params,
                          AttentionProjectionWorkspace work,
                          std::span<std::uint16_t> q_out,
                          std::span<std::uint16_t> kv_out) {
  evaluate(input, params, work, q_out, kv_out, nullptr, nullptr, kModelShape, false);
}

}  // namespace df::core
