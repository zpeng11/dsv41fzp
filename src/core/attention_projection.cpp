#include "df/core/attention_projection.h"

#include "attention_projection_detail.h"
#include "mhc_detail.h"
#include "../quant/detail.h"
#include "../quant/fp8_linear_detail.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace df::core {
namespace {

using ConstBytes = std::span<const std::byte>;
using MutableBytes = std::span<std::byte>;
using Shape = detail::AttentionProjectionShape;
using Trace = detail::AttentionProjectionTrace;
constexpr Shape kModelShape{kAttentionDim, kAttentionRank, kAttentionHeads, kAttentionHeadDim};

std::size_t checked_product(std::size_t a, std::size_t b) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::invalid_argument("attention projection count overflows size_t");
  }
  return a * b;
}

template <class T>
void check_range(std::span<T> values) {
  detail::check_mhc_range(reinterpret_cast<std::uintptr_t>(values.data()),
                          values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("attention projection nonempty span is null");
  }
}

template <class T>
void check_capacity(std::span<T> values, std::size_t required) {
  check_range(values);
  if (values.size() < required) {
    throw std::invalid_argument("attention projection capacity is too small");
  }
}

void disjoint(ConstBytes a, MutableBytes b) {
  df::quant::detail::require_disjoint(a, a.size(), b, b.size());
}

std::array<ConstBytes, 9> reads(std::span<const std::uint16_t> input,
                              const AttentionProjectionParams& params) {
  return {std::as_bytes(input), std::as_bytes(params.q_norm_weight),
          std::as_bytes(params.kv_norm_weight), std::as_bytes(params.wq_a.w_codes),
          std::as_bytes(params.wq_a.scale_b), std::as_bytes(params.wq_b.w_codes),
          std::as_bytes(params.wq_b.scale_b), std::as_bytes(params.wkv.w_codes),
          std::as_bytes(params.wkv.scale_b)};
}

void validate_metadata(std::span<const std::uint16_t> input,
                       const AttentionProjectionParams& params,
                       const AttentionProjectionWorkspace& work,
                       std::span<std::uint16_t> q_out,
                       std::span<std::uint16_t> kv_out,
                       std::span<std::uint16_t>* qr_out, const Trace* trace,
                       Shape shape, std::size_t q_count) {
  check_range(input);
  check_range(params.q_norm_weight);
  check_range(params.kv_norm_weight);
  if (input.size() != shape.d || params.q_norm_weight.size() != shape.r ||
      params.kv_norm_weight.size() != shape.head_dim ||
      params.wq_a.n != shape.r || params.wq_a.k != shape.d ||
      params.wq_b.n != q_count || params.wq_b.k != shape.r ||
      params.wkv.n != shape.head_dim || params.wkv.k != shape.d) {
    throw std::invalid_argument("attention projection parameter shapes do not match");
  }
  for (const auto matrix : {params.wq_a, params.wq_b, params.wkv}) {
    check_range(matrix.w_codes);
    check_range(matrix.scale_b);
    df::quant::detail::validate_fp8_matrix(matrix);
  }
  check_capacity(work.q_a_linear.input_codes, shape.d);
  check_capacity(work.q_a_linear.input_scales, shape.d / 32);
  check_capacity(work.q_b_linear.input_codes, shape.r);
  check_capacity(work.q_b_linear.input_scales, shape.r / 32);
  check_capacity(work.kv_linear.input_codes, shape.d);
  check_capacity(work.kv_linear.input_scales, shape.d / 32);
  check_capacity(work.q_norm.normalized_bits, shape.r);
  check_capacity(work.q_norm.weighted_bits, shape.r);
  check_capacity(work.kv_norm.normalized_bits, shape.head_dim);
  check_capacity(work.kv_norm.weighted_bits, shape.head_dim);
  check_capacity(work.q_a_bf16, shape.r);
  check_capacity(work.qr_bf16, shape.r);
  check_capacity(work.kv_projected_bf16, shape.head_dim);
  check_capacity(work.q_bf16, q_count);
  check_capacity(work.kv_bf16, shape.head_dim);
  check_capacity(q_out, q_count);
  check_capacity(kv_out, shape.head_dim);
  if (qr_out != nullptr) {
    check_capacity(*qr_out, shape.r);
  }
  if (trace != nullptr) {
    check_capacity(trace->q_a_codes, shape.d);
    check_capacity(trace->q_a_scales, shape.d / 32);
    check_capacity(trace->q_a_bf16, shape.r);
    check_capacity(trace->qr_bf16, shape.r);
    check_capacity(trace->q_b_codes, shape.r);
    check_capacity(trace->q_b_scales, shape.r / 32);
    check_capacity(trace->kv_codes, shape.d);
    check_capacity(trace->kv_scales, shape.d / 32);
    check_capacity(trace->kv_projected_bf16, shape.head_dim);
  }
}

std::array<MutableBytes, 15> workspace_prefixes(
    const AttentionProjectionWorkspace& work, Shape shape, std::size_t q_count) {
  return {std::as_writable_bytes(work.q_a_linear.input_codes.first(shape.d)),
          std::as_writable_bytes(work.q_a_linear.input_scales.first(shape.d / 32)),
          std::as_writable_bytes(work.q_b_linear.input_codes.first(shape.r)),
          std::as_writable_bytes(work.q_b_linear.input_scales.first(shape.r / 32)),
          std::as_writable_bytes(work.kv_linear.input_codes.first(shape.d)),
          std::as_writable_bytes(work.kv_linear.input_scales.first(shape.d / 32)),
          std::as_writable_bytes(work.q_norm.normalized_bits.first(shape.r)),
          std::as_writable_bytes(work.q_norm.weighted_bits.first(shape.r)),
          std::as_writable_bytes(work.kv_norm.normalized_bits.first(shape.head_dim)),
          std::as_writable_bytes(work.kv_norm.weighted_bits.first(shape.head_dim)),
          std::as_writable_bytes(work.q_a_bf16.first(shape.r)),
          std::as_writable_bytes(work.qr_bf16.first(shape.r)),
          std::as_writable_bytes(work.kv_projected_bf16.first(shape.head_dim)),
          std::as_writable_bytes(work.q_bf16.first(q_count)),
          std::as_writable_bytes(work.kv_bf16.first(shape.head_dim))};
}

void validate_storage(std::span<const std::uint16_t> input,
                      const AttentionProjectionParams& params,
                      const AttentionProjectionWorkspace& work,
                      std::span<std::uint16_t> q_out,
                      std::span<std::uint16_t> kv_out,
                      std::span<std::uint16_t>* qr_out, const Trace* trace,
                      Shape shape, std::size_t q_count) {
  const auto readonly = reads(input, params);
  const auto scratch = workspace_prefixes(work, shape, q_count);
  std::array<MutableBytes, 12> full{}, prefix{};
  std::size_t count = 0;
  const auto add_output = [&](auto values, std::size_t size) {
    full[count] = std::as_writable_bytes(values);
    prefix[count++] = std::as_writable_bytes(values.first(size));
  };
  add_output(q_out, q_count);
  add_output(kv_out, shape.head_dim);
  if (qr_out != nullptr) {
    add_output(*qr_out, shape.r);
  }
  if (trace != nullptr) {
    add_output(trace->q_a_codes, shape.d);
    add_output(trace->q_a_scales, shape.d / 32);
    add_output(trace->q_a_bf16, shape.r);
    add_output(trace->qr_bf16, shape.r);
    add_output(trace->q_b_codes, shape.r);
    add_output(trace->q_b_scales, shape.r / 32);
    add_output(trace->kv_codes, shape.d);
    add_output(trace->kv_scales, shape.d / 32);
    add_output(trace->kv_projected_bf16, shape.head_dim);
  }
  for (std::size_t i = 0; i < scratch.size(); ++i) {
    for (const auto read : readonly) disjoint(read, scratch[i]);
    for (std::size_t j = 0; j < i; ++j) disjoint(scratch[j], scratch[i]);
    for (std::size_t j = 0; j < count; ++j) disjoint(scratch[i], full[j]);
  }
  for (std::size_t i = 0; i < count; ++i) {
    for (const auto read : readonly) disjoint(read, prefix[i]);
    for (std::size_t j = 0; j < i; ++j) disjoint(full[j], full[i]);
  }
}

void require_finite(std::span<const std::uint16_t> values) {
  for (const auto value : values) {
    if ((value & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("attention projection requires finite external BF16");
    }
  }
}

void evaluate(std::span<const std::uint16_t> input, AttentionProjectionParams params,
              AttentionProjectionWorkspace work, std::span<std::uint16_t> q_out,
              std::span<std::uint16_t> kv_out, std::span<std::uint16_t>* qr_out,
              const Trace* trace, Shape shape) {
  const std::size_t q_count = detail::check_attention_projection_shape(shape);
  validate_metadata(input, params, work, q_out, kv_out, qr_out, trace, shape, q_count);
  validate_storage(input, params, work, q_out, kv_out, qr_out, trace, shape, q_count);
  require_finite(input);
  require_finite(params.q_norm_weight);
  require_finite(params.kv_norm_weight);
  for (const auto matrix : {params.wq_a, params.wq_b, params.wkv}) {
    df::quant::detail::validate_fp8_matrix_contents(matrix);
  }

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
  df::quant::fp8_linear(input, params.wq_a, linear_work(work.q_a_linear, shape.d), q_a);
  rms_norm(q_a, params.q_norm_weight, norm_work(work.q_norm, shape.r), qr);
  df::quant::fp8_linear(qr, params.wq_b, linear_work(work.q_b_linear, shape.r), q);
  df::quant::fp8_linear(input, params.wkv, linear_work(work.kv_linear, shape.d), v);
  rms_norm(v, params.kv_norm_weight, norm_work(work.kv_norm, shape.head_dim), kv);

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
  const std::size_t q_count = checked_product(shape.heads, shape.head_dim);
  checked_product(shape.r, shape.d);
  checked_product(q_count, shape.r);
  checked_product(shape.head_dim, shape.d);
  checked_product(shape.d, sizeof(std::uint16_t));
  checked_product(q_count, sizeof(std::uint16_t));
  return q_count;
}

void trace_attention_projection(std::span<const std::uint16_t> input,
                                AttentionProjectionParams params,
                                AttentionProjectionWorkspace work,
                                std::span<std::uint16_t> q_out,
                                std::span<std::uint16_t> kv_out,
                                AttentionProjectionTrace trace) {
  evaluate(input, params, work, q_out, kv_out, nullptr, &trace, kModelShape);
}

void attention_projection_for_shape(std::span<const std::uint16_t> input,
                                    AttentionProjectionParams params,
                                    AttentionProjectionWorkspace work,
                                    std::span<std::uint16_t> q_out,
                                    std::span<std::uint16_t> kv_out,
                                    AttentionProjectionShape shape) {
  evaluate(input, params, work, q_out, kv_out, nullptr, nullptr, shape);
}

void attention_projection_with_qr_for_shape(std::span<const std::uint16_t> input,
                                            AttentionProjectionParams params,
                                            AttentionProjectionWorkspace work,
                                            std::span<std::uint16_t> q_out,
                                            std::span<std::uint16_t> kv_out,
                                            std::span<std::uint16_t> qr_out,
                                            AttentionProjectionShape shape) {
  evaluate(input, params, work, q_out, kv_out, &qr_out, nullptr, shape);
}

void trace_attention_projection_for_shape(std::span<const std::uint16_t> input,
                                          AttentionProjectionParams params,
                                          AttentionProjectionWorkspace work,
                                          std::span<std::uint16_t> q_out,
                                          std::span<std::uint16_t> kv_out,
                                          AttentionProjectionTrace trace,
                                          AttentionProjectionShape shape) {
  evaluate(input, params, work, q_out, kv_out, nullptr, &trace, shape);
}

}  // namespace detail

void attention_projection(std::span<const std::uint16_t> input,
                          AttentionProjectionParams params,
                          AttentionProjectionWorkspace work,
                          std::span<std::uint16_t> q_out,
                          std::span<std::uint16_t> kv_out) {
  evaluate(input, params, work, q_out, kv_out, nullptr, nullptr, kModelShape);
}

}  // namespace df::core
