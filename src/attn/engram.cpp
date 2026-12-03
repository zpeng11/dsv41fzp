#include "df/attn/engram.h"

#include "engram_detail.h"
#include "../core/mhc_detail.h"
#include "../core/router_detail.h"
#include "../core/router_fixed.h"
#include "../platform/cpu_thread_pool.h"
#include "../profile.h"
#include "../quant/detail.h"
#include "../quant/fp8_linear_detail.h"
#include "df/quant/act_quant.h"
#include "df/quant/dequant.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

// P0045 production scalar layer.1 Engram consumption under docs/BLOCK.md.
// The ordinary and observing entries share one core. Metadata and content
// checks serve composing preflight; evaluation rechecks only the step inputs it
// consumes and assumes the fixed weights were preflighted. The public entry
// keeps its input-rejection contract by checking the q/k weights itself.
namespace df::attn {
namespace {

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kMagnitude = 0x7FFFFFFFu;
constexpr std::uint32_t kInf = 0x7F800000u;

constexpr std::uint32_t kNormEpsilonBits = 0x1E3CE508u;
constexpr std::uint32_t kClampBits = 0x358637BDu;
constexpr std::size_t kGroup = 32;
constexpr std::size_t kStatisticLimit = std::size_t{1} << 24;

using Counts = detail::EngramCounts;

std::size_t product(std::size_t left, std::size_t right, const char* message) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument(message);
  }
  return left * right;
}

Counts sizes(detail::EngramShape shape) noexcept {
  const std::size_t hidden = detail::kEngramCopies * shape.d;
  return {shape.d, shape.c, shape.j, hidden, shape.c * shape.j,
          shape.c * (shape.j / kGroup), hidden + shape.d};
}

Counts counts(detail::EngramShape shape) {
  if (shape.d == 0 || shape.c == 0 || shape.j == 0) {
    throw std::invalid_argument("Engram D, C and J must be positive");
  }
  if (shape.d % kGroup != 0 || shape.j % kGroup != 0) {
    throw std::invalid_argument("Engram D and J must be positive multiples of 32");
  }
  if (shape.d > kStatisticLimit) {
    throw std::invalid_argument("Engram D must be at most 2**24");
  }
  (void)product(shape.c, shape.j, "Engram C*J count overflows size_t");
  return sizes(shape);
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required) {
  if (values.size() < required) {
    throw std::invalid_argument("Engram workspace or trace capacity is smaller than its stage");
  }
}

void check_row_lengths(const EngramRows& rows, const Counts& size) {
  if (rows.hash_ids.size() != size.c) {
    throw std::invalid_argument("Engram hash id count must equal C");
  }
  if (rows.w_codes.size() != size.key_length ||
      rows.scales.size() != size.scale_length) {
    throw std::invalid_argument("Engram row payload lengths do not match C and J");
  }
}

void check_weight_metadata(const EngramParams& params, const Counts& size) {
  if (params.wkv.n != size.n || params.wkv.k != size.key_length) {
    throw std::invalid_argument("Engram wkv must have shape [(H+1)*D, C*J]");
  }
  df::quant::detail::validate_fp8_matrix(params.wkv);
  if (params.q_weight_bf16.size() != size.hidden ||
      params.k_weight_bf16.size() != size.hidden) {
    throw std::invalid_argument("Engram gate weight lengths must be H*D");
  }
}

void check_metadata(std::span<const std::uint16_t> residual,
                    const EngramParams& params, const EngramWorkspace& work,
                    std::span<std::uint16_t> out, const detail::EngramTrace* trace,
                    const Counts& size) {
  check_weight_metadata(params, size);
  if (residual.size() != size.hidden) {
    throw std::invalid_argument("Engram residual length must be H*D");
  }
  check_row_lengths(params.rows, size);
  require_capacity(work.rows_bf16, size.key_length);
  require_capacity(work.wkv_linear.input_codes, size.key_length);
  require_capacity(work.wkv_linear.input_scales, size.scale_length);
  require_capacity(work.kv_bf16, size.n);
  require_capacity(work.merged_bits, size.hidden);
  require_capacity(out, size.hidden);

  if (trace != nullptr) {
    require_capacity(trace->rows_bf16, size.key_length);
    require_capacity(trace->kv_bf16, size.n);
    require_capacity(trace->h_mean_bits, detail::kEngramCopies);
    require_capacity(trace->h_denominator_bits, detail::kEngramCopies);
    require_capacity(trace->h_inverse_bits, detail::kEngramCopies);
    require_capacity(trace->key_mean_bits, detail::kEngramCopies);
    require_capacity(trace->key_denominator_bits, detail::kEngramCopies);
    require_capacity(trace->key_inverse_bits, detail::kEngramCopies);
    require_capacity(trace->rstd_bits, detail::kEngramCopies);
    require_capacity(trace->dot_accumulator_bits, detail::kEngramCopies);
    require_capacity(trace->dot_rstd_bits, detail::kEngramCopies);
    require_capacity(trace->dot_bits, detail::kEngramCopies);
    require_capacity(trace->sqrt_bits, detail::kEngramCopies);
    require_capacity(trace->gate_bits, detail::kEngramCopies);
    require_capacity(trace->merged_bits, size.hidden);
  }
}

void check_precision(unsigned max_precision) {
  if (max_precision != 0 && !df::core::detail::fixed::valid_precision(max_precision)) {
    throw std::invalid_argument("Engram precision must be zero or 192 doubled through 12288");
  }
}

void require_finite_bf16(std::span<const std::uint16_t> values, const char* message) {
  for (const std::uint16_t value : values) {
    if ((value & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument(message);
    }
  }
}

template <class T>
void require_nonnull(std::span<T> values, const char* message) {
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument(message);
  }
}

void require_finite_fp32(std::uint32_t bits, const char* message) {
  if ((bits & kMagnitude) >= kInf) {
    throw std::invalid_argument(message);
  }
}

// Step-boundary row values: non-null borrows, bounds and code encodings only.
void check_row_values(const EngramRows& rows, detail::EngramTableIdentity table) {
  require_nonnull(rows.hash_ids, "Engram hash id span is null");
  require_nonnull(rows.w_codes, "Engram row code span is null");
  require_nonnull(rows.scales, "Engram row scale span is null");
  detail::validate_engram_rows(rows.hash_ids, table);
  for (const std::uint8_t code : rows.w_codes) {
    if ((code & 0x7Fu) == 0x7Fu) {
      throw std::invalid_argument("NaN Engram row codes are not accepted");
    }
  }
  for (const std::uint8_t code : rows.scales) {
    if (code == 0xFFu) {
      throw std::invalid_argument("NaN Engram scale codes are not accepted");
    }
  }
}

void check_gate_contents(const EngramParams& params) {
  require_finite_bf16(params.q_weight_bf16,
                      "Engram q weight contains nonfinite BF16 values");
  require_finite_bf16(params.k_weight_bf16,
                      "Engram k weight contains nonfinite BF16 values");
}

// Construction-boundary weight contents, independent of the step rows.
void check_weight_contents(const EngramParams& params) {
  require_nonnull(params.wkv.w_codes, "Engram wkv code span is null");
  require_nonnull(params.wkv.scale_b, "Engram wkv scale span is null");
  require_nonnull(params.q_weight_bf16, "Engram q weight span is null");
  require_nonnull(params.k_weight_bf16, "Engram k weight span is null");
  df::quant::detail::validate_fp8_matrix_contents(params.wkv);
  check_gate_contents(params);
}

void check_parameter_contents(const EngramParams& params,
                              detail::EngramTableIdentity table) {
  check_row_values(params.rows, table);
  check_weight_contents(params);
}

void check_contents(std::span<const std::uint16_t> residual,
                    const EngramParams& params,
                    detail::EngramTableIdentity table) {
  check_row_values(params.rows, table);
  require_finite_bf16(residual, "Engram residual contains nonfinite BF16 values");
  check_weight_contents(params);
}

std::uint32_t widen(std::uint16_t bits) noexcept {
  return static_cast<std::uint32_t>(bits) << 16;
}

std::uint32_t integer_bits(std::size_t value) noexcept {
  return df::quant::detail::binary_to_fp32(0, static_cast<std::uint64_t>(value), 0);
}

std::uint32_t add_checked(std::uint32_t left, std::uint32_t right, const char* message) {
  const std::uint32_t result = df::quant::detail::add_fp32(left, right);
  require_finite_fp32(result, message);
  return result;
}

std::uint32_t multiply_checked(std::uint32_t left, std::uint32_t right,
                               const char* message) {
  const std::uint32_t result = df::quant::detail::multiply_finite(left, right);
  require_finite_fp32(result, message);
  return result;
}

std::uint32_t divide_checked(std::uint32_t numerator, std::uint32_t denominator,
                             const char* message) {
  if ((denominator & kSign) != 0 || (denominator & kMagnitude) == 0 ||
      (denominator & kMagnitude) >= kInf) {
    throw std::invalid_argument(message);
  }
  const std::uint32_t result = df::core::detail::divide_fp32(numerator, denominator);
  require_finite_fp32(result, message);
  return result;
}

void commit_trace(const std::array<std::uint32_t, detail::kEngramCopies>& h_mean,
                  const std::array<std::uint32_t, detail::kEngramCopies>& h_denominator,
                  const std::array<std::uint32_t, detail::kEngramCopies>& h_inverse,
                  const std::array<std::uint32_t, detail::kEngramCopies>& key_mean,
                  const std::array<std::uint32_t, detail::kEngramCopies>& key_denominator,
                  const std::array<std::uint32_t, detail::kEngramCopies>& key_inverse,
                  const std::array<std::uint32_t, detail::kEngramCopies>& rstd,
                  const std::array<std::uint32_t, detail::kEngramCopies>& accumulator,
                  const std::array<std::uint32_t, detail::kEngramCopies>& dot_rstd,
                  const std::array<std::uint32_t, detail::kEngramCopies>& dot,
                  const std::array<std::uint32_t, detail::kEngramCopies>& root,
                  const std::array<std::uint32_t, detail::kEngramCopies>& gate,
                  const detail::EngramTrace& trace) {
  std::copy(h_mean.begin(), h_mean.end(), trace.h_mean_bits.begin());
  std::copy(h_denominator.begin(), h_denominator.end(), trace.h_denominator_bits.begin());
  std::copy(h_inverse.begin(), h_inverse.end(), trace.h_inverse_bits.begin());
  std::copy(key_mean.begin(), key_mean.end(), trace.key_mean_bits.begin());
  std::copy(key_denominator.begin(), key_denominator.end(),
            trace.key_denominator_bits.begin());
  std::copy(key_inverse.begin(), key_inverse.end(), trace.key_inverse_bits.begin());
  std::copy(rstd.begin(), rstd.end(), trace.rstd_bits.begin());
  std::copy(accumulator.begin(), accumulator.end(), trace.dot_accumulator_bits.begin());
  std::copy(dot_rstd.begin(), dot_rstd.end(), trace.dot_rstd_bits.begin());
  std::copy(dot.begin(), dot.end(), trace.dot_bits.begin());
  std::copy(root.begin(), root.end(), trace.sqrt_bits.begin());
  std::copy(gate.begin(), gate.end(), trace.gate_bits.begin());
}

// With a trace, the row, projection and merge stages land directly in the trace spans.
void evaluate(std::span<const std::uint16_t> residual, EngramParams params,
              EngramWorkspace work, std::span<std::uint16_t> out,
              const detail::EngramTrace* trace, detail::EngramShape shape,
              unsigned max_precision) {
  profile::Scope scope(profile::Component::engram);
  const Counts size = sizes(shape);
  assert(shape.d != 0 && shape.c != 0 && shape.j != 0 && shape.d % kGroup == 0 &&
         shape.j % kGroup == 0 && shape.d <= kStatisticLimit);
  assert(max_precision == 0 || df::core::detail::fixed::valid_precision(max_precision));
  assert(params.wkv.n == size.n && params.wkv.k == size.key_length &&
         residual.size() == size.hidden && params.rows.hash_ids.size() == size.c &&
         params.rows.w_codes.size() == size.key_length &&
         params.rows.scales.size() == size.scale_length &&
         params.q_weight_bf16.size() == size.hidden &&
         params.k_weight_bf16.size() == size.hidden);
  assert(std::all_of(params.rows.hash_ids.begin(), params.rows.hash_ids.end(),
                     [rows = detail::engram_table_rows(shape.table)](
                         std::int64_t row) {
                       return row >= 0 &&
                              static_cast<std::uint64_t>(row) < rows;
                     }));
  const auto rows_bf16 = trace != nullptr ? trace->rows_bf16 : work.rows_bf16;
  const auto kv_bf16 = trace != nullptr ? trace->kv_bf16 : work.kv_bf16;
  const auto merged_bits = trace != nullptr ? trace->merged_bits : work.merged_bits;
  assert(rows_bf16.size() >= size.key_length && kv_bf16.size() >= size.n &&
         merged_bits.size() >= size.hidden && out.size() >= size.hidden &&
         work.wkv_linear.input_codes.size() >= size.key_length &&
         work.wkv_linear.input_scales.size() >= size.scale_length);
  require_finite_bf16(residual, "Engram residual contains nonfinite BF16 values");

  const auto rows = rows_bf16.first(size.key_length);
  const auto input_codes = work.wkv_linear.input_codes.first(size.key_length);
  const auto input_scales = work.wkv_linear.input_scales.first(size.scale_length);
  const auto kv = kv_bf16.first(size.n);
  const auto merged = merged_bits.first(size.hidden);

  const std::array<std::size_t, 2> data_shape{size.c, size.j};
  const std::array<std::size_t, 2> scale_shape{size.c, size.j / kGroup};
  df::quant::dequantize_engram(params.rows.w_codes, data_shape,
                               params.rows.scales, scale_shape, rows);
  require_finite_bf16(rows, "Engram row dequantization produced nonfinite BF16 values");

  df::quant::act_quant(rows, input_codes, input_scales);
  df::platform::parallel_for_domain("DF_ENGRAM_PARALLEL", size.n, 1,
                                    [&](df::platform::ParallelRange range) {
    for (std::size_t row = range.begin; row < range.end; ++row) {
      const std::uint32_t bits = df::quant::detail::fp8_grouped_dot_core(
          input_codes, params.wkv.w_codes.subspan(row * size.key_length,
                                                  size.key_length),
          input_scales,
          params.wkv.scale_b.subspan((row / kGroup) * size.scale_length,
                                     size.scale_length));
      kv[row] = df::quant::detail::bf16_rne(bits);
    }
  });
  require_finite_bf16(kv, "Engram wkv projection produced nonfinite BF16 values");

  const std::span<const std::uint16_t> key = kv.first(size.hidden);
  const std::span<const std::uint16_t> value = kv.subspan(size.hidden, size.d);
  const std::uint32_t scale = df::core::detail::mhc_rsqrt(integer_bits(size.d));
  require_finite_fp32(scale, "Engram inverse-square-root scale is nonfinite");
  const std::uint32_t inverse_dimension = integer_bits(size.d);

  std::array<std::uint32_t, detail::kEngramCopies> h_mean{};
  std::array<std::uint32_t, detail::kEngramCopies> h_denominator{};
  std::array<std::uint32_t, detail::kEngramCopies> h_inverse{};
  std::array<std::uint32_t, detail::kEngramCopies> key_mean{};
  std::array<std::uint32_t, detail::kEngramCopies> key_denominator{};
  std::array<std::uint32_t, detail::kEngramCopies> key_inverse{};
  std::array<std::uint32_t, detail::kEngramCopies> rstd{};
  std::array<std::uint32_t, detail::kEngramCopies> accumulator_bits{};
  std::array<std::uint32_t, detail::kEngramCopies> dot_rstd{};
  std::array<std::uint32_t, detail::kEngramCopies> dot{};
  std::array<std::uint32_t, detail::kEngramCopies> root{};
  std::array<std::uint32_t, detail::kEngramCopies> gate{};

  for (std::size_t copy = 0; copy < detail::kEngramCopies; ++copy) {
    const std::size_t offset = copy * size.d;
    std::uint32_t h_sum = 0;
    std::uint32_t key_sum = 0;
    for (std::size_t index = 0; index < size.d; ++index) {
      const std::uint32_t h = widen(residual[offset + index]);
      const std::uint32_t current_key = widen(key[offset + index]);
      h_sum = add_checked(h_sum, multiply_checked(h, h, "squared residual"),
                          "squared-residual prefix sum");
      key_sum = add_checked(key_sum,
                            multiply_checked(current_key, current_key, "squared key"),
                            "squared-key prefix sum");
    }
    h_mean[copy] = divide_checked(h_sum, inverse_dimension, "residual mean");
    h_denominator[copy] = add_checked(h_mean[copy], kNormEpsilonBits, "residual denominator");
    h_inverse[copy] = df::core::detail::mhc_rsqrt(h_denominator[copy]);
    require_finite_fp32(h_inverse[copy], "residual inverse is nonfinite");

    key_mean[copy] = divide_checked(key_sum, inverse_dimension, "key mean");
    key_denominator[copy] = add_checked(key_mean[copy], kNormEpsilonBits, "key denominator");
    key_inverse[copy] = df::core::detail::mhc_rsqrt(key_denominator[copy]);
    require_finite_fp32(key_inverse[copy], "key inverse is nonfinite");

    rstd[copy] = multiply_checked(h_inverse[copy], key_inverse[copy], "rstd");

    std::uint32_t accumulator = 0;
    for (std::size_t index = 0; index < size.d; ++index) {
      const std::uint32_t qk = multiply_checked(widen(params.q_weight_bf16[offset + index]),
                                                widen(params.k_weight_bf16[offset + index]),
                                                "qk product");
      const std::uint32_t gated = multiply_checked(widen(residual[offset + index]), qk,
                                                   "gated query product");
      accumulator = add_checked(
          accumulator,
          multiply_checked(gated, widen(key[offset + index]), "dot product"),
          "dot prefix sum");
    }
    accumulator_bits[copy] = accumulator;
    dot_rstd[copy] = multiply_checked(accumulator, rstd[copy], "dot rstd product");
    dot[copy] = multiply_checked(dot_rstd[copy], scale, "scaled dot");

    const std::uint32_t magnitude = dot[copy] & kMagnitude;
    const std::uint32_t clamped = magnitude > kClampBits ? magnitude : kClampBits;
    root[copy] = df::core::detail::sqrt_fp32(clamped);
    require_finite_fp32(root[copy], "clamped square root is nonfinite");
    gate[copy] = df::core::detail::mhc_sigmoid(root[copy] | (dot[copy] & kSign),
                                               max_precision);
    require_finite_fp32(gate[copy], "Engram gate is nonfinite");

    for (std::size_t index = 0; index < size.d; ++index) {
      merged[offset + index] = add_checked(
          widen(residual[offset + index]),
          multiply_checked(gate[copy], widen(value[index]), "gated value"),
          "merged value");
    }
  }

  for (std::size_t index = 0; index < size.hidden; ++index) {
    out[index] = df::quant::detail::bf16_rne(merged[index]);
  }
  if (trace != nullptr) {
    commit_trace(h_mean, h_denominator, h_inverse, key_mean, key_denominator, key_inverse,
                 rstd, accumulator_bits, dot_rstd, dot, root, gate, *trace);
  }
}

}  // namespace

namespace detail {

EngramCounts validate_engram_metadata(std::span<const std::uint16_t> residual_bf16,
                                     const EngramParams& params,
                                     const EngramWorkspace& work,
                                     std::span<std::uint16_t> out,
                                     const EngramTrace* trace, EngramShape shape,
                                     unsigned max_precision) {
  const Counts size = counts(shape);
  check_metadata(residual_bf16, params, work, out, trace, size);
  check_precision(max_precision);
  return size;
}

void validate_engram_rows(const EngramRows& rows, EngramShape shape) {
  const Counts size = counts(shape);
  check_row_lengths(rows, size);
  check_row_values(rows, shape.table);
}

void validate_engram_rows(std::span<const std::int64_t> hash_ids,
                          EngramTableIdentity table) {
  if (!hash_ids.empty() && hash_ids.data() == nullptr) {
    throw std::invalid_argument("Engram hash id span is null");
  }
  const std::size_t table_rows = engram_table_rows(table);
  for (const std::int64_t row : hash_ids) {
    if (row < 0 || static_cast<std::uint64_t>(row) >= table_rows) {
      throw std::invalid_argument("Engram hash id is outside the table");
    }
  }
}

void validate_engram_weights(const EngramParams& params, EngramShape shape) {
  const Counts size = counts(shape);
  check_weight_metadata(params, size);
  check_weight_contents(params);
}

void validate_engram_contents(std::span<const std::uint16_t> residual_bf16,
                              const EngramParams& params,
                              EngramTableIdentity table) {
  check_contents(residual_bf16, params, table);
}

void validate_engram_parameter_contents(const EngramParams& params,
                                        EngramTableIdentity table) {
  check_parameter_contents(params, table);
}

void evaluate_engram(std::span<const std::uint16_t> residual_bf16, EngramParams params,
                     EngramWorkspace work, std::span<std::uint16_t> out,
                     const EngramTrace* trace, EngramShape shape,
                     unsigned max_precision) {
  evaluate(residual_bf16, params, work, out, trace, shape, max_precision);
}

void trace_engram_consume(std::span<const std::uint16_t> residual_bf16,
                          EngramParams params, EngramWorkspace work,
                          std::span<std::uint16_t> out, EngramTrace trace,
                          EngramShape shape, unsigned max_precision) {
  evaluate(residual_bf16, params, work, out, &trace, shape, max_precision);
}

}  // namespace detail

void engram_consume(std::span<const std::uint16_t> residual_bf16, EngramParams params,
                    EngramWorkspace work, std::span<std::uint16_t> out) {
  detail::validate_engram_weights(params, detail::kEngramModelShape);
  detail::evaluate_engram(residual_bf16, params, work, out, nullptr,
                          detail::kEngramModelShape, 12288);
}

}  // namespace df::attn
