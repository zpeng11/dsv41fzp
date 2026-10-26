#include "df/attn/engram.h"

#include "engram_detail.h"
#include "../core/mhc_detail.h"
#include "../core/router_detail.h"
#include "../core/router_fixed.h"
#include "../quant/detail.h"
#include "../quant/fp8_linear_detail.h"
#include "df/quant/dequant.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

// P0045 production scalar layer.1 Engram consumption under docs/ENGRAM.md.
// The ordinary and observing entries share one core: all external metadata,
// capacities, counts, address ranges and storage separation are checked first,
// every external payload is then validated, and caller outputs commit only after
// the complete numerical path has succeeded.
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
using Range = detail::EngramRange;

std::size_t product(std::size_t left, std::size_t right, const char* message) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument(message);
  }
  return left * right;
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
  Counts size{shape.d, shape.c, shape.j, 0, 0, 0, 0};
  size.hidden = product(detail::kEngramCopies, shape.d, "Engram H*D count overflows size_t");
  size.key_length = product(shape.c, shape.j, "Engram C*J count overflows size_t");
  size.scale_length = product(shape.c, shape.j / kGroup,
                              "Engram row-scale count overflows size_t");
  size.n = product(detail::kEngramCopies + 1, shape.d,
                   "Engram (H+1)*D count overflows size_t");
  return size;
}

void check_range(std::uintptr_t address, std::size_t count, std::size_t width) {
  if (width == 0) {
    throw std::invalid_argument("Engram element width must be nonzero");
  }
  const std::size_t bytes = product(count, width, "Engram element or byte count overflows size_t");
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - address) {
    throw std::invalid_argument("Engram address range overflows uintptr_t");
  }
}

template <class T>
Range range(std::span<T> values) {
  const auto begin = reinterpret_cast<std::uintptr_t>(values.data());
  check_range(begin, values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("Engram nonempty span is null");
  }
  return {begin, begin + values.size() * sizeof(T)};
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required) {
  (void)range(values);
  if (values.size() < required) {
    throw std::invalid_argument("Engram workspace or trace capacity is smaller than its stage");
  }
}

void disjoint(Range left, Range right) {
  if (left.begin != left.end && right.begin != right.end && left.begin < right.end &&
      right.begin < left.end) {
    throw std::invalid_argument("Engram storage ranges overlap");
  }
}

void check_metadata(std::span<const std::uint16_t> residual,
                    const EngramParams& params, const EngramWorkspace& work,
                    std::span<std::uint16_t> out, const detail::EngramTrace* trace,
                    const Counts& size) {
  if (params.wkv.n != size.n || params.wkv.k != size.key_length) {
    throw std::invalid_argument("Engram wkv must have shape [(H+1)*D, C*J]");
  }
  df::quant::detail::validate_fp8_matrix(params.wkv);
  if (residual.size() != size.hidden) {
    throw std::invalid_argument("Engram residual length must be H*D");
  }
  if (params.rows.hash_ids.size() != size.c) {
    throw std::invalid_argument("Engram hash id count must equal C");
  }
  if (params.rows.w_codes.size() != size.key_length ||
      params.rows.scales.size() != size.scale_length) {
    throw std::invalid_argument("Engram row payload lengths do not match C and J");
  }
  if (params.q_weight_bf16.size() != size.hidden ||
      params.k_weight_bf16.size() != size.hidden) {
    throw std::invalid_argument("Engram gate weight lengths must be H*D");
  }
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

std::array<Range, detail::kEngramReadCount> read_ranges(
    std::span<const std::uint16_t> residual, const EngramParams& params) {
  return {range(residual), range(params.rows.hash_ids), range(params.rows.w_codes),
          range(params.rows.scales), range(params.wkv.w_codes),
          range(params.wkv.scale_b), range(params.q_weight_bf16),
          range(params.k_weight_bf16)};
}

std::array<Range, detail::kEngramWriteCount> write_ranges(
    const EngramWorkspace& work, const Counts& size) {
  return {range(work.rows_bf16.first(size.key_length)),
          range(work.wkv_linear.input_codes.first(size.key_length)),
          range(work.wkv_linear.input_scales.first(size.scale_length)),
          range(work.kv_bf16.first(size.n)),
          range(work.merged_bits.first(size.hidden))};
}

void check_storage(std::span<const std::uint16_t> residual, const EngramParams& params,
                   const EngramWorkspace& work, std::span<std::uint16_t> out,
                   const detail::EngramTrace* trace, const Counts& size) {
  const auto reads = read_ranges(residual, params);
  const auto workspace_prefixes = write_ranges(work, size);

  const Range output_full = range(out);
  const Range output_prefix = range(out.first(size.hidden));
  std::array<Range, 15> observation_full{};
  std::array<Range, 15> observation_prefix{};
  std::size_t observation_count = 0;
  if (trace != nullptr) {
    const auto add = [&](auto values, std::size_t required) {
      observation_full[observation_count] = range(values);
      observation_prefix[observation_count] = range(values.first(required));
      ++observation_count;
    };
    add(trace->rows_bf16, size.key_length);
    add(trace->kv_bf16, size.n);
    add(trace->h_mean_bits, detail::kEngramCopies);
    add(trace->h_denominator_bits, detail::kEngramCopies);
    add(trace->h_inverse_bits, detail::kEngramCopies);
    add(trace->key_mean_bits, detail::kEngramCopies);
    add(trace->key_denominator_bits, detail::kEngramCopies);
    add(trace->key_inverse_bits, detail::kEngramCopies);
    add(trace->rstd_bits, detail::kEngramCopies);
    add(trace->dot_accumulator_bits, detail::kEngramCopies);
    add(trace->dot_rstd_bits, detail::kEngramCopies);
    add(trace->dot_bits, detail::kEngramCopies);
    add(trace->sqrt_bits, detail::kEngramCopies);
    add(trace->gate_bits, detail::kEngramCopies);
    add(trace->merged_bits, size.hidden);
  }

  for (std::size_t index = 0; index < workspace_prefixes.size(); ++index) {
    for (const Range read : reads) {
      disjoint(workspace_prefixes[index], read);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(workspace_prefixes[previous], workspace_prefixes[index]);
    }
    disjoint(workspace_prefixes[index], output_full);
    for (std::size_t observation = 0; observation < observation_count; ++observation) {
      disjoint(workspace_prefixes[index], observation_full[observation]);
    }
  }

  for (std::size_t observation = 0; observation < observation_count; ++observation) {
    disjoint(output_full, observation_full[observation]);
    for (std::size_t previous = 0; previous < observation; ++previous) {
      disjoint(observation_full[previous], observation_full[observation]);
    }
  }

  for (const Range read : reads) {
    disjoint(output_prefix, read);
  }
  for (std::size_t observation = 0; observation < observation_count; ++observation) {
    for (const Range read : reads) {
      disjoint(observation_prefix[observation], read);
    }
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

void require_finite_fp32(std::uint32_t bits, const char* message) {
  if ((bits & kMagnitude) >= kInf) {
    throw std::invalid_argument(message);
  }
}

void check_row_contents(const EngramParams& params) {
  for (const std::int64_t row : params.rows.hash_ids) {
    if (row < 0 || static_cast<std::uint64_t>(row) >= detail::kEngramTableRows) {
      throw std::invalid_argument("Engram hash id is outside the table");
    }
  }
  for (const std::uint8_t code : params.rows.w_codes) {
    if ((code & 0x7Fu) == 0x7Fu) {
      throw std::invalid_argument("NaN Engram row codes are not accepted");
    }
  }
  for (const std::uint8_t code : params.rows.scales) {
    if (code == 0xFFu) {
      throw std::invalid_argument("NaN Engram scale codes are not accepted");
    }
  }
  df::quant::detail::validate_fp8_matrix_contents(params.wkv);
}

void check_gate_contents(const EngramParams& params) {
  require_finite_bf16(params.q_weight_bf16,
                      "Engram q weight contains nonfinite BF16 values");
  require_finite_bf16(params.k_weight_bf16,
                      "Engram k weight contains nonfinite BF16 values");
}

void check_parameter_contents(const EngramParams& params) {
  check_row_contents(params);
  check_gate_contents(params);
}

// Keeps the original first-rejection order: the residual is checked between the
// row material and the gate weights.
void check_contents(std::span<const std::uint16_t> residual,
                    const EngramParams& params) {
  check_row_contents(params);
  require_finite_bf16(residual, "Engram residual contains nonfinite BF16 values");
  check_gate_contents(params);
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

void commit_trace(std::span<const std::uint16_t> rows, std::span<const std::uint16_t> kv,
                  const std::array<std::uint32_t, detail::kEngramCopies>& h_mean,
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
                  std::span<const std::uint32_t> merged,
                  const detail::EngramTrace& trace) {
  std::copy(rows.begin(), rows.end(), trace.rows_bf16.begin());
  std::copy(kv.begin(), kv.end(), trace.kv_bf16.begin());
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
  std::copy(merged.begin(), merged.end(), trace.merged_bits.begin());
}

void evaluate(std::span<const std::uint16_t> residual, EngramParams params,
              EngramWorkspace work, std::span<std::uint16_t> out,
              const detail::EngramTrace* trace, detail::EngramShape shape,
              unsigned max_precision) {
  const EngramParams params_snapshot = params;
  const EngramWorkspace work_snapshot = work;
  const detail::EngramTrace trace_snapshot =
      trace != nullptr ? *trace : detail::EngramTrace{};
  const detail::EngramTrace* const observation = trace != nullptr ? &trace_snapshot : nullptr;

  const Counts size = counts(shape);
  check_metadata(residual, params_snapshot, work_snapshot, out, observation, size);
  check_storage(residual, params_snapshot, work_snapshot, out, observation, size);
  check_precision(max_precision);
  check_contents(residual, params_snapshot);

  const auto rows = work_snapshot.rows_bf16.first(size.key_length);
  const auto input_codes = work_snapshot.wkv_linear.input_codes.first(size.key_length);
  const auto input_scales = work_snapshot.wkv_linear.input_scales.first(size.scale_length);
  const auto kv = work_snapshot.kv_bf16.first(size.n);
  const auto merged = work_snapshot.merged_bits.first(size.hidden);

  const std::array<std::size_t, 2> data_shape{size.c, size.j};
  const std::array<std::size_t, 2> scale_shape{size.c, size.j / kGroup};
  df::quant::dequantize_engram(params_snapshot.rows.w_codes, data_shape,
                               params_snapshot.rows.scales, scale_shape, rows);
  require_finite_bf16(rows, "Engram row dequantization produced nonfinite BF16 values");

  df::quant::fp8_linear(rows, params_snapshot.wkv,
                        df::quant::Fp8LinearWorkspace{input_codes, input_scales}, kv);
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
      const std::uint32_t qk = multiply_checked(widen(params_snapshot.q_weight_bf16[offset + index]),
                                                widen(params_snapshot.k_weight_bf16[offset + index]),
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
  if (observation != nullptr) {
    commit_trace(rows, kv, h_mean, h_denominator, h_inverse, key_mean, key_denominator,
                 key_inverse, rstd, accumulator_bits, dot_rstd, dot, root, gate, merged,
                 *observation);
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

EngramInventory engram_inventory(std::span<const std::uint16_t> residual_bf16,
                                const EngramParams& params,
                                const EngramWorkspace& work,
                                const EngramCounts& size) {
  return EngramInventory{read_ranges(residual_bf16, params),
                         write_ranges(work, size)};
}

void validate_engram_storage(std::span<const std::uint16_t> residual_bf16,
                             const EngramParams& params,
                             const EngramWorkspace& work,
                             std::span<std::uint16_t> out,
                             const EngramTrace* trace,
                             const EngramCounts& size) {
  check_storage(residual_bf16, params, work, out, trace, size);
}

void validate_engram_contents(std::span<const std::uint16_t> residual_bf16,
                              const EngramParams& params) {
  check_contents(residual_bf16, params);
}

void validate_engram_parameter_contents(const EngramParams& params) {
  check_parameter_contents(params);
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
  detail::evaluate_engram(residual_bf16, params, work, out, nullptr,
                          detail::kEngramModelShape, 12288);
}

}  // namespace df::attn
