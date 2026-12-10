#include "df/core/router.h"

#include "../kernels/cpu/avx512_bf16.h"
#include "../platform/cpu_thread_pool.h"
#include "../quant/detail.h"
#include "../quant/row_parallel.h"
#include "router_detail.h"
#include "router_fixed.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

namespace df::core {
namespace {

constexpr std::uint32_t kFp32Magnitude = 0x7FFFFFFFu;
constexpr std::uint32_t kFp32Inf = 0x7F800000u;
constexpr std::uint32_t kFp32One = 0x3F800000u;
constexpr std::uint32_t kRoutingEpsilon = 0x1E3CE508u;
constexpr std::uint32_t kRouteScale = 0x3FC00000u;
constexpr unsigned kCertificationBits = 12288;

bool is_finite_fp32(std::uint32_t bits) noexcept {
  return (bits & kFp32Magnitude) < kFp32Inf;
}

int compare_finite_fp32(std::uint32_t left, std::uint32_t right) noexcept {
  const std::uint32_t left_magnitude = left & kFp32Magnitude;
  const std::uint32_t right_magnitude = right & kFp32Magnitude;
  if (left_magnitude == 0 && right_magnitude == 0) {
    return 0;
  }
  const bool left_negative = (left >> 31) != 0;
  const bool right_negative = (right >> 31) != 0;
  if (left_negative != right_negative) {
    return left_negative ? -1 : 1;
  }
  if (left_magnitude == right_magnitude) {
    return 0;
  }
  const int magnitude_order = left_magnitude < right_magnitude ? -1 : 1;
  return left_negative ? -magnitude_order : magnitude_order;
}

bool ranks_before(std::size_t candidate, std::size_t incumbent,
                  std::span<const std::uint32_t> selection) noexcept {
  const int order = compare_finite_fp32(selection[candidate], selection[incumbent]);
  return order > 0 || (order == 0 && candidate < incumbent);
}

void check_contents(std::span<const std::uint16_t> input, GateMatrix gate,
                    std::span<const std::uint32_t> bias,
                    const std::optional<std::span<const std::uint32_t>>& bias_vl) {
  for (const std::uint16_t bits : input) {
    if ((bits & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("router input contains nonfinite BF16 values");
    }
  }
  for (const std::uint16_t bits : gate.weight_bf16) {
    if ((bits & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("router gate contains nonfinite BF16 values");
    }
  }
  for (const std::uint32_t bits : bias) {
    if (!is_finite_fp32(bits)) {
      throw std::invalid_argument("router bias contains nonfinite FP32 values");
    }
  }
  if (bias_vl.has_value()) {
    for (const std::uint32_t bits : *bias_vl) {
      if (!is_finite_fp32(bits)) {
        throw std::invalid_argument("router vision bias contains nonfinite FP32 values");
      }
    }
  }
}

std::array<std::size_t, kRouterTopK> select_topk(
    std::span<const std::uint32_t> selection) noexcept {
  std::array<std::size_t, kRouterTopK> indices{};
  std::size_t selected = 0;
  for (std::size_t index = 0; index < selection.size(); ++index) {
    std::size_t position = selected;
    while (position > 0 && ranks_before(index, indices[position - 1], selection)) {
      --position;
    }
    if (position >= kRouterTopK) {
      continue;
    }
    const std::size_t new_size = selected < kRouterTopK ? selected + 1 : selected;
    for (std::size_t slot = new_size; slot > position + 1; --slot) {
      indices[slot - 1] = indices[slot - 2];
    }
    indices[position] = index;
    selected = new_size;
  }
  return indices;
}

// Runs the fixed router stages once every encoded input has been checked finite.
RouteResult evaluate(std::span<const std::uint16_t> input, GateMatrix gate,
                     std::span<const std::uint32_t> bias, RouterWorkspace work,
                     detail::RouterTrace* trace, bool image_token,
                     std::optional<std::span<const std::uint32_t>> bias_vl,
                     unsigned certification_bits, bool parameters_bound) {
  assert(gate.n >= kRouterTopK && gate.k != 0);
  assert(input.size() == gate.k && gate.weight_bf16.size() == gate.n * gate.k);
  assert(bias.size() == gate.n && (!bias_vl.has_value() || bias_vl->size() == gate.n));
  assert(work.linear_bits.size() >= gate.n && work.temp_bits.size() >= gate.n &&
         work.softplus_bits.size() >= gate.n && work.score_bits.size() >= gate.n &&
         work.selection_bits.size() >= gate.n);
  assert(certification_bits == 0 || detail::fixed::valid_precision(certification_bits));
  if (parameters_bound) {
    for (const std::uint16_t bits : input) {
      if ((bits & 0x7F80u) == 0x7F80u) {
        throw std::invalid_argument("router input contains nonfinite BF16 values");
      }
    }
  } else {
    check_contents(input, gate, bias, bias_vl);
  }

  const auto linear = work.linear_bits.first(gate.n);
  const auto temp = work.temp_bits.first(gate.n);
  const auto softplus = work.softplus_bits.first(gate.n);
  const auto score = work.score_bits.first(gate.n);
  const auto selection = work.selection_bits.first(gate.n);
  const std::span<const std::uint32_t> chosen_bias =
      image_token && bias_vl.has_value() ? *bias_vl : bias;

  auto scalar_linear_row = [&](std::size_t row) {
    std::uint32_t accumulator = 0;
    const std::size_t offset = row * gate.k;
    for (std::size_t column = 0; column < gate.k; ++column) {
      const std::uint32_t input_bits = static_cast<std::uint32_t>(input[column]) << 16;
      const std::uint32_t weight_bits =
          static_cast<std::uint32_t>(gate.weight_bf16[offset + column]) << 16;
      const std::uint32_t product =
          df::quant::detail::multiply_finite(input_bits, weight_bits);
      if (!is_finite_fp32(product)) {
        throw std::invalid_argument("nonfinite router projection product");
      }
      accumulator = df::quant::detail::add_fp32(accumulator, product);
      if (!is_finite_fp32(accumulator)) {
        throw std::invalid_argument("nonfinite router projection accumulator");
      }
    }
    linear[row] = accumulator;
  };

  const bool use_simd = trace == nullptr && df::quant::detail::avx512_simd_enabled();
  if (trace == nullptr) {
    df::platform::parallel_for_domain(
        "DF_ROUTER_PARALLEL", gate.n, use_simd ? 16 : 1,
        [&](df::platform::ParallelRange range) {
          std::size_t row = range.begin;
          if (use_simd) {
            row = df::kernels::cpu::bf16_matvec_fp32_rows_avx512(
                input.data(), gate.weight_bf16.data(), range.begin, range.end, gate.k,
                linear.data());
            const std::size_t fail_end = std::min(row + 16, range.end);
            for (; row < fail_end; ++row) {
              scalar_linear_row(row);
            }
          } else {
            for (; row < range.end; ++row) {
              scalar_linear_row(row);
            }
          }
        });
    df::platform::parallel_for_domain(
        "DF_ROUTER_PARALLEL", gate.n, 1, [&](df::platform::ParallelRange range) {
          for (std::size_t row = range.begin; row < range.end; ++row) {
            temp[row] = detail::divide_fp32(linear[row], kFp32One);
            softplus[row] = detail::softplus_fp32(temp[row], certification_bits);
            score[row] = detail::sqrt_fp32(softplus[row]);
            selection[row] = df::quant::detail::add_fp32(score[row], chosen_bias[row]);
            if (!is_finite_fp32(selection[row])) {
              throw std::invalid_argument("nonfinite router selection score");
            }
          }
        });
  } else {
    for (std::size_t row = 0; row < gate.n; ++row) {
      scalar_linear_row(row);
    }
    for (std::size_t row = 0; row < gate.n; ++row) {
      temp[row] = detail::divide_fp32(linear[row], kFp32One);
    }
    for (std::size_t row = 0; row < gate.n; ++row) {
      softplus[row] = detail::softplus_fp32(temp[row], certification_bits);
    }
    for (std::size_t row = 0; row < gate.n; ++row) {
      score[row] = detail::sqrt_fp32(softplus[row]);
    }
    for (std::size_t row = 0; row < gate.n; ++row) {
      selection[row] = df::quant::detail::add_fp32(score[row], chosen_bias[row]);
      if (!is_finite_fp32(selection[row])) {
        throw std::invalid_argument("nonfinite router selection score");
      }
    }
  }

  RouteResult result{};
  detail::RouterTrace pending_trace{};
  result.indices = select_topk(selection);
  std::uint32_t sum_bits = 0;
  for (std::size_t slot = 0; slot < kRouterTopK; ++slot) {
    pending_trace.selected_bits[slot] = score[result.indices[slot]];
    sum_bits = df::quant::detail::add_fp32(sum_bits, pending_trace.selected_bits[slot]);
  }
  pending_trace.sum_bits = sum_bits;
  pending_trace.denominator_bits =
      df::quant::detail::add_fp32(pending_trace.sum_bits, kRoutingEpsilon);
  for (std::size_t slot = 0; slot < kRouterTopK; ++slot) {
    pending_trace.normalized_bits[slot] =
        detail::divide_fp32(pending_trace.selected_bits[slot], pending_trace.denominator_bits);
    result.weights_bits[slot] =
        df::quant::detail::multiply_finite(pending_trace.normalized_bits[slot], kRouteScale);
  }
  if (trace != nullptr) {
    *trace = pending_trace;
  }
  return result;
}

}  // namespace

namespace detail {

void validate_router_contents(
    std::span<const std::uint16_t> input, GateMatrix gate,
    std::span<const std::uint32_t> bias,
    const std::optional<std::span<const std::uint32_t>>& bias_vl) {
  check_contents(input, gate, bias, bias_vl);
}

RouteResult trace_route(std::span<const std::uint16_t> input, GateMatrix gate,
                        std::span<const std::uint32_t> bias, RouterWorkspace work,
                        RouterTrace& trace, bool image_token,
                        std::optional<std::span<const std::uint32_t>> bias_vl,
                        unsigned certification_bits) {
  return evaluate(input, gate, bias, work, &trace, image_token, bias_vl, certification_bits,
                  false);
}

RouteResult run_route(std::span<const std::uint16_t> input, GateMatrix gate,
                      std::span<const std::uint32_t> bias, RouterWorkspace work,
                      bool image_token,
                      std::optional<std::span<const std::uint32_t>> bias_vl,
                      unsigned certification_bits) {
  return evaluate(input, gate, bias, work, nullptr, image_token, bias_vl, certification_bits,
                  true);
}

}  // namespace detail

RouteResult route(std::span<const std::uint16_t> input, GateMatrix gate,
                  std::span<const std::uint32_t> bias, RouterWorkspace work, bool image_token,
                  std::optional<std::span<const std::uint32_t>> bias_vl) {
  return evaluate(input, gate, bias, work, nullptr, image_token, bias_vl, kCertificationBits,
                  false);
}

}  // namespace df::core
