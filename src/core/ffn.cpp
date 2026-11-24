#include "df/core/ffn.h"

#include "../quant/detail.h"
#include "ffn_detail.h"
#include "full_moe_detail.h"
#include "mhc_detail.h"
#include "moe_detail.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

namespace df::core {
namespace {

constexpr std::size_t kStatisticLimit = std::size_t{1} << 24;

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

bool finite_bf16(std::uint16_t bits) noexcept {
  return (bits & 0x7F80u) != 0x7F80u;
}

bool finite_fp32(std::uint32_t bits) noexcept {
  return (bits & 0x7FFFFFFFu) < 0x7F800000u;
}

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message) {
  for (const std::uint16_t bits : values) {
    require(finite_bf16(bits), message);
  }
}

void require_finite_fp32(std::span<const std::uint32_t> values,
                         const char* message) {
  for (const std::uint32_t bits : values) {
    require(finite_fp32(bits), message);
  }
}

// Wires mHC, RMSNorm and the full MoE; each stage checks the encodings it consumes.
// A bound call reuses the narrow same-core entries because the fixed weights were
// validated at construction.
std::array<std::uint32_t, kMhcCopies> evaluate(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, const FfnParams& params,
    const FfnWorkspace& work, std::span<std::uint16_t> out,
    const detail::FfnTrace* trace, bool parameters_bound) {
  const std::size_t d = params.hc.dim;
  const std::size_t length = kMhcCopies * d;
  assert(residual.size() == length && incoming_pre.size() == kMhcCopies &&
         out.size() >= length);
  assert(work.collapsed_bf16.size() >= d && work.normalized_bf16.size() >= d &&
         work.moe_bf16.size() >= d);
  assert(trace == nullptr ||
         (trace->post_bits.size() >= kMhcCopies &&
          trace->comb_bits.size() >= kMhcCopies * kMhcCopies &&
          trace->collapsed_bf16.size() >= d && trace->normalized_bf16.size() >= d &&
          trace->moe_bf16.size() >= d));

  const HcMixes mixes = parameters_bound ? detail::run_hc_mixes(residual, params.hc)
                                         : hc_mixes(residual, params.hc);
  hc_pre(residual, incoming_pre, work.pre, work.collapsed_bf16.first(d));
  if (parameters_bound) {
    detail::run_rms_norm(work.collapsed_bf16.first(d), params.norm_weight, work.norm,
                         work.normalized_bf16.first(d));
    detail::run_full_moe(work.normalized_bf16.first(d), params.gate, params.bias,
                         params.experts, params.shared_w1, params.shared_w2, params.shared_w3,
                         work.moe, work.moe_bf16.first(d), params.image_token, params.bias_vl);
  } else {
    rms_norm(work.collapsed_bf16.first(d), params.norm_weight, work.norm,
             work.normalized_bf16.first(d));
    full_moe(work.normalized_bf16.first(d), params.gate, params.bias, params.experts,
             params.shared_w1, params.shared_w2, params.shared_w3, work.moe,
             work.moe_bf16.first(d), params.image_token, params.bias_vl);
  }
  hc_post(work.moe_bf16.first(d), residual, mixes.post_bits, mixes.comb_bits, work.post,
          out.first(length));

  if (trace != nullptr) {
    std::copy(mixes.post_bits.begin(), mixes.post_bits.end(), trace->post_bits.begin());
    std::copy(mixes.comb_bits.begin(), mixes.comb_bits.end(), trace->comb_bits.begin());
    std::copy_n(work.collapsed_bf16.begin(), d, trace->collapsed_bf16.begin());
    std::copy_n(work.normalized_bf16.begin(), d, trace->normalized_bf16.begin());
    std::copy_n(work.moe_bf16.begin(), d, trace->moe_bf16.begin());
  }
  return mixes.pre_bits;
}

}  // namespace

namespace detail {

FfnShape validate_ffn_shapes(const FfnParams& params, const FfnWorkspace& work,
                             std::span<const std::uint16_t> out) {
  const std::size_t d = params.hc.dim;
  require(d != 0 && d <= kStatisticLimit / kMhcCopies,
          "FFN D must be positive with H*D at most 2**24");
  const std::size_t length = kMhcCopies * d;
  require(params.norm_weight.size() == d, "FFN norm weight length must equal D");
  require(params.hc.scale_bits.size() == 3 && params.hc.base_bits.size() == kMhcMixCount,
          "FFN mHC scale or base shape is invalid");
  require(params.hc.fn_bits.size() == kMhcMixCount * length,
          "FFN mHC projection length must be (2+H)*H*H*D");
  require(work.pre.collapsed_bits.size() >= d && work.norm.normalized_bits.size() >= d &&
              work.norm.weighted_bits.size() >= d && work.collapsed_bf16.size() >= d &&
              work.normalized_bf16.size() >= d && work.moe_bf16.size() >= d,
          "FFN pre, norm or boundary workspace capacity is smaller than D");
  require(work.post.expanded_bits.size() >= length && work.post.mixed_bits.size() >= length &&
              work.post.merged_bits.size() >= length && out.size() >= length,
          "FFN post workspace or output capacity is smaller than H*D");

  const GateMatrix& gate = params.gate;
  const RoutedWorkspace& routed = work.moe.routed;
  require(gate.n >= kRouterTopK && gate.k == d, "FFN gate requires N >= 6 and K equal to D");
  require(gate.weight_bf16.size() == gate.n * gate.k, "FFN gate weight length must equal N*K");
  require(params.bias.size() == gate.n &&
              (!params.bias_vl.has_value() || params.bias_vl->size() == gate.n),
          "FFN router bias lengths must equal N");
  require(routed.router.linear_bits.size() >= gate.n &&
              routed.router.temp_bits.size() >= gate.n &&
              routed.router.softplus_bits.size() >= gate.n &&
              routed.router.score_bits.size() >= gate.n &&
              routed.router.selection_bits.size() >= gate.n,
          "FFN router workspace capacity is smaller than N");
  require(params.experts.size() == gate.n, "FFN routed expert count must equal gate N");
  require(work.moe.routed_bits.size() >= d && routed.expert_output.size() >= d &&
              routed.accumulator_bits.size() >= d && work.moe.merged_bits.size() >= d,
          "FFN MoE workspace capacity is smaller than D");

  const auto future_input = std::span<const std::uint16_t>(work.normalized_bf16.data(), d);
  const std::size_t h = params.experts.front().w1.n;
  for (const RoutedExpert& expert : params.experts) {
    require(expert.w1.n == h, "FFN routed experts must share one hidden dimension");
    df::quant::detail::validate_expert_parameters(future_input, expert.w1, expert.w2, expert.w3,
                                                   routed.expert, routed.expert_output);
  }
  df::quant::detail::validate_shared_expert_parameters(
      future_input, params.shared_w1, params.shared_w2, params.shared_w3, work.moe.shared,
      work.moe.shared_output);
  require(params.shared_w1.n == h, "FFN routed and shared experts must use one common I");
  return FfnShape{d, length, h};
}

void validate_ffn_parameter_contents(const FfnParams& params) {
  require_finite_fp32(params.hc.fn_bits, "FFN mHC projection contains nonfinite FP32 values");
  require_finite_fp32(params.hc.scale_bits, "FFN mHC scale contains nonfinite FP32 values");
  require_finite_fp32(params.hc.base_bits, "FFN mHC base contains nonfinite FP32 values");
  require_finite_bf16(params.norm_weight, "FFN norm weight contains nonfinite BF16 values");

  const std::span<const std::uint16_t> no_generated_input{};
  validate_routed_contents(no_generated_input, params.gate, params.bias, params.experts,
                           params.bias_vl);
  df::quant::detail::validate_shared_expert_contents(
      no_generated_input, params.shared_w1, params.shared_w2, params.shared_w3);
}

std::array<std::uint32_t, kMhcCopies> trace_ffn(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, FfnParams params,
    FfnWorkspace work, std::span<std::uint16_t> out,
    const FfnTrace& trace) {
  return evaluate(residual, incoming_pre, params, work, out, &trace, false);
}

std::array<std::uint32_t, kMhcCopies> run_ffn(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, FfnParams params,
    FfnWorkspace work, std::span<std::uint16_t> out) {
  return evaluate(residual, incoming_pre, params, work, out, nullptr, true);
}

}  // namespace detail

std::array<std::uint32_t, kMhcCopies> ffn(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, FfnParams params,
    FfnWorkspace work, std::span<std::uint16_t> out) {
  return evaluate(residual, incoming_pre, params, work, out, nullptr, false);
}

}  // namespace df::core
