#pragma once

#include "df/core/ffn.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

// P0037 private same-core observation plus the metadata/storage/contents split
// and range enumerators reused by the P0044 block union preflight. The split is
// additive: the ordinary and observed FFN entries keep their previous order and
// rejected-argument behavior.
namespace df::core::detail {

struct FfnTrace {
  std::span<std::uint32_t> post_bits;
  std::span<std::uint32_t> comb_bits;
  std::span<std::uint16_t> collapsed_bf16;
  std::span<std::uint16_t> normalized_bf16;
  std::span<std::uint16_t> moe_bf16;
};

inline constexpr std::size_t kFfnWorkspacePrefixCount = 33;

// Effective dimensions reported by the FFN metadata preflight. The values drive
// both the nested workspace prefixes and the union storage checks of callers.
struct FfnSizes {
  std::size_t d;
  std::size_t length;
  std::size_t routed_h;
  std::size_t routed_input_groups;
  std::size_t routed_hidden_groups;
  std::size_t shared_input_groups;
  std::size_t shared_hidden_groups;
};

// Enumerates every borrowed FFN input except the residual before evaluating.
// Each visited span is a caller-owned read range; the residual is kept separate
// so a composing caller can distinguish its generated Attention output from the
// external parameter material.
template <class Visit>
void for_each_ffn_parameter_read(std::span<const std::uint32_t> incoming_pre,
                                 const FfnParams& params, Visit&& visit) {
  visit(incoming_pre);
  visit(params.hc.fn_bits);
  visit(params.hc.scale_bits);
  visit(params.hc.base_bits);
  visit(params.norm_weight);
  visit(params.gate.weight_bf16);
  visit(params.bias);
  visit(params.experts);
  if (params.bias_vl.has_value()) {
    visit(*params.bias_vl);
  }
  for (const RoutedExpert& expert : params.experts) {
    for (const df::quant::ExpertMatrix matrix : {expert.w1, expert.w2, expert.w3}) {
      visit(matrix.w_packed);
      visit(matrix.scale_b);
    }
  }
  for (const df::quant::SharedExpertMatrix matrix :
       {params.shared_w1, params.shared_w2, params.shared_w3}) {
    visit(matrix.w_codes);
    visit(matrix.scale_b);
  }
}

template <class Visit>
void for_each_ffn_read(std::span<const std::uint16_t> residual,
                       std::span<const std::uint32_t> incoming_pre,
                       const FfnParams& params, Visit&& visit) {
  visit(residual);
  for_each_ffn_parameter_read(incoming_pre, params, visit);
}

// Enumerates the effective FFN workspace write prefixes in the same order as
// the union preflight. Unused workspace tails are never visited.
template <class Visit>
void for_each_ffn_workspace_prefix(const FfnWorkspace& work, const FfnParams& params,
                                   const FfnSizes& sizes, Visit&& visit) {
  visit(work.pre.collapsed_bits.first(sizes.d));
  visit(work.norm.normalized_bits.first(sizes.d));
  visit(work.norm.weighted_bits.first(sizes.d));
  visit(work.moe.routed.router.linear_bits.first(params.gate.n));
  visit(work.moe.routed.router.temp_bits.first(params.gate.n));
  visit(work.moe.routed.router.softplus_bits.first(params.gate.n));
  visit(work.moe.routed.router.score_bits.first(params.gate.n));
  visit(work.moe.routed.router.selection_bits.first(params.gate.n));
  visit(work.moe.routed.expert.input_codes.first(sizes.d));
  visit(work.moe.routed.expert.input_scales.first(sizes.routed_input_groups));
  visit(work.moe.routed.expert.gate.first(sizes.routed_h));
  visit(work.moe.routed.expert.up.first(sizes.routed_h));
  visit(work.moe.routed.expert.hidden.first(sizes.routed_h));
  visit(work.moe.routed.expert.hidden_codes.first(sizes.routed_h));
  visit(work.moe.routed.expert.hidden_scales.first(sizes.routed_hidden_groups));
  visit(work.moe.routed.expert_output.first(sizes.d));
  visit(work.moe.routed.accumulator_bits.first(sizes.d));
  visit(work.moe.shared.input_codes.first(sizes.d));
  visit(work.moe.shared.input_scales.first(sizes.shared_input_groups));
  visit(work.moe.shared.gate.first(sizes.routed_h));
  visit(work.moe.shared.up.first(sizes.routed_h));
  visit(work.moe.shared.hidden.first(sizes.routed_h));
  visit(work.moe.shared.hidden_codes.first(sizes.routed_h));
  visit(work.moe.shared.hidden_scales.first(sizes.shared_hidden_groups));
  visit(work.moe.routed_bits.first(sizes.d));
  visit(work.moe.shared_output.first(sizes.d));
  visit(work.moe.merged_bits.first(sizes.d));
  visit(work.post.expanded_bits.first(sizes.length));
  visit(work.post.mixed_bits.first(sizes.length));
  visit(work.post.merged_bits.first(sizes.length));
  visit(work.collapsed_bf16.first(sizes.d));
  visit(work.normalized_bf16.first(sizes.d));
  visit(work.moe_bf16.first(sizes.d));
}

FfnSizes validate_ffn_metadata(std::span<const std::uint16_t> residual,
                               std::span<const std::uint32_t> incoming_pre,
                               const FfnParams& params, const FfnWorkspace& work,
                               std::span<std::uint16_t> out,
                               const FfnTrace* trace);

void validate_ffn_storage(std::span<const std::uint16_t> residual,
                          std::span<const std::uint32_t> incoming_pre,
                          const FfnParams& params, const FfnWorkspace& work,
                          std::span<std::uint16_t> out, const FfnTrace* trace,
                          const FfnSizes& sizes);

void validate_ffn_contents(std::span<const std::uint16_t> residual,
                           std::span<const std::uint32_t> incoming_pre,
                           const FfnParams& params);

// Validates every borrowed FFN parameter payload without requiring the MoE
// input generated by the caller. A composing entry uses this before numerical
// evaluation and lets the ordinary FFN entry validate the generated residual
// and pre when they actually exist.
void validate_ffn_parameter_contents(const FfnParams& params);

std::array<std::uint32_t, kMhcCopies> trace_ffn(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, FfnParams params,
    FfnWorkspace work, std::span<std::uint16_t> out,
    const FfnTrace& trace);

}  // namespace df::core::detail
