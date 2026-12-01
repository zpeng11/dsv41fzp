#include "df/core/full_moe.h"

#include "../profile.h"
#include "../quant/detail.h"
#include "full_moe_detail.h"
#include "moe_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace df::core {
namespace {

using df::quant::SharedExpertMatrix;

// The single core behind the ordinary and observed entries; recording never feeds back
// into the arithmetic.
void evaluate(std::span<const std::uint16_t> input, GateMatrix gate,
              std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
              SharedExpertMatrix shared_w1, SharedExpertMatrix shared_w2,
              SharedExpertMatrix shared_w3, FullMoEWorkspace work, std::span<std::uint16_t> out,
              const detail::FullMoETrace* trace, bool image_token,
              std::optional<std::span<const std::uint32_t>> bias_vl, bool parameters_bound) {
  const std::size_t d = gate.k;
  assert(work.routed_bits.size() >= d && work.shared_output.size() >= d &&
         work.merged_bits.size() >= d && out.size() >= d);
  assert(trace == nullptr ||
         (trace->routed_bits.size() >= d && trace->shared_bf16.size() >= d &&
          trace->merged_bits.size() >= d));

  {
    profile::Scope scope(profile::Component::routed_experts);
    if (parameters_bound) {
      detail::run_routed(input, gate, bias, experts, work.routed, work.routed_bits.first(d),
                         image_token, bias_vl);
    } else {
      routed(input, gate, bias, experts, work.routed, work.routed_bits.first(d), image_token,
             bias_vl);
    }
  }
  {
    profile::Scope scope(profile::Component::shared_expert);
    if (parameters_bound) {
      df::quant::detail::run_shared_expert(input, shared_w1, shared_w2, shared_w3, work.shared,
                                           work.shared_output.first(d));
    } else {
      df::quant::shared_expert(input, shared_w1, shared_w2, shared_w3, work.shared,
                               work.shared_output.first(d));
    }
  }
  detail::merge_full_moe(work.routed_bits.first(d), work.shared_output.first(d),
                         work.merged_bits.first(d), out.first(d));
  if (trace != nullptr) {
    std::copy_n(work.routed_bits.begin(), d, trace->routed_bits.begin());
    std::copy_n(work.shared_output.begin(), d, trace->shared_bf16.begin());
    std::copy_n(work.merged_bits.begin(), d, trace->merged_bits.begin());
  }
}

}  // namespace

namespace detail {

void merge_full_moe(std::span<const std::uint32_t> routed_bits,
                    std::span<const std::uint16_t> shared_bf16,
                    std::span<std::uint32_t> merged_bits, std::span<std::uint16_t> out) {
  const std::size_t d = routed_bits.size();
  assert(shared_bf16.size() >= d && merged_bits.size() >= d && out.size() >= d);
  const auto merged_write = merged_bits.first(d);
  const auto out_write = out.first(d);
  std::copy(routed_bits.begin(), routed_bits.end(), merged_write.begin());
  accumulate_expert_output(shared_bf16.first(d), merged_write);
  for (std::size_t index = 0; index < d; ++index) {
    out_write[index] = df::quant::detail::bf16_rne(merged_write[index]);
  }
}

void trace_full_moe(std::span<const std::uint16_t> input, GateMatrix gate,
                    std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
                    df::quant::SharedExpertMatrix shared_w1,
                    df::quant::SharedExpertMatrix shared_w2,
                    df::quant::SharedExpertMatrix shared_w3, FullMoEWorkspace work,
                    std::span<std::uint16_t> out, const FullMoETrace& trace, bool image_token,
                    std::optional<std::span<const std::uint32_t>> bias_vl) {
  evaluate(input, gate, bias, experts, shared_w1, shared_w2, shared_w3, work, out, &trace,
           image_token, bias_vl, false);
}

void run_full_moe(std::span<const std::uint16_t> input, GateMatrix gate,
                  std::span<const std::uint32_t> bias,
                  std::span<const RoutedExpert> experts,
                  df::quant::SharedExpertMatrix shared_w1,
                  df::quant::SharedExpertMatrix shared_w2,
                  df::quant::SharedExpertMatrix shared_w3, FullMoEWorkspace work,
                  std::span<std::uint16_t> out, bool image_token,
                  std::optional<std::span<const std::uint32_t>> bias_vl) {
  evaluate(input, gate, bias, experts, shared_w1, shared_w2, shared_w3, work, out, nullptr,
           image_token, bias_vl, true);
}

}  // namespace detail

void full_moe(std::span<const std::uint16_t> input, GateMatrix gate,
              std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
              df::quant::SharedExpertMatrix shared_w1, df::quant::SharedExpertMatrix shared_w2,
              df::quant::SharedExpertMatrix shared_w3, FullMoEWorkspace work,
              std::span<std::uint16_t> out, bool image_token,
              std::optional<std::span<const std::uint32_t>> bias_vl) {
  evaluate(input, gate, bias, experts, shared_w1, shared_w2, shared_w3, work, out, nullptr,
           image_token, bias_vl, false);
}

}  // namespace df::core
