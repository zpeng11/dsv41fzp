#include "df/core/moe.h"

#include "../profile.h"
#include "../quant/detail.h"
#include "../trace.h"
#include "moe_detail.h"
#include "router_detail.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace df::core {
namespace {

// Every globally indexed expert is checked, selected or not, as ref/moe.py does.
void validate_experts(std::span<const std::uint16_t> input,
                      std::span<const RoutedExpert> experts) {
  for (const RoutedExpert& expert : experts) {
    df::quant::detail::validate_expert_contents(input, expert.w1, expert.w2, expert.w3, false, 0);
  }
}

struct RoutedPair {
  std::size_t index;
  std::uint32_t weight_bits;
};

void evaluate(std::span<const std::uint16_t> input, GateMatrix gate,
              std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
              RoutedWorkspace work, std::span<std::uint32_t> out, detail::RoutedTrace* trace,
              bool image_token, std::optional<std::span<const std::uint32_t>> bias_vl,
              bool parameters_bound) {
  const std::size_t d = gate.k;
  assert(experts.size() == gate.n);
  assert(out.size() >= d && work.expert_output.size() >= d && work.accumulator_bits.size() >= d);
  assert(trace == nullptr || trace->partial_sums_bits.size() >= kRouterTopK * d);
  if (!parameters_bound) {
    validate_experts(input, experts);
  }

  const RouteResult route_result = [&] {
    profile::DetailScope scope(profile::Component::routed_router);
    return parameters_bound
               ? detail::run_route(input, gate, bias, work.router, image_token, bias_vl)
               : route(input, gate, bias, work.router, image_token, bias_vl);
  }();
  df::trace::record_routing(route_result.indices, route_result.weights_bits);
  std::array<RoutedPair, kRouterTopK> pairs{};
  for (std::size_t slot = 0; slot < kRouterTopK; ++slot) {
    pairs[slot] = RoutedPair{route_result.indices[slot], route_result.weights_bits[slot]};
  }
  for (std::size_t slot = 1; slot < pairs.size(); ++slot) {
    const RoutedPair candidate = pairs[slot];
    std::size_t position = slot;
    while (position > 0 && candidate.index < pairs[position - 1].index) {
      pairs[position] = pairs[position - 1];
      --position;
    }
    pairs[position] = candidate;
  }

  const auto accumulator = work.accumulator_bits.first(d);
  std::fill(accumulator.begin(), accumulator.end(), 0u);
  std::array<std::size_t, kRouterTopK> expert_indices{};
  for (std::size_t slot = 0; slot < kRouterTopK; ++slot) {
    const RoutedPair pair = pairs[slot];
    expert_indices[slot] = pair.index;
    const RoutedExpert& expert = experts[pair.index];
    if (parameters_bound) {
      df::quant::detail::run_expert(input, expert.w1, expert.w2, expert.w3, pair.weight_bits,
                                    work.expert, work.expert_output.first(d));
    } else {
      df::quant::expert(input, expert.w1, expert.w2, expert.w3, pair.weight_bits, work.expert,
                        work.expert_output.first(d));
    }
    const auto partial = trace == nullptr ? std::span<std::uint32_t>{}
                                          : trace->partial_sums_bits.subspan(slot * d, d);
    detail::accumulate_expert_output(work.expert_output.first(d), accumulator, partial);
  }

  if (trace != nullptr) {
    trace->route = route_result;
    trace->expert_indices = expert_indices;
  }
  std::copy(accumulator.begin(), accumulator.end(), out.begin());
}

}  // namespace

namespace detail {

void validate_routed_contents(std::span<const std::uint16_t> input, GateMatrix gate,
                              std::span<const std::uint32_t> bias,
                              std::span<const RoutedExpert> experts,
                              const std::optional<std::span<const std::uint32_t>>& bias_vl) {
  detail::validate_router_contents(input, gate, bias, bias_vl);
  validate_experts(input, experts);
}

void accumulate_expert_output(std::span<const std::uint16_t> expert_output,
                              std::span<std::uint32_t> accumulator,
                              std::span<std::uint32_t> partial_sum) {
  const std::size_t count = expert_output.size();
  assert(accumulator.size() >= count && (partial_sum.empty() || partial_sum.size() >= count));
  const auto accumulator_write = accumulator.first(count);
  for (std::size_t column = 0; column < count; ++column) {
    accumulator_write[column] = df::quant::detail::add_fp32(
        accumulator_write[column], static_cast<std::uint32_t>(expert_output[column]) << 16);
  }
  if (!partial_sum.empty()) {
    std::copy(accumulator_write.begin(), accumulator_write.end(), partial_sum.begin());
  }
}

void trace_routed(std::span<const std::uint16_t> input, GateMatrix gate,
                  std::span<const std::uint32_t> bias,
                  std::span<const RoutedExpert> experts, RoutedWorkspace work,
                  std::span<std::uint32_t> out, RoutedTrace& trace, bool image_token,
                  std::optional<std::span<const std::uint32_t>> bias_vl) {
  evaluate(input, gate, bias, experts, work, out, &trace, image_token, bias_vl, false);
}

void run_routed(std::span<const std::uint16_t> input, GateMatrix gate,
                std::span<const std::uint32_t> bias,
                std::span<const RoutedExpert> experts, RoutedWorkspace work,
                std::span<std::uint32_t> out, bool image_token,
                std::optional<std::span<const std::uint32_t>> bias_vl) {
  evaluate(input, gate, bias, experts, work, out, nullptr, image_token, bias_vl, true);
}

}  // namespace detail

void routed(std::span<const std::uint16_t> input, GateMatrix gate,
            std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
            RoutedWorkspace work, std::span<std::uint32_t> out, bool image_token,
            std::optional<std::span<const std::uint32_t>> bias_vl) {
  evaluate(input, gate, bias, experts, work, out, nullptr, image_token, bias_vl, false);
}

}  // namespace df::core
