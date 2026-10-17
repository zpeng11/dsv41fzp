#include "df/core/full_moe.h"

#include "../quant/detail.h"
#include "full_moe_detail.h"
#include "moe_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>

namespace df::core {
namespace {

using df::quant::SharedExpertMatrix;

std::size_t checked_bytes(std::size_t count, std::size_t width) {
  if (width == 0) {
    throw std::invalid_argument("full MoE element width must be nonzero");
  }
  if (count > std::numeric_limits<std::size_t>::max() / width) {
    throw std::invalid_argument("full MoE element or byte count overflows size_t");
  }
  return count * width;
}

void check_span_range(std::uintptr_t address, std::size_t count, std::size_t width) {
  detail::check_scratch_range(address, count, width);
}

template <class T, std::size_t Extent>
void check_range(std::span<T, Extent> values) {
  check_span_range(reinterpret_cast<std::uintptr_t>(values.data()), values.size(), sizeof(T));
}

void require_disjoint(std::span<const std::byte> read, std::span<std::byte> write) {
  df::quant::detail::require_disjoint(read, read.size(), write, write.size());
}

void require_disjoint(std::span<std::byte> left, std::span<std::byte> right) {
  df::quant::detail::require_disjoint(left, left.size(), right, right.size());
}

// Every read-only payload of both branches, including the routed descriptor table and
// the unselected experts, is visited through one place so the union preflight cannot
// drift from the actual read set.
template <class Visit>
void for_each_read(std::span<const std::uint16_t> input, GateMatrix gate,
                   std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
                   SharedExpertMatrix w1, SharedExpertMatrix w2, SharedExpertMatrix w3,
                   const std::optional<std::span<const std::uint32_t>>& bias_vl, Visit visit) {
  visit(std::as_bytes(input));
  visit(std::as_bytes(gate.weight_bf16));
  visit(std::as_bytes(bias));
  visit(std::as_bytes(experts));
  if (bias_vl.has_value()) {
    visit(std::as_bytes(*bias_vl));
  }
  for (const RoutedExpert& expert : experts) {
    for (const df::quant::ExpertMatrix matrix : {expert.w1, expert.w2, expert.w3}) {
      visit(std::as_bytes(matrix.w_packed));
      visit(std::as_bytes(matrix.scale_b));
    }
  }
  for (const SharedExpertMatrix matrix : {w1, w2, w3}) {
    visit(std::as_bytes(matrix.w_codes));
    visit(std::as_bytes(matrix.scale_b));
  }
}

struct UnionCounts {
  std::size_t d;
  std::size_t h;
};

// One effective scratch prefix: the element type is needed for the byte range, and the
// address is kept as an integer so the range check stays a scalar address/count test.
struct ScratchPrefix {
  std::uintptr_t address;
  std::size_t count;
  std::size_t width;

  std::span<std::byte> bytes() const {
    return {reinterpret_cast<std::byte*>(address), count * width};
  }
};

// Both branches plus the three new work spans: only effective prefixes and never the
// capacity tails. The caller compares these addresses against each other and against
// every read, so the list is built in exactly one place.
template <class T>
void push(std::array<ScratchPrefix, 24>& prefixes, std::size_t& count,
          std::span<T> values) {
  prefixes[count++] = ScratchPrefix{reinterpret_cast<std::uintptr_t>(values.data()),
                                    values.size(), sizeof(T)};
}

std::size_t scratch_prefixes(const FullMoEWorkspace& work, GateMatrix gate,
                             const UnionCounts& sizes,
                             std::array<ScratchPrefix, 24>& prefixes) {
  const std::size_t n = gate.n;
  const std::size_t d = sizes.d;
  const std::size_t h = sizes.h;
  std::size_t count = 0;
  push(prefixes, count, work.routed.router.linear_bits.first(n));
  push(prefixes, count, work.routed.router.temp_bits.first(n));
  push(prefixes, count, work.routed.router.softplus_bits.first(n));
  push(prefixes, count, work.routed.router.score_bits.first(n));
  push(prefixes, count, work.routed.router.selection_bits.first(n));
  push(prefixes, count, work.routed.expert.input_codes.first(d));
  push(prefixes, count, work.routed.expert.input_scales.first(d / 32));
  push(prefixes, count, work.routed.expert.gate.first(h));
  push(prefixes, count, work.routed.expert.up.first(h));
  push(prefixes, count, work.routed.expert.hidden.first(h));
  push(prefixes, count, work.routed.expert.hidden_codes.first(h));
  push(prefixes, count, work.routed.expert.hidden_scales.first(h / 32));
  push(prefixes, count, work.routed.expert_output.first(d));
  push(prefixes, count, work.routed.accumulator_bits.first(d));
  push(prefixes, count, work.shared.input_codes.first(d));
  push(prefixes, count, work.shared.input_scales.first(d / 32));
  push(prefixes, count, work.shared.gate.first(h));
  push(prefixes, count, work.shared.up.first(h));
  push(prefixes, count, work.shared.hidden.first(h));
  push(prefixes, count, work.shared.hidden_codes.first(h));
  push(prefixes, count, work.shared.hidden_scales.first(h / 32));
  push(prefixes, count, work.routed_bits.first(d));
  push(prefixes, count, work.shared_output.first(d));
  push(prefixes, count, work.merged_bits.first(d));
  return count;
}

void check_union_storage(std::span<const std::uint16_t> input, GateMatrix gate,
                         std::span<const std::uint32_t> bias,
                         std::span<const RoutedExpert> experts, SharedExpertMatrix w1,
                         SharedExpertMatrix w2, SharedExpertMatrix w3, FullMoEWorkspace work,
                         std::span<std::uint16_t> out, const detail::FullMoETrace* trace,
                         const std::optional<std::span<const std::uint32_t>>& bias_vl,
                         const UnionCounts& sizes) {
  const std::size_t d = sizes.d;
  std::array<ScratchPrefix, 24> prefixes{};
  const std::size_t scratch_count = scratch_prefixes(work, gate, sizes, prefixes);
  std::array<std::span<std::byte>, 24> scratch{};
  for (std::size_t i = 0; i < scratch_count; ++i) {
    detail::check_scratch_range(prefixes[i].address, prefixes[i].count, prefixes[i].width);
    scratch[i] = prefixes[i].bytes();
  }

  const auto out_full = std::as_writable_bytes(out);
  for (std::size_t i = 0; i < scratch_count; ++i) {
    for_each_read(input, gate, bias, experts, w1, w2, w3, bias_vl,
                  [&](std::span<const std::byte> read) { require_disjoint(read, scratch[i]); });
    for (std::size_t j = 0; j < i; ++j) {
      require_disjoint(scratch[j], scratch[i]);
    }
    require_disjoint(scratch[i], out_full);
    if (trace != nullptr) {
      require_disjoint(scratch[i], std::as_writable_bytes(trace->routed_bits));
      require_disjoint(scratch[i], std::as_writable_bytes(trace->shared_bf16));
      require_disjoint(scratch[i], std::as_writable_bytes(trace->merged_bits));
    }
  }

  const auto out_write = std::as_writable_bytes(out.first(d));
  const auto check_reads_against = [&](std::span<std::byte> write) {
    for_each_read(input, gate, bias, experts, w1, w2, w3, bias_vl,
                  [&](std::span<const std::byte> read) { require_disjoint(read, write); });
  };
  check_reads_against(out_write);
  if (trace == nullptr) {
    return;
  }

  const std::array<std::span<std::byte>, 3> trace_full{
      std::as_writable_bytes(trace->routed_bits), std::as_writable_bytes(trace->shared_bf16),
      std::as_writable_bytes(trace->merged_bits)};
  const std::array<std::span<std::byte>, 3> trace_write{
      std::as_writable_bytes(trace->routed_bits.first(d)),
      std::as_writable_bytes(trace->shared_bf16.first(d)),
      std::as_writable_bytes(trace->merged_bits.first(d))};
  for (std::size_t i = 0; i < trace_full.size(); ++i) {
    require_disjoint(out_full, trace_full[i]);
    for (std::size_t j = 0; j < i; ++j) {
      require_disjoint(trace_full[j], trace_full[i]);
    }
    check_reads_against(trace_write[i]);
  }
}

// All metadata, capacity, count and address-range checks of both branches run before any
// numerical payload is read; every supplied parameter of either branch is validated
// before either branch is evaluated.
UnionCounts preflight(std::span<const std::uint16_t> input, GateMatrix gate,
                      std::span<const std::uint32_t> bias,
                      std::span<const RoutedExpert> experts, SharedExpertMatrix w1,
                      SharedExpertMatrix w2, SharedExpertMatrix w3, FullMoEWorkspace work,
                      std::span<std::uint16_t> out, const detail::FullMoETrace* trace,
                      const std::optional<std::span<const std::uint32_t>>& bias_vl) {
  check_range(input);
  check_range(gate.weight_bf16);
  check_range(bias);
  check_range(experts);
  check_range(out);
  for (const SharedExpertMatrix matrix : {w1, w2, w3}) {
    check_range(matrix.w_codes);
    check_range(matrix.scale_b);
  }
  check_range(work.routed_bits);
  check_range(work.shared_output);
  check_range(work.merged_bits);
  if (bias_vl.has_value()) {
    check_range(*bias_vl);
  }
  if (trace != nullptr) {
    check_range(trace->routed_bits);
    check_range(trace->shared_bf16);
    check_range(trace->merged_bits);
  }

  const detail::RoutedCounts routed_counts = detail::validate_routed_parameters(
      input, gate, bias, experts, work.routed, work.routed_bits, bias_vl);
  df::quant::detail::validate_shared_expert_parameters(input, w1, w2, w3, work.shared,
                                                       work.shared_output);
  const UnionCounts sizes{routed_counts.d, routed_counts.h};
  if (w1.n != sizes.h) {
    throw std::invalid_argument("routed and shared experts must share D and H");
  }
  if (work.merged_bits.size() < sizes.d || out.size() < sizes.d) {
    throw std::invalid_argument("full MoE merged or output capacity is smaller than D");
  }
  if (trace != nullptr &&
      (trace->routed_bits.size() < sizes.d || trace->shared_bf16.size() < sizes.d ||
       trace->merged_bits.size() < sizes.d)) {
    throw std::invalid_argument("full MoE trace capacity is smaller than D");
  }
  check_union_storage(input, gate, bias, experts, w1, w2, w3, work, out, trace, bias_vl, sizes);
  return sizes;
}

// The single core behind the ordinary and observed entries; recording never feeds back
// into the arithmetic and the joined result is committed only after both branches.
void evaluate(std::span<const std::uint16_t> input, GateMatrix gate,
              std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
              SharedExpertMatrix shared_w1, SharedExpertMatrix shared_w2,
              SharedExpertMatrix shared_w3, FullMoEWorkspace work, std::span<std::uint16_t> out,
              const detail::FullMoETrace* trace, bool image_token,
              std::optional<std::span<const std::uint32_t>> bias_vl) {
  const GateMatrix gate_snapshot = gate;
  const FullMoEWorkspace work_snapshot = work;
  const std::array<SharedExpertMatrix, 3> shared_snapshot{shared_w1, shared_w2, shared_w3};
  const auto bias_vl_snapshot = bias_vl;
  const detail::FullMoETrace trace_snapshot =
      trace == nullptr ? detail::FullMoETrace{} : *trace;

  const UnionCounts sizes = preflight(input, gate_snapshot, bias, experts, shared_snapshot[0],
                                      shared_snapshot[1], shared_snapshot[2], work_snapshot, out,
                                      trace == nullptr ? nullptr : &trace_snapshot,
                                      bias_vl_snapshot);
  detail::validate_routed_contents(input, gate_snapshot, bias, experts, bias_vl_snapshot);
  df::quant::detail::validate_shared_expert_contents(input, shared_snapshot[0],
                                                     shared_snapshot[1], shared_snapshot[2]);

  const std::size_t d = sizes.d;
  routed(input, gate_snapshot, bias, experts, work_snapshot.routed,
         work_snapshot.routed_bits.first(d), image_token, bias_vl_snapshot);
  df::quant::shared_expert(input, shared_snapshot[0], shared_snapshot[1], shared_snapshot[2],
                           work_snapshot.shared, work_snapshot.shared_output.first(d));
  detail::merge_full_moe(work_snapshot.routed_bits.first(d), work_snapshot.shared_output.first(d),
                         work_snapshot.merged_bits.first(d), out.first(d));
  if (trace != nullptr) {
    std::copy_n(work_snapshot.routed_bits.begin(), d, trace_snapshot.routed_bits.begin());
    std::copy_n(work_snapshot.shared_output.begin(), d, trace_snapshot.shared_bf16.begin());
    std::copy_n(work_snapshot.merged_bits.begin(), d, trace_snapshot.merged_bits.begin());
  }
}

}  // namespace

namespace detail {

void check_scratch_range(std::uintptr_t address, std::size_t count, std::size_t width) {
  const std::size_t bytes = checked_bytes(count, width);
  if (bytes == 0) {
    return;
  }
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - address) {
    throw std::invalid_argument("full MoE address range overflows uintptr_t");
  }
}

void merge_full_moe(std::span<const std::uint32_t> routed_bits,
                    std::span<const std::uint16_t> shared_bf16,
                    std::span<std::uint32_t> merged_bits, std::span<std::uint16_t> out) {
  check_range(routed_bits);
  check_range(shared_bf16);
  check_range(merged_bits);
  check_range(out);
  const std::size_t d = routed_bits.size();
  if (shared_bf16.size() < d || merged_bits.size() < d || out.size() < d) {
    throw std::invalid_argument("full MoE merge capacity is smaller than D");
  }
  const auto merged_write = merged_bits.first(d);
  const auto out_write = out.first(d);
  require_disjoint(std::as_bytes(routed_bits), std::as_writable_bytes(merged_write));
  require_disjoint(std::as_bytes(shared_bf16), std::as_writable_bytes(merged_write));
  require_disjoint(std::as_bytes(routed_bits), std::as_writable_bytes(out_write));
  require_disjoint(std::as_bytes(shared_bf16), std::as_writable_bytes(out_write));
  require_disjoint(std::as_writable_bytes(merged_write), std::as_writable_bytes(out));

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
  const FullMoETrace snapshot = trace;
  evaluate(input, gate, bias, experts, shared_w1, shared_w2, shared_w3, work, out, &snapshot,
           image_token, bias_vl);
}

}  // namespace detail

void full_moe(std::span<const std::uint16_t> input, GateMatrix gate,
              std::span<const std::uint32_t> bias, std::span<const RoutedExpert> experts,
              df::quant::SharedExpertMatrix shared_w1, df::quant::SharedExpertMatrix shared_w2,
              df::quant::SharedExpertMatrix shared_w3, FullMoEWorkspace work,
              std::span<std::uint16_t> out, bool image_token,
              std::optional<std::span<const std::uint32_t>> bias_vl) {
  evaluate(input, gate, bias, experts, shared_w1, shared_w2, shared_w3, work, out, nullptr,
           image_token, bias_vl);
}

}  // namespace df::core
