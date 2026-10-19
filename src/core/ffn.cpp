#include "df/core/ffn.h"

#include "../quant/detail.h"
#include "ffn_detail.h"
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

using ConstBytes = std::span<const std::byte>;
using MutableBytes = std::span<std::byte>;
using df::quant::SharedExpertMatrix;

constexpr std::size_t kStatisticLimit = std::size_t{1} << 24;
constexpr std::size_t kWorkspacePrefixCount = 33;

std::size_t checked_product(std::size_t left, std::size_t right, const char* message) {
  if (left != 0 && right > std::numeric_limits<std::size_t>::max() / left) {
    throw std::invalid_argument(message);
  }
  return left * right;
}

template <class T, std::size_t Extent>
void check_range(std::span<T, Extent> values) {
  detail::check_scratch_range(reinterpret_cast<std::uintptr_t>(values.data()), values.size(),
                              sizeof(T));
}

void require_disjoint(ConstBytes read, MutableBytes write) {
  df::quant::detail::require_disjoint(read, read.size(), write, write.size());
}

void require_disjoint(MutableBytes left, MutableBytes right) {
  df::quant::detail::require_disjoint(left, left.size(), right, right.size());
}

template <class Visit>
void for_each_read(std::span<const std::uint16_t> residual,
                   std::span<const std::uint32_t> incoming_pre,
                   const FfnParams& params, Visit visit) {
  visit(residual);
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
  for (const SharedExpertMatrix matrix :
       {params.shared_w1, params.shared_w2, params.shared_w3}) {
    visit(matrix.w_codes);
    visit(matrix.scale_b);
  }
}

template <class Visit>
void for_each_workspace_span(const FfnWorkspace& work, Visit visit) {
  visit(work.pre.collapsed_bits);
  visit(work.norm.normalized_bits);
  visit(work.norm.weighted_bits);
  visit(work.moe.routed.router.linear_bits);
  visit(work.moe.routed.router.temp_bits);
  visit(work.moe.routed.router.softplus_bits);
  visit(work.moe.routed.router.score_bits);
  visit(work.moe.routed.router.selection_bits);
  visit(work.moe.routed.expert.input_codes);
  visit(work.moe.routed.expert.input_scales);
  visit(work.moe.routed.expert.gate);
  visit(work.moe.routed.expert.up);
  visit(work.moe.routed.expert.hidden);
  visit(work.moe.routed.expert.hidden_codes);
  visit(work.moe.routed.expert.hidden_scales);
  visit(work.moe.routed.expert_output);
  visit(work.moe.routed.accumulator_bits);
  visit(work.moe.shared.input_codes);
  visit(work.moe.shared.input_scales);
  visit(work.moe.shared.gate);
  visit(work.moe.shared.up);
  visit(work.moe.shared.hidden);
  visit(work.moe.shared.hidden_codes);
  visit(work.moe.shared.hidden_scales);
  visit(work.moe.routed_bits);
  visit(work.moe.shared_output);
  visit(work.moe.merged_bits);
  visit(work.post.expanded_bits);
  visit(work.post.mixed_bits);
  visit(work.post.merged_bits);
  visit(work.collapsed_bf16);
  visit(work.normalized_bf16);
  visit(work.moe_bf16);
}

void check_all_ranges(std::span<const std::uint16_t> residual,
                      std::span<const std::uint32_t> incoming_pre,
                      const FfnParams& params, const FfnWorkspace& work,
                      std::span<std::uint16_t> out,
                      const detail::FfnTrace* trace) {
  for_each_read(residual, incoming_pre, params,
                [](auto values) { check_range(values); });
  for_each_workspace_span(work, [](auto values) { check_range(values); });
  check_range(out);
  if (trace != nullptr) {
    check_range(trace->post_bits);
    check_range(trace->comb_bits);
    check_range(trace->collapsed_bf16);
    check_range(trace->normalized_bf16);
    check_range(trace->moe_bf16);
  }
}

struct Sizes {
  std::size_t d;
  std::size_t length;
  std::size_t routed_h;
  std::size_t routed_input_groups;
  std::size_t routed_hidden_groups;
  std::size_t shared_input_groups;
  std::size_t shared_hidden_groups;
};

Sizes validate_metadata(std::span<const std::uint16_t> residual,
                        std::span<const std::uint32_t> incoming_pre,
                        const FfnParams& params, const FfnWorkspace& work,
                        std::span<std::uint16_t> out,
                        const detail::FfnTrace* trace) {
  check_all_ranges(residual, incoming_pre, params, work, out, trace);

  const std::size_t d = params.hc.dim;
  if (d == 0 || d > kStatisticLimit / kMhcCopies) {
    throw std::invalid_argument("FFN D must be positive with H*D at most 2**24");
  }
  const std::size_t length = checked_product(kMhcCopies, d, "FFN H*D overflows size_t");
  if (residual.size() != length || incoming_pre.size() != kMhcCopies) {
    throw std::invalid_argument("FFN residual and incoming pre shapes must be H*D and H");
  }
  if (params.norm_weight.size() != d) {
    throw std::invalid_argument("FFN norm weight length must equal D");
  }
  if (params.hc.scale_bits.size() != 3 || params.hc.base_bits.size() != kMhcMixCount) {
    throw std::invalid_argument("FFN mHC scale or base shape is invalid");
  }
  const std::size_t fn_count =
      checked_product(kMhcMixCount, length, "FFN mHC projection count overflows size_t");
  if (params.hc.fn_bits.size() != fn_count) {
    throw std::invalid_argument("FFN mHC projection length must be (2+H)*H*H*D");
  }

  if (work.pre.collapsed_bits.size() < d || work.norm.normalized_bits.size() < d ||
      work.norm.weighted_bits.size() < d || work.collapsed_bf16.size() < d ||
      work.normalized_bf16.size() < d || work.moe_bf16.size() < d) {
    throw std::invalid_argument("FFN pre, norm or boundary workspace capacity is smaller than D");
  }
  if (work.post.expanded_bits.size() < length || work.post.mixed_bits.size() < length ||
      work.post.merged_bits.size() < length || out.size() < length) {
    throw std::invalid_argument("FFN post workspace or output capacity is smaller than H*D");
  }
  if (work.moe.merged_bits.size() < d) {
    throw std::invalid_argument("FFN full MoE merge workspace capacity is smaller than D");
  }
  if (trace != nullptr &&
      (trace->post_bits.size() < kMhcCopies ||
       trace->comb_bits.size() < kMhcCopies * kMhcCopies ||
       trace->collapsed_bf16.size() < d || trace->normalized_bf16.size() < d ||
       trace->moe_bf16.size() < d)) {
    throw std::invalid_argument("FFN trace capacity is smaller than its stage");
  }

  const auto future_input =
      std::span<const std::uint16_t>(work.normalized_bf16.data(), d);
  const detail::RoutedCounts routed = detail::validate_routed_parameters(
      future_input, params.gate, params.bias, params.experts, work.moe.routed,
      work.moe.routed_bits, params.bias_vl);
  const df::quant::detail::SharedExpertCounts shared =
      df::quant::detail::validate_shared_expert_parameters(
          future_input, params.shared_w1, params.shared_w2, params.shared_w3,
          work.moe.shared, work.moe.shared_output);
  if (routed.d != d || params.shared_w1.n != routed.h) {
    throw std::invalid_argument("FFN routed and shared experts must use D and one common I");
  }

  return Sizes{d,
               length,
               routed.h,
               routed.input_groups,
               routed.hidden_groups,
               shared.input_groups,
               shared.hidden_groups};
}

template <class T, std::size_t N>
void push(std::array<MutableBytes, N>& writes, std::size_t& count,
          std::span<T> values) {
  writes[count++] = std::as_writable_bytes(values);
}

std::array<MutableBytes, kWorkspacePrefixCount> workspace_prefixes(
    const FfnWorkspace& work, const FfnParams& params, const Sizes& sizes) {
  std::array<MutableBytes, kWorkspacePrefixCount> writes{};
  std::size_t count = 0;
  push(writes, count, work.pre.collapsed_bits.first(sizes.d));
  push(writes, count, work.norm.normalized_bits.first(sizes.d));
  push(writes, count, work.norm.weighted_bits.first(sizes.d));
  push(writes, count, work.moe.routed.router.linear_bits.first(params.gate.n));
  push(writes, count, work.moe.routed.router.temp_bits.first(params.gate.n));
  push(writes, count, work.moe.routed.router.softplus_bits.first(params.gate.n));
  push(writes, count, work.moe.routed.router.score_bits.first(params.gate.n));
  push(writes, count, work.moe.routed.router.selection_bits.first(params.gate.n));
  push(writes, count, work.moe.routed.expert.input_codes.first(sizes.d));
  push(writes, count,
       work.moe.routed.expert.input_scales.first(sizes.routed_input_groups));
  push(writes, count, work.moe.routed.expert.gate.first(sizes.routed_h));
  push(writes, count, work.moe.routed.expert.up.first(sizes.routed_h));
  push(writes, count, work.moe.routed.expert.hidden.first(sizes.routed_h));
  push(writes, count, work.moe.routed.expert.hidden_codes.first(sizes.routed_h));
  push(writes, count,
       work.moe.routed.expert.hidden_scales.first(sizes.routed_hidden_groups));
  push(writes, count, work.moe.routed.expert_output.first(sizes.d));
  push(writes, count, work.moe.routed.accumulator_bits.first(sizes.d));
  push(writes, count, work.moe.shared.input_codes.first(sizes.d));
  push(writes, count,
       work.moe.shared.input_scales.first(sizes.shared_input_groups));
  push(writes, count, work.moe.shared.gate.first(sizes.routed_h));
  push(writes, count, work.moe.shared.up.first(sizes.routed_h));
  push(writes, count, work.moe.shared.hidden.first(sizes.routed_h));
  push(writes, count, work.moe.shared.hidden_codes.first(sizes.routed_h));
  push(writes, count,
       work.moe.shared.hidden_scales.first(sizes.shared_hidden_groups));
  push(writes, count, work.moe.routed_bits.first(sizes.d));
  push(writes, count, work.moe.shared_output.first(sizes.d));
  push(writes, count, work.moe.merged_bits.first(sizes.d));
  push(writes, count, work.post.expanded_bits.first(sizes.length));
  push(writes, count, work.post.mixed_bits.first(sizes.length));
  push(writes, count, work.post.merged_bits.first(sizes.length));
  push(writes, count, work.collapsed_bf16.first(sizes.d));
  push(writes, count, work.normalized_bf16.first(sizes.d));
  push(writes, count, work.moe_bf16.first(sizes.d));
  if (count != writes.size()) {
    throw std::logic_error("FFN workspace prefix inventory is inconsistent");
  }
  return writes;
}

void validate_storage(std::span<const std::uint16_t> residual,
                      std::span<const std::uint32_t> incoming_pre,
                      const FfnParams& params, const FfnWorkspace& work,
                      std::span<std::uint16_t> out,
                      const detail::FfnTrace* trace, const Sizes& sizes) {
  const auto workspace = workspace_prefixes(work, params, sizes);
  const MutableBytes out_full = std::as_writable_bytes(out);
  for (std::size_t i = 0; i < workspace.size(); ++i) {
    for_each_read(residual, incoming_pre, params, [&](auto read) {
      require_disjoint(std::as_bytes(read), workspace[i]);
    });
    for (std::size_t j = 0; j < i; ++j) {
      require_disjoint(workspace[j], workspace[i]);
    }
    require_disjoint(workspace[i], out_full);
    if (trace != nullptr) {
      require_disjoint(workspace[i], std::as_writable_bytes(trace->post_bits));
      require_disjoint(workspace[i], std::as_writable_bytes(trace->comb_bits));
      require_disjoint(workspace[i], std::as_writable_bytes(trace->collapsed_bf16));
      require_disjoint(workspace[i], std::as_writable_bytes(trace->normalized_bf16));
      require_disjoint(workspace[i], std::as_writable_bytes(trace->moe_bf16));
    }
  }

  const MutableBytes out_write = std::as_writable_bytes(out.first(sizes.length));
  for_each_read(residual, incoming_pre, params, [&](auto read) {
    require_disjoint(std::as_bytes(read), out_write);
  });
  if (trace == nullptr) {
    return;
  }

  const std::array<MutableBytes, 5> trace_full{
      std::as_writable_bytes(trace->post_bits),
      std::as_writable_bytes(trace->comb_bits),
      std::as_writable_bytes(trace->collapsed_bf16),
      std::as_writable_bytes(trace->normalized_bf16),
      std::as_writable_bytes(trace->moe_bf16)};
  const std::array<MutableBytes, 5> trace_write{
      std::as_writable_bytes(trace->post_bits.first(kMhcCopies)),
      std::as_writable_bytes(trace->comb_bits.first(kMhcCopies * kMhcCopies)),
      std::as_writable_bytes(trace->collapsed_bf16.first(sizes.d)),
      std::as_writable_bytes(trace->normalized_bf16.first(sizes.d)),
      std::as_writable_bytes(trace->moe_bf16.first(sizes.d))};
  for (std::size_t i = 0; i < trace_full.size(); ++i) {
    require_disjoint(out_full, trace_full[i]);
    for (std::size_t j = 0; j < i; ++j) {
      require_disjoint(trace_full[j], trace_full[i]);
    }
    for_each_read(residual, incoming_pre, params, [&](auto read) {
      require_disjoint(std::as_bytes(read), trace_write[i]);
    });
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
    if (!finite_bf16(bits)) {
      throw std::invalid_argument(message);
    }
  }
}

void require_finite_fp32(std::span<const std::uint32_t> values,
                         const char* message) {
  for (const std::uint32_t bits : values) {
    if (!finite_fp32(bits)) {
      throw std::invalid_argument(message);
    }
  }
}

void validate_external_contents(std::span<const std::uint16_t> residual,
                                std::span<const std::uint32_t> incoming_pre,
                                const FfnParams& params) {
  require_finite_bf16(residual, "FFN residual contains nonfinite BF16 values");
  require_finite_fp32(incoming_pre, "FFN incoming pre contains nonfinite FP32 values");
  require_finite_fp32(params.hc.fn_bits, "FFN mHC projection contains nonfinite FP32 values");
  require_finite_fp32(params.hc.scale_bits, "FFN mHC scale contains nonfinite FP32 values");
  require_finite_fp32(params.hc.base_bits, "FFN mHC base contains nonfinite FP32 values");
  require_finite_bf16(params.norm_weight,
                      "FFN norm weight contains nonfinite BF16 values");

  const std::span<const std::uint16_t> no_generated_input{};
  detail::validate_routed_contents(no_generated_input, params.gate, params.bias,
                                   params.experts, params.bias_vl);
  df::quant::detail::validate_shared_expert_contents(
      no_generated_input, params.shared_w1, params.shared_w2,
      params.shared_w3);
}

std::array<std::uint32_t, kMhcCopies> evaluate(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, FfnParams params,
    FfnWorkspace work, std::span<std::uint16_t> out,
    const detail::FfnTrace* trace) {
  const FfnParams params_snapshot = params;
  const FfnWorkspace work_snapshot = work;
  const detail::FfnTrace trace_snapshot =
      trace == nullptr ? detail::FfnTrace{} : *trace;

  const Sizes sizes =
      validate_metadata(residual, incoming_pre, params_snapshot, work_snapshot, out,
                        trace == nullptr ? nullptr : &trace_snapshot);
  validate_storage(residual, incoming_pre, params_snapshot, work_snapshot, out,
                   trace == nullptr ? nullptr : &trace_snapshot, sizes);
  validate_external_contents(residual, incoming_pre, params_snapshot);

  const HcMixes mixes = hc_mixes(residual, params_snapshot.hc);
  hc_pre(residual, incoming_pre, work_snapshot.pre,
         work_snapshot.collapsed_bf16.first(sizes.d));
  rms_norm(work_snapshot.collapsed_bf16.first(sizes.d),
           params_snapshot.norm_weight, work_snapshot.norm,
           work_snapshot.normalized_bf16.first(sizes.d));
  full_moe(work_snapshot.normalized_bf16.first(sizes.d), params_snapshot.gate,
           params_snapshot.bias, params_snapshot.experts,
           params_snapshot.shared_w1, params_snapshot.shared_w2,
           params_snapshot.shared_w3, work_snapshot.moe,
           work_snapshot.moe_bf16.first(sizes.d), params_snapshot.image_token,
           params_snapshot.bias_vl);
  hc_post(work_snapshot.moe_bf16.first(sizes.d), residual, mixes.post_bits,
          mixes.comb_bits, work_snapshot.post, out.first(sizes.length));

  if (trace != nullptr) {
    std::copy(mixes.post_bits.begin(), mixes.post_bits.end(),
              trace_snapshot.post_bits.begin());
    std::copy(mixes.comb_bits.begin(), mixes.comb_bits.end(),
              trace_snapshot.comb_bits.begin());
    std::copy_n(work_snapshot.collapsed_bf16.begin(), sizes.d,
                trace_snapshot.collapsed_bf16.begin());
    std::copy_n(work_snapshot.normalized_bf16.begin(), sizes.d,
                trace_snapshot.normalized_bf16.begin());
    std::copy_n(work_snapshot.moe_bf16.begin(), sizes.d,
                trace_snapshot.moe_bf16.begin());
  }
  return mixes.pre_bits;
}

}  // namespace

namespace detail {

std::array<std::uint32_t, kMhcCopies> trace_ffn(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, FfnParams params,
    FfnWorkspace work, std::span<std::uint16_t> out,
    const FfnTrace& trace) {
  const FfnTrace snapshot = trace;
  return evaluate(residual, incoming_pre, params, work, out, &snapshot);
}

}  // namespace detail

std::array<std::uint32_t, kMhcCopies> ffn(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, FfnParams params,
    FfnWorkspace work, std::span<std::uint16_t> out) {
  return evaluate(residual, incoming_pre, params, work, out, nullptr);
}

}  // namespace df::core
