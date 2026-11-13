#include "df/block/swa_block.h"

#include "../attn/swa_sublayer_detail.h"
#include "../core/ffn_detail.h"
#include "swa_block_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// P0044 layer.0 single-token pure SWA block. Both half-layer shapes and
// capacities are checked before any payload is inspected, then all external
// payloads are checked before evaluation. The block writes only its two
// temporaries until FFN has written the formal output; the current KV row and
// observations are copied afterwards. Every unselected expert and every unused
// bias participates in the content check.
namespace df::block {
namespace {

using df::attn::detail::SwaSublayerCounts;
using df::core::detail::FfnShape;
using detail::SwaBlockShape;
using detail::SwaBlockTrace;

template <class T>
void require_capacity(std::span<T> values, std::size_t required) {
  if (values.size() < required) {
    throw std::invalid_argument("SWA block workspace, output or trace capacity is too small");
  }
}

using Sizes = detail::SwaBlockCounts;

// The metadata phase touches no payload, so all descriptors and lengths can be
// rejected before any FFN weight byte is consumed.
Sizes validate_metadata(std::span<const std::uint16_t> residual,
                        std::span<const std::uint32_t> incoming_pre,
                        std::uint32_t position,
                        std::span<const std::uint16_t> history,
                        const SwaBlockParams& params,
                        const SwaBlockWorkspace& work,
                        std::span<std::uint16_t> out,
                        std::span<std::uint16_t> current_kv_out,
                        const SwaBlockTrace* trace, const SwaBlockShape& shape,
                        unsigned max_precision) {
  const std::span<const df::core::RoutedExpert> experts = params.ffn.experts;
  if (!experts.empty() && experts.data() == nullptr) {
    throw std::invalid_argument("SWA block expert descriptor table is null");
  }
  if (shape.experts == 0 || experts.size() != shape.experts) {
    throw std::invalid_argument("SWA block expert count must equal the shape");
  }
  if (params.ffn.gate.n != shape.experts) {
    throw std::invalid_argument("SWA block gate N must equal the expert count");
  }
  if (shape.intermediate == 0 ||
      experts.front().w1.n != shape.intermediate ||
      params.ffn.shared_w1.n != shape.intermediate) {
    throw std::invalid_argument("SWA block expert intermediate dimension must equal I");
  }

  const SwaSublayerCounts attention = df::attn::detail::validate_swa_sublayer_metadata(
      residual, incoming_pre, position, history, params.attention,
      shape.attention, max_precision);
  if (params.ffn.hc.dim != attention.d) {
    throw std::invalid_argument("SWA block FFN hc dim must equal D");
  }

  require_capacity(work.attention_residual_bf16, attention.length);
  require_capacity(work.current_kv_bf16, attention.head_dim);
  require_capacity(out, attention.length);
  require_capacity(current_kv_out, attention.head_dim);
  if (trace != nullptr) {
    require_capacity(trace->attention_residual_bf16, attention.length);
    require_capacity(trace->attention_pre_bits, df::core::kMhcCopies);
  }

  const FfnShape ffn =
      df::core::detail::validate_ffn_shapes(params.ffn, work.ffn, out);
  if (ffn.d != attention.d || ffn.length != attention.length ||
      ffn.intermediate != shape.intermediate) {
    throw std::invalid_argument("SWA block FFN dimensions must equal D and I");
  }
  return {attention, ffn};
}

// The Attention workspace and the two block temporaries hold every effective
// prefix the Attention sublayer writes.
void check_capacity(const SwaBlockWorkspace& work, const Sizes& sizes) {
  df::attn::detail::check_swa_sublayer_capacity(
      work.attention, work.attention_residual_bf16.first(sizes.attention.length),
      work.current_kv_bf16.first(sizes.attention.head_dim), nullptr,
      sizes.attention);
}

std::array<std::uint32_t, df::core::kMhcCopies> evaluate(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, SwaBlockParams params,
    SwaBlockWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, const SwaBlockTrace* trace,
    SwaBlockShape shape, unsigned max_precision) {
  const SwaBlockParams params_snapshot = params;
  const SwaBlockWorkspace work_snapshot = work;
  const SwaBlockTrace trace_snapshot =
      trace == nullptr ? SwaBlockTrace{} : *trace;
  const SwaBlockTrace* active_trace = trace == nullptr ? nullptr : &trace_snapshot;

  const Sizes sizes = validate_metadata(
      residual, incoming_pre, position, history, params_snapshot, work_snapshot,
      out, current_kv_out, active_trace, shape, max_precision);
  check_capacity(work_snapshot, sizes);

  df::attn::detail::validate_swa_sublayer_contents(
      residual, incoming_pre, history, params_snapshot.attention);
  df::core::detail::validate_ffn_parameter_contents(params_snapshot.ffn);

  const auto attention_residual =
      work_snapshot.attention_residual_bf16.first(sizes.attention.length);
  const auto block_current_kv =
      work_snapshot.current_kv_bf16.first(sizes.attention.head_dim);

  const std::array<std::uint32_t, df::core::kMhcCopies> attention_pre =
      df::attn::detail::evaluate_swa_sublayer(
          residual, incoming_pre, position, history, params_snapshot.attention,
          work_snapshot.attention, attention_residual, block_current_kv,
          nullptr, shape.attention, max_precision);

  const std::array<std::uint32_t, df::core::kMhcCopies> next_pre =
      df::core::ffn(attention_residual,
                    std::span<const std::uint32_t>(attention_pre.data(),
                                                   df::core::kMhcCopies),
                    params_snapshot.ffn, work_snapshot.ffn,
                    out.first(sizes.attention.length));

  std::copy_n(block_current_kv.begin(), sizes.attention.head_dim,
              current_kv_out.begin());
  if (active_trace != nullptr) {
    std::copy_n(attention_residual.begin(), sizes.attention.length,
                active_trace->attention_residual_bf16.begin());
    std::copy_n(attention_pre.begin(), df::core::kMhcCopies,
                active_trace->attention_pre_bits.begin());
  }
  return next_pre;
}

}  // namespace

namespace detail {

SwaBlockCounts validate_swa_block_metadata(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, const SwaBlockParams& params,
    const SwaBlockWorkspace& work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, const SwaBlockTrace* trace,
    SwaBlockShape shape, unsigned max_precision) {
  return validate_metadata(residual, incoming_pre, position, history, params,
                           work, out, current_kv_out, trace, shape,
                           max_precision);
}

void check_swa_block_capacity(const SwaBlockWorkspace& work,
                              const SwaBlockCounts& counts) {
  check_capacity(work, counts);
}

std::array<std::uint32_t, df::core::kMhcCopies> evaluate_swa_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, SwaBlockParams params,
    SwaBlockWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, const SwaBlockTrace* trace,
    SwaBlockShape shape, unsigned max_precision) {
  return evaluate(residual, incoming_pre, position, history, params, work, out,
                  current_kv_out, trace, shape, max_precision);
}

std::array<std::uint32_t, df::core::kMhcCopies> trace_swa_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, SwaBlockParams params,
    SwaBlockWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, SwaBlockTrace trace,
    unsigned max_precision) {
  const SwaBlockTrace snapshot = trace;
  return evaluate(residual, incoming_pre, position, history, params, work, out,
                  current_kv_out, &snapshot, kSwaBlockModelShape,
                  max_precision);
}

}  // namespace detail

std::array<std::uint32_t, df::core::kMhcCopies> swa_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, SwaBlockParams params,
    SwaBlockWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out) {
  return detail::evaluate_swa_block(residual, incoming_pre, position, history,
                                    params, work, out, current_kv_out, nullptr);
}

}  // namespace df::block
