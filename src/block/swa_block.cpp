#include "df/block/swa_block.h"

#include "../attn/swa_sublayer_detail.h"
#include "../core/ffn_detail.h"
#include "../core/full_moe_detail.h"
#include "swa_block_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// P0044 layer.0 single-token pure SWA block. Both half-layer parameter groups
// and every caller range are checked before any payload is inspected, then all
// external payloads are checked before evaluation. The block writes only its two
// temporaries until FFN has written the formal output; the current KV row and
// observations are copied afterwards. Every unselected expert and every unused
// bias participates in the same union preflight.
namespace df::block {
namespace {

using df::attn::detail::SwaSublayerCounts;
using df::attn::detail::SwaSublayerInventory;
using df::core::detail::FfnSizes;
using detail::SwaBlockShape;
using detail::SwaBlockTrace;

constexpr std::size_t kBlockWriteCount = detail::kSwaBlockWriteCount;
constexpr std::size_t kTracePrefixCount = 2;
constexpr std::size_t kFormalOutputCount = 2;

static_assert(kBlockWriteCount == 90,
              "block preflight must cover both sublayers and its two temporaries");

using Range = detail::SwaBlockRange;

template <class T>
Range range(std::span<T> values) {
  const auto begin = reinterpret_cast<std::uintptr_t>(values.data());
  df::core::detail::check_scratch_range(begin, values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("SWA block nonempty span is null");
  }
  return {begin, begin + values.size() * sizeof(T)};
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required) {
  (void)range(values);
  if (values.size() < required) {
    throw std::invalid_argument("SWA block workspace, output or trace capacity is too small");
  }
}

void disjoint(Range left, Range right) {
  if (left.begin != left.end && right.begin != right.end &&
      left.begin < right.end && right.begin < left.end) {
    throw std::invalid_argument("SWA block storage ranges overlap");
  }
}

using Sizes = detail::SwaBlockCounts;

// The metadata phase touches no payload. The expert descriptor table is range
// checked before its entries are read, so all descriptors and lengths can be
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
                        unsigned max_precision,
                        const std::array<std::uint32_t, df::core::kMhcCopies>&
                            future_attention_pre) {
  const std::span<const df::core::RoutedExpert> experts = params.ffn.experts;
  df::core::detail::check_scratch_range(
      reinterpret_cast<std::uintptr_t>(experts.data()), experts.size(),
      sizeof(df::core::RoutedExpert));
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

  const FfnSizes ffn = df::core::detail::validate_ffn_metadata(
      work.attention_residual_bf16.first(attention.length),
      std::span<const std::uint32_t>(future_attention_pre.data(),
                                     df::core::kMhcCopies),
      params.ffn, work.ffn, out, nullptr);
  if (ffn.d != attention.d || ffn.length != attention.length ||
      ffn.routed_h != shape.intermediate) {
    throw std::invalid_argument("SWA block FFN dimensions must equal D and I");
  }
  return {attention, ffn};
}

// Writes are the 55 Attention workspace prefixes, the two block temporaries and
// the 33 FFN workspace prefixes. Formal outputs are not part of this list.
detail::SwaBlockWrites block_writes(
    const SwaSublayerInventory& attention_inventory,
    const SwaBlockWorkspace& work, const SwaBlockParams& params,
    const Sizes& sizes) {
  detail::SwaBlockWrites writes{};
  std::size_t count = 0;
  const auto push = [&](Range value) {
    if (count == writes.size()) {
      throw std::logic_error("SWA block write inventory overflows");
    }
    writes[count++] = value;
  };
  for (const auto item : attention_inventory.writes) {
    push({item.begin, item.end});
  }
  push(range(work.attention_residual_bf16.first(sizes.attention.length)));
  push(range(work.current_kv_bf16.first(sizes.attention.head_dim)));
  df::core::detail::for_each_ffn_workspace_prefix(
      work.ffn, params.ffn, sizes.ffn,
      [&](auto values) { push(range(values)); });
  if (count != writes.size()) {
    throw std::logic_error("SWA block write inventory is inconsistent");
  }
  return writes;
}

// Storage phase: caller ranges, effective prefixes and all cross-half aliases
// are checked before any content byte is read. The generated Attention residual
// is represented only by its span; it is neither initialized nor consumed here.
void validate_storage(std::span<const std::uint16_t> residual,
                      std::span<const std::uint32_t> incoming_pre,
                      std::span<const std::uint16_t> history,
                      const SwaBlockParams& params,
                      const SwaBlockWorkspace& work,
                      std::span<std::uint16_t> out,
                      std::span<std::uint16_t> current_kv_out,
                      const SwaBlockTrace* trace, const Sizes& sizes,
                      const std::array<std::uint32_t, df::core::kMhcCopies>&
                          future_attention_pre) {
  const auto attention_inventory = df::attn::detail::swa_sublayer_inventory(
      residual, incoming_pre, history, params.attention, work.attention,
      sizes.attention);
  const auto attention_residual =
      work.attention_residual_bf16.first(sizes.attention.length);
  const auto block_current_kv =
      work.current_kv_bf16.first(sizes.attention.head_dim);

  df::attn::detail::validate_swa_sublayer_storage(
      residual, incoming_pre, history, params.attention, work.attention,
      attention_residual, block_current_kv, nullptr, sizes.attention);
  df::core::detail::validate_ffn_storage(
      attention_residual,
      std::span<const std::uint32_t>(future_attention_pre.data(),
                                     df::core::kMhcCopies),
      params.ffn, work.ffn, out, nullptr, sizes.ffn);

  const auto writes = block_writes(attention_inventory, work, params, sizes);

  std::array<Range, kTracePrefixCount + kFormalOutputCount> full_outputs{};
  std::size_t full_count = 0;
  full_outputs[full_count++] = range(out);
  full_outputs[full_count++] = range(current_kv_out);
  if (trace != nullptr) {
    full_outputs[full_count++] = range(trace->attention_residual_bf16);
    full_outputs[full_count++] = range(trace->attention_pre_bits);
  }

  std::array<Range, kTracePrefixCount + kFormalOutputCount> prefixes{};
  std::size_t prefix_count = 0;
  prefixes[prefix_count++] = range(out.first(sizes.attention.length));
  prefixes[prefix_count++] =
      range(current_kv_out.first(sizes.attention.head_dim));
  if (trace != nullptr) {
    prefixes[prefix_count++] =
        range(trace->attention_residual_bf16.first(sizes.attention.length));
    prefixes[prefix_count++] =
        range(trace->attention_pre_bits.first(df::core::kMhcCopies));
  }

  for (std::size_t index = 0; index < writes.size(); ++index) {
    for (const auto read : attention_inventory.reads) {
      disjoint(writes[index], {read.begin, read.end});
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(writes[index], writes[previous]);
    }
    for (std::size_t output = 0; output < full_count; ++output) {
      disjoint(writes[index], full_outputs[output]);
    }
  }

  const std::span<const std::uint32_t> future_pre(future_attention_pre.data(),
                                                  df::core::kMhcCopies);
  df::core::detail::for_each_ffn_parameter_read(
      future_pre, params.ffn, [&](auto values) {
        const Range read = range(values);
        for (const auto write : writes) {
          disjoint(write, read);
        }
      });

  for (std::size_t index = 0; index < full_count; ++index) {
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(full_outputs[index], full_outputs[previous]);
    }
  }

  for (std::size_t index = 0; index < prefix_count; ++index) {
    for (const auto read : attention_inventory.reads) {
      disjoint(prefixes[index], {read.begin, read.end});
    }
  }
  df::core::detail::for_each_ffn_parameter_read(
      future_pre, params.ffn, [&](auto values) {
        const Range read = range(values);
        for (std::size_t index = 0; index < prefix_count; ++index) {
          disjoint(prefixes[index], read);
        }
      });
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

  // Only the span length and range of the fixed coefficient array participate
  // in the preflight. The actual array is returned by Attention before FFN runs.
  std::array<std::uint32_t, df::core::kMhcCopies> future_attention_pre{};

  const Sizes sizes = validate_metadata(
      residual, incoming_pre, position, history, params_snapshot, work_snapshot,
      out, current_kv_out, active_trace, shape, max_precision,
      future_attention_pre);
  validate_storage(residual, incoming_pre, history, params_snapshot,
                   work_snapshot, out, current_kv_out, active_trace, sizes,
                   future_attention_pre);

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
  std::array<std::uint32_t, df::core::kMhcCopies> future_pre{};
  return validate_metadata(residual, incoming_pre, position, history, params,
                           work, out, current_kv_out, trace, shape,
                           max_precision, future_pre);
}

SwaBlockWrites swa_block_writes(
    const df::attn::detail::SwaSublayerInventory& attention_inventory,
    const SwaBlockWorkspace& work, const SwaBlockParams& params,
    const SwaBlockCounts& counts) {
  return block_writes(attention_inventory, work, params, counts);
}

void validate_swa_block_storage(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::span<const std::uint16_t> history, const SwaBlockParams& params,
    const SwaBlockWorkspace& work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, const SwaBlockTrace* trace,
    const SwaBlockCounts& counts) {
  std::array<std::uint32_t, df::core::kMhcCopies> future_pre{};
  validate_storage(residual, incoming_pre, history, params, work, out,
                   current_kv_out, trace, counts, future_pre);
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
