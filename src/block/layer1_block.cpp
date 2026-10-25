#include "df/block/layer1_block.h"

#include "../attn/engram_detail.h"
#include "../attn/swa_sublayer_detail.h"
#include "../core/ffn_detail.h"
#include "../core/full_moe_detail.h"
#include "layer1_block_detail.h"
#include "swa_block_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// P0046 fixed layer.1 single-token Engram prefix plus the pure SWA Block core.
// The union metadata, capacity, address and storage preflight covers both
// components before any external content is read. All external contents are
// validated before Engram runs; the generated residual is then checked finite
// before the reused Block commit chain writes the formal results.
namespace df::block {
namespace {

using df::attn::detail::EngramCounts;
using df::attn::detail::EngramInventory;
using df::attn::detail::SwaSublayerInventory;
using detail::Layer1BlockShape;
using detail::Layer1BlockTrace;
using detail::SwaBlockCounts;
using detail::SwaBlockWrites;

constexpr std::size_t kEngramSeamCount = 1;
constexpr std::size_t kUnionWriteCount = df::attn::detail::kEngramWriteCount +
                                         kEngramSeamCount +
                                         detail::kSwaBlockWriteCount;
constexpr std::size_t kTraceFieldCount = 3;
constexpr std::size_t kFormalOutputCount = 2;

static_assert(df::attn::detail::kEngramCopies == df::core::kMhcCopies,
              "Engram copies must equal the fixed residual copy count");
static_assert(kUnionWriteCount == 96,
              "layer.1 preflight must cover both components and the Engram seam");

struct Range {
  std::uintptr_t begin, end;
};

template <class T>
Range range(std::span<T> values) {
  const auto begin = reinterpret_cast<std::uintptr_t>(values.data());
  df::core::detail::check_scratch_range(begin, values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("layer.1 nonempty span is null");
  }
  return {begin, begin + values.size() * sizeof(T)};
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required) {
  (void)range(values);
  if (values.size() < required) {
    throw std::invalid_argument("layer.1 workspace, output or trace capacity is too small");
  }
}

void disjoint(Range left, Range right) {
  if (left.begin != left.end && right.begin != right.end &&
      left.begin < right.end && right.begin < left.end) {
    throw std::invalid_argument("layer.1 storage ranges overlap");
  }
}

Range convert(df::attn::detail::EngramRange value) {
  return {value.begin, value.end};
}

Range convert(detail::SwaBlockRange value) {
  return {value.begin, value.end};
}

Range convert(df::attn::detail::SwaSublayerRange value) {
  return {value.begin, value.end};
}

struct Preflight {
  EngramCounts engram;
  SwaBlockCounts block;
  Range staging;
};

// The metadata phase reads no payload. It validates both component descriptor
// groups, the shared shapes, the text-token constraint and every effective
// capacity before the first content byte is consumed.
Preflight validate_metadata(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, const Layer1BlockParams& params,
    const Layer1BlockWorkspace& work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, const Layer1BlockTrace* trace,
    const Layer1BlockShape& shape, unsigned engram_max_precision,
    unsigned swa_max_precision) {
  const EngramCounts engram = df::attn::detail::validate_engram_metadata(
      residual, params.engram, work.engram, work.engram_residual_bf16, nullptr,
      shape.engram, engram_max_precision);
  const auto staging = work.engram_residual_bf16.first(engram.hidden);

  detail::SwaBlockTrace block_trace{};
  const detail::SwaBlockTrace* block_trace_ptr = nullptr;
  if (trace != nullptr) {
    block_trace = {trace->attention_residual_bf16,
                   trace->attention_pre_bits};
    block_trace_ptr = &block_trace;
  }
  const SwaBlockCounts block = detail::validate_swa_block_metadata(
      staging, incoming_pre, position, history, params.block, work.block, out,
      current_kv_out, block_trace_ptr, shape.block, swa_max_precision);

  if (engram.d != block.attention.d || engram.hidden != block.attention.length) {
    throw std::invalid_argument("layer.1 Engram and Block must share H and D");
  }
  if (params.block.ffn.image_token) {
    throw std::invalid_argument("layer.1 composition only accepts text tokens");
  }
  if (trace != nullptr) {
    require_capacity(trace->engram_residual_bf16, engram.hidden);
  }
  return {engram, block, range(staging)};
}

// Storage phase: internal component separation is delegated to the accepted
// sublayer/FFN checks, then the 96 effective workspace prefixes, external reads,
// complete observations and formal outputs are checked across components. The
// Engram residual is a producer/consumer handoff, not an external read against
// its own write.
void validate_storage(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::span<const std::uint16_t> history, const Layer1BlockParams& params,
    const Layer1BlockWorkspace& work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, const Layer1BlockTrace* trace,
    const Preflight& preflight) {
  const auto staging =
      work.engram_residual_bf16.first(preflight.engram.hidden);

  df::attn::detail::validate_engram_storage(
      residual, params.engram, work.engram, staging, nullptr, preflight.engram);

  detail::SwaBlockTrace block_trace{};
  const detail::SwaBlockTrace* block_trace_ptr = nullptr;
  if (trace != nullptr) {
    block_trace = {trace->attention_residual_bf16,
                   trace->attention_pre_bits};
    block_trace_ptr = &block_trace;
  }
  detail::validate_swa_block_storage(
      staging, incoming_pre, history, params.block, work.block, out,
      current_kv_out, block_trace_ptr, preflight.block);

  const EngramInventory engram_inventory = df::attn::detail::engram_inventory(
      residual, params.engram, work.engram, preflight.engram);
  const SwaSublayerInventory attention_inventory =
      df::attn::detail::swa_sublayer_inventory(
          staging, incoming_pre, history, params.block.attention,
          work.block.attention, preflight.block.attention);
  const SwaBlockWrites block_writes = detail::swa_block_writes(
      attention_inventory, work.block, params.block, preflight.block);

  const Range handoff = range(staging);
  if (attention_inventory.reads[0].begin != handoff.begin ||
      attention_inventory.reads[0].end != handoff.end) {
    throw std::logic_error("layer.1 Engram handoff is not the Block residual");
  }

  std::array<Range, kUnionWriteCount> writes{};
  std::size_t write_count = 0;
  const auto push_write = [&](Range value) {
    if (write_count == writes.size()) {
      throw std::logic_error("layer.1 write inventory overflows");
    }
    writes[write_count++] = value;
  };
  for (const auto value : engram_inventory.writes) {
    push_write(convert(value));
  }
  push_write(handoff);
  for (const auto value : block_writes) {
    push_write(convert(value));
  }
  if (write_count != writes.size()) {
    throw std::logic_error("layer.1 write inventory is inconsistent");
  }

  std::array<Range, kTraceFieldCount + kFormalOutputCount> full_outputs{};
  std::array<Range, kTraceFieldCount + kFormalOutputCount> prefixes{};
  std::size_t full_count = 0;
  full_outputs[full_count] = range(out);
  prefixes[full_count++] = range(out.first(preflight.block.attention.length));
  full_outputs[full_count] = range(current_kv_out);
  prefixes[full_count++] =
      range(current_kv_out.first(preflight.block.attention.head_dim));
  if (trace != nullptr) {
    full_outputs[full_count] = range(trace->engram_residual_bf16);
    prefixes[full_count++] =
        range(trace->engram_residual_bf16.first(preflight.engram.hidden));
    full_outputs[full_count] = range(trace->attention_residual_bf16);
    prefixes[full_count++] = range(
        trace->attention_residual_bf16.first(preflight.block.attention.length));
    full_outputs[full_count] = range(trace->attention_pre_bits);
    prefixes[full_count++] =
        range(trace->attention_pre_bits.first(df::core::kMhcCopies));
  }

  for (std::size_t index = 0; index < writes.size(); ++index) {
    for (std::size_t output = 0; output < full_count; ++output) {
      disjoint(writes[index], full_outputs[output]);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(writes[index], writes[previous]);
    }
  }
  for (std::size_t index = 0; index < full_count; ++index) {
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(full_outputs[index], full_outputs[previous]);
    }
  }

  const auto visit_read = [&](Range read) {
    for (const Range write : writes) {
      disjoint(write, read);
    }
    for (std::size_t index = 0; index < full_count; ++index) {
      disjoint(prefixes[index], read);
    }
  };

  for (const auto value : engram_inventory.reads) {
    visit_read(convert(value));
  }
  for (std::size_t index = 1; index < attention_inventory.reads.size();
       ++index) {
    visit_read(convert(attention_inventory.reads[index]));
  }
  std::array<std::uint32_t, df::core::kMhcCopies> future_pre{};
  df::core::detail::for_each_ffn_parameter_read(
      std::span<const std::uint32_t>(future_pre), params.block.ffn,
      [&](auto values) { visit_read(range(values)); });
}

// Every borrowed external payload is validated before Engram evaluates. The
// generated Engram residual is not read here; its finite check follows the
// actual numerical result.
void validate_contents(std::span<const std::uint16_t> residual,
                       std::span<const std::uint32_t> incoming_pre,
                       std::span<const std::uint16_t> history,
                       const Layer1BlockParams& params) {
  df::attn::detail::validate_engram_contents(residual, params.engram);
  df::attn::detail::validate_swa_sublayer_contents(
      residual, incoming_pre, history, params.block.attention);
  df::core::detail::validate_ffn_parameter_contents(params.block.ffn);
}

bool finite_bf16(std::uint16_t bits) noexcept {
  return (bits & 0x7F80u) != 0x7F80u;
}

void require_finite(std::span<const std::uint16_t> values,
                    const char* message) {
  for (const std::uint16_t bits : values) {
    if (!finite_bf16(bits)) {
      throw std::invalid_argument(message);
    }
  }
}

std::array<std::uint32_t, df::core::kMhcCopies> evaluate(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, Layer1BlockParams params,
    Layer1BlockWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, const Layer1BlockTrace* trace,
    Layer1BlockShape shape, unsigned engram_max_precision,
    unsigned swa_max_precision) {
  const Layer1BlockParams params_snapshot = params;
  const Layer1BlockWorkspace work_snapshot = work;
  const Layer1BlockTrace trace_snapshot =
      trace == nullptr ? Layer1BlockTrace{} : *trace;
  const Layer1BlockTrace* active_trace =
      trace == nullptr ? nullptr : &trace_snapshot;

  const Preflight preflight =
      validate_metadata(residual, incoming_pre, position, history,
                        params_snapshot, work_snapshot, out, current_kv_out,
                        active_trace, shape, engram_max_precision,
                        swa_max_precision);
  validate_storage(residual, incoming_pre, history, params_snapshot,
                   work_snapshot, out, current_kv_out, active_trace,
                   preflight);
  validate_contents(residual, incoming_pre, history, params_snapshot);

  const auto staging =
      work_snapshot.engram_residual_bf16.first(preflight.engram.hidden);
  df::attn::detail::evaluate_engram(residual, params_snapshot.engram,
                                    work_snapshot.engram, staging, nullptr,
                                    shape.engram, engram_max_precision);
  require_finite(staging, "layer.1 Engram residual entering Block is nonfinite");

  detail::SwaBlockTrace block_trace{};
  const detail::SwaBlockTrace* block_trace_ptr = nullptr;
  if (active_trace != nullptr) {
    block_trace = {active_trace->attention_residual_bf16,
                   active_trace->attention_pre_bits};
    block_trace_ptr = &block_trace;
  }
  const std::array<std::uint32_t, df::core::kMhcCopies> next_pre =
      detail::evaluate_swa_block(staging, incoming_pre, position, history,
                                 params_snapshot.block, work_snapshot.block, out,
                                 current_kv_out, block_trace_ptr, shape.block,
                                 swa_max_precision);

  if (active_trace != nullptr) {
    std::copy_n(staging.begin(), preflight.engram.hidden,
                active_trace->engram_residual_bf16.begin());
  }
  return next_pre;
}

}  // namespace

namespace detail {

std::array<std::uint32_t, df::core::kMhcCopies> evaluate_layer1_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, Layer1BlockParams params,
    Layer1BlockWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, const Layer1BlockTrace* trace,
    Layer1BlockShape shape, unsigned engram_max_precision,
    unsigned swa_max_precision) {
  return evaluate(residual, incoming_pre, position, history, params, work, out,
                  current_kv_out, trace, shape, engram_max_precision,
                  swa_max_precision);
}

std::array<std::uint32_t, df::core::kMhcCopies> trace_layer1_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, Layer1BlockParams params,
    Layer1BlockWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out, Layer1BlockTrace trace,
    unsigned engram_max_precision, unsigned swa_max_precision) {
  const Layer1BlockTrace snapshot = trace;
  return evaluate(residual, incoming_pre, position, history, params, work, out,
                  current_kv_out, &snapshot, kLayer1BlockModelShape,
                  engram_max_precision, swa_max_precision);
}

}  // namespace detail

std::array<std::uint32_t, df::core::kMhcCopies> layer1_block(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> history, Layer1BlockParams params,
    Layer1BlockWorkspace work, std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out) {
  return detail::evaluate_layer1_block(residual, incoming_pre, position,
                                       history, params, work, out,
                                       current_kv_out, nullptr);
}

}  // namespace df::block
