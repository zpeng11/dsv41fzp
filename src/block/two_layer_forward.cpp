#include "df/block/two_layer_forward.h"

#include "../attn/engram_detail.h"
#include "../attn/swa_sublayer_detail.h"
#include "../core/ffn_detail.h"
#include "../core/full_moe_detail.h"
#include "swa_block_detail.h"
#include "two_layer_forward_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// P0047 fixed layer.0 -> layer.1 single-token composition. The union metadata and
// storage phase covers both layers and the three new staging spans before any
// payload byte is read; every external content is then validated before layer.0
// runs. Layer.1's future residual and pre take part only as address and length.
// The ordinary and observing entries share this one core; copies occur only after
// the complete numerical path succeeds.
namespace df::block {
namespace {

using df::attn::detail::EngramCounts;
using df::attn::detail::EngramInventory;
using df::attn::detail::SwaSublayerInventory;
using detail::SwaBlockCounts;

constexpr std::size_t kLayer0StageCount = 2;
constexpr std::size_t kLayer1StageCount = 1;
constexpr std::size_t kEngramSeamCount = 1;
constexpr std::size_t kUnionWriteCount =
    detail::kSwaBlockWriteCount + kLayer0StageCount +
    df::attn::detail::kEngramWriteCount + kEngramSeamCount +
    detail::kSwaBlockWriteCount + kLayer1StageCount;
constexpr std::size_t kFormalOutputCount = 3;
constexpr std::size_t kTraceFieldCount = 2;

static_assert(df::attn::detail::kEngramCopies == df::core::kMhcCopies,
              "Engram copies must equal the fixed residual copy count");
static_assert(kUnionWriteCount == 189,
              "two-layer preflight must cover both layers and the three stages");

struct Range {
  std::uintptr_t begin, end;
};

template <class T>
Range range(std::span<T> values) {
  const auto begin = reinterpret_cast<std::uintptr_t>(values.data());
  df::core::detail::check_scratch_range(begin, values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("two-layer nonempty span is null");
  }
  return {begin, begin + values.size() * sizeof(T)};
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required) {
  (void)range(values);
  if (values.size() < required) {
    throw std::invalid_argument("two-layer workspace, output or trace capacity is too small");
  }
}

void disjoint(Range left, Range right) {
  if (left.begin != left.end && right.begin != right.end &&
      left.begin < right.end && right.begin < left.end) {
    throw std::invalid_argument("two-layer storage ranges overlap");
  }
}

Range convert(detail::SwaBlockRange value) {
  return {value.begin, value.end};
}

Range convert(df::attn::detail::EngramRange value) {
  return {value.begin, value.end};
}

Range convert(df::attn::detail::SwaSublayerRange value) {
  return {value.begin, value.end};
}

struct Preflight {
  SwaBlockCounts layer0;
  EngramCounts engram;
  SwaBlockCounts layer1;
  std::span<std::uint16_t> residual0;
  std::span<std::uint16_t> current0;
  std::span<std::uint16_t> staging1;
  std::span<std::uint16_t> current1;
};

// The metadata phase reads no payload. Both layer descriptor groups, the Engram
// group, the shared shapes, the text-token constraint and every effective
// capacity are checked before any external content byte is consumed. The layer.1
// residual and pre spans are the actual future workspace and private fixed array;
// only their lengths and addresses participate here.
Preflight validate_metadata(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> layer0_history,
    std::span<const std::uint16_t> layer1_history,
    const TwoLayerForwardParams& params, const TwoLayerForwardWorkspace& work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> layer0_current_kv_out,
    std::span<std::uint16_t> layer1_current_kv_out,
    const detail::TwoLayerForwardTrace* trace,
    const detail::TwoLayerForwardShape& shape,
    std::span<const std::uint32_t> layer1_pre, unsigned layer0_swa_max_precision,
    unsigned engram_max_precision, unsigned layer1_swa_max_precision) {
  const SwaBlockCounts layer0 = detail::validate_swa_block_metadata(
      residual, incoming_pre, position, layer0_history, params.layer0,
      work.layer0, work.layer0_residual_bf16, work.layer0_current_kv_bf16,
      nullptr, shape.block, layer0_swa_max_precision);
  const auto residual0 =
      work.layer0_residual_bf16.first(layer0.attention.length);

  const EngramCounts engram = df::attn::detail::validate_engram_metadata(
      residual0, params.layer1.engram, work.layer1.engram,
      work.layer1.engram_residual_bf16, nullptr, shape.engram,
      engram_max_precision);
  const auto staging1 = work.layer1.engram_residual_bf16.first(engram.hidden);

  const SwaBlockCounts layer1 = detail::validate_swa_block_metadata(
      staging1, layer1_pre, position, layer1_history, params.layer1.block,
      work.layer1.block, out, work.layer1_current_kv_bf16, nullptr, shape.block,
      layer1_swa_max_precision);

  if (engram.d != layer0.attention.d ||
      engram.hidden != layer0.attention.length) {
    throw std::invalid_argument("two-layer Engram and Block must share H and D");
  }
  if (layer0.attention.d != layer1.attention.d ||
      layer0.attention.head_dim != layer1.attention.head_dim ||
      layer0.attention.length != layer1.attention.length) {
    throw std::invalid_argument("two-layer Blocks must share H, D and L");
  }
  if (params.layer0.ffn.image_token || params.layer1.block.ffn.image_token) {
    throw std::invalid_argument("two-layer composition only accepts text tokens");
  }
  require_capacity(layer0_current_kv_out, layer0.attention.head_dim);
  require_capacity(layer1_current_kv_out, layer1.attention.head_dim);
  if (trace != nullptr) {
    require_capacity(trace->layer0_residual_bf16, layer0.attention.length);
    require_capacity(trace->layer0_next_pre_bits, df::core::kMhcCopies);
  }

  return {layer0,
          engram,
          layer1,
          residual0,
          work.layer0_current_kv_bf16.first(layer0.attention.head_dim),
          staging1,
          work.layer1_current_kv_bf16.first(layer1.attention.head_dim)};
}

// Storage phase: both component validators run on effective prefixes, then the
// 189 write prefixes (both layers' nested workspaces plus the three new stages)
// are joined with every external read, formal output and observation. The two
// generated handoffs are the only producer/consumer aliases accepted.
void validate_storage(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::span<const std::uint16_t> layer0_history,
    std::span<const std::uint16_t> layer1_history,
    const TwoLayerForwardParams& params, const TwoLayerForwardWorkspace& work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> layer0_current_kv_out,
    std::span<std::uint16_t> layer1_current_kv_out,
    const detail::TwoLayerForwardTrace* trace, const Preflight& preflight,
    std::span<const std::uint32_t> layer1_pre) {
  detail::validate_swa_block_storage(
      residual, incoming_pre, layer0_history, params.layer0, work.layer0,
      preflight.residual0, preflight.current0, nullptr, preflight.layer0);
  df::attn::detail::validate_engram_storage(
      preflight.residual0, params.layer1.engram, work.layer1.engram,
      preflight.staging1, nullptr, preflight.engram);
  detail::validate_swa_block_storage(
      preflight.staging1, layer1_pre, layer1_history, params.layer1.block,
      work.layer1.block, out, preflight.current1, nullptr, preflight.layer1);

  const SwaSublayerInventory layer0_attention =
      df::attn::detail::swa_sublayer_inventory(
          residual, incoming_pre, layer0_history, params.layer0.attention,
          work.layer0.attention, preflight.layer0.attention);
  const SwaSublayerInventory layer1_attention =
      df::attn::detail::swa_sublayer_inventory(
          preflight.staging1, layer1_pre, layer1_history,
          params.layer1.block.attention, work.layer1.block.attention,
          preflight.layer1.attention);
  const EngramInventory engram = df::attn::detail::engram_inventory(
      preflight.residual0, params.layer1.engram, work.layer1.engram,
      preflight.engram);

  std::array<Range, kUnionWriteCount> writes{};
  std::size_t write_count = 0;
  const auto push_write = [&](Range value) {
    if (write_count == writes.size()) {
      throw std::logic_error("two-layer write inventory overflows");
    }
    writes[write_count++] = value;
  };

  const auto layer0_writes = detail::swa_block_writes(
      layer0_attention, work.layer0, params.layer0, preflight.layer0);
  for (const auto value : layer0_writes) {
    push_write(convert(value));
  }
  push_write(range(preflight.residual0));
  push_write(range(preflight.current0));
  for (const auto value : engram.writes) {
    push_write(convert(value));
  }
  push_write(range(preflight.staging1));
  const auto layer1_writes = detail::swa_block_writes(
      layer1_attention, work.layer1.block, params.layer1.block,
      preflight.layer1);
  for (const auto value : layer1_writes) {
    push_write(convert(value));
  }
  push_write(range(preflight.current1));
  if (write_count != writes.size()) {
    throw std::logic_error("two-layer write inventory is inconsistent");
  }

  std::array<Range, kFormalOutputCount + kTraceFieldCount> full{};
  std::array<Range, kFormalOutputCount + kTraceFieldCount> prefixes{};
  std::size_t full_count = 0;
  full[full_count] = range(out);
  prefixes[full_count++] =
      range(out.first(preflight.layer1.attention.length));
  full[full_count] = range(layer0_current_kv_out);
  prefixes[full_count++] = range(
      layer0_current_kv_out.first(preflight.layer0.attention.head_dim));
  full[full_count] = range(layer1_current_kv_out);
  prefixes[full_count++] = range(
      layer1_current_kv_out.first(preflight.layer1.attention.head_dim));
  if (trace != nullptr) {
    full[full_count] = range(trace->layer0_residual_bf16);
    prefixes[full_count++] = range(
        trace->layer0_residual_bf16.first(preflight.layer0.attention.length));
    full[full_count] = range(trace->layer0_next_pre_bits);
    prefixes[full_count++] =
        range(trace->layer0_next_pre_bits.first(df::core::kMhcCopies));
  }

  for (std::size_t index = 0; index < writes.size(); ++index) {
    for (std::size_t output = 0; output < full_count; ++output) {
      disjoint(writes[index], full[output]);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(writes[index], writes[previous]);
    }
  }
  for (std::size_t index = 0; index < full_count; ++index) {
    for (std::size_t previous = 0; previous < index; ++previous) {
      disjoint(full[index], full[previous]);
    }
  }

  const Range layer0_residual = range(preflight.residual0);
  if (engram.reads[0].begin != layer0_residual.begin ||
      engram.reads[0].end != layer0_residual.end) {
    throw std::logic_error("two-layer layer.0 residual is not the Engram input");
  }
  const Range staging = range(preflight.staging1);
  if (layer1_attention.reads[0].begin != staging.begin ||
      layer1_attention.reads[0].end != staging.end) {
    throw std::logic_error(
        "two-layer Engram residual is not the layer.1 Block input");
  }

  const auto visit_read = [&](Range read) {
    for (const Range write : writes) {
      disjoint(write, read);
    }
    for (std::size_t index = 0; index < full_count; ++index) {
      disjoint(prefixes[index], read);
    }
  };

  for (const auto value : layer0_attention.reads) {
    visit_read(convert(value));
  }
  std::array<std::uint32_t, df::core::kMhcCopies> layer0_pre{};
  df::core::detail::for_each_ffn_parameter_read(
      std::span<const std::uint32_t>(layer0_pre), params.layer0.ffn,
      [&](auto values) { visit_read(range(values)); });
  for (std::size_t index = 1; index < engram.reads.size(); ++index) {
    visit_read(convert(engram.reads[index]));
  }
  for (std::size_t index = 1; index < layer1_attention.reads.size(); ++index) {
    visit_read(convert(layer1_attention.reads[index]));
  }
  std::array<std::uint32_t, df::core::kMhcCopies> layer1_ffn_pre{};
  df::core::detail::for_each_ffn_parameter_read(
      std::span<const std::uint32_t>(layer1_ffn_pre), params.layer1.block.ffn,
      [&](auto values) { visit_read(range(values)); });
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

// Every borrowed external payload is validated before layer.0 evaluates. The
// layer.1 residual and pre do not exist yet, so only its parameter groups and
// its external history participate; generated values are rechecked by the
// reused cores when they actually exist.
void validate_contents(std::span<const std::uint16_t> residual,
                       std::span<const std::uint32_t> incoming_pre,
                       std::span<const std::uint16_t> layer0_history,
                       std::span<const std::uint16_t> layer1_history,
                       const TwoLayerForwardParams& params) {
  df::attn::detail::validate_swa_sublayer_contents(
      residual, incoming_pre, layer0_history, params.layer0.attention);
  df::core::detail::validate_ffn_parameter_contents(params.layer0.ffn);
  require_finite(layer1_history, "two-layer layer.1 history is nonfinite");
  df::attn::detail::validate_engram_parameter_contents(params.layer1.engram);
  df::attn::detail::validate_swa_sublayer_parameter_contents(
      params.layer1.block.attention);
  df::core::detail::validate_ffn_parameter_contents(params.layer1.block.ffn);
}

std::array<std::uint32_t, df::core::kMhcCopies> evaluate(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> layer0_history,
    std::span<const std::uint16_t> layer1_history,
    TwoLayerForwardParams params, TwoLayerForwardWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> layer0_current_kv_out,
    std::span<std::uint16_t> layer1_current_kv_out,
    const detail::TwoLayerForwardTrace* trace,
    detail::TwoLayerForwardShape shape, unsigned layer0_swa_max_precision,
    unsigned engram_max_precision, unsigned layer1_swa_max_precision) {
  const TwoLayerForwardParams params_snapshot = params;
  const TwoLayerForwardWorkspace work_snapshot = work;
  const detail::TwoLayerForwardTrace trace_snapshot =
      trace == nullptr ? detail::TwoLayerForwardTrace{} : *trace;
  const detail::TwoLayerForwardTrace* active_trace =
      trace == nullptr ? nullptr : &trace_snapshot;

  std::array<std::uint32_t, df::core::kMhcCopies> layer0_pre{};
  const Preflight preflight = validate_metadata(
      residual, incoming_pre, position, layer0_history, layer1_history,
      params_snapshot, work_snapshot, out, layer0_current_kv_out,
      layer1_current_kv_out, active_trace, shape,
      std::span<const std::uint32_t>(layer0_pre), layer0_swa_max_precision,
      engram_max_precision, layer1_swa_max_precision);
  validate_storage(residual, incoming_pre, layer0_history, layer1_history,
                   params_snapshot, work_snapshot, out,
                   layer0_current_kv_out, layer1_current_kv_out, active_trace,
                   preflight, std::span<const std::uint32_t>(layer0_pre));
  validate_contents(residual, incoming_pre, layer0_history, layer1_history,
                    params_snapshot);

  layer0_pre = detail::evaluate_swa_block(
      residual, incoming_pre, position, layer0_history, params_snapshot.layer0,
      work_snapshot.layer0, preflight.residual0, preflight.current0, nullptr,
      shape.block, layer0_swa_max_precision);
  require_finite(preflight.residual0,
                 "layer.0 residual entering Engram is nonfinite");

  df::attn::detail::evaluate_engram(
      preflight.residual0, params_snapshot.layer1.engram,
      work_snapshot.layer1.engram, preflight.staging1, nullptr, shape.engram,
      engram_max_precision);

  const std::array<std::uint32_t, df::core::kMhcCopies> next_pre =
      detail::evaluate_swa_block(
          preflight.staging1, std::span<const std::uint32_t>(layer0_pre),
          position, layer1_history, params_snapshot.layer1.block,
          work_snapshot.layer1.block, out, preflight.current1, nullptr,
          shape.block, layer1_swa_max_precision);

  std::copy_n(preflight.current0.begin(),
              preflight.layer0.attention.head_dim,
              layer0_current_kv_out.begin());
  std::copy_n(preflight.current1.begin(),
              preflight.layer1.attention.head_dim,
              layer1_current_kv_out.begin());
  if (active_trace != nullptr) {
    std::copy_n(preflight.residual0.begin(),
                preflight.layer0.attention.length,
                active_trace->layer0_residual_bf16.begin());
    std::copy_n(layer0_pre.begin(), df::core::kMhcCopies,
                active_trace->layer0_next_pre_bits.begin());
  }
  return next_pre;
}

}  // namespace

namespace detail {

std::array<std::uint32_t, df::core::kMhcCopies> evaluate_two_layer_forward(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> layer0_history,
    std::span<const std::uint16_t> layer1_history,
    TwoLayerForwardParams params, TwoLayerForwardWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> layer0_current_kv_out,
    std::span<std::uint16_t> layer1_current_kv_out,
    const TwoLayerForwardTrace* trace, TwoLayerForwardShape shape,
    unsigned layer0_swa_max_precision, unsigned engram_max_precision,
    unsigned layer1_swa_max_precision) {
  return evaluate(residual, incoming_pre, position, layer0_history,
                  layer1_history, params, work, out, layer0_current_kv_out,
                  layer1_current_kv_out, trace, shape,
                  layer0_swa_max_precision, engram_max_precision,
                  layer1_swa_max_precision);
}

std::array<std::uint32_t, df::core::kMhcCopies> trace_two_layer_forward(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> layer0_history,
    std::span<const std::uint16_t> layer1_history,
    TwoLayerForwardParams params, TwoLayerForwardWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> layer0_current_kv_out,
    std::span<std::uint16_t> layer1_current_kv_out,
    TwoLayerForwardTrace trace, unsigned layer0_swa_max_precision,
    unsigned engram_max_precision, unsigned layer1_swa_max_precision) {
  const TwoLayerForwardTrace snapshot = trace;
  return evaluate(residual, incoming_pre, position, layer0_history,
                  layer1_history, params, work, out, layer0_current_kv_out,
                  layer1_current_kv_out, &snapshot, kTwoLayerForwardModelShape,
                  layer0_swa_max_precision, engram_max_precision,
                  layer1_swa_max_precision);
}

}  // namespace detail

std::array<std::uint32_t, df::core::kMhcCopies> two_layer_forward(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    std::span<const std::uint16_t> layer0_history,
    std::span<const std::uint16_t> layer1_history,
    TwoLayerForwardParams params, TwoLayerForwardWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> layer0_current_kv_out,
    std::span<std::uint16_t> layer1_current_kv_out) {
  return detail::evaluate_two_layer_forward(
      residual, incoming_pre, position, layer0_history, layer1_history, params,
      work, out, layer0_current_kv_out, layer1_current_kv_out, nullptr);
}

}  // namespace df::block
