#pragma once

#include "df/attn/full_indexer.h"

#include "attn_preflight.h"

// P0051 same-core private shape, observation and certification boundary.
namespace df::attn::detail {

struct FullIndexerShape {
  std::size_t dim = kFullIndexerDim;
  std::size_t q_rank = kFullIndexerQRank;
  std::size_t heads = kFullIndexerHeads;
  std::size_t index_head_dim = kFullIndexerIndexHeadDim;
};

struct FullIndexerTrace {
  std::span<std::uint16_t> q_projected_bf16, q_rotated_bf16;
  std::span<std::uint8_t> q_packed, q_scales;
  std::span<std::uint16_t> weights_projected_bf16, weights_scaled_bf16;
  std::span<std::uint16_t> score_bf16;
};

std::size_t evaluate_full_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    FullIndexerWorkspace work, std::span<std::int32_t> out,
    const FullIndexerTrace* trace = nullptr, FullIndexerShape shape = {},
    unsigned max_precision = 12288);

std::size_t trace_full_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    FullIndexerWorkspace work, std::span<std::int32_t> out,
    FullIndexerTrace trace, FullIndexerShape shape = {},
    unsigned max_precision = 12288);

// Split preflight and execution over a committed prefix plus an optional
// generated tail row. tail_generated marks a row produced by this runtime step;
// its contents are validated by the numerical consumer instead of preflight.
void preflight_full_indexer_view_metadata(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistoryView history, FullIndexerParams params,
    FullIndexerWorkspace work, std::span<std::int32_t> out,
    const FullIndexerTrace* trace, FullIndexerShape shape,
    unsigned max_precision, RangeCollector& ranges, bool out_is_workspace,
    bool qr_is_external);

void validate_full_indexer_view_contents(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistoryView history, FullIndexerParams params,
    FullIndexerWorkspace work, std::span<std::int32_t> out,
    const FullIndexerTrace* trace, FullIndexerShape shape,
    unsigned max_precision, bool qr_is_external);

void preflight_full_indexer_view(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistoryView history, FullIndexerParams params,
    FullIndexerWorkspace work, std::span<std::int32_t> out,
    const FullIndexerTrace* trace, FullIndexerShape shape,
    unsigned max_precision, RangeCollector& ranges, bool out_is_workspace,
    bool qr_is_external);

std::size_t run_full_indexer_view(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistoryView history, FullIndexerParams params,
    FullIndexerWorkspace work, std::span<std::int32_t> out,
    const FullIndexerTrace* trace, FullIndexerShape shape,
    unsigned max_precision);

}  // namespace df::attn::detail
