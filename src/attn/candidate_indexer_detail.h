#pragma once

#include "df/attn/candidate_indexer.h"

#include "full_indexer_detail.h"

#include <cstddef>
#include <cstdint>
#include <span>

// P0055 same-core private shape, observation and block-selection seams.
namespace df::attn::detail {

using CandidateIndexerShape = FullIndexerShape;

struct CandidateIndexerTrace {
  std::span<std::uint16_t> q_projected_bf16, q_rotated_bf16;
  std::span<std::uint8_t> q_packed, q_scales;
  std::span<std::uint16_t> weights_projected_bf16, weights_scaled_bf16;
  std::span<std::uint16_t> score_bf16;
  std::span<std::uint16_t> block_score_bf16;
};

CandidateIndexerOutput evaluate_candidate_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    CandidateIndexerWorkspace work, std::span<std::int32_t> selected_out,
    std::span<std::int32_t> blocks_out,
    const CandidateIndexerTrace* trace = nullptr,
    CandidateIndexerShape shape = {}, unsigned max_precision = 12288);

CandidateIndexerOutput trace_candidate_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    CandidateIndexerWorkspace work, std::span<std::int32_t> selected_out,
    std::span<std::int32_t> blocks_out, CandidateIndexerTrace trace,
    CandidateIndexerShape shape = {}, unsigned max_precision = 12288);

// Fixed 8-row block grid and 2048-block pool. A nonempty finite visible score
// prefix and B/P capacities are preconditions; the helper writes only the B/P
// prefixes. It allocates no storage, uses no recursion and offers no
// certification budget of its own.
std::size_t select_candidate_blocks(
    std::span<const std::uint16_t> scores,
    std::span<std::uint16_t> block_score_out,
    std::span<std::int32_t> blocks_out);

// Throwing joint metadata preflight for the composing attention. The run seam
// takes the same conditions as preconditions and writes selected_out and
// blocks_out directly.
void preflight_candidate_indexer_rows_metadata(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistoryView history, FullIndexerParams params,
    CandidateIndexerWorkspace work, std::span<std::int32_t> selected_out,
    std::span<std::int32_t> blocks_out, const CandidateIndexerTrace* trace,
    CandidateIndexerShape shape, std::size_t visible_rows,
    unsigned max_precision);

CandidateIndexerOutput run_candidate_indexer_rows(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistoryView history, FullIndexerParams params,
    CandidateIndexerWorkspace work, CandidateIndexerShape shape,
    std::size_t visible_rows, unsigned max_precision,
    std::span<std::int32_t> selected_out, std::span<std::int32_t> blocks_out,
    const CandidateIndexerTrace* trace = nullptr);

}  // namespace df::attn::detail
