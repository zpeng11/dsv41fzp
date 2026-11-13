#include "df/attn/candidate_indexer.h"

#include "candidate_indexer_detail.h"
#include "full_indexer_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace df::attn {
namespace {

using detail::CandidateIndexerShape;
using detail::CandidateIndexerTrace;
using detail::FullIndexerHistoryView;
using detail::FullIndexerTrace;

constexpr std::size_t kBlockSize = kCandidateBlockSize;
constexpr std::size_t kTopkBlocks = kCandidateTopkBlocks;

struct Counts {
  std::size_t rows, blocks, pool;
};

Counts candidate_counts(std::size_t rows) {
  const std::size_t blocks = rows / kBlockSize + (rows % kBlockSize != 0);
  return {rows, blocks, std::min(blocks, kTopkBlocks)};
}

std::int32_t score_value(std::uint16_t bits) noexcept {
  const std::int32_t magnitude = static_cast<std::int32_t>(bits & 0x7FFFu);
  return (bits & 0x8000u) != 0 ? -magnitude : magnitude;
}

void candidate_metadata(CandidateIndexerWorkspace work,
                        std::span<std::int32_t> blocks_out,
                        const CandidateIndexerTrace* trace, const Counts& size) {
  if (work.block_score_bf16.size() < size.blocks ||
      work.candidate_blocks.size() < size.pool) {
    throw std::invalid_argument(
        "candidate indexer workspace capacity is too small");
  }
  if (blocks_out.size() < size.pool) {
    throw std::invalid_argument("candidate indexer output capacity is too small");
  }
  if (trace != nullptr && trace->block_score_bf16.size() < size.blocks) {
    throw std::invalid_argument(
        "candidate indexer trace capacity is too small");
  }
}

FullIndexerTrace full_trace_observation(const CandidateIndexerTrace* trace) {
  FullIndexerTrace full{};
  if (trace == nullptr) {
    return full;
  }
  full.q_projected_bf16 = trace->q_projected_bf16;
  full.q_rotated_bf16 = trace->q_rotated_bf16;
  full.q_packed = trace->q_packed;
  full.q_scales = trace->q_scales;
  full.weights_projected_bf16 = trace->weights_projected_bf16;
  full.weights_scaled_bf16 = trace->weights_scaled_bf16;
  full.score_bf16 = trace->score_bf16;
  return full;
}

void observe(const CandidateIndexerWorkspace& work,
             const CandidateIndexerTrace& trace, CandidateIndexerShape shape,
             const Counts& size) {
  const std::size_t q_count = shape.heads * shape.index_head_dim;
  const FullIndexerWorkspace& indexer = work.indexer;
  std::copy_n(indexer.q_projected_bf16.begin(), q_count,
              trace.q_projected_bf16.begin());
  std::copy_n(indexer.q_rotated_bf16.begin(), q_count,
              trace.q_rotated_bf16.begin());
  std::copy_n(indexer.q_packed.begin(), q_count / 2, trace.q_packed.begin());
  std::copy_n(indexer.q_scales.begin(), q_count / 32, trace.q_scales.begin());
  std::copy_n(indexer.weights_projected_bf16.begin(), shape.heads,
              trace.weights_projected_bf16.begin());
  std::copy_n(indexer.weights_scaled_bf16.begin(), shape.heads,
              trace.weights_scaled_bf16.begin());
  std::copy_n(indexer.score_bf16.begin(), size.rows, trace.score_bf16.begin());
  std::copy_n(work.block_score_bf16.begin(), size.blocks,
              trace.block_score_bf16.begin());
}

// Scores every visible row through the Full core with the selection landing
// directly in selected_out, then derives the block pool from the same scores
// into blocks_out.
CandidateIndexerOutput run_rows(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistoryView history, FullIndexerParams params,
    CandidateIndexerWorkspace work, CandidateIndexerShape shape,
    std::size_t visible_rows, unsigned max_precision,
    std::span<std::int32_t> selected_out, std::span<std::int32_t> blocks_out,
    const CandidateIndexerTrace* trace) {
  assert(position < kFullIndexerContext && visible_rows != 0);
  const Counts size = candidate_counts(visible_rows);
  FullIndexerWorkspace indexer = work.indexer;
  indexer.selected = selected_out;
  const std::size_t emitted = detail::run_full_indexer_core_rows(
      x_bf16, qr_bf16, position, history, params, indexer, shape,
      visible_rows, max_precision);
  const std::size_t pool = detail::select_candidate_blocks(
      work.indexer.score_bf16.first(size.rows),
      work.block_score_bf16.first(size.blocks), blocks_out.first(size.pool));
  if (trace != nullptr) {
    observe(work, *trace, shape, size);
  }
  return {selected_out.first(emitted),
          CandidatePool{position, visible_rows, blocks_out.first(pool)}};
}

CandidateIndexerOutput evaluate_candidate(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    CandidateIndexerWorkspace work, std::span<std::int32_t> selected_out,
    std::span<std::int32_t> blocks_out, const CandidateIndexerTrace* trace,
    CandidateIndexerShape shape, unsigned max_precision) {
  const std::size_t rows = static_cast<std::size_t>(position) + 1;
  const FullIndexerHistoryView view{
      {history.packed, {}, rows}, {history.scales, {}, rows}, true, false};
  return run_rows(x_bf16, qr_bf16, position, view, params, work, shape, rows,
                  max_precision, selected_out, blocks_out, trace);
}

}  // namespace

namespace detail {

std::size_t select_candidate_blocks(
    std::span<const std::uint16_t> scores,
    std::span<std::uint16_t> block_score_out,
    std::span<std::int32_t> blocks_out) {
  assert(!scores.empty() && scores.size() <= kFullIndexerContext);
  const std::size_t blocks =
      scores.size() / kBlockSize + (scores.size() % kBlockSize != 0);
  const std::size_t pool = std::min(blocks, kTopkBlocks);
  assert(block_score_out.size() >= blocks && blocks_out.size() >= pool);

  for (std::size_t block = 0; block < blocks; ++block) {
    const std::size_t start = block * kBlockSize;
    const std::size_t count =
        std::min(kBlockSize, scores.size() - start);
    std::uint16_t best = scores[start];
    std::int32_t best_value = score_value(best);
    for (std::size_t offset = 1; offset < count; ++offset) {
      const std::int32_t value = score_value(scores[start + offset]);
      if (value > best_value) {
        best = scores[start + offset];
        best_value = value;
      }
    }
    block_score_out[block] = best;
  }

  if (pool > 1) {
    select_topk(block_score_out.first(blocks - 1), blocks_out.first(pool - 1));
  }
  blocks_out[pool - 1] = static_cast<std::int32_t>(blocks - 1);
  return pool;
}

void preflight_candidate_indexer_rows_metadata(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistoryView history, FullIndexerParams params,
    CandidateIndexerWorkspace work, std::span<std::int32_t> selected_out,
    std::span<std::int32_t> blocks_out, const CandidateIndexerTrace* trace,
    CandidateIndexerShape shape, std::size_t visible_rows,
    unsigned max_precision) {
  if (position >= kFullIndexerContext) {
    throw std::invalid_argument(
        "candidate indexer position is outside the model context");
  }
  FullIndexerTrace full_trace = full_trace_observation(trace);
  preflight_full_indexer_rows_metadata(
      x_bf16, qr_bf16, position, history, params, work.indexer, selected_out,
      trace != nullptr ? &full_trace : nullptr, shape, visible_rows,
      max_precision);
  candidate_metadata(work, blocks_out, trace, candidate_counts(visible_rows));
}

CandidateIndexerOutput run_candidate_indexer_rows(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistoryView history, FullIndexerParams params,
    CandidateIndexerWorkspace work, CandidateIndexerShape shape,
    std::size_t visible_rows, unsigned max_precision,
    std::span<std::int32_t> selected_out, std::span<std::int32_t> blocks_out,
    const CandidateIndexerTrace* trace) {
  return run_rows(x_bf16, qr_bf16, position, history, params, work, shape,
                  visible_rows, max_precision, selected_out, blocks_out, trace);
}

CandidateIndexerOutput evaluate_candidate_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    CandidateIndexerWorkspace work, std::span<std::int32_t> selected_out,
    std::span<std::int32_t> blocks_out, const CandidateIndexerTrace* trace,
    CandidateIndexerShape shape, unsigned max_precision) {
  return evaluate_candidate(x_bf16, qr_bf16, position, history, params, work,
                            selected_out, blocks_out, trace, shape,
                            max_precision);
}

CandidateIndexerOutput trace_candidate_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    CandidateIndexerWorkspace work, std::span<std::int32_t> selected_out,
    std::span<std::int32_t> blocks_out, CandidateIndexerTrace trace,
    CandidateIndexerShape shape, unsigned max_precision) {
  return evaluate_candidate(x_bf16, qr_bf16, position, history, params, work,
                            selected_out, blocks_out, &trace, shape,
                            max_precision);
}

}  // namespace detail

CandidateIndexerOutput candidate_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    CandidateIndexerWorkspace work, std::span<std::int32_t> selected_out,
    std::span<std::int32_t> blocks_out) {
  return detail::evaluate_candidate_indexer(
      x_bf16, qr_bf16, position, history, params, work, selected_out,
      blocks_out);
}

}  // namespace df::attn
