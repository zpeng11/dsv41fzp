#include "df/attn/candidate_indexer.h"

#include "candidate_indexer_detail.h"
#include "full_indexer_detail.h"

#include <algorithm>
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
using detail::RangeCollector;

constexpr std::size_t kBlockSize = kCandidateBlockSize;
constexpr std::size_t kTopkBlocks = kCandidateTopkBlocks;
constexpr std::size_t kTopk = kFullIndexerTopk;

struct Counts {
  std::size_t rows, blocks, emitted, pool;
};

Counts candidate_counts(std::uint32_t position) {
  if (position >= kFullIndexerContext) {
    throw std::invalid_argument(
        "candidate indexer position is outside the model context");
  }
  Counts size{};
  size.rows = static_cast<std::size_t>(position) + 1;
  size.blocks = size.rows / kBlockSize + (size.rows % kBlockSize != 0);
  size.emitted = std::min(size.rows, kTopk);
  size.pool = std::min(size.blocks, kTopkBlocks);
  return size;
}

std::int32_t score_value(std::uint16_t bits) noexcept {
  const std::int32_t magnitude = static_cast<std::int32_t>(bits & 0x7FFFu);
  return (bits & 0x8000u) != 0 ? -magnitude : magnitude;
}

bool finite_bf16(std::uint16_t bits) noexcept {
  return (bits & 0x7F80u) != 0x7F80u;
}

void require_finite_bf16(std::span<const std::uint16_t> values,
                         const char* message) {
  for (const std::uint16_t value : values) {
    if (!finite_bf16(value)) {
      throw std::invalid_argument(message);
    }
  }
}

void candidate_metadata(CandidateIndexerWorkspace work,
                        std::span<std::int32_t> blocks_out,
                        const CandidateIndexerTrace* trace, const Counts& size,
                        RangeCollector& ranges) {
  constexpr const char* kRange =
      "candidate indexer storage range is invalid";
  (void)detail::checked_byte_range(work.block_score_bf16, kRange);
  (void)detail::checked_byte_range(work.candidate_blocks, kRange);
  if (trace != nullptr) {
    (void)detail::checked_byte_range(trace->block_score_bf16, kRange);
  }

  constexpr const char* kCapacity =
      "candidate indexer workspace capacity is too small";
  if (work.block_score_bf16.size() < size.blocks ||
      work.candidate_blocks.size() < size.pool) {
    throw std::invalid_argument(kCapacity);
  }
  if (blocks_out.size() < size.pool) {
    throw std::invalid_argument("candidate indexer output capacity is too small");
  }
  if (trace != nullptr && trace->block_score_bf16.size() < size.blocks) {
    throw std::invalid_argument(
        "candidate indexer trace capacity is too small");
  }

  constexpr const char* kOverlap =
      "candidate indexer storage ranges overlap";
  ranges.add_write(work.block_score_bf16, size.blocks, kOverlap);
  ranges.add_write(work.candidate_blocks, size.pool, kOverlap);
  ranges.add_output(blocks_out, size.pool, false, kOverlap);
  if (trace != nullptr) {
    ranges.add_observation(trace->block_score_bf16, size.blocks, kOverlap);
  }
}

CandidateIndexerOutput evaluate_candidate(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    CandidateIndexerWorkspace work, std::span<std::int32_t> selected_out,
    std::span<std::int32_t> blocks_out, const CandidateIndexerTrace* trace,
    CandidateIndexerShape shape, unsigned max_precision) {
  const CandidateIndexerTrace trace_snapshot =
      trace != nullptr ? *trace : CandidateIndexerTrace{};
  const CandidateIndexerTrace* observation =
      trace != nullptr ? &trace_snapshot : nullptr;

  FullIndexerTrace full_trace{};
  if (observation != nullptr) {
    full_trace.q_projected_bf16 = observation->q_projected_bf16;
    full_trace.q_rotated_bf16 = observation->q_rotated_bf16;
    full_trace.q_packed = observation->q_packed;
    full_trace.q_scales = observation->q_scales;
    full_trace.weights_projected_bf16 =
        observation->weights_projected_bf16;
    full_trace.weights_scaled_bf16 = observation->weights_scaled_bf16;
    full_trace.score_bf16 = observation->score_bf16;
  }

  const Counts size = candidate_counts(position);
  const FullIndexerHistoryView view{
      {history.packed, {}, size.rows}, {history.scales, {}, size.rows}, true,
      true, false};
  RangeCollector ranges;
  detail::preflight_full_indexer_rows_metadata(
      x_bf16, qr_bf16, position, view, params, work.indexer, selected_out,
      observation != nullptr ? &full_trace : nullptr, shape, size.rows,
      max_precision, ranges, false, true);
  candidate_metadata(work, blocks_out, observation, size, ranges);
  detail::validate_full_indexer_rows_contents(
      x_bf16, qr_bf16, position, view, params, shape, size.rows, true);

  const std::size_t emitted = detail::run_full_indexer_core_rows(
      x_bf16, qr_bf16, position, view, params, work.indexer, shape, size.rows,
      max_precision);
  const std::size_t pool = detail::select_candidate_blocks(
      work.indexer.score_bf16.first(size.rows),
      work.block_score_bf16.first(size.blocks),
      work.candidate_blocks.first(size.pool));

  detail::commit_full_indexer_rows(
      work.indexer, selected_out,
      observation != nullptr ? &full_trace : nullptr, shape, position,
      size.rows);
  std::copy(work.candidate_blocks.begin(),
            work.candidate_blocks.begin() + static_cast<std::ptrdiff_t>(pool),
            blocks_out.begin());
  if (observation != nullptr) {
    std::copy(work.block_score_bf16.begin(),
              work.block_score_bf16.begin() +
                  static_cast<std::ptrdiff_t>(size.blocks),
              observation->block_score_bf16.begin());
  }
  return CandidateIndexerOutput{
      selected_out.first(emitted),
      CandidatePool{position, size.rows, blocks_out.first(pool)}};
}

}  // namespace

namespace detail {

std::size_t select_candidate_blocks(
    std::span<const std::uint16_t> scores,
    std::span<std::uint16_t> block_score_out,
    std::span<std::int32_t> blocks_out) {
  if (scores.empty()) {
    throw std::invalid_argument(
        "candidate indexer score_bf16 must not be empty");
  }
  if (scores.size() > kFullIndexerContext) {
    throw std::invalid_argument(
        "candidate indexer score_bf16 exceeds the model context");
  }
  const std::size_t blocks =
      scores.size() / kBlockSize + (scores.size() % kBlockSize != 0);
  const std::size_t pool = std::min(blocks, kTopkBlocks);
  if (block_score_out.size() < blocks) {
    throw std::invalid_argument("candidate indexer block capacity is too small");
  }
  if (blocks_out.size() < pool) {
    throw std::invalid_argument("candidate indexer block output is too small");
  }

  constexpr const char* kOverlap =
      "candidate indexer block storage ranges overlap";
  RangeCollector ranges;
  ranges.add_read(scores, kOverlap);
  ranges.add_output(block_score_out, blocks, false, kOverlap);
  ranges.add_output(blocks_out, pool, false, kOverlap);
  require_finite_bf16(scores, "candidate indexer score_bf16 is nonfinite");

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
