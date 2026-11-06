#include "df/block/ratio1_block.h"

#include "../attn/attn_preflight.h"
#include "../attn/ratio1_attention_runtime_detail.h"
#include "../attn/ratio1_attention_sublayer_detail.h"
#include "../core/ffn_detail.h"
#include "../core/full_moe_detail.h"
#include "ratio1_block_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// P0065 single-token ratio-1 Full complete block. Both half-layer parameter
// groups and every caller range are checked before any payload is inspected,
// then all external payloads are checked before evaluation. Attention runs
// uncommitted into the block's only new temporary; FFN writes the formal final
// residual last, and only then are the state advance and publications copied.
namespace df::block {
namespace {

using Range = df::attn::detail::ByteRange;
using Collector = df::attn::detail::RangeCollector;
using Shape = df::attn::detail::Ratio1AttentionShape;

constexpr const char* kOverlap = "ratio1 block storage ranges overlap";
constexpr const char* kCapacity = "ratio1 block capacity is too small";
constexpr const char* kShape = "ratio1 block shape does not match the model";
constexpr const char* kExperts =
    "ratio1 block expert count must equal the shape";
constexpr const char* kIntermediate =
    "ratio1 block expert intermediate dimension must equal I";

template <class T>
Range range(std::span<T> values) {
  return df::attn::detail::checked_byte_range(values, kOverlap);
}

template <class T>
void require_capacity(std::span<T> values, std::size_t required) {
  (void)range(values);
  if (values.size() < required) {
    throw std::invalid_argument(kCapacity);
  }
}

struct Counts {
  std::size_t d, length, head_dim;
  df::core::detail::FfnSizes ffn;
};

// Effective ranges of the block call. Attention runtime workspace prefixes and
// the formal KV/selection outputs are enumerated by the runtime preflight; this
// list holds the remaining sublayer writes plus the two block-specific outputs.
struct Storage {
  std::array<Range, 6> attention_reads;
  std::array<Range, 8> attention_writes;
  Range out_residual;
  std::array<Range, 2> observations;
  std::size_t observation_count = 0;
  std::array<Range, df::core::detail::kFfnWorkspacePrefixCount> ffn_writes;
};

Counts validate_metadata(std::span<const std::uint16_t> residual,
                         std::span<const std::uint32_t> incoming_pre,
                         const Ratio1BlockParams& params,
                         const Ratio1BlockWorkspace& work,
                         const Ratio1BlockBuffers& out,
                         const detail::Ratio1BlockTrace* trace, Shape shape,
                         std::size_t intermediate, std::size_t expert_count,
                         std::span<const std::uint32_t> future_pre) {
  if (shape.d == 0 ||
      shape.d > (std::size_t{1} << 24) / df::core::kMhcCopies) {
    throw std::invalid_argument(kShape);
  }
  const std::span<const df::core::RoutedExpert> experts = params.ffn.experts;
  df::core::detail::check_scratch_range(
      reinterpret_cast<std::uintptr_t>(experts.data()), experts.size(),
      sizeof(df::core::RoutedExpert));
  if (!experts.empty() && experts.data() == nullptr) {
    throw std::invalid_argument("ratio1 block expert descriptor table is null");
  }
  if (expert_count == 0 || experts.size() != expert_count) {
    throw std::invalid_argument(kExperts);
  }
  if (params.ffn.gate.n != expert_count) {
    throw std::invalid_argument("ratio1 block gate N must equal the expert count");
  }
  if (intermediate == 0 || experts.front().w1.n != intermediate ||
      params.ffn.shared_w1.n != intermediate) {
    throw std::invalid_argument(kIntermediate);
  }

  const df::attn::Ratio1AttentionSublayerBuffers attention_out{
      work.attention_residual_bf16, out.current_kv_bf16, out.selected,
      out.candidate_blocks};
  const df::attn::detail::Ratio1AttentionSublayerCounts attention =
      df::attn::detail::validate_ratio1_attention_sublayer_metadata(
          residual, incoming_pre, params.attention, work.attention,
          attention_out, nullptr, shape);

  const auto attention_residual =
      work.attention_residual_bf16.first(attention.length);
  const df::core::detail::FfnSizes ffn = df::core::detail::validate_ffn_metadata(
      attention_residual, future_pre, params.ffn, work.ffn, out.residual_bf16,
      nullptr);
  if (ffn.d != attention.d || ffn.length != attention.length ||
      ffn.routed_h != intermediate) {
    throw std::invalid_argument("ratio1 block FFN dimensions must equal D and I");
  }
  if (trace != nullptr) {
    require_capacity(trace->attention_residual_bf16, attention.length);
    require_capacity(trace->attention_pre_bits, df::core::kMhcCopies);
  }
  return {attention.d, attention.length, shape.head_dim, ffn};
}

Storage make_storage(std::span<const std::uint16_t> residual,
                     std::span<const std::uint32_t> incoming_pre,
                     const Ratio1BlockParams& params,
                     const Ratio1BlockWorkspace& work,
                     const Ratio1BlockBuffers& out,
                     const detail::Ratio1BlockTrace* trace,
                     const Counts& counts) {
  Storage storage{};
  storage.attention_reads = {range(residual),
                             range(incoming_pre),
                             range(params.attention.hc.fn_bits),
                             range(params.attention.hc.scale_bits),
                             range(params.attention.hc.base_bits),
                             range(params.attention.norm_weight)};
  storage.attention_writes = {
      range(work.attention.pre.collapsed_bits.first(counts.d)),
      range(work.attention.norm.normalized_bits.first(counts.d)),
      range(work.attention.norm.weighted_bits.first(counts.d)),
      range(work.attention.post.expanded_bits.first(counts.length)),
      range(work.attention.post.mixed_bits.first(counts.length)),
      range(work.attention.post.merged_bits.first(counts.length)),
      range(work.attention.collapsed_bf16.first(counts.d)),
      range(work.attention_residual_bf16.first(counts.length))};
  storage.out_residual = range(out.residual_bf16);
  if (trace != nullptr) {
    storage.observations[storage.observation_count++] =
        range(trace->attention_residual_bf16);
    storage.observations[storage.observation_count++] =
        range(trace->attention_pre_bits);
  }
  std::size_t written = 0;
  df::core::detail::for_each_ffn_workspace_prefix(
      work.ffn, params.ffn, counts.ffn, [&](auto values) {
        if (written == storage.ffn_writes.size()) {
          throw std::logic_error("ratio1 block FFN write inventory overflows");
        }
        storage.ffn_writes[written++] = range(values);
      });
  if (written != storage.ffn_writes.size()) {
    throw std::logic_error("ratio1 block FFN write inventory is inconsistent");
  }
  return storage;
}

void check_external_read(Range value,
                         const std::array<Range, 5>& state_full,
                         Range generated) {
  for (const Range state : state_full) {
    if (df::attn::detail::overlaps(value, state)) {
      throw std::invalid_argument(kOverlap);
    }
  }
  if (df::attn::detail::overlaps(value, generated)) {
    throw std::invalid_argument(kOverlap);
  }
}

// The runtime enumerates its own external reads, workspace prefixes, state and
// KV/selection outputs into the same collector. This seeding adds the remaining
// sublayer ranges and the FFN/block ranges. FFN parameter reads are streamed in
// bounded batches because the expert table alone has 2304 borrowed matrices.
void validate_storage(std::span<const std::uint16_t> residual,
                      std::span<const std::uint32_t> incoming_pre,
                      std::uint32_t position,
                      const df::attn::Ratio1AttentionRuntimeState& state,
                      const Ratio1BlockParams& params,
                      const Ratio1BlockWorkspace& work,
                      const Ratio1BlockBuffers& out,
                      const detail::Ratio1BlockTrace* trace,
                      const Counts& counts, Shape shape,
                      unsigned max_precision,
                      std::span<const std::uint32_t> future_pre) {
  const Storage storage =
      make_storage(residual, incoming_pre, params, work, out, trace, counts);
  const std::array<Range, 5> state_full = {
      range(state.compressed.main_packed),
      range(state.compressed.main_scales),
      range(state.compressed.index_packed),
      range(state.compressed.index_scales),
      range(state.swa_bf16)};
  const Range generated =
      range(work.attention.normalized_bf16.first(counts.d));
  for (const Range read : storage.attention_reads) {
    check_external_read(read, state_full, generated);
  }
  check_external_read(range(future_pre), state_full, generated);

  const auto seed = [&](Collector& ranges) {
    const df::attn::detail::Ratio1AttentionRuntimePublished published{
        out.current_kv_bf16, out.selected, out.candidate_blocks};
    df::attn::detail::preflight_ratio1_runtime_metadata(
        work.attention.normalized_bf16.first(counts.d), position, state,
        params.attention.attention, work.attention.attention, published,
        nullptr, shape, max_precision, ranges, true);
    for (const Range read : storage.attention_reads) {
      ranges.add(Collector::kRead, read, kOverlap);
    }
    for (const Range write : storage.attention_writes) {
      ranges.add(Collector::kWorkspaceWrite, write, kOverlap);
    }
    for (const Range write : storage.ffn_writes) {
      ranges.add(Collector::kWorkspaceWrite, write, kOverlap);
    }
    ranges.add(Collector::kStrictOutputFull, storage.out_residual, kOverlap);
    for (std::size_t index = 0; index < storage.observation_count; ++index) {
      ranges.add(Collector::kStrictObservationFull, storage.observations[index],
                 kOverlap);
    }
  };

  constexpr std::size_t kMaxBatch = 128;
  std::array<Range, kMaxBatch> batch{};
  std::size_t batch_size = 0;

  // Run the complete non-FFN-read union once up front so shape, position,
  // capacity and runtime-internal separation are rejected even if no parameter
  // range were enumerated below.
  {
    Collector ranges;
    seed(ranges);
  }

  const auto flush = [&](std::size_t count) {
    std::size_t offset = 0;
    std::size_t chunk = count;
    while (offset < count) {
      const std::size_t take = std::min(chunk, count - offset);
      try {
        Collector ranges;
        seed(ranges);
        for (std::size_t index = 0; index < take; ++index) {
          ranges.add(Collector::kRead, batch[offset + index], kOverlap);
        }
        offset += take;
        chunk = take;
      } catch (const std::overflow_error&) {
        if (take == 1) {
          throw;
        }
        chunk = take / 2;
      }
    }
  };

  const auto visit = [&](auto values) {
    const Range read = range(values);
    check_external_read(read, state_full, generated);
    if (batch_size == batch.size()) {
      flush(batch_size);
      batch_size = 0;
    }
    batch[batch_size++] = read;
  };
  df::core::detail::for_each_ffn_parameter_read(future_pre, params.ffn, visit);
  if (batch_size != 0) {
    flush(batch_size);
  }
}

Ratio1BlockResult evaluate(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out,
    const detail::Ratio1BlockTrace* trace, Shape shape,
    std::size_t intermediate, std::size_t expert_count,
    unsigned max_precision) {
  const Ratio1BlockParams params_snapshot = params;
  const Ratio1BlockWorkspace work_snapshot = work;
  const Ratio1BlockBuffers out_snapshot = out;
  const detail::Ratio1BlockTrace trace_snapshot =
      trace != nullptr ? *trace : detail::Ratio1BlockTrace{};
  const detail::Ratio1BlockTrace* observation =
      trace != nullptr ? &trace_snapshot : nullptr;

  // Only the length and address of this fixed array participate in the preflight;
  // its values are produced by Attention and consumed by FFN on the same core.
  std::array<std::uint32_t, df::core::kMhcCopies> future_pre{};
  const std::span<const std::uint32_t> future_pre_read(future_pre);

  const Counts counts = validate_metadata(
      residual, incoming_pre, params_snapshot, work_snapshot, out_snapshot,
      observation, shape, intermediate, expert_count, future_pre_read);
  validate_storage(residual, incoming_pre, position, state, params_snapshot,
                   work_snapshot, out_snapshot, observation, counts, shape,
                   max_precision, future_pre_read);

  df::attn::detail::validate_ratio1_attention_sublayer_contents(
      residual, incoming_pre, params_snapshot.attention);
  df::attn::detail::validate_ratio1_runtime_prefix_contents(
      position, state, params_snapshot.attention.attention, shape);
  df::core::detail::validate_ffn_parameter_contents(params_snapshot.ffn);

  const auto attention_residual =
      work_snapshot.attention_residual_bf16.first(counts.length);
  df::attn::detail::evaluate_ratio1_attention_sublayer_uncommitted(
      residual, incoming_pre, position, state, params_snapshot.attention,
      work_snapshot.attention, attention_residual,
      std::span<std::uint32_t>(future_pre), shape, max_precision);

  const std::array<std::uint32_t, df::core::kMhcCopies> next_pre = df::core::ffn(
      attention_residual,
      std::span<const std::uint32_t>(future_pre.data(), df::core::kMhcCopies),
      params_snapshot.ffn, work_snapshot.ffn,
      out_snapshot.residual_bf16.first(counts.length));

  df::attn::detail::commit_ratio1_runtime_state(
      state, work_snapshot.attention.attention, shape, position);
  const df::attn::detail::Ratio1AttentionRuntimePublished published{
      out_snapshot.current_kv_bf16, out_snapshot.selected,
      out_snapshot.candidate_blocks};
  const df::attn::CandidateIndexerOutput selection =
      df::attn::detail::publish_ratio1_runtime_selection(
          work_snapshot.attention.attention, published, shape, position);
  if (observation != nullptr) {
    std::copy_n(attention_residual.begin(), counts.length,
                observation->attention_residual_bf16.begin());
    std::copy_n(future_pre.begin(), df::core::kMhcCopies,
                observation->attention_pre_bits.begin());
  }
  return {next_pre, out_snapshot.current_kv_bf16.first(counts.head_dim),
          selection};
}

}  // namespace

namespace detail {

Ratio1BlockResult evaluate_ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out,
    const Ratio1BlockTrace* trace, Shape shape, std::size_t intermediate,
    std::size_t expert_count, unsigned max_precision) {
  return evaluate(residual, incoming_pre, position, state, params, work, out,
                  trace, shape, intermediate, expert_count, max_precision);
}

Ratio1BlockResult trace_ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out, Ratio1BlockTrace trace,
    Shape shape, std::size_t intermediate, std::size_t expert_count,
    unsigned max_precision) {
  const Ratio1BlockTrace snapshot = trace;
  return evaluate(residual, incoming_pre, position, state, params, work, out,
                  &snapshot, shape, intermediate, expert_count, max_precision);
}

}  // namespace detail

Ratio1BlockResult ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out) {
  return detail::evaluate_ratio1_block_step(
      residual, incoming_pre, position, state, params, work, out);
}

}  // namespace df::block
