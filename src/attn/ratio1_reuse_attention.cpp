#include "df/attn/ratio1_reuse_attention.h"

#include "compressed_attention_core.h"
#include "ratio1_reuse_attention_detail.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

// P0060 ratio-1 Reuse consumption. Every descriptor, external payload domain
// and storage relation is preflighted before the first caller write; only the
// selected main rows are validated and decoded, and the shared projection and
// consumption core is identical to ratio-1 Full's.
namespace df::attn {
namespace {

using detail::AttentionCoreCounts;
using detail::AttentionCoreWorkspace;
using detail::RangeCollector;
using detail::Ratio1ReuseAttentionShape;
using detail::Ratio1ReuseAttentionTrace;

constexpr std::uint8_t kPositiveScaleLimit = 0x7Fu;
constexpr unsigned kMaximumPrecision = 12288;

template <class T>
void require_capacity(std::span<T> values, std::size_t required,
                      const char* message) {
  (void)detail::checked_byte_range(values, message);
  if (values.size() < required) {
    throw std::invalid_argument(message);
  }
}

struct Counts {
  AttentionCoreCounts core;
  std::size_t rows, packed_bytes, scale_bytes, candidate_values;
};

Counts counts(Ratio1ReuseAttentionShape shape, std::uint32_t position,
              unsigned max_precision) {
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument(
        "ratio1 reuse attention precision must be between 1 and 12288");
  }
  if (position >= df::core::kRopeContext) {
    throw std::invalid_argument(
        "ratio1 reuse attention position is outside the model context");
  }

  Counts size{};
  size.rows = static_cast<std::size_t>(position) + 1;
  size.core = detail::attention_core_counts_rows(
      {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
       shape.o_rank},
      position, size.rows);
  size.packed_bytes = detail::checked_product(
      size.rows, size.core.main_packed_stride,
      "ratio1 reuse attention count overflows size_t");
  size.scale_bytes = detail::checked_product(
      size.rows, size.core.main_scale_stride,
      "ratio1 reuse attention count overflows size_t");
  size.candidate_values = detail::checked_product(
      size.core.candidate_rows, size.core.head_dim,
      "ratio1 reuse attention count overflows size_t");
  return size;
}

AttentionCoreWorkspace core_workspace(
    const Ratio1ReuseAttentionWorkspace& work) {
  return {work.projection,
          work.projected_q_bf16,
          work.projected_kv_bf16,
          work.forward_rope,
          work.inverse_rope,
          work.rotated_q_bf16,
          work.rotated_kv_bf16,
          work.kv_codes,
          work.kv_scales,
          work.current_kv_bf16,
          work.candidates_bf16,
          work.indices,
          work.attention,
          work.attention_bf16,
          work.inverse_bf16,
          work.output_projection,
          work.hidden_bf16};
}

void metadata(std::span<const std::uint16_t> input, std::uint32_t position,
              Ratio1ReuseSelection selection,
              const Ratio1ReuseAttentionHistory& history,
              const Ratio1ReuseAttentionParams& params, const Counts& size) {
  const AttentionCoreCounts& core = size.core;
  if (input.size() != core.d) {
    throw std::invalid_argument(
        "ratio1 reuse attention input length does not match the shape");
  }
  if (history.swa_bf16.size() !=
      detail::checked_product(core.local_rows, core.head_dim,
                              "ratio1 reuse attention count overflows size_t")) {
    throw std::invalid_argument(
        "ratio1 reuse attention local history length does not match the position");
  }
  if (history.main_packed.size() != size.packed_bytes ||
      history.main_scales.size() != size.scale_bytes) {
    throw std::invalid_argument(
        "ratio1 reuse attention main history length does not match the position");
  }
  if (selection.position != position ||
      selection.visible_rows != size.rows) {
    throw std::invalid_argument(
        "ratio1 reuse attention selection does not match the position");
  }
  if (selection.selected.size() != core.selected) {
    throw std::invalid_argument(
        "ratio1 reuse attention selection length does not match the visible rows");
  }
  detail::validate_attention_core_metadata(
      core, params.projection, params.output_projection, params.sink);
}

void register_trace(const Ratio1ReuseAttentionTrace* trace,
                    const Counts& size, RangeCollector& ranges) {
  constexpr const char* kCapacity =
      "ratio1 reuse attention trace capacity is too small";
  constexpr const char* kOverlap =
      "ratio1 reuse attention storage ranges overlap";
  require_capacity(trace->rotated_q_bf16, size.core.q_count, kCapacity);
  require_capacity(trace->candidates_bf16, size.candidate_values, kCapacity);
  require_capacity(trace->indices, size.core.slots, kCapacity);
  require_capacity(trace->attention_bf16, size.core.q_count, kCapacity);
  require_capacity(trace->inverse_bf16, size.core.q_count, kCapacity);
  ranges.add_observation(trace->rotated_q_bf16, size.core.q_count, kOverlap);
  ranges.add_observation(trace->candidates_bf16, size.candidate_values,
                         kOverlap);
  ranges.add_observation(trace->indices, size.core.slots, kOverlap);
  ranges.add_observation(trace->attention_bf16, size.core.q_count, kOverlap);
  ranges.add_observation(trace->inverse_bf16, size.core.q_count, kOverlap);
}

void register_storage(std::span<const std::uint16_t> input,
                      Ratio1ReuseSelection selection,
                      const Ratio1ReuseAttentionHistory& history,
                      const Ratio1ReuseAttentionParams& params,
                      const Ratio1ReuseAttentionWorkspace& work,
                      std::span<std::uint16_t> hidden_out,
                      std::span<std::uint16_t> current_kv_out,
                      const Ratio1ReuseAttentionTrace* trace,
                      const Counts& size, RangeCollector& ranges,
                      bool input_is_generated = false,
                      bool outputs_are_workspace = false) {
  constexpr const char* kWorkspace =
      "ratio1 reuse attention workspace capacity is too small";
  ranges.add_read(history.swa_bf16, kWorkspace);
  ranges.add_read(history.main_packed, kWorkspace);
  ranges.add_read(history.main_scales, kWorkspace);
  ranges.add_read(selection.selected, kWorkspace);
  detail::register_attention_core_storage(
      size.core, input_is_generated ? std::span<const std::uint16_t>{} : input,
      params.projection, params.output_projection, params.sink,
      core_workspace(work), hidden_out, current_kv_out, ranges,
      outputs_are_workspace, kWorkspace);
  if (input_is_generated) {
    ranges.add_write(input, size.core.d, kWorkspace);
  }

  if (trace != nullptr) {
    register_trace(trace, size, ranges);
  }
}

void contents(std::span<const std::uint16_t> input,
              Ratio1ReuseSelection selection,
              const Ratio1ReuseAttentionHistory& history,
              const Ratio1ReuseAttentionParams& params, const Counts& size,
              bool input_is_generated = false) {
  std::int32_t previous = -1;
  for (const std::int32_t slot : selection.selected) {
    if (slot < 0 ||
        static_cast<std::size_t>(slot) >= size.core.compressed_rows) {
      throw std::invalid_argument(
          "ratio1 reuse attention selection slot is outside the visible rows");
    }
    if (slot <= previous) {
      throw std::invalid_argument(
          "ratio1 reuse attention selection slots must be strictly ascending");
    }
    previous = slot;
  }
  if (!input_is_generated) {
    detail::require_finite_bf16(
        input, "ratio1 reuse attention requires finite input BF16");
  }
  detail::require_finite_bf16(
      history.swa_bf16,
      "ratio1 reuse attention requires finite local history");
  detail::validate_attention_core_contents(
      params.projection, params.output_projection, params.sink);

  const std::size_t stride = size.core.main_scale_stride;
  for (const std::int32_t slot : selection.selected) {
    const auto codes = history.main_scales.subspan(
        static_cast<std::size_t>(slot) * stride, stride);
    for (const std::uint8_t code : codes) {
      if (code == 0 || code >= kPositiveScaleLimit) {
        throw std::invalid_argument(
            "ratio1 reuse attention selected main KV scales must be strictly "
            "positive E4M3FN");
      }
    }
  }
}

void commit(const Ratio1ReuseAttentionWorkspace& work,
            std::span<std::uint16_t> hidden_out,
            std::span<std::uint16_t> current_kv_out,
            const Ratio1ReuseAttentionTrace* trace, const Counts& size) {
  std::copy_n(work.hidden_bf16.begin(), size.core.d, hidden_out.begin());
  std::copy_n(work.current_kv_bf16.begin(), size.core.head_dim,
              current_kv_out.begin());
  if (trace == nullptr) {
    return;
  }
  std::copy_n(work.rotated_q_bf16.begin(), size.core.q_count,
              trace->rotated_q_bf16.begin());
  std::copy_n(work.candidates_bf16.begin(), size.candidate_values,
              trace->candidates_bf16.begin());
  std::copy_n(work.indices.begin(), size.core.slots,
              trace->indices.begin());
  std::copy_n(work.attention_bf16.begin(), size.core.q_count,
              trace->attention_bf16.begin());
  std::copy_n(work.inverse_bf16.begin(), size.core.q_count,
              trace->inverse_bf16.begin());
}

void run_uncommitted(std::span<const std::uint16_t> input,
                     std::uint32_t position, Ratio1ReuseSelection selection,
                     const Ratio1ReuseAttentionHistory& history,
                     const Ratio1ReuseAttentionParams& params,
                     const Ratio1ReuseAttentionWorkspace& work,
                     const Counts& size, unsigned max_precision) {
  const AttentionCoreCounts& core = size.core;
  const AttentionCoreWorkspace workspace = core_workspace(work);

  detail::run_projection_stage(input, position, params.projection, workspace,
                               {}, core, max_precision);
  detail::run_consume_stage(
      core, work.rotated_q_bf16.first(core.q_count), history.swa_bf16,
      {history.main_packed, {}, size.rows},
      {history.main_scales, {}, size.rows}, false, selection.selected,
      position, params.sink, params.output_projection, workspace,
      work.hidden_bf16.first(core.d), max_precision);
}

}  // namespace

namespace detail {

void check_ratio1_reuse_attention_range(std::uintptr_t begin,
                                        std::size_t count,
                                        std::size_t element_bytes) {
  if (element_bytes == 0) {
    throw std::invalid_argument(
        "ratio1 reuse attention element size must be positive");
  }
  const std::size_t bytes = checked_product(
      count, element_bytes,
      "ratio1 reuse attention address range overflows size_t");
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
    throw std::invalid_argument(
        "ratio1 reuse attention address range overflows uintptr_t");
  }
}

void evaluate_ratio1_reuse_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const Ratio1ReuseAttentionTrace* trace, Ratio1ReuseAttentionShape shape,
    unsigned max_precision) {
  const Ratio1ReuseAttentionTrace snapshot =
      trace != nullptr ? *trace : Ratio1ReuseAttentionTrace{};
  const Ratio1ReuseAttentionTrace* observation =
      trace != nullptr ? &snapshot : nullptr;

  const Counts size = counts(shape, position, max_precision);
  metadata(input_bf16, position, selection, history, params, size);

  RangeCollector ranges;
  register_storage(input_bf16, selection, history, params, work, hidden_out,
                   current_kv_out, observation, size, ranges);
  contents(input_bf16, selection, history, params, size);

  run_uncommitted(input_bf16, position, selection, history, params, work, size,
                  max_precision);
  commit(work, hidden_out, current_kv_out, observation, size);
}

void preflight_ratio1_reuse_attention_metadata(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    const Ratio1ReuseAttentionTrace* trace, Ratio1ReuseAttentionShape shape,
    unsigned max_precision, RangeCollector& ranges,
    bool input_is_generated, bool outputs_are_workspace) {
  const Counts size = counts(shape, position, max_precision);
  metadata(input_bf16, position, selection, history, params, size);
  register_storage(input_bf16, selection, history, params, work, hidden_out,
                   current_kv_out, trace, size, ranges, input_is_generated,
                   outputs_are_workspace);
}

void validate_ratio1_reuse_attention_contents(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionShape shape,
    unsigned max_precision, bool input_is_generated) {
  const Counts size = counts(shape, position, max_precision);
  contents(input_bf16, selection, history, params, size, input_is_generated);
}

void run_ratio1_reuse_attention_uncommitted(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    Ratio1ReuseAttentionShape shape, unsigned max_precision) {
  const Counts size = counts(shape, position, max_precision);
  run_uncommitted(input_bf16, position, selection, history, params, work, size,
                  max_precision);
}

void trace_ratio1_reuse_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    Ratio1ReuseAttentionTrace trace, Ratio1ReuseAttentionShape shape,
    unsigned max_precision) {
  evaluate_ratio1_reuse_attention(
      input_bf16, position, history, selection, params, work, hidden_out,
      current_kv_out, &trace, shape, max_precision);
}

}  // namespace detail

void ratio1_reuse_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out) {
  detail::evaluate_ratio1_reuse_attention(
      input_bf16, position, history, selection, params, work, hidden_out,
      current_kv_out);
}

}  // namespace df::attn
