#include "df/attn/sparse_attention.h"

#include "sparse_attention_detail.h"
#include "../core/router_detail.h"
#include "../core/router_fixed.h"
#include "../platform/cpu_thread_pool.h"
#include "../profile.h"
#include "../quant/detail.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace df::attn {
namespace {

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr std::uint32_t kMask = 0xFF800000u;
constexpr std::uint32_t kOne = 0x3F800000u;
using Work = SparseAttentionWorkspace;
using Field = std::span<std::uint32_t> Work::*;
constexpr std::array<Field, 10> kFields{
    &Work::score_bits, &Work::exp_bits, &Work::max_bits, &Work::rescale_bits,
    &Work::block_sum_bits, &Work::running_sum_bits, &Work::numerator_bits,
    &Work::normalized_bits, &Work::sink_exp_bits, &Work::normalizer_bits};

struct Counts {
  std::size_t output, slots, blocks, slot_values, block_values, heads;
  std::array<std::size_t, 10> fields() const {
    return {slot_values, slot_values, block_values, block_values, block_values,
            block_values, output, output, heads, heads};
  }
};

bool finite(std::uint32_t bits) noexcept {
  return (bits & 0x7FFFFFFFu) < kInf;
}

std::uint32_t require_finite(std::uint32_t bits) {
  if (!finite(bits)) {
    throw std::invalid_argument("sparse attention intermediate must be finite FP32");
  }
  return bits;
}

std::uint32_t add(std::uint32_t left, std::uint32_t right) {
  return require_finite(df::quant::detail::add_fp32(left, right));
}

std::uint32_t multiply(std::uint32_t left, std::uint32_t right) {
  return require_finite(df::quant::detail::multiply_finite(left, right));
}

std::int64_t order(std::uint32_t bits) noexcept {
  const auto magnitude = static_cast<std::int64_t>(bits & 0x7FFFFFFFu);
  return (bits & kSign) != 0 ? -magnitude : magnitude;
}

Counts counts(detail::Shape shape, std::size_t slots) {
  const std::size_t blocks = slots / kAttentionBlock + (slots % kAttentionBlock != 0);
  return {shape.heads * shape.head_dim, slots, blocks, shape.heads * slots,
          shape.heads * blocks, shape.heads};
}

[[maybe_unused]] bool holds(const Work& work, const Counts& size) {
  const auto lengths = size.fields();
  for (std::size_t i = 0; i < kFields.size(); ++i) {
    if ((work.*kFields[i]).size() < lengths[i]) {
      return false;
    }
  }
  return work.weight_bf16.size() >= size.slot_values;
}

// Q and the sink are consumed whole; KV rows are consumed only where selected.
bool check_contents(std::span<const std::uint16_t> q, std::span<const std::uint16_t> kv,
                    std::span<const std::int32_t> indices,
                    std::span<const std::uint32_t> sink, std::size_t head_dim,
                    bool parameters_bound) {
  for (const auto bits : q) {
    if ((bits & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("sparse attention Q must be finite BF16");
    }
  }
  if (!parameters_bound) {
    for (const auto bits : sink) {
      require_finite(bits);
    }
  }
  bool selected = false;
  for (const auto index : indices) {
    if (index == -1) {
      continue;
    }
    selected = true;
    const std::size_t offset = static_cast<std::size_t>(index) * head_dim;
    for (std::size_t channel = 0; channel < head_dim; ++channel) {
      if ((kv[offset + channel] & 0x7F80u) == 0x7F80u) {
        throw std::invalid_argument("sparse attention selected KV must be finite BF16");
      }
    }
  }
  return selected;
}

void initialize(Work work, const Counts& size) {
  const auto lengths = size.fields();
  for (std::size_t i = 0; i < kFields.size(); ++i) {
    std::fill_n((work.*kFields[i]).begin(), lengths[i], 0u);
  }
  std::fill_n(work.weight_bf16.begin(), size.slot_values, std::uint16_t{0});
  std::fill_n(work.score_bits.begin(), size.slot_values, kMask);
  std::fill_n(work.max_bits.begin(), size.block_values, detail::kInitialMaxBits);
  std::fill_n(work.rescale_bits.begin(), size.block_values, kOne);
}

void compute(std::span<const std::uint16_t> q, std::span<const std::uint16_t> kv,
             std::span<const std::int32_t> indices, std::span<const std::uint32_t> sink,
             Work work, detail::Shape shape, const Counts& size, unsigned budget) {
  std::array<std::uint32_t, kAttentionHeads> current_max{}, current_sum{};
  current_max.fill(detail::kInitialMaxBits);
  for (std::size_t block = 0; block < size.blocks; ++block) {
    const std::size_t begin = block * kAttentionBlock;
    const std::size_t end = std::min(begin + kAttentionBlock, size.slots);
    for (std::size_t head = 0; head < shape.heads; ++head) {
      const std::size_t q_base = head * shape.head_dim;
      const std::size_t slot_base = head * size.slots;
      const std::size_t history = head * size.blocks + block;
      std::uint32_t maximum = current_max[head];
      for (std::size_t slot = begin; slot < end; ++slot) {
        if (indices[slot] == -1) {
          continue;
        }
        const std::size_t row = static_cast<std::size_t>(indices[slot]) * shape.head_dim;
        std::uint32_t dot = 0;
        for (std::size_t channel = 0; channel < shape.head_dim; ++channel) {
          const std::uint32_t value = multiply(
              static_cast<std::uint32_t>(q[q_base + channel]) << 16,
              static_cast<std::uint32_t>(kv[row + channel]) << 16);
          dot = add(dot, value);
        }
        const std::uint32_t score = multiply(dot, shape.scale_bits);
        work.score_bits[slot_base + slot] = score;
        if (order(score) > order(maximum)) {
          maximum = score;
        }
      }
      const std::uint32_t rho = detail::attention_exp(add(current_max[head], maximum ^ kSign), budget);
      std::uint32_t sum = 0;
      for (std::size_t slot = begin; slot < begin + kAttentionBlock; ++slot) {
        std::uint32_t weight = 0;
        if (slot < size.slots && indices[slot] != -1) {
          weight = detail::attention_exp(add(work.score_bits[slot_base + slot], maximum ^ kSign), budget);
          work.exp_bits[slot_base + slot] = weight;
          work.weight_bf16[slot_base + slot] = df::quant::detail::bf16_rne(weight);
        }
        sum = add(sum, weight);
      }
      current_sum[head] = add(multiply(current_sum[head], rho), sum);
      for (std::size_t channel = 0; channel < shape.head_dim; ++channel) {
        const std::size_t output = q_base + channel;
        std::uint32_t acc = multiply(work.numerator_bits[output], rho);
        for (std::size_t slot = begin; slot < begin + kAttentionBlock; ++slot) {
          std::uint32_t weight = 0, value = 0;
          if (slot < size.slots && indices[slot] != -1) {
            weight = static_cast<std::uint32_t>(work.weight_bf16[slot_base + slot]) << 16;
            const std::size_t row = static_cast<std::size_t>(indices[slot]) * shape.head_dim;
            value = static_cast<std::uint32_t>(kv[row + channel]) << 16;
          }
          acc = add(acc, multiply(weight, value));
        }
        work.numerator_bits[output] = acc;
      }
      current_max[head] = maximum;
      work.max_bits[history] = maximum;
      work.rescale_bits[history] = rho;
      work.block_sum_bits[history] = sum;
      work.running_sum_bits[history] = current_sum[head];
    }
  }
  for (std::size_t head = 0; head < shape.heads; ++head) {
    work.sink_exp_bits[head] = detail::attention_exp(add(sink[head], current_max[head] ^ kSign), budget);
    const std::uint32_t denominator = add(current_sum[head], work.sink_exp_bits[head]);
    if (denominator == 0 || (denominator & kSign) != 0) {
      throw std::invalid_argument("sparse attention normalizer must be strictly positive");
    }
    work.normalizer_bits[head] = denominator;
    for (std::size_t channel = 0; channel < shape.head_dim; ++channel) {
      const std::size_t index = head * shape.head_dim + channel;
      work.normalized_bits[index] = require_finite(
          df::core::detail::divide_fp32(work.numerator_bits[index], denominator));
    }
  }
}

// Evaluates each independent head sequentially across blocks, then applies sink
// and normalization. Disjoint per-head workspace slices allow parallel dispatch.
void compute_parallel(std::span<const std::uint16_t> q, std::span<const std::uint16_t> kv,
             std::span<const std::int32_t> indices, std::span<const std::uint32_t> sink,
             Work work, detail::Shape shape, const Counts& size, unsigned budget) {
  df::platform::parallel_for_domain("DF_ATTENTION_PARALLEL", shape.heads, 1,
                                    [&](df::platform::ParallelRange range) {
    for (std::size_t head = range.begin; head < range.end; ++head) {
      const std::size_t q_base = head * shape.head_dim;
      const std::size_t slot_base = head * size.slots;
      std::uint32_t current_max = detail::kInitialMaxBits;
      std::uint32_t current_sum = 0;
      for (std::size_t block = 0; block < size.blocks; ++block) {
        const std::size_t begin = block * kAttentionBlock;
        const std::size_t end = std::min(begin + kAttentionBlock, size.slots);
        const std::size_t history = head * size.blocks + block;
        std::uint32_t maximum = current_max;
        for (std::size_t slot = begin; slot < end; ++slot) {
          if (indices[slot] == -1) {
            continue;
          }
          const std::size_t row = static_cast<std::size_t>(indices[slot]) * shape.head_dim;
          std::uint32_t dot = 0;
          for (std::size_t channel = 0; channel < shape.head_dim; ++channel) {
            const std::uint32_t value = multiply(
                static_cast<std::uint32_t>(q[q_base + channel]) << 16,
                static_cast<std::uint32_t>(kv[row + channel]) << 16);
            dot = add(dot, value);
          }
          const std::uint32_t score = multiply(dot, shape.scale_bits);
          work.score_bits[slot_base + slot] = score;
          if (order(score) > order(maximum)) {
            maximum = score;
          }
        }
        const std::uint32_t rho = detail::attention_exp(add(current_max, maximum ^ kSign), budget);
        std::uint32_t sum = 0;
        for (std::size_t slot = begin; slot < begin + kAttentionBlock; ++slot) {
          std::uint32_t weight = 0;
          if (slot < size.slots && indices[slot] != -1) {
            weight = detail::attention_exp(add(work.score_bits[slot_base + slot], maximum ^ kSign),
                                           budget);
            work.exp_bits[slot_base + slot] = weight;
            work.weight_bf16[slot_base + slot] = df::quant::detail::bf16_rne(weight);
          }
          sum = add(sum, weight);
        }
        current_sum = add(multiply(current_sum, rho), sum);
        for (std::size_t channel = 0; channel < shape.head_dim; ++channel) {
          const std::size_t output = q_base + channel;
          std::uint32_t acc = multiply(work.numerator_bits[output], rho);
          for (std::size_t slot = begin; slot < begin + kAttentionBlock; ++slot) {
            std::uint32_t weight = 0, value = 0;
            if (slot < size.slots && indices[slot] != -1) {
              weight = static_cast<std::uint32_t>(work.weight_bf16[slot_base + slot]) << 16;
              const std::size_t row = static_cast<std::size_t>(indices[slot]) * shape.head_dim;
              value = static_cast<std::uint32_t>(kv[row + channel]) << 16;
            }
            acc = add(acc, multiply(weight, value));
          }
          work.numerator_bits[output] = acc;
        }
        current_max = maximum;
        work.max_bits[history] = maximum;
        work.rescale_bits[history] = rho;
        work.block_sum_bits[history] = sum;
        work.running_sum_bits[history] = current_sum;
      }
      work.sink_exp_bits[head] =
          detail::attention_exp(add(sink[head], current_max ^ kSign), budget);
      const std::uint32_t denominator = add(current_sum, work.sink_exp_bits[head]);
      if (denominator == 0 || (denominator & kSign) != 0) {
        throw std::invalid_argument("sparse attention normalizer must be strictly positive");
      }
      work.normalizer_bits[head] = denominator;
      for (std::size_t channel = 0; channel < shape.head_dim; ++channel) {
        const std::size_t index = q_base + channel;
        work.normalized_bits[index] = require_finite(
            df::core::detail::divide_fp32(work.numerator_bits[index], denominator));
      }
    }
  });
}

}  // namespace

namespace detail {

// With a trace the observation spans serve as the workspace, so every stage
// lands there directly.
void evaluate_sparse_attention(std::span<const std::uint16_t> q,
                               std::span<const std::uint16_t> kv,
                               [[maybe_unused]] std::size_t kv_rows,
                               std::span<const std::int32_t> indices,
                               std::span<const std::uint32_t> sink,
                               SparseAttentionWorkspace work, std::span<std::uint16_t> out,
                               const SparseAttentionTrace* trace, Shape shape,
                               unsigned max_precision, bool parameters_bound) {
  profile::DetailScope scope(profile::Component::attention_sparse);
  const Work target = trace != nullptr ? *trace : work;
  const Counts size = counts(shape, indices.size());
  assert(shape.heads != 0 && shape.heads <= kAttentionHeads && shape.head_dim != 0 &&
         shape.head_dim <= kAttentionHeadDim && shape.kv_row_limit <= kAttentionKvRows &&
         shape.slot_limit <= kAttentionSlots && kv_rows <= shape.kv_row_limit &&
         indices.size() <= shape.slot_limit);
  assert(finite(shape.scale_bits) && shape.scale_bits != 0 && (shape.scale_bits & kSign) == 0);
  assert(max_precision == 0 || df::core::detail::fixed::valid_precision(max_precision));
  assert(q.size() == size.output && kv.size() == kv_rows * shape.head_dim &&
         sink.size() == shape.heads && out.size() >= size.output && holds(target, size));
  assert(std::all_of(indices.begin(), indices.end(), [kv_rows](std::int32_t index) {
    return index == -1 || (index >= 0 && static_cast<std::size_t>(index) < kv_rows);
  }));
  const bool selected =
      check_contents(q, kv, indices, sink, shape.head_dim, parameters_bound);
  initialize(target, size);
  if (selected) {
    if (df::platform::effective_workers("DF_ATTENTION_PARALLEL", shape.heads) > 1) {
      compute_parallel(q, kv, indices, sink, target, shape, size, max_precision);
    } else {
      compute(q, kv, indices, sink, target, shape, size, max_precision);
    }
  }
  for (std::size_t index = 0; index < size.output; ++index) {
    out[index] = df::quant::detail::bf16_rne(target.normalized_bits[index]);
  }
}

void trace_sparse_attention(std::span<const std::uint16_t> q,
                            std::span<const std::uint16_t> kv, std::size_t kv_rows,
                            std::span<const std::int32_t> indices,
                            std::span<const std::uint32_t> sink,
                            SparseAttentionWorkspace work, std::span<std::uint16_t> out,
                            SparseAttentionTrace trace, unsigned max_precision) {
  evaluate_sparse_attention(q, kv, kv_rows, indices, sink, work, out, &trace, kModelShape, max_precision);
}

}  // namespace detail

void sparse_attention(std::span<const std::uint16_t> q,
                      std::span<const std::uint16_t> kv, std::size_t kv_rows,
                      std::span<const std::int32_t> indices,
                      std::span<const std::uint32_t> sink,
                      SparseAttentionWorkspace work, std::span<std::uint16_t> out) {
  detail::evaluate_sparse_attention(q, kv, kv_rows, indices, sink, work, out, nullptr);
}

}  // namespace df::attn
