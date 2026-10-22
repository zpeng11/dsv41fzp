#include "df/attn/sparse_attention.h"

#include "sparse_attention_detail.h"
#include "../core/router_detail.h"
#include "../quant/detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace df::attn {
namespace {

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr std::uint32_t kMask = 0xFF800000u;
constexpr std::uint32_t kOne = 0x3F800000u;
using Work = SparseAttentionWorkspace;
using Trace = detail::SparseAttentionTrace;
using Field = std::span<std::uint32_t> Work::*;
constexpr std::array<Field, 10> kFields{
    &Work::score_bits, &Work::exp_bits, &Work::max_bits, &Work::rescale_bits,
    &Work::block_sum_bits, &Work::running_sum_bits, &Work::numerator_bits,
    &Work::normalized_bits, &Work::sink_exp_bits, &Work::normalizer_bits};

struct Counts {
  std::size_t output, kv, slots, blocks, slot_values, block_values, heads;
  std::array<std::size_t, 10> fields() const {
    return {slot_values, slot_values, block_values, block_values, block_values,
            block_values, output, output, heads, heads};
  }
};

struct Range {
  std::uintptr_t begin, end;
};

std::size_t product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("sparse attention count overflows size_t");
  }
  return left * right;
}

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

Counts counts(detail::Shape shape, std::size_t rows, std::size_t slots,
              unsigned max_precision) {
  if (shape.heads == 0 || shape.heads > kAttentionHeads ||
      shape.head_dim == 0 || shape.head_dim > kAttentionHeadDim ||
      shape.kv_row_limit > kAttentionKvRows || shape.slot_limit > kAttentionSlots ||
      rows > shape.kv_row_limit || slots > shape.slot_limit ||
      !finite(shape.scale_bits) || shape.scale_bits == 0 || (shape.scale_bits & kSign) != 0) {
    throw std::invalid_argument("sparse attention shape or capacity is outside its domain");
  }
  bool valid_precision = max_precision == 0;
  for (unsigned precision = 192; precision <= 12288; precision *= 2) {
    valid_precision = valid_precision || precision == max_precision;
  }
  if (!valid_precision) {
    throw std::invalid_argument("sparse attention precision must be zero or 192 doubled through 12288");
  }
  const std::size_t blocks = slots / kAttentionBlock + (slots % kAttentionBlock != 0);
  return {product(shape.heads, shape.head_dim), product(rows, shape.head_dim), slots,
          blocks, product(shape.heads, slots), product(shape.heads, blocks), shape.heads};
}

template <class T>
Range range(std::span<T> values) {
  const auto begin = reinterpret_cast<std::uintptr_t>(values.data());
  detail::check_sparse_attention_range(begin, values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("sparse attention nonempty span is null");
  }
  return {begin, begin + values.size() * sizeof(T)};
}

void disjoint(Range left, Range right) {
  if (left.begin != left.end && right.begin != right.end &&
      left.begin < right.end && right.begin < left.end) {
    throw std::invalid_argument("sparse attention storage ranges overlap");
  }
}

std::array<Range, 11> validate_work(Work work, const Counts& size, bool full) {
  const auto lengths = size.fields();
  std::array<Range, 11> result{};
  for (std::size_t i = 0; i < kFields.size(); ++i) {
    const auto values = work.*kFields[i];
    const Range complete = range(values);
    if (values.size() < lengths[i]) {
      throw std::invalid_argument("sparse attention workspace or trace capacity is too small");
    }
    result[i] = full ? complete : range(values.first(lengths[i]));
  }
  const Range weights = range(work.weight_bf16);
  if (work.weight_bf16.size() < size.slot_values) {
    throw std::invalid_argument("sparse attention weight capacity is too small");
  }
  result.back() = full ? weights : range(work.weight_bf16.first(size.slot_values));
  return result;
}

bool validate(std::span<const std::uint16_t> q, std::span<const std::uint16_t> kv,
              std::size_t rows, std::span<const std::int32_t> indices,
              std::span<const std::uint32_t> sink, Work work,
              std::span<std::uint16_t> out, const Trace* trace,
              detail::Shape shape, const Counts& size) {
  const std::array<Range, 4> reads{range(q), range(kv), range(indices), range(sink)};
  const Range output = range(out);
  if (q.size() != size.output || kv.size() != size.kv || sink.size() != shape.heads ||
      out.size() < size.output) {
    throw std::invalid_argument("sparse attention lengths do not match the declared layout");
  }
  const Range output_prefix = range(out.first(size.output));
  const auto writes = validate_work(work, size, false);
  std::array<Range, 11> observations{}, observation_prefixes{};
  if (trace != nullptr) {
    observations = validate_work(*trace, size, true);
    observation_prefixes = validate_work(*trace, size, false);
  }
  for (const auto read : reads) {
    disjoint(read, output_prefix);
    for (const auto write : writes) {
      disjoint(read, write);
    }
    if (trace != nullptr) {
      for (const auto prefix : observation_prefixes) {
        disjoint(read, prefix);
      }
    }
  }
  for (std::size_t i = 0; i < writes.size(); ++i) {
    disjoint(writes[i], output);
    for (std::size_t j = i + 1; j < writes.size(); ++j) {
      disjoint(writes[i], writes[j]);
    }
    if (trace != nullptr) {
      for (const auto observation : observations) {
        disjoint(writes[i], observation);
      }
    }
  }
  if (trace != nullptr) {
    for (std::size_t i = 0; i < observations.size(); ++i) {
      disjoint(output, observations[i]);
      for (std::size_t j = i + 1; j < observations.size(); ++j) {
        disjoint(observations[i], observations[j]);
      }
    }
  }

  bool selected = false;
  for (const auto index : indices) {
    if (index < -1 || (index >= 0 && static_cast<std::size_t>(index) >= rows)) {
      throw std::invalid_argument("sparse attention index must be -1 or a declared KV row");
    }
    selected = selected || index != -1;
  }
  for (const auto bits : q) {
    if ((bits & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("sparse attention Q must be finite BF16");
    }
  }
  for (const auto bits : sink) {
    require_finite(bits);
  }
  for (const auto index : indices) {
    if (index == -1) {
      continue;
    }
    const std::size_t offset = static_cast<std::size_t>(index) * shape.head_dim;
    for (std::size_t channel = 0; channel < shape.head_dim; ++channel) {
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

void commit(Work work, std::span<std::uint16_t> out, const Trace* trace, const Counts& size) {
  for (std::size_t index = 0; index < size.output; ++index) {
    out[index] = df::quant::detail::bf16_rne(work.normalized_bits[index]);
  }
  if (trace != nullptr) {
    const auto lengths = size.fields();
    for (std::size_t i = 0; i < kFields.size(); ++i) {
      std::copy_n((work.*kFields[i]).begin(), lengths[i], ((*trace).*kFields[i]).begin());
    }
    std::copy_n(work.weight_bf16.begin(), size.slot_values, trace->weight_bf16.begin());
  }
}

}  // namespace

namespace detail {

void check_sparse_attention_range(std::uintptr_t begin, std::size_t count,
                                  std::size_t element_bytes) {
  if (element_bytes == 0) {
    throw std::invalid_argument("sparse attention element size must be positive");
  }
  const std::size_t bytes = product(count, element_bytes);
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
    throw std::invalid_argument("sparse attention address range overflows uintptr_t");
  }
}

void evaluate_sparse_attention(std::span<const std::uint16_t> q,
                               std::span<const std::uint16_t> kv, std::size_t kv_rows,
                               std::span<const std::int32_t> indices,
                               std::span<const std::uint32_t> sink,
                               SparseAttentionWorkspace work, std::span<std::uint16_t> out,
                               const SparseAttentionTrace* trace, Shape shape,
                               unsigned max_precision) {
  const Trace observation = trace != nullptr ? *trace : Trace{};
  const Trace* observer = trace != nullptr ? &observation : nullptr;
  const Counts size = counts(shape, kv_rows, indices.size(), max_precision);
  const bool selected = validate(q, kv, kv_rows, indices, sink, work, out, observer, shape, size);
  initialize(work, size);
  if (selected) {
    compute(q, kv, indices, sink, work, shape, size, max_precision);
  }
  commit(work, out, observer, size);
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
