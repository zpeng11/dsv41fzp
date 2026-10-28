#include "df/core/rope.h"

#include "../quant/detail.h"
#include "rope_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

// P0040 ordinary and observed entries share preflight, numerical work and commit.
// Only the rotated tails use caller scratch; formal outputs remain untouched
// until every numerical operation, including the shared KV branch, has succeeded.
namespace df::core {
namespace {

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr unsigned kMaximumPrecision = 12288;
using ReadBytes = std::span<const std::byte>;
using WriteBytes = std::span<std::byte>;

std::size_t checked_product(std::size_t a, std::size_t b) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::invalid_argument("RoPE count overflows size_t");
  }
  return a * b;
}

template <class T>
void check_span(std::span<T> values) {
  detail::check_rope_range(reinterpret_cast<std::uintptr_t>(values.data()), values.size(), sizeof(T));
}

void require_capacity(std::size_t have, std::size_t need) {
  if (have < need) {
    throw std::invalid_argument("RoPE output, workspace or trace capacity is too small");
  }
}

void require_finite(std::uint32_t bits) {
  if ((bits & 0x7FFFFFFFu) >= kInf) {
    throw std::invalid_argument("RoPE arithmetic produced a nonfinite FP32 value");
  }
}

std::uint32_t multiply(std::uint32_t left, std::uint32_t right) {
  const auto result = df::quant::detail::multiply_finite(left, right);
  require_finite(result);
  return result;
}

std::uint32_t add(std::uint32_t left, std::uint32_t right) {
  const auto result = df::quant::detail::add_fp32(left, right);
  require_finite(result);
  return result;
}

struct RotatedPair {
  std::uint32_t real, imaginary;
};

RotatedPair rotate_pair(std::uint32_t a, std::uint32_t b, std::uint32_t cosine,
                        std::uint32_t sine) {
  const auto ac = multiply(a, cosine);
  const auto bt = multiply(b, sine);
  const auto at = multiply(a, sine);
  const auto bc = multiply(b, cosine);
  return {add(ac, bt ^ kSign), add(at, bc)};
}

void separate(ReadBytes left, ReadBytes right) {
  df::quant::detail::require_disjoint(left, left.size(), right, right.size());
}

void validate(std::uint32_t position, RopeProfile profile,
              std::span<const std::uint16_t> input, std::span<const std::uint16_t> kv,
              RopeWorkspace work, std::span<std::uint16_t> out,
              std::span<std::uint16_t> kv_out, const detail::RopeTrace* trace,
              bool inverse, std::size_t heads, std::size_t head_dim,
              unsigned max_precision) {
  if (position >= kRopeContext ||
      (profile != RopeProfile::kBase && profile != RopeProfile::kYarn)) {
    throw std::invalid_argument("RoPE position or profile is outside the fixed model domain");
  }
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument("RoPE certification budget must be between 1 and 12288");
  }
  if (heads == 0 || head_dim < kRopeDim) {
    throw std::invalid_argument("RoPE heads or head width is invalid");
  }
  const std::size_t q_count = checked_product(heads, head_dim);
  const std::size_t tails = checked_product(heads + (inverse ? 0 : 1), kRopeDim);
  if (input.size() != q_count || kv.size() != (inverse ? 0 : head_dim)) {
    throw std::invalid_argument("RoPE requires the complete model Q and shared KV layout");
  }
  require_capacity(out.size(), q_count);
  require_capacity(kv_out.size(), inverse ? 0 : head_dim);
  require_capacity(work.rotated_bits.size(), tails);
  check_span(input);
  check_span(kv);
  check_span(work.rotated_bits);
  check_span(out);
  check_span(kv_out);

  std::array<WriteBytes, 7> fulls{}, prefixes{};
  std::size_t count = 0;
  fulls[count] = std::as_writable_bytes(out);
  prefixes[count++] = std::as_writable_bytes(out.first(q_count));
  if (!inverse) {
    fulls[count] = std::as_writable_bytes(kv_out);
    prefixes[count++] = std::as_writable_bytes(kv_out.first(head_dim));
  }
  if (trace != nullptr) {
    const std::array stages{trace->frequency_bits, trace->phase_bits, trace->cos_bits,
                            trace->sin_bits, trace->rotated_bits};
    for (std::size_t index = 0; index < stages.size(); ++index) {
      const auto stage = stages[index];
      const auto length = index == stages.size() - 1 ? tails : kRopePairs;
      require_capacity(stage.size(), length);
      check_span(stage);
      fulls[count] = std::as_writable_bytes(stage);
      prefixes[count++] = std::as_writable_bytes(stage.first(length));
    }
  }

  const std::array reads{std::as_bytes(input), std::as_bytes(kv)};
  std::array<std::size_t, 7> write_bytes{};
  for (std::size_t i = 0; i < count; ++i) {
    write_bytes[i] = prefixes[i].size();
  }
  detail::check_rope_storage(reads, std::as_writable_bytes(work.rotated_bits),
                             tails * sizeof(std::uint32_t),
                             std::span(fulls).first(count), std::span(write_bytes).first(count));
  for (const auto values : {input, kv}) {
    for (const auto bits : values) {
      if ((bits & 0x7F80u) == 0x7F80u) {
        throw std::invalid_argument("RoPE input contains nonfinite BF16 values");
      }
    }
  }
}

void rotate(std::span<const std::uint16_t> input, std::size_t heads, std::size_t head_dim,
            const detail::RopeFactors& rotation, bool inverse, std::span<std::uint32_t> scratch) {
  for (std::size_t head = 0; head < heads; ++head) {
    const auto start = head * head_dim + head_dim - kRopeDim;
    for (std::size_t pair = 0; pair < kRopePairs; ++pair) {
      const auto index = start + pair * 2;
      const auto a = static_cast<std::uint32_t>(input[index]) << 16;
      const auto b = static_cast<std::uint32_t>(input[index + 1]) << 16;
      const auto t = rotation.sine[pair] ^ (inverse ? kSign : 0u);
      const auto result = rotate_pair(a, b, rotation.cosine[pair], t);
      scratch[head * kRopeDim + pair * 2] = result.real;
      scratch[head * kRopeDim + pair * 2 + 1] = result.imaginary;
    }
  }
}

void commit(std::span<const std::uint16_t> input, std::size_t heads, std::size_t head_dim,
            std::span<const std::uint32_t> scratch, std::span<std::uint16_t> out) {
  for (std::size_t head = 0; head < heads; ++head) {
    const auto start = head * head_dim;
    const auto prefix = head_dim - kRopeDim;
    std::copy_n(input.begin() + start, prefix, out.begin() + start);
    for (std::size_t channel = 0; channel < kRopeDim; ++channel) {
      out[start + prefix + channel] = df::quant::detail::bf16_rne(scratch[head * kRopeDim + channel]);
    }
  }
}

void evaluate(std::uint32_t position, RopeProfile profile,
              std::span<const std::uint16_t> input, std::span<const std::uint16_t> kv,
              RopeWorkspace work, std::span<std::uint16_t> out,
              std::span<std::uint16_t> kv_out, const detail::RopeTrace* trace,
              bool inverse, std::size_t heads, std::size_t head_dim,
              unsigned max_precision) {
  validate(position, profile, input, kv, work, out, kv_out, trace, inverse, heads,
           head_dim, max_precision);
  const auto rotation = detail::make_rope_factors(position, profile, max_precision);
  const auto q_tail = heads * kRopeDim;
  rotate(input, heads, head_dim, rotation, inverse, work.rotated_bits.first(q_tail));
  if (!inverse) {
    rotate(kv, 1, head_dim, rotation, false, work.rotated_bits.subspan(q_tail, kRopeDim));
  }
  commit(input, heads, head_dim, work.rotated_bits.first(q_tail), out);
  if (!inverse) {
    commit(kv, 1, head_dim, work.rotated_bits.subspan(q_tail, kRopeDim), kv_out);
  }
  if (trace != nullptr) {
    std::copy(rotation.frequency.begin(), rotation.frequency.end(), trace->frequency_bits.begin());
    std::copy(rotation.phase.begin(), rotation.phase.end(), trace->phase_bits.begin());
    std::copy(rotation.cosine.begin(), rotation.cosine.end(), trace->cos_bits.begin());
    std::copy(rotation.sine.begin(), rotation.sine.end(), trace->sin_bits.begin());
    std::copy_n(work.rotated_bits.begin(), q_tail + (inverse ? 0 : kRopeDim),
                trace->rotated_bits.begin());
  }
}

}  // namespace

namespace detail {

void check_rope_range(std::uintptr_t begin, std::size_t count, std::size_t element_bytes) {
  if (element_bytes == 0 || count > std::numeric_limits<std::size_t>::max() / element_bytes) {
    throw std::invalid_argument("RoPE span byte count overflows");
  }
  const auto bytes = count * element_bytes;
  if (bytes != 0 && (begin == 0 || bytes > std::numeric_limits<std::uintptr_t>::max() - begin)) {
    throw std::invalid_argument("RoPE span address range is invalid");
  }
}

RopeFactors make_rope_factors(std::uint32_t position, RopeProfile profile,
                              unsigned max_precision) {
  if (position >= kRopeContext ||
      (profile != RopeProfile::kBase && profile != RopeProfile::kYarn)) {
    throw std::invalid_argument("RoPE position or profile is outside the fixed model domain");
  }
  if (max_precision == 0 || max_precision > kMaximumPrecision) {
    throw std::invalid_argument("RoPE certification budget must be between 1 and 12288");
  }
  RopeFactors result;
  result.frequency = rope_frequencies(profile);
  const auto encoded_position = df::quant::detail::binary_to_fp32(0, position, 0);
  for (std::size_t pair = 0; pair < kRopePairs; ++pair) {
    result.phase[pair] = multiply(encoded_position, result.frequency[pair]);
    const auto rotation = rope_sincos(result.phase[pair], max_precision);
    result.cosine[pair] = rotation.cos_bits;
    result.sine[pair] = rotation.sin_bits;
  }
  return result;
}

void rotate_rope_row(std::span<const std::uint16_t> input,
                     const RopeFactors& factors,
                     std::span<std::uint32_t> rotated_bits,
                     std::span<std::uint16_t> out) {
  if (input.size() < kRopeDim) {
    throw std::invalid_argument("RoPE row is shorter than the rotary width");
  }
  require_capacity(rotated_bits.size(), kRopeDim);
  require_capacity(out.size(), input.size());
  for (const auto bits : input) {
    if ((bits & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("RoPE input contains nonfinite BF16 values");
    }
  }
  const auto scratch = rotated_bits.first(kRopeDim);
  rotate(input, 1, input.size(), factors, false, scratch);
  commit(input, 1, input.size(), scratch, out);
}

void check_rope_storage(std::span<const std::span<const std::byte>> reads,
                        std::span<std::byte> workspace, std::size_t workspace_write_bytes,
                        std::span<const std::span<std::byte>> outputs,
                        std::span<const std::size_t> output_write_bytes) {
  if (outputs.size() != output_write_bytes.size() || workspace_write_bytes > workspace.size()) {
    throw std::invalid_argument("RoPE storage write-prefix metadata is invalid");
  }
  check_span(workspace);
  for (const auto read : reads) {
    check_span(read);
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    check_span(outputs[i]);
    require_capacity(outputs[i].size(), output_write_bytes[i]);
  }
  const auto scratch = workspace.first(workspace_write_bytes);
  const auto tail = workspace.subspan(workspace_write_bytes);
  for (const auto read : reads) {
    separate(scratch, read);
  }
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    const auto prefix = outputs[i].first(output_write_bytes[i]);
    separate(scratch, outputs[i]);
    separate(tail, prefix);
    for (const auto read : reads) {
      separate(prefix, read);
    }
    for (std::size_t j = 0; j < i; ++j) {
      separate(outputs[i], outputs[j]);
    }
  }
}

void trace_rope_qkv(std::uint32_t position, RopeProfile profile,
                    std::span<const std::uint16_t> q, std::span<const std::uint16_t> kv,
                    RopeWorkspace work, std::span<std::uint16_t> q_out,
                    std::span<std::uint16_t> kv_out, RopeTrace trace, unsigned max_precision) {
  evaluate(position, profile, q, kv, work, q_out, kv_out, &trace, false, kRopeHeads,
           kRopeHeadDim, max_precision);
}

void trace_rope_attention_inverse(std::uint32_t position, RopeProfile profile,
                                  std::span<const std::uint16_t> input, RopeWorkspace work,
                                  std::span<std::uint16_t> out, RopeTrace trace,
                                  unsigned max_precision) {
  evaluate(position, profile, input, {}, work, out, {}, &trace, true, kRopeHeads,
           kRopeHeadDim, max_precision);
}

void evaluate_rope_qkv(std::uint32_t position, RopeProfile profile,
                       std::span<const std::uint16_t> q, std::span<const std::uint16_t> kv,
                       RopeWorkspace work, std::span<std::uint16_t> q_out,
                       std::span<std::uint16_t> kv_out, std::size_t heads,
                       std::size_t head_dim, unsigned max_precision) {
  evaluate(position, profile, q, kv, work, q_out, kv_out, nullptr, false, heads,
           head_dim, max_precision);
}

void evaluate_rope_attention_inverse(std::uint32_t position, RopeProfile profile,
                                     std::span<const std::uint16_t> input,
                                     RopeWorkspace work, std::span<std::uint16_t> out,
                                     std::size_t heads, std::size_t head_dim,
                                     unsigned max_precision) {
  evaluate(position, profile, input, {}, work, out, {}, nullptr, true, heads,
           head_dim, max_precision);
}

}  // namespace detail

void rope_qkv(std::uint32_t position, RopeProfile profile,
              std::span<const std::uint16_t> q, std::span<const std::uint16_t> kv,
              RopeWorkspace work, std::span<std::uint16_t> q_out,
              std::span<std::uint16_t> kv_out) {
  evaluate(position, profile, q, kv, work, q_out, kv_out, nullptr, false, kRopeHeads,
           kRopeHeadDim, kMaximumPrecision);
}

void rope_attention_inverse(std::uint32_t position, RopeProfile profile,
                            std::span<const std::uint16_t> input, RopeWorkspace work,
                            std::span<std::uint16_t> out) {
  evaluate(position, profile, input, {}, work, out, {}, nullptr, true, kRopeHeads,
           kRopeHeadDim, kMaximumPrecision);
}

}  // namespace df::core
