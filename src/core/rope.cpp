#include "df/core/rope.h"

#include "../quant/detail.h"
#include "../quant/row_parallel.h"
#include "rope_detail.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

// P0040 ordinary and observed entries share the numerical work and the output
// writes. Only the rotated tails use caller scratch; formal outputs remain
// untouched until every numerical operation, including the shared KV branch, has
// succeeded.
namespace df::core {
namespace {

constexpr std::uint32_t kSign = 0x80000000u;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr unsigned kMaximumPrecision = 12288;

void require_finite_bf16(std::span<const std::uint16_t> values) {
  for (const auto bits : values) {
    if ((bits & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("RoPE input contains nonfinite BF16 values");
    }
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
  const std::size_t q_tail = heads * kRopeDim;
  const std::size_t tails = q_tail + (inverse ? 0 : kRopeDim);
  assert(heads != 0 && head_dim >= kRopeDim);
  assert(input.size() == heads * head_dim && kv.size() == (inverse ? 0 : head_dim));
  assert(out.size() >= input.size() && kv_out.size() >= kv.size() &&
         work.rotated_bits.size() >= tails);
  assert(trace == nullptr ||
         (trace->frequency_bits.size() >= kRopePairs && trace->phase_bits.size() >= kRopePairs &&
          trace->cos_bits.size() >= kRopePairs && trace->sin_bits.size() >= kRopePairs &&
          trace->rotated_bits.size() >= tails));
  require_finite_bf16(input);
  require_finite_bf16(kv);
  const auto rotation = detail::make_rope_factors(position, profile, max_precision);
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
    std::copy_n(work.rotated_bits.begin(), tails, trace->rotated_bits.begin());
  }
}

}  // namespace

namespace detail {

RopeFactors make_rope_factors(std::uint32_t position, RopeProfile profile,
                              unsigned max_precision) {
  assert(position < kRopeContext);
  assert(profile == RopeProfile::kBase || profile == RopeProfile::kYarn);
  assert(max_precision != 0 && max_precision <= kMaximumPrecision);
  struct CachedFactors {
    bool valid = false;
    std::uint32_t position = 0;
    unsigned max_precision = 0;
    RopeFactors factors{};
  };
  thread_local std::array<CachedFactors, 2> cache{};
  const bool use_cache = df::quant::detail::avx512_simd_enabled();
  const std::size_t slot = profile == RopeProfile::kBase ? 0 : 1;
  if (use_cache && cache[slot].valid && cache[slot].position == position &&
      cache[slot].max_precision == max_precision) {
    return cache[slot].factors;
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
  if (use_cache) {
    cache[slot] = {true, position, max_precision, result};
  }
  return result;
}

void rotate_rope_row(std::span<const std::uint16_t> input,
                     const RopeFactors& factors,
                     std::span<std::uint32_t> rotated_bits,
                     std::span<std::uint16_t> out) {
  assert(input.size() >= kRopeDim && rotated_bits.size() >= kRopeDim &&
         out.size() >= input.size());
  require_finite_bf16(input);
  const auto scratch = rotated_bits.first(kRopeDim);
  rotate(input, 1, input.size(), factors, false, scratch);
  commit(input, 1, input.size(), scratch, out);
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
