#include "df/quant/shared_expert.h"

#include "../kernels/cpu/avx512_quant.h"
#include "df/quant/act_quant.h"
#include "df/quant/compute.h"
#include "df/quant/swiglu.h"
#include "detail.h"
#include "fp8_linear_detail.h"
#include "row_parallel.h"

#include <array>
#include <cassert>
#include <limits>
#include <stdexcept>

namespace df::quant {
namespace {

constexpr std::size_t kGroup = 32;

std::size_t checked_product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("shared expert element or byte count overflows size_t");
  }
  return left * right;
}

std::size_t checked_bytes(std::size_t count, std::size_t width) {
  return checked_product(count, width);
}

void check_capacity(std::span<const std::uint16_t> input, SharedExpertMatrix w1,
                    SharedExpertMatrix w2, SharedExpertMatrix w3, SharedExpertWorkspace work,
                    std::span<std::uint16_t> out, const detail::SwigluTrace* trace,
                    const detail::SharedExpertCounts& counts) {
  const std::size_t d = input.size();
  const std::size_t h = w1.n;
  if (w1.w_codes.size() != counts.w1_weight_bytes ||
      w1.scale_b.size() != counts.w1_scale_bytes ||
      w2.w_codes.size() != counts.w2_weight_bytes ||
      w2.scale_b.size() != counts.w2_scale_bytes ||
      w3.w_codes.size() != counts.w3_weight_bytes ||
      w3.scale_b.size() != counts.w3_scale_bytes) {
    throw std::invalid_argument("shared expert matrix payload lengths do not match their shapes");
  }
  if (work.input_codes.size() < d || work.input_scales.size() < counts.input_groups ||
      work.gate.size() < h || work.up.size() < h || work.hidden.size() < h ||
      work.hidden_codes.size() < h || work.hidden_scales.size() < counts.hidden_groups ||
      out.size() < w2.n) {
    throw std::invalid_argument("shared expert workspace or output capacity is smaller than the result");
  }
  if (trace != nullptr &&
      (trace->gate_bits.size() != h || trace->up_bits.size() != h ||
       trace->silu_bits.size() != h || trace->gated_bits.size() != h ||
       trace->weighted_bits.size() != h)) {
    throw std::invalid_argument("shared expert trace spans do not match H");
  }
}

void check_storage(std::span<const std::uint16_t> input, SharedExpertMatrix w1,
                   SharedExpertMatrix w2, SharedExpertMatrix w3, SharedExpertWorkspace work,
                   std::span<std::uint16_t> out, const detail::SwigluTrace* trace,
                   const detail::SharedExpertCounts& counts) {
  const std::size_t d = input.size();
  const std::size_t h = w1.n;
  const std::array reads{std::as_bytes(input), std::as_bytes(w1.w_codes),
                         std::as_bytes(w1.scale_b), std::as_bytes(w2.w_codes),
                         std::as_bytes(w2.scale_b), std::as_bytes(w3.w_codes),
                         std::as_bytes(w3.scale_b)};
  std::array<std::span<std::byte>, 12> writes{};
  writes[0] = std::as_writable_bytes(work.input_codes.first(d));
  writes[1] = std::as_writable_bytes(work.input_scales.first(counts.input_groups));
  writes[2] = std::as_writable_bytes(work.gate.first(h));
  writes[3] = std::as_writable_bytes(work.up.first(h));
  writes[4] = std::as_writable_bytes(work.hidden.first(h));
  writes[5] = std::as_writable_bytes(work.hidden_codes.first(h));
  writes[6] = std::as_writable_bytes(work.hidden_scales.first(counts.hidden_groups));
  if (trace != nullptr) {
    writes[7] = std::as_writable_bytes(trace->gate_bits);
    writes[8] = std::as_writable_bytes(trace->up_bits);
    writes[9] = std::as_writable_bytes(trace->silu_bits);
    writes[10] = std::as_writable_bytes(trace->gated_bits);
    writes[11] = std::as_writable_bytes(trace->weighted_bits);
  }
  detail::check_expert_storage(reads, writes, std::as_writable_bytes(out),
                               checked_bytes(w2.n, sizeof(std::uint16_t)));
}

// Preflight all external payloads, including W2, before any numerical stage writes.
void check_contents(std::span<const std::uint16_t> input, SharedExpertMatrix w1,
                    SharedExpertMatrix w2, SharedExpertMatrix w3, bool parameters_bound) {
  for (const std::uint16_t code : input) {
    if ((code & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("nonfinite BF16 shared expert input is not accepted");
    }
  }
  if (parameters_bound) {
    return;
  }
  for (const auto codes : {w1.w_codes, w2.w_codes, w3.w_codes}) {
    for (const std::uint8_t code : codes) {
      if ((code & 0x7Fu) == 0x7Fu) {
        throw std::invalid_argument("NaN shared expert FP8 weight codes are not accepted");
      }
    }
  }
  for (const auto scales : {w1.scale_b, w2.scale_b, w3.scale_b}) {
    for (const std::uint8_t code : scales) {
      if (code == 0xFFu) {
        throw std::invalid_argument("NaN shared expert weight scale codes are not accepted");
      }
    }
  }
}

// Shape and capacity preconditions already established at construction; only the
// effective counts are derived.
detail::SharedExpertCounts bound_counts(std::span<const std::uint16_t> input,
                                        SharedExpertMatrix w1, SharedExpertMatrix w2,
                                        SharedExpertMatrix w3) noexcept {
  const std::size_t d = input.size();
  const std::size_t h = w1.n;
  assert(d != 0 && d % kGroup == 0 && h != 0 && h % kGroup == 0);
  assert(w1.k == d && w2.n == d && w2.k == h && w3.n == h && w3.k == d);
  return {d / kGroup,
          h / kGroup,
          w1.n * w1.k,
          (w1.n / kGroup) * (w1.k / kGroup),
          w2.n * w2.k,
          (w2.n / kGroup) * (w2.k / kGroup),
          w3.n * w3.k,
          (w3.n / kGroup) * (w3.k / kGroup)};
}

// Each output row keeps the public BF16 dot boundary and reuses its 32-row scale block.
void linear(std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales,
            SharedExpertMatrix matrix, std::span<std::uint16_t> out, bool allow_simd) {
  if (allow_simd && detail::avx512_simd_enabled()) {
    df::platform::parallel_for_domain(
        "DF_SHARED_EXPERT_PARALLEL", matrix.n, 16, [&](df::platform::ParallelRange range) {
          df::kernels::cpu::fp8_linear_rows_avx512(
              codes, scales, matrix.w_codes.data(), matrix.scale_b.data(),
              range.begin, range.end, matrix.k, out.data());
        });
    return;
  }
  const std::size_t scale_stride = matrix.k / kGroup;
  df::platform::parallel_for_domain("DF_SHARED_EXPERT_PARALLEL", matrix.n, 1,
                                    [&](df::platform::ParallelRange range) {
    for (std::size_t row = range.begin; row < range.end; ++row) {
      fp8_grouped_dot(codes, matrix.w_codes.subspan(row * matrix.k, matrix.k), scales,
                      matrix.scale_b.subspan((row / kGroup) * scale_stride, scale_stride),
                      out.subspan(row, 1));
    }
  });
}

// Construction-bound projection through the unchecked FP8 row core.
void linear_core(std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales,
                 SharedExpertMatrix matrix, std::span<std::uint16_t> out,
                 bool allow_simd) noexcept {
  if (allow_simd && detail::avx512_simd_enabled()) {
    df::platform::parallel_for_domain(
        "DF_SHARED_EXPERT_PARALLEL", matrix.n, 16, [&](df::platform::ParallelRange range) {
          df::kernels::cpu::fp8_linear_rows_avx512(
              codes, scales, matrix.w_codes.data(), matrix.scale_b.data(),
              range.begin, range.end, matrix.k, out.data());
        });
    return;
  }
  const std::size_t scale_stride = matrix.k / kGroup;
  df::platform::parallel_for_domain("DF_SHARED_EXPERT_PARALLEL", matrix.n, 1,
                                    [&](df::platform::ParallelRange range) {
    for (std::size_t row = range.begin; row < range.end; ++row) {
      const std::uint32_t bits = detail::fp8_grouped_dot_core(
          codes, matrix.w_codes.subspan(row * matrix.k, matrix.k), scales,
          matrix.scale_b.subspan((row / kGroup) * scale_stride, scale_stride));
      out[row] = detail::bf16_rne(bits);
    }
  });
}

void evaluate(std::span<const std::uint16_t> input, SharedExpertMatrix w1,
              SharedExpertMatrix w2, SharedExpertMatrix w3, SharedExpertWorkspace work,
              std::span<std::uint16_t> out, const detail::SwigluTrace* trace,
              bool parameters_bound) {
  const detail::SharedExpertCounts counts =
      parameters_bound
          ? bound_counts(input, w1, w2, w3)
          : detail::check_shared_expert_counts(input.size(), w1.n, w1.k, w2.n, w2.k, w3.n,
                                               w3.k, out.size(), trace != nullptr);
  if (!parameters_bound) {
    check_capacity(input, w1, w2, w3, work, out, trace, counts);
    check_storage(input, w1, w2, w3, work, out, trace, counts);
  } else {
    assert(work.input_codes.size() >= input.size() &&
           work.input_scales.size() >= counts.input_groups && work.gate.size() >= w1.n &&
           work.up.size() >= w1.n && work.hidden.size() >= w1.n &&
           work.hidden_codes.size() >= w1.n &&
           work.hidden_scales.size() >= counts.hidden_groups && out.size() >= w2.n);
  }
  check_contents(input, w1, w2, w3, parameters_bound);

  const auto input_codes = work.input_codes.first(input.size());
  const auto input_scales = work.input_scales.first(counts.input_groups);
  const auto gate = work.gate.first(w1.n);
  const auto up = work.up.first(w1.n);
  const auto hidden = work.hidden.first(w1.n);
  const auto hidden_codes = work.hidden_codes.first(w1.n);
  const auto hidden_scales = work.hidden_scales.first(counts.hidden_groups);
  const bool allow_simd = trace == nullptr;
  const auto project = [parameters_bound, allow_simd](std::span<const std::uint8_t> codes,
                                                      std::span<const std::uint8_t> scales,
                                                      SharedExpertMatrix matrix,
                                                      std::span<std::uint16_t> target) {
    if (parameters_bound) {
      linear_core(codes, scales, matrix, target, allow_simd);
    } else {
      linear(codes, scales, matrix, target, allow_simd);
    }
  };
  act_quant(input, input_codes, input_scales);
  project(input_codes, input_scales, w1, gate);
  project(input_codes, input_scales, w3, up);
  if (trace == nullptr) {
    swiglu(gate, up, hidden);
  } else {
    detail::trace_swiglu(gate, up, hidden, *trace);
  }
  act_quant(hidden, hidden_codes, hidden_scales);
  project(hidden_codes, hidden_scales, w2, out.first(w2.n));
}

}  // namespace

namespace detail {

SharedExpertCounts check_shared_expert_counts(std::size_t input_count, std::size_t w1_n,
                                             std::size_t w1_k, std::size_t w2_n,
                                             std::size_t w2_k, std::size_t w3_n,
                                             std::size_t w3_k, std::size_t out_count, bool traced) {
  if (input_count == 0 || w1_n == 0 || w1_k == 0 || w2_n == 0 || w2_k == 0 || w3_n == 0 ||
      w3_k == 0 || input_count % kGroup != 0 || w1_n % kGroup != 0 ||
      w1_k % kGroup != 0 || w2_n % kGroup != 0 || w2_k % kGroup != 0 ||
      w3_n % kGroup != 0 || w3_k % kGroup != 0) {
    throw std::invalid_argument("shared expert dimensions must be positive multiples of 32");
  }
  if (w1_k != input_count || w3_n != w1_n || w3_k != input_count || w2_n != input_count ||
      w2_k != w1_n) {
    throw std::invalid_argument("expected W1/W3 H-by-D and W2 D-by-H");
  }

  const SharedExpertCounts counts{input_count / kGroup,
                                  w1_n / kGroup,
                                  checked_product(w1_n, w1_k),
                                  checked_product(w1_n / kGroup, w1_k / kGroup),
                                  checked_product(w2_n, w2_k),
                                  checked_product(w2_n / kGroup, w2_k / kGroup),
                                  checked_product(w3_n, w3_k),
                                  checked_product(w3_n / kGroup, w3_k / kGroup)};
  checked_bytes(input_count, sizeof(std::uint16_t));
  checked_bytes(w1_n, sizeof(std::uint16_t));
  checked_bytes(out_count, sizeof(std::uint16_t));
  checked_bytes(input_count, sizeof(std::uint8_t));
  checked_bytes(counts.input_groups, sizeof(std::uint8_t));
  checked_bytes(w1_n, sizeof(std::uint8_t));
  checked_bytes(counts.hidden_groups, sizeof(std::uint8_t));
  if (traced) {
    checked_bytes(w1_n, sizeof(std::uint32_t));
  }
  return counts;
}

SharedExpertCounts validate_shared_expert_parameters(std::span<const std::uint16_t> input,
                                                     SharedExpertMatrix w1, SharedExpertMatrix w2,
                                                     SharedExpertMatrix w3,
                                                     SharedExpertWorkspace work,
                                                     std::span<std::uint16_t> out) {
  const SharedExpertCounts counts = check_shared_expert_counts(
      input.size(), w1.n, w1.k, w2.n, w2.k, w3.n, w3.k, out.size(), false);
  check_capacity(input, w1, w2, w3, work, out, nullptr, counts);
  return counts;
}

void validate_shared_expert_contents(std::span<const std::uint16_t> input, SharedExpertMatrix w1,
                                     SharedExpertMatrix w2, SharedExpertMatrix w3) {
  check_contents(input, w1, w2, w3, false);
}

void trace_shared_expert(std::span<const std::uint16_t> input, SharedExpertMatrix w1,
                         SharedExpertMatrix w2, SharedExpertMatrix w3, SharedExpertWorkspace work,
                         std::span<std::uint16_t> out, const SwigluTrace& trace) {
  const SwigluTrace snapshot = trace;
  evaluate(input, w1, w2, w3, work, out, &snapshot, false);
}

void run_shared_expert(std::span<const std::uint16_t> input, SharedExpertMatrix w1,
                       SharedExpertMatrix w2, SharedExpertMatrix w3,
                       SharedExpertWorkspace work, std::span<std::uint16_t> out) {
  evaluate(input, w1, w2, w3, work, out, nullptr, true);
}

}  // namespace detail

void shared_expert(std::span<const std::uint16_t> input, SharedExpertMatrix w1,
                   SharedExpertMatrix w2, SharedExpertMatrix w3, SharedExpertWorkspace work,
                   std::span<std::uint16_t> out) {
  evaluate(input, w1, w2, w3, work, out, nullptr, false);
}

}  // namespace df::quant
