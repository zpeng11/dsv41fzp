#include "df/quant/fp8_linear.h"

#include "../kernels/cpu/avx512_quant.h"
#include "df/quant/act_quant.h"
#include "fp8_linear_detail.h"
#include "row_parallel.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace df::quant {
namespace {

constexpr std::size_t kGroup = 32;

using Bytes = std::span<std::byte>;
using ConstBytes = std::span<const std::byte>;

std::size_t checked_product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("FP8 linear element or byte count overflows size_t");
  }
  return left * right;
}

std::size_t matrix_weight_bytes(const detail::Fp8LinearCounts& counts) {
  return checked_product(counts.n, counts.k);
}

std::size_t matrix_scale_bytes(const detail::Fp8LinearCounts& counts) {
  return checked_product(counts.n / kGroup, counts.groups);
}

void check_matrix_lengths(Fp8Matrix matrix, const detail::Fp8LinearCounts& counts) {
  if (matrix.w_codes.size() != matrix_weight_bytes(counts) ||
      matrix.scale_b.size() != matrix_scale_bytes(counts)) {
    throw std::invalid_argument("FP8 matrix payload lengths do not match their shape");
  }
}

template <class T>
void check_span(std::span<T> values) {
  detail::check_fp8_linear_range(reinterpret_cast<std::uintptr_t>(values.data()),
                                 values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("nonempty FP8 linear span is null");
  }
}

// Every full span, including unused work tails and complete out/trace ranges,
// has its byte count and address range validated before any byte is viewed.
void check_ranges(std::span<const std::uint16_t> input, Fp8Matrix matrix,
                  Fp8LinearWorkspace work, std::span<std::uint16_t> out,
                  const detail::Fp8LinearTrace* trace) {
  check_span(input);
  check_span(matrix.w_codes);
  check_span(matrix.scale_b);
  check_span(work.input_codes);
  check_span(work.input_scales);
  check_span(out);
  if (trace != nullptr) {
    check_span(trace->input_codes);
    check_span(trace->input_scales);
  }
}

void check_capacity(std::span<const std::uint16_t> input, Fp8LinearWorkspace work,
                    std::span<std::uint16_t> out, const detail::Fp8LinearTrace* trace,
                    const detail::Fp8LinearCounts& counts) {
  if (input.size() != counts.k) {
    throw std::invalid_argument("FP8 linear input length does not match K");
  }
  if (work.input_codes.size() < counts.k || work.input_scales.size() < counts.groups ||
      out.size() < counts.n) {
    throw std::invalid_argument("FP8 linear workspace or output capacity is too small");
  }
  if (trace != nullptr &&
      (trace->input_codes.size() < counts.k || trace->input_scales.size() < counts.groups)) {
    throw std::invalid_argument("FP8 linear trace capacity is too small");
  }
}

// The complete out and observation spans are reserved, not just their prefixes.
void check_storage(std::span<const std::uint16_t> input, Fp8Matrix matrix,
                   Fp8LinearWorkspace work, std::span<std::uint16_t> out,
                   const detail::Fp8LinearTrace* trace,
                   const detail::Fp8LinearCounts& counts) {
  const std::array<ConstBytes, 3> reads{std::as_bytes(input), std::as_bytes(matrix.w_codes),
                                        std::as_bytes(matrix.scale_b)};
  const Bytes work_codes = std::as_writable_bytes(work.input_codes.first(counts.k));
  const Bytes work_scales = std::as_writable_bytes(work.input_scales.first(counts.groups));
  const Bytes out_prefix = std::as_writable_bytes(out.first(counts.n));
  const Bytes out_full = std::as_writable_bytes(out);
  Bytes trace_codes{};
  Bytes trace_scales{};
  if (trace != nullptr) {
    trace_codes = std::as_writable_bytes(trace->input_codes.first(counts.k));
    trace_scales = std::as_writable_bytes(trace->input_scales.first(counts.groups));
  }

  const std::array<Bytes, 5> writes{work_codes, work_scales, out_prefix, trace_codes,
                                    trace_scales};
  for (std::size_t i = 0; i < writes.size(); ++i) {
    if (writes[i].empty()) {
      continue;
    }
    for (const ConstBytes read : reads) {
      detail::require_disjoint(writes[i], writes[i].size(), read, read.size());
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (!writes[j].empty()) {
        detail::require_disjoint(writes[j], writes[j].size(), writes[i], writes[i].size());
      }
    }
  }

  for (const Bytes write : {work_codes, work_scales}) {
    detail::require_disjoint(write, write.size(), out_full, out_full.size());
    if (trace != nullptr) {
      detail::require_disjoint(write, write.size(),
                               std::as_writable_bytes(trace->input_codes),
                               trace->input_codes.size());
      detail::require_disjoint(write, write.size(),
                               std::as_writable_bytes(trace->input_scales),
                               trace->input_scales.size());
    }
  }
  if (trace != nullptr) {
    detail::require_disjoint(std::as_writable_bytes(trace->input_codes),
                             trace->input_codes.size(),
                             std::as_writable_bytes(trace->input_scales),
                             trace->input_scales.size());
    detail::require_disjoint(out_full, out_full.size(),
                             std::as_writable_bytes(trace->input_codes),
                             trace->input_codes.size());
    detail::require_disjoint(out_full, out_full.size(),
                             std::as_writable_bytes(trace->input_scales),
                             trace->input_scales.size());
  }
}

void check_input_contents(std::span<const std::uint16_t> input) {
  for (const std::uint16_t code : input) {
    if ((code & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("nonfinite BF16 FP8 linear input is not accepted");
    }
  }
}

void check_matrix_contents(Fp8Matrix matrix) {
  for (const std::uint8_t code : matrix.w_codes) {
    if ((code & 0x7Fu) == 0x7Fu) {
      throw std::invalid_argument("NaN FP8 matrix weight codes are not accepted");
    }
  }
  for (const std::uint8_t code : matrix.scale_b) {
    if (code == 0xFFu) {
      throw std::invalid_argument("NaN FP8 matrix scale codes are not accepted");
    }
  }
}

// One preflight, one activation quantization, then an unchecked row core; the
// first formal output write starts only after every potentially failing step.
// P0077 construction-bound seam: a bound caller has already validated the shape,
// storage separation and the complete matrix payload, so that path skips those
// static rescans while keeping the per-step input check, act_quant and every
// generated product/accumulator failure; shapes are debug preconditions.
void evaluate(std::span<const std::uint16_t> input, Fp8Matrix matrix, Fp8LinearWorkspace work,
              std::span<std::uint16_t> out, const detail::Fp8LinearTrace* trace,
              bool parameters_bound) {
  const detail::Fp8LinearCounts counts =
      parameters_bound
          ? detail::Fp8LinearCounts{matrix.n, matrix.k, matrix.k / kGroup}
          : detail::check_fp8_linear_counts(matrix.n, matrix.k);
  if (parameters_bound) {
    assert(matrix.n != 0 && matrix.k != 0 && matrix.n % kGroup == 0 &&
           matrix.k % kGroup == 0);
    assert(matrix.w_codes.size() == matrix.n * matrix.k);
    assert(matrix.scale_b.size() == (matrix.n / kGroup) * counts.groups);
    assert(input.size() == counts.k);
    assert(work.input_codes.size() >= counts.k &&
           work.input_scales.size() >= counts.groups && out.size() >= counts.n);
    assert(trace == nullptr ||
           (trace->input_codes.size() >= counts.k &&
            trace->input_scales.size() >= counts.groups));
  } else {
    check_matrix_lengths(matrix, counts);
    check_capacity(input, work, out, trace, counts);
    check_ranges(input, matrix, work, out, trace);
    check_storage(input, matrix, work, out, trace, counts);
  }
  check_input_contents(input);
  if (!parameters_bound) {
    check_matrix_contents(matrix);
  }

  const auto input_codes = work.input_codes.first(counts.k);
  const auto input_scales = work.input_scales.first(counts.groups);
  act_quant(input, input_codes, input_scales);

  if (trace == nullptr && detail::avx512_simd_enabled()) {
    detail::project_row_ranges(
        counts.n, 16, "DF_PROJECTION_ROW_PARALLEL", [&](df::platform::ParallelRange range) {
          df::kernels::cpu::fp8_linear_rows_avx512(
              input_codes, input_scales, matrix.w_codes.data(), matrix.scale_b.data(),
              range.begin, range.end, counts.k, out.data());
        });
  } else {
    const std::size_t scale_stride = counts.groups;
    detail::project_rows(counts.n, "DF_PROJECTION_ROW_PARALLEL", [&](std::size_t row) {
      const std::uint32_t bits = detail::fp8_grouped_dot_core(
          input_codes, matrix.w_codes.subspan(row * counts.k, counts.k), input_scales,
          matrix.scale_b.subspan((row / kGroup) * scale_stride, scale_stride));
      out[row] = detail::bf16_rne(bits);
    });
  }
  if (trace != nullptr) {
    std::copy(input_codes.begin(), input_codes.end(), trace->input_codes.begin());
    std::copy(input_scales.begin(), input_scales.end(), trace->input_scales.begin());
  }
}

}  // namespace

namespace detail {

Fp8LinearCounts check_fp8_linear_counts(std::size_t n, std::size_t k) {
  if (n == 0 || k == 0 || n % kGroup != 0 || k % kGroup != 0) {
    throw std::invalid_argument("FP8 linear N and K must be positive multiples of 32");
  }
  const std::size_t groups = k / kGroup;
  (void)checked_product(n, k);
  (void)checked_product(n / kGroup, groups);
  (void)checked_product(k, sizeof(std::uint16_t));
  (void)checked_product(n, sizeof(std::uint16_t));
  return {n, k, groups};
}

void check_fp8_linear_range(std::uintptr_t address, std::size_t count, std::size_t width) {
  if (width == 0) {
    throw std::invalid_argument("FP8 linear element width must be nonzero");
  }
  const std::size_t bytes = checked_product(count, width);
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - address) {
    throw std::invalid_argument("FP8 linear address range overflows uintptr_t");
  }
}

void validate_fp8_matrix(Fp8Matrix matrix) {
  const Fp8LinearCounts counts = check_fp8_linear_counts(matrix.n, matrix.k);
  check_matrix_lengths(matrix, counts);
  check_span(matrix.w_codes);
  check_span(matrix.scale_b);
}

void validate_fp8_matrix_contents(Fp8Matrix matrix) {
  check_matrix_contents(matrix);
}

Fp8LinearCounts validate_fp8_linear_parameters(std::span<const std::uint16_t> input,
                                               Fp8Matrix matrix, Fp8LinearWorkspace work,
                                               std::span<std::uint16_t> out) {
  const Fp8LinearCounts counts = check_fp8_linear_counts(matrix.n, matrix.k);
  check_matrix_lengths(matrix, counts);
  check_capacity(input, work, out, nullptr, counts);
  check_ranges(input, matrix, work, out, nullptr);
  check_storage(input, matrix, work, out, nullptr, counts);
  return counts;
}

void validate_fp8_linear_contents(std::span<const std::uint16_t> input, Fp8Matrix matrix) {
  check_input_contents(input);
  check_matrix_contents(matrix);
}

void trace_fp8_linear(std::span<const std::uint16_t> input, Fp8Matrix matrix,
                      Fp8LinearWorkspace work, std::span<std::uint16_t> out,
                      Fp8LinearTrace trace) {
  evaluate(input, matrix, work, out, &trace, false);
}

// P0077 construction-bound seam: the caller validated the matrix shape, storage
// separation and complete payload once at construction. This narrow entry skips
// those rescans but keeps the per-step input check, act_quant and every generated
// product/accumulator failure; lengths and capacities are debug preconditions.
void run_fp8_linear(std::span<const std::uint16_t> input, Fp8Matrix matrix,
                    Fp8LinearWorkspace work, std::span<std::uint16_t> out) {
  evaluate(input, matrix, work, out, nullptr, true);
}

}  // namespace detail

void fp8_linear(std::span<const std::uint16_t> input, Fp8Matrix matrix,
                Fp8LinearWorkspace work, std::span<std::uint16_t> out) {
  evaluate(input, matrix, work, out, nullptr, false);
}

}  // namespace df::quant
