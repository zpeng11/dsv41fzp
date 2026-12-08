#include "df/core/bf16_grouped_linear.h"

#include "bf16_grouped_linear_detail.h"
#include "../kernels/cpu/avx512_bf16.h"
#include "../quant/detail.h"
#include "../quant/row_parallel.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace df::core {
namespace {

using Trace = detail::Bf16GroupedLinearTrace;

void require_finite(std::span<const std::uint16_t> values) {
  for (const std::uint16_t value : values) {
    if ((value & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("BF16 grouped linear requires finite input and weights");
    }
  }
}

bool finite_fp32(std::uint32_t value) noexcept {
  return (value & 0x7FFFFFFFu) < 0x7F800000u;
}

void evaluate(std::span<const std::uint16_t> input,
              Bf16GroupedMatrix matrix, Bf16GroupedLinearWorkspace work,
              std::span<std::uint16_t> out, const Trace* trace,
              bool parameters_bound) {
  const std::size_t output_count = matrix.g * matrix.n;
  assert(matrix.g != 0 && matrix.n != 0 && matrix.k != 0);
  assert(input.size() == matrix.g * matrix.k &&
         matrix.weight_bf16.size() == output_count * matrix.k);
  assert(work.accumulator_bits.size() >= output_count && out.size() >= output_count);
  assert(trace == nullptr || trace->accumulator_bits.size() >= output_count);
  require_finite(input);
  if (!parameters_bound) {
    require_finite(matrix.weight_bf16);
  }

  const auto accumulators = work.accumulator_bits.first(output_count);
  auto scalar_row = [&](std::size_t output_index) {
    const std::size_t group = output_index / matrix.n;
    const std::size_t input_offset = group * matrix.k;
    const std::size_t weight_offset = output_index * matrix.k;
    std::uint32_t accumulator = 0;
    for (std::size_t column = 0; column < matrix.k; ++column) {
      const std::uint32_t product = df::quant::detail::multiply_finite(
          static_cast<std::uint32_t>(input[input_offset + column]) << 16,
          static_cast<std::uint32_t>(
              matrix.weight_bf16[weight_offset + column])
              << 16);
      if (!finite_fp32(product)) {
        throw std::invalid_argument("nonfinite BF16 grouped linear product");
      }
      accumulator =
          df::quant::detail::add_fp32(accumulator, product);
      if (!finite_fp32(accumulator)) {
        throw std::invalid_argument("nonfinite BF16 grouped linear accumulator");
      }
    }
    accumulators[output_index] = accumulator;
  };

  const bool use_simd = trace == nullptr && df::quant::detail::avx512_simd_enabled();
  if (use_simd) {
    df::quant::detail::project_row_ranges(
        output_count, 16, "DF_PROJECTION_ROW_PARALLEL",
        [&](df::platform::ParallelRange range) {
          std::size_t pos = range.begin;
          while (pos < range.end) {
            const std::size_t group = pos / matrix.n;
            const std::size_t group_end = std::min(range.end, (group + 1) * matrix.n);
            const std::size_t local_count = group_end - pos;
            const std::size_t fail = df::kernels::cpu::bf16_matvec_fp32_rows_avx512(
                input.data() + group * matrix.k,
                matrix.weight_bf16.data() + pos * matrix.k,
                0, local_count, matrix.k, accumulators.data() + pos);
            const std::size_t fail_end = std::min(fail + 16, local_count);
            for (std::size_t r = fail; r < fail_end; ++r) {
              scalar_row(pos + r);
            }
            pos = group_end;
          }
        });
    df::kernels::cpu::fp32_to_bf16_avx512(accumulators.data(), output_count, out.data());
  } else {
    df::quant::detail::project_rows(output_count, "DF_PROJECTION_ROW_PARALLEL", scalar_row);
    for (std::size_t index = 0; index < output_count; ++index) {
      out[index] = df::quant::detail::bf16_rne(accumulators[index]);
    }
  }
  if (trace != nullptr) {
    std::copy(accumulators.begin(), accumulators.end(),
              trace->accumulator_bits.begin());
  }
}

}  // namespace

namespace detail {

void trace_bf16_grouped_linear(std::span<const std::uint16_t> input,
                               Bf16GroupedMatrix matrix,
                               Bf16GroupedLinearWorkspace work,
                               std::span<std::uint16_t> out,
                               Bf16GroupedLinearTrace trace) {
  evaluate(input, matrix, work, out, &trace, false);
}

// P0077 construction-bound seam: the matrix was validated once at construction,
// so this narrow entry skips the full weight rescan. It shares the ordinary core,
// keeps the per-step input check and every generated product/accumulator failure
// check, and writes out only after all accumulations succeed; shapes and
// capacities are debug preconditions.
void run_bf16_grouped_linear(std::span<const std::uint16_t> input,
                             Bf16GroupedMatrix matrix,
                             Bf16GroupedLinearWorkspace work,
                             std::span<std::uint16_t> out) {
  evaluate(input, matrix, work, out, nullptr, true);
}

}  // namespace detail

void bf16_grouped_linear(std::span<const std::uint16_t> input,
                         Bf16GroupedMatrix matrix,
                         Bf16GroupedLinearWorkspace work,
                         std::span<std::uint16_t> out) {
  evaluate(input, matrix, work, out, nullptr, false);
}

}  // namespace df::core
