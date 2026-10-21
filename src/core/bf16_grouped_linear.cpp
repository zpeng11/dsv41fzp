#include "df/core/bf16_grouped_linear.h"

#include "bf16_grouped_linear_detail.h"
#include "../quant/detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace df::core {
namespace {

using ConstBytes = std::span<const std::byte>;
using MutableBytes = std::span<std::byte>;
using Counts = detail::Bf16GroupedCounts;
using Trace = detail::Bf16GroupedLinearTrace;

std::size_t checked_product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("BF16 grouped linear count overflows size_t");
  }
  return left * right;
}

template <class T>
void check_range(std::span<T> values) {
  detail::check_bf16_grouped_range(
      reinterpret_cast<std::uintptr_t>(values.data()), values.size(), sizeof(T));
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument("BF16 grouped linear nonempty span is null");
  }
}

void require_disjoint(ConstBytes left, MutableBytes right) {
  df::quant::detail::require_disjoint(left, left.size(), right, right.size());
}

void require_disjoint(MutableBytes left, MutableBytes right) {
  df::quant::detail::require_disjoint(left, left.size(), right, right.size());
}

void validate_metadata(std::span<const std::uint16_t> input,
                       Bf16GroupedMatrix matrix,
                       Bf16GroupedLinearWorkspace work,
                       std::span<std::uint16_t> out, const Trace* trace,
                       const Counts& counts) {
  check_range(input);
  check_range(matrix.weight_bf16);
  check_range(work.accumulator_bits);
  check_range(out);
  if (trace != nullptr) {
    check_range(trace->accumulator_bits);
  }

  if (input.size() != counts.input_count ||
      matrix.weight_bf16.size() != counts.weight_count) {
    throw std::invalid_argument("BF16 grouped linear payload lengths do not match shape");
  }
  if (work.accumulator_bits.size() < counts.output_count ||
      out.size() < counts.output_count ||
      (trace != nullptr &&
       trace->accumulator_bits.size() < counts.output_count)) {
    throw std::invalid_argument("BF16 grouped linear capacity is too small");
  }
}

void validate_storage(std::span<const std::uint16_t> input,
                      Bf16GroupedMatrix matrix,
                      Bf16GroupedLinearWorkspace work,
                      std::span<std::uint16_t> out, const Trace* trace,
                      const Counts& counts) {
  const std::array<ConstBytes, 2> reads{std::as_bytes(input),
                                        std::as_bytes(matrix.weight_bf16)};
  const MutableBytes accumulators = std::as_writable_bytes(
      work.accumulator_bits.first(counts.output_count));
  const MutableBytes out_prefix =
      std::as_writable_bytes(out.first(counts.output_count));
  const MutableBytes out_full = std::as_writable_bytes(out);
  MutableBytes trace_prefix{};
  MutableBytes trace_full{};
  if (trace != nullptr) {
    trace_prefix = std::as_writable_bytes(
        trace->accumulator_bits.first(counts.output_count));
    trace_full = std::as_writable_bytes(trace->accumulator_bits);
  }

  for (const auto read : reads) {
    require_disjoint(read, accumulators);
    require_disjoint(read, out_prefix);
    if (trace != nullptr) {
      require_disjoint(read, trace_prefix);
    }
  }
  require_disjoint(accumulators, out_full);
  if (trace != nullptr) {
    require_disjoint(accumulators, trace_full);
    require_disjoint(out_full, trace_full);
  }
}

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
              std::span<std::uint16_t> out, const Trace* trace) {
  const Counts counts =
      detail::check_bf16_grouped_counts(matrix.g, matrix.n, matrix.k);
  validate_metadata(input, matrix, work, out, trace, counts);
  validate_storage(input, matrix, work, out, trace, counts);
  require_finite(input);
  require_finite(matrix.weight_bf16);

  const auto accumulators = work.accumulator_bits.first(counts.output_count);
  for (std::size_t group = 0; group < matrix.g; ++group) {
    const std::size_t input_offset = group * matrix.k;
    for (std::size_t row = 0; row < matrix.n; ++row) {
      const std::size_t output_index = group * matrix.n + row;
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
    }
  }

  for (std::size_t index = 0; index < counts.output_count; ++index) {
    out[index] = df::quant::detail::bf16_rne(accumulators[index]);
  }
  if (trace != nullptr) {
    std::copy(accumulators.begin(), accumulators.end(),
              trace->accumulator_bits.begin());
  }
}

}  // namespace

namespace detail {

Bf16GroupedCounts check_bf16_grouped_counts(std::size_t g, std::size_t n,
                                             std::size_t k) {
  if (g == 0 || n == 0 || k == 0) {
    throw std::invalid_argument("BF16 grouped linear dimensions must be positive");
  }
  const std::size_t input_count = checked_product(g, k);
  const std::size_t output_count = checked_product(g, n);
  const std::size_t weight_count = checked_product(output_count, k);
  (void)checked_product(input_count, sizeof(std::uint16_t));
  (void)checked_product(weight_count, sizeof(std::uint16_t));
  (void)checked_product(output_count, sizeof(std::uint16_t));
  (void)checked_product(output_count, sizeof(std::uint32_t));
  return {input_count, weight_count, output_count};
}

void check_bf16_grouped_range(std::uintptr_t address, std::size_t count,
                              std::size_t element_size) {
  if (element_size == 0) {
    throw std::invalid_argument(
        "BF16 grouped linear element size must be nonzero");
  }
  const std::size_t bytes = checked_product(count, element_size);
  if (bytes > std::numeric_limits<std::uintptr_t>::max() - address) {
    throw std::invalid_argument(
        "BF16 grouped linear address range overflows uintptr_t");
  }
}

void trace_bf16_grouped_linear(std::span<const std::uint16_t> input,
                               Bf16GroupedMatrix matrix,
                               Bf16GroupedLinearWorkspace work,
                               std::span<std::uint16_t> out,
                               Bf16GroupedLinearTrace trace) {
  evaluate(input, matrix, work, out, &trace);
}

}  // namespace detail

void bf16_grouped_linear(std::span<const std::uint16_t> input,
                         Bf16GroupedMatrix matrix,
                         Bf16GroupedLinearWorkspace work,
                         std::span<std::uint16_t> out) {
  evaluate(input, matrix, work, out, nullptr);
}

}  // namespace df::core
