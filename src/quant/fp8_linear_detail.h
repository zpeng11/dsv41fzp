#pragma once

#include "df/quant/fp8_linear.h"

#include "detail.h"

#include <cstddef>
#include <cstdint>
#include <span>

// Private matrix-entry preflight and same-core observation (P0038).
// Parent cores can validate any number of matrices before a union write phase:
// the matrix helpers inspect metadata and payload contents separately and never
// write. The row core is unchecked and must only run after full preflight.
namespace df::quant::detail {

struct Fp8LinearCounts {
  std::size_t n;
  std::size_t k;
  std::size_t groups;
};

// Positive N and K multiples of 32, plus every element and byte count used by
// the matrix entry, without inspecting any pointer or payload byte.
Fp8LinearCounts check_fp8_linear_counts(std::size_t n, std::size_t k);

// Element/byte count and address-range arithmetic. Count and width zero rules
// match the other private range checks; no memory is touched.
void check_fp8_linear_range(std::uintptr_t address, std::size_t count, std::size_t width);

// Descriptor metadata and payload lengths only; no payload byte is read.
void validate_fp8_matrix(Fp8Matrix matrix);

// Payload contents only: NaN weight codes and NaN scale codes.
void validate_fp8_matrix_contents(Fp8Matrix matrix);

// Public-entry metadata, capacities and storage separation; no content reads.
Fp8LinearCounts validate_fp8_linear_parameters(std::span<const std::uint16_t> input,
                                               Fp8Matrix matrix, Fp8LinearWorkspace work,
                                               std::span<std::uint16_t> out);

// All external content: finite BF16 input and the complete matrix payload.
void validate_fp8_linear_contents(std::span<const std::uint16_t> input, Fp8Matrix matrix);

struct Fp8LinearTrace {
  std::span<std::uint8_t> input_codes;
  std::span<std::uint8_t> input_scales;
};

// Same-core observation with capacities at least K and K/32; every rejection
// leaves out and both observation spans unchanged.
void trace_fp8_linear(std::span<const std::uint16_t> input, Fp8Matrix matrix,
                      Fp8LinearWorkspace work, std::span<std::uint16_t> out,
                      Fp8LinearTrace trace);

// P0077 construction-bound seam: the caller validated the matrix shape, storage
// separation and complete payload once at construction. This narrow entry skips
// those static rescans but keeps the per-step input check, act_quant and every
// generated product/accumulator failure; lengths and capacities are debug
// preconditions.
void run_fp8_linear(std::span<const std::uint16_t> input, Fp8Matrix matrix,
                    Fp8LinearWorkspace work, std::span<std::uint16_t> out);

// Unchecked block-scaled FP8 row core. Callers must validate lengths and
// contents first; the function has no failure path and no allocation.
std::uint32_t fp8_grouped_dot_core(std::span<const std::uint8_t> a_codes,
                                   std::span<const std::uint8_t> w_codes,
                                   std::span<const std::uint8_t> scale_a,
                                   std::span<const std::uint8_t> scale_b,
                                   const DotTrace* trace = nullptr) noexcept;

}  // namespace df::quant::detail
