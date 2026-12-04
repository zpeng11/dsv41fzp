#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

// Bit-exact AVX-512F 16-row microkernels matching docs/QUANT.md section 5 (D0066 / P0090).
// Callers must verify DF_CPU_SIMD and CPUID support before invoking these entries.
namespace df::kernels::cpu {

void fp4_linear_rows_avx512(
    std::span<const std::uint8_t> a_codes,
    std::span<const std::uint8_t> scale_a,
    const std::uint8_t* w_packed,
    const std::uint8_t* scale_b,
    std::size_t row_begin,
    std::size_t row_end,
    std::size_t k,
    std::uint16_t* out) noexcept;

void fp8_linear_rows_avx512(
    std::span<const std::uint8_t> a_codes,
    std::span<const std::uint8_t> scale_a,
    const std::uint8_t* w_codes,
    const std::uint8_t* scale_b,
    std::size_t row_begin,
    std::size_t row_end,
    std::size_t k,
    std::uint16_t* out) noexcept;

}  // namespace df::kernels::cpu
