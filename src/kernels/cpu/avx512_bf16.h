#pragma once

#include <cstddef>
#include <cstdint>

// Bit-exact AVX-512F BF16xBF16->FP32 matvec and FP32->BF16 RNE kernels (D0067).
namespace df::kernels::cpu {

// Computes row_begin..row_end of input[k] * weights[n, k] into out_fp32[row].
// Returns row_end when all tiles remain finite, or the first failing tile's row
// index so the caller can fall back to scalar for exact exception semantics.
std::size_t bf16_matvec_fp32_rows_avx512(
    const std::uint16_t* input_bf16,
    const std::uint16_t* weights_bf16,
    std::size_t row_begin,
    std::size_t row_end,
    std::size_t k,
    std::uint32_t* out_fp32) noexcept;

void fp32_to_bf16_avx512(
    const std::uint32_t* in_fp32,
    std::size_t count,
    std::uint16_t* out_bf16) noexcept;

}  // namespace df::kernels::cpu
