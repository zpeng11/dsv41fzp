#pragma once

#include <cstddef>
#include <cstdint>

// Bit-exact AVX-512F and hardware scalar FP32 kernels for mHC and RMSNorm (D0067).
namespace df::kernels::cpu {

bool fp32_sum_squares_bf16_hw(
    const std::uint16_t* values_bf16,
    std::size_t count,
    std::uint32_t& out_bits) noexcept;

std::size_t bf16_fp32_matvec_fp32_rows_avx512(
    const std::uint16_t* input_bf16,
    const std::uint32_t* weights_fp32,
    std::size_t row_begin,
    std::size_t row_end,
    std::size_t k,
    std::uint32_t* out_fp32) noexcept;

std::size_t mhc_pre_avx512(
    const std::uint16_t* residual_bf16,
    std::size_t d,
    const std::uint32_t* pre_fp32,
    std::uint32_t* collapsed_fp32) noexcept;

std::size_t mhc_post_avx512(
    const std::uint16_t* x_bf16,
    const std::uint16_t* residual_bf16,
    std::size_t d,
    const std::uint32_t* post_fp32,
    const std::uint32_t* comb_fp32,
    std::uint32_t* expanded_fp32,
    std::uint32_t* mixed_fp32,
    std::uint32_t* merged_fp32) noexcept;

std::size_t mhc_rms_norm_scale_avx512(
    const std::uint16_t* x_bf16,
    const std::uint16_t* weight_bf16,
    std::size_t d,
    std::uint32_t inverse_fp32,
    std::uint32_t* normalized_fp32,
    std::uint32_t* weighted_fp32) noexcept;

}  // namespace df::kernels::cpu
