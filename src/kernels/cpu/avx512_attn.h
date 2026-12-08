#pragma once

#include <cstddef>
#include <cstdint>

// Bit-exact AVX-512F microkernels for sparse attention and indexer (D0067).
namespace df::kernels::cpu {

bool sparse_attn_qk_rows_avx512(
    const std::uint16_t* q_head_bf16,
    const std::uint16_t* kv_bf16,
    const std::int32_t* row_indices,
    std::size_t count,
    std::size_t head_dim,
    std::uint32_t scale_fp32,
    std::uint32_t* scores_fp32) noexcept;

bool sparse_attn_pv_block_avx512(
    std::size_t head_dim,
    std::uint32_t rho_fp32,
    const std::uint16_t* weight_bf16,
    const std::int32_t* indices,
    std::size_t slot_begin,
    std::size_t block_slots,
    std::size_t total_slots,
    const std::uint16_t* kv_bf16,
    std::uint32_t* numerator_fp32) noexcept;

bool fp32_div_scalar_avx512(
    const std::uint32_t* numerator_fp32,
    std::size_t count,
    std::uint32_t denominator_fp32,
    std::uint32_t* out_fp32) noexcept;

bool indexer_score_row_avx512(
    const std::uint16_t* q_bf16,
    const std::uint16_t* k_bf16,
    const std::uint16_t* weights_bf16,
    std::size_t heads,
    std::size_t head_dim,
    std::uint16_t& score_out) noexcept;

}  // namespace df::kernels::cpu
