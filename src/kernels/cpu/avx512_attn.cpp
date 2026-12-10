#include "avx512_attn.h"
#include "avx512_common.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace df::kernels::cpu {
namespace {

using detail::all_finite_fp32;
using detail::bf16_rne_x16;
using detail::bf16_to_fp32_x16;
using detail::kPermOrder;
using detail::load_bf16_to_fp32_x16;
using detail::load_transposed_16x16;
using detail::MxcsrGuard;
using detail::store_unpermuted_fp32;
using detail::unpermute_16;
using detail::widen_bf16;

template <bool FullTile>
__m512 bf16_dot_16rows(
    const std::uint16_t* a_bf16,
    const std::uint8_t* const* row_ptrs,
    const std::uint16_t* const* row_u16,
    std::size_t rem,
    std::size_t head_dim) noexcept {
  const __m512i mask_hi = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
  __m512 dot = _mm512_setzero_ps();
  std::size_t ch = 0;
  for (; ch + 8 <= head_dim; ch += 8) {
    __m512i u[4];
    load_transposed_16x16<FullTile>(row_ptrs, ch * sizeof(std::uint16_t), rem, u);
    for (int q = 0; q < 4; ++q) {
      const __m512 kv0 = _mm512_castsi512_ps(_mm512_slli_epi32(u[q], 16));
      const __m512 q0 = _mm512_set1_ps(widen_bf16(a_bf16[ch + 2 * q]));
      dot = _mm512_add_ps(dot, _mm512_mul_ps(q0, kv0));

      const __m512 kv1 = _mm512_castsi512_ps(_mm512_and_si512(u[q], mask_hi));
      const __m512 q1 = _mm512_set1_ps(widen_bf16(a_bf16[ch + 2 * q + 1]));
      dot = _mm512_add_ps(dot, _mm512_mul_ps(q1, kv1));
    }
  }
  for (; ch < head_dim; ++ch) {
    float kv_arr[16];
    for (std::size_t p = 0; p < 16; ++p) {
      const std::size_t r = kPermOrder[p];
      kv_arr[p] = r < rem ? widen_bf16(row_u16[r][ch]) : 0.0f;
    }
    const __m512 q_vec = _mm512_set1_ps(widen_bf16(a_bf16[ch]));
    dot = _mm512_add_ps(dot, _mm512_mul_ps(q_vec, _mm512_loadu_ps(kv_arr)));
  }
  return dot;
}

}  // namespace

bool sparse_attn_qk_rows_avx512(
    const std::uint16_t* q_head_bf16,
    const std::uint16_t* kv_bf16,
    const std::int32_t* row_indices,
    std::size_t count,
    std::size_t head_dim,
    std::uint32_t scale_fp32,
    std::uint32_t* scores_fp32) noexcept {
  assert(count > 0 && count <= 16 && head_dim != 0);
  const MxcsrGuard mxcsr_guard;
  const std::uint8_t* ptrs[16];
  const std::uint16_t* u16_ptrs[16];
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint16_t* p = kv_bf16 + static_cast<std::size_t>(row_indices[i]) * head_dim;
    u16_ptrs[i] = p;
    ptrs[i] = reinterpret_cast<const std::uint8_t*>(p);
  }
  for (std::size_t i = count; i < 16; ++i) {
    u16_ptrs[i] = nullptr;
    ptrs[i] = nullptr;
  }
  const __m512 dot = count == 16
      ? bf16_dot_16rows<true>(q_head_bf16, ptrs, u16_ptrs, 16, head_dim)
      : bf16_dot_16rows<false>(q_head_bf16, ptrs, u16_ptrs, count, head_dim);
  const __m512 score = _mm512_mul_ps(dot, _mm512_set1_ps(std::bit_cast<float>(scale_fp32)));
  if (!all_finite_fp32(score)) {
    return false;
  }
  store_unpermuted_fp32(score, scores_fp32, count);
  return true;
}

bool sparse_attn_pv_block_avx512(
    std::size_t head_dim,
    std::uint32_t rho_fp32,
    const std::uint16_t* weight_bf16,
    const std::int32_t* indices,
    std::size_t slot_begin,
    std::size_t block_slots,
    std::size_t total_slots,
    const std::uint16_t* kv_bf16,
    std::uint32_t* numerator_fp32) noexcept {
  assert(head_dim != 0 && head_dim <= 512);
  const MxcsrGuard mxcsr_guard;
  const __m512 rho_v = _mm512_set1_ps(std::bit_cast<float>(rho_fp32));
  const __m512 zero = _mm512_setzero_ps();
  std::uint32_t staged[512];

  for (std::size_t col = 0; col < head_dim; col += 16) {
    const std::size_t rem = std::min<std::size_t>(16, head_dim - col);
    const __mmask16 mask =
        rem == 16 ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
    __m512 acc = _mm512_mul_ps(_mm512_maskz_loadu_ps(mask, numerator_fp32 + col), rho_v);
    bool pending_zero = false;
    for (std::size_t s = 0; s < block_slots; ++s) {
      const std::size_t slot = slot_begin + s;
      if (slot < total_slots && indices[slot] != -1) {
        if (pending_zero) {
          acc = _mm512_add_ps(acc, zero);
          pending_zero = false;
        }
        const __m512 w = _mm512_set1_ps(widen_bf16(weight_bf16[slot]));
        const std::size_t row = static_cast<std::size_t>(indices[slot]) * head_dim;
        const __m512 v = load_bf16_to_fp32_x16(kv_bf16 + row + col, rem);
        acc = _mm512_add_ps(acc, _mm512_mul_ps(w, v));
      } else {
        pending_zero = true;
      }
    }
    if (pending_zero) {
      acc = _mm512_add_ps(acc, zero);
    }
    if (!all_finite_fp32(acc)) {
      return false;
    }
    _mm512_mask_storeu_ps(staged + col, mask, acc);
  }
  std::memcpy(numerator_fp32, staged, head_dim * sizeof(std::uint32_t));
  return true;
}

bool fp32_div_scalar_avx512(
    const std::uint32_t* numerator_fp32,
    std::size_t count,
    std::uint32_t denominator_fp32,
    std::uint32_t* out_fp32) noexcept {
  assert(count != 0);
  const MxcsrGuard mxcsr_guard;
  const __m512 den_v = _mm512_set1_ps(std::bit_cast<float>(denominator_fp32));
  for (std::size_t col = 0; col < count; col += 16) {
    const std::size_t rem = std::min<std::size_t>(16, count - col);
    const __mmask16 mask =
        rem == 16 ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
    const __m512 q = _mm512_div_ps(_mm512_maskz_loadu_ps(mask, numerator_fp32 + col), den_v);
    if (!all_finite_fp32(q)) {
      return false;
    }
    _mm512_mask_storeu_ps(out_fp32 + col, mask, q);
  }
  return true;
}

bool indexer_score_row_avx512(
    const std::uint16_t* q_bf16,
    const std::uint16_t* k_bf16,
    const std::uint16_t* weights_bf16,
    std::size_t heads,
    std::size_t head_dim,
    std::uint16_t& score_out) noexcept {
  assert(heads != 0 && head_dim != 0);
  const MxcsrGuard mxcsr_guard;
  float head_sum = 0.0f;

  for (std::size_t h = 0; h < heads; h += 16) {
    const std::size_t rem = std::min<std::size_t>(16, heads - h);
    const std::uint8_t* ptrs[16];
    const std::uint16_t* u16_ptrs[16];
    for (std::size_t i = 0; i < rem; ++i) {
      const std::uint16_t* p = q_bf16 + (h + i) * head_dim;
      u16_ptrs[i] = p;
      ptrs[i] = reinterpret_cast<const std::uint8_t*>(p);
    }
    for (std::size_t i = rem; i < 16; ++i) {
      u16_ptrs[i] = nullptr;
      ptrs[i] = nullptr;
    }
    const __m512 dot_perm = rem == 16
        ? bf16_dot_16rows<true>(k_bf16, ptrs, u16_ptrs, 16, head_dim)
        : bf16_dot_16rows<false>(k_bf16, ptrs, u16_ptrs, rem, head_dim);
    if (!all_finite_fp32(dot_perm)) {
      return false;
    }
    const __m256i dot_bf16 = bf16_rne_x16(unpermute_16(dot_perm));
    const __m512i dot_u32 = _mm512_cvtepu16_epi32(dot_bf16);
    const __mmask16 pos_finite =
        _mm512_cmpgt_epu32_mask(dot_u32, _mm512_setzero_si512()) &
        _mm512_cmplt_epu32_mask(dot_u32, _mm512_set1_epi32(0x7F80));
    // ReLU zeroes negatives and zeros; any dot_bf16 == +Inf (>= 0x7F80) must fall back.
    if ((_mm512_cmpge_epu32_mask(
             _mm512_and_si512(dot_u32, _mm512_set1_epi32(0x7FFF)),
             _mm512_set1_epi32(0x7F80))) != 0) {
      return false;
    }
    const __m512i relu_u32 = _mm512_maskz_mov_epi32(pos_finite, dot_u32);
    const __m512 relu_fp32 = _mm512_castsi512_ps(_mm512_slli_epi32(relu_u32, 16));
    const __m512 weighted = _mm512_mul_ps(relu_fp32, load_bf16_to_fp32_x16(weights_bf16 + h, rem));
    if (!all_finite_fp32(weighted)) {
      return false;
    }
    std::uint16_t w_arr[16];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(w_arr), bf16_rne_x16(weighted));
    for (std::size_t i = 0; i < rem; ++i) {
      if ((w_arr[i] & 0x7F80u) == 0x7F80u) {
        return false;
      }
      head_sum = head_sum + widen_bf16(w_arr[i]);
      if (!std::isfinite(head_sum)) {
        return false;
      }
    }
  }

  const __m256i final_bf16 = bf16_rne_x16(_mm512_set1_ps(head_sum));
  const std::uint16_t score = static_cast<std::uint16_t>(_mm256_extract_epi16(final_bf16, 0));
  if ((score & 0x7F80u) == 0x7F80u) {
    return false;
  }
  score_out = score;
  return true;
}

}  // namespace df::kernels::cpu
