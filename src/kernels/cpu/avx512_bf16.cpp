#include "avx512_bf16.h"
#include "avx512_common.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace df::kernels::cpu {
namespace {

using detail::all_finite_fp32;
using detail::bf16_rne_x16;
using detail::kPermOrder;
using detail::load_transposed_16x16;
using detail::MxcsrGuard;
using detail::store_unpermuted_fp32;
using detail::widen_bf16;

template <bool FullTile>
bool bf16_tile_avx512(
    const std::uint16_t* input_bf16,
    const std::uint16_t* weights_bf16,
    std::size_t row,
    std::size_t rem,
    std::size_t k,
    std::uint32_t* out_fp32) noexcept {
  const std::uint8_t* w_ptrs[16];
  for (std::size_t i = 0; i < rem; ++i) {
    w_ptrs[i] = reinterpret_cast<const std::uint8_t*>(weights_bf16 + (row + i) * k);
  }
  for (std::size_t i = rem; i < 16; ++i) {
    w_ptrs[i] = nullptr;
  }

  const __m512i mask_hi = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
  __m512 acc = _mm512_setzero_ps();
  std::size_t col = 0;
  for (; col + 8 <= k; col += 8) {
    __m512i u[4];
    load_transposed_16x16<FullTile>(w_ptrs, col * sizeof(std::uint16_t), rem, u);
    for (int q = 0; q < 4; ++q) {
      const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(u[q], 16));
      const __m512 a0 = _mm512_set1_ps(widen_bf16(input_bf16[col + 2 * q]));
      acc = _mm512_add_ps(acc, _mm512_mul_ps(a0, w0));

      const __m512 w1 = _mm512_castsi512_ps(_mm512_and_si512(u[q], mask_hi));
      const __m512 a1 = _mm512_set1_ps(widen_bf16(input_bf16[col + 2 * q + 1]));
      acc = _mm512_add_ps(acc, _mm512_mul_ps(a1, w1));
    }
  }
  for (; col < k; ++col) {
    float w_arr[16];
    for (std::size_t p = 0; p < 16; ++p) {
      const std::size_t r = kPermOrder[p];
      w_arr[p] = r < rem ? widen_bf16(weights_bf16[(row + r) * k + col]) : 0.0f;
    }
    const __m512 a_vec = _mm512_set1_ps(widen_bf16(input_bf16[col]));
    acc = _mm512_add_ps(acc, _mm512_mul_ps(a_vec, _mm512_loadu_ps(w_arr)));
  }

  if (!all_finite_fp32(acc)) {
    return false;
  }
  store_unpermuted_fp32(acc, out_fp32 + row, rem);
  return true;
}

}  // namespace

std::size_t bf16_matvec_fp32_rows_avx512(
    const std::uint16_t* input_bf16,
    const std::uint16_t* weights_bf16,
    std::size_t row_begin,
    std::size_t row_end,
    std::size_t k,
    std::uint32_t* out_fp32) noexcept {
  assert(k != 0);
  if (row_begin >= row_end) {
    return row_end;
  }
  const MxcsrGuard mxcsr_guard;
  std::size_t row = row_begin;
  for (; row + 16 <= row_end; row += 16) {
    if (!bf16_tile_avx512<true>(input_bf16, weights_bf16, row, 16, k, out_fp32)) {
      return row;
    }
  }
  if (row < row_end) {
    if (!bf16_tile_avx512<false>(input_bf16, weights_bf16, row, row_end - row, k, out_fp32)) {
      return row;
    }
  }
  return row_end;
}

void fp32_to_bf16_avx512(
    const std::uint32_t* in_fp32,
    std::size_t count,
    std::uint16_t* out_bf16) noexcept {
  std::size_t i = 0;
  for (; i + 16 <= count; i += 16) {
    const __m512 v = _mm512_loadu_ps(in_fp32 + i);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_bf16 + i), bf16_rne_x16(v));
  }
  if (i < count) {
    const std::size_t rem = count - i;
    const __mmask16 mask = static_cast<__mmask16>((1u << rem) - 1u);
    const __m512 v = _mm512_maskz_loadu_ps(mask, in_fp32 + i);
    _mm256_mask_storeu_epi16(out_bf16 + i, mask, bf16_rne_x16(v));
  }
}

}  // namespace df::kernels::cpu
