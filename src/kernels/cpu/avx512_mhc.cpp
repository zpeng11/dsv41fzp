#include "avx512_mhc.h"
#include "avx512_common.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace df::kernels::cpu {
namespace {

using detail::all_finite_fp32;
using detail::kPermOrder;
using detail::load_bf16_to_fp32_x16;
using detail::load_transposed_16x16;
using detail::MxcsrGuard;
using detail::store_unpermuted_fp32;
using detail::widen_bf16;

constexpr std::size_t kMhcCopies = 4;

template <bool FullTile>
bool bf16_fp32_tile_avx512(
    const std::uint16_t* input_bf16,
    const std::uint32_t* weights_fp32,
    std::size_t row,
    std::size_t rem,
    std::size_t k,
    std::uint32_t* out_fp32) noexcept {
  const std::uint8_t* w_ptrs[16];
  for (std::size_t i = 0; i < rem; ++i) {
    w_ptrs[i] = reinterpret_cast<const std::uint8_t*>(weights_fp32 + (row + i) * k);
  }
  for (std::size_t i = rem; i < 16; ++i) {
    w_ptrs[i] = nullptr;
  }

  __m512 acc = _mm512_setzero_ps();
  std::size_t col = 0;
  for (; col + 4 <= k; col += 4) {
    __m512i u[4];
    load_transposed_16x16<FullTile>(w_ptrs, col * sizeof(std::uint32_t), rem, u);
    for (int q = 0; q < 4; ++q) {
      const __m512 a_vec = _mm512_set1_ps(widen_bf16(input_bf16[col + q]));
      const __m512 w_vec = _mm512_castsi512_ps(u[q]);
      acc = _mm512_add_ps(acc, _mm512_mul_ps(a_vec, w_vec));
    }
  }
  for (; col < k; ++col) {
    float w_arr[16];
    for (std::size_t p = 0; p < 16; ++p) {
      const std::size_t r = kPermOrder[p];
      w_arr[p] = r < rem ? std::bit_cast<float>(weights_fp32[(row + r) * k + col]) : 0.0f;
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

bool fp32_sum_squares_bf16_hw(
    const std::uint16_t* values_bf16,
    std::size_t count,
    std::uint32_t& out_bits) noexcept {
  const MxcsrGuard mxcsr_guard;
  float sum = 0.0f;
  for (std::size_t i = 0; i < count; ++i) {
    const float v = widen_bf16(values_bf16[i]);
    sum = sum + (v * v);
  }
  if (!std::isfinite(sum)) {
    return false;
  }
  out_bits = std::bit_cast<std::uint32_t>(sum);
  return true;
}

std::size_t bf16_fp32_matvec_fp32_rows_avx512(
    const std::uint16_t* input_bf16,
    const std::uint32_t* weights_fp32,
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
    if (!bf16_fp32_tile_avx512<true>(input_bf16, weights_fp32, row, 16, k, out_fp32)) {
      return row;
    }
  }
  if (row < row_end) {
    if (!bf16_fp32_tile_avx512<false>(input_bf16, weights_fp32, row, row_end - row, k, out_fp32)) {
      return row;
    }
  }
  return row_end;
}

std::size_t mhc_pre_avx512(
    const std::uint16_t* residual_bf16,
    std::size_t d,
    const std::uint32_t* pre_fp32,
    std::uint32_t* collapsed_fp32) noexcept {
  assert(d != 0);
  const MxcsrGuard mxcsr_guard;
  const __m512 p0 = _mm512_set1_ps(std::bit_cast<float>(pre_fp32[0]));
  const __m512 p1 = _mm512_set1_ps(std::bit_cast<float>(pre_fp32[1]));
  const __m512 p2 = _mm512_set1_ps(std::bit_cast<float>(pre_fp32[2]));
  const __m512 p3 = _mm512_set1_ps(std::bit_cast<float>(pre_fp32[3]));

  for (std::size_t col = 0; col < d; col += 16) {
    const std::size_t rem = std::min<std::size_t>(16, d - col);
    const __mmask16 mask =
        rem == 16 ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
    __m512 acc = _mm512_setzero_ps();
    acc = _mm512_add_ps(acc, _mm512_mul_ps(p0, load_bf16_to_fp32_x16(residual_bf16 + 0 * d + col, rem)));
    acc = _mm512_add_ps(acc, _mm512_mul_ps(p1, load_bf16_to_fp32_x16(residual_bf16 + 1 * d + col, rem)));
    acc = _mm512_add_ps(acc, _mm512_mul_ps(p2, load_bf16_to_fp32_x16(residual_bf16 + 2 * d + col, rem)));
    acc = _mm512_add_ps(acc, _mm512_mul_ps(p3, load_bf16_to_fp32_x16(residual_bf16 + 3 * d + col, rem)));
    if (!all_finite_fp32(acc)) {
      return col;
    }
    _mm512_mask_storeu_ps(collapsed_fp32 + col, mask, acc);
  }
  return d;
}

std::size_t mhc_post_avx512(
    const std::uint16_t* x_bf16,
    const std::uint16_t* residual_bf16,
    std::size_t d,
    const std::uint32_t* post_fp32,
    const std::uint32_t* comb_fp32,
    std::uint32_t* expanded_fp32,
    std::uint32_t* mixed_fp32,
    std::uint32_t* merged_fp32) noexcept {
  assert(d != 0);
  const MxcsrGuard mxcsr_guard;
  for (std::size_t copy = 0; copy < kMhcCopies; ++copy) {
    const __m512 post_v = _mm512_set1_ps(std::bit_cast<float>(post_fp32[copy]));
    const __m512 c0 = _mm512_set1_ps(std::bit_cast<float>(comb_fp32[0 * kMhcCopies + copy]));
    const __m512 c1 = _mm512_set1_ps(std::bit_cast<float>(comb_fp32[1 * kMhcCopies + copy]));
    const __m512 c2 = _mm512_set1_ps(std::bit_cast<float>(comb_fp32[2 * kMhcCopies + copy]));
    const __m512 c3 = _mm512_set1_ps(std::bit_cast<float>(comb_fp32[3 * kMhcCopies + copy]));
    for (std::size_t col = 0; col < d; col += 16) {
      const std::size_t rem = std::min<std::size_t>(16, d - col);
      const __mmask16 mask =
          rem == 16 ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
      const __m512 expanded = _mm512_mul_ps(post_v, load_bf16_to_fp32_x16(x_bf16 + col, rem));
      __m512 mixed = _mm512_setzero_ps();
      mixed = _mm512_add_ps(mixed, _mm512_mul_ps(c0, load_bf16_to_fp32_x16(residual_bf16 + 0 * d + col, rem)));
      mixed = _mm512_add_ps(mixed, _mm512_mul_ps(c1, load_bf16_to_fp32_x16(residual_bf16 + 1 * d + col, rem)));
      mixed = _mm512_add_ps(mixed, _mm512_mul_ps(c2, load_bf16_to_fp32_x16(residual_bf16 + 2 * d + col, rem)));
      mixed = _mm512_add_ps(mixed, _mm512_mul_ps(c3, load_bf16_to_fp32_x16(residual_bf16 + 3 * d + col, rem)));
      const __m512 merged = _mm512_add_ps(expanded, mixed);
      if (!all_finite_fp32(expanded) || !all_finite_fp32(mixed) || !all_finite_fp32(merged)) {
        return copy * d + col;
      }
      const std::size_t dst = copy * d + col;
      _mm512_mask_storeu_ps(expanded_fp32 + dst, mask, expanded);
      _mm512_mask_storeu_ps(mixed_fp32 + dst, mask, mixed);
      _mm512_mask_storeu_ps(merged_fp32 + dst, mask, merged);
    }
  }
  return kMhcCopies * d;
}

std::size_t mhc_rms_norm_scale_avx512(
    const std::uint16_t* x_bf16,
    const std::uint16_t* weight_bf16,
    std::size_t d,
    std::uint32_t inverse_fp32,
    std::uint32_t* normalized_fp32,
    std::uint32_t* weighted_fp32) noexcept {
  assert(d != 0);
  const MxcsrGuard mxcsr_guard;
  const __m512 inv_v = _mm512_set1_ps(std::bit_cast<float>(inverse_fp32));
  for (std::size_t col = 0; col < d; col += 16) {
    const std::size_t rem = std::min<std::size_t>(16, d - col);
    const __mmask16 mask =
        rem == 16 ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
    const __m512 norm = _mm512_mul_ps(load_bf16_to_fp32_x16(x_bf16 + col, rem), inv_v);
    const __m512 scaled = _mm512_mul_ps(load_bf16_to_fp32_x16(weight_bf16 + col, rem), norm);
    if (!all_finite_fp32(norm) || !all_finite_fp32(scaled)) {
      return col;
    }
    _mm512_mask_storeu_ps(normalized_fp32 + col, mask, norm);
    _mm512_mask_storeu_ps(weighted_fp32 + col, mask, scaled);
  }
  return d;
}

}  // namespace df::kernels::cpu
