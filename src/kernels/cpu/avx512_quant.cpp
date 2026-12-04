#include "avx512_quant.h"

#include <immintrin.h>

#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace df::kernels::cpu {
namespace {

constexpr std::size_t kGroup = 32;
constexpr unsigned int kStrictMxcsr = 0x1F80u;
constexpr std::array<std::size_t, 16> kPermOrder{
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};

// Exception-safe RAII MXCSR guard: enforces RNE, FTZ=0, DAZ=0, masked exceptions
// for hardware FP32 ops and restores the caller's full MXCSR on exit.
struct MxcsrGuard {
  unsigned int saved;
  MxcsrGuard() noexcept : saved(_mm_getcsr()) {
    if (saved != kStrictMxcsr) {
      _mm_setcsr(kStrictMxcsr);
    }
  }
  ~MxcsrGuard() noexcept {
    if (_mm_getcsr() != saved) {
      _mm_setcsr(saved);
    }
  }
  MxcsrGuard(const MxcsrGuard&) = delete;
  MxcsrGuard& operator=(const MxcsrGuard&) = delete;
};

inline float e8m0_to_float(std::uint8_t code) noexcept {
  const std::uint32_t bits = code == 0 ? 0x00400000u : static_cast<std::uint32_t>(code) << 23;
  return std::bit_cast<float>(bits);
}

inline __m512 decode_e8m0_u32(__m512i codes) noexcept {
  const __mmask16 is_zero = _mm512_cmpeq_epi32_mask(codes, _mm512_setzero_si512());
  const __m512i shifted = _mm512_slli_epi32(codes, 23);
  const __m512i bits = _mm512_mask_mov_epi32(shifted, is_zero, _mm512_set1_epi32(0x00400000));
  return _mm512_castsi512_ps(bits);
}

inline __m512 decode_e4m3fn_u32(__m512i codes) noexcept {
  const __m512i sub_lut = _mm512_setr_epi32(
      0x00000000, 0x3B000000, 0x3B800000, 0x3BC00000,
      0x3C000000, 0x3C200000, 0x3C400000, 0x3C600000,
      0, 0, 0, 0, 0, 0, 0, 0);
  const __m512i mag = _mm512_and_si512(codes, _mm512_set1_epi32(0x7F));
  const __m512i sign = _mm512_slli_epi32(_mm512_and_si512(codes, _mm512_set1_epi32(0x80)), 24);
  const __m512i norm = _mm512_add_epi32(_mm512_slli_epi32(mag, 20), _mm512_set1_epi32(0x3C000000));
  const __mmask16 is_sub = _mm512_cmplt_epu32_mask(mag, _mm512_set1_epi32(8));
  const __m512i mag_bits = _mm512_mask_permutexvar_epi32(norm, is_sub, mag, sub_lut);
  return _mm512_castsi512_ps(_mm512_or_si512(sign, mag_bits));
}

// Fast E4M3FN decode when the 8-bit code sits in byte `ByteIdx` (0..3) of each 32-bit lane.
template <int ByteIdx>
inline __m512 decode_e4m3fn_byte(__m512i packed) noexcept {
  const __m512i sub_lut = _mm512_setr_epi32(
      0x00000000, 0x3B000000, 0x3B800000, 0x3BC00000,
      0x3C000000, 0x3C200000, 0x3C400000, 0x3C600000,
      0, 0, 0, 0, 0, 0, 0, 0);
  const __m512i shifted = ByteIdx == 0 ? packed : _mm512_srli_epi32(packed, ByteIdx * 8);
  const __m512i mag = _mm512_and_si512(shifted, _mm512_set1_epi32(0x7F));
  constexpr int sign_shift = (3 - ByteIdx) * 8;
  const __m512i sign_src = sign_shift == 0 ? packed : _mm512_slli_epi32(packed, sign_shift);
  const __m512i sign = _mm512_and_si512(sign_src, _mm512_set1_epi32(static_cast<int>(0x80000000u)));
  const __m512i norm = _mm512_add_epi32(_mm512_slli_epi32(mag, 20), _mm512_set1_epi32(0x3C000000));
  const __mmask16 is_sub = _mm512_cmplt_epu32_mask(mag, _mm512_set1_epi32(8));
  const __m512i mag_bits = _mm512_mask_permutexvar_epi32(norm, is_sub, mag, sub_lut);
  return _mm512_castsi512_ps(_mm512_or_si512(sign, mag_bits));
}

inline void decode_a_block(const std::uint8_t* a_ptr, float* a_fp32) noexcept {
  const __m512i lo = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a_ptr)));
  const __m512i hi = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a_ptr + 16)));
  _mm512_store_ps(a_fp32, decode_e4m3fn_u32(lo));
  _mm512_store_ps(a_fp32 + 16, decode_e4m3fn_u32(hi));
}

template <bool FullTile>
inline __m512i load_4x16(const std::uint8_t* const* ptrs, std::size_t base_row,
                         std::size_t offset, std::size_t rem) noexcept {
  auto load_one = [&](std::size_t idx) noexcept -> __m128i {
    if constexpr (!FullTile) {
      if (base_row + idx >= rem) {
        return _mm_setzero_si128();
      }
    }
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptrs[base_row + idx] + offset));
  };
  __m512i v = _mm512_castsi128_si512(load_one(0));
  v = _mm512_inserti32x4(v, load_one(1), 1);
  v = _mm512_inserti32x4(v, load_one(2), 2);
  v = _mm512_inserti32x4(v, load_one(3), 3);
  return v;
}

// Loads 16 rows x 16 bytes and transposes into four 32-bit-lane vectors u[0..3]
// ordered by kPermOrder across lanes so unpermutation happens once per tile.
template <bool FullTile>
inline void load_transposed_16x16(const std::uint8_t* const* ptrs, std::size_t offset,
                                  std::size_t rem, __m512i u[4]) noexcept {
  const __m512i r0 = load_4x16<FullTile>(ptrs, 0, offset, rem);
  const __m512i r1 = load_4x16<FullTile>(ptrs, 4, offset, rem);
  const __m512i r2 = load_4x16<FullTile>(ptrs, 8, offset, rem);
  const __m512i r3 = load_4x16<FullTile>(ptrs, 12, offset, rem);

  const __m512i t0 = _mm512_unpacklo_epi32(r0, r1);
  const __m512i t1 = _mm512_unpackhi_epi32(r0, r1);
  const __m512i t2 = _mm512_unpacklo_epi32(r2, r3);
  const __m512i t3 = _mm512_unpackhi_epi32(r2, r3);

  u[0] = _mm512_unpacklo_epi64(t0, t2);
  u[1] = _mm512_unpackhi_epi64(t0, t2);
  u[2] = _mm512_unpacklo_epi64(t1, t3);
  u[3] = _mm512_unpackhi_epi64(t1, t3);
}

inline __m256i bf16_rne_x16(__m512 acc) noexcept {
  const __m512i bits = _mm512_castps_si512(acc);
  const __m512i abs_bits = _mm512_and_si512(bits, _mm512_set1_epi32(0x7FFFFFFF));
  const __mmask16 is_nan = _mm512_cmpgt_epu32_mask(abs_bits, _mm512_set1_epi32(0x7F800000));
  const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
  __m512i rounded = _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
  rounded = _mm512_srli_epi32(rounded, 16);
  if (is_nan != 0) {
    const __m512i nan_val = _mm512_or_si512(
        _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(0x8000)),
        _mm512_set1_epi32(0x7FC0));
    rounded = _mm512_mask_mov_epi32(rounded, is_nan, nan_val);
  }
  return _mm512_cvtepi32_epi16(rounded);
}

inline void store_unpermuted_bf16(__m512 acc, std::uint16_t* dst, std::size_t rem) noexcept {
  const __m512i unperm = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  const __m512 ordered = _mm512_castsi512_ps(
      _mm512_permutexvar_epi32(unperm, _mm512_castps_si512(acc)));
  const __m256i bf16 = bf16_rne_x16(ordered);
  const __mmask16 mask = rem == 16 ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
  _mm256_mask_storeu_epi16(dst, mask, bf16);
}

template <bool FullTile>
void fp4_tile_avx512(
    std::span<const std::uint8_t> a_codes,
    std::span<const std::uint8_t> scale_a,
    const std::uint8_t* w_packed,
    const std::uint8_t* scale_b,
    std::size_t row,
    std::size_t rem,
    std::size_t k,
    std::uint16_t* out) noexcept {
  const std::size_t w_stride = k / 2;
  const std::size_t s_stride = k / kGroup;
  const std::size_t groups = s_stride;

  const std::uint8_t* w_ptrs[16]{};
  const std::uint8_t* s_ptrs[16]{};
  for (std::size_t i = 0; i < rem; ++i) {
    w_ptrs[i] = w_packed + (row + i) * w_stride;
    s_ptrs[i] = scale_b + (row + i) * s_stride;
  }

  const __m512 e2m1_lut = _mm512_castsi512_ps(_mm512_setr_epi32(
      0x00000000, 0x3F000000, 0x3F800000, 0x3FC00000,
      0x40000000, 0x40400000, 0x40800000, 0x40C00000,
      static_cast<int>(0x80000000u), static_cast<int>(0xBF000000u),
      static_cast<int>(0xBF800000u), static_cast<int>(0xBFC00000u),
      static_cast<int>(0xC0000000u), static_cast<int>(0xC0400000u),
      static_cast<int>(0xC0800000u), static_cast<int>(0xC0C00000u)));
  const __m512i mask_0f = _mm512_set1_epi32(0x0F);

  __m512 acc = _mm512_setzero_ps();
  alignas(64) float a_fp32[kGroup];

  for (std::size_t j = 0; j < groups; ++j) {
    decode_a_block(a_codes.data() + j * kGroup, a_fp32);

    __m512i u[4];
    load_transposed_16x16<FullTile>(w_ptrs, j * 16, rem, u);

    __m512 dot = _mm512_setzero_ps();
    for (int q = 0; q < 4; ++q) {
      const __m512i word = u[q];
      const int base = q * 8;

      auto step_nibble = [&](int shift, int offset, bool need_mask) noexcept {
        __m512i nib = shift == 0 ? word : _mm512_srli_epi32(word, shift);
        if (need_mask) {
          nib = _mm512_and_si512(nib, mask_0f);
        }
        const __m512 w = _mm512_permutexvar_ps(nib, e2m1_lut);
        const __m512 p = _mm512_mul_ps(_mm512_set1_ps(a_fp32[base + offset]), w);
        dot = _mm512_add_ps(dot, p);
      };

      step_nibble(0, 0, true);
      step_nibble(4, 1, true);
      step_nibble(8, 2, true);
      step_nibble(12, 3, true);
      step_nibble(16, 4, true);
      step_nibble(20, 5, true);
      step_nibble(24, 6, true);
      step_nibble(28, 7, false);
    }

    const __m512 sa_vec = _mm512_set1_ps(e8m0_to_float(scale_a[j]));
    const __m512 after_a = _mm512_mul_ps(dot, sa_vec);

    __m512i sb_codes;
    if constexpr (FullTile) {
      sb_codes = _mm512_set_epi32(
          s_ptrs[15][j], s_ptrs[11][j], s_ptrs[7][j], s_ptrs[3][j],
          s_ptrs[14][j], s_ptrs[10][j], s_ptrs[6][j], s_ptrs[2][j],
          s_ptrs[13][j], s_ptrs[9][j], s_ptrs[5][j], s_ptrs[1][j],
          s_ptrs[12][j], s_ptrs[8][j], s_ptrs[4][j], s_ptrs[0][j]);
    } else {
      alignas(64) std::uint32_t sb_arr[16]{};
      for (std::size_t p = 0; p < 16; ++p) {
        const std::size_t r = kPermOrder[p];
        sb_arr[p] = r < rem ? s_ptrs[r][j] : 0x7Fu;
      }
      sb_codes = _mm512_load_si512(sb_arr);
    }
    const __m512 sb_vec = decode_e8m0_u32(sb_codes);
    const __m512 block = _mm512_mul_ps(after_a, sb_vec);
    acc = _mm512_add_ps(acc, block);
  }

  store_unpermuted_bf16(acc, out + row, rem);
}

template <bool FullTile>
void fp8_tile_avx512(
    std::span<const std::uint8_t> a_codes,
    std::span<const std::uint8_t> scale_a,
    const std::uint8_t* w_codes,
    const std::uint8_t* scale_b,
    std::size_t row,
    std::size_t rem,
    std::size_t k,
    std::uint16_t* out) noexcept {
  const std::size_t s_stride = k / kGroup;
  const std::size_t groups = s_stride;
  const bool same_scale_row = (row / kGroup) == ((row + rem - 1) / kGroup);
  const std::uint8_t* shared_sb = scale_b + (row / kGroup) * s_stride;

  const std::uint8_t* w_ptrs[16]{};
  for (std::size_t i = 0; i < rem; ++i) {
    w_ptrs[i] = w_codes + (row + i) * k;
  }

  __m512 acc = _mm512_setzero_ps();
  alignas(64) float a_fp32[kGroup];

  for (std::size_t j = 0; j < groups; ++j) {
    decode_a_block(a_codes.data() + j * kGroup, a_fp32);

    __m512 dot = _mm512_setzero_ps();
    for (int half = 0; half < 2; ++half) {
      __m512i u[4];
      load_transposed_16x16<FullTile>(w_ptrs, j * kGroup + static_cast<std::size_t>(half) * 16, rem, u);
      const int half_base = half * 16;
      for (int q = 0; q < 4; ++q) {
        const __m512i word = u[q];
        const int base = half_base + q * 4;
        dot = _mm512_add_ps(dot, _mm512_mul_ps(_mm512_set1_ps(a_fp32[base + 0]), decode_e4m3fn_byte<0>(word)));
        dot = _mm512_add_ps(dot, _mm512_mul_ps(_mm512_set1_ps(a_fp32[base + 1]), decode_e4m3fn_byte<1>(word)));
        dot = _mm512_add_ps(dot, _mm512_mul_ps(_mm512_set1_ps(a_fp32[base + 2]), decode_e4m3fn_byte<2>(word)));
        dot = _mm512_add_ps(dot, _mm512_mul_ps(_mm512_set1_ps(a_fp32[base + 3]), decode_e4m3fn_byte<3>(word)));
      }
    }

    const __m512 sa_vec = _mm512_set1_ps(e8m0_to_float(scale_a[j]));
    const __m512 after_a = _mm512_mul_ps(dot, sa_vec);

    __m512 sb_vec;
    if (same_scale_row) {
      sb_vec = _mm512_set1_ps(e8m0_to_float(shared_sb[j]));
    } else {
      alignas(64) std::uint32_t sb_arr[16]{};
      for (std::size_t p = 0; p < 16; ++p) {
        const std::size_t r = kPermOrder[p];
        sb_arr[p] = r < rem ? scale_b[((row + r) / kGroup) * s_stride + j] : 0x7Fu;
      }
      sb_vec = decode_e8m0_u32(_mm512_load_si512(sb_arr));
    }
    const __m512 block = _mm512_mul_ps(after_a, sb_vec);
    acc = _mm512_add_ps(acc, block);
  }

  store_unpermuted_bf16(acc, out + row, rem);
}

}  // namespace

void fp4_linear_rows_avx512(
    std::span<const std::uint8_t> a_codes,
    std::span<const std::uint8_t> scale_a,
    const std::uint8_t* w_packed,
    const std::uint8_t* scale_b,
    std::size_t row_begin,
    std::size_t row_end,
    std::size_t k,
    std::uint16_t* out) noexcept {
  assert(k != 0 && k % kGroup == 0);
  assert(a_codes.size() == k && scale_a.size() == k / kGroup);
  if (row_begin >= row_end) {
    return;
  }
  const MxcsrGuard mxcsr_guard;
  std::size_t row = row_begin;
  for (; row + 16 <= row_end; row += 16) {
    fp4_tile_avx512<true>(a_codes, scale_a, w_packed, scale_b, row, 16, k, out);
  }
  if (row < row_end) {
    fp4_tile_avx512<false>(a_codes, scale_a, w_packed, scale_b, row, row_end - row, k, out);
  }
}

void fp8_linear_rows_avx512(
    std::span<const std::uint8_t> a_codes,
    std::span<const std::uint8_t> scale_a,
    const std::uint8_t* w_codes,
    const std::uint8_t* scale_b,
    std::size_t row_begin,
    std::size_t row_end,
    std::size_t k,
    std::uint16_t* out) noexcept {
  assert(k != 0 && k % kGroup == 0);
  assert(a_codes.size() == k && scale_a.size() == k / kGroup);
  if (row_begin >= row_end) {
    return;
  }
  const MxcsrGuard mxcsr_guard;
  std::size_t row = row_begin;
  for (; row + 16 <= row_end; row += 16) {
    fp8_tile_avx512<true>(a_codes, scale_a, w_codes, scale_b, row, 16, k, out);
  }
  if (row < row_end) {
    fp8_tile_avx512<false>(a_codes, scale_a, w_codes, scale_b, row, row_end - row, k, out);
  }
}

}  // namespace df::kernels::cpu
