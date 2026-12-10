#pragma once

#include <immintrin.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

// Shared AVX-512F primitives for D0066/D0067 bit-exact CPU microkernels:
// RAII MXCSR guard (0x1F80u), BF16<->FP32 conversion, and 16x16 transpose.
namespace df::kernels::cpu::detail {

inline constexpr unsigned int kStrictMxcsr = 0x1F80u;
inline constexpr std::array<std::size_t, 16> kPermOrder{
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};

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

inline float widen_bf16(std::uint16_t bits) noexcept {
  return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

inline __m512 bf16_to_fp32_x16(__m256i bf16) noexcept {
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf16), 16));
}

inline __m512 load_bf16_to_fp32_x16(const std::uint16_t* src, std::size_t rem) noexcept {
  const __mmask16 mask =
      rem == 16 ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
  return bf16_to_fp32_x16(_mm256_maskz_loadu_epi16(mask, src));
}

inline bool all_finite_fp32(__m512 v) noexcept {
  const __m512i mag = _mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(0x7FFFFFFF));
  return _mm512_cmpge_epu32_mask(mag, _mm512_set1_epi32(0x7F800000)) == 0;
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

// Loads 16 rows x 16 bytes and transposes into four 32-bit-lane vectors ordered
// by kPermOrder so unpermutation happens once per tile.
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

inline __m512 unpermute_16(__m512 v) noexcept {
  const __m512i unperm = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  return _mm512_castsi512_ps(_mm512_permutexvar_epi32(unperm, _mm512_castps_si512(v)));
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

inline void store_unpermuted_fp32(__m512 acc, std::uint32_t* dst, std::size_t rem) noexcept {
  const __m512 ordered = unpermute_16(acc);
  const __mmask16 mask =
      rem == 16 ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
  _mm512_mask_storeu_ps(dst, mask, ordered);
}

inline void store_unpermuted_bf16(__m512 acc, std::uint16_t* dst, std::size_t rem) noexcept {
  const __m256i bf16 = bf16_rne_x16(unpermute_16(acc));
  const __mmask16 mask =
      rem == 16 ? __mmask16{0xFFFFu} : static_cast<__mmask16>((1u << rem) - 1u);
  _mm256_mask_storeu_epi16(dst, mask, bf16);
}

}  // namespace df::kernels::cpu::detail
