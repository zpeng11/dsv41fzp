#include "avx512_quant.h"
#include "avx512_bf16.h"
#include "avx512_mhc.h"
#include "avx512_attn.h"

#include "../profile.h"
#include "detail.h"
#include "df/quant/act_quant.h"
#include "df/quant/codec.h"
#include "df/quant/compute.h"
#include "df/quant/expert.h"
#include "df/quant/fp8_linear.h"
#include "df/quant/shared_expert.h"
#include "fp8_linear_detail.h"
#include "row_parallel.h"

#include <xmmintrin.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kGroup = 32;
constexpr unsigned kMxcsrRoundingMask = 0x6000u;
constexpr unsigned kMxcsrRoundUp = 0x4000u;
constexpr unsigned kMxcsrRoundDown = 0x2000u;
constexpr unsigned kMxcsrRoundZero = 0x6000u;
constexpr unsigned kMxcsrFtz = 0x8000u;
constexpr unsigned kMxcsrDaz = 0x0040u;
constexpr unsigned kMxcsrStatusFlags = 0x003Fu;
constexpr unsigned kMxcsrOverflowMask = 0x0400u;

struct EnvGuard {
  std::string name;
  bool had_old = false;
  std::string old_val;

  explicit EnvGuard(const char* var) : name(var) {
    if (const char* cur = std::getenv(var)) {
      had_old = true;
      old_val = cur;
    }
  }
  void set(const char* val) const {
    if (val == nullptr) {
      ::unsetenv(name.c_str());
    } else {
      ::setenv(name.c_str(), val, 1);
    }
  }
  ~EnvGuard() {
    set(had_old ? old_val.c_str() : nullptr);
  }
};

struct MxcsrRestore {
  unsigned saved;
  MxcsrRestore() noexcept : saved(_mm_getcsr()) {}
  ~MxcsrRestore() noexcept { _mm_setcsr(saved); }
};

std::array<unsigned, 16> all_16_mxcsr_states() noexcept {
  const unsigned base = 0x1F80u;
  const std::array<unsigned, 8> modes{
      base,
      (base & ~kMxcsrRoundingMask) | kMxcsrRoundUp,
      (base & ~kMxcsrRoundingMask) | kMxcsrRoundDown,
      (base & ~kMxcsrRoundingMask) | kMxcsrRoundZero,
      base | kMxcsrFtz,
      base | kMxcsrDaz,
      base | kMxcsrFtz | kMxcsrDaz,
      base & ~kMxcsrOverflowMask,
  };
  std::array<unsigned, 16> out{};
  for (std::size_t i = 0; i < 8; ++i) {
    out[2 * i] = modes[i];
    out[2 * i + 1] = modes[i] | kMxcsrStatusFlags;
  }
  return out;
}

bool is_nan_bf16(std::uint16_t bits) noexcept {
  return (bits & 0x7FFFu) > 0x7F80u;
}

void check_bf16_equal(std::span<const std::uint16_t> got,
                      std::span<const std::uint16_t> expected,
                      const char* label) {
  if (got.size() != expected.size()) {
    std::cerr << label << ": size mismatch\n";
    std::exit(1);
  }
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (got[i] == expected[i]) {
      continue;
    }
    if (is_nan_bf16(got[i]) && is_nan_bf16(expected[i])) {
      continue;
    }
    std::cerr << label << ": mismatch at index " << i
              << " got=0x" << std::hex << got[i]
              << " expected=0x" << expected[i] << std::dec << '\n';
    std::exit(1);
  }
}

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << '\n';
    std::exit(1);
  }
}

std::vector<std::uint8_t> valid_e4m3_codes() {
  std::vector<std::uint8_t> codes;
  codes.reserve(254);
  for (int c = 0; c < 256; ++c) {
    if ((c & 0x7F) != 0x7F) {
      codes.push_back(static_cast<std::uint8_t>(c));
    }
  }
  return codes;
}

void test_dispatch_env() {
  EnvGuard guard("DF_CPU_SIMD");
  guard.set(nullptr);
  require(!df::quant::detail::avx512_simd_enabled(), "unset DF_CPU_SIMD must disable");
  guard.set("");
  require(!df::quant::detail::avx512_simd_enabled(), "empty DF_CPU_SIMD must disable");
  guard.set("0");
  require(!df::quant::detail::avx512_simd_enabled(), "DF_CPU_SIMD=0 must disable");
  guard.set("avx2");
  require(!df::quant::detail::avx512_simd_enabled(), "DF_CPU_SIMD=avx2 must disable");
  guard.set("AVX512");
  require(!df::quant::detail::avx512_simd_enabled(), "DF_CPU_SIMD=AVX512 must disable");
  guard.set("1");
  require(df::quant::detail::avx512_simd_enabled() == df::quant::detail::cpu_supports_avx512_set(),
          "DF_CPU_SIMD=1 must match CPUID");
  guard.set("avx512");
  require(df::quant::detail::avx512_simd_enabled() == df::quant::detail::cpu_supports_avx512_set(),
          "DF_CPU_SIMD=avx512 must match CPUID");
  require(df::quant::detail::cpu_supports_avx512_set(),
          "ENV-A host must support AVX-512F/BW/DQ/VL");
}

void test_direct_fp4_kernels() {
  const auto e4m3 = valid_e4m3_codes();
  std::mt19937 rng(0x9001u);
  const std::array<std::size_t, 11> ns{1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47};
  const std::array<std::size_t, 5> ks{32, 64, 96, 128, 256};

  for (const std::size_t n : ns) {
    for (const std::size_t k : ks) {
      const std::size_t groups = k / kGroup;
      std::vector<std::uint8_t> a_codes(k);
      std::vector<std::uint8_t> scale_a(groups);
      std::vector<std::uint8_t> w_packed(n * (k / 2));
      std::vector<std::uint8_t> scale_b(n * groups);

      for (std::size_t i = 0; i < k; ++i) {
        a_codes[i] = e4m3[(i * 7 + n + k) % e4m3.size()];
      }
      for (std::size_t j = 0; j < groups; ++j) {
        // Cover subnormal 0x00, normal 0x7F, and Inf-producing 0xFE.
        constexpr std::uint8_t extremes[4]{0x00u, 0x01u, 0x7Fu, 0xFEu};
        scale_a[j] = (j < 4) ? extremes[j] : static_cast<std::uint8_t>(100 + (rng() % 50));
      }
      for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t i = 0; i < k / 2; ++i) {
          const std::uint8_t lo = static_cast<std::uint8_t>(rng() & 0xFu);
          const std::uint8_t hi = static_cast<std::uint8_t>(rng() & 0xFu);
          w_packed[r * (k / 2) + i] = static_cast<std::uint8_t>(lo | (hi << 4));
        }
        for (std::size_t j = 0; j < groups; ++j) {
          constexpr std::uint8_t extremes[4]{0x00u, 0x7Fu, 0xFEu, 0x80u};
          scale_b[r * groups + j] = (r + j < 4) ? extremes[(r + j) % 4]
                                                : static_cast<std::uint8_t>(110 + (rng() % 30));
        }
      }
      // Force signed-zero and exact-cancellation edge rows in row 0..min(n-1, 3).
      if (n >= 1) {
        for (std::size_t i = 0; i < k; ++i) a_codes[i] = (i % 2 == 0) ? 0x00u : 0x80u;
        for (std::size_t i = 0; i < k / 2; ++i) w_packed[i] = 0x80u;  // +0 and -0
      }
      if (n >= 2) {
        for (std::size_t i = 0; i < k; ++i) a_codes[i] = 0x7Eu;  // 448
        for (std::size_t i = 0; i < k / 2; ++i) w_packed[(k / 2) + i] = (i == 0) ? 0xF7u : 0x80u;
        scale_a[0] = 0x7Fu;
        scale_b[groups] = 0x7Fu;
      }

      std::vector<std::uint16_t> ref_out(n, 0xA5A5u);
      for (std::size_t r = 0; r < n; ++r) {
        const std::uint32_t bits = df::quant::detail::expert_grouped_dot_core(
            a_codes, std::span(w_packed).subspan(r * (k / 2), k / 2),
            scale_a, std::span(scale_b).subspan(r * groups, groups));
        ref_out[r] = df::quant::detail::bf16_rne(bits);
      }

      std::vector<std::uint16_t> simd_out(n + 32, 0xA5A5u);
      df::kernels::cpu::fp4_linear_rows_avx512(
          a_codes, scale_a, w_packed.data(), scale_b.data(), 0, n, k, simd_out.data());
      check_bf16_equal(std::span(simd_out).first(n), ref_out, "fp4_linear_rows_avx512");
      for (std::size_t tail = n; tail < simd_out.size(); ++tail) {
        require(simd_out[tail] == 0xA5A5u, "fp4 kernel wrote past row_end");
      }
    }
  }
}

void test_direct_fp8_kernels() {
  const auto e4m3 = valid_e4m3_codes();
  std::mt19937 rng(0x9002u);
  const std::array<std::size_t, 11> ns{1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 47};
  const std::array<std::size_t, 5> ks{32, 64, 96, 128, 256};

  for (const std::size_t n : ns) {
    for (const std::size_t k : ks) {
      const std::size_t groups = k / kGroup;
      const std::size_t scale_rows = (n + kGroup - 1) / kGroup;
      std::vector<std::uint8_t> a_codes(k);
      std::vector<std::uint8_t> scale_a(groups);
      std::vector<std::uint8_t> w_codes(n * k);
      std::vector<std::uint8_t> scale_b(scale_rows * groups);

      for (std::size_t i = 0; i < k; ++i) {
        a_codes[i] = e4m3[(i * 11 + n * 3 + k) % e4m3.size()];
      }
      for (std::size_t j = 0; j < groups; ++j) {
        constexpr std::uint8_t extremes[4]{0x00u, 0x01u, 0x7Fu, 0xFEu};
        scale_a[j] = (j < 4) ? extremes[j] : static_cast<std::uint8_t>(100 + (rng() % 50));
      }
      for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t i = 0; i < k; ++i) {
          w_codes[r * k + i] = e4m3[(r * 29 + i * 13 + rng()) % e4m3.size()];
        }
      }
      for (std::size_t sr = 0; sr < scale_rows; ++sr) {
        for (std::size_t j = 0; j < groups; ++j) {
          constexpr std::uint8_t extremes[4]{0x00u, 0x7Fu, 0xFEu, 0x80u};
          scale_b[sr * groups + j] = ((sr + j) < 4) ? extremes[(sr + j) % 4]
                                                    : static_cast<std::uint8_t>(110 + (rng() % 30));
        }
      }

      std::vector<std::uint16_t> ref_out(n, 0xA5A5u);
      for (std::size_t r = 0; r < n; ++r) {
        const std::uint32_t bits = df::quant::detail::fp8_grouped_dot_core(
            a_codes, std::span(w_codes).subspan(r * k, k),
            scale_a, std::span(scale_b).subspan((r / kGroup) * groups, groups));
        ref_out[r] = df::quant::detail::bf16_rne(bits);
      }

      std::vector<std::uint16_t> simd_out(n + 32, 0xA5A5u);
      df::kernels::cpu::fp8_linear_rows_avx512(
          a_codes, scale_a, w_codes.data(), scale_b.data(), 0, n, k, simd_out.data());
      check_bf16_equal(std::span(simd_out).first(n), ref_out, "fp8_linear_rows_avx512");
      for (std::size_t tail = n; tail < simd_out.size(); ++tail) {
        require(simd_out[tail] == 0xA5A5u, "fp8 kernel wrote past row_end");
      }

      // Unaligned subrange crossing 32-row scale boundary when n > 24.
      if (n > 24) {
        std::vector<std::uint16_t> slice_out(n, 0xA5A5u);
        df::kernels::cpu::fp8_linear_rows_avx512(
            a_codes, scale_a, w_codes.data(), scale_b.data(), 24, n, k, slice_out.data());
        check_bf16_equal(std::span(slice_out).subspan(24), std::span(ref_out).subspan(24),
                         "fp8_linear_rows_avx512 unaligned cross-32");
      }
    }
  }
}

void test_mxcsr_and_end_to_end() {
  const MxcsrRestore mxcsr_restore;
  const auto states = all_16_mxcsr_states();
  const std::size_t d = 64;
  const std::size_t h = 64;
  const std::size_t d_groups = d / kGroup;
  const std::size_t h_groups = h / kGroup;

  std::mt19937 rng(0x9003u);
  std::vector<std::uint16_t> input(d);
  for (std::size_t i = 0; i < d; ++i) {
    // Mix normal BF16, subnormals, and +-0.
    constexpr std::uint16_t edge[6]{0x0000u, 0x8000u, 0x0001u, 0x807Fu, 0x3F80u, 0xC080u};
    input[i] = i < 6 ? edge[i] : static_cast<std::uint16_t>(0x3C00u + (rng() % 0x0400u));
  }

  // Expert payloads (FP4).
  std::vector<std::uint8_t> ew1(h * d / 2), ew2(d * h / 2), ew3(h * d / 2);
  std::vector<std::uint8_t> es1(h * d_groups, 0x7Fu), es2(d * h_groups, 0x7Fu), es3(h * d_groups, 0x7Fu);
  for (auto* vec : {&ew1, &ew2, &ew3}) {
    for (auto& b : *vec) b = static_cast<std::uint8_t>(rng() & 0xFFu);
  }
  es1[0] = 0x00u;
  es2[0] = 0xFEu;
  es2[1] = 0x00u;
  const df::quant::ExpertMatrix w1{h, d, ew1, es1};
  const df::quant::ExpertMatrix w2{d, h, ew2, es2};
  const df::quant::ExpertMatrix w3{h, d, ew3, es3};

  std::vector<std::uint8_t> in_codes(d), in_scales(d_groups), hid_codes(h), hid_scales(h_groups);
  std::vector<std::uint16_t> gate(h), up(h), hidden(h);
  const df::quant::ExpertWorkspace ework{in_codes, in_scales, gate, up, hidden, hid_codes, hid_scales};

  // FP8 linear & shared expert payloads.
  const auto e4m3 = valid_e4m3_codes();
  std::vector<std::uint8_t> fw1(h * d), fw2(d * h), fw3(h * d);
  std::vector<std::uint8_t> fs1((h / kGroup) * d_groups, 0x7Fu),
      fs2((d / kGroup) * h_groups, 0x7Fu), fs3((h / kGroup) * d_groups, 0x7Fu);
  for (auto* vec : {&fw1, &fw2, &fw3}) {
    for (auto& b : *vec) b = e4m3[rng() % e4m3.size()];
  }
  fs1[0] = 0x00u;
  fs2[0] = 0xFEu;
  fs2[1] = 0x00u;
  std::vector<std::uint8_t> fs_inf = fs1;
  fs_inf[0] = 0xFEu;
  const df::quant::Fp8Matrix fp8_m{h, d, fw1, fs_inf};
  const df::quant::Fp8LinearWorkspace fwork{in_codes, in_scales};
  const df::quant::SharedExpertMatrix sw1{h, d, fw1, fs1};
  const df::quant::SharedExpertMatrix sw2{d, h, fw2, fs2};
  const df::quant::SharedExpertMatrix sw3{h, d, fw3, fs3};
  const df::quant::SharedExpertWorkspace swork{in_codes, in_scales, gate, up, hidden, hid_codes, hid_scales};

  std::vector<std::uint16_t> e_ref(d), e_bound_ref(d), f_ref(h), f_bound_ref(h), s_ref(d), s_bound_ref(d);
  {
    EnvGuard g_simd("DF_CPU_SIMD");
    EnvGuard g_lut("DF_EXPERT_PRODUCT_LOOKUP");
    g_simd.set("0");
    g_lut.set("0");
    df::quant::expert(input, w1, w2, w3, 0x3F800000u, ework, e_ref);
    df::quant::detail::run_expert(input, w1, w2, w3, 0x3F800000u, ework, e_bound_ref);
    df::quant::fp8_linear(input, fp8_m, fwork, f_ref);
    df::quant::detail::run_fp8_linear(input, fp8_m, fwork, f_bound_ref);
    df::quant::shared_expert(input, sw1, sw2, sw3, swork, s_ref);
    df::quant::detail::run_shared_expert(input, sw1, sw2, sw3, swork, s_bound_ref);
  }

  EnvGuard g_simd("DF_CPU_SIMD");
  EnvGuard g_lut("DF_EXPERT_PRODUCT_LOOKUP");
  for (const char* simd_val : {"1", "avx512"}) {
    g_simd.set(simd_val);
    for (const char* lut_val : {"0", "1"}) {
      g_lut.set(lut_val);
      for (const unsigned mxcsr : states) {
        std::vector<std::uint16_t> e_got(d), e_bound_got(d), f_got(h), f_bound_got(h),
            s_got(d), s_bound_got(d);

        _mm_setcsr(mxcsr);
        df::quant::expert(input, w1, w2, w3, 0x3F800000u, ework, e_got);
        require(_mm_getcsr() == mxcsr, "expert altered MXCSR");

        _mm_setcsr(mxcsr);
        df::quant::detail::run_expert(input, w1, w2, w3, 0x3F800000u, ework, e_bound_got);
        require(_mm_getcsr() == mxcsr, "run_expert altered MXCSR");

        _mm_setcsr(mxcsr);
        df::quant::fp8_linear(input, fp8_m, fwork, f_got);
        require(_mm_getcsr() == mxcsr, "fp8_linear altered MXCSR");

        _mm_setcsr(mxcsr);
        df::quant::detail::run_fp8_linear(input, fp8_m, fwork, f_bound_got);
        require(_mm_getcsr() == mxcsr, "run_fp8_linear altered MXCSR");

        _mm_setcsr(mxcsr);
        df::quant::shared_expert(input, sw1, sw2, sw3, swork, s_got);
        require(_mm_getcsr() == mxcsr, "shared_expert altered MXCSR");

        _mm_setcsr(mxcsr);
        df::quant::detail::run_shared_expert(input, sw1, sw2, sw3, swork, s_bound_got);
        require(_mm_getcsr() == mxcsr, "run_shared_expert altered MXCSR");

        check_bf16_equal(e_got, e_ref, "expert off vs on");
        check_bf16_equal(e_bound_got, e_bound_ref, "run_expert off vs on");
        check_bf16_equal(f_got, f_ref, "fp8_linear off vs on");
        check_bf16_equal(f_bound_got, f_bound_ref, "run_fp8_linear off vs on");
        check_bf16_equal(s_got, s_ref, "shared_expert off vs on");
        check_bf16_equal(s_bound_got, s_bound_ref, "run_shared_expert off vs on");
      }
    }
  }

  // NaN input and NaN scale rejection before any writes + MXCSR preservation on exception.
  g_simd.set("1");
  {
    std::vector<std::uint16_t> bad_input = input;
    bad_input[0] = 0x7FC0u;
    std::vector<std::uint16_t> e_out(d, 0x5A5Au), f_out(h, 0x5A5Au), s_out(d, 0x5A5Au);
    for (const unsigned mxcsr : states) {
      bool threw = false;
      _mm_setcsr(mxcsr);
      try {
        df::quant::expert(bad_input, w1, w2, w3, 0x3F800000u, ework, e_out);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      require(threw && _mm_getcsr() == mxcsr, "expert NaN input must throw and preserve MXCSR");
      require(std::all_of(e_out.begin(), e_out.end(), [](std::uint16_t v) { return v == 0x5A5Au; }),
              "expert NaN input modified out");

      threw = false;
      _mm_setcsr(mxcsr);
      try {
        df::quant::fp8_linear(bad_input, fp8_m, fwork, f_out);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      require(threw && _mm_getcsr() == mxcsr, "fp8_linear NaN input must throw and preserve MXCSR");
      require(std::all_of(f_out.begin(), f_out.end(), [](std::uint16_t v) { return v == 0x5A5Au; }),
              "fp8_linear NaN input modified out");

      threw = false;
      _mm_setcsr(mxcsr);
      try {
        df::quant::shared_expert(bad_input, sw1, sw2, sw3, swork, s_out);
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      require(threw && _mm_getcsr() == mxcsr, "shared_expert NaN input must throw and preserve MXCSR");
      require(std::all_of(s_out.begin(), s_out.end(), [](std::uint16_t v) { return v == 0x5A5Au; }),
              "shared_expert NaN input modified out");
    }

    // NaN scale_b rejection.
    std::vector<std::uint8_t> bad_es1 = es1;
    bad_es1[0] = 0xFFu;
    const df::quant::ExpertMatrix bad_w1{h, d, ew1, bad_es1};
    bool threw = false;
    try {
      df::quant::expert(input, bad_w1, w2, w3, 0x3F800000u, ework, e_out);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw && std::all_of(e_out.begin(), e_out.end(), [](std::uint16_t v) { return v == 0x5A5Au; }),
            "expert NaN scale must throw before writes");

    std::vector<std::uint8_t> bad_fs1 = fs1;
    bad_fs1[0] = 0xFFu;
    const df::quant::Fp8Matrix bad_fp8{h, d, fw1, bad_fs1};
    threw = false;
    try {
      df::quant::fp8_linear(input, bad_fp8, fwork, f_out);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw && std::all_of(f_out.begin(), f_out.end(), [](std::uint16_t v) { return v == 0x5A5Au; }),
            "fp8_linear NaN scale must throw before writes");

    const df::quant::SharedExpertMatrix bad_sw1{h, d, fw1, bad_fs1};
    threw = false;
    try {
      df::quant::shared_expert(input, bad_sw1, sw2, sw3, swork, s_out);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw && std::all_of(s_out.begin(), s_out.end(), [](std::uint16_t v) { return v == 0x5A5Au; }),
            "shared_expert NaN scale must throw before writes");
  }
}

void test_profile_detail_scope() {
  EnvGuard guard("DF_MODEL_PROFILE_DETAIL");
  {
    guard.set(nullptr);
    df::profile::Capture cap;
    df::profile::Activation act(&cap);
    df::profile::Layer layer(2);
    {
      df::profile::Scope parent(df::profile::Component::routed_experts);
      {
        df::profile::DetailScope child(df::profile::Component::routed_router);
      }
    }
    require(cap.entry(2, df::profile::Component::routed_experts).calls == 1,
            "parent scope must record call");
    require(cap.entry(2, df::profile::Component::routed_router).calls == 0,
            "DetailScope must stay inactive when DF_MODEL_PROFILE_DETAIL is unset");
  }
  {
    guard.set("1");
    df::profile::Capture cap;
    df::profile::Activation act(&cap);
    df::profile::Layer layer(2);
    {
      df::profile::Scope parent(df::profile::Component::routed_experts);
      {
        df::profile::DetailScope child(df::profile::Component::routed_router);
      }
    }
    require(cap.entry(2, df::profile::Component::routed_router).calls == 1,
            "DetailScope must record when DF_MODEL_PROFILE_DETAIL=1");
  }
}

std::uint32_t scalar_bf16_dot(const std::uint16_t* a, const std::uint16_t* w, std::size_t k) {
  std::uint32_t acc = 0;
  for (std::size_t c = 0; c < k; ++c) {
    const std::uint32_t p = df::quant::detail::multiply_finite(
        static_cast<std::uint32_t>(a[c]) << 16, static_cast<std::uint32_t>(w[c]) << 16);
    acc = df::quant::detail::add_fp32(acc, p);
  }
  return acc;
}

void test_bf16_mhc_attn_microkernels() {
  const MxcsrRestore mxcsr_restore;
  const auto states = all_16_mxcsr_states();
  std::mt19937 rng(0x9004u);
  const std::array<std::uint16_t, 6> edges{0x0000u, 0x8000u, 0x0001u, 0x807Fu, 0x3F80u, 0xBF80u};

  // BF16 matvec: odd N/K shapes + nonfinite fallback.
  for (const std::size_t n : {std::size_t{1}, std::size_t{7}, std::size_t{16}, std::size_t{25}}) {
    for (const std::size_t k : {std::size_t{1}, std::size_t{5}, std::size_t{8}, std::size_t{37}}) {
      std::vector<std::uint16_t> a(k), w(n * k);
      for (std::size_t i = 0; i < k; ++i) a[i] = i < 6 ? edges[i] : static_cast<std::uint16_t>(0x3C00u + rng() % 0x300u);
      for (std::size_t i = 0; i < n * k; ++i) w[i] = static_cast<std::uint16_t>(0x3B00u + rng() % 0x400u);
      std::vector<std::uint32_t> ref_fp32(n), got_fp32(n + 8, 0xA5A5A5A5u);
      for (std::size_t r = 0; r < n; ++r) ref_fp32[r] = scalar_bf16_dot(a.data(), w.data() + r * k, k);
      for (const unsigned mxcsr : states) {
        _mm_setcsr(mxcsr);
        const std::size_t fail = df::kernels::cpu::bf16_matvec_fp32_rows_avx512(a.data(), w.data(), 0, n, k, got_fp32.data());
        require(_mm_getcsr() == mxcsr && fail == n, "bf16_matvec failed or altered MXCSR");
        for (std::size_t r = 0; r < n; ++r) require(got_fp32[r] == ref_fp32[r], "bf16_matvec mismatch");
      }
      for (std::size_t tail = n; tail < got_fp32.size(); ++tail) require(got_fp32[tail] == 0xA5A5A5A5u, "bf16_matvec wrote past end");
      // Overflow fallback test.
      w[(n - 1) * k] = 0x7F7Fu;
      a[0] = 0x7F7Fu;
      const std::size_t fail_row = df::kernels::cpu::bf16_matvec_fp32_rows_avx512(a.data(), w.data(), 0, n, k, got_fp32.data());
      require(fail_row < n, "bf16_matvec overflow must return failing tile row");
    }
  }

  // fp32_to_bf16: non-16 tails, subnormals, +-0, RNE ties, Inf, NaN, 16-state MXCSR.
  {
    const std::array<std::uint32_t, 12> fp32_edges{
        0x00000000u, 0x80000000u, 0x00000001u, 0x807FFFFFu,
        0x3F808000u, 0x3F818000u, 0x3F808001u, 0x7F7F8000u,
        0x7F800000u, 0xFF800000u, 0x7FC00001u, 0xFFC00001u};
    for (const std::size_t cnt : {std::size_t{1}, std::size_t{7}, std::size_t{15},
                                  std::size_t{16}, std::size_t{17}, std::size_t{33}}) {
      std::vector<std::uint32_t> src(cnt);
      std::vector<std::uint16_t> ref_bf16(cnt), got_bf16(cnt + 16, 0xA5A5u);
      for (std::size_t i = 0; i < cnt; ++i) {
        src[i] = i < fp32_edges.size()
                     ? fp32_edges[i]
                     : static_cast<std::uint32_t>(0x3E000000u + rng() % 0x02000000u);
        ref_bf16[i] = df::quant::detail::bf16_rne(src[i]);
      }
      for (const unsigned mxcsr : states) {
        std::fill(got_bf16.begin(), got_bf16.end(), std::uint16_t{0xA5A5u});
        _mm_setcsr(mxcsr);
        df::kernels::cpu::fp32_to_bf16_avx512(src.data(), cnt, got_bf16.data());
        require(_mm_getcsr() == mxcsr, "fp32_to_bf16 altered MXCSR");
        check_bf16_equal(std::span(got_bf16).first(cnt), ref_bf16, "fp32_to_bf16");
        for (std::size_t t = cnt; t < got_bf16.size(); ++t) {
          require(got_bf16[t] == 0xA5A5u, "fp32_to_bf16 wrote past end");
        }
      }
    }
  }

  // mHC sum_squares, bf16_fp32_matvec (24 rows), pre, post, rms_norm_scale: 16-state MXCSR + overflow.
  {
    const std::size_t d = 37;
    std::vector<std::uint16_t> res(4 * d), x(d), wt(d);
    std::vector<std::uint32_t> fn(24 * 4 * d);
    for (std::size_t i = 0; i < 4 * d; ++i) res[i] = i < 6 ? edges[i] : static_cast<std::uint16_t>(0x3C00u + rng() % 0x200u);
    for (std::size_t i = 0; i < d; ++i) { x[i] = res[i]; wt[i] = static_cast<std::uint16_t>(0x3E00u + rng() % 0x100u); }
    for (std::size_t i = 0; i < fn.size(); ++i) fn[i] = static_cast<std::uint32_t>(0x3E800000u + (rng() % 100) * 0x1000u);
    std::uint32_t ss_ref = 0;
    for (std::uint16_t v : res) {
      const std::uint32_t vf = static_cast<std::uint32_t>(v) << 16;
      ss_ref = df::quant::detail::add_fp32(ss_ref, df::quant::detail::multiply_finite(vf, vf));
    }
    std::vector<std::uint32_t> lin_ref(24);
    for (std::size_t r = 0; r < 24; ++r) {
      std::uint32_t acc = 0;
      for (std::size_t c = 0; c < 4 * d; ++c) {
        acc = df::quant::detail::add_fp32(acc, df::quant::detail::multiply_finite(static_cast<std::uint32_t>(res[c]) << 16, fn[r * 4 * d + c]));
      }
      lin_ref[r] = acc;
    }
    const std::array<std::uint32_t, 4> pre{0x3F000000u, 0xBF000000u, 0x3E800000u, 0x3F800000u};
    const std::array<std::uint32_t, 16> comb{0x3F000000u, 0, 0, 0, 0, 0x3F000000u, 0, 0, 0, 0, 0x3F000000u, 0, 0, 0, 0, 0x3F000000u};
    std::vector<std::uint32_t> col_ref(d), exp_ref(4 * d), mix_ref(4 * d), mrg_ref(4 * d), norm_ref(d), wt_ref(d);
    for (std::size_t c = 0; c < d; ++c) {
      std::uint32_t acc = 0;
      for (std::size_t cp = 0; cp < 4; ++cp) acc = df::quant::detail::add_fp32(acc, df::quant::detail::multiply_finite(pre[cp], static_cast<std::uint32_t>(res[cp * d + c]) << 16));
      col_ref[c] = acc;
      const std::uint32_t nv = df::quant::detail::multiply_finite(static_cast<std::uint32_t>(x[c]) << 16, 0x3F000000u);
      norm_ref[c] = nv;
      wt_ref[c] = df::quant::detail::multiply_finite(static_cast<std::uint32_t>(wt[c]) << 16, nv);
      for (std::size_t cp = 0; cp < 4; ++cp) {
        const std::uint32_t ev = df::quant::detail::multiply_finite(pre[cp], static_cast<std::uint32_t>(x[c]) << 16);
        std::uint32_t mv = 0;
        for (std::size_t src = 0; src < 4; ++src) {
          mv = df::quant::detail::add_fp32(mv, df::quant::detail::multiply_finite(comb[src * 4 + cp], static_cast<std::uint32_t>(res[src * d + c]) << 16));
        }
        exp_ref[cp * d + c] = ev;
        mix_ref[cp * d + c] = mv;
        mrg_ref[cp * d + c] = df::quant::detail::add_fp32(ev, mv);
      }
    }
    for (const unsigned mxcsr : states) {
      std::uint32_t ss_got = 0;
      std::vector<std::uint32_t> lin_got(24), col_got(d), exp_got(4 * d), mix_got(4 * d), mrg_got(4 * d), norm_got(d), wt_got(d);
      _mm_setcsr(mxcsr);
      require(df::kernels::cpu::fp32_sum_squares_bf16_hw(res.data(), res.size(), ss_got) && ss_got == ss_ref && _mm_getcsr() == mxcsr, "sum_squares MXCSR/bit mismatch");
      _mm_setcsr(mxcsr);
      require(df::kernels::cpu::bf16_fp32_matvec_fp32_rows_avx512(res.data(), fn.data(), 0, 24, 4 * d, lin_got.data()) == 24 && lin_got == lin_ref && _mm_getcsr() == mxcsr, "bf16_fp32_matvec MXCSR/bit mismatch");
      _mm_setcsr(mxcsr);
      require(df::kernels::cpu::mhc_pre_avx512(res.data(), d, pre.data(), col_got.data()) == d && col_got == col_ref && _mm_getcsr() == mxcsr, "mhc_pre MXCSR/bit mismatch");
      _mm_setcsr(mxcsr);
      require(df::kernels::cpu::mhc_post_avx512(x.data(), res.data(), d, pre.data(), comb.data(), exp_got.data(), mix_got.data(), mrg_got.data()) == 4 * d && exp_got == exp_ref && mix_got == mix_ref && mrg_got == mrg_ref && _mm_getcsr() == mxcsr, "mhc_post MXCSR/bit mismatch");
      _mm_setcsr(mxcsr);
      require(df::kernels::cpu::mhc_rms_norm_scale_avx512(x.data(), wt.data(), d, 0x3F000000u, norm_got.data(), wt_got.data()) == d && norm_got == norm_ref && wt_got == wt_ref && _mm_getcsr() == mxcsr, "rms_norm_scale MXCSR/bit mismatch");
    }
    // Overflow fallback checks for mHC microkernels.
    std::vector<std::uint16_t> big_res = res;
    big_res[3] = 0x7F7Fu;
    std::uint32_t ss_ovf = 0xDEADBEEFu;
    require(!df::kernels::cpu::fp32_sum_squares_bf16_hw(big_res.data(), big_res.size(), ss_ovf) && ss_ovf == 0xDEADBEEFu, "sum_squares overflow must fail atomically");
    std::vector<std::uint32_t> big_fn = fn, lin_ovf(24);
    big_fn[19 * 4 * d + 3] = 0x7F7FFFFFu;
    require(df::kernels::cpu::bf16_fp32_matvec_fp32_rows_avx512(big_res.data(), big_fn.data(), 0, 24, 4 * d, lin_ovf.data()) == 16, "bf16_fp32_matvec overflow tile");
    std::array<std::uint32_t, 4> big_pre = pre;
    big_pre[0] = 0x7F7FFFFFu;
    std::vector<std::uint32_t> col_ovf(d), exp_ovf(4 * d), mix_ovf(4 * d), mrg_ovf(4 * d), norm_ovf(d), wt_ovf(d);
    require(df::kernels::cpu::mhc_pre_avx512(big_res.data(), d, big_pre.data(), col_ovf.data()) == 0, "mhc_pre overflow tile");
    require(df::kernels::cpu::mhc_post_avx512(big_res.data(), res.data(), d, big_pre.data(), comb.data(), exp_ovf.data(), mix_ovf.data(), mrg_ovf.data()) == 0, "mhc_post overflow tile");
    require(df::kernels::cpu::mhc_rms_norm_scale_avx512(big_res.data(), wt.data(), d, 0x7F7FFFFFu, norm_ovf.data(), wt_ovf.data()) == 0, "rms_norm_scale overflow tile");
  }

  // Sparse attention QK, PV (consecutive -1 slots folding preserving -0.0 + +0.0 = +0.0), div, indexer_score_row.
  {
    const std::size_t hd = 21;
    std::vector<std::uint16_t> q(hd, 0x3F80u), kv(16 * hd, 0x3F00u);
    for (std::size_t i = 0; i < 6; ++i) q[i] = edges[i];
    kv[0] = 0x8000u;  // -0.0
    kv[1] = 0x0001u;  // subnormal
    std::array<std::int32_t, 16> rows{};
    for (std::size_t i = 0; i < 16; ++i) rows[i] = static_cast<std::int32_t>(i);
    for (const std::size_t cnt : {std::size_t{3}, std::size_t{16}}) {
      std::array<std::uint32_t, 16> want_scores{};
      for (std::size_t i = 0; i < cnt; ++i) {
        want_scores[i] = df::quant::detail::multiply_finite(scalar_bf16_dot(q.data(), kv.data() + i * hd, hd), 0x3E000000u);
      }
      for (const unsigned mxcsr : states) {
        std::array<std::uint32_t, 16> scores{};
        _mm_setcsr(mxcsr);
        require(df::kernels::cpu::sparse_attn_qk_rows_avx512(q.data(), kv.data(), rows.data(), cnt, hd, 0x3E000000u, scores.data()) && _mm_getcsr() == mxcsr, "qk MXCSR/fail");
        for (std::size_t i = 0; i < cnt; ++i) require(scores[i] == want_scores[i], "qk bit mismatch");
      }
    }
    // QK overflow fallback.
    std::vector<std::uint16_t> big_q(hd, 0x7F7Fu), big_kv(hd, 0x7F7Fu);
    std::array<std::int32_t, 1> row0{0};
    std::array<std::uint32_t, 1> sc0{0xDEADBEEFu};
    require(!df::kernels::cpu::sparse_attn_qk_rows_avx512(big_q.data(), big_kv.data(), row0.data(), 1, hd, 0x3F800000u, sc0.data()) && sc0[0] == 0xDEADBEEFu, "qk overflow must fail atomically");

    const std::array<std::int32_t, 5> idx{-1, -1, 1, -1, -1};
    const std::array<std::uint16_t, 5> w_bf16{0, 0, 0x8000u, 0, 0};  // -0.0 weight on slot 2
    std::vector<std::uint32_t> num_ref(hd, 0x80000000u);  // start at -0.0
    for (std::size_t c = 0; c < hd; ++c) {
      std::uint32_t acc = df::quant::detail::multiply_finite(num_ref[c], 0x3F800000u);
      for (std::size_t s = 0; s < 64; ++s) {
        const std::uint32_t wv = (s < 5 && idx[s] != -1) ? (static_cast<std::uint32_t>(w_bf16[s]) << 16) : 0u;
        const std::uint32_t kvv = (s < 5 && idx[s] != -1) ? (static_cast<std::uint32_t>(kv[idx[s] * hd + c]) << 16) : 0u;
        acc = df::quant::detail::add_fp32(acc, df::quant::detail::multiply_finite(wv, kvv));
      }
      num_ref[c] = acc;
    }
    for (const unsigned mxcsr : states) {
      std::vector<std::uint32_t> num(hd, 0x80000000u);
      _mm_setcsr(mxcsr);
      require(df::kernels::cpu::sparse_attn_pv_block_avx512(hd, 0x3F800000u, w_bf16.data(), idx.data(), 0, 64, 5, kv.data(), num.data()) && _mm_getcsr() == mxcsr, "pv MXCSR/fail");
      require(num == num_ref, "pv -0.0 folding mismatch");
    }
    // PV overflow atomicity: numerator_fp32 must remain unmodified when returning false.
    {
      std::vector<std::uint32_t> num(hd, 0x7F000000u);
      const std::vector<std::uint32_t> snapshot = num;
      require(!df::kernels::cpu::sparse_attn_pv_block_avx512(hd, 0x7F000000u, w_bf16.data(), idx.data(), 0, 64, 5, kv.data(), num.data()), "pv overflow must fail");
      require(num == snapshot, "pv overflow mutated numerator");
    }

    // fp32_div_scalar_avx512: non-16 tails, subnormals, +-0, 16-state MXCSR, overflow fallback.
    for (const std::size_t cnt : {std::size_t{1}, std::size_t{7}, std::size_t{16}, std::size_t{21}}) {
      std::vector<std::uint32_t> numer(cnt), div_ref(cnt);
      const std::uint32_t denom = 0x3FC00000u;
      for (std::size_t i = 0; i < cnt; ++i) {
        numer[i] = i < 6 ? (static_cast<std::uint32_t>(edges[i]) << 16) : static_cast<std::uint32_t>(0x3F000000u + i * 0x10000u);
        float a = 0.0f, b = 0.0f;
        std::memcpy(&a, &numer[i], 4);
        std::memcpy(&b, &denom, 4);
        const float qv = a / b;
        std::memcpy(&div_ref[i], &qv, 4);
      }
      for (const unsigned mxcsr : states) {
        std::vector<std::uint32_t> div_got(cnt + 8, 0xA5A5A5A5u);
        _mm_setcsr(mxcsr);
        require(df::kernels::cpu::fp32_div_scalar_avx512(numer.data(), cnt, denom, div_got.data()) && _mm_getcsr() == mxcsr, "fp32_div MXCSR/fail");
        for (std::size_t i = 0; i < cnt; ++i) require(div_got[i] == div_ref[i], "fp32_div bit mismatch");
        for (std::size_t t = cnt; t < div_got.size(); ++t) require(div_got[t] == 0xA5A5A5A5u, "fp32_div wrote past end");
      }
      std::vector<std::uint32_t> big_num(cnt, 0x7F7FFFFFu), ovf_out(cnt, 0xA5A5A5A5u);
      require(!df::kernels::cpu::fp32_div_scalar_avx512(big_num.data(), cnt, 0x00800000u, ovf_out.data()), "fp32_div overflow must fail");
    }

    // indexer_score_row_avx512: non-16 & full heads, subnormals, +-0, 16-state MXCSR, overflow fallback.
    for (const std::size_t heads : {std::size_t{1}, std::size_t{16}, std::size_t{18}, std::size_t{32}}) {
      std::vector<std::uint16_t> iq(heads * hd, 0x3F80u), ik(hd, 0x3F00u), iw(heads, 0x3F80u);
      iq[0] = 0xBF80u;  // force negative dot on head 0 for ReLU test
      if (heads > 1) iq[hd] = 0x0001u;  // subnormal
      ik[0] = 0x8000u;  // -0.0
      std::uint32_t hsum = 0;
      for (std::size_t h = 0; h < heads; ++h) {
        const std::uint16_t d16 = df::quant::detail::bf16_rne(scalar_bf16_dot(iq.data() + h * hd, ik.data(), hd));
        const std::uint16_t r16 = ((d16 & 0x8000u) || (d16 & 0x7FFFu) == 0) ? 0 : d16;
        const std::uint16_t w16 = df::quant::detail::bf16_rne(df::quant::detail::multiply_finite(static_cast<std::uint32_t>(r16) << 16, static_cast<std::uint32_t>(iw[h]) << 16));
        hsum = df::quant::detail::add_fp32(hsum, static_cast<std::uint32_t>(w16) << 16);
      }
      const std::uint16_t want = df::quant::detail::bf16_rne(hsum);
      for (const unsigned mxcsr : states) {
        std::uint16_t iscore = 0;
        _mm_setcsr(mxcsr);
        require(df::kernels::cpu::indexer_score_row_avx512(iq.data(), ik.data(), iw.data(), heads, hd, iscore) && _mm_getcsr() == mxcsr, "indexer_score_row MXCSR/fail");
        require(iscore == want, "indexer_score_row mismatch");
      }
    }
    {
      std::vector<std::uint16_t> big_iq(hd, 0x7F7Fu), big_ik(hd, 0x7F7Fu), iw1(1, 0x3F80u);
      std::uint16_t ovf_score = 0xBEEFu;
      require(!df::kernels::cpu::indexer_score_row_avx512(big_iq.data(), big_ik.data(), iw1.data(), 1, hd, ovf_score) && ovf_score == 0xBEEFu, "indexer_score_row overflow must fail atomically");
    }
  }
}

}  // namespace

int main() {
  test_dispatch_env();
  test_direct_fp4_kernels();
  test_direct_fp8_kernels();
  test_mxcsr_and_end_to_end();
  test_profile_detail_scope();
  test_bf16_mhc_attn_microkernels();
  std::cout << "kernels.avx512_quant: PASS\n";
  return 0;
}
