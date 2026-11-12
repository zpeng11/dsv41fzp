// P0036 contract and environment test for the production single-token mHC/RMSNorm
// scalar (docs/BLOCK.md section 1, plan/p0036-mhc-rmsnorm-scalar.md, D0028).
//
// Two suites share test-owned storage built from raw integer bit patterns; no host
// floating point and no reference oracle is used here (numerical parity against
// ref/mhc.py is a separate deliverable).  The contract suite pins the caller-visible
// storage protocol of the five ordinary entries and the five private observation
// entries: complete preflight before any write, late-position parameter rejection,
// capacity and byte-range checks, read-only/read-write alias rejection including
// cross-width overlaps, legal exact adjacency and read-only sharing, prefix-only
// writes, full formal output/observation range protection, runtime non-finite and
// certification-budget failure atomicity, input invariance, non-owning HcParams and
// descriptor snapshots, and the scalar mhc-range check.  The environment suite
// drives four rounding modes, four FTZ/DAZ combinations and two sticky initial
// states and requires the complete MXCSR and the encoded results to be unchanged
// across successes and every documented failure class.
//
//   mhc_contract --suite contract
//   mhc_contract --suite environment

#include "df/core/mhc.h"
#include "mhc_detail.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace core = df::core;
namespace detail = df::core::detail;

// ---------------------------------------------------------------------------
// Common harness.

std::atomic<std::size_t> g_allocation_count{0};
std::atomic<bool> g_count_allocations{false};

std::string_view g_case_context = "?";

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

template <class Call>
void rejects(Call call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  } catch (const std::exception& other) {
    throw std::runtime_error(std::string("at case '") + std::string(g_case_context) +
                             "': expected std::invalid_argument, got " + other.what());
  }
  throw std::runtime_error(std::string("at case '") + std::string(g_case_context) +
                           "': expected std::invalid_argument, nothing thrown");
}

template <class Call>
void rejects_budget(Call call) {
  try {
    call();
  } catch (const std::overflow_error&) {
    throw;
  } catch (const std::runtime_error&) {
    return;
  } catch (const std::exception& other) {
    throw std::runtime_error(std::string("at case '") + std::string(g_case_context) +
                             "': expected std::runtime_error, got " + other.what());
  }
  throw std::runtime_error(std::string("at case '") + std::string(g_case_context) +
                           "': expected std::runtime_error, nothing thrown");
}

// The ordinary success paths are covered by the public consumer; this wrapper
// guards the private observation successes against any dynamic allocation.
template <class Call>
void without_allocations(Call call) {
  g_allocation_count.store(0, std::memory_order_relaxed);
  g_count_allocations.store(true, std::memory_order_relaxed);
  try {
    call();
  } catch (...) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    throw;
  }
  g_count_allocations.store(false, std::memory_order_relaxed);
  require(g_allocation_count.load(std::memory_order_relaxed) == 0,
          "successful observation entry allocated storage");
}

// ---------------------------------------------------------------------------
// Fixed shape and raw encodings (no host floating point is ever evaluated).

constexpr std::size_t kH = core::kMhcCopies;
constexpr std::size_t kT = core::kMhcIterations;
constexpr std::size_t kMix = core::kMhcMixCount;
constexpr std::size_t kIter = kT - 1;
constexpr std::size_t kD = 8;  // synthetic hidden size
constexpr std::size_t kResidual = kH * kD;
constexpr std::size_t kFn = kMix * kH * kD;
constexpr std::size_t kComb = kH * kH;
constexpr std::size_t kRowDen = kIter * kH;
constexpr std::size_t kRowComb = kIter * kComb;
constexpr std::size_t kPad = 4;

constexpr std::uint16_t kFill16 = 0xA5A5u;
constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;

// BF16 raw patterns.
constexpr std::uint16_t kZero16 = 0x0000u;
constexpr std::uint16_t kMinNormal16 = 0x0080u;  // 2**-126
constexpr std::uint16_t kHalf16 = 0x3F00u;       // 0.5
constexpr std::uint16_t kOne16 = 0x3F80u;        // 1.0
constexpr std::uint16_t kTwo16 = 0x4000u;        // 2.0
constexpr std::uint16_t kFour16 = 0x4080u;       // 4.0
constexpr std::uint16_t kNegHalf16 = 0xBF00u;    // -0.5
constexpr std::uint16_t kInf16 = 0x7F80u;
constexpr std::uint16_t kNaN16 = 0x7FC0u;
constexpr std::uint16_t kBig16 = 0x7180u;        // 2**100, finite

// FP32 raw patterns.
constexpr std::uint32_t kZero = 0x00000000u;
constexpr std::uint32_t kHalf = 0x3F000000u;
constexpr std::uint32_t kOne = 0x3F800000u;
constexpr std::uint32_t kTwo = 0x40000000u;
constexpr std::uint32_t kNegOne = 0xBF800000u;
constexpr std::uint32_t kNegHalf = 0xBF000000u;
constexpr std::uint32_t kInf = 0x7F800000u;
constexpr std::uint32_t kNaN = 0x7FC00000u;
constexpr std::uint32_t kExpNeg7 = 0x3C000000u;  // 2**-7
constexpr std::uint32_t kExp120 = 0x7B800000u;   // 2**120, finite
constexpr std::uint32_t kNeg90 = 0xC2B40000u;    // -90.0

template <class T, std::size_t N>
bool tail_is(const std::array<T, N>& values, std::size_t prefix, T fill) {
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix), values.end(),
                     [fill](T value) { return value == fill; });
}

bool is_nonzero_fp32_subnormal(std::uint32_t bits) {
  return (bits & 0x7F800000u) == 0 && (bits & 0x007FFFFFu) != 0;
}

bool is_nonzero_bf16_subnormal(std::uint16_t bits) {
  return (bits & 0x7F80u) == 0 && (bits & 0x007Fu) != 0;
}

template <class T>
bool has_nonzero_fp32_subnormal(std::span<const T> values) {
  return std::any_of(values.begin(), values.end(), [](T value) {
    return is_nonzero_fp32_subnormal(static_cast<std::uint32_t>(value));
  });
}

bool has_nonzero_bf16_subnormal(std::span<const std::uint16_t> values) {
  return std::any_of(values.begin(), values.end(), is_nonzero_bf16_subnormal);
}

template <class T>
void append(std::vector<std::uint32_t>& out, std::span<const T> values) {
  for (const T value : values) out.push_back(static_cast<std::uint32_t>(value));
}

// ---------------------------------------------------------------------------
// Fixture: one success payload whose ordinary and observed results land nonzero
// subnormals in every entry, so the environment suite actually discriminates FTZ
// and DAZ instead of comparing zero samples.

struct Fixture {
  // Read-only payloads (raw bits).
  std::array<std::uint16_t, kD> rms_x{};
  std::array<std::uint16_t, kD> rms_weight{};
  std::array<std::uint16_t, kResidual> residual{};
  std::array<std::uint16_t, kD> post_x{};
  std::array<std::uint32_t, kFn> fn{};
  std::array<std::uint32_t, 3> scale{};
  std::array<std::uint32_t, kMix> base{};
  std::array<std::uint32_t, kMix> mixes{};
  std::array<std::uint32_t, kH> pre{};
  std::array<std::uint32_t, kH> post{};
  std::array<std::uint32_t, kComb> comb{};

  // Caller workspaces, padded so an out-of-prefix write is visible.
  std::array<std::uint32_t, kD + kPad> normalized{}, weighted{};
  std::array<std::uint32_t, kD + kPad> collapsed{};
  std::array<std::uint32_t, kResidual + kPad> expanded{}, mixed{}, merged{};

  // Formal ordinary output, padded.
  std::array<std::uint16_t, kResidual + kPad> out{};

  // Observation buffers, padded.
  std::array<std::uint32_t, 1 + kPad> t_mean{}, t_denominator{}, t_inverse{};
  std::array<std::uint32_t, kD + kPad> t_normalized{}, t_weighted{};
  std::array<std::uint32_t, kMix + kPad> t_linear{}, t_mixes{};
  std::array<std::uint32_t, kH + kPad> t_pre_logits{}, t_pre_sigmoid{};
  std::array<std::uint32_t, kH + kPad> t_post_logits{}, t_post_sigmoid{};
  std::array<std::uint32_t, kH + kPad> t_row_max{};
  std::array<std::uint32_t, kH + kPad> t_initial_row_denominators{};
  std::array<std::uint32_t, kH + kPad> t_initial_column_denominators{};
  std::array<std::uint32_t, kComb + kPad> t_comb_logits{}, t_shifted{}, t_exp{};
  std::array<std::uint32_t, kComb + kPad> t_softmax{}, t_initial_comb{};
  std::array<std::uint32_t, kRowDen + kPad> t_iteration_row_denominators{};
  std::array<std::uint32_t, kRowDen + kPad> t_iteration_column_denominators{};
  std::array<std::uint32_t, kRowComb + kPad> t_iteration_row_comb{};
  std::array<std::uint32_t, kRowComb + kPad> t_iteration_column_comb{};
  std::array<std::uint32_t, kD + kPad> t_collapsed{};
  std::array<std::uint32_t, kResidual + kPad> t_expanded{}, t_mixed{}, t_merged{};

  bool operator==(const Fixture&) const = default;

  bool payloads_equal(const Fixture& other) const {
    return rms_x == other.rms_x && rms_weight == other.rms_weight &&
           residual == other.residual && post_x == other.post_x && fn == other.fn &&
           scale == other.scale && base == other.base && mixes == other.mixes &&
           pre == other.pre && post == other.post && comb == other.comb;
  }

  bool formal_equal(const Fixture& other) const {
    return out == other.out && t_mean == other.t_mean &&
           t_denominator == other.t_denominator && t_inverse == other.t_inverse &&
           t_normalized == other.t_normalized && t_weighted == other.t_weighted &&
           t_linear == other.t_linear && t_mixes == other.t_mixes &&
           t_pre_logits == other.t_pre_logits && t_pre_sigmoid == other.t_pre_sigmoid &&
           t_post_logits == other.t_post_logits &&
           t_post_sigmoid == other.t_post_sigmoid && t_row_max == other.t_row_max &&
           t_initial_row_denominators == other.t_initial_row_denominators &&
           t_initial_column_denominators == other.t_initial_column_denominators &&
           t_comb_logits == other.t_comb_logits && t_shifted == other.t_shifted &&
           t_exp == other.t_exp && t_softmax == other.t_softmax &&
           t_initial_comb == other.t_initial_comb &&
           t_iteration_row_denominators == other.t_iteration_row_denominators &&
           t_iteration_column_denominators == other.t_iteration_column_denominators &&
           t_iteration_row_comb == other.t_iteration_row_comb &&
           t_iteration_column_comb == other.t_iteration_column_comb &&
           t_collapsed == other.t_collapsed && t_expanded == other.t_expanded &&
           t_mixed == other.t_mixed && t_merged == other.t_merged;
  }

  Fixture() {
    // rms_norm: one large element keeps the rest far below the rms and below the
    // normal range, so normalized/weighted land nonzero subnormals.
    rms_x.fill(kMinNormal16);
    rms_x[0] = kFour16;
    rms_weight.fill(kOne16);

    // hc_pre/hc_post residual: mostly 2**-126 with two unit copies; hc_mixes only
    // needs a positive squared sum.
    residual.fill(kMinNormal16);
    residual[0] = kOne16;
    residual[17] = kOne16;
    post_x.fill(kMinNormal16);

    // A single half-weight tap per projection row keeps every term finite.
    fn.fill(kZero);
    for (std::size_t row = 0; row < kMix; ++row) {
      fn[row * kResidual + (row % kResidual)] = kHalf;
    }
    scale = {kOne, kOne, kOne};
    base.fill(kZero);
    // Comb element (0,0) opens a row-max shift near -90 whose exponential is a
    // nonzero FP32 subnormal, exercising the certification landing point.
    base[2 * kH] = kNeg90;

    mixes.fill(kHalf);

    // hc_pre: pre[0] = 2**-7 times residual 2**-126 gives a subnormal collapse.
    pre = {kExpNeg7, kZero, kZero, kZero};
    // hc_post: post[0] = 2**-7 times x 2**-126 gives subnormal expansion.
    post = {kExpNeg7, kZero, kZero, kZero};
    comb.fill(kZero);

    fill_destinations();
  }

  void fill_destinations() {
    normalized.fill(kFill32);
    weighted.fill(kFill32);
    collapsed.fill(kFill32);
    expanded.fill(kFill32);
    mixed.fill(kFill32);
    merged.fill(kFill32);
    out.fill(kFill16);
    t_mean.fill(kFill32);
    t_denominator.fill(kFill32);
    t_inverse.fill(kFill32);
    t_normalized.fill(kFill32);
    t_weighted.fill(kFill32);
    t_linear.fill(kFill32);
    t_mixes.fill(kFill32);
    t_pre_logits.fill(kFill32);
    t_pre_sigmoid.fill(kFill32);
    t_post_logits.fill(kFill32);
    t_post_sigmoid.fill(kFill32);
    t_row_max.fill(kFill32);
    t_initial_row_denominators.fill(kFill32);
    t_initial_column_denominators.fill(kFill32);
    t_comb_logits.fill(kFill32);
    t_shifted.fill(kFill32);
    t_exp.fill(kFill32);
    t_softmax.fill(kFill32);
    t_initial_comb.fill(kFill32);
    t_iteration_row_denominators.fill(kFill32);
    t_iteration_column_denominators.fill(kFill32);
    t_iteration_row_comb.fill(kFill32);
    t_iteration_column_comb.fill(kFill32);
    t_collapsed.fill(kFill32);
    t_expanded.fill(kFill32);
    t_mixed.fill(kFill32);
    t_merged.fill(kFill32);
  }

  bool tails_intact(std::size_t out_prefix) const {
    return tail_is(normalized, kD, kFill32) && tail_is(weighted, kD, kFill32) &&
           tail_is(collapsed, kD, kFill32) && tail_is(expanded, kResidual, kFill32) &&
           tail_is(mixed, kResidual, kFill32) && tail_is(merged, kResidual, kFill32) &&
           tail_is(out, out_prefix, kFill16) && tail_is(t_mean, 1, kFill32) &&
           tail_is(t_denominator, 1, kFill32) && tail_is(t_inverse, 1, kFill32) &&
           tail_is(t_normalized, kD, kFill32) && tail_is(t_weighted, kD, kFill32) &&
           tail_is(t_linear, kMix, kFill32) && tail_is(t_mixes, kMix, kFill32) &&
           tail_is(t_pre_logits, kH, kFill32) && tail_is(t_pre_sigmoid, kH, kFill32) &&
           tail_is(t_post_logits, kH, kFill32) && tail_is(t_post_sigmoid, kH, kFill32) &&
           tail_is(t_row_max, kH, kFill32) &&
           tail_is(t_initial_row_denominators, kH, kFill32) &&
           tail_is(t_initial_column_denominators, kH, kFill32) &&
           tail_is(t_comb_logits, kComb, kFill32) && tail_is(t_shifted, kComb, kFill32) &&
           tail_is(t_exp, kComb, kFill32) && tail_is(t_softmax, kComb, kFill32) &&
           tail_is(t_initial_comb, kComb, kFill32) &&
           tail_is(t_iteration_row_denominators, kRowDen, kFill32) &&
           tail_is(t_iteration_column_denominators, kRowDen, kFill32) &&
           tail_is(t_iteration_row_comb, kRowComb, kFill32) &&
           tail_is(t_iteration_column_comb, kRowComb, kFill32) &&
           tail_is(t_collapsed, kD, kFill32) && tail_is(t_expanded, kResidual, kFill32) &&
           tail_is(t_mixed, kResidual, kFill32) && tail_is(t_merged, kResidual, kFill32);
  }

  std::span<const std::uint16_t> rms_x_ro() const { return {rms_x.data(), kD}; }
  std::span<const std::uint16_t> rms_weight_ro() const { return {rms_weight.data(), kD}; }
  std::span<const std::uint16_t> residual_ro() const { return {residual.data(), kResidual}; }
  std::span<const std::uint16_t> post_x_ro() const { return {post_x.data(), kD}; }
  std::span<const std::uint32_t> fn_ro() const { return {fn.data(), kFn}; }
  std::span<const std::uint32_t> scale_ro() const { return {scale.data(), 3}; }
  std::span<const std::uint32_t> base_ro() const { return {base.data(), kMix}; }
  std::span<const std::uint32_t> mixes_ro() const { return {mixes.data(), kMix}; }
  std::span<const std::uint32_t> pre_ro() const { return {pre.data(), kH}; }
  std::span<const std::uint32_t> post_ro() const { return {post.data(), kH}; }
  std::span<const std::uint32_t> comb_ro() const { return {comb.data(), kComb}; }

  core::HcParams params() const {
    return {kD, {fn.data(), kFn}, {scale.data(), 3}, {base.data(), kMix}};
  }
  core::RmsNormWorkspace rms_work() {
    return {{normalized.data(), kD}, {weighted.data(), kD}};
  }
  core::HcPreWorkspace pre_work() { return {{collapsed.data(), kD}}; }
  core::HcPostWorkspace post_work() {
    return {{expanded.data(), kResidual}, {mixed.data(), kResidual}, {merged.data(), kResidual}};
  }
  std::span<std::uint16_t> out_d() { return {out.data(), kD}; }
  std::span<std::uint16_t> out_hd() { return {out.data(), kResidual}; }

  detail::RmsNormTrace rms_trace() {
    return {{t_mean.data(), 1}, {t_denominator.data(), 1}, {t_inverse.data(), 1},
            {t_normalized.data(), kD}, {t_weighted.data(), kD}};
  }
  detail::HcPreTrace pre_trace() { return {{t_collapsed.data(), kD}}; }
  detail::HcPostTrace post_trace() {
    return {{t_expanded.data(), kResidual}, {t_mixed.data(), kResidual},
            {t_merged.data(), kResidual}};
  }
  detail::SplitSinkhornTrace split_trace() {
    return {{t_pre_logits.data(), kH},
            {t_pre_sigmoid.data(), kH},
            {t_post_logits.data(), kH},
            {t_post_sigmoid.data(), kH},
            {t_comb_logits.data(), kComb},
            {t_row_max.data(), kH},
            {t_shifted.data(), kComb},
            {t_exp.data(), kComb},
            {t_initial_row_denominators.data(), kH},
            {t_softmax.data(), kComb},
            {t_initial_column_denominators.data(), kH},
            {t_initial_comb.data(), kComb},
            {t_iteration_row_denominators.data(), kRowDen},
            {t_iteration_row_comb.data(), kRowComb},
            {t_iteration_column_denominators.data(), kRowDen},
            {t_iteration_column_comb.data(), kRowComb}};
  }
  detail::HcMixesTrace mixes_trace() {
    return {{t_mean.data(), 1},      {t_denominator.data(), 1}, {t_inverse.data(), 1},
            {t_linear.data(), kMix}, {t_mixes.data(), kMix},     split_trace()};
  }
};

void append_split(std::vector<std::uint32_t>& out, Fixture& f) {
  append(out, std::span<const std::uint32_t>(f.t_pre_logits.data(), kH));
  append(out, std::span<const std::uint32_t>(f.t_pre_sigmoid.data(), kH));
  append(out, std::span<const std::uint32_t>(f.t_post_logits.data(), kH));
  append(out, std::span<const std::uint32_t>(f.t_post_sigmoid.data(), kH));
  append(out, std::span<const std::uint32_t>(f.t_comb_logits.data(), kComb));
  append(out, std::span<const std::uint32_t>(f.t_row_max.data(), kH));
  append(out, std::span<const std::uint32_t>(f.t_shifted.data(), kComb));
  append(out, std::span<const std::uint32_t>(f.t_exp.data(), kComb));
  append(out, std::span<const std::uint32_t>(f.t_initial_row_denominators.data(), kH));
  append(out, std::span<const std::uint32_t>(f.t_softmax.data(), kComb));
  append(out, std::span<const std::uint32_t>(f.t_initial_column_denominators.data(), kH));
  append(out, std::span<const std::uint32_t>(f.t_initial_comb.data(), kComb));
  append(out, std::span<const std::uint32_t>(f.t_iteration_row_denominators.data(), kRowDen));
  append(out, std::span<const std::uint32_t>(f.t_iteration_row_comb.data(), kRowComb));
  append(out, std::span<const std::uint32_t>(f.t_iteration_column_denominators.data(), kRowDen));
  append(out, std::span<const std::uint32_t>(f.t_iteration_column_comb.data(), kRowComb));
}

// ---------------------------------------------------------------------------
// Entry dispatch shared by both suites.

enum class Entry {
  kRmsNorm = 0,
  kHcMixes,
  kHcSplit,
  kHcPre,
  kHcPost,
  kRmsNormTrace,
  kHcMixesTrace,
  kHcSplitTrace,
  kHcPreTrace,
  kHcPostTrace,
};

constexpr std::size_t kEntries = 10;
constexpr std::array<Entry, kEntries> kAllEntries = {
    Entry::kRmsNorm,      Entry::kHcMixes,      Entry::kHcSplit,      Entry::kHcPre,
    Entry::kHcPost,       Entry::kRmsNormTrace, Entry::kHcMixesTrace, Entry::kHcSplitTrace,
    Entry::kHcPreTrace,   Entry::kHcPostTrace};

std::string_view entry_name(Entry entry) {
  switch (entry) {
    case Entry::kRmsNorm: return "rms_norm";
    case Entry::kHcMixes: return "hc_mixes";
    case Entry::kHcSplit: return "hc_split_sinkhorn";
    case Entry::kHcPre: return "hc_pre";
    case Entry::kHcPost: return "hc_post";
    case Entry::kRmsNormTrace: return "trace_rms_norm";
    case Entry::kHcMixesTrace: return "trace_hc_mixes";
    case Entry::kHcSplitTrace: return "trace_hc_split_sinkhorn";
    case Entry::kHcPreTrace: return "trace_hc_pre";
    case Entry::kHcPostTrace: return "trace_hc_post";
  }
  return "?";
}

std::size_t entry_out_prefix(Entry entry) {
  switch (entry) {
    case Entry::kRmsNorm:
    case Entry::kRmsNormTrace:
    case Entry::kHcPre:
    case Entry::kHcPreTrace:
      return kD;
    case Entry::kHcPost:
    case Entry::kHcPostTrace:
      return kResidual;
    case Entry::kHcMixes:
    case Entry::kHcMixesTrace:
    case Entry::kHcSplit:
    case Entry::kHcSplitTrace:
      return 0;
  }
  return 0;
}

std::vector<std::uint32_t> run_entry(Fixture& f, Entry entry) {
  std::vector<std::uint32_t> blob;
  switch (entry) {
    case Entry::kRmsNorm:
      core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), f.rms_work(), f.out_d());
      append(blob, std::span<const std::uint16_t>(f.out.data(), kD));
      break;
    case Entry::kHcMixes: {
      const core::HcMixes result = core::hc_mixes(f.residual_ro(), f.params());
      append(blob, std::span<const std::uint32_t>(result.pre_bits));
      append(blob, std::span<const std::uint32_t>(result.post_bits));
      append(blob, std::span<const std::uint32_t>(result.comb_bits));
      break;
    }
    case Entry::kHcSplit: {
      const core::HcMixes result =
          core::hc_split_sinkhorn(f.mixes_ro(), f.scale_ro(), f.base_ro());
      append(blob, std::span<const std::uint32_t>(result.pre_bits));
      append(blob, std::span<const std::uint32_t>(result.post_bits));
      append(blob, std::span<const std::uint32_t>(result.comb_bits));
      break;
    }
    case Entry::kHcPre:
      core::hc_pre(f.residual_ro(), f.pre_ro(), f.pre_work(), f.out_d());
      append(blob, std::span<const std::uint16_t>(f.out.data(), kD));
      break;
    case Entry::kHcPost:
      core::hc_post(f.post_x_ro(), f.residual_ro(), f.post_ro(), f.comb_ro(), f.post_work(),
                    f.out_hd());
      append(blob, std::span<const std::uint16_t>(f.out.data(), kResidual));
      break;
    case Entry::kRmsNormTrace: {
      auto trace = f.rms_trace();
      detail::trace_rms_norm(f.rms_x_ro(), f.rms_weight_ro(), f.rms_work(), f.out_d(), trace);
      append(blob, std::span<const std::uint16_t>(f.out.data(), kD));
      append(blob, std::span<const std::uint32_t>(f.t_mean.data(), 1));
      append(blob, std::span<const std::uint32_t>(f.t_denominator.data(), 1));
      append(blob, std::span<const std::uint32_t>(f.t_inverse.data(), 1));
      append(blob, std::span<const std::uint32_t>(f.t_normalized.data(), kD));
      append(blob, std::span<const std::uint32_t>(f.t_weighted.data(), kD));
      break;
    }
    case Entry::kHcMixesTrace: {
      auto trace = f.mixes_trace();
      const core::HcMixes result =
          detail::trace_hc_mixes(f.residual_ro(), f.params(), trace);
      append(blob, std::span<const std::uint32_t>(result.pre_bits));
      append(blob, std::span<const std::uint32_t>(result.post_bits));
      append(blob, std::span<const std::uint32_t>(result.comb_bits));
      append(blob, std::span<const std::uint32_t>(f.t_mean.data(), 1));
      append(blob, std::span<const std::uint32_t>(f.t_denominator.data(), 1));
      append(blob, std::span<const std::uint32_t>(f.t_inverse.data(), 1));
      append(blob, std::span<const std::uint32_t>(f.t_linear.data(), kMix));
      append(blob, std::span<const std::uint32_t>(f.t_mixes.data(), kMix));
      append_split(blob, f);
      break;
    }
    case Entry::kHcSplitTrace: {
      auto trace = f.split_trace();
      const core::HcMixes result =
          detail::trace_hc_split_sinkhorn(f.mixes_ro(), f.scale_ro(), f.base_ro(), trace);
      append(blob, std::span<const std::uint32_t>(result.pre_bits));
      append(blob, std::span<const std::uint32_t>(result.post_bits));
      append(blob, std::span<const std::uint32_t>(result.comb_bits));
      append_split(blob, f);
      break;
    }
    case Entry::kHcPreTrace: {
      auto trace = f.pre_trace();
      detail::trace_hc_pre(f.residual_ro(), f.pre_ro(), f.pre_work(), f.out_d(), trace);
      append(blob, std::span<const std::uint16_t>(f.out.data(), kD));
      append(blob, std::span<const std::uint32_t>(f.t_collapsed.data(), kD));
      break;
    }
    case Entry::kHcPostTrace: {
      auto trace = f.post_trace();
      detail::trace_hc_post(f.post_x_ro(), f.residual_ro(), f.post_ro(), f.comb_ro(),
                            f.post_work(), f.out_hd(), trace);
      append(blob, std::span<const std::uint16_t>(f.out.data(), kResidual));
      append(blob, std::span<const std::uint32_t>(f.t_expanded.data(), kResidual));
      append(blob, std::span<const std::uint32_t>(f.t_mixed.data(), kResidual));
      append(blob, std::span<const std::uint32_t>(f.t_merged.data(), kResidual));
      break;
    }
  }
  return blob;
}

// One representative complete-preflight rejection per entry.
void run_rejection(Fixture& f, Entry entry) {
  switch (entry) {
    case Entry::kRmsNorm:
    case Entry::kRmsNormTrace: {
      core::RmsNormWorkspace work = f.rms_work();
      work.weighted_bits = work.weighted_bits.first(kD - 1);
      if (entry == Entry::kRmsNorm) {
        core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), work, f.out_d());
      } else {
        auto trace = f.rms_trace();
        detail::trace_rms_norm(f.rms_x_ro(), f.rms_weight_ro(), work, f.out_d(), trace);
      }
      break;
    }
    case Entry::kHcMixes: {
      core::HcParams params = f.params();
      params.fn_bits = params.fn_bits.first(kFn - 1);
      (void)core::hc_mixes(f.residual_ro(), params);
      break;
    }
    case Entry::kHcMixesTrace: {
      auto trace = f.mixes_trace();
      trace.linear_bits = trace.linear_bits.first(kMix - 1);
      (void)detail::trace_hc_mixes(f.residual_ro(), f.params(), trace);
      break;
    }
    case Entry::kHcSplit: {
      (void)core::hc_split_sinkhorn(f.mixes_ro(), f.scale_ro().first(2), f.base_ro());
      break;
    }
    case Entry::kHcSplitTrace: {
      auto trace = f.split_trace();
      trace.exp_bits = trace.exp_bits.first(kComb - 1);
      (void)detail::trace_hc_split_sinkhorn(f.mixes_ro(), f.scale_ro(), f.base_ro(), trace);
      break;
    }
    case Entry::kHcPre:
    case Entry::kHcPreTrace: {
      auto out = f.out_d().first(kD - 1);
      if (entry == Entry::kHcPre) {
        core::hc_pre(f.residual_ro(), f.pre_ro(), f.pre_work(), out);
      } else {
        auto trace = f.pre_trace();
        detail::trace_hc_pre(f.residual_ro(), f.pre_ro(), f.pre_work(), out, trace);
      }
      break;
    }
    case Entry::kHcPost:
    case Entry::kHcPostTrace: {
      auto out = f.out_hd().first(kResidual - 1);
      if (entry == Entry::kHcPost) {
        core::hc_post(f.post_x_ro(), f.residual_ro(), f.post_ro(), f.comb_ro(),
                      f.post_work(), out);
      } else {
        auto trace = f.post_trace();
        detail::trace_hc_post(f.post_x_ro(), f.residual_ro(), f.post_ro(), f.comb_ro(),
                              f.post_work(), out, trace);
      }
      break;
    }
  }
}

template <class Call, class Verify>
void run_preserving_inputs(Call call, Verify verify) {
  try {
    call();
  } catch (...) {
    verify();
    throw;
  }
  verify();
}

// A finite payload that overflows a late computation stage after preflight passed.
void run_runtime_failure(Fixture& f, Entry entry) {
  switch (entry) {
    case Entry::kRmsNorm:
    case Entry::kRmsNormTrace: {
      auto bad_x = f.rms_x;
      bad_x[kD - 1] = kBig16;
      const auto x_before = bad_x;
      run_preserving_inputs(
          [&] {
            if (entry == Entry::kRmsNorm) {
              core::rms_norm(std::span<const std::uint16_t>(bad_x), f.rms_weight_ro(),
                             f.rms_work(), f.out_d());
            } else {
              auto trace = f.rms_trace();
              detail::trace_rms_norm(std::span<const std::uint16_t>(bad_x), f.rms_weight_ro(),
                                     f.rms_work(), f.out_d(), trace);
            }
          },
          [&] { require(bad_x == x_before, "runtime failure changed the supplied input"); });
      break;
    }
    case Entry::kHcMixes:
    case Entry::kHcMixesTrace: {
      auto bad_residual = f.residual;
      bad_residual[kResidual - 1] = kBig16;
      const auto residual_before = bad_residual;
      run_preserving_inputs(
          [&] {
            if (entry == Entry::kHcMixes) {
              (void)core::hc_mixes(std::span<const std::uint16_t>(bad_residual), f.params());
            } else {
              auto trace = f.mixes_trace();
              (void)detail::trace_hc_mixes(std::span<const std::uint16_t>(bad_residual),
                                           f.params(), trace);
            }
          },
          [&] {
            require(bad_residual == residual_before,
                    "runtime failure changed the supplied input");
          });
      break;
    }
    case Entry::kHcSplit:
    case Entry::kHcSplitTrace: {
      auto bad_mixes = f.mixes;
      bad_mixes[kMix - 1] = kExp120;
      std::array<std::uint32_t, 3> bad_scale = {kOne, kOne, kExp120};
      const auto mixes_before = bad_mixes;
      const auto scale_before = bad_scale;
      run_preserving_inputs(
          [&] {
            if (entry == Entry::kHcSplit) {
              (void)core::hc_split_sinkhorn(std::span<const std::uint32_t>(bad_mixes), bad_scale,
                                            f.base_ro());
            } else {
              auto trace = f.split_trace();
              (void)detail::trace_hc_split_sinkhorn(std::span<const std::uint32_t>(bad_mixes),
                                                    bad_scale, f.base_ro(), trace);
            }
          },
          [&] {
            require(bad_mixes == mixes_before && bad_scale == scale_before,
                    "runtime failure changed the supplied inputs");
          });
      break;
    }
    case Entry::kHcPre:
    case Entry::kHcPreTrace: {
      auto bad_residual = f.residual;
      bad_residual[7] = kBig16;  // copy 0, last hidden column: overflows the collapse
      std::array<std::uint32_t, kH> bad_pre = {kExp120, kZero, kZero, kZero};
      const auto residual_before = bad_residual;
      const auto pre_before = bad_pre;
      run_preserving_inputs(
          [&] {
            if (entry == Entry::kHcPre) {
              core::hc_pre(std::span<const std::uint16_t>(bad_residual), bad_pre, f.pre_work(),
                           f.out_d());
            } else {
              auto trace = f.pre_trace();
              detail::trace_hc_pre(std::span<const std::uint16_t>(bad_residual), bad_pre,
                                   f.pre_work(), f.out_d(), trace);
            }
          },
          [&] {
            require(bad_residual == residual_before && bad_pre == pre_before,
                    "runtime failure changed the supplied inputs");
          });
      break;
    }
    case Entry::kHcPost:
    case Entry::kHcPostTrace: {
      auto bad_x = f.post_x;
      bad_x[kD - 1] = kBig16;
      std::array<std::uint32_t, kH> bad_post = {kExp120, kZero, kZero, kZero};
      const auto x_before = bad_x;
      const auto post_before = bad_post;
      run_preserving_inputs(
          [&] {
            if (entry == Entry::kHcPost) {
              core::hc_post(std::span<const std::uint16_t>(bad_x), f.residual_ro(), bad_post,
                            f.comb_ro(), f.post_work(), f.out_hd());
            } else {
              auto trace = f.post_trace();
              detail::trace_hc_post(std::span<const std::uint16_t>(bad_x), f.residual_ro(),
                                    bad_post, f.comb_ro(), f.post_work(), f.out_hd(), trace);
            }
          },
          [&] {
            require(bad_x == x_before && bad_post == post_before,
                    "runtime failure changed the supplied inputs");
          });
      break;
    }
  }
}

// ---------------------------------------------------------------------------
// Contract suite.

void success_writes_only_declared_prefixes() {
  {
    Fixture f;
    const Fixture before = f;
    core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), f.rms_work(), f.out_d());
    require(f.payloads_equal(before), "rms_norm changed a read-only payload");
    require(tail_is(f.normalized, kD, kFill32) && tail_is(f.weighted, kD, kFill32) &&
                tail_is(f.out, kD, kFill16),
            "rms_norm wrote beyond a declared prefix");
  }
  {
    Fixture f;
    core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), f.rms_work(), f.out_d());
    const std::array<std::uint16_t, kD> ordinary = {f.out[0], f.out[1], f.out[2], f.out[3],
                                                    f.out[4], f.out[5], f.out[6], f.out[7]};
    Fixture t;
    auto trace = t.rms_trace();
    const detail::RmsNormTrace snapshot = trace;
    detail::trace_rms_norm(t.rms_x_ro(), t.rms_weight_ro(), t.rms_work(), t.out_d(), trace);
    require(std::memcmp(&trace, &snapshot, sizeof(trace)) == 0,
            "trace_rms_norm rewrote its own descriptor");
    require(std::equal(ordinary.begin(), ordinary.end(), t.out.begin()),
            "trace_rms_norm output differs from the ordinary entry");
    require(tail_is(t.t_normalized, kD, kFill32) && tail_is(t.t_weighted, kD, kFill32),
            "trace_rms_norm wrote beyond a declared observation prefix");
  }
  {
    Fixture f;
    const Fixture before = f;
    const core::HcMixes ordinary = core::hc_mixes(f.residual_ro(), f.params());
    require(f.payloads_equal(before), "hc_mixes changed a read-only payload");
    Fixture t;
    auto trace = t.mixes_trace();
    const detail::HcMixesTrace snapshot = trace;
    const core::HcMixes observed = detail::trace_hc_mixes(t.residual_ro(), t.params(), trace);
    require(std::memcmp(&trace, &snapshot, sizeof(trace)) == 0,
            "trace_hc_mixes rewrote its own descriptor");
    require(ordinary.pre_bits == observed.pre_bits && ordinary.post_bits == observed.post_bits &&
                ordinary.comb_bits == observed.comb_bits,
            "trace_hc_mixes output differs from the ordinary entry");
    require(tail_is(t.t_linear, kMix, kFill32) && tail_is(t.t_mixes, kMix, kFill32) &&
                tail_is(t.t_exp, kComb, kFill32) &&
                tail_is(t.t_iteration_row_comb, kRowComb, kFill32),
            "trace_hc_mixes wrote beyond a declared observation prefix");
  }
  {
    Fixture f;
    const Fixture before = f;
    const core::HcMixes ordinary =
        core::hc_split_sinkhorn(f.mixes_ro(), f.scale_ro(), f.base_ro());
    require(f.payloads_equal(before), "hc_split_sinkhorn changed a read-only payload");
    Fixture t;
    auto trace = t.split_trace();
    const detail::SplitSinkhornTrace snapshot = trace;
    const core::HcMixes observed =
        detail::trace_hc_split_sinkhorn(t.mixes_ro(), t.scale_ro(), t.base_ro(), trace);
    require(std::memcmp(&trace, &snapshot, sizeof(trace)) == 0,
            "trace_hc_split_sinkhorn rewrote its own descriptor");
    require(ordinary.pre_bits == observed.pre_bits && ordinary.post_bits == observed.post_bits &&
                ordinary.comb_bits == observed.comb_bits,
            "trace_hc_split_sinkhorn output differs from the ordinary entry");
    require(tail_is(t.t_row_max, kH, kFill32) && tail_is(t.t_iteration_column_comb, kRowComb,
                                                        kFill32),
            "trace_hc_split_sinkhorn wrote beyond a declared observation prefix");
  }
  {
    Fixture f;
    const Fixture before = f;
    core::hc_pre(f.residual_ro(), f.pre_ro(), f.pre_work(), f.out_d());
    require(f.payloads_equal(before), "hc_pre changed a read-only payload");
    require(tail_is(f.collapsed, kD, kFill32) && tail_is(f.out, kD, kFill16),
            "hc_pre wrote beyond a declared prefix");
    Fixture t;
    auto trace = t.pre_trace();
    const detail::HcPreTrace snapshot = trace;
    detail::trace_hc_pre(t.residual_ro(), t.pre_ro(), t.pre_work(), t.out_d(), trace);
    require(std::memcmp(&trace, &snapshot, sizeof(trace)) == 0,
            "trace_hc_pre rewrote its own descriptor");
    require(std::equal(f.out.begin(), f.out.begin() + kD, t.out.begin()),
            "trace_hc_pre output differs from the ordinary entry");
    require(tail_is(t.t_collapsed, kD, kFill32),
            "trace_hc_pre wrote beyond a declared observation prefix");
  }
  {
    Fixture f;
    const Fixture before = f;
    core::hc_post(f.post_x_ro(), f.residual_ro(), f.post_ro(), f.comb_ro(), f.post_work(),
                  f.out_hd());
    require(f.payloads_equal(before), "hc_post changed a read-only payload");
    require(tail_is(f.expanded, kResidual, kFill32) && tail_is(f.mixed, kResidual, kFill32) &&
                tail_is(f.merged, kResidual, kFill32) && tail_is(f.out, kResidual, kFill16),
            "hc_post wrote beyond a declared prefix");
    Fixture t;
    auto trace = t.post_trace();
    const detail::HcPostTrace snapshot = trace;
    detail::trace_hc_post(t.post_x_ro(), t.residual_ro(), t.post_ro(), t.comb_ro(),
                          t.post_work(), t.out_hd(), trace);
    require(std::memcmp(&trace, &snapshot, sizeof(trace)) == 0,
            "trace_hc_post rewrote its own descriptor");
    require(std::equal(f.out.begin(), f.out.begin() + kResidual, t.out.begin()),
            "trace_hc_post output differs from the ordinary entry");
    require(tail_is(t.t_expanded, kResidual, kFill32) && tail_is(t.t_merged, kResidual, kFill32),
            "trace_hc_post wrote beyond a declared observation prefix");
  }
}

void late_position_rejections_are_atomic() {
  Fixture f;
  const auto check = [&](std::string_view label, auto call) {
    g_case_context = label;
    const Fixture before = f;
    rejects(call);
    require(f == before, std::string(label) + " changed caller storage");
  };
  const auto check_input = [&](std::string_view label, const auto& input, auto call) {
    g_case_context = label;
    const Fixture before = f;
    const auto input_before = input;
    rejects(call);
    require(f == before, std::string(label) + " changed caller storage");
    require(input == input_before, std::string(label) + " changed the supplied input");
  };

  {  // rms_norm late non-finite encodings.
    auto bad_x = f.rms_x;
    bad_x[kD - 1] = kInf16;
    check_input("rms x Inf", bad_x, [&] {
      core::rms_norm(std::span<const std::uint16_t>(bad_x), f.rms_weight_ro(), f.rms_work(),
                     f.out_d());
    });
    auto bad_w = f.rms_weight;
    bad_w[kD - 1] = kNaN16;
    check_input("rms weight NaN", bad_w, [&] {
      core::rms_norm(f.rms_x_ro(), std::span<const std::uint16_t>(bad_w), f.rms_work(),
                     f.out_d());
    });
  }
  {  // rms_norm length and capacity.
    check("rms short input", [&] {
      core::rms_norm(f.rms_x_ro().first(kD - 1), f.rms_weight_ro(), f.rms_work(), f.out_d());
    });
    std::array<std::uint16_t, kD + 1> long_weight{};
    long_weight.fill(kOne16);
    check_input("rms long weight", long_weight, [&] {
      core::rms_norm(f.rms_x_ro(), std::span<const std::uint16_t>(long_weight), f.rms_work(),
                     f.out_d());
    });
    check("rms short work", [&] {
      core::RmsNormWorkspace work = f.rms_work();
      work.normalized_bits = work.normalized_bits.first(kD - 1);
      core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), work, f.out_d());
    });
    check("rms short out", [&] {
      core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), f.rms_work(), f.out_d().first(kD - 1));
    });
    auto trace = f.rms_trace();
    const detail::RmsNormTrace trace_before = trace;
    check("rms short observation", [&] {
      auto short_trace = trace;
      short_trace.inverse_bits = short_trace.inverse_bits.first(0);
      detail::trace_rms_norm(f.rms_x_ro(), f.rms_weight_ro(), f.rms_work(), f.out_d(),
                             short_trace);
    });
    require(std::memcmp(&trace, &trace_before, sizeof(trace)) == 0,
            "rms short observation rewrote its descriptor");
  }
  {  // hc_mixes parameter and residual checks.
    auto bad_fn = f.fn;
    bad_fn[kFn - 1] = kInf;
    check_input("hc_mixes fn Inf", bad_fn, [&] {
      core::HcParams params = f.params();
      params.fn_bits = std::span<const std::uint32_t>(bad_fn);
      (void)core::hc_mixes(f.residual_ro(), params);
    });
    auto bad_base = f.base;
    bad_base[kMix - 1] = kNaN;
    check_input("hc_mixes base NaN", bad_base, [&] {
      core::HcParams params = f.params();
      params.base_bits = std::span<const std::uint32_t>(bad_base);
      (void)core::hc_mixes(f.residual_ro(), params);
    });
    auto bad_scale = f.scale;
    bad_scale[2] = kInf;
    check_input("hc_mixes scale Inf", bad_scale, [&] {
      core::HcParams params = f.params();
      params.scale_bits = std::span<const std::uint32_t>(bad_scale);
      (void)core::hc_mixes(f.residual_ro(), params);
    });
    auto bad_residual = f.residual;
    bad_residual[kResidual - 1] = kInf16;
    check_input("hc_mixes residual Inf", bad_residual, [&] {
      (void)core::hc_mixes(std::span<const std::uint16_t>(bad_residual), f.params());
    });
    core::HcParams short_fn = f.params();
    short_fn.fn_bits = short_fn.fn_bits.first(kFn - 1);
    check("hc_mixes short fn", [&] { (void)core::hc_mixes(f.residual_ro(), short_fn); });
    check("hc_mixes short residual",
          [&] { (void)core::hc_mixes(f.residual_ro().first(kResidual - 1), f.params()); });
    core::HcParams wrong_dim = f.params();
    wrong_dim.dim = kD + 1;
    check("hc_mixes dim mismatch", [&] { (void)core::hc_mixes(f.residual_ro(), wrong_dim); });
    core::HcParams zero_dim = f.params();
    zero_dim.dim = 0;
    check("hc_mixes zero dim", [&] { (void)core::hc_mixes(f.residual_ro(), zero_dim); });
  }
  {  // hc_split_sinkhorn checks.
    auto bad_mixes = f.mixes;
    bad_mixes[kMix - 1] = kInf;
    check_input("hc_split mixes Inf", bad_mixes, [&] {
      (void)core::hc_split_sinkhorn(std::span<const std::uint32_t>(bad_mixes), f.scale_ro(),
                                    f.base_ro());
    });
    auto bad_base = f.base;
    bad_base[kMix - 1] = kNaN;
    check_input("hc_split base NaN", bad_base, [&] {
      (void)core::hc_split_sinkhorn(f.mixes_ro(), f.scale_ro(),
                                    std::span<const std::uint32_t>(bad_base));
    });
    auto bad_scale = f.scale;
    bad_scale[2] = kInf;
    check_input("hc_split scale Inf", bad_scale, [&] {
      (void)core::hc_split_sinkhorn(f.mixes_ro(), std::span<const std::uint32_t>(bad_scale),
                                    f.base_ro());
    });
    check("hc_split short mixes", [&] {
      (void)core::hc_split_sinkhorn(f.mixes_ro().first(kMix - 1), f.scale_ro(), f.base_ro());
    });
    check("hc_split short scale", [&] {
      (void)core::hc_split_sinkhorn(f.mixes_ro(), f.scale_ro().first(2), f.base_ro());
    });
    check("hc_split short base", [&] {
      (void)core::hc_split_sinkhorn(f.mixes_ro(), f.scale_ro(), f.base_ro().first(kMix - 1));
    });
    auto trace = f.split_trace();
    const detail::SplitSinkhornTrace trace_before = trace;
    check("hc_split short observation", [&] {
      auto short_trace = trace;
      short_trace.shifted_bits = short_trace.shifted_bits.first(kComb - 1);
      (void)detail::trace_hc_split_sinkhorn(f.mixes_ro(), f.scale_ro(), f.base_ro(),
                                            short_trace);
    });
    require(std::memcmp(&trace, &trace_before, sizeof(trace)) == 0,
            "hc_split short observation rewrote its descriptor");
  }
  {  // hc_pre checks.
    auto bad_residual = f.residual;
    bad_residual[kResidual - 1] = kInf16;
    check_input("hc_pre residual Inf", bad_residual, [&] {
      core::hc_pre(std::span<const std::uint16_t>(bad_residual), f.pre_ro(), f.pre_work(),
                   f.out_d());
    });
    auto bad_pre = f.pre;
    bad_pre[kH - 1] = kInf;
    check_input("hc_pre Inf", bad_pre, [&] {
      core::hc_pre(f.residual_ro(), std::span<const std::uint32_t>(bad_pre), f.pre_work(),
                   f.out_d());
    });
    check("hc_pre ragged residual",
          [&] { core::hc_pre(f.residual_ro().first(kResidual - 1), f.pre_ro(), f.pre_work(),
                             f.out_d()); });
    check("hc_pre short out", [&] {
      core::hc_pre(f.residual_ro(), f.pre_ro(), f.pre_work(), f.out_d().first(kD - 1));
    });
    std::array<std::uint32_t, kH + 1> long_pre{};
    long_pre.fill(kHalf);
    check_input("hc_pre long coefficients", long_pre, [&] {
      core::hc_pre(f.residual_ro(), std::span<const std::uint32_t>(long_pre), f.pre_work(),
                   f.out_d());
    });
  }
  {  // hc_post checks.
    auto bad_x = f.post_x;
    bad_x[kD - 1] = kInf16;
    check_input("hc_post input Inf", bad_x, [&] {
      core::hc_post(std::span<const std::uint16_t>(bad_x), f.residual_ro(), f.post_ro(),
                    f.comb_ro(), f.post_work(), f.out_hd());
    });
    auto bad_post = f.post;
    bad_post[kH - 1] = kNaN;
    check_input("hc_post post NaN", bad_post, [&] {
      core::hc_post(f.post_x_ro(), f.residual_ro(), std::span<const std::uint32_t>(bad_post),
                    f.comb_ro(), f.post_work(), f.out_hd());
    });
    auto bad_comb = f.comb;
    bad_comb[kComb - 1] = kInf;
    check_input("hc_post comb Inf", bad_comb, [&] {
      core::hc_post(f.post_x_ro(), f.residual_ro(), f.post_ro(),
                    std::span<const std::uint32_t>(bad_comb), f.post_work(), f.out_hd());
    });
    check("hc_post comb length", [&] {
      core::hc_post(f.post_x_ro(), f.residual_ro(), f.post_ro(), f.comb_ro().first(kComb - 1),
                    f.post_work(), f.out_hd());
    });
    check("hc_post residual length", [&] {
      core::hc_post(f.post_x_ro(), f.residual_ro().first(kResidual - 1), f.post_ro(),
                    f.comb_ro(), f.post_work(), f.out_hd());
    });
    check("hc_post short out", [&] {
      core::hc_post(f.post_x_ro(), f.residual_ro(), f.post_ro(), f.comb_ro(), f.post_work(),
                    f.out_hd().first(kResidual - 1));
    });
    check("hc_post short work", [&] {
      core::HcPostWorkspace work = f.post_work();
      work.mixed_bits = work.mixed_bits.first(kResidual - 1);
      core::hc_post(f.post_x_ro(), f.residual_ro(), f.post_ro(), f.comb_ro(), work, f.out_hd());
    });
    auto trace = f.post_trace();
    const detail::HcPostTrace trace_before = trace;
    check("hc_post short observation", [&] {
      auto short_trace = trace;
      short_trace.merged_bits = short_trace.merged_bits.first(kResidual - 1);
      detail::trace_hc_post(f.post_x_ro(), f.residual_ro(), f.post_ro(), f.comb_ro(),
                            f.post_work(), f.out_hd(), short_trace);
    });
    require(std::memcmp(&trace, &trace_before, sizeof(trace)) == 0,
            "hc_post short observation rewrote its descriptor");
  }
}

void alias_rejections_are_atomic() {
  Fixture f;
  alignas(32) std::array<std::byte, 4096> arena{};
  const auto sp16 = [&](std::size_t offset, std::size_t count) {
    return std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(arena.data() + offset), count);
  };
  const auto sp32 = [&](std::size_t offset, std::size_t count) {
    return std::span<std::uint32_t>(
        reinterpret_cast<std::uint32_t*>(arena.data() + offset), count);
  };
  // Each case arranges its aliased bytes first, then snapshots both the fixture and
  // the whole arena, so a rejected call that wrote into either is detected.
  const auto check = [&](std::string_view label, auto call) {
    g_case_context = label;
    const Fixture before = f;
    const std::array<std::byte, 4096> arena_before = arena;
    rejects(call);
    require(f == before, std::string(label) + " changed caller storage");
    require(arena == arena_before, std::string(label) + " changed aliased arena storage");
  };

  std::memcpy(arena.data(), f.rms_x.data(), kD * sizeof(std::uint16_t));
  std::memcpy(arena.data() + 16, f.rms_weight.data(), kD * sizeof(std::uint16_t));
  check("rms work/read-only cross-width alias", [&] {
    core::RmsNormWorkspace work{sp32(0, kD), sp32(32, kD)};
    core::rms_norm(std::span<const std::uint16_t>(sp16(0, kD)),
                   std::span<const std::uint16_t>(sp16(16, kD)), work, sp16(64, kD));
  });
  check("rms out/read-only alias", [&] {
    core::rms_norm(std::span<const std::uint16_t>(sp16(0, kD)),
                   std::span<const std::uint16_t>(sp16(16, kD)), f.rms_work(), sp16(0, kD));
  });
  check("rms work/work alias", [&] {
    core::RmsNormWorkspace work{sp32(32, kD), sp32(36, kD)};
    core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), work, sp16(128, kD));
  });
  check("rms work/out alias", [&] {
    core::RmsNormWorkspace work{sp32(32, kD), sp32(64, kD)};
    core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), work, sp16(32, kD));
  });

  std::memcpy(arena.data() + 32, f.residual.data(), kResidual * sizeof(std::uint16_t));
  const std::span<const std::uint16_t> shared_residual(
      reinterpret_cast<const std::uint16_t*>(arena.data() + 32), kResidual);
  check("hc_post work/read-only alias", [&] {
    core::HcPostWorkspace work{sp32(32, kResidual), f.mixed, f.merged};
    core::hc_post(f.post_x_ro(), shared_residual, f.post_ro(), f.comb_ro(), work, f.out_hd());
  });
  check("hc_post out/read-only alias", [&] {
    core::hc_post(f.post_x_ro(), shared_residual, f.post_ro(), f.comb_ro(), f.post_work(),
                  sp16(32, kResidual));
  });

  std::memcpy(arena.data() + 32, f.pre.data(), kH * sizeof(std::uint32_t));
  const std::span<const std::uint32_t> shared_pre(
      reinterpret_cast<const std::uint32_t*>(arena.data() + 32), kH);
  check("hc_pre observation/read-only alias", [&] {
    auto trace = f.pre_trace();
    trace.collapsed_bits = sp32(32, kD);
    detail::trace_hc_pre(f.residual_ro(), shared_pre, f.pre_work(), f.out_d(), trace);
  });

  std::memcpy(arena.data() + 32, f.residual.data(), kResidual * sizeof(std::uint16_t));
  check("hc_mixes observation/read-only alias", [&] {
    auto trace = f.mixes_trace();
    trace.mean_bits = sp32(32, 1);
    (void)detail::trace_hc_mixes(shared_residual, f.params(), trace);
  });

  bool detected = false;
  try {
    check("arena negative control", [&] {
      arena[64] = std::byte{0x00};
      throw std::invalid_argument("deliberate write before rejection");
    });
  } catch (const std::runtime_error&) {
    detected = true;
  }
  require(detected, "aliased arena storage assertion missed a deliberate write");
}

void adjacent_and_shared_readonly_storage_are_accepted() {
  Fixture f;
  {  // Two work prefixes exactly adjacent inside one buffer.
    std::array<std::uint32_t, 2 * kD> adjacent{};
    adjacent.fill(kFill32);
    core::RmsNormWorkspace work{{adjacent.data(), kD}, {adjacent.data() + kD, kD}};
    core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), work, f.out_d());
  }
  {  // One read-only payload supplied twice for two inputs is legal sharing.
    core::rms_norm(f.rms_x_ro(), f.rms_x_ro(), f.rms_work(), f.out_d());
  }
  {  // hc_post accepts an x prefix that overlaps the read-only residual.
    core::hc_post(std::span<const std::uint16_t>(f.residual.data(), kD), f.residual_ro(),
                  f.post_ro(), f.comb_ro(), f.post_work(), f.out_hd());
  }
  {  // A workspace prefix and the formal output directly adjacent in one arena.
    alignas(8) std::array<std::byte, 8 + kD * 4 + kD * 2 + 8> arena{};
    arena.fill(std::byte{0xA5});
    auto collapsed = std::span<std::uint32_t>(
        reinterpret_cast<std::uint32_t*>(arena.data() + 8), kD);
    auto out = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(arena.data() + 8 + kD * 4), kD);
    core::HcPreWorkspace work{collapsed};
    core::hc_pre(f.residual_ro(), f.pre_ro(), work, out);
    const bool lead = std::all_of(arena.begin(), arena.begin() + 8,
                                  [](std::byte value) { return value == std::byte{0xA5}; });
    const bool trail = std::all_of(arena.end() - 8, arena.end(),
                                   [](std::byte value) { return value == std::byte{0xA5}; });
    require(lead && trail, "hc_pre wrote outside directly adjacent work/output storage");
  }
}

void runtime_failures_keep_formal_storage() {
  for (const Entry entry : kAllEntries) {
    Fixture f;
    const Fixture before = f;
    g_case_context = entry_name(entry);
    rejects([&] { run_runtime_failure(f, entry); });
    require(f.payloads_equal(before),
            std::string(entry_name(entry)) + " runtime failure changed a read-only payload");
    require(f.formal_equal(before),
            std::string(entry_name(entry)) + " runtime failure changed a formal output or trace");
    require(f.tails_intact(0),
            std::string(entry_name(entry)) + " runtime failure touched a non-effective tail");
  }
}

void certification_budget_exhaustion_is_atomic() {
  Fixture f;
  const Fixture before = f;
  g_case_context = "hc_mixes budget";
  rejects_budget([&] {
    auto trace = f.mixes_trace();
    (void)detail::trace_hc_mixes(f.residual_ro(), f.params(), trace, 0);
  });
  require(f == before, "hc_mixes budget exhaustion changed storage");
  g_case_context = "hc_split budget";
  rejects_budget([&] {
    auto trace = f.split_trace();
    (void)detail::trace_hc_split_sinkhorn(f.mixes_ro(), f.scale_ro(), f.base_ro(), trace, 0);
  });
  require(f == before, "split budget exhaustion changed storage");
  (void)detail::trace_hc_mixes(f.residual_ro(), f.params(), f.mixes_trace());
  (void)detail::trace_hc_split_sinkhorn(f.mixes_ro(), f.scale_ro(), f.base_ro(),
                                        f.split_trace());
}

void parameters_are_non_owning_and_payload_changes_are_visible() {
  Fixture f;
  const core::HcParams params = f.params();
  const core::HcMixes first = core::hc_mixes(f.residual_ro(), params);
  f.fn[0] = kTwo;
  const core::HcMixes second = core::hc_mixes(f.residual_ro(), params);
  require(!(first.pre_bits == second.pre_bits && first.post_bits == second.post_bits &&
            first.comb_bits == second.comb_bits),
          "mutating a borrowed parameter payload was not visible");
  const core::HcParams copy = params;
  require(copy.fn_bits.data() == params.fn_bits.data() &&
              copy.fn_bits.size() == params.fn_bits.size(),
          "HcParams copy did not reuse the borrowed payload");
  std::array<std::uint32_t, kFn> poisoned{};
  poisoned.fill(kOne);
  poisoned.back() = kInf;
  core::HcParams unchecked{kD, {poisoned.data(), kFn}, {f.scale.data(), 3},
                           {f.base.data(), kMix}};
  g_case_context = "non-owning invalid payload";
  rejects([&] { (void)core::hc_mixes(f.residual_ro(), unchecked); });
}

void check_mhc_range_extremes() {
  detail::check_mhc_range(0x1000, 4, 4);
  detail::check_mhc_range(0x1000, 8, 2);
  detail::check_mhc_range(0x1000, 0, 4);
  g_case_context = "range width zero";
  rejects([] { detail::check_mhc_range(0x1000, 4, 0); });
  g_case_context = "range address overflow";
  rejects([] {
    detail::check_mhc_range(std::numeric_limits<std::uintptr_t>::max(), 1,
                            sizeof(std::uint32_t));
  });
  g_case_context = "range byte count overflow";
  rejects([] {
    detail::check_mhc_range(0, std::numeric_limits<std::size_t>::max(), sizeof(std::uint32_t));
  });
  g_case_context = "range address near limit";
  rejects([] {
    detail::check_mhc_range(std::numeric_limits<std::uintptr_t>::max() - 1, 4,
                            sizeof(std::uint64_t));
  });
  g_case_context = "range all extremes";
  rejects([] {
    detail::check_mhc_range(std::numeric_limits<std::uintptr_t>::max(),
                            std::numeric_limits<std::size_t>::max(),
                            std::numeric_limits<std::size_t>::max());
  });
}

void allocation_counter_positive_control() {
  g_allocation_count.store(0, std::memory_order_relaxed);
  g_count_allocations.store(true, std::memory_order_relaxed);
  // Indirect calls cannot be elided the way a direct `new int`/`delete` pair can,
  // and keep the compiler from reasoning about the replaced allocator.
  void* (*volatile allocate)(std::size_t) = &::operator new;
  void (*volatile release)(void*) noexcept = &::operator delete;
  void* probe = allocate(16);
  release(probe);
  g_count_allocations.store(false, std::memory_order_relaxed);
  require(g_allocation_count.load(std::memory_order_relaxed) >= 1,
          "allocation counter failed its positive control");
}

void trace_success_paths_do_not_allocate() {
  Fixture f;
  without_allocations([&] {
    auto trace = f.rms_trace();
    detail::trace_rms_norm(f.rms_x_ro(), f.rms_weight_ro(), f.rms_work(), f.out_d(), trace);
  });
  without_allocations([&] {
    auto trace = f.mixes_trace();
    (void)detail::trace_hc_mixes(f.residual_ro(), f.params(), trace);
  });
  without_allocations([&] {
    auto trace = f.split_trace();
    (void)detail::trace_hc_split_sinkhorn(f.mixes_ro(), f.scale_ro(), f.base_ro(), trace);
  });
  without_allocations([&] {
    auto trace = f.pre_trace();
    detail::trace_hc_pre(f.residual_ro(), f.pre_ro(), f.pre_work(), f.out_d(), trace);
  });
  without_allocations([&] {
    auto trace = f.post_trace();
    detail::trace_hc_post(f.post_x_ro(), f.residual_ro(), f.post_ro(), f.comb_ro(),
                          f.post_work(), f.out_hd(), trace);
  });
}

void require_subnormal_landings() {
  {  // rms_norm lands a nonzero BF16/FP32 subnormal in normalized/weighted/output.
    Fixture f;
    core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), f.rms_work(), f.out_d());
    Fixture t;
    auto trace = t.rms_trace();
    detail::trace_rms_norm(t.rms_x_ro(), t.rms_weight_ro(), t.rms_work(), t.out_d(), trace);
    require(has_nonzero_bf16_subnormal(std::span<const std::uint16_t>(f.out.data(), kD)) ||
                has_nonzero_fp32_subnormal(
                    std::span<const std::uint32_t>(t.t_normalized.data(), kD)),
            "rms_norm fixture produced no nonzero subnormal landing");
  }
  {  // hc_mixes and hc_split_sinkhorn land a nonzero subnormal exponential.
    Fixture t;
    auto mixes_trace = t.mixes_trace();
    (void)detail::trace_hc_mixes(t.residual_ro(), t.params(), mixes_trace);
    require(has_nonzero_fp32_subnormal(std::span<const std::uint32_t>(t.t_exp.data(), kComb)),
            "hc_mixes fixture produced no nonzero subnormal exponential");
    Fixture s;
    auto split = s.split_trace();
    (void)detail::trace_hc_split_sinkhorn(s.mixes_ro(), s.scale_ro(), s.base_ro(), split);
    require(has_nonzero_fp32_subnormal(std::span<const std::uint32_t>(s.t_exp.data(), kComb)),
            "hc_split_sinkhorn fixture produced no nonzero subnormal exponential");
  }
  {  // hc_pre and hc_post land a nonzero BF16 subnormal in the formal output.
    Fixture f;
    core::hc_pre(f.residual_ro(), f.pre_ro(), f.pre_work(), f.out_d());
    require(has_nonzero_bf16_subnormal(std::span<const std::uint16_t>(f.out.data(), kD)),
            "hc_pre fixture produced no nonzero subnormal landing");
    Fixture g;
    core::hc_post(g.post_x_ro(), g.residual_ro(), g.post_ro(), g.comb_ro(), g.post_work(),
                  g.out_hd());
    require(has_nonzero_bf16_subnormal(std::span<const std::uint16_t>(g.out.data(), kResidual)),
            "hc_post fixture produced no nonzero subnormal landing");
  }
}

void full_span_and_work_tail_boundaries() {
  Fixture f;
  alignas(8) std::array<std::byte, 512> arena{};
  arena.fill(std::byte{0xA5});
  const auto a32 = [&](std::size_t offset, std::size_t count) {
    return std::span<std::uint32_t>(
        reinterpret_cast<std::uint32_t*>(arena.data() + offset), count);
  };
  const auto a16 = [&](std::size_t offset, std::size_t count) {
    return std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(arena.data() + offset), count);
  };
  const auto untouched = [&](std::size_t offset, std::size_t bytes) {
    return std::all_of(arena.begin() + static_cast<std::ptrdiff_t>(offset),
                       arena.begin() + static_cast<std::ptrdiff_t>(offset + bytes),
                       [](std::byte value) { return value == std::byte{0xA5}; });
  };

  {  // Observation prefixes disjoint while the complete observation spans overlap.
    arena.fill(std::byte{0xA5});
    std::array<std::uint32_t, 1> mean{}, denominator{}, inverse{};
    detail::RmsNormTrace trace{{mean.data(), 1}, {denominator.data(), 1}, {inverse.data(), 1},
                               {a32(0, 16).data(), 16}, {a32(32, 16).data(), 16}};
    const Fixture before = f;
    const std::array<std::byte, 512> arena_before = arena;
    g_case_context = "observation full-span overlap";
    rejects([&] {
      detail::trace_rms_norm(f.rms_x_ro(), f.rms_weight_ro(), f.rms_work(), f.out_d(), trace);
    });
    require(f == before && arena == arena_before,
            "observation full-span overlap changed caller storage");
  }
  {  // Work prefix clear of the effective output but inside its complete span.
    arena.fill(std::byte{0xA5});
    core::RmsNormWorkspace work{a32(16, kD), {f.weighted.data(), kD}};
    const Fixture before = f;
    const std::array<std::byte, 512> arena_before = arena;
    g_case_context = "work prefix/output full-span overlap";
    rejects([&] { core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), work, a16(0, 32)); });
    require(f == before && arena == arena_before,
            "work prefix/output full-span overlap changed caller storage");
  }
  {  // Work prefix clear of the effective observation but inside its complete span.
    arena.fill(std::byte{0xA5});
    std::array<std::uint32_t, 1> mean{}, denominator{}, inverse{};
    detail::RmsNormTrace trace{{mean.data(), 1}, {denominator.data(), 1}, {inverse.data(), 1},
                               {a32(0, 16).data(), 16}, {a32(80, kD).data(), kD}};
    core::RmsNormWorkspace work{a32(32, kD), {f.weighted.data(), kD}};
    const Fixture before = f;
    const std::array<std::byte, 512> arena_before = arena;
    g_case_context = "work prefix/observation full-span overlap";
    rejects([&] {
      detail::trace_rms_norm(f.rms_x_ro(), f.rms_weight_ro(), work, f.out_d(), trace);
    });
    require(f == before && arena == arena_before,
            "work prefix/observation full-span overlap changed caller storage");
  }
  {  // Two workspaces whose non-effective tails overlap are legal.
    arena.fill(std::byte{0xA5});
    core::RmsNormWorkspace work{a32(0, 16), a32(32, 16)};
    core::rms_norm(f.rms_x_ro(), f.rms_weight_ro(), work, f.out_d());
    require(untouched(64, 64) && tail_is(f.out, kD, kFill16),
            "overlapping work tails wrote beyond the declared spans");
  }
  {  // A work tail may cover the complete output span; every observation tail stays.
    arena.fill(std::byte{0xA5});
    std::array<std::uint32_t, 1 + 2> mean{}, denominator{}, inverse{};
    std::array<std::uint32_t, kD + 2> normalized_obs{}, weighted_obs{}, weighted_work{};
    mean.fill(kFill32);
    denominator.fill(kFill32);
    inverse.fill(kFill32);
    normalized_obs.fill(kFill32);
    weighted_obs.fill(kFill32);
    weighted_work.fill(kFill32);
    detail::RmsNormTrace trace{{mean.data(), 1}, {denominator.data(), 1}, {inverse.data(), 1},
                               {normalized_obs.data(), kD}, {weighted_obs.data(), kD}};
    core::RmsNormWorkspace work{a32(0, 16), {weighted_work.data(), kD}};
    detail::trace_rms_norm(f.rms_x_ro(), f.rms_weight_ro(), work, a16(32, 16), trace);
    require(untouched(48, 16) && untouched(64, 64),
            "legal work/output tail overlap wrote outside the effective prefixes");
    require(tail_is(mean, 1, kFill32) && tail_is(denominator, 1, kFill32) &&
                tail_is(inverse, 1, kFill32) && tail_is(normalized_obs, kD, kFill32) &&
                tail_is(weighted_obs, kD, kFill32) && tail_is(weighted_work, kD, kFill32),
            "successful call wrote a workspace or observation tail");
  }
}

void run_contract_suite() {
  success_writes_only_declared_prefixes();
  late_position_rejections_are_atomic();
  alias_rejections_are_atomic();
  adjacent_and_shared_readonly_storage_are_accepted();
  full_span_and_work_tail_boundaries();
  runtime_failures_keep_formal_storage();
  certification_budget_exhaustion_is_atomic();
  parameters_are_non_owning_and_payload_changes_are_visible();
  check_mhc_range_extremes();
  allocation_counter_positive_control();
  trace_success_paths_do_not_allocate();
  require_subnormal_landings();
}

// ---------------------------------------------------------------------------
// Environment suite.

constexpr unsigned kRoundMask = 0x6000u;
constexpr unsigned kFtz = 0x8000u;
constexpr unsigned kDaz = 0x0040u;
constexpr unsigned kFlags = 0x003Fu;
constexpr unsigned kMasks = 0x1F80u;

struct CsrGuard {
  unsigned saved;
  explicit CsrGuard(unsigned value) : saved(value) {}
  CsrGuard(const CsrGuard&) = delete;
  CsrGuard& operator=(const CsrGuard&) = delete;
  ~CsrGuard() { _mm_setcsr(saved); }
};

unsigned canonical_csr(unsigned saved) {
  return (saved & ~(kRoundMask | kFtz | kDaz | kFlags)) | kMasks;
}

void environment_is_preserved_and_output_equals_baseline() {
  const unsigned saved = _mm_getcsr();
  const CsrGuard guard(saved);

  std::array<std::vector<std::uint32_t>, kEntries> baseline;
  _mm_setcsr(canonical_csr(saved));
  for (std::size_t i = 0; i < kEntries; ++i) {
    Fixture f;
    baseline[i] = run_entry(f, kAllEntries[i]);
  }

  constexpr std::array<unsigned, 4> kRoundings = {0x0000u, 0x2000u, 0x4000u, 0x6000u};
  constexpr std::array<unsigned, 4> kFlush = {0x0000u, kFtz, kDaz, kFtz | kDaz};
  constexpr std::array<unsigned, 2> kSticky = {0x0000u, kFlags};

  for (const unsigned rounding : kRoundings) {
    for (const unsigned flush : kFlush) {
      for (const unsigned sticky : kSticky) {
        const unsigned setting =
            (canonical_csr(saved) & ~(kRoundMask | kFtz | kDaz | kFlags)) | rounding | flush |
            sticky;
        _mm_setcsr(setting);
        require(_mm_getcsr() == setting, "MXCSR setup failed");

        for (std::size_t i = 0; i < kEntries; ++i) {
          Fixture f;
          const Fixture before = f;
          const std::vector<std::uint32_t> observed = run_entry(f, kAllEntries[i]);
          require(_mm_getcsr() == setting,
                  std::string(entry_name(kAllEntries[i])) + " changed MXCSR on success");
          require(observed == baseline[i],
                  std::string(entry_name(kAllEntries[i])) +
                      " encoding depends on the floating-point environment");
          require(f.payloads_equal(before), std::string(entry_name(kAllEntries[i])) +
                                                " changed an input under an environment");
          require(f.tails_intact(entry_out_prefix(kAllEntries[i])),
                  std::string(entry_name(kAllEntries[i])) +
                      " wrote a storage tail under an environment");
        }

        for (std::size_t i = 0; i < kEntries; ++i) {
          Fixture f;
          const Fixture before = f;
          rejects([&] { run_rejection(f, kAllEntries[i]); });
          require(_mm_getcsr() == setting,
                  std::string(entry_name(kAllEntries[i])) +
                      " changed MXCSR on parameter rejection");
          require(f == before, std::string(entry_name(kAllEntries[i])) +
                                   " parameter rejection changed storage under an environment");
        }

        for (const Entry entry : kAllEntries) {
          Fixture f;
          const Fixture before = f;
          rejects([&] { run_runtime_failure(f, entry); });
          require(_mm_getcsr() == setting,
                  std::string(entry_name(entry)) + " changed MXCSR on runtime failure");
          require(f.formal_equal(before) && f.payloads_equal(before) && f.tails_intact(0),
                  std::string(entry_name(entry)) +
                      " runtime failure changed formal storage under an environment");
        }

        {
          Fixture f;
          const Fixture before = f;
          rejects_budget([&] {
            auto trace = f.mixes_trace();
            (void)detail::trace_hc_mixes(f.residual_ro(), f.params(), trace, 0);
          });
          require(_mm_getcsr() == setting, "trace_hc_mixes changed MXCSR on budget exhaustion");
          require(f == before, "trace_hc_mixes budget exhaustion changed storage");
        }
        {
          Fixture f;
          const Fixture before = f;
          rejects_budget([&] {
            auto trace = f.split_trace();
            (void)detail::trace_hc_split_sinkhorn(f.mixes_ro(), f.scale_ro(), f.base_ro(), trace,
                                                  0);
          });
          require(_mm_getcsr() == setting,
                  "trace_hc_split_sinkhorn changed MXCSR on budget exhaustion");
          require(f == before, "trace_hc_split_sinkhorn budget exhaustion changed storage");
        }
      }
    }
  }
}

void run_environment_suite() {
  require_subnormal_landings();
  environment_is_preserved_and_output_equals_baseline();
}

}  // namespace

// ---------------------------------------------------------------------------
// Allocation counting (matches the existing consumer convention). Ordinary entry
// allocation probes live in the public consumer; these overrides only back the
// observation-entry probes above.

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocation_count.fetch_add(1, std::memory_order_relaxed);
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

void* operator new(std::size_t size, std::align_val_t alignment) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocation_count.fetch_add(1, std::memory_order_relaxed);
  void* pointer = nullptr;
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), size == 0 ? 1 : size) == 0)
    return pointer;
  throw std::bad_alloc();
}

void* operator new[](std::size_t size, std::align_val_t alignment) {
  return ::operator new(size, alignment);
}
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }

int main(int argc, char** argv) {
  std::string_view suite;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument = argv[i];
    if (argument == "--suite" && i + 1 < argc) {
      suite = argv[++i];
    } else if (argument == "--suite=contract") {
      suite = "contract";
    } else if (argument == "--suite=environment") {
      suite = "environment";
    } else {
      std::cerr << "mhc_contract: unknown argument '" << argument << "'\n";
      return 2;
    }
  }
  if (suite.empty()) {
    std::cerr << "usage: mhc_contract --suite {contract|environment}\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      run_contract_suite();
      std::cout << "P0036 mHC scalar contract suite passed\n";
    } else if (suite == "environment") {
      run_environment_suite();
      std::cout << "P0036 mHC scalar environment suite passed\n";
    } else {
      std::cerr << "mhc_contract: unknown suite '" << suite << "'\n";
      return 2;
    }
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0036 mHC scalar " << suite << " suite: " << error.what() << '\n';
    return 1;
  }
}
