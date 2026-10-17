// P0032 public-header consumer for the single-token full MoE.
//
// The consumer links only df_core and its production dependencies and includes
// only public headers; it proves the guarantees a caller can observe directly:
// success without dynamic allocation, aligned and ordinary allocation probes as
// positive controls, atomic parameter rejection, prefix-only writes, adjacent
// writable ranges, read-only sharing between the branches and MXCSR preservation.
// The private observation entry is covered by the executor suites instead.

#include "df/core/full_moe.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>
#endif

namespace {

namespace core = df::core;
namespace quant = df::quant;

constexpr std::uint16_t kFill16 = 0xA5A5u;
constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;
constexpr std::uint8_t kFill8 = 0xA5u;
constexpr unsigned kStatusMask = 0x3Fu;

std::atomic<std::size_t> g_allocation_count{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

template <class Call>
void rejects(Call call) {
  bool rejected = false;
  try {
    call();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "expected std::invalid_argument");
}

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
          "successful full MoE allocated storage");
}

// N=8, D=H=32, zero weights under zero gate projections: every branch output is
// exactly the BF16 zero the selected experts and the shared expert must produce,
// so the joined and final result are exactly zero without a reference oracle.
struct Fixture {
  static constexpr std::size_t kD = 32;
  static constexpr std::size_t kH = 32;
  static constexpr std::size_t kN = 8;
  // Routed FP4 scales hold N*K/32 codes; shared FP8 scales hold one code per
  // 32-by-32 weight block, so (H/32)*(D/32).
  static constexpr std::size_t kWords = kH * kD / 32;
  static constexpr std::size_t kSharedWords = (kH / 32) * (kD / 32);

  std::array<std::uint16_t, kD> input{};
  std::array<std::uint16_t, kN * kD> gate_weights{};
  std::array<std::uint32_t, kN> bias{};
  std::array<std::uint32_t, kN> bias_vl{};
  std::array<std::uint8_t, kH * kD / 2> w1{};
  std::array<std::uint8_t, kH * kD / 2> w3{};
  std::array<std::uint8_t, kD * kH / 2> w2{};
  // Routed FP4 weights hold two codes per byte (N*K/2) while shared FP8 weights
  // hold one byte per element (N*K); routed scales are N*K/32 and shared scales
  // are one code per 32-by-32 weight block.
  std::array<std::uint8_t, kWords> s1{};
  std::array<std::uint8_t, kWords> s3{};
  std::array<std::uint8_t, kWords> s2{};
  std::array<std::uint8_t, kH * kD> shared_w1{};
  std::array<std::uint8_t, kH * kD> shared_w3{};
  std::array<std::uint8_t, kD * kH> shared_w2{};
  std::array<std::uint8_t, kSharedWords> shared_s1{};
  std::array<std::uint8_t, kSharedWords> shared_s3{};
  std::array<std::uint8_t, kSharedWords> shared_s2{};
  std::array<core::RoutedExpert, kN> experts{};

  std::array<std::uint32_t, kN + 2> linear{}, temp{}, softplus{}, score{}, selection{};
  std::array<std::uint8_t, kD + 2> input_codes{};
  std::array<std::uint8_t, kD / 32 + 2> input_scales{};
  std::array<std::uint16_t, kH + 2> expert_gate{}, expert_up{}, expert_hidden{};
  std::array<std::uint8_t, kH + 2> hidden_codes{};
  std::array<std::uint8_t, kH / 32 + 2> hidden_scales{};
  std::array<std::uint16_t, kD + 2> expert_output{};
  std::array<std::uint32_t, kD + 2> accumulator{};
  std::array<std::uint8_t, kD + 2> shared_input_codes{};
  std::array<std::uint8_t, kD / 32 + 2> shared_input_scales{};
  std::array<std::uint16_t, kH + 2> shared_gate{}, shared_up{}, shared_hidden{};
  std::array<std::uint8_t, kH + 2> shared_hidden_codes{};
  std::array<std::uint8_t, kH / 32 + 2> shared_hidden_scales{};
  std::array<std::uint32_t, kD + 2> routed_bits{}, merged{};
  std::array<std::uint16_t, kD + 2> shared_output{}, out{};

  Fixture() {
    input.fill(0x3F80u);
    for (std::size_t i = 0; i < 6; ++i) bias[i] = 0x3F800000u;
    for (std::size_t i = 2; i < kN; ++i) bias_vl[i] = 0x3F800000u;
    s1.fill(127); s2.fill(127); s3.fill(127);
    shared_s1.fill(127); shared_s2.fill(127); shared_s3.fill(127);
    refresh_experts();
    fill_destinations();
  }

  void refresh_experts() {
    for (auto& expert : experts)
      expert = {{kH, kD, w1, s1}, {kD, kH, w2, s2}, {kH, kD, w3, s3}};
  }

  void fill_destinations() {
    linear.fill(kFill32); temp.fill(kFill32); softplus.fill(kFill32);
    score.fill(kFill32); selection.fill(kFill32);
    input_codes.fill(kFill8); input_scales.fill(kFill8);
    expert_gate.fill(kFill16); expert_up.fill(kFill16); expert_hidden.fill(kFill16);
    hidden_codes.fill(kFill8); hidden_scales.fill(kFill8);
    expert_output.fill(kFill16); accumulator.fill(kFill32);
    shared_input_codes.fill(kFill8); shared_input_scales.fill(kFill8);
    shared_gate.fill(kFill16); shared_up.fill(kFill16); shared_hidden.fill(kFill16);
    shared_hidden_codes.fill(kFill8); shared_hidden_scales.fill(kFill8);
    routed_bits.fill(kFill32); shared_output.fill(kFill16); merged.fill(kFill32);
    out.fill(kFill16);
  }

  core::GateMatrix matrix() const { return {kN, kD, gate_weights}; }
  quant::SharedExpertMatrix shared1() const { return {kH, kD, shared_w1, shared_s1}; }
  quant::SharedExpertMatrix shared2() const { return {kD, kH, shared_w2, shared_s2}; }
  quant::SharedExpertMatrix shared3() const { return {kH, kD, shared_w3, shared_s3}; }

  core::FullMoEWorkspace workspace() {
    return {{{linear, temp, softplus, score, selection},
             {input_codes, input_scales, expert_gate, expert_up, expert_hidden, hidden_codes,
              hidden_scales},
             expert_output, accumulator},
            {shared_input_codes, shared_input_scales, shared_gate, shared_up, shared_hidden,
             shared_hidden_codes, shared_hidden_scales},
            routed_bits, shared_output, merged};
  }

  void run(bool image = false) {
    core::full_moe(input, matrix(), bias, experts, shared1(), shared2(), shared3(), workspace(),
                   out, image, image ? std::optional(bias_vl) : std::nullopt);
  }

  bool same_storage(const Fixture& other) const {
    const bool read_only =
        input == other.input && gate_weights == other.gate_weights && bias == other.bias &&
        bias_vl == other.bias_vl && w1 == other.w1 && w2 == other.w2 && w3 == other.w3 &&
        s1 == other.s1 && s2 == other.s2 && s3 == other.s3 && shared_w1 == other.shared_w1 &&
        shared_w2 == other.shared_w2 && shared_w3 == other.shared_w3 &&
        shared_s1 == other.shared_s1 && shared_s2 == other.shared_s2 &&
        shared_s3 == other.shared_s3;
    const bool work =
        linear == other.linear && temp == other.temp && softplus == other.softplus &&
        score == other.score && selection == other.selection &&
        input_codes == other.input_codes && input_scales == other.input_scales &&
        expert_gate == other.expert_gate && expert_up == other.expert_up &&
        expert_hidden == other.expert_hidden && hidden_codes == other.hidden_codes &&
        hidden_scales == other.hidden_scales && expert_output == other.expert_output &&
        accumulator == other.accumulator &&
        shared_input_codes == other.shared_input_codes &&
        shared_input_scales == other.shared_input_scales &&
        shared_gate == other.shared_gate && shared_up == other.shared_up &&
        shared_hidden == other.shared_hidden &&
        shared_hidden_codes == other.shared_hidden_codes &&
        shared_hidden_scales == other.shared_hidden_scales &&
        routed_bits == other.routed_bits && shared_output == other.shared_output &&
        merged == other.merged && out == other.out;
    return read_only && work;
  }

  static std::vector<std::array<std::uintptr_t, 6>> descriptor_state(
      std::span<const core::RoutedExpert> values) {
    std::vector<std::array<std::uintptr_t, 6>> state;
    for (const auto& expert : values) {
      for (const quant::ExpertMatrix matrix : {expert.w1, expert.w2, expert.w3}) {
        state.push_back({matrix.n, matrix.k,
                         reinterpret_cast<std::uintptr_t>(matrix.w_packed.data()),
                         matrix.w_packed.size(),
                         reinterpret_cast<std::uintptr_t>(matrix.scale_b.data()),
                         matrix.scale_b.size()});
      }
    }
    return state;
  }

  auto descriptor_state() const { return descriptor_state(experts); }

  void require_tails() const {
    const auto tail_is = [](const auto& values, std::size_t prefix, auto fill) {
      return std::all_of(values.begin() + prefix, values.end(),
                         [=](auto value) { return value == fill; });
    };
    require(tail_is(linear, kN, kFill32) && tail_is(input_codes, kD, kFill8) &&
                tail_is(input_scales, kD / 32, kFill8) &&
                tail_is(expert_gate, kH, kFill16) && tail_is(expert_hidden, kH, kFill16) &&
                tail_is(hidden_scales, kH / 32, kFill8) &&
                tail_is(expert_output, kD, kFill16) && tail_is(accumulator, kD, kFill32) &&
                tail_is(routed_bits, kD, kFill32) && tail_is(shared_output, kD, kFill16) &&
                tail_is(merged, kD, kFill32) && tail_is(out, kD, kFill16),
            "full MoE changed a destination tail");
  }
};

void ordinary_success_is_allocation_free_and_keeps_environment() {
  Fixture fixture;
  const unsigned saved = _mm_getcsr();
  constexpr unsigned kControl = 0xE040u;
  for (const unsigned mode : {0u, 0x4000u, 0x2000u, 0x6000u, 0x8000u, 0x40u, 0x8040u,
                              0xFFFFFFFFu}) {
    for (const unsigned status : {0u, kStatusMask}) {
      fixture.fill_destinations();
      unsigned setting = (saved & ~kControl & ~kStatusMask) | 0x1F80u | status;
      if (mode == 0xFFFFFFFFu) setting &= ~0x400u;
      else setting |= mode;
      _mm_setcsr(setting);
      without_allocations([&] { fixture.run(); });
      require(_mm_getcsr() == setting, "full MoE changed MXCSR");
      const auto zero32 = [](auto value) { return value == 0; };
      const auto zero16 = [](auto value) { return value == 0; };
      require(std::all_of(fixture.routed_bits.begin(),
                          fixture.routed_bits.begin() + Fixture::kD, zero32) &&
                  std::all_of(fixture.shared_output.begin(),
                              fixture.shared_output.begin() + Fixture::kD, zero16) &&
                  std::all_of(fixture.merged.begin(), fixture.merged.begin() + Fixture::kD,
                              zero32) &&
                  std::all_of(fixture.out.begin(), fixture.out.begin() + Fixture::kD, zero16),
              "zero full-MoE boundaries mismatch");
      fixture.require_tails();
    }
  }
  _mm_setcsr(saved);
}

void image_and_text_selection_are_both_accepted() {
  Fixture fixture;
  fixture.fill_destinations();
  without_allocations([&] { fixture.run(false); });
  const auto text = fixture.out;
  fixture.fill_destinations();
  without_allocations([&] { fixture.run(true); });
  require(fixture.out == text, "image and text runs of one fixture differ");
}

void parameter_rejections_are_atomic() {
  Fixture fixture;
  const auto check = [&](auto call, std::string_view label) {
    const Fixture before = fixture;
    const auto descriptors = fixture.descriptor_state();
    rejects(call);
    require(fixture.same_storage(before),
            std::string(label) + " rejection changed storage");
    require(fixture.descriptor_state() == descriptors,
            std::string(label) + " rejection changed a caller descriptor");
  };
  check([&] {
    auto bad = fixture.shared1();
    bad.n = 64;
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts, bad,
                   fixture.shared2(), fixture.shared3(), fixture.workspace(), fixture.out);
  }, "shared H mismatch");
  check([&] {
    auto bad = fixture.shared3();
    bad.k = 64;
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), bad, fixture.workspace(), fixture.out);
  }, "shared D mismatch");
  check([&] {
    auto bad = fixture.shared2();
    bad.scale_b = bad.scale_b.first(bad.scale_b.size() - 1);
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), bad, fixture.shared3(), fixture.workspace(), fixture.out);
  }, "shared scale length");
  check([&] {
    auto bad = fixture.shared2();
    bad.w_codes = {};
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), bad, fixture.shared3(), fixture.workspace(), fixture.out);
  }, "shared weight length");
  check([&] {
    auto work = fixture.workspace();
    work.routed_bits = work.routed_bits.first(Fixture::kD - 1);
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "routed_bits capacity");
  check([&] {
    auto work = fixture.workspace();
    work.shared_output = work.shared_output.first(Fixture::kD - 1);
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "shared_output capacity");
  check([&] {
    auto work = fixture.workspace();
    work.merged_bits = work.merged_bits.first(Fixture::kD - 1);
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "merged capacity");
  check([&] {
    auto work = fixture.workspace();
    work.shared.hidden_codes = work.shared.hidden_codes.first(Fixture::kH - 1);
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "shared work capacity");
  check([&] {
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(),
                   fixture.workspace(), std::span(fixture.out).first(Fixture::kD - 1));
  }, "out capacity");
  auto invalid_text = fixture.bias;
  invalid_text.back() = 0x7F800000u;
  const auto text_before = invalid_text;
  check([&] {
    core::full_moe(fixture.input, fixture.matrix(), invalid_text, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(),
                   fixture.workspace(), fixture.out, true, fixture.bias_vl);
  }, "unused text bias");
  require(invalid_text == text_before, "rejection changed the supplied text bias");
  auto invalid_vision = fixture.bias_vl;
  invalid_vision.back() = 0x7F800000u;
  const auto vision_before = invalid_vision;
  check([&] {
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(),
                   fixture.workspace(), fixture.out, false, invalid_vision);
  }, "unused vision bias");
  require(invalid_vision == vision_before, "rejection changed the supplied vision bias");
  auto bad_expert = fixture.experts;
  const auto check_experts = [&](std::string_view label) {
    const auto descriptors = Fixture::descriptor_state(bad_expert);
    check([&] {
      core::full_moe(fixture.input, fixture.matrix(), fixture.bias, bad_expert, fixture.shared1(),
                     fixture.shared2(), fixture.shared3(), fixture.workspace(), fixture.out);
    }, label);
    require(Fixture::descriptor_state(bad_expert) == descriptors,
            "rejection changed the supplied expert descriptors");
  };
  bad_expert[7].w1.w_packed = bad_expert[7].w1.w_packed.first(
      bad_expert[7].w1.w_packed.size() - 1);
  check_experts("unselected expert payload length");
  bad_expert = fixture.experts;
  bad_expert[7].w2.k += 32;
  check_experts("unselected expert matrix relation");
  bad_expert = fixture.experts;
  bad_expert[6].w3.scale_b = bad_expert[6].w3.scale_b.first(
      bad_expert[6].w3.scale_b.size() - 1);
  check_experts("unselected expert scale length");
  check([&] {
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias,
                   std::span<const core::RoutedExpert>(fixture.experts).first(Fixture::kN - 1),
                   fixture.shared1(), fixture.shared2(), fixture.shared3(),
                   fixture.workspace(), fixture.out);
  }, "expert count");
  auto bad_shared = fixture.shared2();
  bad_shared.w_codes = {};
  check([&] {
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), bad_shared, fixture.shared3(), fixture.workspace(),
                   fixture.out);
  }, "shared weight payload deleted");
  auto bad_shared_n = fixture.shared1();
  bad_shared_n.n = 64;
  check([&] {
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts, bad_shared_n,
                   fixture.shared2(), fixture.shared3(), fixture.workspace(), fixture.out);
  }, "shared H disagrees with routed H");
  fixture.input.back() = 0x7F80u;
  check([&] { fixture.run(); }, "nonfinite input");
  fixture.input.back() = 0x3F80u;
  fixture.shared_w2.back() = 0x7Fu;
  check([&] { fixture.run(); }, "NaN shared weight");
  fixture.shared_w2.back() = 0u;
  fixture.shared_s2.back() = 0xFFu;
  check([&] { fixture.run(); }, "NaN shared scale");
}

void cross_branch_aliases_reject() {
  Fixture fixture;
  const auto check = [&](auto call, std::string_view label) {
    const Fixture before = fixture;
    rejects(call);
    require(fixture.same_storage(before), std::string(label) + " changed storage");
  };
  check([&] {
    auto work = fixture.workspace();
    work.routed_bits = fixture.merged;
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "routed_bits/merged alias");
  check([&] {
    auto work = fixture.workspace();
    work.routed_bits = std::span<std::uint32_t>(fixture.merged).subspan(1, Fixture::kD);
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "routed_bits/merged shifted overlap");
  check([&] {
    auto work = fixture.workspace();
    work.routed_bits = std::span<std::uint32_t>(fixture.accumulator).first(Fixture::kD);
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "routed_bits/routed workspace alias");
  check([&] {
    auto work = fixture.workspace();
    work.merged_bits = {};
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "empty merged capacity");
  check([&] {
    auto work = fixture.workspace();
    work.shared.input_codes = std::span<std::uint8_t>(fixture.shared_w1).first(Fixture::kD);
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "shared workspace/read-only alias");
  check([&] {
    auto work = fixture.workspace();
    work.shared.hidden = std::span<std::uint16_t>(fixture.gate_weights).first(Fixture::kH);
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "shared workspace/read-only gate alias");
  check([&] {
    auto work = fixture.workspace();
    work.routed_bits = {};
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "empty routed_bits capacity");
  check([&] {
    auto work = fixture.workspace();
    work.routed.accumulator_bits = fixture.merged;
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts,
                   fixture.shared1(), fixture.shared2(), fixture.shared3(), work, fixture.out);
  }, "routed workspace/merged alias");
}

void adjacent_and_readonly_sharing_are_accepted() {
  Fixture fixture;
  auto shared_experts = fixture.experts;
  shared_experts[5].w1 = shared_experts[0].w1;
  std::array<std::uint32_t, Fixture::kD * 2 + 2> adjacent{};
  adjacent.fill(kFill32);
  std::array<std::uint16_t, Fixture::kD * 2 + 2> joined{};
  joined.fill(kFill16);
  auto work = fixture.workspace();
  work.routed_bits = std::span<std::uint32_t>(adjacent).first(Fixture::kD);
  work.merged_bits = std::span<std::uint32_t>(adjacent).subspan(Fixture::kD, Fixture::kD);
  const auto out = std::span<std::uint16_t>(joined).subspan(Fixture::kD, Fixture::kD);
  core::full_moe(fixture.input, fixture.matrix(), fixture.bias, shared_experts, fixture.shared1(),
                 fixture.shared2(), fixture.shared3(), work, out);
  require(adjacent.back() == kFill32 && joined.back() == kFill16 &&
              joined[Fixture::kD - 1] == kFill16,
          "adjacent full-MoE storage changed outside the declared prefixes");

  auto shared_w3 = fixture.shared3();
  shared_w3.w_codes = fixture.shared_w1;
  shared_w3.scale_b = fixture.shared_s1;
  fixture.fill_destinations();
  core::full_moe(fixture.input, fixture.matrix(), fixture.bias, fixture.experts, fixture.shared1(),
                 fixture.shared2(), shared_w3, fixture.workspace(), fixture.out);
  require(std::all_of(fixture.out.begin(), fixture.out.begin() + Fixture::kD,
                      [](auto value) { return value == 0; }),
          "read-only shared matrices mishandled");
}

void runtime_failures_keep_the_formal_output() {
  Fixture fixture;
  const auto out_before = fixture.out;
  const auto merged_before = fixture.merged;
  const auto shared_output_before = fixture.shared_output;
  fixture.input.fill(0x7F7Fu);
  fixture.w1.fill(0xEEu);
  fixture.s1.fill(254u);
  fixture.w3.fill(0x22u);
  fixture.s3.fill(127u);
  fixture.refresh_experts();
  rejects([&] { fixture.run(); });
  require(fixture.out == out_before, "routed runtime failure changed the formal output");
  require(fixture.merged == merged_before && fixture.shared_output == shared_output_before,
          "routed runtime failure changed a joined or shared boundary");
}

void metadata_precedes_poisoned_contents() {
#if defined(__SANITIZE_ADDRESS__)
  Fixture fixture;
  const Fixture before = fixture;
  auto invalid = fixture.experts;
  invalid[7].w1.w_packed = invalid[7].w1.w_packed.first(invalid[7].w1.w_packed.size() - 1);
  const auto poison = [](const void* pointer, std::size_t bytes) {
    ASAN_POISON_MEMORY_REGION(pointer, bytes);
  };
  poison(fixture.input.data(), sizeof(fixture.input));
  poison(fixture.gate_weights.data(), sizeof(fixture.gate_weights));
  poison(fixture.bias.data(), sizeof(fixture.bias));
  poison(fixture.w1.data(), sizeof(fixture.w1));
  poison(fixture.s1.data(), sizeof(fixture.s1));
  poison(fixture.w2.data(), sizeof(fixture.w2));
  poison(fixture.shared_w1.data(), sizeof(fixture.shared_w1));
  poison(fixture.shared_s1.data(), sizeof(fixture.shared_s1));
  poison(fixture.shared_w2.data(), sizeof(fixture.shared_w2));
  rejects([&] {
    core::full_moe(fixture.input, fixture.matrix(), fixture.bias, invalid, fixture.shared1(),
                   fixture.shared2(), fixture.shared3(), fixture.workspace(), fixture.out);
  });
  ASAN_UNPOISON_MEMORY_REGION(fixture.input.data(), sizeof(fixture.input));
  ASAN_UNPOISON_MEMORY_REGION(fixture.gate_weights.data(), sizeof(fixture.gate_weights));
  ASAN_UNPOISON_MEMORY_REGION(fixture.bias.data(), sizeof(fixture.bias));
  ASAN_UNPOISON_MEMORY_REGION(fixture.w1.data(), sizeof(fixture.w1));
  ASAN_UNPOISON_MEMORY_REGION(fixture.s1.data(), sizeof(fixture.s1));
  ASAN_UNPOISON_MEMORY_REGION(fixture.w2.data(), sizeof(fixture.w2));
  ASAN_UNPOISON_MEMORY_REGION(fixture.shared_w1.data(), sizeof(fixture.shared_w1));
  ASAN_UNPOISON_MEMORY_REGION(fixture.shared_s1.data(), sizeof(fixture.shared_s1));
  ASAN_UNPOISON_MEMORY_REGION(fixture.shared_w2.data(), sizeof(fixture.shared_w2));
  require(fixture.same_storage(before), "poisoned metadata rejection changed storage");
#endif
}

}  // namespace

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

void allocation_probe() {
  for (bool aligned : {false, true}) {
    bool detected = false;
    try {
      without_allocations([&] {
        if (aligned) {
          void* pointer = ::operator new(1, std::align_val_t{64});
          ::operator delete(pointer, std::align_val_t{64});
        } else {
          void* pointer = ::operator new(1);
          ::operator delete(pointer);
        }
      });
    } catch (const std::runtime_error&) {
      detected = true;
    }
    require(detected && g_allocation_count.load(std::memory_order_relaxed) == 1,
            "allocation probe failed to detect a control allocation");
  }
}

int main() {
  try {
    allocation_probe();
    ordinary_success_is_allocation_free_and_keeps_environment();
    image_and_text_selection_are_both_accepted();
    parameter_rejections_are_atomic();
    cross_branch_aliases_reject();
    adjacent_and_readonly_sharing_are_accepted();
    runtime_failures_keep_the_formal_output();
    metadata_precedes_poisoned_contents();
    std::cout << "P0032 public full MoE consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0032 public full MoE consumer: " << error.what() << '\n';
    return 1;
  }
}
