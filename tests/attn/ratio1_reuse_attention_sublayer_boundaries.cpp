// P0066 incremental boundary probes; old numerical suites are not rerun.
#include "ratio1_reuse_attention_sublayer_detail.h"
#include "ratio1_reuse_attention_sublayer_production_fixture.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

namespace {
using namespace ratio1_reuse_sublayer_test;
namespace detail = df::attn::detail;
using Params = attn::Ratio1ReuseAttentionSublayerParams;
using Work = attn::Ratio1ReuseAttentionSublayerWorkspace;
using Out = attn::Ratio1ReuseAttentionSublayerBuffers;
using Trace = detail::Ratio1ReuseAttentionSublayerTrace;
std::size_t checks = 0;

void require(bool value, const char* message) {
  ++checks;
  if (!value) throw std::runtime_error(message);
}

struct StateIdentity {
  std::uint32_t position;
  const void* data;
  std::size_t size;
  bool operator==(const StateIdentity&) const = default;
};
StateIdentity identity(const Fixture& f) {
  return {f.base.state.next_position, f.base.state.swa_bf16.data(),
          f.base.state.swa_bf16.size()};
}

bool reads_equal(const Fixture& f, const Fixture& before) {
  return f.residual == before.residual && f.incoming == before.incoming &&
         f.fn == before.fn && f.scale == before.scale && f.bias == before.bias &&
         f.norm == before.norm && f.base.external_equal(before.base);
}
bool formal_equal(const Fixture& f, const Fixture& before) {
  return f.base.state_equal(before.base) && f.output == before.output &&
         f.base.output_equal(before.base) &&
         f.trace_collapsed == before.trace_collapsed &&
         f.trace_normalized == before.trace_normalized &&
         f.trace_hidden == before.trace_hidden;
}
bool all_equal(const Fixture& f, const Fixture& before) {
  return reads_equal(f, before) && formal_equal(f, before) &&
         f.pre == before.pre && f.norm_a == before.norm_a &&
         f.norm_b == before.norm_b && f.post_a == before.post_a &&
         f.post_b == before.post_b && f.post_c == before.post_c &&
         f.collapsed == before.collapsed && f.normalized == before.normalized &&
         f.base.workspace_equal(before.base) &&
         f.base.base.trace_equal(before.base.base);
}

auto invoke(Fixture& f, Params params, Work work, Out out, const Trace* trace,
            unsigned budget = 12288) {
  const unsigned saved = _mm_getcsr();
  try {
    auto result = detail::evaluate_ratio1_reuse_attention_sublayer_step(
        f.residual, f.incoming, f.base.p, f.base.state, f.base.shared(),
        f.base.selection(), params, work, out, trace,
        f.base.shape_value<detail::Ratio1ReuseAttentionShape>(), budget);
    require(_mm_getcsr() == saved, "success changed complete MXCSR");
    return result;
  } catch (...) {
    require(_mm_getcsr() == saved, "failure changed complete MXCSR");
    throw;
  }
}
auto invoke(Fixture& f, bool observed, unsigned budget = 12288) {
  const Trace trace = f.trace<Trace>();
  return invoke(f, f.params(), f.workspace(), f.out(),
                observed ? &trace : nullptr, budget);
}

template <class Mutate>
void rejects(Mutate mutate, bool observed = true) {
  Fixture f;
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.out();
  auto trace = f.trace<Trace>();
  mutate(f, params, work, out, trace);
  const Fixture before = f;
  const StateIdentity state = identity(f);
  bool rejected = false;
  try { (void)invoke(f, params, work, out, observed ? &trace : nullptr); }
  catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "invalid storage or material was accepted");
  require(identity(f) == state && all_equal(f, before),
          "external rejection changed caller storage");
}

void capacity_contract() {
  for (unsigned role = 0; role < 15; ++role) {
    for (const bool observed : {false, true}) {
      if (!observed && role >= 11 && role <= 13) continue;
      rejects([&](Fixture& f, Params&, Work& w, Out& o, Trace& t) {
        const auto shorten = [](auto& span, std::size_t needed) {
          span = span.first(needed - 1);
        };
        switch (role) {
          case 0: shorten(w.pre.collapsed_bits, f.d); break;
          case 1: shorten(w.norm.normalized_bits, f.d); break;
          case 2: shorten(w.norm.weighted_bits, f.d); break;
          case 3: shorten(w.post.expanded_bits, f.length); break;
          case 4: shorten(w.post.mixed_bits, f.length); break;
          case 5: shorten(w.post.merged_bits, f.length); break;
          case 6: shorten(w.collapsed_bf16, f.d); break;
          case 7: shorten(w.normalized_bf16, f.d); break;
          case 8: shorten(o.residual_bf16, f.length); break;
          case 9: shorten(o.current_kv_bf16, f.base.shape.head_dim); break;
          case 10: shorten(f.base.state.swa_bf16,
                           f.base.local_rows_after * f.base.shape.head_dim); break;
          case 11: shorten(t.collapsed_bf16, f.d); break;
          case 12: shorten(t.normalized_bf16, f.d); break;
          case 13: shorten(t.attention_hidden_bf16, f.d); break;
          default: shorten(w.attention.hidden_bf16, f.d); break;
        }
      }, observed);
    }
  }
}

void alias_contract() {
  for (unsigned role = 0; role < 14; ++role) {
    rejects([&](Fixture& f, Params& p, Work& w, Out& o, Trace& t) {
      switch (role) {
        case 0: o.residual_bf16 = f.residual; break;
        case 1: o.current_kv_bf16 = std::span(f.output).first(f.base.shape.head_dim); break;
        case 2: t.collapsed_bf16 = std::span(f.output).first(f.d); break;
        case 3: t.normalized_bf16 = t.collapsed_bf16; break;
        case 4: t.attention_hidden_bf16 = f.base.state.swa_bf16.first(f.d); break;
        case 5: w.collapsed_bf16 = w.normalized_bf16; break;
        case 6: w.normalized_bf16 = w.attention.hidden_bf16.first(f.d); break;
        case 7: w.pre.collapsed_bits = w.norm.normalized_bits; break;
        case 8: p.norm_weight = std::span<const std::uint16_t>(f.normalized).first(f.d); break;
        case 9: p.norm_weight = f.base.state.swa_bf16.first(f.d); break;
        case 10: o.current_kv_bf16 = f.base.state.swa_bf16; break;
        case 11: w.attention.current_kv_bf16 = o.current_kv_bf16; break;
        case 12: w.post.expanded_bits = w.post.mixed_bits; break;
        default: w.collapsed_bf16 = f.base.state.swa_bf16.first(f.d); break;
      }
    });
  }
  for (const auto& address : std::array{
           std::array<std::uintptr_t, 3>{
               std::numeric_limits<std::uintptr_t>::max() - 3, 64, 2},
           std::array<std::uintptr_t, 3>{
               16, std::numeric_limits<std::uintptr_t>::max(), 2}}) {
    bool rejected = false;
    try {
      detail::check_ratio1_reuse_attention_range(address[0], address[1], address[2]);
    } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "integer address overflow accepted");
  }
  detail::check_ratio1_reuse_attention_range(16, 64, 2);
}

struct Page {
  void* data;
  std::size_t size;
  explicit Page(int protection, std::size_t minimum = 0) {
    const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    size = std::max(page, ((minimum + page - 1) / page) * page);
    data = ::mmap(nullptr, size, protection, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (data == MAP_FAILED) throw std::runtime_error("mmap failed");
  }
  ~Page() { ::munmap(data, size); }
  Page(const Page&) = delete;
  Page& operator=(const Page&) = delete;
};

void metadata_before_payload() {
  Page inaccessible(PROT_NONE);
  Fixture f;
  const auto before = f;
  auto params = f.params();
  params.hc.base_bits = params.hc.base_bits.first(params.hc.base_bits.size() - 1);
  const auto residual = std::span<const std::uint16_t>(
      static_cast<const std::uint16_t*>(inaccessible.data), f.length);
  bool rejected = false;
  try {
    (void)detail::evaluate_ratio1_reuse_attention_sublayer_step(
        residual, f.incoming, f.base.p, f.base.state, f.base.shared(),
        f.base.selection(), params, f.workspace(), f.out(), nullptr,
        f.base.shape_value<detail::Ratio1ReuseAttentionShape>());
  } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected && all_equal(f, before), "metadata did not precede payload");
}

void selected_only_pages() {
  const Shape shape{32, 32, 1, 64, 1, 32};
  const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  const std::size_t rows = page / (shape.head_dim / 16) + 512;
  Fixture f(shape, static_cast<std::uint32_t>(rows - 1));
  const auto original = f.base.shared();
  Page packed(PROT_READ | PROT_WRITE, original.main_packed.size());
  Page scales(PROT_READ | PROT_WRITE, original.main_scales.size());
  std::copy(original.main_packed.begin(), original.main_packed.end(),
            static_cast<std::uint8_t*>(packed.data));
  std::copy(original.main_scales.begin(), original.main_scales.end(),
            static_cast<std::uint8_t*>(scales.data));
  require(::mprotect(packed.data, page, PROT_NONE) == 0 &&
          ::mprotect(scales.data, page, PROT_NONE) == 0, "mprotect failed");
  const attn::Ratio1ReuseAttentionSharedHistory shared{
      {static_cast<std::uint8_t*>(packed.data), original.main_packed.size()},
      {static_cast<std::uint8_t*>(scales.data), original.main_scales.size()}};
  const Fixture before = f;
  (void)detail::evaluate_ratio1_reuse_attention_sublayer_step(
      f.residual, f.incoming, f.base.p, f.base.state, shared,
      f.base.selection(), f.params(), f.workspace(), f.out(), nullptr,
      f.base.shape_value<detail::Ratio1ReuseAttentionShape>());
  require(f.base.state.next_position == f.base.p + 1 && reads_equal(f, before),
          "selected-only consumption failed");
  const auto scale_offset = static_cast<std::size_t>(f.base.selection().selected[0]) *
                            (shape.head_dim / 16);
  static_cast<std::uint8_t*>(scales.data)[scale_offset] = 0;
  f.base.state.next_position = f.base.p;
  const Fixture rejected_before = f;
  bool rejected = false;
  try {
    (void)detail::evaluate_ratio1_reuse_attention_sublayer_step(
        f.residual, f.incoming, f.base.p, f.base.state, shared,
        f.base.selection(), f.params(), f.workspace(), f.out(), nullptr,
        f.base.shape_value<detail::Ratio1ReuseAttentionShape>());
  } catch (const std::invalid_argument&) { rejected = true; }
  require(rejected && all_equal(f, rejected_before),
          "selected invalid scale did not reject before writes");
}

void checked_success(Fixture& f, bool observed) {
  const Fixture before = f;
  const auto state = identity(f);
  (void)invoke(f, observed);
  require(reads_equal(f, before), "success changed external inputs");
  require(identity(f).data == state.data && identity(f).size == state.size,
          "success rebound state storage");
  const auto tail = [](const auto& values, std::size_t used, const auto& old) {
    return std::equal(values.begin() + used, values.end(), old.begin() + used);
  };
  require(tail(f.output, f.length, before.output) &&
          tail(f.base.base.current_kv_out, f.base.shape.head_dim,
               before.base.base.current_kv_out) &&
          tail(f.base.swa, f.base.window_used() * f.base.shape.head_dim,
               before.base.swa), "success changed protected tails");
  if (observed) {
    require(tail(f.trace_collapsed, f.d, before.trace_collapsed) &&
            tail(f.trace_normalized, f.d, before.trace_normalized) &&
            tail(f.trace_hidden, f.d, before.trace_hidden), "trace tail changed");
  } else {
    require(f.trace_collapsed == before.trace_collapsed &&
            f.trace_normalized == before.trace_normalized &&
            f.trace_hidden == before.trace_hidden, "ordinary wrote observations");
  }
}

void failure_and_retry(bool observed, bool exhaustion) {
  const Shape shape{32, 32, 1, 64, 1, 32};
  Fixture f(shape, 1);
  Fixture expected(shape, 1);
  auto& weights = f.base.base.base.wo_b_codes;
  auto& scales = f.base.base.base.wo_b_scales;
  const auto saved_weights = weights;
  const auto saved_scales = scales;
  if (!exhaustion) {
    std::fill(weights.begin(), weights.end(), std::uint8_t{0x7E});
    std::fill(scales.begin(), scales.end(), std::uint8_t{0xFE});
  }
  const Fixture before = f;
  const auto state = identity(f);
  std::string message;
  try { (void)invoke(f, observed, exhaustion ? 1 : 12288); }
  catch (const std::invalid_argument& error) {
    require(!exhaustion, "exhaustion reported external invalid argument");
    message = error.what();
  } catch (const std::runtime_error& error) { message = error.what(); }
  require(!message.empty(), "runtime failure did not occur");
  require(exhaustion ? message.find("did not converge") != std::string::npos
                     : message.find("hidden must be finite") != std::string::npos,
          "failure did not reach requested stage");
  if (!exhaustion) {
    require(std::any_of(f.base.workspace().hidden_bf16.begin(),
                       f.base.workspace().hidden_bf16.begin() + f.d,
                       [](auto bits) { return (bits & 0x7F80u) == 0x7F80u; }),
            "late failure did not produce nonfinite hidden");
  }
  require(identity(f) == state && reads_equal(f, before) && formal_equal(f, before),
          "runtime failure changed formal state/output/trace or read material");
  weights = saved_weights;
  scales = saved_scales;
  const auto actual_pre = invoke(f, observed).next_pre_bits;
  const auto wanted_pre = invoke(expected, observed).next_pre_bits;
  require(actual_pre == wanted_pre && formal_equal(f, expected),
          "retry differs from clean path");
}

// Fixed finite material that fails inside hc_post and can be repaired for a
// same-state retry; the calibrated constants are recorded with the scratch probe.
struct HcPostOverflowMaterial {
  std::vector<std::uint8_t> codes, scales;
  std::array<std::uint32_t, 4> post_bias;
  std::uint32_t post_scale;

  explicit HcPostOverflowMaterial(Fixture& f)
      : codes(f.base.base.base.wo_b_codes),
        scales(f.base.base.base.wo_b_scales),
        post_bias{},
        post_scale(f.scale[1]) {
    for (std::size_t row = 0; row < post_bias.size(); ++row) {
      post_bias[row] = f.bias[kH + row];
    }
    auto& target = f.base.base.base.wo_b_codes;
    std::fill(target.begin(), target.end(), std::uint8_t{0});
    for (std::size_t index = 0;
         index < f.base.shape.groups * f.base.shape.o_rank; ++index) {
      target[index] = 0x7E;
    }
    std::fill(f.base.base.base.wo_b_scales.begin(),
              f.base.base.base.wo_b_scales.end(), std::uint8_t{230});
    for (std::size_t row = 0; row < post_bias.size(); ++row) {
      f.bias[kH + row] = 0x42D00000u;
    }
    f.scale[1] = 0;
  }

  void restore(Fixture& f) const {
    f.base.base.base.wo_b_codes = codes;
    f.base.base.base.wo_b_scales = scales;
    for (std::size_t row = 0; row < post_bias.size(); ++row) {
      f.bias[kH + row] = post_bias[row];
    }
    f.scale[1] = post_scale;
  }
};

void hc_post_rejection(bool observed) {
  const unsigned environment = _mm_getcsr();
  Fixture f;
  const HcPostOverflowMaterial material(f);
  const Fixture before = f;
  const StateIdentity state = identity(f);
  std::string message;
  bool rejected = false;
  try { (void)invoke(f, observed); }
  catch (const std::invalid_argument& error) {
    rejected = true;
    message = error.what();
  }
  require(_mm_getcsr() == environment, "hc_post rejection changed the environment");
  require(rejected, "finite hc_post overflow material was accepted");
  require(message.find("expanded value") != std::string::npos,
          "rejection did not come from hc_post expanded arithmetic");
  const auto hidden = f.base.workspace().hidden_bf16;
  require(hidden.size() >= f.d && (hidden[0] & 0x7F80u) != 0x7F80u &&
              (hidden[0] & 0x7FFFu) >= 0x7F00u,
          "finite overflowing hidden did not reach hc_post");
  require(identity(f) == state && reads_equal(f, before) && formal_equal(f, before),
          "hc_post rejection changed formal state/output/observation or inputs");
  material.restore(f);
  const auto actual_pre = invoke(f, observed).next_pre_bits;
  require(_mm_getcsr() == environment, "hc_post retry changed the environment");
  Fixture expected;
  const auto wanted_pre = invoke(expected, observed).next_pre_bits;
  require(_mm_getcsr() == environment, "hc_post expectation changed the environment");
  require(actual_pre == wanted_pre && formal_equal(f, expected),
          "retry after material repair differs from the clean path");
}

void hc_post_contract() {
  const unsigned original = _mm_getcsr();
  try {
    for (unsigned mode : {0u, 0x2000u, 0x4000u, 0x6000u, 0x8000u, 0x40u,
                          0x8040u, 0x2020u}) {
      const unsigned setting = (original & ~0xE07Fu) | mode | 0x1F80u;
      for (bool observed : {false, true}) {
        _mm_setcsr(setting);
        hc_post_rejection(observed);
        require(_mm_getcsr() == setting, "hc_post case changed MXCSR");
      }
    }
  } catch (...) { _mm_setcsr(original); throw; }
  _mm_setcsr(original);
}

void per_call_environment() {
  const unsigned original = _mm_getcsr();
  try {
    for (unsigned mode : {0u, 0x2000u, 0x4000u, 0x6000u, 0x8000u, 0x40u,
                          0x8040u, 0x2020u}) {
      const unsigned setting = (original & ~0xE07Fu) | mode | 0x1F80u;
      for (bool observed : {false, true}) {
        Fixture f(Shape{32, 32, 1, 64, 1, 32}, 1);
        _mm_setcsr(setting);
        checked_success(f, observed);
        rejects([](Fixture&, Params& p, Work&, Out&, Trace&) {
          p.norm_weight = p.norm_weight.first(p.norm_weight.size() - 1);
        }, observed);
        failure_and_retry(observed, false);
        failure_and_retry(observed, true);
        require(_mm_getcsr() == setting, "environment case changed MXCSR");
      }
    }
  } catch (...) { _mm_setcsr(original); throw; }
  _mm_setcsr(original);
}

void storage_contract() {
  capacity_contract();
  alias_contract();
  metadata_before_payload();
  selected_only_pages();
  Fixture adjacent;
  std::vector<std::uint16_t> contiguous(adjacent.d * 2);
  auto work = adjacent.workspace();
  work.collapsed_bf16 = std::span(contiguous).first(adjacent.d);
  work.normalized_bf16 = std::span(contiguous).subspan(adjacent.d);
  auto params = adjacent.params();
  params.hc.scale_bits = std::span<const std::uint32_t>(adjacent.incoming).first(3);
  (void)invoke(adjacent, params, work, adjacent.out(), nullptr);
  require(adjacent.base.state.next_position == adjacent.base.p + 1,
          "adjacent writes or shared readonly material rejected");
  for (bool observed : {false, true}) {
    Fixture f;
    checked_success(f, observed);
    failure_and_retry(observed, false);
    failure_and_retry(observed, true);
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 || std::string_view(argv[1]) != "--suite") return 2;
  try {
    const std::string_view suite = argv[2];
    if (suite == "storage") storage_contract();
    else if (suite == "alias") alias_contract();
    else if (suite == "environment") per_call_environment();
    else if (suite == "hc-post") hc_post_contract();
    else return 2;
    std::cout << "P0066 boundary " << suite << " passed (" << checks << " checks)\n";
  } catch (const std::exception& error) {
    std::cerr << "P0066 boundary: " << error.what() << '\n';
    return 1;
  }
}
