// P0044 SWA Block metadata, storage, failure, resource and environment
// contract suite. Small private matrices keep the fixed model heads/head_dim;
// the model-sized public path is exercised once by the public consumer.

#include "df/block/swa_block.h"
#include "swa_block_detail.h"
#include "swa_block_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

#if defined(__SANITIZE_ADDRESS__)
extern "C" void __asan_poison_memory_region(void const volatile*, size_t);
#endif

namespace {

namespace attn = df::attn;
namespace core = df::core;
namespace detail = df::block::detail;
using swa_block_test::Fixture;

constexpr std::uint16_t kInf16 = 0x7F80u;
constexpr std::uint16_t kNan16 = 0x7FC1u;
constexpr std::uint32_t kInf32 = 0x7F800000u;
constexpr std::uint32_t kNan32 = 0x7FC00001u;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0044 contract: " << name << '\n' << std::flush;
}

template <class Call>
void rejects(Call call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("expected invalid_argument: ") +
                             error.what());
  }
  throw std::runtime_error("expected std::invalid_argument");
}

template <class Call>
void rejects_runtime(Call call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  } catch (const std::overflow_error&) {
    return;
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("expected a numerical failure");
}

template <class Call>
void without_allocations(Call call) {
  g_allocations.store(0, std::memory_order_relaxed);
  g_count_allocations.store(true, std::memory_order_relaxed);
  try {
    call();
  } catch (...) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    throw;
  }
  g_count_allocations.store(false, std::memory_order_relaxed);
  require(g_allocations.load(std::memory_order_relaxed) == 0,
          "successful SWA Block allocated storage");
}

detail::SwaBlockShape small_shape(const Fixture& f) {
  return f.template shape_of<detail::SwaBlockShape>();
}

Fixture cheap_fixture(std::uint32_t position = 0) {
  Fixture f(swa_block_test::kTinyShape, position);
  f.make_zero_weights();
  return f;
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned saved = _mm_getcsr();
  _mm_setcsr(setting);
  const auto check = [&] {
    const bool unchanged = _mm_getcsr() == setting;
    _mm_setcsr(saved);
    require(unchanged, "SWA Block changed MXCSR");
  };
  try {
    call();
  } catch (...) {
    check();
    throw;
  }
  check();
}

std::array<std::uint32_t, core::kMhcCopies> run(Fixture& f, bool observed,
                                               unsigned precision = 12288) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  const auto shape = small_shape(f);
  if (observed) {
    auto trace = f.template trace<detail::SwaBlockTrace>();
    return detail::evaluate_swa_block(
        f.residual_span(), f.incoming_span(), f.position, f.history_span(),
        params, work, f.out_prefix(), f.current_prefix(), &trace, shape,
        precision);
  }
  return detail::evaluate_swa_block(
      f.residual_span(), f.incoming_span(), f.position, f.history_span(),
      params, work, f.out_prefix(), f.current_prefix(), nullptr, shape,
      precision);
}

void run_full(Fixture& f, bool observed) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace_full();
  const auto shape = small_shape(f);
  if (observed) {
    auto trace = f.template trace_full<detail::SwaBlockTrace>();
    detail::evaluate_swa_block(f.residual_span(), f.incoming_span(),
                               f.position, f.history_span(), params, work,
                               f.out_span(), f.current_span(), &trace, shape);
  } else {
    detail::evaluate_swa_block(f.residual_span(), f.incoming_span(),
                               f.position, f.history_span(), params, work,
                               f.out_span(), f.current_span(), nullptr, shape);
  }
}

bool all_nonfill(std::span<const std::uint16_t> values) {
  return std::none_of(values.begin(), values.end(), [](std::uint16_t value) {
    return value == swa_block_test::kFill16;
  });
}

bool all_fill(std::span<const std::uint16_t> values) {
  return std::all_of(values.begin(), values.end(), [](std::uint16_t value) {
    return value == swa_block_test::kFill16;
  });
}

bool finite_bf16(std::uint16_t value) { return (value & 0x7F80u) != 0x7F80u; }
bool finite_fp32(std::uint32_t value) {
  return (value & 0x7FFFFFFFu) < 0x7F800000u;
}

void require_success_shape(const Fixture& f) {
  require(all_nonfill(f.out_prefix()), "formal residual prefix was not written");
  require(all_nonfill(f.current_prefix()),
          "formal current KV prefix was not written");
  require(std::all_of(f.out_prefix().begin(), f.out_prefix().end(), finite_bf16),
          "successful residual output must be finite");
  require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(),
                      finite_bf16),
          "successful current KV must be finite");
  require(f.tails_intact(), "a destination or descriptor tail changed");
}

void require_trace_matches_workspace(const Fixture& f) {
  require(std::equal(f.t_seam_residual_prefix().begin(),
                     f.t_seam_residual_prefix().end(),
                     f.attention_residual_prefix().begin()),
          "observed seam residual differs from the FFN input staging row");
  require(std::find_if(f.t_seam_pre_prefix().begin(),
                       f.t_seam_pre_prefix().end(),
                       [](std::uint32_t value) {
                         return value == swa_block_test::kFill32;
                       }) == f.t_seam_pre_prefix().end(),
          "observed seam pre was not written");
  require(std::all_of(f.t_seam_pre_prefix().begin(),
                      f.t_seam_pre_prefix().end(), finite_fp32),
          "observed seam pre is not finite FP32");
}

void success_and_observation_contract() {
  for (std::uint32_t position : {0u, 1u, 65u, 127u, 128u}) {
    stage(std::string("success p=") + std::to_string(position));
    Fixture ordinary = cheap_fixture(position);
    const auto ordinary_next = run(ordinary, false);
    require_success_shape(ordinary);

    Fixture traced = cheap_fixture(position);
    const auto traced_next = run(traced, true);
    require_success_shape(traced);
    require(ordinary.out == traced.out &&
                ordinary.current_kv_out == traced.current_kv_out &&
                ordinary_next == traced_next,
            "ordinary and observed calls disagree on formal results");
    require_trace_matches_workspace(traced);

    Fixture full = cheap_fixture(position);
    run_full(full, true);
    require_success_shape(full);
    require(full.out == ordinary.out &&
                full.current_kv_out == ordinary.current_kv_out,
            "full-capacity descriptors changed formal results");
    require_trace_matches_workspace(full);
  }

  Fixture ordinary(swa_block_test::kTinyShape, 1);
  ordinary.make_zero_weights();
  run(ordinary, false);
  Fixture initial(swa_block_test::kTinyShape, 1);
  initial.make_zero_weights();
  initial.set_incoming(true);
  run(initial, false);
  require_success_shape(ordinary);
  require_success_shape(initial);
  require(ordinary.swa.collapsed_bf16 != initial.swa.collapsed_bf16,
          "non-default pre did not reach the mHC collapse");
}

struct Inputs {
  std::span<const std::uint16_t> residual;
  std::span<const std::uint32_t> incoming;
  std::uint32_t position;
  std::span<const std::uint16_t> history;
  std::span<std::uint16_t> out;
  std::span<std::uint16_t> current;
};

Inputs inputs(Fixture& f) {
  return {f.residual_span(), f.incoming_span(),
          static_cast<std::uint32_t>(f.position), f.history_span(),
          f.out_prefix(), f.current_prefix()};
}

template <class Mutate>
void rejected_unchanged(std::string_view label, bool observed, Mutate mutate) {
  Fixture f(swa_block_test::kTinyShape, 1);
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto trace = f.template trace<detail::SwaBlockTrace>();
  auto shape = small_shape(f);
  Inputs in = inputs(f);
  mutate(f, params, work, trace, shape, in);
  const Fixture before = f;
  try {
    rejects([&] {
      detail::evaluate_swa_block(in.residual, in.incoming, in.position,
                                 in.history, params, work, in.out, in.current,
                                 observed ? &trace : nullptr, shape);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.full_equal(before), std::string(label) + " changed caller storage");
}

void metadata_contract() {
  for (bool observed : {false, true}) {
    rejected_unchanged("short residual", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.residual = in.residual.first(in.residual.size() - 1);
                       });
    rejected_unchanged("short incoming", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.incoming = in.incoming.first(in.incoming.size() - 1);
                       });
    rejected_unchanged("short history", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.history = in.history.first(in.history.size() - 1);
                       });
    rejected_unchanged("position without history", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.position = 0;
                       });
    rejected_unchanged("position limit", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.position = core::kRopeContext;
                       });
    rejected_unchanged("attention hc dim", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.attention.hc.dim += 1;
                       });
    rejected_unchanged("attention norm short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.attention.norm_weight =
                             params.attention.norm_weight.first(
                                 params.attention.norm_weight.size() - 1);
                       });
    rejected_unchanged("attention wq_b scale short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.attention.attention.projection.wq_b.w_codes =
                             params.attention.attention.projection.wq_b.w_codes
                                 .first(params.attention.attention.projection
                                            .wq_b.w_codes.size() -
                                        1);
                       });
    rejected_unchanged("late attention wo_b code", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.swa.wo_b_codes.back() = 0x7Fu;
                       });
    rejected_unchanged("late attention wo_b scale", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.swa.wo_b_scales.back() = 0xFFu;
                       });
    rejected_unchanged("attention sink short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.attention.attention.sink =
                             params.attention.attention.sink.first(
                                 params.attention.attention.sink.size() - 1);
                       });
    rejected_unchanged("ffn hc dim", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.ffn.hc.dim += 1;
                       });
    rejected_unchanged("ffn norm short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.ffn.norm_weight =
                             params.ffn.norm_weight.first(
                                 params.ffn.norm_weight.size() - 1);
                       });
    rejected_unchanged("ffn gate shape", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.ffn.gate.k += 1;
                       });
    rejected_unchanged("ffn bias short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.ffn.bias =
                             params.ffn.bias.first(params.ffn.bias.size() - 1);
                       });
    rejected_unchanged("ffn expert count short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.ffn.experts =
                             params.ffn.experts.first(
                                 params.ffn.experts.size() - 1);
                       });
    rejected_unchanged("late unselected expert payload", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         auto& payload = f.expert_payloads.back();
                         payload.w2_scale.resize(payload.w2_scale.size() - 1);
                         f.refresh_experts();
                         params.ffn.experts = f.experts;
                       });
    rejected_unchanged("late shared payload", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         f.shared_scales[2].pop_back();
                         params.ffn.shared_w3.k = f.intermediate;
                         params.ffn.shared_w3.scale_b = f.shared_scales[2];
                       });
    rejected_unchanged("unused vision bias length", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.ffn.image_token = false;
                         params.ffn.bias_vl =
                             std::span<const std::uint32_t>(f.ffn_bias_vl)
                                 .first(f.ffn_bias_vl.size() - 1);
                       });
    rejected_unchanged("unused vision bias content", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.ffn.image_token = false;
                         f.ffn_bias_vl.back() = kNan32;
                         params.ffn.bias_vl = f.ffn_bias_vl;
                       });
    rejected_unchanged("nonfinite residual", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.residual.back() = kInf16;
                       });
    rejected_unchanged("nonfinite incoming", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.incoming_pre.back() = kNan32;
                       });
    rejected_unchanged("nonfinite attention fn", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.fn.back() = kNan32;
                       });
    rejected_unchanged("nonfinite ffn fn", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.ffn_fn.back() = kInf32;
                       });
    rejected_unchanged("nonfinite ffn norm", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.ffn_norm_weight.back() = kNan16;
                       });
    rejected_unchanged("nonfinite gate", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.gate_weight.back() = kNan16;
                       });
    rejected_unchanged("nonfinite bias", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.ffn_bias.back() = kNan32;
                       });
    rejected_unchanged("nonfinite history", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.swa.swa.history.back() = kInf16;
                       });
  }
}

void capacity_contract() {
  using Shrink = std::function<void(Fixture&, df::block::SwaBlockWorkspace&,
                                    detail::SwaBlockTrace&,
                                    std::span<std::uint16_t>&,
                                    std::span<std::uint16_t>&)>;
  const auto shrink16 = [](auto& span) {
    if (!span.empty()) span = span.first(span.size() - 1);
  };
  const auto shrink32 = [](auto& span) {
    if (!span.empty()) span = span.first(span.size() - 1);
  };
  const std::array<Shrink, 14> shrinkers = {
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.attention.normalized_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink32(work.attention.post.merged_bits); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink32(work.ffn.norm.weighted_bits); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink32(work.ffn.moe.merged_bits); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.ffn.collapsed_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.ffn.normalized_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.ffn.moe_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.attention_residual_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.current_kv_bf16); },
      [&](auto&, auto&, auto&, auto& out, auto&) { shrink16(out); },
      [&](auto&, auto&, auto&, auto&, auto& current) { shrink16(current); },
      [&](auto&, auto&, auto& trace, auto&, auto&) { shrink16(trace.attention_residual_bf16); },
      [&](auto&, auto&, auto& trace, auto&, auto&) { shrink32(trace.attention_pre_bits); },
      [&](auto&, auto& work, auto&, auto&, auto&) {
        work.ffn.pre.collapsed_bits =
            std::span<std::uint32_t>(static_cast<std::uint32_t*>(nullptr), 0);
      }};

  for (std::size_t index = 0; index < shrinkers.size(); ++index) {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaBlockTrace>();
    auto out = f.out_prefix();
    auto current = f.current_prefix();
    shrinkers[index](f, work, trace, out, current);
    const Fixture before = f;
    try {
      rejects([&] {
        detail::evaluate_swa_block(
            f.residual_span(), f.incoming_span(), f.position, f.history_span(),
            params, work, out, current, &trace, small_shape(f));
      });
    } catch (const std::exception& error) {
      throw std::runtime_error("workspace capacity " + std::to_string(index) +
                               ": " + error.what());
    }
    require(f.full_equal(before), "capacity rejection changed caller storage");
  }

  {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    work.ffn.normalized_bf16 =
        std::span<std::uint16_t>(static_cast<std::uint16_t*>(nullptr), f.d);
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), nullptr,
          small_shape(f));
    });
  }

  {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto shape = small_shape(f);
    shape.attention.d = std::size_t{1} << 62;
    shape.attention.d -= shape.attention.d % 32;
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), nullptr, shape);
    });
    // The parameter descriptors still carry I=32/E=9, so these are shape
    // metadata mismatches rather than byte-count arithmetic overflows.
    shape = small_shape(f);
    shape.intermediate = std::size_t{1} << 62;
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), nullptr, shape);
    });
    shape = small_shape(f);
    shape.experts = std::size_t{1} << 62;
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), nullptr, shape);
    });
  }
}

void range_wrap_contract() {
  constexpr std::uintptr_t kNearMax =
      std::numeric_limits<std::uintptr_t>::max() - 1;

  // Legal counts and metadata; the descriptor table itself wraps the address
  // space and must be rejected before any descriptor is read.
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    params.ffn.experts = std::span<const core::RoutedExpert>(
        reinterpret_cast<const core::RoutedExpert*>(kNearMax), f.expert_count);
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), nullptr,
          small_shape(f));
    });
    require(f.full_equal(before), "expert-table address wrap changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    work.attention_residual_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(kNearMax), core::kMhcCopies * f.d);
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), nullptr,
          small_shape(f));
    });
    require(f.full_equal(before), "workspace address wrap changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaBlockTrace>();
    trace.attention_pre_bits = std::span<std::uint32_t>(
        reinterpret_cast<std::uint32_t*>(kNearMax), core::kMhcCopies);
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), &trace,
          small_shape(f));
    });
    require(f.full_equal(before), "trace address wrap changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work,
          std::span<std::uint16_t>(
              reinterpret_cast<std::uint16_t*>(kNearMax),
              core::kMhcCopies * f.d),
          f.current_prefix(), nullptr, small_shape(f));
    });
    require(f.full_equal(before), "formal output address wrap changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(),
          std::span<std::uint16_t>(
              reinterpret_cast<std::uint16_t*>(kNearMax), f.l),
          nullptr, small_shape(f));
    });
    require(f.full_equal(before), "formal current address wrap changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work,
          std::span<std::uint16_t>(
              reinterpret_cast<std::uint16_t*>(0x1000),
              std::numeric_limits<std::size_t>::max()),
          f.current_prefix(), nullptr, small_shape(f));
    });
    require(f.full_equal(before), "byte-count overflow changed storage");
  }
}

void alias_rejection_contract() {
  const auto reject_call = [](Fixture& f, auto params, auto work,
                              detail::SwaBlockTrace* trace,
                              std::span<std::uint16_t> out = {},
                              std::span<std::uint16_t> current = {},
                              std::span<const std::uint16_t> residual = {},
                              std::span<const std::uint32_t> incoming = {}) {
    if (out.empty()) out = f.out_prefix();
    if (current.empty()) current = f.current_prefix();
    if (residual.empty()) residual = f.residual_span();
    if (incoming.empty()) incoming = f.incoming_span();
    rejects([&] {
      detail::evaluate_swa_block(residual, incoming, f.position,
                                 f.history_span(), params, work, out, current,
                                 trace, small_shape(f));
    });
  };

  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.out.size() + f.l, 0x3F80u);
    const auto shared_before = shared;
    auto out = std::span<std::uint16_t>(shared).first(f.out.size() + f.l);
    auto current = std::span<std::uint16_t>(shared).subspan(f.out.size(), f.l);
    reject_call(f, params, work, nullptr, out, current);
    require(f.full_equal(before) && shared == shared_before,
            "output/output alias rejection changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaBlockTrace>();
    std::vector<std::uint16_t> shared(f.out.size() + core::kMhcCopies * f.d,
                                     0x3F80u);
    const auto shared_before = shared;
    trace.attention_residual_bf16 =
        std::span<std::uint16_t>(shared).subspan(
            f.out.size(), core::kMhcCopies * f.d);
    auto out = std::span<std::uint16_t>(shared);
    reject_call(f, params, work, &trace, out);
    require(f.full_equal(before) && shared == shared_before,
            "output/observation alias rejection changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.ffn.normalized_bf16 = work.ffn.collapsed_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before), "workspace/workspace alias rejection changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.attention_residual_bf16 =
        work.attention.attention.window_bf16.first(core::kMhcCopies * f.d);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "block seam/nested workspace alias rejection changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.current_kv_bf16 = work.attention.current_kv_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "block KV/nested KV alias rejection changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaBlockTrace>();
    trace.attention_pre_bits = std::span<std::uint32_t>(
        const_cast<std::uint32_t*>(f.swa.fn.data()), f.swa.fn.size());
    reject_call(f, params, work, &trace);
    require(f.full_equal(before), "observation/read-only alias changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.out.size() + core::kMhcCopies * f.d,
                                     0x3F80u);
    const auto shared_before = shared;
    auto out = std::span<std::uint16_t>(shared);
    work.attention_residual_bf16 =
        std::span<std::uint16_t>(shared).subspan(
            f.out.size(), core::kMhcCopies * f.d);
    reject_call(f, params, work, nullptr, out);
    require(f.full_equal(before) && shared == shared_before,
            "workspace/formal-tail alias acceptance changed storage");
  }

  // Representative cross-half-layer alias classes: each pair keeps capacity
  // valid so the rejection is a storage-separation failure. This is a class
  // table, not an exhaustive per-prefix 90-pair enumeration.
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.ffn.normalized_bf16 =
        work.attention.attention.attention_bf16.first(f.d);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before), "attention-write/FFN-write alias changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    params.attention.norm_weight = work.ffn.collapsed_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before), "FFN-write/attention-read alias changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    params.ffn.norm_weight =
        work.attention.attention.attention_bf16.first(f.d);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before), "attention-write/FFN-read alias changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.ffn.pre.collapsed_bits = work.attention.pre.collapsed_bits;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before), "cross-half mHC workspace alias changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.current_kv_bf16 =
        work.attention.attention.window_bf16.first(f.l);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before), "block-KV/attention-write alias changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.attention_residual_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(work.ffn.post.expanded_bits.data()),
        core::kMhcCopies * f.d);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before), "block-seam/FFN-write alias changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaBlockTrace>();
    trace.attention_residual_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(work.ffn.post.expanded_bits.data()),
        core::kMhcCopies * f.d);
    reject_call(f, params, work, &trace);
    require(f.full_equal(before), "trace/FFN-write alias changed storage");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaBlockTrace>();
    trace.attention_pre_bits =
        work.attention.attention.attention.sink_exp_bits.first(core::kMhcCopies);
    reject_call(f, params, work, &trace);
    require(f.full_equal(before), "trace/attention-write alias changed storage");
  }

  // Legal positive controls: shared read-only material, exactly adjacent
  // effective prefixes, and reuse only of an unused workspace tail.
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    params.attention.norm_weight = params.ffn.norm_weight;
    detail::evaluate_swa_block(
        f.residual_span(), f.incoming_span(), f.position, f.history_span(),
        params, work, f.out_prefix(), f.current_prefix(), nullptr,
        small_shape(f));
    require(all_nonfill(f.out_prefix()), "shared read-only call did not complete");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(core::kMhcCopies * f.d + f.l, 0x3F80u);
    work.attention_residual_bf16 =
        std::span<std::uint16_t>(shared).first(core::kMhcCopies * f.d);
    work.current_kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(core::kMhcCopies * f.d, f.l);
    detail::evaluate_swa_block(
        f.residual_span(), f.incoming_span(), f.position, f.history_span(),
        params, work, f.out_prefix(), f.current_prefix(), nullptr,
        small_shape(f));
    require(all_nonfill(f.out_prefix()), "adjacent workspace call did not complete");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(core::kMhcCopies * f.d + f.l, 0x3F80u);
    work.attention_residual_bf16 =
        std::span<std::uint16_t>(shared).first(core::kMhcCopies * f.d + 1);
    work.current_kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(core::kMhcCopies * f.d, f.l);
    detail::evaluate_swa_block(
        f.residual_span(), f.incoming_span(), f.position, f.history_span(),
        params, work, f.out_prefix(), f.current_prefix(), nullptr,
        small_shape(f));
    require(all_nonfill(f.out_prefix()), "tail-sharing workspace call did not complete");
  }
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.out.size() + f.d, 0x3F80u);
    const auto shared_before = shared;
    params.ffn.norm_weight =
        std::span<const std::uint16_t>(shared).subspan(f.out.size(), f.d);
    detail::evaluate_swa_block(
        f.residual_span(), f.incoming_span(), f.position, f.history_span(),
        params, work, std::span<std::uint16_t>(shared), f.current_prefix(),
        nullptr, small_shape(f));
    require(all_nonfill(std::span<const std::uint16_t>(
                shared.data(), core::kMhcCopies * f.d)),
            "formal-tail read-only call did not complete");
    require(std::equal(shared.begin() +
                           static_cast<std::ptrdiff_t>(core::kMhcCopies * f.d),
                       shared.end(),
                       shared_before.begin() +
                           static_cast<std::ptrdiff_t>(core::kMhcCopies * f.d)),
            "formal output wrote its read-only tail");
  }
}

void failure_atomicity_contract() {
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaBlockTrace>();
    f.swa.swa.wo_b_codes.back() = 0x7Fu;
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), &trace,
          small_shape(f));
    });
    require(f.full_equal(before), "late payload rejection changed storage");
  }

  // Finite FFN parameters overflow the mHC projection after Attention succeeds.
  for (bool observed : {false, true}) {
    Fixture f(swa_block_test::kTinyShape, 1);
    f.reset_destinations();
    f.make_ffn_mhc_overflow();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaBlockTrace>();
    const Fixture before = f;
    rejects_runtime([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(),
          observed ? &trace : nullptr, small_shape(f));
    });
    require(f.readonly_equal(before) && f.formal_equal(before),
            "FFN runtime failure changed read-only/formal storage");
    require(f.tails_intact(), "FFN runtime failure changed a tail");
    require(all_nonfill(f.attention_residual_prefix()),
            "FFN runtime failure did not receive a completed Attention residual");
    require(all_nonfill(f.current_work_prefix()),
            "FFN runtime failure did not receive a completed Attention KV");
    require(all_fill(f.out_prefix()),
            "FFN runtime failure published a residual output");
    require(all_fill(f.current_prefix()),
            "FFN runtime failure published a current KV row");
    if (observed)
      require(all_fill(std::span<const std::uint16_t>(
                  f.t_attention_residual_bf16.data(), f.t_attention_residual_bf16.size())),
              "FFN runtime failure published observations");
  }

  // Certification exhaustion is a numerical failure after metadata success.
  for (bool observed : {false, true}) {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaBlockTrace>();
    const Fixture before = f;
    rejects_runtime([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(),
          observed ? &trace : nullptr, small_shape(f), 0);
    });
    require(f.readonly_equal(before) && f.formal_equal(before),
            "certification exhaustion changed read-only/formal storage");
    require(f.tails_intact(), "certification exhaustion changed a tail");
  }

  // Off-ladder precision is a metadata rejection before evaluation.
  {
    Fixture f(swa_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::SwaBlockTrace>();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), &trace,
          small_shape(f), 1);
    });
    require(f.full_equal(before), "off-ladder budget rejection changed storage");
  }
}

// Controlled real components, not a complete Attention/Block reachability claim.
void finite_domain_seam_contract() {
  Fixture fixture(swa_block_test::kTinyShape, 1);
  const std::size_t length = core::kMhcCopies * fixture.d;
  std::vector<std::uint16_t> hidden(fixture.d, 0x7F00u), residual(length, 0),
      generated(length, 0);
  std::vector<std::uint32_t> expanded(length), mixed(length), merged(length);
  const std::array<std::uint32_t, core::kMhcCopies> post{
      0x3FFFC000u, 0x3FFFC000u, 0x3FFFC000u, 0x3FFFC000u};
  const std::array<std::uint32_t, core::kMhcCopies * core::kMhcCopies> comb{};
  core::hc_post(hidden, residual, post, comb,
                 {expanded, mixed, merged}, generated);
  require(std::all_of(generated.begin(), generated.end(),
                      [](auto value) { return value == kInf16; }),
          "real hc_post did not generate the contracted BF16 Inf residual");
  const Fixture before = fixture;
  const auto params = fixture.params();
  auto work = fixture.workspace();
  rejects([&] {
    (void)core::ffn(generated, fixture.incoming_span(), params.ffn,
                    work.ffn, fixture.out_span());
  });
  require(fixture.full_equal(before),
          "FFN finite-input seam rejection changed caller storage");
  require(std::all_of(generated.begin(), generated.end(),
                      [](auto value) { return value == kInf16; }),
          "FFN seam rejection changed the real hc_post result");
}

void allocation_positive_controls() {
  bool ordinary = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t) = &::operator new;
      void (*volatile release)(void*) noexcept = &::operator delete;
      void* pointer = allocate(32);
      release(pointer);
    });
  } catch (const std::runtime_error&) {
    ordinary = true;
  }
  require(ordinary, "ordinary allocation positive control failed");

  bool aligned = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t, std::align_val_t) =
          static_cast<void* (*)(std::size_t, std::align_val_t)>(&::operator new);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(
              &::operator delete);
      void* pointer = allocate(64, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned = true;
  }
  require(aligned, "aligned allocation positive control failed");
}

void resource_contract() {
  allocation_positive_controls();
  Fixture ordinary(swa_block_test::kTinyShape, 1);
  ordinary.make_zero_weights();
  without_allocations([&] { run(ordinary, false); });
  require_success_shape(ordinary);

  Fixture traced(swa_block_test::kTinyShape, 1);
  traced.make_zero_weights();
  without_allocations([&] { run(traced, true); });
  require_success_shape(traced);
}

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 4> kFlush = {0x0000u, 0x8000u, 0x0040u,
                                              0x8040u};
  constexpr std::array<unsigned, 2> kSticky = {0x0000u, 0x003Fu};

  const unsigned saved = _mm_getcsr();
  Fixture base_ordinary(swa_block_test::kTinyShape, 1);
  base_ordinary.make_zero_weights();
  const auto base_ordinary_next = run(base_ordinary, false);
  Fixture base_traced(swa_block_test::kTinyShape, 1);
  base_traced.make_zero_weights();
  const auto base_traced_next = run(base_traced, true);

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      for (const unsigned sticky : kSticky) {
        const unsigned setting =
            (saved & ~0xE07Fu) | 0x1F80u | rounding | flush | sticky;
        std::cout << "P0044 environment: rounding=" << std::hex << rounding
                  << " flush=" << flush << " sticky=" << sticky << std::dec
                  << '\n' << std::flush;

        Fixture ordinary(swa_block_test::kTinyShape, 1);
        ordinary.make_zero_weights();
        std::array<std::uint32_t, core::kMhcCopies> ordinary_next{};
        with_csr(setting, [&] { ordinary_next = run(ordinary, false); });
        require(ordinary.out == base_ordinary.out &&
                    ordinary.current_kv_out == base_ordinary.current_kv_out &&
                    ordinary_next == base_ordinary_next,
                "ordinary success depends on the floating-point environment");

        Fixture traced(swa_block_test::kTinyShape, 1);
        traced.make_zero_weights();
        std::array<std::uint32_t, core::kMhcCopies> traced_next{};
        with_csr(setting, [&] { traced_next = run(traced, true); });
        require(traced.formal_equal(base_traced) &&
                    traced_next == base_traced_next,
                "trace success depends on the floating-point environment");

        for (bool observed : {false, true}) {
          Fixture reject(swa_block_test::kTinyShape, 1);
          auto bad = reject.params();
          auto reject_work = reject.workspace();
          auto reject_trace = reject.template trace<detail::SwaBlockTrace>();
          bad.ffn.norm_weight = bad.ffn.norm_weight.first(
              bad.ffn.norm_weight.size() - 1);
          const Fixture reject_before = reject;
          with_csr(setting, [&] {
            rejects([&] {
              detail::evaluate_swa_block(
                  reject.residual_span(), reject.incoming_span(),
                  reject.position, reject.history_span(), bad, reject_work,
                  reject.out_prefix(), reject.current_prefix(),
                  observed ? &reject_trace : nullptr, small_shape(reject));
            });
          });
          require(reject.full_equal(reject_before),
                  "external rejection changed storage under an environment mode");
        }

        for (bool observed : {false, true}) {
          Fixture runtime(swa_block_test::kTinyShape, 1);
          runtime.make_ffn_mhc_overflow();
          runtime.reset_destinations();
          auto runtime_params = runtime.params();
          auto runtime_work = runtime.workspace();
          auto runtime_trace = runtime.template trace<detail::SwaBlockTrace>();
          const Fixture runtime_before = runtime;
          with_csr(setting, [&] {
            rejects_runtime([&] {
              detail::evaluate_swa_block(
                  runtime.residual_span(), runtime.incoming_span(),
                  runtime.position, runtime.history_span(), runtime_params,
                  runtime_work, runtime.out_prefix(), runtime.current_prefix(),
                  observed ? &runtime_trace : nullptr, small_shape(runtime));
            });
          });
          require(runtime.readonly_equal(runtime_before) &&
                      runtime.formal_equal(runtime_before) &&
                      runtime.tails_intact(),
                  "runtime failure changed protected storage under an environment mode");
          require(all_fill(runtime.out_prefix()) &&
                      all_fill(runtime.current_prefix()),
                  "runtime failure published a formal result under an environment mode");
        }

        for (bool observed : {false, true}) {
          Fixture cert(swa_block_test::kTinyShape, 1);
          auto cert_params = cert.params();
          auto cert_work = cert.workspace();
          auto cert_trace = cert.template trace<detail::SwaBlockTrace>();
          const Fixture cert_before = cert;
          std::array<std::uint32_t, core::kMhcCopies> cert_next{
              swa_block_test::kFill32, swa_block_test::kFill32,
              swa_block_test::kFill32, swa_block_test::kFill32};
          with_csr(setting, [&] {
            rejects_runtime([&] {
              cert_next = detail::evaluate_swa_block(
                  cert.residual_span(), cert.incoming_span(), cert.position,
                  cert.history_span(), cert_params, cert_work,
                  cert.out_prefix(), cert.current_prefix(),
                  observed ? &cert_trace : nullptr, small_shape(cert), 0);
            });
          });
          require(cert.readonly_equal(cert_before) &&
                      cert.formal_equal(cert_before) && cert.tails_intact(),
                  "certification exhaustion changed protected storage");
          require(std::all_of(cert_next.begin(), cert_next.end(),
                              [](std::uint32_t value) {
                                return value == swa_block_test::kFill32;
                              }),
                  "certification exhaustion returned a next pre");
        }
      }
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

// Proves that metadata validation completes before late payload contents are
// read. The payload is inaccessible: ASan poison when instrumented, otherwise
// a PROT_NONE page in a child process that must exit with the expected
// std::invalid_argument rather than die on a read.
void poisoned_payload_order_contract() {
  Fixture f(swa_block_test::kTinyShape, 1);
  auto params = f.params();
  auto work = f.workspace();
  auto trace = f.template trace<detail::SwaBlockTrace>();
  const std::size_t bytes = f.ffn_bias_vl.size() * sizeof(std::uint32_t);

  void* page = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(page != MAP_FAILED, "mmap failed");
  std::memcpy(page, f.ffn_bias_vl.data(), bytes);
#if defined(__SANITIZE_ADDRESS__)
  [[maybe_unused]] const bool poisoned = false;
#else
  require(::mprotect(page, 4096, PROT_NONE) == 0, "mprotect failed");
  const bool poisoned = true;
#endif

  const pid_t child = ::fork();
  require(child >= 0, "fork failed");
  if (child == 0) {
#if defined(__SANITIZE_ADDRESS__)
    __asan_poison_memory_region(page, bytes);
#else
    (void)poisoned;
#endif
    auto child_params = params;
    child_params.ffn.image_token = false;
    child_params.ffn.bias_vl =
        std::span<const std::uint32_t>(static_cast<std::uint32_t*>(page),
                                       f.ffn_bias_vl.size());
    // A gate metadata error precedes every content read in the union preflight.
    child_params.ffn.gate.k += 1;
    try {
      (void)detail::evaluate_swa_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          child_params, work, f.out_prefix(), f.current_prefix(), &trace,
          small_shape(f));
    } catch (const std::invalid_argument&) {
      ::_exit(0);
    } catch (...) {
      ::_exit(2);
    }
    ::_exit(3);
  }

  int status = 0;
  require(::waitpid(child, &status, 0) == child, "waitpid failed");
  const bool expected = WIFEXITED(status) && WEXITSTATUS(status) == 0;
  require(expected,
          "late payload contents were read before metadata rejection");
  ::munmap(page, 4096);
}

}  // namespace

namespace {
[[gnu::noinline]] void free_storage(void* pointer) noexcept {
  std::free(pointer);
}
}  // namespace

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { free_storage(pointer); }
void operator delete[](void* pointer) noexcept { free_storage(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { free_storage(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { free_storage(pointer); }
void* operator new(std::size_t size, std::align_val_t alignment) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  void* pointer = nullptr;
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment),
                       size == 0 ? 1 : size) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
  return ::operator new(size, alignment);
}
void operator delete(void* pointer, std::align_val_t) noexcept {
  free_storage(pointer);
}
void operator delete[](void* pointer, std::align_val_t) noexcept {
  free_storage(pointer);
}
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept {
  free_storage(pointer);
}
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept {
  free_storage(pointer);
}

int main(int argc, char** argv) {
  std::string suite;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    if (argument.starts_with("--suite=")) suite = argument.substr(8);
    else if (argument == "--suite" && index + 1 < argc) suite = argv[++index];
    else {
      std::cerr << "swa_block_contract: unknown argument\n";
      return 2;
    }
  }
  if (suite.empty()) suite = "contract";
  try {
    if (suite == "contract") {
      metadata_contract();
      stage("capacity");
      capacity_contract();
      stage("range wrap");
      range_wrap_contract();
      stage("alias");
      alias_rejection_contract();
      stage("failure atomicity");
      failure_atomicity_contract();
      stage("finite-domain component seam");
      finite_domain_seam_contract();
      stage("poisoned payload order");
      poisoned_payload_order_contract();
      stage("success/observation");
      success_and_observation_contract();
      stage("resource");
      resource_contract();
    } else if (suite == "seam") {
      finite_domain_seam_contract();
    } else if (suite == "environment") {
      environment_contract();
    } else {
      std::cerr << "swa_block_contract: unknown suite\n";
      return 2;
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0044 contract: " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0044 SWA Block contract suite passed: " << suite << '\n';
  return 0;
}
