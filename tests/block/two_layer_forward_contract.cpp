// P0047 layer.0 -> layer.1 composition metadata, storage, failure, resource
// and environment contract suite. Small private matrices keep the fixed model
// heads/head_dim; the model-sized public path is exercised once by the public
// consumer.

#include "df/block/two_layer_forward.h"
#include "two_layer_forward_detail.h"
#include "two_layer_forward_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <new>
#include <pthread.h>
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
using two_layer_forward_test::Fixture;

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
  std::cout << "P0047 contract: " << name << '\n' << std::flush;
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
void rejects_cert_engram(Call call) {
  try {
    call();
  } catch (const std::runtime_error& error) {
    if (std::string_view(error.what()) !=
        "mHC sigmoid binary32 rounding interval did not converge")
      throw std::runtime_error(std::string("unexpected Engram cert failure: ") +
                               error.what());
    return;
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("expected Engram cert runtime_error: ") +
                             error.what());
  }
  throw std::runtime_error("expected Engram certification exhaustion");
}

template <class Call>
void rejects_cert_swa(Call call) {
  try {
    call();
  } catch (const std::runtime_error& error) {
    if (std::string_view(error.what()) !=
        "sparse-attention exponential binary32 rounding interval did not converge")
      throw std::runtime_error(std::string("unexpected SWA cert failure: ") +
                               error.what());
    return;
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string("expected SWA cert runtime_error: ") +
                             error.what());
  }
  throw std::runtime_error("expected SWA certification exhaustion");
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
          "successful two-layer call allocated storage");
}

detail::TwoLayerForwardShape small_shape(const Fixture& f) {
  return f.template shape_of<detail::TwoLayerForwardShape>();
}

Fixture cheap_fixture(std::uint32_t position = 0) {
  Fixture f(two_layer_forward_test::kTinyShape, position);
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
    require(unchanged, "two-layer call changed MXCSR");
  };
  try {
    call();
  } catch (...) {
    check();
    throw;
  }
  check();
}

std::array<std::uint32_t, core::kMhcCopies> run(
    Fixture& f, bool observed, unsigned layer0_budget = 12288,
    unsigned engram_budget = 12288, unsigned layer1_budget = 12288) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  const auto shape = small_shape(f);
  if (observed) {
    auto trace = f.template trace<detail::TwoLayerForwardTrace>();
    return detail::evaluate_two_layer_forward(
        f.residual_span(), f.incoming_span(), f.position,
        f.layer0_history_span(), f.layer1_history_span(), params, work,
        f.out_prefix(), f.layer0_current_prefix(), f.layer1_current_prefix(),
        &trace, shape, layer0_budget, engram_budget, layer1_budget);
  }
  return detail::evaluate_two_layer_forward(
      f.residual_span(), f.incoming_span(), f.position, f.layer0_history_span(),
      f.layer1_history_span(), params, work, f.out_prefix(),
      f.layer0_current_prefix(), f.layer1_current_prefix(), nullptr, shape,
      layer0_budget, engram_budget, layer1_budget);
}

void run_full(Fixture& f, bool observed) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace_full();
  const auto shape = small_shape(f);
  if (observed) {
    auto trace = f.template trace_full<detail::TwoLayerForwardTrace>();
    detail::evaluate_two_layer_forward(
        f.residual_span(), f.incoming_span(), f.position,
        f.layer0_history_span(), f.layer1_history_span(), params, work,
        f.out_span(), f.layer0_current_span(), f.layer1_current_span(), &trace,
        shape);
  } else {
    detail::evaluate_two_layer_forward(
        f.residual_span(), f.incoming_span(), f.position,
        f.layer0_history_span(), f.layer1_history_span(), params, work,
        f.out_span(), f.layer0_current_span(), f.layer1_current_span(), nullptr,
        shape);
  }
}

bool all_nonfill(std::span<const std::uint16_t> values) {
  return std::none_of(values.begin(), values.end(), [](std::uint16_t value) {
    return value == two_layer_forward_test::kFill16;
  });
}

bool all_fill(std::span<const std::uint16_t> values) {
  return std::all_of(values.begin(), values.end(), [](std::uint16_t value) {
    return value == two_layer_forward_test::kFill16;
  });
}

bool all_fill32(std::span<const std::uint32_t> values) {
  return std::all_of(values.begin(), values.end(), [](std::uint32_t value) {
    return value == two_layer_forward_test::kFill32;
  });
}

bool finite_bf16(std::uint16_t value) { return (value & 0x7F80u) != 0x7F80u; }
bool finite_fp32(std::uint32_t value) {
  return (value & 0x7FFFFFFFu) < 0x7F800000u;
}

void require_success_shape(const Fixture& f) {
  require(all_nonfill(f.out_prefix()), "final residual prefix was not written");
  require(all_nonfill(f.layer0_current_prefix()),
          "layer.0 current KV prefix was not written");
  require(all_nonfill(f.layer1_current_prefix()),
          "layer.1 current KV prefix was not written");
  require(all_nonfill(f.layer0_residual_prefix()),
          "layer.0 residual staging prefix was not written");
  require(all_nonfill(f.layer0_current_work_prefix()),
          "layer.0 KV staging prefix was not written");
  require(all_nonfill(f.layer1_current_work_prefix()),
          "layer.1 KV staging prefix was not written");
  require(all_nonfill(f.layer1.engram_residual_prefix()),
          "layer.1 Engram staging prefix was not written");
  require(std::all_of(f.out_prefix().begin(), f.out_prefix().end(), finite_bf16),
          "successful final residual must be finite");
  require(std::all_of(f.layer0_current_prefix().begin(),
                      f.layer0_current_prefix().end(), finite_bf16),
          "successful layer.0 current KV must be finite");
  require(std::all_of(f.layer1_current_prefix().begin(),
                      f.layer1_current_prefix().end(), finite_bf16),
          "successful layer.1 current KV must be finite");
  require(std::all_of(f.layer0_residual_prefix().begin(),
                      f.layer0_residual_prefix().end(), finite_bf16),
          "successful layer.0 residual handoff must be finite");
  require(f.tails_intact(), "a destination or descriptor tail changed");
}

void require_trace_matches_workspace(const Fixture& f) {
  require(std::equal(f.t_layer0_residual_prefix().begin(),
                     f.t_layer0_residual_prefix().end(),
                     f.layer0_residual_prefix().begin()),
          "observed layer.0 residual differs from the actual handoff row");
  require(std::find_if(f.t_layer0_pre_prefix().begin(),
                       f.t_layer0_pre_prefix().end(),
                       [](std::uint32_t value) {
                         return value == two_layer_forward_test::kFill32;
                       }) == f.t_layer0_pre_prefix().end(),
          "observed layer.0 next pre was not written");
  require(std::all_of(f.t_layer0_pre_prefix().begin(),
                      f.t_layer0_pre_prefix().end(), finite_fp32),
          "observed layer.0 next pre is not finite FP32");
}

void success_and_observation_contract() {
  for (std::uint32_t position : {0u, 1u, 127u, 128u}) {
    stage(std::string("success p=") + std::to_string(position));
    Fixture ordinary = cheap_fixture(position);
    const auto ordinary_descriptors = ordinary.expert_descriptors();
    const auto ordinary_next = run(ordinary, false);
    require_success_shape(ordinary);
    require(ordinary.expert_descriptors_unchanged(ordinary_descriptors),
            "ordinary success changed a descriptor table");

    Fixture traced = cheap_fixture(position);
    const auto traced_descriptors = traced.expert_descriptors();
    const auto traced_next = run(traced, true);
    require_success_shape(traced);
    require(traced.expert_descriptors_unchanged(traced_descriptors),
            "trace success changed a descriptor table");
    require(ordinary.out == traced.out &&
                ordinary.layer0_current_kv_out ==
                    traced.layer0_current_kv_out &&
                ordinary.layer1_current_kv_out ==
                    traced.layer1_current_kv_out &&
                ordinary_next == traced_next,
            "ordinary and observed calls disagree on formal results");
    require_trace_matches_workspace(traced);

    Fixture full = cheap_fixture(position);
    const auto full_descriptors = full.expert_descriptors();
    run_full(full, true);
    require_success_shape(full);
    require(full.expert_descriptors_unchanged(full_descriptors),
            "full-capacity success changed a descriptor table");
    require(full.out == ordinary.out &&
                full.layer0_current_kv_out == ordinary.layer0_current_kv_out &&
                full.layer1_current_kv_out == ordinary.layer1_current_kv_out,
            "full-capacity descriptors changed formal results");
    require_trace_matches_workspace(full);
  }

  Fixture ordinary = cheap_fixture(1);
  run(ordinary, false);
  Fixture initial = cheap_fixture(1);
  initial.set_incoming(true);
  run(initial, false);
  require_success_shape(ordinary);
  require_success_shape(initial);
  require(ordinary.layer0.swa.collapsed_bf16 !=
              initial.layer0.swa.collapsed_bf16,
          "non-default pre did not reach the layer.0 mHC collapse");
}

struct Inputs {
  std::span<const std::uint16_t> residual;
  std::span<const std::uint32_t> incoming;
  std::uint32_t position;
  std::span<const std::uint16_t> layer0_history;
  std::span<const std::uint16_t> layer1_history;
  std::span<std::uint16_t> out;
  std::span<std::uint16_t> layer0_kv;
  std::span<std::uint16_t> layer1_kv;
};

Inputs inputs(Fixture& f) {
  return {f.residual_span(), f.incoming_span(),
          static_cast<std::uint32_t>(f.position), f.layer0_history_span(),
          f.layer1_history_span(), f.out_prefix(), f.layer0_current_prefix(),
          f.layer1_current_prefix()};
}

template <class Mutate>
void rejected_unchanged(std::string_view label, bool observed, Mutate mutate) {
  Fixture f(two_layer_forward_test::kTinyShape, 1);
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto trace = f.template trace<detail::TwoLayerForwardTrace>();
  auto shape = small_shape(f);
  Inputs in = inputs(f);
  mutate(f, params, work, trace, shape, in);
  const auto descriptors = f.expert_descriptors();
  const Fixture before = f;
  try {
    rejects([&] {
      detail::evaluate_two_layer_forward(
          in.residual, in.incoming, in.position, in.layer0_history,
          in.layer1_history, params, work, in.out, in.layer0_kv, in.layer1_kv,
          observed ? &trace : nullptr, shape);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.full_equal(before), std::string(label) + " changed caller storage");
  require(f.expert_descriptors_unchanged(descriptors),
          std::string(label) + " changed a descriptor table");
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
    rejected_unchanged("short layer0 history", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.layer0_history =
                             in.layer0_history.first(in.layer0_history.size() - 1);
                       });
    rejected_unchanged("short layer1 history", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.layer1_history =
                             in.layer1_history.first(in.layer1_history.size() - 1);
                       });
    rejected_unchanged("position without history", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.position = 0;
                       });
    rejected_unchanged("position limit", observed,
                       [](auto&, auto&, auto&, auto&, auto&, Inputs& in) {
                         in.position = core::kRopeContext;
                       });

    rejected_unchanged("layer0 hc dim", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.attention.hc.dim += 1;
                       });
    rejected_unchanged("layer0 norm short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.attention.norm_weight =
                             params.layer0.attention.norm_weight.first(
                                 params.layer0.attention.norm_weight.size() - 1);
                       });
    rejected_unchanged("layer0 wq_b short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.attention.attention.projection.wq_b
                             .w_codes =
                             params.layer0.attention.attention.projection.wq_b
                                 .w_codes.first(
                                     params.layer0.attention.attention.projection
                                             .wq_b.w_codes.size() -
                                     1);
                       });
    rejected_unchanged("layer0 sink short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.attention.attention.sink =
                             params.layer0.attention.attention.sink.first(
                                 params.layer0.attention.attention.sink.size() -
                                 1);
                       });
    rejected_unchanged("layer0 ffn hc dim", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.ffn.hc.dim += 1;
                       });
    rejected_unchanged("layer0 ffn norm short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.ffn.norm_weight =
                             params.layer0.ffn.norm_weight.first(
                                 params.layer0.ffn.norm_weight.size() - 1);
                       });
    rejected_unchanged("layer0 ffn gate shape", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.ffn.gate.k += 1;
                       });
    rejected_unchanged("layer0 ffn bias short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.ffn.bias =
                             params.layer0.ffn.bias.first(
                                 params.layer0.ffn.bias.size() - 1);
                       });
    rejected_unchanged("layer0 ffn expert count short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.ffn.experts =
                             params.layer0.ffn.experts.first(
                                 params.layer0.ffn.experts.size() - 1);
                       });
    rejected_unchanged("layer0 late unselected expert payload", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         auto& payload = f.layer0.expert_payloads.back();
                         payload.w2_scale.resize(payload.w2_scale.size() - 1);
                         f.layer0.refresh_experts();
                         params.layer0.ffn.experts = f.layer0.experts;
                       });
    rejected_unchanged("layer0 late shared payload", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         f.layer0.shared_scales[2].pop_back();
                         params.layer0.ffn.shared_w3.k = f.intermediate;
                         params.layer0.ffn.shared_w3.scale_b =
                             f.layer0.shared_scales[2];
                       });
    rejected_unchanged("layer0 unused vision bias length", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.ffn.image_token = false;
                         params.layer0.ffn.bias_vl =
                             std::span<const std::uint32_t>(f.layer0.ffn_bias_vl)
                                 .first(f.layer0.ffn_bias_vl.size() - 1);
                       });
    rejected_unchanged("layer0 unused vision bias content", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.ffn.image_token = false;
                         f.layer0.ffn_bias_vl.back() = kNan32;
                         params.layer0.ffn.bias_vl = f.layer0.ffn_bias_vl;
                       });
    rejected_unchanged("layer0 image token rejected", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer0.ffn.image_token = true;
                       });
    rejected_unchanged("nonfinite residual", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer0.swa.residual.back() = kInf16;
                       });
    rejected_unchanged("nonfinite incoming", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer0.swa.incoming_pre.back() = kNan32;
                       });
    rejected_unchanged("nonfinite layer0 history", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer0.swa.swa.history.back() = kInf16;
                       });
    rejected_unchanged("nonfinite layer1 history", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer1.block.swa.swa.history.back() = kInf16;
                       });
    rejected_unchanged("nonfinite layer0 attention fn", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer0.swa.fn.back() = kInf32;
                       });
    rejected_unchanged("nonfinite layer0 ffn norm", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer0.ffn_norm_weight.back() = kNan16;
                       });
    rejected_unchanged("nonfinite layer0 gate", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer0.gate_weight.back() = kNan16;
                       });
    rejected_unchanged("nonfinite layer0 bias", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer0.ffn_bias.back() = kNan32;
                       });

    rejected_unchanged("layer1 hc dim", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.attention.hc.dim += 1;
                       });
    rejected_unchanged("layer1 norm short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.attention.norm_weight =
                             params.layer1.block.attention.norm_weight.first(
                                 params.layer1.block.attention.norm_weight.size() -
                                 1);
                       });
    rejected_unchanged("layer1 wq_b short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.attention.attention.projection.wq_b
                             .w_codes =
                             params.layer1.block.attention.attention.projection
                                 .wq_b.w_codes.first(
                                     params.layer1.block.attention.attention
                                             .projection.wq_b.w_codes.size() -
                                     1);
                       });
    rejected_unchanged("layer1 sink short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.attention.attention.sink =
                             params.layer1.block.attention.attention.sink.first(
                                 params.layer1.block.attention.attention.sink
                                         .size() -
                                 1);
                       });
    rejected_unchanged("layer1 ffn hc dim", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.ffn.hc.dim += 1;
                       });
    rejected_unchanged("layer1 ffn norm short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.ffn.norm_weight =
                             params.layer1.block.ffn.norm_weight.first(
                                 params.layer1.block.ffn.norm_weight.size() - 1);
                       });
    rejected_unchanged("layer1 ffn gate shape", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.ffn.gate.k += 1;
                       });
    rejected_unchanged("layer1 ffn bias short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.ffn.bias =
                             params.layer1.block.ffn.bias.first(
                                 params.layer1.block.ffn.bias.size() - 1);
                       });
    rejected_unchanged("layer1 ffn expert count short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.ffn.experts =
                             params.layer1.block.ffn.experts.first(
                                 params.layer1.block.ffn.experts.size() - 1);
                       });
    rejected_unchanged("layer1 late unselected expert payload", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         auto& payload = f.layer1.block.expert_payloads.back();
                         payload.w2_scale.resize(payload.w2_scale.size() - 1);
                         f.layer1.block.refresh_experts();
                         params.layer1.block.ffn.experts =
                             f.layer1.block.experts;
                       });
    rejected_unchanged("layer1 late unselected expert scale content", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         f.layer1.block.expert_payloads.back().w2_scale.back() =
                             0xFFu;
                         f.layer1.block.refresh_experts();
                         params.layer1.block.ffn.experts =
                             f.layer1.block.experts;
                       });
    rejected_unchanged("layer1 late shared payload", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         f.layer1.block.shared_scales[2].pop_back();
                         params.layer1.block.ffn.shared_w3.k = f.intermediate;
                         params.layer1.block.ffn.shared_w3.scale_b =
                             f.layer1.block.shared_scales[2];
                       });
    rejected_unchanged("layer1 unused vision bias length", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.ffn.image_token = false;
                         params.layer1.block.ffn.bias_vl =
                             std::span<const std::uint32_t>(
                                 f.layer1.block.ffn_bias_vl)
                                 .first(f.layer1.block.ffn_bias_vl.size() - 1);
                       });
    rejected_unchanged("layer1 unused vision bias content", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.ffn.image_token = false;
                         f.layer1.block.ffn_bias_vl.back() = kNan32;
                         params.layer1.block.ffn.bias_vl =
                             f.layer1.block.ffn_bias_vl;
                       });
    rejected_unchanged("layer1 image token rejected", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.block.ffn.image_token = true;
                       });
    rejected_unchanged("nonfinite layer1 attention fn", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer1.block.swa.fn.back() = kInf32;
                       });
    rejected_unchanged("layer1 late attention wo_b code", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer1.block.swa.swa.wo_b_codes.back() = 0x7Fu;
                       });
    rejected_unchanged("layer1 late attention wo_b scale", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer1.block.swa.swa.wo_b_scales.back() = 0xFFu;
                       });
    rejected_unchanged("nonfinite layer1 ffn norm", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer1.block.ffn_norm_weight.back() = kNan16;
                       });
    rejected_unchanged("nonfinite layer1 gate", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer1.block.gate_weight.back() = kNan16;
                       });
    rejected_unchanged("nonfinite layer1 bias", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer1.block.ffn_bias.back() = kNan32;
                       });

    rejected_unchanged("engram hash short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.engram.rows.hash_ids =
                             params.layer1.engram.rows.hash_ids.first(
                                 params.layer1.engram.rows.hash_ids.size() - 1);
                       });
    rejected_unchanged("engram codes short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.engram.rows.w_codes =
                             params.layer1.engram.rows.w_codes.first(
                                 params.layer1.engram.rows.w_codes.size() - 1);
                       });
    rejected_unchanged("engram scales short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.engram.rows.scales =
                             params.layer1.engram.rows.scales.first(
                                 params.layer1.engram.rows.scales.size() - 1);
                       });
    rejected_unchanged("engram wkv shape", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.engram.wkv.n += 32;
                       });
    rejected_unchanged("engram wkv scales short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.engram.wkv.scale_b =
                             params.layer1.engram.wkv.scale_b.first(
                                 params.layer1.engram.wkv.scale_b.size() - 1);
                       });
    rejected_unchanged("engram q short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.engram.q_weight_bf16 =
                             params.layer1.engram.q_weight_bf16.first(
                                 params.layer1.engram.q_weight_bf16.size() - 1);
                       });
    rejected_unchanged("engram k short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.layer1.engram.k_weight_bf16 =
                             params.layer1.engram.k_weight_bf16.first(
                                 params.layer1.engram.k_weight_bf16.size() - 1);
                       });
    rejected_unchanged("engram d cross mismatch", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.engram.d += 1;
                       });
    rejected_unchanged("engram c cross mismatch", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.engram.c += 1;
                       });
    rejected_unchanged("engram j cross mismatch", observed,
                       [](auto&, auto&, auto&, auto&, auto& shape, Inputs&) {
                         shape.engram.j += 32;
                       });
    rejected_unchanged("engram row code", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer1.engram.row_codes.back() = 0x7Fu;
                       });
    rejected_unchanged("engram row scale", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer1.engram.row_scales.back() = 0xFFu;
                       });
    rejected_unchanged("engram wkv code", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer1.engram.wkv_codes.back() = 0x7Fu;
                       });
    rejected_unchanged("engram q nonfinite", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.layer1.engram.q_weight.back() = kNan16;
                       });
  }
}

void capacity_contract() {
  using Shrink = std::function<void(Fixture&, df::block::TwoLayerForwardWorkspace&,
                                    detail::TwoLayerForwardTrace&,
                                    std::span<std::uint16_t>&,
                                    std::span<std::uint16_t>&,
                                    std::span<std::uint16_t>&)>;
  const auto shrink16 = [](auto& span) {
    if (!span.empty()) span = span.first(span.size() - 1);
  };
  const auto shrink32 = [](auto& span) {
    if (!span.empty()) span = span.first(span.size() - 1);
  };
  const std::array<Shrink, 18> shrinkers = {
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink16(work.layer0_residual_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink16(work.layer0_current_kv_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink16(work.layer1_current_kv_bf16); },
      [&](auto&, auto&, auto&, auto& out, auto&, auto&) { shrink16(out); },
      [&](auto&, auto&, auto&, auto&, auto& layer0_kv, auto&) { shrink16(layer0_kv); },
      [&](auto&, auto&, auto&, auto&, auto&, auto& layer1_kv) { shrink16(layer1_kv); },
      [&](auto&, auto&, auto& trace, auto&, auto&, auto&) { shrink16(trace.layer0_residual_bf16); },
      [&](auto&, auto&, auto& trace, auto&, auto&, auto&) { shrink32(trace.layer0_next_pre_bits); },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink16(work.layer0.attention.normalized_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) {
        work.layer0.ffn.pre.collapsed_bits =
            std::span<std::uint32_t>(static_cast<std::uint32_t*>(nullptr), 0);
      },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink16(work.layer0.attention_residual_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink16(work.layer0.current_kv_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink16(work.layer1.engram.rows_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink16(work.layer1.block.ffn.collapsed_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink32(work.layer1.block.attention.post.merged_bits); },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink16(work.layer1.block.attention_residual_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink16(work.layer1.block.current_kv_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&, auto&) { shrink16(work.layer1.engram_residual_bf16); }};

  for (std::size_t index = 0; index < shrinkers.size(); ++index) {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::TwoLayerForwardTrace>();
    auto out = f.out_prefix();
    auto layer0_kv = f.layer0_current_prefix();
    auto layer1_kv = f.layer1_current_prefix();
    shrinkers[index](f, work, trace, out, layer0_kv, layer1_kv);
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    try {
      rejects([&] {
        detail::evaluate_two_layer_forward(
            f.residual_span(), f.incoming_span(), f.position,
            f.layer0_history_span(), f.layer1_history_span(), params, work, out,
            layer0_kv, layer1_kv, &trace, small_shape(f));
      });
    } catch (const std::exception& error) {
      throw std::runtime_error("workspace capacity " + std::to_string(index) +
                               ": " + error.what());
    }
    require(f.full_equal(before) && f.expert_descriptors_unchanged(descriptors),
            "capacity rejection changed caller storage or descriptors");
  }

  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    work.layer0_residual_bf16 = std::span<std::uint16_t>(
        static_cast<std::uint16_t*>(nullptr), core::kMhcCopies * f.d);
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_two_layer_forward(
          f.residual_span(), f.incoming_span(), f.position,
          f.layer0_history_span(), f.layer1_history_span(), params, work,
          f.out_prefix(), f.layer0_current_prefix(), f.layer1_current_prefix(),
          nullptr, small_shape(f));
    });
    require(f.full_equal(before) && f.expert_descriptors_unchanged(descriptors),
            "null staging rejection changed storage or descriptors");
  }

  for (unsigned which : {0u, 1u}) {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto layer0_kv = f.layer0_current_prefix();
    auto layer1_kv = f.layer1_current_prefix();
    if (which == 0)
      layer0_kv = std::span<std::uint16_t>(
          static_cast<std::uint16_t*>(nullptr), f.l);
    else
      layer1_kv = std::span<std::uint16_t>(
          static_cast<std::uint16_t*>(nullptr), f.l);
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_two_layer_forward(
          f.residual_span(), f.incoming_span(), f.position,
          f.layer0_history_span(), f.layer1_history_span(), params, work,
          f.out_prefix(), layer0_kv, layer1_kv, nullptr, small_shape(f));
    });
    require(f.full_equal(before) && f.expert_descriptors_unchanged(descriptors),
            "null formal KV rejection changed storage or descriptors");
  }

  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    const auto reject_shape = [&](auto shape) {
      rejects([&] {
        detail::evaluate_two_layer_forward(
            f.residual_span(), f.incoming_span(), f.position,
            f.layer0_history_span(), f.layer1_history_span(), params, work,
            f.out_prefix(), f.layer0_current_prefix(),
            f.layer1_current_prefix(), nullptr, shape);
      });
      require(f.full_equal(before) &&
                  f.expert_descriptors_unchanged(descriptors),
              "huge shape rejection changed storage or descriptors");
    };
    auto shape = small_shape(f);
    shape.block.attention.d = std::size_t{1} << 62;
    shape.block.attention.d -= shape.block.attention.d % 32;
    reject_shape(shape);
    shape = small_shape(f);
    shape.block.intermediate = std::size_t{1} << 62;
    reject_shape(shape);
    shape = small_shape(f);
    shape.block.experts = std::size_t{1} << 62;
    reject_shape(shape);
    shape = small_shape(f);
    shape.engram.d = std::size_t{1} << 62;
    reject_shape(shape);
    shape = small_shape(f);
    shape.engram.c = std::size_t{1} << 62;
    reject_shape(shape);
  }
}

void range_wrap_contract() {
  constexpr std::uintptr_t kNearMax =
      std::numeric_limits<std::uintptr_t>::max() - 1;
  const auto reject_wrap = [](Fixture& f, auto params, auto work,
                              detail::TwoLayerForwardTrace* trace,
                              std::span<const std::uint16_t> residual = {},
                              std::span<const std::uint32_t> incoming = {},
                              std::span<const std::uint16_t> layer0_history = {},
                              std::span<const std::uint16_t> layer1_history = {},
                              std::span<std::uint16_t> out = {},
                              std::span<std::uint16_t> layer0_kv = {},
                              std::span<std::uint16_t> layer1_kv = {}) {
    if (residual.empty()) residual = f.residual_span();
    if (incoming.empty()) incoming = f.incoming_span();
    if (layer0_history.empty()) layer0_history = f.layer0_history_span();
    if (layer1_history.empty()) layer1_history = f.layer1_history_span();
    if (out.empty()) out = f.out_prefix();
    if (layer0_kv.empty()) layer0_kv = f.layer0_current_prefix();
    if (layer1_kv.empty()) layer1_kv = f.layer1_current_prefix();
    const auto descriptors = f.expert_descriptors();
    rejects([&] {
      detail::evaluate_two_layer_forward(
          residual, incoming, f.position, layer0_history, layer1_history,
          params, work, out, layer0_kv, layer1_kv, trace, small_shape(f));
    });
    require(f.expert_descriptors_unchanged(descriptors),
            "range rejection changed a descriptor table");
  };

  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    params.layer0.ffn.experts = std::span<const core::RoutedExpert>(
        reinterpret_cast<const core::RoutedExpert*>(kNearMax), f.expert_count);
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr);
    require(f.full_equal(before), "layer0 expert-table wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    params.layer1.block.ffn.experts = std::span<const core::RoutedExpert>(
        reinterpret_cast<const core::RoutedExpert*>(kNearMax), f.expert_count);
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr);
    require(f.full_equal(before), "layer1 expert-table wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    params.layer1.engram.rows.hash_ids = std::span<const std::int64_t>(
        reinterpret_cast<const std::int64_t*>(kNearMax), f.c);
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr);
    require(f.full_equal(before), "Engram row-table wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr,
                std::span<const std::uint16_t>(
                    reinterpret_cast<const std::uint16_t*>(kNearMax),
                    core::kMhcCopies * f.d));
    require(f.full_equal(before), "residual wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {},
                std::span<std::uint32_t>(
                    reinterpret_cast<std::uint32_t*>(kNearMax),
                    core::kMhcCopies));
    require(f.full_equal(before), "incoming wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {}, {},
                std::span<const std::uint16_t>(
                    reinterpret_cast<const std::uint16_t*>(kNearMax),
                    f.layer0_history_span().size()));
    require(f.full_equal(before), "layer0 history wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {}, {}, {},
                std::span<const std::uint16_t>(
                    reinterpret_cast<const std::uint16_t*>(kNearMax),
                    f.layer1_history_span().size()));
    require(f.full_equal(before), "layer1 history wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    work.layer0_residual_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(kNearMax), core::kMhcCopies * f.d);
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr);
    require(f.full_equal(before), "layer0 residual stage wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    work.layer1_current_kv_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(kNearMax), f.l);
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr);
    require(f.full_equal(before), "layer1 KV stage wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {}, {}, {}, {},
                std::span<std::uint16_t>(
                    reinterpret_cast<std::uint16_t*>(kNearMax),
                    core::kMhcCopies * f.d));
    require(f.full_equal(before), "final output wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {}, {}, {}, {}, {},
                std::span<std::uint16_t>(
                    reinterpret_cast<std::uint16_t*>(kNearMax), f.l));
    require(f.full_equal(before), "layer0 KV output wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {}, {}, {}, {}, {}, {},
                std::span<std::uint16_t>(
                    reinterpret_cast<std::uint16_t*>(kNearMax), f.l));
    require(f.full_equal(before), "layer1 KV output wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::TwoLayerForwardTrace>();
    trace.layer0_next_pre_bits = std::span<std::uint32_t>(
        reinterpret_cast<std::uint32_t*>(kNearMax), core::kMhcCopies);
    const Fixture before = f;
    reject_wrap(f, params, work, &trace);
    require(f.full_equal(before), "trace wrap changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {}, {}, {}, {}, {},
                std::span<std::uint16_t>(
                    reinterpret_cast<std::uint16_t*>(0x1000),
                    std::numeric_limits<std::size_t>::max()), {});
    require(f.full_equal(before), "byte-count overflow changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {}, {}, {}, {}, {}, {},
                std::span<std::uint16_t>(
                    reinterpret_cast<std::uint16_t*>(0x1000),
                    std::numeric_limits<std::size_t>::max()));
    require(f.full_equal(before),
            "layer1 KV byte-count overflow changed storage");
  }
}

void alias_rejection_contract() {
  const auto reject_call =
      [](Fixture& f, auto params, auto work,
         detail::TwoLayerForwardTrace* trace, std::span<std::uint16_t> out = {},
         std::span<std::uint16_t> layer0_kv = {},
         std::span<std::uint16_t> layer1_kv = {},
         std::span<const std::uint16_t> residual = {},
         std::span<const std::uint32_t> incoming = {}) {
        if (out.empty()) out = f.out_prefix();
        if (layer0_kv.empty()) layer0_kv = f.layer0_current_prefix();
        if (layer1_kv.empty()) layer1_kv = f.layer1_current_prefix();
        if (residual.empty()) residual = f.residual_span();
        if (incoming.empty()) incoming = f.incoming_span();
        const auto descriptors = f.expert_descriptors();
        rejects([&] {
          detail::evaluate_two_layer_forward(
              residual, incoming, f.position, f.layer0_history_span(),
              f.layer1_history_span(), params, work, out, layer0_kv, layer1_kv,
              trace, small_shape(f));
        });
        require(f.expert_descriptors_unchanged(descriptors),
                "alias rejection changed a descriptor table");
      };

  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.out.size() + f.l, 0x3F80u);
    const auto shared_before = shared;
    auto out = std::span<std::uint16_t>(shared);
    auto layer0_kv =
        std::span<std::uint16_t>(shared).subspan(f.out.size(), f.l);
    reject_call(f, params, work, nullptr, out, layer0_kv);
    require(f.full_equal(before) && shared == shared_before,
            "final output/layer0 KV alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.out.size() + f.l, 0x3F80u);
    const auto shared_before = shared;
    auto out = std::span<std::uint16_t>(shared);
    auto layer1_kv =
        std::span<std::uint16_t>(shared).subspan(f.out.size(), f.l);
    reject_call(f, params, work, nullptr, out, {}, layer1_kv);
    require(f.full_equal(before) && shared == shared_before,
            "final output/layer1 KV alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.layer0_current_kv_out.size() + f.l,
                                      0x3F80u);
    const auto shared_before = shared;
    auto layer0_kv = std::span<std::uint16_t>(shared);
    auto layer1_kv =
        std::span<std::uint16_t>(shared).subspan(f.layer0_current_kv_out.size(),
                                                 f.l);
    reject_call(f, params, work, nullptr, {}, layer0_kv, layer1_kv);
    require(f.full_equal(before) && shared == shared_before,
            "layer0 KV/layer1 KV alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.layer0.ffn.post.expanded_bits =
        work.layer1.block.ffn.post.expanded_bits;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "cross-layer write/write alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.layer1.engram_residual_bf16 = work.layer0_residual_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "layer1 stage/layer0 handoff alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.layer0_current_kv_bf16 = work.layer1_current_kv_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "cross-layer KV stage alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    params.layer0.ffn.norm_weight =
        work.layer1.block.ffn.collapsed_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "layer0 read/layer1 write alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    params.layer1.block.ffn.norm_weight =
        work.layer0.ffn.collapsed_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "layer1 read/layer0 write alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    const auto descriptors = f.expert_descriptors();
    const std::size_t table_bytes =
        f.layer1.block.experts.size() * sizeof(core::RoutedExpert);
    require(table_bytes >=
                core::kMhcCopies * f.d * sizeof(std::uint32_t),
            "layer.1 expert table is too small for this alias probe");
    work.layer0.ffn.post.expanded_bits = std::span<std::uint32_t>(
        reinterpret_cast<std::uint32_t*>(f.layer1.block.experts.data()),
        core::kMhcCopies * f.d);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before) &&
                f.expert_descriptors_unchanged(descriptors),
            "layer1 descriptor table/layer0 write alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    const auto descriptors = f.expert_descriptors();
    const std::size_t table_bytes =
        f.layer0.experts.size() * sizeof(core::RoutedExpert);
    require(table_bytes >=
                core::kMhcCopies * f.d * sizeof(std::uint32_t),
            "layer.0 expert table is too small for this alias probe");
    work.layer1.block.ffn.post.expanded_bits = std::span<std::uint32_t>(
        reinterpret_cast<std::uint32_t*>(f.layer0.experts.data()),
        core::kMhcCopies * f.d);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before) &&
                f.expert_descriptors_unchanged(descriptors),
            "layer0 descriptor table/layer1 write alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.layer0_residual_bf16 = f.layer0_current_prefix();
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "layer0 stage/formal output alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.layer1_current_kv_bf16 = f.layer1_current_prefix();
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "layer1 stage/formal output alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::TwoLayerForwardTrace>();
    trace.layer0_residual_bf16 = work.layer0_residual_bf16;
    reject_call(f, params, work, &trace);
    require(f.full_equal(before),
            "observation/handoff alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::TwoLayerForwardTrace>();
    trace.layer0_next_pre_bits = std::span<std::uint32_t>(
        reinterpret_cast<std::uint32_t*>(f.out_prefix().data()),
        core::kMhcCopies);
    reject_call(f, params, work, &trace);
    require(f.full_equal(before),
            "observation/output alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::TwoLayerForwardTrace>();
    trace.layer0_residual_bf16 = std::span<std::uint16_t>(
        const_cast<std::uint16_t*>(f.residual_span().data()),
        f.residual_span().size());
    reject_call(f, params, work, &trace);
    require(f.full_equal(before),
            "observation/input alias changed storage");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.out.size() + core::kMhcCopies * f.d,
                                      0x3F80u);
    const auto shared_before = shared;
    auto out = std::span<std::uint16_t>(shared);
    work.layer0_residual_bf16 =
        std::span<std::uint16_t>(shared).subspan(
            f.out.size(), core::kMhcCopies * f.d);
    reject_call(f, params, work, nullptr, out);
    require(f.full_equal(before) && shared == shared_before,
            "workspace/formal-tail alias changed storage");
  }

  // Positive controls: cross-layer shared read-only material, exactly adjacent
  // new stages, reuse only of an unused stage tail, and a read-only formal tail.
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    params.layer1.block.ffn.norm_weight = params.layer0.ffn.norm_weight;
    const auto descriptors = f.expert_descriptors();
    detail::evaluate_two_layer_forward(
        f.residual_span(), f.incoming_span(), f.position,
        f.layer0_history_span(), f.layer1_history_span(), params, work,
        f.out_prefix(), f.layer0_current_prefix(), f.layer1_current_prefix(),
        nullptr, small_shape(f));
    require(all_nonfill(f.out_prefix()) &&
                f.expert_descriptors_unchanged(descriptors),
            "shared cross-layer read-only call did not complete");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(core::kMhcCopies * f.d + f.l + f.l,
                                      0x3F80u);
    work.layer0_residual_bf16 =
        std::span<std::uint16_t>(shared).first(core::kMhcCopies * f.d);
    work.layer0_current_kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(core::kMhcCopies * f.d, f.l);
    work.layer1_current_kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(
            core::kMhcCopies * f.d + f.l, f.l);
    const auto descriptors = f.expert_descriptors();
    detail::evaluate_two_layer_forward(
        f.residual_span(), f.incoming_span(), f.position,
        f.layer0_history_span(), f.layer1_history_span(), params, work,
        f.out_prefix(), f.layer0_current_prefix(), f.layer1_current_prefix(),
        nullptr, small_shape(f));
    require(all_nonfill(f.out_prefix()) &&
                f.expert_descriptors_unchanged(descriptors),
            "adjacent new-stage call did not complete");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(core::kMhcCopies * f.d + 1 + f.l,
                                      0x3F80u);
    work.layer0_residual_bf16 =
        std::span<std::uint16_t>(shared).first(core::kMhcCopies * f.d + 1);
    work.layer0_current_kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(core::kMhcCopies * f.d, f.l);
    const auto descriptors = f.expert_descriptors();
    detail::evaluate_two_layer_forward(
        f.residual_span(), f.incoming_span(), f.position,
        f.layer0_history_span(), f.layer1_history_span(), params, work,
        f.out_prefix(), f.layer0_current_prefix(), f.layer1_current_prefix(),
        nullptr, small_shape(f));
    require(all_nonfill(f.out_prefix()) &&
                f.expert_descriptors_unchanged(descriptors),
            "tail-sharing new-stage call did not complete");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.out.size() + f.d, 0x3F80u);
    const auto shared_before = shared;
    params.layer0.ffn.norm_weight =
        std::span<const std::uint16_t>(shared).subspan(f.out.size(), f.d);
    const auto descriptors = f.expert_descriptors();
    detail::evaluate_two_layer_forward(
        f.residual_span(), f.incoming_span(), f.position,
        f.layer0_history_span(), f.layer1_history_span(), params, work,
        std::span<std::uint16_t>(shared), f.layer0_current_prefix(),
        f.layer1_current_prefix(), nullptr, small_shape(f));
    require(all_nonfill(std::span<const std::uint16_t>(
                shared.data(), core::kMhcCopies * f.d)) &&
                f.expert_descriptors_unchanged(descriptors),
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
  // Layer.0 numerical failure after its Attention stage produced a KV row.
  for (bool observed : {false, true}) {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    f.make_runtime_layer0();
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::TwoLayerForwardTrace>();
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    rejects_runtime([&] {
      detail::evaluate_two_layer_forward(
          f.residual_span(), f.incoming_span(), f.position,
          f.layer0_history_span(), f.layer1_history_span(), params, work,
          f.out_prefix(), f.layer0_current_prefix(), f.layer1_current_prefix(),
          observed ? &trace : nullptr, small_shape(f));
    });
    require(f.readonly_equal(before) && f.formal_equal(before) &&
                f.expert_descriptors_unchanged(descriptors),
            "layer.0 runtime failure changed read-only/formal storage");
    require(f.tails_intact(), "layer.0 runtime failure changed a tail");
    require(all_nonfill(f.layer0.swa.current_work_prefix()),
            "layer.0 runtime failure did not reach the Attention KV work");
    require(all_fill(f.layer0.current_work_prefix()),
            "layer.0 runtime failure committed the Block KV staging row");
    require(all_fill(f.out_prefix()),
            "layer.0 runtime failure published the final residual");
    require(all_fill(f.layer0_current_prefix()) &&
                all_fill(f.layer1_current_prefix()),
            "layer.0 runtime failure published a current KV row");
    if (observed)
      require(all_fill(f.t_layer0_residual_prefix()) &&
                  all_fill32(f.t_layer0_pre_prefix()),
              "layer.0 runtime failure published observations");
  }

  // Layer.1 Engram numerical failure after the complete layer.0 handoff.
  for (bool observed : {false, true}) {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    f.make_runtime_engram();
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::TwoLayerForwardTrace>();
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    rejects_runtime([&] {
      detail::evaluate_two_layer_forward(
          f.residual_span(), f.incoming_span(), f.position,
          f.layer0_history_span(), f.layer1_history_span(), params, work,
          f.out_prefix(), f.layer0_current_prefix(), f.layer1_current_prefix(),
          observed ? &trace : nullptr, small_shape(f));
    });
    require(f.readonly_equal(before) && f.formal_equal(before) &&
                f.expert_descriptors_unchanged(descriptors),
            "Engram runtime failure changed read-only/formal storage");
    require(f.tails_intact(), "Engram runtime failure changed a tail");
    require(all_nonfill(f.layer0_residual_prefix()),
            "Engram failure did not receive a completed layer.0 handoff");
    require(all_nonfill(f.layer0_current_work_prefix()),
            "Engram failure did not receive a completed layer.0 KV row");
    require(all_fill(f.out_prefix()),
            "Engram runtime failure published the final residual");
    require(all_fill(f.layer0_current_prefix()) &&
                all_fill(f.layer1_current_prefix()),
            "Engram runtime failure published a current KV row");
    if (observed)
      require(all_fill(f.t_layer0_residual_prefix()) &&
                  all_fill32(f.t_layer0_pre_prefix()),
              "Engram runtime failure published observations");
  }

  // Layer.1 SWA numerical failure after Engram produced its actual row.
  for (bool observed : {false, true}) {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    f.make_runtime_layer1_swa();
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::TwoLayerForwardTrace>();
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    rejects_runtime([&] {
      detail::evaluate_two_layer_forward(
          f.residual_span(), f.incoming_span(), f.position,
          f.layer0_history_span(), f.layer1_history_span(), params, work,
          f.out_prefix(), f.layer0_current_prefix(), f.layer1_current_prefix(),
          observed ? &trace : nullptr, small_shape(f));
    });
    require(f.readonly_equal(before) && f.formal_equal(before) &&
                f.expert_descriptors_unchanged(descriptors),
            "layer.1 SWA runtime failure changed read-only/formal storage");
    require(f.tails_intact(), "layer.1 SWA runtime failure changed a tail");
    require(all_nonfill(f.layer0_residual_prefix()) &&
                all_nonfill(f.layer0_current_work_prefix()),
            "layer.1 SWA runtime failure lost the layer.0 handoff");
    require(all_nonfill(f.layer1.engram_residual_prefix()),
            "layer.1 SWA runtime failure lost the completed Engram row");
    require(all_fill(f.out_prefix()),
            "layer.1 SWA runtime failure published the final residual");
    require(all_fill(f.layer0_current_prefix()) &&
                all_fill(f.layer1_current_prefix()),
            "layer.1 SWA runtime failure published a current KV row");
    if (observed)
      require(all_fill(f.t_layer0_residual_prefix()) &&
                  all_fill32(f.t_layer0_pre_prefix()),
              "layer.1 SWA runtime failure published observations");
  }
}

void descriptor_snapshot_contract() {
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const auto saved = f.expert_descriptors();
    require(f.expert_descriptors_unchanged(saved),
            "fresh descriptor snapshot differs");
    const Fixture copy = f;
    require(f.expert_descriptors_unchanged(saved),
            "copying the fixture changed the source descriptor snapshot");
    require(copy.expert_descriptors_unchanged(copy.expert_descriptors()),
            "copy descriptor snapshot is inconsistent");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const auto saved = f.expert_descriptors();
    f.layer0.experts.front().w1.n += 1;
    require(!f.expert_descriptors_unchanged(saved),
            "layer0 expert n mutation was not detected");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const auto saved = f.expert_descriptors();
    f.layer1.block.experts[1].w2.k += 1;
    require(!f.expert_descriptors_unchanged(saved),
            "layer1 expert k mutation was not detected");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const auto saved = f.expert_descriptors();
    f.layer0.experts[2].w3.w_packed = f.layer0.experts[3].w3.w_packed;
    require(!f.expert_descriptors_unchanged(saved),
            "layer0 expert span redirection was not detected");
  }
  {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    const auto saved = f.expert_descriptors();
    f.layer1.block.experts.pop_back();
    require(!f.expert_descriptors_unchanged(saved),
            "layer1 descriptor count change was not detected");
  }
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
  Fixture ordinary = cheap_fixture(1);
  const auto ordinary_descriptors = ordinary.expert_descriptors();
  without_allocations([&] { run(ordinary, false); });
  require_success_shape(ordinary);
  require(ordinary.expert_descriptors_unchanged(ordinary_descriptors),
          "ordinary no-allocation success changed a descriptor table");

  Fixture traced = cheap_fixture(1);
  const auto traced_descriptors = traced.expert_descriptors();
  without_allocations([&] { run(traced, true); });
  require_success_shape(traced);
  require_trace_matches_workspace(traced);
  require(traced.expert_descriptors_unchanged(traced_descriptors),
          "trace no-allocation success changed a descriptor table");
}

struct BoundedStackCall {
  Fixture* fixture;
  bool observed;
  bool ok;
  std::string error;
};

void* bounded_stack_entry(void* argument) {
  auto* call = static_cast<BoundedStackCall*>(argument);
  try {
    (void)run(*call->fixture, call->observed);
    call->ok = true;
  } catch (const std::exception& error) {
    call->ok = false;
    call->error = error.what();
  } catch (...) {
    call->ok = false;
    call->error = "unknown failure";
  }
  return nullptr;
}

// Bounded automatic-storage probe: a successful tiny call on a 2 MiB thread
// stack. This is dynamic evidence, not a static stack-usage proof.
void bounded_stack_contract() {
  for (bool observed : {false, true}) {
    Fixture fixture = cheap_fixture(1);
    const auto descriptors = fixture.expert_descriptors();
    BoundedStackCall call{&fixture, observed, false, {}};
    pthread_attr_t attributes;
    require(::pthread_attr_init(&attributes) == 0, "pthread_attr_init failed");
    const int sized =
        ::pthread_attr_setstacksize(&attributes, std::size_t{2} << 20);
    pthread_t thread;
    const int started = sized == 0
                            ? ::pthread_create(&thread, &attributes,
                                               bounded_stack_entry, &call)
                            : -1;
    ::pthread_attr_destroy(&attributes);
    require(started == 0, "pthread_create failed");
    require(::pthread_join(thread, nullptr) == 0, "pthread_join failed");
    require(call.ok, std::string("bounded-stack call failed: ") + call.error);
    require(fixture.expert_descriptors_unchanged(descriptors),
            "bounded-stack success changed a descriptor table");
  }
}

// Fast directed certification suite: three independent budget sources. Each
// zero budget must surface the exact upstream runtime failure and publish no
// formal result or observation.
void certification_contract() {
  for (unsigned which : {0u, 1u, 2u}) {
    for (bool observed : {false, true}) {
      Fixture f = cheap_fixture(1);
      auto params = f.params();
      auto work = f.workspace();
      auto trace = f.template trace<detail::TwoLayerForwardTrace>();
      const auto descriptors = f.expert_descriptors();
      f.reset_destinations();
      const Fixture before = f;
      const auto call = [&] {
        detail::evaluate_two_layer_forward(
            f.residual_span(), f.incoming_span(), f.position,
            f.layer0_history_span(), f.layer1_history_span(), params, work,
            f.out_prefix(), f.layer0_current_prefix(),
            f.layer1_current_prefix(), observed ? &trace : nullptr,
            small_shape(f), which == 0 ? 0u : 12288u,
            which == 1 ? 0u : 12288u, which == 2 ? 0u : 12288u);
      };
      if (which == 1)
        rejects_cert_engram(call);
      else
        rejects_cert_swa(call);
      require(f.readonly_equal(before) && f.formal_equal(before) &&
                  f.expert_descriptors_unchanged(descriptors) &&
                  f.tails_intact(),
              "certification exhaustion changed protected storage");
      require(all_fill(f.out_prefix()) &&
                  all_fill(f.layer0_current_prefix()) &&
                  all_fill(f.layer1_current_prefix()),
              "certification exhaustion published a formal result");
      if (observed)
        require(all_fill(f.t_layer0_residual_prefix()) &&
                    all_fill32(f.t_layer0_pre_prefix()),
                "certification exhaustion published observations");

      if (which == 0) {
        require(all_fill(f.layer0_residual_prefix()) &&
                    all_fill(f.layer0_current_work_prefix()),
                "layer.0 budget exhaustion followed a completed layer.0 stage");
        require(all_fill(f.layer1_current_work_prefix()) &&
                    all_fill(f.layer1.engram_residual_prefix()),
                "layer.0 budget exhaustion touched a layer.1 stage");
      } else {
        require(all_nonfill(f.layer0_residual_prefix()) &&
                    all_nonfill(f.layer0_current_work_prefix()),
                "downstream budget exhaustion did not receive the layer.0 row");
      }
      if (which == 1)
        require(all_fill(f.layer1_current_work_prefix()) &&
                    all_fill(f.layer1.engram_residual_prefix()),
                "Engram budget exhaustion touched the layer.1 KV stage");
      if (which == 2)
        require(all_nonfill(f.layer1.engram_residual_prefix()) &&
                    all_fill(f.layer1_current_work_prefix()),
                "layer.1 SWA budget exhaustion lost the Engram row or wrote KV");
    }
  }

  // Off-ladder budgets are metadata rejections before evaluation.
  for (unsigned which : {0u, 1u, 2u}) {
    Fixture f(two_layer_forward_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::TwoLayerForwardTrace>();
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_two_layer_forward(
          f.residual_span(), f.incoming_span(), f.position,
          f.layer0_history_span(), f.layer1_history_span(), params, work,
          f.out_prefix(), f.layer0_current_prefix(), f.layer1_current_prefix(),
          &trace, small_shape(f), which == 0 ? 1u : 12288u,
          which == 1 ? 1u : 12288u, which == 2 ? 1u : 12288u);
    });
    require(f.full_equal(before) && f.expert_descriptors_unchanged(descriptors),
            "off-ladder budget rejection changed storage or descriptors");
  }
}

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 4> kFlush = {0x0000u, 0x8000u, 0x0040u,
                                              0x8040u};
  constexpr std::array<unsigned, 2> kSticky = {0x0000u, 0x003Fu};

  const unsigned saved = _mm_getcsr();
  Fixture base_ordinary = cheap_fixture(1);
  const auto base_ordinary_descriptors = base_ordinary.expert_descriptors();
  const auto base_ordinary_next = run(base_ordinary, false);
  require(base_ordinary.expert_descriptors_unchanged(
              base_ordinary_descriptors),
          "base ordinary success changed a descriptor table");
  Fixture base_traced = cheap_fixture(1);
  const auto base_traced_descriptors = base_traced.expert_descriptors();
  const auto base_traced_next = run(base_traced, true);
  require(base_traced.expert_descriptors_unchanged(base_traced_descriptors),
          "base trace success changed a descriptor table");

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      for (const unsigned sticky : kSticky) {
        const unsigned setting =
            (saved & ~0xE07Fu) | 0x1F80u | rounding | flush | sticky;
        std::cout << "P0047 environment: rounding=" << std::hex << rounding
                  << " flush=" << flush << " sticky=" << sticky << std::dec
                  << '\n' << std::flush;

        Fixture ordinary = cheap_fixture(1);
        const auto ordinary_descriptors = ordinary.expert_descriptors();
        std::array<std::uint32_t, core::kMhcCopies> ordinary_next{};
        with_csr(setting, [&] { ordinary_next = run(ordinary, false); });
        require(ordinary.expert_descriptors_unchanged(ordinary_descriptors),
                "ordinary success changed descriptors under an environment mode");
        require(ordinary.out == base_ordinary.out &&
                    ordinary.layer0_current_kv_out ==
                        base_ordinary.layer0_current_kv_out &&
                    ordinary.layer1_current_kv_out ==
                        base_ordinary.layer1_current_kv_out &&
                    ordinary_next == base_ordinary_next,
                "ordinary success depends on the floating-point environment");

        Fixture traced = cheap_fixture(1);
        const auto traced_descriptors = traced.expert_descriptors();
        std::array<std::uint32_t, core::kMhcCopies> traced_next{};
        with_csr(setting, [&] { traced_next = run(traced, true); });
        require(traced.expert_descriptors_unchanged(traced_descriptors),
                "trace success changed descriptors under an environment mode");
        require(traced.formal_equal(base_traced) &&
                    traced_next == base_traced_next,
                "trace success depends on the floating-point environment");

        for (bool observed : {false, true}) {
          Fixture reject = cheap_fixture(1);
          auto bad = reject.params();
          auto reject_work = reject.workspace();
          auto reject_trace =
              reject.template trace<detail::TwoLayerForwardTrace>();
          bad.layer1.block.ffn.norm_weight =
              bad.layer1.block.ffn.norm_weight.first(
                  bad.layer1.block.ffn.norm_weight.size() - 1);
          const auto reject_descriptors = reject.expert_descriptors();
          const Fixture reject_before = reject;
          with_csr(setting, [&] {
            rejects([&] {
              detail::evaluate_two_layer_forward(
                  reject.residual_span(), reject.incoming_span(),
                  reject.position, reject.layer0_history_span(),
                  reject.layer1_history_span(), bad, reject_work,
                  reject.out_prefix(), reject.layer0_current_prefix(),
                  reject.layer1_current_prefix(),
                  observed ? &reject_trace : nullptr, small_shape(reject));
            });
          });
          require(reject.full_equal(reject_before) &&
                      reject.expert_descriptors_unchanged(reject_descriptors),
                  "external rejection changed storage under an environment mode");
        }

        for (bool observed : {false, true}) {
          Fixture runtime = cheap_fixture(1);
          runtime.make_runtime_engram();
          runtime.reset_destinations();
          auto runtime_params = runtime.params();
          auto runtime_work = runtime.workspace();
          auto runtime_trace =
              runtime.template trace<detail::TwoLayerForwardTrace>();
          const auto runtime_descriptors = runtime.expert_descriptors();
          const Fixture runtime_before = runtime;
          with_csr(setting, [&] {
            rejects_runtime([&] {
              detail::evaluate_two_layer_forward(
                  runtime.residual_span(), runtime.incoming_span(),
                  runtime.position, runtime.layer0_history_span(),
                  runtime.layer1_history_span(), runtime_params, runtime_work,
                  runtime.out_prefix(), runtime.layer0_current_prefix(),
                  runtime.layer1_current_prefix(),
                  observed ? &runtime_trace : nullptr, small_shape(runtime));
            });
          });
          require(runtime.readonly_equal(runtime_before) &&
                      runtime.formal_equal(runtime_before) &&
                      runtime.expert_descriptors_unchanged(
                          runtime_descriptors) &&
                      runtime.tails_intact(),
                  "runtime failure changed protected storage under an environment mode");
          require(all_fill(runtime.out_prefix()) &&
                      all_fill(runtime.layer0_current_prefix()) &&
                      all_fill(runtime.layer1_current_prefix()),
                  "runtime failure published a formal result");
        }
      }
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

// Proves that the joint metadata, capacity, address and storage preflight
// completes before any external content is read, that a generated future stage
// is not read during preflight, and that the poison is effective. The payload
// is ASan-poison when instrumented, otherwise a PROT_NONE page in a child.
void poisoned_payload_order_contract() {
  enum class PoisonMode {
    metadata,
    capacity,
    address,
    alias,
    later_metadata,
    later_capacity,
    future_stage_content,
    content,
    read
  };
  enum class PoisonTarget {
    layer1_engram,
    layer1_bias,
    layer0_early,
    future_stage
  };
  const long page_size = ::sysconf(_SC_PAGESIZE);
  require(page_size > 0, "page size is unavailable");
  void* page = ::mmap(nullptr, static_cast<std::size_t>(page_size),
                      PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1,
                      0);
  require(page != MAP_FAILED, "mmap failed");
#if !defined(__SANITIZE_ADDRESS__)
  require(::mprotect(page, static_cast<std::size_t>(page_size), PROT_NONE) == 0,
          "mprotect failed");
#endif

  const auto run_child = [&](PoisonTarget target, bool observed,
                             PoisonMode mode) {
    const bool capture_stderr =
        mode == PoisonMode::read || mode == PoisonMode::content;
    int pipe_fds[2] = {-1, -1};
    if (capture_stderr) require(::pipe(pipe_fds) == 0, "pipe failed");
    const pid_t child = ::fork();
    require(child >= 0, "fork failed");
    if (child == 0) {
      if (capture_stderr) {
        ::close(pipe_fds[0]);
        ::dup2(pipe_fds[1], STDERR_FILENO);
        ::close(pipe_fds[1]);
      }
#if defined(__SANITIZE_ADDRESS__)
      __asan_poison_memory_region(page, static_cast<std::size_t>(page_size));
#endif
      if (mode == PoisonMode::read) {
        volatile const std::uint8_t* direct =
            static_cast<volatile const std::uint8_t*>(page);
        volatile std::uint8_t sink = *direct;
        (void)sink;
        ::_exit(3);
      }
      try {
        Fixture f(two_layer_forward_test::kTinyShape, 1);
        auto params = f.params();
        auto work = f.workspace();
        auto trace = f.template trace<detail::TwoLayerForwardTrace>();
        auto out = f.out_prefix();
        if (target == PoisonTarget::layer1_engram) {
          params.layer1.engram.rows.w_codes = std::span<const std::uint8_t>(
              static_cast<const std::uint8_t*>(page), f.c * f.j);
        } else if (target == PoisonTarget::layer1_bias) {
          params.layer1.block.ffn.image_token = false;
          params.layer1.block.ffn.bias_vl = std::span<const std::uint32_t>(
              static_cast<const std::uint32_t*>(page),
              f.layer1.block.ffn_bias_vl.size());
        } else if (target == PoisonTarget::layer0_early) {
          // Legal address and length; only the contents are inaccessible.
          params.layer0.ffn.norm_weight = std::span<const std::uint16_t>(
              static_cast<const std::uint16_t*>(page), f.d);
        }
        switch (mode) {
          case PoisonMode::metadata:
            if (target == PoisonTarget::layer1_engram) {
              params.layer1.block.ffn.gate.n += 1;
              params.layer1.block.ffn.gate.k += 1;
            } else {
              params.layer0.ffn.gate.k += 1;
            }
            break;
          case PoisonMode::capacity:
            if (target == PoisonTarget::layer1_engram)
              work.layer1.block.ffn.normalized_bf16 =
                  work.layer1.block.ffn.normalized_bf16.first(
                      work.layer1.block.ffn.normalized_bf16.size() - 1);
            else
              work.layer1_current_kv_bf16 =
                  work.layer1_current_kv_bf16.first(
                      work.layer1_current_kv_bf16.size() - 1);
            break;
          case PoisonMode::address:
            if (target == PoisonTarget::layer1_engram)
              out = std::span<std::uint16_t>(
                  reinterpret_cast<std::uint16_t*>(
                      std::numeric_limits<std::uintptr_t>::max() - 1),
                  core::kMhcCopies * f.d);
            else
              work.layer0_residual_bf16 = std::span<std::uint16_t>(
                  reinterpret_cast<std::uint16_t*>(
                      std::numeric_limits<std::uintptr_t>::max() - 1),
                  core::kMhcCopies * f.d);
            break;
          case PoisonMode::alias:
            if (target == PoisonTarget::layer1_engram)
              work.layer0_residual_bf16 = work.layer0_current_kv_bf16;
            else
              work.layer1.engram_residual_bf16 = work.layer0_residual_bf16;
            break;
          case PoisonMode::later_metadata:
            params.layer1.block.ffn.gate.k += 1;
            break;
          case PoisonMode::later_capacity:
            work.layer1_current_kv_bf16 =
                work.layer1_current_kv_bf16.first(
                    work.layer1_current_kv_bf16.size() - 1);
            break;
          case PoisonMode::future_stage_content:
            // Valid metadata; an invalid late external content must be
            // rejected by content preflight without touching the future stage.
            f.layer1.engram.row_codes.back() = 0x7Fu;
            work.layer0_residual_bf16 = std::span<std::uint16_t>(
                static_cast<std::uint16_t*>(page), core::kMhcCopies * f.d);
            break;
          case PoisonMode::content:
          case PoisonMode::read:
            break;
        }
        detail::evaluate_two_layer_forward(
            f.residual_span(), f.incoming_span(), f.position,
            f.layer0_history_span(), f.layer1_history_span(), params, work, out,
            f.layer0_current_prefix(), f.layer1_current_prefix(),
            observed ? &trace : nullptr, small_shape(f));
      } catch (const std::invalid_argument&) {
        ::_exit(0);
      } catch (...) {
        ::_exit(2);
      }
      ::_exit(3);
    }
    if (capture_stderr) ::close(pipe_fds[1]);
    std::string report;
    if (capture_stderr) {
      char buffer[512];
      ssize_t count = 0;
      while ((count = ::read(pipe_fds[0], buffer, sizeof buffer)) > 0)
        report.append(buffer, static_cast<std::size_t>(count));
      ::close(pipe_fds[0]);
    }
    int status = 0;
    require(::waitpid(child, &status, 0) == child, "waitpid failed");
    if (mode == PoisonMode::read || mode == PoisonMode::content) {
#if defined(__SANITIZE_ADDRESS__)
      require(WIFEXITED(status) && WEXITSTATUS(status) == 86,
              "ASan poisoned read did not exit with 86");
      require(report.find("AddressSanitizer") != std::string::npos ||
                  report.find("use-after-poison") != std::string::npos,
              "ASan poisoned read did not emit its report marker");
#else
      require(WIFSIGNALED(status) &&
                  (WTERMSIG(status) == SIGSEGV || WTERMSIG(status) == SIGBUS),
              "ordinary poisoned read did not raise SIGSEGV/SIGBUS");
#endif
      return;
    }
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "late content was read before metadata/capacity/address/alias/future-stage rejection");
  };
  try {
    for (PoisonTarget target :
         {PoisonTarget::layer1_engram, PoisonTarget::layer1_bias})
      for (bool observed : {false, true})
        for (PoisonMode mode :
             {PoisonMode::metadata, PoisonMode::capacity, PoisonMode::address,
              PoisonMode::alias, PoisonMode::content, PoisonMode::read})
          run_child(target, observed, mode);

    // A legal-address layer.0 payload is poisoned; a later-layer metadata or
    // capacity fault must reject before any early content is read.
    for (bool observed : {false, true})
      for (PoisonMode mode :
           {PoisonMode::later_metadata, PoisonMode::later_capacity,
            PoisonMode::content})
        run_child(PoisonTarget::layer0_early, observed, mode);

    // Valid metadata, a poisoned future stage, and an invalid late external
    // content: content preflight must reject without reading the future stage.
    for (bool observed : {false, true})
      run_child(PoisonTarget::future_stage, observed,
                PoisonMode::future_stage_content);
  } catch (...) {
    ::munmap(page, static_cast<std::size_t>(page_size));
    throw;
  }
  require(::munmap(page, static_cast<std::size_t>(page_size)) == 0,
          "munmap failed");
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
      std::cerr << "two_layer_forward_contract: unknown argument\n";
      return 2;
    }
  }
  if (suite.empty()) suite = "contract";
  try {
    if (suite == "contract") {
      metadata_contract();
      stage("descriptor snapshot");
      descriptor_snapshot_contract();
      stage("capacity");
      capacity_contract();
      stage("range wrap");
      range_wrap_contract();
      stage("alias");
      alias_rejection_contract();
      stage("certification");
      certification_contract();
      stage("failure atomicity");
      failure_atomicity_contract();
      stage("bounded stack");
      bounded_stack_contract();
      stage("poisoned payload order");
      poisoned_payload_order_contract();
      stage("success/observation");
      success_and_observation_contract();
      stage("resource");
      resource_contract();
    } else if (suite == "environment") {
      environment_contract();
    } else if (suite == "certification") {
      certification_contract();
    } else {
      std::cerr << "two_layer_forward_contract: unknown suite\n";
      return 2;
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0047 contract: " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0047 two-layer composition contract suite passed: " << suite
            << '\n';
  return 0;
}
