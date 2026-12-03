// P0046 layer.1 composition metadata, capacity, failure, resource and
// environment contract suite. Small private matrices keep the fixed model
// heads/head_dim; the model-sized public path is exercised once by the public
// consumer.

#include "df/block/layer1_block.h"
#include "layer1_block_detail.h"
#include "layer1_block_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <new>
#include <pthread.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace core = df::core;
namespace detail = df::block::detail;
using layer1_block_test::Fixture;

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
  std::cout << "P0046 contract: " << name << '\n' << std::flush;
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

// A zero certification budget is a valid private budget, so these are narrow
// runtime failures rather than generic invalid-argument rejections: the exact
// sigmoid/exp certification message must propagate. mHC exhaustion is not
// claimed.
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
          "successful layer.1 call allocated storage");
}

detail::Layer1BlockShape small_shape(const Fixture& f) {
  return f.template shape_of<detail::Layer1BlockShape>();
}

Fixture cheap_fixture(std::uint32_t position = 0) {
  Fixture f(layer1_block_test::kTinyShape, position);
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
    require(unchanged, "layer.1 call changed MXCSR");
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
                                               unsigned engram_precision = 12288,
                                               unsigned swa_precision = 12288) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  const auto shape = small_shape(f);
  if (observed) {
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    return detail::evaluate_layer1_block(
        f.residual_span(), f.incoming_span(), f.position, f.history_span(),
        params, work, f.out_prefix(), f.current_prefix(), &trace, shape,
        engram_precision, swa_precision);
  }
  return detail::evaluate_layer1_block(
      f.residual_span(), f.incoming_span(), f.position, f.history_span(),
      params, work, f.out_prefix(), f.current_prefix(), nullptr, shape,
      engram_precision, swa_precision);
}

void run_full(Fixture& f, bool observed) {
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace_full();
  const auto shape = small_shape(f);
  if (observed) {
    auto trace = f.template trace_full<detail::Layer1BlockTrace>();
    detail::evaluate_layer1_block(f.residual_span(), f.incoming_span(),
                                  f.position, f.history_span(), params, work,
                                  f.out_span(), f.current_span(), &trace,
                                  shape);
  } else {
    detail::evaluate_layer1_block(f.residual_span(), f.incoming_span(),
                                  f.position, f.history_span(), params, work,
                                  f.out_span(), f.current_span(), nullptr,
                                  shape);
  }
}

bool all_nonfill(std::span<const std::uint16_t> values) {
  return std::none_of(values.begin(), values.end(), [](std::uint16_t value) {
    return value == layer1_block_test::kFill16;
  });
}

bool all_fill(std::span<const std::uint16_t> values) {
  return std::all_of(values.begin(), values.end(), [](std::uint16_t value) {
    return value == layer1_block_test::kFill16;
  });
}

bool all_fill32(std::span<const std::uint32_t> values) {
  return std::all_of(values.begin(), values.end(), [](std::uint32_t value) {
    return value == layer1_block_test::kFill32;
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
  require(all_nonfill(f.engram_residual_prefix()),
          "Engram residual staging prefix was not written");
  require(std::all_of(f.out_prefix().begin(), f.out_prefix().end(), finite_bf16),
          "successful residual output must be finite");
  require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(),
                      finite_bf16),
          "successful current KV must be finite");
  require(std::all_of(f.engram_residual_prefix().begin(),
                      f.engram_residual_prefix().end(), finite_bf16),
          "successful Engram residual must be finite");
  require(f.tails_intact(), "a destination or descriptor tail changed");
}

void require_trace_matches_workspace(const Fixture& f) {
  require(std::equal(f.t_engram_prefix().begin(), f.t_engram_prefix().end(),
                     f.engram_residual_prefix().begin()),
          "observed Engram residual differs from the actual staging row");
  require(std::equal(f.t_seam_residual_prefix().begin(),
                     f.t_seam_residual_prefix().end(),
                     f.attention_residual_prefix().begin()),
          "observed seam residual differs from the FFN input staging row");
  require(std::find_if(f.t_seam_pre_prefix().begin(),
                       f.t_seam_pre_prefix().end(),
                       [](std::uint32_t value) {
                         return value == layer1_block_test::kFill32;
                       }) == f.t_seam_pre_prefix().end(),
          "observed seam pre was not written");
  require(std::all_of(f.t_seam_pre_prefix().begin(),
                      f.t_seam_pre_prefix().end(), finite_fp32),
          "observed seam pre is not finite FP32");
}

void success_and_observation_contract() {
  for (std::uint32_t position : {0u, 1u, 127u, 128u}) {
    stage(std::string("success p=") + std::to_string(position));
    Fixture ordinary = cheap_fixture(position);
    const auto ordinary_descriptors = ordinary.expert_descriptors();
    const auto ordinary_next = run(ordinary, false);
    require_success_shape(ordinary);
    require(ordinary.expert_descriptors_unchanged(ordinary_descriptors),
            "ordinary success changed the routed-expert descriptor table");

    Fixture traced = cheap_fixture(position);
    const auto traced_descriptors = traced.expert_descriptors();
    const auto traced_next = run(traced, true);
    require_success_shape(traced);
    require(traced.expert_descriptors_unchanged(traced_descriptors),
            "trace success changed the routed-expert descriptor table");
    require(ordinary.block.out == traced.block.out &&
                ordinary.block.current_kv_out == traced.block.current_kv_out &&
                ordinary_next == traced_next,
            "ordinary and observed calls disagree on formal results");
    require_trace_matches_workspace(traced);

    Fixture full = cheap_fixture(position);
    const auto full_descriptors = full.expert_descriptors();
    run_full(full, true);
    require_success_shape(full);
    require(full.expert_descriptors_unchanged(full_descriptors),
            "full-capacity success changed the routed-expert descriptor table");
    require(full.block.out == ordinary.block.out &&
                full.block.current_kv_out == ordinary.block.current_kv_out,
            "full-capacity descriptors changed formal results");
    require_trace_matches_workspace(full);
  }

  Fixture ordinary = cheap_fixture(1);
  const auto ordinary_descriptors = ordinary.expert_descriptors();
  run(ordinary, false);
  Fixture initial = cheap_fixture(1);
  initial.block.set_incoming(true);
  const auto initial_descriptors = initial.expert_descriptors();
  run(initial, false);
  require_success_shape(ordinary);
  require_success_shape(initial);
  require(ordinary.expert_descriptors_unchanged(ordinary_descriptors),
          "non-default pre success changed the descriptor table");
  require(initial.expert_descriptors_unchanged(initial_descriptors),
          "initial-pre success changed the descriptor table");
  require(ordinary.block.swa.collapsed_bf16 != initial.block.swa.collapsed_bf16,
          "non-default pre did not reach the Block mHC collapse");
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
  Fixture f(layer1_block_test::kTinyShape, 1);
  f.reset_destinations();
  auto params = f.params();
  auto work = f.workspace();
  auto trace = f.template trace<detail::Layer1BlockTrace>();
  auto shape = small_shape(f);
  Inputs in = inputs(f);
  mutate(f, params, work, trace, shape, in);
  const auto descriptors = f.expert_descriptors();
  const Fixture before = f;
  try {
    rejects([&] {
      detail::evaluate_layer1_block(
          in.residual, in.incoming, in.position, in.history, params, work,
          in.out, in.current, observed ? &trace : nullptr, shape);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.full_equal(before), std::string(label) + " changed caller storage");
  require(f.expert_descriptors_unchanged(descriptors),
          std::string(label) + " changed the routed-expert descriptor table");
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
    rejected_unchanged("engram hash short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.engram.rows.hash_ids =
                             params.engram.rows.hash_ids.first(
                                 params.engram.rows.hash_ids.size() - 1);
                       });
    rejected_unchanged("engram codes short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.engram.rows.w_codes =
                             params.engram.rows.w_codes.first(
                                 params.engram.rows.w_codes.size() - 1);
                       });
    rejected_unchanged("engram scales short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.engram.rows.scales =
                             params.engram.rows.scales.first(
                                 params.engram.rows.scales.size() - 1);
                       });
    rejected_unchanged("engram wkv shape", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.engram.wkv.n += 32;
                       });
    rejected_unchanged("engram wkv scales short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.engram.wkv.scale_b =
                             params.engram.wkv.scale_b.first(
                                 params.engram.wkv.scale_b.size() - 1);
                       });
    rejected_unchanged("engram q short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.engram.q_weight_bf16 =
                             params.engram.q_weight_bf16.first(
                                 params.engram.q_weight_bf16.size() - 1);
                       });
    rejected_unchanged("engram k short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.engram.k_weight_bf16 =
                             params.engram.k_weight_bf16.first(
                                 params.engram.k_weight_bf16.size() - 1);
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
    rejected_unchanged("attention hc dim", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.attention.hc.dim += 1;
                       });
    rejected_unchanged("attention norm short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.attention.norm_weight =
                             params.block.attention.norm_weight.first(
                                 params.block.attention.norm_weight.size() - 1);
                       });
    rejected_unchanged("attention wq_b code short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.attention.attention.projection.wq_b
                             .w_codes =
                             params.block.attention.attention.projection.wq_b
                                 .w_codes.first(
                                     params.block.attention.attention.projection
                                             .wq_b.w_codes.size() -
                                     1);
                       });
    rejected_unchanged("attention sink short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.attention.attention.sink =
                             params.block.attention.attention.sink.first(
                                 params.block.attention.attention.sink.size() -
                                 1);
                       });
    rejected_unchanged("ffn hc dim", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.ffn.hc.dim += 1;
                       });
    rejected_unchanged("ffn norm short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.ffn.norm_weight =
                             params.block.ffn.norm_weight.first(
                                 params.block.ffn.norm_weight.size() - 1);
                       });
    rejected_unchanged("ffn gate shape", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.ffn.gate.k += 1;
                       });
    rejected_unchanged("ffn bias short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.ffn.bias =
                             params.block.ffn.bias.first(
                                 params.block.ffn.bias.size() - 1);
                       });
    rejected_unchanged("ffn expert count short", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.ffn.experts =
                             params.block.ffn.experts.first(
                                 params.block.ffn.experts.size() - 1);
                       });
    rejected_unchanged("late unselected expert payload", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         auto& payload = f.block.expert_payloads.back();
                         payload.w2_scale.resize(payload.w2_scale.size() - 1);
                         f.block.refresh_experts();
                         params.block.ffn.experts = f.block.experts;
                       });
    rejected_unchanged("late unselected expert scale content", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         f.block.expert_payloads.back().w2_scale.back() = 0xFFu;
                         f.block.refresh_experts();
                         params.block.ffn.experts = f.block.experts;
                       });
    rejected_unchanged("late shared payload", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         f.block.shared_scales[2].pop_back();
                         params.block.ffn.shared_w3.k = f.intermediate;
                         params.block.ffn.shared_w3.scale_b =
                             f.block.shared_scales[2];
                       });
    rejected_unchanged("unused vision bias length", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.ffn.image_token = false;
                         params.block.ffn.bias_vl =
                             std::span<const std::uint32_t>(f.block.ffn_bias_vl)
                                 .first(f.block.ffn_bias_vl.size() - 1);
                       });
    rejected_unchanged("unused vision bias content", observed,
                       [](auto& f, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.ffn.image_token = false;
                         f.block.ffn_bias_vl.back() = kNan32;
                         params.block.ffn.bias_vl = f.block.ffn_bias_vl;
                       });
    rejected_unchanged("image token rejected", observed,
                       [](auto&, auto& params, auto&, auto&, auto&, Inputs&) {
                         params.block.ffn.image_token = true;
                       });
    rejected_unchanged("nonfinite residual", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.engram.residual.back() = kInf16;
                       });
    rejected_unchanged("nonfinite incoming", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.block.swa.incoming_pre.back() = kNan32;
                       });
    rejected_unchanged("nonfinite history", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.block.swa.swa.history.back() = kInf16;
                       });
    rejected_unchanged("engram row code", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.engram.row_codes.back() = 0x7Fu;
                       });
    rejected_unchanged("engram row scale", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.engram.row_scales.back() = 0xFFu;
                       });
    rejected_unchanged("engram wkv code", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.engram.wkv_codes.back() = 0x7Fu;
                       });
    rejected_unchanged("engram q nonfinite", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.engram.q_weight.back() = kNan16;
                       });
    rejected_unchanged("attention late wo_b code", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.block.swa.swa.wo_b_codes.back() = 0x7Fu;
                       });
    rejected_unchanged("attention late wo_b scale", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.block.swa.swa.wo_b_scales.back() = 0xFFu;
                       });
    rejected_unchanged("nonfinite attention fn", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.block.swa.fn.back() = kInf32;
                       });
    rejected_unchanged("nonfinite ffn norm", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.block.ffn_norm_weight.back() = kNan16;
                       });
    rejected_unchanged("nonfinite gate", observed,
                       [](auto& f, auto&, auto&, auto&, auto&, Inputs&) {
                         f.block.gate_weight.back() = kNan16;
                       });
  }
}

void capacity_contract() {
  using Shrink = std::function<void(Fixture&, df::block::Layer1BlockWorkspace&,
                                    detail::Layer1BlockTrace&,
                                    std::span<std::uint16_t>&,
                                    std::span<std::uint16_t>&)>;
  const auto shrink16 = [](auto& span) {
    if (!span.empty()) span = span.first(span.size() - 1);
  };
  const auto shrink8 = [](auto& span) {
    if (!span.empty()) span = span.first(span.size() - 1);
  };
  const auto shrink32 = [](auto& span) {
    if (!span.empty()) span = span.first(span.size() - 1);
  };
  const std::array<Shrink, 21> shrinkers = {
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.engram.rows_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink8(work.engram.wkv_linear.input_codes); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink8(work.engram.wkv_linear.input_scales); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.engram.kv_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink32(work.engram.merged_bits); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.block.attention.normalized_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink32(work.block.attention.post.merged_bits); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink32(work.block.ffn.norm.weighted_bits); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink32(work.block.ffn.moe.merged_bits); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.block.ffn.collapsed_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.block.ffn.normalized_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.block.ffn.moe_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.block.attention_residual_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.block.current_kv_bf16); },
      [&](auto&, auto& work, auto&, auto&, auto&) { shrink16(work.engram_residual_bf16); },
      [&](auto&, auto&, auto&, auto& out, auto&) { shrink16(out); },
      [&](auto&, auto&, auto&, auto&, auto& current) { shrink16(current); },
      [&](auto&, auto&, auto& trace, auto&, auto&) { shrink16(trace.engram_residual_bf16); },
      [&](auto&, auto&, auto& trace, auto&, auto&) { shrink16(trace.attention_residual_bf16); },
      [&](auto&, auto&, auto& trace, auto&, auto&) { shrink32(trace.attention_pre_bits); },
      [&](auto&, auto& work, auto&, auto&, auto&) {
        work.block.ffn.pre.collapsed_bits =
            std::span<std::uint32_t>(static_cast<std::uint32_t*>(nullptr), 0);
      }};

  for (std::size_t index = 0; index < shrinkers.size(); ++index) {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    auto out = f.out_prefix();
    auto current = f.current_prefix();
    shrinkers[index](f, work, trace, out, current);
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    try {
      rejects([&] {
        detail::evaluate_layer1_block(
            f.residual_span(), f.incoming_span(), f.position, f.history_span(),
            params, work, out, current, &trace, small_shape(f));
      });
    } catch (const std::exception& error) {
      throw std::runtime_error("workspace capacity " + std::to_string(index) +
                               ": " + error.what());
    }
    require(f.full_equal(before) &&
                f.expert_descriptors_unchanged(descriptors),
            "capacity rejection changed caller storage or descriptors");
  }
}

void failure_atomicity_contract() {
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    f.block.swa.swa.wo_b_codes.back() = 0x7Fu;
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_layer1_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), &trace,
          small_shape(f));
    });
    require(f.full_equal(before) && f.expert_descriptors_unchanged(descriptors),
            "late payload rejection changed storage or descriptors");
  }

  // Engram numerical failure before the Block runs.
  for (bool observed : {false, true}) {
    Fixture f(layer1_block_test::kTinyShape, 1);
    f.make_runtime_engram();
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    rejects_runtime([&] {
      detail::evaluate_layer1_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(),
          observed ? &trace : nullptr, small_shape(f));
    });
    require(f.readonly_equal(before) && f.formal_equal(before) &&
                f.expert_descriptors_unchanged(descriptors),
            "Engram runtime failure changed read-only/formal storage");
    require(f.tails_intact(), "Engram runtime failure changed a tail");
    require(all_fill(f.out_prefix()),
            "Engram runtime failure published a residual output");
    require(all_fill(f.current_prefix()),
            "Engram runtime failure published a current KV row");
    if (observed)
      require(all_fill(f.t_engram_prefix()) &&
                  all_fill(f.t_seam_residual_prefix()),
              "Engram runtime failure published observations");
  }

  // Finite SWA parameters overflow after Engram already produced its row.
  for (bool observed : {false, true}) {
    Fixture f(layer1_block_test::kTinyShape, 1);
    f.make_runtime_swa();
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    rejects_runtime([&] {
      detail::evaluate_layer1_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(),
          observed ? &trace : nullptr, small_shape(f));
    });
    require(f.readonly_equal(before) && f.formal_equal(before) &&
                f.expert_descriptors_unchanged(descriptors),
            "SWA runtime failure changed read-only/formal storage");
    require(f.tails_intact(), "SWA runtime failure changed a tail");
    require(all_nonfill(f.engram_residual_prefix()),
            "SWA runtime failure did not receive a completed Engram residual");
    require(all_nonfill(f.attention_residual_prefix()),
            "SWA runtime failure did not receive a completed Attention residual");
    require(all_nonfill(f.current_work_prefix()),
            "SWA runtime failure did not receive a completed Attention KV");
    require(all_fill(f.out_prefix()),
            "SWA runtime failure published a residual output");
    require(all_fill(f.current_prefix()),
            "SWA runtime failure published a current KV row");
    if (observed)
      require(all_fill(f.t_engram_prefix()) &&
                  all_fill(f.t_seam_residual_prefix()) &&
                  all_fill32(f.t_seam_pre_prefix()),
              "SWA runtime failure published observations");
  }

  // Both certification budgets propagate independently.
  for (unsigned which : {0u, 1u}) {
    for (bool observed : {false, true}) {
      Fixture f(layer1_block_test::kTinyShape, 1);
      auto params = f.params();
      auto work = f.workspace();
      auto trace = f.template trace<detail::Layer1BlockTrace>();
      const auto descriptors = f.expert_descriptors();
      const Fixture before = f;
      const auto call = [&] {
        detail::evaluate_layer1_block(
            f.residual_span(), f.incoming_span(), f.position,
            f.history_span(), params, work, f.out_prefix(),
            f.current_prefix(), observed ? &trace : nullptr, small_shape(f),
            which == 0 ? 0u : 12288u, which == 1 ? 0u : 12288u);
      };
      if (which == 0)
        rejects_cert_engram(call);
      else
        rejects_cert_swa(call);
      require(f.readonly_equal(before) && f.formal_equal(before) &&
                  f.expert_descriptors_unchanged(descriptors) &&
                  f.tails_intact(),
              "certification exhaustion changed protected storage");
      require(all_fill(f.out_prefix()) && all_fill(f.current_prefix()),
              "certification exhaustion published a formal result");
      if (which == 1)
        require(all_nonfill(f.engram_residual_prefix()),
                "SWA budget exhaustion did not follow a completed Engram row");
      if (observed)
        require(all_fill(f.t_engram_prefix()) &&
                    all_fill(f.t_seam_residual_prefix()),
                "certification exhaustion published observations");
    }
  }

  // Off-ladder precision is a metadata rejection before evaluation.
  for (unsigned which : {0u, 1u}) {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_layer1_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), &trace,
          small_shape(f), which == 0 ? 1u : 12288u,
          which == 1 ? 1u : 12288u);
    });
    require(f.full_equal(before) && f.expert_descriptors_unchanged(descriptors),
            "off-ladder budget rejection changed storage or descriptors");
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
          "ordinary no-allocation success changed the descriptor table");
  Fixture traced = cheap_fixture(1);
  const auto traced_descriptors = traced.expert_descriptors();
  without_allocations([&] { run(traced, true); });
  require_success_shape(traced);
  require_trace_matches_workspace(traced);
  require(traced.expert_descriptors_unchanged(traced_descriptors),
          "trace no-allocation success changed the descriptor table");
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
            "bounded-stack success changed the descriptor table");
  }
}

// Fast directed certification suite: no floating-point environment matrix and
// no independent numeric oracle. Both budget paths must surface the exact
// sigmoid/exp runtime failure and publish nothing.
void certification_contract() {
  for (unsigned which : {0u, 1u}) {
    for (bool observed : {false, true}) {
      Fixture f(layer1_block_test::kTinyShape, 1);
      auto params = f.params();
      auto work = f.workspace();
      auto trace = f.template trace<detail::Layer1BlockTrace>();
      const auto descriptors = f.expert_descriptors();
      const Fixture before = f;
      const auto call = [&] {
        detail::evaluate_layer1_block(
            f.residual_span(), f.incoming_span(), f.position, f.history_span(),
            params, work, f.out_prefix(), f.current_prefix(),
            observed ? &trace : nullptr, small_shape(f),
            which == 0 ? 0u : 12288u, which == 1 ? 0u : 12288u);
      };
      if (which == 0)
        rejects_cert_engram(call);
      else
        rejects_cert_swa(call);
      require(f.readonly_equal(before) && f.formal_equal(before) &&
                  f.expert_descriptors_unchanged(descriptors) &&
                  f.tails_intact(),
              "certification exhaustion changed protected storage");
      require(all_fill(f.out_prefix()) && all_fill(f.current_prefix()),
              "certification exhaustion published a formal result");
      if (which == 1)
        require(all_nonfill(f.engram_residual_prefix()),
                "SWA budget exhaustion did not follow a completed Engram row");
    }
  }
}

void environment_contract(int selected_rounding) {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 4> kFlush = {0x0000u, 0x8000u, 0x0040u,
                                              0x8040u};
  constexpr std::array<unsigned, 2> kSticky = {0x0000u, 0x003Fu};

  const unsigned saved = _mm_getcsr();
  Fixture base_ordinary = cheap_fixture(1);
  const auto base_ordinary_descriptors = base_ordinary.expert_descriptors();
  const auto base_ordinary_next = run(base_ordinary, false);
  require(base_ordinary.expert_descriptors_unchanged(base_ordinary_descriptors),
          "base ordinary success changed the descriptor table");
  Fixture base_traced = cheap_fixture(1);
  const auto base_traced_descriptors = base_traced.expert_descriptors();
  const auto base_traced_next = run(base_traced, true);
  require(base_traced.expert_descriptors_unchanged(base_traced_descriptors),
          "base trace success changed the descriptor table");

  for (unsigned index = 0; index < kRounding.size(); ++index) {
    if (selected_rounding >= 0 && index != static_cast<unsigned>(selected_rounding)) continue;
    const unsigned rounding = kRounding[index];
    for (const unsigned flush : kFlush) {
      for (const unsigned sticky : kSticky) {
        const unsigned setting =
            (saved & ~0xE07Fu) | 0x1F80u | rounding | flush | sticky;
        std::cout << "P0046 environment: rounding=" << std::hex << rounding
                  << " flush=" << flush << " sticky=" << sticky << std::dec
                  << '\n' << std::flush;

        Fixture ordinary = cheap_fixture(1);
        const auto ordinary_descriptors = ordinary.expert_descriptors();
        std::array<std::uint32_t, core::kMhcCopies> ordinary_next{};
        with_csr(setting, [&] { ordinary_next = run(ordinary, false); });
        require(ordinary.expert_descriptors_unchanged(ordinary_descriptors),
                "ordinary success changed descriptors under an environment mode");
        require(ordinary.block.out == base_ordinary.block.out &&
                    ordinary.block.current_kv_out == base_ordinary.block.current_kv_out &&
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
          auto reject_trace = reject.template trace<detail::Layer1BlockTrace>();
          bad.block.ffn.norm_weight = bad.block.ffn.norm_weight.first(
              bad.block.ffn.norm_weight.size() - 1);
          const auto reject_descriptors = reject.expert_descriptors();
          const Fixture reject_before = reject;
          with_csr(setting, [&] {
            rejects([&] {
              detail::evaluate_layer1_block(
                  reject.residual_span(), reject.incoming_span(),
                  reject.position, reject.history_span(), bad, reject_work,
                  reject.out_prefix(), reject.current_prefix(),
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
          auto runtime_trace = runtime.template trace<detail::Layer1BlockTrace>();
          const auto runtime_descriptors = runtime.expert_descriptors();
          const Fixture runtime_before = runtime;
          with_csr(setting, [&] {
            rejects_runtime([&] {
              detail::evaluate_layer1_block(
                  runtime.residual_span(), runtime.incoming_span(),
                  runtime.position, runtime.history_span(), runtime_params,
                  runtime_work, runtime.out_prefix(), runtime.current_prefix(),
                  observed ? &runtime_trace : nullptr, small_shape(runtime));
            });
          });
          require(runtime.readonly_equal(runtime_before) &&
                      runtime.formal_equal(runtime_before) &&
                      runtime.expert_descriptors_unchanged(runtime_descriptors) &&
                      runtime.tails_intact(),
                  "Engram runtime failure changed protected storage under an environment mode");
          require(all_fill(runtime.out_prefix()) &&
                      all_fill(runtime.current_prefix()),
                  "Engram runtime failure published a formal result");
        }

        for (bool observed : {false, true}) {
          Fixture runtime = cheap_fixture(1);
          runtime.make_runtime_swa();
          runtime.reset_destinations();
          auto runtime_params = runtime.params();
          auto runtime_work = runtime.workspace();
          auto runtime_trace = runtime.template trace<detail::Layer1BlockTrace>();
          const auto runtime_descriptors = runtime.expert_descriptors();
          const Fixture runtime_before = runtime;
          with_csr(setting, [&] {
            rejects_runtime([&] {
              detail::evaluate_layer1_block(
                  runtime.residual_span(), runtime.incoming_span(),
                  runtime.position, runtime.history_span(), runtime_params,
                  runtime_work, runtime.out_prefix(), runtime.current_prefix(),
                  observed ? &runtime_trace : nullptr, small_shape(runtime));
            });
          });
          require(runtime.readonly_equal(runtime_before) &&
                      runtime.formal_equal(runtime_before) &&
                      runtime.expert_descriptors_unchanged(runtime_descriptors) &&
                      runtime.tails_intact(),
                  "SWA runtime failure changed protected storage under an environment mode");
          require(all_fill(runtime.out_prefix()) &&
                      all_fill(runtime.current_prefix()),
                  "SWA runtime failure published a formal result");
        }

        for (unsigned which : {0u, 1u}) {
          for (bool observed : {false, true}) {
            Fixture cert = cheap_fixture(1);
            auto cert_params = cert.params();
            auto cert_work = cert.workspace();
            auto cert_trace = cert.template trace<detail::Layer1BlockTrace>();
            const auto cert_descriptors = cert.expert_descriptors();
            const Fixture cert_before = cert;
            with_csr(setting, [&] {
              const auto call = [&] {
                detail::evaluate_layer1_block(
                    cert.residual_span(), cert.incoming_span(), cert.position,
                    cert.history_span(), cert_params, cert_work,
                    cert.out_prefix(), cert.current_prefix(),
                    observed ? &cert_trace : nullptr, small_shape(cert),
                    which == 0 ? 0u : 12288u, which == 1 ? 0u : 12288u);
              };
              if (which == 0)
                rejects_cert_engram(call);
              else
                rejects_cert_swa(call);
            });
            require(cert.readonly_equal(cert_before) &&
                        cert.formal_equal(cert_before) &&
                        cert.expert_descriptors_unchanged(cert_descriptors) &&
                        cert.tails_intact(),
                    "certification exhaustion changed protected storage");
            require(all_fill(cert.out_prefix()) &&
                        all_fill(cert.current_prefix()),
                    "certification exhaustion published a formal result");
          }
        }
      }
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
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
  int rounding = -1;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    if (argument.starts_with("--suite=")) suite = argument.substr(8);
    else if (argument == "--suite" && index + 1 < argc) suite = argv[++index];
    else if (argument == "--rounding" && index + 1 < argc && rounding < 0) {
      const std::string_view value = argv[++index];
      if (value.size() != 1 || value.front() < '0' || value.front() > '3') {
        std::cerr << "--rounding requires 0, 1, 2 or 3\n";
        return 2;
      }
      rounding = value.front() - '0';
    } else {
      std::cerr << "layer1_block_contract: unknown argument\n";
      return 2;
    }
  }
  if (suite.empty()) suite = "contract";
  if (rounding >= 0 && suite != "environment") {
    std::cerr << "--rounding requires --suite environment\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      metadata_contract();
      stage("capacity");
      capacity_contract();
      stage("certification");
      certification_contract();
      stage("failure atomicity");
      failure_atomicity_contract();
      stage("bounded stack");
      bounded_stack_contract();
      stage("success/observation");
      success_and_observation_contract();
      stage("resource");
      resource_contract();
    } else if (suite == "environment") {
      environment_contract(rounding);
    } else if (suite == "certification") {
      certification_contract();
    } else if (suite == "stack") {
      bounded_stack_contract();
    } else {
      std::cerr << "layer1_block_contract: unknown suite\n";
      return 2;
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0046 contract: " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0046 layer.1 composition contract suite passed: " << suite
            << '\n';
  return 0;
}
