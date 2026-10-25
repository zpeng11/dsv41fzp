// P0046 layer.1 composition metadata, storage, failure, resource and
// environment contract suite. Small private matrices keep the fixed model
// heads/head_dim; the model-sized public path is exercised once by the public
// consumer.

#include "df/block/layer1_block.h"
#include "layer1_block_detail.h"
#include "layer1_block_fixture.h"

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

  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    work.engram_residual_bf16 =
        std::span<std::uint16_t>(static_cast<std::uint16_t*>(nullptr), f.d * 4);
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    rejects([&] {
      detail::evaluate_layer1_block(
          f.residual_span(), f.incoming_span(), f.position, f.history_span(),
          params, work, f.out_prefix(), f.current_prefix(), nullptr,
          small_shape(f));
    });
    require(f.full_equal(before) && f.expert_descriptors_unchanged(descriptors),
            "null staging rejection changed storage or descriptors");
  }

  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const auto descriptors = f.expert_descriptors();
    const Fixture before = f;
    const auto reject_shape = [&](auto shape) {
      rejects([&] {
        detail::evaluate_layer1_block(
            f.residual_span(), f.incoming_span(), f.position, f.history_span(),
            params, work, f.out_prefix(), f.current_prefix(), nullptr, shape);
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
                              detail::Layer1BlockTrace* trace,
                              std::span<const std::uint16_t> residual = {},
                              std::span<const std::uint32_t> incoming = {},
                              std::span<std::uint16_t> out = {},
                              std::span<std::uint16_t> current = {}) {
    if (residual.empty()) residual = f.residual_span();
    if (incoming.empty()) incoming = f.incoming_span();
    if (out.empty()) out = f.out_prefix();
    if (current.empty()) current = f.current_prefix();
    const auto descriptors = f.expert_descriptors();
    rejects([&] {
      detail::evaluate_layer1_block(residual, incoming, f.position,
                                    f.history_span(), params, work, out,
                                    current, trace, small_shape(f));
    });
    require(f.expert_descriptors_unchanged(descriptors),
            "range rejection changed the routed-expert descriptor table");
  };

  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    params.block.ffn.experts = std::span<const core::RoutedExpert>(
        reinterpret_cast<const core::RoutedExpert*>(kNearMax), f.expert_count);
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr);
    require(f.full_equal(before), "expert-table address wrap changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    params.engram.rows.hash_ids = std::span<const std::int64_t>(
        reinterpret_cast<const std::int64_t*>(kNearMax), f.c);
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr);
    require(f.full_equal(before), "Engram row-table address wrap changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    params.engram.wkv.w_codes = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(kNearMax),
        f.engram.wkv_codes.size());
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr);
    require(f.full_equal(before), "Engram matrix address wrap changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr,
                std::span<const std::uint16_t>(
                    reinterpret_cast<const std::uint16_t*>(kNearMax),
                    core::kMhcCopies * f.d));
    require(f.full_equal(before), "residual address wrap changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {},
                std::span<const std::uint32_t>(
                    reinterpret_cast<const std::uint32_t*>(kNearMax),
                    core::kMhcCopies));
    require(f.full_equal(before), "incoming address wrap changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    work.engram_residual_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(kNearMax), core::kMhcCopies * f.d);
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr);
    require(f.full_equal(before), "staging address wrap changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    trace.engram_residual_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(kNearMax), core::kMhcCopies * f.d);
    const Fixture before = f;
    reject_wrap(f, params, work, &trace);
    require(f.full_equal(before), "trace address wrap changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {}, {},
                std::span<std::uint16_t>(
                    reinterpret_cast<std::uint16_t*>(kNearMax),
                    core::kMhcCopies * f.d));
    require(f.full_equal(before), "formal output address wrap changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {}, {}, {},
                std::span<std::uint16_t>(
                    reinterpret_cast<std::uint16_t*>(kNearMax), f.l));
    require(f.full_equal(before), "formal current address wrap changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    auto params = f.params();
    auto work = f.workspace();
    const Fixture before = f;
    reject_wrap(f, params, work, nullptr, {}, {},
                std::span<std::uint16_t>(
                    reinterpret_cast<std::uint16_t*>(0x1000),
                    std::numeric_limits<std::size_t>::max()),
                {});
    require(f.full_equal(before), "byte-count overflow changed storage");
  }
}

void alias_rejection_contract() {
  const auto reject_call = [](Fixture& f, auto params, auto work,
                              detail::Layer1BlockTrace* trace,
                              std::span<std::uint16_t> out = {},
                              std::span<std::uint16_t> current = {},
                              std::span<const std::uint16_t> residual = {},
                              std::span<const std::uint32_t> incoming = {}) {
    if (out.empty()) out = f.out_prefix();
    if (current.empty()) current = f.current_prefix();
    if (residual.empty()) residual = f.residual_span();
    if (incoming.empty()) incoming = f.incoming_span();
    const auto descriptors = f.expert_descriptors();
    rejects([&] {
      detail::evaluate_layer1_block(residual, incoming, f.position,
                                    f.history_span(), params, work, out,
                                    current, trace, small_shape(f));
    });
    require(f.expert_descriptors_unchanged(descriptors),
            "alias rejection changed the routed-expert descriptor table");
  };

  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.block.out.size() + f.l, 0x3F80u);
    const auto shared_before = shared;
    auto out = std::span<std::uint16_t>(shared).first(f.block.out.size() + f.l);
    auto current = std::span<std::uint16_t>(shared).subspan(f.block.out.size(), f.l);
    reject_call(f, params, work, nullptr, out, current);
    require(f.full_equal(before) && shared == shared_before,
            "output/output alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    std::vector<std::uint16_t> shared(f.block.out.size() + core::kMhcCopies * f.d,
                                      0x3F80u);
    const auto shared_before = shared;
    trace.engram_residual_bf16 =
        std::span<std::uint16_t>(shared).subspan(
            f.block.out.size(), core::kMhcCopies * f.d);
    auto out = std::span<std::uint16_t>(shared);
    reject_call(f, params, work, &trace, out);
    require(f.full_equal(before) && shared == shared_before,
            "output/Engram observation alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    trace.attention_residual_bf16 = std::span<std::uint16_t>(
        const_cast<std::uint16_t*>(f.out_prefix().data()),
        core::kMhcCopies * f.d);
    reject_call(f, params, work, &trace);
    require(f.full_equal(before),
            "output/Attention observation alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    trace.attention_pre_bits =
        std::span<std::uint32_t>(reinterpret_cast<std::uint32_t*>(f.block.out.data()),
                                 core::kMhcCopies);
    reject_call(f, params, work, &trace);
    require(f.full_equal(before),
            "output/seam-pre alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    trace.engram_residual_bf16 = work.engram_residual_bf16;
    reject_call(f, params, work, &trace);
    require(f.full_equal(before),
            "observation/staging alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    trace.attention_residual_bf16 = work.block.attention_residual_bf16;
    reject_call(f, params, work, &trace);
    require(f.full_equal(before),
            "observation/block-seam alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.engram_residual_bf16 = work.block.attention_residual_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "staging/block-seam alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.engram_residual_bf16 = work.block.current_kv_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "staging/block-KV alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.engram.rows_bf16 =
        work.block.attention.attention.attention_bf16.first(f.c * f.j);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "Engram/Block workspace alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.engram.kv_bf16 = work.block.attention.attention.attention_bf16.first(
        (core::kMhcCopies + 1) * f.d);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "Engram KV/Block workspace alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.block.attention_residual_bf16 =
        work.block.attention.attention.attention_bf16.first(
            core::kMhcCopies * f.d);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "block seam/nested workspace alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.block.current_kv_bf16 = work.block.attention.current_kv_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "block KV/nested KV alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    work.engram.kv_bf16 = std::span<std::uint16_t>(
        reinterpret_cast<std::uint16_t*>(work.engram.merged_bits.data()),
        (core::kMhcCopies + 1) * f.d);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "Engram KV/merge alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    params.engram.q_weight_bf16 = work.engram_residual_bf16;
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "Engram readonly/staging alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    params.block.ffn.norm_weight = work.engram_residual_bf16.first(f.d);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "Block readonly/staging alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    params.engram.rows.w_codes = std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(
            work.block.ffn.post.expanded_bits.data()),
        f.c * f.j);
    reject_call(f, params, work, nullptr);
    require(f.full_equal(before),
            "Engram readonly/Block workspace alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    trace.attention_pre_bits = std::span<std::uint32_t>(
        const_cast<std::uint32_t*>(f.block.swa.fn.data()), f.block.swa.fn.size());
    reject_call(f, params, work, &trace);
    require(f.full_equal(before),
            "observation/read-only alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    auto trace = f.template trace<detail::Layer1BlockTrace>();
    trace.engram_residual_bf16 = std::span<std::uint16_t>(
        const_cast<std::uint16_t*>(f.residual_span().data()),
        f.residual_span().size());
    reject_call(f, params, work, &trace);
    require(f.full_equal(before),
            "observation/input alias rejection changed storage");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const Fixture before = f;
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.block.out.size() + core::kMhcCopies * f.d,
                                      0x3F80u);
    const auto shared_before = shared;
    auto out = std::span<std::uint16_t>(shared);
    work.engram_residual_bf16 =
        std::span<std::uint16_t>(shared).subspan(
            f.block.out.size(), core::kMhcCopies * f.d);
    reject_call(f, params, work, nullptr, out);
    require(f.full_equal(before) && shared == shared_before,
            "workspace/formal-tail alias changed storage");
  }

  // Positive controls: shared read-only material, exactly adjacent effective
  // prefixes, and reuse only of an unused workspace tail.
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    params.block.ffn.norm_weight = params.engram.q_weight_bf16.first(f.d);
    const auto descriptors = f.expert_descriptors();
    detail::evaluate_layer1_block(
        f.residual_span(), f.incoming_span(), f.position, f.history_span(),
        params, work, f.out_prefix(), f.current_prefix(), nullptr,
        small_shape(f));
    require(all_nonfill(f.out_prefix()) &&
                f.expert_descriptors_unchanged(descriptors),
            "shared read-only call did not complete");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(core::kMhcCopies * f.d + f.l, 0x3F80u);
    work.engram_residual_bf16 =
        std::span<std::uint16_t>(shared).first(core::kMhcCopies * f.d);
    work.block.current_kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(core::kMhcCopies * f.d, f.l);
    const auto descriptors = f.expert_descriptors();
    detail::evaluate_layer1_block(
        f.residual_span(), f.incoming_span(), f.position, f.history_span(),
        params, work, f.out_prefix(), f.current_prefix(), nullptr,
        small_shape(f));
    require(all_nonfill(f.out_prefix()) &&
                f.expert_descriptors_unchanged(descriptors),
            "adjacent workspace call did not complete");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(core::kMhcCopies * f.d + 1 + f.l,
                                      0x3F80u);
    work.engram_residual_bf16 =
        std::span<std::uint16_t>(shared).first(core::kMhcCopies * f.d + 1);
    work.block.current_kv_bf16 =
        std::span<std::uint16_t>(shared).subspan(core::kMhcCopies * f.d, f.l);
    const auto descriptors = f.expert_descriptors();
    detail::evaluate_layer1_block(
        f.residual_span(), f.incoming_span(), f.position, f.history_span(),
        params, work, f.out_prefix(), f.current_prefix(), nullptr,
        small_shape(f));
    require(all_nonfill(f.out_prefix()) &&
                f.expert_descriptors_unchanged(descriptors),
            "tail-sharing workspace call did not complete");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    f.make_zero_weights();
    auto params = f.params();
    auto work = f.workspace();
    std::vector<std::uint16_t> shared(f.block.out.size() + f.d, 0x3F80u);
    const auto shared_before = shared;
    params.block.ffn.norm_weight =
        std::span<const std::uint16_t>(shared).subspan(f.block.out.size(), f.d);
    const auto descriptors = f.expert_descriptors();
    detail::evaluate_layer1_block(
        f.residual_span(), f.incoming_span(), f.position, f.history_span(),
        params, work, std::span<std::uint16_t>(shared), f.current_prefix(),
        nullptr, small_shape(f));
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

void descriptor_snapshot_contract() {
  // Copying a fixture refreshes the copy's descriptors onto the copy's own
  // payload vectors, so raw descriptor pointers must never be compared across
  // copies. The shallow snapshot belongs to the source object.
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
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
    Fixture f(layer1_block_test::kTinyShape, 1);
    const auto saved = f.expert_descriptors();
    f.block.experts.front().w1.n += 1;
    require(!f.expert_descriptors_unchanged(saved),
            "expert n mutation was not detected");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const auto saved = f.expert_descriptors();
    f.block.experts[1].w2.k += 1;
    require(!f.expert_descriptors_unchanged(saved),
            "expert k mutation was not detected");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const auto saved = f.expert_descriptors();
    f.block.experts[2].w3.w_packed =
        f.block.experts[3].w3.w_packed;
    require(!f.expert_descriptors_unchanged(saved),
            "expert span redirection was not detected");
  }
  {
    Fixture f(layer1_block_test::kTinyShape, 1);
    const auto saved = f.expert_descriptors();
    f.block.experts.pop_back();
    require(!f.expert_descriptors_unchanged(saved),
            "expert descriptor count change was not detected");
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
  require(base_ordinary.expert_descriptors_unchanged(base_ordinary_descriptors),
          "base ordinary success changed the descriptor table");
  Fixture base_traced = cheap_fixture(1);
  const auto base_traced_descriptors = base_traced.expert_descriptors();
  const auto base_traced_next = run(base_traced, true);
  require(base_traced.expert_descriptors_unchanged(base_traced_descriptors),
          "base trace success changed the descriptor table");

  for (const unsigned rounding : kRounding) {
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

// Proves that the joint metadata, capacity, address and storage preflight
// completes before any late payload content is read, and that the poison is
// effective by requiring an unguarded read to fault. The payload is ASan-poison
// when instrumented, otherwise a PROT_NONE page in a child process.
void poisoned_payload_order_contract() {
  enum class PoisonMode { metadata, capacity, address, alias, read };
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

  const auto run_child = [&](bool engram_payload, bool observed,
                             PoisonMode mode) {
    const bool capture_stderr = mode == PoisonMode::read;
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
        // Direct volatile read of the same poisoned region. A clean exit here
        // means the poison is ineffective; only SIGSEGV/SIGBUS (ordinary) or
        // the ASan exit-86 report is accepted below.
        volatile const std::uint8_t* direct =
            static_cast<volatile const std::uint8_t*>(page);
        volatile std::uint8_t sink = *direct;
        (void)sink;
        ::_exit(3);
      }
      try {
        Fixture f(layer1_block_test::kTinyShape, 1);
        auto params = f.params();
        auto work = f.workspace();
        auto trace = f.template trace<detail::Layer1BlockTrace>();
        auto out = f.out_prefix();
        if (engram_payload) {
          params.engram.rows.w_codes = std::span<const std::uint8_t>(
              static_cast<const std::uint8_t*>(page), f.c * f.j);
        } else {
          params.block.ffn.image_token = false;
          params.block.ffn.bias_vl = std::span<const std::uint32_t>(
              static_cast<const std::uint32_t*>(page),
              f.block.ffn_bias_vl.size());
        }
        switch (mode) {
          case PoisonMode::metadata:
            if (engram_payload) {
              params.block.ffn.gate.n += 1;
              params.block.ffn.gate.k += 1;
            } else {
              params.engram.rows.hash_ids =
                  params.engram.rows.hash_ids.first(
                      params.engram.rows.hash_ids.size() - 1);
            }
            break;
          case PoisonMode::capacity:
            if (engram_payload)
              work.block.ffn.normalized_bf16 =
                  work.block.ffn.normalized_bf16.first(
                      work.block.ffn.normalized_bf16.size() - 1);
            else
              work.engram.rows_bf16 = work.engram.rows_bf16.first(
                  work.engram.rows_bf16.size() - 1);
            break;
          case PoisonMode::address:
            if (engram_payload)
              out = std::span<std::uint16_t>(
                  reinterpret_cast<std::uint16_t*>(
                      std::numeric_limits<std::uintptr_t>::max() - 1),
                  core::kMhcCopies * f.d);
            else
              work.engram_residual_bf16 = std::span<std::uint16_t>(
                  reinterpret_cast<std::uint16_t*>(
                      std::numeric_limits<std::uintptr_t>::max() - 1),
                  core::kMhcCopies * f.d);
            break;
          case PoisonMode::alias:
            // Cross-component workspace alias: independent of whether the
            // caller requested observations.
            if (engram_payload)
              work.engram_residual_bf16 = work.block.current_kv_bf16;
            else
              work.block.attention_residual_bf16 =
                  work.engram.kv_bf16.first(core::kMhcCopies * f.d);
            break;
          case PoisonMode::read:
            break;
        }
        detail::evaluate_layer1_block(
            f.residual_span(), f.incoming_span(), f.position, f.history_span(),
            params, work, out, f.current_prefix(),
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
    if (mode == PoisonMode::read) {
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
            "late payload contents were read before metadata/capacity/address/alias rejection");
  };
  try {
    for (bool engram_payload : {false, true})
      for (bool observed : {false, true})
        for (PoisonMode mode : {PoisonMode::metadata, PoisonMode::capacity,
                                PoisonMode::address, PoisonMode::alias,
                                PoisonMode::read})
          run_child(engram_payload, observed, mode);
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
      std::cerr << "layer1_block_contract: unknown argument\n";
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
