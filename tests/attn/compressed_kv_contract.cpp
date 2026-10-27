// P0050 compressed-KV metadata, storage, failure, range, resource and
// environment contract suite. The private L=96,I=64,d=64 shape performs real
// arithmetic; the public 512/128 shape is covered by the public consumer.

#include "df/attn/compressed_kv.h"
#include "compressed_kv_detail.h"
#include "compressed_kv_fixture.h"
#include "df/quant/dequant.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <new>
#include <optional>
#include <pthread.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;
using compressed_kv_test::Fixture;
using compressed_kv_test::kFill16;
using compressed_kv_test::kFill32;
using compressed_kv_test::kFill8;
using compressed_kv_test::kRope;
using Shape = detail::CompressedKvShape;
using Trace = detail::CompressedKvTrace;
using Rows = attn::CompressedKvRows;
using Work = attn::CompressedKvWorkspace;
using Params = attn::CompressedKvParams;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0050 contract: " << name << '\n' << std::flush;
}

template <class Call>
void rejects_invalid(Call call) {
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
  } catch (const std::invalid_argument& error) {
    throw std::runtime_error(std::string("expected runtime_error: ") +
                             error.what());
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("expected std::runtime_error");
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
          "successful compressed-KV consumption allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned previous = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
    require(_mm_getcsr() == setting,
            "compressed KV changed the floating-point environment");
  } catch (...) {
    require(_mm_getcsr() == setting,
            "compressed KV changed the floating-point environment on failure");
    _mm_setcsr(previous);
    throw;
  }
  _mm_setcsr(previous);
}

attn::CompressedKvLocation invoke_parts(
    std::span<const std::uint16_t> latent, std::uint32_t position,
    Params params, Work work, Rows out, const Trace* trace, Shape shape,
    unsigned budget, bool by_value = true) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before,
            "one compressed-KV call changed MXCSR");
  };
  try {
    attn::CompressedKvLocation location{};
    if (trace != nullptr && by_value)
      location = detail::trace_compressed_kv(latent, position, params, work,
                                             out, *trace, shape, budget);
    else
      location = detail::evaluate_compressed_kv(latent, position, params, work,
                                                out, trace, shape, budget);
    unchanged();
    return location;
  } catch (...) {
    unchanged();
    throw;
  }
}

attn::CompressedKvLocation invoke(
    Fixture& f, bool observed, unsigned budget = 12288,
    std::optional<Shape> shape = std::nullopt, bool by_value = true) {
  Trace trace = f.trace<Trace>();
  return invoke_parts(f.latent_span(), f.position, f.params(), f.workspace(),
                      f.rows(), observed ? &trace : nullptr,
                      shape.value_or(f.shape<Shape>()), budget, by_value);
}

template <class T>
bool all_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value == fill; });
}

template <class T>
bool any_not_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

template <class T>
bool prefix_equal(const std::vector<T>& with_trace,
                  const std::vector<T>& with_work, std::size_t count) {
  return std::equal(with_trace.begin(),
                    with_trace.begin() + static_cast<std::ptrdiff_t>(count),
                    with_work.begin());
}

Shape default_shape(const Fixture& f) { return f.shape<Shape>(); }

template <class Mutate>
void rejected_unchanged(std::string_view label, bool observed, Mutate mutate) {
  Fixture f;
  f.reset_destinations();
  auto latent = f.latent_span();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.rows();
  auto trace = f.trace<Trace>();
  auto shape = default_shape(f);
  std::uint32_t position = f.position;
  mutate(f, latent, params, work, out, trace, shape, position);
  const Fixture before = f;
  try {
    rejects_invalid([&] {
      invoke_parts(latent, position, params, work, out,
                   observed ? &trace : nullptr, shape, 12288);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.full_equal(before), std::string(label) + " changed storage");
}

void success_contract() {
  for (const std::uint32_t position : {1u, 7u, 131u}) {
    Fixture ordinary, traced;
    ordinary.position = position;
    traced.position = position;
    ordinary.reset_destinations();
    traced.reset_destinations();
    const Fixture ordinary_before = ordinary;
    const Fixture traced_before = traced;

    const auto ordinary_location = invoke(ordinary, false);
    const auto traced_location = invoke(traced, true);
    require(ordinary_location.group_start_position == position - 1 &&
                ordinary_location.cache_slot == position / 2,
            "successful location was not derived from the completed group");
    require(traced_location.group_start_position == position - 1 &&
                traced_location.cache_slot == position / 2,
            "traced location was not derived from the completed group");

    require(ordinary.readonly_equal(traced) &&
                ordinary.workspace_equal(traced) &&
                ordinary.output_equal(traced),
            "ordinary and traced calls disagree");
    require(ordinary.readonly_equal(ordinary_before) &&
                traced.readonly_equal(traced_before),
            "successful call changed read-only material");
    require(ordinary.tails_intact() && traced.tails_intact(),
            "successful call changed a tail");

    const std::size_t index = traced.index_head_dim;
    const std::size_t head = traced.head_dim;
    require(prefix_equal(traced.tr_index_projected, traced.w_index_projected,
                         index) &&
                prefix_equal(traced.tr_index_normalized,
                             traced.w_index_normalized, index) &&
                prefix_equal(traced.tr_index_rotated, traced.w_index_rotated,
                             index) &&
                prefix_equal(traced.tr_main_rotated, traced.w_main_rotated,
                             head),
            "trace seams differ from the same-call workspace");
    require(all_fill(ordinary.tr_index_projected, index, kFill16) &&
                all_fill(ordinary.tr_index_normalized, index, kFill16) &&
                all_fill(ordinary.tr_index_rotated, index, kFill16) &&
                all_fill(ordinary.tr_main_rotated, head, kFill16),
            "ordinary call wrote an observation");
    require(prefix_equal(traced.w_main_rotated, traced.latent,
                         head - kRope) &&
                prefix_equal(traced.w_index_rotated,
                             traced.w_index_normalized, index - kRope),
            "rotation did not copy the unrotated prefix");
  }

  Fixture pointer_call, value_call;
  pointer_call.reset_destinations();
  value_call.reset_destinations();
  const auto pointer_location =
      invoke(pointer_call, true, 12288, std::nullopt, false);
  const auto value_location =
      invoke(value_call, true, 12288, std::nullopt, true);
  require(pointer_location.group_start_position ==
                  value_location.group_start_position &&
              pointer_location.cache_slot == value_location.cache_slot &&
              pointer_call.full_equal(value_call),
          "pointer and by-value trace entries disagree");

  Fixture exact;
  exact.reset_destinations();
  auto exact_work = exact.workspace_exact();
  auto exact_out = exact.rows_exact();
  auto exact_trace = exact.trace_exact<Trace>();
  const auto exact_location = invoke_parts(
      exact.latent_span(), exact.position, exact.params(), exact_work, exact_out,
      &exact_trace, exact.shape<Shape>(), 12288);
  require(exact_location.group_start_position == exact.position - 1 &&
              exact_location.cache_slot == exact.position / 2,
          "exact-capacity descriptors changed the location");
  require(any_not_fill(exact.out_main_packed, exact.main_packed_size(),
                       kFill8) &&
              any_not_fill(exact.out_main_scales, exact.main_scale_size(),
                           kFill8) &&
              any_not_fill(exact.out_index_packed, exact.index_packed_size(),
                           kFill8) &&
              any_not_fill(exact.out_index_scales, exact.index_scale_size(),
                           kFill8),
          "exact-capacity descriptors did not produce output");
  require(exact.tails_intact(), "exact-capacity descriptors changed a tail");
}

void metadata_contract() {
  for (const bool observed : {false, true}) {
    rejected_unchanged("short latent", observed,
                       [](auto&, auto& latent, auto&, auto&, auto&, auto&,
                          auto&, auto&) {
                         latent = latent.first(latent.size() - 1);
                       });
    rejected_unchanged("long latent", observed,
                       [](Fixture& f, auto& latent, auto&, auto&, auto&, auto&,
                          auto&, auto&) {
                         latent = {f.latent.data(), f.head_dim + 1};
                       });
    rejected_unchanged("short wk", observed,
                       [](auto&, auto&, auto& params, auto&, auto&, auto&,
                          auto&, auto&) {
                         params.wk_weight_bf16 =
                             params.wk_weight_bf16.first(
                                 params.wk_weight_bf16.size() - 1);
                       });
    rejected_unchanged("long wk", observed,
                       [](Fixture& f, auto&, auto& params, auto&, auto&, auto&,
                          auto&, auto&) {
                         params.wk_weight_bf16 = {
                             f.wk.data(),
                             f.head_dim * f.index_head_dim + 1};
                       });
    rejected_unchanged("short norm", observed,
                       [](auto&, auto&, auto& params, auto&, auto&, auto&,
                          auto&, auto&) {
                         params.k_norm_weight_bf16 =
                             params.k_norm_weight_bf16.first(
                                 params.k_norm_weight_bf16.size() - 1);
                       });
    rejected_unchanged("long norm", observed,
                       [](Fixture& f, auto&, auto& params, auto&, auto&, auto&,
                          auto&, auto&) {
                         params.k_norm_weight_bf16 = {
                             f.norm.data(), f.index_head_dim + 1};
                       });

    rejected_unchanged("short wk accumulator", observed,
                       [](Fixture& f, auto&, auto&, auto& work, auto&, auto&,
                          auto&, auto&) {
                         work.wk.accumulator_bits =
                             work.wk.accumulator_bits.first(
                                 f.index_head_dim - 1);
                       });
    rejected_unchanged("short norm normalized", observed,
                       [](Fixture& f, auto&, auto&, auto& work, auto&, auto&,
                          auto&, auto&) {
                         work.k_norm.normalized_bits =
                             work.k_norm.normalized_bits.first(
                                 f.index_head_dim - 1);
                       });
    rejected_unchanged("short norm weighted", observed,
                       [](Fixture& f, auto&, auto&, auto& work, auto&, auto&,
                          auto&, auto&) {
                         work.k_norm.weighted_bits =
                             work.k_norm.weighted_bits.first(
                                 f.index_head_dim - 1);
                       });
    rejected_unchanged("short index rope", observed,
                       [](auto&, auto&, auto&, auto& work, auto&, auto&, auto&,
                          auto&) {
                         work.index_rope.rotated_bits =
                             work.index_rope.rotated_bits.first(kRope - 1);
                       });
    rejected_unchanged("short main rope", observed,
                       [](auto&, auto&, auto&, auto& work, auto&, auto&, auto&,
                          auto&) {
                         work.main_rope.rotated_bits =
                             work.main_rope.rotated_bits.first(kRope - 1);
                       });
    rejected_unchanged("short index projected", observed,
                       [](Fixture& f, auto&, auto&, auto& work, auto&, auto&,
                          auto&, auto&) {
                         work.index_projected_bf16 =
                             work.index_projected_bf16.first(
                                 f.index_head_dim - 1);
                       });
    rejected_unchanged("short index normalized", observed,
                       [](Fixture& f, auto&, auto&, auto& work, auto&, auto&,
                          auto&, auto&) {
                         work.index_normalized_bf16 =
                             work.index_normalized_bf16.first(
                                 f.index_head_dim - 1);
                       });
    rejected_unchanged("short index rotated", observed,
                       [](Fixture& f, auto&, auto&, auto& work, auto&, auto&,
                          auto&, auto&) {
                         work.index_rotated_bf16 =
                             work.index_rotated_bf16.first(
                                 f.index_head_dim - 1);
                       });
    rejected_unchanged("short main rotated", observed,
                       [](Fixture& f, auto&, auto&, auto& work, auto&, auto&,
                          auto&, auto&) {
                         work.main_rotated_bf16 =
                             work.main_rotated_bf16.first(f.head_dim - 1);
                       });
    rejected_unchanged("short staged main packed", observed,
                       [](Fixture& f, auto&, auto&, auto& work, auto&, auto&,
                          auto&, auto&) {
                         work.staged.main_packed =
                             work.staged.main_packed.first(
                                 f.main_packed_size() - 1);
                       });
    rejected_unchanged("short staged main scales", observed,
                       [](Fixture& f, auto&, auto&, auto& work, auto&, auto&,
                          auto&, auto&) {
                         work.staged.main_scales =
                             work.staged.main_scales.first(
                                 f.main_scale_size() - 1);
                       });
    rejected_unchanged("short staged index packed", observed,
                       [](Fixture& f, auto&, auto&, auto& work, auto&, auto&,
                          auto&, auto&) {
                         work.staged.index_packed =
                             work.staged.index_packed.first(
                                 f.index_packed_size() - 1);
                       });
    rejected_unchanged("short staged index scales", observed,
                       [](Fixture& f, auto&, auto&, auto& work, auto&, auto&,
                          auto&, auto&) {
                         work.staged.index_scales =
                             work.staged.index_scales.first(
                                 f.index_scale_size() - 1);
                       });
    rejected_unchanged("short out main packed", observed,
                       [](Fixture& f, auto&, auto&, auto&, auto& out, auto&,
                          auto&, auto&) {
                         out.main_packed =
                             out.main_packed.first(f.main_packed_size() - 1);
                       });
    rejected_unchanged("short out main scales", observed,
                       [](Fixture& f, auto&, auto&, auto&, auto& out, auto&,
                          auto&, auto&) {
                         out.main_scales =
                             out.main_scales.first(f.main_scale_size() - 1);
                       });
    rejected_unchanged("short out index packed", observed,
                       [](Fixture& f, auto&, auto&, auto&, auto& out, auto&,
                          auto&, auto&) {
                         out.index_packed =
                             out.index_packed.first(f.index_packed_size() - 1);
                       });
    rejected_unchanged("short out index scales", observed,
                       [](Fixture& f, auto&, auto&, auto&, auto& out, auto&,
                          auto&, auto&) {
                         out.index_scales =
                             out.index_scales.first(f.index_scale_size() - 1);
                       });
    if (observed) {
      rejected_unchanged("short trace projected", observed,
                         [](Fixture& f, auto&, auto&, auto&, auto&, auto& trace,
                            auto&, auto&) {
                           trace.index_projected_bf16 =
                               trace.index_projected_bf16.first(
                                   f.index_head_dim - 1);
                         });
      rejected_unchanged("short trace normalized", observed,
                         [](Fixture& f, auto&, auto&, auto&, auto&, auto& trace,
                            auto&, auto&) {
                           trace.index_normalized_bf16 =
                               trace.index_normalized_bf16.first(
                                   f.index_head_dim - 1);
                         });
      rejected_unchanged("short trace rotated", observed,
                         [](Fixture& f, auto&, auto&, auto&, auto&, auto& trace,
                            auto&, auto&) {
                           trace.index_rotated_bf16 =
                               trace.index_rotated_bf16.first(
                                   f.index_head_dim - 1);
                         });
      rejected_unchanged("short trace main", observed,
                         [](Fixture& f, auto&, auto&, auto&, auto&, auto& trace,
                            auto&, auto&) {
                           trace.main_rotated_bf16 =
                               trace.main_rotated_bf16.first(f.head_dim - 1);
                         });
    }

    rejected_unchanged("position zero", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto& position) { position = 0; });
    rejected_unchanged("position even", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto& position) { position = 2; });
    rejected_unchanged("position context", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto&,
                          auto& position) {
                         position = attn::kCompressedKvContext;
                       });
    rejected_unchanged("head too small", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto& shape,
                          auto&) { shape = Shape{32, 64}; });
    rejected_unchanged("head misaligned", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto& shape,
                          auto&) { shape = Shape{65, 64}; });
    rejected_unchanged("index too small", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto& shape,
                          auto&) { shape = Shape{96, 32}; });
    rejected_unchanged("index misaligned", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto& shape,
                          auto&) { shape = Shape{96, 65}; });
    rejected_unchanged("index limit", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto& shape,
                          auto&) {
                         shape = Shape{96, (std::size_t{1} << 24) + 32};
                       });
    rejected_unchanged("zero head", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto& shape,
                          auto&) { shape = Shape{0, 64}; });
    rejected_unchanged("zero index", observed,
                       [](auto&, auto&, auto&, auto&, auto&, auto&, auto& shape,
                          auto&) { shape = Shape{96, 0}; });

    for (const std::uint16_t bits : {0x7F80u, 0x7FC1u}) {
      rejected_unchanged("late latent nonfinite", observed,
                         [bits](Fixture& f, auto&, auto&, auto&, auto&, auto&,
                                auto&, auto&) {
                           f.latent[f.head_dim - 1] = bits;
                         });
      rejected_unchanged("late wk nonfinite", observed,
                         [bits](Fixture& f, auto&, auto&, auto&, auto&, auto&,
                                auto&, auto&) {
                           f.wk[f.head_dim * f.index_head_dim - 1] = bits;
                         });
      rejected_unchanged("late norm nonfinite", observed,
                         [bits](Fixture& f, auto&, auto&, auto&, auto&, auto&,
                                auto&, auto&) {
                           f.norm[f.index_head_dim - 1] = bits;
                         });
    }
  }

  for (const bool observed : {false, true}) {
    for (const unsigned budget : {0u, 12289u}) {
      Fixture f;
      f.reset_destinations();
      const Fixture before = f;
      rejects_invalid([&] { invoke(f, observed, budget); });
      require(f.full_equal(before),
              "invalid certification budget changed storage");
    }
  }
}

template <class Setup>
void alias_rejected(std::string_view label, bool observed, Setup setup) {
  Fixture f;
  f.reset_destinations();
  auto latent = f.latent_span();
  auto params = f.params();
  auto work = f.workspace();
  auto out = f.rows();
  auto trace = f.trace<Trace>();
  setup(f, latent, params, work, out, trace);
  const Fixture before = f;
  try {
    rejects_invalid([&] {
      invoke_parts(latent, f.position, params, work, out,
                   observed ? &trace : nullptr, default_shape(f), 12288);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.full_equal(before),
          std::string(label) + " changed caller storage");
}

void alias_contract() {
  const Fixture sizes;
  std::vector<std::uint8_t> arena(2 * sizes.index_head_dim +
                                      sizes.main_packed_size() +
                                      compressed_kv_test::kPad,
                                  0);
  for (const bool observed : {false, true}) {
    alias_rejected("read-only/work", observed,
                   [](auto& f, auto&, auto&, auto& work, auto&, auto&) {
                     work.index_projected_bf16 = {
                         const_cast<std::uint16_t*>(f.latent.data()),
                         f.index_head_dim};
                   });
    alias_rejected("work/work", observed,
                   [](auto&, auto&, auto&, auto& work, auto&, auto&) {
                     work.index_normalized_bf16 = work.index_projected_bf16;
                   });
    const auto arena_before = arena;
    alias_rejected("work/out tail", observed,
                   [&](auto& f, auto&, auto&, auto& work, auto& out, auto&) {
                     work.index_projected_bf16 = {
                         reinterpret_cast<std::uint16_t*>(arena.data()),
                         f.index_head_dim};
                     out.main_packed = {
                         arena.data() + 2 * f.index_head_dim - 2,
                         f.main_packed_size()};
                   });
    require(arena == arena_before, "alias rejection changed external arena");
    alias_rejected("out/out", observed,
                   [](auto& f, auto&, auto&, auto&, auto& out, auto&) {
                     out.main_scales = {
                         out.main_packed.data(), f.main_scale_size()};
                   });
  }
  alias_rejected("out/trace", true,
                 [](auto& f, auto&, auto&, auto&, auto& out, auto& trace) {
                   out.index_packed = {
                       reinterpret_cast<std::uint8_t*>(
                           trace.index_projected_bf16.data()),
                       f.index_packed_size()};
                 });
  alias_rejected("trace/trace", true,
                 [](auto&, auto&, auto&, auto&, auto&, auto& trace) {
                   trace.index_rotated_bf16 = trace.index_projected_bf16;
                 });

  const auto succeed = [](Fixture& f, Work work, Rows out, Trace* trace) {
    const auto location =
        invoke_parts(f.latent_span(), f.position, f.params(), work, out, trace,
                     default_shape(f), 12288);
    require(location.group_start_position == f.position - 1 &&
                location.cache_slot == f.position / 2,
            "legal adjacency did not complete");
  };

  {
    Fixture f;
    f.reset_destinations();
    std::vector<std::uint16_t> shared(2 * f.index_head_dim, 0);
    auto work = f.workspace();
    work.index_projected_bf16 = {shared.data(), f.index_head_dim};
    work.index_normalized_bf16 = {shared.data() + f.index_head_dim,
                                  f.index_head_dim};
    auto trace = f.trace<Trace>();
    succeed(f, work, f.rows(), &trace);
  }
  {
    Fixture f;
    f.reset_destinations();
    std::vector<std::uint8_t> shared(f.main_packed_size() +
                                     f.main_scale_size(), 0);
    auto out = f.rows();
    out.main_packed = {shared.data(), f.main_packed_size()};
    out.main_scales = {shared.data() + f.main_packed_size(),
                       f.main_scale_size()};
    auto trace = f.trace<Trace>();
    succeed(f, f.workspace(), out, &trace);
  }
  {
    Fixture f;
    f.reset_destinations();
    std::vector<std::uint16_t> shared(f.head_dim * f.index_head_dim, 0);
    for (std::size_t index = 0; index < shared.size(); ++index)
      shared[index] = compressed_kv_test::anchor(index, 3);
    Params params{{shared.data(), shared.size()},
                  {shared.data(), f.index_head_dim}};
    auto trace = f.trace<Trace>();
    const auto location = invoke_parts(
        f.latent_span(), f.position, params, f.workspace(), f.rows(), &trace,
        default_shape(f), 12288);
    require(location.group_start_position == f.position - 1,
            "shared read-only descriptors did not complete");
  }
  {
    Fixture f;
    f.reset_destinations();
    std::vector<std::uint16_t> shared(
        f.head_dim * f.index_head_dim + f.index_head_dim, 0);
    for (std::size_t index = 0; index < shared.size(); ++index)
      shared[index] = compressed_kv_test::anchor(index, 4);
    Params params{{shared.data(), f.head_dim * f.index_head_dim},
                  {shared.data() + f.head_dim * f.index_head_dim,
                   f.index_head_dim}};
    auto trace = f.trace<Trace>();
    const auto location = invoke_parts(
        f.latent_span(), f.position, params, f.workspace(), f.rows(), &trace,
        default_shape(f), 12288);
    require(location.group_start_position == f.position - 1,
            "adjacent read-only descriptors did not complete");
  }
  {
    Fixture f;
    f.reset_destinations();
    std::vector<std::uint8_t> shared(2 * f.index_head_dim +
                                     f.main_packed_size(), 0);
    auto work = f.workspace();
    work.index_projected_bf16 = {
        reinterpret_cast<std::uint16_t*>(shared.data()), f.index_head_dim};
    auto out = f.rows();
    out.main_packed = {shared.data() + 2 * f.index_head_dim,
                       f.main_packed_size()};
    auto trace = f.trace<Trace>();
    succeed(f, work, out, &trace);
  }
}

template <class Prepare, class After>
void runtime_case(std::string_view label, bool observed, Prepare prepare,
                  After after, bool workspace_changed = true) {
  Fixture f;
  f.reset_destinations();
  prepare(f);
  const Fixture before = f;
  try {
    rejects_invalid([&] { invoke(f, observed); });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.readonly_equal(before) && f.formal_equal(before) &&
              f.tails_intact(),
          std::string(label) + " changed protected storage");
  if (workspace_changed)
    require(!f.workspace_equal(before),
            std::string(label) + " never evaluated the workspace");
  after(f);
}

void runtime_contract() {
  const auto noop = [](const Fixture&) {};

  for (const bool observed : {false, true}) {
    runtime_case(
        "wk product overflow", observed,
        [](Fixture& f) {
          f.set_latent_prefix(0x7F7Fu);
          f.zero_projection();
          f.wk[0] = 0x7F7Fu;
          f.set_norm_uniform(0x3F80u);
        },
        noop, false);
    runtime_case(
        "wk prefix overflow", observed,
        [](Fixture& f) {
          f.set_latent_zero();
          f.latent[0] = 0x3F80u;
          f.latent[1] = 0x3F80u;
          f.zero_projection();
          f.wk[0] = 0x7F7Fu;
          f.wk[1] = 0x7F7Fu;
          f.set_norm_uniform(0x3F80u);
        },
        noop, false);
    runtime_case(
        "projection BF16 infinity", observed,
        [](Fixture& f) {
          f.set_latent_zero();
          f.latent[0] = 0x3F81u;
          f.zero_projection();
          f.wk[0] = 0x7F7Eu;
          f.set_norm_uniform(0x3F80u);
        },
        [](Fixture& f) {
          require(f.w_index_projected[0] == 0x7F80u,
                  "projection did not reach the finite RMSNorm boundary as Inf");
        });
    runtime_case(
        "RMSNorm arithmetic overflow", observed,
        [](Fixture& f) {
          f.set_latent_one();
          f.zero_projection();
          f.wk[0] = 0x6780u;
          f.set_norm_uniform(0x3F80u);
        },
        noop);

    const auto projected_values = [](Fixture& f, std::uint16_t fill) {
      std::vector<std::uint16_t> values(f.index_head_dim, 0);
      std::fill_n(values.begin(), 16, std::uint16_t{0x3F80u});
      values[16] = fill;
      f.set_projection_first_column(values);
    };
    runtime_case(
        "normalized BF16 infinity", observed,
        [&](Fixture& f) {
          f.set_latent_one();
          projected_values(f, 0x3E00u);
          f.set_norm_uniform(0x3F80u);
          f.norm[0] = 0x7F00u;
        },
        [](Fixture& f) {
          require(f.w_index_normalized[0] == 0x7F80u,
                  "normalized row did not reach rotation as Inf");
        });

    const auto rotation_values = [](Fixture& f,
                                    std::uint16_t first,
                                    std::uint16_t second) {
      f.position = 3;
      f.set_latent_one();
      std::vector<std::uint16_t> values(f.index_head_dim, 0x3F80u);
      f.set_projection_first_column(values);
      f.set_norm_uniform(0x3F80u);
      f.norm[0] = first;
      f.norm[1] = second;
    };
    runtime_case(
        "index rotation FP32 overflow", observed,
        [&](Fixture& f) { rotation_values(f, 0x7F7Fu, 0x7F7Fu); }, noop);
    runtime_case(
        "index rotation BF16 infinity", observed,
        [&](Fixture& f) { rotation_values(f, 0x7F7Eu, 0x7F25u); },
        [](Fixture& f) {
          require(std::any_of(f.w_index_rotated.begin(),
                              f.w_index_rotated.begin() +
                                  static_cast<std::ptrdiff_t>(
                                      f.index_head_dim),
                              [](std::uint16_t value) {
                                return (value & 0x7FFFu) == 0x7F80u;
                              }),
                  "index rotation did not produce Inf");
        });

    const auto main_pair = [](Fixture& f, std::uint16_t first,
                              std::uint16_t second) {
      f.position = 3;
      f.set_latent_tail_pair(first, second);
      f.zero_projection();
      f.set_norm_uniform(0x3F80u);
    };
    runtime_case(
        "main rotation FP32 overflow", observed,
        [&](Fixture& f) { main_pair(f, 0x7F7Fu, 0x7F7Fu); },
        [](Fixture& f) {
          require(any_not_fill(f.st_index_packed, f.index_packed_size(),
                               kFill8),
                  "index row was not staged before the main rotation");
        });
    runtime_case(
        "main rotation BF16 infinity", observed,
        [&](Fixture& f) { main_pair(f, 0x7F7Eu, 0x7F25u); },
        [](Fixture& f) {
          require(any_not_fill(f.st_index_packed, f.index_packed_size(),
                               kFill8),
                  "index row was not staged before the main rotation");
          require(any_not_fill(f.w_main_rotated, f.head_dim, kFill16),
                  "main rotation did not evaluate");
        });
    runtime_case(
        "main scale domain", observed,
        [](Fixture& f) {
          f.position = 3;
          f.set_latent_prefix(0x4529u);
          f.zero_projection();
          f.set_norm_uniform(0x3F80u);
        },
        [](Fixture& f) {
          require(any_not_fill(f.st_index_packed, f.index_packed_size(),
                               kFill8),
                  "index row was not staged before the main scale check");
        });

    Fixture tail;
    tail.position = 3;
    tail.reset_destinations();
    tail.set_latent_zero();
    tail.latent[tail.head_dim - kRope] = 0x4529u;
    tail.zero_projection();
    tail.set_norm_uniform(0x3F80u);
    const Fixture tail_before = tail;
    const auto tail_location = invoke(tail, observed);
    require(tail_location.group_start_position == 2 &&
                tail_location.cache_slot == 1,
            "rotated main tail did not complete");
    require(any_not_fill(tail.out_main_packed, tail.main_packed_size(),
                         kFill8),
            "rotated main tail produced no output");
    require(tail.readonly_equal(tail_before) && tail.tails_intact(),
            "rotated main tail changed read-only material or a tail");
    if (observed)
      require(any_not_fill(tail.tr_main_rotated, tail.head_dim, kFill16),
              "rotated main tail produced no observation");

    Fixture budget;
    budget.reset_destinations();
    const Fixture budget_before = budget;
    rejects_runtime([&] { invoke(budget, observed, 1); });
    require(budget.readonly_equal(budget_before) &&
                budget.formal_equal(budget_before) &&
                budget.tails_intact(),
            "budget exhaustion changed protected storage");
    require(!budget.workspace_equal(budget_before),
            "budget exhaustion did not evaluate the workspace");
  }

  Fixture shaped(96, 96);
  shaped.position = 1;
  shaped.reset_destinations();
  shaped.set_latent_one();
  shaped.zero_projection();
  for (std::size_t row = 0; row < shaped.index_head_dim; ++row)
    shaped.wk[row * shaped.head_dim] = 0x3F80u;
  shaped.set_norm_uniform(0x3F80u);
  shaped.norm[0] = 0x7F7Fu;
  const auto shaped_location = invoke(shaped, true);
  require(shaped_location.group_start_position == 0 &&
              shaped_location.cache_slot == 0,
          "I=96 prefix case did not complete");
  require(prefix_equal(shaped.w_index_rotated, shaped.w_index_normalized,
                       shaped.index_head_dim - kRope),
          "I=96 prefix was not preserved across rotation");
  std::array<std::size_t, 2> data_shape{1, shaped.index_packed_size()};
  std::array<std::size_t, 2> scale_shape{1, shaped.index_scale_size()};
  std::vector<std::uint16_t> decoded(shaped.index_head_dim, 0);
  df::quant::dequantize_index_k(
      std::span<const std::uint8_t>(shaped.out_index_packed)
          .first(shaped.index_packed_size()),
      std::span<const std::size_t>(data_shape),
      std::span<const std::uint8_t>(shaped.out_index_scales)
          .first(shaped.index_scale_size()),
      std::span<const std::size_t>(scale_shape), decoded);
  require(decoded[0] == 0x7F80u,
          "successful I=96 index row did not reconstruct Inf");
}

void range_contract() {
  const auto near_max =
      (std::numeric_limits<std::uintptr_t>::max() - 7) & ~std::uintptr_t{1};

  const auto reject_parts = [](std::span<const std::uint16_t> latent,
                               Params params, Work work, Rows out,
                               const Trace* trace, Shape shape) {
    rejects_invalid([&] {
      detail::evaluate_compressed_kv(latent, 7, params, work, out, trace,
                                     shape, 12288);
    });
  };

  for (const bool observed : {false, true}) {
    Fixture f;
    f.reset_destinations();
    auto params = f.params();
    auto work = f.workspace();
    auto out = f.rows();
    auto trace = f.trace<Trace>();
    const Fixture before = f;

    reject_parts({reinterpret_cast<const std::uint16_t*>(near_max),
                  f.head_dim},
                 params, work, out, observed ? &trace : nullptr,
                 default_shape(f));
    require(f.full_equal(before), "latent address overflow changed storage");

    auto work_high = work;
    work_high.wk.accumulator_bits = {
        reinterpret_cast<std::uint32_t*>(near_max), f.index_head_dim};
    reject_parts(f.latent_span(), params, work_high, out,
                 observed ? &trace : nullptr, default_shape(f));
    require(f.full_equal(before),
            "workspace address overflow changed storage");

    auto out_high = out;
    out_high.main_packed = {
        reinterpret_cast<std::uint8_t*>(near_max), f.main_packed_size()};
    reject_parts(f.latent_span(), params, work, out_high,
                 observed ? &trace : nullptr, default_shape(f));
    require(f.full_equal(before), "output address overflow changed storage");

    auto trace_high = trace;
    trace_high.index_projected_bf16 = {
        reinterpret_cast<std::uint16_t*>(near_max), f.index_head_dim};
    reject_parts(f.latent_span(), params, work, out, &trace_high,
                 default_shape(f));
    require(f.full_equal(before), "trace address overflow changed storage");

    auto count_latent = f.latent_span();
    count_latent = {f.latent.data(),
                    std::numeric_limits<std::size_t>::max()};
    reject_parts(count_latent, params, work, out,
                 observed ? &trace : nullptr, default_shape(f));
    require(f.full_equal(before), "buffer count overflow changed storage");

    const Shape count_shape{
        (std::numeric_limits<std::size_t>::max() / 16) * 16, 64};
    reject_parts(f.latent_span(), params, work, out,
                 observed ? &trace : nullptr, count_shape);
    require(f.full_equal(before), "shape count overflow changed storage");
  }
}

void preflight_contract() {
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  const Fixture sizes;
  const auto page_bytes = static_cast<std::size_t>(page);
  const auto payload_bytes = sizes.head_dim * sizes.index_head_dim * sizeof(std::uint16_t);
  const auto mapping_bytes = ((payload_bytes + page_bytes - 1) / page_bytes) * page_bytes;
  void* guarded = ::mmap(nullptr, mapping_bytes, PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  const auto* raw = static_cast<const std::uint16_t*>(guarded);

  try {
    for (const bool observed : {false, true}) {
      for (const int role : {0, 1, 2, 3}) {
        Fixture f;
        f.reset_destinations();
        auto latent = f.latent_span();
        auto params = f.params();
        auto work = f.workspace();
        auto out = f.rows();
        auto trace = f.trace<Trace>();
        if (role == 0 || role == 3)
          latent = {raw, f.head_dim};
        if (role == 1 || role == 3)
          params.wk_weight_bf16 = {raw, f.head_dim * f.index_head_dim};
        if (role == 2 || role == 3)
          params.k_norm_weight_bf16 = {raw, f.index_head_dim};
        out.main_packed =
            out.main_packed.first(f.main_packed_size() - 1);
        const Fixture before = f;
        rejects_invalid([&] {
          invoke_parts(latent, f.position, params, work, out,
                       observed ? &trace : nullptr, default_shape(f), 12288);
        });
        require(f.full_equal(before),
                "external metadata was not checked before payload content");
      }
    }
  } catch (...) {
    ::munmap(guarded, mapping_bytes);
    throw;
  }
  require(::munmap(guarded, mapping_bytes) == 0,
          "guarded munmap failed");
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

  bool array = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t) = &::operator new[];
      void (*volatile release)(void*) noexcept = &::operator delete[];
      void* pointer = allocate(48);
      release(pointer);
    });
  } catch (const std::runtime_error&) {
    array = true;
  }
  require(array, "array allocation positive control failed");

  bool aligned = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t, std::align_val_t) =
          static_cast<void* (*)(std::size_t, std::align_val_t)>(&::operator new);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(&::operator delete);
      void* pointer = allocate(64, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned = true;
  }
  require(aligned, "aligned allocation positive control failed");

  bool aligned_array = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t, std::align_val_t) =
          static_cast<void* (*)(std::size_t, std::align_val_t)>(&::operator new[]);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(&::operator delete[]);
      void* pointer = allocate(96, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned_array = true;
  }
  require(aligned_array, "aligned array allocation positive control failed");
}

void* stack_probe(void* argument) {
  auto* result = static_cast<std::string*>(argument);
  try {
    Fixture f;
    f.reset_destinations();
    invoke(f, false);
    invoke(f, true);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  allocation_positive_controls();
  Fixture ordinary;
  ordinary.reset_destinations();
  without_allocations([&] { invoke(ordinary, false); });
  Fixture traced;
  traced.reset_destinations();
  without_allocations([&] { invoke(traced, true); });

  // Representative bounded-stack probe, not a static automatic-storage proof.
  pthread_attr_t attributes;
  require(::pthread_attr_init(&attributes) == 0, "stack attributes failed");
  require(::pthread_attr_setstacksize(&attributes, 256 * 1024) == 0,
          "stack size failed");
  pthread_t thread;
  std::string error;
  const int created = ::pthread_create(&thread, &attributes, stack_probe, &error);
  require(::pthread_attr_destroy(&attributes) == 0,
          "stack attribute destroy failed");
  require(created == 0, "bounded-stack probe thread failed");
  require(::pthread_join(thread, nullptr) == 0, "bounded-stack probe join failed");
  require(error.empty(), "bounded-stack probe: " + error);
}

void environment_contract() {
  constexpr std::array<unsigned, 4> kRounding = {0x0000u, 0x2000u, 0x4000u,
                                                 0x6000u};
  constexpr std::array<unsigned, 4> kFlush = {0x0000u, 0x8000u, 0x0040u, 0x8040u};
  constexpr std::array<unsigned, 2> kSticky = {0x0000u, 0x003Fu};
  const compressed_kv_test::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base_mode = (saved & ~0xE07Fu) | 0x1F80u;

  const auto success_fixture = [] {
    Fixture f;
    f.reset_destinations();
    return f;
  };
  const auto numeric_fixture = [] {
    Fixture f;
    f.reset_destinations();
    f.set_latent_one();
    std::vector<std::uint16_t> values(f.index_head_dim, 0);
    std::fill_n(values.begin(), 16, std::uint16_t{0x3F80u});
    values[16] = 0x3E00u;
    f.set_projection_first_column(values);
    f.set_norm_uniform(0x3F80u);
    f.norm[0] = 0x7F00u;
    return f;
  };

  Fixture base_ordinary = success_fixture();
  Fixture base_traced = success_fixture();
  with_csr(base_mode, [&] {
    invoke(base_ordinary, false);
    invoke(base_traced, true);
  });
  require(base_ordinary.readonly_equal(base_traced) &&
              base_ordinary.workspace_equal(base_traced) &&
              base_ordinary.output_equal(base_traced),
          "ordinary and traced baselines disagree");

  for (const unsigned rounding : kRounding) {
    for (const unsigned flush : kFlush) {
      for (const unsigned sticky : kSticky) {
        const unsigned setting =
            (saved & ~0xE07Fu) | 0x1F80u | rounding | flush | sticky;
        std::cout << "P0050 environment: rounding=" << std::hex << rounding
                  << " flush=" << flush << " sticky=" << sticky << std::dec
                  << '\n' << std::flush;

        Fixture ordinary = success_fixture();
        with_csr(setting, [&] { invoke(ordinary, false); });
        require(ordinary.full_equal(base_ordinary),
                "ordinary success depends on the floating-point environment");
        Fixture traced = success_fixture();
        with_csr(setting, [&] { invoke(traced, true); });
        require(traced.full_equal(base_traced),
                "traced success depends on the floating-point environment");

        for (const bool observed : {false, true}) {
          Fixture reject = success_fixture();
          auto params = reject.params();
          params.k_norm_weight_bf16 = params.k_norm_weight_bf16.first(
              reject.index_head_dim - 1);
          auto trace = reject.trace<Trace>();
          const Fixture before = reject;
          with_csr(setting, [&] {
            rejects_invalid([&] {
              invoke_parts(reject.latent_span(), reject.position, params,
                           reject.workspace(), reject.rows(),
                           observed ? &trace : nullptr, reject.shape<Shape>(),
                           12288);
            });
          });
          require(reject.full_equal(before),
                  "parameter rejection changed storage under an environment mode");

          Fixture numeric = numeric_fixture();
          auto numeric_trace = numeric.trace<Trace>();
          const Fixture numeric_before = numeric;
          with_csr(setting, [&] {
            rejects_invalid([&] {
              invoke_parts(numeric.latent_span(), numeric.position,
                           numeric.params(), numeric.workspace(),
                           numeric.rows(),
                           observed ? &numeric_trace : nullptr,
                           numeric.shape<Shape>(), 12288);
            });
          });
          require(numeric.readonly_equal(numeric_before) &&
                      numeric.formal_equal(numeric_before) &&
                      numeric.tails_intact(),
                  "numeric failure changed protected storage under an environment mode");
          require(!numeric.workspace_equal(numeric_before),
                  "numeric failure did not evaluate the workspace");

          Fixture exhausted = success_fixture();
          const Fixture exhausted_before = exhausted;
          with_csr(setting, [&] {
            rejects_runtime([&] { invoke(exhausted, observed, 1); });
          });
          require(exhausted.readonly_equal(exhausted_before) &&
                      exhausted.formal_equal(exhausted_before) &&
                      exhausted.tails_intact(),
                  "exhaustion changed protected storage under an environment mode");
          require(!exhausted.workspace_equal(exhausted_before),
                  "exhaustion did not evaluate the workspace");
        }
      }
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
}

}  // namespace

namespace {
[[gnu::noinline]] void free_storage(void* pointer) noexcept { std::free(pointer); }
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
  if (argc == 3 && std::string_view(argv[1]) == "--suite") suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite="))
    suite = std::string_view(argv[1]).substr(8);
  else {
    std::cerr << "compressed_kv_contract: expected --suite {contract|environment}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment") {
    std::cerr << "compressed_kv_contract: unknown or empty suite\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      stage("success");
      success_contract();
      stage("metadata");
      metadata_contract();
      stage("alias");
      alias_contract();
      stage("runtime");
      runtime_contract();
      stage("range");
      range_contract();
      stage("preflight");
      preflight_contract();
      stage("resource");
      resource_contract();
    } else {
      environment_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0050 compressed KV " << suite << ": " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0050 compressed KV " << suite << " suite passed\n";
  return 0;
}
