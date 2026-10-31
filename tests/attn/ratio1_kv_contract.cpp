// P0057 ratio-1 contract. Private D=32,L=96,I=64 performs real arithmetic;
// the public model shape is covered by the consumer. Suites cover metadata,
// capacity, storage/failure ordering, range and resource behavior, RoPE budget
// certification, and MXCSR invariance. The private budget controls only shared
// RoPE factors, not an RMSNorm internal budget.

#include "df/attn/ratio1_kv.h"
#include "ratio1_kv_detail.h"
#include "ratio1_kv_production_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <new>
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
namespace fx = ratio1_kv_fixture;

using Inputs = fx::Inputs;
using Arena = fx::Arena;
using Shape = detail::Ratio1KvShape;
using Trace = detail::Ratio1KvTrace;
using Rows = attn::Ratio1KvRows;
using Work = attn::Ratio1KvWorkspace;
using Params = attn::Ratio1KvParams;
using Result = attn::Ratio1KvResult;

constexpr std::size_t kPad = fx::kPad;
constexpr std::size_t kRope = fx::kRope;
constexpr std::uint16_t kFill16 = fx::kFill16;
constexpr std::uint8_t kFill8 = fx::kFill8;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

struct TestFailure : std::logic_error {
  using std::logic_error::logic_error;
};

void require(bool condition, std::string_view message) {
  if (!condition) throw TestFailure(std::string(message));
}

void stage(std::string_view name) {
  std::cout << "P0057 contract: " << name << '\n' << std::flush;
}

template <class Call>
void rejects_invalid(Call call) {
  try {
    call();
  } catch (const std::invalid_argument&) {
    return;
  } catch (const TestFailure&) {
    throw;
  } catch (const std::exception& error) {
    throw TestFailure(std::string("expected invalid_argument: ") +
                      error.what());
  }
  throw TestFailure("expected std::invalid_argument");
}

template <class Call>
void rejects_runtime(Call call) {
  try {
    call();
  } catch (const std::invalid_argument& error) {
    throw TestFailure(std::string("expected runtime_error, got "
                                  "invalid_argument: ") +
                      error.what());
  } catch (const TestFailure&) {
    throw;
  } catch (const std::runtime_error&) {
    return;
  } catch (const std::exception& error) {
    throw TestFailure(std::string("expected runtime_error, got exception: ") +
                      error.what());
  }
  throw TestFailure("expected std::runtime_error");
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
          "successful ratio-1 consumption allocated storage");
}

template <class Call>
void with_csr(unsigned setting, Call call) {
  const unsigned previous = _mm_getcsr();
  _mm_setcsr(setting);
  try {
    call();
  } catch (...) {
    const bool unchanged = _mm_getcsr() == setting;
    _mm_setcsr(previous);
    require(unchanged,
            "ratio-1 KV changed the floating-point environment on failure");
    throw;
  }
  const bool unchanged = _mm_getcsr() == setting;
  _mm_setcsr(previous);
  require(unchanged, "ratio-1 KV changed the floating-point environment");
}

struct Parts {
  std::span<const std::uint16_t> x;
  Params params;
  Work work;
  Rows out;
  Trace trace;
  Shape shape;
  std::uint32_t position = 0;
};

Parts make_parts(Inputs& inputs, Arena& arena) {
  Parts parts;
  parts.x = inputs.x_span();
  parts.params = inputs.params();
  parts.work = arena.workspace();
  parts.out = arena.rows();
  parts.trace = arena.trace<Trace>();
  parts.shape = inputs.shape_value<Shape>();
  parts.position = inputs.position;
  return parts;
}

Result invoke_parts(Parts& parts, const Trace* trace, unsigned budget = 12288,
                    bool by_value = true) {
  const unsigned before = _mm_getcsr();
  const auto unchanged = [&] {
    require(_mm_getcsr() == before, "one ratio-1 KV call changed MXCSR");
  };
  try {
    Result result{};
    if (trace != nullptr && by_value)
      result = detail::trace_ratio1_kv(parts.x, parts.position, parts.params,
                                       parts.work, parts.out, *trace,
                                       parts.shape, budget);
    else
      result = detail::evaluate_ratio1_kv(parts.x, parts.position, parts.params,
                                          parts.work, parts.out, trace,
                                          parts.shape, budget);
    unchanged();
    return result;
  } catch (...) {
    unchanged();
    throw;
  }
}

Result invoke(Parts& parts, bool observed, unsigned budget = 12288,
              bool by_value = true) {
  return invoke_parts(parts, observed ? &parts.trace : nullptr, budget,
                      by_value);
}

std::size_t main_packed_count(const Shape& shape) {
  return shape.head_dim / 2;
}
std::size_t main_scale_count(const Shape& shape) {
  return shape.head_dim / 16;
}
std::size_t index_packed_count(const Shape& shape) {
  return shape.index_head_dim / 2;
}
std::size_t index_scale_count(const Shape& shape) {
  return shape.index_head_dim / 32;
}

void check_result(const Parts& parts, const Result& result) {
  require(result.position == parts.position,
          "result position is unexpected");
  require(result.main_packed.data() == parts.out.main_packed.data() &&
              result.main_packed.size() == main_packed_count(parts.shape),
          "main packed descriptor does not borrow the formal prefix");
  require(result.main_scales.data() == parts.out.main_scales.data() &&
              result.main_scales.size() == main_scale_count(parts.shape),
          "main scale descriptor does not borrow the formal prefix");
  require(result.index_packed.data() == parts.out.index_packed.data() &&
              result.index_packed.size() == index_packed_count(parts.shape),
          "index packed descriptor does not borrow the formal prefix");
  require(result.index_scales.data() == parts.out.index_scales.data() &&
              result.index_scales.size() == index_scale_count(parts.shape),
          "index scale descriptor does not borrow the formal prefix");
  require(std::equal(result.main_packed.begin(), result.main_packed.end(),
                     parts.work.staged.main_packed.begin()) &&
              std::equal(result.main_scales.begin(), result.main_scales.end(),
                         parts.work.staged.main_scales.begin()) &&
              std::equal(result.index_packed.begin(), result.index_packed.end(),
                         parts.work.staged.index_packed.begin()) &&
              std::equal(result.index_scales.begin(), result.index_scales.end(),
                         parts.work.staged.index_scales.begin()),
          "formal prefix differs from the same-call staged row");
  require(std::equal(parts.work.main_rotated_bf16.begin(),
                     parts.work.main_rotated_bf16.begin() +
                         static_cast<std::ptrdiff_t>(parts.shape.head_dim -
                                                     kRope),
                     parts.work.latent_bf16.begin()) &&
              std::equal(parts.work.index_rotated_bf16.begin(),
                         parts.work.index_rotated_bf16.begin() +
                             static_cast<std::ptrdiff_t>(
                                 parts.shape.index_head_dim - kRope),
                         parts.work.index_normalized_bf16.begin()),
          "rotation did not copy the unrotated prefix");
}

void check_observations(const Parts& parts, bool observed) {
  const std::size_t head = parts.shape.head_dim;
  const std::size_t index = parts.shape.index_head_dim;
  const auto span_all_fill = [](std::span<const std::uint16_t> values,
                                std::size_t used, std::uint16_t fill) {
    return std::all_of(values.begin(),
                       values.begin() + static_cast<std::ptrdiff_t>(used),
                       [fill](std::uint16_t value) { return value == fill; });
  };
  const auto span_any_not_fill = [](std::span<const std::uint16_t> values,
                                    std::size_t used, std::uint16_t fill) {
    return std::any_of(values.begin(),
                       values.begin() + static_cast<std::ptrdiff_t>(used),
                       [fill](std::uint16_t value) { return value != fill; });
  };
  if (!observed) {
    require(span_all_fill(parts.trace.latent_bf16, head, kFill16) &&
                span_all_fill(parts.trace.main_rotated_bf16, head, kFill16) &&
                span_all_fill(parts.trace.index_projected_bf16, index,
                              kFill16) &&
                span_all_fill(parts.trace.index_normalized_bf16, index,
                              kFill16) &&
                span_all_fill(parts.trace.index_rotated_bf16, index, kFill16),
            "ordinary call wrote an observation");
    return;
  }
  require(std::equal(parts.trace.latent_bf16.begin(),
                     parts.trace.latent_bf16.begin() +
                         static_cast<std::ptrdiff_t>(head),
                     parts.work.latent_bf16.begin()) &&
              std::equal(parts.trace.main_rotated_bf16.begin(),
                         parts.trace.main_rotated_bf16.begin() +
                             static_cast<std::ptrdiff_t>(head),
                         parts.work.main_rotated_bf16.begin()) &&
              std::equal(parts.trace.index_projected_bf16.begin(),
                         parts.trace.index_projected_bf16.begin() +
                             static_cast<std::ptrdiff_t>(index),
                         parts.work.index_projected_bf16.begin()) &&
              std::equal(parts.trace.index_normalized_bf16.begin(),
                         parts.trace.index_normalized_bf16.begin() +
                             static_cast<std::ptrdiff_t>(index),
                         parts.work.index_normalized_bf16.begin()) &&
              std::equal(parts.trace.index_rotated_bf16.begin(),
                         parts.trace.index_rotated_bf16.begin() +
                             static_cast<std::ptrdiff_t>(index),
                         parts.work.index_rotated_bf16.begin()),
          "trace seams differ from the same-call workspace");
  require(span_any_not_fill(parts.trace.latent_bf16, head, kFill16) &&
              span_any_not_fill(parts.trace.main_rotated_bf16, head,
                                kFill16) &&
              span_any_not_fill(parts.trace.index_rotated_bf16, index,
                                kFill16),
          "traced call left an observation untouched");
}

void success_pair(std::uint32_t position, std::size_t dim = 32,
                  std::size_t head = 96, std::size_t index = 64) {
  Inputs ordinary_input(dim, head, index);
  Inputs traced_input(dim, head, index);
  ordinary_input.position = position;
  traced_input.position = position;
  Arena ordinary(ordinary_input);
  Arena traced(traced_input);
  ordinary.reset();
  traced.reset();
  const Inputs ordinary_before = ordinary_input;
  const Inputs traced_before = traced_input;

  Parts ordinary_parts = make_parts(ordinary_input, ordinary);
  Parts traced_parts = make_parts(traced_input, traced);
  const Result ordinary_result = invoke(ordinary_parts, false);
  const Result traced_result = invoke(traced_parts, true);

  check_result(ordinary_parts, ordinary_result);
  check_result(traced_parts, traced_result);
  check_observations(ordinary_parts, false);
  check_observations(traced_parts, true);
  require(ordinary_input.readonly_equal(ordinary_before) &&
              traced_input.readonly_equal(traced_before),
          "successful call changed read-only material");
  require(ordinary.workspace_equal(traced) && ordinary.output_equal(traced),
          "ordinary and traced calls disagree");
  require(ordinary.tails_intact() && traced.tails_intact(),
          "successful call changed an unused tail");
  require(fx::any_not_fill(ordinary.out_main_packed,
                           main_packed_count(ordinary_parts.shape), kFill8) &&
              fx::any_not_fill(ordinary.out_main_scales,
                               main_scale_count(ordinary_parts.shape), kFill8) &&
              fx::any_not_fill(ordinary.out_index_packed,
                               index_packed_count(ordinary_parts.shape),
                               kFill8) &&
              fx::any_not_fill(ordinary.out_index_scales,
                               index_scale_count(ordinary_parts.shape), kFill8),
          "successful call left a formal row untouched");
}

void success_contract() {
  stage("success positions and seams");
  for (const std::uint32_t position : {0u, 7u, 131u})
    success_pair(position);

  stage("second private shapes");
  success_pair(7, 32, 64, 96);
  success_pair(7, 32, 128, 96);

  stage("exact capacity, trace entries and zero material");
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    parts.work = arena.workspace_exact();
    parts.out = arena.rows_exact();
    parts.trace = arena.trace_exact<Trace>();
    const Result result = invoke(parts, true);
    check_result(parts, result);
    check_observations(parts, true);
    require(arena.tails_intact(), "exact-capacity descriptors changed a tail");
  }
  {
    Inputs pointer_input, value_input;
    Arena pointer_arena(pointer_input), value_arena(value_input);
    pointer_arena.reset();
    value_arena.reset();
    Parts pointer = make_parts(pointer_input, pointer_arena);
    Parts value = make_parts(value_input, value_arena);
    const Result pointer_result =
        invoke_parts(pointer, &pointer.trace, 12288, false);
    const Result value_result = invoke_parts(value, &value.trace, 12288, true);
    check_result(pointer, pointer_result);
    check_result(value, value_result);
    require(pointer_arena.full_equal(value_arena),
            "pointer and by-value trace entries disagree");
  }
  {
    Inputs inputs;
    inputs.zero_material();
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    const Result result = invoke(parts, true);
    check_result(parts, result);
    check_observations(parts, true);
    require(arena.tails_intact(), "zero-material call changed a tail");
  }
}

template <class Mutate>
void rejected_with(std::string_view label, bool observed, Mutate mutate) {
  Inputs inputs;
  Arena arena(inputs);
  inputs.reset();
  arena.reset();
  Parts parts = make_parts(inputs, arena);
  mutate(inputs, arena, parts);
  const Inputs input_before = inputs;
  const Arena arena_before = arena;
  try {
    rejects_invalid([&] { invoke(parts, observed); });
  } catch (const std::exception& error) {
    throw TestFailure(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(input_before),
          std::string(label) + " changed read-only input");
  require(arena.full_equal(arena_before),
          std::string(label) + " changed caller storage");
}

void rejected_budget(std::string_view label, bool observed, unsigned budget) {
  Inputs inputs;
  Arena arena(inputs);
  inputs.reset();
  arena.reset();
  Parts parts = make_parts(inputs, arena);
  const Inputs input_before = inputs;
  const Arena arena_before = arena;
  try {
    rejects_invalid([&] { invoke(parts, observed, budget); });
  } catch (const std::exception& error) {
    throw TestFailure(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(input_before) &&
              arena.full_equal(arena_before),
          std::string(label) + " changed caller storage");
}

std::vector<std::uint16_t>& input_vector(Inputs& inputs, int role) {
  switch (role) {
    case 0: return inputs.x;
    case 1: return inputs.wkv;
    case 2: return inputs.norm;
    case 3: return inputs.wk;
    default: return inputs.k_norm;
  }
}

std::span<const std::uint16_t>& input_span(Parts& parts, int role) {
  switch (role) {
    case 0: return parts.x;
    case 1: return parts.params.wkv_weight_bf16;
    case 2: return parts.params.norm_weight_bf16;
    case 3: return parts.params.wk_weight_bf16;
    default: return parts.params.k_norm_weight_bf16;
  }
}

const char* input_name(int role) {
  switch (role) {
    case 0: return "x";
    case 1: return "wkv";
    case 2: return "norm";
    case 3: return "wk";
    default: return "k_norm";
  }
}

std::size_t work_required(const Shape& shape, int role) {
  switch (role) {
    case 0: return shape.head_dim;
    case 1: return shape.index_head_dim;
    case 2: return shape.head_dim;
    case 3: return shape.head_dim;
    case 4: return shape.index_head_dim;
    case 5: return shape.index_head_dim;
    case 6: return kRope;
    case 7: return kRope;
    case 8: return shape.head_dim;
    case 9: return shape.head_dim;
    case 10: return shape.index_head_dim;
    case 11: return shape.index_head_dim;
    case 12: return shape.index_head_dim;
    case 13: return shape.head_dim;
    case 14: return main_packed_count(shape);
    case 15: return main_scale_count(shape);
    case 16: return index_packed_count(shape);
    default: return index_scale_count(shape);
  }
}

void shrink_work(Work& work, int role, std::size_t size) {
  switch (role) {
    case 0: work.projection.accumulator_bits =
                work.projection.accumulator_bits.first(size); break;
    case 1: work.index_projection.accumulator_bits =
                work.index_projection.accumulator_bits.first(size); break;
    case 2: work.norm.normalized_bits =
                work.norm.normalized_bits.first(size); break;
    case 3: work.norm.weighted_bits =
                work.norm.weighted_bits.first(size); break;
    case 4: work.index_norm.normalized_bits =
                work.index_norm.normalized_bits.first(size); break;
    case 5: work.index_norm.weighted_bits =
                work.index_norm.weighted_bits.first(size); break;
    case 6: work.index_rope.rotated_bits =
                work.index_rope.rotated_bits.first(size); break;
    case 7: work.main_rope.rotated_bits =
                work.main_rope.rotated_bits.first(size); break;
    case 8: work.projected_bf16 = work.projected_bf16.first(size); break;
    case 9: work.latent_bf16 = work.latent_bf16.first(size); break;
    case 10: work.index_projected_bf16 =
                 work.index_projected_bf16.first(size); break;
    case 11: work.index_normalized_bf16 =
                 work.index_normalized_bf16.first(size); break;
    case 12: work.index_rotated_bf16 =
                 work.index_rotated_bf16.first(size); break;
    case 13: work.main_rotated_bf16 =
                 work.main_rotated_bf16.first(size); break;
    case 14: work.staged.main_packed =
                 work.staged.main_packed.first(size); break;
    case 15: work.staged.main_scales =
                 work.staged.main_scales.first(size); break;
    case 16: work.staged.index_packed =
                 work.staged.index_packed.first(size); break;
    default: work.staged.index_scales =
                 work.staged.index_scales.first(size); break;
  }
}

std::size_t out_required(const Shape& shape, int role) {
  switch (role) {
    case 0: return main_packed_count(shape);
    case 1: return main_scale_count(shape);
    case 2: return index_packed_count(shape);
    default: return index_scale_count(shape);
  }
}

void shrink_out(Rows& out, int role, std::size_t size) {
  switch (role) {
    case 0: out.main_packed = out.main_packed.first(size); break;
    case 1: out.main_scales = out.main_scales.first(size); break;
    case 2: out.index_packed = out.index_packed.first(size); break;
    default: out.index_scales = out.index_scales.first(size); break;
  }
}

std::size_t trace_required(const Shape& shape, int role) {
  switch (role) {
    case 0: return shape.head_dim;
    case 1: return shape.head_dim;
    case 2: return shape.index_head_dim;
    case 3: return shape.index_head_dim;
    default: return shape.index_head_dim;
  }
}

void shrink_trace(Trace& trace, int role, std::size_t size) {
  switch (role) {
    case 0: trace.latent_bf16 = trace.latent_bf16.first(size); break;
    case 1: trace.main_rotated_bf16 =
                trace.main_rotated_bf16.first(size); break;
    case 2: trace.index_projected_bf16 =
                trace.index_projected_bf16.first(size); break;
    case 3: trace.index_normalized_bf16 =
                trace.index_normalized_bf16.first(size); break;
    default: trace.index_rotated_bf16 =
                 trace.index_rotated_bf16.first(size); break;
  }
}

void metadata_contract() {
  stage("input lengths and finite domains");
  for (const bool observed : {false, true}) {
    for (int role = 0; role < 5; ++role) {
      for (const int mode : {0, 1}) {
        rejected_with(std::string("short ") + input_name(role), observed,
                      [role, mode](Inputs&, Arena&, Parts& parts) {
                        auto& span = input_span(parts, role);
                        span = span.first(mode == 0 ? 0 : span.size() - 1);
                      });
      }
      rejected_with(std::string("long ") + input_name(role), observed,
                    [role](Inputs& inputs, Arena&, Parts& parts) {
                      auto& values = input_vector(inputs, role);
                      values.push_back(0);
                      input_span(parts, role) = {values.data(), values.size()};
                    });
      for (const std::uint16_t bits :
           {std::uint16_t{0x7F80u}, std::uint16_t{0x7FC1u},
            std::uint16_t{0xFF80u}}) {
        rejected_with(std::string("late nonfinite ") + input_name(role),
                      observed,
                      [role, bits](Inputs& inputs, Arena&, Parts&) {
                        input_vector(inputs, role).back() = bits;
                      });
      }
    }
  }

  stage("position and private shape domains");
  rejected_with("position context", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.position = attn::kRatio1KvContext;
                });
  rejected_with("position context traced", true,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.position = attn::kRatio1KvContext;
                });
  rejected_with("zero dim", false, [](Inputs&, Arena&, Parts& parts) {
    parts.shape.dim = 0;
  });
  rejected_with("zero head width", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.head_dim = 0;
                });
  rejected_with("head below rotary tail", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.head_dim = kRope - 1;
                });
  rejected_with("head misaligned", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.head_dim = kRope + 1;
                });
  rejected_with("head limit", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.head_dim = (std::size_t{1} << 24) + 16;
                });
  rejected_with("zero index width", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.index_head_dim = 0;
                });
  rejected_with("index below rotary tail", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.index_head_dim = kRope - 1;
                });
  rejected_with("index misaligned", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.index_head_dim = kRope + 1;
                });
  rejected_with("index limit", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.index_head_dim = (std::size_t{1} << 24) + 32;
                });
  rejected_with("weight count overflow", false,
                [](Inputs&, Arena&, Parts& parts) {
                  parts.shape.dim = (std::numeric_limits<std::size_t>::max() /
                                     16) * 16;
                });

  stage("workspace, output and trace capacities");
  for (const bool observed : {false, true}) {
    for (int role = 0; role < 18; ++role) {
      for (const int mode : {0, 1}) {
        rejected_with(std::string("work capacity ") + std::to_string(role),
                      observed,
                      [role, mode](Inputs&, Arena&, Parts& parts) {
                        const std::size_t required =
                            work_required(parts.shape, role);
                        shrink_work(parts.work, role,
                                    mode == 0 ? 0 : required - 1);
                      });
      }
    }
    for (int role = 0; role < 4; ++role) {
      for (const int mode : {0, 1}) {
        rejected_with(std::string("out capacity ") + std::to_string(role),
                      observed,
                      [role, mode](Inputs&, Arena&, Parts& parts) {
                        const std::size_t required =
                            out_required(parts.shape, role);
                        shrink_out(parts.out, role,
                                   mode == 0 ? 0 : required - 1);
                      });
      }
    }
    if (observed) {
      for (int role = 0; role < 5; ++role) {
        for (const int mode : {0, 1}) {
          rejected_with(
              std::string("trace capacity ") + std::to_string(role), observed,
              [role, mode](Inputs&, Arena&, Parts& parts) {
                const std::size_t required =
                    trace_required(parts.shape, role);
                shrink_trace(parts.trace, role,
                             mode == 0 ? 0 : required - 1);
              });
        }
      }
    }
  }

  stage("certification budget metadata");
  for (const bool observed : {false, true})
    for (const unsigned budget : {0u, 12289u})
      rejected_budget("invalid certification budget", observed, budget);
}

void preflight_contract() {
  stage("metadata precedes guarded payload content");
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  const std::size_t page_bytes = static_cast<std::size_t>(page);
  const std::size_t mapping_bytes = 4 * page_bytes;
  void* guarded = ::mmap(nullptr, mapping_bytes, PROT_NONE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guarded != MAP_FAILED, "guarded mmap failed");
  const auto* raw16 = static_cast<const std::uint16_t*>(guarded);

  try {
    for (const bool observed : {false, true}) {
      for (int role = 0; role < 5; ++role) {
        Inputs inputs;
        Arena arena(inputs);
        inputs.reset();
        arena.reset();
        Parts parts = make_parts(inputs, arena);
        const std::size_t length = input_span(parts, role).size();
        input_span(parts, role) =
            std::span<const std::uint16_t>(raw16, length);
        parts.out.main_packed =
            parts.out.main_packed.first(main_packed_count(parts.shape) - 1);
        const Arena before = arena;
        rejects_invalid([&] { invoke(parts, observed); });
        require(arena.full_equal(before),
                "input content was read before external metadata");
      }
      for (int guarded_role = 0; guarded_role < 5; ++guarded_role) {
        const int wrong_role = (guarded_role + 1) % 5;
        for (const int mode : {0, 1}) {
          Inputs inputs;
          Arena arena(inputs);
          inputs.reset();
          arena.reset();
          Parts parts = make_parts(inputs, arena);
          const std::size_t guarded_length =
              input_span(parts, guarded_role).size();
          require(guarded_length * sizeof(std::uint16_t) <= mapping_bytes,
                  "guarded input span exceeds its mapping");
          input_span(parts, guarded_role) =
              std::span<const std::uint16_t>(raw16, guarded_length);
          if (mode == 0) {
            auto& span = input_span(parts, wrong_role);
            span = span.first(span.size() - 1);
          } else {
            auto& values = input_vector(inputs, wrong_role);
            values.push_back(0);
            input_span(parts, wrong_role) = {values.data(), values.size()};
          }
          const Arena before = arena;
          rejects_invalid([&] { invoke(parts, observed); });
          require(arena.full_equal(before),
                  "guarded earlier input was read before a later length check");
        }
      }
      {
        Inputs inputs;
        Arena arena(inputs);
        inputs.reset();
        arena.reset();
        Parts parts = make_parts(inputs, arena);
        parts.x = std::span<const std::uint16_t>(raw16, inputs.shape.dim);
        parts.params.wkv_weight_bf16 = std::span<const std::uint16_t>(
            raw16, inputs.shape.head_dim * inputs.shape.dim);
        parts.params.norm_weight_bf16 =
            std::span<const std::uint16_t>(raw16, inputs.shape.head_dim);
        parts.params.wk_weight_bf16 = std::span<const std::uint16_t>(
            raw16, inputs.shape.index_head_dim * inputs.shape.head_dim);
        parts.params.k_norm_weight_bf16 = std::span<const std::uint16_t>(
            raw16, inputs.shape.index_head_dim);
        if (observed)
          parts.trace.latent_bf16 =
              parts.trace.latent_bf16.first(inputs.shape.head_dim - 1);
        else
          parts.position = attn::kRatio1KvContext;
        const Arena before = arena;
        rejects_invalid([&] { invoke(parts, observed); });
        require(arena.full_equal(before),
                "payload content was read before trace/position metadata");
      }
    }
  } catch (...) {
    ::munmap(guarded, mapping_bytes);
    throw;
  }
  require(::munmap(guarded, mapping_bytes) == 0, "guarded munmap failed");
}

using ByteSpan = std::span<std::uint8_t>;

ByteSpan bytes_of(std::vector<std::uint16_t>& values, std::size_t bytes) {
  return {reinterpret_cast<std::uint8_t*>(values.data()), bytes};
}

void alias_contract() {
  stage("storage aliasing, tails and legal adjacency");
  const Inputs sizes;
  const std::size_t d = sizes.shape.dim;
  const std::size_t h = sizes.shape.head_dim;
  const std::size_t i = sizes.shape.index_head_dim;
  const std::size_t mp = main_packed_count(sizes.shape_value<Shape>());
  const std::size_t ms = main_scale_count(sizes.shape_value<Shape>());
  const std::size_t ip = index_packed_count(sizes.shape_value<Shape>());

  std::vector<std::uint16_t> ext16(h + d + i * h + 2 * h + 2 * i, 0);
  for (std::size_t index = 0; index < ext16.size(); ++index)
    ext16[index] = fx::anchor(index, 4);
  std::vector<std::uint8_t> ext8(4 * mp + 4 * ip + 8, 0x30u);
  std::vector<std::uint16_t> byte_backing(std::max(d, i), 0);
  for (std::size_t index = 0; index < byte_backing.size(); ++index)
    byte_backing[index] = fx::anchor(index, 6);
  const auto ext16_before = ext16;
  const auto ext8_before = ext8;
  const auto byte_before = byte_backing;
  std::vector<std::uint16_t> trace_tail_shared(2 * h + kPad, kFill16);
  std::vector<std::uint8_t> output_tail_shared(
      mp + kPad + i * sizeof(std::uint16_t), 0x30u);
  const auto trace_tail_before = trace_tail_shared;
  const auto output_tail_before = output_tail_shared;

  for (const bool observed : {false, true}) {
    rejected_with("work/work overlap", observed,
                  [](Inputs&, Arena&, Parts& parts) {
                    parts.work.projected_bf16 = parts.work.latent_bf16;
                  });
    rejected_with("work/read-only overlap", observed,
                  [&](Inputs&, Arena&, Parts& parts) {
                    parts.x = {ext16.data(), d};
                    parts.work.projected_bf16 = {ext16.data(), h};
                  });
    rejected_with("work/out overlap", observed,
                  [&](Inputs&, Arena&, Parts& parts) {
                    parts.work.staged.main_packed = {ext8.data(), mp};
                    parts.out.main_packed = {ext8.data(), mp};
                  });
    rejected_with("out/out overlap", observed,
                  [&](Inputs&, Arena&, Parts& parts) {
                    parts.out.main_scales = {
                        parts.out.main_packed.data(), ms};
                  });
    rejected_with("out/read-only overlap", observed,
                  [&](Inputs&, Arena&, Parts& parts) {
                    parts.out.main_packed = bytes_of(byte_backing, mp);
                    parts.x = {byte_backing.data(), d};
                  });
    if (observed) {
      rejected_with("work/trace overlap", observed,
                    [&](Inputs&, Arena&, Parts& parts) {
                      parts.work.projected_bf16 = {ext16.data(), h};
                      parts.trace.latent_bf16 = {ext16.data(), h};
                    });
      rejected_with("out/trace overlap", observed,
                    [&](Inputs&, Arena&, Parts& parts) {
                      parts.out.index_packed =
                          bytes_of(ext16, ip);
                      parts.trace.index_rotated_bf16 = {ext16.data(), i};
                    });
      rejected_with("trace/trace overlap", observed,
                    [](Inputs&, Arena&, Parts& parts) {
                      parts.trace.latent_bf16 =
                          parts.trace.main_rotated_bf16;
                    });
      rejected_with("trace/read-only overlap", observed,
                    [&](Inputs&, Arena&, Parts& parts) {
                      parts.trace.latent_bf16 = {ext16.data(), h};
                      parts.x = {ext16.data(), d};
                    });
      rejected_with("observation tail overlap", observed,
                    [&](Inputs&, Arena&, Parts& parts) {
                      parts.trace.latent_bf16 = {trace_tail_shared.data(),
                                                 h + kPad};
                      parts.trace.main_rotated_bf16 = {
                          trace_tail_shared.data() + h, h + kPad};
                    });
      rejected_with("output tail/trace overlap", observed,
                    [&](Inputs&, Arena&, Parts& parts) {
                      parts.out.main_packed = {output_tail_shared.data(),
                                               mp + kPad};
                      parts.trace.index_rotated_bf16 = {
                          reinterpret_cast<std::uint16_t*>(
                              output_tail_shared.data() + mp),
                          i};
                    });
    }
  }
  require(ext16 == ext16_before && ext8 == ext8_before &&
              byte_backing == byte_before &&
              trace_tail_shared == trace_tail_before &&
              output_tail_shared == output_tail_before,
          "alias rejection changed external storage");

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    std::vector<std::uint16_t> shared(2 * h, kFill16);
    parts.work.projected_bf16 = {shared.data(), h};
    parts.work.latent_bf16 = {shared.data() + h, h};
    require(parts.work.latent_bf16.data() ==
                parts.work.projected_bf16.data() + h,
            "work prefixes are not exactly adjacent");
    const Result result = invoke(parts, false);
    check_result(parts, result);
    require(fx::any_not_fill(shared, h, kFill16),
            "adjacent work prefixes were not evaluated");
  }
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    std::vector<std::uint8_t> shared(mp + ms, kFill8);
    parts.out.main_packed = {shared.data(), mp};
    parts.out.main_scales = {shared.data() + mp, ms};
    require(parts.out.main_scales.data() ==
                parts.out.main_packed.data() + mp,
            "formal prefixes are not exactly adjacent");
    const Result result = invoke(parts, false);
    check_result(parts, result);
    require(fx::any_not_fill(shared, mp + ms, kFill8),
            "adjacent formal prefixes were not written");
  }
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    std::vector<std::uint16_t> shared(2 * h, kFill16);
    parts.trace.latent_bf16 = {shared.data(), h};
    parts.trace.main_rotated_bf16 = {shared.data() + h, h};
    require(parts.trace.main_rotated_bf16.data() ==
                parts.trace.latent_bf16.data() + h,
            "observation prefixes are not exactly adjacent");
    const Result result = invoke(parts, true);
    check_result(parts, result);
    check_observations(parts, true);
  }
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    std::vector<std::uint16_t> shared(i * h, 0);
    for (std::size_t index = 0; index < shared.size(); ++index)
      shared[index] = fx::anchor(index, 5);
    const auto shared_before = shared;
    parts.x = {shared.data(), d};
    parts.params.wkv_weight_bf16 = {shared.data(), h * d};
    parts.params.norm_weight_bf16 = {shared.data(), h};
    parts.params.wk_weight_bf16 = {shared.data(), i * h};
    parts.params.k_norm_weight_bf16 = {shared.data(), i};
    const Result result = invoke(parts, true);
    check_result(parts, result);
    require(shared == shared_before,
            "successful call changed shared read-only storage");
  }
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    std::vector<std::uint16_t> shared(h + 32, kFill16);
    parts.work.projected_bf16 = {shared.data(), h + kPad};
    parts.out.main_packed = {reinterpret_cast<std::uint8_t*>(shared.data() + h),
                             mp};
    require(parts.out.main_packed.data() ==
                reinterpret_cast<std::uint8_t*>(shared.data() + h),
            "output is not placed in the unused workspace tail");
    const Result result = invoke(parts, false);
    check_result(parts, result);
    require(fx::any_not_fill(shared, h + kPad, kFill16),
            "workspace prefix was not evaluated");
  }
}

void prepare_projection_overflow(Inputs& inputs) {
  inputs.zero_material();
  inputs.x[0] = 0x7F7Fu;
  inputs.wkv[0] = 0x7F7Fu;
}

void prepare_projection_infinity(Inputs& inputs) {
  inputs.zero_material();
  inputs.x[0] = 0x3F81u;
  inputs.wkv[0] = 0x7F7Eu;
}

void prepare_norm_overflow(Inputs& inputs) {
  inputs.zero_material();
  inputs.position = 0;
  inputs.x[0] = 0x3F80u;
  inputs.wkv[0] = 0x6780u;
}

void prepare_main_rotation_failure(Inputs& inputs) {
  inputs.zero_material();
  inputs.position = 1;
  const std::size_t tail = inputs.shape.head_dim - kRope;
  inputs.x[0] = 0x3F80u;
  inputs.wkv[tail * inputs.shape.dim] = 0x3F80u;
  inputs.wkv[(tail + 1) * inputs.shape.dim] = 0x3F80u;
  inputs.norm[tail] = 0x7E10u;
  inputs.norm[tail + 1] = 0x7E10u;
}

void prepare_main_scale_failure(Inputs& inputs) {
  inputs.zero_material();
  inputs.position = 7;
  inputs.x[0] = 0x3F80u;
  inputs.wkv[0] = 0x3F80u;
  inputs.norm[0] = 0x7D00u;
}

template <class Prepare, class After>
void runtime_case(std::string_view label, bool observed, Prepare prepare,
                  After after, bool workspace_changed = true) {
  Inputs inputs;
  Arena arena(inputs);
  inputs.reset();
  arena.reset();
  prepare(inputs);
  const Inputs input_before = inputs;
  const Arena arena_before = arena;
  Parts parts = make_parts(inputs, arena);
  try {
    rejects_invalid([&] { invoke(parts, observed); });
  } catch (const std::exception& error) {
    throw TestFailure(std::string(label) + ": " + error.what());
  }
  require(inputs.readonly_equal(input_before),
          std::string(label) + " changed read-only material");
  require(arena.output_equal(arena_before) &&
              arena.trace_equal(arena_before) && arena.tails_intact(),
          std::string(label) + " changed formal output, trace or a tail");
  if (workspace_changed)
    require(!arena.workspace_equal(arena_before),
            std::string(label) + " never evaluated the workspace");
  after(arena);
}

void check_staged_index_only(const Arena& arena) {
  require(fx::any_not_fill(arena.st_index_packed,
                           fx::index_packed_size(arena.index_head_dim),
                           kFill8) &&
              fx::any_not_fill(arena.st_index_scales,
                               fx::index_scale_size(arena.index_head_dim),
                               kFill8),
          "index row was not fully staged before the main failure");
  require(fx::all_fill(arena.st_main_packed,
                       fx::main_packed_size(arena.head_dim), kFill8) &&
              fx::all_fill(arena.st_main_scales,
                           fx::main_scale_size(arena.head_dim), kFill8),
          "main row was staged before its failure");
  require(fx::all_fill(arena.tr_latent, arena.head_dim, kFill16) &&
              fx::all_fill(arena.tr_main_rotated, arena.head_dim, kFill16) &&
              fx::all_fill(arena.tr_index_projected, arena.index_head_dim,
                           kFill16) &&
              fx::all_fill(arena.tr_index_normalized, arena.index_head_dim,
                           kFill16) &&
              fx::all_fill(arena.tr_index_rotated, arena.index_head_dim,
                           kFill16),
          "observation was published before the main failure");
}

void runtime_contract() {
  stage("actual numeric failures and staging order");
  const auto noop = [](const Arena&) {};
  for (const bool observed : {false, true}) {
    runtime_case("projection product overflow", observed,
                 prepare_projection_overflow, noop, false);
    runtime_case("projection BF16 infinity", observed,
                 prepare_projection_infinity,
                 [](const Arena& arena) {
                   require(arena.work_projected[0] == 0x7F80u,
                           "projection did not reach the RMSNorm boundary as Inf");
                 });
    runtime_case("RMSNorm square overflow", observed, prepare_norm_overflow,
                 noop);

    runtime_case("main rotation FP32 overflow", observed,
                 prepare_main_rotation_failure,
                 [](const Arena& arena) { check_staged_index_only(arena); });
    runtime_case("main scale domain failure", observed,
                 prepare_main_scale_failure,
                 [](const Arena& arena) { check_staged_index_only(arena); });
  }
}

void range_contract() {
  stage("address and count overflow");
  const auto near_max =
      (std::numeric_limits<std::uintptr_t>::max() - 7) & ~std::uintptr_t{1};
  const auto bad_input = [near_max](std::size_t length) {
    return std::span<const std::uint16_t>(
        reinterpret_cast<const std::uint16_t*>(near_max), length);
  };

  for (const bool observed : {false, true}) {
    for (int role = 0; role < 5; ++role) {
      Inputs inputs;
      Arena arena(inputs);
      inputs.reset();
      arena.reset();
      Parts parts = make_parts(inputs, arena);
      const std::size_t length = input_span(parts, role).size();
      input_span(parts, role) = bad_input(length);
      const Arena before = arena;
      rejects_invalid([&] { invoke(parts, observed); });
      require(arena.full_equal(before),
              "input address overflow changed storage");
    }
    {
      Inputs inputs;
      Arena arena(inputs);
      inputs.reset();
      arena.reset();
      Parts parts = make_parts(inputs, arena);
      const Arena before = arena;

      parts.work.projection.accumulator_bits = {
          reinterpret_cast<std::uint32_t*>(near_max), inputs.shape.head_dim};
      rejects_invalid([&] { invoke(parts, observed); });
      require(arena.full_equal(before),
              "workspace address overflow changed storage");

      Parts output = make_parts(inputs, arena);
      output.out.main_packed = {
          reinterpret_cast<std::uint8_t*>(near_max),
          main_packed_count(inputs.shape_value<Shape>())};
      rejects_invalid([&] { invoke(output, observed); });
      require(arena.full_equal(before),
              "output address overflow changed storage");

      Parts trace_parts = make_parts(inputs, arena);
      trace_parts.trace.latent_bf16 = {
          reinterpret_cast<std::uint16_t*>(near_max), inputs.shape.head_dim};
      rejects_invalid([&] { invoke(trace_parts, true); });
      require(arena.full_equal(before),
              "trace address overflow changed storage");

      Parts count = make_parts(inputs, arena);
      count.x = {inputs.x.data(),
                 std::numeric_limits<std::size_t>::max()};
      rejects_invalid([&] { invoke(count, observed); });
      require(arena.full_equal(before),
              "buffer count overflow changed storage");

      Parts shape = make_parts(inputs, arena);
      shape.shape.dim =
          (std::numeric_limits<std::size_t>::max() / 16) * 16;
      rejects_invalid([&] { invoke(shape, observed); });
      require(arena.full_equal(before),
              "shape count overflow changed storage");
    }
  }
}

void certification_contract() {
  stage("actual RoPE certification exhaustion and exact result borrowing");
  for (const bool observed : {false, true}) {
    Inputs inputs;
    Arena arena(inputs);
    inputs.reset();
    arena.reset();
    const Inputs input_before = inputs;
    const Arena arena_before = arena;
    Parts parts = make_parts(inputs, arena);
    rejects_runtime([&] { invoke(parts, observed, 1); });
    require(inputs.readonly_equal(input_before),
            "budget exhaustion changed read-only material");
    require(arena.output_equal(arena_before) &&
                arena.trace_equal(arena_before) && arena.tails_intact(),
            "budget exhaustion changed formal output, trace or a tail");
    require(!arena.workspace_equal(arena_before),
            "budget exhaustion never evaluated the workspace");
  }

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    const Result result = invoke(parts, false, 12288);
    check_result(parts, result);
  }

  {
    Inputs inputs;
    inputs.position = attn::kRatio1KvContext - 1;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    const Result result = invoke(parts, false, 12288);
    check_result(parts, result);
    require(result.position == attn::kRatio1KvContext - 1,
            "context-end position was not returned");
  }
}

template <class T>
bool any_non_sentinel_nonzero(const std::vector<T>& values, std::size_t used,
                              T sentinel) {
  return std::any_of(
      values.begin(), values.begin() + static_cast<std::ptrdiff_t>(used),
      [sentinel](T value) { return value != T{0} && value != sentinel; });
}

void prepare_environment_material(Inputs& inputs) {
  inputs.position = 7;
  std::fill(inputs.x.begin(), inputs.x.end(), std::uint16_t{0x3F80u});
  std::fill(inputs.norm.begin(), inputs.norm.end(), std::uint16_t{0x3F80u});
  std::fill(inputs.k_norm.begin(), inputs.k_norm.end(),
            std::uint16_t{0x3F80u});
}

void environment_contract() {
  stage("eight representative MXCSR modes with sticky flags");
  constexpr std::array<unsigned, 8> kModes = {
      0x0000u, 0x2000u, 0x4000u, 0x6000u,
      0x8040u, 0x203Fu, 0x403Fu, 0xE03Fu};
  const fx::MxcsrRestore restore;
  const unsigned saved = _mm_getcsr();
  const unsigned base_mode = (saved & ~0xE07Fu) | 0x1F80u;

  Inputs base_ordinary_input;
  prepare_environment_material(base_ordinary_input);
  Arena base_ordinary(base_ordinary_input);
  base_ordinary.reset();
  Parts base_ordinary_parts =
      make_parts(base_ordinary_input, base_ordinary);
  with_csr(base_mode, [&] { invoke(base_ordinary_parts, false); });

  Inputs base_traced_input;
  prepare_environment_material(base_traced_input);
  Arena base_traced(base_traced_input);
  base_traced.reset();
  Parts base_traced_parts = make_parts(base_traced_input, base_traced);
  with_csr(base_mode, [&] { invoke(base_traced_parts, true); });
  require(base_ordinary.workspace_equal(base_traced) &&
              base_ordinary.output_equal(base_traced),
          "ordinary and traced baselines disagree");
  const auto meaningful_out =
      [](const std::vector<std::uint8_t>& values, std::size_t used) {
        return any_non_sentinel_nonzero(values, used, kFill8);
      };
  const auto meaningful_trace =
      [](const std::vector<std::uint16_t>& values, std::size_t used) {
        return any_non_sentinel_nonzero(values, used, kFill16);
      };
  require(meaningful_out(base_ordinary.out_main_packed,
                         fx::main_packed_size(base_ordinary.head_dim)) &&
              meaningful_out(base_ordinary.out_main_scales,
                             fx::main_scale_size(base_ordinary.head_dim)) &&
              meaningful_out(base_ordinary.out_index_packed,
                             fx::index_packed_size(base_ordinary.index_head_dim)) &&
              meaningful_out(base_ordinary.out_index_scales,
                             fx::index_scale_size(base_ordinary.index_head_dim)),
          "baseline formal rows are not all non-sentinel and nonzero");
  require(meaningful_out(base_traced.out_main_packed,
                         fx::main_packed_size(base_traced.head_dim)) &&
              meaningful_out(base_traced.out_main_scales,
                             fx::main_scale_size(base_traced.head_dim)) &&
              meaningful_out(base_traced.out_index_packed,
                             fx::index_packed_size(base_traced.index_head_dim)) &&
              meaningful_out(base_traced.out_index_scales,
                             fx::index_scale_size(base_traced.index_head_dim)),
          "traced baseline formal rows are not all non-sentinel and nonzero");
  require(meaningful_trace(base_traced.tr_latent, base_traced.head_dim) &&
              meaningful_trace(base_traced.tr_main_rotated,
                               base_traced.head_dim) &&
              meaningful_trace(base_traced.tr_index_projected,
                               base_traced.index_head_dim) &&
              meaningful_trace(base_traced.tr_index_normalized,
                               base_traced.index_head_dim) &&
              meaningful_trace(base_traced.tr_index_rotated,
                               base_traced.index_head_dim),
          "baseline observations are not all non-sentinel and nonzero");

  for (const unsigned mode : kModes) {
    const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | mode;
    std::cout << "P0057 environment: mxcsr=" << std::hex << setting
              << std::dec << '\n' << std::flush;

    for (const bool observed : {false, true}) {
      {
        Inputs inputs;
        prepare_environment_material(inputs);
        Arena arena(inputs);
        arena.reset();
        Parts parts = make_parts(inputs, arena);
        with_csr(setting, [&] { invoke(parts, observed); });
        const Arena& expected = observed ? base_traced : base_ordinary;
        require(arena.full_equal(expected),
                "success depends on the floating-point environment");
        require(arena.output_equal(expected) && arena.trace_equal(expected),
                "success formal rows or trace differ from the real baseline");
      }
      {
        Inputs inputs;
        Arena arena(inputs);
        arena.reset();
        Parts parts = make_parts(inputs, arena);
        parts.out.index_scales =
            parts.out.index_scales.first(index_scale_count(parts.shape) - 1);
        const Arena before = arena;
        with_csr(setting, [&] {
          rejects_invalid([&] { invoke(parts, observed); });
        });
        require(arena.full_equal(before),
                "parameter rejection changed storage under an environment mode");
      }
      {
        Inputs inputs;
        Arena arena(inputs);
        inputs.reset();
        arena.reset();
        prepare_main_scale_failure(inputs);
        const Inputs input_before = inputs;
        const Arena before = arena;
        Parts parts = make_parts(inputs, arena);
        with_csr(setting, [&] {
          rejects_invalid([&] { invoke(parts, observed); });
        });
        require(inputs.readonly_equal(input_before) &&
                    arena.output_equal(before) &&
                    arena.trace_equal(before) && arena.tails_intact(),
                "numeric failure changed protected storage under an environment mode");
        require(!arena.workspace_equal(before),
                "numeric failure did not evaluate the workspace under a mode");
      }
      {
        Inputs inputs;
        Arena arena(inputs);
        arena.reset();
        const Inputs input_before = inputs;
        const Arena before = arena;
        Parts parts = make_parts(inputs, arena);
        with_csr(setting, [&] {
          rejects_runtime([&] { invoke(parts, observed, 1); });
        });
        require(inputs.readonly_equal(input_before) &&
                    arena.output_equal(before) &&
                    arena.trace_equal(before) && arena.tails_intact(),
                "exhaustion changed protected storage under an environment mode");
        require(!arena.workspace_equal(before),
                "exhaustion did not evaluate the workspace under a mode");
      }
    }
  }
  require(_mm_getcsr() == saved, "environment suite changed MXCSR");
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
  } catch (const TestFailure&) {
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
  } catch (const TestFailure&) {
    array = true;
  }
  require(array, "array allocation positive control failed");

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
  } catch (const TestFailure&) {
    aligned = true;
  }
  require(aligned, "aligned allocation positive control failed");

  bool aligned_array = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t, std::align_val_t) =
          static_cast<void* (*)(std::size_t, std::align_val_t)>(
              &::operator new[]);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(
              &::operator delete[]);
      void* pointer = allocate(96, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const TestFailure&) {
    aligned_array = true;
  }
  require(aligned_array, "aligned array allocation positive control failed");
}

void* stack_probe(void* argument) {
  auto* result = static_cast<std::string*>(argument);
  try {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    invoke(parts, false);
    invoke(parts, true);
  } catch (const std::exception& error) {
    *result = error.what();
  }
  return nullptr;
}

void resource_contract() {
  stage("allocation freedom and a representative bounded stack");
  allocation_positive_controls();

  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    without_allocations([&] { invoke(parts, false); });
  }
  {
    Inputs inputs;
    Arena arena(inputs);
    arena.reset();
    Parts parts = make_parts(inputs, arena);
    without_allocations([&] { invoke(parts, true); });
  }

  // Representative small-stack probe; not a static automatic-storage proof.
  pthread_attr_t attributes;
  require(::pthread_attr_init(&attributes) == 0, "stack attributes failed");
  require(::pthread_attr_setstacksize(&attributes, 256 * 1024) == 0,
          "stack size failed");
  pthread_t thread;
  std::string error;
  const int created =
      ::pthread_create(&thread, &attributes, stack_probe, &error);
  require(::pthread_attr_destroy(&attributes) == 0,
          "stack attribute destroy failed");
  require(created == 0, "bounded-stack probe thread failed");
  require(::pthread_join(thread, nullptr) == 0,
          "bounded-stack probe join failed");
  require(error.empty(), "bounded-stack probe: " + error);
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
void operator delete(void* pointer, std::size_t) noexcept {
  free_storage(pointer);
}
void operator delete[](void* pointer, std::size_t) noexcept {
  free_storage(pointer);
}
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
  if (argc == 3 && std::string_view(argv[1]) == "--suite")
    suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite="))
    suite = std::string_view(argv[1]).substr(8);
  else {
    std::cerr << "ratio1_kv_contract: expected --suite "
                 "{contract|environment|certification}\n";
    return 2;
  }
  if (suite != "contract" && suite != "environment" &&
      suite != "certification") {
    std::cerr << "ratio1_kv_contract: unknown or empty suite\n";
    return 2;
  }
  try {
    if (suite == "contract") {
      success_contract();
      metadata_contract();
      preflight_contract();
      alias_contract();
      runtime_contract();
      range_contract();
      resource_contract();
    } else if (suite == "environment") {
      environment_contract();
    } else {
      certification_contract();
    }
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0057 ratio-1 KV " << suite << ": " << error.what() << '\n';
    return 1;
  }
  std::cout << "P0057 ratio-1 KV " << suite << " suite passed\n";
  return 0;
}
