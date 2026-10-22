// P0041 sparse-attention metadata, storage, failure, resource and environment tests.

#include "df/attn/sparse_attention.h"
#include "sparse_attention_detail.h"
#include "sparse_attention_math.h"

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
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

namespace {
namespace attn = df::attn;
namespace detail = df::attn::detail;

constexpr detail::Shape kShape{2, 4, 8, 130, 0x3F000000u};
constexpr std::size_t kPad = 3;
constexpr std::uint16_t kFill16 = 0xA55Au;
constexpr std::uint32_t kFill32 = 0xA55AA55Au;
std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

template <class Call>
void rejects(Call call) {
  try { call(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("expected std::invalid_argument");
}

template <class Call>
void exhausts(Call call) {
  try { call(); }
  catch (const std::overflow_error&) { throw; }
  catch (const std::runtime_error&) { return; }
  throw std::runtime_error("expected std::runtime_error");
}

template <class Call>
void without_allocations(Call call) {
  g_allocations.store(0, std::memory_order_relaxed);
  g_count_allocations.store(true, std::memory_order_relaxed);
  try { call(); }
  catch (...) { g_count_allocations.store(false, std::memory_order_relaxed); throw; }
  g_count_allocations.store(false, std::memory_order_relaxed);
  require(g_allocations.load(std::memory_order_relaxed) == 0,
          "successful sparse attention allocated storage");
}

struct Fixture {
  std::vector<std::uint16_t> q, kv, weight, output, trace_weight;
  std::vector<std::int32_t> indices;
  std::vector<std::uint32_t> sink, score, exponential, maximum, rescale;
  std::vector<std::uint32_t> block_sum, running_sum, numerator, normalized;
  std::vector<std::uint32_t> sink_exp, normalizer, trace_score, trace_exponential;
  std::vector<std::uint32_t> trace_maximum, trace_rescale, trace_block_sum;
  std::vector<std::uint32_t> trace_running_sum, trace_numerator, trace_normalized;
  std::vector<std::uint32_t> trace_sink_exp, trace_normalizer;

  Fixture(std::size_t slots = 66) {
    q = {0x3F80, 0x3F00, 0xBF80, 0x3E80, 0xBF80, 0x4000, 0x3F00, 0xBF00};
    kv = {0x3F80, 0x4000, 0x3F00, 0xBF80,
          0xBF80, 0x3F00, 0x4000, 0x3F80,
          0x4000, 0xBF00, 0xBF80, 0x3E80};
    indices.assign(slots, -1);
    if (slots) indices[0] = 0;
    if (slots > 1) indices[1] = 1;
    if (slots > 62) indices[62] = 2;
    if (slots > 63) indices[63] = 0;
    if (slots > 64) indices[64] = 1;
    if (slots > 65) indices[65] = 0;
    sink = {0, 0xBF800000u};
    const std::size_t slot_count = kShape.heads * slots;
    const std::size_t block_count = kShape.heads * ((slots + 63) / 64);
    const std::size_t channel_count = kShape.heads * kShape.head_dim;
    score.assign(slot_count + kPad, kFill32);
    exponential.assign(slot_count + kPad, kFill32);
    weight.assign(slot_count + kPad, kFill16);
    maximum.assign(block_count + kPad, kFill32);
    rescale.assign(block_count + kPad, kFill32);
    block_sum.assign(block_count + kPad, kFill32);
    running_sum.assign(block_count + kPad, kFill32);
    numerator.assign(channel_count + kPad, kFill32);
    normalized.assign(channel_count + kPad, kFill32);
    sink_exp.assign(kShape.heads + kPad, kFill32);
    normalizer.assign(kShape.heads + kPad, kFill32);
    output.assign(channel_count + kPad, kFill16);
    trace_score.assign(slot_count + kPad, kFill32);
    trace_exponential.assign(slot_count + kPad, kFill32);
    trace_weight.assign(slot_count + kPad, kFill16);
    trace_maximum.assign(block_count + kPad, kFill32);
    trace_rescale.assign(block_count + kPad, kFill32);
    trace_block_sum.assign(block_count + kPad, kFill32);
    trace_running_sum.assign(block_count + kPad, kFill32);
    trace_numerator.assign(channel_count + kPad, kFill32);
    trace_normalized.assign(channel_count + kPad, kFill32);
    trace_sink_exp.assign(kShape.heads + kPad, kFill32);
    trace_normalizer.assign(kShape.heads + kPad, kFill32);
  }

  attn::SparseAttentionWorkspace work() {
    return {.score_bits = score, .exp_bits = exponential, .weight_bf16 = weight,
            .max_bits = maximum, .rescale_bits = rescale,
            .block_sum_bits = block_sum, .running_sum_bits = running_sum,
            .numerator_bits = numerator, .normalized_bits = normalized,
            .sink_exp_bits = sink_exp, .normalizer_bits = normalizer};
  }
  detail::SparseAttentionTrace trace() {
    return {.score_bits = trace_score, .exp_bits = trace_exponential,
            .weight_bf16 = trace_weight, .max_bits = trace_maximum,
            .rescale_bits = trace_rescale, .block_sum_bits = trace_block_sum,
            .running_sum_bits = trace_running_sum, .numerator_bits = trace_numerator,
            .normalized_bits = trace_normalized, .sink_exp_bits = trace_sink_exp,
            .normalizer_bits = trace_normalizer};
  }

  bool readonly_equal(const Fixture& other) const {
    return q == other.q && kv == other.kv && indices == other.indices && sink == other.sink;
  }
  bool formal_equal(const Fixture& other) const {
    return output == other.output && trace_score == other.trace_score &&
           trace_exponential == other.trace_exponential && trace_weight == other.trace_weight &&
           trace_maximum == other.trace_maximum && trace_rescale == other.trace_rescale &&
           trace_block_sum == other.trace_block_sum &&
           trace_running_sum == other.trace_running_sum &&
           trace_numerator == other.trace_numerator && trace_normalized == other.trace_normalized &&
           trace_sink_exp == other.trace_sink_exp && trace_normalizer == other.trace_normalizer;
  }
  bool work_equal(const Fixture& other) const {
    return score == other.score && exponential == other.exponential && weight == other.weight &&
           maximum == other.maximum && rescale == other.rescale &&
           block_sum == other.block_sum && running_sum == other.running_sum &&
           numerator == other.numerator && normalized == other.normalized &&
           sink_exp == other.sink_exp && normalizer == other.normalizer;
  }
  bool trace_equal(const Fixture& other) const {
    return trace_score == other.trace_score && trace_exponential == other.trace_exponential &&
           trace_weight == other.trace_weight && trace_maximum == other.trace_maximum &&
           trace_rescale == other.trace_rescale && trace_block_sum == other.trace_block_sum &&
           trace_running_sum == other.trace_running_sum &&
           trace_numerator == other.trace_numerator &&
           trace_normalized == other.trace_normalized && trace_sink_exp == other.trace_sink_exp &&
           trace_normalizer == other.trace_normalizer;
  }
  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && formal_equal(other) && work_equal(other);
  }
  bool tails_intact() const {
    const auto tail = [](const auto& values, auto fill) {
      return std::all_of(values.end() - static_cast<std::ptrdiff_t>(kPad), values.end(),
                         [fill](auto value) { return value == fill; });
    };
    return tail(score, kFill32) && tail(exponential, kFill32) && tail(weight, kFill16) &&
           tail(maximum, kFill32) && tail(rescale, kFill32) && tail(block_sum, kFill32) &&
           tail(running_sum, kFill32) && tail(numerator, kFill32) &&
           tail(normalized, kFill32) && tail(sink_exp, kFill32) &&
           tail(normalizer, kFill32) && tail(output, kFill16) &&
           tail(trace_score, kFill32) && tail(trace_exponential, kFill32) &&
           tail(trace_weight, kFill16) && tail(trace_maximum, kFill32) &&
           tail(trace_rescale, kFill32) && tail(trace_block_sum, kFill32) &&
           tail(trace_running_sum, kFill32) && tail(trace_numerator, kFill32) &&
           tail(trace_normalized, kFill32) && tail(trace_sink_exp, kFill32) &&
           tail(trace_normalizer, kFill32);
  }
};

void call(Fixture& f, bool observed, unsigned precision = 12288) {
  auto work = f.work();
  if (observed) {
    auto trace = f.trace();
    detail::evaluate_sparse_attention(f.q, f.kv, 3, f.indices, f.sink, work, f.output,
                                      &trace, kShape, precision);
  } else {
    detail::evaluate_sparse_attention(f.q, f.kv, 3, f.indices, f.sink, work, f.output,
                                      nullptr, kShape, precision);
  }
}

void late_sink_failure_fixture(Fixture& f, bool overflow) {
  f.indices.assign(1, 0);
  std::fill(f.q.begin(), f.q.end(), 0);
  std::fill(f.kv.begin(), f.kv.end(), 0);
  f.sink = {0, overflow ? 0x42B20000u : 0x3F800000u};
}

void require_head_zero_completed(const Fixture& f) {
  require(f.normalized[0] == 0 && f.normalized[1] == 0 &&
              f.normalized[2] == 0 && f.normalized[3] == 0 &&
              f.sink_exp[0] == 0x3F800000u && f.normalizer[0] == 0x40000000u,
          "late failure did not finish head zero normalization");
}

template <class Mutate>
void atomic_rejection(std::string_view label, bool observed, Mutate mutate) {
  Fixture f;
  auto work = f.work();
  auto trace = f.trace();
  auto output = std::span<std::uint16_t>(f.output);
  auto q = std::span<const std::uint16_t>(f.q);
  auto kv = std::span<const std::uint16_t>(f.kv);
  auto indices = std::span<const std::int32_t>(f.indices);
  auto sink = std::span<const std::uint32_t>(f.sink);
  std::size_t rows = 3;
  detail::Shape shape = kShape;
  mutate(f, q, kv, rows, indices, sink, work, output, trace, shape);
  const Fixture before = f;
  try {
    rejects([&] {
      detail::evaluate_sparse_attention(q, kv, rows, indices, sink, work, output,
                                        observed ? &trace : nullptr, shape);
    });
  } catch (const std::exception& error) {
    throw std::runtime_error(std::string(label) + ": " + error.what());
  }
  require(f.full_equal(before), std::string(label) + " changed caller storage");
}

void metadata_shape_and_range_contract() {
  for (bool observed : {false, true}) {
    atomic_rejection("short q", observed, [](auto&, auto& q, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&) { q = q.first(q.size() - 1); });
    atomic_rejection("short kv", observed, [](auto&, auto&, auto& kv, auto&, auto&, auto&, auto&, auto&, auto&, auto&) { kv = kv.first(kv.size() - 1); });
    atomic_rejection("short sink", observed, [](auto&, auto&, auto&, auto&, auto&, auto& sink, auto&, auto&, auto&, auto&) { sink = sink.first(sink.size() - 1); });
    atomic_rejection("too many rows", observed, [](auto&, auto&, auto&, auto& rows, auto&, auto&, auto&, auto&, auto&, auto& shape) { rows = shape.kv_row_limit + 1; });
    atomic_rejection("too many slots", observed, [](auto& f, auto&, auto&, auto&, auto& indices, auto&, auto&, auto&, auto&, auto& shape) { f.indices.assign(shape.slot_limit + 1, -1); indices = f.indices; });
    atomic_rejection("bad index", observed, [](auto& f, auto&, auto&, auto& rows, auto& indices, auto&, auto&, auto&, auto&, auto&) { f.indices.back() = static_cast<std::int32_t>(rows); indices = f.indices; });
    atomic_rejection("bad q", observed, [](auto& f, auto& q, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&) { f.q.back() = 0x7F80u; q = f.q; });
    atomic_rejection("bad selected kv", observed, [](auto& f, auto&, auto& kv, auto&, auto&, auto&, auto&, auto&, auto&, auto&) { f.kv.back() = 0x7FC1u; kv = f.kv; });
    atomic_rejection("bad sink", observed, [](auto& f, auto&, auto&, auto&, auto&, auto& sink, auto&, auto&, auto&, auto&) { f.sink.back() = 0x7F800000u; sink = f.sink; });
    atomic_rejection("heads above model", observed, [](auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto& shape) { shape.heads = attn::kAttentionHeads + 1; });
    atomic_rejection("width above model", observed, [](auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto& shape) { shape.head_dim = attn::kAttentionHeadDim + 1; });
    atomic_rejection("row limit above model", observed, [](auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto& shape) { shape.kv_row_limit = attn::kAttentionKvRows + 1; });
    atomic_rejection("slot limit above model", observed, [](auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto& shape) { shape.slot_limit = attn::kAttentionSlots + 1; });
    atomic_rejection("nonfinite scale", observed, [](auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto& shape) { shape.scale_bits = 0x7F800000u; });
  }
  detail::check_sparse_attention_range(0x1000u, 0, sizeof(std::uint16_t));
  detail::check_sparse_attention_range(0x1000u, 8, sizeof(std::uint32_t));
  rejects([] { detail::check_sparse_attention_range(0x1000u, 1, 0); });
  rejects([] { detail::check_sparse_attention_range(0, std::numeric_limits<std::size_t>::max(), 4); });
  rejects([] { detail::check_sparse_attention_range(std::numeric_limits<std::uintptr_t>::max() - 1, 2, 2); });
}

void every_capacity_and_alias_is_prechecked() {
  using Mutator = void (*)(attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace&);
  constexpr std::array<Mutator, 22> shorteners = {
      +[](attn::SparseAttentionWorkspace& w, detail::SparseAttentionTrace&) { w.score_bits = w.score_bits.first(w.score_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace& w, detail::SparseAttentionTrace&) { w.exp_bits = w.exp_bits.first(w.exp_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace& w, detail::SparseAttentionTrace&) { w.weight_bf16 = w.weight_bf16.first(w.weight_bf16.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace& w, detail::SparseAttentionTrace&) { w.max_bits = w.max_bits.first(w.max_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace& w, detail::SparseAttentionTrace&) { w.rescale_bits = w.rescale_bits.first(w.rescale_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace& w, detail::SparseAttentionTrace&) { w.block_sum_bits = w.block_sum_bits.first(w.block_sum_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace& w, detail::SparseAttentionTrace&) { w.running_sum_bits = w.running_sum_bits.first(w.running_sum_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace& w, detail::SparseAttentionTrace&) { w.numerator_bits = w.numerator_bits.first(w.numerator_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace& w, detail::SparseAttentionTrace&) { w.normalized_bits = w.normalized_bits.first(w.normalized_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace& w, detail::SparseAttentionTrace&) { w.sink_exp_bits = w.sink_exp_bits.first(w.sink_exp_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace& w, detail::SparseAttentionTrace&) { w.normalizer_bits = w.normalizer_bits.first(w.normalizer_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace& t) { t.score_bits = t.score_bits.first(t.score_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace& t) { t.exp_bits = t.exp_bits.first(t.exp_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace& t) { t.weight_bf16 = t.weight_bf16.first(t.weight_bf16.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace& t) { t.max_bits = t.max_bits.first(t.max_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace& t) { t.rescale_bits = t.rescale_bits.first(t.rescale_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace& t) { t.block_sum_bits = t.block_sum_bits.first(t.block_sum_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace& t) { t.running_sum_bits = t.running_sum_bits.first(t.running_sum_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace& t) { t.numerator_bits = t.numerator_bits.first(t.numerator_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace& t) { t.normalized_bits = t.normalized_bits.first(t.normalized_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace& t) { t.sink_exp_bits = t.sink_exp_bits.first(t.sink_exp_bits.size() - kPad - 1); },
      +[](attn::SparseAttentionWorkspace&, detail::SparseAttentionTrace& t) { t.normalizer_bits = t.normalizer_bits.first(t.normalizer_bits.size() - kPad - 1); },
  };
  for (std::size_t i = 0; i < shorteners.size(); ++i) {
    const std::array observed_modes = i < 11 ? std::array{false, true}
                                             : std::array{true, true};
    for (const bool observed : observed_modes) {
      Fixture f;
      auto work = f.work(); auto trace = f.trace();
      shorteners[i](work, trace);
      const Fixture before = f;
      rejects([&] { detail::evaluate_sparse_attention(f.q, f.kv, 3, f.indices, f.sink, work,
                                                      f.output, observed ? &trace : nullptr, kShape); });
      require(f.full_equal(before), "short workspace/trace field changed storage");
      if (i >= 11) break;
    }
  }
  for (bool observed : {false, true}) {
    atomic_rejection("short output", observed, [](auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto& output, auto&, auto&) { output = output.first(kShape.heads * kShape.head_dim - 1); });
    atomic_rejection("workspace pair alias", observed, [](auto&, auto&, auto&, auto&, auto&, auto&, auto& work, auto&, auto&, auto&) { work.exp_bits = work.score_bits; });
    atomic_rejection("workspace input alias", observed, [](auto&, auto& q, auto&, auto&, auto&, auto&, auto& work, auto&, auto&, auto&) { q = {reinterpret_cast<const std::uint16_t*>(work.score_bits.data()), kShape.heads * kShape.head_dim}; });
    atomic_rejection("workspace output alias", observed, [](auto&, auto&, auto&, auto&, auto&, auto&, auto& work, auto& output, auto&, auto&) { output = {reinterpret_cast<std::uint16_t*>(work.score_bits.data()), kShape.heads * kShape.head_dim}; });
    atomic_rejection("weight output alias", observed, [](auto&, auto&, auto&, auto&, auto&, auto&, auto& work, auto& output, auto&, auto&) { output = work.weight_bf16.first(kShape.heads * kShape.head_dim); });
    atomic_rejection("unselected kv output alias", observed, [](auto& f, auto&, auto& kv, auto&, auto& indices, auto&, auto&, auto& output, auto&, auto&) { f.kv.resize(16, 0); f.indices.assign(66, -1); f.indices[0] = 0; f.indices[1] = 1; kv = std::span<const std::uint16_t>(f.kv).first(12); indices = f.indices; output = {f.kv.data() + 8, kShape.heads * kShape.head_dim}; });
  }
  atomic_rejection("trace pair alias", true, [](auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto& trace, auto&) { trace.exp_bits = trace.score_bits; });
  atomic_rejection("workspace trace alias", true, [](auto&, auto&, auto&, auto&, auto&, auto&, auto& work, auto&, auto& trace, auto&) { trace.score_bits = work.score_bits; });
  atomic_rejection("trace output alias", true, [](auto&, auto&, auto&, auto&, auto&, auto&, auto&, auto& output, auto& trace, auto&) { output = trace.weight_bf16.first(kShape.heads * kShape.head_dim); });
}

void unselected_kv_is_not_read_and_prechecks_finish_first() {
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0 && page % static_cast<long>(sizeof(std::uint16_t) * kShape.head_dim) == 0,
          "unexpected page size");
  void* memory = ::mmap(nullptr, static_cast<std::size_t>(page) * 2, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(memory != MAP_FAILED, "mmap failed");
  try {
    auto* values = static_cast<std::uint16_t*>(memory);
    std::fill_n(values, static_cast<std::size_t>(page) / sizeof(*values), std::uint16_t{0});
    require(::mprotect(static_cast<std::byte*>(memory) + page, static_cast<std::size_t>(page),
                       PROT_NONE) == 0, "mprotect failed");
    const std::size_t rows = static_cast<std::size_t>(page) /
                             (sizeof(std::uint16_t) * kShape.head_dim) + 1;
    const std::span<const std::uint16_t> kv(values, rows * kShape.head_dim);
    Fixture success(1);
    success.indices[0] = 0;
    detail::evaluate_sparse_attention(success.q, kv, rows, success.indices, success.sink,
                                      success.work(), success.output, nullptr,
                                      {kShape.heads, kShape.head_dim, rows, 1, kShape.scale_bits});
    require(success.tails_intact(), "sparse KV success changed a tail");

    Fixture invalid(1);
    invalid.indices[0] = static_cast<std::int32_t>(rows - 1);
    invalid.sink.back() = 0x7F800000u;
    const Fixture before = invalid;
    rejects([&] {
      detail::evaluate_sparse_attention(invalid.q, kv, rows, invalid.indices, invalid.sink,
                                        invalid.work(), invalid.output, nullptr,
                                        {kShape.heads, kShape.head_dim, rows, 1, kShape.scale_bits});
    });
    require(invalid.full_equal(before), "late precheck changed storage");
    ::mprotect(static_cast<std::byte*>(memory) + page, static_cast<std::size_t>(page),
               PROT_READ | PROT_WRITE);
    ::munmap(memory, static_cast<std::size_t>(page) * 2);
  } catch (...) {
    ::mprotect(static_cast<std::byte*>(memory) + page, static_cast<std::size_t>(page),
               PROT_READ | PROT_WRITE);
    ::munmap(memory, static_cast<std::size_t>(page) * 2);
    throw;
  }
}

void success_failure_resource_and_descriptor_contract() {
  for (bool observed : {false, true}) {
    Fixture f;
    auto work = f.work(); auto trace = f.trace();
    const auto work_snapshot = work; const auto trace_snapshot = trace;
    without_allocations([&] {
      detail::evaluate_sparse_attention(f.q, f.kv, 3, f.indices, f.sink, work, f.output,
                                        observed ? &trace : nullptr, kShape);
    });
    require(std::memcmp(&work, &work_snapshot, sizeof(work)) == 0,
            "workspace descriptor was rewritten");
    require(std::memcmp(&trace, &trace_snapshot, sizeof(trace)) == 0,
            "trace descriptor was rewritten");
    require(f.tails_intact(), "successful call changed a tail");

    Fixture invalid;
    invalid.indices.back() = 3;
    const Fixture invalid_before = invalid;
    rejects([&] { call(invalid, observed); });
    require(invalid.full_equal(invalid_before), "precheck rejection changed storage");

    Fixture runtime(1);
    late_sink_failure_fixture(runtime, true);
    const Fixture runtime_before = runtime;
    rejects([&] { call(runtime, observed); });
    require(runtime.readonly_equal(runtime_before) && runtime.formal_equal(runtime_before),
            "numeric failure changed protected storage");
    require_head_zero_completed(runtime);
    require(runtime.tails_intact(), "numeric failure changed a tail");

    Fixture budget(1);
    late_sink_failure_fixture(budget, false);
    const Fixture budget_before = budget;
    exhausts([&] { call(budget, observed, 0); });
    require(budget.readonly_equal(budget_before) && budget.formal_equal(budget_before),
            "certification exhaustion changed protected storage");
    require_head_zero_completed(budget);
  }
  for (bool aligned : {false, true}) {
    bool detected = false;
    try {
      without_allocations([&] {
        if (aligned) {
          void* (*volatile allocate)(std::size_t, std::align_val_t) = &::operator new;
          void (*volatile release)(void*, std::align_val_t) noexcept = &::operator delete;
          void* pointer = allocate(16, std::align_val_t{64}); release(pointer, std::align_val_t{64});
        } else {
          void* (*volatile allocate)(std::size_t) = &::operator new;
          void (*volatile release)(void*) noexcept = &::operator delete;
          void* pointer = allocate(16); release(pointer);
        }
      });
    } catch (const std::runtime_error&) { detected = true; }
    require(detected, "allocation positive control failed");
  }
}

void environment_contract() {
  constexpr std::array<unsigned, 8> modes = {
      0u, 0x2000u, 0x4000u, 0x6000u, 0x8000u, 0x0040u, 0x8040u, 0xA040u};
  const unsigned saved = _mm_getcsr();
  struct Restore { unsigned value; ~Restore() { _mm_setcsr(value); } } restore{saved};
  Fixture baseline(1);
  std::fill(baseline.q.begin(), baseline.q.end(), std::uint16_t{0});
  std::fill(baseline.kv.begin(), baseline.kv.end(), std::uint16_t{0});
  baseline.kv[0] = 0x0002u;
  baseline.kv[1] = 0x8002u;
  baseline.sink = {0, 0};
  _mm_setcsr((saved & ~0xE07Fu) | 0x1F80u);
  call(baseline, true);
  for (std::size_t head = 0; head < kShape.heads; ++head) {
    const std::size_t offset = head * kShape.head_dim;
    require(baseline.numerator[offset] == 0x00020000u &&
                baseline.normalized[offset] == 0x00010000u &&
                baseline.output[offset] == 0x0001u,
            "positive gradual-underflow result is missing");
    require(baseline.numerator[offset + 1] == 0x80020000u &&
                baseline.normalized[offset + 1] == 0x80010000u &&
                baseline.output[offset + 1] == 0x8001u,
            "negative gradual-underflow result is missing");
  }
  for (unsigned mode : modes) {
    for (unsigned sticky : {0u, 0x3Fu}) {
      const unsigned setting = (saved & ~0xE07Fu) | 0x1F80u | mode | sticky;
      for (bool observed : {false, true}) {
        Fixture success(1);
        success.q = baseline.q;
        success.kv = baseline.kv;
        success.sink = baseline.sink;
        _mm_setcsr(setting); call(success, observed);
        require(_mm_getcsr() == setting, "success changed MXCSR");
        require(success.output == baseline.output && success.work_equal(baseline),
                "workspace or output depends on MXCSR");
        if (observed) {
          require(success.trace_equal(baseline), "trace depends on MXCSR");
        }
        Fixture invalid;
        invalid.indices.back() = 3;
        const Fixture invalid_before = invalid;
        _mm_setcsr(setting); rejects([&] { call(invalid, observed); });
        require(_mm_getcsr() == setting && invalid.full_equal(invalid_before),
                "rejection changed MXCSR or storage");
        Fixture runtime(1);
        late_sink_failure_fixture(runtime, true);
        const Fixture runtime_before = runtime;
        _mm_setcsr(setting); rejects([&] { call(runtime, observed); });
        require(_mm_getcsr() == setting && runtime.readonly_equal(runtime_before) &&
                    runtime.formal_equal(runtime_before),
                "numeric failure changed MXCSR or protected storage");
        require_head_zero_completed(runtime);
        Fixture budget(1);
        late_sink_failure_fixture(budget, false);
        const Fixture budget_before = budget;
        _mm_setcsr(setting); exhausts([&] { call(budget, observed, 0); });
        require(_mm_getcsr() == setting && budget.readonly_equal(budget_before) &&
                    budget.formal_equal(budget_before),
                "exhaustion changed MXCSR or protected storage");
        require_head_zero_completed(budget);
      }
    }
  }
}

void run_contract() {
  metadata_shape_and_range_contract();
  every_capacity_and_alias_is_prechecked();
  unselected_kv_is_not_read_and_prechecks_finish_first();
  success_failure_resource_and_descriptor_contract();
}

}  // namespace

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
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
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  void* pointer = nullptr;
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), size == 0 ? 1 : size) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) { return ::operator new(size, alignment); }
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }

int main(int argc, char** argv) {
  std::string_view suite;
  if (argc == 3 && std::string_view(argv[1]) == "--suite") suite = argv[2];
  else if (argc == 2 && std::string_view(argv[1]).starts_with("--suite="))
    suite = std::string_view(argv[1]).substr(8);
  else {
    std::cerr << "usage: sparse_attention_contract --suite {contract|environment|all}\n";
    return 2;
  }
  try {
    if (suite == "contract") run_contract();
    else if (suite == "environment") environment_contract();
    else if (suite == "all") { run_contract(); environment_contract(); }
    else { std::cerr << "unknown suite\n"; return 2; }
    std::cout << "P0041 production sparse-attention " << suite << " suite passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0041 production sparse-attention " << suite << ": " << error.what() << '\n';
    return 1;
  }
}
