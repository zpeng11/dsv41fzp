#include "df/quant/expert.h"

#include "df/quant/act_quant.h"
#include "df/quant/compute.h"
#include "df/quant/swiglu.h"
#include "detail.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <pthread.h>
#include <stdexcept>

namespace df::quant {
namespace {

constexpr std::size_t kGroup = 32;
constexpr std::uint32_t kFp32Magnitude = 0x7FFFFFFFu;
constexpr std::uint32_t kFp32Inf = 0x7F800000u;

std::size_t checked_bytes(std::size_t count, std::size_t width) {
  if (count > std::numeric_limits<std::size_t>::max() / width) {
    throw std::invalid_argument("expert element or byte count overflows size_t");
  }
  return count * width;
}

std::size_t checked_product(std::size_t left, std::size_t right) {
  if (left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument("expert element or byte count overflows size_t");
  }
  return left * right;
}

void check_capacity(std::span<const std::uint16_t> input, ExpertMatrix w1, ExpertMatrix w2,
                    ExpertMatrix w3, ExpertWorkspace work, std::span<std::uint16_t> out,
                    const detail::SwigluTrace* trace, const detail::ExpertCounts& counts) {
  const std::size_t d = input.size();
  const std::size_t h = w1.n;
  if (w1.w_packed.size() != counts.w1_weight_bytes ||
      w1.scale_b.size() != counts.w1_scale_bytes ||
      w2.w_packed.size() != counts.w2_weight_bytes ||
      w2.scale_b.size() != counts.w2_scale_bytes ||
      w3.w_packed.size() != counts.w3_weight_bytes ||
      w3.scale_b.size() != counts.w3_scale_bytes) {
    throw std::invalid_argument("expert matrix payload lengths do not match their shapes");
  }
  if (work.input_codes.size() < d || work.input_scales.size() < counts.input_groups ||
      work.gate.size() < h || work.up.size() < h || work.hidden.size() < h ||
      work.hidden_codes.size() < h || work.hidden_scales.size() < counts.hidden_groups ||
      out.size() < w2.n) {
    throw std::invalid_argument("expert workspace or output capacity is smaller than the result");
  }
  if (trace != nullptr &&
      (trace->gate_bits.size() != h || trace->up_bits.size() != h ||
       trace->silu_bits.size() != h || trace->gated_bits.size() != h ||
       trace->weighted_bits.size() != h)) {
    throw std::invalid_argument("expert trace spans do not match H");
  }
}

void check_storage(std::span<const std::uint16_t> input, ExpertMatrix w1, ExpertMatrix w2,
                   ExpertMatrix w3, ExpertWorkspace work, std::span<std::uint16_t> out,
                   const detail::SwigluTrace* trace, const detail::ExpertCounts& counts) {
  const std::size_t d = input.size();
  const std::size_t h = w1.n;
  const std::array reads{std::as_bytes(input), std::as_bytes(w1.w_packed),
                         std::as_bytes(w1.scale_b), std::as_bytes(w2.w_packed),
                         std::as_bytes(w2.scale_b), std::as_bytes(w3.w_packed),
                         std::as_bytes(w3.scale_b)};
  std::array<std::span<std::byte>, 12> writes{};
  writes[0] = std::as_writable_bytes(work.input_codes.first(d));
  writes[1] = std::as_writable_bytes(work.input_scales.first(counts.input_groups));
  writes[2] = std::as_writable_bytes(work.gate.first(h));
  writes[3] = std::as_writable_bytes(work.up.first(h));
  writes[4] = std::as_writable_bytes(work.hidden.first(h));
  writes[5] = std::as_writable_bytes(work.hidden_codes.first(h));
  writes[6] = std::as_writable_bytes(work.hidden_scales.first(counts.hidden_groups));
  if (trace != nullptr) {
    writes[7] = std::as_writable_bytes(trace->gate_bits);
    writes[8] = std::as_writable_bytes(trace->up_bits);
    writes[9] = std::as_writable_bytes(trace->silu_bits);
    writes[10] = std::as_writable_bytes(trace->gated_bits);
    writes[11] = std::as_writable_bytes(trace->weighted_bits);
  }
  detail::check_expert_storage(reads, writes, std::as_writable_bytes(out),
                               checked_bytes(w2.n, sizeof(std::uint16_t)));
}

void check_contents(std::span<const std::uint16_t> input, ExpertMatrix w1, ExpertMatrix w2,
                    ExpertMatrix w3, bool weighted, std::uint32_t route_weight_bits,
                    bool parameters_bound) {
  if (weighted && (route_weight_bits & kFp32Magnitude) >= kFp32Inf) {
    throw std::invalid_argument("route weight must be finite FP32");
  }
  for (const std::uint16_t code : input) {
    if ((code & 0x7F80u) == 0x7F80u) {
      throw std::invalid_argument("nonfinite BF16 expert input is not accepted");
    }
  }
  if (parameters_bound) {
    return;
  }
  for (const auto scales : {w1.scale_b, w2.scale_b, w3.scale_b}) {
    for (const std::uint8_t code : scales) {
      if (code == 0xFFu) {
        throw std::invalid_argument("NaN expert weight scale codes are not accepted");
      }
    }
  }
}

// Shape and capacity preconditions already established at construction; only the
// effective counts are derived.
detail::ExpertCounts bound_counts(std::span<const std::uint16_t> input, ExpertMatrix w1,
                                  ExpertMatrix w2, ExpertMatrix w3) noexcept {
  const std::size_t d = input.size();
  const std::size_t h = w1.n;
  assert(d != 0 && d % kGroup == 0 && h != 0 && h % kGroup == 0);
  assert(w1.k == d && w2.n == d && w2.k == h && w3.n == h && w3.k == d);
  return {d / kGroup,
          h / kGroup,
          w1.n * (w1.k / 2),
          w1.n * (w1.k / kGroup),
          w2.n * (w2.k / 2),
          w2.n * (w2.k / kGroup),
          w3.n * (w3.k / 2),
          w3.n * (w3.k / kGroup)};
}

constexpr std::size_t kMaxRowWorkers = 256;

std::size_t row_workers(std::size_t rows) noexcept {
  const char* enabled = std::getenv("DF_EXPERT_ROW_PARALLEL");
  if (enabled == nullptr || std::strcmp(enabled, "1") != 0) {
    return 1;
  }
  std::size_t workers = 2;
  if (const char* value = std::getenv("DF_EXPERT_ROW_WORKERS")) {
    const char* end = value + std::strlen(value);
    const auto parsed = std::from_chars(value, end, workers);
    if (parsed.ec != std::errc{} || parsed.ptr != end || workers == 0 ||
        workers > kMaxRowWorkers) {
      return 1;
    }
  }
  return std::min(rows, workers);
}

// Disjoint contiguous row ranges share the caller's read-only projection inputs.
// Unstarted ranges run on the caller when the OS cannot create another worker.
template <class Row>
[[gnu::noinline]] void parallel_rows(std::size_t rows, std::size_t workers, const Row& row) {
  struct Slice {
    const Row* row{};
    std::size_t begin{};
    std::size_t end{};
    std::exception_ptr failure;
  };
  const auto run = +[](void* opaque) -> void* {
    auto& slice = *static_cast<Slice*>(opaque);
    try {
      for (std::size_t i = slice.begin; i < slice.end; ++i) {
        (*slice.row)(i);
      }
    } catch (...) {
      slice.failure = std::current_exception();
    }
    return nullptr;
  };
  std::array<Slice, kMaxRowWorkers> slices{};
  std::array<pthread_t, kMaxRowWorkers - 1> threads{};
  std::size_t begin = 0;
  for (std::size_t i = 0; i < workers; ++i) {
    const std::size_t count = rows / workers + (i < rows % workers ? 1 : 0);
    slices[i] = {&row, begin, begin + count, {}};
    begin += count;
  }
  std::size_t started = 0;
  pthread_attr_t attributes;
  if (pthread_attr_init(&attributes) == 0) {
    for (; started + 1 < workers; ++started) {
      if (pthread_create(&threads[started], &attributes, run, &slices[started]) != 0) {
        break;
      }
    }
    const int result = pthread_attr_destroy(&attributes);
    assert(result == 0);
    (void)result;
  }
  for (std::size_t i = started; i < workers; ++i) {
    run(&slices[i]);
  }
  for (std::size_t i = 0; i < started; ++i) {
    const int result = pthread_join(threads[i], nullptr);
    assert(result == 0);
    (void)result;
  }
  for (std::size_t i = 0; i < workers; ++i) {
    if (slices[i].failure) {
      std::rethrow_exception(slices[i].failure);
    }
  }
}

template <class Row>
void project_rows(std::size_t rows, const Row& row) {
  const std::size_t workers = row_workers(rows);
  if (workers > 1) {
    parallel_rows(rows, workers, row);
  } else {
    for (std::size_t i = 0; i < rows; ++i) {
      row(i);
    }
  }
}

void linear(std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales,
            ExpertMatrix matrix, std::span<std::uint16_t> out) {
  const std::size_t weight_stride = matrix.k / 2;
  const std::size_t scale_stride = matrix.k / kGroup;
  project_rows(matrix.n, [&](std::size_t row) {
    expert_grouped_dot(codes, matrix.w_packed.subspan(row * weight_stride, weight_stride), scales,
                       matrix.scale_b.subspan(row * scale_stride, scale_stride),
                       out.subspan(row, 1));
  });
}

// Construction-bound projection: the same row core without the fixed-payload rescans
// of the public dot entry.
void linear_core(std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales,
                 ExpertMatrix matrix, std::span<std::uint16_t> out) noexcept {
  const std::size_t weight_stride = matrix.k / 2;
  const std::size_t scale_stride = matrix.k / kGroup;
  project_rows(matrix.n, [&](std::size_t row) {
    const std::uint32_t bits = detail::expert_grouped_dot_core(
        codes, matrix.w_packed.subspan(row * weight_stride, weight_stride), scales,
        matrix.scale_b.subspan(row * scale_stride, scale_stride));
    out[row] = detail::bf16_rne(bits);
  });
}

void evaluate(std::span<const std::uint16_t> input, ExpertMatrix w1, ExpertMatrix w2,
              ExpertMatrix w3, bool weighted, std::uint32_t route_weight_bits,
              ExpertWorkspace work, std::span<std::uint16_t> out,
              const detail::SwigluTrace* trace, bool parameters_bound) {
  const detail::ExpertCounts counts =
      parameters_bound
          ? bound_counts(input, w1, w2, w3)
          : (trace == nullptr ? detail::validate_expert_parameters(input, w1, w2, w3, work, out)
                              : detail::check_expert_counts(input.size(), w1.n, w1.k, w2.n,
                                                            w2.k, w3.n, w3.k, out.size(), true));
  if (!parameters_bound) {
    if (trace != nullptr) {
      check_capacity(input, w1, w2, w3, work, out, trace, counts);
    }
    check_storage(input, w1, w2, w3, work, out, trace, counts);
  } else {
    assert(work.input_codes.size() >= input.size() &&
           work.input_scales.size() >= counts.input_groups && work.gate.size() >= w1.n &&
           work.up.size() >= w1.n && work.hidden.size() >= w1.n &&
           work.hidden_codes.size() >= w1.n &&
           work.hidden_scales.size() >= counts.hidden_groups && out.size() >= w2.n);
  }
  check_contents(input, w1, w2, w3, weighted, route_weight_bits, parameters_bound);

  const auto input_codes = work.input_codes.first(input.size());
  const auto input_scales = work.input_scales.first(counts.input_groups);
  const auto gate = work.gate.first(w1.n);
  const auto up = work.up.first(w1.n);
  const auto hidden = work.hidden.first(w1.n);
  const auto hidden_codes = work.hidden_codes.first(w1.n);
  const auto hidden_scales = work.hidden_scales.first(counts.hidden_groups);
  const auto project = [parameters_bound](std::span<const std::uint8_t> codes,
                                          std::span<const std::uint8_t> scales,
                                          ExpertMatrix matrix, std::span<std::uint16_t> target) {
    if (parameters_bound) {
      linear_core(codes, scales, matrix, target);
    } else {
      linear(codes, scales, matrix, target);
    }
  };
  act_quant(input, input_codes, input_scales);
  project(input_codes, input_scales, w1, gate);
  project(input_codes, input_scales, w3, up);
  if (trace == nullptr) {
    if (weighted) {
      swiglu(gate, up, route_weight_bits, hidden);
    } else {
      swiglu(gate, up, hidden);
    }
  } else if (weighted) {
    detail::trace_swiglu(gate, up, route_weight_bits, hidden, *trace);
  } else {
    detail::trace_swiglu(gate, up, hidden, *trace);
  }
  act_quant(hidden, hidden_codes, hidden_scales);
  project(hidden_codes, hidden_scales, w2, out.first(w2.n));
}

}  // namespace

namespace detail {

ExpertCounts check_expert_counts(std::size_t input_count, std::size_t w1_n, std::size_t w1_k,
                                 std::size_t w2_n, std::size_t w2_k, std::size_t w3_n,
                                 std::size_t w3_k, std::size_t out_count, bool traced) {
  if (input_count == 0 || w1_n == 0 || w1_k == 0 || w2_n == 0 || w2_k == 0 || w3_n == 0 ||
      w3_k == 0 || input_count % kGroup != 0 || w1_n % kGroup != 0 ||
      w1_k % kGroup != 0 || w2_n % kGroup != 0 || w2_k % kGroup != 0 ||
      w3_n % kGroup != 0 || w3_k % kGroup != 0) {
    throw std::invalid_argument("expert dimensions must be positive multiples of 32");
  }
  if (w1_k != input_count || w3_n != w1_n || w3_k != input_count || w2_n != input_count ||
      w2_k != w1_n) {
    throw std::invalid_argument("expected W1/W3 H-by-D and W2 D-by-H");
  }

  const ExpertCounts counts{input_count / kGroup,
                            w1_n / kGroup,
                            checked_product(w1_n, w1_k / 2),
                            checked_product(w1_n, w1_k / kGroup),
                            checked_product(w2_n, w2_k / 2),
                            checked_product(w2_n, w2_k / kGroup),
                            checked_product(w3_n, w3_k / 2),
                            checked_product(w3_n, w3_k / kGroup)};
  checked_bytes(input_count, sizeof(std::uint16_t));
  checked_bytes(w1_n, sizeof(std::uint16_t));
  checked_bytes(out_count, sizeof(std::uint16_t));
  checked_bytes(input_count, sizeof(std::uint8_t));
  checked_bytes(counts.input_groups, sizeof(std::uint8_t));
  checked_bytes(w1_n, sizeof(std::uint8_t));
  checked_bytes(counts.hidden_groups, sizeof(std::uint8_t));
  if (traced) {
    checked_bytes(w1_n, sizeof(std::uint32_t));
  }
  return counts;
}

void check_expert_storage(std::span<const std::span<const std::byte>> reads,
                          std::span<const std::span<std::byte>> scratch_writes,
                          std::span<std::byte> out, std::size_t out_write_bytes) {
  if (out_write_bytes > out.size()) {
    throw std::invalid_argument("expert output capacity is smaller than the result");
  }
  for (std::size_t i = 0; i < scratch_writes.size(); ++i) {
    for (const auto read : reads) {
      require_disjoint(read, read.size(), scratch_writes[i], scratch_writes[i].size());
    }
    for (std::size_t j = 0; j < i; ++j) {
      require_disjoint(scratch_writes[j], scratch_writes[j].size(), scratch_writes[i],
                       scratch_writes[i].size());
    }
    require_disjoint(out, out.size(), scratch_writes[i], scratch_writes[i].size());
  }
  const auto out_write = out.first(out_write_bytes);
  for (const auto read : reads) {
    require_disjoint(read, read.size(), out_write, out_write.size());
  }
}

ExpertCounts validate_expert_parameters(std::span<const std::uint16_t> input, ExpertMatrix w1,
                                        ExpertMatrix w2, ExpertMatrix w3,
                                        ExpertWorkspace work, std::span<std::uint16_t> out) {
  const ExpertCounts counts =
      check_expert_counts(input.size(), w1.n, w1.k, w2.n, w2.k, w3.n, w3.k, out.size(), false);
  check_capacity(input, w1, w2, w3, work, out, nullptr, counts);
  return counts;
}

void validate_expert_contents(std::span<const std::uint16_t> input, ExpertMatrix w1,
                              ExpertMatrix w2, ExpertMatrix w3, bool weighted,
                              std::uint32_t route_weight_bits) {
  check_contents(input, w1, w2, w3, weighted, route_weight_bits, false);
}

void trace_expert(std::span<const std::uint16_t> input, ExpertMatrix w1, ExpertMatrix w2,
                  ExpertMatrix w3, ExpertWorkspace work, std::span<std::uint16_t> out,
                  const SwigluTrace& trace) {
  const SwigluTrace snapshot = trace;
  evaluate(input, w1, w2, w3, false, 0, work, out, &snapshot, false);
}

void trace_expert(std::span<const std::uint16_t> input, ExpertMatrix w1, ExpertMatrix w2,
                  ExpertMatrix w3, std::uint32_t route_weight_bits, ExpertWorkspace work,
                  std::span<std::uint16_t> out, const SwigluTrace& trace) {
  const SwigluTrace snapshot = trace;
  evaluate(input, w1, w2, w3, true, route_weight_bits, work, out, &snapshot, false);
}

void run_expert(std::span<const std::uint16_t> input, ExpertMatrix w1, ExpertMatrix w2,
                ExpertMatrix w3, std::uint32_t route_weight_bits, ExpertWorkspace work,
                std::span<std::uint16_t> out) {
  evaluate(input, w1, w2, w3, true, route_weight_bits, work, out, nullptr, true);
}

}  // namespace detail

void expert(std::span<const std::uint16_t> input, ExpertMatrix w1, ExpertMatrix w2,
            ExpertMatrix w3, ExpertWorkspace work, std::span<std::uint16_t> out) {
  evaluate(input, w1, w2, w3, false, 0, work, out, nullptr, false);
}

void expert(std::span<const std::uint16_t> input, ExpertMatrix w1, ExpertMatrix w2,
            ExpertMatrix w3, std::uint32_t route_weight_bits, ExpertWorkspace work,
            std::span<std::uint16_t> out) {
  evaluate(input, w1, w2, w3, true, route_weight_bits, work, out, nullptr, false);
}

}  // namespace df::quant
