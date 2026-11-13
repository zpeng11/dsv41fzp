// P0041 production sparse-attention executor. Test protocol only.
// --mxcsr=<mode> and --status=<hex flags> set the floating-point environment for
// every request; a request that changes MXCSR exits non-zero.

#include "df/attn/sparse_attention.h"
#include "sparse_attention_detail.h"
#include "sparse_attention_math.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {
namespace attn = df::attn;
namespace detail = df::attn::detail;

constexpr std::string_view kVersion = "sparse-attention-v1";
constexpr std::size_t kPad = 3;
constexpr std::uint16_t kFill16 = 0xA55Au;
constexpr std::uint32_t kFill32 = 0xA55AA55Au;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "sparse_attention_exec: " << message << '\n';
  std::exit(2);
}

std::vector<std::string_view> split(std::string_view line) {
  std::vector<std::string_view> fields;
  while (!line.empty()) {
    while (!line.empty() && line.front() == ' ') line.remove_prefix(1);
    if (line.empty()) break;
    const auto end = line.find(' ');
    fields.push_back(line.substr(0, end));
    if (end == std::string_view::npos) break;
    line.remove_prefix(end + 1);
  }
  return fields;
}

std::uint64_t number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() || end != text.data() + text.size())
    die("malformed number");
  return value;
}

unsigned narrow_unsigned(std::uint64_t value) {
  if (value > std::numeric_limits<unsigned>::max()) die("number exceeds unsigned");
  return static_cast<unsigned>(value);
}

std::uint32_t narrow_u32(std::uint64_t value) {
  if (value > std::numeric_limits<std::uint32_t>::max()) die("number exceeds uint32");
  return static_cast<std::uint32_t>(value);
}

enum class Operation { kEvaluate, kExp, kBounds, kConstants };

struct Request {
  Operation operation{};
  std::string profile;
  bool trace = false;
  std::string variant = "correct";
  std::uint32_t bits = 0;
  unsigned precision = 12288;
};

Request parse(std::string_view line) {
  const auto fields = split(line);
  if (fields.size() < 2 || fields.front() != kVersion)
    die("expected sparse-attention-v1 request");
  Request request;
  bool have_op = false, have_profile = false, have_trace = false, have_variant = false;
  bool have_bits = false, have_precision = false;
  for (std::size_t i = 1; i < fields.size(); ++i) {
    const auto field = fields[i];
    if (field.starts_with("op=")) {
      if (have_op) die("duplicate op");
      const auto value = field.substr(3);
      if (value == "evaluate") request.operation = Operation::kEvaluate;
      else if (value == "exp") request.operation = Operation::kExp;
      else if (value == "bounds") request.operation = Operation::kBounds;
      else if (value == "constants") request.operation = Operation::kConstants;
      else die("unknown op");
      have_op = true;
    } else if (field.starts_with("profile=")) {
      if (have_profile) die("duplicate profile");
      request.profile = std::string(field.substr(8));
      have_profile = true;
    } else if (field.starts_with("trace=")) {
      if (have_trace) die("duplicate trace");
      const auto value = number(field.substr(6), 10);
      if (value > 1) die("trace must be 0 or 1");
      request.trace = value != 0;
      have_trace = true;
    } else if (field.starts_with("variant=")) {
      if (have_variant) die("duplicate variant");
      request.variant = std::string(field.substr(8));
      have_variant = true;
    } else if (field.starts_with("bits=")) {
      if (have_bits) die("duplicate bits");
      request.bits = narrow_u32(number(field.substr(5), 16));
      have_bits = true;
    } else if (field.starts_with("precision=")) {
      if (have_precision) die("duplicate precision");
      request.precision = narrow_unsigned(number(field.substr(10), 10));
      have_precision = true;
    } else {
      die("unknown request field");
    }
  }
  if (!have_op) die("missing op");
  if (request.operation == Operation::kEvaluate) {
    if (!have_profile || !have_trace || !have_variant || have_bits)
      die("evaluate requires profile, trace and variant");
    if (!have_precision) request.precision = 12288;
    constexpr std::array<std::string_view, 5> profiles = {
        "multiblock", "weights", "empty", "subnormal", "full"};
    if (std::find(profiles.begin(), profiles.end(), request.profile) == profiles.end())
      die("unknown profile");
    constexpr std::array<std::string_view, 4> variants = {
        "correct", "bad-q", "bad-selected-kv", "runtime-overflow"};
    if (std::find(variants.begin(), variants.end(), request.variant) == variants.end())
      die("unknown variant");
  } else if (request.operation == Operation::kExp) {
    if (!have_bits || !have_precision || have_profile || have_trace || have_variant)
      die("exp requires bits and precision only");
  } else if (request.operation == Operation::kBounds) {
    if (!have_bits || !have_precision || have_profile || have_trace || have_variant)
      die("bounds requires bits and precision only");
  } else if (fields.size() != 2) {
    die("constants takes no fields");
  }
  return request;
}

struct ShapeStorage {
  detail::Shape shape{};
  std::size_t rows = 0;
  std::vector<std::uint16_t> q, kv;
  std::vector<std::int32_t> indices;
  std::vector<std::uint32_t> sink;
};

ShapeStorage fixture(std::string_view profile) {
  ShapeStorage f;
  if (profile == "multiblock") {
    f.shape = {2, 4, 8, 130, 0x3F000000u};
    f.rows = 3;
    f.q = {0x3F80, 0x3F00, 0x3E80, 0x0000, 0x3F00, 0x3F80, 0x0000, 0x3E80};
    f.kv = {0x3F00, 0x3F80, 0x3E80, 0x3F00,
            0x3F80, 0x3F00, 0x3F80, 0x3E80,
            0x4080, 0x4000, 0x4040, 0x3F80};
    f.sink = {0x00000000u, 0xBF800000u};
    f.indices.resize(66, -1);
    f.indices[0] = 0; f.indices[1] = 1; f.indices[62] = 0;
    f.indices[63] = 1; f.indices[64] = 2; f.indices[65] = 2;
  } else if (profile == "weights") {
    f.shape = {1, 4, 4, 130, 0x3F000000u};
    f.rows = 2;
    f.q = {0x3F80, 0, 0, 0};
    f.kv = {0x3E80, 0x4000, 0xBF80, 0x3F00,
            0xBF00, 0xBF80, 0x4040, 0x3F80};
    f.indices = {0, 1};
    f.sink = {0x3F800000u};
  } else if (profile == "empty") {
    f.shape = {1, 4, 4, 130, 0x3F000000u};
    f.rows = 0;
    f.q = {0x3F80, 0xBF80, 0, 0};
    f.indices.assign(65, -1);
    f.sink = {0x42B00000u};
  } else if (profile == "subnormal") {
    f.shape = {2, 4, 8, 130, 0x3F000000u};
    f.rows = 3;
    f.q.assign(8, 0);
    f.kv = {0x0002, 0x8002, 0x3F00, 0xBF80,
            0xBF80, 0x3F00, 0x4000, 0x3F80,
            0x4000, 0xBF00, 0xBF80, 0x3E80};
    f.indices = {0};
    f.sink = {0x00000000u, 0x00000000u};
  } else {
    f.shape = detail::kModelShape;
    f.rows = 2;
    f.q.assign(f.shape.heads * f.shape.head_dim, 0);
    for (std::size_t head = 0; head < f.shape.heads; ++head) {
      constexpr std::array<std::uint16_t, 4> first = {0x3F80, 0x4000, 0x4040, 0x4080};
      f.q[head * f.shape.head_dim] = first[head % first.size()];
    }
    f.kv.resize(f.rows * f.shape.head_dim);
    for (std::size_t channel = 0; channel < f.shape.head_dim; ++channel) {
      f.kv[channel] = channel == 0 ? 0x3F80 : (channel % 3 ? 0xBF80 : 0x3F80);
      f.kv[f.shape.head_dim + channel] =
          channel == 0 ? 0x3F80 : (channel % 5 ? 0x4000 : 0x3F00);
    }
    f.indices = {1, -1, 0, 1};
    f.sink.resize(f.shape.heads);
    for (std::size_t head = 0; head < f.shape.heads; ++head)
      f.sink[head] = head % 2 ? 0xBF800000u : 0x3F800000u;
  }
  return f;
}

struct Storage {
  std::vector<std::uint32_t> score, exponential, maximum, rescale, block_sum, running_sum;
  std::vector<std::uint32_t> numerator, normalized, sink_exp, normalizer;
  std::vector<std::uint16_t> weight, output;
  std::vector<std::uint32_t> trace_score, trace_exponential, trace_maximum, trace_rescale;
  std::vector<std::uint32_t> trace_block_sum, trace_running_sum, trace_numerator;
  std::vector<std::uint32_t> trace_normalized, trace_sink_exp, trace_normalizer;
  std::vector<std::uint16_t> trace_weight;

  Storage(std::size_t heads, std::size_t width, std::size_t slots) {
    const std::size_t slot_count = heads * slots;
    const std::size_t block_count = heads * ((slots + attn::kAttentionBlock - 1) /
                                              attn::kAttentionBlock);
    const std::size_t channel_count = heads * width;
    score.assign(slot_count + kPad, kFill32);
    exponential.assign(slot_count + kPad, kFill32);
    weight.assign(slot_count + kPad, kFill16);
    maximum.assign(block_count + kPad, kFill32);
    rescale.assign(block_count + kPad, kFill32);
    block_sum.assign(block_count + kPad, kFill32);
    running_sum.assign(block_count + kPad, kFill32);
    numerator.assign(channel_count + kPad, kFill32);
    normalized.assign(channel_count + kPad, kFill32);
    sink_exp.assign(heads + kPad, kFill32);
    normalizer.assign(heads + kPad, kFill32);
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
    trace_sink_exp.assign(heads + kPad, kFill32);
    trace_normalizer.assign(heads + kPad, kFill32);
  }

  attn::SparseAttentionWorkspace workspace() {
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
};

template <class T>
void segment(std::string& result, std::string_view name, std::span<const T> values) {
  result += " ; "; result += name; result += '=';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) result += ' ';
    if constexpr (sizeof(T) == 2) {
      char text[5]; std::snprintf(text, sizeof text, "%04x", static_cast<unsigned>(values[i]));
      result += text;
    } else {
      char text[9]; std::snprintf(text, sizeof text, "%08x", static_cast<unsigned>(values[i]));
      result += text;
    }
  }
}

std::string error_response(std::string_view kind) {
  std::string result(kVersion);
  result += " err "; result += kind;
  return result;
}

std::string run_evaluate(const Request& request) {
  ShapeStorage input = fixture(request.profile);
  Storage storage(input.shape.heads, input.shape.head_dim, input.indices.size());
  auto q = std::span<const std::uint16_t>(input.q);
  auto kv = std::span<const std::uint16_t>(input.kv);
  auto indices = std::span<const std::int32_t>(input.indices);
  auto sink = std::span<const std::uint32_t>(input.sink);
  auto work = storage.workspace();
  auto output = std::span<std::uint16_t>(storage.output);
  auto trace = storage.trace();

  if (request.variant == "bad-q") input.q.back() = 0x7F80u;
  else if (request.variant == "bad-selected-kv") {
    if (input.kv.empty()) die("bad-selected-kv needs KV");
    input.kv.back() = 0x7FC1u;
    input.indices.assign(1, static_cast<std::int32_t>(input.rows - 1));
    indices = input.indices;
  } else if (request.variant == "runtime-overflow") {
    if (input.shape.heads < 2 || input.rows == 0) die("overflow needs two heads and KV");
    std::fill(input.q.begin(), input.q.end(), 0);
    std::fill(input.kv.begin(), input.kv.end(), 0);
    input.indices.assign(1, 0);
    input.sink.assign(input.shape.heads, 0);
    input.sink[1] = 0x42B20000u;
    indices = input.indices;
    sink = input.sink;
  }
  if (request.operation == Operation::kEvaluate && request.precision == 0 &&
      request.variant == "correct" && input.shape.heads >= 2 && input.rows != 0) {
    std::fill(input.q.begin(), input.q.end(), 0);
    std::fill(input.kv.begin(), input.kv.end(), 0);
    input.indices.assign(1, 0);
    input.sink.assign(input.shape.heads, 0);
    input.sink[1] = 0x3F800000u;
    indices = input.indices;
    sink = input.sink;
  }

  try {
    if (request.profile == "full" && !request.trace) {
      attn::sparse_attention(q, kv, input.rows, indices, sink, work, output);
    } else if (request.profile == "full" && request.trace) {
      detail::trace_sparse_attention(q, kv, input.rows, indices, sink, work, output, trace,
                                     request.precision);
    } else {
      detail::evaluate_sparse_attention(q, kv, input.rows, indices, sink, work, output,
                                        request.trace ? &trace : nullptr, input.shape,
                                        request.precision);
    }
  } catch (const std::invalid_argument&) {
    return error_response("invalid_argument");
  } catch (const std::overflow_error&) {
    return error_response("overflow_error");
  } catch (const std::runtime_error&) {
    return error_response("runtime_error");
  }
  if (request.variant != "correct") die("rejection variant unexpectedly succeeded");

  const std::size_t slots = input.indices.size();
  const std::size_t blocks = (slots + attn::kAttentionBlock - 1) / attn::kAttentionBlock;
  const std::size_t slot_count = input.shape.heads * slots;
  const std::size_t block_count = input.shape.heads * blocks;
  const std::size_t channel_count = input.shape.heads * input.shape.head_dim;
  std::string result(kVersion); result += " ok";
  segment(result, "output", std::span<const std::uint16_t>(storage.output).first(channel_count));
  if (request.trace) {
    segment(result, "score", std::span<const std::uint32_t>(storage.trace_score).first(slot_count));
    segment(result, "exp", std::span<const std::uint32_t>(storage.trace_exponential).first(slot_count));
    segment(result, "weight", std::span<const std::uint16_t>(storage.trace_weight).first(slot_count));
    segment(result, "max", std::span<const std::uint32_t>(storage.trace_maximum).first(block_count));
    segment(result, "rescale", std::span<const std::uint32_t>(storage.trace_rescale).first(block_count));
    segment(result, "block_sum", std::span<const std::uint32_t>(storage.trace_block_sum).first(block_count));
    segment(result, "running_sum", std::span<const std::uint32_t>(storage.trace_running_sum).first(block_count));
    segment(result, "numerator", std::span<const std::uint32_t>(storage.trace_numerator).first(channel_count));
    segment(result, "normalized", std::span<const std::uint32_t>(storage.trace_normalized).first(channel_count));
    segment(result, "sink_exp", std::span<const std::uint32_t>(storage.trace_sink_exp).first(input.shape.heads));
    segment(result, "normalizer", std::span<const std::uint32_t>(storage.trace_normalizer).first(input.shape.heads));
  }
  return result;
}

std::string run(const Request& request) {
  if (request.operation == Operation::kEvaluate) return run_evaluate(request);
  try {
    std::string result(kVersion); result += " ok";
    if (request.operation == Operation::kExp) {
      const std::array value = {detail::attention_exp(request.bits, request.precision)};
      segment(result, "value", std::span<const std::uint32_t>(value));
    } else if (request.operation == Operation::kBounds) {
      const auto bounds = detail::attention_exp_bounds(request.bits, request.precision);
      const std::array lower = {bounds.lower_bits};
      const std::array upper = {bounds.upper_bits};
      segment(result, "lower", std::span<const std::uint32_t>(lower));
      segment(result, "upper", std::span<const std::uint32_t>(upper));
    } else {
      const std::array initial = {detail::kInitialMaxBits};
      const std::array scale = {detail::kScaleBits};
      segment(result, "initial", std::span<const std::uint32_t>(initial));
      segment(result, "scale", std::span<const std::uint32_t>(scale));
    }
    return result;
  } catch (const std::invalid_argument&) {
    return error_response("invalid_argument");
  } catch (const std::overflow_error&) {
    return error_response("overflow_error");
  } catch (const std::runtime_error&) {
    return error_response("runtime_error");
  }
}

unsigned csr(std::string_view name) {
  const unsigned value = (_mm_getcsr() & ~0xE07Fu) | 0x1F80u;
  if (name == "default") return value;
  if (name == "up") return value | 0x4000u;
  if (name == "down") return value | 0x2000u;
  if (name == "zero") return value | 0x6000u;
  if (name == "ftz") return value | 0x8000u;
  if (name == "daz") return value | 0x0040u;
  if (name == "ftz_daz") return value | 0x8040u;
  die("unknown MXCSR mode");
}

}  // namespace

int main(int argc, char** argv) {
  std::string_view mode = "default";
  unsigned status = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument = argv[i];
    if (argument.starts_with("--mxcsr=")) {
      mode = argument.substr(8);
    } else if (argument.starts_with("--status=")) {
      const auto value = number(argument.substr(9), 16);
      if (value & ~0x3Fu) die("status exceeds MXCSR flags");
      status = static_cast<unsigned>(value);
    } else {
      die("unknown argument");
    }
  }
  const unsigned initial = csr(mode) | status;
  _mm_setcsr(initial);

  std::ios::sync_with_stdio(false);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    const std::string response = run(parse(line));
    if (_mm_getcsr() != initial) die("request changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
