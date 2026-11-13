// P0061 production ratio-1 runtime-step executor. Test protocol only.
//
// One request advances one explicit single-sequence state. The full-model
// ordinary path calls the public entry; bounded private shapes, traces and
// reduced certification budgets call the private same-core entry. State,
// window and formal publication are produced by the production step; this file
// only parses materials and applies directed numeric probes.
//
// Wire `ratio1-runtime-v1`:
//   request : ratio1-runtime-v1 op=evaluate shape=DxRxAxLxGxOxIxJ
//             position=<u32> state=<u32> trace=<0|1> variant=<name>
//             capacity=<u32> budget=<u32>
//             " : " 25 named contiguous lowercase-hex segments.
//   success : ratio1-runtime-v1 ok n=<selected> blocks=<pool blocks>
//             ; state_position ; main_packed ; main_scales ; index_packed ;
//             index_scales ; swa ; hidden ; current_kv ; selected ;
//             pool_position ; pool_visible ; blocks [ ; qr ]
//   error   : ratio1-runtime-v1 err <kind> (no payload).
// A library rejection is a completed response (process rc 0). Protocol,
// executor and unexpected-exception faults exit 2 with empty stdout.
// --mxcsr=<mode> and --status=<hex flags> set the floating-point environment
// for every request; a request that changes MXCSR exits 2.

#include "df/attn/ratio1_attention_runtime.h"
#include "ratio1_attention_runtime_detail.h"
#include "ratio1_attention_runtime_production_fixture.h"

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
#include <type_traits>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace core = df::core;
namespace detail = df::attn::detail;
namespace fixture = ratio1_runtime_test;

constexpr std::string_view kVersion = "ratio1-runtime-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{256} << 20;
constexpr std::size_t kPayloadCount = 25;
constexpr unsigned kDefaultBudget = 12288;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "ratio1_attention_runtime_exec: " << message << '\n';
  std::exit(2);
}

std::vector<std::string_view> split(std::string_view line,
                                    std::string_view separator) {
  std::vector<std::string_view> fields;
  while (true) {
    const auto end = line.find(separator);
    fields.push_back(line.substr(0, end));
    if (end == std::string_view::npos) break;
    line.remove_prefix(end + separator.size());
  }
  return fields;
}

void require_digits(std::string_view text, int base) {
  if (text.empty()) die("malformed number");
  for (const char value : text) {
    const bool digit = value >= '0' && value <= '9';
    const bool lower = base == 16 && value >= 'a' && value <= 'f';
    if (!digit && !lower) die("malformed number");
  }
}

std::uint64_t number(std::string_view text, int base) {
  require_digits(text, base);
  std::uint64_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (error != std::errc() || end != text.data() + text.size())
    die("malformed number");
  return value;
}

std::uint32_t uint32_number(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<std::uint32_t>::max())
    die("number exceeds uint32");
  return static_cast<std::uint32_t>(value);
}

unsigned unsigned_number(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<unsigned>::max())
    die("number exceeds unsigned");
  return static_cast<unsigned>(value);
}

std::uint64_t hex_token(std::string_view text, std::size_t width) {
  if (text.size() != width) die("malformed hex width");
  return number(text, 16);
}

template <class T>
void parse_contiguous(std::string_view text, std::vector<T>& values,
                      std::size_t count, std::size_t width) {
  if (count > std::numeric_limits<std::size_t>::max() / width)
    die("payload count overflows");
  if (text.size() != count * width)
    die("payload length does not match shape, position and capacity");
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too wide");
    values[index] = static_cast<T>(value);
  }
}

template <class T>
void parse_unknown(std::string_view text, std::vector<T>& values,
                   std::size_t width) {
  if (text.size() % width != 0) die("payload is not a whole number of items");
  parse_contiguous(text, values, text.size() / width, width);
}

struct Shape {
  std::size_t dim = 0, q_rank = 0, heads = 0, head_dim = 0, groups = 0,
              o_rank = 0, index_heads = 0, index_head_dim = 0;

  bool operator==(const Shape&) const = default;
};

Shape parse_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 8) die("shape needs D,R,A,L,G,O,I,J");
  std::array<std::size_t, 8> values{};
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::uint64_t value = number(parts[index], 10);
    if (value == 0 || value > std::numeric_limits<std::size_t>::max())
      die("shape dimension is out of range");
    values[index] = static_cast<std::size_t>(value);
  }
  const Shape shape{values[0], values[1], values[2], values[3],
                    values[4], values[5], values[6], values[7]};
  const bool public_shape =
      shape == Shape{attn::kRatio1AttentionDim,
                     attn::kRatio1AttentionQRank,
                     attn::kRatio1AttentionHeads,
                     attn::kRatio1AttentionHeadDim,
                     attn::kRatio1AttentionGroups,
                     attn::kRatio1AttentionORank,
                     attn::kRatio1AttentionIndexHeads,
                     attn::kRatio1AttentionIndexHeadDim};
  const bool private_shape =
      shape.dim == 32 && shape.q_rank == 32 &&
      (shape.heads == 1 || shape.heads == 2) && shape.groups == shape.heads &&
      (shape.head_dim == 64 || shape.head_dim == 96) &&
      shape.o_rank == 32 && shape.index_heads == shape.heads &&
      (shape.index_head_dim == 64 || shape.index_head_dim == 96);
  if (!public_shape && !private_shape)
    die("shape is outside the test protocol");
  if (shape.dim % 32 || shape.q_rank % 32 || shape.head_dim % 32 ||
      shape.index_head_dim % 32 || shape.head_dim < core::kRopeDim ||
      shape.index_head_dim < core::kRopeDim ||
      (shape.heads * shape.head_dim) % 32 ||
      (shape.heads * shape.head_dim) % shape.groups ||
      (shape.groups * shape.o_rank) % 32 ||
      (shape.index_heads * shape.index_head_dim) % 32)
    die("shape violates component divisibility");
  return shape;
}

struct Request {
  Shape shape;
  std::uint32_t position = 0;
  std::uint32_t state_position = 0;
  bool trace = false;
  std::string variant = "correct";
  std::uint32_t capacity = 0;
  unsigned budget = kDefaultBudget;
  std::array<std::string_view, kPayloadCount> payload{};
};

constexpr std::array<std::string_view, kPayloadCount> kPayloadNames = {{
    "input", "swa", "main_packed", "main_scales", "index_packed",
    "index_scales", "kv_wkv", "kv_norm", "kv_wk", "kv_knorm", "q_norm",
    "attn_kv_norm", "index_weights", "wq_a_codes", "wq_a_scales",
    "wq_b_codes", "wq_b_scales", "wkv_codes", "wkv_scales", "wo_b_codes",
    "wo_b_scales", "wo_a", "index_wq_b_codes", "index_wq_b_scales", "sink",
}};

constexpr std::array<std::string_view, 11> kVariants = {{
    "correct", "bad-input", "bad-history", "bad-scale", "bad-index-scale",
    "bad-sink", "bad-weight", "bad-kv-weight", "runtime-failure",
    "late-failure", "exhaust",
}};

bool is_variant(std::string_view value) {
  return std::find(kVariants.begin(), kVariants.end(), value) !=
         kVariants.end();
}

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 9 || header[0] != kVersion ||
      header[1] != "op=evaluate")
    die("expected one ratio1-runtime-v1 evaluate header");

  Request request;
  if (!header[2].starts_with("shape=")) die("missing shape");
  request.shape = parse_shape(header[2].substr(6));
  if (!header[3].starts_with("position=")) die("missing position");
  request.position = uint32_number(header[3].substr(9));
  if (!header[4].starts_with("state=")) die("missing state");
  request.state_position = uint32_number(header[4].substr(6));
  if (!header[5].starts_with("trace=")) die("missing trace");
  const auto trace_text = header[5].substr(6);
  if (trace_text == "0") request.trace = false;
  else if (trace_text == "1") request.trace = true;
  else die("trace must be 0 or 1");
  if (!header[6].starts_with("variant=")) die("missing variant");
  request.variant = std::string(header[6].substr(8));
  if (!is_variant(request.variant)) die("unknown variant");
  if (!header[7].starts_with("capacity=")) die("missing capacity");
  request.capacity = uint32_number(header[7].substr(9));
  if (!header[8].starts_with("budget=")) die("missing budget");
  request.budget = unsigned_number(header[8].substr(7));

  const auto segments = split(line.substr(payload_at + 3), " ; ");
  if (segments.size() != kPayloadCount)
    die("payload needs twenty-five segments");
  for (std::size_t index = 0; index < segments.size(); ++index) {
    const auto equal = segments[index].find('=');
    if (equal == std::string_view::npos) die("malformed payload segment");
    if (segments[index].find('=', equal + 1) != std::string_view::npos)
      die("malformed payload segment");
    if (segments[index].substr(0, equal) != kPayloadNames[index])
      die("payload segments are out of order");
    request.payload[index] = segments[index].substr(equal + 1);
  }
  return request;
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<const T> values, std::size_t width) {
  using Value = std::remove_const_t<T>;
  using U = std::make_unsigned_t<Value>;
  result += " ; ";
  result += name;
  result += '=';
  char text[17];
  for (const auto value : values) {
    const auto encoded = static_cast<std::uint64_t>(static_cast<U>(value));
    std::snprintf(text, sizeof text,
                  width == 2 ? "%02llx" : width == 4 ? "%04llx" : "%08llx",
                  static_cast<unsigned long long>(encoded));
    result += text;
  }
}

fixture::Shape shape_value(const Request& request) {
  return {request.shape.dim, request.shape.q_rank, request.shape.heads,
          request.shape.head_dim, request.shape.groups, request.shape.o_rank,
          request.shape.index_heads, request.shape.index_head_dim};
}

void load_payload(const Request& request, fixture::Fixture& value) {
  const std::uint32_t size_position = request.position;
  const auto& p = request.payload;
  const Shape& shape = request.shape;
  const std::size_t prefix_rows = size_position;
  const std::size_t state_rows =
      std::min<std::size_t>(prefix_rows, value.capacity_rows);
  const std::size_t local = std::min<std::size_t>(
      size_position, attn::kRatio1AttentionWindow - 1);

  parse_contiguous(p[0], value.attention_inputs.input, shape.dim, 4);
  parse_contiguous(p[1], value.attention_inputs.swa, local * shape.head_dim, 4);
  parse_contiguous(p[2], value.attention_inputs.main_packed,
                   prefix_rows * shape.head_dim / 2, 2);
  parse_contiguous(p[3], value.attention_inputs.main_scales,
                   prefix_rows * shape.head_dim / 16, 2);
  parse_contiguous(p[4], value.attention_inputs.index_packed,
                   prefix_rows * shape.index_head_dim / 2, 2);
  parse_contiguous(p[5], value.attention_inputs.index_scales,
                   prefix_rows * shape.index_head_dim / 32, 2);
  parse_contiguous(p[6], value.kv_inputs.wkv,
                   shape.head_dim * shape.dim, 4);
  parse_contiguous(p[7], value.kv_inputs.norm, shape.head_dim, 4);
  parse_contiguous(p[8], value.kv_inputs.wk,
                   shape.index_head_dim * shape.head_dim, 4);
  parse_contiguous(p[9], value.kv_inputs.k_norm, shape.index_head_dim, 4);
  parse_contiguous(p[10], value.attention_inputs.q_norm_weight,
                   shape.q_rank, 4);
  parse_contiguous(p[11], value.attention_inputs.kv_norm_weight,
                   shape.head_dim, 4);
  parse_contiguous(p[12], value.attention_inputs.index_weights_proj,
                   shape.index_heads * shape.dim, 4);
  parse_contiguous(p[13], value.attention_inputs.wq_a_codes,
                   shape.q_rank * shape.dim, 2);
  parse_contiguous(p[14], value.attention_inputs.wq_a_scales,
                   (shape.q_rank / 32) * (shape.dim / 32), 2);
  parse_contiguous(p[15], value.attention_inputs.wq_b_codes,
                   (shape.heads * shape.head_dim) * shape.q_rank, 2);
  parse_contiguous(p[16], value.attention_inputs.wq_b_scales,
                   ((shape.heads * shape.head_dim) / 32) * (shape.q_rank / 32),
                   2);
  parse_contiguous(p[17], value.attention_inputs.wkv_codes,
                   shape.head_dim * shape.dim, 2);
  parse_contiguous(p[18], value.attention_inputs.wkv_scales,
                   (shape.head_dim / 32) * (shape.dim / 32), 2);
  parse_contiguous(p[19], value.attention_inputs.wo_b_codes,
                   shape.dim * (shape.groups * shape.o_rank), 2);
  parse_contiguous(p[20], value.attention_inputs.wo_b_scales,
                   (shape.dim / 32) * ((shape.groups * shape.o_rank) / 32), 2);
  parse_contiguous(p[21], value.attention_inputs.wo_a_weight,
                   shape.o_rank * (shape.heads * shape.head_dim), 4);
  parse_contiguous(p[22], value.attention_inputs.index_wq_b_codes,
                   (shape.index_heads * shape.index_head_dim) * shape.q_rank,
                   2);
  parse_contiguous(
      p[23], value.attention_inputs.index_wq_b_scales,
      ((shape.index_heads * shape.index_head_dim) / 32) * (shape.q_rank / 32),
      2);
  parse_contiguous(p[24], value.attention_inputs.sink, shape.heads, 8);

  const std::size_t main_pack = state_rows * shape.head_dim / 2;
  const std::size_t main_scale = state_rows * shape.head_dim / 16;
  const std::size_t index_pack = state_rows * shape.index_head_dim / 2;
  const std::size_t index_scale = state_rows * shape.index_head_dim / 32;
  std::copy_n(value.attention_inputs.main_packed.begin(), main_pack,
              value.main_packed.begin());
  std::copy_n(value.attention_inputs.main_scales.begin(), main_scale,
              value.main_scales.begin());
  std::copy_n(value.attention_inputs.index_packed.begin(), index_pack,
              value.index_packed.begin());
  std::copy_n(value.attention_inputs.index_scales.begin(), index_scale,
              value.index_scales.begin());
  std::copy_n(value.attention_inputs.swa.begin(), local * shape.head_dim,
              value.swa.begin());
  value.state.next_position = request.state_position;
  value.rebind_state();
  value.state.next_position = request.state_position;
}

void inject_environment(const Request& request, fixture::Fixture& value) {
  if (request.variant == "runtime-failure") {
    std::fill(value.attention_inputs.input.begin(),
              value.attention_inputs.input.end(), std::uint16_t{0x7F7Fu});
    std::fill(value.attention_inputs.q_norm_weight.begin(),
              value.attention_inputs.q_norm_weight.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(value.attention_inputs.kv_norm_weight.begin(),
              value.attention_inputs.kv_norm_weight.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(value.attention_inputs.wq_a_codes.begin(),
              value.attention_inputs.wq_a_codes.end(), std::uint8_t{0x7E});
    std::fill(value.attention_inputs.wq_a_scales.begin(),
              value.attention_inputs.wq_a_scales.end(), std::uint8_t{0xFE});
  } else if (request.variant == "late-failure") {
    std::fill(value.attention_inputs.wo_a_weight.begin(),
              value.attention_inputs.wo_a_weight.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(value.attention_inputs.wo_b_codes.begin(),
              value.attention_inputs.wo_b_codes.end(), std::uint8_t{0x7E});
    std::fill(value.attention_inputs.wo_b_scales.begin(),
              value.attention_inputs.wo_b_scales.end(), std::uint8_t{0xFE});
  }
}

std::string run_request(const Request& request) {
  fixture::Fixture arena(shape_value(request), request.position,
                         request.capacity);
  load_payload(request, arena);
  inject_environment(request, arena);

  const attn::Ratio1AttentionRuntimeParams params = arena.params();
  const attn::Ratio1AttentionRuntimeWorkspace work = arena.workspace();
  const attn::Ratio1AttentionBuffers out = arena.out();
  const detail::Ratio1AttentionRuntimeTrace trace_value =
      arena.trace<detail::Ratio1AttentionRuntimeTrace>();
  const bool public_call =
      request.shape == Shape{attn::kRatio1AttentionDim,
                             attn::kRatio1AttentionQRank,
                             attn::kRatio1AttentionHeads,
                             attn::kRatio1AttentionHeadDim,
                             attn::kRatio1AttentionGroups,
                             attn::kRatio1AttentionORank,
                             attn::kRatio1AttentionIndexHeads,
                             attn::kRatio1AttentionIndexHeadDim} &&
      !request.trace && request.variant == "correct" &&
      request.budget == kDefaultBudget;
  const unsigned budget = request.variant == "exhaust" ? 1u : request.budget;

  attn::Ratio1AttentionResult result{};
  std::string kind;
  try {
    if (public_call) {
      result = attn::ratio1_attention_step(
          arena.input_span(), request.position, arena.state, params, work, out);
    } else if (request.trace) {
      result = detail::trace_ratio1_attention_step(
          arena.input_span(), request.position, arena.state, params, work, out,
          trace_value,
          arena.shape_value<detail::Ratio1AttentionShape>(), budget);
    } else {
      result = detail::evaluate_ratio1_attention_step(
          arena.input_span(), request.position, arena.state, params, work, out,
          nullptr, arena.shape_value<detail::Ratio1AttentionShape>(), budget);
    }
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from ratio-1 runtime production");
  }
  if (!kind.empty()) {
    return std::string(kVersion) + " err " + kind;
  }

  const std::size_t state_rows = arena.next_rows;
  std::string response(kVersion);
  response += " ok n=";
  response += std::to_string(result.selection.selected.size());
  response += " blocks=";
  response += std::to_string(result.selection.pool.blocks.size());
  response += " ; state_position=";
  response += std::to_string(arena.state.next_position);
  segment(response, "main_packed", std::span<const std::uint8_t>(
      arena.main_packed.data(), state_rows * arena.shape.head_dim / 2), 2);
  segment(response, "main_scales", std::span<const std::uint8_t>(
      arena.main_scales.data(), state_rows * arena.shape.head_dim / 16), 2);
  segment(response, "index_packed", std::span<const std::uint8_t>(
      arena.index_packed.data(), state_rows * arena.shape.index_head_dim / 2),
      2);
  segment(response, "index_scales", std::span<const std::uint8_t>(
      arena.index_scales.data(), state_rows * arena.shape.index_head_dim / 32),
      2);
  segment(response, "swa", std::span<const std::uint16_t>(
      arena.swa.data(), arena.local_rows_after * arena.shape.head_dim), 4);
  segment(response, "hidden", result.hidden_bf16, 4);
  segment(response, "current_kv", result.current_kv_bf16, 4);
  segment(response, "selected", result.selection.selected, 8);
  response += " ; pool_position=";
  response += std::to_string(result.selection.pool.position);
  response += " ; pool_visible=";
  response += std::to_string(result.selection.pool.visible_rows);
  segment(response, "blocks", result.selection.pool.blocks, 8);
  if (request.trace) {
    segment(response, "qr", std::span<const std::uint16_t>(
        arena.t_qr_bf16.data(), request.shape.q_rank), 4);
  }
  return response;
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
      const std::uint64_t value = number(argument.substr(9), 16);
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
    if (line.size() > kMaxRequestBytes) die("request too large");
    const std::string response = run_request(parse(line));
    if (_mm_getcsr() != initial) die("production call changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
