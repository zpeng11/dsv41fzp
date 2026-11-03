// P0061 production ratio-1 runtime-step executor. Test protocol only.
//
// One request advances one explicit single-sequence state. The full-model
// ordinary path calls the public entry; bounded private shapes, traces and
// reduced certification budgets call the private same-core entry. State,
// window and formal publication are produced by the production transaction;
// this file only parses materials, applies directed contract probes and checks
// the returned descriptors and protected storage.
//
// Wire `ratio1-runtime-v1`:
//   request : ratio1-runtime-v1 op=evaluate shape=DxRxAxLxGxOxIxJ
//             position=<u32> state=<u32> trace=<0|1> variant=<name>
//             capacity=<u32> budget=<u32>
//             " : " 25 named contiguous lowercase-hex segments.
//   success : ratio1-runtime-v1 ok n=<selected> blocks=<pool blocks>
//             <seven fixed flags> ; state_position ; main_packed ;
//             main_scales ; index_packed ; index_scales ; swa ; hidden ;
//             current_kv ; selected ; pool_position ; pool_visible ; blocks
//             [ ; qr ]
//   error   : ratio1-runtime-v1 err <kind> <seven fixed flags> (no payload).
// A library rejection is a completed response (process rc 0). Protocol,
// executor and unexpected-exception faults exit 2 with empty stdout.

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

constexpr std::array<std::string_view, 17> kExternalVariants = {{
    "bad-input", "bad-history", "bad-scale", "bad-index-scale", "bad-sink",
    "bad-weight", "bad-kv-weight", "bad-position", "bad-state-position",
    "bad-metadata", "short-state-main", "short-state-swa",
    "short-state-index", "short-hidden", "short-current", "short-selected",
    "short-blocks",
}};

constexpr std::array<std::string_view, 4> kStorageVariants = {{
    "alias-work", "alias-selected", "alias-out", "alias-state",
}};

constexpr std::array<std::string_view, 3> kRuntimeVariants = {{
    "runtime-failure", "late-failure", "exhaust",
}};

template <class Array>
bool contains(const Array& values, std::string_view value) {
  return std::find(values.begin(), values.end(), value) != values.end();
}

bool is_external(std::string_view variant) {
  return contains(kExternalVariants, variant) ||
         contains(kStorageVariants, variant);
}

bool is_variant(std::string_view value) {
  return value == "correct" || contains(kExternalVariants, value) ||
         contains(kStorageVariants, value) ||
         contains(kRuntimeVariants, value);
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

constexpr std::array<std::string_view, 7> kFlagNames = {{
    "state_changed", "workspace_changed", "formal_changed", "trace_changed",
    "readonly_changed", "tail_intact", "mxcsr_changed",
}};

std::string flags(bool state_changed, bool workspace_changed,
                  bool formal_changed, bool trace_changed,
                  bool readonly_changed, bool tail_intact,
                  bool mxcsr_changed) {
  const std::array<int, 7> values = {
      state_changed ? 1 : 0, workspace_changed ? 1 : 0,
      formal_changed ? 1 : 0, trace_changed ? 1 : 0,
      readonly_changed ? 1 : 0, tail_intact ? 1 : 0,
      mxcsr_changed ? 1 : 0};
  std::string result;
  for (std::size_t index = 0; index < values.size(); ++index) {
    result += ' ';
    result += kFlagNames[index];
    result += values[index] ? "=1" : "=0";
  }
  return result;
}

fixture::Shape shape_value(const Request& request) {
  return {request.shape.dim, request.shape.q_rank, request.shape.heads,
          request.shape.head_dim, request.shape.groups, request.shape.o_rank,
          request.shape.index_heads, request.shape.index_head_dim};
}

struct Loaded {
  fixture::Fixture fixture;
  explicit Loaded(const Request& request, std::uint32_t size_position)
      : fixture(shape_value(request), size_position, request.capacity) {}
};

void load_payload(const Request& request, fixture::Fixture& value,
                  std::uint32_t size_position) {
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

void load_payload_unknown(const Request& request, fixture::Fixture& value) {
  const auto& p = request.payload;
  parse_unknown(p[0], value.attention_inputs.input, 4);
  parse_unknown(p[1], value.attention_inputs.swa, 4);
  parse_unknown(p[2], value.attention_inputs.main_packed, 2);
  parse_unknown(p[3], value.attention_inputs.main_scales, 2);
  parse_unknown(p[4], value.attention_inputs.index_packed, 2);
  parse_unknown(p[5], value.attention_inputs.index_scales, 2);
  parse_unknown(p[6], value.kv_inputs.wkv, 4);
  parse_unknown(p[7], value.kv_inputs.norm, 4);
  parse_unknown(p[8], value.kv_inputs.wk, 4);
  parse_unknown(p[9], value.kv_inputs.k_norm, 4);
  parse_unknown(p[10], value.attention_inputs.q_norm_weight, 4);
  parse_unknown(p[11], value.attention_inputs.kv_norm_weight, 4);
  parse_unknown(p[12], value.attention_inputs.index_weights_proj, 4);
  parse_unknown(p[13], value.attention_inputs.wq_a_codes, 2);
  parse_unknown(p[14], value.attention_inputs.wq_a_scales, 2);
  parse_unknown(p[15], value.attention_inputs.wq_b_codes, 2);
  parse_unknown(p[16], value.attention_inputs.wq_b_scales, 2);
  parse_unknown(p[17], value.attention_inputs.wkv_codes, 2);
  parse_unknown(p[18], value.attention_inputs.wkv_scales, 2);
  parse_unknown(p[19], value.attention_inputs.wo_b_codes, 2);
  parse_unknown(p[20], value.attention_inputs.wo_b_scales, 2);
  parse_unknown(p[21], value.attention_inputs.wo_a_weight, 4);
  parse_unknown(p[22], value.attention_inputs.index_wq_b_codes, 2);
  parse_unknown(p[23], value.attention_inputs.index_wq_b_scales, 2);
  parse_unknown(p[24], value.attention_inputs.sink, 8);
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

std::string error_response(std::string_view kind, bool state_changed,
                           bool workspace_changed, bool formal_changed,
                           bool trace_changed, bool readonly_changed,
                           bool tail_intact, bool mxcsr_changed) {
  std::string result(kVersion);
  result += " err ";
  result += kind;
  result += flags(state_changed, workspace_changed, formal_changed,
                  trace_changed, readonly_changed, tail_intact, mxcsr_changed);
  return result;
}

bool protected_tails_intact(const fixture::Fixture& arena) {
  return arena.work_tails_intact() &&
         fixture::Fixture::tail_is(arena.hidden_out, arena.shape.dim,
                                   fixture::kFill16) &&
         fixture::Fixture::tail_is(arena.current_kv_out, arena.shape.head_dim,
                                   fixture::kFill16) &&
         fixture::Fixture::tail_is(arena.selected_out, arena.selected_rows,
                                   fixture::kFillI32) &&
         fixture::Fixture::tail_is(arena.blocks_out, arena.block_limit,
                                   fixture::kFillI32) &&
         (arena.capacity_rows < arena.next_rows ||
          arena.state_tail_intact());
}

std::string run_request(Request& request) {
  const bool invalid_position = request.position >= core::kRopeContext;
  const std::uint32_t size_position =
      invalid_position ? 0u : request.position;
  Loaded loaded(request, size_position);
  fixture::Fixture& arena = loaded.fixture;
  if (invalid_position) {
    load_payload_unknown(request, arena);
  } else {
    load_payload(request, arena, size_position);
  }
  inject_environment(request, arena);

  attn::Ratio1AttentionRuntimeParams params = arena.params();
  attn::Ratio1AttentionRuntimeWorkspace work = arena.workspace();
  attn::Ratio1AttentionBuffers out = arena.out();
  detail::Ratio1AttentionRuntimeTrace trace_value =
      arena.trace<detail::Ratio1AttentionRuntimeTrace>();

  if (request.variant == "bad-metadata" || request.variant == "short-state-main") {
    const std::size_t required = arena.next_rows * (arena.shape.head_dim / 2);
    arena.state.compressed.main_packed = arena.state.compressed.main_packed.first(
        std::min(arena.state.compressed.main_packed.size(), required - 1));
  } else if (request.variant == "short-state-swa") {
    const std::size_t required = arena.local_rows_after * arena.shape.head_dim;
    arena.state.swa_bf16 = arena.state.swa_bf16.first(
        std::min(arena.state.swa_bf16.size(), required - 1));
  } else if (request.variant == "short-state-index") {
    const std::size_t required = arena.next_rows * (arena.shape.index_head_dim / 32);
    arena.state.compressed.index_scales = arena.state.compressed.index_scales.first(
        std::min(arena.state.compressed.index_scales.size(), required - 1));
  } else if (request.variant == "short-hidden") {
    out.hidden_bf16 = out.hidden_bf16.first(out.hidden_bf16.size() - 1);
  } else if (request.variant == "short-current") {
    out.current_kv_bf16 =
        out.current_kv_bf16.first(out.current_kv_bf16.size() - 1);
  } else if (request.variant == "short-selected") {
    out.selected = out.selected.first(out.selected.size() - 1);
  } else if (request.variant == "short-blocks") {
    out.candidate_blocks =
        out.candidate_blocks.first(out.candidate_blocks.size() - 1);
  } else if (request.variant == "alias-work") {
    work.attention.hidden_bf16 = work.attention.current_kv_bf16;
  } else if (request.variant == "alias-selected") {
    out.selected = work.staged.selected;
  } else if (request.variant == "alias-out") {
    out.hidden_bf16 = out.current_kv_bf16;
  } else if (request.variant == "alias-state") {
    const std::size_t local = arena.local_rows_before;
    arena.state.swa_bf16 = std::span<std::uint16_t>(
        arena.attention_arena.candidates_bf16).first(
        local * arena.shape.head_dim);
  }

  const fixture::Fixture before = arena;
  const std::array<const void*, 5> state_pointers = {
      arena.state.compressed.main_packed.data(), arena.state.compressed.main_scales.data(),
      arena.state.compressed.index_packed.data(), arena.state.compressed.index_scales.data(),
      arena.state.swa_bf16.data()};
  const std::array<std::size_t, 5> state_sizes = {
      arena.state.compressed.main_packed.size(), arena.state.compressed.main_scales.size(),
      arena.state.compressed.index_packed.size(), arena.state.compressed.index_scales.size(),
      arena.state.swa_bf16.size()};
  const std::uint32_t call_position =
      request.variant == "bad-position" ? core::kRopeContext
                                        : request.position;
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

  unsigned budget = request.budget;
  if (request.variant == "exhaust") budget = 1;

  const unsigned before_csr = _mm_getcsr();
  attn::Ratio1AttentionResult result{};
  std::string kind;
  try {
    if (public_call) {
      result = attn::ratio1_attention_step(
          arena.input_span(), call_position, arena.state, params, work, out);
    } else if (request.trace) {
      result = detail::trace_ratio1_attention_step(
          arena.input_span(), call_position, arena.state, params, work, out,
          trace_value,
          arena.shape_value<detail::Ratio1AttentionShape>(), budget);
    } else {
      result = detail::evaluate_ratio1_attention_step(
          arena.input_span(), call_position, arena.state, params, work, out,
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
  const bool mxcsr_changed = _mm_getcsr() != before_csr;
  if (mxcsr_changed) die("ratio-1 runtime call changed MXCSR");

  const bool readonly_changed = !arena.external_equal(before);
  const bool state_changed =
      arena.state.next_position != before.state.next_position ||
      arena.main_packed != before.main_packed || arena.main_scales != before.main_scales ||
      arena.index_packed != before.index_packed || arena.index_scales != before.index_scales ||
      arena.swa != before.swa;
  const bool workspace_changed = !arena.workspace_equal(before);
  const bool formal_changed = !arena.output_equal(before);
  const bool trace_changed =
      request.trace && !arena.trace_equal(before);
  const bool tail_intact = protected_tails_intact(arena);

  const std::array<const void*, 5> after_pointers = {
      arena.state.compressed.main_packed.data(), arena.state.compressed.main_scales.data(),
      arena.state.compressed.index_packed.data(), arena.state.compressed.index_scales.data(),
      arena.state.swa_bf16.data()};
  const std::array<std::size_t, 5> after_sizes = {
      arena.state.compressed.main_packed.size(), arena.state.compressed.main_scales.size(),
      arena.state.compressed.index_packed.size(), arena.state.compressed.index_scales.size(),
      arena.state.swa_bf16.size()};
  if (state_pointers != after_pointers || state_sizes != after_sizes)
    die("runtime entry replaced a state span descriptor");

  if (!kind.empty()) {
    if (request.variant == "correct" && kind == "invalid_argument")
      die("correct request was rejected");
    if (request.variant == "exhaust" && kind != "runtime_error")
      die("certification exhaustion raised an unexpected error kind");
    if (request.variant != "exhaust" && is_external(request.variant) &&
        kind != "invalid_argument")
      die("external rejection raised a non-external error kind");
    if (request.variant != "exhaust" && !is_external(request.variant) &&
        kind != "invalid_argument")
      die("runtime domain failure raised an unexpected error kind");
    if (state_changed) die("failure changed the committed state");
    if (readonly_changed) die("failure changed read-only materials");
    if (!tail_intact) die("failure wrote a protected tail");
    if (formal_changed) die("failure changed formal outputs");
    if (trace_changed) die("failure changed trace observations");
    if (is_external(request.variant) && workspace_changed)
      die("external rejection changed the workspace");
    return error_response(kind, state_changed, workspace_changed,
                          formal_changed, trace_changed, readonly_changed,
                          tail_intact, mxcsr_changed);
  }

  if (request.variant != "correct")
    die("rejection variant unexpectedly succeeded");
  if (readonly_changed) die("successful call changed read-only materials");
  if (!tail_intact) die("successful call wrote a protected tail");
  if (!state_changed) die("successful call did not commit the state");
  if (!formal_changed) die("successful call did not commit formal outputs");
  if (trace_changed != request.trace)
    die("successful call trace write flag differs");
  if (arena.state.next_position != request.position + 1u)
    die("successful call did not advance next_position");

  const attn::Ratio1AttentionBuffers expected = arena.out();
  if (result.hidden_bf16.data() != expected.hidden_bf16.data() ||
      result.hidden_bf16.size() != expected.hidden_bf16.size())
    die("returned hidden descriptor does not borrow the formal output");
  if (result.current_kv_bf16.data() != expected.current_kv_bf16.data() ||
      result.current_kv_bf16.size() != expected.current_kv_bf16.size())
    die("returned current_kv descriptor does not borrow the formal output");
  if (result.selection.selected.data() != expected.selected.data() ||
      result.selection.selected.size() != expected.selected.size())
    die("returned selected descriptor does not borrow the formal output");
  if (result.selection.pool.position != request.position ||
      result.selection.pool.visible_rows != arena.next_rows)
    die("returned pool position or visible rows differ");
  if (result.selection.pool.blocks.data() !=
          expected.candidate_blocks.data() ||
      result.selection.pool.blocks.size() !=
          expected.candidate_blocks.size())
    die("returned block descriptor does not borrow the formal output");

  const std::size_t selected_rows = result.selection.selected.size();
  const std::size_t pool_rows = result.selection.pool.blocks.size();
  const std::size_t state_rows = arena.next_rows;
  const std::size_t local_after = arena.local_rows_after;
  std::string response(kVersion);
  response += " ok n=";
  response += std::to_string(selected_rows);
  response += " blocks=";
  response += std::to_string(pool_rows);
  response += flags(state_changed, workspace_changed, formal_changed,
                    trace_changed, readonly_changed, tail_intact,
                    mxcsr_changed);
  response += " ; state_position=";
  response += std::to_string(arena.state.next_position);
  segment(response, "main_packed",
          std::span<const std::uint8_t>(
              arena.main_packed.data(),
              state_rows * arena.shape.head_dim / 2),
          2);
  segment(response, "main_scales",
          std::span<const std::uint8_t>(
              arena.main_scales.data(),
              state_rows * arena.shape.head_dim / 16),
          2);
  segment(response, "index_packed",
          std::span<const std::uint8_t>(
              arena.index_packed.data(),
              state_rows * arena.shape.index_head_dim / 2),
          2);
  segment(response, "index_scales",
          std::span<const std::uint8_t>(
              arena.index_scales.data(),
              state_rows * arena.shape.index_head_dim / 32),
          2);
  segment(response, "swa",
          std::span<const std::uint16_t>(
              arena.swa.data(), local_after * arena.shape.head_dim),
          4);
  segment(response, "hidden", result.hidden_bf16, 4);
  segment(response, "current_kv", result.current_kv_bf16, 4);
  segment(response, "selected", result.selection.selected, 8);
  response += " ; pool_position=";
  response += std::to_string(result.selection.pool.position);
  response += " ; pool_visible=";
  response += std::to_string(result.selection.pool.visible_rows);
  segment(response, "blocks", result.selection.pool.blocks, 8);
  if (request.trace) {
    segment(response, "qr",
            std::span<const std::uint16_t>(arena.t_qr_bf16.data(),
                                           request.shape.q_rank),
            4);
  }
  return response;
}

}  // namespace

int main(int argc, char**) {
  if (argc != 1) die("unknown argument");

  const unsigned initial = _mm_getcsr();
  std::ios::sync_with_stdio(false);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (line.size() > kMaxRequestBytes) die("request too large");
    lines.push_back(line);
  }

  for (const std::string& request_line : lines) {
    const unsigned before = _mm_getcsr();
    Request request = parse(request_line);
    std::string response = run_request(request);
    if (_mm_getcsr() != before) die("request changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  if (_mm_getcsr() != initial) die("process changed MXCSR");
  return std::cout ? 0 : 2;
}
