// P0062 production Reindex runtime-step executor. Test protocol only.
//
// One request advances one explicit single-sequence state. The full-model
// ordinary path calls the public entry; bounded private shapes, traces,
// reduced certification budgets and directed contract probes call the private
// same-core entry. State, window and formal publication are produced by the
// production transaction; this file only parses materials, applies directed
// probes and checks the returned descriptors and protected storage.
//
// Wire `reindex-runtime-v1`:
//   request : reindex-runtime-v1 op=evaluate shape=DxRxAxLxGxOxIxJ
//             position=<u32> state=<u32> trace=<0|1> variant=<name>
//             capacity=<u32> budget=<u32>
//             " : " 22 named contiguous lowercase-hex segments.
//   success : reindex-runtime-v1 ok n=<selected> <seven fixed flags>
//             ; state_position ; swa ; hidden ; current_kv ;
//             selection_position ; selection_visible ; selected [ ; qr ]
//   error   : reindex-runtime-v1 err <kind> <seven fixed flags> (no payload).
// A library rejection is a completed response (process rc 0). Protocol,
// executor and unexpected-exception faults exit 2 with empty stdout.

#include "df/attn/reindex_attention_runtime.h"
#include "reindex_attention_runtime_detail.h"
#include "reindex_attention_production_fixture.h"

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
namespace fixture = reindex_attention_test;

constexpr std::string_view kVersion = "reindex-runtime-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{512} << 20;
constexpr std::size_t kPayloadCount = 22;
constexpr unsigned kDefaultBudget = 12288;
constexpr std::size_t kWindow = attn::kReindexAttentionWindow;
constexpr std::size_t kTopk = attn::kReindexAttentionTopk;
constexpr std::size_t kBlock = attn::kCandidateBlockSize;
constexpr std::size_t kBlockCap = attn::kCandidateTopkBlocks;
constexpr std::uint32_t kMaxCapacityRows = 4096;

// The model-step wire is dominated by the output-projection and cached-weight
// hex; the cap must cover the largest p=0 request before any model step runs.
// This is a compile-time width check only; no model-sized array is built here.
constexpr std::size_t model_p0_max_wire_bytes() {
  constexpr std::size_t d = attn::kReindexAttentionDim;
  constexpr std::size_t q = attn::kReindexAttentionQRank;
  constexpr std::size_t heads = attn::kReindexAttentionHeads;
  constexpr std::size_t head_dim = attn::kReindexAttentionHeadDim;
  constexpr std::size_t groups = attn::kReindexAttentionGroups;
  constexpr std::size_t o_rank = attn::kReindexAttentionORank;
  constexpr std::size_t index_heads = attn::kReindexAttentionIndexHeads;
  constexpr std::size_t index_dim = attn::kReindexAttentionIndexHeadDim;
  constexpr std::size_t rows = 1;
  constexpr std::size_t q_count = heads * head_dim;
  constexpr std::size_t middle = groups * o_rank;
  constexpr std::size_t index_width = index_heads * index_dim;
  constexpr std::size_t segments[] = {
      d * 4,
      static_cast<std::size_t>(kMaxCapacityRows) * head_dim * 4,
      rows * (head_dim / 2) * 2,
      rows * (head_dim / 16) * 2,
      rows * (index_dim / 2) * 2,
      rows * (index_dim / 32) * 2,
      q * 4,
      head_dim * 4,
      index_heads * d * 4,
      q * d * 2,
      (q / 32) * (d / 32) * 2,
      q_count * q * 2,
      (q_count / 32) * (q / 32) * 2,
      head_dim * d * 2,
      (head_dim / 32) * (d / 32) * 2,
      d * middle * 2,
      (d / 32) * (middle / 32) * 2,
      o_rank * q_count * 4,
      index_width * q * 2,
      (index_width / 32) * (q / 32) * 2,
      heads * 8,
      8,
  };
  std::size_t total = 0;
  for (const std::size_t value : segments) total += value;
  return total;
}
static_assert(model_p0_max_wire_bytes() + (std::size_t{1} << 20) <=
                  kMaxRequestBytes,
              "model p=0 wire must fit the request cap with header slack");


[[noreturn]] void die(std::string_view message) {
  std::cerr << "reindex_attention_runtime_exec: " << message << '\n';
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

void parse_int32_unknown(std::string_view text,
                         std::vector<std::int32_t>& values) {
  if (text.size() % 8 != 0) die("block payload is not a whole number of items");
  values.resize(text.size() / 8);
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::uint64_t raw = hex_token(text.substr(index * 8, 8), 8);
    values[index] = static_cast<std::int32_t>(
        static_cast<std::uint32_t>(raw));
  }
}

struct Shape {
  std::size_t dim = 0, q_rank = 0, heads = 0, head_dim = 0, groups = 0,
              o_rank = 0, index_heads = 0, index_head_dim = 0;

  bool operator==(const Shape&) const = default;
};

fixture::Shape fixture_shape(const Shape& shape) {
  return {shape.dim, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
          shape.o_rank, shape.index_heads, shape.index_head_dim};
}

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
      shape == Shape{attn::kReindexAttentionDim,
                     attn::kReindexAttentionQRank,
                     attn::kReindexAttentionHeads,
                     attn::kReindexAttentionHeadDim,
                     attn::kReindexAttentionGroups,
                     attn::kReindexAttentionORank,
                     attn::kReindexAttentionIndexHeads,
                     attn::kReindexAttentionIndexHeadDim};
  const bool private_shape =
      shape.dim == 32 && shape.q_rank == 32 &&
      (shape.heads == 1 || shape.heads == 2) &&
      (shape.head_dim == 64 || shape.head_dim == 96) && shape.groups == 2 &&
      shape.o_rank == 32 &&
      (shape.index_heads == 1 || shape.index_heads == 2) &&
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
    "index_scales", "q_norm", "kv_norm", "index_weights", "wq_a_codes",
    "wq_a_scales", "wq_b_codes", "wq_b_scales", "wkv_codes", "wkv_scales",
    "wo_b_codes", "wo_b_scales", "wo_a", "index_wq_b_codes",
    "index_wq_b_scales", "sink", "blocks",
}};

constexpr std::array<std::string_view, 26> kRejectVariants = {{
    "bad-input", "bad-history", "bad-scale", "bad-index-scale", "bad-sink",
    "bad-weight", "bad-position", "bad-state-position", "bad-metadata",
    "short-state-swa", "short-hidden", "short-current", "short-selected",
    "alias-work", "alias-selected", "alias-out", "alias-state",
    "stale-pool", "bad-pool-visible", "bad-pool-count", "bad-pool-duplicate",
    "bad-pool-descending", "bad-pool-out-of-range", "bad-pool-negative",
    "bad-pool-latest", "exhaust",
}};

constexpr std::array<std::string_view, 2> kSuccessVariants = {{
    "correct", "poison-tail",
}};

constexpr std::array<std::string_view, 3> kRuntimeVariants = {{
    "runtime-failure", "late-failure", "exhaust",
}};

template <class Array>
bool contains(const Array& values, std::string_view value) {
  return std::find(values.begin(), values.end(), value) != values.end();
}

bool is_success_variant(std::string_view variant) {
  return contains(kSuccessVariants, variant);
}

bool is_runtime_variant(std::string_view variant) {
  return contains(kRuntimeVariants, variant);
}

bool is_reject_variant(std::string_view variant) {
  return contains(kRejectVariants, variant) ||
         variant == "runtime-failure" || variant == "late-failure";
}

bool is_pool_variant(std::string_view variant) {
  return variant == "stale-pool" || variant.starts_with("bad-pool-");
}

bool is_external_variant(std::string_view variant) {
  return is_reject_variant(variant) && !is_runtime_variant(variant);
}

bool is_variant(std::string_view value) {
  return is_success_variant(value) || is_reject_variant(value);
}

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 9 || header[0] != kVersion ||
      header[1] != "op=evaluate")
    die("expected one reindex-runtime-v1 evaluate header");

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
  if (request.capacity == 0 || request.capacity > kMaxCapacityRows)
    die("capacity is outside the test protocol");
  if (!header[8].starts_with("budget=")) die("missing budget");
  request.budget = unsigned_number(header[8].substr(7));

  const auto segments = split(line.substr(payload_at + 3), " ; ");
  if (segments.size() != kPayloadCount)
    die("payload needs twenty-two segments");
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

std::size_t div_ceil(std::size_t value, std::size_t divisor) {
  return value / divisor + (value % divisor != 0);
}

// One request arena. The accepted fixture supplies encoded materials, the
// Reindex workspace and the parameter construction; this wrapper adds only
// the caller-owned state window, independent staged/out buffers and the single
// qr observation.
struct Scene {
  fixture::Shape shape;
  std::uint32_t position;
  std::uint32_t state_position;
  std::size_t capacity_rows;
  std::size_t rows;
  std::size_t old_rows;
  std::size_t next_local;
  fixture::Inputs inputs;
  fixture::Arena arena;
  std::vector<std::uint16_t> window;
  std::vector<std::uint16_t> staged_hidden, staged_current, trace_qr;
  std::vector<std::int32_t> staged_selected;

  Scene(const Shape& shape_value, std::uint32_t position_value,
        std::uint32_t state_position_value, std::uint32_t capacity,
        std::vector<std::int32_t> blocks)
      : shape(fixture_shape(shape_value)),
        position(position_value),
        state_position(state_position_value),
        capacity_rows(capacity),
        rows(static_cast<std::size_t>(position_value) + 1),
        old_rows(std::min<std::size_t>(position_value, kWindow - 1)),
        next_local(std::min<std::size_t>(rows, kWindow - 1)),
        inputs(shape, position, std::move(blocks)),
        arena(inputs) {
    window.assign(capacity_rows * shape.head_dim, fixture::kFill16);
    staged_hidden.assign(shape.dim + fixture::kPad, fixture::kFill16);
    staged_current.assign(shape.head_dim + fixture::kPad, fixture::kFill16);
    staged_selected.assign(
        std::min<std::size_t>(kTopk, rows) + fixture::kPad, fixture::kFillI32);
    trace_qr.assign(shape.q_rank + fixture::kPad, fixture::kFill16);
  }

  std::size_t head_dim() const { return shape.head_dim; }
  std::size_t index_dim() const { return shape.index_head_dim; }
  std::size_t q_count() const { return shape.heads * shape.head_dim; }
  std::size_t index_width() const {
    return shape.index_heads * shape.index_head_dim;
  }
  std::size_t middle() const { return shape.groups * shape.o_rank; }
  std::size_t selected_rows() const {
    return std::min<std::size_t>(kTopk, rows);
  }
  std::size_t block_count() const { return div_ceil(rows, kBlock); }
  std::size_t pool_capacity() const {
    return std::min<std::size_t>(kBlockCap, block_count());
  }

  std::span<const std::uint16_t> input_span() const {
    return {inputs.input.data(), shape.dim};
  }

  template <class ShapeT>
  ShapeT shape_value() const {
    return {shape.dim, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
            shape.o_rank, shape.index_heads, shape.index_head_dim};
  }
};

void load_payload(const Request& request, Scene& scene) {
  const auto& p = request.payload;
  const std::size_t d = scene.shape.dim, q = scene.shape.q_rank;
  const std::size_t l = scene.head_dim(), i = scene.index_dim();
  const std::size_t rows = scene.rows;
  const std::size_t q_count = scene.q_count();
  const std::size_t index_width = scene.index_width();
  const std::size_t middle = scene.middle();

  parse_contiguous(p[0], scene.inputs.input, d, 4);
  parse_contiguous(p[1], scene.window,
                   scene.capacity_rows * l, 4);
  parse_contiguous(p[2], scene.inputs.main_packed, rows * (l / 2), 2);
  parse_contiguous(p[3], scene.inputs.main_scales, rows * (l / 16), 2);
  parse_contiguous(p[4], scene.inputs.index_packed, rows * (i / 2), 2);
  parse_contiguous(p[5], scene.inputs.index_scales, rows * (i / 32), 2);
  parse_contiguous(p[6], scene.inputs.q_norm_weight, q, 4);
  parse_contiguous(p[7], scene.inputs.kv_norm_weight, l, 4);
  parse_contiguous(p[8], scene.inputs.index_weights_proj,
                   scene.shape.index_heads * d, 4);
  parse_contiguous(p[9], scene.inputs.wq_a_codes, q * d, 2);
  parse_contiguous(p[10], scene.inputs.wq_a_scales,
                   (q / 32) * (d / 32), 2);
  parse_contiguous(p[11], scene.inputs.wq_b_codes, q_count * q, 2);
  parse_contiguous(p[12], scene.inputs.wq_b_scales,
                   (q_count / 32) * (q / 32), 2);
  parse_contiguous(p[13], scene.inputs.wkv_codes, l * d, 2);
  parse_contiguous(p[14], scene.inputs.wkv_scales,
                   (l / 32) * (d / 32), 2);
  parse_contiguous(p[15], scene.inputs.wo_b_codes, d * middle, 2);
  parse_contiguous(p[16], scene.inputs.wo_b_scales,
                   (d / 32) * (middle / 32), 2);
  parse_contiguous(p[17], scene.inputs.wo_a_weight,
                   scene.shape.o_rank * q_count, 4);
  parse_contiguous(p[18], scene.inputs.index_wq_b_codes,
                   index_width * q, 2);
  parse_contiguous(p[19], scene.inputs.index_wq_b_scales,
                   (index_width / 32) * (q / 32), 2);
  parse_contiguous(p[20], scene.inputs.sink, scene.shape.heads, 8);
}

void inject_environment(std::string_view variant, Scene& scene) {
  if (variant == "runtime-failure") {
    std::fill(scene.inputs.input.begin(), scene.inputs.input.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(scene.inputs.q_norm_weight.begin(),
              scene.inputs.q_norm_weight.end(), std::uint16_t{0x7F7Fu});
    std::fill(scene.inputs.kv_norm_weight.begin(),
              scene.inputs.kv_norm_weight.end(), std::uint16_t{0x7F7Fu});
    std::fill(scene.inputs.wq_a_codes.begin(), scene.inputs.wq_a_codes.end(),
              std::uint8_t{0x7E});
    std::fill(scene.inputs.wq_a_scales.begin(),
              scene.inputs.wq_a_scales.end(), std::uint8_t{0xFE});
  } else if (variant == "late-failure") {
    std::fill(scene.inputs.wo_a_weight.begin(),
              scene.inputs.wo_a_weight.end(), std::uint16_t{0x7F7Fu});
    std::fill(scene.inputs.wo_b_codes.begin(), scene.inputs.wo_b_codes.end(),
              std::uint8_t{0x7E});
    std::fill(scene.inputs.wo_b_scales.begin(),
              scene.inputs.wo_b_scales.end(), std::uint8_t{0xFE});
  }
}

void apply_block_variant(std::string_view variant, Scene& scene) {
  if (!is_pool_variant(variant) || variant == "stale-pool" ||
      variant == "bad-pool-visible")
    return;
  auto& blocks = scene.inputs.blocks;
  if (blocks.empty()) return;
  const auto latest = static_cast<std::int32_t>((scene.rows - 1) / kBlock);
  if (variant == "bad-pool-count") {
    blocks.pop_back();
  } else if (variant == "bad-pool-duplicate") {
    if (blocks.size() > 1) blocks.back() = blocks[blocks.size() - 2];
  } else if (variant == "bad-pool-descending") {
    if (blocks.size() > 1)
      std::swap(blocks[blocks.size() - 1], blocks[blocks.size() - 2]);
  } else if (variant == "bad-pool-out-of-range") {
    blocks.back() = static_cast<std::int32_t>(scene.block_count());
  } else if (variant == "bad-pool-negative") {
    blocks.front() = -1;
  } else if (variant == "bad-pool-latest") {
    blocks.back() = latest - 1;
  }
}

struct Probes {
  attn::ReindexAttentionRuntimeState state;
  attn::ReindexAttentionSharedHistory shared;
  attn::CandidatePool pool;
  attn::ReindexAttentionRuntimeWorkspace work;
  attn::ReindexAttentionBuffers out;
  detail::ReindexAttentionRuntimeTrace trace;
};

void apply_descriptor_variant(std::string_view variant, Scene& scene,
                              Probes& probes) {
  if (variant == "bad-metadata") {
    const std::size_t required =
        scene.rows * (scene.head_dim() / 2);
    probes.shared.main_packed =
        probes.shared.main_packed.first(required - 1);
  } else if (variant == "short-state-swa") {
    const std::size_t required = scene.old_rows * scene.head_dim();
    if (required > 0)
      probes.state.swa_bf16 = probes.state.swa_bf16.first(required - 1);
  } else if (variant == "short-hidden") {
    probes.out.hidden_bf16 =
        probes.out.hidden_bf16.first(probes.out.hidden_bf16.size() - 1);
  } else if (variant == "short-current") {
    probes.out.current_kv_bf16 =
        probes.out.current_kv_bf16.first(
            probes.out.current_kv_bf16.size() - 1);
  } else if (variant == "short-selected") {
    probes.out.selected =
        probes.out.selected.first(probes.out.selected.size() - 1);
  } else if (variant == "alias-work") {
    probes.work.attention.hidden_bf16 =
        probes.work.attention.current_kv_bf16;
  } else if (variant == "alias-selected") {
    probes.out.selected = probes.work.staged.selected;
  } else if (variant == "alias-out") {
    probes.out.hidden_bf16 = probes.out.current_kv_bf16;
  } else if (variant == "alias-state") {
    probes.state.swa_bf16 = std::span<std::uint16_t>(
        scene.arena.candidates_bf16).first(
        scene.capacity_rows * scene.head_dim());
  } else if (variant == "stale-pool") {
    if (probes.pool.position != 0) probes.pool.position -= 1;
    else probes.pool.visible_rows = probes.pool.visible_rows > 0
                                        ? probes.pool.visible_rows - 1
                                        : 0;
  } else if (variant == "bad-pool-visible") {
    if (probes.pool.visible_rows > 0) probes.pool.visible_rows -= 1;
  }
}

bool window_tail_intact(const Scene& scene, std::uint16_t fill,
                        std::size_t used_rows) {
  const std::size_t used = used_rows * scene.head_dim();
  return used <= scene.window.size() &&
         std::all_of(scene.window.begin() +
                         static_cast<std::ptrdiff_t>(used),
                     scene.window.end(),
                     [fill](std::uint16_t value) { return value == fill; });
}

bool staged_tails_intact(const Scene& scene) {
  return fixture::tail_is(scene.staged_hidden, scene.shape.dim,
                          fixture::kFill16) &&
         fixture::tail_is(scene.staged_current, scene.shape.head_dim,
                          fixture::kFill16) &&
         fixture::tail_is(scene.staged_selected, scene.selected_rows(),
                          fixture::kFillI32) &&
         fixture::tail_is(scene.trace_qr, scene.shape.q_rank,
                          fixture::kFill16);
}

bool protected_tails_intact(const Scene& scene, std::uint16_t fill,
                            std::size_t used_rows) {
  return scene.arena.tails_intact() && staged_tails_intact(scene) &&
         window_tail_intact(scene, fill, used_rows);
}

bool staged_equal(const Scene& scene,
                  const std::vector<std::uint16_t>& hidden,
                  const std::vector<std::uint16_t>& current,
                  const std::vector<std::int32_t>& selected) {
  return scene.staged_hidden == hidden &&
         scene.staged_current == current &&
         scene.staged_selected == selected;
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

std::string run_request(Request& request) {
  const bool valid_position = request.position < core::kRopeContext;
  const std::uint32_t size_position = valid_position ? request.position : 0u;
  const std::size_t size_rows = static_cast<std::size_t>(size_position) + 1;
  const std::size_t expected_blocks = std::min<std::size_t>(
      kBlockCap, div_ceil(size_rows, kBlock));

  std::vector<std::int32_t> blocks;
  parse_int32_unknown(request.payload[21], blocks);
  if (!is_pool_variant(request.variant) &&
      blocks.size() != expected_blocks)
    die("block count does not match position");

  Scene scene(request.shape, size_position, request.state_position,
              request.capacity, std::move(blocks));
  load_payload(request, scene);
  inject_environment(request.variant, scene);
  apply_block_variant(request.variant, scene);

  const std::size_t l = scene.head_dim();
  const std::size_t q = scene.shape.q_rank;
  const std::uint16_t tail_fill =
      request.variant == "poison-tail" ? std::uint16_t{0x7F7Fu}
                                       : fixture::kFill16;

  Probes probes{
      attn::ReindexAttentionRuntimeState{
          request.state_position,
          std::span<std::uint16_t>(scene.window)
              .first(scene.capacity_rows * l)},
      attn::ReindexAttentionSharedHistory{
          scene.inputs.main_packed, scene.inputs.main_scales,
          {scene.inputs.index_packed, scene.inputs.index_scales}},
      attn::CandidatePool{request.position, scene.rows, scene.inputs.blocks},
      attn::ReindexAttentionRuntimeWorkspace{
          scene.arena.workspace_exact(),
          {scene.staged_hidden, scene.staged_current, scene.staged_selected}},
      attn::ReindexAttentionBuffers{
          std::span<std::uint16_t>(scene.arena.hidden_out.data(),
                                   scene.shape.dim),
          std::span<std::uint16_t>(scene.arena.current_kv_out.data(),
                                   scene.shape.head_dim),
          std::span<std::int32_t>(scene.arena.selected_out.data(),
                                  scene.selected_rows())},
      detail::ReindexAttentionRuntimeTrace{
          std::span<std::uint16_t>(scene.trace_qr).first(q)},
  };
  apply_descriptor_variant(request.variant, scene, probes);

  const attn::ReindexAttentionParams params = scene.inputs.params();
  const fixture::Inputs before_inputs = scene.inputs;
  const fixture::Arena before_arena = scene.arena;
  const std::vector<std::uint16_t> before_state(
      probes.state.swa_bf16.begin(), probes.state.swa_bf16.end());
  const std::vector<std::uint16_t> before_window = scene.window;
  const std::uint32_t before_position = probes.state.next_position;
  const std::vector<std::uint16_t> before_staged_hidden = scene.staged_hidden;
  const std::vector<std::uint16_t> before_staged_current =
      scene.staged_current;
  const std::vector<std::int32_t> before_staged_selected =
      scene.staged_selected;
  const std::vector<std::uint16_t> before_trace = scene.trace_qr;
  const auto* state_data = probes.state.swa_bf16.data();
  const std::size_t state_size = probes.state.swa_bf16.size();

  const bool public_call =
      request.shape == Shape{attn::kReindexAttentionDim,
                             attn::kReindexAttentionQRank,
                             attn::kReindexAttentionHeads,
                             attn::kReindexAttentionHeadDim,
                             attn::kReindexAttentionGroups,
                             attn::kReindexAttentionORank,
                             attn::kReindexAttentionIndexHeads,
                             attn::kReindexAttentionIndexHeadDim} &&
      !request.trace && request.variant == "correct" &&
      request.budget == kDefaultBudget;

  const unsigned before_csr = _mm_getcsr();
  attn::ReindexAttentionResult result{};
  std::string kind;
  try {
    if (public_call) {
      result = attn::reindex_attention_step(
          scene.input_span(), request.position, probes.state, probes.shared,
          probes.pool, params, probes.work, probes.out);
    } else if (request.trace) {
      result = detail::trace_reindex_attention_step(
          scene.input_span(), request.position, probes.state, probes.shared,
          probes.pool, params, probes.work, probes.out, probes.trace,
          scene.shape_value<detail::ReindexAttentionShape>(),
          request.budget);
    } else {
      result = detail::evaluate_reindex_attention_step(
          scene.input_span(), request.position, probes.state, probes.shared,
          probes.pool, params, probes.work, probes.out, nullptr,
          scene.shape_value<detail::ReindexAttentionShape>(),
          request.budget);
    }
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from Reindex runtime production");
  }
  const bool mxcsr_changed = _mm_getcsr() != before_csr;
  if (mxcsr_changed) die("Reindex runtime call changed MXCSR");

  if (probes.state.swa_bf16.data() != state_data ||
      probes.state.swa_bf16.size() != state_size)
    die("runtime entry replaced a state span descriptor");

  const bool readonly_changed = !scene.inputs.readonly_equal(before_inputs);
  const bool state_changed =
      probes.state.next_position != before_position ||
      scene.window != before_window ||
      !std::equal(probes.state.swa_bf16.begin(),
                  probes.state.swa_bf16.end(), before_state.begin(),
                  before_state.end());
  const bool workspace_changed =
      !scene.arena.workspace_equal(before_arena) ||
      !staged_equal(scene, before_staged_hidden, before_staged_current,
                    before_staged_selected);
  const bool formal_changed = !scene.arena.output_equal(before_arena);
  const bool trace_changed = scene.trace_qr != before_trace;
  const std::size_t protected_rows =
      kind.empty() ? scene.next_local : scene.old_rows;
  const bool tail_intact =
      protected_tails_intact(scene, tail_fill, protected_rows);

  if (!kind.empty()) {
    if (is_success_variant(request.variant))
      die("success variant was rejected");
    if (is_external_variant(request.variant) &&
        kind != "invalid_argument")
      die("external rejection raised a non-external error kind");
    if (request.variant == "exhaust" && kind == "invalid_argument")
      die("certification exhaustion raised an invalid_argument");
    if (state_changed) die("failure changed the committed state");
    if (readonly_changed) die("failure changed read-only materials");
    if (!tail_intact) die("failure wrote a protected tail");
    if (formal_changed) die("failure changed formal outputs");
    if (trace_changed) die("failure changed trace observations");
    if (is_external_variant(request.variant) && workspace_changed)
      die("external rejection changed the workspace");
    return error_response(kind, state_changed, workspace_changed,
                          formal_changed, trace_changed, readonly_changed,
                          tail_intact, mxcsr_changed);
  }

  if (!is_success_variant(request.variant))
    die("rejection variant unexpectedly succeeded");
  if (readonly_changed) die("successful call changed read-only materials");
  if (!tail_intact) die("successful call wrote a protected tail");
  if (!state_changed) die("successful call did not commit the state");
  if (!formal_changed) die("successful call did not commit formal outputs");
  if (trace_changed != request.trace)
    die("successful call trace write flag differs");
  if (probes.state.next_position != request.position + 1u)
    die("successful call did not advance next_position");

  const attn::ReindexAttentionBuffers expected = probes.out;
  if (result.hidden_bf16.data() != expected.hidden_bf16.data() ||
      result.hidden_bf16.size() != expected.hidden_bf16.size())
    die("returned hidden descriptor does not borrow the formal output");
  if (result.current_kv_bf16.data() != expected.current_kv_bf16.data() ||
      result.current_kv_bf16.size() != expected.current_kv_bf16.size())
    die("returned current_kv descriptor does not borrow the formal output");
  if (result.selection.selected.data() != expected.selected.data() ||
      result.selection.selected.size() != expected.selected.size())
    die("returned selected descriptor does not borrow the formal output");
  if (result.selection.position != request.position ||
      result.selection.visible_rows != scene.rows)
    die("returned selection position or visible rows differ");

  const std::size_t selected_rows = result.selection.selected.size();
  std::string response(kVersion);
  response += " ok n=";
  response += std::to_string(selected_rows);
  response += flags(state_changed, workspace_changed, formal_changed,
                    trace_changed, readonly_changed, tail_intact,
                    mxcsr_changed);
  response += " ; state_position=";
  response += std::to_string(probes.state.next_position);
  segment(response, "swa",
          std::span<const std::uint16_t>(
              probes.state.swa_bf16.data(),
              scene.next_local * scene.head_dim()),
          4);
  segment(response, "hidden", result.hidden_bf16, 4);
  segment(response, "current_kv", result.current_kv_bf16, 4);
  response += " ; selection_position=";
  response += std::to_string(result.selection.position);
  response += " ; selection_visible=";
  response += std::to_string(result.selection.visible_rows);
  segment(response, "selected", result.selection.selected, 8);
  if (request.trace)
    segment(response, "qr",
            std::span<const std::uint16_t>(scene.trace_qr.data(), q), 4);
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
