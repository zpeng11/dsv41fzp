// P0054 Reuse consumption and Full publish executor. Test protocol only.
//
// One request either advances one Reuse layer over external shared material or
// one Full runtime step through the published-selection entry. The public
// full-model Reuse entry is exercised by the separate consumer; this executor
// calls the private same-core entries so bounded shapes and observations keep
// one numerical core. The composition is never reimplemented. A numeric
// rejection answers "err <kind>". --mxcsr=<mode> and --status=<hex flags> set
// the floating-point environment for every request; a request that changes
// MXCSR exits non-zero.

#include "df/attn/compressed_attention_runtime.h"
#include "df/attn/reuse_compressed_attention.h"
#include "compressed_attention_runtime_detail.h"
#include "compressed_attention_runtime_fixture.h"
#include "reuse_compressed_attention_detail.h"
#include "reuse_compressed_attention_fixture.h"

#include <algorithm>
#include <array>
#include <bit>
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

constexpr std::string_view kVersion = "reuse-compressed-attention-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{1} << 30;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "reuse_compressed_attention_exec: " << message << '\n';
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

std::size_t size_number(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<std::size_t>::max())
    die("number exceeds size_t");
  return static_cast<std::size_t>(value);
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
    die("payload length does not match shape, state and capacity");
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too wide");
    values[index] = static_cast<T>(value);
  }
}

template <class T>
void assign_prefix(std::string_view text, std::vector<T>& values,
                   std::size_t count, std::size_t width) {
  if (count > values.size()) die("state capacity is shorter than its prefix");
  if (text.size() != count * width)
    die("payload length does not match shape, state and capacity");
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too wide");
    values[index] = static_cast<T>(value);
  }
}

enum class Op { reuse, publish };

struct Request {
  Op op = Op::reuse;
  std::array<std::size_t, 8> shape{};
  std::size_t rank = 6;
  std::uint32_t position = 0;
  bool trace = false;
  std::string variant = "correct";
  std::size_t capacity_rows = 0;
  unsigned budget = 12288;
  std::array<std::string_view, 29> payload{};
  std::size_t payload_count = 0;
};

constexpr std::array<std::string_view, 11> kVariants = {{
    "correct", "bad-input", "bad-history", "bad-scale", "bad-sink",
    "bad-weight", "runtime-failure", "exhaust", "bad-pending",
    "bad-pending-phase", "bad-index-scale",
}};

bool is_variant(std::string_view value) {
  return std::find(kVariants.begin(), kVariants.end(), value) != kVariants.end();
}

constexpr std::array<std::string_view, 17> kReusePayload = {{
    "input", "swa", "main_packed", "main_scales", "selection",
    "q_norm", "kv_norm",
    "wq_a_codes", "wq_a_scales", "wq_b_codes", "wq_b_scales",
    "wkv_codes", "wkv_scales", "wo_b_codes", "wo_b_scales", "wo_a", "sink",
}};

constexpr std::array<std::string_view, 29> kPublishPayload = {{
    "input", "pending_kv", "pending_score", "main_packed", "main_scales",
    "index_packed", "index_scales", "swa",
    "compressor_wkv", "compressor_wgate", "compressor_norm",
    "kv_wk", "kv_k_norm", "q_norm", "kv_norm", "index_weights",
    "wq_a_codes", "wq_a_scales", "wq_b_codes", "wq_b_scales",
    "wkv_codes", "wkv_scales", "wo_b_codes", "wo_b_scales", "wo_a",
    "index_wq_b_codes", "index_wq_b_scales", "sink", "state_position",
}};

reuse_test::Shape parse_reuse_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 6) die("reuse shape needs D,R,A,L,G,O");
  std::array<std::size_t, 6> values{};
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::uint64_t value = number(parts[index], 10);
    if (value == 0 || value > std::numeric_limits<std::size_t>::max())
      die("shape dimension is out of range");
    values[index] = static_cast<std::size_t>(value);
  }
  const reuse_test::Shape shape{values[0], values[1], values[2],
                                values[3], values[4], values[5]};
  const bool private_shape =
      shape.dim == 32 && shape.q_rank == 32 &&
      (shape.head_dim == 64 || shape.head_dim == 96) &&
      shape.o_rank == 32 && (shape.heads == 1 || shape.heads == 2) &&
      (shape.groups == 1 || shape.groups == 2);
  if (!private_shape) die("reuse shape is outside the test protocol");
  if (shape.dim % 32 || shape.q_rank % 32 || shape.head_dim % 32 ||
      shape.head_dim < core::kRopeDim ||
      (shape.heads * shape.head_dim) % 32 ||
      (shape.heads * shape.head_dim) % shape.groups ||
      (shape.groups * shape.o_rank) % 32)
    die("shape violates component divisibility");
  return shape;
}

runtime_test::Shape parse_publish_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 8) die("publish shape needs D,R,A,L,G,O,H,I");
  std::array<std::size_t, 8> values{};
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::uint64_t value = number(parts[index], 10);
    if (value == 0 || value > std::numeric_limits<std::size_t>::max())
      die("shape dimension is out of range");
    values[index] = static_cast<std::size_t>(value);
  }
  const runtime_test::Shape shape{values[0], values[1], values[2], values[3],
                                  values[4], values[5], values[6], values[7]};
  const bool public_shape =
      shape == runtime_test::Shape{
                    attn::kCompressedAttentionDim,
                    attn::kCompressedAttentionQRank,
                    attn::kCompressedAttentionHeads,
                    attn::kCompressedAttentionHeadDim,
                    attn::kCompressedAttentionGroups,
                    attn::kCompressedAttentionORank,
                    attn::kCompressedAttentionIndexHeads,
                    attn::kCompressedAttentionIndexHeadDim};
  const bool private_shape =
      shape.dim == 32 && shape.q_rank == 32 &&
      (shape.head_dim == 64 || shape.head_dim == 96) &&
      shape.o_rank == 32 &&
      (shape.index_head_dim == 64 || shape.index_head_dim == 96) &&
      (shape.heads == 1 || shape.heads == 2) &&
      (shape.groups == 1 || shape.groups == 2) &&
      (shape.index_heads == 1 || shape.index_heads == 2);
  if (!public_shape && !private_shape)
    die("publish shape is outside the test protocol");
  if (shape.dim % 32 || shape.q_rank % 32 || shape.head_dim % 32 ||
      shape.index_head_dim % 32 || shape.head_dim < core::kRopeDim ||
      shape.index_head_dim < core::kRopeDim ||
      (shape.heads * shape.head_dim) % 32 ||
      (shape.heads * shape.head_dim) % shape.groups ||
      (shape.groups * shape.o_rank) % 32)
    die("shape violates component divisibility");
  return shape;
}

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 8 || header[0] != kVersion)
    die("expected one reuse-compressed-attention-v1 header");
  if (!header[1].starts_with("op=")) die("missing op");
  Request request;
  const auto op = header[1].substr(3);
  if (op == "reuse") request.op = Op::reuse;
  else if (op == "publish") request.op = Op::publish;
  else die("unknown op");
  if (!header[2].starts_with("shape=")) die("missing shape");
  request.rank = request.op == Op::reuse ? 6 : 8;
  if (request.op == Op::reuse) {
    const auto shape = parse_reuse_shape(header[2].substr(6));
    request.shape = {shape.dim, shape.q_rank, shape.heads, shape.head_dim,
                     shape.groups, shape.o_rank, 0, 0};
  } else {
    const auto shape = parse_publish_shape(header[2].substr(6));
    request.shape = {shape.dim, shape.q_rank, shape.heads, shape.head_dim,
                     shape.groups, shape.o_rank, shape.index_heads,
                     shape.index_head_dim};
  }
  if (!header[3].starts_with("position=")) die("missing position");
  request.position = uint32_number(header[3].substr(9));
  if (!header[4].starts_with("trace=")) die("missing trace");
  const auto trace_text = header[4].substr(6);
  if (trace_text == "0") request.trace = false;
  else if (trace_text == "1") request.trace = true;
  else die("trace must be 0 or 1");
  if (!header[5].starts_with("variant=")) die("missing variant");
  request.variant = std::string(header[5].substr(8));
  if (!is_variant(request.variant)) die("unknown variant");
  if (!header[6].starts_with("capacity=")) die("missing capacity");
  request.capacity_rows = size_number(header[6].substr(9));
  if (!header[7].starts_with("budget=")) die("missing budget");
  request.budget = unsigned_number(header[7].substr(7));

  const auto segments = split(line.substr(payload_at + 3), " ; ");
  const std::string_view* names = request.op == Op::reuse
                                      ? kReusePayload.data()
                                      : kPublishPayload.data();
  const std::size_t name_count = request.op == Op::reuse
                                     ? kReusePayload.size()
                                     : kPublishPayload.size();
  if (segments.size() != name_count) die("payload segment count differs");
  for (std::size_t index = 0; index < segments.size(); ++index) {
    const auto equal = segments[index].find('=');
    if (equal == std::string_view::npos) die("malformed payload segment");
    if (segments[index].find('=', equal + 1) != std::string_view::npos)
      die("malformed payload segment");
    if (segments[index].substr(0, equal) != names[index])
      die("payload segments are out of order");
    request.payload[index] = segments[index].substr(equal + 1);
  }
  request.payload_count = segments.size();
  return request;
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<T> values, std::size_t width) {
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

struct SelectionPayload {
  std::uint32_t position = 0;
  std::size_t visible_rows = 0;
  std::vector<std::int32_t> selected;
};

SelectionPayload parse_selection(std::string_view text) {
  if (text.size() < 16 || text.size() % 8)
    die("selection payload needs position, visible rows and 8-digit slots");
  SelectionPayload result;
  const std::uint64_t position = hex_token(text.substr(0, 8), 8);
  if (position > std::numeric_limits<std::uint32_t>::max())
    die("selection position is too wide");
  result.position = static_cast<std::uint32_t>(position);
  const std::uint64_t visible = hex_token(text.substr(8, 8), 8);
  if (visible > std::numeric_limits<std::size_t>::max())
    die("selection visible rows are too wide");
  result.visible_rows = static_cast<std::size_t>(visible);
  const std::size_t count = (text.size() - 16) / 8;
  result.selected.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(16 + index * 8, 8), 8);
    result.selected[index] =
        std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(value));
  }
  return result;
}

// ---------------------------------------------------------------- Reuse side

void load_reuse_payload(const Request& request, reuse_test::Fixture& fixture) {
  const auto& p = request.payload;
  const auto& shape = fixture.shape;
  const std::size_t head_dim = shape.head_dim;
  const std::size_t qcount = shape.heads * head_dim;

  parse_contiguous(p[0], fixture.input, shape.dim, 4);
  parse_contiguous(p[1], fixture.swa,
                   fixture.local_rows_before * head_dim, 4);
  parse_contiguous(p[2], fixture.main_packed,
                   fixture.capacity_rows * (head_dim / 2), 2);
  parse_contiguous(p[3], fixture.main_scales,
                   fixture.capacity_rows * (head_dim / 16), 2);

  const auto selection = parse_selection(p[4]);
  if (selection.selected.size() >
      fixture.selected_rows + reuse_test::kPad)
    die("selection payload exceeds the protocol capacity");
  fixture.selected.assign(fixture.selected.size(), reuse_test::kFillI32);
  std::copy(selection.selected.begin(), selection.selected.end(),
            fixture.selected.begin());
  fixture.selection_count = selection.selected.size();
  fixture.selection_position = selection.position;
  fixture.selection_visible = selection.visible_rows;

  parse_contiguous(p[5], fixture.attention.q_norm_weight, shape.q_rank, 4);
  parse_contiguous(p[6], fixture.attention.kv_norm_weight, head_dim, 4);
  parse_contiguous(p[7], fixture.attention.wq_a_codes,
                   shape.q_rank * shape.dim, 2);
  parse_contiguous(p[8], fixture.attention.wq_a_scales,
                   (shape.q_rank / 32) * (shape.dim / 32), 2);
  parse_contiguous(p[9], fixture.attention.wq_b_codes,
                   qcount * shape.q_rank, 2);
  parse_contiguous(p[10], fixture.attention.wq_b_scales,
                   (qcount / 32) * (shape.q_rank / 32), 2);
  parse_contiguous(p[11], fixture.attention.wkv_codes,
                   head_dim * shape.dim, 2);
  parse_contiguous(p[12], fixture.attention.wkv_scales,
                   (head_dim / 32) * (shape.dim / 32), 2);
  parse_contiguous(p[13], fixture.attention.wo_b_codes,
                   shape.dim * (shape.groups * shape.o_rank), 2);
  parse_contiguous(p[14], fixture.attention.wo_b_scales,
                   (shape.dim / 32) * ((shape.groups * shape.o_rank) / 32), 2);
  parse_contiguous(p[15], fixture.attention.wo_a_weight,
                   shape.o_rank * qcount, 4);
  parse_contiguous(p[16], fixture.attention.sink, shape.heads, 8);
}

void inject_reuse_environment(const Request& request,
                              reuse_test::Fixture& fixture) {
  const auto& variant = request.variant;
  if (variant == "bad-input") {
    fixture.input[0] = 0x7F80u;
  } else if (variant == "bad-history") {
    if (!fixture.swa.empty()) fixture.swa[0] = 0x7F80u;
    else if (!fixture.main_scales.empty()) fixture.main_scales[0] = 0;
    else fixture.attention.q_norm_weight[0] = 0x7F80u;
  } else if (variant == "bad-scale") {
    if (!fixture.main_scales.empty()) fixture.main_scales[0] = 0;
    else fixture.attention.q_norm_weight[0] = 0x7F80u;
  } else if (variant == "bad-sink") {
    fixture.attention.sink[0] = 0x7F800000u;
  } else if (variant == "bad-weight") {
    fixture.attention.wq_a_codes[0] = 0x7Fu;
  } else if (variant == "runtime-failure") {
    std::fill(fixture.attention.wq_a_codes.begin(),
              fixture.attention.wq_a_codes.end(), std::uint8_t{0x7E});
    std::fill(fixture.attention.wq_a_scales.begin(),
              fixture.attention.wq_a_scales.end(), std::uint8_t{0xFE});
    std::fill(fixture.attention.wkv_codes.begin(),
              fixture.attention.wkv_codes.end(), std::uint8_t{0x7E});
    std::fill(fixture.attention.wkv_scales.begin(),
              fixture.attention.wkv_scales.end(), std::uint8_t{0xFE});
  }
}

std::string run_reuse(Request& request) {
  if (request.position >= core::kRopeContext)
    die("position is outside the model context");
  const std::uint32_t fixture_position = request.position;
  const std::size_t effective_capacity =
      request.capacity_rows == 0
          ? (static_cast<std::size_t>(fixture_position) + 1) / 2
          : request.capacity_rows;

  reuse_test::Fixture fixture(
      reuse_test::Shape{request.shape[0], request.shape[1], request.shape[2],
                        request.shape[3], request.shape[4], request.shape[5]},
      fixture_position, effective_capacity);
  load_reuse_payload(request, fixture);
  inject_reuse_environment(request, fixture);

  auto history = fixture.history();
  auto selection = fixture.selection();
  auto work = fixture.workspace();
  std::span<std::uint16_t> hidden = fixture.hidden_prefix();
  std::span<std::uint16_t> current = fixture.current_prefix();
  detail::ReuseCompressedAttentionTrace trace_value{};
  if (request.trace)
    trace_value = fixture.template trace<detail::ReuseCompressedAttentionTrace>();

  const std::uint32_t call_position = request.position;
  const reuse_test::Fixture before = fixture;
  const auto shape_value =
      fixture.template shape_value<detail::ReuseCompressedAttentionShape>();
  unsigned budget = request.variant == "exhaust" ? 1 : request.budget;

  try {
    if (request.trace) {
      detail::trace_reuse_compressed_attention(
          fixture.input_span(), call_position, history, selection,
          fixture.params(), work, hidden, current, trace_value, shape_value,
          budget);
    } else {
      detail::evaluate_reuse_compressed_attention(
          fixture.input_span(), call_position, history, selection,
          fixture.params(), work, hidden, current, nullptr, shape_value,
          budget);
    }
  } catch (const std::overflow_error&) {
    return std::string(kVersion) + " err overflow_error";
  } catch (const std::invalid_argument&) {
    return std::string(kVersion) + " err invalid_argument";
  } catch (const std::runtime_error&) {
    return std::string(kVersion) + " err runtime_error";
  }

  if (request.variant != "correct") die("probe variant unexpectedly succeeded");
  if (!fixture.external_equal(before))
    die("successful Reuse call changed external read-only materials");

  std::string result(kVersion);
  result += " ok";
  segment(result, "hidden", hidden, 4);
  segment(result, "current_kv", current, 4);
  if (request.trace) {
    segment(result, "rotated_q", trace_value.rotated_q_bf16, 4);
    segment(result, "candidates", trace_value.candidates_bf16, 4);
    segment(result, "indices", trace_value.indices, 8);
    segment(result, "attention", trace_value.attention_bf16, 4);
    segment(result, "inverse", trace_value.inverse_bf16, 4);
  }
  result += fixture.tails_intact() ? " ; tail=1" : " ; tail=0";
  return result;
}

// -------------------------------------------------------------- Publish side

void load_publish_payload(const Request& request, runtime_test::Fixture& fixture,
                          std::size_t capacity_rows, std::uint32_t position) {
  const auto& p = request.payload;
  const std::size_t dim = request.shape[0];
  const std::size_t q_rank = request.shape[1];
  const std::size_t heads = request.shape[2];
  const std::size_t head_dim = request.shape[3];
  const std::size_t groups = request.shape[4];
  const std::size_t o_rank = request.shape[5];
  const std::size_t index_heads = request.shape[6];
  const std::size_t index_dim = request.shape[7];
  const std::size_t qcount = heads * head_dim;
  const std::size_t local_rows =
      std::min<std::size_t>(position, attn::kCompressedAttentionWindow - 1);
  const std::size_t middle = groups * o_rank;

  parse_contiguous(p[0], fixture.input, dim, 4);
  assign_prefix(p[1], fixture.pending_kv, head_dim, 8);
  assign_prefix(p[2], fixture.pending_score, head_dim, 8);
  parse_contiguous(p[3], fixture.main_packed,
                   capacity_rows * head_dim / 2, 2);
  parse_contiguous(p[4], fixture.main_scales,
                   capacity_rows * head_dim / 16, 2);
  parse_contiguous(p[5], fixture.index_packed,
                   capacity_rows * index_dim / 2, 2);
  parse_contiguous(p[6], fixture.index_scales,
                   capacity_rows * index_dim / 32, 2);
  assign_prefix(p[7], fixture.swa, local_rows * head_dim, 4);
  parse_contiguous(p[8], fixture.compressor_work.wkv, head_dim * dim, 4);
  parse_contiguous(p[9], fixture.compressor_work.wgate, head_dim * dim, 4);
  parse_contiguous(p[10], fixture.compressor_work.norm, head_dim, 4);
  parse_contiguous(p[11], fixture.compressed_kv_work.wk,
                   index_dim * head_dim, 4);
  parse_contiguous(p[12], fixture.compressed_kv_work.norm, index_dim, 4);
  parse_contiguous(p[13], fixture.attention.q_norm_weight, q_rank, 4);
  parse_contiguous(p[14], fixture.attention.kv_norm_weight, head_dim, 4);
  parse_contiguous(p[15], fixture.attention.index_weights_proj,
                   index_heads * dim, 4);
  parse_contiguous(p[16], fixture.attention.wq_a_codes, q_rank * dim, 2);
  parse_contiguous(p[17], fixture.attention.wq_a_scales,
                   (q_rank / 32) * (dim / 32), 2);
  parse_contiguous(p[18], fixture.attention.wq_b_codes, qcount * q_rank, 2);
  parse_contiguous(p[19], fixture.attention.wq_b_scales,
                   (qcount / 32) * (q_rank / 32), 2);
  parse_contiguous(p[20], fixture.attention.wkv_codes, head_dim * dim, 2);
  parse_contiguous(p[21], fixture.attention.wkv_scales,
                   (head_dim / 32) * (dim / 32), 2);
  parse_contiguous(p[22], fixture.attention.wo_b_codes, dim * middle, 2);
  parse_contiguous(p[23], fixture.attention.wo_b_scales,
                   (dim / 32) * (middle / 32), 2);
  parse_contiguous(p[24], fixture.attention.wo_a_weight,
                   o_rank * qcount, 4);
  parse_contiguous(p[25], fixture.attention.index_wq_b_codes,
                   index_heads * index_dim * q_rank, 2);
  parse_contiguous(p[26], fixture.attention.index_wq_b_scales,
                   (index_heads * index_dim / 32) * (q_rank / 32), 2);
  parse_contiguous(p[27], fixture.attention.sink, heads, 8);
  const std::uint64_t state_position = hex_token(p[28], 8);
  if (state_position > std::numeric_limits<std::uint32_t>::max())
    die("state_position is too wide");
  fixture.rebind_state();
  fixture.state.next_position = static_cast<std::uint32_t>(state_position);
}

void inject_publish_environment(const Request& request,
                                runtime_test::Fixture& fixture) {
  const auto& variant = request.variant;
  if (variant == "bad-input") {
    fixture.input[0] = 0x7F80u;
  } else if (variant == "bad-pending") {
    fixture.pending_kv[0] = 0x7F800000u;
  } else if (variant == "bad-pending-phase") {
    fixture.pending_kv[0] = request.position % 2 == 0 ? 0x3F800000u
                                                      : 0x7F800000u;
  } else if (variant == "bad-history") {
    if (!fixture.swa.empty()) fixture.swa[0] = 0x7F80u;
    else if (!fixture.main_scales.empty()) fixture.main_scales[0] = 0;
    else fixture.attention.q_norm_weight[0] = 0x7F80u;
  } else if (variant == "bad-scale") {
    if (!fixture.main_scales.empty()) fixture.main_scales[0] = 0;
    else if (!fixture.index_scales.empty()) fixture.index_scales[0] = 0;
    else fixture.attention.q_norm_weight[0] = 0x7F80u;
  } else if (variant == "bad-index-scale") {
    if (!fixture.index_scales.empty()) fixture.index_scales[0] = 0xFFu;
    else fixture.attention.index_wq_b_scales[0] = 0x7Fu;
  } else if (variant == "bad-sink") {
    fixture.attention.sink[0] = 0x7F800000u;
  } else if (variant == "bad-weight") {
    fixture.attention.wq_a_codes[0] = 0x7Fu;
  } else if (variant == "runtime-failure") {
    std::fill(fixture.attention.wq_a_codes.begin(),
              fixture.attention.wq_a_codes.end(), std::uint8_t{0x7E});
    std::fill(fixture.attention.wq_a_scales.begin(),
              fixture.attention.wq_a_scales.end(), std::uint8_t{0xFE});
    std::fill(fixture.attention.wkv_codes.begin(),
              fixture.attention.wkv_codes.end(), std::uint8_t{0x7E});
    std::fill(fixture.attention.wkv_scales.begin(),
              fixture.attention.wkv_scales.end(), std::uint8_t{0xFE});
  }
}

std::string run_publish(Request& request) {
  if (request.position >= core::kRopeContext)
    die("position is outside the model context");
  const std::uint32_t fixture_position = request.position;
  const std::size_t visible_capacity =
      (static_cast<std::size_t>(fixture_position) + 1) / 2;
  const std::size_t effective_capacity =
      request.capacity_rows == 0 ? visible_capacity : request.capacity_rows;
  if (effective_capacity < visible_capacity)
    die("state capacity is shorter than the visible rows");

  runtime_test::Fixture fixture(
      runtime_test::Shape{request.shape[0], request.shape[1], request.shape[2],
                          request.shape[3], request.shape[4], request.shape[5],
                          request.shape[6], request.shape[7]},
      fixture_position, effective_capacity);
  load_publish_payload(request, fixture, effective_capacity, fixture_position);
  if (fixture.state.next_position != request.position)
    die("state_position differs from the request position");
  const std::uint32_t call_position = request.position;

  attn::CompressedAttentionRuntimeState& state = fixture.state;
  attn::CompressedAttentionRuntimeParams params = fixture.params();
  attn::CompressedAttentionRuntimeWorkspace work = fixture.workspace();
  std::span<std::uint16_t> hidden = fixture.hidden_prefix();
  std::span<std::uint16_t> current = fixture.current_prefix();
  const std::size_t selected_rows =
      std::min(attn::kCompressedAttentionTopk,
               (static_cast<std::size_t>(fixture_position) + 1) / 2);
  std::vector<std::int32_t> selected_storage(
      selected_rows + runtime_test::kPad, runtime_test::kFillI32);
  std::span<std::int32_t> selected_out(selected_storage.data(),
                                       selected_storage.size());
  detail::CompressedAttentionPublishTrace trace_value{};
  if (request.trace)
    trace_value = {.latent_bf16 = {fixture.t_latent.data(),
                                   fixture.shape.head_dim}};

  inject_publish_environment(request, fixture);

  const attn::CompressedAttentionRuntimeState state_before = state;
  const runtime_test::Fixture before = fixture;
  const std::vector<std::uint16_t> latent_before = fixture.t_latent;
  const auto shape_value =
      fixture.template shape_value<detail::CompressedAttentionShape>();
  unsigned budget = request.variant == "exhaust" ? 1 : request.budget;

  attn::CompressedAttentionSelection published{};
  try {
    if (request.trace) {
      published = detail::trace_compressed_attention_step_publish(
          fixture.input_span(), call_position, state, params, work, hidden,
          current, selected_out, trace_value, shape_value, budget);
    } else {
      published = detail::evaluate_compressed_attention_step_publish(
          fixture.input_span(), call_position, state, params, work, hidden,
          current, selected_out, nullptr, shape_value, budget);
    }
  } catch (const std::overflow_error&) {
    return std::string(kVersion) + " err overflow_error";
  } catch (const std::invalid_argument&) {
    return std::string(kVersion) + " err invalid_argument";
  } catch (const std::runtime_error&) {
    return std::string(kVersion) + " err runtime_error";
  }

  if (request.variant != "correct")
    die("probe variant unexpectedly succeeded");
  if (!fixture.external_equal(before))
    die("successful published call changed external read-only materials");
  if (fixture.state.pending_kv_bits.data() != state_before.pending_kv_bits.data() ||
      fixture.state.compressed.main_packed.data() !=
          state_before.compressed.main_packed.data() ||
      fixture.state.swa_bf16.data() != state_before.swa_bf16.data())
    die("successful published call changed state span descriptors");
  const std::size_t visible_rows =
      (static_cast<std::size_t>(request.position) + 1) / 2;
  const std::size_t expected_slots =
      std::min(attn::kCompressedAttentionTopk, visible_rows);
  if (published.position != request.position ||
      published.visible_rows != visible_rows ||
      published.selected.size() != expected_slots ||
      published.selected.data() != selected_out.data())
    die("published selection does not borrow its formal output buffer");
  if (request.trace && request.position % 2 == 0 &&
      fixture.t_latent != latent_before)
    die("even-position publish changed the latent observation span");

  const bool selected_tail_intact =
      selected_out.size() >= expected_slots &&
      std::all_of(selected_out.begin() +
                      static_cast<std::ptrdiff_t>(expected_slots),
                  selected_out.end(),
                  [](std::int32_t value) {
                    return value == runtime_test::kFillI32;
                  });
  const bool tail_intact = fixture.tails_intact() && selected_tail_intact;
  std::string result(kVersion);
  result += " ok";
  const std::array<std::uint32_t, 1> state_position{state.next_position};
  segment(result, "state_position",
          std::span<const std::uint32_t>(state_position.data(),
                                         state_position.size()), 8);
  segment(result, "pending_kv",
          std::span<const std::uint32_t>(state.pending_kv_bits.data(),
                                         state.pending_kv_bits.size()), 8);
  segment(result, "pending_score",
          std::span<const std::uint32_t>(state.pending_score_bits.data(),
                                         state.pending_score_bits.size()), 8);
  const auto state_main = state.compressed.main_packed.first(
      fixture.next_rows * fixture.shape.head_dim / 2);
  const auto state_main_scales = state.compressed.main_scales.first(
      fixture.next_rows * fixture.shape.head_dim / 16);
  const auto state_index = state.compressed.index_packed.first(
      fixture.next_rows * fixture.shape.index_head_dim / 2);
  const auto state_index_scales = state.compressed.index_scales.first(
      fixture.next_rows * fixture.shape.index_head_dim / 32);
  const auto state_swa = state.swa_bf16.first(
      fixture.local_rows_after * fixture.shape.head_dim);
  segment(result, "main_packed", state_main, 2);
  segment(result, "main_scales", state_main_scales, 2);
  segment(result, "index_packed", state_index, 2);
  segment(result, "index_scales", state_index_scales, 2);
  segment(result, "swa", state_swa, 4);
  segment(result, "hidden", hidden, 4);
  segment(result, "current_kv", current, 4);
  const std::array<std::uint32_t, 1> position_value{published.position};
  segment(result, "selection_position",
          std::span<const std::uint32_t>(position_value.data(),
                                         position_value.size()), 8);
  const std::array<std::size_t, 1> visible_value{published.visible_rows};
  segment(result, "selection_visible",
          std::span<const std::size_t>(visible_value.data(),
                                       visible_value.size()), 8);
  segment(result, "selected", published.selected, 8);
  if (request.trace) {
    const std::size_t latent_size =
        request.position % 2 == 0 ? 0 : fixture.shape.head_dim;
    segment(result, "latent",
            std::span<const std::uint16_t>(trace_value.latent_bf16.data(),
                                           latent_size), 4);
  }
  result += tail_intact ? " ; tail=1" : " ; tail=0";
  return result;
}

std::string run_request(Request& request) {
  return request.op == Op::reuse ? run_reuse(request)
                                 : run_publish(request);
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
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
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
    Request request = parse(line);
    const std::string response = run_request(request);
    if (_mm_getcsr() != initial) die("request changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
