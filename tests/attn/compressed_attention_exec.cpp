// P0052 production compressed-attention executor. Test protocol only.
//
// One request evaluates one explicit-history single-token Full compressed
// attention call. The public full-model ordinary path calls the public entry;
// bounded private shapes, trace requests and capacity/domain probes call the
// private same-core entry. The composition is never reimplemented here.

#include "df/attn/compressed_attention.h"
#include "compressed_attention_detail.h"
#include "compressed_attention_fixture.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace core = df::core;
namespace detail = df::attn::detail;
using compressed_attention_test::Fixture;
using compressed_attention_test::Shape;

constexpr std::string_view kVersion = "compressed-attention-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{256} << 20;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "compressed_attention_exec: " << message << '\n';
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
    die("payload length does not match shape and position");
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
      shape == Shape{attn::kCompressedAttentionDim,
                     attn::kCompressedAttentionQRank,
                     attn::kCompressedAttentionHeads,
                     attn::kCompressedAttentionHeadDim,
                     attn::kCompressedAttentionGroups,
                     attn::kCompressedAttentionORank,
                     attn::kCompressedAttentionIndexHeads,
                     attn::kCompressedAttentionIndexHeadDim};
  const bool private_shape =
      shape.dim == 32 && shape.q_rank == 32 && shape.heads == 2 &&
      (shape.head_dim == 64 || shape.head_dim == 96) && shape.groups == 2 &&
      shape.o_rank == 32 && shape.index_heads == 2 &&
      (shape.index_head_dim == 64 || shape.index_head_dim == 96);
  if (!public_shape && !private_shape)
    die("shape is outside the test protocol");
  return shape;
}

constexpr std::array<std::string_view, 11> kVariants = {{
    "correct",   "short-hidden", "short-current", "alias-work",
    "bad-input", "bad-history",  "bad-scale",     "bad-sink",
    "bad-position", "runtime-failure", "exhaust",
}};

bool is_variant(std::string_view value) {
  return std::find(kVariants.begin(), kVariants.end(), value) != kVariants.end();
}

struct Request {
  Shape shape;
  std::uint32_t position = 0;
  bool trace = false;
  std::string variant = "correct";
  unsigned budget = 12288;
  std::array<std::string_view, 21> payload{};
};

constexpr std::array<std::string_view, 21> kPayloadNames = {{
    "input", "swa", "main_packed", "main_scales", "index_packed",
    "index_scales", "q_norm", "kv_norm", "index_weights", "wq_a_codes",
    "wq_a_scales", "wq_b_codes", "wq_b_scales", "wkv_codes", "wkv_scales",
    "wo_b_codes", "wo_b_scales", "wo_a", "index_wq_b_codes",
    "index_wq_b_scales", "sink",
}};

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 7 || header[0] != kVersion || header[1] != "op=evaluate")
    die("expected one compressed-attention-v1 evaluate header");

  Request request;
  if (!header[2].starts_with("shape=")) die("missing shape");
  request.shape = parse_shape(header[2].substr(6));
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
  if (!header[6].starts_with("budget=")) die("missing budget");
  request.budget = unsigned_number(header[6].substr(7));

  const auto segments = split(line.substr(payload_at + 3), " ; ");
  if (segments.size() != kPayloadNames.size())
    die("payload needs twenty-one segments");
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
  using U = std::make_unsigned_t<T>;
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

std::string error_response(std::string_view kind, bool workspace_changed,
                           bool formal_changed, bool trace_changed) {
  std::string result(kVersion);
  result += " err ";
  result += kind;
  result += workspace_changed ? " workspace=1" : " workspace=0";
  result += formal_changed ? " formal=1" : " formal=0";
  result += trace_changed ? " trace=1" : " trace=0";
  return result;
}

template <class T>
void assign(std::string_view text, std::vector<T>& values, std::size_t count,
            std::size_t width) {
  parse_contiguous(text, values, count, width);
}

void load_payload(const Request& request, Fixture& fixture,
                  std::uint32_t size_position) {
  const auto& p = request.payload;
  const std::size_t dim = request.shape.dim;
  const std::size_t q_rank = request.shape.q_rank;
  const std::size_t heads = request.shape.heads;
  const std::size_t head_dim = request.shape.head_dim;
  const std::size_t groups = request.shape.groups;
  const std::size_t o_rank = request.shape.o_rank;
  const std::size_t index_heads = request.shape.index_heads;
  const std::size_t index_head_dim = request.shape.index_head_dim;
  const std::size_t qcount = heads * head_dim;
  const std::size_t local_rows =
      std::min<std::size_t>(size_position, attn::kCompressedAttentionWindow - 1);
  const std::size_t compressed_rows = (static_cast<std::size_t>(size_position) + 1) / 2;
  const std::size_t middle = groups * o_rank;

  assign(p[0], fixture.input, dim, 4);
  assign(p[1], fixture.swa, local_rows * head_dim, 4);
  assign(p[2], fixture.main_packed, compressed_rows * head_dim / 2, 2);
  assign(p[3], fixture.main_scales, compressed_rows * head_dim / 16, 2);
  assign(p[4], fixture.index_packed, compressed_rows * index_head_dim / 2, 2);
  assign(p[5], fixture.index_scales, compressed_rows * index_head_dim / 32, 2);
  assign(p[6], fixture.q_norm_weight, q_rank, 4);
  assign(p[7], fixture.kv_norm_weight, head_dim, 4);
  assign(p[8], fixture.index_weights_proj, index_heads * dim, 4);
  assign(p[9], fixture.wq_a_codes, q_rank * dim, 2);
  assign(p[10], fixture.wq_a_scales, (q_rank / 32) * (dim / 32), 2);
  assign(p[11], fixture.wq_b_codes, qcount * q_rank, 2);
  assign(p[12], fixture.wq_b_scales, (qcount / 32) * (q_rank / 32), 2);
  assign(p[13], fixture.wkv_codes, head_dim * dim, 2);
  assign(p[14], fixture.wkv_scales, (head_dim / 32) * (dim / 32), 2);
  assign(p[15], fixture.wo_b_codes, dim * middle, 2);
  assign(p[16], fixture.wo_b_scales, (dim / 32) * (middle / 32), 2);
  assign(p[17], fixture.wo_a_weight, o_rank * qcount, 4);
  assign(p[18], fixture.index_wq_b_codes,
         index_heads * index_head_dim * q_rank, 2);
  assign(p[19], fixture.index_wq_b_scales,
         (index_heads * index_head_dim / 32) * (q_rank / 32), 2);
  assign(p[20], fixture.sink, heads, 8);
}

void load_payload_unknown(const Request& request, Fixture& fixture) {
  const auto& p = request.payload;
  parse_unknown(p[0], fixture.input, 4);
  parse_unknown(p[1], fixture.swa, 4);
  parse_unknown(p[2], fixture.main_packed, 2);
  parse_unknown(p[3], fixture.main_scales, 2);
  parse_unknown(p[4], fixture.index_packed, 2);
  parse_unknown(p[5], fixture.index_scales, 2);
  parse_unknown(p[6], fixture.q_norm_weight, 4);
  parse_unknown(p[7], fixture.kv_norm_weight, 4);
  parse_unknown(p[8], fixture.index_weights_proj, 4);
  parse_unknown(p[9], fixture.wq_a_codes, 2);
  parse_unknown(p[10], fixture.wq_a_scales, 2);
  parse_unknown(p[11], fixture.wq_b_codes, 2);
  parse_unknown(p[12], fixture.wq_b_scales, 2);
  parse_unknown(p[13], fixture.wkv_codes, 2);
  parse_unknown(p[14], fixture.wkv_scales, 2);
  parse_unknown(p[15], fixture.wo_b_codes, 2);
  parse_unknown(p[16], fixture.wo_b_scales, 2);
  parse_unknown(p[17], fixture.wo_a_weight, 4);
  parse_unknown(p[18], fixture.index_wq_b_codes, 2);
  parse_unknown(p[19], fixture.index_wq_b_scales, 2);
  parse_unknown(p[20], fixture.sink, 8);
}

// Payloads are consumed verbatim. Only the explicit probe variants below
// inject a local fault; the driver never has to rewrite a correct payload.
void inject_variant(const Request& request, Fixture& fixture,
                    attn::CompressedAttentionWorkspace& work,
                    std::span<std::uint16_t>& hidden,
                    std::span<std::uint16_t>& current_kv) {
  const auto& variant = request.variant;
  if (variant == "bad-input") {
    fixture.input[0] = 0x7F80u;
  } else if (variant == "bad-history") {
    if (!fixture.swa.empty()) fixture.swa[0] = 0x7F80u;
    else fixture.main_scales[0] = 0;
  } else if (variant == "bad-scale") {
    if (!fixture.main_scales.empty()) fixture.main_scales[0] = 0;
    else if (!fixture.index_scales.empty()) fixture.index_scales[0] = 0;
    else fixture.q_norm_weight[0] = 0x7F80u;
  } else if (variant == "bad-sink") {
    fixture.sink[0] = 0x7F800000u;
  } else if (variant == "runtime-failure") {
    std::fill(fixture.input.begin(), fixture.input.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(fixture.q_norm_weight.begin(), fixture.q_norm_weight.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(fixture.kv_norm_weight.begin(), fixture.kv_norm_weight.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(fixture.wq_a_codes.begin(), fixture.wq_a_codes.end(),
              std::uint8_t{0x7E});
    std::fill(fixture.wq_a_scales.begin(), fixture.wq_a_scales.end(),
              std::uint8_t{0xFE});
    std::fill(fixture.wkv_codes.begin(), fixture.wkv_codes.end(),
              std::uint8_t{0x7E});
    std::fill(fixture.wkv_scales.begin(), fixture.wkv_scales.end(),
              std::uint8_t{0xFE});
  } else if (variant == "short-hidden") {
    hidden = hidden.first(hidden.size() - 1);
  } else if (variant == "short-current") {
    current_kv = current_kv.first(current_kv.size() - 1);
  } else if (variant == "alias-work") {
    work.qr_bf16 = work.projected_q_bf16;
  }
}

std::string run_request(Request& request) {
  const bool invalid_position =
      request.position >= core::kRopeContext;
  const std::uint32_t size_position =
      invalid_position ? 0u : request.position;

  Fixture fixture(request.shape.dim, request.shape.q_rank, request.shape.heads,
                  request.shape.head_dim, request.shape.groups,
                  request.shape.o_rank, request.shape.index_heads,
                  request.shape.index_head_dim, size_position);
  if (invalid_position || request.variant == "bad-position") {
    load_payload_unknown(request, fixture);
  } else {
    load_payload(request, fixture, size_position);
  }

  attn::CompressedAttentionHistory history = fixture.history();
  attn::CompressedAttentionParams params = fixture.params();
  attn::CompressedAttentionWorkspace work = fixture.workspace();
  std::span<std::uint16_t> hidden = fixture.hidden_prefix();
  std::span<std::uint16_t> current_kv = fixture.current_prefix();
  detail::CompressedAttentionTrace trace_value{};
  if (request.trace)
    trace_value =
        fixture.template trace<detail::CompressedAttentionTrace>();

  inject_variant(request, fixture, work, hidden, current_kv);

  std::optional<Fixture> before;
  before.emplace(fixture);

  const bool public_call =
      request.shape == Shape{attn::kCompressedAttentionDim,
                             attn::kCompressedAttentionQRank,
                             attn::kCompressedAttentionHeads,
                             attn::kCompressedAttentionHeadDim,
                             attn::kCompressedAttentionGroups,
                             attn::kCompressedAttentionORank,
                             attn::kCompressedAttentionIndexHeads,
                             attn::kCompressedAttentionIndexHeadDim} &&
      !request.trace && request.variant == "correct" && request.budget == 12288;

  unsigned budget = request.budget;
  if (request.variant == "exhaust") budget = 1;

  std::string kind;
  try {
    if (public_call) {
      attn::compressed_attention(fixture.input_span(), request.position,
                                 history, params, work, hidden, current_kv);
    } else {
      detail::evaluate_compressed_attention(
          fixture.input_span(), request.position, history, params, work,
          hidden, current_kv,
          request.trace ? &trace_value : nullptr,
          fixture.template shape_value<detail::CompressedAttentionShape>(),
          budget);
    }
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from the shared core");
  }

  std::string result;
  if (!kind.empty()) {
    bool workspace_changed = false, formal_changed = false,
         trace_changed = false;
    workspace_changed = !fixture.workspace_equal(*before);
    formal_changed = !fixture.output_equal(*before);
    trace_changed = !fixture.trace_equal(*before);
    if (!fixture.tails_intact()) die("failure wrote a protected tail");
    if (formal_changed) die("failure changed formal outputs");
    if (trace_changed) die("failure changed trace observations");
    const bool external =
        request.variant == "short-hidden" || request.variant == "short-current" ||
        request.variant == "alias-work" || request.variant == "bad-input" ||
        request.variant == "bad-history" || request.variant == "bad-scale" ||
        request.variant == "bad-sink" || request.variant == "bad-position";
    if (external) {
      if (kind != "invalid_argument")
        die("external rejection raised a non-external error kind");
      if (workspace_changed) die("external rejection changed the workspace");
    }
    if (request.variant == "runtime-failure" && kind != "invalid_argument")
      die("runtime domain failure raised an unexpected error kind");
    if (request.variant == "exhaust" && kind != "runtime_error")
      die("certification exhaustion raised an unexpected error kind");
    return error_response(kind, workspace_changed, formal_changed,
                          trace_changed);
  }

  if (request.variant != "correct")
    die("probe variant unexpectedly succeeded");
  if (!fixture.readonly_equal(*before))
    die("successful call changed read-only materials");
  if (!fixture.tails_intact()) die("successful call wrote a protected tail");

  result = kVersion;
  result += " ok";
  segment(result, "hidden", std::span<const std::uint16_t>(hidden), 4);
  segment(result, "current_kv", std::span<const std::uint16_t>(current_kv), 4);
  if (request.trace) {
    const auto qwidth =
        std::span<const std::uint16_t>(trace_value.qr_bf16.data(),
                                       request.shape.q_rank);
    const auto qcount =
        std::span<const std::uint16_t>(trace_value.projected_q_bf16.data(),
                                       request.shape.heads * request.shape.head_dim);
    segment(result, "qr", qwidth, 4);
    segment(result, "projected_q", qcount, 4);
    segment(result, "projected_kv",
            std::span<const std::uint16_t>(trace_value.projected_kv_bf16.data(),
                                           request.shape.head_dim), 4);
    segment(result, "rotated_q",
            std::span<const std::uint16_t>(trace_value.rotated_q_bf16.data(),
                                           request.shape.heads * request.shape.head_dim), 4);
    segment(result, "rotated_kv",
            std::span<const std::uint16_t>(trace_value.rotated_kv_bf16.data(),
                                           request.shape.head_dim), 4);
    segment(result, "kv_codes",
            std::span<const std::uint8_t>(trace_value.kv_codes.data(),
                                          request.shape.head_dim), 2);
    segment(result, "kv_scales",
            std::span<const std::uint8_t>(trace_value.kv_scales.data(),
                                          request.shape.head_dim / 32), 2);
    const std::size_t local_rows =
        std::min<std::size_t>(request.position,
                              attn::kCompressedAttentionWindow - 1);
    const std::size_t source_rows = local_rows + 1;
    const std::size_t compressed_rows =
        (static_cast<std::size_t>(request.position) + 1) / 2;
    const std::size_t selected_rows =
        std::min(attn::kCompressedAttentionTopk, compressed_rows);
    const std::size_t slots =
        (request.position == 0 ? 1 : attn::kCompressedAttentionWindow) +
        selected_rows;
    segment(result, "selected",
            std::span<const std::int32_t>(trace_value.selected.data(),
                                          selected_rows), 8);
    segment(result, "candidates",
            std::span<const std::uint16_t>(
                trace_value.candidates_bf16.data(),
                (source_rows + selected_rows) * request.shape.head_dim), 4);
    segment(result, "indices",
            std::span<const std::int32_t>(trace_value.indices.data(), slots), 8);
    segment(result, "attention",
            std::span<const std::uint16_t>(trace_value.attention_bf16.data(),
                                           request.shape.heads * request.shape.head_dim), 4);
    segment(result, "inverse",
            std::span<const std::uint16_t>(trace_value.inverse_bf16.data(),
                                           request.shape.heads * request.shape.head_dim), 4);
  }
  return result;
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
