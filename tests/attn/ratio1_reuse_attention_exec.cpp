// P0060 ratio-1 Reuse consumption executor. Test protocol only.
//
// One request runs one ratio-1 Reuse layer over externally supplied shared main
// rows and a passive formal selection. The private same-core entry is called so
// bounded shapes and observations keep one numerical core. Selection producers,
// Full/Reindex adaptation, composition and commit order are never
// reimplemented here.

#include "df/attn/ratio1_reuse_attention.h"
#include "df/core/rope.h"

#include "ratio1_reuse_attention_detail.h"
#include "ratio1_reuse_attention_fixture.h"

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
namespace fixture = ratio1_reuse_test;

constexpr std::string_view kVersion = "ratio1-reuse-attention-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{1} << 30;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "ratio1_reuse_attention_exec: " << message << '\n';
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
    die("payload length does not match shape and selection");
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
    die("payload length does not match shape and selection");
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too wide");
    values[index] = static_cast<T>(value);
  }
}

struct Request {
  std::size_t dim = 0, q_rank = 0, heads = 0, head_dim = 0, groups = 0,
              o_rank = 0;
  std::uint32_t position = 0;
  bool trace = false;
  std::string variant = "correct";
  unsigned budget = 12288;
  std::array<std::string_view, 17> payload{};
};

constexpr std::array<std::string_view, 32> kVariants = {{
    "correct", "bad-input", "bad-history", "bad-scale", "bad-sink",
    "bad-weight", "bad-position", "bad-selection-position",
    "bad-selection-visible", "bad-selection-short", "bad-selection-long",
    "bad-slot", "bad-order", "short-history", "short-swa",
    "short-main-packed", "short-main-scales", "short-selected", "short-hidden",
    "short-current", "short-work-candidates", "short-work-indices",
    "short-work-attention", "short-work-inverse", "short-work-hidden",
    "alias-work", "short-wo-a", "short-wo-b-codes", "short-sink",
    "runtime-failure", "exhaust", "unselected-illegal-scale",
}};

bool is_variant(std::string_view value) {
  return std::find(kVariants.begin(), kVariants.end(), value) != kVariants.end();
}

constexpr std::array<std::string_view, 17> kPayload = {{
    "input", "swa", "main_packed", "main_scales", "selection",
    "q_norm", "kv_norm",
    "wq_a_codes", "wq_a_scales", "wq_b_codes", "wq_b_scales",
    "wkv_codes", "wkv_scales", "wo_b_codes", "wo_b_scales", "wo_a", "sink",
}};

fixture::Shape parse_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 6) die("reuse shape needs D,R,A,L,G,O");
  std::array<std::size_t, 6> values{};
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::uint64_t value = number(parts[index], 10);
    if (value == 0 || value > std::numeric_limits<std::size_t>::max())
      die("shape dimension is out of range");
    values[index] = static_cast<std::size_t>(value);
  }
  const fixture::Shape shape{values[0], values[1], values[2],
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

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 7 || header[0] != kVersion)
    die("expected one ratio1-reuse-attention-v1 header");
  if (!header[1].starts_with("op=")) die("missing op");
  if (header[1].substr(3) != "reuse") die("unknown op");
  if (!header[2].starts_with("shape=")) die("missing shape");
  const auto shape = parse_shape(header[2].substr(6));
  if (!header[3].starts_with("position=")) die("missing position");
  Request request;
  request.dim = shape.dim;
  request.q_rank = shape.q_rank;
  request.heads = shape.heads;
  request.head_dim = shape.head_dim;
  request.groups = shape.groups;
  request.o_rank = shape.o_rank;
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
  if (segments.size() != kPayload.size()) die("payload segment count differs");
  for (std::size_t index = 0; index < segments.size(); ++index) {
    const auto equal = segments[index].find('=');
    if (equal == std::string_view::npos) die("malformed payload segment");
    if (segments[index].find('=', equal + 1) != std::string_view::npos)
      die("malformed payload segment");
    if (segments[index].substr(0, equal) != kPayload[index])
      die("payload segments are out of order");
    request.payload[index] = segments[index].substr(equal + 1);
  }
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

std::string error_response(std::string_view kind, bool workspace_changed,
                           bool formal_changed, bool trace_changed,
                           bool tail_intact) {
  std::string result(kVersion);
  result += " err ";
  result += kind;
  result += " state=0";
  result += workspace_changed ? " workspace=1" : " workspace=0";
  result += formal_changed ? " formal=1" : " formal=0";
  result += trace_changed ? " trace=1" : " trace=0";
  result += tail_intact ? " tail=1" : " tail=0";
  return result;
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

void load_payload(const Request& request, fixture::Fixture& value) {
  const auto& p = request.payload;
  const auto& shape = value.shape;
  const std::size_t head_dim = shape.head_dim;
  const std::size_t qcount = shape.heads * head_dim;
  auto& base = value.base;

  assign_prefix(p[0], value.input, shape.dim, 4);
  assign_prefix(p[1], value.swa, value.local_rows * head_dim, 4);
  assign_prefix(p[2], value.main_packed, value.rows * (head_dim / 2), 2);
  assign_prefix(p[3], value.main_scales, value.rows * (head_dim / 16), 2);

  const auto selection = parse_selection(p[4]);
  if (selection.selected.size() > value.selected_rows +
                                     fixture::kPad)
    die("selection payload exceeds the protocol capacity");
  std::fill(value.selected.begin(), value.selected.end(), fixture::kFillI32);
  std::copy(selection.selected.begin(), selection.selected.end(),
            value.selected.begin());
  value.selection_count = selection.selected.size();
  value.selection_position = selection.position;
  value.selection_visible = selection.visible_rows;

  parse_contiguous(p[5], base.q_norm_weight, shape.q_rank, 4);
  parse_contiguous(p[6], base.kv_norm_weight, head_dim, 4);
  parse_contiguous(p[7], base.wq_a_codes, shape.q_rank * shape.dim, 2);
  parse_contiguous(p[8], base.wq_a_scales,
                   (shape.q_rank / 32) * (shape.dim / 32), 2);
  parse_contiguous(p[9], base.wq_b_codes, qcount * shape.q_rank, 2);
  parse_contiguous(p[10], base.wq_b_scales,
                   (qcount / 32) * (shape.q_rank / 32), 2);
  parse_contiguous(p[11], base.wkv_codes, head_dim * shape.dim, 2);
  parse_contiguous(p[12], base.wkv_scales,
                   (head_dim / 32) * (shape.dim / 32), 2);
  parse_contiguous(p[13], base.wo_b_codes,
                   shape.dim * (shape.groups * shape.o_rank), 2);
  parse_contiguous(p[14], base.wo_b_scales,
                   (shape.dim / 32) * ((shape.groups * shape.o_rank) / 32), 2);
  parse_contiguous(p[15], base.wo_a_weight,
                   shape.o_rank * qcount, 4);
  parse_contiguous(p[16], base.sink, shape.heads, 8);
}

void inject_environment(const Request& request, fixture::Fixture& value) {
  const auto& variant = request.variant;
  auto& base = value.base;
  if (variant == "bad-input") {
    value.input[0] = 0x7F80u;
  } else if (variant == "bad-history") {
    value.swa[0] = 0x7F80u;
  } else if (variant == "bad-scale") {
    value.main_scales[0] = 0;
  } else if (variant == "bad-sink") {
    base.sink[0] = 0x7F800000u;
  } else if (variant == "bad-weight") {
    base.wq_a_codes[0] = 0x7Fu;
  } else if (variant == "bad-selection-position") {
    value.selection_position += 1;
  } else if (variant == "bad-selection-visible") {
    value.selection_visible += 1;
  } else if (variant == "bad-selection-short") {
    if (value.selection_count == 0)
      die("bad-selection-short needs at least one slot");
    value.selection_count -= 1;
  } else if (variant == "bad-selection-long") {
    if (value.selection_count >= value.selected.size())
      die("bad-selection-long exceeds the protocol buffer");
    value.selection_count += 1;
  } else if (variant == "bad-slot") {
    if (value.selection_count == 0) die("bad-slot needs at least one slot");
    value.selected[0] = static_cast<std::int32_t>(value.selection_visible);
  } else if (variant == "bad-order") {
    if (value.selection_count < 2) die("bad-order needs two slots");
    value.selected[1] = value.selected[0];
  } else if (variant == "runtime-failure") {
    std::fill(base.wq_a_codes.begin(), base.wq_a_codes.end(),
              std::uint8_t{0x7E});
    std::fill(base.wq_a_scales.begin(), base.wq_a_scales.end(),
              std::uint8_t{0xFE});
    std::fill(base.wkv_codes.begin(), base.wkv_codes.end(),
              std::uint8_t{0x7E});
    std::fill(base.wkv_scales.begin(), base.wkv_scales.end(),
              std::uint8_t{0xFE});
  } else if (variant == "unselected-illegal-scale") {
    if (value.selection_count == 0 || value.selected[0] == 0)
      die("unselected-illegal-scale needs a positive first selected slot");
    value.main_scales[0] = 0;
  }
}

std::string run(Request& request) {
  const bool bad_position = request.position >= core::kRopeContext ||
                            request.variant == "bad-position";
  const std::uint32_t fixture_position = bad_position ? 0u : request.position;
  const fixture::Shape shape{request.dim, request.q_rank, request.heads,
                             request.head_dim, request.groups, request.o_rank};
  fixture::Fixture value(shape, fixture_position);
  load_payload(request, value);
  inject_environment(request, value);

  auto history = value.history();
  auto selection = value.selection();
  auto params = value.params();
  auto work = value.workspace();
  std::span<std::uint16_t> hidden = value.hidden_prefix();
  std::span<std::uint16_t> current = value.current_prefix();
  detail::Ratio1ReuseAttentionTrace trace_value{};
  if (request.trace)
    trace_value = value.template trace<detail::Ratio1ReuseAttentionTrace>();

  const auto& variant = request.variant;
  if (variant == "short-history") {
    if (history.swa_bf16.empty()) die("short-history needs a local row");
    history.swa_bf16 = history.swa_bf16.first(history.swa_bf16.size() - 1);
  } else if (variant == "short-swa") {
    if (history.swa_bf16.empty()) die("short-swa needs a local row");
    history.swa_bf16 = history.swa_bf16.first(history.swa_bf16.size() - 1);
  } else if (variant == "short-main-packed") {
    if (history.main_packed.empty()) die("short-main-packed needs history");
    history.main_packed =
        history.main_packed.first(history.main_packed.size() - 1);
  } else if (variant == "short-main-scales") {
    if (history.main_scales.empty()) die("short-main-scales needs history");
    history.main_scales =
        history.main_scales.first(history.main_scales.size() - 1);
  } else if (variant == "short-selected") {
    selection.selected =
        selection.selected.first(selection.selected.size() - 1);
  } else if (variant == "short-hidden") {
    hidden = hidden.first(hidden.size() - 1);
  } else if (variant == "short-current") {
    current = current.first(current.size() - 1);
  } else if (variant == "short-work-candidates") {
    work.candidates_bf16 =
        work.candidates_bf16.first(work.candidates_bf16.size() - 1);
  } else if (variant == "short-work-indices") {
    work.indices = work.indices.first(work.indices.size() - 1);
  } else if (variant == "short-work-attention") {
    work.attention_bf16 =
        work.attention_bf16.first(work.attention_bf16.size() - 1);
  } else if (variant == "short-work-inverse") {
    work.inverse_bf16 = work.inverse_bf16.first(work.inverse_bf16.size() - 1);
  } else if (variant == "short-work-hidden") {
    work.hidden_bf16 = work.hidden_bf16.first(work.hidden_bf16.size() - 1);
  } else if (variant == "alias-work") {
    work.hidden_bf16 = work.current_kv_bf16;
  } else if (variant == "short-wo-a") {
    if (params.output_projection.wo_a.weight_bf16.empty())
      die("short-wo-a needs a weight");
    params.output_projection.wo_a.weight_bf16 =
        params.output_projection.wo_a.weight_bf16.first(
            params.output_projection.wo_a.weight_bf16.size() - 1);
  } else if (variant == "short-wo-b-codes") {
    if (params.output_projection.wo_b.w_codes.empty())
      die("short-wo-b-codes needs a weight");
    params.output_projection.wo_b.w_codes =
        params.output_projection.wo_b.w_codes.first(
            params.output_projection.wo_b.w_codes.size() - 1);
  } else if (variant == "short-sink") {
    if (params.sink.empty()) die("short-sink needs a sink");
    params.sink = params.sink.first(params.sink.size() - 1);
  }

  const fixture::Fixture before = value;
  const auto shape_value =
      value.template shape_value<detail::Ratio1ReuseAttentionShape>();
  unsigned budget = variant == "exhaust" ? 1 : request.budget;
  const std::uint32_t call_position =
      variant == "bad-position" ? core::kRopeContext : request.position;

  std::string kind;
  try {
    if (request.trace) {
      detail::trace_ratio1_reuse_attention(
          value.input_span(), call_position, history, selection, params, work,
          hidden, current, trace_value, shape_value, budget);
    } else {
      detail::evaluate_ratio1_reuse_attention(
          value.input_span(), call_position, history, selection, params, work,
          hidden, current, nullptr, shape_value, budget);
    }
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from the ratio-1 Reuse core");
  }

  if (!kind.empty()) {
    const bool workspace_changed = !value.workspace_equal(before);
    const bool formal_changed = !value.output_equal(before);
    const bool trace_changed = !value.trace_equal(before);
    const bool tail_intact = value.external_equal(before) &&
                             value.workspace_tails_intact() &&
                             !formal_changed && !trace_changed;
    return error_response(kind, workspace_changed, formal_changed,
                          trace_changed, tail_intact);
  }

  if (variant != "correct" && variant != "unselected-illegal-scale")
    die("probe variant unexpectedly succeeded");
  if (!value.external_equal(before))
    die("successful ratio-1 Reuse call changed external materials");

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
  result += value.tails_intact() ? " ; tail=1" : " ; tail=0";
  return result;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  const compressed_attention_test::MxcsrRestore restore;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.size() > kMaxRequestBytes) die("request line is too long");
    Request request = parse(line);
    std::cout << run(request) << '\n' << std::flush;
  }
  return 0;
}
