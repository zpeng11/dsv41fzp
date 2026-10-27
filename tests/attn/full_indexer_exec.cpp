// P0051 production Full indexer executor. Test protocol only.
//
// One request evaluates one explicit-history single-query Full indexer call.
// The public 5120/1280/32/128 ordinary path calls the public entry; bounded
// private shapes, trace requests and capacity probes call the private same-core
// entry. The composition is never reimplemented here.

#include "df/attn/full_indexer.h"
#include "full_indexer_detail.h"
#include "full_indexer_fixture.h"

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
using full_indexer_test::Arena;
using full_indexer_test::Inputs;
using full_indexer_test::Shape;

constexpr std::string_view kVersion = "full-indexer-v1";
constexpr std::size_t kPublicDim = 5120;
constexpr std::size_t kPublicQRank = 1280;
constexpr std::size_t kPublicHeads = 32;
constexpr std::size_t kPublicIndex = 128;
constexpr std::size_t kMaxRequestBytes = std::size_t{32} << 20;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "full_indexer_exec: " << message << '\n';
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
  if (text.size() != count * width) die("payload length does not match shape");
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too wide");
    values[index] = static_cast<T>(value);
  }
}

std::size_t dimension(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<std::size_t>::max())
    die("dimension exceeds size_t");
  return static_cast<std::size_t>(value);
}

Shape parse_shape(std::string_view text) {
  const auto parts = split(text, "x");
  const bool private_shape =
      parts.size() == 4 && parts[0] == "32" && parts[1] == "32" &&
      (parts[2] == "2" || parts[2] == "3") &&
      (parts[3] == "64" || parts[3] == "96");
  const bool public_shape =
      parts.size() == 4 && parts[0] == "5120" && parts[1] == "1280" &&
      parts[2] == "32" && parts[3] == "128";
  if (!private_shape && !public_shape)
    die("shape is outside the test protocol");
  return Shape{dimension(parts[0]), dimension(parts[1]), dimension(parts[2]),
               dimension(parts[3])};
}

struct Request {
  Shape shape;
  std::uint32_t position = 0;
  bool trace = false;
  std::string variant = "correct";
  unsigned budget = 12288;
  std::vector<std::uint16_t> x, qr, weights_proj;
  std::vector<std::uint8_t> wq_codes, wq_scales;
  std::vector<std::uint8_t> history_packed, history_scales;
};

constexpr std::array<std::string_view, 3> kVariants = {{
    "correct",
    "short-out",
    "alias-work",
}};

bool is_variant(std::string_view value) {
  return std::find(kVariants.begin(), kVariants.end(), value) != kVariants.end();
}

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 7 || header[0] != kVersion || header[1] != "op=evaluate")
    die("expected one full-indexer-v1 evaluate header");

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
  constexpr std::array<std::string_view, 7> names = {
      "x", "qr", "wq_codes", "wq_scales", "weights_proj",
      "history_packed", "history_scales"};
  if (segments.size() != names.size())
    die("payload needs seven segments");
  std::array<std::string_view, 7> values{};
  for (std::size_t index = 0; index < segments.size(); ++index) {
    const auto equal = segments[index].find('=');
    if (equal == std::string_view::npos) die("malformed payload segment");
    if (segments[index].find('=', equal + 1) != std::string_view::npos)
      die("malformed payload segment");
    if (segments[index].substr(0, equal) != names[index])
      die("payload segments are out of order");
    values[index] = segments[index].substr(equal + 1);
  }

  const std::size_t dim = request.shape.dim;
  const std::size_t q_rank = request.shape.q_rank;
  const std::size_t heads = request.shape.heads;
  const std::size_t index = request.shape.index_head_dim;
  const std::size_t rows = (request.position + 1) / 2;
  const std::size_t matrix_rows = heads * index;
  parse_contiguous(values[0], request.x, dim, 4);
  parse_contiguous(values[1], request.qr, q_rank, 4);
  parse_contiguous(values[2], request.wq_codes, matrix_rows * q_rank, 2);
  parse_contiguous(values[3], request.wq_scales,
                   (matrix_rows / 32) * (q_rank / 32), 2);
  parse_contiguous(values[4], request.weights_proj, heads * dim, 4);
  parse_contiguous(values[5], request.history_packed,
                   rows * index / 2, 2);
  parse_contiguous(values[6], request.history_scales,
                   rows * index / 32, 2);
  return request;
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<const T> values, std::size_t width) {
  result += " ; ";
  result += name;
  result += '=';
  char text[17];
  for (const auto value : values) {
    const auto encoded = static_cast<std::uint64_t>(value);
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

std::string run_request(Request& request) {
  Inputs inputs;
  inputs.shape = request.shape;
  inputs.position = request.position;
  inputs.x = std::move(request.x);
  inputs.qr = std::move(request.qr);
  inputs.weights_proj = std::move(request.weights_proj);
  inputs.wq_codes = std::move(request.wq_codes);
  inputs.wq_scales = std::move(request.wq_scales);
  inputs.history_packed = std::move(request.history_packed);
  inputs.history_scales = std::move(request.history_scales);

  Arena arena(inputs);
  const attn::FullIndexerHistory history = inputs.history();
  const attn::FullIndexerParams params = inputs.params();
  attn::FullIndexerWorkspace work = arena.workspace_exact();
  std::span<std::int32_t> out = arena.out_exact();
  detail::FullIndexerTrace trace =
      arena.trace_exact<detail::FullIndexerTrace>();

  if (request.variant == "short-out") {
    if (!out.empty()) out = out.first(out.size() - 1);
  } else if (request.variant == "alias-work") {
    work.q_projected_bf16 = work.q_rotated_bf16;
  }

  const Inputs before_inputs = inputs;
  const Arena before = arena;

  const bool public_call =
      request.shape == Shape{kPublicDim, kPublicQRank, kPublicHeads,
                             kPublicIndex} &&
      !request.trace && request.variant == "correct" && request.budget == 12288;

  std::size_t length = 0;
  std::string kind;
  try {
    if (public_call) {
      length = attn::full_indexer(inputs.x_span(), inputs.qr_span(),
                                  request.position, history, params,
                                  arena.workspace(), arena.out());
    } else if (request.trace) {
      length = detail::trace_full_indexer(
          inputs.x_span(), inputs.qr_span(), request.position, history, params,
          work, out, trace, arena.shape_value<detail::FullIndexerShape>(),
          request.budget);
    } else {
      length = detail::evaluate_full_indexer(
          inputs.x_span(), inputs.qr_span(), request.position, history, params,
          work, out, nullptr, arena.shape_value<detail::FullIndexerShape>(),
          request.budget);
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

  const bool readonly_changed = !inputs.readonly_equal(before_inputs);
  const bool workspace_changed = !arena.workspace_equal(before);
  const bool formal_changed =
      !arena.output_equal(before) || (request.trace && !arena.trace_equal(before));
  const bool trace_changed = request.trace && !arena.trace_equal(before);
  const bool tails = arena.tails_intact();

  if (!kind.empty()) {
    if (request.variant != "correct" && kind != "invalid_argument")
      die("rejection variant raised a non-external error kind");
    if (readonly_changed) die("failure changed read-only materials");
    if (!tails) die("failure wrote a protected tail");
    if (formal_changed) die("failure changed formal outputs");
    if (trace_changed) die("failure changed trace observations");
    if (request.variant != "correct" && workspace_changed)
      die("external rejection changed the workspace");
    return error_response(kind, workspace_changed, formal_changed,
                          trace_changed);
  }

  if (request.variant != "correct")
    die("rejection variant unexpectedly succeeded");
  if (readonly_changed) die("successful call changed read-only materials");
  if (!tails) die("successful call wrote a protected tail");
  if (length != arena.capacity)
    die("successful call returned the wrong length");

  std::string result(kVersion);
  result += " ok n=";
  result += std::to_string(length);
  segment(result, "out", std::span<const std::int32_t>(out), 8);
  if (request.trace) {
    const bool active = arena.rows != 0;
    const std::size_t width =
        active ? inputs.shape.heads * inputs.shape.index_head_dim : 0;
    segment(result, "q_projected_bf16",
            std::span<const std::uint16_t>(trace.q_projected_bf16.data(),
                                           width), 4);
    segment(result, "q_rotated_bf16",
            std::span<const std::uint16_t>(trace.q_rotated_bf16.data(), width),
            4);
    segment(result, "q_packed",
            std::span<const std::uint8_t>(trace.q_packed.data(), width / 2), 2);
    segment(result, "q_scales",
            std::span<const std::uint8_t>(trace.q_scales.data(), width / 32),
            2);
    segment(result, "weights_projected_bf16",
            std::span<const std::uint16_t>(
                trace.weights_projected_bf16.data(),
                active ? inputs.shape.heads : 0), 4);
    segment(result, "weights_scaled_bf16",
            std::span<const std::uint16_t>(
                trace.weights_scaled_bf16.data(),
                active ? inputs.shape.heads : 0), 4);
    segment(result, "score_bf16",
            std::span<const std::uint16_t>(trace.score_bf16.data(),
                                           active ? arena.rows : 0), 4);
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
