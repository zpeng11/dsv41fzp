// P0049 production Compressor executor. Test protocol only.
//
// Every request is one ratio-2 step at a bounded private shape. The correct
// path calls the private same-core entry; wrong-wiring variants rewire accepted
// materials and then complete the same numerical path. The composition itself
// is never reimplemented here.

#include "compressor_detail.h"
#include "df/attn/compressor.h"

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
#include <tuple>
#include <utility>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;

constexpr std::string_view kVersion = "compressor-v1";
constexpr std::size_t kMaxRequestBytes = 262144;
constexpr std::size_t kMaxDimension = 8;
constexpr std::size_t kTail = 2;
constexpr std::uint16_t kFill16 = 0x5A5Au;
constexpr std::uint32_t kFill32 = 0x5A5A5A5Au;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "compressor_exec: " << message << '\n';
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

std::uint64_t number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() || end != text.data() + text.size())
    die("malformed number");
  return value;
}

std::uint32_t uint32_number(std::string_view text, int base) {
  const std::uint64_t value = number(text, base);
  if (value > std::numeric_limits<std::uint32_t>::max())
    die("number exceeds uint32");
  return static_cast<std::uint32_t>(value);
}

std::uint64_t hex_token(std::string_view text, std::size_t width) {
  if (text.size() != width) die("malformed hex width");
  return number(text, 16);
}

template <class T>
void parse_contiguous(std::string_view text, std::vector<T>& values,
                      std::size_t count, std::size_t width) {
  if (text.size() != count * width) die("payload length does not match shape");
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too large");
    values[index] = static_cast<T>(value);
  }
}

std::pair<std::size_t, std::size_t> parse_shape(std::string_view text) {
  if (text.size() < 4 || text.front() != 'd') die("malformed shape");
  const auto marker = text.find('h', 1);
  if (marker == std::string_view::npos || marker == 1 ||
      marker + 1 == text.size())
    die("malformed shape");
  const std::uint64_t dim = number(text.substr(1, marker - 1), 10);
  const std::uint64_t head = number(text.substr(marker + 1), 10);
  if (dim < 1 || dim > kMaxDimension || head < 1 || head > kMaxDimension)
    die("shape exceeds the bounded test domain");
  return {static_cast<std::size_t>(dim), static_cast<std::size_t>(head)};
}

struct Request {
  bool trace = false;
  std::string variant = "correct";
  unsigned budget = 12288;
  std::size_t dim = 0, head_dim = 0;
  std::uint32_t position = 0, next_position = 0;
  std::vector<std::uint16_t> input, wkv, wgate, norm;
  std::vector<std::uint32_t> pending_kv, pending_score;
};

constexpr std::array<std::string_view, 8> kVariants = {{
    "correct",
    "wrong-kv-weight",
    "wrong-input-rotate",
    "wrong-norm-reverse",
    "wrong-pending-swap",
    "wrong-channel-rotate",
    "bad-capacity",
    "bad-alias",
}};

bool is_variant(std::string_view value) {
  return std::find(kVariants.begin(), kVariants.end(), value) != kVariants.end();
}

bool is_wrong(std::string_view variant) {
  return variant == "wrong-kv-weight" || variant == "wrong-input-rotate" ||
         variant == "wrong-norm-reverse" || variant == "wrong-pending-swap" ||
         variant == "wrong-channel-rotate";
}

bool is_external(std::string_view variant) {
  return variant == "bad-capacity" || variant == "bad-alias";
}

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 8 || header[0] != kVersion || header[1] != "op=evaluate")
    die("expected one compressor-v1 evaluate header");

  Request request;
  if (!header[2].starts_with("shape=")) die("missing shape");
  std::tie(request.dim, request.head_dim) = parse_shape(header[2].substr(6));
  if (!header[3].starts_with("position=")) die("missing position");
  request.position = uint32_number(header[3].substr(9), 10);
  if (!header[4].starts_with("next=")) die("missing next");
  request.next_position = uint32_number(header[4].substr(5), 10);
  if (!header[5].starts_with("trace=")) die("missing trace");
  if (header[5].substr(6) == "0") request.trace = false;
  else if (header[5].substr(6) == "1") request.trace = true;
  else die("trace must be 0 or 1");
  if (!header[6].starts_with("variant=")) die("missing variant");
  request.variant = std::string(header[6].substr(8));
  if (!is_variant(request.variant)) die("unknown variant");
  if (!header[7].starts_with("budget=")) die("missing budget");
  const std::uint64_t budget = number(header[7].substr(7), 10);
  if (budget > std::numeric_limits<unsigned>::max())
    die("budget exceeds unsigned");
  request.budget = static_cast<unsigned>(budget);

  const auto segments = split(line.substr(payload_at + 3), " ; ");
  constexpr std::array<std::string_view, 6> kNames = {
      "input", "wkv", "wgate", "norm", "pending_kv", "pending_score"};
  if (segments.size() != kNames.size()) die("payload needs six segments");
  std::array<std::string_view, 6> values{};
  for (std::size_t index = 0; index < segments.size(); ++index) {
    const auto equal = segments[index].find('=');
    if (equal == std::string_view::npos) die("malformed payload segment");
    if (segments[index].substr(0, equal) != kNames[index])
      die("payload segments are out of order");
    values[index] = segments[index].substr(equal + 1);
  }
  parse_contiguous(values[0], request.input, request.dim, 4);
  parse_contiguous(values[1], request.wkv,
                   request.head_dim * request.dim, 4);
  parse_contiguous(values[2], request.wgate,
                   request.head_dim * request.dim, 4);
  parse_contiguous(values[3], request.norm, request.head_dim, 4);
  parse_contiguous(values[4], request.pending_kv, request.head_dim, 8);
  parse_contiguous(values[5], request.pending_score, request.head_dim, 8);
  return request;
}

void rotate_rows(std::vector<std::uint16_t>& weight, std::size_t dim,
                 std::size_t head_dim) {
  std::vector<std::uint16_t> rotated(weight.size());
  for (std::size_t row = 0; row < head_dim; ++row)
    std::copy_n(weight.begin() +
                    static_cast<std::ptrdiff_t>(((row + 1) % head_dim) * dim),
                dim,
                rotated.begin() + static_cast<std::ptrdiff_t>(row * dim));
  weight = std::move(rotated);
}

void apply_wrong(Request& request) {
  if (request.variant == "wrong-kv-weight") {
    request.wkv.swap(request.wgate);
  } else if (request.variant == "wrong-input-rotate") {
    if (request.dim < 2) die("wrong-input-rotate needs dim >= 2");
    std::rotate(request.input.begin(), request.input.begin() + 1,
                request.input.end());
  } else if (request.variant == "wrong-norm-reverse") {
    if (request.head_dim < 2) die("wrong-norm-reverse needs head_dim >= 2");
    std::reverse(request.norm.begin(), request.norm.end());
  } else if (request.variant == "wrong-pending-swap") {
    if (request.position % attn::kCompressorRatio == 0)
      die("wrong-pending-swap needs a completed step");
    request.pending_kv.swap(request.pending_score);
  } else if (request.variant == "wrong-channel-rotate") {
    if (request.head_dim < 2)
      die("wrong-channel-rotate needs head_dim >= 2");
    rotate_rows(request.wkv, request.dim, request.head_dim);
    rotate_rows(request.wgate, request.dim, request.head_dim);
  }
}

template <class T>
bool tail_intact(const std::vector<T>& values, std::size_t prefix, T fill) {
  for (std::size_t index = prefix; index < values.size(); ++index)
    if (values[index] != fill) return false;
  return true;
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<const T> values, std::size_t width) {
  result += " ; ";
  result += name;
  result += '=';
  char text[17];
  for (std::size_t index = 0; index < values.size(); ++index) {
    const auto value = static_cast<std::uint64_t>(values[index]);
    std::snprintf(text, sizeof text, width == 4 ? "%04llx" : "%08llx",
                  static_cast<unsigned long long>(value));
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
  if (is_wrong(request.variant)) apply_wrong(request);
  const bool external = is_external(request.variant);
  const std::size_t dim = request.dim;
  const std::size_t head = request.head_dim;

  std::vector<std::uint32_t> next_kv(head, kFill32);
  std::vector<std::uint32_t> next_score(head, kFill32);
  std::vector<std::uint16_t> latent(head + kTail, kFill16);
  std::vector<std::uint32_t> work_kv(head + kTail, kFill32);
  std::vector<std::uint32_t> work_score(head + kTail, kFill32);
  std::vector<std::uint32_t> work_pooled(head + kTail, kFill32);
  std::vector<std::uint16_t> work_norm(head + kTail, kFill16);
  std::vector<std::uint32_t> norm_normalized(head + kTail, kFill32);
  std::vector<std::uint32_t> norm_weighted(head + kTail, kFill32);
  std::vector<std::uint32_t> trace_kv(head + kTail, kFill32);
  std::vector<std::uint32_t> trace_score(head + kTail, kFill32);
  std::vector<std::uint32_t> trace_pooled(head + kTail, kFill32);
  std::vector<std::uint16_t> trace_norm(head + kTail, kFill16);

  auto work_kv_span = std::span<std::uint32_t>(work_kv);
  auto work_score_span = std::span<std::uint32_t>(work_score);
  auto work_pooled_span = std::span<std::uint32_t>(work_pooled);
  auto work_norm_span = std::span<std::uint16_t>(work_norm);
  if (request.variant == "bad-capacity") {
    work_norm_span = std::span<std::uint16_t>(work_norm.data(), head - 1);
  } else if (request.variant == "bad-alias") {
    work_kv_span =
        std::span<std::uint32_t>(const_cast<std::uint32_t*>(
                                     request.pending_kv.data()),
                                 head);
  }

  const auto before_input = request.input;
  const auto before_wkv = request.wkv;
  const auto before_wgate = request.wgate;
  const auto before_norm = request.norm;
  const auto before_pending_kv = request.pending_kv;
  const auto before_pending_score = request.pending_score;
  const auto before_next_kv = next_kv;
  const auto before_next_score = next_score;
  const auto before_latent = latent;
  const auto before_work_kv = work_kv;
  const auto before_work_score = work_score;
  const auto before_work_pooled = work_pooled;
  const auto before_work_norm = work_norm;
  const auto before_norm_normalized = norm_normalized;
  const auto before_norm_weighted = norm_weighted;
  const auto before_trace_kv = trace_kv;
  const auto before_trace_score = trace_score;
  const auto before_trace_pooled = trace_pooled;
  const auto before_trace_norm = trace_norm;

  detail::CompressorTrace trace{trace_kv, trace_score, trace_pooled, trace_norm};
  const detail::CompressorTrace* observation = request.trace ? &trace : nullptr;

  attn::CompressorStep step{};
  std::string kind;
  try {
    step = detail::evaluate_compressor_step(
        std::span<const std::uint16_t>(request.input), request.position,
        attn::CompressorStateIn{
            request.next_position,
            std::span<const std::uint32_t>(request.pending_kv),
            std::span<const std::uint32_t>(request.pending_score)},
        attn::CompressorParams{std::span<const std::uint16_t>(request.wkv),
                               std::span<const std::uint16_t>(request.wgate),
                               std::span<const std::uint16_t>(request.norm)},
        attn::CompressorStateOut{std::span<std::uint32_t>(next_kv),
                                 std::span<std::uint32_t>(next_score)},
        attn::CompressorWorkspace{
            work_kv_span, work_score_span, work_pooled_span, work_norm_span,
            df::core::RmsNormWorkspace{
                std::span<std::uint32_t>(norm_normalized),
                std::span<std::uint32_t>(norm_weighted)}},
        std::span<std::uint16_t>(latent), observation,
        detail::CompressorShape{dim, head}, request.budget);
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from the shared core");
  }

  const bool readonly_changed =
      request.input != before_input || request.wkv != before_wkv ||
      request.wgate != before_wgate || request.norm != before_norm ||
      request.pending_kv != before_pending_kv ||
      request.pending_score != before_pending_score;
  const bool workspace_changed =
      work_kv != before_work_kv || work_score != before_work_score ||
      work_pooled != before_work_pooled || work_norm != before_work_norm ||
      norm_normalized != before_norm_normalized ||
      norm_weighted != before_norm_weighted;
  const bool formal_changed =
      next_kv != before_next_kv || next_score != before_next_score ||
      latent != before_latent;
  const bool trace_changed =
      request.trace &&
      (trace_kv != before_trace_kv || trace_score != before_trace_score ||
       trace_pooled != before_trace_pooled || trace_norm != before_trace_norm);
  const bool tails = tail_intact(latent, head, kFill16) &&
                     tail_intact(work_kv, head, kFill32) &&
                     tail_intact(work_score, head, kFill32) &&
                     tail_intact(work_pooled, head, kFill32) &&
                     tail_intact(work_norm, head, kFill16) &&
                     tail_intact(norm_normalized, head, kFill32) &&
                     tail_intact(norm_weighted, head, kFill32) &&
                     tail_intact(trace_kv, head, kFill32) &&
                     tail_intact(trace_score, head, kFill32) &&
                     tail_intact(trace_pooled, head, kFill32) &&
                     tail_intact(trace_norm, head, kFill16);

  if (!kind.empty()) {
    if (is_wrong(request.variant))
      die("wrong-wiring variant did not complete");
    if (readonly_changed) die("failure changed read-only materials");
    if (!tails) die("failure wrote a protected tail");
    return error_response(kind, workspace_changed, formal_changed,
                          trace_changed);
  }

  if (external) die("rejection variant unexpectedly succeeded");
  if (readonly_changed) die("successful call changed read-only materials");
  if (!tails) die("successful call wrote a protected tail");
  if (step.next_position != request.position + 1)
    die("successful call returned the wrong next position");
  if (step.completed !=
      (request.position % attn::kCompressorRatio != 0))
    die("successful call returned the wrong completed flag");

  if (!step.completed) {
    if (latent != before_latent) die("even step wrote the latent output");
    if (request.trace &&
        (trace_pooled != before_trace_pooled || trace_norm != before_trace_norm))
      die("even step wrote completed-group trace seams");
  } else {
    for (const std::uint32_t bits : next_kv)
      if (bits != 0) die("completed step did not clear pending kv");
    for (const std::uint32_t bits : next_score)
      if (bits != 0) die("completed step did not clear pending score");
    if (std::equal(latent.begin(), latent.begin() + head,
                   before_latent.begin()))
      die("completed step did not write the latent prefix");
  }

  std::string result(kVersion);
  result += " ok next=";
  result += std::to_string(step.next_position);
  result += step.completed ? " completed=1" : " completed=0";
  segment(result, "pending_kv", std::span<const std::uint32_t>(next_kv), 8);
  segment(result, "pending_score", std::span<const std::uint32_t>(next_score), 8);
  if (step.completed)
    segment(result, "latent",
            std::span<const std::uint16_t>(latent.data(), head), 4);
  if (request.trace) {
    segment(result, "kv",
            std::span<const std::uint32_t>(trace_kv.data(), head), 8);
    segment(result, "score",
            std::span<const std::uint32_t>(trace_score.data(), head), 8);
    if (step.completed) {
      segment(result, "pooled",
              std::span<const std::uint32_t>(trace_pooled.data(), head), 8);
      segment(result, "norminput",
              std::span<const std::uint16_t>(trace_norm.data(), head), 4);
    }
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
