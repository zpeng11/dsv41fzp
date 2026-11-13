// P0050 production compressed-KV executor. Test protocol only.
//
// One request evaluates both fixed rows for one completed ratio-2 group. The
// model 512/128 ordinary path calls the public entry; bounded private shapes
// and trace requests call the private same-core entry. The composition is never
// reimplemented here. A numeric rejection answers "err <kind>". --mxcsr=<mode>
// and --status=<hex flags> set the floating-point environment for every
// request; a request that changes MXCSR exits non-zero.

#include "compressed_kv_detail.h"
#include "df/attn/compressed_kv.h"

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

constexpr std::string_view kVersion = "compressed-kv-v1";
constexpr std::size_t kModelHead = 512;
constexpr std::size_t kModelIndex = 128;
constexpr std::size_t kMaxRequestBytes = std::size_t{1} << 20;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "compressed_kv_exec: " << message << '\n';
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
    if (value > std::numeric_limits<T>::max()) die("payload value is too large");
    values[index] = static_cast<T>(value);
  }
}

struct Shape {
  std::size_t head, index;
};

Shape parse_shape(std::string_view text) {
  if (text.size() < 4 || text.front() != 'l') die("malformed shape");
  const auto marker = text.find('i', 1);
  if (marker == std::string_view::npos || marker == 1 ||
      marker + 1 == text.size())
    die("malformed shape");
  const std::uint64_t head = number(text.substr(1, marker - 1), 10);
  const std::uint64_t index = number(text.substr(marker + 1), 10);
  const auto known = (head == 96 && index == 64) ||
                     (head == 128 && index == 96) ||
                     (head == 512 && index == 128);
  if (!known) die("shape is outside the test protocol");
  return {static_cast<std::size_t>(head), static_cast<std::size_t>(index)};
}

struct Request {
  std::size_t head = 0, index = 0;
  std::uint32_t position = 0;
  bool trace = false;
  std::string variant = "correct";
  unsigned budget = 12288;
  std::vector<std::uint16_t> latent, wk, norm;
};

constexpr std::array<std::string_view, 1> kVariants = {{"correct"}};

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
    die("expected one compressed-kv-v1 evaluate header");

  Request request;
  if (!header[2].starts_with("shape=")) die("missing shape");
  const Shape shape = parse_shape(header[2].substr(6));
  request.head = shape.head;
  request.index = shape.index;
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
  constexpr std::array<std::string_view, 3> names = {"latent", "wk", "norm"};
  if (segments.size() != names.size()) die("payload needs three segments");
  std::array<std::string_view, 3> values{};
  for (std::size_t index = 0; index < segments.size(); ++index) {
    const auto equal = segments[index].find('=');
    if (equal == std::string_view::npos) die("malformed payload segment");
    if (segments[index].find('=', equal + 1) != std::string_view::npos)
      die("malformed payload segment");
    if (segments[index].substr(0, equal) != names[index])
      die("payload segments are out of order");
    values[index] = segments[index].substr(equal + 1);
  }
  parse_contiguous(values[0], request.latent, request.head, 4);
  parse_contiguous(values[1], request.wk, request.index * request.head, 4);
  parse_contiguous(values[2], request.norm, request.index, 4);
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
    std::snprintf(text, sizeof text, width == 2 ? "%02llx" : "%04llx",
                  static_cast<unsigned long long>(encoded));
    result += text;
  }
}

std::string run_request(Request& request) {
  const std::size_t head = request.head;
  const std::size_t index = request.index;
  const std::size_t head_packed = head / 2;
  const std::size_t head_scales = head / 16;
  const std::size_t index_packed = index / 2;
  const std::size_t index_scales = index / 32;

  std::vector<std::uint32_t> accum(index), norm_normalized(index), norm_weighted(index);
  std::vector<std::uint32_t> index_rope(df::core::kRopeDim), main_rope(df::core::kRopeDim);
  std::vector<std::uint16_t> work_projected(index), work_normalized(index);
  std::vector<std::uint16_t> work_index_rotated(index), work_main_rotated(head);
  std::vector<std::uint8_t> out_main_packed(head_packed), out_main_scales(head_scales);
  std::vector<std::uint8_t> out_index_packed(index_packed), out_index_scales(index_scales);
  std::vector<std::uint16_t> trace_projected(index), trace_normalized(index);
  std::vector<std::uint16_t> trace_index_rotated(index), trace_main_rotated(head);

  const attn::CompressedKvParams params{
      std::span<const std::uint16_t>(request.wk),
      std::span<const std::uint16_t>(request.norm)};
  const attn::CompressedKvRows out{
      out_main_packed, out_main_scales, out_index_packed, out_index_scales};
  const attn::CompressedKvWorkspace work{
      df::core::Bf16GroupedLinearWorkspace{accum},
      df::core::RmsNormWorkspace{norm_normalized, norm_weighted},
      df::core::RopeWorkspace{index_rope},
      df::core::RopeWorkspace{main_rope},
      work_projected, work_normalized, work_index_rotated, work_main_rotated};
  detail::CompressedKvTrace trace{
      trace_projected, trace_normalized, trace_index_rotated,
      trace_main_rotated};

  const auto latent_span = std::span<const std::uint16_t>(request.latent);
  const bool public_call = head == kModelHead && index == kModelIndex &&
                           !request.trace && request.budget == 12288;

  attn::CompressedKvLocation location{};
  try {
    if (public_call) {
      location = attn::compressed_kv(latent_span, request.position, params,
                                     work, out);
    } else {
      location = detail::evaluate_compressed_kv(
          latent_span, request.position, params, work, out,
          request.trace ? &trace : nullptr,
          detail::CompressedKvShape{head, index}, request.budget);
    }
  } catch (const std::overflow_error&) {
    return std::string(kVersion) + " err overflow_error";
  } catch (const std::invalid_argument&) {
    return std::string(kVersion) + " err invalid_argument";
  } catch (const std::runtime_error&) {
    return std::string(kVersion) + " err runtime_error";
  }

  if (location.group_start_position != request.position - 1u)
    die("successful call returned the wrong group start");
  if (location.cache_slot != request.position / 2u)
    die("successful call returned the wrong cache slot");

  std::string result(kVersion);
  result += " ok start=";
  result += std::to_string(location.group_start_position);
  result += " slot=";
  result += std::to_string(location.cache_slot);
  segment(result, "main_packed", std::span<const std::uint8_t>(out_main_packed), 2);
  segment(result, "main_scales", std::span<const std::uint8_t>(out_main_scales), 2);
  segment(result, "index_packed", std::span<const std::uint8_t>(out_index_packed), 2);
  segment(result, "index_scales", std::span<const std::uint8_t>(out_index_scales), 2);
  if (request.trace) {
    segment(result, "index_projected_bf16",
            std::span<const std::uint16_t>(trace_projected), 4);
    segment(result, "index_normalized_bf16",
            std::span<const std::uint16_t>(trace_normalized), 4);
    segment(result, "index_rotated_bf16",
            std::span<const std::uint16_t>(trace_index_rotated), 4);
    segment(result, "main_rotated_bf16",
            std::span<const std::uint16_t>(trace_main_rotated), 4);
  }
  return result;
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
