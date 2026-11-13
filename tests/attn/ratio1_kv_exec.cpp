// P0057 production ratio-1 same-latent main-KV/index-K executor. Test
// protocol only.
//
// One request evaluates the two fixed rows for one token. The full-model
// ordinary path calls the public entry; bounded private shapes, trace requests
// and reduced certification budgets call the private same-core entry.
// --mxcsr=<mode> and --status=<hex flags> set the floating-point environment
// for every request; a request that changes MXCSR is a protocol fault.

#include "df/attn/ratio1_kv.h"
#include "ratio1_kv_detail.h"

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

constexpr std::size_t kRope = df::core::kRopeDim;
constexpr unsigned kDefaultBudget = 12288;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "ratio1_kv_exec: " << message << '\n';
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

std::vector<std::uint16_t> parse_hex16(std::string_view text,
                                       std::size_t count) {
  if (text.size() != count * 4) die("payload length does not match shape");
  std::vector<std::uint16_t> values(count);
  for (std::size_t index = 0; index < count; ++index)
    values[index] = static_cast<std::uint16_t>(number(text.substr(index * 4, 4), 16));
  return values;
}

struct Shape {
  std::size_t dim = 0, head = 0, index = 0;
};

struct Request {
  Shape shape;
  std::uint32_t position = 0;
  bool trace = false;
  unsigned budget = kDefaultBudget;
  std::vector<std::uint16_t> x, wkv, norm, wk, k_norm;
};

std::string_view keyed(std::string_view token, std::string_view key) {
  if (!token.starts_with(key)) die("unexpected header token");
  return token.substr(key.size());
}

Request parse(std::string_view line) {
  const auto halves = split(line, " : ");
  if (halves.size() != 2) die("request needs one payload separator");
  const auto header = split(halves[0], " ");
  if (header.size() != 5 || header[0] != "evaluate")
    die("expected one evaluate header");
  Request request;
  const auto dims = split(keyed(header[1], "shape="), "x");
  if (dims.size() != 3) die("shape needs three dimensions");
  request.shape = {number(dims[0], 10), number(dims[1], 10),
                   number(dims[2], 10)};
  const auto position = number(keyed(header[2], "position="), 10);
  if (position > std::numeric_limits<std::uint32_t>::max())
    die("position exceeds uint32");
  request.position = static_cast<std::uint32_t>(position);
  request.trace = number(keyed(header[3], "trace="), 10) != 0;
  request.budget = static_cast<unsigned>(number(keyed(header[4], "budget="), 10));

  const auto segments = split(halves[1], " ; ");
  constexpr std::array<std::string_view, 5> names = {
      "x=", "wkv_weight_bf16=", "norm_weight_bf16=", "wk_weight_bf16=",
      "k_norm_weight_bf16="};
  if (segments.size() != names.size()) die("payload needs five segments");
  const Shape& shape = request.shape;
  request.x = parse_hex16(keyed(segments[0], names[0]), shape.dim);
  request.wkv = parse_hex16(keyed(segments[1], names[1]), shape.head * shape.dim);
  request.norm = parse_hex16(keyed(segments[2], names[2]), shape.head);
  request.wk = parse_hex16(keyed(segments[3], names[3]), shape.index * shape.head);
  request.k_norm = parse_hex16(keyed(segments[4], names[4]), shape.index);
  return request;
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<const T> values) {
  result += " ; ";
  result += name;
  result += '=';
  char text[8];
  for (const auto value : values) {
    std::snprintf(text, sizeof text, sizeof(T) == 1 ? "%02x" : "%04x",
                  static_cast<unsigned>(value));
    result += text;
  }
}

std::string run_request(const Request& request) {
  const Shape& shape = request.shape;
  std::vector<std::uint32_t> projection(shape.head), index_projection(shape.index);
  std::vector<std::uint32_t> norm_normalized(shape.head), norm_weighted(shape.head);
  std::vector<std::uint32_t> index_normalized(shape.index), index_weighted(shape.index);
  std::vector<std::uint32_t> index_rope(kRope), main_rope(kRope);
  std::vector<std::uint16_t> projected(shape.head), latent(shape.head);
  std::vector<std::uint16_t> index_projected(shape.index), index_norm(shape.index);
  std::vector<std::uint16_t> index_rotated(shape.index), main_rotated(shape.head);
  std::vector<std::uint8_t> main_packed(shape.head / 2), main_scales(shape.head / 16);
  std::vector<std::uint8_t> index_packed(shape.index / 2), index_scales(shape.index / 32);
  std::vector<std::uint16_t> tr_latent(shape.head), tr_main(shape.head);
  std::vector<std::uint16_t> tr_index_projected(shape.index);
  std::vector<std::uint16_t> tr_index_normalized(shape.index);
  std::vector<std::uint16_t> tr_index_rotated(shape.index);

  attn::Ratio1KvWorkspace work{};
  work.projection.accumulator_bits = projection;
  work.index_projection.accumulator_bits = index_projection;
  work.norm = {norm_normalized, norm_weighted};
  work.index_norm = {index_normalized, index_weighted};
  work.index_rope.rotated_bits = index_rope;
  work.main_rope.rotated_bits = main_rope;
  work.projected_bf16 = projected;
  work.latent_bf16 = latent;
  work.index_projected_bf16 = index_projected;
  work.index_normalized_bf16 = index_norm;
  work.index_rotated_bf16 = index_rotated;
  work.main_rotated_bf16 = main_rotated;
  const attn::Ratio1KvRows out{main_packed, main_scales, index_packed,
                               index_scales};
  const detail::Ratio1KvTrace trace{tr_latent, tr_main, tr_index_projected,
                                    tr_index_normalized, tr_index_rotated};
  const attn::Ratio1KvParams params{request.wkv, request.norm, request.wk,
                                    request.k_norm};
  const detail::Ratio1KvShape private_shape{shape.dim, shape.head, shape.index};
  const bool public_call = shape.dim == attn::kRatio1KvDim &&
                           shape.head == attn::kRatio1KvHeadDim &&
                           shape.index == attn::kRatio1KvIndexHeadDim &&
                           !request.trace && request.budget == kDefaultBudget;

  attn::Ratio1KvResult result{};
  try {
    if (public_call) {
      result = attn::ratio1_kv(request.x, request.position, params, work, out);
    } else if (request.trace) {
      result = detail::trace_ratio1_kv(request.x, request.position, params,
                                       work, out, trace, private_shape,
                                       request.budget);
    } else {
      result = detail::evaluate_ratio1_kv(request.x, request.position, params,
                                          work, out, nullptr, private_shape,
                                          request.budget);
    }
  } catch (const std::invalid_argument&) {
    return "err kind=invalid_argument";
  } catch (const std::runtime_error&) {
    return "err kind=runtime_error";
  }

  std::string response = "ok ; position=" + std::to_string(result.position);
  segment(response, "main_packed", result.main_packed);
  segment(response, "main_scales", result.main_scales);
  segment(response, "index_packed", result.index_packed);
  segment(response, "index_scales", result.index_scales);
  if (request.trace) {
    segment(response, "latent_bf16", std::span<const std::uint16_t>(tr_latent));
    segment(response, "main_rotated_bf16", std::span<const std::uint16_t>(tr_main));
    segment(response, "index_projected_bf16",
            std::span<const std::uint16_t>(tr_index_projected));
    segment(response, "index_normalized_bf16",
            std::span<const std::uint16_t>(tr_index_normalized));
    segment(response, "index_rotated_bf16",
            std::span<const std::uint16_t>(tr_index_rotated));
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
    if (argument.starts_with("--mxcsr=")) mode = argument.substr(8);
    else if (argument.starts_with("--status=")) {
      const auto value = number(argument.substr(9), 16);
      if (value & ~0x3Fu) die("status exceeds MXCSR flags");
      status = static_cast<unsigned>(value);
    } else die("unknown argument");
  }
  const unsigned initial = csr(mode) | status;
  _mm_setcsr(initial);

  std::ios::sync_with_stdio(false);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    const std::string response = run_request(parse(line));
    if (_mm_getcsr() != initial) die("production call changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
