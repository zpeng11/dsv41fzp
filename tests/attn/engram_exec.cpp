// P0045 production Engram executor. Test protocol only.
//
// Every request carries its materials and calls the private same-core entry.
// An optional table=layer1|layer14 selects the fixed row identity; op=validate
// exercises the step-boundary row preflight and op=weights the
// construction-boundary weight preflight, both without the numerical core.
// --mxcsr=<mode> and --status=<hex flags> set the floating-point environment for
// every request; a request that changes MXCSR exits non-zero.

#include "df/attn/engram.h"
#include "engram_detail.h"
#include "engram_fixture.h"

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
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;
namespace fixture_ns = engram_test;

constexpr std::string_view kVersion = "engram-v1";
constexpr std::string_view kShape = "h4d32c3j32";
constexpr std::size_t kD = 32;
constexpr std::size_t kC = 3;
constexpr std::size_t kJ = 32;
constexpr std::size_t kH = fixture_ns::kH;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "engram_exec: " << message << '\n';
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
    const std::uint64_t value = hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too large");
    values[index] = static_cast<T>(value);
  }
}

void parse_hash(std::string_view text, std::vector<std::int64_t>& values,
                std::size_t count) {
  if (text.size() != count * 16) die("hash payload length does not match shape");
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value = hex_token(text.substr(index * 16, 16), 16);
    if (value > static_cast<std::uint64_t>(
                    std::numeric_limits<std::int64_t>::max()))
      die("hash id exceeds int64");
    values[index] = static_cast<std::int64_t>(value);
  }
}

struct Request {
  bool trace = false;
  bool validate = false;
  bool weights = false;
  unsigned budget = 12288;
  detail::EngramTableIdentity table = detail::EngramTableIdentity::layer1;
  fixture_ns::Fixture fixture{};
};

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() < 2 || header.front() != kVersion)
    die("expected engram-v1 request");
  Request request;
  bool have_op = false, have_shape = false, have_trace = false;
  bool have_budget = false, have_table = false;
  std::string_view payload;
  for (std::size_t index = 1; index < header.size(); ++index) {
    const auto field = header[index];
    if (field.starts_with("op=")) {
      if (have_op) die("duplicate op");
      const auto op = field.substr(3);
      if (op == "validate") {
        request.validate = true;
      } else if (op == "weights") {
        request.weights = true;
      } else if (op != "evaluate") {
        die("unknown op");
      }
      have_op = true;
    } else if (field.starts_with("shape=")) {
      if (have_shape) die("duplicate shape");
      if (field.substr(6) != kShape) die("unknown shape");
      have_shape = true;
    } else if (field.starts_with("table=")) {
      if (have_table) die("duplicate table");
      const auto table = field.substr(6);
      if (table == "layer14") {
        request.table = detail::EngramTableIdentity::layer14;
      } else if (table != "layer1") {
        die("unknown table identity");
      }
      have_table = true;
    } else if (field.starts_with("trace=")) {
      if (have_trace) die("duplicate trace");
      const auto value = number(field.substr(6), 10);
      if (value > 1) die("trace must be 0 or 1");
      request.trace = value != 0;
      have_trace = true;
    } else if (field.starts_with("budget=")) {
      if (have_budget) die("duplicate budget");
      const auto value = number(field.substr(7), 10);
      if (value > std::numeric_limits<unsigned>::max())
        die("budget exceeds unsigned");
      request.budget = static_cast<unsigned>(value);
      have_budget = true;
    } else {
      die("unknown request field");
    }
  }
  if (!have_op || !have_shape || !have_trace)
    die("evaluate requires op, shape and trace");

  const auto segments = split(line.substr(payload_at + 3), " ; ");
  constexpr std::array<std::string_view, 8> kNames = {
      "residual", "hash", "rowcodes", "rowscale",
      "wkvcode", "wkvscale", "q", "k"};
  if (segments.size() != kNames.size()) die("payload needs eight segments");
  std::array<std::string_view, 8> values{};
  for (std::size_t index = 0; index < segments.size(); ++index) {
    const auto equal = segments[index].find('=');
    if (equal == std::string_view::npos) die("malformed payload segment");
    if (segments[index].substr(0, equal) != kNames[index])
      die("payload segments are out of order");
    values[index] = segments[index].substr(equal + 1);
  }

  auto& f = request.fixture;
  const std::size_t k = kC * kJ;
  const std::size_t n = (kH + 1) * kD;
  parse_contiguous(values[0], f.residual, kH * kD, 4);
  parse_hash(values[1], f.hash_ids, kC);
  parse_contiguous(values[2], f.row_codes, k, 2);
  parse_contiguous(values[3], f.row_scales, kC * (kJ / 32), 2);
  parse_contiguous(values[4], f.wkv_codes, n * k, 2);
  parse_contiguous(values[5], f.wkv_scales, (n / 32) * (k / 32), 2);
  parse_contiguous(values[6], f.q_weight, kH * kD, 4);
  parse_contiguous(values[7], f.k_weight, kH * kD, 4);
  return request;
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

std::string error_response(std::string_view kind) {
  std::string result(kVersion);
  result += " err ";
  result += kind;
  return result;
}

std::string run_evaluate(Request& request) {
  fixture_ns::Fixture& f = request.fixture;
  f.reset_destinations();
  auto params = f.params();
  auto shape = f.template shape<detail::EngramShape>();
  shape.table = request.table;
  if (request.weights) {
    try {
      detail::validate_engram_weights(params, shape);
    } catch (const std::invalid_argument&) {
      return error_response("invalid_argument");
    } catch (const std::overflow_error&) {
      return error_response("overflow_error");
    } catch (const std::runtime_error&) {
      return error_response("runtime_error");
    }
    return std::string(kVersion) + " ok";
  }
  if (request.validate) {
    try {
      detail::validate_engram_rows(params.rows, shape);
    } catch (const std::invalid_argument&) {
      return error_response("invalid_argument");
    } catch (const std::overflow_error&) {
      return error_response("overflow_error");
    } catch (const std::runtime_error&) {
      return error_response("runtime_error");
    }
    return std::string(kVersion) + " ok";
  }
  auto work = f.workspace();
  auto trace = f.template trace<detail::EngramTrace>();
  try {
    detail::validate_engram_weights(params, shape);
    detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                            request.trace ? &trace : nullptr, shape,
                            request.budget);
  } catch (const std::invalid_argument&) {
    return error_response("invalid_argument");
  } catch (const std::overflow_error&) {
    return error_response("overflow_error");
  } catch (const std::runtime_error&) {
    return error_response("runtime_error");
  }

  std::string result(kVersion);
  result += " ok";
  segment(result, "out",
          std::span<const std::uint16_t>(f.out.data(), f.h * f.d), 4);
  if (request.trace) {
    const std::size_t k = f.c * f.j;
    const std::size_t n = (f.h + 1) * f.d;
    segment(result, "rows_bf16",
            std::span<const std::uint16_t>(f.t_rows_bf16.data(), k), 4);
    segment(result, "kv_bf16",
            std::span<const std::uint16_t>(f.t_kv_bf16.data(), n), 4);
    segment(result, "h_mean_bits",
            std::span<const std::uint32_t>(f.t_h_mean.data(), f.h), 8);
    segment(result, "h_denominator_bits",
            std::span<const std::uint32_t>(f.t_h_den.data(), f.h), 8);
    segment(result, "h_inverse_bits",
            std::span<const std::uint32_t>(f.t_h_inv.data(), f.h), 8);
    segment(result, "key_mean_bits",
            std::span<const std::uint32_t>(f.t_key_mean.data(), f.h), 8);
    segment(result, "key_denominator_bits",
            std::span<const std::uint32_t>(f.t_key_den.data(), f.h), 8);
    segment(result, "key_inverse_bits",
            std::span<const std::uint32_t>(f.t_key_inv.data(), f.h), 8);
    segment(result, "rstd_bits",
            std::span<const std::uint32_t>(f.t_rstd.data(), f.h), 8);
    segment(result, "dot_accumulator_bits",
            std::span<const std::uint32_t>(f.t_dot_sum.data(), f.h), 8);
    segment(result, "dot_rstd_bits",
            std::span<const std::uint32_t>(f.t_dot_rstd.data(), f.h), 8);
    segment(result, "dot_bits",
            std::span<const std::uint32_t>(f.t_dot.data(), f.h), 8);
    segment(result, "sqrt_bits",
            std::span<const std::uint32_t>(f.t_sqrt.data(), f.h), 8);
    segment(result, "gate_bits",
            std::span<const std::uint32_t>(f.t_gate.data(), f.h), 8);
    segment(result, "merged_bits",
            std::span<const std::uint32_t>(f.t_merged.data(), f.h * f.d), 8);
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
      const auto value = number(argument.substr(9), 16);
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
    Request request = parse(line);
    const std::string response = run_evaluate(request);
    if (_mm_getcsr() != initial) die("request changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
