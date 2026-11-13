// P0024 test executor for the production scalar router. This is not a production protocol.

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#include <xmmintrin.h>

#include "df/core/moe.h"
#include "df/core/router.h"
#include "moe_detail.h"
#include "router_detail.h"

namespace {

namespace core = df::core;
constexpr unsigned kCertificationBits = 12288;
constexpr unsigned kStatusMask = 0x3Fu;

[[noreturn]] void die(const std::string& message) {
  std::cerr << "core_exec: " << message << '\n';
  std::exit(2);
}

std::string_view trim(std::string_view text) {
  while (!text.empty() && text.front() == ' ') text.remove_prefix(1);
  while (!text.empty() && text.back() == ' ') text.remove_suffix(1);
  return text;
}

std::vector<std::string_view> split(std::string_view text, char separator, bool keep_empty = false) {
  std::vector<std::string_view> result;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = text.find(separator, start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    const auto item = trim(text.substr(start, stop - start));
    if (keep_empty || !item.empty()) result.push_back(item);
    if (end == std::string_view::npos) return result;
    start = end + 1;
  }
}

std::uint64_t number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() || end != text.data() + text.size()) {
    die("malformed number '" + std::string(text) + "'");
  }
  return value;
}

std::vector<std::uint64_t> tokens(std::string_view text) {
  std::vector<std::uint64_t> result;
  for (const auto item : split(text, ' ')) result.push_back(number(item, 16));
  return result;
}

template <class T>
T narrow(std::uint64_t value) {
  if (value > std::numeric_limits<std::make_unsigned_t<T>>::max()) die("token exceeds width");
  return static_cast<T>(value);
}

struct Request {
  std::string op;
  std::size_t n = 0;
  std::size_t k = 0;
  bool has_n = false;
  bool has_k = false;
  bool image = false;
  bool has_image = false;
  bool vl = false;
  bool has_vl = false;
  bool trace = false;
  bool has_trace = false;
  unsigned precision = kCertificationBits;
  bool has_precision = false;
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse(std::string_view line) {
  const std::size_t colon = line.find(':');
  if (colon == std::string_view::npos) die("request lacks ':'");
  const auto head = split(line.substr(0, colon), ' ');
  if (head.empty()) die("request lacks op");
  Request request;
  request.op = std::string(head.front());
  for (std::size_t i = 1; i < head.size(); ++i) {
    const auto field = head[i];
    const auto assign_bool = [&](std::string_view value, bool& target, bool& present) {
      if (present || (value != "0" && value != "1")) die("invalid or duplicate boolean field");
      target = value == "1";
      present = true;
    };
    if (field.starts_with("n=")) {
      if (request.has_n) die("duplicate n");
      request.n = number(field.substr(2), 10); request.has_n = true;
    } else if (field.starts_with("k=")) {
      if (request.has_k) die("duplicate k");
      request.k = number(field.substr(2), 10); request.has_k = true;
    } else if (field.starts_with("image=")) {
      assign_bool(field.substr(6), request.image, request.has_image);
    } else if (field.starts_with("vl=")) {
      assign_bool(field.substr(3), request.vl, request.has_vl);
    } else if (field.starts_with("trace=")) {
      assign_bool(field.substr(6), request.trace, request.has_trace);
    } else if (field.starts_with("precision=")) {
      if (request.has_precision) die("duplicate precision");
      const auto value = number(field.substr(10), 10);
      if (value > std::numeric_limits<unsigned>::max()) die("precision exceeds unsigned");
      request.precision = static_cast<unsigned>(value); request.has_precision = true;
    } else {
      die("unknown field '" + std::string(field) + "'");
    }
  }
  for (const auto section : split(line.substr(colon + 1), ';', true)) {
    request.sections.push_back(tokens(section));
  }
  return request;
}

void append_hex(std::string& output, std::uint32_t value) {
  char buffer[9];
  std::snprintf(buffer, sizeof buffer, "%08x", value);
  output += output.back() == '=' ? "" : " ";
  output += buffer;
}

void append_hex64(std::string& output, std::uint64_t value) {
  char buffer[17];
  std::snprintf(buffer, sizeof buffer, "%016llx", static_cast<unsigned long long>(value));
  output += output.back() == '=' ? "" : " ";
  output += buffer;
}

template <class Range>
void segment(std::string& output, std::string_view name, const Range& values) {
  output += " ; "; output += name; output += '=';
  for (const auto value : values) append_hex(output, static_cast<std::uint32_t>(value));
}

void scalar(std::string& output, std::string_view name, std::uint32_t value) {
  const std::array values{value};
  segment(output, name, values);
}

struct Outcome {
  enum Kind { ok, invalid, overflow, runtime } kind = ok;
};

template <class Function>
Outcome guarded(Function function) {
  const unsigned before = _mm_getcsr();
  Outcome result;
  try {
    function();
  } catch (const std::overflow_error&) {
    result.kind = Outcome::overflow;
  } catch (const std::invalid_argument&) {
    result.kind = Outcome::invalid;
  } catch (const std::runtime_error&) {
    result.kind = Outcome::runtime;
  }
  if (_mm_getcsr() != before) die("production call changed MXCSR");
  return result;
}

std::string error_response(Outcome outcome) {
  std::string result = "err kind=";
  result += outcome.kind == Outcome::invalid ? "invalid_argument" :
            outcome.kind == Outcome::overflow ? "overflow_error" : "runtime_error";
  return result;
}

constexpr std::array<std::string_view, 5> kStages = {
    "linear", "temp", "softplus", "score", "selection"};

std::string run_route(const Request& request) {
  if (!request.has_n || !request.has_k || !request.has_image || !request.has_vl ||
      !request.has_trace || request.sections.size() != 4)
    die("route requires n,k,image,vl,trace and four payload sections");
  if (request.has_precision && !request.trace) die("precision requires trace=1");
  if (!request.vl && !request.sections[3].empty()) die("vl=0 requires empty fourth section");
  if (request.sections[0].size() != request.k ||
      request.sections[1].size() != request.n * request.k ||
      request.sections[2].size() != request.n ||
      (request.vl && request.sections[3].size() != request.n))
    die("route payload lengths do not match n and k");

  std::vector<std::uint16_t> input(request.sections[0].size());
  std::vector<std::uint16_t> gate(request.sections[1].size());
  std::vector<std::uint32_t> bias(request.sections[2].size());
  std::vector<std::uint32_t> vision(request.sections[3].size());
  for (std::size_t i = 0; i < input.size(); ++i) input[i] = narrow<std::uint16_t>(request.sections[0][i]);
  for (std::size_t i = 0; i < gate.size(); ++i) gate[i] = narrow<std::uint16_t>(request.sections[1][i]);
  for (std::size_t i = 0; i < bias.size(); ++i) bias[i] = narrow<std::uint32_t>(request.sections[2][i]);
  for (std::size_t i = 0; i < vision.size(); ++i) vision[i] = narrow<std::uint32_t>(request.sections[3][i]);

  std::array<std::vector<std::uint32_t>, 5> stages;
  for (auto& stage : stages) stage.assign(request.n, 0);
  const core::GateMatrix matrix{request.n, request.k, gate};
  const core::RouterWorkspace work{stages[0], stages[1], stages[2], stages[3], stages[4]};
  std::optional<std::span<const std::uint32_t>> bias_vl;
  if (request.vl) bias_vl = std::span<const std::uint32_t>(vision);
  core::RouteResult result{};
  core::detail::RouterTrace trace{};

  const Outcome outcome = guarded([&] {
    if (request.trace) {
      result = core::detail::trace_route(input, matrix, bias, work, trace, request.image,
                                         bias_vl, request.precision);
    } else {
      result = core::route(input, matrix, bias, work, request.image, bias_vl);
    }
  });
  if (outcome.kind != Outcome::ok) return error_response(outcome);

  std::string response = "ok";
  for (std::size_t i = 0; i < stages.size(); ++i) segment(response, kStages[i], stages[i]);
  response += " ; indices=";
  for (const std::size_t index : result.indices) append_hex64(response, index);
  if (request.trace) {
    segment(response, "selected", trace.selected_bits);
    scalar(response, "sum", trace.sum_bits);
    scalar(response, "denominator", trace.denominator_bits);
    segment(response, "normalized", trace.normalized_bits);
  }
  segment(response, "weights", result.weights_bits);
  return response;
}

std::string run_math(const Request& request) {
  std::uint32_t value = 0;
  core::detail::SoftplusBounds bounds{};
  Outcome outcome;
  if (request.op == "div") {
    if (request.sections.size() != 2 || request.sections[0].size() != 1 ||
        request.sections[1].size() != 1) die("div requires one pair");
    outcome = guarded([&] { value = core::detail::divide_fp32(
        narrow<std::uint32_t>(request.sections[0][0]), narrow<std::uint32_t>(request.sections[1][0])); });
  } else if (request.op == "sqrt") {
    if (request.sections.size() != 1 || request.sections[0].size() != 1) die("sqrt requires one token");
    outcome = guarded([&] { value = core::detail::sqrt_fp32(narrow<std::uint32_t>(request.sections[0][0])); });
  } else if (request.op == "softplus") {
    if (!request.has_precision || request.sections.size() != 1 || request.sections[0].size() != 1)
      die("softplus requires precision and one token");
    outcome = guarded([&] { value = core::detail::softplus_fp32(
        narrow<std::uint32_t>(request.sections[0][0]), request.precision); });
  } else {
    if (!request.has_precision || request.sections.size() != 1 || request.sections[0].size() != 1)
      die("bounds requires precision and one token");
    outcome = guarded([&] { bounds = core::detail::softplus_bounds(
        narrow<std::uint32_t>(request.sections[0][0]), request.precision); });
  }
  if (outcome.kind != Outcome::ok) return error_response(outcome);
  std::string response = "ok";
  if (request.op == "bounds") {
    scalar(response, "lower", bounds.lower_bits); scalar(response, "upper", bounds.upper_bits);
  } else {
    scalar(response, "value", value);
  }
  return response;
}

#include "moe_exec.h"

std::string dispatch(const Request& request) {
  if (request.op == "moe_accumulate") return run_moe_accumulate(request);
  if (request.op == "moe") return run_moe(request);
  if (request.op == "route") return run_route(request);
  if (request.op == "div" || request.op == "sqrt" || request.op == "softplus" ||
      request.op == "bounds") return run_math(request);
  if (request.op == "mxcsr") {
    if (request.sections.size() != 1 || !request.sections[0].empty()) die("probe takes no payload");
    std::string response = "ok"; scalar(response, "value", _mm_getcsr()); return response;
  }
  die("unknown op '" + request.op + "'");
}

constexpr unsigned kRoundingMask = 0x6000u;
constexpr unsigned kFtz = 0x8000u;
constexpr unsigned kDaz = 0x40u;
constexpr unsigned kOverflowMask = 0x400u;

unsigned mxcsr_for(std::string_view name) {
  unsigned value = (_mm_getcsr() & ~(kRoundingMask | kFtz | kDaz | kStatusMask)) | 0x1F80u;
  if (name == "default") return value;
  if (name == "up") return value | 0x4000u;
  if (name == "down") return value | 0x2000u;
  if (name == "zero") return value | 0x6000u;
  if (name == "ftz") return value | kFtz;
  if (name == "daz") return value | kDaz;
  if (name == "ftz_daz") return value | kFtz | kDaz;
  if (name == "overflow_unmasked") return value & ~kOverflowMask;
  die("unknown MXCSR environment");
}

}  // namespace

int main(int argc, char** argv) {
  std::string mxcsr = "default";
  unsigned status = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument = argv[i];
    if (argument.starts_with("--mxcsr=")) mxcsr = argument.substr(8);
    else if (argument.starts_with("--status=")) {
      const auto value = number(argument.substr(9), 16);
      if (value & ~kStatusMask) die("status exceeds MXCSR flags");
      status = static_cast<unsigned>(value);
    } else die("unknown argument");
  }
  const unsigned initial = mxcsr_for(mxcsr) | status;
  _mm_setcsr(initial);

  std::ios::sync_with_stdio(false);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::cout << dispatch(parse(line)) << '\n';
  }
  std::cout.flush();
  if (_mm_getcsr() != initial) die("MXCSR changed while serving requests");
  return std::cout ? 0 : 2;
}
