// P0038 production FP8 matrix executor. Test protocol, not production.
//
// Request:  fp8_linear|fp8_linear_trace n=<N> k=<K> [out_cap=<n>]
//           [work_cap=<K>,<K/32>] [trace_cap=<K>,<K/32>]
//           : <input BF16 bits> ; <weight codes> ; <scale codes>
// Response: ok ; out=<out_cap words> [; input_codes=<trace words>
//           ; input_scales=<trace words>]
//           err invalid_argument changed=<0|1>
// All buffers are exact-size allocations; unused tails stay visible. Fields and
// sections outside the matrix family, or malformed tokens, are protocol faults.

#include "fp8_linear_detail.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace q = df::quant;
namespace detail = df::quant::detail;

constexpr unsigned char kFill = 0xA5;
constexpr int kOk = 0;
constexpr int kInvalid = 1;

[[noreturn]] void die(const std::string& message) {
  std::cerr << "fp8_linear_exec: " << message << '\n';
  std::exit(2);
}

std::uint64_t parse_number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() || end != text.data() + text.size()) {
    die("malformed number '" + std::string(text) + "'");
  }
  return value;
}

std::vector<std::string_view> split(std::string_view text, char separator) {
  std::vector<std::string_view> parts;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t end = text.find(separator, start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    if (stop > start) {
      parts.push_back(text.substr(start, stop - start));
    }
    if (end == std::string_view::npos) {
      break;
    }
    start = end + 1;
  }
  return parts;
}

std::pair<std::size_t, std::size_t> parse_pair(std::string_view text) {
  const std::size_t comma = text.find(',');
  if (comma == std::string_view::npos) {
    die("expected a comma-separated pair");
  }
  return {parse_number(text.substr(0, comma), 10), parse_number(text.substr(comma + 1), 10)};
}

struct Request {
  bool trace = false;
  std::size_t n = 0;
  std::size_t k = 0;
  std::size_t out_cap = 0;
  std::size_t work_codes = 0;
  std::size_t work_scales = 0;
  std::size_t trace_codes = 0;
  std::size_t trace_scales = 0;
  bool has_out_cap = false;
  bool has_work_cap = false;
  bool has_trace_cap = false;
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse_request(std::string_view line) {
  const std::size_t colon = line.find(':');
  if (colon == std::string_view::npos) {
    die("request lacks ':' separator");
  }
  const auto head = split(line.substr(0, colon), ' ');
  if (head.empty()) {
    die("request lacks an op");
  }
  Request request;
  const std::string_view op = head[0];
  if (op == "fp8_linear") {
    request.trace = false;
  } else if (op == "fp8_linear_trace") {
    request.trace = true;
  } else {
    die("unknown op '" + std::string(op) + "'");
  }
  bool has_n = false;
  bool has_k = false;
  for (std::size_t i = 1; i < head.size(); ++i) {
    const std::string_view field = head[i];
    if (field.starts_with("n=")) {
      if (has_n) die("duplicate n");
      request.n = parse_number(field.substr(2), 10);
      has_n = true;
    } else if (field.starts_with("k=")) {
      if (has_k) die("duplicate k");
      request.k = parse_number(field.substr(2), 10);
      has_k = true;
    } else if (field.starts_with("out_cap=")) {
      if (request.has_out_cap) die("duplicate out_cap");
      request.out_cap = parse_number(field.substr(8), 10);
      request.has_out_cap = true;
    } else if (field.starts_with("work_cap=")) {
      if (request.has_work_cap) die("duplicate work_cap");
      const auto [codes, scales] = parse_pair(field.substr(9));
      request.work_codes = codes;
      request.work_scales = scales;
      request.has_work_cap = true;
    } else if (field.starts_with("trace_cap=")) {
      if (!request.trace || request.has_trace_cap) die("invalid or duplicate trace_cap");
      const auto [codes, scales] = parse_pair(field.substr(10));
      request.trace_codes = codes;
      request.trace_scales = scales;
      request.has_trace_cap = true;
    } else {
      die("unknown field '" + std::string(field) + "'");
    }
  }
  if (!has_n || !has_k) {
    die("request lacks n= or k=");
  }
  if (!request.has_out_cap) request.out_cap = request.n;
  if (!request.has_work_cap) {
    request.work_codes = request.k;
    request.work_scales = request.k / 32;
  }
  if (request.trace && !request.has_trace_cap) {
    request.trace_codes = request.k;
    request.trace_scales = request.k / 32;
  }
  if (!request.trace && request.has_trace_cap) die("trace_cap on an ordinary request");

  const std::string_view payload = line.substr(colon + 1);
  std::size_t start = 0;
  while (true) {
    const std::size_t end = payload.find(';', start);
    const std::size_t stop = end == std::string_view::npos ? payload.size() : end;
    auto& section = request.sections.emplace_back();
    for (const auto token : split(payload.substr(start, stop - start), ' ')) {
      section.push_back(parse_number(token, 16));
    }
    if (end == std::string_view::npos) {
      break;
    }
    start = end + 1;
  }
  if (request.sections.size() != 3) {
    die("request needs exactly three payload sections");
  }
  return request;
}

template <class T>
T narrow(std::uint64_t token) {
  using U = std::make_unsigned_t<T>;
  if (token > std::numeric_limits<U>::max()) {
    die("token exceeds the input element width");
  }
  return static_cast<T>(token);
}

template <class T>
void append_hex(std::string& out, const std::vector<T>& values) {
  for (const T value : values) {
    char buffer[2 * sizeof(T) + 1];
    std::snprintf(buffer, sizeof buffer, "%0*llx", static_cast<int>(2 * sizeof(T)),
                  static_cast<unsigned long long>(static_cast<std::make_unsigned_t<T>>(value)));
    out += ' ';
    out += buffer;
  }
}

std::string err_response(int outcome, bool changed) {
  (void)outcome;
  return changed ? "err invalid_argument changed=1" : "err invalid_argument changed=0";
}

template <class Fn>
int call_guarded(Fn fn) {
  const unsigned before = _mm_getcsr();
  int outcome = kOk;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    outcome = kInvalid;
  }
  if (_mm_getcsr() != before) {
    die("production call changed MXCSR");
  }
  return outcome;
}

template <class T>
bool changed(const std::vector<T>& before, const std::vector<T>& after) {
  return before.size() != after.size() ||
         (before.size() != 0 &&
          std::memcmp(before.data(), after.data(), before.size() * sizeof(T)) != 0);
}

std::string run(const Request& request) {
  std::vector<std::uint16_t> input;
  std::vector<std::uint8_t> weights;
  std::vector<std::uint8_t> scales;
  input.reserve(request.sections[0].size());
  weights.reserve(request.sections[1].size());
  scales.reserve(request.sections[2].size());
  for (const auto token : request.sections[0]) input.push_back(narrow<std::uint16_t>(token));
  for (const auto token : request.sections[1]) weights.push_back(narrow<std::uint8_t>(token));
  for (const auto token : request.sections[2]) scales.push_back(narrow<std::uint8_t>(token));

  std::vector<std::uint8_t> work_codes(request.work_codes, kFill);
  std::vector<std::uint8_t> work_scales(request.work_scales, kFill);
  std::vector<std::uint16_t> out(request.out_cap,
                                 static_cast<std::uint16_t>(kFill | (kFill << 8)));
  std::vector<std::uint8_t> trace_codes;
  std::vector<std::uint8_t> trace_scales;
  if (request.trace) {
    trace_codes.assign(request.trace_codes, kFill);
    trace_scales.assign(request.trace_scales, kFill);
  }

  const auto work_codes_before = work_codes;
  const auto work_scales_before = work_scales;
  const auto out_before = out;
  const auto trace_codes_before = trace_codes;
  const auto trace_scales_before = trace_scales;

  const q::Fp8Matrix matrix{request.n, request.k, weights, scales};
  const q::Fp8LinearWorkspace work{work_codes, work_scales};
  detail::Fp8LinearTrace trace{trace_codes, trace_scales};

  const int outcome = call_guarded([&] {
    if (request.trace) {
      detail::trace_fp8_linear(input, matrix, work, out, trace);
    } else {
      q::fp8_linear(input, matrix, work, out);
    }
  });
  if (outcome != kOk) {
    const bool mutated = changed(work_codes_before, work_codes) ||
                         changed(work_scales_before, work_scales) ||
                         changed(out_before, out) ||
                         changed(trace_codes_before, trace_codes) ||
                         changed(trace_scales_before, trace_scales);
    return err_response(outcome, mutated);
  }

  std::string response = "ok ; out=";
  append_hex(response, out);
  if (request.trace) {
    response += " ; input_codes=";
    append_hex(response, trace_codes);
    response += " ; input_scales=";
    append_hex(response, trace_scales);
  }
  return response;
}

constexpr unsigned kMxcsrRoundingMask = 0x6000u;
constexpr unsigned kMxcsrRoundUp = 0x4000u;
constexpr unsigned kMxcsrRoundDown = 0x2000u;
constexpr unsigned kMxcsrRoundZero = 0x6000u;
constexpr unsigned kMxcsrFtz = 0x8000u;
constexpr unsigned kMxcsrDaz = 0x0040u;
constexpr unsigned kMxcsrStatusFlags = 0x003Fu;
constexpr unsigned kMxcsrOverflowMask = 0x0400u;

unsigned mxcsr_for(std::string_view env) {
  const unsigned csr = (_mm_getcsr() & ~(kMxcsrRoundingMask | kMxcsrFtz | kMxcsrDaz |
                                         kMxcsrStatusFlags)) | 0x1F80u;
  if (env == "default") return csr;
  if (env == "up") return (csr & ~kMxcsrRoundingMask) | kMxcsrRoundUp;
  if (env == "down") return (csr & ~kMxcsrRoundingMask) | kMxcsrRoundDown;
  if (env == "zero") return (csr & ~kMxcsrRoundingMask) | kMxcsrRoundZero;
  if (env == "ftz") return csr | kMxcsrFtz;
  if (env == "daz") return csr | kMxcsrDaz;
  if (env == "ftz_daz") return csr | kMxcsrFtz | kMxcsrDaz;
  if (env == "overflow_unmasked") return csr & ~(kMxcsrStatusFlags | kMxcsrOverflowMask);
  die("unknown --mxcsr value '" + std::string(env) + "'");
}

std::string corrupt(std::string response) {
  if (response.starts_with("ok ")) {
    const std::size_t first = response.find("out= ");
    if (first == std::string::npos || first + 5 >= response.size()) die("missing output for corruption");
    char& digit = response[first + 5];
    digit = digit == '0' ? '1' : '0';
  }
  return response;
}

}  // namespace

int main(int argc, char** argv) {
  std::string env = "default";
  std::string fault = "none";
  std::string status = "clear";
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg.starts_with("--mxcsr=")) {
      env = arg.substr(8);
    } else if (arg.starts_with("--fault=")) {
      fault = arg.substr(8);
    } else if (arg.starts_with("--status=")) {
      status = arg.substr(9);
    } else {
      die("unknown argument '" + std::string(arg) + "'");
    }
  }
  if (fault != "none" && fault != "crash" && fault != "exit" && fault != "garbage" &&
      fault != "mismatch" && fault != "drop") {
    die("unknown --fault value '" + fault + "'");
  }
  if (status != "clear" && status != "set") {
    die("unknown --status value '" + status + "'");
  }
  const unsigned csr = mxcsr_for(env) | (status == "set" ? kMxcsrStatusFlags : 0u);
  _mm_setcsr(csr);

  std::ios::sync_with_stdio(false);
  std::string line;
  std::size_t served = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty()) {
      continue;
    }
    if (fault == "crash") std::abort();
    const Request request = parse_request(line);
    std::string response = run(request);
    if (served == 0 && fault == "garbage") response = "zzz";
    if (fault == "mismatch") response = corrupt(std::move(response));
    if (!(fault == "drop" && std::cin.peek() == EOF)) {
      std::cout << response << '\n';
    }
    if (fault == "exit") {
      std::cout.flush();
      std::exit(3);
    }
    ++served;
  }
  std::cout.flush();
  if ((_mm_getcsr() & ~kMxcsrStatusFlags) != (csr & ~kMxcsrStatusFlags)) {
    die("MXCSR control bits changed while serving requests");
  }
  return std::cout ? 0 : 2;
}
