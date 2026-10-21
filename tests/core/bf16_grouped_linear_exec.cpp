// P0039 grouped BF16 scalar executor. Test protocol, not production.
//
// Request:  bf16_grouped g=<G> n=<N> k=<K> trace=<0|1>
//           [out_cap=<count>] [work_cap=<count>] [trace_cap=<count>]
//           [variant=<name>] : <input BF16> ; <weight BF16>
// Response: ok ; out=<out_cap BF16 words> [; accumulator=<trace_cap FP32 words>]
//           err invalid_argument changed=<0|1> formal=<0|1>

#include "df/core/bf16_grouped_linear.h"
#include "bf16_grouped_linear_detail.h"

#include <algorithm>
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

namespace {

namespace core = df::core;
namespace detail = df::core::detail;

constexpr std::uint16_t kFill16 = 0xA5A5u;
constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;
constexpr std::size_t kMaxRequestBytes = std::size_t{1} << 24;

[[noreturn]] void die(const std::string& message) {
  std::cerr << "bf16_grouped_linear_exec: " << message << '\n';
  std::exit(2);
}

std::string_view trim(std::string_view value) {
  while (!value.empty() && value.front() == ' ') value.remove_prefix(1);
  while (!value.empty() && value.back() == ' ') value.remove_suffix(1);
  return value;
}

std::vector<std::string_view> split(std::string_view value, char separator) {
  std::vector<std::string_view> result;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = value.find(separator, start);
    const std::size_t stop = end == std::string_view::npos ? value.size() : end;
    result.push_back(trim(value.substr(start, stop - start)));
    if (end == std::string_view::npos) return result;
    start = end + 1;
  }
}

std::uint64_t number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() || end != text.data() + text.size())
    die("malformed number");
  return value;
}

std::vector<std::uint64_t> tokens(std::string_view text) {
  std::vector<std::uint64_t> result;
  for (const auto item : split(text, ' ')) {
    if (!item.empty()) result.push_back(number(item, 16));
  }
  return result;
}

template <class T>
std::vector<T> narrow(const std::vector<std::uint64_t>& values) {
  using U = std::make_unsigned_t<T>;
  std::vector<T> result;
  result.reserve(values.size());
  for (const std::uint64_t value : values) {
    if (value > std::numeric_limits<U>::max()) die("token exceeds element width");
    result.push_back(static_cast<T>(value));
  }
  return result;
}

bool known_variant(std::string_view value) {
  return value == "correct" || value == "swap-input-groups" ||
         value == "cross-group-weight" || value == "step-fma" ||
         value == "reverse-k";
}

struct Request {
  std::size_t g = 0, n = 0, k = 0;
  std::size_t out_cap = 0, work_cap = 0, trace_cap = 0;
  bool trace = false;
  bool has_out_cap = false, has_work_cap = false, has_trace_cap = false;
  std::string variant = "correct";
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse(std::string_view line) {
  const std::size_t colon = line.find(':');
  if (colon == std::string_view::npos) die("request lacks ':'");
  const auto head = split(trim(line.substr(0, colon)), ' ');
  if (head.empty() || head[0] != "bf16_grouped") die("expected bf16_grouped request");
  Request request;
  bool has_g = false, has_n = false, has_k = false, has_trace = false, has_variant = false;
  for (std::size_t index = 1; index < head.size(); ++index) {
    const auto field = head[index];
    if (field.empty()) continue;
    if (field.starts_with("g=")) {
      if (has_g) die("duplicate g");
      request.g = number(field.substr(2), 10);
      has_g = true;
    } else if (field.starts_with("n=")) {
      if (has_n) die("duplicate n");
      request.n = number(field.substr(2), 10);
      has_n = true;
    } else if (field.starts_with("k=")) {
      if (has_k) die("duplicate k");
      request.k = number(field.substr(2), 10);
      has_k = true;
    } else if (field.starts_with("trace=")) {
      if (has_trace) die("duplicate trace");
      const auto value = number(field.substr(6), 10);
      if (value > 1) die("trace must be 0 or 1");
      request.trace = value != 0;
      has_trace = true;
    } else if (field.starts_with("out_cap=")) {
      if (request.has_out_cap) die("duplicate out_cap");
      request.out_cap = number(field.substr(8), 10);
      request.has_out_cap = true;
    } else if (field.starts_with("work_cap=")) {
      if (request.has_work_cap) die("duplicate work_cap");
      request.work_cap = number(field.substr(9), 10);
      request.has_work_cap = true;
    } else if (field.starts_with("trace_cap=")) {
      if (request.has_trace_cap) die("duplicate trace_cap");
      request.trace_cap = number(field.substr(10), 10);
      request.has_trace_cap = true;
    } else if (field.starts_with("variant=")) {
      if (has_variant) die("duplicate variant");
      request.variant = std::string(field.substr(8));
      has_variant = true;
    } else {
      die("unknown request field");
    }
  }
  if (!has_g || !has_n || !has_k || !has_trace) die("missing required field");
  if (!known_variant(request.variant)) die("unknown variant");
  if (!request.trace && request.has_trace_cap) die("trace_cap requires trace=1");
  const auto payload = split(line.substr(colon + 1), ';');
  if (payload.size() != 2) die("request needs exactly two payload sections");
  for (const auto section : payload) request.sections.push_back(tokens(section));
  return request;
}

void segment(std::string& result, std::string_view name, std::span<const std::uint16_t> values) {
  result += " ; ";
  result += name;
  result += '=';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index) result += ' ';
    char buffer[5];
    std::snprintf(buffer, sizeof buffer, "%04x", static_cast<unsigned>(values[index]));
    result += buffer;
  }
}

void segment(std::string& result, std::string_view name, std::span<const std::uint32_t> values) {
  result += " ; ";
  result += name;
  result += '=';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index) result += ' ';
    char buffer[9];
    std::snprintf(buffer, sizeof buffer, "%08x", values[index]);
    result += buffer;
  }
}

struct Storage {
  std::vector<std::uint16_t> input, weights, out;
  std::vector<std::uint32_t> work, observed;
};

template <class T>
bool same(const std::vector<T>& left, const std::vector<T>& right) {
  return left == right;
}

bool formal_same(const Storage& left, const Storage& right) {
  return same(left.out, right.out) && same(left.observed, right.observed);
}

bool all_same(const Storage& left, const Storage& right) {
  return formal_same(left, right) && same(left.input, right.input) &&
         same(left.weights, right.weights) && same(left.work, right.work);
}

void require_size(const std::vector<std::uint64_t>& values, std::size_t expected,
                  std::string_view name) {
  if (values.size() != expected) die(std::string(name) + " length differs from dimensions");
}

std::string run(const Request& request) {
  try {
    const detail::Bf16GroupedCounts counts =
        detail::check_bf16_grouped_counts(request.g, request.n, request.k);
    require_size(request.sections[0], counts.input_count, "input");
    require_size(request.sections[1], counts.weight_count, "weight");
    const std::size_t out_cap = request.has_out_cap ? request.out_cap : counts.output_count;
    const std::size_t work_cap = request.has_work_cap ? request.work_cap : counts.output_count;
    const std::size_t trace_cap = request.has_trace_cap ? request.trace_cap : counts.output_count;

    Storage storage;
    storage.input = narrow<std::uint16_t>(request.sections[0]);
    storage.weights = narrow<std::uint16_t>(request.sections[1]);
    storage.out.assign(out_cap, kFill16);
    storage.work.assign(work_cap, kFill32);
    if (request.trace) storage.observed.assign(trace_cap, kFill32);

    if (request.variant == "swap-input-groups" && request.g > 1) {
      std::rotate(storage.input.begin(), storage.input.begin() + static_cast<std::ptrdiff_t>(request.k),
                  storage.input.end());
    } else if (request.variant == "cross-group-weight" && request.g > 1) {
      const std::size_t group = request.n * request.k;
      std::rotate(storage.weights.begin(),
                  storage.weights.begin() + static_cast<std::ptrdiff_t>(group),
                  storage.weights.end());
    }

    const Storage before = storage;
    const core::Bf16GroupedMatrix matrix{request.g, request.n, request.k, storage.weights};
    const core::Bf16GroupedLinearWorkspace work{storage.work};
    const detail::Bf16GroupedLinearTrace trace{storage.observed};
    try {
      if (request.variant == "step-fma" || request.variant == "reverse-k") {
        die("numeric executor variant is unavailable in production mode");
      } else if (request.trace) {
        detail::trace_bf16_grouped_linear(storage.input, matrix, work, storage.out, trace);
      } else {
        core::bf16_grouped_linear(storage.input, matrix, work, storage.out);
      }
    } catch (const std::invalid_argument&) {
      return std::string("err invalid_argument changed=") +
             (all_same(storage, before) ? "0" : "1") + " formal=" +
             (formal_same(storage, before) ? "0" : "1");
    }

    if (request.variant.rfind("reject-", 0) == 0) die("rejection variant succeeded");
    std::string response = "ok";
    segment(response, "out", storage.out);
    if (request.trace) segment(response, "accumulator", storage.observed);
    return response;
  } catch (const std::invalid_argument&) {
    return "err invalid_argument changed=0 formal=0";
  }
}

std::string corrupt(std::string response) {
  const std::size_t marker = response.find("out=");
  if (marker != std::string::npos && marker + 4 < response.size()) {
    char& digit = response[marker + 4];
    digit = digit == '0' ? '1' : '0';
  }
  return response;
}

}  // namespace

int main(int argc, char** argv) {
  std::string fault = "none";
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    if (argument.starts_with("--fault=")) fault = argument.substr(8);
    else die("unknown argument");
  }
  if (fault != "none" && fault != "crash" && fault != "exit" && fault != "garbage" &&
      fault != "mismatch" && fault != "drop" && fault != "extra" &&
      fault != "missing" && fault != "overwide")
    die("unknown --fault value");

  std::ios::sync_with_stdio(false);
  std::string line;
  std::size_t served = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (line.size() > kMaxRequestBytes) die("request is too large");
    if (fault == "crash") std::abort();
    std::string response = run(parse(line));
    if (served == 0 && fault == "garbage") response = "zzz";
    if (fault == "mismatch") response = corrupt(std::move(response));
    if (fault == "extra") response += " ; bogus=0000";
    if (fault == "missing") {
      const std::size_t marker = response.rfind(" ; ");
      if (marker != std::string::npos) response.erase(marker);
    }
    if (fault == "overwide") {
      const std::size_t marker = response.find("out=");
      if (marker != std::string::npos) response.insert(marker + 4, "0");
    }
    if (!(fault == "drop" && std::cin.peek() == EOF)) std::cout << response << '\n';
    if (fault == "exit") {
      std::cout.flush();
      std::exit(3);
    }
    ++served;
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
