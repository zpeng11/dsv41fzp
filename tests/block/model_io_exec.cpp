// P0078 internal model first/last numeric executor. Test protocol only.
//
// One request line drives one production call. The executor validates the
// weight payloads exactly as a session constructor would, then runs the same
// core used by the model session. --mxcsr and --status select one of the eight
// directed environments; the complete MXCSR is checked after every call,
// including rejection and failure paths. No production fault switch is added.

#include "model_io.h"
#include "../../src/profile.h"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace detail = df::block::detail;

constexpr std::string_view kVersion = "model-io-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{16} << 20;
constexpr std::size_t kCopies = 4;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "model_io_exec: " << message << '\n';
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
    const auto item = trim(value.substr(start, stop - start));
    if (!item.empty()) result.push_back(item);
    if (end == std::string_view::npos) return result;
    start = end + 1;
  }
}

std::uint64_t number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() ||
      end != text.data() + text.size()) {
    die("malformed number");
  }
  return value;
}

std::vector<std::uint64_t> hex_tokens(std::string_view text) {
  std::vector<std::uint64_t> result;
  for (const auto item : split(text, ' ')) {
    result.push_back(number(item, 16));
  }
  return result;
}

template <class T>
std::vector<T> narrow(const std::vector<std::uint64_t>& values) {
  std::vector<T> result;
  result.reserve(values.size());
  for (const std::uint64_t value : values) {
    if (value > static_cast<std::uint64_t>(static_cast<T>(~T{0}))) {
      die("value does not fit the field width");
    }
    result.push_back(static_cast<T>(value));
  }
  return result;
}

template <class T>
std::string hex_values(const std::vector<T>& values) {
  std::string result;
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) result.push_back(' ');
    char buffer[16];
    const auto [end, error] =
        std::to_chars(buffer, buffer + sizeof(buffer), values[index], 16);
    if (error != std::errc()) die("cannot format value");
    result.append(buffer, end);
  }
  return result;
}

struct Request {
  std::string op;
  std::size_t d = 0;
  std::size_t vocabulary = 0;
  std::uint32_t token = 0;
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse(std::string_view line) {
  const auto parts = split(line, ';');
  if (parts.empty()) die("empty request");
  const auto header = split(parts[0], ' ');
  if (header.empty() || header.front() != kVersion) {
    die("expected model-io-v1 request");
  }

  Request request;
  bool have_op = false, have_d = false, have_vocabulary = false,
       have_token = false;
  for (std::size_t index = 1; index < header.size(); ++index) {
    const auto field = header[index];
    if (field.starts_with("op=")) {
      if (have_op) die("duplicate op");
      request.op = std::string(field.substr(3));
      have_op = true;
    } else if (field.starts_with("d=")) {
      if (have_d) die("duplicate d");
      request.d = static_cast<std::size_t>(number(field.substr(2), 10));
      have_d = true;
    } else if (field.starts_with("vocab=")) {
      if (have_vocabulary) die("duplicate vocab");
      request.vocabulary = static_cast<std::size_t>(number(field.substr(6), 10));
      have_vocabulary = true;
    } else if (field.starts_with("token=")) {
      if (have_token) die("duplicate token");
      request.token = static_cast<std::uint32_t>(number(field.substr(6), 10));
      have_token = true;
    } else {
      die("unknown header field");
    }
  }
  if (!have_op || !have_d || request.d == 0) die("op and positive d are required");
  if (request.op != "head" && !have_vocabulary)
    die("vocab is required");
  for (std::size_t index = 1; index < parts.size(); ++index) {
    request.sections.push_back(hex_tokens(parts[index]));
  }
  return request;
}

void require_sections(const Request& request, std::size_t count) {
  if (request.sections.size() != count) die("wrong section count");
}

constexpr unsigned kRoundingMask = 0x6000u;
constexpr unsigned kFtz = 0x8000u;
constexpr unsigned kDaz = 0x0040u;
constexpr unsigned kStatusMask = 0x003Fu;
constexpr unsigned kOverflowMask = 0x0400u;

unsigned csr(std::string_view name) {
  unsigned value =
      (_mm_getcsr() & ~(kRoundingMask | kFtz | kDaz | kStatusMask)) | 0x1F80u;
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

std::string kind(const std::exception& error) {
  if (dynamic_cast<const std::overflow_error*>(&error) != nullptr)
    return "overflow_error";
  if (dynamic_cast<const std::invalid_argument*>(&error) != nullptr)
    return "invalid_argument";
  if (dynamic_cast<const std::out_of_range*>(&error) != nullptr)
    return "out_of_range";
  if (dynamic_cast<const std::runtime_error*>(&error) != nullptr)
    return "runtime_error";
  if (dynamic_cast<const std::logic_error*>(&error) != nullptr)
    return "logic_error";
  return "exception";
}

std::string dispatch(const Request& request) {
  if (request.op == "embed") {
    require_sections(request, 3);
    const auto embedding = narrow<std::uint16_t>(request.sections[0]);
    const auto norm = narrow<std::uint16_t>(request.sections[1]);
    const auto head = narrow<std::uint16_t>(request.sections[2]);
    const detail::ModelIoShape shape{request.d, request.vocabulary};
    const detail::ModelIoWeights weights{embedding, norm, head};
    detail::validate_model_io_weights(weights, shape);
    std::vector<std::uint16_t> residual(kCopies * request.d);
    detail::run_model_embedding(request.token, weights, shape, residual);
    return "residual " + hex_values(residual);
  }
  if (request.op == "head") {
    require_sections(request, 2);
    const auto normalized = narrow<std::uint16_t>(request.sections[0]);
    const auto head = narrow<std::uint16_t>(request.sections[1]);
    if (head.empty() || head.size() % request.d != 0) die("head row count");
    std::vector<std::uint32_t> logits(head.size() / request.d);
    detail::run_model_head(normalized, head, request.d, logits);
    return "logits " + hex_values(logits);
  }
  if (request.op == "finish") {
    require_sections(request, 4);
    const auto residual = narrow<std::uint16_t>(request.sections[0]);
    const auto pre = narrow<std::uint32_t>(request.sections[1]);
    const auto norm = narrow<std::uint16_t>(request.sections[2]);
    const auto head = narrow<std::uint16_t>(request.sections[3]);
    const detail::ModelIoShape shape{request.d, request.vocabulary};
    if (request.vocabulary >
        static_cast<std::size_t>(-1) / request.d)
      die("vocabulary times D overflows");
    const std::vector<std::uint16_t> embedding(
        request.vocabulary * request.d, 0);
    const detail::ModelIoWeights weights{embedding, norm, head};
    detail::validate_model_io_weights(weights, shape);
    std::vector<std::uint32_t> collapsed(request.d);
    std::vector<std::uint32_t> normalized_bits(request.d);
    std::vector<std::uint32_t> weighted(request.d);
    std::vector<std::uint16_t> collapsed_bf16(request.d);
    std::vector<std::uint16_t> normalized_bf16(request.d);
    std::vector<std::uint32_t> logits(request.vocabulary);
    const detail::ModelIoWorkspace work{
        collapsed, normalized_bits, weighted, collapsed_bf16, normalized_bf16};
    const std::uint32_t greedy =
        detail::run_model_finish(residual, pre, weights, shape, work, logits);
    return "greedy " + std::to_string(greedy) + " ; collapsed " +
           hex_values(collapsed_bf16) + " ; normalized " +
           hex_values(normalized_bf16) + " ; logits " + hex_values(logits);
  }
  die("unknown op");
}

// P0085 captures production stages inside the MXCSR check window.
std::string handle(const Request& request) {
  df::profile::Capture capture;
  std::string fields;
  try {
    df::profile::Activation profiling(&capture);
    fields = dispatch(request);
  } catch (const std::exception& error) {
    return std::string(kVersion) + " err " + kind(error) +
           " mxcsr_changed=0";
  } catch (...) {
    return std::string(kVersion) + " err exception mxcsr_changed=0";
  }
  if (request.op != "embed" &&
      capture.entry(-1, df::profile::Component::head).calls == 0) {
    die("model head profiling was not captured");
  }
  return std::string(kVersion) + " ok " + request.op +
         " mxcsr_changed=0 ; " + fields;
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
      if (value & ~static_cast<std::uint64_t>(kStatusMask)) {
        die("status exceeds MXCSR flags");
      }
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
    if (line.size() > kMaxRequestBytes) die("request line is too long");
    const std::string response = handle(parse(line));
    if (_mm_getcsr() != initial) die("production call changed MXCSR");
    std::cout << response << '\n';
    std::cout.flush();
  }
  return 0;
}
