// P0039 production attention-output-projection scalar executor. Test protocol only.
//
// Request: output_projection d=<D> g=<G> n=<N> k=<K> [trace=<0|1>]
//          [variant=<name>] : <input BF16> ; <wo_a BF16> ; <wo_b codes> ; <wo_b scales>
// Response: ok ; out=<D words> [trace fields]
//           err invalid_argument changed=<0|1> formal=<0|1>

#include "df/core/attention_output_projection.h"
#include "attention_output_projection_detail.h"
#include "df/quant/compute.h"
#include "../../src/quant/detail.h"

#include <algorithm>
#include <array>
#include <charconv>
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
namespace core = df::core;
namespace detail = df::core::detail;
namespace quant = df::quant;

constexpr std::size_t kPad = 2;
constexpr std::size_t kMaxRequestBytes = std::size_t{1} << 24;
constexpr std::uint8_t kFill8 = 0xA5u;
constexpr std::uint16_t kFill16 = 0xA5A5u;
constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "attention_output_projection_exec: " << message << '\n';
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
  for (const auto token : split(text, ' ')) {
    if (!token.empty()) result.push_back(number(token, 16));
  }
  return result;
}

template <class T>
std::vector<T> narrow(const std::vector<std::uint64_t>& values) {
  std::vector<T> result;
  result.reserve(values.size());
  for (const auto value : values) {
    if (value > std::numeric_limits<std::make_unsigned_t<T>>::max())
      die("token exceeds element width");
    result.push_back(static_cast<T>(value));
  }
  return result;
}

constexpr std::array<std::string_view, 17> kVariants = {
    "correct", "wrong-group", "wrong-row", "wrong-k", "wrong-scale", "wrong-middle",
    "skip-bf16", "skip-quant", "reject-short-input", "reject-short-wo-a",
    "reject-short-wo-b-code", "reject-short-wo-b-scale", "reject-late-wo-a",
    "reject-late-code", "reject-late-scale", "reject-capacity", "reject-alias-output"};

struct Request {
  std::size_t d = 0, g = 0, n = 0, k = 0;
  bool trace = false;
  std::string variant = "correct";
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse(std::string_view line) {
  const std::size_t colon = line.find(':');
  if (colon == std::string_view::npos) die("request lacks ':'");
  const auto fields = split(trim(line.substr(0, colon)), ' ');
  if (fields.empty() || fields[0] != "output_projection") die("expected output_projection request");
  Request request;
  bool hd = false, hg = false, hn = false, hk = false, ht = false, hv = false;
  for (std::size_t i = 1; i < fields.size(); ++i) {
    const auto field = fields[i];
    if (field.empty()) continue;
    if (field.starts_with("d=")) {
      if (hd) die("duplicate d");
      request.d = number(field.substr(2), 10);
      hd = true;
    } else if (field.starts_with("g=")) {
      if (hg) die("duplicate g");
      request.g = number(field.substr(2), 10);
      hg = true;
    } else if (field.starts_with("n=")) {
      if (hn) die("duplicate n");
      request.n = number(field.substr(2), 10);
      hn = true;
    } else if (field.starts_with("k=")) {
      if (hk) die("duplicate k");
      request.k = number(field.substr(2), 10);
      hk = true;
    } else if (field.starts_with("trace=")) {
      if (ht) die("duplicate trace");
      const auto value = number(field.substr(6), 10);
      if (value > 1) die("trace must be 0 or 1");
      request.trace = value != 0; ht = true;
    } else if (field.starts_with("variant=")) {
      if (hv) die("duplicate variant");
      request.variant = std::string(field.substr(8)); hv = true;
    } else {
      die("unknown request field");
    }
  }
  if (!hd || !hg || !hn || !hk) die("missing dimensions");
  if (std::find(kVariants.begin(), kVariants.end(), request.variant) == kVariants.end())
    die("unknown variant");
  const auto payload = split(line.substr(colon + 1), ';');
  if (payload.size() != 4) die("request needs four payload sections");
  for (const auto section : payload) request.sections.push_back(tokens(section));
  return request;
}

void segment(std::string& result, std::string_view name, std::span<const std::uint8_t> values) {
  result += " ; "; result += name; result += '=';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) result += ' ';
    char text[3]; std::snprintf(text, sizeof text, "%02x", static_cast<unsigned>(values[i]));
    result += text;
  }
}

void segment(std::string& result, std::string_view name, std::span<const std::uint16_t> values) {
  result += " ; "; result += name; result += '=';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) result += ' ';
    char text[5]; std::snprintf(text, sizeof text, "%04x", static_cast<unsigned>(values[i]));
    result += text;
  }
}

void segment(std::string& result, std::string_view name, std::span<const std::uint32_t> values) {
  result += " ; "; result += name; result += '=';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) result += ' ';
    char text[9]; std::snprintf(text, sizeof text, "%08x", values[i]);
    result += text;
  }
}

struct Storage {
  std::size_t d, g, n, k, m, input_count;
  std::vector<std::uint16_t> input, wo_a, middle, result, out, trace_middle;
  std::vector<std::uint8_t> wo_b_codes, wo_b_scales, codes, scales, trace_codes, trace_scales;
  std::vector<std::uint32_t> accumulators, trace_accumulators;

  explicit Storage(const Request& request)
      : d(request.d), g(request.g), n(request.n), k(request.k), m(g * n), input_count(g * k) {}

  void allocate() {
    accumulators.assign(m + kPad, kFill32); middle.assign(m + kPad, kFill16);
    codes.assign(m + kPad, kFill8); scales.assign(m / 32 + kPad, kFill8);
    result.assign(d + kPad, kFill16); out.assign(d + kPad, kFill16);
    trace_accumulators.assign(m + kPad, kFill32); trace_middle.assign(m + kPad, kFill16);
    trace_codes.assign(m + kPad, kFill8); trace_scales.assign(m / 32 + kPad, kFill8);
  }

  core::AttentionOutputProjectionParams params() const {
    return {{g, n, k, wo_a}, {d, m, wo_b_codes, wo_b_scales}};
  }
  core::AttentionOutputProjectionWorkspace workspace() {
    return {{{accumulators.data(), m}}, {middle.data(), m},
            {{codes.data(), m}, {scales.data(), m / 32}}, {result.data(), d}};
  }
  detail::AttentionOutputProjectionTrace trace() {
    return {{trace_accumulators.data(), m}, {trace_middle.data(), m},
            {trace_codes.data(), m}, {trace_scales.data(), m / 32}};
  }
  detail::AttentionOutputProjectionShape shape() const { return {d, g, n, k}; }

  bool tails_intact() const {
    const auto tail = [](const auto& values, auto fill) {
      return std::all_of(values.end() - kPad, values.end(), [fill](auto value) { return value == fill; });
    };
    return tail(accumulators, kFill32) && tail(middle, kFill16) && tail(codes, kFill8) &&
           tail(scales, kFill8) && tail(result, kFill16) && tail(out, kFill16) &&
           tail(trace_accumulators, kFill32) && tail(trace_middle, kFill16) &&
           tail(trace_codes, kFill8) && tail(trace_scales, kFill8);
  }
};

Storage load(const Request& request) {
  const std::size_t m = detail::check_attention_output_projection_shape(
      {request.d, request.g, request.n, request.k});
  const std::array<std::size_t, 4> expected = {
      request.g * request.k, request.g * request.n * request.k,
      request.d * m, (request.d / 32) * (m / 32)};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (request.sections[i].size() != expected[i]) die("payload length does not match dimensions");
  }
  Storage s(request); s.allocate();
  s.input = narrow<std::uint16_t>(request.sections[0]);
  s.wo_a = narrow<std::uint16_t>(request.sections[1]);
  s.wo_b_codes = narrow<std::uint8_t>(request.sections[2]);
  s.wo_b_scales = narrow<std::uint8_t>(request.sections[3]);
  return s;
}

std::uint32_t clamp_magnitude(std::uint32_t bits) {
  constexpr std::uint32_t kFp8Max = 0x43E00000u;
  return (bits & 0x80000000u) | std::min(bits & 0x7FFFFFFFu, kFp8Max);
}

std::uint32_t scale_down(std::uint32_t bits, int exponent) {
  const unsigned field = (bits >> 23) & 0xFFu;
  const std::uint32_t significand =
      (bits & 0x7FFFFFu) | (field == 0 ? 0u : 0x800000u);
  const int binary_exponent = field == 0 ? -149 : static_cast<int>(field) - 150;
  return quant::detail::binary_to_fp32(bits & 0x80000000u, significand,
                                       binary_exponent - exponent);
}

void quantize_fp32_accumulators(Storage& s) {
  constexpr std::uint32_t kAmaxFloor = 0x38D1B717u;
  constexpr std::uint32_t kFp8MaxInverse = 0x3B124925u;
  for (std::size_t block = 0; block < s.m / 32; ++block) {
    const std::size_t offset = block * 32;
    std::uint32_t maximum = 0;
    for (std::size_t i = 0; i < 32; ++i)
      maximum = std::max(maximum, s.accumulators[offset + i] & 0x7FFFFFFFu);
    const std::uint32_t bounded = std::max(maximum, kAmaxFloor);
    const std::uint32_t product = quant::detail::multiply_finite(bounded, kFp8MaxInverse);
    const int exponent = static_cast<int>((product >> 23) & 0xFFu) - 127 +
                         ((product & 0x7FFFFFu) != 0);
    s.scales[block] = static_cast<std::uint8_t>(exponent + 127);
    for (std::size_t i = 0; i < 32; ++i) {
      const auto quotient = scale_down(s.accumulators[offset + i], exponent);
      s.codes[offset + i] = quant::detail::encode_e4m3fn(clamp_magnitude(quotient));
    }
  }
}

void rotate_groups(Storage& s) {
  const std::size_t width = s.k;
  std::rotate(s.input.begin(), s.input.begin() + static_cast<std::ptrdiff_t>(width), s.input.end());
}

void rotate_rows(Storage& s) {
  for (std::size_t group = 0; group < s.g; ++group) {
    const auto begin = s.wo_a.begin() + static_cast<std::ptrdiff_t>(group * s.n * s.k);
    std::rotate(begin, begin + static_cast<std::ptrdiff_t>(s.k),
                begin + static_cast<std::ptrdiff_t>(s.n * s.k));
  }
}

void reverse_columns(Storage& s) {
  for (std::size_t row = 0; row < s.m; ++row) {
    std::reverse(s.wo_a.begin() + static_cast<std::ptrdiff_t>(row * s.k),
                 s.wo_a.begin() + static_cast<std::ptrdiff_t>((row + 1) * s.k));
  }
}

void rotate_scales(Storage& s) {
  std::rotate(s.wo_b_scales.begin(), s.wo_b_scales.begin() + 1, s.wo_b_scales.end());
}

void fault_compose(Storage& s, std::string_view variant,
                   const core::AttentionOutputProjectionParams& params) {
  auto work = s.workspace();
  core::bf16_grouped_linear(s.input, params.wo_a, work.wo_a,
                            std::span<std::uint16_t>(s.middle).first(s.m));
  if (variant == "wrong-middle") {
    std::rotate(s.middle.begin(), s.middle.begin() + static_cast<std::ptrdiff_t>(s.n),
                s.middle.begin() + static_cast<std::ptrdiff_t>(s.m));
    quant::fp8_linear(std::span<const std::uint16_t>(s.middle).first(s.m), params.wo_b,
                      work.wo_b, std::span<std::uint16_t>(s.result).first(s.d));
  } else if (variant == "skip-bf16") {
    quantize_fp32_accumulators(s);
    for (std::size_t row = 0; row < s.d; ++row) {
      const auto weights = params.wo_b.w_codes.subspan(row * s.m, s.m);
      const auto weight_scales =
          params.wo_b.scale_b.subspan((row / 32) * (s.m / 32), s.m / 32);
      quant::fp8_grouped_dot(work.wo_b.input_codes, weights, work.wo_b.input_scales,
                             weight_scales,
                             std::span<std::uint16_t>(s.result).subspan(row, 1));
    }
  } else {
    for (std::size_t row = 0; row < s.d; ++row) {
      const auto weights = params.wo_b.w_codes.subspan(row * s.m, s.m);
      const auto weight_scales =
          params.wo_b.scale_b.subspan((row / 32) * (s.m / 32), s.m / 32);
      quant::fp8_grouped_dot(work.wo_b.input_codes, weights, work.wo_b.input_scales,
                             weight_scales,
                             std::span<std::uint16_t>(s.result).subspan(row, 1));
    }
  }
  std::copy_n(s.result.begin(), static_cast<std::ptrdiff_t>(s.d), s.out.begin());
}

bool readonly_same(const Storage& a, const Storage& b) {
  return a.input == b.input && a.wo_a == b.wo_a && a.wo_b_codes == b.wo_b_codes &&
         a.wo_b_scales == b.wo_b_scales;
}
bool formal_same(const Storage& a, const Storage& b) {
  return a.out == b.out && a.trace_accumulators == b.trace_accumulators &&
         a.trace_middle == b.trace_middle && a.trace_codes == b.trace_codes &&
         a.trace_scales == b.trace_scales;
}
bool storage_same(const Storage& a, const Storage& b) {
  return readonly_same(a, b) && formal_same(a, b) && a.accumulators == b.accumulators &&
         a.middle == b.middle && a.codes == b.codes && a.scales == b.scales &&
         a.result == b.result;
}

std::string run(const Request& request) {
  try {
    Storage s = load(request);
    if (request.variant == "wrong-group") rotate_groups(s);
    else if (request.variant == "wrong-row") rotate_rows(s);
    else if (request.variant == "wrong-k") reverse_columns(s);
    else if (request.variant == "wrong-scale") rotate_scales(s);
    else if (request.variant == "reject-late-wo-a") s.wo_a.back() = 0x7F80u;
    else if (request.variant == "reject-late-code") s.wo_b_codes.back() = 0x7Fu;
    else if (request.variant == "reject-late-scale") s.wo_b_scales.back() = 0xFFu;

    auto params = s.params();
    std::span<const std::uint16_t> input = s.input;
    if (request.variant == "reject-short-input") input = input.first(input.size() - 1);
    else if (request.variant == "reject-short-wo-a")
      params.wo_a.weight_bf16 = params.wo_a.weight_bf16.first(params.wo_a.weight_bf16.size() - 1);
    else if (request.variant == "reject-short-wo-b-code")
      params.wo_b.w_codes = params.wo_b.w_codes.first(params.wo_b.w_codes.size() - 1);
    else if (request.variant == "reject-short-wo-b-scale")
      params.wo_b.scale_b = params.wo_b.scale_b.first(params.wo_b.scale_b.size() - 1);

    auto out = std::span<std::uint16_t>(s.out).first(s.d);
    auto work = s.workspace();
    if (request.variant == "reject-capacity") out = out.first(out.size() - 1);
    else if (request.variant == "reject-alias-output") out = work.wo_a_bf16.first(s.d);

    const Storage before = s;
    try {
      if (request.variant == "wrong-middle" || request.variant == "skip-bf16" ||
          request.variant == "skip-quant") {
        fault_compose(s, request.variant, params);
        if (request.trace) {
          std::copy_n(s.accumulators.begin(), static_cast<std::ptrdiff_t>(s.m), s.trace_accumulators.begin());
          std::copy_n(s.middle.begin(), static_cast<std::ptrdiff_t>(s.m), s.trace_middle.begin());
          std::copy_n(s.codes.begin(), static_cast<std::ptrdiff_t>(s.m), s.trace_codes.begin());
          std::copy_n(s.scales.begin(), static_cast<std::ptrdiff_t>(s.m / 32), s.trace_scales.begin());
        }
      } else if (request.trace) {
        detail::trace_attention_output_projection_for_shape(input, params, work, out, s.trace(), s.shape());
      } else {
        detail::attention_output_projection_for_shape(input, params, work, out, s.shape());
      }
    } catch (const std::invalid_argument&) {
      return std::string("err invalid_argument changed=") + (!storage_same(s, before) ? "1" : "0") +
             " formal=" + (!formal_same(s, before) ? "1" : "0");
    } catch (const std::runtime_error&) {
      return std::string("err runtime_error changed=") + (!storage_same(s, before) ? "1" : "0") +
             " formal=" + (!formal_same(s, before) ? "1" : "0");
    }
    if (!s.tails_intact()) die("successful call changed a tail");
    if (!readonly_same(s, before)) die("successful call changed read-only material");
    if (request.variant.starts_with("reject-")) die("rejection variant unexpectedly succeeded");

    std::string response = "ok";
    segment(response, "out", std::span<const std::uint16_t>(s.out).first(s.d));
    if (request.trace) {
      segment(response, "wo_a_accumulator_bits",
              std::span<const std::uint32_t>(s.trace_accumulators).first(s.m));
      segment(response, "wo_a_bf16", std::span<const std::uint16_t>(s.trace_middle).first(s.m));
      segment(response, "wo_b_codes", std::span<const std::uint8_t>(s.trace_codes).first(s.m));
      segment(response, "wo_b_scales",
              std::span<const std::uint8_t>(s.trace_scales).first(s.m / 32));
    }
    return response;
  } catch (const std::invalid_argument&) {
    return "err invalid_argument changed=0 formal=0";
  }
}

std::string corrupt(std::string response) {
  const auto marker = response.find("out=");
  if (marker != std::string::npos && marker + 4 < response.size())
    response[marker + 4] = response[marker + 4] == '0' ? '1' : '0';
  return response;
}

}  // namespace

int main(int argc, char** argv) {
  std::string fault = "none";
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg.starts_with("--fault=")) fault = arg.substr(8);
    else die("unknown argument");
  }
  constexpr std::array<std::string_view, 9> faults = {
      "none", "crash", "exit", "garbage", "mismatch", "drop", "extra", "missing", "overwide"};
  if (std::find(faults.begin(), faults.end(), fault) == faults.end()) die("unknown --fault value");

  const unsigned initial = _mm_getcsr();
  std::ios::sync_with_stdio(false);
  std::string line;
  std::size_t served = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (line.size() > kMaxRequestBytes) die("request too large");
    if (fault == "crash") std::abort();
    std::string response = run(parse(line));
    if (fault == "garbage" && served == 0) response = "zzz";
    if (fault == "mismatch") response = corrupt(std::move(response));
    if (fault == "extra") response += " ; bogus=00";
    if (fault == "missing") {
      const auto marker = response.rfind(" ; ");
      if (marker != std::string::npos) response.erase(marker);
    }
    if (fault == "overwide") {
      const auto marker = response.find("out=");
      if (marker != std::string::npos) response.insert(marker + 4, "0");
    }
    if (!(fault == "drop" && std::cin.peek() == EOF)) std::cout << response << '\n';
    if (fault == "exit") { std::cout.flush(); std::exit(3); }
    ++served;
  }
  std::cout.flush();
  if ((_mm_getcsr() & ~0x3Fu) != (initial & ~0x3Fu)) die("MXCSR control bits changed");
  return std::cout ? 0 : 2;
}
