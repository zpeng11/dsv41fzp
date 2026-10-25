// P0045 production Engram executor. Test protocol only.
//
// The correct path calls the private same-core entry. Wrong-wiring variants
// rewire accepted materials and then complete the same numerical path; the
// composition itself is never reimplemented here.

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
constexpr std::size_t kMaxRequestBytes = 262144;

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
  std::string variant = "correct";
  unsigned budget = 12288;
  fixture_ns::Fixture fixture{};
};

constexpr std::array<std::string_view, 27> kVariants = {{
    "correct",
    "wrong-residual",
    "wrong-q",
    "wrong-wkv-split",
    "wrong-rows",
    "bad-residual",
    "bad-q",
    "bad-k",
    "bad-rowcode",
    "bad-rowscale",
    "bad-wkvcode",
    "bad-wkvscale",
    "bad-hash",
    "bad-short-residual",
    "bad-short-hash",
    "bad-short-wcodes",
    "bad-short-rowscales",
    "bad-short-wkvscales",
    "bad-short-q",
    "bad-short-k",
    "bad-capacity",
    "bad-alias",
    "bad-budget",
    "runtime-rows",
    "runtime-kv",
    "runtime-dot",
    "cert-exhaust"}};

bool is_wrong(std::string_view variant) {
  return variant == "wrong-residual" || variant == "wrong-q" ||
         variant == "wrong-wkv-split" || variant == "wrong-rows";
}

bool is_domain_runtime(std::string_view variant) {
  return variant == "runtime-rows" || variant == "runtime-kv" ||
         variant == "runtime-dot";
}

bool is_external(std::string_view variant) {
  return variant.starts_with("bad-");
}

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() < 2 || header.front() != kVersion)
    die("expected engram-v1 request");
  Request request;
  bool have_op = false, have_shape = false, have_trace = false;
  bool have_variant = false, have_budget = false;
  std::string_view payload;
  for (std::size_t index = 1; index < header.size(); ++index) {
    const auto field = header[index];
    if (field.starts_with("op=")) {
      if (have_op) die("duplicate op");
      if (field.substr(3) != "evaluate") die("unknown op");
      have_op = true;
    } else if (field.starts_with("shape=")) {
      if (have_shape) die("duplicate shape");
      if (field.substr(6) != kShape) die("unknown shape");
      have_shape = true;
    } else if (field.starts_with("trace=")) {
      if (have_trace) die("duplicate trace");
      const auto value = number(field.substr(6), 10);
      if (value > 1) die("trace must be 0 or 1");
      request.trace = value != 0;
      have_trace = true;
    } else if (field.starts_with("variant=")) {
      if (have_variant) die("duplicate variant");
      request.variant = std::string(field.substr(8));
      have_variant = true;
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
  if (!have_op || !have_shape || !have_trace || !have_variant)
    die("evaluate requires op, shape, trace and variant");
  if (std::find(kVariants.begin(), kVariants.end(), request.variant) ==
      kVariants.end())
    die("unknown variant");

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

void rotate_residual(fixture_ns::Fixture& f) {
  std::vector<std::uint16_t> rotated(f.residual.size());
  for (std::size_t copy = 0; copy < kH; ++copy)
    std::copy_n(f.residual.begin() +
                    static_cast<std::ptrdiff_t>(((copy + 1) % kH) * f.d),
                f.d,
                rotated.begin() + static_cast<std::ptrdiff_t>(copy * f.d));
  f.residual = std::move(rotated);
}

void rotate_wkv(fixture_ns::Fixture& f) {
  const std::size_t k = f.c * f.j;
  const std::size_t n = (f.h + 1) * f.d;
  const std::size_t shift = f.h * f.d;
  std::vector<std::uint8_t> codes(f.wkv_codes.size());
  for (std::size_t row = 0; row < n; ++row)
    std::copy_n(f.wkv_codes.begin() +
                    static_cast<std::ptrdiff_t>(((row + shift) % n) * k),
                k, codes.begin() + static_cast<std::ptrdiff_t>(row * k));
  f.wkv_codes = std::move(codes);
  const std::size_t bands = n / 32, stride = k / 32;
  std::vector<std::uint8_t> scales(f.wkv_scales.size());
  for (std::size_t band = 0; band < bands; ++band)
    std::copy_n(f.wkv_scales.begin() +
                    static_cast<std::ptrdiff_t>(((band + shift / 32) % bands) *
                                                stride),
                stride,
                scales.begin() + static_cast<std::ptrdiff_t>(band * stride));
  f.wkv_scales = std::move(scales);
}

void reverse_rows(fixture_ns::Fixture& f) {
  std::vector<std::uint8_t> codes(f.row_codes.size());
  const std::size_t stride = f.j;
  for (std::size_t row = 0; row < f.c; ++row)
    std::copy_n(f.row_codes.begin() +
                    static_cast<std::ptrdiff_t>((f.c - 1 - row) * stride),
                stride,
                codes.begin() + static_cast<std::ptrdiff_t>(row * stride));
  f.row_codes = std::move(codes);
  const std::size_t scale_stride = f.j / 32;
  std::vector<std::uint8_t> scales(f.row_scales.size());
  for (std::size_t row = 0; row < f.c; ++row)
    std::copy_n(f.row_scales.begin() +
                    static_cast<std::ptrdiff_t>((f.c - 1 - row) * scale_stride),
                scale_stride,
                scales.begin() + static_cast<std::ptrdiff_t>(row * scale_stride));
  f.row_scales = std::move(scales);
  std::reverse(f.hash_ids.begin(), f.hash_ids.end());
}

void apply_wrong(fixture_ns::Fixture& f, std::string_view variant) {
  if (variant == "wrong-residual") {
    rotate_residual(f);
  } else if (variant == "wrong-q") {
    f.q_weight = f.k_weight;
  } else if (variant == "wrong-wkv-split") {
    rotate_wkv(f);
  } else if (variant == "wrong-rows") {
    reverse_rows(f);
  }
}

void apply_invalid(fixture_ns::Fixture& f, std::string_view variant,
                   std::size_t& capacity_short) {
  capacity_short = 0;
  if (variant == "bad-residual") f.residual.back() = 0x7FC1u;
  else if (variant == "bad-q") f.q_weight.back() = 0x7FC1u;
  else if (variant == "bad-k") f.k_weight.back() = 0x7FC1u;
  else if (variant == "bad-rowcode") f.row_codes.back() = 0x7Fu;
  else if (variant == "bad-rowscale") f.row_scales.back() = 0xFFu;
  else if (variant == "bad-wkvcode") f.wkv_codes.back() = 0x7Fu;
  else if (variant == "bad-wkvscale") f.wkv_scales.back() = 0xFFu;
  else if (variant == "bad-hash") f.hash_ids.front() = detail::kEngramTableRows;
  else if (variant == "bad-short-residual") f.residual.pop_back();
  else if (variant == "bad-short-hash") f.hash_ids.pop_back();
  else if (variant == "bad-short-wcodes") f.row_codes.pop_back();
  else if (variant == "bad-short-rowscales") f.row_scales.pop_back();
  else if (variant == "bad-short-wkvscales") f.wkv_scales.pop_back();
  else if (variant == "bad-short-q") f.q_weight.pop_back();
  else if (variant == "bad-short-k") f.k_weight.pop_back();
  else if (variant == "bad-capacity") capacity_short = 1;
  else if (variant == "bad-alias") {
    f.wkv_input_codes.assign(f.row_codes.begin(), f.row_codes.end());
  }
}

void apply_runtime(fixture_ns::Fixture& f, std::string_view variant) {
  if (variant == "runtime-rows") f.make_runtime_rows();
  else if (variant == "runtime-kv") f.make_runtime_kv();
  else if (variant == "runtime-dot") f.make_runtime_qk();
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
                           bool formal_changed) {
  std::string result(kVersion);
  result += " err ";
  result += kind;
  result += workspace_changed ? " workspace=1" : " workspace=0";
  result += formal_changed ? " formal=1" : " formal=0";
  return result;
}

std::string run_evaluate(Request& request) {
  fixture_ns::Fixture& f = request.fixture;
  if (is_wrong(request.variant)) apply_wrong(f, request.variant);
  std::size_t capacity_short = 0;
  if (is_external(request.variant))
    apply_invalid(f, request.variant, capacity_short);
  if (is_domain_runtime(request.variant))
    apply_runtime(f, request.variant);
  f.reset_destinations();
  const fixture_ns::Fixture before = f;

  auto params = f.params();
  auto work = f.workspace();
  if (capacity_short) work.merged_bits = work.merged_bits.first(
      work.merged_bits.size() - 1);
  if (request.variant == "bad-alias")
    work.rows_bf16 = {const_cast<std::uint16_t*>(f.residual.data()), f.c * f.j};
  auto trace = f.template trace<detail::EngramTrace>();
  const unsigned budget =
      request.variant == "cert-exhaust" ? 0
      : request.variant == "bad-budget" ? 1
                                        : request.budget;

  try {
    detail::evaluate_engram(f.residual_span(), params, work, f.out_prefix(),
                            request.trace ? &trace : nullptr,
                            f.template shape<detail::EngramShape>(), budget);
  } catch (const std::invalid_argument&) {
    if (is_wrong(request.variant)) die("wrong-wiring variant did not complete");
    if (!f.readonly_equal(before))
      die("rejection changed read-only materials");
    if (!before.formal_equal(f))
      die("rejection changed formal observations");
    if (!f.tails_intact()) die("rejection wrote protected tails");
    if (is_external(request.variant) && !f.workspace_equal(before))
      die("external rejection changed workspace");
    return error_response("invalid_argument", !f.workspace_equal(before),
                          !f.formal_equal(before));
  } catch (const std::overflow_error&) {
    if (is_wrong(request.variant)) die("wrong-wiring variant did not complete");
    if (!f.readonly_equal(before))
      die("rejection changed read-only materials");
    if (!before.formal_equal(f))
      die("rejection changed formal observations");
    if (!f.tails_intact()) die("rejection wrote protected tails");
    if (is_external(request.variant) && !f.workspace_equal(before))
      die("external rejection changed workspace");
    return error_response("overflow_error", !f.workspace_equal(before),
                          !f.formal_equal(before));
  } catch (const std::runtime_error&) {
    if (is_wrong(request.variant)) die("wrong-wiring variant did not complete");
    if (!f.readonly_equal(before))
      die("runtime failure changed read-only materials");
    if (!before.formal_equal(f))
      die("runtime failure changed formal observations");
    if (!f.tails_intact()) die("runtime failure wrote protected tails");
    return error_response("runtime_error", !f.workspace_equal(before),
                          !f.formal_equal(before));
  }

  if (is_external(request.variant) || is_domain_runtime(request.variant) ||
      request.variant == "cert-exhaust")
    die("rejection variant unexpectedly succeeded");
  if (!f.readonly_equal(before))
    die("successful call changed read-only materials");
  if (!f.tails_intact()) die("successful call wrote protected tails");
  if (std::none_of(f.out_prefix().begin(), f.out_prefix().end(),
                   [](std::uint16_t value) {
                     return value != fixture_ns::kFill16;
                   }))
    die("successful call did not write the residual prefix");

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

std::string corrupt(std::string response) {
  const auto marker = response.find(" ; ");
  if (marker == std::string::npos) return response;
  const auto equal = response.find('=', marker);
  if (equal != std::string::npos && equal + 1 < response.size())
    response[equal + 1] = response[equal + 1] == '0' ? '1' : '0';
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
  constexpr std::array<std::string_view, 9> faults = {
      "none", "crash", "exit", "garbage", "mismatch", "drop", "extra",
      "missing", "short"};
  if (std::find(faults.begin(), faults.end(), fault) == faults.end())
    die("unknown fault");

  const unsigned initial = _mm_getcsr();
  std::ios::sync_with_stdio(false);
  std::string line;
  std::size_t served = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (line.size() > kMaxRequestBytes) die("request too large");
    if (fault == "crash") std::abort();
    const unsigned before = _mm_getcsr();
    Request request = parse(line);
    std::string response = run_evaluate(request);
    if (_mm_getcsr() != before) die("request changed MXCSR");
    if (fault == "garbage" && served == 0) response = "not-the-protocol";
    if (fault == "mismatch") response = corrupt(std::move(response));
    if (fault == "extra") response += " ; bogus=00";
    if (fault == "missing") {
      const auto marker = response.rfind(" ; ");
      if (marker != std::string::npos) response.erase(marker);
    }
    if (fault == "short" && !response.empty()) response.pop_back();
    if (!(fault == "drop" && std::cin.peek() == EOF))
      std::cout << response << '\n';
    if (fault == "exit") {
      std::cout.flush();
      std::exit(3);
    }
    ++served;
  }
  std::cout.flush();
  if (_mm_getcsr() != initial) die("process changed MXCSR");
  return std::cout ? 0 : 2;
}
