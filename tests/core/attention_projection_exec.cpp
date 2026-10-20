// P0038 production ATTENTION scalar executor. Test protocol, not production.
//
// Request:  attention d=<D> r=<R> heads=<A> head_dim=<L> [trace=<0|1>]
//           [variant=<name>] : <input BF16> ; <wq_a codes> ; <wq_a scales>
//           ; <q_norm BF16> ; <wq_b codes> ; <wq_b scales> ; <wkv codes>
//           ; <wkv scales> ; <kv_norm BF16>
// Response: ok ; q=<A*L words> ; kv=<L words> [trace fields]
//           err invalid_argument changed=<0|1> formal=<0|1>
// Fields, sections and tokens outside this protocol are faults. All buffers are
// allocated at their exact effective size plus a visible sentinel tail.

#include "df/core/attention_projection.h"
#include "attention_projection_detail.h"

#include <algorithm>
#include <array>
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

[[noreturn]] void die(const std::string& message) {
  std::cerr << "attention_projection_exec: " << message << '\n';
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
    if (item.empty()) continue;
    result.push_back(number(item, 16));
  }
  return result;
}

template <class T>
std::vector<T> narrow(const std::vector<std::uint64_t>& values) {
  using U = std::make_unsigned_t<T>;
  std::vector<T> result;
  result.reserve(values.size());
  for (const auto value : values) {
    if (value > std::numeric_limits<U>::max()) die("token exceeds the input element width");
    result.push_back(static_cast<T>(value));
  }
  return result;
}

bool known_variant(std::string_view variant) {
  constexpr std::array<std::string_view, 24> names = {
      "correct",
      "skip-q-norm",
      "wrong-q-intermediate",
      "truncate-qr",
      "omit-q-a",
      "stale-requant",
      "skip-kv-norm",
      "wrong-kv-intermediate",
      "truncate-kv",
      "wrong-q-scale-band",
      "wrong-q-weight-rows",
      "wrong-kv-scale-band",
      "wrong-kv-weight-rows",
      "reject-short-q-norm",
      "reject-short-wq-b-codes",
      "reject-short-wkv-scales",
      "reject-short-input",
      "reject-nonfinite-input",
      "reject-nonfinite-kv-norm",
      "reject-late-code",
      "reject-late-scale",
      "reject-alias-output",
      "reject-capacity",
      "reject-cross-wq-a-rows",
  };
  return std::find(names.begin(), names.end(), variant) != names.end();
}

struct Request {
  bool trace = false;
  std::string variant = "correct";
  std::size_t d = 0, r = 0, heads = 0, head_dim = 0;
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse(std::string_view line) {
  const auto colon = line.find(':');
  if (colon == std::string_view::npos) die("request lacks ':'");
  const auto head = split(trim(line.substr(0, colon)), ' ');
  if (head.empty() || head[0] != "attention") die("expected attention request");
  Request request;
  bool has_d = false, has_r = false, has_heads = false, has_head_dim = false;
  bool has_trace = false, has_variant = false;
  for (std::size_t index = 1; index < head.size(); ++index) {
    const auto field = head[index];
    if (field.empty()) continue;
    if (field.starts_with("d=")) {
      if (has_d) die("duplicate d");
      request.d = number(field.substr(2), 10);
      has_d = true;
    } else if (field.starts_with("r=")) {
      if (has_r) die("duplicate r");
      request.r = number(field.substr(2), 10);
      has_r = true;
    } else if (field.starts_with("heads=")) {
      if (has_heads) die("duplicate heads");
      request.heads = number(field.substr(6), 10);
      has_heads = true;
    } else if (field.starts_with("head_dim=")) {
      if (has_head_dim) die("duplicate head_dim");
      request.head_dim = number(field.substr(9), 10);
      has_head_dim = true;
    } else if (field.starts_with("trace=")) {
      if (has_trace) die("duplicate trace");
      const auto value = number(field.substr(6), 10);
      if (value > 1) die("trace must be 0 or 1");
      request.trace = value == 1;
      has_trace = true;
    } else if (field.starts_with("variant=")) {
      if (has_variant) die("duplicate variant");
      request.variant = std::string(field.substr(8));
      has_variant = true;
    } else {
      die("unknown request field");
    }
  }
  if (!has_d || !has_r || !has_heads || !has_head_dim) die("missing dimensions");
  if (!known_variant(request.variant)) die("unknown variant");
  const auto payload = split(line.substr(colon + 1), ';');
  if (payload.size() != 9) die("request needs exactly nine payload sections");
  for (const auto section : payload) request.sections.push_back(tokens(section));
  return request;
}

void segment(std::string& result, std::string_view name, std::span<const std::uint8_t> values) {
  result += " ; "; result += name; result += '=';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) result += ' ';
    char buffer[3];
    std::snprintf(buffer, sizeof buffer, "%02x", static_cast<unsigned>(values[i]));
    result += buffer;
  }
}

void segment(std::string& result, std::string_view name, std::span<const std::uint16_t> values) {
  result += " ; "; result += name; result += '=';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) result += ' ';
    char buffer[5];
    std::snprintf(buffer, sizeof buffer, "%04x", static_cast<unsigned>(values[i]));
    result += buffer;
  }
}

struct Storage {
  std::size_t d, r, heads, head_dim, qcount, l;
  std::vector<std::uint16_t> input, q_norm_weight, kv_norm_weight;
  std::vector<std::uint8_t> wq_a_codes, wq_a_scales, wq_b_codes, wq_b_scales, wkv_codes,
      wkv_scales;
  std::vector<std::uint8_t> qa_codes, qa_scales, qb_codes, qb_scales, kv_codes, kv_scales;
  std::vector<std::uint32_t> qnorm_normalized, qnorm_weighted, kvnorm_normalized,
      kvnorm_weighted;
  std::vector<std::uint16_t> qa_bf16, qr_bf16, kv_projected_bf16, q_bf16, kv_bf16, q_out,
      kv_out;
  std::vector<std::uint8_t> t_qa_codes, t_qa_scales, t_qb_codes, t_qb_scales, t_kv_codes,
      t_kv_scales;
  std::vector<std::uint16_t> t_qa_bf16, t_qr_bf16, t_kv_projected_bf16;

  Storage(const Request& request, std::size_t q)
      : d(request.d), r(request.r), heads(request.heads), head_dim(request.head_dim),
        qcount(q), l(request.head_dim) {}

  bool tails_intact() const {
    const auto intact = [](const auto& values, auto fill) {
      return std::all_of(values.end() - kPad, values.end(),
                         [fill](auto value) { return value == fill; });
    };
    for (const auto* values : {&qa_codes, &qa_scales, &qb_codes, &qb_scales, &kv_codes, &kv_scales,
                              &t_qa_codes, &t_qa_scales, &t_qb_codes, &t_qb_scales,
                              &t_kv_codes, &t_kv_scales}) {
      if (!intact(*values, kFill8)) return false;
    }
    for (const auto* values : {&qnorm_normalized, &qnorm_weighted, &kvnorm_normalized, &kvnorm_weighted}) {
      if (!intact(*values, kFill32)) return false;
    }
    for (const auto* values : {&qa_bf16, &qr_bf16, &kv_projected_bf16, &q_bf16, &kv_bf16,
                              &q_out, &kv_out, &t_qa_bf16, &t_qr_bf16, &t_kv_projected_bf16}) {
      if (!intact(*values, kFill16)) return false;
    }
    return true;
  }

  void allocate() {
    qa_codes.assign(d + kPad, kFill8); qa_scales.assign(d / 32 + kPad, kFill8);
    qb_codes.assign(r + kPad, kFill8); qb_scales.assign(r / 32 + kPad, kFill8);
    kv_codes.assign(d + kPad, kFill8); kv_scales.assign(d / 32 + kPad, kFill8);
    qnorm_normalized.assign(r + kPad, kFill32); qnorm_weighted.assign(r + kPad, kFill32);
    kvnorm_normalized.assign(l + kPad, kFill32); kvnorm_weighted.assign(l + kPad, kFill32);
    qa_bf16.assign(r + kPad, kFill16); qr_bf16.assign(r + kPad, kFill16);
    kv_projected_bf16.assign(l + kPad, kFill16);
    q_bf16.assign(qcount + kPad, kFill16); kv_bf16.assign(l + kPad, kFill16);
    q_out.assign(qcount + kPad, kFill16); kv_out.assign(l + kPad, kFill16);
    t_qa_codes.assign(d + kPad, kFill8); t_qa_scales.assign(d / 32 + kPad, kFill8);
    t_qb_codes.assign(r + kPad, kFill8); t_qb_scales.assign(r / 32 + kPad, kFill8);
    t_kv_codes.assign(d + kPad, kFill8); t_kv_scales.assign(d / 32 + kPad, kFill8);
    t_qa_bf16.assign(r + kPad, kFill16); t_qr_bf16.assign(r + kPad, kFill16);
    t_kv_projected_bf16.assign(l + kPad, kFill16);
  }

  detail::AttentionProjectionShape shape() const { return {d, r, heads, head_dim}; }

  core::AttentionProjectionParams params() const {
    return {{r, d, wq_a_codes, wq_a_scales},
            {qcount, r, wq_b_codes, wq_b_scales},
            {l, d, wkv_codes, wkv_scales},
            q_norm_weight,
            kv_norm_weight};
  }

  core::AttentionProjectionWorkspace workspace() {
    return {{{qa_codes.data(), d}, {qa_scales.data(), d / 32}},
            {{qb_codes.data(), r}, {qb_scales.data(), r / 32}},
            {{kv_codes.data(), d}, {kv_scales.data(), d / 32}},
            {{qnorm_normalized.data(), r}, {qnorm_weighted.data(), r}},
            {{kvnorm_normalized.data(), l}, {kvnorm_weighted.data(), l}},
            {qa_bf16.data(), r}, {qr_bf16.data(), r}, {kv_projected_bf16.data(), l},
            {q_bf16.data(), qcount}, {kv_bf16.data(), l}};
  }

  detail::AttentionProjectionTrace trace() {
    return {{t_qa_codes.data(), d}, {t_qa_scales.data(), d / 32},
            {t_qa_bf16.data(), r}, {t_qr_bf16.data(), r},
            {t_qb_codes.data(), r}, {t_qb_scales.data(), r / 32},
            {t_kv_codes.data(), d}, {t_kv_scales.data(), d / 32},
            {t_kv_projected_bf16.data(), l}};
  }
};

void require_section(const Request& request, std::size_t index, std::size_t expected,
                     const char* name) {
  if (request.sections[index].size() != expected) {
    std::cerr << "attention_projection_exec: " << name << " length does not match dimensions\n";
    std::exit(2);
  }
}

Storage load(const Request& request) {
  const std::size_t qcount = detail::check_attention_projection_shape(
      {request.d, request.r, request.heads, request.head_dim});
  require_section(request, 0, request.d, "input");
  require_section(request, 1, request.r * request.d, "wq_a codes");
  require_section(request, 2, (request.r / 32) * (request.d / 32), "wq_a scales");
  require_section(request, 3, request.r, "q norm");
  require_section(request, 4, qcount * request.r, "wq_b codes");
  require_section(request, 5, (qcount / 32) * (request.r / 32), "wq_b scales");
  require_section(request, 6, request.head_dim * request.d, "wkv codes");
  require_section(request, 7, (request.head_dim / 32) * (request.d / 32), "wkv scales");
  require_section(request, 8, request.head_dim, "kv norm");

  Storage s(request, qcount);
  s.allocate();
  s.input = narrow<std::uint16_t>(request.sections[0]);
  s.wq_a_codes = narrow<std::uint8_t>(request.sections[1]);
  s.wq_a_scales = narrow<std::uint8_t>(request.sections[2]);
  s.q_norm_weight = narrow<std::uint16_t>(request.sections[3]);
  s.wq_b_codes = narrow<std::uint8_t>(request.sections[4]);
  s.wq_b_scales = narrow<std::uint8_t>(request.sections[5]);
  s.wkv_codes = narrow<std::uint8_t>(request.sections[6]);
  s.wkv_scales = narrow<std::uint8_t>(request.sections[7]);
  s.kv_norm_weight = narrow<std::uint16_t>(request.sections[8]);
  return s;
}

std::uint16_t bf16_rne(std::uint32_t bits) {
  const std::uint32_t lsb = (bits >> 16) & 1u;
  return static_cast<std::uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

std::uint16_t bf16_truncate(std::uint32_t bits) {
  return static_cast<std::uint16_t>(bits >> 16);
}

void shift_scale_bands(std::vector<std::uint8_t>& scales, std::size_t n, std::size_t k) {
  const std::size_t bands = n / 32, stride = k / 32;
  const std::vector<std::uint8_t> source = scales;
  for (std::size_t band = 0; band < bands; ++band) {
    const std::size_t from = ((band + 1) % bands) * stride;
    std::copy_n(source.begin() + static_cast<std::ptrdiff_t>(from), stride,
                scales.begin() + static_cast<std::ptrdiff_t>(band * stride));
  }
}

void rotate_weight_rows(std::vector<std::uint8_t>& codes, std::size_t k) {
  if (codes.size() > k) {
    std::rotate(codes.begin(), codes.begin() + static_cast<std::ptrdiff_t>(k), codes.end());
  }
}

void fault_compose(Storage& s, const Request& request,
                   const core::AttentionProjectionParams& params) {
  auto work = s.workspace();
  const auto input = std::span<const std::uint16_t>(s.input);
  const auto q_weight = std::span<const std::uint16_t>(s.q_norm_weight);
  const auto kv_weight = std::span<const std::uint16_t>(s.kv_norm_weight);
  const auto qa = std::span<std::uint16_t>(s.qa_bf16).first(s.r);
  const auto qr = std::span<std::uint16_t>(s.qr_bf16).first(s.r);
  const auto q = std::span<std::uint16_t>(s.q_bf16).first(s.qcount);
  const auto v = std::span<std::uint16_t>(s.kv_projected_bf16).first(s.l);
  const auto kv = std::span<std::uint16_t>(s.kv_bf16).first(s.l);
  std::span<const std::uint16_t> q_input = qr;

  if (request.variant == "omit-q-a") {
    core::rms_norm(input, q_weight, work.q_norm, qr);
  } else {
    quant::fp8_linear(input, params.wq_a, work.q_a_linear, qa);
    if (request.variant == "skip-q-norm") {
      std::copy(qa.begin(), qa.end(), qr.begin());
    } else {
      core::rms_norm(qa, q_weight, work.q_norm, qr);
      if (request.variant == "wrong-q-intermediate") {
        for (std::size_t i = 0; i < s.r; ++i) qr[i] = bf16_rne(work.q_norm.normalized_bits[i]);
      } else if (request.variant == "truncate-qr") {
        for (std::size_t i = 0; i < s.r; ++i) qr[i] = bf16_truncate(work.q_norm.weighted_bits[i]);
      }
    }
  }
  if (request.variant == "stale-requant") q_input = input;
  quant::fp8_linear(q_input, params.wq_b, work.q_b_linear, q);

  quant::fp8_linear(input, params.wkv, work.kv_linear, v);
  if (request.variant == "skip-kv-norm") {
    std::copy(v.begin(), v.end(), kv.begin());
  } else {
    core::rms_norm(v, kv_weight, work.kv_norm, kv);
    if (request.variant == "wrong-kv-intermediate") {
      for (std::size_t i = 0; i < s.l; ++i) kv[i] = bf16_rne(work.kv_norm.normalized_bits[i]);
    } else if (request.variant == "truncate-kv") {
      for (std::size_t i = 0; i < s.l; ++i) kv[i] = bf16_truncate(work.kv_norm.weighted_bits[i]);
    }
  }
  std::copy(q.begin(), q.end(), s.q_out.begin());
  std::copy(kv.begin(), kv.end(), s.kv_out.begin());
}

void trace_from_workspace(Storage& s) {
  std::copy_n(s.qa_codes.begin(), static_cast<std::ptrdiff_t>(s.d), s.t_qa_codes.begin());
  std::copy_n(s.qa_scales.begin(), static_cast<std::ptrdiff_t>(s.d / 32),
              s.t_qa_scales.begin());
  std::copy_n(s.qa_bf16.begin(), static_cast<std::ptrdiff_t>(s.r), s.t_qa_bf16.begin());
  std::copy_n(s.qr_bf16.begin(), static_cast<std::ptrdiff_t>(s.r), s.t_qr_bf16.begin());
  std::copy_n(s.qb_codes.begin(), static_cast<std::ptrdiff_t>(s.r), s.t_qb_codes.begin());
  std::copy_n(s.qb_scales.begin(), static_cast<std::ptrdiff_t>(s.r / 32),
              s.t_qb_scales.begin());
  std::copy_n(s.kv_codes.begin(), static_cast<std::ptrdiff_t>(s.d), s.t_kv_codes.begin());
  std::copy_n(s.kv_scales.begin(), static_cast<std::ptrdiff_t>(s.d / 32),
              s.t_kv_scales.begin());
  std::copy_n(s.kv_projected_bf16.begin(), static_cast<std::ptrdiff_t>(s.l),
              s.t_kv_projected_bf16.begin());
}

template <class T>
bool same(const std::vector<T>& left, const std::vector<T>& right) {
  return left == right;
}

bool readonly_same(const Storage& left, const Storage& right) {
  return same(left.input, right.input) && same(left.q_norm_weight, right.q_norm_weight) &&
         same(left.kv_norm_weight, right.kv_norm_weight) &&
         same(left.wq_a_codes, right.wq_a_codes) && same(left.wq_a_scales, right.wq_a_scales) &&
         same(left.wq_b_codes, right.wq_b_codes) && same(left.wq_b_scales, right.wq_b_scales) &&
         same(left.wkv_codes, right.wkv_codes) && same(left.wkv_scales, right.wkv_scales);
}

bool storage_same(const Storage& left, const Storage& right) {
  return readonly_same(left, right) && same(left.qa_codes, right.qa_codes) &&
         same(left.qa_scales, right.qa_scales) && same(left.qb_codes, right.qb_codes) &&
         same(left.qb_scales, right.qb_scales) && same(left.kv_codes, right.kv_codes) &&
         same(left.kv_scales, right.kv_scales) &&
         same(left.qnorm_normalized, right.qnorm_normalized) &&
         same(left.qnorm_weighted, right.qnorm_weighted) &&
         same(left.kvnorm_normalized, right.kvnorm_normalized) &&
         same(left.kvnorm_weighted, right.kvnorm_weighted) &&
         same(left.qa_bf16, right.qa_bf16) && same(left.qr_bf16, right.qr_bf16) &&
         same(left.kv_projected_bf16, right.kv_projected_bf16) &&
         same(left.q_bf16, right.q_bf16) && same(left.kv_bf16, right.kv_bf16) &&
         same(left.q_out, right.q_out) && same(left.kv_out, right.kv_out) &&
         same(left.t_qa_codes, right.t_qa_codes) &&
         same(left.t_qa_scales, right.t_qa_scales) &&
         same(left.t_qa_bf16, right.t_qa_bf16) && same(left.t_qr_bf16, right.t_qr_bf16) &&
         same(left.t_qb_codes, right.t_qb_codes) &&
         same(left.t_qb_scales, right.t_qb_scales) &&
         same(left.t_kv_codes, right.t_kv_codes) &&
         same(left.t_kv_scales, right.t_kv_scales) &&
         same(left.t_kv_projected_bf16, right.t_kv_projected_bf16);
}

bool formal_same(const Storage& left, const Storage& right) {
  return same(left.q_out, right.q_out) && same(left.kv_out, right.kv_out) &&
         same(left.t_qa_codes, right.t_qa_codes) &&
         same(left.t_qa_scales, right.t_qa_scales) &&
         same(left.t_qa_bf16, right.t_qa_bf16) && same(left.t_qr_bf16, right.t_qr_bf16) &&
         same(left.t_qb_codes, right.t_qb_codes) &&
         same(left.t_qb_scales, right.t_qb_scales) &&
         same(left.t_kv_codes, right.t_kv_codes) &&
         same(left.t_kv_scales, right.t_kv_scales) &&
         same(left.t_kv_projected_bf16, right.t_kv_projected_bf16);
}

std::string run(const Request& request) {
  try {
    Storage s = load(request);
    if (request.variant == "wrong-q-scale-band") {
      shift_scale_bands(s.wq_b_scales, s.qcount, s.r);
    } else if (request.variant == "wrong-q-weight-rows") {
      rotate_weight_rows(s.wq_b_codes, s.r);
    } else if (request.variant == "wrong-kv-scale-band") {
      shift_scale_bands(s.wkv_scales, s.l, s.d);
    } else if (request.variant == "wrong-kv-weight-rows") {
      rotate_weight_rows(s.wkv_codes, s.d);
    } else if (request.variant == "reject-nonfinite-input") {
      s.input.back() = 0x7F80u;
    } else if (request.variant == "reject-nonfinite-kv-norm") {
      s.kv_norm_weight.back() = 0x7F80u;
    } else if (request.variant == "reject-late-code") {
      s.wq_b_codes.back() = 0x7Fu;
    } else if (request.variant == "reject-late-scale") {
      s.wkv_scales.back() = 0xFFu;
    }

    auto params = s.params();
    if (request.variant == "reject-short-q-norm") {
      params.q_norm_weight = params.q_norm_weight.first(params.q_norm_weight.size() - 1);
    } else if (request.variant == "reject-short-wq-b-codes") {
      params.wq_b.w_codes = params.wq_b.w_codes.first(params.wq_b.w_codes.size() - 1);
    } else if (request.variant == "reject-short-wkv-scales") {
      params.wkv.scale_b = params.wkv.scale_b.first(params.wkv.scale_b.size() - 1);
    } else if (request.variant == "reject-cross-wq-a-rows") {
      params.wq_a.n += 32;
    }

    std::span<const std::uint16_t> input = s.input;
    if (request.variant == "reject-short-input") input = input.first(input.size() - 1);
    auto qout = std::span<std::uint16_t>(s.q_out.data(), s.qcount);
    auto kvout = std::span<std::uint16_t>(s.kv_out.data(), s.l);
    if (request.variant == "reject-capacity") {
      qout = qout.first(qout.size() - 1);
    } else if (request.variant == "reject-alias-output") {
      kvout = std::span<std::uint16_t>(s.q_out.data(), s.l);
    }

    const bool component_fault =
        request.variant == "stale-requant" || request.variant == "skip-q-norm" ||
        request.variant == "wrong-q-intermediate" || request.variant == "truncate-qr" ||
        request.variant == "omit-q-a" || request.variant == "skip-kv-norm" ||
        request.variant == "wrong-kv-intermediate" || request.variant == "truncate-kv";

    const Storage before_call = s;
    try {
      if (component_fault) {
        fault_compose(s, request, params);
        if (request.trace) trace_from_workspace(s);
      } else if (request.trace) {
        detail::trace_attention_projection_for_shape(input, params, s.workspace(), qout, kvout,
                                                     s.trace(), s.shape());
      } else {
        detail::attention_projection_for_shape(input, params, s.workspace(), qout, kvout,
                                               s.shape());
      }
    } catch (const std::invalid_argument&) {
      const bool changed = !storage_same(s, before_call);
      const bool formal = !formal_same(s, before_call);
      return std::string("err invalid_argument changed=") + (changed ? "1" : "0") +
             " formal=" + (formal ? "1" : "0");
    } catch (const std::runtime_error&) {
      const bool changed = !storage_same(s, before_call);
      const bool formal = !formal_same(s, before_call);
      return std::string("err runtime_error changed=") + (changed ? "1" : "0") +
             " formal=" + (formal ? "1" : "0");
    } catch (const std::exception&) {
      return "err other changed=0 formal=0";
    }

    if (!s.tails_intact()) die("successful call changed workspace, output or trace tail");
    if (!readonly_same(s, before_call)) die("read-only material changed during a successful call");
    if (request.variant.rfind("reject-", 0) == 0) die("rejection variant unexpectedly succeeded");

    std::string response = "ok";
    segment(response, "q", std::span<const std::uint16_t>(s.q_out.data(), s.qcount));
    segment(response, "kv", std::span<const std::uint16_t>(s.kv_out.data(), s.l));
    if (request.trace) {
      segment(response, "q_a_codes", std::span<const std::uint8_t>(s.t_qa_codes.data(), s.d));
      segment(response, "q_a_scales",
              std::span<const std::uint8_t>(s.t_qa_scales.data(), s.d / 32));
      segment(response, "q_a_bf16", std::span<const std::uint16_t>(s.t_qa_bf16.data(), s.r));
      segment(response, "qr_bf16", std::span<const std::uint16_t>(s.t_qr_bf16.data(), s.r));
      segment(response, "q_b_codes", std::span<const std::uint8_t>(s.t_qb_codes.data(), s.r));
      segment(response, "q_b_scales",
              std::span<const std::uint8_t>(s.t_qb_scales.data(), s.r / 32));
      segment(response, "kv_codes", std::span<const std::uint8_t>(s.t_kv_codes.data(), s.d));
      segment(response, "kv_scales",
              std::span<const std::uint8_t>(s.t_kv_scales.data(), s.d / 32));
      segment(response, "kv_projected_bf16",
              std::span<const std::uint16_t>(s.t_kv_projected_bf16.data(), s.l));
    }
    return response;
  } catch (const std::invalid_argument&) {
    return "err invalid_argument changed=0 formal=0";
  }
}

std::string corrupt(std::string response) {
  const std::size_t marker = response.find(" ; ");
  if (marker != std::string::npos && marker + 6 < response.size()) {
    char& digit = response[marker + 5];
    digit = digit == '0' ? '1' : '0';
  }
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
  if (fault != "none" && fault != "crash" && fault != "exit" && fault != "garbage" &&
      fault != "mismatch" && fault != "drop" && fault != "extra" && fault != "missing" &&
      fault != "overwide") {
    die("unknown --fault value");
  }

  const unsigned initial = _mm_getcsr();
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
    if (fault == "extra") response += " ; bogus=00";
    if (fault == "missing") {
      const std::size_t marker = response.rfind(" ; ");
      if (marker != std::string::npos) response.erase(marker);
    }
    if (fault == "overwide") {
      const std::size_t marker = response.find("q=");
      if (marker != std::string::npos && marker + 2 < response.size()) {
        response.insert(marker + 2, "0");
      }
    }
    if (!(fault == "drop" && std::cin.peek() == EOF)) std::cout << response << '\n';
    if (fault == "exit") {
      std::cout.flush();
      std::exit(3);
    }
    ++served;
  }
  std::cout.flush();
  if ((_mm_getcsr() & ~0x3Fu) != (initial & ~0x3Fu)) {
    die("MXCSR control bits changed while serving requests");
  }
  return std::cout ? 0 : 2;
}
