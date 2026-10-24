// P0044 production SWA-Block scalar executor. Test protocol only.
//
// The correct path calls the production same-core entry. Wrong-wiring variants
// are assembled here from the two accepted production sublayers so a faulty
// call completes and publishes its own numerical result; the correct Block
// composition is never reimplemented. No production fault switch is added.

#include "df/attn/swa_sublayer.h"
#include "df/core/ffn.h"
#include "df/core/full_moe.h"
#include "df/core/mhc.h"
#include "swa_block_detail.h"
#include "../../src/quant/detail.h"
#include "swa_sublayer_detail.h"
#include "swa_block_fixture.h"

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
namespace core = df::core;
namespace detail = df::block::detail;
namespace fixture_ns = swa_block_test;

constexpr std::string_view kVersion = "swa-block-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{64} << 20;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "swa_block_exec: " << message << '\n';
  std::exit(2);
}

std::string_view trim(std::string_view value) {
  while (!value.empty() && value.front() == ' ') value.remove_prefix(1);
  while (!value.empty() && value.back() == ' ') value.remove_suffix(1);
  return value;
}

std::vector<std::string_view> split(std::string_view value, char separator,
                                    bool keep_empty) {
  std::vector<std::string_view> result;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = value.find(separator, start);
    const std::size_t stop = end == std::string_view::npos ? value.size() : end;
    const auto item = trim(value.substr(start, stop - start));
    if (keep_empty || !item.empty()) result.push_back(item);
    if (end == std::string_view::npos) return result;
    start = end + 1;
  }
}

std::uint64_t number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() ||
      end != text.data() + text.size())
    die("malformed number");
  return value;
}

std::vector<std::uint64_t> tokens(std::string_view text) {
  std::vector<std::uint64_t> result;
  for (const auto item : split(text, ' ', false))
    result.push_back(number(item, 16));
  return result;
}

template <class T>
std::vector<T> narrow(const std::vector<std::uint64_t>& values) {
  std::vector<T> result;
  result.reserve(values.size());
  for (const auto value : values) result.push_back(static_cast<T>(value));
  return result;
}

struct Request {
  bool trace = false;
  std::uint32_t position = 0;
  unsigned precision = 12288;
  bool image = true;
  bool has_vl = true;
  std::string variant = "correct";
  std::size_t d = 0, q_rank = 0, heads = 0, head_dim = 0, groups = 0,
              o_rank = 0, intermediate = 0, experts = 0;
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse(std::string_view line) {
  const auto colon = line.find(':');
  if (colon == std::string_view::npos) die("request lacks ':'");
  const auto head = split(line.substr(0, colon), ' ', false);
  if (head.empty() || head.front() != kVersion)
    die("expected swa-block-v1 request");

  Request request;
  bool have_op = false, have_trace = false, have_variant = false;
  for (std::size_t index = 1; index < head.size(); ++index) {
    const auto field = head[index];
    const auto take = [&](std::string_view prefix, auto& target) {
      if (!field.starts_with(prefix)) return false;
      target = static_cast<std::decay_t<decltype(target)>>(
          number(field.substr(prefix.size()), 10));
      return true;
    };
    if (field.starts_with("op=")) {
      if (have_op) die("duplicate op");
      if (field.substr(3) != "evaluate") die("unknown op");
      have_op = true;
    } else if (field.starts_with("profile=")) {
      // Profile is descriptive; position is carried explicitly.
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
    } else if (take("position=", request.position)) {
    } else if (take("precision=", request.precision)) {
    } else if (take("image=", request.image)) {
    } else if (take("d=", request.d)) {
    } else if (take("q=", request.q_rank)) {
    } else if (take("a=", request.heads)) {
    } else if (take("l=", request.head_dim)) {
    } else if (take("g=", request.groups)) {
    } else if (take("o=", request.o_rank)) {
    } else if (take("i=", request.intermediate)) {
    } else if (take("e=", request.experts)) {
    } else if (take("vl=", request.has_vl)) {
    } else {
      die("unknown request field");
    }
  }
  if (!have_op || !have_trace || !have_variant)
    die("evaluate requires op, trace and variant");
  constexpr std::array<std::string_view, 12> variants = {
      "correct", "wrong-block-residual", "wrong-block-pre", "skip-residual",
      "double-residual", "wrong-returnpre", "wrong-kv", "runtime-mhc",
      "cert-exhaust", "bad-capacity"};
  if (std::find(variants.begin(), variants.end(), request.variant) ==
      variants.end())
    die("unknown variant");
  if (request.d == 0 || request.q_rank == 0 || request.heads == 0 ||
      request.head_dim == 0 || request.groups == 0 || request.o_rank == 0 ||
      request.intermediate == 0 || request.experts == 0)
    die("missing dimensions");

  const auto sections = split(line.substr(colon + 1), ';', true);
  for (const auto section : sections)
    request.sections.push_back(tokens(section));
  return request;
}

struct Layout {
  std::size_t residual, incoming, history, attn_fn, attn_scale, attn_base,
      attn_norm, wq_a_codes, wq_a_scales, wq_b_codes, wq_b_scales,
      wkv_codes, wkv_scales, q_norm, kv_norm, wo_a, wo_b_codes,
      wo_b_scales, sink, ffn_fn, ffn_scale, ffn_base, ffn_norm, gate, bias,
      bias_vl, expert_begin, shared_begin;
};

Layout layout(const Request& request) {
  const std::size_t d = request.d, q = request.q_rank, a = request.heads,
                    l = request.head_dim, g = request.groups,
                    o = request.o_rank,
                    e = request.experts;
  const std::size_t history_rows =
      std::min<std::size_t>(request.position, attn::kSwaWindow - 1);
  Layout result{};
  result.residual = core::kMhcCopies * d;
  result.incoming = core::kMhcCopies;
  result.history = history_rows * l;
  result.attn_fn = core::kMhcMixCount * core::kMhcCopies * d;
  result.attn_scale = 3;
  result.attn_base = core::kMhcMixCount;
  result.attn_norm = d;
  result.wq_a_codes = q * d;
  result.wq_a_scales = (q / 32) * (d / 32);
  result.wq_b_codes = (a * l) * q;
  result.wq_b_scales = ((a * l) / 32) * (q / 32);
  result.wkv_codes = l * d;
  result.wkv_scales = (l / 32) * (d / 32);
  result.q_norm = q;
  result.kv_norm = l;
  result.wo_a = g * o * (a * l / g);
  result.wo_b_codes = d * (g * o);
  result.wo_b_scales = (d / 32) * ((g * o) / 32);
  result.sink = a;
  result.ffn_fn = result.attn_fn;
  result.ffn_scale = 3;
  result.ffn_base = core::kMhcMixCount;
  result.ffn_norm = d;
  result.gate = e * d;
  result.bias = e;
  result.bias_vl = e;
  result.expert_begin = 26;
  result.shared_begin = result.expert_begin + 6 * e;
  return result;
}

std::size_t section_count(const Request& request) {
  return layout(request).shared_begin + 6;
}

void require_sections(const Request& request) {
  if (request.sections.size() != section_count(request))
    die("section count does not match the declared shape");
}

swa_block_test::Shape shape_of(const Request& request) {
  return {request.d, request.q_rank, request.heads, request.head_dim,
          request.groups, request.o_rank, request.intermediate,
          request.experts};
}

void load(const Request& request, fixture_ns::Fixture& fixture) {
  require_sections(request);
  const Layout sizes = layout(request);
  const auto& s = request.sections;
  const auto assign16 = [&](std::size_t index, std::vector<std::uint16_t>& target) {
    target = narrow<std::uint16_t>(s[index]);
  };
  const auto assign32 = [&](std::size_t index, std::vector<std::uint32_t>& target) {
    target = narrow<std::uint32_t>(s[index]);
  };
  const auto assign8 = [&](std::size_t index, std::vector<std::uint8_t>& target) {
    target = narrow<std::uint8_t>(s[index]);
  };
  (void)sizes;

  assign16(0, fixture.swa.residual);
  assign32(1, fixture.swa.incoming_pre);
  assign16(2, fixture.swa.swa.history);
  assign32(3, fixture.swa.fn);
  assign32(4, fixture.swa.scale);
  assign32(5, fixture.swa.base);
  assign16(6, fixture.swa.norm_weight);
  assign8(7, fixture.swa.swa.wq_a_codes);
  assign8(8, fixture.swa.swa.wq_a_scales);
  assign8(9, fixture.swa.swa.wq_b_codes);
  assign8(10, fixture.swa.swa.wq_b_scales);
  assign8(11, fixture.swa.swa.wkv_codes);
  assign8(12, fixture.swa.swa.wkv_scales);
  assign16(13, fixture.swa.swa.q_norm_weight);
  assign16(14, fixture.swa.swa.kv_norm_weight);
  assign16(15, fixture.swa.swa.wo_a_weight);
  assign8(16, fixture.swa.swa.wo_b_codes);
  assign8(17, fixture.swa.swa.wo_b_scales);
  assign32(18, fixture.swa.swa.sink);
  assign32(19, fixture.ffn_fn);
  assign32(20, fixture.ffn_scale);
  assign32(21, fixture.ffn_base);
  assign16(22, fixture.ffn_norm_weight);
  assign16(23, fixture.gate_weight);
  assign32(24, fixture.ffn_bias);
  assign32(25, fixture.ffn_bias_vl);

  fixture.expert_payloads.assign(request.experts, {});
  for (std::size_t expert = 0; expert < request.experts; ++expert) {
    const std::size_t base = 26 + 6 * expert;
    auto& payload = fixture.expert_payloads[expert];
    assign8(base + 0, payload.w1_packed);
    assign8(base + 1, payload.w1_scale);
    assign8(base + 2, payload.w2_packed);
    assign8(base + 3, payload.w2_scale);
    assign8(base + 4, payload.w3_packed);
    assign8(base + 5, payload.w3_scale);
  }
  const std::size_t shared = 26 + 6 * request.experts;
  assign8(shared + 0, fixture.shared_codes[0]);
  assign8(shared + 1, fixture.shared_scales[0]);
  assign8(shared + 2, fixture.shared_codes[1]);
  assign8(shared + 3, fixture.shared_scales[1]);
  assign8(shared + 4, fixture.shared_codes[2]);
  assign8(shared + 5, fixture.shared_scales[2]);
  fixture.refresh_experts();
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<const T> values) {
  using U = std::make_unsigned_t<T>;
  result += " ; ";
  result += name;
  result += '=';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index) result += ' ';
    char text[9];
    const auto value = static_cast<U>(values[index]);
    if constexpr (sizeof(T) == 1)
      std::snprintf(text, sizeof text, "%02x", static_cast<unsigned>(value));
    else if constexpr (sizeof(T) == 2)
      std::snprintf(text, sizeof text, "%04x", static_cast<unsigned>(value));
    else
      std::snprintf(text, sizeof text, "%08x", static_cast<unsigned>(value));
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

bool is_wrong_variant(std::string_view variant) {
  return variant == "wrong-block-residual" || variant == "wrong-block-pre" ||
         variant == "skip-residual" || variant == "double-residual" ||
         variant == "wrong-returnpre" || variant == "wrong-kv";
}

bool is_runtime_variant(std::string_view variant) {
  return variant == "runtime-mhc" || variant == "cert-exhaust";
}

std::uint32_t double_finite(std::uint32_t bits) {
  const std::uint32_t result =
      df::quant::detail::multiply_fp32(bits, 0x40000000u);
  if ((result & 0x7F800000u) == 0x7F800000u) die("comb doubling overflows");
  return result;
}

std::span<const std::uint16_t> residual_span(const fixture_ns::Fixture& f) {
  return f.swa.residual;
}
std::span<const std::uint32_t> incoming_span(const fixture_ns::Fixture& f) {
  return f.swa.incoming_pre;
}
std::span<const std::uint16_t> history_span(const fixture_ns::Fixture& f) {
  return f.swa.swa.history;
}

std::array<std::uint32_t, core::kMhcCopies> run_faulty_ffn_post(
    fixture_ns::Fixture& fixture, std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming, bool skip, bool duplicate) {
  auto params = fixture.params();
  auto work = fixture.ffn_workspace();
  const core::HcMixes mixes = core::hc_mixes(residual, params.ffn.hc);
  core::hc_pre(residual, incoming, work.pre, work.collapsed_bf16);
  core::rms_norm(work.collapsed_bf16, params.ffn.norm_weight, work.norm,
                 work.normalized_bf16);
  core::full_moe(work.normalized_bf16, params.ffn.gate, params.ffn.bias,
                 params.ffn.experts, params.ffn.shared_w1,
                 params.ffn.shared_w2, params.ffn.shared_w3, work.moe,
                 work.moe_bf16, params.ffn.image_token, params.ffn.bias_vl);
  std::vector<std::uint16_t> zero_residual;
  std::vector<std::uint32_t> doubled;
  std::span<const std::uint16_t> post_residual = residual;
  std::span<const std::uint32_t> post_comb = mixes.comb_bits;
  if (skip) {
    zero_residual.assign(residual.size(), 0);
    post_residual = zero_residual;
  } else if (duplicate) {
    doubled.resize(mixes.comb_bits.size());
    for (std::size_t index = 0; index < doubled.size(); ++index)
      doubled[index] = double_finite(mixes.comb_bits[index]);
    post_comb = doubled;
  }
  core::hc_post(work.moe_bf16, post_residual, mixes.post_bits, post_comb,
                work.post, fixture.out_prefix());
  return {mixes.pre_bits[0], mixes.pre_bits[1], mixes.pre_bits[2],
          mixes.pre_bits[3]};
}

std::array<std::uint32_t, core::kMhcCopies> run_wrong(
    fixture_ns::Fixture& fixture, const Request& request) {
  const bool reuse_seam =
      request.variant == "wrong-returnpre" && request.trace;
  std::array<std::uint32_t, core::kMhcCopies> attention_pre{};
  std::span<const std::uint16_t> attention_residual{};
  auto params = fixture.params();
  if (!reuse_seam) {
    auto attention_work = fixture.swa.workspace();
    attention_pre = attn::detail::evaluate_swa_sublayer(
        residual_span(fixture), incoming_span(fixture), fixture.position,
        history_span(fixture), params.attention, attention_work,
        fixture.swa.out_prefix(), fixture.swa.current_prefix(), nullptr,
        fixture.swa.shape<attn::detail::SwaAttentionShape>(), request.precision);
    attention_residual = fixture.swa.out_prefix();
    std::copy_n(fixture.swa.current_prefix().begin(), fixture.l,
                fixture.current_prefix().begin());
    std::copy(attention_residual.begin(), attention_residual.end(),
              fixture.t_attention_residual_bf16.begin());
    std::copy(attention_pre.begin(), attention_pre.end(),
              fixture.t_attention_pre_bits.begin());
  } else {
    attention_pre = {fixture.t_attention_pre_bits[0],
                     fixture.t_attention_pre_bits[1],
                     fixture.t_attention_pre_bits[2],
                     fixture.t_attention_pre_bits[3]};
    attention_residual = fixture.t_seam_residual_prefix();
  }

  if (request.variant == "wrong-block-residual") {
    return core::ffn(residual_span(fixture), attention_pre, params.ffn,
                     fixture.ffn_workspace(), fixture.out_prefix());
  }
  if (request.variant == "wrong-block-pre") {
    return core::ffn(attention_residual, incoming_span(fixture), params.ffn,
                     fixture.ffn_workspace(), fixture.out_prefix());
  }
  if (request.variant == "skip-residual") {
    return run_faulty_ffn_post(fixture, attention_residual, attention_pre,
                               true, false);
  }
  if (request.variant == "double-residual") {
    return run_faulty_ffn_post(fixture, attention_residual, attention_pre,
                               false, true);
  }
  if (request.variant == "wrong-kv") {
    const auto next = core::ffn(attention_residual, attention_pre, params.ffn,
                                fixture.ffn_workspace(), fixture.out_prefix());
    if (history_span(fixture).empty())
      die("wrong-kv needs a nonempty history");
    std::copy_n(history_span(fixture).begin(), fixture.l,
                fixture.current_prefix().begin());
    return next;
  }
  // wrong-returnpre: publish the Attention pre instead of the FFN pre.
  (void)core::ffn(attention_residual, attention_pre, params.ffn,
                  fixture.ffn_workspace(), fixture.out_prefix());
  return attention_pre;
}

std::array<std::uint32_t, core::kMhcCopies> run_correct(
    fixture_ns::Fixture& fixture, const Request& request, bool force_trace) {
  auto work = fixture.workspace();
  const auto shape = fixture.shape_of<detail::SwaBlockShape>();
  if (request.trace || force_trace) {
    auto trace = fixture.trace<detail::SwaBlockTrace>();
    return detail::evaluate_swa_block(
        residual_span(fixture), incoming_span(fixture), fixture.position,
        history_span(fixture), fixture.params(), work, fixture.out_prefix(),
        fixture.current_prefix(), &trace, shape, request.precision);
  }
  return detail::evaluate_swa_block(
      residual_span(fixture), incoming_span(fixture), fixture.position,
      history_span(fixture), fixture.params(), work, fixture.out_prefix(),
      fixture.current_prefix(), nullptr, shape, request.precision);
}

std::string make_success(const fixture_ns::Fixture& fixture,
                         const Request& request,
                         const std::array<std::uint32_t, core::kMhcCopies>& next_pre) {
  std::string result(kVersion);
  result += " ok";
  segment(result, "next_pre", std::span<const std::uint32_t>(next_pre));
  segment(result, "out",
          std::span<const std::uint16_t>(fixture.out.data(),
                                         core::kMhcCopies * fixture.d));
  segment(result, "current",
          std::span<const std::uint16_t>(fixture.current_kv_out.data(),
                                         fixture.l));
  if (request.trace) {
    segment(result, "seam_residual",
            std::span<const std::uint16_t>(
                fixture.t_attention_residual_bf16.data(),
                core::kMhcCopies * fixture.d));
    segment(result, "seam_pre",
            std::span<const std::uint32_t>(fixture.t_attention_pre_bits.data(),
                                           core::kMhcCopies));
  }
  return result;
}

std::string run_evaluate(const Request& request) {
  fixture_ns::Fixture fixture(shape_of(request), request.position,
                              request.image);
  load(request, fixture);
  if (request.variant == "runtime-mhc") fixture.make_ffn_mhc_overflow();
  fixture.reset_destinations();
  const fixture_ns::Fixture before = fixture;

  const bool wrong = is_wrong_variant(request.variant);
  const bool runtime = is_runtime_variant(request.variant);

  std::array<std::uint32_t, core::kMhcCopies> next_pre{};
  try {
    if (request.variant == "bad-capacity") {
      auto params = fixture.params();
      auto work = fixture.workspace();
      work.ffn.normalized_bf16 = work.ffn.normalized_bf16.first(fixture.d - 1);
      (void)detail::evaluate_swa_block(
          residual_span(fixture), incoming_span(fixture), fixture.position,
          history_span(fixture), params, work, fixture.out_prefix(),
          fixture.current_prefix(), nullptr,
          fixture.shape_of<detail::SwaBlockShape>(), request.precision);
      die("bad-capacity unexpectedly succeeded");
    }
    if (wrong) {
      if (request.variant == "wrong-returnpre" && request.trace) {
        next_pre = run_correct(fixture, request, true);
        std::copy_n(fixture.t_attention_pre_bits.begin(), core::kMhcCopies,
                    next_pre.begin());
      } else {
        next_pre = run_wrong(fixture, request);
      }
    } else if (request.variant == "cert-exhaust") {
      next_pre = run_correct(fixture, request, request.trace);
    } else {
      next_pre = run_correct(fixture, request, false);
    }
  } catch (const std::invalid_argument&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal results");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (!runtime && workspace_changed) die("external rejection changed workspace");
    return error_response("invalid_argument", workspace_changed, false);
  } catch (const std::overflow_error&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal results");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (!runtime && workspace_changed) die("external rejection changed workspace");
    return error_response("overflow_error", workspace_changed, false);
  } catch (const std::runtime_error&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal results");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (!runtime && workspace_changed) die("external rejection changed workspace");
    return error_response("runtime_error", workspace_changed, false);
  }

  if (runtime) die("runtime variant unexpectedly succeeded");
  if (!fixture.readonly_equal(before)) die("successful call changed readonly materials");
  if (!fixture.tails_intact()) die("successful call wrote protected tails");
  return make_success(fixture, request, next_pre);
}

std::string corrupt(std::string response) {
  const auto marker = response.find(" ; ");
  if (marker == std::string_view::npos) return response;
  const auto equal = response.find('=', marker);
  if (equal != std::string_view::npos && equal + 1 < response.size())
    response[equal + 1] = response[equal + 1] == '0' ? '1' : '0';
  return response;
}

void public_probe() {
  fixture_ns::Fixture fixture(fixture_ns::kPublicShape, 0, false);
  fixture.make_shared_zero_weights();
  fixture.reset_destinations();
  auto next = fixture_ns::Fixture(fixture);
  auto work = fixture.workspace();
  const std::array<std::uint32_t, core::kMhcCopies> result =
      df::block::swa_block(residual_span(fixture), incoming_span(fixture), 0,
                           history_span(fixture), fixture.params(), work,
                           fixture.out_prefix(), fixture.current_prefix());
  std::string response(kVersion);
  response += " public";
  segment(response, "next_pre", std::span<const std::uint32_t>(result));
  std::cout << response << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  std::string fault = "none";
  bool public_mode = false;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    if (argument.starts_with("--fault=")) fault = argument.substr(8);
    else if (argument == "--public-probe") public_mode = true;
    else die("unknown argument");
  }
  constexpr std::array<std::string_view, 9> faults = {
      "none", "crash", "exit", "garbage", "mismatch", "drop", "extra",
      "missing", "short"};
  if (std::find(faults.begin(), faults.end(), fault) == faults.end())
    die("unknown fault");

  const unsigned initial = _mm_getcsr();
  std::ios::sync_with_stdio(false);
  if (public_mode) {
    public_probe();
    if (_mm_getcsr() != initial) die("process changed MXCSR");
    return std::cout ? 0 : 2;
  }

  std::string line;
  std::size_t served = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (line.size() > kMaxRequestBytes) die("request too large");
    if (fault == "crash") std::abort();
    const unsigned before = _mm_getcsr();
    std::string response = run_evaluate(parse(line));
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
