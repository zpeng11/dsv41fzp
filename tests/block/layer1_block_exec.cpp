// P0046 production layer.1 composition scalar executor. Test protocol only.
//
// The correct path calls the production same-core entry. Wrong-wiring variants
// are assembled from the accepted public/detail component entries so a faulty
// call completes and publishes its own numerical result; the correct layer.1
// composition is never reimplemented. No production fault switch is added.

#include "df/block/layer1_block.h"
#include "engram_detail.h"
#include "layer1_block_detail.h"
#include "layer1_block_fixture.h"
#include "swa_block_detail.h"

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
namespace block_detail = df::block::detail;
namespace fixture_ns = layer1_block_test;

constexpr std::string_view kVersion = "layer1-block-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{256} << 20;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "layer1_block_exec: " << message << '\n';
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
  unsigned engram_precision = 12288;
  unsigned swa_precision = 12288;
  bool image = false;
  std::string variant = "correct";
  std::size_t d = 0, q_rank = 0, heads = 0, head_dim = 0, groups = 0,
              o_rank = 0, intermediate = 0, experts = 0, c = 0, j = 0;
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse(std::string_view line) {
  const auto colon = line.find(':');
  if (colon == std::string_view::npos) die("request lacks ':'");
  const auto head = split(line.substr(0, colon), ' ', false);
  if (head.empty() || head.front() != kVersion)
    die("expected layer1-block-v1 request");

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
    } else if (take("engram_precision=", request.engram_precision)) {
    } else if (take("swa_precision=", request.swa_precision)) {
    } else if (take("precision=", request.engram_precision)) {
      request.swa_precision = request.engram_precision;
    } else if (take("image=", request.image)) {
    } else if (take("d=", request.d)) {
    } else if (take("q=", request.q_rank)) {
    } else if (take("a=", request.heads)) {
    } else if (take("l=", request.head_dim)) {
    } else if (take("g=", request.groups)) {
    } else if (take("o=", request.o_rank)) {
    } else if (take("i=", request.intermediate)) {
    } else if (take("e=", request.experts)) {
    } else if (take("c=", request.c)) {
    } else if (take("j=", request.j)) {
    } else {
      die("unknown request field");
    }
  }
  if (!have_op || !have_trace || !have_variant)
    die("evaluate requires op, trace and variant");
  constexpr std::array<std::string_view, 6> variants = {
      "correct", "bypass-engram", "wrong-pre", "reorder", "cert-engram",
      "cert-swa"};
  if (std::find(variants.begin(), variants.end(), request.variant) ==
      variants.end())
    die("unknown variant");
  if (request.d == 0 || request.q_rank == 0 || request.heads == 0 ||
      request.head_dim == 0 || request.groups == 0 || request.o_rank == 0 ||
      request.intermediate == 0 || request.experts == 0 || request.c == 0 ||
      request.j == 0)
    die("missing dimensions");

  const auto sections = split(line.substr(colon + 1), ';', true);
  for (const auto section : sections)
    request.sections.push_back(tokens(section));
  return request;
}

// Section order joins the Engram prefix with the accepted Block payload:
// 0 residual, 1 incoming, 2 history, 3..9 Engram, 10..25 Attention,
// 26..32 FFN, then 6 fields per expert and 6 shared-expert fields.
struct Layout {
  std::size_t engram_hash, engram_codes, engram_scales, engram_wkv_codes,
      engram_wkv_scales, engram_q, engram_k, attn_fn, attn_scale, attn_base,
      attn_norm, wq_a_codes, wq_a_scales, wq_b_codes, wq_b_scales,
      attn_wkv_codes, attn_wkv_scales, q_norm, kv_norm, wo_a, wo_b_codes,
      wo_b_scales, sink, ffn_fn, ffn_scale, ffn_base, ffn_norm, gate, bias,
      bias_vl, expert_begin;
};

Layout layout(const Request& request) {
  const std::size_t d = request.d, q = request.q_rank, a = request.heads,
                    l = request.head_dim, g = request.groups,
                    o = request.o_rank, e = request.experts, c = request.c,
                    j = request.j;
  const std::size_t engram_rows = (core::kMhcCopies + 1) * d;
  const std::size_t engram_k = c * j;
  Layout result{};
  result.engram_hash = c;
  result.engram_codes = c * j;
  result.engram_scales = c * (j / 32);
  result.engram_wkv_codes = engram_rows * engram_k;
  result.engram_wkv_scales = (engram_rows / 32) * (engram_k / 32);
  result.engram_q = core::kMhcCopies * d;
  result.engram_k = core::kMhcCopies * d;
  result.attn_fn = core::kMhcMixCount * core::kMhcCopies * d;
  result.attn_scale = 3;
  result.attn_base = core::kMhcMixCount;
  result.attn_norm = d;
  result.wq_a_codes = q * d;
  result.wq_a_scales = (q / 32) * (d / 32);
  result.wq_b_codes = (a * l) * q;
  result.wq_b_scales = ((a * l) / 32) * (q / 32);
  result.attn_wkv_codes = l * d;
  result.attn_wkv_scales = (l / 32) * (d / 32);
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
  result.expert_begin = 33;
  return result;
}

std::size_t section_count(const Request& request) {
  return layout(request).expert_begin + 6 * request.experts + 6;
}

void require_sections(const Request& request) {
  if (request.sections.size() != section_count(request))
    die("section count does not match the declared shape");
}

fixture_ns::Shape shape_of(const Request& request) {
  return {request.d, request.q_rank, request.heads, request.head_dim,
          request.groups, request.o_rank, request.intermediate,
          request.experts, request.c, request.j};
}

void load(const Request& request, fixture_ns::Fixture& fixture) {
  require_sections(request);
  const auto& s = request.sections;
  const auto assign16 = [&](std::size_t index, std::vector<std::uint16_t>& target) {
    target = narrow<std::uint16_t>(s[index]);
  };
  const auto assign32 = [&](std::size_t index, std::vector<std::uint32_t>& target) {
    target = narrow<std::uint32_t>(s[index]);
  };
  const auto assign64 = [&](std::size_t index, std::vector<std::int64_t>& target) {
    target = narrow<std::int64_t>(s[index]);
  };
  const auto assign8 = [&](std::size_t index, std::vector<std::uint8_t>& target) {
    target = narrow<std::uint8_t>(s[index]);
  };

  assign16(0, fixture.engram.residual);
  assign32(1, fixture.block.swa.incoming_pre);
  assign16(2, fixture.block.swa.swa.history);
  assign64(3, fixture.engram.hash_ids);
  assign8(4, fixture.engram.row_codes);
  assign8(5, fixture.engram.row_scales);
  assign8(6, fixture.engram.wkv_codes);
  assign8(7, fixture.engram.wkv_scales);
  assign16(8, fixture.engram.q_weight);
  assign16(9, fixture.engram.k_weight);
  assign32(10, fixture.block.swa.fn);
  assign32(11, fixture.block.swa.scale);
  assign32(12, fixture.block.swa.base);
  assign16(13, fixture.block.swa.norm_weight);
  assign8(14, fixture.block.swa.swa.wq_a_codes);
  assign8(15, fixture.block.swa.swa.wq_a_scales);
  assign8(16, fixture.block.swa.swa.wq_b_codes);
  assign8(17, fixture.block.swa.swa.wq_b_scales);
  assign8(18, fixture.block.swa.swa.wkv_codes);
  assign8(19, fixture.block.swa.swa.wkv_scales);
  assign16(20, fixture.block.swa.swa.q_norm_weight);
  assign16(21, fixture.block.swa.swa.kv_norm_weight);
  assign16(22, fixture.block.swa.swa.wo_a_weight);
  assign8(23, fixture.block.swa.swa.wo_b_codes);
  assign8(24, fixture.block.swa.swa.wo_b_scales);
  assign32(25, fixture.block.swa.swa.sink);
  assign32(26, fixture.block.ffn_fn);
  assign32(27, fixture.block.ffn_scale);
  assign32(28, fixture.block.ffn_base);
  assign16(29, fixture.block.ffn_norm_weight);
  assign16(30, fixture.block.gate_weight);
  assign32(31, fixture.block.ffn_bias);
  assign32(32, fixture.block.ffn_bias_vl);

  fixture.block.expert_payloads.assign(request.experts, {});
  for (std::size_t expert = 0; expert < request.experts; ++expert) {
    const std::size_t base = 33 + 6 * expert;
    auto& payload = fixture.block.expert_payloads[expert];
    assign8(base + 0, payload.w1_packed);
    assign8(base + 1, payload.w1_scale);
    assign8(base + 2, payload.w2_packed);
    assign8(base + 3, payload.w2_scale);
    assign8(base + 4, payload.w3_packed);
    assign8(base + 5, payload.w3_scale);
  }
  const std::size_t shared = 33 + 6 * request.experts;
  assign8(shared + 0, fixture.block.shared_codes[0]);
  assign8(shared + 1, fixture.block.shared_scales[0]);
  assign8(shared + 2, fixture.block.shared_codes[1]);
  assign8(shared + 3, fixture.block.shared_scales[1]);
  assign8(shared + 4, fixture.block.shared_codes[2]);
  assign8(shared + 5, fixture.block.shared_scales[2]);
  fixture.block.refresh_experts();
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
  return variant == "bypass-engram" || variant == "wrong-pre" ||
         variant == "reorder";
}

bool is_runtime_variant(std::string_view variant) {
  return variant == "cert-engram" || variant == "cert-swa";
}

std::span<const std::uint16_t> residual_span(const fixture_ns::Fixture& f) {
  return f.residual_span();
}
std::span<const std::uint32_t> incoming_span(const fixture_ns::Fixture& f) {
  return f.incoming_span();
}
std::span<const std::uint16_t> history_span(const fixture_ns::Fixture& f) {
  return f.history_span();
}

void copy_engram_trace(fixture_ns::Fixture& fixture) {
  std::copy(fixture.engram_residual_prefix().begin(),
            fixture.engram_residual_prefix().end(),
            fixture.t_engram_residual_bf16.begin());
}

void copy_residual_trace(fixture_ns::Fixture& fixture) {
  std::copy(residual_span(fixture).begin(), residual_span(fixture).end(),
            fixture.t_engram_residual_bf16.begin());
}

unsigned engram_precision(const Request& request) {
  return request.variant == "cert-engram" ? 0u : request.engram_precision;
}

unsigned swa_precision(const Request& request) {
  return request.variant == "cert-swa" ? 0u : request.swa_precision;
}

std::array<std::uint32_t, core::kMhcCopies> run_correct(
    fixture_ns::Fixture& fixture, const Request& request, bool force_trace) {
  auto params = fixture.params();
  auto work = fixture.workspace();
  const auto shape = fixture.shape_of<block_detail::Layer1BlockShape>();
  if (request.trace || force_trace) {
    auto trace = fixture.trace<block_detail::Layer1BlockTrace>();
    return block_detail::evaluate_layer1_block(
        residual_span(fixture), incoming_span(fixture), fixture.position,
        history_span(fixture), params, work, fixture.out_prefix(),
        fixture.current_prefix(), &trace, shape, engram_precision(request),
        swa_precision(request));
  }
  return block_detail::evaluate_layer1_block(
      residual_span(fixture), incoming_span(fixture), fixture.position,
      history_span(fixture), params, work, fixture.out_prefix(),
      fixture.current_prefix(), nullptr, shape, engram_precision(request),
      swa_precision(request));
}

std::array<std::uint32_t, core::kMhcCopies> run_wrong(
    fixture_ns::Fixture& fixture, const Request& request) {
  auto params = fixture.params();
  auto work = fixture.workspace();
  const auto shape = fixture.shape_of<block_detail::Layer1BlockShape>();
  if (request.variant == "bypass-engram") {
    if (request.trace) {
      auto trace = fixture.block_trace<block_detail::SwaBlockTrace>();
      const auto next = block_detail::evaluate_swa_block(
          residual_span(fixture), incoming_span(fixture), fixture.position,
          history_span(fixture), params.block, work.block,
          fixture.out_prefix(), fixture.current_prefix(), &trace, shape.block,
          swa_precision(request));
      copy_residual_trace(fixture);
      return next;
    }
    return block_detail::evaluate_swa_block(
        residual_span(fixture), incoming_span(fixture), fixture.position,
        history_span(fixture), params.block, work.block, fixture.out_prefix(),
        fixture.current_prefix(), nullptr, shape.block,
        swa_precision(request));
  }

  if (request.variant == "wrong-pre") {
    df::attn::detail::evaluate_engram(
        residual_span(fixture), params.engram, work.engram,
        work.engram_residual_bf16, nullptr, shape.engram,
        engram_precision(request));
    std::vector<std::uint32_t> reversed(incoming_span(fixture).begin(),
                                        incoming_span(fixture).end());
    std::reverse(reversed.begin(), reversed.end());
    if (request.trace) {
      auto trace = fixture.block_trace<block_detail::SwaBlockTrace>();
      const auto next = block_detail::evaluate_swa_block(
          work.engram_residual_bf16, reversed, fixture.position,
          history_span(fixture), params.block, work.block,
          fixture.out_prefix(), fixture.current_prefix(), &trace, shape.block,
          swa_precision(request));
      copy_engram_trace(fixture);
      return next;
    }
    const auto next = block_detail::evaluate_swa_block(
        work.engram_residual_bf16, reversed, fixture.position,
        history_span(fixture), params.block, work.block, fixture.out_prefix(),
        fixture.current_prefix(), nullptr, shape.block, swa_precision(request));
    return next;
  }

  // Reordered Block -> Engram -> Block. The first Block result feeds Engram and
  // the second Block consumes Engram's actual output.
  {
    auto first_work = fixture.block.workspace();
    (void)block_detail::evaluate_swa_block(
        residual_span(fixture), incoming_span(fixture), fixture.position,
        history_span(fixture), params.block, first_work, fixture.out_prefix(),
        fixture.current_prefix(), nullptr, shape.block, swa_precision(request));
  }
  df::attn::detail::evaluate_engram(
      fixture.out_prefix(), params.engram, work.engram,
      work.engram_residual_bf16, nullptr, shape.engram,
      engram_precision(request));
  auto final_work = fixture.block.workspace();
  if (request.trace) {
    auto trace = fixture.block_trace<block_detail::SwaBlockTrace>();
    const auto next = block_detail::evaluate_swa_block(
        work.engram_residual_bf16, incoming_span(fixture), fixture.position,
        history_span(fixture), params.block, final_work, fixture.out_prefix(),
        fixture.current_prefix(), &trace, shape.block, swa_precision(request));
    copy_engram_trace(fixture);
    return next;
  }
  return block_detail::evaluate_swa_block(
      work.engram_residual_bf16, incoming_span(fixture), fixture.position,
      history_span(fixture), params.block, final_work, fixture.out_prefix(),
      fixture.current_prefix(), nullptr, shape.block, swa_precision(request));
}

std::string make_success(const fixture_ns::Fixture& fixture,
                         const Request& request,
                         const std::array<std::uint32_t, core::kMhcCopies>& next_pre) {
  std::string result(kVersion);
  result += " ok";
  segment(result, "next_pre", std::span<const std::uint32_t>(next_pre));
  segment(result, "out",
          std::span<const std::uint16_t>(fixture.out_prefix().data(),
                                         core::kMhcCopies * fixture.d));
  segment(result, "current",
          std::span<const std::uint16_t>(fixture.current_prefix().data(),
                                         fixture.l));
  if (request.trace) {
    segment(result, "engram_residual",
            std::span<const std::uint16_t>(
                fixture.t_engram_residual_bf16.data(),
                core::kMhcCopies * fixture.d));
    segment(result, "seam_residual",
            std::span<const std::uint16_t>(
                fixture.block.t_attention_residual_bf16.data(),
                core::kMhcCopies * fixture.d));
    segment(result, "seam_pre",
            std::span<const std::uint32_t>(
                fixture.block.t_attention_pre_bits.data(),
                core::kMhcCopies));
  }
  return result;
}

std::string run_evaluate(const Request& request) {
  fixture_ns::Fixture fixture(shape_of(request), request.position,
                              request.image);
  load(request, fixture);
  fixture.reset_destinations();
  const auto descriptors = fixture.expert_descriptors();
  const fixture_ns::Fixture before = fixture;

  const bool wrong = is_wrong_variant(request.variant);
  const bool runtime = is_runtime_variant(request.variant);
  std::array<std::uint32_t, core::kMhcCopies> next_pre{};
  try {
    if (wrong) {
      next_pre = run_wrong(fixture, request);
    } else {
      // Certification variants keep the caller's ordinary/trace choice; they
      // must not turn an ordinary call into an observed one.
      next_pre = run_correct(fixture, request, false);
    }
  } catch (const std::invalid_argument&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.expert_descriptors_unchanged(descriptors))
      die("rejection changed the routed-expert descriptor table");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal results");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (!runtime && workspace_changed) die("external rejection changed workspace");
    return error_response("invalid_argument", workspace_changed, false);
  } catch (const std::overflow_error&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.expert_descriptors_unchanged(descriptors))
      die("rejection changed the routed-expert descriptor table");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal results");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (!runtime && workspace_changed) die("external rejection changed workspace");
    return error_response("overflow_error", workspace_changed, false);
  } catch (const std::runtime_error&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.expert_descriptors_unchanged(descriptors))
      die("rejection changed the routed-expert descriptor table");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal results");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (!runtime && workspace_changed) die("external rejection changed workspace");
    return error_response("runtime_error", workspace_changed, false);
  }

  if (runtime) die("runtime variant unexpectedly succeeded");
  if (!fixture.readonly_equal(before)) die("successful call changed readonly materials");
  if (!fixture.expert_descriptors_unchanged(descriptors))
    die("successful call changed the routed-expert descriptor table");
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
  fixture_ns::Fixture fixture(fixture_ns::kPublicShape, 0, false, true);
  fixture.make_shared_zero_weights();
  fixture.reset_destinations();
  const auto descriptors = fixture.expert_descriptors();
  auto work = fixture.workspace();
  const std::array<std::uint32_t, core::kMhcCopies> result =
      df::block::layer1_block(residual_span(fixture), incoming_span(fixture), 0,
                              history_span(fixture), fixture.params(), work,
                              fixture.out_prefix(), fixture.current_prefix());
  if (!fixture.expert_descriptors_unchanged(descriptors))
    die("public call changed the routed-expert descriptor table");
  std::string response(kVersion);
  response += " public";
  segment(response, "next_pre", std::span<const std::uint32_t>(result));
  segment(response, "out",
          std::span<const std::uint16_t>(fixture.out_prefix().data(),
                                         core::kMhcCopies * fixture.d));
  segment(response, "current",
          std::span<const std::uint16_t>(fixture.current_prefix().data(),
                                         fixture.l));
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
