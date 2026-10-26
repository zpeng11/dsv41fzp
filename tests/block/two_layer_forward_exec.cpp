// P0047 production layer.0 -> layer.1 scalar executor. Test protocol only.
//
// The correct path calls the production same-core entry. Wrong-wiring variants
// are assembled from the accepted public/detail single-layer entries so a faulty
// call completes and publishes its own numerical result; the correct two-layer
// composition is never reimplemented. No production fault switch is added.

#include "df/block/two_layer_forward.h"
#include "layer1_block_detail.h"
#include "swa_block_detail.h"
#include "two_layer_forward_detail.h"
#include "two_layer_forward_fixture.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace core = df::core;
namespace block = df::block;
namespace block_detail = df::block::detail;
namespace fixture_ns = two_layer_forward_test;

constexpr std::string_view kVersion = "two-layer-forward-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{256} << 20;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "two_layer_forward_exec: " << message << '\n';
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
  unsigned layer0_swa_precision = 12288;
  unsigned engram_precision = 12288;
  unsigned layer1_swa_precision = 12288;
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
    die("expected two-layer-forward-v1 request");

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
    } else if (take("layer0_swa_precision=", request.layer0_swa_precision)) {
    } else if (take("engram_precision=", request.engram_precision)) {
    } else if (take("layer1_swa_precision=", request.layer1_swa_precision)) {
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
  constexpr std::array<std::string_view, 8> variants = {
      "correct", "residual-reset", "pre-reset", "history-crossed",
      "layer-identity", "cert-layer0-swa", "cert-engram", "cert-layer1-swa"};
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

// Section order: 0 residual, 1 incoming, 2 layer.0 history, 3 layer.1 history,
// then one complete Block payload for layer.0, the Engram payload, and one
// complete Block payload for layer.1. Each Block payload is 16 Attention
// fields, 7 FFN fields, 6 fields per expert and 6 shared-expert fields.
struct Layout {
  std::size_t l0_attn, l0_ffn, l0_expert_begin, l0_shared, l1_engram,
      l1_attn, l1_ffn, l1_expert_begin, l1_shared, total;
};

Layout layout(const Request& request) {
  Layout result{};
  result.l0_attn = 4;
  result.l0_ffn = result.l0_attn + 16;
  result.l0_expert_begin = result.l0_ffn + 7;
  result.l0_shared = result.l0_expert_begin + 6 * request.experts;
  result.l1_engram = result.l0_shared + 6;
  result.l1_attn = result.l1_engram + 7;
  result.l1_ffn = result.l1_attn + 16;
  result.l1_expert_begin = result.l1_ffn + 7;
  result.l1_shared = result.l1_expert_begin + 6 * request.experts;
  result.total = result.l1_shared + 6;
  return result;
}

void require_sections(const Request& request) {
  if (request.sections.size() != layout(request).total)
    die("section count does not match the declared shape");
}

fixture_ns::Shape shape_of(const Request& request) {
  return {request.d, request.q_rank, request.heads, request.head_dim,
          request.groups, request.o_rank, request.intermediate,
          request.experts, request.c, request.j};
}

void load_block(const Request& request, std::size_t base,
                fixture_ns::Layer0Fixture& fixture) {
  const auto& s = request.sections;
  const auto a16 = [&](std::size_t index, std::vector<std::uint16_t>& target) {
    target = narrow<std::uint16_t>(s[index]);
  };
  const auto a32 = [&](std::size_t index, std::vector<std::uint32_t>& target) {
    target = narrow<std::uint32_t>(s[index]);
  };
  const auto a8 = [&](std::size_t index, std::vector<std::uint8_t>& target) {
    target = narrow<std::uint8_t>(s[index]);
  };

  a32(base + 0, fixture.swa.fn);
  a32(base + 1, fixture.swa.scale);
  a32(base + 2, fixture.swa.base);
  a16(base + 3, fixture.swa.norm_weight);
  a8(base + 4, fixture.swa.swa.wq_a_codes);
  a8(base + 5, fixture.swa.swa.wq_a_scales);
  a8(base + 6, fixture.swa.swa.wq_b_codes);
  a8(base + 7, fixture.swa.swa.wq_b_scales);
  a8(base + 8, fixture.swa.swa.wkv_codes);
  a8(base + 9, fixture.swa.swa.wkv_scales);
  a16(base + 10, fixture.swa.swa.q_norm_weight);
  a16(base + 11, fixture.swa.swa.kv_norm_weight);
  a16(base + 12, fixture.swa.swa.wo_a_weight);
  a8(base + 13, fixture.swa.swa.wo_b_codes);
  a8(base + 14, fixture.swa.swa.wo_b_scales);
  a32(base + 15, fixture.swa.swa.sink);
  a32(base + 16, fixture.ffn_fn);
  a32(base + 17, fixture.ffn_scale);
  a32(base + 18, fixture.ffn_base);
  a16(base + 19, fixture.ffn_norm_weight);
  a16(base + 20, fixture.gate_weight);
  a32(base + 21, fixture.ffn_bias);
  a32(base + 22, fixture.ffn_bias_vl);

  fixture.expert_payloads.assign(request.experts, {});
  for (std::size_t expert = 0; expert < request.experts; ++expert) {
    const std::size_t begin = base + 23 + 6 * expert;
    auto& payload = fixture.expert_payloads[expert];
    a8(begin + 0, payload.w1_packed);
    a8(begin + 1, payload.w1_scale);
    a8(begin + 2, payload.w2_packed);
    a8(begin + 3, payload.w2_scale);
    a8(begin + 4, payload.w3_packed);
    a8(begin + 5, payload.w3_scale);
  }
  const std::size_t shared = base + 23 + 6 * request.experts;
  a8(shared + 0, fixture.shared_codes[0]);
  a8(shared + 1, fixture.shared_scales[0]);
  a8(shared + 2, fixture.shared_codes[1]);
  a8(shared + 3, fixture.shared_scales[1]);
  a8(shared + 4, fixture.shared_codes[2]);
  a8(shared + 5, fixture.shared_scales[2]);
  fixture.refresh_experts();
}

void load(const Request& request, fixture_ns::Fixture& fixture) {
  require_sections(request);
  const auto& s = request.sections;
  const auto a16 = [&](std::size_t index, std::vector<std::uint16_t>& target) {
    target = narrow<std::uint16_t>(s[index]);
  };
  const auto a64 = [&](std::size_t index, std::vector<std::int64_t>& target) {
    target = narrow<std::int64_t>(s[index]);
  };
  const auto a8 = [&](std::size_t index, std::vector<std::uint8_t>& target) {
    target = narrow<std::uint8_t>(s[index]);
  };

  a16(0, fixture.layer0.swa.residual);
  fixture.layer0.swa.incoming_pre = narrow<std::uint32_t>(s[1]);
  a16(2, fixture.layer0.swa.swa.history);
  a16(3, fixture.layer1.block.swa.swa.history);

  const Layout offsets = layout(request);
  load_block(request, offsets.l0_attn, fixture.layer0);

  a64(offsets.l1_engram + 0, fixture.layer1.engram.hash_ids);
  a8(offsets.l1_engram + 1, fixture.layer1.engram.row_codes);
  a8(offsets.l1_engram + 2, fixture.layer1.engram.row_scales);
  a8(offsets.l1_engram + 3, fixture.layer1.engram.wkv_codes);
  a8(offsets.l1_engram + 4, fixture.layer1.engram.wkv_scales);
  a16(offsets.l1_engram + 5, fixture.layer1.engram.q_weight);
  a16(offsets.l1_engram + 6, fixture.layer1.engram.k_weight);

  load_block(request, offsets.l1_attn, fixture.layer1.block);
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
  return variant == "residual-reset" || variant == "pre-reset" ||
         variant == "history-crossed" || variant == "layer-identity";
}

bool is_runtime_variant(std::string_view variant) {
  return variant == "cert-layer0-swa" || variant == "cert-engram" ||
         variant == "cert-layer1-swa";
}

struct Budgets {
  unsigned layer0_swa, engram, layer1_swa;
};

Budgets budgets(const Request& request) {
  Budgets result{request.layer0_swa_precision, request.engram_precision,
                 request.layer1_swa_precision};
  if (request.variant == "cert-layer0-swa") result.layer0_swa = 0;
  if (request.variant == "cert-engram") result.engram = 0;
  if (request.variant == "cert-layer1-swa") result.layer1_swa = 0;
  return result;
}

std::span<const std::uint16_t> residual_span(const fixture_ns::Fixture& f) {
  return {f.layer0.swa.residual.data(), f.layer0.swa.residual.size()};
}
std::span<const std::uint32_t> incoming_span(const fixture_ns::Fixture& f) {
  return {f.layer0.swa.incoming_pre.data(),
          f.layer0.swa.incoming_pre.size()};
}
std::span<const std::uint16_t> layer0_history_span(
    const fixture_ns::Fixture& f) {
  return {f.layer0.swa.swa.history.data(), f.layer0.swa.swa.history.size()};
}
std::span<const std::uint16_t> layer1_history_span(
    const fixture_ns::Fixture& f) {
  return {f.layer1.block.swa.swa.history.data(),
          f.layer1.block.swa.swa.history.size()};
}

std::array<std::uint32_t, core::kMhcCopies> run_correct(
    fixture_ns::Fixture& fixture, const Request& request) {
  auto params = fixture.params();
  auto work = fixture.workspace();
  const auto shape = fixture.shape_of<block_detail::TwoLayerForwardShape>();
  const auto budget = budgets(request);
  if (request.trace) {
    auto trace = fixture.trace<block_detail::TwoLayerForwardTrace>();
    return block_detail::evaluate_two_layer_forward(
        residual_span(fixture), incoming_span(fixture), fixture.position,
        layer0_history_span(fixture), layer1_history_span(fixture), params,
        work, fixture.out_prefix(), fixture.layer0_current_prefix(),
        fixture.layer1_current_prefix(), &trace, shape, budget.layer0_swa,
        budget.engram, budget.layer1_swa);
  }
  return block_detail::evaluate_two_layer_forward(
      residual_span(fixture), incoming_span(fixture), fixture.position,
      layer0_history_span(fixture), layer1_history_span(fixture), params,
      work, fixture.out_prefix(), fixture.layer0_current_prefix(),
      fixture.layer1_current_prefix(), nullptr, shape, budget.layer0_swa,
      budget.engram, budget.layer1_swa);
}

std::array<std::uint32_t, core::kMhcCopies> run_wrong(
    fixture_ns::Fixture& fixture, const Request& request) {
  auto params = fixture.params();
  auto work = fixture.workspace();
  const auto shape = fixture.shape_of<block_detail::TwoLayerForwardShape>();
  const auto budget = budgets(request);
  const auto& variant = request.variant;

  const block::SwaBlockParams layer0_params =
      variant == "layer-identity" ? params.layer1.block : params.layer0;
  std::array<std::uint32_t, core::kMhcCopies> layer0_pre{};
  if (request.trace) {
    auto trace = fixture.layer0.trace<block_detail::SwaBlockTrace>();
    layer0_pre = block_detail::evaluate_swa_block(
        residual_span(fixture), incoming_span(fixture), fixture.position,
        layer0_history_span(fixture), layer0_params, work.layer0,
        fixture.layer0.out_prefix(), fixture.layer0.current_prefix(), &trace,
        shape.block, budget.layer0_swa);
    std::copy(fixture.layer0.out_prefix().begin(),
              fixture.layer0.out_prefix().end(),
              fixture.t_layer0_residual_bf16.begin());
    std::copy(layer0_pre.begin(), layer0_pre.end(),
              fixture.t_layer0_next_pre_bits.begin());
  } else {
    layer0_pre = block_detail::evaluate_swa_block(
        residual_span(fixture), incoming_span(fixture), fixture.position,
        layer0_history_span(fixture), layer0_params, work.layer0,
        fixture.layer0.out_prefix(), fixture.layer0.current_prefix(), nullptr,
        shape.block, budget.layer0_swa);
  }

  std::span<const std::uint16_t> seam_residual = fixture.layer0.out_prefix();
  std::span<const std::uint32_t> seam_pre(layer0_pre);
  std::span<const std::uint16_t> history = layer1_history_span(fixture);
  block::Layer1BlockParams layer1_params = params.layer1;
  if (variant == "residual-reset") seam_residual = residual_span(fixture);
  if (variant == "pre-reset") seam_pre = incoming_span(fixture);
  if (variant == "history-crossed") history = layer0_history_span(fixture);
  if (variant == "layer-identity") layer1_params.block = params.layer0;

  return block_detail::evaluate_layer1_block(
      seam_residual, seam_pre, fixture.position, history, layer1_params,
      work.layer1, fixture.out_prefix(), fixture.layer1_current_prefix(),
      nullptr, shape, budget.engram, budget.layer1_swa);
}

std::string make_success(
    const fixture_ns::Fixture& fixture, const Request& request, bool wrong,
    const std::array<std::uint32_t, core::kMhcCopies>& next_pre) {
  std::string result(kVersion);
  result += " ok";
  segment(result, "next_pre", std::span<const std::uint32_t>(next_pre));
  segment(result, "out", fixture.out_prefix());
  segment(result, "layer0_current",
          wrong ? fixture.layer0.current_prefix()
                : fixture.layer0_current_prefix());
  segment(result, "layer1_current", fixture.layer1_current_prefix());
  if (request.trace) {
    segment(result, "seam_residual", fixture.t_layer0_residual_prefix());
    segment(result, "seam_pre", fixture.t_layer0_pre_prefix());
  }
  return result;
}

template <class Snapshot>
std::string rejection(const fixture_ns::Fixture& fixture,
                      const fixture_ns::Fixture& before,
                      const Snapshot& descriptors, std::string_view kind,
                      bool wrong, bool runtime) {
  if (wrong) die("wrong-wiring variant did not complete");
  if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
  if (!fixture.expert_descriptors_unchanged(descriptors))
    die("rejection changed a routed-expert descriptor table");
  if (!fixture.tails_intact()) die("rejection wrote protected tails");
  if (!before.formal_equal(fixture)) die("rejection changed formal results");
  const bool workspace_changed = !fixture.workspace_equal(before);
  if (!runtime && workspace_changed) die("external rejection changed workspace");
  return error_response(kind, workspace_changed, false);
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
      next_pre = run_correct(fixture, request);
    }
  } catch (const std::invalid_argument&) {
    return rejection(fixture, before, descriptors, "invalid_argument", wrong,
                     runtime);
  } catch (const std::overflow_error&) {
    return rejection(fixture, before, descriptors, "overflow_error", wrong,
                     runtime);
  } catch (const std::runtime_error&) {
    return rejection(fixture, before, descriptors, "runtime_error", wrong,
                     runtime);
  }

  if (runtime) die("runtime variant unexpectedly succeeded");
  if (!fixture.readonly_equal(before)) die("successful call changed readonly materials");
  if (!fixture.expert_descriptors_unchanged(descriptors))
    die("successful call changed a routed-expert descriptor table");
  if (!fixture.tails_intact()) die("successful call wrote protected tails");
  return make_success(fixture, request, wrong, next_pre);
}

std::string corruption(std::string response) {
  const auto marker = response.find(" ; ");
  if (marker == std::string_view::npos) return response;
  const auto equal = response.find('=', marker);
  if (equal != std::string_view::npos && equal + 1 < response.size())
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
    std::string response = run_evaluate(parse(line));
    if (_mm_getcsr() != before) die("request changed MXCSR");
    if (fault == "garbage" && served == 0) response = "not-the-protocol";
    if (fault == "mismatch") response = corruption(std::move(response));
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
