// P0037 production FFN scalar executor. Test protocol, not production.

#include "df/core/ffn.h"
#include "ffn_detail.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {
namespace core = df::core;
namespace detail = df::core::detail;
namespace quant = df::quant;

[[noreturn]] void die(std::string message) {
  std::cerr << "ffn_exec: " << message << '\n';
  std::exit(2);
}

std::string_view trim(std::string_view value) {
  while (!value.empty() && value.front() == ' ') value.remove_prefix(1);
  while (!value.empty() && value.back() == ' ') value.remove_suffix(1);
  return value;
}

std::vector<std::string_view> split(std::string_view value, char separator, bool empty = false) {
  std::vector<std::string_view> result;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = value.find(separator, start);
    const std::size_t stop = end == std::string_view::npos ? value.size() : end;
    const auto item = trim(value.substr(start, stop - start));
    if (empty || !item.empty()) result.push_back(item);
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
  for (const auto item : split(text, ' ')) result.push_back(number(item, 16));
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
  bool image = false;
  bool vl = false;
  std::string variant = "correct";
  std::size_t d = 0, gate_d = 0, n = 0, intermediate = 0;
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse(std::string_view line) {
  const auto colon = line.find(':');
  if (colon == std::string_view::npos) die("request lacks ':'");
  const auto head = split(line.substr(0, colon), ' ');
  if (head.empty() || head[0] != "ffn") die("expected ffn request");
  Request request;
  bool has_d = false, has_gate_d = false, has_n = false, has_i = false;
  for (std::size_t index = 1; index < head.size(); ++index) {
    const auto field = head[index];
    if (field.starts_with("d=")) { request.d = number(field.substr(2), 10); has_d = true; }
    else if (field.starts_with("gate_d=")) {
      request.gate_d = number(field.substr(7), 10); has_gate_d = true;
    } else if (field.starts_with("n=")) { request.n = number(field.substr(2), 10); has_n = true; }
    else if (field.starts_with("i=")) {
      request.intermediate = number(field.substr(2), 10); has_i = true;
    } else if (field.starts_with("trace=")) request.trace = number(field.substr(6), 10) != 0;
    else if (field.starts_with("image=")) request.image = number(field.substr(6), 10) != 0;
    else if (field.starts_with("vl=")) request.vl = number(field.substr(3), 10) != 0;
    else if (field.starts_with("variant=")) request.variant = std::string(field.substr(8));
    else die("unknown request field");
  }
  if (!has_d || !has_gate_d || !has_n || !has_i) die("missing dimensions");
  for (const auto section : split(line.substr(colon + 1), ';', true))
    request.sections.push_back(tokens(section));
  return request;
}

void segment(std::string& result, std::string_view name, std::span<const std::uint32_t> values) {
  result += " ; "; result += name; result += '=';
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) result += ' ';
    char buffer[9];
    std::snprintf(buffer, sizeof buffer, "%08x", static_cast<unsigned>(values[i]));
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

template <class T, std::size_t N>
void segment(std::string& result, std::string_view name, const std::array<T, N>& values) {
  segment(result, name, std::span<const T>(values));
}

struct Storage {
  std::size_t d, n, intermediate;
  std::vector<std::uint16_t> residual, norm_weight, gate_weight;
  std::vector<std::uint32_t> incoming, fn, scale, base, bias, bias_vl;
  std::vector<std::array<std::vector<std::uint8_t>, 6>> expert_payloads;
  std::vector<std::array<std::size_t, 6>> expert_dims;
  std::array<std::vector<std::uint8_t>, 6> shared_payloads;
  std::array<std::size_t, 6> shared_dims{};
  std::vector<core::RoutedExpert> experts;
  std::array<quant::SharedExpertMatrix, 3> shared{};

  std::vector<std::uint32_t> pre, normalized, weighted, linear, temp, softplus, score, selection;
  std::vector<std::uint8_t> input_codes, input_scales, hidden_codes, hidden_scales;
  std::vector<std::uint16_t> expert_gate, expert_up, expert_hidden, expert_output;
  std::vector<std::uint32_t> accumulator;
  std::vector<std::uint8_t> shared_input_codes, shared_input_scales, shared_hidden_codes,
      shared_hidden_scales;
  std::vector<std::uint16_t> shared_gate, shared_up, shared_hidden, shared_output;
  std::vector<std::uint32_t> routed_bits, merged_bits, expanded, mixed, merged;
  std::vector<std::uint16_t> collapsed_bf16, normalized_bf16, moe_bf16, out;
  std::vector<std::uint32_t> trace_post, trace_comb;
  std::vector<std::uint16_t> trace_collapsed, trace_normalized, trace_moe;

  Storage(const Request& request) : d(request.d), n(request.n), intermediate(request.intermediate) {
    const std::size_t pad = 2;
    pre.assign(d + pad, 0xA5A5A5A5u); normalized.assign(d + pad, 0xA5A5A5A5u);
    weighted.assign(d + pad, 0xA5A5A5A5u); linear.assign(n + pad, 0xA5A5A5A5u);
    temp = softplus = score = selection = linear;
    input_codes.assign(d + pad, 0xA5u); input_scales.assign(d / 32 + pad, 0xA5u);
    expert_gate.assign(intermediate + pad, 0xA5A5u); expert_up = expert_hidden = expert_gate;
    hidden_codes.assign(intermediate + pad, 0xA5u);
    hidden_scales.assign(intermediate / 32 + pad, 0xA5u);
    expert_output.assign(d + pad, 0xA5A5u); accumulator.assign(d + pad, 0xA5A5A5A5u);
    shared_input_codes.assign(d + pad, 0xA5u);
    shared_input_scales.assign(d / 32 + pad, 0xA5u);
    shared_gate.assign(intermediate + pad, 0xA5A5u); shared_up = shared_hidden = shared_gate;
    shared_hidden_codes.assign(intermediate + pad, 0xA5u);
    shared_hidden_scales.assign(intermediate / 32 + pad, 0xA5u);
    routed_bits.assign(d + pad, 0xA5A5A5A5u); merged_bits = routed_bits;
    shared_output.assign(d + pad, 0xA5A5u); expanded.assign(core::kMhcCopies * d + pad, 0xA5A5A5A5u);
    mixed = merged = expanded; collapsed_bf16.assign(d + pad, 0xA5A5u);
    normalized_bf16 = moe_bf16 = collapsed_bf16;
    out.assign(core::kMhcCopies * d + pad, 0xA5A5u);
    trace_post.assign(core::kMhcCopies + pad, 0xA5A5A5A5u);
    trace_comb.assign(core::kMhcCopies * core::kMhcCopies + pad, 0xA5A5A5A5u);
    trace_collapsed.assign(d + pad, 0xA5A5u); trace_normalized = trace_moe = trace_collapsed;
  }

  core::FfnWorkspace workspace() {
    return {{{pre.data(), d}}, {{normalized.data(), d}, {weighted.data(), d}},
            {{{{linear.data(), n}, {temp.data(), n}, {softplus.data(), n}, {score.data(), n},
                {selection.data(), n}},
               {{input_codes.data(), d}, {input_scales.data(), d / 32},
                {expert_gate.data(), intermediate}, {expert_up.data(), intermediate},
                {expert_hidden.data(), intermediate}, {hidden_codes.data(), intermediate},
                {hidden_scales.data(), intermediate / 32}},
               {expert_output.data(), d}, {accumulator.data(), d}},
              {{shared_input_codes.data(), d}, {shared_input_scales.data(), d / 32},
               {shared_gate.data(), intermediate}, {shared_up.data(), intermediate},
               {shared_hidden.data(), intermediate}, {shared_hidden_codes.data(), intermediate},
               {shared_hidden_scales.data(), intermediate / 32}},
              {routed_bits.data(), d}, {shared_output.data(), d}, {merged_bits.data(), d}},
            {{expanded.data(), core::kMhcCopies * d}, {mixed.data(), core::kMhcCopies * d},
             {merged.data(), core::kMhcCopies * d}},
            {collapsed_bf16.data(), d}, {normalized_bf16.data(), d}, {moe_bf16.data(), d}};
  }
};

Storage load(const Request& request) {
  if (request.sections.size() < 18 || (request.sections.size() - 18) % 9 != 0)
    die("wrong section count");
  Storage s(request);
  std::size_t at = 0;
  s.residual = narrow<std::uint16_t>(request.sections[at++]);
  s.incoming = narrow<std::uint32_t>(request.sections[at++]);
  s.fn = narrow<std::uint32_t>(request.sections[at++]);
  s.scale = narrow<std::uint32_t>(request.sections[at++]);
  s.base = narrow<std::uint32_t>(request.sections[at++]);
  s.norm_weight = narrow<std::uint16_t>(request.sections[at++]);
  s.gate_weight = narrow<std::uint16_t>(request.sections[at++]);
  s.bias = narrow<std::uint32_t>(request.sections[at++]);
  s.bias_vl = narrow<std::uint32_t>(request.sections[at++]);
  const std::size_t expert_count = (request.sections.size() - 18) / 9;
  s.expert_payloads.resize(expert_count); s.expert_dims.resize(expert_count);
  for (std::size_t e = 0; e < expert_count; ++e) {
    for (std::size_t m = 0; m < 3; ++m) {
      const auto& dims = request.sections[at++];
      if (dims.size() != 2) die("bad expert descriptor");
      s.expert_dims[e][2 * m] = dims[0]; s.expert_dims[e][2 * m + 1] = dims[1];
      s.expert_payloads[e][2 * m] = narrow<std::uint8_t>(request.sections[at++]);
      s.expert_payloads[e][2 * m + 1] = narrow<std::uint8_t>(request.sections[at++]);
    }
  }
  for (std::size_t m = 0; m < 3; ++m) {
    const auto& dims = request.sections[at++];
    if (dims.size() != 2) die("bad shared descriptor");
    s.shared_dims[2 * m] = dims[0]; s.shared_dims[2 * m + 1] = dims[1];
    s.shared_payloads[2 * m] = narrow<std::uint8_t>(request.sections[at++]);
    s.shared_payloads[2 * m + 1] = narrow<std::uint8_t>(request.sections[at++]);
  }
  s.experts.reserve(expert_count);
  for (std::size_t e = 0; e < expert_count; ++e) {
    std::array<quant::ExpertMatrix, 3> matrices{};
    for (std::size_t m = 0; m < 3; ++m)
      matrices[m] = {s.expert_dims[e][2 * m], s.expert_dims[e][2 * m + 1],
                     s.expert_payloads[e][2 * m], s.expert_payloads[e][2 * m + 1]};
    s.experts.push_back({matrices[0], matrices[1], matrices[2]});
  }
  for (std::size_t m = 0; m < 3; ++m)
    s.shared[m] = {s.shared_dims[2 * m], s.shared_dims[2 * m + 1],
                   s.shared_payloads[2 * m], s.shared_payloads[2 * m + 1]};
  return s;
}

std::array<std::uint32_t, core::kMhcCopies> wrong_variant(Storage& s, const Request& r,
                                                          core::FfnParams params) {
  const core::HcMixes mixes = core::hc_mixes(
      std::span<const std::uint16_t>(s.residual.data(), core::kMhcCopies * s.d), params.hc);
  std::span<const std::uint32_t> pre(s.incoming.data(), core::kMhcCopies);
  std::vector<std::uint16_t> residual = s.residual;
  if (r.variant == "current-pre") pre = mixes.pre_bits;
  const auto residual_input =
      std::span<const std::uint16_t>(s.residual.data(), core::kMhcCopies * s.d);
  core::hc_pre(residual_input, pre, {{s.pre.data(), s.d}}, {s.collapsed_bf16.data(), s.d});
  const auto collapsed = std::span<const std::uint16_t>(s.collapsed_bf16.data(), s.d);
  core::rms_norm(collapsed, params.norm_weight,
                 {{s.normalized.data(), s.d}, {s.weighted.data(), s.d}},
                 {s.normalized_bf16.data(), s.d});
  std::span<const std::uint16_t> moe_input(s.normalized_bf16.data(), s.d);
  if (r.variant == "wrong-intermediate") moe_input = collapsed;
  core::full_moe(moe_input, params.gate, params.bias, params.experts, params.shared_w1,
                 params.shared_w2, params.shared_w3, s.workspace().moe,
                 {s.moe_bf16.data(), s.d}, params.image_token, params.bias_vl);
  if (r.variant == "wrong-residual") std::rotate(residual.begin(), residual.begin() + s.d, residual.end());
  if (r.variant == "omit-residual") std::fill(residual.begin(), residual.end(), 0);
  const auto moe_output = std::span<const std::uint16_t>(s.moe_bf16.data(), s.d);
  const auto post_residual =
      std::span<const std::uint16_t>(residual.data(), core::kMhcCopies * s.d);
  core::hc_post(moe_output, post_residual, mixes.post_bits, mixes.comb_bits, s.workspace().post,
                {s.out.data(), core::kMhcCopies * s.d});
  if (r.variant == "duplicate-residual") {
    const std::vector<std::uint16_t> first(s.out.begin(), s.out.begin() + core::kMhcCopies * s.d);
    core::hc_post(moe_output, first, mixes.post_bits, mixes.comb_bits, s.workspace().post,
                  {s.out.data(), core::kMhcCopies * s.d});
  }
  return r.variant == "wrong-nextpre" ? std::array<std::uint32_t, core::kMhcCopies>{
      s.incoming[0], s.incoming[1], s.incoming[2], s.incoming[3]} : mixes.pre_bits;
}

std::string run(const Request& request) {
  Storage s = load(request);
  const auto input_before = s.residual;
  const auto incoming_before = s.incoming;
  const auto norm_before = s.norm_weight;
  const auto gate_before = s.gate_weight;
  const auto bias_before = s.bias;
  const auto bias_vl_before = s.bias_vl;
  const auto expert_payloads_before = s.expert_payloads;
  const auto shared_payloads_before = s.shared_payloads;
  const auto experts_before = s.experts;
  const core::FfnParams params{{s.d, s.fn, s.scale, s.base}, s.norm_weight,
                               {s.n, request.gate_d, s.gate_weight}, s.bias, s.experts,
                               s.shared[0], s.shared[1], s.shared[2], request.image,
                               request.vl ? std::optional<std::span<const std::uint32_t>>(s.bias_vl)
                                          : std::nullopt};
  std::array<std::uint32_t, core::kMhcCopies> next{};
  try {
    if (request.variant != "correct") {
      next = wrong_variant(s, request, params);
    } else if (request.trace) {
      const detail::FfnTrace trace{{s.trace_post.data(), core::kMhcCopies},
                                   {s.trace_comb.data(), core::kMhcCopies * core::kMhcCopies},
                                   {s.trace_collapsed.data(), s.d},
                                   {s.trace_normalized.data(), s.d}, {s.trace_moe.data(), s.d}};
      next = detail::trace_ffn(s.residual, s.incoming, params, s.workspace(),
                               {s.out.data(), core::kMhcCopies * s.d}, trace);
    } else {
      next = core::ffn(s.residual, s.incoming, params, s.workspace(),
                       {s.out.data(), core::kMhcCopies * s.d});
    }
  } catch (const std::invalid_argument&) {
    return "err kind=invalid_argument";
  } catch (const std::runtime_error&) {
    return "err kind=runtime_error";
  }
  const auto same_descriptors = [&] {
    if (s.experts.size() != experts_before.size()) return false;
    for (std::size_t i = 0; i < s.experts.size(); ++i) {
      const std::array<quant::ExpertMatrix, 3> left{s.experts[i].w1, s.experts[i].w2, s.experts[i].w3};
      const std::array<quant::ExpertMatrix, 3> right{experts_before[i].w1, experts_before[i].w2,
                                                   experts_before[i].w3};
      for (std::size_t m = 0; m < 3; ++m) {
        if (left[m].n != right[m].n || left[m].k != right[m].k ||
            left[m].w_packed.data() != right[m].w_packed.data() ||
            left[m].w_packed.size() != right[m].w_packed.size() ||
            left[m].scale_b.data() != right[m].scale_b.data() ||
            left[m].scale_b.size() != right[m].scale_b.size()) return false;
      }
    }
    return true;
  };
  if (s.residual != input_before || s.incoming != incoming_before || s.norm_weight != norm_before ||
      s.gate_weight != gate_before || s.bias != bias_before || s.bias_vl != bias_vl_before ||
      s.expert_payloads != expert_payloads_before || s.shared_payloads != shared_payloads_before ||
      !same_descriptors()) die("input or expert table changed");
  const core::HcMixes mixes = core::hc_mixes(s.residual, params.hc);
  std::string response = "ok";
  segment(response, "out", std::span<const std::uint16_t>(s.out.data(), core::kMhcCopies * s.d));
  segment(response, "next", next);
  segment(response, "post", request.trace ? std::span<const std::uint32_t>(s.trace_post.data(), core::kMhcCopies)
                                           : std::span<const std::uint32_t>(mixes.post_bits));
  segment(response, "comb", request.trace ? std::span<const std::uint32_t>(s.trace_comb.data(), core::kMhcCopies * core::kMhcCopies)
                                           : std::span<const std::uint32_t>(mixes.comb_bits));
  segment(response, "collapsed", request.trace ? std::span<const std::uint16_t>(s.trace_collapsed.data(), s.d)
                                                : std::span<const std::uint16_t>(s.collapsed_bf16.data(), s.d));
  segment(response, "normalized", request.trace ? std::span<const std::uint16_t>(s.trace_normalized.data(), s.d)
                                                 : std::span<const std::uint16_t>(s.normalized_bf16.data(), s.d));
  segment(response, "moe", request.trace ? std::span<const std::uint16_t>(s.trace_moe.data(), s.d)
                                          : std::span<const std::uint16_t>(s.moe_bf16.data(), s.d));
  return response;
}

unsigned csr(std::string_view name) {
  unsigned value = (_mm_getcsr() & ~0xE07Fu) | 0x1F80u;
  if (name == "default") return value;
  if (name == "up") return value | 0x4000u;
  if (name == "down") return value | 0x2000u;
  if (name == "zero") return value | 0x6000u;
  if (name == "ftz") return value | 0x8000u;
  if (name == "daz") return value | 0x0040u;
  if (name == "ftz_daz") return value | 0x8040u;
  if (name == "overflow_unmasked") return value & ~0x0400u;
  die("unknown MXCSR mode");
}
}  // namespace

int main(int argc, char** argv) {
  std::string_view mode = "default";
  unsigned status = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg.starts_with("--mxcsr=")) mode = arg.substr(8);
    else if (arg.starts_with("--status=")) status = number(arg.substr(9), 16);
    else die("unknown argument");
  }
  const unsigned initial = csr(mode) | status;
  _mm_setcsr(initial);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty()) std::cout << run(parse(line)) << '\n';
  }
  if (_mm_getcsr() != initial) die("MXCSR changed while serving requests");
  return 0;
}
