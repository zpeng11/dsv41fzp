// P0065 production ratio-1 Full Block scalar executor. Test protocol only.
//
// The correct path calls the production same-core private entry. Wrong-wiring
// variants complete the legal Block and then recompute only the FFN half on a
// deliberately wrong seam; they are disclosed seam simulations, not naturally
// reachable end-to-end faults. No production fault switch is added.

#include "df/block/ratio1_block.h"
#include "df/core/ffn.h"
#include "df/core/rope.h"
#include "ratio1_block_detail.h"
#include "ratio1_block_production_fixture.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace detail = df::block::detail;
namespace fixture_ns = ratio1_block_test;

constexpr std::string_view kVersion = "ratio1-block-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{64} << 20;
constexpr unsigned kDefaultBudget = 12288;
constexpr std::size_t kBasePayloadCount = 30;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "ratio1_block_exec: " << message << '\n';
  std::exit(2);
}

std::string_view trim(std::string_view value) {
  while (!value.empty() && value.front() == ' ') value.remove_prefix(1);
  while (!value.empty() && value.back() == ' ') value.remove_suffix(1);
  return value;
}

std::vector<std::string_view> split(std::string_view value,
                                    std::string_view separator) {
  if (separator.empty()) die("empty split separator");
  std::vector<std::string_view> result;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = value.find(separator, start);
    const std::size_t stop = end == std::string_view::npos ? value.size() : end;
    const auto item = trim(value.substr(start, stop - start));
    if (!item.empty()) result.push_back(item);
    if (end == std::string_view::npos) return result;
    start = end + separator.size();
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

std::uint32_t uint32_number(std::string_view text) {
  const auto value = number(text, 10);
  if (value > std::numeric_limits<std::uint32_t>::max())
    die("number exceeds uint32");
  return static_cast<std::uint32_t>(value);
}

unsigned unsigned_number(std::string_view text) {
  const auto value = number(text, 10);
  if (value > std::numeric_limits<unsigned>::max())
    die("number exceeds unsigned");
  return static_cast<unsigned>(value);
}

std::uint64_t hex_token(std::string_view text, std::size_t width) {
  if (text.size() != width) die("malformed hex width");
  return number(text, 16);
}

template <class Container>
void parse_contiguous(std::string_view text, Container& values,
                      std::size_t count, std::size_t width) {
  if (count > std::numeric_limits<std::size_t>::max() / width)
    die("payload count overflows");
  if (text.size() != count * width)
    die("payload length does not match shape, position and capacity");
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<
                    std::remove_cvref_t<decltype(values[0])>>::max())
      die("payload value is too wide");
    values[index] =
        static_cast<std::remove_cvref_t<decltype(values[0])>>(value);
  }
}

struct Request {
  std::size_t d = 0, q = 0, a = 0, l = 0, g = 0, o = 0, ih = 0, ij = 0,
              i = 0, e = 0;
  std::uint32_t position = 0;
  std::uint32_t state_position = 0;
  bool trace = false, image = true, vl = true;
  std::uint32_t capacity = 0;
  unsigned budget = kDefaultBudget;
  std::string variant = "correct";
  std::vector<std::string_view> payload;
};

constexpr std::array<std::string_view, kBasePayloadCount> kBaseNames = {{
    "residual", "incoming", "hc_fn", "hc_scale", "hc_base", "norm", "swa",
    "main_packed", "main_scales", "index_packed", "index_scales", "kv_wkv",
    "kv_norm", "kv_wk", "kv_knorm", "q_norm", "attn_kv_norm",
    "index_weights", "wq_a_codes", "wq_a_scales", "wq_b_codes",
    "wq_b_scales", "wkv_codes", "wkv_scales", "wo_b_codes", "wo_b_scales",
    "wo_a", "index_wq_b_codes", "index_wq_b_scales", "sink",
}};

constexpr std::array<std::string_view, 7> kFfnNames = {{
    "ffn_hc_fn", "ffn_hc_scale", "ffn_hc_base", "ffn_norm", "ffn_gate",
    "ffn_bias", "ffn_bias_vl",
}};

constexpr std::array<std::string_view, 9> kExternalVariants = {{
    "bad-position", "bad-state-position", "bad-residual", "bad-incoming",
    "bad-hc-fn", "bad-hc-scale", "bad-hc-base", "bad-norm", "bad-history",
}};

constexpr std::array<std::string_view, 34> kExternalVariants2 = {{
    "bad-main-scale", "bad-index-scale", "bad-sink", "bad-weight",
    "bad-kv-weight", "bad-ffn-norm", "bad-ffn-gate", "bad-ffn-bias",
    "bad-ffn-expert", "bad-ffn-shared", "short-state-main",
    "short-state-swa", "short-residual", "short-current", "short-selected",
    "short-blocks", "short-collapsed", "short-normalized", "short-norm",
    "short-hc-fn", "short-ffn-norm", "short-ffn-gate", "short-ffn-bias",
    "short-ffn-expert", "short-ffn-shared", "alias-state", "alias-work",
    "alias-out", "alias-nested", "alias-ffn-work", "alias-ffn-out",
    "short-seam-residual", "short-seam-pre", "bad-capacity",
}};

constexpr std::array<std::string_view, 3> kRuntimeVariants = {{
    "runtime-mhc", "late-ffn-failure", "cert-exhaust",
}};

constexpr std::array<std::string_view, 5> kWrongVariants = {{
    "wrong-block-residual", "wrong-block-pre", "skip-ffn",
    "wrong-returnpre", "wrong-kv",
}};

template <class Array>
bool contains(const Array& values, std::string_view value) {
  return std::find(values.begin(), values.end(), value) != values.end();
}

bool is_external(std::string_view variant) {
  return contains(kExternalVariants, variant) ||
         contains(kExternalVariants2, variant);
}

bool is_wrong(std::string_view variant) {
  return contains(kWrongVariants, variant);
}

bool is_variant(std::string_view value) {
  return value == "correct" || is_external(value) || is_wrong(value) ||
         contains(kRuntimeVariants, value);
}

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 20 || header[0] != kVersion ||
      header[1] != "op=evaluate")
    die("expected one ratio1-block-v1 evaluate header");

  Request request;
  const auto take = [&](std::string_view field, std::string_view prefix,
                        auto& target) {
    if (!field.starts_with(prefix)) die("missing or misplaced header field");
    target = static_cast<std::decay_t<decltype(target)>>(
        number(field.substr(prefix.size()), 10));
  };
  take(header[2], "d=", request.d);
  take(header[3], "q=", request.q);
  take(header[4], "a=", request.a);
  take(header[5], "l=", request.l);
  take(header[6], "g=", request.g);
  take(header[7], "o=", request.o);
  take(header[8], "ih=", request.ih);
  take(header[9], "ij=", request.ij);
  take(header[10], "i=", request.i);
  take(header[11], "e=", request.e);
  if (!header[12].starts_with("position=")) die("missing position");
  request.position = uint32_number(header[12].substr(9));
  if (!header[13].starts_with("state=")) die("missing state");
  request.state_position = uint32_number(header[13].substr(6));
  if (!header[14].starts_with("trace=")) die("missing trace");
  const auto trace_text = header[14].substr(6);
  if (trace_text == "0") request.trace = false;
  else if (trace_text == "1") request.trace = true;
  else die("trace must be 0 or 1");
  if (!header[15].starts_with("image=")) die("missing image");
  const auto image_text = header[15].substr(6);
  if (image_text == "0") request.image = false;
  else if (image_text == "1") request.image = true;
  else die("image must be 0 or 1");
  if (!header[16].starts_with("vl=")) die("missing vl");
  const auto vl_text = header[16].substr(3);
  if (vl_text == "0") request.vl = false;
  else if (vl_text == "1") request.vl = true;
  else die("vl must be 0 or 1");
  if (!header[17].starts_with("capacity=")) die("missing capacity");
  request.capacity = uint32_number(header[17].substr(9));
  if (!header[18].starts_with("budget=")) die("missing budget");
  request.budget = unsigned_number(header[18].substr(7));
  if (!header[19].starts_with("variant=")) die("missing variant");
  request.variant = std::string(header[19].substr(8));
  if (!is_variant(request.variant)) die("unknown variant");
  if (request.d == 0 || request.q == 0 || request.a == 0 || request.l == 0 ||
      request.g == 0 || request.o == 0 || request.ih == 0 || request.ij == 0 ||
      request.i == 0 || request.e == 0)
    die("missing dimensions");
  if (request.i != 32 || request.d != 32)
    die("private block fixture requires D=32 and I=32");
  if (request.e > (std::numeric_limits<std::size_t>::max() - 43) / 6)
    die("expert count overflows the payload count");

  const std::size_t expected_count = 43 + 6 * request.e;
  const auto segments = split(line.substr(payload_at + 3), " ; ");
  if (segments.size() != expected_count)
    die("section count does not match");
  request.payload.reserve(segments.size());
  const auto require = [&](std::size_t index, std::string_view name) {
    const auto& segment = segments[index];
    const auto equal = segment.find('=');
    if (equal == std::string_view::npos ||
        segment.find('=', equal + 1) != std::string_view::npos)
      die("malformed payload segment");
    if (segment.substr(0, equal) != name)
      die("payload segments are out of order");
    request.payload.push_back(segment.substr(equal + 1));
  };
  for (std::size_t index = 0; index < kBasePayloadCount; ++index)
    require(index, kBaseNames[index]);
  for (std::size_t index = 0; index < kFfnNames.size(); ++index)
    require(kBasePayloadCount + index, kFfnNames[index]);
  std::size_t cursor = kBasePayloadCount + kFfnNames.size();
  for (std::size_t expert = 0; expert < request.e; ++expert) {
    for (const auto matrix : {"w1", "w2", "w3"}) {
      const std::string stem =
          "ffn_expert" + std::to_string(expert) + "_" + matrix;
      require(cursor++, stem + "_codes");
      require(cursor++, stem + "_scales");
    }
  }
  for (std::size_t index = 1; index <= 3; ++index) {
    const std::string stem = "ffn_shared_w" + std::to_string(index);
    require(cursor++, stem + "_codes");
    require(cursor++, stem + "_scales");
  }
  return request;
}

struct ExpertPayload {
  std::vector<std::uint8_t> w1_codes, w1_scales, w2_codes, w2_scales,
      w3_codes, w3_scales;

  bool operator==(const ExpertPayload&) const = default;
};

// The FFN half is sized by the wire, while the fixture's real workspace is
// fixed at its accepted 32/32/8 shape. Only the E-dependent router temporaries
// are borrowed from here; every other workspace remains the fixture's.
struct WireFfn {
  std::vector<std::uint32_t> fn, scale, base, bias, bias_vl;
  std::vector<std::uint16_t> norm, gate;
  std::vector<ExpertPayload> experts;
  std::vector<core::RoutedExpert> table;
  std::vector<std::uint8_t> shared1_codes, shared1_scales, shared2_codes,
      shared2_scales, shared3_codes, shared3_scales;
  std::vector<std::uint32_t> router_linear, router_temp, router_softplus,
      router_score, router_selection;

  bool same_readonly(const WireFfn& other) const {
    return fn == other.fn && scale == other.scale && base == other.base &&
           bias == other.bias && bias_vl == other.bias_vl &&
           norm == other.norm && gate == other.gate &&
           experts == other.experts && shared1_codes == other.shared1_codes &&
           shared1_scales == other.shared1_scales &&
           shared2_codes == other.shared2_codes &&
           shared2_scales == other.shared2_scales &&
           shared3_codes == other.shared3_codes &&
           shared3_scales == other.shared3_scales;
  }

  bool same_router(const WireFfn& other) const {
    return router_linear == other.router_linear &&
           router_temp == other.router_temp &&
           router_softplus == other.router_softplus &&
           router_score == other.router_score &&
           router_selection == other.router_selection;
  }

  void refresh() {
    table.resize(experts.size());
    for (std::size_t index = 0; index < experts.size(); ++index) {
      const ExpertPayload& payload = experts[index];
      table[index] = {
          {32, 32, payload.w1_codes, payload.w1_scales},
          {32, 32, payload.w2_codes, payload.w2_scales},
          {32, 32, payload.w3_codes, payload.w3_scales}};
    }
  }

  core::FfnParams params(std::size_t d, std::size_t intermediate,
                         std::size_t experts_count, bool image, bool vl) const {
    core::FfnParams result{};
    result.hc = {d, fn, scale, base};
    result.norm_weight = norm;
    result.gate = {experts_count, d, gate};
    result.bias = bias;
    result.experts = table;
    result.shared_w1 = {intermediate, d, shared1_codes, shared1_scales};
    result.shared_w2 = {d, intermediate, shared2_codes, shared2_scales};
    result.shared_w3 = {intermediate, d, shared3_codes, shared3_scales};
    result.image_token = image;
    if (vl)
      result.bias_vl = std::span<const std::uint32_t>(bias_vl);
    return result;
  }

  core::RouterWorkspace router_workspace() {
    return {{router_linear.data(), router_linear.size()},
            {router_temp.data(), router_temp.size()},
            {router_softplus.data(), router_softplus.size()},
            {router_score.data(), router_score.size()},
            {router_selection.data(), router_selection.size()}};
  }
};

struct DescriptorSnapshot {
  std::vector<std::array<std::uintptr_t, 6>> matrices;

  bool operator==(const DescriptorSnapshot&) const = default;
};

DescriptorSnapshot snapshot_descriptors(
    const std::vector<core::RoutedExpert>& table) {
  DescriptorSnapshot result;
  result.matrices.reserve(table.size() * 3);
  for (const auto& expert : table) {
    for (const auto matrix : {expert.w1, expert.w2, expert.w3}) {
      result.matrices.push_back({
          matrix.n, matrix.k,
          reinterpret_cast<std::uintptr_t>(matrix.w_packed.data()),
          matrix.w_packed.size(),
          reinterpret_cast<std::uintptr_t>(matrix.scale_b.data()),
          matrix.scale_b.size()});
    }
  }
  return result;
}

fixture_ns::Shape shape_of(const Request& request) {
  return {request.d, request.q, request.a, request.l, request.g, request.o,
          request.ih, request.ij};
}

template <class T>
std::span<T> prefix(std::vector<T>& values, std::size_t count) {
  return {values.data(), count};
}

struct Loaded {
  fixture_ns::Fixture fixture;
  WireFfn wire;

  explicit Loaded(const Request& request)
      : fixture(shape_of(request),
                fixture_ns::FfnShape{request.i, 8},
                request.position, request.capacity) {}
};

void load_attention(const Request& request, Loaded& loaded) {
  const auto& p = request.payload;
  auto& value = loaded.fixture;
  auto& base = value.attention.base;
  const std::size_t prefix_rows = request.state_position;
  const std::size_t state_rows =
      std::min<std::size_t>(prefix_rows, base.capacity_rows);
  const std::size_t local =
      std::min<std::size_t>(request.state_position,
                            attn::kRatio1AttentionWindow - 1);
  parse_contiguous(p[0], value.attention.residual,
                   core::kMhcCopies * request.d, 4);
  parse_contiguous(p[1], value.attention.incoming, core::kMhcCopies, 8);
  parse_contiguous(p[2], value.attention.hc_fn,
                   core::kMhcMixCount * core::kMhcCopies * request.d, 8);
  parse_contiguous(p[3], value.attention.hc_scale, 3, 8);
  parse_contiguous(p[4], value.attention.hc_base, core::kMhcMixCount, 8);
  parse_contiguous(p[5], value.attention.norm_weight, request.d, 4);
  parse_contiguous(p[6], base.attention_inputs.swa, local * request.l, 4);
  parse_contiguous(p[7], base.attention_inputs.main_packed,
                   prefix_rows * request.l / 2, 2);
  parse_contiguous(p[8], base.attention_inputs.main_scales,
                   prefix_rows * request.l / 16, 2);
  parse_contiguous(p[9], base.attention_inputs.index_packed,
                   prefix_rows * request.ij / 2, 2);
  parse_contiguous(p[10], base.attention_inputs.index_scales,
                   prefix_rows * request.ij / 32, 2);
  parse_contiguous(p[11], base.kv_inputs.wkv, request.l * request.d, 4);
  parse_contiguous(p[12], base.kv_inputs.norm, request.l, 4);
  parse_contiguous(p[13], base.kv_inputs.wk, request.ij * request.l, 4);
  parse_contiguous(p[14], base.kv_inputs.k_norm, request.ij, 4);
  parse_contiguous(p[15], base.attention_inputs.q_norm_weight, request.q, 4);
  parse_contiguous(p[16], base.attention_inputs.kv_norm_weight, request.l, 4);
  parse_contiguous(p[17], base.attention_inputs.index_weights_proj,
                   request.ih * request.d, 4);
  parse_contiguous(p[18], base.attention_inputs.wq_a_codes,
                   request.q * request.d, 2);
  parse_contiguous(p[19], base.attention_inputs.wq_a_scales,
                   (request.q / 32) * (request.d / 32), 2);
  parse_contiguous(p[20], base.attention_inputs.wq_b_codes,
                   (request.a * request.l) * request.q, 2);
  parse_contiguous(p[21], base.attention_inputs.wq_b_scales,
                   ((request.a * request.l) / 32) * (request.q / 32), 2);
  parse_contiguous(p[22], base.attention_inputs.wkv_codes,
                   request.l * request.d, 2);
  parse_contiguous(p[23], base.attention_inputs.wkv_scales,
                   (request.l / 32) * (request.d / 32), 2);
  parse_contiguous(p[24], base.attention_inputs.wo_b_codes,
                   request.d * (request.g * request.o), 2);
  parse_contiguous(p[25], base.attention_inputs.wo_b_scales,
                   (request.d / 32) * ((request.g * request.o) / 32), 2);
  parse_contiguous(p[26], base.attention_inputs.wo_a_weight,
                   request.o * (request.a * request.l), 4);
  parse_contiguous(p[27], base.attention_inputs.index_wq_b_codes,
                   (request.ih * request.ij) * request.q, 2);
  parse_contiguous(p[28], base.attention_inputs.index_wq_b_scales,
                   ((request.ih * request.ij) / 32) * (request.q / 32), 2);
  parse_contiguous(p[29], base.attention_inputs.sink, request.a, 8);

  const std::size_t main_pack = state_rows * request.l / 2;
  const std::size_t main_scale = state_rows * request.l / 16;
  const std::size_t index_pack = state_rows * request.ij / 2;
  const std::size_t index_scale = state_rows * request.ij / 32;
  std::copy_n(base.attention_inputs.main_packed.begin(), main_pack,
              base.main_packed.begin());
  std::copy_n(base.attention_inputs.main_scales.begin(), main_scale,
              base.main_scales.begin());
  std::copy_n(base.attention_inputs.index_packed.begin(), index_pack,
              base.index_packed.begin());
  std::copy_n(base.attention_inputs.index_scales.begin(), index_scale,
              base.index_scales.begin());
  std::copy_n(base.attention_inputs.swa.begin(), local * request.l,
              base.swa.begin());
  base.state.next_position = request.state_position;
  base.rebind_state();
  base.state.next_position = request.state_position;
  value.position = request.position;
  value.attention.position = request.position;
}

void load_ffn(const Request& request, Loaded& loaded) {
  const auto& p = request.payload;
  WireFfn& wire = loaded.wire;
  const std::size_t d = request.d, i = request.i;
  wire.fn.resize(core::kMhcMixCount * core::kMhcCopies * d);
  wire.scale.resize(3);
  wire.base.resize(core::kMhcMixCount);
  wire.norm.resize(d);
  wire.gate.resize(request.e * d);
  wire.bias.resize(request.e);
  wire.bias_vl.resize(request.vl ? request.e : 0);
  parse_contiguous(p[30], wire.fn, wire.fn.size(), 8);
  parse_contiguous(p[31], wire.scale, 3, 8);
  parse_contiguous(p[32], wire.base, core::kMhcMixCount, 8);
  parse_contiguous(p[33], wire.norm, d, 4);
  parse_contiguous(p[34], wire.gate, request.e * d, 4);
  parse_contiguous(p[35], wire.bias, request.e, 8);
  if (request.vl) {
    parse_contiguous(p[36], wire.bias_vl, request.e, 8);
  } else {
    if (!p[36].empty()) die("unselected bias_vl payload must be empty");
    wire.bias_vl.clear();
  }

  wire.experts.resize(request.e);
  std::size_t cursor = 37;
  for (auto& expert : wire.experts) {
    expert.w1_codes.resize(i * d / 2);
    expert.w1_scales.resize(i * d / 32);
    expert.w2_codes.resize(d * i / 2);
    expert.w2_scales.resize(d * i / 32);
    expert.w3_codes.resize(i * d / 2);
    expert.w3_scales.resize(i * d / 32);
    parse_contiguous(p[cursor++], expert.w1_codes, expert.w1_codes.size(), 2);
    parse_contiguous(p[cursor++], expert.w1_scales, expert.w1_scales.size(), 2);
    parse_contiguous(p[cursor++], expert.w2_codes, expert.w2_codes.size(), 2);
    parse_contiguous(p[cursor++], expert.w2_scales, expert.w2_scales.size(), 2);
    parse_contiguous(p[cursor++], expert.w3_codes, expert.w3_codes.size(), 2);
    parse_contiguous(p[cursor++], expert.w3_scales, expert.w3_scales.size(), 2);
  }
  wire.shared1_codes.resize(i * d);
  wire.shared1_scales.resize((i / 32) * (d / 32));
  wire.shared2_codes.resize(d * i);
  wire.shared2_scales.resize((d / 32) * (i / 32));
  wire.shared3_codes.resize(i * d);
  wire.shared3_scales.resize((i / 32) * (d / 32));
  parse_contiguous(p[cursor++], wire.shared1_codes, wire.shared1_codes.size(), 2);
  parse_contiguous(p[cursor++], wire.shared1_scales, wire.shared1_scales.size(), 2);
  parse_contiguous(p[cursor++], wire.shared2_codes, wire.shared2_codes.size(), 2);
  parse_contiguous(p[cursor++], wire.shared2_scales, wire.shared2_scales.size(), 2);
  parse_contiguous(p[cursor++], wire.shared3_codes, wire.shared3_codes.size(), 2);
  parse_contiguous(p[cursor++], wire.shared3_scales, wire.shared3_scales.size(), 2);
  wire.refresh();

  wire.router_linear.resize(request.e);
  wire.router_temp.resize(request.e);
  wire.router_softplus.resize(request.e);
  wire.router_score.resize(request.e);
  wire.router_selection.resize(request.e);
}

void inject_values(const Request& request, Loaded& loaded) {
  auto& value = loaded.fixture;
  auto& wire = loaded.wire;
  auto& base = value.attention.base;
  const std::string_view variant = request.variant;
  const auto inf16 = std::uint16_t{0x7F80};
  const auto inf32 = std::uint32_t{0x7F800000};
  if (variant == "bad-residual") value.attention.residual[0] = inf16;
  else if (variant == "bad-incoming") value.attention.incoming[0] = inf32;
  else if (variant == "bad-hc-fn") value.attention.hc_fn[0] = inf32;
  else if (variant == "bad-hc-scale") value.attention.hc_scale[0] = inf32;
  else if (variant == "bad-hc-base") value.attention.hc_base[0] = inf32;
  else if (variant == "bad-norm") value.attention.norm_weight[0] = inf16;
  else if (variant == "bad-history" && !base.swa.empty())
    base.swa[0] = inf16;
  else if (variant == "bad-main-scale") base.main_scales[0] = 0;
  else if (variant == "bad-index-scale") base.index_scales[0] = 0xFF;
  else if (variant == "bad-sink") base.attention_inputs.sink[0] = inf32;
  else if (variant == "bad-weight") base.attention_inputs.wq_a_codes[0] = 0x7F;
  else if (variant == "bad-kv-weight") base.kv_inputs.wkv[0] = inf16;
  else if (variant == "bad-ffn-norm") wire.norm[0] = inf16;
  else if (variant == "bad-ffn-gate") wire.gate[0] = inf16;
  else if (variant == "bad-ffn-bias") wire.bias[0] = inf32;
  else if (variant == "bad-ffn-expert") wire.experts.back().w1_scales[0] = 0xFF;
  else if (variant == "bad-ffn-shared") wire.shared1_scales[0] = 0xFF;
  else if (variant == "bad-state-position")
    base.state.next_position = request.position + 1;
  else if (variant == "runtime-mhc" || variant == "late-ffn-failure")
    std::fill(wire.fn.begin(), wire.fn.end(), 0x7F7FFFFFu);
}

void inject_descriptors(const Request& request,
                        fixture_ns::Fixture& fixture, WireFfn& wire,
                        block::Ratio1BlockParams& params,
                        block::Ratio1BlockWorkspace& work,
                        block::Ratio1BlockBuffers& out,
                        detail::Ratio1BlockTrace& trace) {
  const std::string_view variant = request.variant;
  const std::size_t d = request.d;
  const std::size_t next_rows = fixture.attention.base.next_rows;
  if (variant == "short-state-main") {
    fixture.attention.base.state.compressed.main_packed =
        fixture.attention.base.state.compressed.main_packed.first(
            next_rows * request.l / 2 - 1);
  } else if (variant == "short-state-swa") {
    fixture.attention.base.state.swa_bf16 =
        fixture.attention.base.state.swa_bf16.first(
            fixture.attention.base.local_rows_after * request.l - 1);
  } else if (variant == "short-residual") {
    out.residual_bf16 = out.residual_bf16.first(out.residual_bf16.size() - 1);
  } else if (variant == "short-current") {
    out.current_kv_bf16 = out.current_kv_bf16.first(
        out.current_kv_bf16.size() - 1);
  } else if (variant == "short-selected") {
    out.selected = out.selected.first(out.selected.size() - 1);
  } else if (variant == "short-blocks") {
    out.candidate_blocks =
        out.candidate_blocks.first(out.candidate_blocks.size() - 1);
  } else if (variant == "short-collapsed") {
    work.attention.collapsed_bf16 =
        work.attention.collapsed_bf16.first(d - 1);
  } else if (variant == "short-normalized") {
    work.attention.normalized_bf16 =
        work.attention.normalized_bf16.first(d - 1);
  } else if (variant == "short-norm") {
    params.attention.norm_weight = params.attention.norm_weight.first(d - 1);
  } else if (variant == "short-hc-fn") {
    params.attention.hc.fn_bits =
        params.attention.hc.fn_bits.first(params.attention.hc.fn_bits.size() - 1);
  } else if (variant == "short-ffn-norm") {
    params.ffn.norm_weight = params.ffn.norm_weight.first(d - 1);
  } else if (variant == "short-ffn-gate") {
    params.ffn.gate.weight_bf16 =
        params.ffn.gate.weight_bf16.first(
            params.ffn.gate.weight_bf16.size() - 1);
  } else if (variant == "short-ffn-bias") {
    params.ffn.bias = params.ffn.bias.first(params.ffn.bias.size() - 1);
  } else if (variant == "short-ffn-expert") {
    wire.table.back().w1.scale_b =
        wire.table.back().w1.scale_b.first(
            wire.table.back().w1.scale_b.size() - 1);
  } else if (variant == "short-ffn-shared") {
    params.ffn.shared_w1.w_codes =
        params.ffn.shared_w1.w_codes.first(
            params.ffn.shared_w1.w_codes.size() - 1);
  } else if (variant == "short-seam-residual") {
    trace.attention_residual_bf16 =
        trace.attention_residual_bf16.first(
            trace.attention_residual_bf16.size() - 1);
  } else if (variant == "short-seam-pre") {
    trace.attention_pre_bits =
        trace.attention_pre_bits.first(trace.attention_pre_bits.size() - 1);
  } else if (variant == "bad-capacity") {
    work.attention_residual_bf16 =
        work.attention_residual_bf16.first(
            work.attention_residual_bf16.size() - 1);
  } else if (variant == "alias-state") {
    const std::size_t required = next_rows * request.l / 2;
    fixture.attention.base.state.compressed.main_packed =
        std::span<std::uint8_t>(
            reinterpret_cast<std::uint8_t*>(out.residual_bf16.data()),
            std::min(out.residual_bf16.size_bytes(), required));
  } else if (variant == "alias-work") {
    work.attention.collapsed_bf16 = work.attention.normalized_bf16;
  } else if (variant == "alias-out") {
    out.current_kv_bf16 = out.residual_bf16.first(out.current_kv_bf16.size());
  } else if (variant == "alias-nested") {
    out.selected = work.attention.attention.staged.selected;
  } else if (variant == "alias-ffn-work") {
    work.ffn.pre.collapsed_bits = work.ffn.norm.normalized_bits;
  } else if (variant == "alias-ffn-out") {
    out.residual_bf16 = work.attention_residual_bf16;
  }
}

std::string flags(bool state_changed, bool workspace_changed,
                  bool formal_changed, bool trace_changed,
                  bool readonly_changed, bool tail_intact,
                  bool mxcsr_changed) {
  std::string result;
  const auto add = [&](std::string_view name, bool value) {
    result += ' ';
    result += name;
    result += value ? "=1" : "=0";
  };
  add("state_changed", state_changed);
  add("workspace_changed", workspace_changed);
  add("formal_changed", formal_changed);
  add("trace_changed", trace_changed);
  add("readonly_changed", readonly_changed);
  add("tail_intact", tail_intact);
  add("mxcsr_changed", mxcsr_changed);
  return result;
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<const T> values, std::size_t width) {
  using Value = std::remove_const_t<T>;
  using U = std::make_unsigned_t<Value>;
  result += " ; ";
  result += name;
  result += '=';
  char text[17];
  for (const auto value : values) {
    const auto encoded = static_cast<std::uint64_t>(static_cast<U>(value));
    std::snprintf(text, sizeof text,
                  width == 2 ? "%02llx" : width == 4 ? "%04llx" : "%08llx",
                  static_cast<unsigned long long>(encoded));
    result += text;
  }
}

std::string error_response(std::string_view kind, bool state_changed,
                           bool workspace_changed, bool formal_changed,
                           bool trace_changed, bool readonly_changed,
                           bool tail_intact, bool mxcsr_changed) {
  std::string result(kVersion);
  result += " err ";
  result += kind;
  result += flags(state_changed, workspace_changed, formal_changed,
                  trace_changed, readonly_changed, tail_intact, mxcsr_changed);
  return result;
}

std::string run_request(const Request& request) {
  Loaded loaded(request);
  load_attention(request, loaded);
  load_ffn(request, loaded);
  inject_values(request, loaded);
  loaded.fixture.reset_destinations();

  block::Ratio1BlockParams params = loaded.fixture.params();
  params.ffn = loaded.wire.params(request.d, request.i, request.e,
                                  request.image, request.vl);
  block::Ratio1BlockWorkspace work = loaded.fixture.workspace();
  work.ffn.moe.routed.router = loaded.wire.router_workspace();
  block::Ratio1BlockBuffers out = loaded.fixture.out();
  detail::Ratio1BlockTrace trace =
      loaded.fixture.trace<detail::Ratio1BlockTrace>();
  inject_descriptors(request, loaded.fixture, loaded.wire, params, work, out,
                     trace);

  const bool wrong = is_wrong(request.variant);
  const bool use_trace = request.trace || wrong || is_external(request.variant);
  const std::uint32_t call_position =
      request.variant == "bad-position" ? core::kRopeContext
                                        : request.position;
  unsigned budget = request.budget;
  if (request.variant == "cert-exhaust") budget = 1;

  loaded.fixture.reset_destinations();
  const fixture_ns::Fixture before = loaded.fixture;
  const WireFfn wire_before = loaded.wire;
  const DescriptorSnapshot table_before =
      snapshot_descriptors(loaded.wire.table);
  const std::uint32_t state_position_before =
      loaded.fixture.attention.base.state.next_position;
  const std::array<const void*, 5> state_pointers = {
      loaded.fixture.attention.base.state.compressed.main_packed.data(),
      loaded.fixture.attention.base.state.compressed.main_scales.data(),
      loaded.fixture.attention.base.state.compressed.index_packed.data(),
      loaded.fixture.attention.base.state.compressed.index_scales.data(),
      loaded.fixture.attention.base.state.swa_bf16.data()};
  const std::array<std::size_t, 5> state_sizes = {
      loaded.fixture.attention.base.state.compressed.main_packed.size(),
      loaded.fixture.attention.base.state.compressed.main_scales.size(),
      loaded.fixture.attention.base.state.compressed.index_packed.size(),
      loaded.fixture.attention.base.state.compressed.index_scales.size(),
      loaded.fixture.attention.base.state.swa_bf16.size()};

  const unsigned before_csr = _mm_getcsr();
  block::Ratio1BlockResult result{};
  std::string kind;
  try {
    const auto shape =
        loaded.fixture.attention_shape<attn::detail::Ratio1AttentionShape>();
    if (use_trace) {
      result = detail::evaluate_ratio1_block_step(
          loaded.fixture.residual_span(), loaded.fixture.incoming_span(),
          call_position, loaded.fixture.state(), params, work, out, &trace,
          shape, request.i, request.e, budget);
    } else {
      result = detail::evaluate_ratio1_block_step(
          loaded.fixture.residual_span(), loaded.fixture.incoming_span(),
          call_position, loaded.fixture.state(), params, work, out, nullptr,
          shape, request.i, request.e, budget);
    }
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from ratio-1 Full Block production");
  }
  const bool mxcsr_changed = _mm_getcsr() != before_csr;
  if (mxcsr_changed) die("ratio-1 Full Block call changed MXCSR");

  const bool readonly_changed =
      !loaded.fixture.external_equal(before) ||
      !loaded.wire.same_readonly(wire_before) ||
      snapshot_descriptors(loaded.wire.table) != table_before;
  const auto& state_after = loaded.fixture.attention.base;
  const auto& state_before = before.attention.base;
  const bool state_changed =
      state_after.state.next_position != state_position_before ||
      state_after.main_packed != state_before.main_packed ||
      state_after.main_scales != state_before.main_scales ||
      state_after.index_packed != state_before.index_packed ||
      state_after.index_scales != state_before.index_scales ||
      state_after.swa != state_before.swa;
  const bool workspace_changed =
      !loaded.fixture.workspace_equal(before) ||
      !loaded.wire.same_router(wire_before);
  const bool formal_changed = !loaded.fixture.output_equal(before);
  const bool trace_changed =
      request.trace && !loaded.fixture.trace_equal(before);
  const bool tail_intact = loaded.fixture.tails_intact();

  const std::array<const void*, 5> after_pointers = {
      loaded.fixture.attention.base.state.compressed.main_packed.data(),
      loaded.fixture.attention.base.state.compressed.main_scales.data(),
      loaded.fixture.attention.base.state.compressed.index_packed.data(),
      loaded.fixture.attention.base.state.compressed.index_scales.data(),
      loaded.fixture.attention.base.state.swa_bf16.data()};
  const std::array<std::size_t, 5> after_sizes = {
      loaded.fixture.attention.base.state.compressed.main_packed.size(),
      loaded.fixture.attention.base.state.compressed.main_scales.size(),
      loaded.fixture.attention.base.state.compressed.index_packed.size(),
      loaded.fixture.attention.base.state.compressed.index_scales.size(),
      loaded.fixture.attention.base.state.swa_bf16.size()};

  if (!kind.empty()) {
    if (request.variant == "correct")
      die("correct request was rejected");
    if (request.variant == "cert-exhaust" && kind != "runtime_error")
      die("certification exhaustion raised an unexpected error kind");
    if (is_external(request.variant) && kind != "invalid_argument")
      die("external rejection raised a non-external error kind");
    if (is_wrong(request.variant))
      die("wrong-wiring variant did not complete");
    if (state_changed) die("failure changed the committed state");
    if (readonly_changed) die("failure changed read-only materials");
    if (!tail_intact) die("failure wrote a protected tail");
    if (formal_changed) die("failure changed formal outputs");
    if (trace_changed) die("failure changed trace observations");
    if (is_external(request.variant) && workspace_changed)
      die("external rejection changed the workspace");
    if (state_pointers != after_pointers || state_sizes != after_sizes)
      die("Block entry replaced a state span descriptor");
    return error_response(kind, state_changed, workspace_changed,
                          formal_changed, trace_changed, readonly_changed,
                          tail_intact, mxcsr_changed);
  }

  if (wrong) {
    const auto seam_residual = trace.attention_residual_bf16.first(
        core::kMhcCopies * request.d);
    const auto seam_pre = trace.attention_pre_bits.first(core::kMhcCopies);
    if (request.variant == "skip-ffn") {
      std::copy(seam_residual.begin(), seam_residual.end(),
                out.residual_bf16.begin());
      std::copy(seam_pre.begin(), seam_pre.end(), result.next_pre_bits.begin());
    } else if (request.variant == "wrong-returnpre") {
      std::copy(seam_pre.begin(), seam_pre.end(), result.next_pre_bits.begin());
    } else if (request.variant == "wrong-kv") {
      if (loaded.fixture.attention.base.swa.size() < request.l)
        die("wrong-kv requires a history row");
      std::copy_n(loaded.fixture.attention.base.swa.begin(), request.l,
                  out.current_kv_bf16.begin());
    } else {
      std::span<const std::uint16_t> residual = loaded.fixture.residual_span();
      std::span<const std::uint32_t> incoming = loaded.fixture.incoming_span();
      if (request.variant == "wrong-block-pre") {
        residual = seam_residual;
        incoming = loaded.fixture.incoming_span();
      } else {
        residual = loaded.fixture.residual_span();
        incoming = seam_pre;
      }
      const auto next = core::ffn(
          residual, incoming,
          loaded.wire.params(request.d, request.i, request.e, request.image,
                             request.vl),
          work.ffn, out.residual_bf16);
      result.next_pre_bits = next;
    }
  }

  if (request.variant != "correct" && !wrong)
    die("rejection variant unexpectedly succeeded");
  if (readonly_changed) die("successful call changed read-only materials");
  if (!tail_intact) die("successful call wrote a protected tail");
  if (!state_changed) die("successful call did not commit the state");
  if (!formal_changed) die("successful call did not commit formal outputs");
  if (trace_changed != request.trace)
    die("successful call trace write flag differs");
  if (loaded.fixture.state().next_position != call_position + 1u)
    die("successful call did not advance next_position");
  if (state_pointers != after_pointers || state_sizes != after_sizes)
    die("Block entry replaced a state span descriptor");
  if (result.current_kv_bf16.data() != out.current_kv_bf16.data() ||
      result.current_kv_bf16.size() != out.current_kv_bf16.size())
    die("returned current KV does not borrow the formal output");
  if (result.selection.selected.data() != out.selected.data() ||
      result.selection.selected.size() != out.selected.size())
    die("returned selected descriptor does not borrow the formal output");
  if (result.selection.pool.blocks.data() != out.candidate_blocks.data() ||
      result.selection.pool.blocks.size() != out.candidate_blocks.size())
    die("returned block descriptor does not borrow the formal output");
  if (result.selection.pool.position != call_position ||
      result.selection.pool.visible_rows !=
          loaded.fixture.attention.base.next_rows)
    die("returned pool position or visible rows differ");

  const auto& state = loaded.fixture.state();
  const std::size_t state_rows = state.next_position;
  const std::size_t local_after =
      std::min<std::size_t>(state_rows, attn::kRatio1AttentionWindow - 1);
  std::string response(kVersion);
  response += " ok n=";
  response += std::to_string(result.selection.selected.size());
  response += " blocks=";
  response += std::to_string(result.selection.pool.blocks.size());
  response += flags(state_changed, workspace_changed, formal_changed,
                    trace_changed, readonly_changed, tail_intact,
                    mxcsr_changed);
  response += " ; state_position=";
  response += std::to_string(state.next_position);
  segment(response, "main_packed",
          std::span<const std::uint8_t>(
              state.compressed.main_packed.data(),
              state_rows * request.l / 2),
          2);
  segment(response, "main_scales",
          std::span<const std::uint8_t>(
              state.compressed.main_scales.data(),
              state_rows * request.l / 16),
          2);
  segment(response, "index_packed",
          std::span<const std::uint8_t>(
              state.compressed.index_packed.data(),
              state_rows * request.ij / 2),
          2);
  segment(response, "index_scales",
          std::span<const std::uint8_t>(
              state.compressed.index_scales.data(),
              state_rows * request.ij / 32),
          2);
  segment(response, "swa",
          std::span<const std::uint16_t>(state.swa_bf16.data(),
                                         local_after * request.l),
          4);
  segment(response, "residual",
          std::span<const std::uint16_t>(out.residual_bf16.data(),
                                         core::kMhcCopies * request.d),
          4);
  segment(response, "next_pre",
          std::span<const std::uint32_t>(result.next_pre_bits.data(),
                                         result.next_pre_bits.size()),
          8);
  segment(response, "current_kv", result.current_kv_bf16, 4);
  segment(response, "selected", result.selection.selected, 8);
  response += " ; pool_position=";
  response += std::to_string(result.selection.pool.position);
  response += " ; pool_visible=";
  response += std::to_string(result.selection.pool.visible_rows);
  segment(response, "blocks", result.selection.pool.blocks, 8);
  if (request.trace) {
    segment(response, "seam_residual",
            std::span<const std::uint16_t>(trace.attention_residual_bf16), 4);
    segment(response, "seam_pre",
            std::span<const std::uint32_t>(trace.attention_pre_bits), 8);
  }
  return response;
}

std::string corrupt(std::string response) {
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
    std::string response = run_request(parse(line));
    if (_mm_getcsr() != before) die("request changed MXCSR");
    if (fault == "garbage" && served == 0) response = "not-the-protocol";
    if (fault == "mismatch") response = corrupt(std::move(response));
    if (fault == "extra") response += " ; bogus=00";
    if (fault == "missing") {
      const auto marker = response.rfind(" ; ");
      if (marker != std::string_view::npos) response.erase(marker);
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
