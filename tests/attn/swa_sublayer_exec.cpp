// P0043 production SWA-sublayer executor. Test protocol only.
//
// The correct path calls the production same-core entry. Wrong-wiring variants
// are assembled here from the accepted component entry points so the executor
// can publish a completed wrong evaluation; the sublayer composition itself is
// never reimplemented for the correct path.

#include "df/attn/swa_attention.h"
#include "df/attn/swa_sublayer.h"
#include "df/core/mhc.h"
#include "swa_sublayer_detail.h"
#include "swa_sublayer_fixture.h"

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
namespace detail = df::attn::detail;
namespace fixture_ns = swa_sublayer_test;

constexpr std::string_view kVersion = "swa-sublayer-v1";
constexpr std::size_t kD = 32;
constexpr std::size_t kQRank = 32;
constexpr std::size_t kHeads = 64;
constexpr std::size_t kHeadDim = 512;
constexpr std::size_t kGroups = 64;
constexpr std::size_t kORank = 1;
constexpr std::size_t kMaxRequestBytes = 512;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "swa_sublayer_exec: " << message << '\n';
  std::exit(2);
}

std::vector<std::string_view> split(std::string_view line) {
  std::vector<std::string_view> fields;
  while (!line.empty()) {
    while (!line.empty() && line.front() == ' ') line.remove_prefix(1);
    if (line.empty()) break;
    const auto end = line.find(' ');
    fields.push_back(line.substr(0, end));
    if (end == std::string_view::npos) break;
    line.remove_prefix(end + 1);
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

unsigned narrow_unsigned(std::uint64_t value) {
  if (value > std::numeric_limits<unsigned>::max()) die("number exceeds unsigned");
  return static_cast<unsigned>(value);
}

struct Profile {
  std::string_view name;
  std::uint32_t position;
};

constexpr std::array<Profile, 5> kProfiles = {{
    {"p0", 0}, {"p1", 1}, {"p65", 65}, {"p127", 127}, {"p128", 128}}};

constexpr std::array<std::string_view, 17> kVariants = {{
    "correct",
    "wrong-pre",
    "wrong-residual",
    "skip-norm",
    "wrong-current",
    "collapsed-as-hidden",
    "bad-residual",
    "bad-incoming",
    "bad-hc-fn",
    "bad-norm",
    "bad-history",
    "bad-sink",
    "bad-precision",
    "runtime-collapsed",
    "runtime-hidden",
    "cert-exhaust",
    "bad-capacity"}};

bool is_wrong_variant(std::string_view variant) {
  return variant == "wrong-pre" || variant == "wrong-residual" ||
         variant == "skip-norm" || variant == "wrong-current" ||
         variant == "collapsed-as-hidden";
}

bool is_external_variant(std::string_view variant) {
  return variant == "bad-residual" || variant == "bad-incoming" ||
         variant == "bad-hc-fn" || variant == "bad-norm" ||
         variant == "bad-history" || variant == "bad-sink" ||
         variant == "bad-precision" || variant == "bad-capacity";
}

bool is_runtime_variant(std::string_view variant) {
  return variant == "runtime-collapsed" || variant == "runtime-hidden" ||
         variant == "cert-exhaust";
}

bool valid_precision(unsigned precision) {
  if (precision == 0) return true;
  for (unsigned value = 192; value <= 12288; value *= 2)
    if (value == precision) return true;
  return false;
}

struct Request {
  std::string profile;
  bool trace = false;
  std::string variant = "correct";
  unsigned precision = 12288;
};

Request parse(std::string_view line) {
  const auto fields = split(line);
  if (fields.size() < 2 || fields.front() != kVersion)
    die("expected swa-sublayer-v1 request");
  Request request;
  bool have_op = false, have_profile = false, have_trace = false;
  bool have_variant = false, have_precision = false;
  for (std::size_t index = 1; index < fields.size(); ++index) {
    const auto field = fields[index];
    if (field.starts_with("op=")) {
      if (have_op) die("duplicate op");
      if (field.substr(3) != "evaluate") die("unknown op");
      have_op = true;
    } else if (field.starts_with("profile=")) {
      if (have_profile) die("duplicate profile");
      request.profile = std::string(field.substr(8));
      have_profile = true;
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
    } else if (field.starts_with("precision=")) {
      if (have_precision) die("duplicate precision");
      request.precision = narrow_unsigned(number(field.substr(10), 10));
      have_precision = true;
    } else {
      die("unknown request field");
    }
  }
  if (!have_op || !have_profile || !have_trace || !have_variant)
    die("evaluate requires op, profile, trace and variant");
  const auto profile =
      std::find_if(kProfiles.begin(), kProfiles.end(),
                   [&](const Profile& item) { return item.name == request.profile; });
  if (profile == kProfiles.end()) die("unknown profile");
  const auto variant =
      std::find_if(kVariants.begin(), kVariants.end(),
                   [&](std::string_view item) { return item == request.variant; });
  if (variant == kVariants.end()) die("unknown variant");
  return request;
}

std::uint32_t profile_position(std::string_view name) {
  const auto profile =
      std::find_if(kProfiles.begin(), kProfiles.end(),
                   [&](const Profile& item) { return item.name == name; });
  if (profile == kProfiles.end()) die("unknown profile");
  return profile->position;
}

template <class T>
void segment(std::string& result, std::string_view name, std::span<const T> values) {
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

void apply_variant_materials(fixture_ns::Fixture& fixture,
                             std::string_view variant) {
  if (variant == "bad-residual") {
    fixture.residual.back() = 0x7F80u;
  } else if (variant == "bad-incoming") {
    fixture.incoming_pre.back() = 0x7FC00001u;
  } else if (variant == "bad-hc-fn") {
    fixture.fn.back() = 0x7FC00001u;
  } else if (variant == "bad-norm") {
    fixture.norm_weight.back() = 0x7F80u;
  } else if (variant == "bad-history") {
    if (fixture.history_span().empty()) die("bad-history needs a nonempty history");
    fixture.swa.history.back() = 0x7F80u;
  } else if (variant == "bad-sink") {
    fixture.swa.sink.back() = 0x7FC00001u;
  } else if (variant == "runtime-collapsed") {
    fixture.make_collapsed_overflow();
  } else if (variant == "runtime-hidden") {
    fixture.make_hidden_overflow();
  }
}

std::array<std::uint32_t, core::kMhcCopies> call_correct(
    fixture_ns::Fixture& fixture, bool traced, unsigned precision) {
  auto work = fixture.workspace();
  const auto shape = fixture.shape<detail::SwaAttentionShape>();
  if (traced) {
    auto trace = fixture.trace<detail::SwaSublayerTrace>();
    return detail::evaluate_swa_sublayer(
        fixture.residual_span(), fixture.incoming_span(), fixture.position,
        fixture.history_span(), fixture.params(), work, fixture.out_prefix(),
        fixture.current_prefix(), &trace, shape, precision);
  }
  return detail::evaluate_swa_sublayer(
      fixture.residual_span(), fixture.incoming_span(), fixture.position,
      fixture.history_span(), fixture.params(), work, fixture.out_prefix(),
      fixture.current_prefix(), nullptr, shape, precision);
}

void copy_trace(fixture_ns::Fixture& fixture, std::span<const std::uint32_t> post,
                std::span<const std::uint32_t> comb,
                std::span<const std::uint16_t> hidden) {
  std::copy(post.begin(), post.end(), fixture.t_post_bits.begin());
  std::copy(comb.begin(), comb.end(), fixture.t_comb_bits.begin());
  std::copy_n(fixture.collapsed_bf16.begin(), fixture.d,
              fixture.t_collapsed_bf16.begin());
  std::copy_n(fixture.normalized_bf16.begin(), fixture.d,
              fixture.t_normalized_bf16.begin());
  std::copy_n(hidden.begin(), fixture.d, fixture.t_swa_hidden_bf16.begin());
}

// Completed wrong wirings assembled from the accepted component entries.
std::array<std::uint32_t, core::kMhcCopies> run_wrong_variant(
    fixture_ns::Fixture& fixture, std::string_view variant, bool traced) {
  auto params = fixture.params();
  auto work = fixture.workspace();
  const core::HcMixes mixes =
      core::hc_mixes(fixture.residual_span(), params.hc);

  const std::span<const std::uint32_t> incoming =
      variant == "wrong-pre"
          ? std::span<const std::uint32_t>(mixes.pre_bits)
          : fixture.incoming_span();
  core::hc_pre(fixture.residual_span(), incoming, work.pre,
               work.collapsed_bf16);

  if (variant == "skip-norm") {
    std::copy_n(work.collapsed_bf16.begin(), fixture.d,
                work.normalized_bf16.begin());
  } else {
    core::rms_norm(work.collapsed_bf16, params.norm_weight, work.norm,
                   work.normalized_bf16);
  }

  attn::detail::evaluate_swa_attention(
      work.normalized_bf16, fixture.position, fixture.history_span(),
      params.attention, work.attention, work.swa_hidden_bf16,
      work.current_kv_bf16, nullptr,
      fixture.shape<detail::SwaAttentionShape>());

  const std::span<const std::uint16_t> post_input =
      variant == "collapsed-as-hidden" ? std::span<const std::uint16_t>(
                                             work.collapsed_bf16.first(fixture.d))
                                       : std::span<const std::uint16_t>(
                                             work.swa_hidden_bf16.first(fixture.d));

  std::vector<std::uint16_t> permuted;
  std::span<const std::uint16_t> post_residual = fixture.residual_span();
  if (variant == "wrong-residual") {
    permuted.resize(core::kMhcCopies * fixture.d);
    for (std::size_t copy = 0; copy < core::kMhcCopies; ++copy) {
      const std::size_t source = (copy + 1) % core::kMhcCopies;
      std::copy_n(fixture.residual.begin() +
                      static_cast<std::ptrdiff_t>(source * fixture.d),
                  fixture.d,
                  permuted.begin() +
                      static_cast<std::ptrdiff_t>(copy * fixture.d));
    }
    post_residual = permuted;
  }

  core::hc_post(post_input, post_residual, mixes.post_bits, mixes.comb_bits,
                work.post, fixture.out_prefix());

  const std::span<const std::uint16_t> current =
      variant == "wrong-current"
          ? (fixture.history_span().empty()
                 ? std::span<const std::uint16_t>(
                       fixture.swa.rotated_kv_bf16.data(), fixture.l)
                 : fixture.history_span().last(fixture.l))
          : std::span<const std::uint16_t>(work.current_kv_bf16.first(fixture.l));
  std::copy_n(current.begin(), fixture.l, fixture.current_prefix().begin());

  if (traced) copy_trace(fixture, mixes.post_bits, mixes.comb_bits, post_input);
  return {mixes.pre_bits[0], mixes.pre_bits[1], mixes.pre_bits[2],
          mixes.pre_bits[3]};
}

std::string make_success(const fixture_ns::Fixture& fixture, const Request& request,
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
    segment(result, "post",
            std::span<const std::uint32_t>(fixture.t_post_bits.data(),
                                           core::kMhcCopies));
    segment(result, "comb",
            std::span<const std::uint32_t>(fixture.t_comb_bits.data(),
                                           core::kMhcCopies * core::kMhcCopies));
    segment(result, "collapsed",
            std::span<const std::uint16_t>(fixture.t_collapsed_bf16.data(),
                                           fixture.d));
    segment(result, "normalized",
            std::span<const std::uint16_t>(fixture.t_normalized_bf16.data(),
                                           fixture.d));
    segment(result, "swa_hidden",
            std::span<const std::uint16_t>(fixture.t_swa_hidden_bf16.data(),
                                           fixture.d));
  }
  return result;
}

std::string run_evaluate(const Request& request) {
  fixture_ns::Fixture fixture(kD, kQRank, kHeads, kHeadDim, kGroups, kORank,
                              profile_position(request.profile));
  apply_variant_materials(fixture, request.variant);
  fixture.reset_destinations();
  const fixture_ns::Fixture before = fixture;

  const bool wrong = is_wrong_variant(request.variant);
  const bool external = is_external_variant(request.variant) ||
                        !valid_precision(request.precision);
  const bool runtime = is_runtime_variant(request.variant);

  std::array<std::uint32_t, core::kMhcCopies> next_pre{};
  try {
    if (request.variant == "bad-capacity") {
      auto params = fixture.params();
      auto work = fixture.workspace();
      work.normalized_bf16 = work.normalized_bf16.first(fixture.d - 1);
      next_pre = detail::evaluate_swa_sublayer(
          fixture.residual_span(), fixture.incoming_span(), fixture.position,
          fixture.history_span(), params, work, fixture.out_prefix(),
          fixture.current_prefix(), nullptr,
          fixture.shape<detail::SwaAttentionShape>(), request.precision);
    } else if (wrong) {
      next_pre = run_wrong_variant(fixture, request.variant, request.trace);
    } else {
      next_pre = call_correct(fixture, request.trace, request.precision);
    }
  } catch (const std::invalid_argument&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal observations");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (external && workspace_changed) die("external rejection changed workspace");
    return error_response("invalid_argument", workspace_changed, false);
  } catch (const std::overflow_error&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal observations");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (external && workspace_changed) die("external rejection changed workspace");
    return error_response("overflow_error", workspace_changed, false);
  } catch (const std::runtime_error&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal observations");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (external && workspace_changed) die("external rejection changed workspace");
    return error_response("runtime_error", workspace_changed, false);
  }

  if (external)
    die("rejection variant unexpectedly succeeded");
  if (runtime)
    die("runtime variant unexpectedly succeeded");
  if (!fixture.readonly_equal(before)) die("successful call changed readonly materials");
  if (!fixture.tails_intact()) die("successful call wrote protected tails");
  return make_success(fixture, request, next_pre);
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
      "none", "crash", "exit", "garbage", "mismatch", "drop", "extra", "missing",
      "short"};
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
    if (fault == "mismatch") response = corrupt(std::move(response));
    if (fault == "extra") response += " ; bogus=00";
    if (fault == "missing") {
      const auto marker = response.rfind(" ; ");
      if (marker != std::string::npos) response.erase(marker);
    }
    if (fault == "short" && !response.empty()) response.pop_back();
    if (!(fault == "drop" && std::cin.peek() == EOF)) std::cout << response << '\n';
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
