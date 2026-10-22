// P0042 production SWA-attention executor. Test protocol only.
//
// The correct path calls the production same-core entry. Wrong-wiring variants
// are assembled here from the accepted component entry points so the executor
// can publish completed wrong evaluations; the composition itself is never
// reimplemented for the correct path.

#include "df/attn/swa_attention.h"
#include "swa_attention_detail.h"
#include "swa_attention_fixture.h"

#include "../../src/core/attention_output_projection_detail.h"
#include "../../src/core/attention_projection_detail.h"
#include "df/core/rope.h"
#include "df/quant/act_quant.h"
#include "df/quant/dequant.h"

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
#include <type_traits>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace core = df::core;
namespace quant = df::quant;
namespace detail = df::attn::detail;
namespace fixture_ns = swa_attention_test;

constexpr std::string_view kVersion = "swa-attention-v1";
constexpr std::size_t kD = 32;
constexpr std::size_t kQRank = 32;
constexpr std::size_t kHeads = 64;
constexpr std::size_t kHeadDim = 512;
constexpr std::size_t kGroups = 64;
constexpr std::size_t kORank = 1;
constexpr std::size_t kMaxRequestBytes = 512;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "swa_attention_exec: " << message << '\n';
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

constexpr std::array<std::string_view, 15> kVariants = {{
    "correct",
    "omit-current",
    "duplicate-current",
    "history-reversed",
    "stale-old-row",
    "bypass-quant",
    "forward-position-zero",
    "inverse-position-zero",
    "omit-inverse",
    "compact-padding",
    "moved-padding",
    "bad-input",
    "bad-history",
    "bad-sink",
    "runtime-overflow"}};

bool is_wrong_variant(std::string_view variant) {
  return variant == "omit-current" || variant == "duplicate-current" ||
         variant == "history-reversed" || variant == "stale-old-row" ||
         variant == "bypass-quant" || variant == "forward-position-zero" ||
         variant == "inverse-position-zero" || variant == "omit-inverse" ||
         variant == "compact-padding" || variant == "moved-padding";
}

bool is_external_variant(std::string_view variant) {
  return variant == "bad-input" || variant == "bad-history" ||
         variant == "bad-sink";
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
    die("expected swa-attention-v1 request");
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
  if (variant == "bad-input") {
    fixture.input.back() = 0x7F80u;
  } else if (variant == "bad-history") {
    if (fixture.history.empty()) die("bad-history needs a nonempty history");
    fixture.history.pop_back();
  } else if (variant == "bad-sink") {
    fixture.sink.back() = 0x7FC00001u;
  } else if (variant == "runtime-overflow") {
    // Every legal material; the generated projection reaches BF16 Inf and the
    // next stage rejects it, so this is a runtime failure, not an external one.
    std::fill(fixture.input.begin(), fixture.input.end(), 0x3F80u);
    std::fill(fixture.wkv_codes.begin(), fixture.wkv_codes.end(), 0x7Eu);
    std::fill(fixture.wkv_scales.begin(), fixture.wkv_scales.end(), 0xFEu);
  }
}

void call_correct(fixture_ns::Fixture& fixture, bool traced, unsigned precision) {
  auto work = fixture.workspace();
  const auto shape = fixture.shape<detail::SwaAttentionShape>();
  if (traced) {
    auto trace = fixture.trace<detail::SwaAttentionTrace>();
    detail::evaluate_swa_attention(
        fixture.input_span(), fixture.position, fixture.history_span(),
        fixture.params(), work, fixture.hidden_span(), fixture.current_span(), &trace,
        shape, precision);
  } else {
    detail::evaluate_swa_attention(
        fixture.input_span(), fixture.position, fixture.history_span(),
        fixture.params(), work, fixture.hidden_span(), fixture.current_span(), nullptr,
        shape, precision);
  }
}

std::vector<std::int32_t> default_indices(const fixture_ns::Fixture& fixture) {
  std::vector<std::int32_t> selected;
  selected.reserve(fixture.slots);
  if (fixture.position == 0) {
    selected.push_back(0);
    return selected;
  }
  const std::size_t leading = attn::kSwaWindow - fixture.window_rows;
  selected.assign(leading, -1);
  for (std::size_t row = 0; row < fixture.window_rows; ++row)
    selected.push_back(static_cast<std::int32_t>(row));
  return selected;
}

void map_indices(std::vector<std::int32_t>& selected, std::string_view variant,
                 const fixture_ns::Fixture& fixture) {
  if (variant == "omit-current") {
    for (auto& value : selected)
      if (value == static_cast<std::int32_t>(fixture.window_rows - 1)) value = -1;
  } else if (variant == "duplicate-current") {
    std::size_t first_slot = selected.size();
    for (std::size_t slot = 0; slot < selected.size(); ++slot)
      if (selected[slot] >= 0) {
        first_slot = slot;
        break;
      }
    if (first_slot < selected.size())
      selected[first_slot] = static_cast<std::int32_t>(fixture.window_rows - 1);
  } else if (variant == "compact-padding") {
    std::vector<std::int32_t> compact;
    for (const auto value : selected)
      if (value >= 0) compact.push_back(value);
    selected.swap(compact);
  } else if (variant == "moved-padding") {
    std::vector<std::int32_t> moved;
    for (const auto value : selected)
      if (value >= 0) moved.push_back(value);
    while (moved.size() < fixture.slots) moved.push_back(-1);
    selected.swap(moved);
  }
}

void run_wrong_variant(fixture_ns::Fixture& fixture, std::string_view variant) {
  const auto params = fixture.params();
  auto work = fixture.workspace();
  auto trace = fixture.trace<detail::SwaAttentionTrace>();

  core::detail::attention_projection_for_shape(
      fixture.input_span(), params.projection, work.projection,
      work.projected_q_bf16, work.projected_kv_bf16,
      {fixture.d, fixture.q_rank, fixture.heads, fixture.head_dim});

  const std::uint32_t forward_position =
      variant == "forward-position-zero" ? 0 : fixture.position;
  core::rope_qkv(forward_position, core::RopeProfile::kBase,
                 work.projected_q_bf16, work.projected_kv_bf16, work.forward_rope,
                 work.rotated_q_bf16, work.rotated_kv_bf16);

  quant::act_quant(work.rotated_kv_bf16, work.kv_codes, work.kv_scales);
  const std::array<std::size_t, 1> data_shape{fixture.l};
  const std::array<std::size_t, 1> scale_shape{fixture.l / 32};
  quant::dequantize_swa(work.kv_codes, data_shape, work.kv_scales, scale_shape,
                        work.current_kv_bf16);

  if (variant == "stale-old-row") {
    if (fixture.history_rows == 0) die("stale-old-row needs history");
    std::copy_n(fixture.history.begin() +
                    static_cast<std::ptrdiff_t>((fixture.history_rows - 1) * fixture.l),
                fixture.l, work.current_kv_bf16.begin());
  } else if (variant == "bypass-quant") {
    std::copy(work.rotated_kv_bf16.begin(), work.rotated_kv_bf16.end(),
              work.current_kv_bf16.begin());
  }

  auto window = work.window_bf16.first(fixture.window_rows * fixture.l);
  if (variant == "history-reversed") {
    for (std::size_t row = 0; row < fixture.history_rows; ++row)
      std::copy_n(fixture.history.begin() +
                      static_cast<std::ptrdiff_t>(
                          (fixture.history_rows - 1 - row) * fixture.l),
                  fixture.l, window.begin() + static_cast<std::ptrdiff_t>(row * fixture.l));
  } else {
    std::copy(fixture.history.begin(), fixture.history.end(), window.begin());
  }
  std::copy_n(work.current_kv_bf16.begin(), fixture.l,
              window.begin() +
                  static_cast<std::ptrdiff_t>(fixture.history_rows * fixture.l));

  auto selected = default_indices(fixture);
  map_indices(selected, variant, fixture);

  attn::sparse_attention(work.rotated_q_bf16, window, fixture.window_rows, selected,
                         params.sink, work.attention, work.attention_bf16);

  if (variant == "omit-inverse") {
    std::copy_n(work.attention_bf16.begin(), fixture.qcount,
                work.inverse_bf16.begin());
  } else {
    const std::uint32_t inverse_position =
        variant == "inverse-position-zero" ? 0 : fixture.position;
    core::rope_attention_inverse(inverse_position, core::RopeProfile::kBase,
                                 work.attention_bf16, work.inverse_rope,
                                 work.inverse_bf16);
  }

  core::detail::attention_output_projection_for_shape(
      work.inverse_bf16, params.output_projection, work.output_projection,
      work.hidden_bf16,
      {fixture.d, fixture.groups, fixture.o_rank, fixture.qcount / fixture.groups});

  std::copy_n(work.hidden_bf16.begin(), fixture.d, fixture.hidden_out.begin());
  std::copy_n(work.current_kv_bf16.begin(), fixture.l,
              fixture.current_kv_out.begin());
  std::copy_n(work.projected_q_bf16.begin(), fixture.qcount,
              trace.projected_q_bf16.begin());
  std::copy_n(work.projected_kv_bf16.begin(), fixture.l,
              trace.projected_kv_bf16.begin());
  std::copy_n(work.rotated_q_bf16.begin(), fixture.qcount,
              trace.rotated_q_bf16.begin());
  std::copy_n(work.rotated_kv_bf16.begin(), fixture.l,
              trace.rotated_kv_bf16.begin());
  std::copy_n(work.kv_codes.begin(), fixture.l, trace.kv_codes.begin());
  std::copy_n(work.kv_scales.begin(), fixture.l / 32, trace.kv_scales.begin());
  std::copy_n(work.window_bf16.begin(), fixture.window_rows * fixture.l,
              trace.window_bf16.begin());
  std::copy(selected.begin(), selected.end(), trace.indices.begin());
  std::copy_n(work.attention_bf16.begin(), fixture.qcount,
              trace.attention_bf16.begin());
  std::copy_n(work.inverse_bf16.begin(), fixture.qcount,
              trace.inverse_bf16.begin());
}

std::string success_response(const fixture_ns::Fixture& fixture,
                             const Request& request) {
  std::string result(kVersion);
  result += " ok";
  segment(result, "hidden",
          std::span<const std::uint16_t>(fixture.hidden_out.data(), fixture.d));
  segment(result, "current",
          std::span<const std::uint16_t>(fixture.current_kv_out.data(), fixture.l));
  if (request.trace) {
    segment(result, "projected_q",
            std::span<const std::uint16_t>(fixture.t_projected_q_bf16.data(),
                                           fixture.qcount));
    segment(result, "projected_kv",
            std::span<const std::uint16_t>(fixture.t_projected_kv_bf16.data(),
                                           fixture.l));
    segment(result, "rotated_q",
            std::span<const std::uint16_t>(fixture.t_rotated_q_bf16.data(),
                                           fixture.qcount));
    segment(result, "rotated_kv",
            std::span<const std::uint16_t>(fixture.t_rotated_kv_bf16.data(),
                                           fixture.l));
    segment(result, "kv_codes",
            std::span<const std::uint8_t>(fixture.t_kv_codes.data(), fixture.l));
    segment(result, "kv_scales",
            std::span<const std::uint8_t>(fixture.t_kv_scales.data(),
                                          fixture.l / 32));
    segment(result, "window",
            std::span<const std::uint16_t>(fixture.t_window_bf16.data(),
                                           fixture.window_rows * fixture.l));
    const std::size_t index_count = request.variant == "compact-padding"
                                        ? fixture.window_rows
                                        : fixture.slots;
    segment(result, "indices",
            std::span<const std::int32_t>(fixture.t_indices.data(), index_count));
    segment(result, "attention",
            std::span<const std::uint16_t>(fixture.t_attention_bf16.data(),
                                           fixture.qcount));
    segment(result, "inverse",
            std::span<const std::uint16_t>(fixture.t_inverse_bf16.data(),
                                           fixture.qcount));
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
  const bool runtime = request.variant == "runtime-overflow";

  try {
    if (wrong) {
      run_wrong_variant(fixture, request.variant);
    } else {
      call_correct(fixture, request.trace, request.precision);
    }
  } catch (const std::invalid_argument&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal observations");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (external && workspace_changed) die("external rejection changed workspace");
    if (runtime && !workspace_changed) die("runtime failure did not change workspace");
    return error_response("invalid_argument", workspace_changed, false);
  } catch (const std::overflow_error&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal observations");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (external && workspace_changed) die("external rejection changed workspace");
    if (runtime && !workspace_changed) die("runtime failure did not change workspace");
    return error_response("overflow_error", workspace_changed, false);
  } catch (const std::runtime_error&) {
    if (wrong) die("wrong-wiring variant did not complete");
    if (!fixture.readonly_equal(before)) die("rejection changed readonly materials");
    if (!fixture.tails_intact()) die("rejection wrote protected tails");
    if (!before.formal_equal(fixture)) die("rejection changed formal observations");
    const bool workspace_changed = !fixture.workspace_equal(before);
    if (external && workspace_changed) die("external rejection changed workspace");
    if (runtime && !workspace_changed) die("runtime failure did not change workspace");
    return error_response("runtime_error", workspace_changed, false);
  }

  if (!wrong && (is_external_variant(request.variant) ||
                 !valid_precision(request.precision)))
    die("rejection variant unexpectedly succeeded");
  if (request.variant == "runtime-overflow")
    die("runtime-overflow variant unexpectedly succeeded");
  if (!fixture.readonly_equal(before)) die("successful call changed readonly materials");
  if (!fixture.tails_intact()) die("successful call wrote protected tails");
  return success_response(fixture, request);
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
