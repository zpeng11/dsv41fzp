// P0040 production RoPE scalar executor. Test protocol only.
//
// Requests and responses use the rope-v1 marker. Full model inputs are generated
// from a deterministic finite-BF16 pattern so the protocol does not duplicate
// tens of thousands of input words.

#include "df/core/rope.h"
#include "rope_detail.h"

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
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#include <xmmintrin.h>

namespace {
namespace core = df::core;
namespace detail = df::core::detail;

constexpr std::string_view kVersion = "rope-v1";
constexpr std::size_t kPad = 2;
constexpr std::size_t kMaxRequestBytes = std::size_t{1} << 20;
constexpr std::uint16_t kFill16 = 0xA5A5u;
constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;
constexpr std::array<std::uint16_t, 16> kAnchors = {
    0x3F81u, 0xBF42u, 0x3EA7u, 0x4001u, 0xBE93u, 0x3D81u, 0x8000u, 0x0001u,
    0x8001u, 0x4123u, 0xC0A0u, 0x3F00u, 0xBF80u, 0x0080u, 0x8080u, 0x7E80u};
constexpr std::array<std::string_view, 16> kVariants = {
    "correct",          "short-q",       "short-kv",       "short-input",
    "short-work",       "short-q-output", "short-kv-output", "short-output",
    "short-frequency",  "short-phase",    "short-cos",       "short-sin",
    "short-rotated",    "bad-input",      "alias-output",    "overflow"};

[[noreturn]] void die(std::string_view message) {
  std::cerr << "rope_exec: " << message << '\n';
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

unsigned narrow_unsigned(std::uint64_t value, std::string_view name) {
  if (value > std::numeric_limits<unsigned>::max()) die(name);
  return static_cast<unsigned>(value);
}

std::size_t narrow_size(std::uint64_t value, std::string_view name) {
  if (value > std::numeric_limits<std::size_t>::max()) die(name);
  return static_cast<std::size_t>(value);
}

std::uintptr_t narrow_address(std::uint64_t value) {
  if (value > std::numeric_limits<std::uintptr_t>::max()) die("address exceeds uintptr_t");
  return static_cast<std::uintptr_t>(value);
}

enum class Operation { kQkv, kInverse, kFrequencies, kSinCos, kBounds, kRange };

struct Request {
  Operation operation{};
  std::string profile;
  std::string variant = "correct";
  std::uint64_t position = 0;
  std::uint32_t phase = 0;
  std::uint64_t begin = 0, count = 0, element_bytes = 0;
  unsigned precision = 0, max_precision = 12288;
  unsigned pattern = 0;
  bool trace = false;
};

Request parse(std::string_view line) {
  const auto fields = split(trim(line), ' ');
  if (fields.size() < 2 || fields[0] != kVersion) die("expected rope-v1 request");
  Request request;
  bool have_op = false, have_profile = false, have_position = false, have_trace = false;
  bool have_pattern = false, have_variant = false, have_phase = false, have_precision = false;
  bool have_max = false, have_begin = false, have_count = false, have_bytes = false;
  for (std::size_t i = 1; i < fields.size(); ++i) {
    const auto field = fields[i];
    if (field.empty()) die("empty request field");
    if (field.starts_with("op=")) {
      if (have_op) die("duplicate op");
      const auto value = field.substr(3);
      if (value == "qkv") request.operation = Operation::kQkv;
      else if (value == "inverse") request.operation = Operation::kInverse;
      else if (value == "frequencies") request.operation = Operation::kFrequencies;
      else if (value == "sincos") request.operation = Operation::kSinCos;
      else if (value == "bounds") request.operation = Operation::kBounds;
      else if (value == "range") request.operation = Operation::kRange;
      else die("unknown op");
      have_op = true;
    } else if (field.starts_with("profile=")) {
      if (have_profile) die("duplicate profile");
      request.profile = std::string(field.substr(8));
      have_profile = true;
    } else if (field.starts_with("position=")) {
      if (have_position) die("duplicate position");
      request.position = number(field.substr(9), 10);
      have_position = true;
    } else if (field.starts_with("trace=")) {
      if (have_trace) die("duplicate trace");
      const auto value = number(field.substr(6), 10);
      if (value > 1) die("trace must be 0 or 1");
      request.trace = value != 0;
      have_trace = true;
    } else if (field.starts_with("pattern=")) {
      if (have_pattern) die("duplicate pattern");
      request.pattern = narrow_unsigned(number(field.substr(8), 10), "pattern exceeds unsigned");
      have_pattern = true;
    } else if (field.starts_with("variant=")) {
      if (have_variant) die("duplicate variant");
      request.variant = std::string(field.substr(8));
      have_variant = true;
    } else if (field.starts_with("phase=")) {
      if (have_phase) die("duplicate phase");
      const auto value = number(field.substr(6), 16);
      if (value > std::numeric_limits<std::uint32_t>::max()) die("phase exceeds uint32");
      request.phase = static_cast<std::uint32_t>(value);
      have_phase = true;
    } else if (field.starts_with("precision=")) {
      if (have_precision) die("duplicate precision");
      request.precision = narrow_unsigned(number(field.substr(10), 10), "precision exceeds unsigned");
      have_precision = true;
    } else if (field.starts_with("max_precision=")) {
      if (have_max) die("duplicate max_precision");
      request.max_precision = narrow_unsigned(number(field.substr(14), 10),
                                              "max_precision exceeds unsigned");
      have_max = true;
    } else if (field.starts_with("begin=")) {
      if (have_begin) die("duplicate begin");
      request.begin = number(field.substr(6), 16);
      have_begin = true;
    } else if (field.starts_with("count=")) {
      if (have_count) die("duplicate count");
      request.count = number(field.substr(6), 10);
      have_count = true;
    } else if (field.starts_with("element_bytes=")) {
      if (have_bytes) die("duplicate element_bytes");
      request.element_bytes = number(field.substr(14), 10);
      have_bytes = true;
    } else {
      die("unknown request field");
    }
  }
  if (!have_op) die("missing op");
  const bool model = request.operation == Operation::kQkv || request.operation == Operation::kInverse;
  if (model) {
    if (!have_profile || !have_position || !have_trace || !have_pattern || !have_variant)
      die("model request lacks required field");
    if (have_phase || have_precision || have_begin || have_count || have_bytes ||
        (have_max && !request.trace))
      die("model request has inapplicable field");
    if (std::find(kVariants.begin(), kVariants.end(), request.variant) == kVariants.end())
      die("unknown variant");
  } else if (request.operation == Operation::kFrequencies) {
    if (!have_profile || fields.size() != 3) die("frequencies requires only profile");
  } else if (request.operation == Operation::kSinCos) {
    if (!have_phase || !have_max || fields.size() != 4)
      die("sincos requires phase and max_precision");
  } else if (request.operation == Operation::kBounds) {
    if (!have_phase || !have_precision || fields.size() != 4)
      die("bounds requires phase and precision");
  } else {
    if (!have_begin || !have_count || !have_bytes || fields.size() != 5)
      die("range requires begin, count and element_bytes");
  }
  return request;
}

core::RopeProfile profile(std::string_view value) {
  if (value == "base") return core::RopeProfile::kBase;
  if (value == "yarn") return core::RopeProfile::kYarn;
  if (value == "invalid") return static_cast<core::RopeProfile>(0xFFu);
  die("profile must be base, yarn or invalid");
}

std::vector<std::uint16_t> patterned(std::size_t count, unsigned offset) {
  std::vector<std::uint16_t> result(count + kPad, kFill16);
  for (std::size_t index = 0; index < count; ++index)
    result[index] = kAnchors[(index * 5 + index / 17 + offset) % kAnchors.size()];
  return result;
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

void scalar(std::string& result, std::string_view name, std::uint32_t value) {
  char text[9]; std::snprintf(text, sizeof text, "%08x", value);
  result += " ; "; result += name; result += '='; result += text;
}

struct Storage {
  static constexpr std::size_t kQ = core::kRopeHeads * core::kRopeHeadDim;
  static constexpr std::size_t kKv = core::kRopeHeadDim;
  static constexpr std::size_t kQkvRotated = (core::kRopeHeads + 1) * core::kRopeDim;
  static constexpr std::size_t kInverseRotated = core::kRopeHeads * core::kRopeDim;

  std::vector<std::uint16_t> q, kv, q_out, kv_out, inverse_out;
  std::vector<std::uint32_t> work, frequency, phase, cosine, sine, rotated;

  explicit Storage(unsigned pattern)
      : q(patterned(kQ, pattern)), kv(patterned(kKv, pattern + 7)),
        q_out(kQ + kPad, kFill16), kv_out(kKv + kPad, kFill16),
        inverse_out(kQ + kPad, kFill16), work(kQkvRotated + kPad, kFill32),
        frequency(core::kRopePairs + kPad, kFill32), phase(core::kRopePairs + kPad, kFill32),
        cosine(core::kRopePairs + kPad, kFill32), sine(core::kRopePairs + kPad, kFill32),
        rotated(kQkvRotated + kPad, kFill32) {}

  detail::RopeTrace trace(std::size_t rotated_count) {
    return {{frequency.data(), core::kRopePairs}, {phase.data(), core::kRopePairs},
            {cosine.data(), core::kRopePairs}, {sine.data(), core::kRopePairs},
            {rotated.data(), rotated_count}};
  }

  bool tails_intact() const {
    const auto tail = [](const auto& values, auto fill) {
      return std::all_of(values.end() - static_cast<std::ptrdiff_t>(kPad), values.end(),
                         [fill](auto value) { return value == fill; });
    };
    return tail(q, kFill16) && tail(kv, kFill16) && tail(q_out, kFill16) &&
           tail(kv_out, kFill16) && tail(inverse_out, kFill16) && tail(work, kFill32) &&
           tail(frequency, kFill32) && tail(phase, kFill32) && tail(cosine, kFill32) &&
           tail(sine, kFill32) && tail(rotated, kFill32);
  }
};

bool formal_same(const Storage& left, const Storage& right) {
  return left.q_out == right.q_out && left.kv_out == right.kv_out &&
         left.inverse_out == right.inverse_out && left.frequency == right.frequency &&
         left.phase == right.phase && left.cosine == right.cosine && left.sine == right.sine &&
         left.rotated == right.rotated;
}

bool storage_same(const Storage& left, const Storage& right) {
  return formal_same(left, right) && left.q == right.q && left.kv == right.kv &&
         left.work == right.work;
}

void require_failure_guards(const Storage& storage, const Storage& before) {
  if (storage.q != before.q || storage.kv != before.kv)
    die("failed call changed input");
  if (!storage.tails_intact()) die("failed call changed a tail");
}

std::string error_response(std::string_view kind, bool changed, bool formal) {
  std::string result(kVersion);
  result += " err "; result += kind;
  result += changed ? " changed=1" : " changed=0";
  result += formal ? " formal=1" : " formal=0";
  return result;
}

std::string run_model(const Request& request) {
  Storage storage(request.pattern);
  auto q = std::span<const std::uint16_t>(storage.q).first(Storage::kQ);
  auto kv = std::span<const std::uint16_t>(storage.kv).first(Storage::kKv);
  auto input = q;
  auto q_out = std::span<std::uint16_t>(storage.q_out).first(Storage::kQ);
  auto kv_out = std::span<std::uint16_t>(storage.kv_out).first(Storage::kKv);
  auto inverse_out = std::span<std::uint16_t>(storage.inverse_out).first(Storage::kQ);
  const std::size_t rotated_count = request.operation == Operation::kQkv
                                        ? Storage::kQkvRotated : Storage::kInverseRotated;
  auto work = std::span<std::uint32_t>(storage.work).first(rotated_count);
  auto trace = storage.trace(rotated_count);

  if (request.variant == "short-q") q = q.first(q.size() - 1);
  else if (request.variant == "short-kv") kv = kv.first(kv.size() - 1);
  else if (request.variant == "short-input") input = input.first(input.size() - 1);
  else if (request.variant == "short-work") work = work.first(work.size() - 1);
  else if (request.variant == "short-q-output") q_out = q_out.first(q_out.size() - 1);
  else if (request.variant == "short-kv-output") kv_out = kv_out.first(kv_out.size() - 1);
  else if (request.variant == "short-output") inverse_out = inverse_out.first(inverse_out.size() - 1);
  else if (request.variant == "short-frequency") trace.frequency_bits = trace.frequency_bits.first(core::kRopePairs - 1);
  else if (request.variant == "short-phase") trace.phase_bits = trace.phase_bits.first(core::kRopePairs - 1);
  else if (request.variant == "short-cos") trace.cos_bits = trace.cos_bits.first(core::kRopePairs - 1);
  else if (request.variant == "short-sin") trace.sin_bits = trace.sin_bits.first(core::kRopePairs - 1);
  else if (request.variant == "short-rotated") trace.rotated_bits = trace.rotated_bits.first(rotated_count - 1);
  else if (request.variant == "bad-input") {
    if (request.operation == Operation::kQkv) storage.kv[Storage::kKv - 1] = 0x7F80u;
    else storage.q[Storage::kQ - 1] = 0x7FC1u;
  } else if (request.variant == "alias-output") {
    if (request.operation == Operation::kQkv)
      q_out = std::span<std::uint16_t>(storage.q).first(Storage::kQ);
    else
      inverse_out = std::span<std::uint16_t>(storage.q).first(Storage::kQ);
  } else if (request.variant == "overflow") {
    storage.q[Storage::kQ - core::kRopeDim] = 0x7F7Fu;
    storage.q[Storage::kQ - core::kRopeDim + 1] = 0xFF7Fu;
    if (request.operation == Operation::kQkv) {
      storage.kv[Storage::kKv - core::kRopeDim] = 0x7F7Fu;
      storage.kv[Storage::kKv - core::kRopeDim + 1] = 0xFF7Fu;
    }
  }

  const Storage before = storage;
  try {
    const auto selected = profile(request.profile);
    if (request.position > std::numeric_limits<std::uint32_t>::max())
      return error_response("invalid_argument", false, false);
    const auto position = static_cast<std::uint32_t>(request.position);
    if (request.operation == Operation::kQkv) {
      if (request.trace) {
        detail::trace_rope_qkv(position, selected, q, kv, {work}, q_out, kv_out, trace,
                               request.max_precision);
      } else {
        core::rope_qkv(position, selected, q, kv, {work}, q_out, kv_out);
      }
    } else if (request.trace) {
      detail::trace_rope_attention_inverse(position, selected, input, {work}, inverse_out, trace,
                                           request.max_precision);
    } else {
      core::rope_attention_inverse(position, selected, input, {work}, inverse_out);
    }
  } catch (const std::invalid_argument&) {
    require_failure_guards(storage, before);
    return error_response("invalid_argument", !storage_same(storage, before),
                          !formal_same(storage, before));
  } catch (const std::overflow_error&) {
    require_failure_guards(storage, before);
    return error_response("overflow_error", !storage_same(storage, before),
                          !formal_same(storage, before));
  } catch (const std::runtime_error&) {
    require_failure_guards(storage, before);
    return error_response("runtime_error", !storage_same(storage, before),
                          !formal_same(storage, before));
  }
  if (request.variant != "correct") die("rejection variant unexpectedly succeeded");
  if (!storage.tails_intact()) die("successful call changed a tail");
  if (storage.q != before.q || storage.kv != before.kv) die("successful call changed input");

  std::string response(kVersion); response += " ok";
  if (request.operation == Operation::kQkv) {
    segment(response, "q", std::span<const std::uint16_t>(storage.q_out).first(Storage::kQ));
    segment(response, "kv", std::span<const std::uint16_t>(storage.kv_out).first(Storage::kKv));
  } else {
    segment(response, "out", std::span<const std::uint16_t>(storage.inverse_out).first(Storage::kQ));
  }
  if (request.trace) {
    segment(response, "frequency", std::span<const std::uint32_t>(storage.frequency).first(core::kRopePairs));
    segment(response, "phase", std::span<const std::uint32_t>(storage.phase).first(core::kRopePairs));
    segment(response, "cos", std::span<const std::uint32_t>(storage.cosine).first(core::kRopePairs));
    segment(response, "sin", std::span<const std::uint32_t>(storage.sine).first(core::kRopePairs));
    segment(response, "rotated", std::span<const std::uint32_t>(storage.rotated).first(rotated_count));
  }
  return response;
}

std::string run(const Request& request) {
  try {
    if (request.operation == Operation::kQkv || request.operation == Operation::kInverse)
      return run_model(request);
    std::string response(kVersion); response += " ok";
    if (request.operation == Operation::kFrequencies) {
      const auto& values = detail::rope_frequencies(profile(request.profile));
      segment(response, "frequency", values);
    } else if (request.operation == Operation::kSinCos) {
      const auto value = detail::rope_sincos(request.phase, request.max_precision);
      scalar(response, "cos", value.cos_bits);
      scalar(response, "sin", value.sin_bits);
    } else if (request.operation == Operation::kBounds) {
      const auto value = detail::rope_sincos_bounds(request.phase, request.precision);
      response += value.reduced ? " ; reduced=1" : " ; reduced=0";
      scalar(response, "cos_lower", value.cos_lower_bits);
      scalar(response, "cos_upper", value.cos_upper_bits);
      scalar(response, "sin_lower", value.sin_lower_bits);
      scalar(response, "sin_upper", value.sin_upper_bits);
    } else {
      detail::check_rope_range(narrow_address(request.begin), narrow_size(request.count, "count exceeds size_t"),
                               narrow_size(request.element_bytes, "element_bytes exceeds size_t"));
    }
    return response;
  } catch (const std::invalid_argument&) {
    return error_response("invalid_argument", false, false);
  } catch (const std::overflow_error&) {
    return error_response("overflow_error", false, false);
  } catch (const std::runtime_error&) {
    return error_response("runtime_error", false, false);
  }
}

std::size_t output_payload(std::string_view response) {
  for (const auto prefix : {std::string_view("q="), std::string_view("out=")}) {
    const auto marker = response.find(prefix);
    if (marker != std::string_view::npos) return marker + prefix.size();
  }
  return std::string_view::npos;
}

std::string corrupt(std::string response) {
  const auto payload = output_payload(response);
  if (payload != std::string::npos && payload < response.size())
    response[payload] = response[payload] == '0' ? '1' : '0';
  return response;
}

}  // namespace

int main(int argc, char** argv) {
  std::string fault = "none";
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument = argv[i];
    if (argument.starts_with("--fault=")) fault = argument.substr(8);
    else die("unknown argument");
  }
  constexpr std::array<std::string_view, 9> kFaults = {
      "none", "crash", "exit", "garbage", "mismatch", "drop", "extra", "missing", "overwide"};
  if (std::find(kFaults.begin(), kFaults.end(), fault) == kFaults.end()) die("unknown fault");

  const unsigned initial = _mm_getcsr();
  std::ios::sync_with_stdio(false);
  std::string line;
  std::size_t served = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (line.size() > kMaxRequestBytes) die("request too large");
    if (fault == "crash") std::abort();
    const unsigned before = _mm_getcsr();
    std::string response = run(parse(line));
    if (_mm_getcsr() != before) die("request changed MXCSR");
    if (fault == "garbage" && served == 0) response = "zzz";
    if (fault == "mismatch") response = corrupt(std::move(response));
    if (fault == "extra") response += " ; bogus=00";
    if (fault == "missing") {
      const auto marker = response.rfind(" ; ");
      if (marker != std::string::npos) response.erase(marker);
    }
    if (fault == "overwide") {
      const auto payload = output_payload(response);
      if (payload != std::string::npos) response.insert(payload, "0");
    }
    if (!(fault == "drop" && std::cin.peek() == EOF)) std::cout << response << '\n';
    if (fault == "exit") { std::cout.flush(); std::exit(3); }
    ++served;
  }
  std::cout.flush();
  if (_mm_getcsr() != initial) die("process changed MXCSR");
  return std::cout ? 0 : 2;
}
