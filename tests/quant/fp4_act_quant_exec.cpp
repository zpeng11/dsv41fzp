// P0048 production FP4 activation-quantization executor. Test protocol, not production.
//
// Request:  op=<fp4_act_quant|fp4_act_quant_trace|fp4_act_quant_reconstruct|
//               fp4_act_quant_trace_reconstruct>
//           profile=<main_kv|index_qk> k=<K>
//           [packed_cap=<n>] [scale_cap=<n>]
//           [trace_cap=<G>,<G>,<G>,<K>,<K>] [out_cap=<n>]
//           : <K BF16 tokens, 1..4 hex digits>
// Response: ok ; packed=<bytes> ; scales=<codes>
//           [ ; amax_bits=<words> ; bounded_amax_bits=<words>
//             ; scale_input_bits=<words> ; quotient_bits=<words>
//             ; clamped_bits=<words>]
//           [ ; out=<BF16 words>] ; input=<unchanged|changed>
//           err invalid_argument changed=<0|1>
//
// Buffers are exact-capacity allocations; unused tails stay visible. Reconstruction
// calls the production dequantizer on the produced codes, never a local copy of its
// arithmetic. Protocol faults are distinct from library rejection and exit nonzero.

#include "df/quant/dequant.h"
#include "df/quant/fp4_act_quant.h"
#include "fp4_act_quant_detail.h"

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
#include <utility>
#include <vector>

namespace {

namespace q = df::quant;
namespace detail = df::quant::detail;

constexpr unsigned char kFill = 0xA5;
constexpr int kOk = 0;
constexpr int kInvalid = 1;

[[noreturn]] void die(const std::string& message) {
  std::cerr << "fp4_act_quant_exec: " << message << '\n';
  std::exit(2);
}

std::uint64_t parse_number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() || end != text.data() + text.size()) {
    die("malformed number '" + std::string(text) + "'");
  }
  return value;
}

std::size_t parse_size(std::string_view text) {
  const std::uint64_t value = parse_number(text, 10);
  if (value > std::numeric_limits<std::size_t>::max()) {
    die("size token exceeds the host width");
  }
  return static_cast<std::size_t>(value);
}

std::vector<std::string_view> split(std::string_view text, char separator) {
  std::vector<std::string_view> parts;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t end = text.find(separator, start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    if (stop > start) {
      parts.push_back(text.substr(start, stop - start));
    }
    if (end == std::string_view::npos) {
      break;
    }
    start = end + 1;
  }
  return parts;
}

std::vector<std::size_t> parse_trace_cap(std::string_view text) {
  std::vector<std::size_t> parts;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = text.find(',', start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    parts.push_back(parse_size(text.substr(start, stop - start)));
    if (end == std::string_view::npos) {
      break;
    }
    start = end + 1;
  }
  if (parts.size() != 5) {
    die("trace_cap needs five comma-separated sizes");
  }
  return parts;
}

q::Fp4QuantProfile parse_profile(std::string_view text) {
  if (text == "main_kv") return q::Fp4QuantProfile::kMainKv;
  if (text == "index_qk") return q::Fp4QuantProfile::kIndexQk;
  die("unknown profile '" + std::string(text) + "'");
}

std::size_t group_size(q::Fp4QuantProfile profile) {
  return profile == q::Fp4QuantProfile::kMainKv ? 16 : 32;
}

struct Request {
  bool trace = false;
  bool reconstruct = false;
  q::Fp4QuantProfile profile = q::Fp4QuantProfile::kMainKv;
  std::size_t k = 0;
  std::size_t packed_cap = 0;
  std::size_t scale_cap = 0;
  std::vector<std::size_t> trace_cap;
  std::size_t out_cap = 0;
  bool has_packed_cap = false;
  bool has_scale_cap = false;
  bool has_trace_cap = false;
  bool has_out_cap = false;
  std::vector<std::uint64_t> input;
};

Request parse_request(std::string_view line) {
  const std::size_t colon = line.find(':');
  if (colon == std::string_view::npos) {
    die("request lacks ':' separator");
  }
  const auto head = split(line.substr(0, colon), ' ');
  if (head.empty()) {
    die("request lacks an op");
  }
  const std::string_view op = head[0];
  Request request;
  if (op == "op=fp4_act_quant") {
    request.trace = false;
    request.reconstruct = false;
  } else if (op == "op=fp4_act_quant_trace") {
    request.trace = true;
    request.reconstruct = false;
  } else if (op == "op=fp4_act_quant_reconstruct") {
    request.trace = false;
    request.reconstruct = true;
  } else if (op == "op=fp4_act_quant_trace_reconstruct") {
    request.trace = true;
    request.reconstruct = true;
  } else {
    die("unknown op '" + std::string(op) + "'");
  }
  bool has_profile = false;
  bool has_k = false;
  for (std::size_t i = 1; i < head.size(); ++i) {
    const std::string_view field = head[i];
    if (field.starts_with("profile=")) {
      if (has_profile) die("duplicate profile");
      request.profile = parse_profile(field.substr(8));
      has_profile = true;
    } else if (field.starts_with("k=")) {
      if (has_k) die("duplicate k");
      request.k = parse_size(field.substr(2));
      has_k = true;
    } else if (field.starts_with("packed_cap=")) {
      if (request.has_packed_cap) die("duplicate packed_cap");
      request.packed_cap = parse_size(field.substr(11));
      request.has_packed_cap = true;
    } else if (field.starts_with("scale_cap=")) {
      if (request.has_scale_cap) die("duplicate scale_cap");
      request.scale_cap = parse_size(field.substr(10));
      request.has_scale_cap = true;
    } else if (field.starts_with("trace_cap=")) {
      if (!request.trace || request.has_trace_cap) die("invalid or duplicate trace_cap");
      request.trace_cap = parse_trace_cap(field.substr(10));
      request.has_trace_cap = true;
    } else if (field.starts_with("out_cap=")) {
      if (!request.reconstruct || request.has_out_cap) die("invalid or duplicate out_cap");
      request.out_cap = parse_size(field.substr(8));
      request.has_out_cap = true;
    } else {
      die("unknown field '" + std::string(field) + "'");
    }
  }
  if (!has_profile || !has_k) {
    die("request lacks profile= or k=");
  }
  const std::size_t group = group_size(request.profile);
  if (!request.has_packed_cap) request.packed_cap = request.k / 2;
  if (!request.has_scale_cap) request.scale_cap = request.k / group;
  if (request.trace && !request.has_trace_cap) {
    const std::size_t groups = request.k / group;
    request.trace_cap = {groups, groups, groups, request.k, request.k};
  }
  if (request.reconstruct && !request.has_out_cap) request.out_cap = request.k;

  const std::string_view payload = line.substr(colon + 1);
  if (payload.find(';') != std::string_view::npos) {
    die("request needs exactly one payload section");
  }
  for (const auto token : split(payload, ' ')) {
    if (token.size() > 4) {
      die("input token exceeds 16 bits");
    }
    request.input.push_back(parse_number(token, 16));
  }
  if (request.input.size() != request.k) {
    die("payload token count does not match k");
  }
  return request;
}

template <class T>
T narrow(std::uint64_t token) {
  using U = std::make_unsigned_t<T>;
  if (token > std::numeric_limits<U>::max()) {
    die("token exceeds the input element width");
  }
  return static_cast<T>(token);
}

template <class T>
void append_hex(std::string& out, std::span<const T> values) {
  for (const T value : values) {
    char buffer[2 * sizeof(T) + 1];
    std::snprintf(buffer, sizeof buffer, "%0*llx", static_cast<int>(2 * sizeof(T)),
                  static_cast<unsigned long long>(static_cast<std::make_unsigned_t<T>>(value)));
    out += ' ';
    out += buffer;
  }
}

std::string err_response(bool changed) {
  return changed ? "err invalid_argument changed=1" : "err invalid_argument changed=0";
}

template <class T>
bool changed(const std::vector<T>& before, const std::vector<T>& after) {
  return before.size() != after.size() ||
         (before.size() != 0 &&
          std::memcmp(before.data(), after.data(), before.size() * sizeof(T)) != 0);
}

std::string run(const Request& request) {
  std::vector<std::uint16_t> input;
  input.reserve(request.input.size());
  for (const auto token : request.input) input.push_back(narrow<std::uint16_t>(token));

  std::vector<std::uint8_t> packed(request.packed_cap, kFill);
  std::vector<std::uint8_t> scales(request.scale_cap, kFill);
  std::vector<std::uint32_t> amax_bits;
  std::vector<std::uint32_t> bounded_amax_bits;
  std::vector<std::uint32_t> scale_input_bits;
  std::vector<std::uint32_t> quotient_bits;
  std::vector<std::uint32_t> clamped_bits;
  if (request.trace) {
    amax_bits.assign(request.trace_cap[0], ~std::uint32_t{0});
    bounded_amax_bits.assign(request.trace_cap[1], ~std::uint32_t{0});
    scale_input_bits.assign(request.trace_cap[2], ~std::uint32_t{0});
    quotient_bits.assign(request.trace_cap[3], ~std::uint32_t{0});
    clamped_bits.assign(request.trace_cap[4], ~std::uint32_t{0});
  }
  std::vector<std::uint16_t> out(request.reconstruct ? request.out_cap : 0,
                                 static_cast<std::uint16_t>(kFill | (kFill << 8)));

  const auto input_before = input;
  const auto packed_before = packed;
  const auto scales_before = scales;
  const auto amax_before = amax_bits;
  const auto bounded_before = bounded_amax_bits;
  const auto scale_input_before = scale_input_bits;
  const auto quotient_before = quotient_bits;
  const auto clamped_before = clamped_bits;
  const auto out_before = out;

  const detail::Fp4QuantTrace trace{amax_bits, bounded_amax_bits, scale_input_bits,
                                    quotient_bits, clamped_bits};
  int outcome = kOk;
  try {
    if (request.trace) {
      detail::trace_fp4_act_quant(input, request.profile, packed, scales, trace);
    } else {
      q::fp4_act_quant(input, request.profile, packed, scales);
    }
    if (request.reconstruct) {
      const std::size_t group = group_size(request.profile);
      const std::size_t data_length = request.k / 2;
      const std::size_t scale_length = request.k / group;
      const std::span<const std::uint8_t> data(packed.data(), data_length);
      const std::span<const std::uint8_t> group_scales(scales.data(), scale_length);
      const std::size_t data_shape[]{data_length};
      const std::size_t scale_shape[]{scale_length};
      if (request.profile == q::Fp4QuantProfile::kMainKv) {
        q::dequantize_main_kv(data, data_shape, group_scales, scale_shape, out);
      } else {
        q::dequantize_index_k(data, data_shape, group_scales, scale_shape, out);
      }
    }
  } catch (const std::invalid_argument&) {
    outcome = kInvalid;
  }
  if (outcome != kOk) {
    const bool mutated = changed(input_before, input) ||
                         changed(packed_before, packed) ||
                         changed(scales_before, scales) ||
                         changed(amax_before, amax_bits) ||
                         changed(bounded_before, bounded_amax_bits) ||
                         changed(scale_input_before, scale_input_bits) ||
                         changed(quotient_before, quotient_bits) ||
                         changed(clamped_before, clamped_bits) ||
                         changed(out_before, out);
    return err_response(mutated);
  }

  std::string response = "ok ; packed=";
  append_hex(response, std::span<const std::uint8_t>(packed));
  response += " ; scales=";
  append_hex(response, std::span<const std::uint8_t>(scales));
  if (request.trace) {
    response += " ; amax_bits=";
    append_hex(response, std::span<const std::uint32_t>(amax_bits));
    response += " ; bounded_amax_bits=";
    append_hex(response, std::span<const std::uint32_t>(bounded_amax_bits));
    response += " ; scale_input_bits=";
    append_hex(response, std::span<const std::uint32_t>(scale_input_bits));
    response += " ; quotient_bits=";
    append_hex(response, std::span<const std::uint32_t>(quotient_bits));
    response += " ; clamped_bits=";
    append_hex(response, std::span<const std::uint32_t>(clamped_bits));
  }
  if (request.reconstruct) {
    response += " ; out=";
    append_hex(response, std::span<const std::uint16_t>(out));
  }
  response += " ; input=";
  response += changed(input_before, input) ? "changed" : "unchanged";
  return response;
}

std::string corrupt(std::string response) {
  if (response.starts_with("ok ")) {
    const std::size_t first = response.find("packed= ");
    if (first == std::string::npos || first + 8 >= response.size()) {
      die("missing output for corruption");
    }
    char& digit = response[first + 8];
    digit = digit == '0' ? '1' : '0';
  }
  return response;
}

}  // namespace

int main(int argc, char** argv) {
  std::string fault = "none";
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg.starts_with("--fault=")) {
      fault = arg.substr(8);
    } else {
      die("unknown argument '" + std::string(arg) + "'");
    }
  }
  if (fault != "none" && fault != "crash" && fault != "exit" && fault != "garbage" &&
      fault != "mismatch" && fault != "drop") {
    die("unknown --fault value '" + fault + "'");
  }

  std::ios::sync_with_stdio(false);
  std::string line;
  std::size_t served = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty()) {
      continue;
    }
    if (fault == "crash") std::abort();
    const Request request = parse_request(line);
    std::string response = run(request);
    if (served == 0 && fault == "garbage") response = "zzz";
    if (fault == "mismatch") response = corrupt(std::move(response));
    if (!(fault == "drop" && std::cin.peek() == EOF)) {
      std::cout << response << '\n';
    }
    if (fault == "exit") {
      std::cout.flush();
      std::exit(3);
    }
    ++served;
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
