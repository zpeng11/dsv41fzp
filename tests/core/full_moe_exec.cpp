// P0032 test executor for the production single-token full-MoE scalar.
//
// This is not a production protocol.  It drives the public entry and the private
// same-core observation entry with test-owned, exactly sized storage and reports the
// declared observation spans and workspace outputs.
//
//   op field=value ... : section ; section ; ...
//
// Head numbers are decimal, payload tokens hexadecimal.  For `full_moe` the
// sections are the four common ones (input, gate weights, bias, vision bias),
// then per routed expert (descriptor, packed, scales) three times, then the same
// three descriptors and payload pairs for the shared expert.

#include "df/core/full_moe.h"
#include "full_moe_detail.h"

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
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace core = df::core;

constexpr std::size_t kGroup = 32;
constexpr unsigned kStatusMask = 0x3Fu;

[[noreturn]] void die(const std::string& message) {
  std::cerr << "full_moe_exec: " << message << '\n';
  std::exit(2);
}

std::string_view trim(std::string_view text) {
  while (!text.empty() && text.front() == ' ') text.remove_prefix(1);
  while (!text.empty() && text.back() == ' ') text.remove_suffix(1);
  return text;
}

std::vector<std::string_view> split(std::string_view text, char separator,
                                    bool keep_empty = false) {
  std::vector<std::string_view> result;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = text.find(separator, start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    const auto item = trim(text.substr(start, stop - start));
    if (keep_empty || !item.empty()) result.push_back(item);
    if (end == std::string_view::npos) return result;
    start = end + 1;
  }
}

std::uint64_t number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() || end != text.data() + text.size()) {
    die("malformed number '" + std::string(text) + "'");
  }
  return value;
}

std::vector<std::uint64_t> tokens(std::string_view text) {
  std::vector<std::uint64_t> result;
  for (const auto item : split(text, ' ')) result.push_back(number(item, 16));
  return result;
}

template <class T>
T narrow(std::uint64_t value) {
  if (value > std::numeric_limits<std::make_unsigned_t<T>>::max()) die("token exceeds width");
  return static_cast<T>(value);
}

template <class T>
std::vector<T> narrow_all(const std::vector<std::uint64_t>& section) {
  std::vector<T> result(section.size());
  for (std::size_t i = 0; i < section.size(); ++i) result[i] = narrow<T>(section[i]);
  return result;
}

struct Request {
  std::string op;
  std::size_t n = 0, k = 0, h = 0;
  bool has_n = false, has_k = false, has_h = false;
  bool image = false, has_image = false;
  bool vl = false, has_vl = false;
  bool trace = false, has_trace = false;
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse(std::string_view line) {
  const std::size_t colon = line.find(':');
  if (colon == std::string_view::npos) die("request lacks ':'");
  const auto head = split(line.substr(0, colon), ' ');
  if (head.empty()) die("request lacks op");
  Request request;
  request.op = std::string(head.front());
  const auto assign_bool = [&](std::string_view value, bool& target, bool& present) {
    if (present || (value != "0" && value != "1")) die("invalid or duplicate boolean field");
    target = value == "1";
    present = true;
  };
  const auto assign_count = [&](std::string_view value, std::size_t& target, bool& present) {
    if (present) die("duplicate count field");
    target = number(value, 10);
    present = true;
  };
  for (std::size_t i = 1; i < head.size(); ++i) {
    const auto field = head[i];
    if (field.starts_with("n=")) assign_count(field.substr(2), request.n, request.has_n);
    else if (field.starts_with("h=")) assign_count(field.substr(2), request.h, request.has_h);
    else if (field.starts_with("k=")) assign_count(field.substr(2), request.k, request.has_k);
    else if (field.starts_with("image=")) assign_bool(field.substr(6), request.image, request.has_image);
    else if (field.starts_with("vl=")) assign_bool(field.substr(3), request.vl, request.has_vl);
    else if (field.starts_with("trace=")) assign_bool(field.substr(6), request.trace, request.has_trace);
    else die("unknown field '" + std::string(field) + "'");
  }
  for (const auto section : split(line.substr(colon + 1), ';', true)) {
    request.sections.push_back(tokens(section));
  }
  return request;
}

void append_hex(std::string& output, std::uint32_t value, std::size_t width) {
  char buffer[9];
  std::snprintf(buffer, sizeof buffer, width == 4 ? "%08x" : width == 2 ? "%04x" : "%02x",
                static_cast<unsigned>(value));
  if (output.back() != '=') output += ' ';
  output += buffer;
}

template <class Range>
void segment(std::string& output, std::string_view name, const Range& values, std::size_t width) {
  output += " ; ";
  output += name;
  output += '=';
  for (const auto value : values) append_hex(output, static_cast<std::uint32_t>(value), width);
}

struct Outcome {
  enum Kind { ok, invalid, overflow, runtime } kind = ok;
};

template <class Function>
Outcome guarded(Function function) {
  const unsigned before = _mm_getcsr();
  Outcome result;
  try {
    function();
  } catch (const std::overflow_error&) {
    result.kind = Outcome::overflow;
  } catch (const std::invalid_argument&) {
    result.kind = Outcome::invalid;
  } catch (const std::runtime_error&) {
    result.kind = Outcome::runtime;
  }
  if (_mm_getcsr() != before) die("production call changed MXCSR");
  return result;
}

std::string error_response(Outcome outcome) {
  std::string result = "err kind=";
  result += outcome.kind == Outcome::invalid ? "invalid_argument" :
            outcome.kind == Outcome::overflow ? "overflow_error" : "runtime_error";
  return result;
}

struct MatrixStorage {
  std::size_t n = 0, k = 0;
  std::vector<std::uint8_t> payload;
  std::vector<std::uint8_t> scales;
};

std::string run_full_moe(const Request& request) {
  if (!request.has_n || !request.has_k || !request.has_h || !request.has_image ||
      !request.has_vl || !request.has_trace)
    die("full_moe requires n,k,h,image,vl,trace");
  if (request.sections.size() < 13 || (request.sections.size() - 13) % 9 != 0)
    die("full_moe needs four common, nine shared and nine sections per expert");
  if (!request.vl && !request.sections[3].empty())
    die("absent vision bias requires an empty fourth section");
  const std::size_t expert_count = (request.sections.size() - 13) / 9;
  const std::size_t d = request.k;
  const std::size_t h = request.h;
  const std::size_t n = request.n;

  const auto input = narrow_all<std::uint16_t>(request.sections[0]);
  const auto gate = narrow_all<std::uint16_t>(request.sections[1]);
  const auto bias = narrow_all<std::uint32_t>(request.sections[2]);
  const auto vision = narrow_all<std::uint32_t>(request.sections[3]);

  std::size_t section = 4;
  const auto read_matrix = [&](MatrixStorage& matrix) {
    const auto& descriptor = request.sections[section++];
    if (descriptor.size() != 2) die("each matrix descriptor needs n and k");
    matrix.n = narrow<std::size_t>(descriptor[0]);
    matrix.k = narrow<std::size_t>(descriptor[1]);
    matrix.payload = narrow_all<std::uint8_t>(request.sections[section++]);
    matrix.scales = narrow_all<std::uint8_t>(request.sections[section++]);
  };
  std::vector<std::array<MatrixStorage, 3>> expert_storage(expert_count);
  for (auto& expert : expert_storage) for (auto& matrix : expert) read_matrix(matrix);
  std::array<MatrixStorage, 3> shared_storage;
  for (auto& matrix : shared_storage) read_matrix(matrix);

  std::vector<core::RoutedExpert> experts;
  for (const auto& expert : expert_storage) {
    const auto view = [](const MatrixStorage& m) {
      return df::quant::ExpertMatrix{m.n, m.k, m.payload, m.scales};
    };
    experts.push_back({view(expert[0]), view(expert[1]), view(expert[2])});
  }
  std::array<df::quant::SharedExpertMatrix, 3> shared{};
  for (std::size_t m = 0; m < 3; ++m) {
    shared[m] = {shared_storage[m].n, shared_storage[m].k, shared_storage[m].payload,
                 shared_storage[m].scales};
  }

  std::array<std::vector<std::uint32_t>, 5> router;
  for (auto& stage : router) stage.assign(n, 0);
  struct ExpertBuffers {
    std::vector<std::uint8_t> input_codes, input_scales;
    std::vector<std::uint16_t> gate, up, hidden;
    std::vector<std::uint8_t> hidden_codes, hidden_scales;
  };
  const auto make_buffers = [&] {
    return ExpertBuffers{std::vector<std::uint8_t>(d), std::vector<std::uint8_t>(d / kGroup),
                         std::vector<std::uint16_t>(h), std::vector<std::uint16_t>(h),
                         std::vector<std::uint16_t>(h), std::vector<std::uint8_t>(h),
                         std::vector<std::uint8_t>(h / kGroup)};
  };
  ExpertBuffers routed_buffers = make_buffers();
  ExpertBuffers shared_buffers = make_buffers();
  std::vector<std::uint16_t> expert_output(d);
  std::vector<std::uint32_t> accumulator(d);
  std::vector<std::uint32_t> routed_bits(d);
  std::vector<std::uint16_t> shared_output(d);
  std::vector<std::uint32_t> merged(d);
  std::vector<std::uint16_t> out(d);
  std::vector<std::uint32_t> trace_routed(request.trace ? d : 0);
  std::vector<std::uint16_t> trace_shared(request.trace ? d : 0);
  std::vector<std::uint32_t> trace_merged(request.trace ? d : 0);

  const core::GateMatrix matrix{n, d, gate};
  const core::RouterWorkspace router_work{router[0], router[1], router[2], router[3], router[4]};
  const df::quant::ExpertWorkspace expert_work{
      routed_buffers.input_codes, routed_buffers.input_scales, routed_buffers.gate,
      routed_buffers.up, routed_buffers.hidden, routed_buffers.hidden_codes,
      routed_buffers.hidden_scales};
  const core::RoutedWorkspace routed_work{router_work, expert_work, expert_output, accumulator};
  const df::quant::SharedExpertWorkspace shared_work{
      shared_buffers.input_codes, shared_buffers.input_scales, shared_buffers.gate,
      shared_buffers.up, shared_buffers.hidden, shared_buffers.hidden_codes,
      shared_buffers.hidden_scales};
  const core::FullMoEWorkspace work{routed_work, shared_work, routed_bits, shared_output, merged};
  std::optional<std::span<const std::uint32_t>> bias_vl;
  if (request.vl) bias_vl = std::span<const std::uint32_t>(vision);
  const core::detail::FullMoETrace trace{trace_routed, trace_shared, trace_merged};

  const Outcome outcome = guarded([&] {
    if (request.trace) {
      core::detail::trace_full_moe(input, matrix, bias, experts, shared[0], shared[1], shared[2],
                                   work, out, trace, request.image, bias_vl);
    } else {
      core::full_moe(input, matrix, bias, experts, shared[0], shared[1], shared[2], work, out,
                     request.image, bias_vl);
    }
  });
  if (outcome.kind != Outcome::ok) return error_response(outcome);

  std::string response = "ok";
  segment(response, "routed_bits", routed_bits, 4);
  segment(response, "shared_output", shared_output, 2);
  segment(response, "merged", merged, 4);
  segment(response, "out", out, 2);
  if (request.trace) {
    segment(response, "trace_routed", trace_routed, 4);
    segment(response, "trace_shared", trace_shared, 2);
    segment(response, "trace_merged", trace_merged, 4);
  }
  return response;
}

// Directed special-value evidence through the private join node.
std::string run_merge(const Request& request) {
  if (request.sections.size() != 2 || request.sections[0].size() != request.sections[1].size())
    die("full_moe_merge requires two payload sections of equal length");
  const std::vector<std::uint32_t> routed_bits = narrow_all<std::uint32_t>(request.sections[0]);
  const std::vector<std::uint16_t> shared_bf16 = narrow_all<std::uint16_t>(request.sections[1]);
  std::vector<std::uint32_t> merged(routed_bits.size());
  std::vector<std::uint16_t> out(routed_bits.size());
  const Outcome outcome = guarded([&] {
    core::detail::merge_full_moe(routed_bits, shared_bf16, merged, out);
  });
  if (outcome.kind != Outcome::ok) return error_response(outcome);
  std::string response = "ok";
  segment(response, "merged", merged, 4);
  segment(response, "out", out, 2);
  return response;
}

std::string dispatch(const Request& request) {
  if (request.op == "full_moe") return run_full_moe(request);
  if (request.op == "full_moe_merge") return run_merge(request);
  if (request.op == "mxcsr") {
    if (request.sections.size() != 1 || !request.sections[0].empty())
      die("probe takes no payload");
    std::string response = "ok";
    segment(response, "value", std::array<std::uint32_t, 1>{_mm_getcsr()}, 4);
    return response;
  }
  die("unknown op '" + request.op + "'");
}

constexpr unsigned kRoundingMask = 0x6000u;
constexpr unsigned kFtz = 0x8000u;
constexpr unsigned kDaz = 0x40u;
constexpr unsigned kOverflowMask = 0x400u;

unsigned mxcsr_for(std::string_view name) {
  unsigned value = (_mm_getcsr() & ~(kRoundingMask | kFtz | kDaz | kStatusMask)) | 0x1F80u;
  if (name == "default") return value;
  if (name == "up") return value | 0x4000u;
  if (name == "down") return value | 0x2000u;
  if (name == "zero") return value | 0x6000u;
  if (name == "ftz") return value | kFtz;
  if (name == "daz") return value | kDaz;
  if (name == "ftz_daz") return value | kFtz | kDaz;
  if (name == "overflow_unmasked") return value & ~kOverflowMask;
  die("unknown MXCSR environment");
}

}  // namespace

int main(int argc, char** argv) {
  std::string mxcsr = "default";
  unsigned status = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument = argv[i];
    if (argument.starts_with("--mxcsr=")) mxcsr = argument.substr(8);
    else if (argument.starts_with("--status=")) {
      const auto value = number(argument.substr(9), 16);
      if (value & ~kStatusMask) die("status exceeds MXCSR flags");
      status = static_cast<unsigned>(value);
    } else die("unknown argument");
  }
  const unsigned initial = mxcsr_for(mxcsr) | status;
  _mm_setcsr(initial);

  std::ios::sync_with_stdio(false);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::cout << dispatch(parse(line)) << '\n';
  }
  std::cout.flush();
  if (_mm_getcsr() != initial) die("MXCSR changed while serving requests");
  return std::cout ? 0 : 2;
}
