// P0036 mHC/RMSNorm production scalar test executor.  Test protocol, not production.
//
// One request per stdin line, one response line each.  Requests are
//   <op> [key=value ...] : <section> ; <section> ; ...
// and every payload token is lowercase hexadecimal without 0x: FP32 tokens are 8
// digits, BF16 tokens 4 digits.  Ordinary and trace entry points share one payload
// layout; the trace form additionally returns every contracted stage using the
// field names of tests/core/mhc_expected.py (so the Python side can compare stage
// by stage without renaming).  Observation spans are written back flat: the
// Sinkhorn iteration matrices are iteration-major and row-major.
//
//   rms_norm(x ; weight)                     trace_rms_norm(x ; weight)
//   hc_mixes dim=D (residual ; fn ; scale ; base)
//   trace_hc_mixes dim=D [cert=N] (residual ; fn ; scale ; base)
//   hc_split_sinkhorn(mixes ; scale ; base)
//   trace_hc_split_sinkhorn [cert=N] (mixes ; scale ; base)
//   hc_pre(residual ; pre)                   trace_hc_pre(residual ; pre)
//   hc_post(x ; residual ; post ; comb)      trace_hc_post(x ; residual ; post ; comb)
//
// Private nonlinear certification probes take one FP32 token:
//   mhc_rsqrt(t)  mhc_exp(t [,precision=N])  mhc_sigmoid(t [,precision=N])
//   mhc_exp_bounds(t [,precision=N])  mhc_sigmoid_bounds(t [,precision=N])
// A reduced precision exercises budget exhaustion through the production core; the
// bounds probes expose the certified outward interval instead of a single code.
//
// Success is "ok" plus " ; name=..." segments; a numeric rejection is
// "err kind=invalid_argument|overflow_error|runtime_error".  An unknown op or key,
// a wrong arity, or a malformed token exits non-zero.  --mxcsr=<mode> and
// --status=<hex flags> set the floating-point environment for every request; a
// request that leaves MXCSR changed exits non-zero.

#include <xmmintrin.h>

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
#include <vector>

#include "df/core/mhc.h"
#include "mhc_detail.h"

namespace {

namespace core = df::core;
namespace detail = df::core::detail;

constexpr std::size_t kCopies = core::kMhcCopies;
constexpr std::size_t kRows = core::kMhcMixCount;
constexpr std::size_t kRounds = core::kMhcIterations - 1;
constexpr unsigned kDefaultPrecision = 12288;

[[noreturn]] void die(const std::string& message) {
  std::cerr << "mhc_exec: " << message << '\n';
  std::exit(2);
}

std::string_view trim(std::string_view text) {
  while (!text.empty() && text.front() == ' ') text.remove_prefix(1);
  while (!text.empty() && text.back() == ' ') text.remove_suffix(1);
  return text;
}

std::vector<std::string_view> split(std::string_view text, char separator) {
  std::vector<std::string_view> result;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = text.find(separator, start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    const auto item = trim(text.substr(start, stop - start));
    if (!item.empty()) result.push_back(item);
    if (end == std::string_view::npos) return result;
    start = end + 1;
  }
}

std::vector<std::string_view> split_tail(std::string_view text) {
  std::vector<std::string_view> result;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = text.find(';', start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    result.push_back(trim(text.substr(start, stop - start)));
    if (end == std::string_view::npos) return result;
    start = end + 1;
  }
}

std::uint64_t number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() || end != text.data() + text.size())
    die("malformed number '" + std::string(text) + "'");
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

struct Request {
  std::string op;
  std::size_t dim = 0;
  bool has_dim = false;
  unsigned precision = kDefaultPrecision;
  bool has_precision = false;
  unsigned cert = kDefaultPrecision;
  bool has_cert = false;
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse(std::string_view line) {
  const std::size_t colon = line.find(':');
  if (colon == std::string_view::npos) die("request lacks ':'");
  const auto head = split(line.substr(0, colon), ' ');
  if (head.empty()) die("request lacks op");
  Request request;
  request.op = std::string(head.front());
  for (std::size_t i = 1; i < head.size(); ++i) {
    const auto field = head[i];
    if (field.starts_with("dim=")) {
      if (request.has_dim) die("duplicate dim");
      request.dim = number(field.substr(4), 10);
      request.has_dim = true;
    } else if (field.starts_with("precision=")) {
      if (request.has_precision) die("duplicate precision");
      const auto value = number(field.substr(10), 10);
      if (value > std::numeric_limits<unsigned>::max()) die("precision exceeds unsigned");
      request.precision = static_cast<unsigned>(value);
      request.has_precision = true;
    } else if (field.starts_with("cert=")) {
      if (request.has_cert) die("duplicate cert");
      const auto value = number(field.substr(5), 10);
      if (value > std::numeric_limits<unsigned>::max()) die("cert exceeds unsigned");
      request.cert = static_cast<unsigned>(value);
      request.has_cert = true;
    } else {
      die("unknown field '" + std::string(field) + "'");
    }
  }
  for (const auto section : split_tail(line.substr(colon + 1)))
    request.sections.push_back(tokens(section));
  return request;
}

void segment32(std::string& output, std::string_view name, std::span<const std::uint32_t> values) {
  output += " ; "; output += name; output += '=';
  bool first = true;
  for (const auto value : values) {
    if (!first) output += ' ';
    first = false;
    char buffer[9];
    std::snprintf(buffer, sizeof buffer, "%08x", static_cast<unsigned>(value));
    output += buffer;
  }
}

void segment16(std::string& output, std::string_view name, std::span<const std::uint16_t> values) {
  output += " ; "; output += name; output += '=';
  bool first = true;
  for (const auto value : values) {
    if (!first) output += ' ';
    first = false;
    char buffer[5];
    std::snprintf(buffer, sizeof buffer, "%04x", static_cast<unsigned>(value));
    output += buffer;
  }
}

template <class Range>
void segment16r(std::string& output, std::string_view name, const Range& values) {
  segment16(output, name, std::span<const std::uint16_t>(values));
}

template <class Range>
void segment32r(std::string& output, std::string_view name, const Range& values) {
  segment32(output, name, std::span<const std::uint32_t>(values));
}

void scalar32(std::string& output, std::string_view name, std::uint32_t value) {
  const std::array<std::uint32_t, 1> one{value};
  segment32(output, name, one);
}

enum class Kind { ok, invalid, overflow, runtime };

template <class Function>
Kind guarded(Function function) {
  try {
    function();
  } catch (const std::overflow_error&) {
    return Kind::overflow;
  } catch (const std::invalid_argument&) {
    return Kind::invalid;
  } catch (const std::runtime_error&) {
    return Kind::runtime;
  }
  return Kind::ok;
}

std::string error_response(Kind kind) {
  std::string result = "err kind=";
  result += kind == Kind::invalid ? "invalid_argument" :
            kind == Kind::overflow ? "overflow_error" : "runtime_error";
  return result;
}

std::vector<std::uint16_t> bits16(const std::vector<std::uint64_t>& tokens) {
  std::vector<std::uint16_t> result;
  result.reserve(tokens.size());
  for (const auto token : tokens) result.push_back(narrow<std::uint16_t>(token));
  return result;
}

std::vector<std::uint32_t> bits32(const std::vector<std::uint64_t>& tokens) {
  std::vector<std::uint32_t> result;
  result.reserve(tokens.size());
  for (const auto token : tokens) result.push_back(narrow<std::uint32_t>(token));
  return result;
}

void require_sections(const Request& request, std::size_t count, std::string_view op) {
  if (request.sections.size() != count)
    die(std::string(op) + " requires " + std::to_string(count) + " payload sections");
}

std::string run_rms_norm(const Request& request, bool traced) {
  require_sections(request, 2, request.op);
  const auto x = bits16(request.sections[0]);
  const auto weight = bits16(request.sections[1]);
  if (x.empty() || x.size() != weight.size()) die("rms_norm operands must be equal nonzero");
  const std::size_t dim = x.size();
  std::vector<std::uint16_t> out(dim);
  std::vector<std::uint32_t> normalized(dim), weighted(dim);
  const core::RmsNormWorkspace work{normalized, weighted};
  std::string response = "ok";
  if (!traced) {
    const Kind kind = guarded([&] { core::rms_norm(x, weight, work, out); });
    if (kind != Kind::ok) return error_response(kind);
  } else {
    std::vector<std::uint32_t> mean(1), denominator(1), inverse(1);
    std::vector<std::uint32_t> trace_normalized(dim), trace_weighted(dim);
    const detail::RmsNormTrace trace{mean, denominator, inverse, trace_normalized, trace_weighted};
    const Kind kind = guarded([&] { detail::trace_rms_norm(x, weight, work, out, trace); });
    if (kind != Kind::ok) return error_response(kind);
    scalar32(response, "mean_bits", trace.mean_bits[0]);
    scalar32(response, "denominator_bits", trace.denominator_bits[0]);
    scalar32(response, "inverse_bits", trace.inverse_bits[0]);
    segment32(response, "normalized_bits", trace.normalized_bits);
    segment32(response, "weighted_bits", trace.weighted_bits);
  }
  segment16r(response, "output", out);
  return response;
}

void emit_split(std::string& response, const detail::SplitSinkhornTrace& trace) {
  segment32(response, "pre_logits_bits", trace.pre_logits_bits);
  segment32(response, "pre_sigmoid_bits", trace.pre_sigmoid_bits);
  segment32(response, "post_logits_bits", trace.post_logits_bits);
  segment32(response, "post_sigmoid_bits", trace.post_sigmoid_bits);
  segment32(response, "comb_logits_bits", trace.comb_logits_bits);
  segment32(response, "row_max_bits", trace.row_max_bits);
  segment32(response, "shifted_bits", trace.shifted_bits);
  segment32(response, "exp_bits", trace.exp_bits);
  segment32(response, "initial_row_denominators_bits", trace.initial_row_denominators_bits);
  segment32(response, "softmax_bits", trace.softmax_bits);
  segment32(response, "initial_column_denominators_bits", trace.initial_column_denominators_bits);
  segment32(response, "initial_comb_bits", trace.initial_comb_bits);
  segment32(response, "iteration_row_denominators_bits", trace.iteration_row_denominators_bits);
  segment32(response, "iteration_row_comb_bits", trace.iteration_row_comb_bits);
  segment32(response, "iteration_column_denominators_bits", trace.iteration_column_denominators_bits);
  segment32(response, "iteration_column_comb_bits", trace.iteration_column_comb_bits);
}

void emit_mixes(std::string& response, const core::HcMixes& mixes) {
  segment32r(response, "pre", mixes.pre_bits);
  segment32r(response, "post", mixes.post_bits);
  segment32r(response, "comb", mixes.comb_bits);
}

std::string run_hc_mixes(const Request& request, bool traced) {
  require_sections(request, 4, request.op);
  if (!request.has_dim || request.dim == 0) die("hc_mixes requires a positive dim");
  const std::size_t dim = request.dim;
  const auto residual = bits16(request.sections[0]);
  const auto fn = bits32(request.sections[1]);
  const auto scale = bits32(request.sections[2]);
  const auto base = bits32(request.sections[3]);
  if (residual.size() != kCopies * dim) die("hc_mixes residual must be H*D");
  if (fn.size() != kRows * kCopies * dim) die("hc_mixes fn must be (2+H)*H*H*D");
  if (scale.size() != 3) die("hc_mixes scale must be length 3");
  if (base.size() != kRows) die("hc_mixes base must be (2+H)*H");
  const core::HcParams params{dim, fn, scale, base};
  core::HcMixes mixes{};
  std::string response = "ok";
  if (!traced) {
    const Kind kind = guarded([&] { mixes = core::hc_mixes(residual, params); });
    if (kind != Kind::ok) return error_response(kind);
    emit_mixes(response, mixes);
    return response;
  }
  std::vector<std::uint32_t> mean(1), denominator(1), inverse(1);
  std::vector<std::uint32_t> linear(kRows), mixes_bits(kRows);
  std::vector<std::uint32_t> pre_logits(kCopies), pre_sigmoid(kCopies);
  std::vector<std::uint32_t> post_logits(kCopies), post_sigmoid(kCopies);
  std::vector<std::uint32_t> comb_logits(kCopies * kCopies), row_max(kCopies);
  std::vector<std::uint32_t> shifted(kCopies * kCopies), exp_bits(kCopies * kCopies);
  std::vector<std::uint32_t> initial_row(kCopies), softmax(kCopies * kCopies);
  std::vector<std::uint32_t> initial_column(kCopies), initial_comb(kCopies * kCopies);
  std::vector<std::uint32_t> iter_row_den(kRounds * kCopies);
  std::vector<std::uint32_t> iter_row_comb(kRounds * kCopies * kCopies);
  std::vector<std::uint32_t> iter_column_den(kRounds * kCopies);
  std::vector<std::uint32_t> iter_column_comb(kRounds * kCopies * kCopies);
  detail::SplitSinkhornTrace split{pre_logits, pre_sigmoid, post_logits, post_sigmoid,
                                   comb_logits, row_max, shifted, exp_bits, initial_row, softmax,
                                   initial_column, initial_comb, iter_row_den, iter_row_comb,
                                   iter_column_den, iter_column_comb};
  const detail::HcMixesTrace trace{mean, denominator, inverse, linear, mixes_bits, split};
  const Kind kind = guarded([&] {
    mixes = detail::trace_hc_mixes(residual, params, trace, request.cert);
  });
  if (kind != Kind::ok) return error_response(kind);
  emit_mixes(response, mixes);
  scalar32(response, "mean_bits", trace.mean_bits[0]);
  scalar32(response, "denominator_bits", trace.denominator_bits[0]);
  scalar32(response, "inverse_bits", trace.inverse_bits[0]);
  segment32(response, "linear_bits", trace.linear_bits);
  segment32(response, "mixes_bits", trace.mixes_bits);
  emit_split(response, trace.split);
  return response;
}

std::string run_hc_split_sinkhorn(const Request& request, bool traced) {
  require_sections(request, 3, request.op);
  const auto mixes_bits = bits32(request.sections[0]);
  const auto scale = bits32(request.sections[1]);
  const auto base = bits32(request.sections[2]);
  if (mixes_bits.size() != kRows) die("hc_split_sinkhorn mixes must be (2+H)*H");
  if (scale.size() != 3) die("hc_split_sinkhorn scale must be length 3");
  if (base.size() != kRows) die("hc_split_sinkhorn base must be (2+H)*H");
  core::HcMixes mixes{};
  std::string response = "ok";
  if (!traced) {
    const Kind kind =
        guarded([&] { mixes = core::hc_split_sinkhorn(mixes_bits, scale, base); });
    if (kind != Kind::ok) return error_response(kind);
    emit_mixes(response, mixes);
    return response;
  }
  std::vector<std::uint32_t> pre_logits(kCopies), pre_sigmoid(kCopies);
  std::vector<std::uint32_t> post_logits(kCopies), post_sigmoid(kCopies);
  std::vector<std::uint32_t> comb_logits(kCopies * kCopies), row_max(kCopies);
  std::vector<std::uint32_t> shifted(kCopies * kCopies), exp_bits(kCopies * kCopies);
  std::vector<std::uint32_t> initial_row(kCopies), softmax(kCopies * kCopies);
  std::vector<std::uint32_t> initial_column(kCopies), initial_comb(kCopies * kCopies);
  std::vector<std::uint32_t> iter_row_den(kRounds * kCopies);
  std::vector<std::uint32_t> iter_row_comb(kRounds * kCopies * kCopies);
  std::vector<std::uint32_t> iter_column_den(kRounds * kCopies);
  std::vector<std::uint32_t> iter_column_comb(kRounds * kCopies * kCopies);
  detail::SplitSinkhornTrace trace{pre_logits, pre_sigmoid, post_logits, post_sigmoid,
                                   comb_logits, row_max, shifted, exp_bits, initial_row, softmax,
                                   initial_column, initial_comb, iter_row_den, iter_row_comb,
                                   iter_column_den, iter_column_comb};
  const Kind kind = guarded([&] {
    mixes = detail::trace_hc_split_sinkhorn(mixes_bits, scale, base, trace, request.cert);
  });
  if (kind != Kind::ok) return error_response(kind);
  emit_mixes(response, mixes);
  emit_split(response, trace);
  return response;
}

std::string run_hc_pre(const Request& request, bool traced) {
  require_sections(request, 2, request.op);
  const auto residual = bits16(request.sections[0]);
  const auto pre = bits32(request.sections[1]);
  if (residual.empty() || residual.size() % kCopies) die("hc_pre residual must be a positive H*D");
  const std::size_t dim = residual.size() / kCopies;
  if (pre.size() != kCopies) die("hc_pre pre must be length H");
  std::vector<std::uint16_t> out(dim);
  std::vector<std::uint32_t> collapsed(dim);
  const core::HcPreWorkspace work{collapsed};
  std::string response = "ok";
  if (!traced) {
    const Kind kind = guarded([&] { core::hc_pre(residual, pre, work, out); });
    if (kind != Kind::ok) return error_response(kind);
  } else {
    std::vector<std::uint32_t> trace_collapsed(dim);
    const detail::HcPreTrace trace{trace_collapsed};
    const Kind kind = guarded([&] { detail::trace_hc_pre(residual, pre, work, out, trace); });
    if (kind != Kind::ok) return error_response(kind);
    segment32(response, "collapsed_bits", trace.collapsed_bits);
  }
  segment16r(response, "output", out);
  return response;
}

std::string run_hc_post(const Request& request, bool traced) {
  require_sections(request, 4, request.op);
  const auto x = bits16(request.sections[0]);
  const auto residual = bits16(request.sections[1]);
  const auto post = bits32(request.sections[2]);
  const auto comb = bits32(request.sections[3]);
  if (x.empty()) die("hc_post x must be a positive D");
  const std::size_t dim = x.size();
  if (residual.size() != kCopies * dim) die("hc_post residual must be H*D");
  if (post.size() != kCopies) die("hc_post post must be length H");
  if (comb.size() != kCopies * kCopies) die("hc_post comb must be H*H");
  std::vector<std::uint16_t> out(kCopies * dim);
  std::vector<std::uint32_t> expanded(kCopies * dim), mixed(kCopies * dim);
  std::vector<std::uint32_t> merged(kCopies * dim);
  const core::HcPostWorkspace work{expanded, mixed, merged};
  std::string response = "ok";
  if (!traced) {
    const Kind kind = guarded([&] { core::hc_post(x, residual, post, comb, work, out); });
    if (kind != Kind::ok) return error_response(kind);
  } else {
    std::vector<std::uint32_t> trace_expanded(kCopies * dim), trace_mixed(kCopies * dim);
    std::vector<std::uint32_t> trace_merged(kCopies * dim);
    const detail::HcPostTrace trace{trace_expanded, trace_mixed, trace_merged};
    const Kind kind =
        guarded([&] { detail::trace_hc_post(x, residual, post, comb, work, out, trace); });
    if (kind != Kind::ok) return error_response(kind);
    segment32(response, "expanded_bits", trace.expanded_bits);
    segment32(response, "mixed_bits", trace.mixed_bits);
    segment32(response, "merged_bits", trace.merged_bits);
  }
  segment16r(response, "output", out);
  return response;
}

std::string run_nonlinear(const Request& request) {
  require_sections(request, 1, request.op);
  if (request.sections[0].size() != 1) die("nonlinear probe takes one FP32 token");
  const std::uint32_t argument = narrow<std::uint32_t>(request.sections[0][0]);
  std::uint32_t value = 0;
  detail::MhcBounds bounds{};
  Kind kind;
  std::string response = "ok";
  if (request.op == "mhc_rsqrt") {
    kind = guarded([&] { value = detail::mhc_rsqrt(argument); });
    if (kind != Kind::ok) return error_response(kind);
    scalar32(response, "value", value);
  } else if (request.op == "mhc_exp") {
    kind = guarded([&] { value = detail::mhc_exp(argument, request.precision); });
    if (kind != Kind::ok) return error_response(kind);
    scalar32(response, "value", value);
  } else if (request.op == "mhc_sigmoid") {
    kind = guarded([&] { value = detail::mhc_sigmoid(argument, request.precision); });
    if (kind != Kind::ok) return error_response(kind);
    scalar32(response, "value", value);
  } else if (request.op == "mhc_exp_bounds") {
    kind = guarded([&] { bounds = detail::mhc_exp_bounds(argument, request.precision); });
    if (kind != Kind::ok) return error_response(kind);
    scalar32(response, "lower", bounds.lower_bits);
    scalar32(response, "upper", bounds.upper_bits);
  } else {
    kind = guarded([&] { bounds = detail::mhc_sigmoid_bounds(argument, request.precision); });
    if (kind != Kind::ok) return error_response(kind);
    scalar32(response, "lower", bounds.lower_bits);
    scalar32(response, "upper", bounds.upper_bits);
  }
  return response;
}

std::string dispatch(const Request& request) {
  if (request.op == "rms_norm") return run_rms_norm(request, false);
  if (request.op == "trace_rms_norm") return run_rms_norm(request, true);
  if (request.op == "hc_mixes") return run_hc_mixes(request, false);
  if (request.op == "trace_hc_mixes") return run_hc_mixes(request, true);
  if (request.op == "hc_split_sinkhorn") return run_hc_split_sinkhorn(request, false);
  if (request.op == "trace_hc_split_sinkhorn") return run_hc_split_sinkhorn(request, true);
  if (request.op == "hc_pre") return run_hc_pre(request, false);
  if (request.op == "trace_hc_pre") return run_hc_pre(request, true);
  if (request.op == "hc_post") return run_hc_post(request, false);
  if (request.op == "trace_hc_post") return run_hc_post(request, true);
  if (request.op == "mhc_rsqrt" || request.op == "mhc_exp" || request.op == "mhc_sigmoid" ||
      request.op == "mhc_exp_bounds" || request.op == "mhc_sigmoid_bounds")
    return run_nonlinear(request);
  die("unknown op '" + request.op + "'");
}

unsigned csr(std::string_view name) {
  const unsigned value = (_mm_getcsr() & ~0xE07Fu) | 0x1F80u;
  if (name == "default") return value;
  if (name == "up") return value | 0x4000u;
  if (name == "down") return value | 0x2000u;
  if (name == "zero") return value | 0x6000u;
  if (name == "ftz") return value | 0x8000u;
  if (name == "daz") return value | 0x0040u;
  if (name == "ftz_daz") return value | 0x8040u;
  die("unknown MXCSR mode");
}

}  // namespace

int main(int argc, char** argv) {
  std::string_view mode = "default";
  unsigned status = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument = argv[i];
    if (argument.starts_with("--mxcsr=")) mode = argument.substr(8);
    else if (argument.starts_with("--status=")) {
      const auto value = number(argument.substr(9), 16);
      if (value & ~0x3Fu) die("status exceeds MXCSR flags");
      status = static_cast<unsigned>(value);
    } else die("unknown argument");
  }
  const unsigned initial = csr(mode) | status;
  _mm_setcsr(initial);

  std::ios::sync_with_stdio(false);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    const std::string response = dispatch(parse(line));
    if (_mm_getcsr() != initial) die("production call changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
