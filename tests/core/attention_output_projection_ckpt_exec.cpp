// P0039 test-only checkpoint executor for wo_a conversion and output projection.
//
// Two request modes share explicit file/offset/length descriptors:
//   head op=convert rows=<M> cols=<K> test=<0|1>
//   file <index> <absolute-path-as-hex>
//   wo_a_weight f8_e4m3 <file> <offset> <length>
//   wo_a_scale  f8_e8m0 <file> <offset> <length>
//   output <new-absolute-path-as-hex>
//
//   head op=run d=<D> g=<G> n=<N> k=<K> trace=1 test=<0|1>
//   file <index> <absolute-path-as-hex>
//   input <G*K hexadecimal BF16 tokens>
//   wo_a_bf16 bf16 <file> <offset> <length>
//   wo_b_weight f8_e4m3 <file> <offset> <length>
//   wo_b_scale  f8_e8m0 <file> <offset> <length>
//
// test=0 fixes {D,G,N,K}={5120,8,1024,4096}. Conversion uses the existing
// production dequantizer and creates its output exclusively. Run maps that exact
// converted payload and invokes ordinary and private trace production entries.

#include "ckpt_exec_support.h"
#include "df/core/attention_output_projection.h"
#include "df/quant/dequant.h"
#include "attention_output_projection_detail.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

namespace core = df::core;
namespace quant = df::quant;
namespace support = df::test::ckpt;

constexpr std::string_view kProgram = "attention_output_projection_ckpt_exec";
constexpr std::size_t kBlock = 32;
constexpr core::detail::AttentionOutputProjectionShape kModel{5120, 8, 1024, 4096};

struct TypedDescriptor {
  support::Descriptor value;
  std::string dtype;
};

struct Request {
  enum class Op { none, convert, run } op = Op::none;
  std::size_t d = 0, g = 0, n = 0, k = 0, rows = 0, cols = 0;
  bool test = false, trace = false, test_seen = false, trace_seen = false;
  bool head_seen = false, input_seen = false, output_seen = false;
  bool d_seen = false, g_seen = false, n_seen = false, k_seen = false;
  bool rows_seen = false, cols_seen = false;
  std::vector<std::string> paths;
  std::vector<std::uint16_t> input;
  TypedDescriptor wo_a_weight{}, wo_a_scale{}, wo_a_bf16{}, wo_b_weight{}, wo_b_scale{};
  bool wo_a_weight_seen = false, wo_a_scale_seen = false, wo_a_bf16_seen = false;
  bool wo_b_weight_seen = false, wo_b_scale_seen = false;
  std::string output;
};

std::uint64_t decimal(std::string_view text, const char* name) {
  return support::integer(text, 10, name, std::string(kProgram));
}

std::uint64_t hexadecimal(std::string_view text, const char* name = "token") {
  return support::integer(text, 16, name, std::string(kProgram));
}

bool flag(std::string_view text, const char* name) {
  if (text == "0") return false;
  if (text == "1") return true;
  support::die(std::string(kProgram), std::string(name) + " must be exactly 0 or 1");
}

std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0) {
    support::die(std::string(kProgram), "path must be nonempty even-length hex");
  }
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const std::uint64_t value = hexadecimal(text.substr(index, 2), "path byte");
    if (value == 0) support::die(std::string(kProgram), "path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  return path;
}

void dimension(std::size_t& target, bool& seen, std::string_view value, const char* name) {
  if (seen) support::die(std::string(kProgram), std::string("duplicate head field ") + name);
  target = static_cast<std::size_t>(decimal(value, name));
  seen = true;
}

void typed_descriptor(TypedDescriptor& target, bool& seen,
                      const std::vector<std::string_view>& fields,
                      const char* expected, const char* name) {
  if (seen) support::die(std::string(kProgram), std::string("duplicate ") + name);
  if (fields.size() != 5) support::die(std::string(kProgram), "descriptor field count");
  target.dtype = std::string(fields[1]);
  if (target.dtype != expected) {
    support::die(std::string(kProgram), std::string(name) + " dtype must be " + expected);
  }
  target.value = support::descriptor(fields, 2, std::string(kProgram));
  seen = true;
}

Request parse(std::string_view text) {
  Request request;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t end = text.find('\n', start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    std::string_view line = text.substr(start, stop - start);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    const auto fields = support::split(line);
    if (!fields.empty() && fields[0][0] != '#') {
      const auto key = fields[0];
      if (key == "head") {
        if (request.head_seen) support::die(std::string(kProgram), "duplicate head");
        for (std::size_t index = 1; index < fields.size(); ++index) {
          const std::size_t equal = fields[index].find('=');
          if (equal == std::string_view::npos) support::die(std::string(kProgram), "malformed head field");
          const auto name = fields[index].substr(0, equal);
          const auto value = fields[index].substr(equal + 1);
          if (name == "op") {
            if (request.op != Request::Op::none) support::die(std::string(kProgram), "duplicate op");
            if (value == "convert") request.op = Request::Op::convert;
            else if (value == "run") request.op = Request::Op::run;
            else support::die(std::string(kProgram), "op must be convert or run");
          } else if (name == "d") dimension(request.d, request.d_seen, value, "d");
          else if (name == "g") dimension(request.g, request.g_seen, value, "g");
          else if (name == "n") dimension(request.n, request.n_seen, value, "n");
          else if (name == "k") dimension(request.k, request.k_seen, value, "k");
          else if (name == "rows") dimension(request.rows, request.rows_seen, value, "rows");
          else if (name == "cols") dimension(request.cols, request.cols_seen, value, "cols");
          else if (name == "test") {
            if (request.test_seen) support::die(std::string(kProgram), "duplicate test");
            request.test = flag(value, "test");
            request.test_seen = true;
          } else if (name == "trace") {
            if (request.trace_seen) support::die(std::string(kProgram), "duplicate trace");
            request.trace = flag(value, "trace");
            request.trace_seen = true;
          } else support::die(std::string(kProgram), "unknown head field");
        }
        request.head_seen = true;
      } else if (key == "file") {
        if (fields.size() != 3) support::die(std::string(kProgram), "file field count");
        const std::size_t index = static_cast<std::size_t>(decimal(fields[1], "file index"));
        if (index != request.paths.size()) support::die(std::string(kProgram), "file indices must be contiguous");
        request.paths.push_back(path_from_hex(fields[2]));
      } else if (key == "input") {
        if (request.input_seen) support::die(std::string(kProgram), "duplicate input");
        for (std::size_t index = 1; index < fields.size(); ++index) {
          const auto value = hexadecimal(fields[index]);
          if (value > 0xFFFFu) support::die(std::string(kProgram), "BF16 token out of range");
          request.input.push_back(static_cast<std::uint16_t>(value));
        }
        request.input_seen = true;
      } else if (key == "output") {
        if (request.output_seen || fields.size() != 2) support::die(std::string(kProgram), "invalid output");
        request.output = path_from_hex(fields[1]);
        request.output_seen = true;
      } else if (key == "wo_a_weight") {
        typed_descriptor(request.wo_a_weight, request.wo_a_weight_seen, fields,
                         "f8_e4m3", "wo_a_weight");
      } else if (key == "wo_a_scale") {
        typed_descriptor(request.wo_a_scale, request.wo_a_scale_seen, fields,
                         "f8_e8m0", "wo_a_scale");
      } else if (key == "wo_a_bf16") {
        typed_descriptor(request.wo_a_bf16, request.wo_a_bf16_seen, fields,
                         "bf16", "wo_a_bf16");
      } else if (key == "wo_b_weight") {
        typed_descriptor(request.wo_b_weight, request.wo_b_weight_seen, fields,
                         "f8_e4m3", "wo_b_weight");
      } else if (key == "wo_b_scale") {
        typed_descriptor(request.wo_b_scale, request.wo_b_scale_seen, fields,
                         "f8_e8m0", "wo_b_scale");
      } else support::die(std::string(kProgram), "unknown request line");
    }
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  if (!request.head_seen || request.op == Request::Op::none || !request.test_seen) {
    support::die(std::string(kProgram), "head must specify op and test exactly once");
  }
  if (request.op == Request::Op::convert) {
    if (!request.rows_seen || !request.cols_seen || request.rows == 0 || request.cols == 0 ||
        request.rows % kBlock || request.cols % kBlock || !request.wo_a_weight_seen ||
        !request.wo_a_scale_seen || !request.output_seen || request.input_seen ||
        request.trace_seen || request.d_seen || request.g_seen || request.n_seen || request.k_seen) {
      support::die(std::string(kProgram), "invalid convert request structure");
    }
    if (!request.test && (request.rows != kModel.g * kModel.n || request.cols != kModel.k)) {
      support::die(std::string(kProgram), "fixed conversion shape mismatch");
    }
  } else {
    if (!request.d_seen || !request.g_seen || !request.n_seen || !request.k_seen ||
        request.d == 0 || request.g == 0 || request.n == 0 || request.k == 0 ||
        request.d % kBlock || support::product(request.g, request.n, std::string(kProgram)) % kBlock ||
        !request.trace_seen || !request.trace || !request.input_seen ||
        !request.wo_a_bf16_seen || !request.wo_b_weight_seen || !request.wo_b_scale_seen ||
        request.output_seen || request.rows_seen || request.cols_seen) {
      support::die(std::string(kProgram), "invalid run request structure");
    }
    if (!request.test && (request.d != kModel.d || request.g != kModel.g ||
                          request.n != kModel.n || request.k != kModel.k)) {
      support::die(std::string(kProgram), "fixed run shape mismatch");
    }
    if (request.input.size() != support::product(request.g, request.k, std::string(kProgram))) {
      support::die(std::string(kProgram), "input length mismatch");
    }
  }
  return request;
}

std::span<const std::uint16_t> aligned_bf16(const std::vector<support::MappedFile>& files,
                                             const support::Descriptor& descriptor,
                                             const std::string& what,
                                             std::vector<std::uint16_t>& copy) {
  const auto raw = support::bytes(files, descriptor, what);
  if (raw.size() % 2) support::fail("map", what + ": odd BF16 byte length");
  if (reinterpret_cast<std::uintptr_t>(raw.data()) % alignof(std::uint16_t) == 0) {
    return {reinterpret_cast<const std::uint16_t*>(raw.data()), raw.size() / 2};
  }
  copy.resize(raw.size() / 2);
  if (!raw.empty()) std::memcpy(copy.data(), raw.data(), raw.size());
  return copy;
}

void write_all_exclusive(const std::string& path, std::span<const std::uint16_t> values) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0) support::fail("io", "cannot create conversion output: " + std::string(std::strerror(errno)));
  const auto* data = reinterpret_cast<const std::byte*>(values.data());
  std::size_t remaining = values.size_bytes();
  bool ok = true;
  while (remaining) {
    const ssize_t written = ::write(fd, data, remaining);
    if (written <= 0) { ok = false; break; }
    data += written;
    remaining -= static_cast<std::size_t>(written);
  }
  if (::close(fd) != 0) ok = false;
  if (!ok) {
    ::unlink(path.c_str());
    support::fail("io", "cannot write conversion output");
  }
}

std::string convert(const Request& request) {
  const auto files = support::map_all(request.paths);
  const auto weights = support::span<std::uint8_t>(files, request.wo_a_weight.value, "wo_a.weight");
  const auto scales = support::span<std::uint8_t>(files, request.wo_a_scale.value, "wo_a.scale");
  const std::size_t count = support::product(request.rows, request.cols, std::string(kProgram));
  std::vector<std::uint16_t> output(count, 0xDEADu);
  const std::array<std::size_t, 2> weight_shape{request.rows, request.cols};
  const std::array<std::size_t, 2> scale_shape{request.rows / kBlock, request.cols / kBlock};
  const support::Outcome outcome = support::guarded([&] {
    quant::dequantize_fp8_weights(weights, weight_shape, scales, scale_shape, output);
  }, std::string(kProgram));
  if (outcome.kind != support::Outcome::ok) {
    support::fail(support::kind_name(outcome.kind), "wo_a conversion rejected: " + outcome.message);
  }
  write_all_exclusive(request.output, output);
  return "ok ; converted_bytes=" + std::to_string(output.size() * sizeof(std::uint16_t));
}

struct Workspace {
  std::vector<std::uint32_t> accumulator_bits;
  std::vector<std::uint16_t> wo_a_bf16, result_bf16;
  std::vector<std::uint8_t> wo_b_codes, wo_b_scales;

  Workspace(std::size_t d, std::size_t middle)
      : accumulator_bits(middle), wo_a_bf16(middle), result_bf16(d),
        wo_b_codes(middle), wo_b_scales(middle / kBlock) {}

  core::AttentionOutputProjectionWorkspace view() {
    return {{accumulator_bits}, wo_a_bf16, {wo_b_codes, wo_b_scales}, result_bf16};
  }
};

std::string run_projection(const Request& request) {
  const auto files = support::map_all(request.paths);
  std::vector<std::uint16_t> wo_a_copy;
  const auto wo_a = aligned_bf16(files, request.wo_a_bf16.value, "wo_a.bf16", wo_a_copy);
  const auto wo_b_weight = support::span<std::uint8_t>(files, request.wo_b_weight.value, "wo_b.weight");
  const auto wo_b_scale = support::span<std::uint8_t>(files, request.wo_b_scale.value, "wo_b.scale");
  const std::size_t middle = support::product(request.g, request.n, std::string(kProgram));
  const core::AttentionOutputProjectionParams params{
      {request.g, request.n, request.k, wo_a},
      {request.d, middle, wo_b_weight, wo_b_scale}};
  const core::detail::AttentionOutputProjectionShape shape{request.d, request.g, request.n, request.k};
  if (request.test) (void)core::detail::check_attention_output_projection_shape(shape);

  constexpr std::uint16_t poison16 = 0xDEADu;
  constexpr std::uint32_t poison32 = 0xDEADBEEFu;
  constexpr std::uint8_t poison8 = 0xCDu;
  Workspace ordinary_work(request.d, middle);
  std::vector<std::uint16_t> ordinary(request.d, poison16);
  const support::Outcome ordinary_outcome = support::guarded([&] {
    if (request.test) {
      core::detail::attention_output_projection_for_shape(
          request.input, params, ordinary_work.view(), ordinary, shape);
    } else {
      core::attention_output_projection(request.input, params, ordinary_work.view(), ordinary);
    }
  }, std::string(kProgram));
  if (ordinary_outcome.kind != support::Outcome::ok) {
    support::fail(support::kind_name(ordinary_outcome.kind),
                  "ordinary output projection rejected: " + ordinary_outcome.message);
  }

  Workspace traced_work(request.d, middle);
  std::vector<std::uint16_t> traced(request.d, poison16), trace_wo_a(middle, poison16);
  std::vector<std::uint32_t> trace_acc(middle, poison32);
  std::vector<std::uint8_t> trace_codes(middle, poison8), trace_scales(middle / kBlock, poison8);
  const core::detail::AttentionOutputProjectionTrace trace{
      trace_acc, trace_wo_a, trace_codes, trace_scales};
  const support::Outcome traced_outcome = support::guarded([&] {
    if (request.test) {
      core::detail::trace_attention_output_projection_for_shape(
          request.input, params, traced_work.view(), traced, trace, shape);
    } else {
      core::detail::trace_attention_output_projection(
          request.input, params, traced_work.view(), traced, trace);
    }
  }, std::string(kProgram));
  if (traced_outcome.kind != support::Outcome::ok) {
    support::fail(support::kind_name(traced_outcome.kind),
                  "trace output projection rejected: " + traced_outcome.message);
  }

  std::string response = "ok";
  support::segment(response, "output_bf16", std::span<const std::uint16_t>(ordinary), 2);
  support::segment(response, "trace_output_bf16", std::span<const std::uint16_t>(traced), 2);
  support::segment(response, "wo_a_accumulator_bits", std::span<const std::uint32_t>(trace_acc), 4);
  support::segment(response, "wo_a_bf16", std::span<const std::uint16_t>(trace_wo_a), 2);
  support::segment(response, "wo_b_codes", std::span<const std::uint8_t>(trace_codes), 1);
  support::segment(response, "wo_b_scales", std::span<const std::uint8_t>(trace_scales), 1);
  return response;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  const std::string input((std::istreambuf_iterator<char>(std::cin)),
                          std::istreambuf_iterator<char>());
  try {
    const Request request = parse(input);
    std::cout << (request.op == Request::Op::convert ? convert(request) : run_projection(request)) << '\n';
  } catch (const std::exception& error) {
    support::die(std::string(kProgram), "unexpected failure: " + std::string(error.what()));
  }
  return std::cout ? 0 : 2;
}
