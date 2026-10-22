// P0042 test-only checkpoint executor for the fixed layers.0 pure-SWA layer.
//
// Two request modes share explicit file/offset/length descriptors:
//   head op=convert rows=<G*O> cols=<A*L/G> test=<0|1>
//   file <index> <absolute-path-as-hex>
//   wo_a_weight f8_e4m3 <file> <offset> <length>
//   wo_a_scale  f8_e8m0 <file> <offset> <length>
//   output <new-absolute-path-as-hex>
//
//   head op=run d=<D> r=<R> a=64 l=512 g=<G> o=<O> position=<P> trace=1 test=<0|1>
//   file <index> <absolute-path-as-hex>
//   input <D hexadecimal BF16 tokens>
//   history <h*512 hexadecimal BF16 tokens>
//   wq_a_weight f8_e4m3 ... / wq_a_scale f8_e8m0 ...
//   wq_b_weight f8_e4m3 ... / wq_b_scale f8_e8m0 ...
//   wkv_weight  f8_e4m3 ... / wkv_scale  f8_e8m0 ...
//   q_norm bf16 ... / kv_norm bf16 ...
//   sink f32 ...
//   wo_a_bf16 bf16 <converted-file> <offset> <length>
//   wo_b_weight f8_e4m3 ... / wo_b_scale f8_e8m0 ...
//
// test=0 fixes the full model shape. Conversion uses the existing production
// dequantizer and creates its output exclusively. Run maps the real weights and
// the exact converted payload, then invokes ordinary and same-core trace calls.

#include "../core/ckpt_exec_support.h"
#include "df/quant/dequant.h"
#include "swa_attention_detail.h"
#include "swa_ckpt_support.h"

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

namespace attn = df::attn;
namespace core = df::core;
namespace quant = df::quant;
namespace support = df::test::ckpt;
namespace ckpt = df::test::swa_ckpt;

constexpr std::string_view kProgram = "swa_attention_ckpt_exec";
constexpr std::size_t kBlock = 32;
constexpr std::size_t kModelD = 5120;
constexpr std::size_t kModelR = 1280;
constexpr std::size_t kModelGroups = 8;
constexpr std::size_t kModelORank = 1024;

struct TypedDescriptor {
  support::Descriptor value{};
  std::string dtype;
  bool seen = false;
};

struct Request {
  enum class Op { none, convert, run } op = Op::none;
  bool op_seen = false, test = false, test_seen = false, trace = false, trace_seen = false;
  bool head_seen = false, input_seen = false, history_seen = false, output_seen = false;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0;
  std::size_t position = 0;
  bool d_seen = false, r_seen = false, a_seen = false, l_seen = false;
  bool g_seen = false, o_seen = false, position_seen = false;
  std::size_t rows = 0, cols = 0;
  bool rows_seen = false, cols_seen = false;
  std::vector<std::string> paths;
  std::vector<std::uint16_t> input, history;
  TypedDescriptor wq_a_weight{}, wq_a_scale{}, wq_b_weight{}, wq_b_scale{};
  TypedDescriptor wkv_weight{}, wkv_scale{}, q_norm{}, kv_norm{}, sink{};
  TypedDescriptor wo_a_weight{}, wo_a_scale{}, wo_a_bf16{}, wo_b_weight{}, wo_b_scale{};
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
  if (text.empty() || text.size() % 2 != 0)
    support::die(std::string(kProgram), "path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const std::uint64_t value = hexadecimal(text.substr(index, 2), "path byte");
    if (value == 0) support::die(std::string(kProgram), "path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  return path;
}

void set_size(std::size_t& target, bool& seen, std::string_view text, const char* name) {
  if (seen) support::die(std::string(kProgram), std::string("duplicate head field ") + name);
  target = static_cast<std::size_t>(decimal(text, name));
  seen = true;
}

void typed_descriptor(TypedDescriptor& target, const std::vector<std::string_view>& fields,
                      const char* expected, const char* name) {
  if (target.seen) support::die(std::string(kProgram), std::string("duplicate ") + name);
  if (fields.size() != 5) support::die(std::string(kProgram), "descriptor field count");
  target.dtype = std::string(fields[1]);
  if (target.dtype != expected)
    support::die(std::string(kProgram), std::string(name) + " dtype must be " + expected);
  target.value = support::descriptor(fields, 2, std::string(kProgram));
  target.seen = true;
}

void tokens(std::vector<std::uint16_t>& output, const std::vector<std::string_view>& fields) {
  for (std::size_t index = 1; index < fields.size(); ++index) {
    const auto value = hexadecimal(fields[index]);
    if (value > 0xFFFFu) support::die(std::string(kProgram), "BF16 token out of range");
    output.push_back(static_cast<std::uint16_t>(value));
  }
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
          if (equal == std::string_view::npos)
            support::die(std::string(kProgram), "malformed head field");
          const auto name = fields[index].substr(0, equal);
          const auto value = fields[index].substr(equal + 1);
          if (name == "op") {
            if (request.op_seen) support::die(std::string(kProgram), "duplicate op");
            if (value == "convert") request.op = Request::Op::convert;
            else if (value == "run") request.op = Request::Op::run;
            else support::die(std::string(kProgram), "op must be convert or run");
            request.op_seen = true;
          } else if (name == "d") set_size(request.d, request.d_seen, value, "d");
          else if (name == "r") set_size(request.r, request.r_seen, value, "r");
          else if (name == "a") set_size(request.a, request.a_seen, value, "a");
          else if (name == "l") set_size(request.l, request.l_seen, value, "l");
          else if (name == "g") set_size(request.g, request.g_seen, value, "g");
          else if (name == "o") set_size(request.o, request.o_seen, value, "o");
          else if (name == "position")
            set_size(request.position, request.position_seen, value, "position");
          else if (name == "rows") set_size(request.rows, request.rows_seen, value, "rows");
          else if (name == "cols") set_size(request.cols, request.cols_seen, value, "cols");
          else if (name == "trace") {
            if (request.trace_seen) support::die(std::string(kProgram), "duplicate trace");
            request.trace = flag(value, "trace");
            request.trace_seen = true;
          } else if (name == "test") {
            if (request.test_seen) support::die(std::string(kProgram), "duplicate test");
            request.test = flag(value, "test");
            request.test_seen = true;
          } else {
            support::die(std::string(kProgram), "unknown head field");
          }
        }
        request.head_seen = true;
      } else if (key == "file") {
        if (fields.size() != 3) support::die(std::string(kProgram), "file field count");
        const std::size_t index = static_cast<std::size_t>(decimal(fields[1], "file index"));
        if (index != request.paths.size())
          support::die(std::string(kProgram), "file indices must be contiguous");
        request.paths.push_back(path_from_hex(fields[2]));
      } else if (key == "input") {
        if (request.input_seen) support::die(std::string(kProgram), "duplicate input");
        tokens(request.input, fields);
        request.input_seen = true;
      } else if (key == "history") {
        if (request.history_seen) support::die(std::string(kProgram), "duplicate history");
        tokens(request.history, fields);
        request.history_seen = true;
      } else if (key == "output") {
        if (request.output_seen || fields.size() != 2)
          support::die(std::string(kProgram), "invalid output");
        request.output = path_from_hex(fields[1]);
        request.output_seen = true;
      } else if (key == "wq_a_weight") {
        typed_descriptor(request.wq_a_weight, fields, "f8_e4m3", "wq_a_weight");
      } else if (key == "wq_a_scale") {
        typed_descriptor(request.wq_a_scale, fields, "f8_e8m0", "wq_a_scale");
      } else if (key == "wq_b_weight") {
        typed_descriptor(request.wq_b_weight, fields, "f8_e4m3", "wq_b_weight");
      } else if (key == "wq_b_scale") {
        typed_descriptor(request.wq_b_scale, fields, "f8_e8m0", "wq_b_scale");
      } else if (key == "wkv_weight") {
        typed_descriptor(request.wkv_weight, fields, "f8_e4m3", "wkv_weight");
      } else if (key == "wkv_scale") {
        typed_descriptor(request.wkv_scale, fields, "f8_e8m0", "wkv_scale");
      } else if (key == "q_norm") {
        typed_descriptor(request.q_norm, fields, "bf16", "q_norm");
      } else if (key == "kv_norm") {
        typed_descriptor(request.kv_norm, fields, "bf16", "kv_norm");
      } else if (key == "sink") {
        typed_descriptor(request.sink, fields, "f32", "sink");
      } else if (key == "wo_a_weight") {
        typed_descriptor(request.wo_a_weight, fields, "f8_e4m3", "wo_a_weight");
      } else if (key == "wo_a_scale") {
        typed_descriptor(request.wo_a_scale, fields, "f8_e8m0", "wo_a_scale");
      } else if (key == "wo_a_bf16") {
        typed_descriptor(request.wo_a_bf16, fields, "bf16", "wo_a_bf16");
      } else if (key == "wo_b_weight") {
        typed_descriptor(request.wo_b_weight, fields, "f8_e4m3", "wo_b_weight");
      } else if (key == "wo_b_scale") {
        typed_descriptor(request.wo_b_scale, fields, "f8_e8m0", "wo_b_scale");
      } else {
        support::die(std::string(kProgram), "unknown request line");
      }
    }
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  if (!request.head_seen || !request.op_seen || !request.test_seen)
    support::die(std::string(kProgram), "head must specify op and test exactly once");
  if (request.op == Request::Op::convert) {
    if (!request.rows_seen || !request.cols_seen || request.rows == 0 || request.cols == 0 ||
        request.rows % kBlock || request.cols % kBlock || !request.wo_a_weight.seen ||
        !request.wo_a_scale.seen || !request.output_seen || request.input_seen ||
        request.history_seen || request.trace_seen || request.d_seen || request.r_seen ||
        request.a_seen || request.l_seen || request.g_seen || request.o_seen ||
        request.position_seen) {
      support::die(std::string(kProgram), "invalid convert request structure");
    }
    if (!request.test && (request.rows != kModelGroups * kModelORank || request.cols != 4096))
      support::die(std::string(kProgram), "fixed conversion shape mismatch");
  } else {
    if (!request.d_seen || !request.r_seen || !request.a_seen || !request.l_seen ||
        !request.g_seen || !request.o_seen || !request.position_seen ||
        !request.trace_seen || !request.trace || !request.input_seen ||
        !request.history_seen || request.output_seen || request.rows_seen ||
        request.cols_seen || !request.wq_a_weight.seen || !request.wq_a_scale.seen ||
        !request.wq_b_weight.seen || !request.wq_b_scale.seen || !request.wkv_weight.seen ||
        !request.wkv_scale.seen || !request.q_norm.seen || !request.kv_norm.seen ||
        !request.sink.seen || !request.wo_a_bf16.seen || !request.wo_b_weight.seen ||
        !request.wo_b_scale.seen) {
      support::die(std::string(kProgram), "invalid run request structure");
    }
    if (request.a != attn::kAttentionHeads || request.l != attn::kAttentionHeadDim)
      support::die(std::string(kProgram), "run fixes model heads and head_dim");
    if (request.d == 0 || request.r == 0 || request.g == 0 || request.o == 0 ||
        request.d % kBlock || request.r % kBlock ||
        (request.g * request.o) % kBlock || (request.a * request.l) % request.g ||
        ((request.a * request.l) / request.g) % kBlock) {
      support::die(std::string(kProgram), "invalid reduced run shape");
    }
    if (!request.test && (request.d != kModelD || request.r != kModelR ||
                          request.g != kModelGroups || request.o != kModelORank)) {
      support::die(std::string(kProgram), "fixed run shape mismatch");
    }
    if (request.position >= core::kRopeContext)
      support::die(std::string(kProgram), "position is outside the model context");
    const std::size_t history_rows =
        std::min<std::size_t>(request.position, attn::kSwaWindow - 1);
    if (request.input.size() != request.d)
      support::die(std::string(kProgram), "input length mismatch");
    if (request.history.size() != history_rows * request.l)
      support::die(std::string(kProgram), "history length mismatch");
    const std::size_t q_count = support::product(request.a, request.l, std::string(kProgram));
    const std::size_t middle = support::product(request.g, request.o, std::string(kProgram));
    const std::size_t group_k = q_count / request.g;
    const auto exact_bytes = [](std::size_t count, std::size_t element) {
      return support::product(count, element, std::string(kProgram));
    };
    struct Expected {
      const TypedDescriptor& descriptor;
      const char* name;
      std::size_t length;
    };
    const std::array<Expected, 12> expected{{
        {request.wq_a_weight, "wq_a_weight", exact_bytes(request.r, request.d)},
        {request.wq_a_scale, "wq_a_scale", exact_bytes(request.r / kBlock, request.d / kBlock)},
        {request.wq_b_weight, "wq_b_weight", exact_bytes(q_count, request.r)},
        {request.wq_b_scale, "wq_b_scale",
         exact_bytes(q_count / kBlock, request.r / kBlock)},
        {request.wkv_weight, "wkv_weight", exact_bytes(request.l, request.d)},
        {request.wkv_scale, "wkv_scale",
         exact_bytes(request.l / kBlock, request.d / kBlock)},
        {request.q_norm, "q_norm", exact_bytes(request.r, 2)},
        {request.kv_norm, "kv_norm", exact_bytes(request.l, 2)},
        {request.sink, "sink", exact_bytes(request.a, 4)},
        {request.wo_a_bf16, "wo_a_bf16", exact_bytes(middle, group_k * 2)},
        {request.wo_b_weight, "wo_b_weight", exact_bytes(request.d, middle)},
        {request.wo_b_scale, "wo_b_scale",
         exact_bytes(request.d / kBlock, middle / kBlock)},
    }};
    for (const auto& item : expected) {
      if (item.descriptor.value.length != item.length)
        support::die(std::string(kProgram), std::string(item.name) + " length mismatch");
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
  if (reinterpret_cast<std::uintptr_t>(raw.data()) % alignof(std::uint16_t) == 0)
    return {reinterpret_cast<const std::uint16_t*>(raw.data()), raw.size() / 2};
  copy.resize(raw.size() / 2);
  if (!raw.empty()) std::memcpy(copy.data(), raw.data(), raw.size());
  return copy;
}

void write_all_exclusive(const std::string& path, std::span<const std::uint16_t> values) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0)
    support::fail("io", "cannot create conversion output: " + std::string(std::strerror(errno)));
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
  const auto weights = support::span<std::uint8_t>(files, request.wo_a_weight.value,
                                                    "wo_a.weight");
  const auto scales = support::span<std::uint8_t>(files, request.wo_a_scale.value,
                                                   "wo_a.scale");
  const std::size_t count = support::product(request.rows, request.cols,
                                              std::string(kProgram));
  std::vector<std::uint16_t> output(count, 0xDEADu);
  const std::array<std::size_t, 2> weight_shape{request.rows, request.cols};
  const std::array<std::size_t, 2> scale_shape{request.rows / kBlock, request.cols / kBlock};
  const support::Outcome outcome = support::guarded([&] {
    quant::dequantize_fp8_weights(weights, weight_shape, scales, scale_shape, output);
  }, std::string(kProgram));
  if (outcome.kind != support::Outcome::ok)
    support::fail(support::kind_name(outcome.kind), "wo_a conversion rejected: " + outcome.message);
  write_all_exclusive(request.output, output);
  return "ok ; converted_bytes=" + std::to_string(output.size() * sizeof(std::uint16_t));
}

std::vector<std::uint32_t> sink_copy(const std::vector<support::MappedFile>& files,
                                     const support::Descriptor& descriptor) {
  const auto raw = support::copy<std::uint8_t>(files, descriptor, "sink");
  if (raw.size() % 4 != 0) support::fail("map", "sink length is not F32 aligned");
  std::vector<std::uint32_t> output(raw.size() / 4);
  for (std::size_t index = 0; index < output.size(); ++index) {
    const std::size_t at = 4 * index;
    output[index] = static_cast<std::uint32_t>(raw[at]) |
                    (static_cast<std::uint32_t>(raw[at + 1]) << 8) |
                    (static_cast<std::uint32_t>(raw[at + 2]) << 16) |
                    (static_cast<std::uint32_t>(raw[at + 3]) << 24);
  }
  return output;
}

void emit_i32(std::string& response, std::string_view name,
              std::span<const std::int32_t> values) {
  response += " ; ";
  response += name;
  response += '=';
  for (const std::int32_t value : values)
    support::append_hex(response, static_cast<std::uint32_t>(value), 4);
}

std::string run(const Request& request) {
  const auto files = support::map_all(request.paths);
  const auto wq_a_weight = support::span<std::uint8_t>(files, request.wq_a_weight.value,
                                                        "wq_a.weight");
  const auto wq_a_scale = support::span<std::uint8_t>(files, request.wq_a_scale.value,
                                                       "wq_a.scale");
  const auto wq_b_weight = support::span<std::uint8_t>(files, request.wq_b_weight.value,
                                                        "wq_b.weight");
  const auto wq_b_scale = support::span<std::uint8_t>(files, request.wq_b_scale.value,
                                                       "wq_b.scale");
  const auto wkv_weight = support::span<std::uint8_t>(files, request.wkv_weight.value,
                                                       "wkv.weight");
  const auto wkv_scale = support::span<std::uint8_t>(files, request.wkv_scale.value,
                                                      "wkv.scale");
  std::vector<std::uint16_t> q_norm_copy, kv_norm_copy, wo_a_copy;
  const auto q_norm = aligned_bf16(files, request.q_norm.value, "q_norm", q_norm_copy);
  const auto kv_norm = aligned_bf16(files, request.kv_norm.value, "kv_norm", kv_norm_copy);
  const auto wo_a = aligned_bf16(files, request.wo_a_bf16.value, "wo_a.bf16", wo_a_copy);
  const auto wo_b_weight = support::span<std::uint8_t>(files, request.wo_b_weight.value,
                                                        "wo_b.weight");
  const auto wo_b_scale = support::span<std::uint8_t>(files, request.wo_b_scale.value,
                                                       "wo_b.scale");
  const auto sink = sink_copy(files, request.sink.value);
  const ckpt::Shape shape{request.d, request.r, request.a, request.l, request.g, request.o};
  const std::size_t q_count = support::product(request.a, request.l, std::string(kProgram));
  const std::size_t middle = support::product(request.g, request.o, std::string(kProgram));

  const attn::SwaAttentionParams params{
      core::AttentionProjectionParams{
          {request.r, request.d, wq_a_weight, wq_a_scale},
          {q_count, request.r, wq_b_weight, wq_b_scale},
          {request.l, request.d, wkv_weight, wkv_scale},
          q_norm,
          kv_norm},
      core::AttentionOutputProjectionParams{
          {request.g, request.o, q_count / request.g, wo_a},
          {request.d, middle, wo_b_weight, wo_b_scale}},
      sink};

  constexpr std::uint16_t poison = 0xDEADu;
  ckpt::Workspace ordinary_work(shape, static_cast<std::uint32_t>(request.position));
  std::vector<std::uint16_t> ordinary_hidden(request.d, poison);
  std::vector<std::uint16_t> ordinary_current(request.l, poison);
  const support::Outcome ordinary_result = support::guarded([&] {
    if (request.test) {
      attn::detail::evaluate_swa_attention(
          request.input, static_cast<std::uint32_t>(request.position), request.history, params,
          ordinary_work.view(), ordinary_hidden, ordinary_current, nullptr,
          {request.d, request.r, request.a, request.l, request.g, request.o});
    } else {
      attn::swa_attention(request.input, static_cast<std::uint32_t>(request.position),
                          request.history, params, ordinary_work.view(), ordinary_hidden,
                          ordinary_current);
    }
  }, std::string(kProgram));
  if (ordinary_result.kind != support::Outcome::ok)
    support::fail(support::kind_name(ordinary_result.kind), ordinary_result.message);

  ckpt::Workspace trace_work(shape, static_cast<std::uint32_t>(request.position));
  std::vector<std::uint16_t> traced_hidden(request.d, poison);
  std::vector<std::uint16_t> traced_current(request.l, poison);
  auto trace = trace_work.trace();
  const support::Outcome trace_result = support::guarded([&] {
    if (request.test) {
      attn::detail::evaluate_swa_attention(
          request.input, static_cast<std::uint32_t>(request.position), request.history, params,
          trace_work.view(), traced_hidden, traced_current, &trace,
          {request.d, request.r, request.a, request.l, request.g, request.o});
    } else {
      attn::detail::trace_swa_attention(
          request.input, static_cast<std::uint32_t>(request.position), request.history, params,
          trace_work.view(), traced_hidden, traced_current, trace);
    }
  }, std::string(kProgram));
  if (trace_result.kind != support::Outcome::ok)
    support::fail(support::kind_name(trace_result.kind), trace_result.message);

  std::string response = "ok";
  support::segment(response, "hidden_bf16", std::span<const std::uint16_t>(ordinary_hidden), 2);
  support::segment(response, "current_kv_bf16",
                   std::span<const std::uint16_t>(ordinary_current), 2);
  support::segment(response, "trace_hidden_bf16",
                   std::span<const std::uint16_t>(traced_hidden), 2);
  support::segment(response, "trace_current_kv_bf16",
                   std::span<const std::uint16_t>(traced_current), 2);
  support::segment(response, "projected_q_bf16",
                   std::span<const std::uint16_t>(trace_work.t_projected_q()), 2);
  support::segment(response, "projected_kv_bf16",
                   std::span<const std::uint16_t>(trace_work.t_projected_kv()), 2);
  support::segment(response, "rotated_q_bf16",
                   std::span<const std::uint16_t>(trace_work.t_rotated_q()), 2);
  support::segment(response, "rotated_kv_bf16",
                   std::span<const std::uint16_t>(trace_work.t_rotated_kv()), 2);
  support::segment(response, "kv_codes",
                   std::span<const std::uint8_t>(trace_work.t_kv_codes()), 1);
  support::segment(response, "kv_scales",
                   std::span<const std::uint8_t>(trace_work.t_kv_scales()), 1);
  support::segment(response, "window_bf16",
                   std::span<const std::uint16_t>(trace_work.trace_window_span()), 2);
  emit_i32(response, "indices", trace_work.trace_index_span());
  support::segment(response, "attention_bf16",
                   std::span<const std::uint16_t>(trace_work.t_attention()), 2);
  support::segment(response, "inverse_bf16",
                   std::span<const std::uint16_t>(trace_work.t_inverse()), 2);
  return response;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  const std::string input((std::istreambuf_iterator<char>(std::cin)),
                          std::istreambuf_iterator<char>());
  try {
    const Request request = parse(input);
    std::cout << (request.op == Request::Op::convert ? convert(request) : run(request)) << '\n';
  } catch (const std::exception& error) {
    support::die(std::string(kProgram), "unexpected failure: " + std::string(error.what()));
  }
  return std::cout ? 0 : 2;
}
