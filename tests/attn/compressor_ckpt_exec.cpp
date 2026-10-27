// P0049 test-only full-model Compressor checkpoint executor.
//
// One request per process, all steps run in that process. Absolute paths are
// hex encoded:
//   head op=run test=<0|1> d=<D> l=<L> steps=<N> trace=<0|1> layer=2
//   file <index> <absolute-path-as-hex>
//   wkv   bf16 layers.2.attn.compressor.wkv.weight   <file> <offset> <length>
//   wgate bf16 layers.2.attn.compressor.wgate.weight <file> <offset> <length>
//   norm  bf16 layers.2.attn.compressor.norm.weight  <file> <offset> <length>
//   input <token-index> <D four-hex-digit BF16 tokens>
//
// Response lines each start with the version:
//   compressor-ckpt-v1 request layer=2 test=... d=... l=... steps=... trace=...
//   compressor-ckpt-v1 tensor key=... name=... dtype=bf16 file=... offset=... length=...
//   compressor-ckpt-v1 step=<i> next=<n> completed=<0|1> ; pending_kv=... ; ...
//
// test=0 fixes the public D=5120/L=512 shape and calls the public ordinary
// entry. test=1 uses the same private core at 1..8. The numerical path is never
// reimplemented here, and the executor never claims an evidence class.

#include "../core/ckpt_exec_support.h"
#include "compressor_detail.h"
#include "df/attn/compressor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;
namespace support = df::test::ckpt;

constexpr std::string_view kProgram = "compressor_ckpt_exec";
constexpr std::string_view kVersion = "compressor-ckpt-v1";
constexpr std::size_t kMaxTestShape = 8;
constexpr std::size_t kMaxSteps = 64;
constexpr std::size_t kTail = 2;
constexpr std::size_t kMaxRequestBytes = 8u << 20;
constexpr std::uint16_t kFill16 = 0x5A5Au;
constexpr std::uint32_t kFill32 = 0x5A5A5A5Au;
constexpr std::size_t kLayer = 2;

constexpr std::array<std::string_view, 3> kTensorNames = {
    "layers.2.attn.compressor.wkv.weight",
    "layers.2.attn.compressor.wgate.weight",
    "layers.2.attn.compressor.norm.weight"};

[[noreturn]] void die(const std::string& message) {
  std::cerr << kProgram << ": " << message << '\n';
  std::exit(2);
}

bool is_hex(char value) {
  return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f') ||
         (value >= 'A' && value <= 'F');
}

std::uint64_t decimal(std::string_view text, const char* name) {
  if (text.empty()) die(std::string("empty ") + name);
  for (const char value : text)
    if (value < '0' || value > '9')
      die(std::string("malformed ") + name);
  return support::integer(text, 10, name, std::string(kProgram));
}

std::size_t size_number(std::string_view text, const char* name) {
  const std::uint64_t value = decimal(text, name);
  const auto result = static_cast<std::size_t>(value);
  if (static_cast<std::uint64_t>(result) != value)
    die(std::string(name) + " exceeds size_t");
  return result;
}

std::uint16_t hex_token(std::string_view text) {
  if (text.size() != 4) die("BF16 token must have exactly four hex digits");
  for (const char value : text)
    if (!is_hex(value)) die("BF16 token is not hexadecimal");
  return static_cast<std::uint16_t>(
      support::integer(text, 16, "BF16 token", std::string(kProgram)));
}

bool flag(std::string_view text, const char* name) {
  if (text == "0") return false;
  if (text == "1") return true;
  die(std::string(name) + " must be exactly 0 or 1");
}

std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0)
    die("file path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const std::string_view byte = text.substr(index, 2);
    if (!is_hex(byte[0]) || !is_hex(byte[1]))
      die("file path is not hexadecimal");
    const auto value = support::integer(byte, 16, "path byte", std::string(kProgram));
    if (value == 0) die("file path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  return path;
}

struct Tensor {
  support::Descriptor value{};
  bool seen = false;
};

struct Request {
  bool head_seen = false, op_seen = false, test_seen = false, trace_seen = false;
  bool d_seen = false, l_seen = false, steps_seen = false, layer_seen = false;
  bool test = false, trace = false;
  std::size_t d = 0, l = 0, steps = 0, layer = 0;
  std::vector<std::string> paths;
  Tensor wkv, wgate, norm;
  std::vector<std::vector<std::uint16_t>> inputs;
};

void set_size(std::size_t& target, bool& seen, std::string_view text,
              const char* name) {
  if (seen) die(std::string("duplicate head field ") + name);
  target = size_number(text, name);
  seen = true;
}

void tensor_line(Tensor& target, const std::vector<std::string_view>& fields,
                 std::string_view expected, const char* key) {
  if (target.seen) die(std::string("duplicate ") + key);
  if (fields.size() != 6) die(std::string(key) + " descriptor field count");
  if (fields[1] != "bf16") die(std::string(key) + " dtype must be bf16");
  if (fields[2] != expected)
    die(std::string(key) + " tensor name breaks the layers.2 binding");
  target.value = {size_number(fields[3], "file index"),
                  size_number(fields[4], "offset"),
                  size_number(fields[5], "length")};
  target.seen = true;
}

void parse_line(Request& request, std::string_view line) {
  const auto fields = support::split(line);
  if (fields.empty()) die("empty request line");
  if (!request.head_seen && fields[0] != "head")
    die("head must be the first request line");
  const std::string_view key = fields[0];
  if (key == "head") {
    if (request.head_seen) die("duplicate head");
    for (std::size_t index = 1; index < fields.size(); ++index) {
      const std::size_t equal = fields[index].find('=');
      if (equal == std::string_view::npos) die("malformed head field");
      const std::string_view name = fields[index].substr(0, equal);
      const std::string_view value = fields[index].substr(equal + 1);
      if (name == "op") {
        if (request.op_seen) die("duplicate op");
        if (value != "run") die("op must be run");
        request.op_seen = true;
      } else if (name == "test") {
        if (request.test_seen) die("duplicate test");
        request.test = flag(value, "test");
        request.test_seen = true;
      } else if (name == "trace") {
        if (request.trace_seen) die("duplicate trace");
        request.trace = flag(value, "trace");
        request.trace_seen = true;
      } else if (name == "d") {
        set_size(request.d, request.d_seen, value, "d");
      } else if (name == "l") {
        set_size(request.l, request.l_seen, value, "l");
      } else if (name == "steps") {
        set_size(request.steps, request.steps_seen, value, "steps");
      } else if (name == "layer") {
        if (request.layer_seen) die("duplicate layer");
        request.layer = size_number(value, "layer");
        request.layer_seen = true;
      } else {
        die("unknown head field");
      }
    }
    request.head_seen = true;
  } else if (key == "file") {
    if (fields.size() != 3) die("file field count");
    const std::size_t index = size_number(fields[1], "file index");
    if (index != request.paths.size())
      die("file indices must be contiguous from zero");
    std::string path = path_from_hex(fields[2]);
    if (path.empty() || path.front() != '/')
      die("file path must be absolute");
    request.paths.push_back(std::move(path));
  } else if (key == "wkv") {
    tensor_line(request.wkv, fields, kTensorNames[0], "wkv");
  } else if (key == "wgate") {
    tensor_line(request.wgate, fields, kTensorNames[1], "wgate");
  } else if (key == "norm") {
    tensor_line(request.norm, fields, kTensorNames[2], "norm");
  } else if (key == "input") {
    if (!request.d_seen) die("input precedes the head shape");
    if (fields.size() < 2 || fields.size() - 2 != request.d)
      die("input token count does not equal D");
    const std::size_t index = size_number(fields[1], "token index");
    if (index != request.inputs.size())
      die("input token indices must be contiguous from zero");
    if (request.steps_seen && request.inputs.size() >= request.steps)
      die("too many input token lines");
    std::vector<std::uint16_t> tokens(request.d);
    for (std::size_t offset = 0; offset < request.d; ++offset)
      tokens[offset] = hex_token(fields[offset + 2]);
    request.inputs.push_back(std::move(tokens));
  } else {
    die("unknown request line");
  }
}

Request parse(std::string_view text) {
  if (text.empty()) die("empty request");
  if (text.size() > kMaxRequestBytes) die("request is too large");
  Request request;
  std::size_t start = 0;
  while (start < text.size()) {
    const std::size_t end = text.find('\n', start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    std::string_view line = text.substr(start, stop - start);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.empty()) die("empty request line");
    parse_line(request, line);
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  if (!request.head_seen || !request.op_seen || !request.test_seen ||
      !request.trace_seen || !request.d_seen || !request.l_seen ||
      !request.steps_seen || !request.layer_seen)
    die("head must specify op, test, trace, d, l, steps and layer exactly once");
  if (request.layer != kLayer)
    die("layer must be the fixed layer.2 binding");
  if (request.test) {
    if (request.d == 0 || request.d > kMaxTestShape || request.l == 0 ||
        request.l > kMaxTestShape)
      die("test=1 requires 1 <= d,l <= 8");
  } else if (request.d != attn::kCompressorDim ||
             request.l != attn::kCompressorHeadDim) {
    die("test=0 fixes d=5120 and l=512");
  }
  if (request.steps == 0 || request.steps > kMaxSteps)
    die("steps must be in [1, 64]");
  if (!request.wkv.seen || !request.wgate.seen || !request.norm.seen)
    die("all three compressor tensors are required");
  if (request.inputs.size() != request.steps)
    die("input token line count does not equal steps");
  if (request.paths.empty()) die("at least one checkpoint file is required");

  const std::size_t projection =
      support::product(request.d, request.l, std::string(kProgram));
  const std::size_t weight_bytes =
      support::product(projection, 2, std::string(kProgram));
  const std::size_t norm_bytes =
      support::product(request.l, 2, std::string(kProgram));
  const std::array<std::pair<const Tensor*, std::size_t>, 3> expected = {{
      {&request.wkv, weight_bytes},
      {&request.wgate, weight_bytes},
      {&request.norm, norm_bytes},
  }};
  for (const auto& item : expected) {
    const support::Descriptor& value = item.first->value;
    if (value.file >= request.paths.size())
      die("tensor file index is out of range");
    if (value.length != item.second)
      die("tensor byte length does not match its shape and dtype");
    if (value.offset % 2 != 0 || value.length % 2 != 0)
      die("BF16 tensor offset and length must be two-byte aligned");
  }
  return request;
}

support::MappedFile map_one(const std::string& path) {
  support::MappedFile file;
  file.fd = ::open(path.c_str(), O_RDONLY);
  if (file.fd < 0) die("cannot open " + path);
  struct stat info {};
  if (::fstat(file.fd, &info) != 0) die("cannot stat " + path);
  if (info.st_size <= 0) die("empty file " + path);
  file.size = static_cast<std::size_t>(info.st_size);
  file.base = ::mmap(nullptr, file.size, PROT_READ, MAP_PRIVATE, file.fd, 0);
  if (file.base == MAP_FAILED) die("cannot mmap " + path);
  return file;
}

std::vector<support::MappedFile> map_all(const std::vector<std::string>& paths) {
  std::vector<support::MappedFile> files;
  files.reserve(paths.size());
  for (const std::string& path : paths) files.push_back(map_one(path));
  return files;
}

std::span<const std::uint16_t> bf16_span(
    const std::vector<support::MappedFile>& files,
    const support::Descriptor& descriptor, const char* name) {
  if (descriptor.file >= files.size())
    die(std::string(name) + ": file index is out of range");
  const support::MappedFile& file = files[descriptor.file];
  if (descriptor.offset > file.size ||
      descriptor.length > file.size - descriptor.offset)
    die(std::string(name) + ": descriptor leaves its file");
  if (descriptor.offset % 2 != 0 || descriptor.length % 2 != 0)
    die(std::string(name) + ": BF16 interval is not two-byte aligned");
  const auto* begin =
      static_cast<const std::byte*>(file.base) + descriptor.offset;
  if (reinterpret_cast<std::uintptr_t>(begin) % alignof(std::uint16_t) != 0)
    die(std::string(name) + ": BF16 interval is misaligned");
  return {reinterpret_cast<const std::uint16_t*>(begin),
          descriptor.length / sizeof(std::uint16_t)};
}

std::uint64_t checksum(std::span<const std::uint16_t> values) {
  std::uint64_t hash = 1469598103934665603ull;
  for (const std::uint16_t value : values) {
    hash ^= static_cast<unsigned char>(value & 0xFFu);
    hash *= 1099511628211ull;
    hash ^= static_cast<unsigned char>(value >> 8);
    hash *= 1099511628211ull;
  }
  return hash;
}

bool all_u32(std::span<const std::uint32_t> values, std::uint32_t fill) {
  return std::all_of(values.begin(), values.end(),
                     [fill](std::uint32_t value) { return value == fill; });
}

bool all_u16(std::span<const std::uint16_t> values, std::uint16_t fill) {
  return std::all_of(values.begin(), values.end(),
                     [fill](std::uint16_t value) { return value == fill; });
}

bool tail_u32(std::span<const std::uint32_t> values, std::size_t prefix) {
  return all_u32(values.subspan(prefix), kFill32);
}

bool tail_u16(std::span<const std::uint16_t> values, std::size_t prefix) {
  return all_u16(values.subspan(prefix), kFill16);
}

void set_u32(std::span<std::uint32_t> values, std::uint32_t fill) {
  std::fill(values.begin(), values.end(), fill);
}

void set_u16(std::span<std::uint16_t> values, std::uint16_t fill) {
  std::fill(values.begin(), values.end(), fill);
}

std::string identity_line(std::string_view key, const Tensor& tensor,
                          std::string_view name) {
  std::string line(kVersion);
  line += " tensor key=";
  line += key;
  line += " name=";
  line += name;
  line += " dtype=bf16 file=";
  line += std::to_string(tensor.value.file);
  line += " offset=";
  line += std::to_string(tensor.value.offset);
  line += " length=";
  line += std::to_string(tensor.value.length);
  return line;
}

template <class T>
void segment(std::string& output, std::string_view name,
             std::span<const T> values, std::size_t digits) {
  constexpr std::string_view alphabet = "0123456789abcdef";
  output += " ; ";
  output += name;
  output += '=';
  for (const T value : values) {
    for (std::size_t index = digits; index != 0; --index) {
      const auto shift = static_cast<unsigned>((index - 1) * 4);
      output += alphabet[(static_cast<std::uint32_t>(value) >> shift) & 0xFu];
    }
  }
}

std::string run(const Request& request) {
  const auto files = map_all(request.paths);
  const auto wkv = bf16_span(files, request.wkv.value, "wkv.weight");
  const auto wgate = bf16_span(files, request.wgate.value, "wgate.weight");
  const auto norm = bf16_span(files, request.norm.value, "norm.weight");
  const std::uint64_t wkv_hash = checksum(wkv);
  const std::uint64_t wgate_hash = checksum(wgate);
  const std::uint64_t norm_hash = checksum(norm);

  const attn::CompressorParams params{wkv, wgate, norm};
  const detail::CompressorShape shape{request.d, request.l};
  const std::size_t length = request.l;
  const std::size_t padded = length + kTail;

  std::array<std::vector<std::uint32_t>, 2> pending_kv;
  std::array<std::vector<std::uint32_t>, 2> pending_score;
  std::array<std::uint32_t, 2> next_position{0, 0};
  for (std::size_t index = 0; index < 2; ++index) {
    pending_kv[index].assign(length, 0);
    pending_score[index].assign(length, 0);
  }

  std::vector<std::uint32_t> work_kv(padded);
  std::vector<std::uint32_t> work_score(padded);
  std::vector<std::uint32_t> work_pooled(padded);
  std::vector<std::uint16_t> work_norm_input(padded);
  std::vector<std::uint32_t> norm_normalized(padded);
  std::vector<std::uint32_t> norm_weighted(padded);
  std::vector<std::uint16_t> latent(padded);
  std::vector<std::uint32_t> trace_kv(padded);
  std::vector<std::uint32_t> trace_score(padded);
  std::vector<std::uint32_t> trace_pooled(padded);
  std::vector<std::uint16_t> trace_norm_input(padded);

  std::vector<std::uint16_t> input_snapshot(request.d);
  std::vector<std::uint32_t> pending_kv_snapshot(length);
  std::vector<std::uint32_t> pending_score_snapshot(length);

  std::string response(kVersion);
  response += " request layer=";
  response += std::to_string(kLayer);
  response += " test=";
  response += request.test ? "1" : "0";
  response += " d=";
  response += std::to_string(request.d);
  response += " l=";
  response += std::to_string(request.l);
  response += " steps=";
  response += std::to_string(request.steps);
  response += " trace=";
  response += request.trace ? "1" : "0";
  response += '\n';
  response += identity_line("wkv", request.wkv, kTensorNames[0]);
  response += '\n';
  response += identity_line("wgate", request.wgate, kTensorNames[1]);
  response += '\n';
  response += identity_line("norm", request.norm, kTensorNames[2]);
  response += '\n';

  std::size_t input_slot = 0;
  std::size_t output_slot = 1;
  for (std::size_t step = 0; step < request.steps; ++step) {
    set_u32(pending_kv[output_slot], kFill32);
    set_u32(pending_score[output_slot], kFill32);
    set_u32(work_kv, kFill32);
    set_u32(work_score, kFill32);
    set_u32(work_pooled, kFill32);
    set_u16(work_norm_input, kFill16);
    set_u32(norm_normalized, kFill32);
    set_u32(norm_weighted, kFill32);
    set_u16(latent, kFill16);
    set_u32(trace_kv, kFill32);
    set_u32(trace_score, kFill32);
    set_u32(trace_pooled, kFill32);
    set_u16(trace_norm_input, kFill16);

    std::copy(request.inputs[step].begin(), request.inputs[step].end(),
              input_snapshot.begin());
    std::copy(pending_kv[input_slot].begin(), pending_kv[input_slot].end(),
              pending_kv_snapshot.begin());
    std::copy(pending_score[input_slot].begin(),
              pending_score[input_slot].end(),
              pending_score_snapshot.begin());

    const attn::CompressorStateIn state{
        next_position[input_slot],
        {pending_kv[input_slot].data(), length},
        {pending_score[input_slot].data(), length}};
    const attn::CompressorStateOut next_state{
        {pending_kv[output_slot].data(), length},
        {pending_score[output_slot].data(), length}};
    const attn::CompressorWorkspace workspace{
        {work_kv.data(), padded},
        {work_score.data(), padded},
        {work_pooled.data(), padded},
        {work_norm_input.data(), padded},
        {df::core::RmsNormWorkspace{
            {norm_normalized.data(), padded},
            {norm_weighted.data(), padded}}}};

    detail::CompressorTrace trace_view{
        {trace_kv.data(), padded},
        {trace_score.data(), padded},
        {trace_pooled.data(), padded},
        {trace_norm_input.data(), padded}};

    const auto input = std::span<const std::uint16_t>(request.inputs[step]);
    attn::CompressorStep result{};
    const support::Outcome outcome = support::guarded([&] {
      if (request.trace) {
        if (request.test)
          result = detail::trace_compressor_step(
              input, static_cast<std::uint32_t>(step), state, params,
              next_state, workspace, latent, trace_view, shape);
        else
          result = detail::trace_compressor_step(
              input, static_cast<std::uint32_t>(step), state, params,
              next_state, workspace, latent, trace_view);
      } else {
        if (request.test)
          result = detail::evaluate_compressor_step(
              input, static_cast<std::uint32_t>(step), state, params,
              next_state, workspace, latent, nullptr, shape);
        else
          result = attn::compressor_step(
              input, static_cast<std::uint32_t>(step), state, params,
              next_state, workspace, latent);
      }
    }, std::string(kProgram));
    if (outcome.kind != support::Outcome::ok)
      die(std::string("production rejected the step: ") +
          support::kind_name(outcome.kind) + ": " + outcome.message);

    if (result.next_position != step + 1)
      die("production returned the wrong next position");
    const bool completed = step % attn::kCompressorRatio != 0;
    if (result.completed != completed)
      die("production returned the wrong completed flag");

    if (!std::equal(request.inputs[step].begin(), request.inputs[step].end(),
                    input_snapshot.begin()))
      die("production changed an input token");
    if (!std::equal(pending_kv[input_slot].begin(),
                    pending_kv[input_slot].end(),
                    pending_kv_snapshot.begin()) ||
        !std::equal(pending_score[input_slot].begin(),
                    pending_score[input_slot].end(),
                    pending_score_snapshot.begin()))
      die("production changed the incoming state");

    if (!tail_u32(work_kv, length) || !tail_u32(work_score, length) ||
        !tail_u32(work_pooled, length) || !tail_u16(work_norm_input, length) ||
        !tail_u32(norm_normalized, length) || !tail_u32(norm_weighted, length) ||
        !tail_u16(latent, length) || !tail_u32(trace_kv, length) ||
        !tail_u32(trace_score, length) || !tail_u32(trace_pooled, length) ||
        !tail_u16(trace_norm_input, length))
      die("production wrote a protected tail");

    if (completed) {
      if (!all_u32(pending_kv[output_slot], 0) ||
          !all_u32(pending_score[output_slot], 0))
        die("completed step did not clear the state with positive zero");
    } else {
      if (!all_u16(latent, kFill16))
        die("even step wrote the latent output");
      if (request.trace &&
          (!all_u32(trace_pooled, kFill32) ||
           !all_u16(trace_norm_input, kFill16)))
        die("even step wrote completed-group trace seams");
    }

    std::string line(kVersion);
    line += " step=";
    line += std::to_string(step);
    line += " next=";
    line += std::to_string(result.next_position);
    line += completed ? " completed=1" : " completed=0";
    segment(line, "pending_kv",
                     std::span<const std::uint32_t>(pending_kv[output_slot]), 8);
    segment(line, "pending_score",
                     std::span<const std::uint32_t>(pending_score[output_slot]), 8);
    if (completed)
      segment(line, "latent",
                       std::span<const std::uint16_t>(latent.data(), length), 4);
    if (request.trace) {
      segment(line, "trace_kv",
                       std::span<const std::uint32_t>(trace_kv.data(), length), 8);
      segment(line, "trace_score",
                       std::span<const std::uint32_t>(trace_score.data(), length), 8);
      if (completed) {
        segment(
            line, "trace_pooled",
            std::span<const std::uint32_t>(trace_pooled.data(), length), 8);
        segment(
            line, "trace_norminput",
            std::span<const std::uint16_t>(trace_norm_input.data(), length), 4);
      }
    }
    response += line;
    response += '\n';

    next_position[output_slot] = result.next_position;
    std::swap(input_slot, output_slot);
  }

  if (checksum(wkv) != wkv_hash || checksum(wgate) != wgate_hash ||
      checksum(norm) != norm_hash)
    die("a read-only tensor changed during the run");
  return response;
}

}  // namespace

int main(int argc, char**) {
  if (argc != 1) die("no command-line arguments are accepted");
  std::ios::sync_with_stdio(false);
  const unsigned initial = _mm_getcsr();
  std::string input(kMaxRequestBytes + 1, '\0');
  std::cin.read(input.data(), static_cast<std::streamsize>(input.size()));
  const std::streamsize count = std::cin.gcount();
  if (count < 0 || static_cast<std::size_t>(count) > kMaxRequestBytes)
    die("request is too large");
  input.resize(static_cast<std::size_t>(count));
  try {
    const Request request = parse(input);
    const std::string response = run(request);
    std::cout << response;
  } catch (const std::exception& error) {
    die(std::string("unexpected failure: ") + error.what());
  }
  if (_mm_getcsr() != initial) die("process changed MXCSR");
  std::cout.flush();
  return std::cout ? 0 : 2;
}
