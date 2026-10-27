// P0051 test-only layer.2 Compressor/compressed-KV history plus final-query
// Full indexer checkpoint executor.
//
// One request per process. All steps thread the real Compressor state and append
// completed compressed-KV index rows to the history. Only the final query
// position p=steps-1 computes qr from the same x and runs the Full indexer.
// Request lines:
//   head op=run test=<0|1> d=<D> l=<L> i=<I> r=<R> h=<H> steps=<N> trace=<0|1> layer=2
//   file <0..10> <absolute-path-as-hex>
//   wkv         bf16    layers.2.attn.compressor.wkv.weight          <file> <offset> <length>
//   wgate       bf16    layers.2.attn.compressor.wgate.weight        <file> <offset> <length>
//   norm        bf16    layers.2.attn.compressor.norm.weight         <file> <offset> <length>
//   wk          bf16    layers.2.attn.indexer.wk.weight              <file> <offset> <length>
//   knorm       bf16    layers.2.attn.indexer.k_norm.weight          <file> <offset> <length>
//   wqa_weight  f8_e4m3 layers.2.attn.wq_a.weight                   <file> <offset> <length>
//   wqa_scale   f8_e8m0 layers.2.attn.wq_a.scale                    <file> <offset> <length>
//   qnorm       bf16    layers.2.attn.q_norm.weight                  <file> <offset> <length>
//   wqb_weight  f8_e4m3 layers.2.attn.indexer.wq_b.weight            <file> <offset> <length>
//   wqb_scale   f8_e8m0 layers.2.attn.indexer.wq_b.scale             <file> <offset> <length>
//   wproj       bf16    layers.2.attn.indexer.weights_proj.weight    <file> <offset> <length>
//   input <step> <D four-hex-digit BF16 tokens>
//
// Response: one header, eleven tensor echoes, one line per step with its state
// (and completed-group latent/rows/location), then one final-query line with qr,
// complete history, formal selection and, when requested, the same-core trace.
// The numerical path is never reimplemented here.

#include "../core/ckpt_exec_support.h"
#include "compressed_kv_detail.h"
#include "compressor_detail.h"
#include "df/attn/compressed_kv.h"
#include "df/attn/compressor.h"
#include "df/attn/full_indexer.h"
#include "df/core/mhc.h"
#include "df/quant/fp8_linear.h"
#include "full_indexer_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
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
namespace core = df::core;
namespace quant = df::quant;
namespace detail = df::attn::detail;
namespace support = df::test::ckpt;

constexpr std::string_view kProgram = "full_indexer_ckpt_exec";
constexpr std::string_view kVersion = "full-indexer-ckpt-v1";
constexpr std::size_t kLayer = 2;
constexpr std::size_t kFiles = 11;
constexpr std::size_t kPad = 8;
constexpr std::size_t kMinSteps = 5;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxRequestBytes = 8u << 20;
constexpr std::size_t kTopk = attn::kFullIndexerTopk;
constexpr std::size_t kGroup = 32;
constexpr std::uint16_t kFill16 = 0x5A5Au;
constexpr std::uint32_t kFill32 = 0x5A5A5A5Au;
constexpr std::uint8_t kFill8 = 0x5Au;

constexpr std::array<std::string_view, kFiles> kKeys = {
    "wkv",       "wgate",      "norm",      "wk",
    "knorm",     "wqa_weight", "wqa_scale", "qnorm",
    "wqb_weight", "wqb_scale", "wproj"};
constexpr std::array<std::string_view, kFiles> kTensorNames = {
    "layers.2.attn.compressor.wkv.weight",
    "layers.2.attn.compressor.wgate.weight",
    "layers.2.attn.compressor.norm.weight",
    "layers.2.attn.indexer.wk.weight",
    "layers.2.attn.indexer.k_norm.weight",
    "layers.2.attn.wq_a.weight",
    "layers.2.attn.wq_a.scale",
    "layers.2.attn.q_norm.weight",
    "layers.2.attn.indexer.wq_b.weight",
    "layers.2.attn.indexer.wq_b.scale",
    "layers.2.attn.indexer.weights_proj.weight"};
constexpr std::array<std::string_view, kFiles> kDtypes = {
    "bf16", "bf16", "bf16", "bf16", "bf16", "f8_e4m3",
    "f8_e8m0", "bf16", "f8_e4m3", "f8_e8m0", "bf16"};

[[noreturn]] void die(const std::string& message) {
  support::die(std::string(kProgram), message);
}

std::string program() { return std::string(kProgram); }

bool is_hex(char value) {
  return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f') ||
         (value >= 'A' && value <= 'F');
}

std::uint64_t decimal(std::string_view text, const char* name) {
  if (text.empty()) die(std::string("empty ") + name);
  for (const char value : text)
    if (value < '0' || value > '9')
      die(std::string("malformed ") + name);
  return support::integer(text, 10, name, program());
}

std::size_t size_number(std::string_view text, const char* name) {
  const std::uint64_t value = decimal(text, name);
  if (value > std::numeric_limits<std::size_t>::max())
    die(std::string(name) + " exceeds size_t");
  return static_cast<std::size_t>(value);
}

std::uint16_t hex_token(std::string_view text) {
  if (text.size() != 4) die("BF16 token must have exactly four hex digits");
  for (const char value : text)
    if (!is_hex(value)) die("BF16 token is not hexadecimal");
  return static_cast<std::uint16_t>(
      support::integer(text, 16, "BF16 token", program()));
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
    const auto value = support::integer(byte, 16, "path byte", program());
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
  bool head_seen = false, op_seen = false, test_seen = false;
  bool trace_seen = false, d_seen = false, l_seen = false, i_seen = false;
  bool r_seen = false, h_seen = false, steps_seen = false, layer_seen = false;
  bool test = false, trace = false;
  std::size_t d = 0, l = 0, i = 0, r = 0, h = 0, steps = 0, layer = 0;
  std::vector<std::string> paths;
  std::array<Tensor, kFiles> tensors;
  std::vector<std::vector<std::uint16_t>> inputs;
};

void set_size(std::size_t& target, bool& seen, std::string_view text,
              const char* name) {
  if (seen) die(std::string("duplicate head field ") + name);
  target = size_number(text, name);
  seen = true;
}

void tensor_line(Tensor& target, const std::vector<std::string_view>& fields,
                 std::string_view expected_dtype,
                 std::string_view expected_name, std::size_t expected_file,
                 const char* key) {
  if (target.seen) die(std::string("duplicate ") + key);
  if (fields.size() != 6) die(std::string(key) + " descriptor field count");
  if (fields[1] != expected_dtype)
    die(std::string(key) + " dtype breaks the fixed binding");
  if (fields[2] != expected_name)
    die(std::string(key) + " tensor name breaks the layers.2 binding");
  const std::size_t file = size_number(fields[3], "file index");
  if (file != expected_file)
    die(std::string(key) + " file index breaks the fixed file binding");
  target.value = {file, size_number(fields[4], "offset"),
                  size_number(fields[5], "length")};
  target.seen = true;
}

void check_head(const Request& request) {
  if (!request.head_seen || !request.op_seen || !request.test_seen ||
      !request.trace_seen || !request.d_seen || !request.l_seen ||
      !request.i_seen || !request.r_seen || !request.h_seen ||
      !request.steps_seen || !request.layer_seen)
    die("head must specify op, test, trace, d, l, i, r, h, steps and layer exactly once");
  if (request.layer != kLayer)
    die("layer must be the fixed layer.2 binding");
  if (request.test) {
    const bool dimensions =
        request.d == 32 && request.r == 32 && request.h == 2 &&
        ((request.l == 96 && request.i == 64) ||
         (request.l == 128 && request.i == 96));
    if (!dimensions)
      die("test=1 fixes d=32 r=32 h=2 and (l,i) in {(96,64),(128,96)}");
  } else if (request.d != attn::kFullIndexerDim ||
             request.l != attn::kCompressorHeadDim ||
             request.i != attn::kFullIndexerIndexHeadDim ||
             request.r != attn::kFullIndexerQRank ||
             request.h != attn::kFullIndexerHeads) {
    die("test=0 fixes d=5120 l=512 i=128 r=1280 h=32");
  }
  if (request.steps < kMinSteps || request.steps > kMaxSteps)
    die("steps must be in [5, 63]");
  if (request.d % kGroup != 0 || request.r % kGroup != 0 ||
      request.l % 16 != 0 || request.l < core::kRopeDim ||
      request.i % kGroup != 0 || request.i < core::kRopeDim ||
      (request.h * request.i) % kGroup != 0)
    die("shape is outside the fixed component domains");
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
      } else if (name == "i") {
        set_size(request.i, request.i_seen, value, "i");
      } else if (name == "r") {
        set_size(request.r, request.r_seen, value, "r");
      } else if (name == "h") {
        set_size(request.h, request.h_seen, value, "h");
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
    check_head(request);
  } else if (key == "file") {
    if (fields.size() != 3) die("file field count");
    const std::size_t index = size_number(fields[1], "file index");
    if (index != request.paths.size())
      die("file indices must be contiguous from zero");
    if (index >= kFiles) die("too many checkpoint files");
    std::string path = path_from_hex(fields[2]);
    if (path.empty() || path.front() != '/')
      die("file path must be absolute");
    request.paths.push_back(std::move(path));
  } else {
    for (std::size_t slot = 0; slot < kFiles; ++slot) {
      if (key == kKeys[slot]) {
        tensor_line(request.tensors[slot], fields, kDtypes[slot],
                    kTensorNames[slot], slot, kKeys[slot].data());
        return;
      }
    }
    if (key == "input") {
      if (!request.d_seen) die("input precedes the head shape");
      if (fields.size() < 2 || fields.size() - 2 != request.d)
        die("input token count does not equal d");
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
}

void check_descriptor(const Tensor& tensor, std::size_t length, bool bf16,
                      const char* name) {
  const support::Descriptor& value = tensor.value;
  if (value.file >= kFiles)
    die(std::string(name) + " file index out of range");
  if (value.length != length)
    die(std::string(name) + " byte length does not match its shape and dtype");
  if (bf16 && (value.offset % 2 != 0 || value.length % 2 != 0))
    die(std::string(name) + " offset and length must be two-byte aligned");
  if (value.offset > std::numeric_limits<std::size_t>::max() - value.length)
    die(std::string(name) + " descriptor overflows size_t");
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
  check_head(request);
  for (std::size_t slot = 0; slot < kFiles; ++slot)
    if (!request.tensors[slot].seen)
      die(std::string("missing checkpoint tensor ") + std::string(kKeys[slot]));
  if (request.paths.size() != kFiles)
    die("exactly eleven checkpoint files are required");
  if (request.inputs.size() != request.steps)
    die("input token line count does not equal steps");

  const std::size_t d = request.d, l = request.l, i = request.i;
  const std::size_t r = request.r, h = request.h;
  const auto mul = [](std::size_t left, std::size_t right) {
    return support::product(left, right, program());
  };
  const std::size_t q_count = mul(h, i);
  const std::size_t wkv_bytes = mul(mul(l, d), 2);
  const std::size_t norm_bytes = mul(l, 2);
  const std::size_t wk_bytes = mul(mul(i, l), 2);
  const std::size_t knorm_bytes = mul(i, 2);
  const std::size_t wqa_weight_bytes = mul(r, d);
  const std::size_t wqa_scale_bytes = mul(r / kGroup, d / kGroup);
  const std::size_t qnorm_bytes = mul(r, 2);
  const std::size_t wqb_weight_bytes = mul(q_count, r);
  const std::size_t wqb_scale_bytes = mul(q_count / kGroup, r / kGroup);
  const std::size_t wproj_bytes = mul(mul(h, d), 2);

  check_descriptor(request.tensors[0], wkv_bytes, true, "wkv.weight");
  check_descriptor(request.tensors[1], wkv_bytes, true, "wgate.weight");
  check_descriptor(request.tensors[2], norm_bytes, true, "norm.weight");
  check_descriptor(request.tensors[3], wk_bytes, true, "indexer.wk.weight");
  check_descriptor(request.tensors[4], knorm_bytes, true,
                   "indexer.k_norm.weight");
  check_descriptor(request.tensors[5], wqa_weight_bytes, false,
                   "wq_a.weight");
  check_descriptor(request.tensors[6], wqa_scale_bytes, false, "wq_a.scale");
  check_descriptor(request.tensors[7], qnorm_bytes, true, "q_norm.weight");
  check_descriptor(request.tensors[8], wqb_weight_bytes, false,
                   "indexer.wq_b.weight");
  check_descriptor(request.tensors[9], wqb_scale_bytes, false,
                   "indexer.wq_b.scale");
  check_descriptor(request.tensors[10], wproj_bytes, true,
                   "indexer.weights_proj.weight");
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

std::span<const std::uint8_t> byte_span(
    const std::vector<support::MappedFile>& files,
    const support::Descriptor& descriptor, const char* name) {
  if (descriptor.file >= files.size())
    die(std::string(name) + ": file index is out of range");
  const support::MappedFile& file = files[descriptor.file];
  if (descriptor.offset > file.size ||
      descriptor.length > file.size - descriptor.offset)
    die(std::string(name) + ": descriptor leaves its file");
  const auto* begin =
      static_cast<const std::uint8_t*>(file.base) + descriptor.offset;
  return {begin, descriptor.length};
}

std::vector<std::uint16_t> bf16_copy(
    const std::vector<support::MappedFile>& files,
    const support::Descriptor& descriptor, const char* name) {
  const auto raw = byte_span(files, descriptor, name);
  if (descriptor.offset % 2 != 0 || descriptor.length % 2 != 0)
    die(std::string(name) + ": BF16 interval is not two-byte aligned");
  std::vector<std::uint16_t> values(descriptor.length / sizeof(std::uint16_t));
  if (!raw.empty()) std::memcpy(values.data(), raw.data(), raw.size());
  return values;
}

std::uint64_t checksum(std::span<const std::byte> values) {
  std::uint64_t hash = 1469598103934665603ull;
  for (const std::byte value : values) {
    hash ^= static_cast<unsigned char>(value);
    hash *= 1099511628211ull;
  }
  return hash;
}

template <class T>
std::uint64_t checksum(std::span<const T> values) {
  return checksum(std::as_bytes(values));
}

template <class T>
bool all_is(const std::vector<T>& values, T fill) {
  return std::all_of(values.begin(), values.end(),
                     [fill](T value) { return value == fill; });
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t prefix, T fill) {
  if (prefix > values.size()) return false;
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                     values.end(), [fill](T value) { return value == fill; });
}

template <class T>
void set_all(std::vector<T>& values, T fill) {
  std::fill(values.begin(), values.end(), fill);
}

template <class T>
std::span<T> whole(std::vector<T>& values) {
  return {values.data(), values.size()};
}

template <class T>
std::span<const T> whole(const std::vector<T>& values) {
  return {values.data(), values.size()};
}

template <class T>
std::span<const T> prefix(const std::vector<T>& values, std::size_t count) {
  if (count > values.size()) die("prefix exceeds its storage");
  return {values.data(), count};
}

template <class T>
std::span<T> prefix(std::vector<T>& values, std::size_t count) {
  if (count > values.size()) die("prefix exceeds its storage");
  return {values.data(), count};
}

std::string identity_line(std::string_view key, std::string_view name,
                          std::string_view dtype, const Tensor& tensor) {
  std::string line(kVersion);
  line += " tensor key=";
  line += key;
  line += " name=";
  line += name;
  line += " dtype=";
  line += dtype;
  line += " file=";
  line += std::to_string(tensor.value.file);
  line += " offset=";
  line += std::to_string(tensor.value.offset);
  line += " length=";
  line += std::to_string(tensor.value.length);
  return line;
}

template <class T>
void segment(std::string& output, std::string_view name,
             std::span<T> values, std::size_t width) {
  constexpr std::string_view alphabet = "0123456789abcdef";
  output += " ; ";
  output += name;
  output += '=';
  const std::size_t hex_digits = width * 2;
  for (const T value : values) {
    const auto bits = static_cast<std::uint32_t>(value);
    for (std::size_t index = hex_digits; index != 0; --index) {
      const auto shift = static_cast<unsigned>((index - 1) * 4);
      output += alphabet[(bits >> shift) & 0xFu];
    }
  }
}

std::string run(const Request& request) {
  const auto files = map_all(request.paths);
  const auto wkv_copy = bf16_copy(files, request.tensors[0].value, "wkv.weight");
  const auto wgate_copy =
      bf16_copy(files, request.tensors[1].value, "wgate.weight");
  const auto norm_copy =
      bf16_copy(files, request.tensors[2].value, "norm.weight");
  const auto wk_copy =
      bf16_copy(files, request.tensors[3].value, "indexer.wk.weight");
  const auto knorm_copy =
      bf16_copy(files, request.tensors[4].value, "indexer.k_norm.weight");
  const auto wqa_weight =
      byte_span(files, request.tensors[5].value, "wq_a.weight");
  const auto wqa_scale =
      byte_span(files, request.tensors[6].value, "wq_a.scale");
  const auto qnorm_copy =
      bf16_copy(files, request.tensors[7].value, "q_norm.weight");
  const auto wqb_weight =
      byte_span(files, request.tensors[8].value, "indexer.wq_b.weight");
  const auto wqb_scale =
      byte_span(files, request.tensors[9].value, "indexer.wq_b.scale");
  const auto wproj_copy = bf16_copy(files, request.tensors[10].value,
                                    "indexer.weights_proj.weight");

  const auto wkv =
      std::span<const std::uint16_t>(wkv_copy.data(), wkv_copy.size());
  const auto wgate =
      std::span<const std::uint16_t>(wgate_copy.data(), wgate_copy.size());
  const auto norm =
      std::span<const std::uint16_t>(norm_copy.data(), norm_copy.size());
  const auto wk =
      std::span<const std::uint16_t>(wk_copy.data(), wk_copy.size());
  const auto knorm =
      std::span<const std::uint16_t>(knorm_copy.data(), knorm_copy.size());
  const auto qnorm =
      std::span<const std::uint16_t>(qnorm_copy.data(), qnorm_copy.size());
  const auto wproj =
      std::span<const std::uint16_t>(wproj_copy.data(), wproj_copy.size());

  const auto mapped = [&](std::size_t slot) {
    return byte_span(files, request.tensors[slot].value,
                     kTensorNames[slot].data());
  };
  const std::array<std::uint64_t, kFiles> hashes = {
      checksum(mapped(0)),  checksum(mapped(1)),  checksum(mapped(2)),
      checksum(mapped(3)),  checksum(mapped(4)),  checksum(mapped(5)),
      checksum(mapped(6)),  checksum(mapped(7)),  checksum(mapped(8)),
      checksum(mapped(9)),  checksum(mapped(10))};

  const std::size_t d = request.d, l = request.l, i = request.i;
  const std::size_t r = request.r, h = request.h;
  const std::size_t q_count = h * i;
  const std::size_t main_packed = l / 2;
  const std::size_t main_scales = l / 16;
  const std::size_t index_packed = i / 2;
  const std::size_t index_scales = i / kGroup;
  const std::size_t rope = core::kRopeDim;
  const std::size_t final_position = request.steps - 1;
  const std::size_t history_rows = request.steps / 2;
  const std::size_t selected_count = std::min(kTopk, history_rows);

  std::string response(kVersion);
  response += " request layer=";
  response += std::to_string(kLayer);
  response += " test=";
  response += request.test ? "1" : "0";
  response += " d=";
  response += std::to_string(d);
  response += " l=";
  response += std::to_string(l);
  response += " i=";
  response += std::to_string(i);
  response += " r=";
  response += std::to_string(r);
  response += " h=";
  response += std::to_string(h);
  response += " steps=";
  response += std::to_string(request.steps);
  response += " trace=";
  response += request.trace ? "1" : "0";
  response += '\n';
  for (std::size_t slot = 0; slot < kFiles; ++slot) {
    response += identity_line(kKeys[slot], kTensorNames[slot], kDtypes[slot],
                              request.tensors[slot]);
    response += '\n';
  }

  std::array<std::vector<std::uint32_t>, 2> pending_kv;
  std::array<std::vector<std::uint32_t>, 2> pending_score;
  std::array<std::uint32_t, 2> next_position{0, 0};
  for (std::size_t slot = 0; slot < 2; ++slot) {
    pending_kv[slot].assign(l, 0);
    pending_score[slot].assign(l, 0);
  }

  std::vector<std::uint32_t> comp_kv(l + kPad);
  std::vector<std::uint32_t> comp_score(l + kPad);
  std::vector<std::uint32_t> comp_pooled(l + kPad);
  std::vector<std::uint16_t> comp_norm_input(l + kPad);
  std::vector<std::uint32_t> comp_norm_normalized(l + kPad);
  std::vector<std::uint32_t> comp_norm_weighted(l + kPad);
  std::vector<std::uint16_t> latent(l + kPad);

  std::vector<std::uint32_t> kv_accumulator(i + kPad);
  std::vector<std::uint32_t> kv_norm_normalized(i + kPad);
  std::vector<std::uint32_t> kv_norm_weighted(i + kPad);
  std::vector<std::uint32_t> kv_index_rope(rope + kPad);
  std::vector<std::uint32_t> kv_main_rope(rope + kPad);
  std::vector<std::uint16_t> kv_index_projected(i + kPad);
  std::vector<std::uint16_t> kv_index_normalized(i + kPad);
  std::vector<std::uint16_t> kv_index_rotated(i + kPad);
  std::vector<std::uint16_t> kv_main_rotated(l + kPad);
  std::vector<std::uint8_t> staged_main_packed(main_packed + kPad);
  std::vector<std::uint8_t> staged_main_scales(main_scales + kPad);
  std::vector<std::uint8_t> staged_index_packed(index_packed + kPad);
  std::vector<std::uint8_t> staged_index_scales(index_scales + kPad);
  std::vector<std::uint8_t> out_main_packed(main_packed + kPad);
  std::vector<std::uint8_t> out_main_scales(main_scales + kPad);
  std::vector<std::uint8_t> out_index_packed(index_packed + kPad);
  std::vector<std::uint8_t> out_index_scales(index_scales + kPad);

  std::vector<std::uint8_t> history_packed;
  std::vector<std::uint8_t> history_scales;
  history_packed.reserve(history_rows * index_packed);
  history_scales.reserve(history_rows * index_scales);

  const attn::CompressorParams compressor_params{wkv, wgate, norm};
  const detail::CompressorShape compressor_shape{d, l};
  const attn::CompressedKvParams compressed_params{wk, knorm};
  const detail::CompressedKvShape compressed_shape{l, i};
  attn::CompressedKvRows compressed_out{whole(out_main_packed),
                                       whole(out_main_scales),
                                       whole(out_index_packed),
                                       whole(out_index_scales)};
  attn::CompressedKvWorkspace compressed_work{};
  compressed_work.wk = {whole(kv_accumulator)};
  compressed_work.k_norm = {whole(kv_norm_normalized),
                            whole(kv_norm_weighted)};
  compressed_work.index_rope = {whole(kv_index_rope)};
  compressed_work.main_rope = {whole(kv_main_rope)};
  compressed_work.index_projected_bf16 = whole(kv_index_projected);
  compressed_work.index_normalized_bf16 = whole(kv_index_normalized);
  compressed_work.index_rotated_bf16 = whole(kv_index_rotated);
  compressed_work.main_rotated_bf16 = whole(kv_main_rotated);
  compressed_work.staged = {whole(staged_main_packed),
                            whole(staged_main_scales),
                            whole(staged_index_packed),
                            whole(staged_index_scales)};

  std::size_t input_slot = 0;
  std::size_t output_slot = 1;
  for (std::size_t step = 0; step < request.steps; ++step) {
    set_all(pending_kv[output_slot], kFill32);
    set_all(pending_score[output_slot], kFill32);
    set_all(comp_kv, kFill32);
    set_all(comp_score, kFill32);
    set_all(comp_pooled, kFill32);
    set_all(comp_norm_input, kFill16);
    set_all(comp_norm_normalized, kFill32);
    set_all(comp_norm_weighted, kFill32);
    set_all(latent, kFill16);
    set_all(kv_accumulator, kFill32);
    set_all(kv_norm_normalized, kFill32);
    set_all(kv_norm_weighted, kFill32);
    set_all(kv_index_rope, kFill32);
    set_all(kv_main_rope, kFill32);
    set_all(kv_index_projected, kFill16);
    set_all(kv_index_normalized, kFill16);
    set_all(kv_index_rotated, kFill16);
    set_all(kv_main_rotated, kFill16);
    set_all(staged_main_packed, kFill8);
    set_all(staged_main_scales, kFill8);
    set_all(staged_index_packed, kFill8);
    set_all(staged_index_scales, kFill8);
    set_all(out_main_packed, kFill8);
    set_all(out_main_scales, kFill8);
    set_all(out_index_packed, kFill8);
    set_all(out_index_scales, kFill8);

    const std::vector<std::uint16_t> input_snapshot = request.inputs[step];
    const std::vector<std::uint32_t> kv_snapshot = pending_kv[input_slot];
    const std::vector<std::uint32_t> score_snapshot =
        pending_score[input_slot];

    const attn::CompressorStateIn state{
        next_position[input_slot], prefix(pending_kv[input_slot], l),
        prefix(pending_score[input_slot], l)};
    const attn::CompressorStateOut next_state{
        prefix(pending_kv[output_slot], l),
        prefix(pending_score[output_slot], l)};
    attn::CompressorWorkspace compressor_work{};
    compressor_work.kv_projected_bits = whole(comp_kv);
    compressor_work.score_projected_bits = whole(comp_score);
    compressor_work.pooled_bits = whole(comp_pooled);
    compressor_work.norm_input_bf16 = whole(comp_norm_input);
    compressor_work.norm = {whole(comp_norm_normalized),
                            whole(comp_norm_weighted)};

    const auto input = std::span<const std::uint16_t>(request.inputs[step]);
    const auto position = static_cast<std::uint32_t>(step);
    attn::CompressorStep result{};
    const support::Outcome compressor_outcome = support::guarded(
        [&] {
          if (request.test)
            result = detail::evaluate_compressor_step(
                input, position, state, compressor_params, next_state,
                compressor_work, whole(latent), nullptr, compressor_shape);
          else
            result = attn::compressor_step(input, position, state,
                                           compressor_params, next_state,
                                           compressor_work, whole(latent));
        },
        std::string(kProgram));
    if (compressor_outcome.kind != support::Outcome::ok)
      die(std::string("Compressor rejected the step: ") +
          support::kind_name(compressor_outcome.kind) + ": " +
          compressor_outcome.message);

    if (result.next_position != step + 1)
      die("Compressor returned the wrong next position");
    const bool completed = step % attn::kCompressorRatio == 1;
    if (result.completed != completed)
      die("Compressor returned the wrong completed flag");
    if (request.inputs[step] != input_snapshot)
      die("Compressor changed an input token");
    if (pending_kv[input_slot] != kv_snapshot ||
        pending_score[input_slot] != score_snapshot)
      die("Compressor changed the incoming state");

    if (!tail_is(comp_kv, l, kFill32) ||
        !tail_is(comp_score, l, kFill32))
      die("Compressor wrote a workspace tail");
    if (completed) {
      if (!all_is(pending_kv[output_slot], std::uint32_t{0}) ||
          !all_is(pending_score[output_slot], std::uint32_t{0}))
        die("completed step did not clear the state with positive zero");
      if (!tail_is(comp_pooled, l, kFill32) ||
          !tail_is(comp_norm_input, l, kFill16) ||
          !tail_is(comp_norm_normalized, l, kFill32) ||
          !tail_is(comp_norm_weighted, l, kFill32) ||
          !tail_is(latent, l, kFill16))
        die("Compressor wrote a completed-group workspace tail");
    } else {
      if (!all_is(comp_pooled, kFill32) ||
          !all_is(comp_norm_input, kFill16) ||
          !all_is(comp_norm_normalized, kFill32) ||
          !all_is(comp_norm_weighted, kFill32) ||
          !all_is(latent, kFill16))
        die("pending step wrote completed-group workspace or latent");
    }

    attn::CompressedKvLocation location{};
    if (completed) {
      const support::Outcome kv_outcome = support::guarded(
          [&] {
            if (request.test)
              location = detail::evaluate_compressed_kv(
                  prefix(latent, l), position, compressed_params,
                  compressed_work, compressed_out, nullptr, compressed_shape);
            else
              location = attn::compressed_kv(
                  prefix(latent, l), position, compressed_params,
                  compressed_work, compressed_out);
          },
          std::string(kProgram));
      if (kv_outcome.kind != support::Outcome::ok)
        die(std::string("compressed KV rejected the completed group: ") +
            support::kind_name(kv_outcome.kind) + ": " + kv_outcome.message);
      if (location.group_start_position != step - 1 ||
          location.cache_slot != step / attn::kCompressorRatio)
        die("compressed KV returned the wrong location");

      if (!tail_is(kv_accumulator, i, kFill32) ||
          !tail_is(kv_norm_normalized, i, kFill32) ||
          !tail_is(kv_norm_weighted, i, kFill32) ||
          !tail_is(kv_index_rope, rope, kFill32) ||
          !tail_is(kv_main_rope, rope, kFill32) ||
          !tail_is(kv_index_projected, i, kFill16) ||
          !tail_is(kv_index_normalized, i, kFill16) ||
          !tail_is(kv_index_rotated, i, kFill16) ||
          !tail_is(kv_main_rotated, l, kFill16) ||
          !tail_is(staged_main_packed, main_packed, kFill8) ||
          !tail_is(staged_main_scales, main_scales, kFill8) ||
          !tail_is(staged_index_packed, index_packed, kFill8) ||
          !tail_is(staged_index_scales, index_scales, kFill8) ||
          !tail_is(out_main_packed, main_packed, kFill8) ||
          !tail_is(out_main_scales, main_scales, kFill8) ||
          !tail_is(out_index_packed, index_packed, kFill8) ||
          !tail_is(out_index_scales, index_scales, kFill8))
        die("compressed KV wrote a workspace or output tail");

      if (history_packed.size() != location.cache_slot * index_packed ||
          history_scales.size() != location.cache_slot * index_scales)
        die("history row progression differs from the compressed slot");
      history_packed.insert(history_packed.end(), out_index_packed.begin(),
                            out_index_packed.begin() +
                                static_cast<std::ptrdiff_t>(index_packed));
      history_scales.insert(history_scales.end(), out_index_scales.begin(),
                            out_index_scales.begin() +
                                static_cast<std::ptrdiff_t>(index_scales));
    } else {
      if (!all_is(kv_accumulator, kFill32) ||
          !all_is(kv_norm_normalized, kFill32) ||
          !all_is(kv_norm_weighted, kFill32) ||
          !all_is(kv_index_rope, kFill32) ||
          !all_is(kv_main_rope, kFill32) ||
          !all_is(kv_index_projected, kFill16) ||
          !all_is(kv_index_normalized, kFill16) ||
          !all_is(kv_index_rotated, kFill16) ||
          !all_is(kv_main_rotated, kFill16) ||
          !all_is(staged_main_packed, kFill8) ||
          !all_is(staged_main_scales, kFill8) ||
          !all_is(staged_index_packed, kFill8) ||
          !all_is(staged_index_scales, kFill8) ||
          !all_is(out_main_packed, kFill8) ||
          !all_is(out_main_scales, kFill8) ||
          !all_is(out_index_packed, kFill8) ||
          !all_is(out_index_scales, kFill8))
        die("pending step wrote a compressed-KV output or workspace");
      if (!tail_is(latent, l, kFill16))
        die("pending step wrote a latent tail");
    }

    std::string line(kVersion);
    line += " step=";
    line += std::to_string(step);
    line += " next=";
    line += std::to_string(result.next_position);
    line += completed ? " completed=1" : " completed=0";
    line += " rows=";
    line += std::to_string((step + 1) / attn::kCompressorRatio);
    if (completed) {
      line += " start=";
      line += std::to_string(step - 1);
      line += " slot=";
      line += std::to_string(step / attn::kCompressorRatio);
    }
    segment(line, "pending_kv", prefix(pending_kv[output_slot], l), 4);
    segment(line, "pending_score", prefix(pending_score[output_slot], l), 4);
    if (completed) {
      segment(line, "latent", prefix(latent, l), 2);
      segment(line, "main_packed", prefix(out_main_packed, main_packed), 1);
      segment(line, "main_scales", prefix(out_main_scales, main_scales), 1);
      segment(line, "index_packed", prefix(out_index_packed, index_packed), 1);
      segment(line, "index_scales", prefix(out_index_scales, index_scales), 1);
    }
    response += line;
    response += '\n';

    next_position[output_slot] = result.next_position;
    std::swap(input_slot, output_slot);
  }

  if (history_packed.size() != history_rows * index_packed ||
      history_scales.size() != history_rows * index_scales)
    die("completed history size does not match the final query position");

  std::vector<std::uint8_t> qr_codes(d + kPad);
  std::vector<std::uint8_t> qr_input_scales(d / kGroup + kPad);
  std::vector<std::uint16_t> q_a(r + kPad);
  std::vector<std::uint16_t> qr(r + kPad);
  std::vector<std::uint32_t> q_norm_normalized(r + kPad);
  std::vector<std::uint32_t> q_norm_weighted(r + kPad);
  set_all(qr_codes, kFill8);
  set_all(qr_input_scales, kFill8);
  set_all(q_a, kFill16);
  set_all(qr, kFill16);
  set_all(q_norm_normalized, kFill32);
  set_all(q_norm_weighted, kFill32);

  const auto final_x =
      std::span<const std::uint16_t>(request.inputs[final_position]);
  const std::vector<std::uint16_t> final_x_snapshot = request.inputs[final_position];
  const support::Outcome qr_outcome = support::guarded(
      [&] {
        quant::fp8_linear(
            final_x,
            quant::Fp8Matrix{r, d, wqa_weight, wqa_scale},
            quant::Fp8LinearWorkspace{whole(qr_codes), whole(qr_input_scales)},
            whole(q_a));
        core::rms_norm(prefix(q_a, r), qnorm,
                       core::RmsNormWorkspace{whole(q_norm_normalized),
                                              whole(q_norm_weighted)},
                       whole(qr));
      },
      std::string(kProgram));
  if (qr_outcome.kind != support::Outcome::ok)
    die(std::string("qr production rejected the final query: ") +
        support::kind_name(qr_outcome.kind) + ": " + qr_outcome.message);
  if (request.inputs[final_position] != final_x_snapshot)
    die("qr production changed the final query input");
  if (!tail_is(qr_codes, d, kFill8) ||
      !tail_is(qr_input_scales, d / kGroup, kFill8) ||
      !tail_is(q_a, r, kFill16) || !tail_is(qr, r, kFill16) ||
      !tail_is(q_norm_normalized, r, kFill32) ||
      !tail_is(q_norm_weighted, r, kFill32))
    die("qr production wrote a workspace tail");

  std::vector<std::uint8_t> fi_codes(r + kPad);
  std::vector<std::uint8_t> fi_scales(r / kGroup + kPad);
  std::vector<std::uint32_t> fi_accumulator(h + kPad);
  std::vector<std::uint32_t> fi_rope(rope + kPad);
  std::vector<std::uint16_t> fi_projected(q_count + kPad);
  std::vector<std::uint16_t> fi_rotated(q_count + kPad);
  std::vector<std::uint16_t> fi_reconstructed(q_count + kPad);
  std::vector<std::uint8_t> fi_packed(q_count / 2 + kPad);
  std::vector<std::uint8_t> fi_q_scales(q_count / kGroup + kPad);
  std::vector<std::uint16_t> fi_weights_projected(h + kPad);
  std::vector<std::uint16_t> fi_weights_scaled(h + kPad);
  std::vector<std::uint16_t> fi_k_row(i + kPad);
  std::vector<std::uint16_t> fi_score(history_rows + kPad);
  std::vector<std::int32_t> fi_selected(selected_count + kPad);
  std::vector<std::int32_t> fi_out(selected_count + kPad);
  std::vector<std::uint16_t> tr_projected(q_count + kPad);
  std::vector<std::uint16_t> tr_rotated(q_count + kPad);
  std::vector<std::uint8_t> tr_packed(q_count / 2 + kPad);
  std::vector<std::uint8_t> tr_scales(q_count / kGroup + kPad);
  std::vector<std::uint16_t> tr_weights_projected(h + kPad);
  std::vector<std::uint16_t> tr_weights_scaled(h + kPad);
  std::vector<std::uint16_t> tr_score(history_rows + kPad);
  set_all(fi_codes, kFill8);
  set_all(fi_scales, kFill8);
  set_all(fi_accumulator, kFill32);
  set_all(fi_rope, kFill32);
  set_all(fi_projected, kFill16);
  set_all(fi_rotated, kFill16);
  set_all(fi_reconstructed, kFill16);
  set_all(fi_packed, kFill8);
  set_all(fi_q_scales, kFill8);
  set_all(fi_weights_projected, kFill16);
  set_all(fi_weights_scaled, kFill16);
  set_all(fi_k_row, kFill16);
  set_all(fi_score, kFill16);
  set_all(fi_selected, static_cast<std::int32_t>(kFill32));
  set_all(fi_out, static_cast<std::int32_t>(kFill32));
  set_all(tr_projected, kFill16);
  set_all(tr_rotated, kFill16);
  set_all(tr_packed, kFill8);
  set_all(tr_scales, kFill8);
  set_all(tr_weights_projected, kFill16);
  set_all(tr_weights_scaled, kFill16);
  set_all(tr_score, kFill16);

  attn::FullIndexerWorkspace panel{};
  panel.q_projection.input_codes = whole(fi_codes);
  panel.q_projection.input_scales = whole(fi_scales);
  panel.weights_projection.accumulator_bits = whole(fi_accumulator);
  panel.q_rope.rotated_bits = whole(fi_rope);
  panel.q_projected_bf16 = whole(fi_projected);
  panel.q_rotated_bf16 = whole(fi_rotated);
  panel.q_reconstructed_bf16 = whole(fi_reconstructed);
  panel.q_packed = whole(fi_packed);
  panel.q_scales = whole(fi_q_scales);
  panel.weights_projected_bf16 = whole(fi_weights_projected);
  panel.weights_scaled_bf16 = whole(fi_weights_scaled);
  panel.k_row_bf16 = whole(fi_k_row);
  panel.score_bf16 = whole(fi_score);
  panel.selected = whole(fi_selected);

  const attn::FullIndexerHistory history{
      prefix(history_packed, history_packed.size()),
      prefix(history_scales, history_scales.size())};
  const attn::FullIndexerParams params{
      quant::Fp8Matrix{q_count, r, wqb_weight, wqb_scale}, wproj};
  const detail::FullIndexerShape shape{d, r, h, i};
  const auto qr_input = prefix(qr, r);
  const auto out_span = whole(fi_out);
  const std::vector<std::uint8_t> history_packed_snapshot = history_packed;
  const std::vector<std::uint8_t> history_scales_snapshot = history_scales;

  std::size_t emitted = 0;
  const support::Outcome indexer_outcome = support::guarded(
      [&] {
        if (request.trace) {
          const detail::FullIndexerTrace trace{
              whole(tr_projected), whole(tr_rotated), whole(tr_packed),
              whole(tr_scales), whole(tr_weights_projected),
              whole(tr_weights_scaled), whole(tr_score)};
          emitted = detail::trace_full_indexer(
              final_x, qr_input, static_cast<std::uint32_t>(final_position),
              history, params, panel, out_span, trace, shape);
        } else if (request.test) {
          emitted = detail::evaluate_full_indexer(
              final_x, qr_input, static_cast<std::uint32_t>(final_position),
              history, params, panel, out_span, nullptr, shape);
        } else {
          emitted = attn::full_indexer(
              final_x, qr_input, static_cast<std::uint32_t>(final_position),
              history, params, panel, out_span);
        }
      },
      std::string(kProgram));
  if (indexer_outcome.kind != support::Outcome::ok)
    die(std::string("Full indexer rejected the final query: ") +
        support::kind_name(indexer_outcome.kind) + ": " +
        indexer_outcome.message);
  if (emitted != selected_count)
    die("Full indexer returned the wrong selected count");
  if (history_packed != history_packed_snapshot ||
      history_scales != history_scales_snapshot)
    die("Full indexer changed the history");

  if (!tail_is(fi_codes, r, kFill8) ||
      !tail_is(fi_scales, r / kGroup, kFill8) ||
      !tail_is(fi_accumulator, h, kFill32) ||
      !tail_is(fi_rope, rope, kFill32) ||
      !tail_is(fi_projected, q_count, kFill16) ||
      !tail_is(fi_rotated, q_count, kFill16) ||
      !tail_is(fi_reconstructed, q_count, kFill16) ||
      !tail_is(fi_packed, q_count / 2, kFill8) ||
      !tail_is(fi_q_scales, q_count / kGroup, kFill8) ||
      !tail_is(fi_weights_projected, h, kFill16) ||
      !tail_is(fi_weights_scaled, h, kFill16) ||
      !tail_is(fi_k_row, i, kFill16) ||
      !tail_is(fi_score, history_rows, kFill16) ||
      !tail_is(fi_selected, selected_count, static_cast<std::int32_t>(kFill32)) ||
      !tail_is(fi_out, emitted, static_cast<std::int32_t>(kFill32)))
    die("Full indexer wrote a workspace or output tail");
  if (request.trace) {
    if (!tail_is(tr_projected, q_count, kFill16) ||
        !tail_is(tr_rotated, q_count, kFill16) ||
        !tail_is(tr_packed, q_count / 2, kFill8) ||
        !tail_is(tr_scales, q_count / kGroup, kFill8) ||
        !tail_is(tr_weights_projected, h, kFill16) ||
        !tail_is(tr_weights_scaled, h, kFill16) ||
        !tail_is(tr_score, history_rows, kFill16))
      die("Full indexer wrote a trace tail");
  } else if (!all_is(tr_projected, kFill16) ||
             !all_is(tr_rotated, kFill16) ||
             !all_is(tr_packed, kFill8) ||
             !all_is(tr_scales, kFill8) ||
             !all_is(tr_weights_projected, kFill16) ||
             !all_is(tr_weights_scaled, kFill16) ||
             !all_is(tr_score, kFill16)) {
    die("ordinary Full indexer wrote trace observations");
  }

  std::string line(kVersion);
  line += " query=";
  line += std::to_string(final_position);
  line += " rows=";
  line += std::to_string(history_rows);
  line += " n=";
  line += std::to_string(emitted);
  segment(line, "qr_bf16", prefix(qr, r), 2);
  segment(line, "history_packed", whole(history_packed), 1);
  segment(line, "history_scales", whole(history_scales), 1);
  segment(line, "selected", prefix(fi_out, emitted), 4);
  if (request.trace) {
    segment(line, "q_projected_bf16", prefix(tr_projected, q_count), 2);
    segment(line, "q_rotated_bf16", prefix(tr_rotated, q_count), 2);
    segment(line, "q_packed", prefix(tr_packed, q_count / 2), 1);
    segment(line, "q_scales", prefix(tr_scales, q_count / kGroup), 1);
    segment(line, "weights_projected_bf16", prefix(tr_weights_projected, h), 2);
    segment(line, "weights_scaled_bf16", prefix(tr_weights_scaled, h), 2);
    segment(line, "score_bf16", prefix(tr_score, history_rows), 2);
  }
  response += line;
  response += '\n';

  const std::array<std::uint64_t, kFiles> after = {
      checksum(mapped(0)),  checksum(mapped(1)),  checksum(mapped(2)),
      checksum(mapped(3)),  checksum(mapped(4)),  checksum(mapped(5)),
      checksum(mapped(6)),  checksum(mapped(7)),  checksum(mapped(8)),
      checksum(mapped(9)),  checksum(mapped(10))};
  if (after != hashes)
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
    if (_mm_getcsr() != initial) die("process changed MXCSR");
    std::cout << response;
  } catch (const std::exception& error) {
    die(std::string("unexpected failure: ") + error.what());
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
