// P0050 test-only full-model Compressor plus compressed-KV checkpoint executor.
//
// One request per process; every step runs in that process. Paths are hex
// encoded absolute byte strings. Request lines:
//   head op=run test=<0|1> d=<D> l=<L> i=<I> steps=<N> trace=<0|1> layer=2
//   file <0..4> <absolute-path-as-hex>
//   wkv   bf16 layers.2.attn.compressor.wkv.weight    <file> <offset> <length>
//   wgate bf16 layers.2.attn.compressor.wgate.weight  <file> <offset> <length>
//   norm  bf16 layers.2.attn.compressor.norm.weight   <file> <offset> <length>
//   wk    bf16 layers.2.attn.indexer.wk.weight        <file> <offset> <length>
//   knorm bf16 layers.2.attn.indexer.k_norm.weight    <file> <offset> <length>
//   input <token-index> <D four-hex-digit BF16 tokens>
//
// The Compressor state is threaded unchanged through all steps. Its latent is
// sent to the compressed-KV entry only on completed groups. The test=0 ordinary
// path uses the two public entries; trace requests and bounded test shapes use
// the private same-core entries. The numerical path is never reimplemented here.

#include "../core/ckpt_exec_support.h"
#include "compressed_kv_detail.h"
#include "compressor_detail.h"
#include "df/attn/compressed_kv.h"
#include "df/attn/compressor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <type_traits>
#include <utility>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;
namespace support = df::test::ckpt;

constexpr std::string_view kProgram = "compressed_kv_ckpt_exec";
constexpr std::string_view kVersion = "compressed-kv-ckpt-v1";
constexpr std::size_t kLayer = 2;
constexpr std::size_t kFiles = 5;
constexpr std::size_t kPad = 8;
constexpr std::size_t kMaxTestDim = 8;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxRequestBytes = 8u << 20;
constexpr std::uint16_t kFill16 = 0x5A5Au;
constexpr std::uint32_t kFill32 = 0x5A5A5A5Au;
constexpr std::uint8_t kFill8 = 0x5Au;

constexpr std::array<std::string_view, 5> kTensorNames = {
    "layers.2.attn.compressor.wkv.weight",
    "layers.2.attn.compressor.wgate.weight",
    "layers.2.attn.compressor.norm.weight",
    "layers.2.attn.indexer.wk.weight",
    "layers.2.attn.indexer.k_norm.weight"};

[[noreturn]] void die(const std::string& message) {
  support::die(std::string(kProgram), message);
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
    const auto value =
        support::integer(byte, 16, "path byte", std::string(kProgram));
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
  bool steps_seen = false, layer_seen = false;
  bool test = false, trace = false;
  std::size_t d = 0, l = 0, i = 0, steps = 0, layer = 0;
  std::vector<std::string> paths;
  std::array<Tensor, 5> tensors;
  std::vector<std::vector<std::uint16_t>> inputs;
};

void set_size(std::size_t& target, bool& seen, std::string_view text,
              const char* name) {
  if (seen) die(std::string("duplicate head field ") + name);
  target = size_number(text, name);
  seen = true;
}

void tensor_line(Tensor& target, const std::vector<std::string_view>& fields,
                 std::string_view expected_name, std::size_t expected_file,
                 const char* key) {
  if (target.seen) die(std::string("duplicate ") + key);
  if (fields.size() != 6) die(std::string(key) + " descriptor field count");
  if (fields[1] != "bf16") die(std::string(key) + " dtype must be bf16");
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
      !request.i_seen || !request.steps_seen || !request.layer_seen)
    die("head must specify op, test, trace, d, l, i, steps and layer exactly once");
  if (request.layer != kLayer)
    die("layer must be the fixed layer.2 binding");
  if (request.test) {
    if (request.d == 0 || request.d > kMaxTestDim)
      die("test=1 requires 1 <= d <= 8");
    if (request.l != 64 && request.l != 96 && request.l != 128)
      die("test=1 requires l in {64,96,128}");
    if (request.i != 64 && request.i != 96 && request.i != 128)
      die("test=1 requires i in {64,96,128}");
  } else if (request.d != attn::kCompressorDim ||
             request.l != attn::kCompressorHeadDim ||
             request.i != attn::kCompressedKvIndexHeadDim) {
    die("test=0 fixes d=5120, l=512 and i=128");
  }
  if (request.steps == 0 || request.steps > kMaxSteps)
    die("steps must be in [1, 63]");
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
  } else if (key == "wkv") {
    tensor_line(request.tensors[0], fields, kTensorNames[0], 0, "wkv");
  } else if (key == "wgate") {
    tensor_line(request.tensors[1], fields, kTensorNames[1], 1, "wgate");
  } else if (key == "norm") {
    tensor_line(request.tensors[2], fields, kTensorNames[2], 2, "norm");
  } else if (key == "wk") {
    tensor_line(request.tensors[3], fields, kTensorNames[3], 3, "wk");
  } else if (key == "knorm") {
    tensor_line(request.tensors[4], fields, kTensorNames[4], 4, "knorm");
  } else if (key == "input") {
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

void check_descriptor(const Tensor& tensor, std::size_t length,
                      const char* name) {
  const support::Descriptor& value = tensor.value;
  if (value.file >= kFiles) die(std::string(name) + " file index out of range");
  if (value.length != length)
    die(std::string(name) + " byte length does not match its shape and dtype");
  if (value.offset % 2 != 0 || value.length % 2 != 0)
    die(std::string(name) + " offset and length must be two-byte aligned");
  if (value.offset > static_cast<std::size_t>(-1) - value.length)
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
  for (const Tensor& tensor : request.tensors)
    if (!tensor.seen) die("all five checkpoint tensors are required");
  if (request.paths.size() != kFiles)
    die("exactly five checkpoint files are required");
  if (request.inputs.size() != request.steps)
    die("input token line count does not equal steps");

  const std::size_t projection =
      support::product(request.l, request.d, std::string(kProgram));
  const std::size_t weight_bytes =
      support::product(projection, 2, std::string(kProgram));
  const std::size_t norm_bytes =
      support::product(request.l, 2, std::string(kProgram));
  const std::size_t index_projection =
      support::product(request.i, request.l, std::string(kProgram));
  const std::size_t index_weight_bytes =
      support::product(index_projection, 2, std::string(kProgram));
  const std::size_t index_norm_bytes =
      support::product(request.i, 2, std::string(kProgram));
  check_descriptor(request.tensors[0], weight_bytes, "wkv.weight");
  check_descriptor(request.tensors[1], weight_bytes, "wgate.weight");
  check_descriptor(request.tensors[2], norm_bytes, "norm.weight");
  check_descriptor(request.tensors[3], index_weight_bytes, "indexer.wk.weight");
  check_descriptor(request.tensors[4], index_norm_bytes,
                   "indexer.k_norm.weight");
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

template <class T>
bool all_is(std::span<T> values, std::remove_const_t<T> fill) {
  return std::all_of(values.begin(), values.end(),
                     [fill](T value) { return value == fill; });
}

template <class T>
bool tail_is(std::span<T> values, std::size_t prefix, std::remove_const_t<T> fill) {
  if (prefix > values.size()) return false;
  return all_is(values.subspan(prefix), fill);
}

template <class T>
void set_all(std::span<T> values, T fill) {
  std::fill(values.begin(), values.end(), fill);
}

template <class T>
std::span<T> whole(std::vector<T>& values) {
  return {values.data(), values.size()};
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
             std::span<T> values, std::size_t digits) {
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
  const auto wkv = bf16_span(files, request.tensors[0].value, "wkv.weight");
  const auto wgate =
      bf16_span(files, request.tensors[1].value, "wgate.weight");
  const auto norm = bf16_span(files, request.tensors[2].value, "norm.weight");
  const auto wk = bf16_span(files, request.tensors[3].value, "indexer.wk.weight");
  const auto knorm =
      bf16_span(files, request.tensors[4].value, "indexer.k_norm.weight");
  const std::uint64_t wkv_hash = checksum(wkv);
  const std::uint64_t wgate_hash = checksum(wgate);
  const std::uint64_t norm_hash = checksum(norm);
  const std::uint64_t wk_hash = checksum(wk);
  const std::uint64_t knorm_hash = checksum(knorm);

  const std::size_t head = request.l;
  const std::size_t index = request.i;
  const std::size_t main_packed = head / 2;
  const std::size_t main_scales = head / 16;
  const std::size_t index_packed = index / 2;
  const std::size_t index_scales = index / 32;
  const std::size_t rope = df::core::kRopeDim;

  std::array<std::vector<std::uint32_t>, 2> pending_kv;
  std::array<std::vector<std::uint32_t>, 2> pending_score;
  std::array<std::uint32_t, 2> next_position{0, 0};
  for (std::size_t slot = 0; slot < 2; ++slot) {
    pending_kv[slot].assign(head, 0);
    pending_score[slot].assign(head, 0);
  }

  std::vector<std::uint32_t> work_kv(head + kPad);
  std::vector<std::uint32_t> work_score(head + kPad);
  std::vector<std::uint32_t> work_pooled(head + kPad);
  std::vector<std::uint16_t> work_norm_input(head + kPad);
  std::vector<std::uint32_t> norm_normalized(head + kPad);
  std::vector<std::uint32_t> norm_weighted(head + kPad);
  std::vector<std::uint16_t> latent(head + kPad);

  std::vector<std::uint32_t> kv_accumulator(index + kPad);
  std::vector<std::uint32_t> kv_norm_normalized(index + kPad);
  std::vector<std::uint32_t> kv_norm_weighted(index + kPad);
  std::vector<std::uint32_t> kv_index_rope(rope + kPad);
  std::vector<std::uint32_t> kv_main_rope(rope + kPad);
  std::vector<std::uint16_t> kv_index_projected(index + kPad);
  std::vector<std::uint16_t> kv_index_normalized(index + kPad);
  std::vector<std::uint16_t> kv_index_rotated(index + kPad);
  std::vector<std::uint16_t> kv_main_rotated(head + kPad);
  std::vector<std::uint8_t> staged_main_packed(main_packed + kPad);
  std::vector<std::uint8_t> staged_main_scales(main_scales + kPad);
  std::vector<std::uint8_t> staged_index_packed(index_packed + kPad);
  std::vector<std::uint8_t> staged_index_scales(index_scales + kPad);
  std::vector<std::uint8_t> out_main_packed(main_packed + kPad);
  std::vector<std::uint8_t> out_main_scales(main_scales + kPad);
  std::vector<std::uint8_t> out_index_packed(index_packed + kPad);
  std::vector<std::uint8_t> out_index_scales(index_scales + kPad);
  std::vector<std::uint16_t> trace_index_projected(index + kPad);
  std::vector<std::uint16_t> trace_index_normalized(index + kPad);
  std::vector<std::uint16_t> trace_index_rotated(index + kPad);
  std::vector<std::uint16_t> trace_main_rotated(head + kPad);

  const attn::CompressorParams compressor_params{wkv, wgate, norm};
  const detail::CompressorShape compressor_shape{request.d, head};
  const detail::CompressedKvShape compressed_shape{head, index};
  const attn::CompressedKvParams compressed_params{wk, knorm};
  const attn::CompressedKvRows compressed_out{
      whole(out_main_packed), whole(out_main_scales),
      whole(out_index_packed), whole(out_index_scales)};
  const attn::CompressedKvWorkspace compressed_work{
      df::core::Bf16GroupedLinearWorkspace{whole(kv_accumulator)},
      df::core::RmsNormWorkspace{whole(kv_norm_normalized),
                                 whole(kv_norm_weighted)},
      df::core::RopeWorkspace{whole(kv_index_rope)},
      df::core::RopeWorkspace{whole(kv_main_rope)},
      whole(kv_index_projected),
      whole(kv_index_normalized),
      whole(kv_index_rotated),
      whole(kv_main_rotated),
      attn::CompressedKvRows{whole(staged_main_packed),
                             whole(staged_main_scales),
                             whole(staged_index_packed),
                             whole(staged_index_scales)}};
  detail::CompressedKvTrace compressed_trace{
      whole(trace_index_projected), whole(trace_index_normalized),
      whole(trace_index_rotated), whole(trace_main_rotated)};

  std::string response(kVersion);
  response += " request layer=";
  response += std::to_string(kLayer);
  response += " test=";
  response += request.test ? "1" : "0";
  response += " d=";
  response += std::to_string(request.d);
  response += " l=";
  response += std::to_string(request.l);
  response += " i=";
  response += std::to_string(request.i);
  response += " steps=";
  response += std::to_string(request.steps);
  response += " trace=";
  response += request.trace ? "1" : "0";
  response += '\n';
  constexpr std::array<std::string_view, 5> keys = {"wkv", "wgate", "norm",
                                                    "wk", "knorm"};
  for (std::size_t slot = 0; slot < kFiles; ++slot) {
    response += identity_line(keys[slot], request.tensors[slot],
                              kTensorNames[slot]);
    response += '\n';
  }

  std::vector<std::uint16_t> input_snapshot(request.d);
  std::vector<std::uint32_t> pending_kv_snapshot(head);
  std::vector<std::uint32_t> pending_score_snapshot(head);

  std::size_t input_slot = 0;
  std::size_t output_slot = 1;
  for (std::size_t step = 0; step < request.steps; ++step) {
    set_all(whole(pending_kv[output_slot]), kFill32);
    set_all(whole(pending_score[output_slot]), kFill32);
    set_all(whole(work_kv), kFill32);
    set_all(whole(work_score), kFill32);
    set_all(whole(work_pooled), kFill32);
    set_all(whole(work_norm_input), kFill16);
    set_all(whole(norm_normalized), kFill32);
    set_all(whole(norm_weighted), kFill32);
    set_all(whole(latent), kFill16);
    set_all(whole(kv_accumulator), kFill32);
    set_all(whole(kv_norm_normalized), kFill32);
    set_all(whole(kv_norm_weighted), kFill32);
    set_all(whole(kv_index_rope), kFill32);
    set_all(whole(kv_main_rope), kFill32);
    set_all(whole(kv_index_projected), kFill16);
    set_all(whole(kv_index_normalized), kFill16);
    set_all(whole(kv_index_rotated), kFill16);
    set_all(whole(kv_main_rotated), kFill16);
    set_all(whole(staged_main_packed), kFill8);
    set_all(whole(staged_main_scales), kFill8);
    set_all(whole(staged_index_packed), kFill8);
    set_all(whole(staged_index_scales), kFill8);
    set_all(whole(out_main_packed), kFill8);
    set_all(whole(out_main_scales), kFill8);
    set_all(whole(out_index_packed), kFill8);
    set_all(whole(out_index_scales), kFill8);
    set_all(whole(trace_index_projected), kFill16);
    set_all(whole(trace_index_normalized), kFill16);
    set_all(whole(trace_index_rotated), kFill16);
    set_all(whole(trace_main_rotated), kFill16);

    std::copy(request.inputs[step].begin(), request.inputs[step].end(),
              input_snapshot.begin());
    std::copy(pending_kv[input_slot].begin(), pending_kv[input_slot].end(),
              pending_kv_snapshot.begin());
    std::copy(pending_score[input_slot].begin(),
              pending_score[input_slot].end(),
              pending_score_snapshot.begin());

    const attn::CompressorStateIn state{
        next_position[input_slot],
        {pending_kv[input_slot].data(), head},
        {pending_score[input_slot].data(), head}};
    const attn::CompressorStateOut next_state{
        {pending_kv[output_slot].data(), head},
        {pending_score[output_slot].data(), head}};
    const attn::CompressorWorkspace compressor_work{
        {work_kv.data(), work_kv.size()},
        {work_score.data(), work_score.size()},
        {work_pooled.data(), work_pooled.size()},
        {work_norm_input.data(), work_norm_input.size()},
        df::core::RmsNormWorkspace{{norm_normalized.data(),
                                    norm_normalized.size()},
                                   {norm_weighted.data(),
                                    norm_weighted.size()}}};

    const auto input = std::span<const std::uint16_t>(request.inputs[step]);
    const std::uint32_t position = static_cast<std::uint32_t>(step);
    attn::CompressorStep result{};
    const support::Outcome outcome = support::guarded(
        [&] {
          if (request.trace || request.test)
            result = detail::evaluate_compressor_step(
                input, position, state, compressor_params, next_state,
                compressor_work, whole(latent), nullptr, compressor_shape);
          else
            result = attn::compressor_step(input, position, state,
                                           compressor_params, next_state,
                                           compressor_work, whole(latent));
        },
        std::string(kProgram));
    if (outcome.kind != support::Outcome::ok)
      die(std::string("Compressor rejected the step: ") +
          support::kind_name(outcome.kind) + ": " + outcome.message);

    if (result.next_position != step + 1)
      die("Compressor returned the wrong next position");
    const bool completed = step % attn::kCompressorRatio != 0;
    if (result.completed != completed)
      die("Compressor returned the wrong completed flag");

    if (!std::equal(request.inputs[step].begin(), request.inputs[step].end(),
                    input_snapshot.begin()))
      die("Compressor changed an input token");
    if (!std::equal(pending_kv[input_slot].begin(),
                    pending_kv[input_slot].end(),
                    pending_kv_snapshot.begin()) ||
        !std::equal(pending_score[input_slot].begin(),
                    pending_score[input_slot].end(),
                    pending_score_snapshot.begin()))
      die("Compressor changed the incoming state");

    if (completed) {
      if (!all_is(whole(pending_kv[output_slot]), std::uint32_t{0}) ||
          !all_is(whole(pending_score[output_slot]), std::uint32_t{0}))
        die("completed step did not clear the state with positive zero");
    } else {
      if (!all_is(whole(latent), kFill16))
        die("even step wrote the latent output");
      if (!all_is(whole(work_pooled), kFill32) ||
          !all_is(whole(work_norm_input), kFill16) ||
          !all_is(whole(norm_normalized), kFill32) ||
          !all_is(whole(norm_weighted), kFill32))
        die("even step wrote completed-group workspace");
    }
    if (!tail_is(whole(work_kv), head, kFill32) ||
        !tail_is(whole(work_score), head, kFill32) ||
        !tail_is(whole(work_pooled), head, kFill32) ||
        !tail_is(whole(work_norm_input), head, kFill16) ||
        !tail_is(whole(norm_normalized), head, kFill32) ||
        !tail_is(whole(norm_weighted), head, kFill32) ||
        !tail_is(whole(latent), head, kFill16))
      die("Compressor wrote a workspace or latent tail");

    std::string line(kVersion);
    line += " step=";
    line += std::to_string(step);
    line += " next=";
    line += std::to_string(result.next_position);
    line += completed ? " completed=1" : " completed=0";
    if (completed) {
      line += " start=";
      line += std::to_string(step - 1);
      line += " slot=";
      line += std::to_string(step / attn::kCompressorRatio);
    }

    if (completed) {
      const auto latent_prefix =
          std::span<const std::uint16_t>(latent.data(), head);
      attn::CompressedKvLocation location{};
      const support::Outcome kv_outcome = support::guarded(
          [&] {
            if (request.trace)
              location = detail::trace_compressed_kv(
                  latent_prefix, position, compressed_params, compressed_work,
                  compressed_out, compressed_trace, compressed_shape);
            else if (request.test)
              location = detail::evaluate_compressed_kv(
                  latent_prefix, position, compressed_params, compressed_work,
                  compressed_out, nullptr, compressed_shape);
            else
              location = attn::compressed_kv(
                  latent_prefix, position, compressed_params, compressed_work,
                  compressed_out);
          },
          std::string(kProgram));
      if (kv_outcome.kind != support::Outcome::ok)
        die(std::string("compressed KV rejected the completed group: ") +
            support::kind_name(kv_outcome.kind) + ": " + kv_outcome.message);
      if (location.group_start_position != step - 1 ||
          location.cache_slot != step / attn::kCompressorRatio)
        die("compressed KV returned the wrong location");

      if (!tail_is(whole(kv_accumulator), index, kFill32) ||
          !tail_is(whole(kv_norm_normalized), index, kFill32) ||
          !tail_is(whole(kv_norm_weighted), index, kFill32) ||
          !tail_is(whole(kv_index_rope), rope, kFill32) ||
          !tail_is(whole(kv_main_rope), rope, kFill32) ||
          !tail_is(whole(kv_index_projected), index, kFill16) ||
          !tail_is(whole(kv_index_normalized), index, kFill16) ||
          !tail_is(whole(kv_index_rotated), index, kFill16) ||
          !tail_is(whole(kv_main_rotated), head, kFill16) ||
          !tail_is(whole(staged_main_packed), main_packed, kFill8) ||
          !tail_is(whole(staged_main_scales), main_scales, kFill8) ||
          !tail_is(whole(staged_index_packed), index_packed, kFill8) ||
          !tail_is(whole(staged_index_scales), index_scales, kFill8) ||
          !tail_is(whole(out_main_packed), main_packed, kFill8) ||
          !tail_is(whole(out_main_scales), main_scales, kFill8) ||
          !tail_is(whole(out_index_packed), index_packed, kFill8) ||
          !tail_is(whole(out_index_scales), index_scales, kFill8))
        die("compressed KV wrote a workspace or output tail");
      if (request.trace) {
        if (!tail_is(whole(trace_index_projected), index, kFill16) ||
            !tail_is(whole(trace_index_normalized), index, kFill16) ||
            !tail_is(whole(trace_index_rotated), index, kFill16) ||
            !tail_is(whole(trace_main_rotated), head, kFill16))
          die("compressed KV wrote a trace tail");
      } else if (!all_is(whole(trace_index_projected), kFill16) ||
                 !all_is(whole(trace_index_normalized), kFill16) ||
                 !all_is(whole(trace_index_rotated), kFill16) ||
                 !all_is(whole(trace_main_rotated), kFill16)) {
        die("ordinary compressed KV wrote trace observations");
      }
    } else {
      if (!all_is(whole(kv_accumulator), kFill32) ||
          !all_is(whole(kv_norm_normalized), kFill32) ||
          !all_is(whole(kv_norm_weighted), kFill32) ||
          !all_is(whole(kv_index_rope), kFill32) ||
          !all_is(whole(kv_main_rope), kFill32) ||
          !all_is(whole(kv_index_projected), kFill16) ||
          !all_is(whole(kv_index_normalized), kFill16) ||
          !all_is(whole(kv_index_rotated), kFill16) ||
          !all_is(whole(kv_main_rotated), kFill16) ||
          !all_is(whole(staged_main_packed), kFill8) ||
          !all_is(whole(staged_main_scales), kFill8) ||
          !all_is(whole(staged_index_packed), kFill8) ||
          !all_is(whole(staged_index_scales), kFill8) ||
          !all_is(whole(out_main_packed), kFill8) ||
          !all_is(whole(out_main_scales), kFill8) ||
          !all_is(whole(out_index_packed), kFill8) ||
          !all_is(whole(out_index_scales), kFill8) ||
          !all_is(whole(trace_index_projected), kFill16) ||
          !all_is(whole(trace_index_normalized), kFill16) ||
          !all_is(whole(trace_index_rotated), kFill16) ||
          !all_is(whole(trace_main_rotated), kFill16))
        die("pending step wrote a compressed-KV output, workspace or trace");
    }

    segment(line, "pending_kv", whole(pending_kv[output_slot]), 8);
    segment(line, "pending_score", whole(pending_score[output_slot]), 8);
    if (completed) {
      segment(line, "latent", std::span<const std::uint16_t>(latent.data(), head),
              4);
      segment(line, "main_packed",
              std::span<const std::uint8_t>(out_main_packed.data(), main_packed),
              2);
      segment(line, "main_scales",
              std::span<const std::uint8_t>(out_main_scales.data(), main_scales),
              2);
      segment(line, "index_packed",
              std::span<const std::uint8_t>(out_index_packed.data(),
                                            index_packed),
              2);
      segment(line, "index_scales",
              std::span<const std::uint8_t>(out_index_scales.data(),
                                            index_scales),
              2);
      if (request.trace) {
        segment(line, "index_projected_bf16",
                std::span<const std::uint16_t>(trace_index_projected.data(),
                                               index),
                4);
        segment(line, "index_normalized_bf16",
                std::span<const std::uint16_t>(trace_index_normalized.data(),
                                               index),
                4);
        segment(line, "index_rotated_bf16",
                std::span<const std::uint16_t>(trace_index_rotated.data(),
                                               index),
                4);
        segment(line, "main_rotated_bf16",
                std::span<const std::uint16_t>(trace_main_rotated.data(), head),
                4);
      }
    }
    response += line;
    response += '\n';

    next_position[output_slot] = result.next_position;
    std::swap(input_slot, output_slot);
  }

  if (checksum(wkv) != wkv_hash || checksum(wgate) != wgate_hash ||
      checksum(norm) != norm_hash || checksum(wk) != wk_hash ||
      checksum(knorm) != knorm_hash)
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
