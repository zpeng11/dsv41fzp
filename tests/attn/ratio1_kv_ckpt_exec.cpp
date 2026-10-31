// P0057 test-only layer.20 checkpoint executor for ratio-1 dual-row production.
// One request per process; every step drives the formal entry from position zero.

#include "../core/ckpt_exec_support.h"

#include "df/attn/ratio1_kv.h"
#include "ratio1_kv_detail.h"
#include "ratio1_kv_production_fixture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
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
namespace detail = df::attn::detail;
namespace fixture = ratio1_kv_fixture;
namespace support = df::test::ckpt;

constexpr std::string_view kProgram = "ratio1_kv_ckpt_exec";
constexpr std::string_view kVersion = "ratio1-kv-ckpt-v1";
constexpr std::size_t kLayer = 20;
constexpr std::size_t kFiles = 4;
constexpr std::size_t kMinSteps = 1;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxRequestBytes = std::size_t{16} << 20;

constexpr std::array<std::string_view, kFiles> kKeys = {
    "wkv", "norm", "wk", "knorm"};
constexpr std::array<std::string_view, kFiles> kTensorNames = {
    "layers.20.attn.compressor.wkv.weight",
    "layers.20.attn.compressor.norm.weight",
    "layers.20.attn.indexer.wk.weight",
    "layers.20.attn.indexer.k_norm.weight"};
constexpr std::array<std::string_view, 8> kHeadFields = {
    "op", "test", "d", "l", "i", "steps", "trace", "layer"};

struct Dims {
  std::size_t d = 0, l = 0, i = 0;

  bool operator==(const Dims&) const = default;
};

constexpr Dims kModelShape{attn::kRatio1KvDim, attn::kRatio1KvHeadDim,
                           attn::kRatio1KvIndexHeadDim};
constexpr std::array<Dims, 2> kTestShapes = {
    Dims{32, 96, 64}, Dims{32, 128, 96}};

[[noreturn]] void die(const std::string& message) {
  support::die(std::string(kProgram), message);
}

std::string program() { return std::string(kProgram); }

bool is_hex(char value) {
  return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f');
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
    if (!is_hex(value)) die("BF16 token is not lowercase hexadecimal");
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
    die("file path must be nonempty even-length lowercase hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const std::string_view byte = text.substr(index, 2);
    if (!is_hex(byte[0]) || !is_hex(byte[1]))
      die("file path is not lowercase hexadecimal");
    const auto value = support::integer(byte, 16, "path byte", program());
    if (value == 0) die("file path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  return path;
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

struct Tensor {
  support::Descriptor value{};
  bool seen = false;
};

struct Request {
  bool head_seen = false;
  bool test = false, trace = false;
  Dims shape;
  std::size_t steps = 0;
  std::vector<std::string> paths;
  std::array<Tensor, kFiles> tensors;
  std::size_t descriptor_lines = 0;
  std::vector<std::vector<std::uint16_t>> inputs;

  bool is_model_shape() const { return shape == kModelShape; }
  bool is_test_shape() const {
    return std::find(kTestShapes.begin(), kTestShapes.end(), shape) !=
           kTestShapes.end();
  }
};

void tensor_line(Tensor& target, const std::vector<std::string_view>& fields,
                 std::string_view expected_name, std::size_t expected_file,
                 const char* key) {
  if (target.seen) die(std::string("duplicate ") + key);
  if (fields.size() != 6) die(std::string(key) + " descriptor field count");
  if (fields[1] != "bf16")
    die(std::string(key) + " dtype breaks the BF16 binding");
  if (fields[2] != expected_name)
    die(std::string(key) + " tensor name breaks the layer.20 binding");
  const std::size_t file = size_number(fields[3], "file index");
  if (file != expected_file)
    die(std::string(key) + " file index breaks the fixed file binding");
  target.value = support::descriptor(fields, 3, program());
  target.seen = true;
}

void check_head(const Request& request) {
  if (!request.head_seen)
    die("head must be the first request line");
  if (request.test) {
    if (!request.is_test_shape())
      die("test=1 fixes (d,l,i) in {(32,96,64),(32,128,96)}");
  } else if (!request.is_model_shape()) {
    die("test=0 fixes d=5120 l=512 i=128");
  }
  if (request.steps < kMinSteps || request.steps > kMaxSteps)
    die("steps must be in [1, 63]");
}

void parse_head(Request& request, const std::vector<std::string_view>& fields,
                std::size_t first) {
  if (fields.size() != first + kHeadFields.size())
    die("head must specify exactly op, test, d, l, i, steps, trace and layer");
  bool op_seen = false, test_seen = false, d_seen = false;
  bool l_seen = false, i_seen = false, steps_seen = false;
  bool trace_seen = false, layer_seen = false;
  for (std::size_t index = 0; index < kHeadFields.size(); ++index) {
    const std::string_view field = fields[first + index];
    const std::size_t equal = field.find('=');
    if (equal == std::string_view::npos) die("malformed head field");
    const std::string_view name = field.substr(0, equal);
    const std::string_view value = field.substr(equal + 1);
    if (name != kHeadFields[index])
      die("head fields are out of the fixed order");
    if (name == "op") {
      if (value != "run") die("op must be run");
      op_seen = true;
    } else if (name == "test") {
      request.test = flag(value, "test");
      test_seen = true;
    } else if (name == "d") {
      request.shape.d = size_number(value, "d");
      d_seen = true;
    } else if (name == "l") {
      request.shape.l = size_number(value, "l");
      l_seen = true;
    } else if (name == "i") {
      request.shape.i = size_number(value, "i");
      i_seen = true;
    } else if (name == "steps") {
      request.steps = size_number(value, "steps");
      steps_seen = true;
    } else if (name == "trace") {
      request.trace = flag(value, "trace");
      trace_seen = true;
    } else if (name == "layer") {
      if (value != "20") die("layer must be the fixed layer.20 binding");
      layer_seen = true;
    } else {
      die("unknown head field");
    }
  }
  if (!op_seen || !test_seen || !d_seen || !l_seen || !i_seen ||
      !steps_seen || !trace_seen || !layer_seen)
    die("head must specify every field exactly once");
  request.head_seen = true;
  check_head(request);
}

void parse_line(Request& request, std::string_view line) {
  const auto fields = support::split(line);
  if (fields.empty()) die("empty request line");

  if (!request.head_seen) {
    if (fields.size() < 2 || fields[0] != kVersion || fields[1] != "head")
      die("first request line must be '<protocol> head ...'");
    parse_head(request, fields, 2);
    return;
  }

  const std::string_view key = fields[0];
  if (key == kVersion || key == "head") die("duplicate head");
  if (key == "file") {
    if (request.descriptor_lines != 0 || !request.inputs.empty())
      die("file lines must precede the tensor descriptors");
    if (fields.size() != 3) die("file field count");
    const std::size_t index = size_number(fields[1], "file index");
    if (index != request.paths.size())
      die("file indices must be contiguous from zero");
    if (index >= kFiles) die("too many checkpoint files");
    std::string path = path_from_hex(fields[2]);
    if (path.empty() || path.front() != '/')
      die("file path must be absolute");
    request.paths.push_back(std::move(path));
    return;
  }

  for (std::size_t slot = 0; slot < kFiles; ++slot) {
    if (key == kKeys[slot]) {
      if (request.paths.size() != kFiles)
        die("tensor descriptors must follow all four file lines");
      if (request.descriptor_lines != slot)
        die("tensor descriptors are out of the fixed order");
      if (!request.inputs.empty())
        die("tensor descriptors must precede the inputs");
      tensor_line(request.tensors[slot], fields, kTensorNames[slot], slot,
                  kKeys[slot].data());
      ++request.descriptor_lines;
      return;
    }
  }

  if (key == "input") {
    if (request.descriptor_lines != kFiles)
      die("input lines must follow the four tensor descriptors");
    if (fields.size() < 2 || fields.size() - 2 != request.shape.d)
      die("input token count does not equal d");
    const std::size_t index = size_number(fields[1], "token index");
    if (index != request.inputs.size())
      die("input token indices must be contiguous from zero");
    if (request.inputs.size() >= request.steps)
      die("too many input token lines");
    std::vector<std::uint16_t> tokens(request.shape.d);
    for (std::size_t offset = 0; offset < request.shape.d; ++offset) {
      tokens[offset] = hex_token(fields[offset + 2]);
      if (!finite_bf16(tokens[offset]))
        die("input BF16 token is not finite");
    }
    request.inputs.push_back(std::move(tokens));
    return;
  }

  die("unknown request line");
}

std::size_t expected_bytes(std::size_t rows, std::size_t columns) {
  return support::product(support::product(rows, columns, program()), 2,
                          program());
}

void check_descriptor(const Tensor& tensor, std::size_t expected_length,
                      std::size_t file, const std::string& name) {
  const support::Descriptor& value = tensor.value;
  if (value.file != file)
    die(name + " file index breaks the fixed file binding");
  if (value.length != expected_length)
    die(name + " byte length does not match the MODEL/test shape");
  if (value.offset % 2 != 0 || value.length % 2 != 0)
    die(name + " offset and length must be two-byte aligned");
  if (value.offset > std::numeric_limits<std::size_t>::max() - value.length)
    die(name + " descriptor overflows size_t");
}

Request parse(std::string_view text) {
  if (text.empty()) die("empty request");
  if (text.size() > kMaxRequestBytes) die("request is too large");
  if (text.back() != '\n') die("request must end with a final newline");
  if (text.find('\r') != std::string_view::npos)
    die("request must use LF line endings without CR");
  Request request;
  std::size_t start = 0;
  while (start < text.size()) {
    const std::size_t end = text.find('\n', start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    const std::string_view line = text.substr(start, stop - start);
    if (line.empty()) die("empty request line");
    parse_line(request, line);
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  check_head(request);
  if (request.paths.size() != kFiles)
    die("exactly four checkpoint files are required");
  for (std::size_t slot = 0; slot < kFiles; ++slot)
    if (!request.tensors[slot].seen)
      die(std::string("missing checkpoint tensor ") + std::string(kKeys[slot]));
  if (request.descriptor_lines != kFiles)
    die("exactly four tensor descriptors are required");
  if (request.inputs.size() != request.steps)
    die("input token line count does not equal steps");

  const Dims& shape = request.shape;
  check_descriptor(request.tensors[0],
                   expected_bytes(shape.l, shape.d), 0, "wkv.weight");
  check_descriptor(request.tensors[1], expected_bytes(shape.l, 1), 1,
                   "norm.weight");
  check_descriptor(request.tensors[2],
                   expected_bytes(shape.i, shape.l), 2, "indexer.wk.weight");
  check_descriptor(request.tensors[3], expected_bytes(shape.i, 1), 3,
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
    const support::Descriptor& descriptor, const std::string& name) {
  if (descriptor.file >= files.size())
    die(name + ": file index is out of range");
  if (descriptor.length == 0)
    die(name + ": empty payload");
  const support::MappedFile& file = files[descriptor.file];
  if (descriptor.offset > file.size ||
      descriptor.length > file.size - descriptor.offset)
    die(name + ": short read, descriptor leaves its file");
  if (descriptor.offset % 2 != 0 || descriptor.length % 2 != 0)
    die(name + ": BF16 interval is not two-byte aligned");
  const auto* begin =
      static_cast<const std::byte*>(file.base) + descriptor.offset;
  if (reinterpret_cast<std::uintptr_t>(begin) % alignof(std::uint16_t) != 0)
    die(name + ": BF16 interval is misaligned");
  return {reinterpret_cast<const std::uint16_t*>(begin),
          descriptor.length / sizeof(std::uint16_t)};
}

void require_finite(std::span<const std::uint16_t> values,
                    const std::string& name) {
  for (const std::uint16_t bits : values)
    if (!finite_bf16(bits)) die(name + " payload is not finite BF16");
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

bool trace_is_fill(const fixture::Arena& arena, const Dims& shape) {
  return fixture::all_fill(arena.tr_latent, shape.l, fixture::kFill16) &&
         fixture::all_fill(arena.tr_main_rotated, shape.l, fixture::kFill16) &&
         fixture::all_fill(arena.tr_index_projected, shape.i,
                           fixture::kFill16) &&
         fixture::all_fill(arena.tr_index_normalized, shape.i,
                           fixture::kFill16) &&
         fixture::all_fill(arena.tr_index_rotated, shape.i,
                           fixture::kFill16);
}

template <class T>
void segment(std::string& output, std::string_view name, std::span<T> values,
             std::size_t width) {
  constexpr std::string_view alphabet = "0123456789abcdef";
  output += " ; ";
  output += name;
  output += '=';
  const std::size_t digits = width * 2;
  for (const auto value : values) {
    const auto bits = static_cast<std::uint32_t>(value);
    for (std::size_t index = digits; index != 0; --index) {
      const auto shift = static_cast<unsigned>((index - 1) * 4);
      output += alphabet[(bits >> shift) & 0xFu];
    }
  }
}

std::string identity_line(std::string_view key, std::string_view name,
                          const Tensor& tensor) {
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

std::string run(const Request& request) {
  const Dims& shape = request.shape;
  const std::size_t d = shape.d, l = shape.l, i = shape.i;

  const auto files = map_all(request.paths);
  const auto wkv = bf16_span(files, request.tensors[0].value, "wkv.weight");
  const auto norm = bf16_span(files, request.tensors[1].value, "norm.weight");
  const auto wk =
      bf16_span(files, request.tensors[2].value, "indexer.wk.weight");
  const auto knorm =
      bf16_span(files, request.tensors[3].value, "indexer.k_norm.weight");
  require_finite(wkv, "wkv.weight");
  require_finite(norm, "norm.weight");
  require_finite(wk, "indexer.wk.weight");
  require_finite(knorm, "indexer.k_norm.weight");

  const std::array<std::uint64_t, kFiles> readonly_before = {
      checksum(wkv), checksum(norm), checksum(wk), checksum(knorm)};

  fixture::Arena arena(l, i);
  const attn::Ratio1KvParams params{wkv, norm, wk, knorm};
  const detail::Ratio1KvShape private_shape{d, l, i};

  std::string response(kVersion);
  response += " response op=run test=";
  response += request.test ? "1" : "0";
  response += " d=";
  response += std::to_string(d);
  response += " l=";
  response += std::to_string(l);
  response += " i=";
  response += std::to_string(i);
  response += " steps=";
  response += std::to_string(request.steps);
  response += " trace=";
  response += request.trace ? "1" : "0";
  response += " layer=";
  response += std::to_string(kLayer);
  response += '\n';
  for (std::size_t slot = 0; slot < kFiles; ++slot) {
    response += identity_line(kKeys[slot], kTensorNames[slot],
                              request.tensors[slot]);
    response += '\n';
  }

  for (std::size_t step = 0; step < request.steps; ++step) {
    const auto position = static_cast<std::uint32_t>(step);
    const std::span<const std::uint16_t> x(request.inputs[step]);
    const std::vector<std::uint16_t> x_snapshot = request.inputs[step];

    arena.reset();
    attn::Ratio1KvRows out = arena.rows_exact();
    attn::Ratio1KvWorkspace work = arena.workspace_exact();
    detail::Ratio1KvTrace trace{};
    if (request.trace) trace = arena.trace_exact<detail::Ratio1KvTrace>();

    attn::Ratio1KvResult result{};
    const support::Outcome outcome = support::guarded(
        [&] {
          if (!request.test && !request.trace) {
            result = attn::ratio1_kv(x, position, params, work, out);
          } else if (request.trace) {
            result = detail::trace_ratio1_kv(
                x, position, params, work, out, trace, private_shape);
          } else {
            result = detail::evaluate_ratio1_kv(
                x, position, params, work, out, nullptr, private_shape);
          }
        },
        program());
    if (outcome.kind != support::Outcome::ok)
      die(std::string("ratio-1 KV failed: ") +
          support::kind_name(outcome.kind) + ": " + outcome.message);
    if (request.inputs[step] != x_snapshot)
      die("ratio-1 KV changed the input token");
    if (result.position != position)
      die("ratio-1 KV returned the wrong position");
    if (result.main_packed.data() != out.main_packed.data() ||
        result.main_packed.size() != out.main_packed.size())
      die("main_packed descriptor does not borrow the formal output");
    if (result.main_scales.data() != out.main_scales.data() ||
        result.main_scales.size() != out.main_scales.size())
      die("main_scales descriptor does not borrow the formal output");
    if (result.index_packed.data() != out.index_packed.data() ||
        result.index_packed.size() != out.index_packed.size())
      die("index_packed descriptor does not borrow the formal output");
    if (result.index_scales.data() != out.index_scales.data() ||
        result.index_scales.size() != out.index_scales.size())
      die("index_scales descriptor does not borrow the formal output");
    if (!arena.tails_intact())
      die("ratio-1 KV wrote a workspace or output tail");
    if (!request.trace && !trace_is_fill(arena, shape))
      die("ordinary ratio-1 KV wrote trace observations");

    std::string line(kVersion);
    line += " step=";
    line += std::to_string(step);
    line += " position=";
    line += std::to_string(result.position);
    segment(line, "main_packed", result.main_packed, 1);
    segment(line, "main_scales", result.main_scales, 1);
    segment(line, "index_packed", result.index_packed, 1);
    segment(line, "index_scales", result.index_scales, 1);
    if (request.trace) {
      segment(line, "latent_bf16", trace.latent_bf16, 2);
      segment(line, "main_rotated_bf16", trace.main_rotated_bf16, 2);
      segment(line, "index_projected_bf16", trace.index_projected_bf16, 2);
      segment(line, "index_normalized_bf16", trace.index_normalized_bf16, 2);
      segment(line, "index_rotated_bf16", trace.index_rotated_bf16, 2);
    }
    response += line;
    response += '\n';
  }

  const std::array<std::uint64_t, kFiles> readonly_after = {
      checksum(wkv), checksum(norm), checksum(wk), checksum(knorm)};
  if (readonly_after != readonly_before)
    die("a read-only checkpoint payload changed during the run");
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
  if (!std::cout) die("response stdout write/flush failed");
  if (_mm_getcsr() != initial) die("process changed MXCSR after output");
  return 0;
}
