// P0055 test-only layer.20 checkpoint executor for ratio-1 row production,
// actual qr generation and explicit-history candidate retrieval.
//
// One request per process. Every step p runs one formal ratio1_index_k, appends
// its formal packed/scales to the executor's own complete history, generates qr
// from the same token through formal fp8_linear(wq_a) and rms_norm(q_norm), then
// runs one formal candidate_indexer over history 0..p. Ordinary full-shape runs
// use the public entries; trace runs use the private same-core trace entries and
// bounded test shapes use the private same-core entries. The protocol and all
// field widths are fixed by scratch/p0055-checkpoint/protocol.md.

#include "../core/ckpt_exec_support.h"

#include "candidate_indexer_detail.h"
#include "candidate_indexer_production_fixture.h"
#include "df/attn/candidate_indexer.h"
#include "df/attn/ratio1_index_k.h"
#include "df/core/mhc.h"
#include "df/core/rope.h"
#include "df/quant/fp8_linear.h"
#include "ratio1_index_k_detail.h"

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
namespace core = df::core;
namespace detail = df::attn::detail;
namespace quant = df::quant;
namespace support = df::test::ckpt;
namespace fixture = candidate_indexer_test;

constexpr std::string_view kProgram = "candidate_indexer_ckpt_exec";
constexpr std::string_view kVersion = "candidate-indexer-ckpt-v1";
constexpr std::size_t kLayer = 20;
constexpr std::size_t kFiles = 10;
constexpr std::size_t kGroup = 32;
constexpr std::size_t kMinSteps = 1;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxRequestBytes = std::size_t{16} << 20;
constexpr std::size_t kTopk = attn::kFullIndexerTopk;

constexpr std::array<std::string_view, kFiles> kKeys = {
    "wkv",        "norm",       "wk",        "knorm",     "wqa_weight",
    "wqa_scale",  "qnorm",      "wqb_weight", "wqb_scale", "wproj"};
constexpr std::array<std::string_view, kFiles> kTensorNames = {
    "layers.20.attn.compressor.wkv.weight",
    "layers.20.attn.compressor.norm.weight",
    "layers.20.attn.indexer.wk.weight",
    "layers.20.attn.indexer.k_norm.weight",
    "layers.20.attn.wq_a.weight",
    "layers.20.attn.wq_a.scale",
    "layers.20.attn.q_norm.weight",
    "layers.20.attn.indexer.wq_b.weight",
    "layers.20.attn.indexer.wq_b.scale",
    "layers.20.attn.indexer.weights_proj.weight"};
constexpr std::array<std::string_view, kFiles> kDtypes = {
    "bf16", "bf16", "bf16", "bf16", "f8_e4m3",
    "f8_e8m0", "bf16", "f8_e4m3", "f8_e8m0", "bf16"};
constexpr std::array<std::string_view, 10> kHeadFields = {
    "op", "test", "d", "l", "i", "r", "h", "steps", "trace", "layer"};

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

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

struct Tensor {
  support::Descriptor value{};
  bool seen = false;
};

struct Request {
  enum class Phase { kHead, kFiles, kDescriptors, kInputs };

  Phase phase = Phase::kHead;
  bool head_seen = false, op_seen = false, test_seen = false;
  bool trace_seen = false, d_seen = false, l_seen = false, i_seen = false;
  bool r_seen = false, h_seen = false, steps_seen = false, layer_seen = false;
  bool test = false, trace = false;
  std::size_t d = 0, l = 0, i = 0, r = 0, h = 0, steps = 0, layer = 0;
  std::vector<std::string> paths;
  std::array<Tensor, kFiles> tensors;
  std::size_t descriptor_lines = 0;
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
    die(std::string(key) + " tensor name breaks the layer.20 binding");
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
    die("head must specify op, test, trace, d, l, i, r, h, steps and layer "
        "exactly once");
  if (request.layer != kLayer)
    die("layer must be the fixed layer.20 binding");
  if (request.test) {
    const bool dimensions =
        request.d == 32 && request.r == 32 && request.h == 2 &&
        ((request.l == 64 && request.i == 64) ||
         (request.l == 64 && request.i == 96));
    if (!dimensions)
      die("test=1 fixes (d,l,i,r,h) in {(32,64,64,32,2),(32,64,96,32,2)}");
  } else if (request.d != attn::kRatio1IndexKDim ||
             request.l != attn::kRatio1IndexKHeadDim ||
             request.i != attn::kFullIndexerIndexHeadDim ||
             request.r != attn::kFullIndexerQRank ||
             request.h != attn::kFullIndexerHeads) {
    die("test=0 fixes d=5120 l=512 i=128 r=1280 h=32");
  }
  if (request.steps < kMinSteps || request.steps > kMaxSteps)
    die("steps must be in [1, 63]");
  if (request.d == 0 || request.r == 0 || request.h == 0 ||
      request.l == 0 || request.i == 0 || request.d % kGroup != 0 ||
      request.r % kGroup != 0 || request.l % 16 != 0 ||
      request.l < core::kRopeDim || request.i % kGroup != 0 ||
      request.i < core::kRopeDim || (request.h * request.i) % kGroup != 0)
    die("shape is outside the fixed component domains");
}

void parse_line(Request& request, std::string_view line) {
  const auto fields = support::split(line);
  if (fields.empty()) die("empty request line");
  if (!request.head_seen && fields[0] != "head")
    die("head must be the first request line");
  const std::string_view key = fields[0];
  if (key == "head") {
    if (request.phase != Request::Phase::kHead)
      die("head must be the first request line");
    if (fields.size() != 1 + kHeadFields.size())
      die("head must specify exactly op, test, d, l, i, r, h, steps, trace "
          "and layer in order");
    for (std::size_t index = 1; index < fields.size(); ++index) {
      const std::size_t equal = fields[index].find('=');
      if (equal == std::string_view::npos) die("malformed head field");
      const std::string_view name = fields[index].substr(0, equal);
      const std::string_view value = fields[index].substr(equal + 1);
      if (name != kHeadFields[index - 1])
        die("head fields are out of the fixed order");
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
        if (value != "20") die("layer must be exactly 20");
        request.layer = kLayer;
        request.layer_seen = true;
      } else {
        die("unknown head field");
      }
    }
    request.head_seen = true;
    request.phase = Request::Phase::kFiles;
    check_head(request);
  } else if (key == "file") {
    if (request.phase != Request::Phase::kFiles)
      die("file lines must follow the head and precede the descriptors");
    if (fields.size() != 3) die("file field count");
    const std::size_t index = size_number(fields[1], "file index");
    if (index != request.paths.size())
      die("file indices must be contiguous from zero");
    if (index >= kFiles) die("too many checkpoint files");
    std::string path = path_from_hex(fields[2]);
    if (path.empty() || path.front() != '/')
      die("file path must be absolute");
    request.paths.push_back(std::move(path));
    if (request.paths.size() == kFiles)
      request.phase = Request::Phase::kDescriptors;
  } else {
    for (std::size_t slot = 0; slot < kFiles; ++slot) {
      if (key == kKeys[slot]) {
        if (request.phase != Request::Phase::kDescriptors)
          die("tensor descriptors must follow all ten file lines");
        if (slot != request.descriptor_lines)
          die("tensor descriptors are out of the fixed order");
        tensor_line(request.tensors[slot], fields, kDtypes[slot],
                    kTensorNames[slot], slot, kKeys[slot].data());
        ++request.descriptor_lines;
        if (request.descriptor_lines == kFiles)
          request.phase = Request::Phase::kInputs;
        return;
      }
    }
    if (key == "input") {
      if (request.phase != Request::Phase::kInputs)
        die("input lines must follow the ten tensor descriptors");
      if (fields.size() < 2 || fields.size() - 2 != request.d)
        die("input token count does not equal d");
      const std::size_t index = size_number(fields[1], "token index");
      if (index != request.inputs.size())
        die("input token indices must be contiguous from zero");
      if (request.steps_seen && request.inputs.size() >= request.steps)
        die("too many input token lines");
      std::vector<std::uint16_t> tokens(request.d);
      for (std::size_t offset = 0; offset < request.d; ++offset) {
        tokens[offset] = hex_token(fields[offset + 2]);
        if (!finite_bf16(tokens[offset]))
          die("input BF16 token is not finite");
      }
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
  for (std::size_t slot = 0; slot < kFiles; ++slot)
    if (!request.tensors[slot].seen)
      die(std::string("missing checkpoint tensor ") + std::string(kKeys[slot]));
  if (request.descriptor_lines != kFiles)
    die("exactly ten tensor descriptors are required");
  if (request.paths.size() != kFiles)
    die("exactly ten checkpoint files are required");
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
  check_descriptor(request.tensors[1], norm_bytes, true, "norm.weight");
  check_descriptor(request.tensors[2], wk_bytes, true, "indexer.wk.weight");
  check_descriptor(request.tensors[3], knorm_bytes, true,
                   "indexer.k_norm.weight");
  check_descriptor(request.tensors[4], wqa_weight_bytes, false, "wq_a.weight");
  check_descriptor(request.tensors[5], wqa_scale_bytes, false, "wq_a.scale");
  check_descriptor(request.tensors[6], qnorm_bytes, true, "q_norm.weight");
  check_descriptor(request.tensors[7], wqb_weight_bytes, false,
                   "indexer.wq_b.weight");
  check_descriptor(request.tensors[8], wqb_scale_bytes, false,
                   "indexer.wq_b.scale");
  check_descriptor(request.tensors[9], wproj_bytes, true,
                   "indexer.weights_proj.weight");
  return request;
}

class Interval {
 public:
  Interval() = default;
  Interval(const Interval&) = delete;
  Interval& operator=(const Interval&) = delete;
  ~Interval() {
    if (base_ != MAP_FAILED) ::munmap(base_, mapped_);
  }

  void open(const std::string& path, std::size_t offset, std::size_t length) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) die("cannot open " + path);
    struct stat info {};
    if (::fstat(fd, &info) != 0) {
      ::close(fd);
      die("cannot stat " + path);
    }
    if (info.st_size <= 0) {
      ::close(fd);
      die("empty file " + path);
    }
    const std::size_t file_size = static_cast<std::size_t>(info.st_size);
    if (offset > file_size || length > file_size - offset) {
      ::close(fd);
      die("descriptor leaves its file " + path);
    }
    const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const std::size_t aligned = offset - offset % page;
    const std::size_t delta = offset - aligned;
    const std::size_t mapped = delta + length;
    void* base = ::mmap(nullptr, mapped, PROT_READ, MAP_PRIVATE, fd,
                        static_cast<off_t>(aligned));
    ::close(fd);
    if (base == MAP_FAILED) die("cannot mmap " + path);
    base_ = base;
    mapped_ = mapped;
    data_ = static_cast<const std::uint8_t*>(base) + delta;
    length_ = length;
  }

  std::span<const std::uint8_t> bytes() const { return {data_, length_}; }

 private:
  void* base_ = MAP_FAILED;
  std::size_t mapped_ = 0;
  const std::uint8_t* data_ = nullptr;
  std::size_t length_ = 0;
};

std::span<const std::uint16_t> bf16_span(const Interval& interval) {
  const auto raw = interval.bytes();
  if (raw.size() % 2 != 0) die("BF16 interval is not element aligned");
  return {reinterpret_cast<const std::uint16_t*>(raw.data()), raw.size() / 2};
}

std::uint64_t checksum(std::span<const std::uint8_t> values) {
  std::uint64_t hash = 1469598103934665603ull;
  for (const std::uint8_t value : values) {
    hash ^= value;
    hash *= 1099511628211ull;
  }
  return hash;
}

template <class T>
bool all_is(const std::vector<T>& values, T fill) {
  return std::all_of(values.begin(), values.end(),
                     [fill](T value) { return value == fill; });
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

bool row_trace_is_fill(const fixture::Ratio1Arena& arena) {
  return all_is(arena.tr_projected, fixture::kFill16) &&
         all_is(arena.tr_latent, fixture::kFill16) &&
         all_is(arena.tr_index_projected, fixture::kFill16) &&
         all_is(arena.tr_index_normalized, fixture::kFill16) &&
         all_is(arena.tr_index_rotated, fixture::kFill16);
}

bool candidate_trace_is_fill(const fixture::CandidateArena& arena) {
  return all_is(arena.tr_q_projected, fixture::kFill16) &&
         all_is(arena.tr_q_rotated, fixture::kFill16) &&
         all_is(arena.tr_q_packed, fixture::kFill8) &&
         all_is(arena.tr_q_scales, fixture::kFill8) &&
         all_is(arena.tr_weights_projected, fixture::kFill16) &&
         all_is(arena.tr_weights_scaled, fixture::kFill16) &&
         all_is(arena.tr_score, fixture::kFill16) &&
         all_is(arena.tr_block_score, fixture::kFill16);
}

std::string run(const Request& request) {
  const std::size_t d = request.d, l = request.l, i = request.i;
  const std::size_t r = request.r, h = request.h;
  const std::size_t q_width = h * i;
  const std::size_t index_packed = i / 2;
  const std::size_t index_scales = i / kGroup;
  const std::size_t steps = request.steps;

  std::array<Interval, kFiles> intervals;
  for (std::size_t slot = 0; slot < kFiles; ++slot) {
    intervals[slot].open(request.paths[slot],
                         request.tensors[slot].value.offset,
                         request.tensors[slot].value.length);
  }

  const std::span<const std::uint16_t> wkv = bf16_span(intervals[0]);
  const std::span<const std::uint16_t> norm = bf16_span(intervals[1]);
  const std::span<const std::uint16_t> wk = bf16_span(intervals[2]);
  const std::span<const std::uint16_t> knorm = bf16_span(intervals[3]);
  const std::span<const std::uint8_t> wqa_weight = intervals[4].bytes();
  const std::span<const std::uint8_t> wqa_scale = intervals[5].bytes();
  const std::span<const std::uint16_t> qnorm = bf16_span(intervals[6]);
  const std::span<const std::uint8_t> wqb_weight = intervals[7].bytes();
  const std::span<const std::uint8_t> wqb_scale = intervals[8].bytes();
  const std::span<const std::uint16_t> wproj = bf16_span(intervals[9]);

  std::array<std::uint64_t, kFiles> readonly_before{};
  for (std::size_t slot = 0; slot < kFiles; ++slot)
    readonly_before[slot] = checksum(intervals[slot].bytes());

  fixture::Ratio1Inputs row_shape_source;
  row_shape_source.shape = fixture::Ratio1Shape{d, l, i};
  row_shape_source.position = 0;
  fixture::Ratio1Arena row_arena(row_shape_source);

  const attn::Ratio1IndexKParams row_params{wkv, norm, wk, knorm};
  const detail::Ratio1IndexKShape test_row_shape{d, l, i};
  const attn::FullIndexerParams candidate_params{
      quant::Fp8Matrix{q_width, r, wqb_weight, wqb_scale}, wproj};
  const detail::CandidateIndexerShape test_candidate_shape{d, r, h, i};
  const fixture::CandidateShape candidate_fixture_shape{d, r, h, i};

  std::vector<std::uint8_t> history_packed;
  std::vector<std::uint8_t> history_scales;
  history_packed.reserve(steps * index_packed);
  history_scales.reserve(steps * index_scales);

  std::vector<std::uint8_t> qr_codes(d + fixture::kPad);
  std::vector<std::uint8_t> qr_input_scales(d / kGroup + fixture::kPad);
  std::vector<std::uint16_t> q_a(r + fixture::kPad);
  std::vector<std::uint16_t> qr(r + fixture::kPad);
  std::vector<std::uint32_t> q_norm_normalized(r + fixture::kPad);
  std::vector<std::uint32_t> q_norm_weighted(r + fixture::kPad);

  std::string response(kVersion);
  response += " response op=run layer=";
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
  response += std::to_string(steps);
  response += " trace=";
  response += request.trace ? "1" : "0";
  response += '\n';
  for (std::size_t slot = 0; slot < kFiles; ++slot) {
    response += identity_line(kKeys[slot], kTensorNames[slot], kDtypes[slot],
                              request.tensors[slot]);
    response += '\n';
  }

  for (std::size_t step = 0; step < steps; ++step) {
    const auto position = static_cast<std::uint32_t>(step);
    const std::size_t rows = step + 1;
    const std::size_t emitted = std::min(kTopk, rows);
    const std::size_t blocks = rows / attn::kCandidateBlockSize +
                               (rows % attn::kCandidateBlockSize != 0);
    const std::size_t pool = std::min(attn::kCandidateTopkBlocks, blocks);
    const std::span<const std::uint16_t> x(request.inputs[step]);
    const std::vector<std::uint16_t> x_snapshot = request.inputs[step];

    row_arena.reset();
    attn::Ratio1IndexKWorkspace row_work = row_arena.workspace();
    std::span<std::uint8_t> row_packed = row_arena.packed_out_exact();
    std::span<std::uint8_t> row_scales = row_arena.scales_out_exact();
    detail::Ratio1IndexKTrace row_trace{};
    if (request.trace)
      row_trace = row_arena.trace_exact<detail::Ratio1IndexKTrace>();

    attn::Ratio1IndexKRow row{};
    const support::Outcome row_outcome = support::guarded(
        [&] {
          if (!request.test && !request.trace) {
            row = attn::ratio1_index_k(x, position, row_params, row_work,
                                       row_packed, row_scales);
          } else if (request.trace) {
            row = detail::trace_ratio1_index_k(
                x, position, row_params, row_work, row_packed, row_scales,
                row_trace,
                request.test ? test_row_shape
                             : detail::Ratio1IndexKShape{});
          } else {
            row = detail::evaluate_ratio1_index_k(
                x, position, row_params, row_work, row_packed, row_scales,
                nullptr, test_row_shape);
          }
        },
        program());
    if (row_outcome.kind != support::Outcome::ok)
      die(std::string("ratio-1 row production failed: ") +
          support::kind_name(row_outcome.kind) + ": " + row_outcome.message);
    if (request.inputs[step] != x_snapshot)
      die("ratio-1 row production changed the input token");
    if (row.position != position)
      die("ratio-1 row production returned the wrong position");
    if (row.packed.data() != row_packed.data() ||
        row.packed.size() != row_packed.size())
      die("ratio-1 packed descriptor does not borrow the formal output");
    if (row.scales.data() != row_scales.data() ||
        row.scales.size() != row_scales.size())
      die("ratio-1 scales descriptor does not borrow the formal output");
    if (!row_arena.tails_intact())
      die("ratio-1 row production wrote a workspace or output tail");
    if (!request.trace && !row_trace_is_fill(row_arena))
      die("ordinary ratio-1 production wrote trace observations");

    history_packed.insert(history_packed.end(), row.packed.begin(),
                          row.packed.end());
    history_scales.insert(history_scales.end(), row.scales.begin(),
                          row.scales.end());
    if (history_packed.size() != rows * index_packed ||
        history_scales.size() != rows * index_scales)
      die("row history does not match the current position");

    for (std::vector<std::uint8_t>* field : {&qr_codes, &qr_input_scales})
      std::fill(field->begin(), field->end(), fixture::kFill8);
    for (std::vector<std::uint16_t>* field : {&q_a, &qr})
      std::fill(field->begin(), field->end(), fixture::kFill16);
    for (std::vector<std::uint32_t>* field :
         {&q_norm_normalized, &q_norm_weighted})
      std::fill(field->begin(), field->end(), fixture::kFill32);

    const support::Outcome qr_outcome = support::guarded(
        [&] {
          quant::fp8_linear(
              x, quant::Fp8Matrix{r, d, wqa_weight, wqa_scale},
              quant::Fp8LinearWorkspace{whole(qr_codes),
                                        whole(qr_input_scales)},
              whole(q_a));
          core::rms_norm(
              prefix(q_a, r), qnorm,
              core::RmsNormWorkspace{whole(q_norm_normalized),
                                     whole(q_norm_weighted)},
              whole(qr));
        },
        program());
    if (qr_outcome.kind != support::Outcome::ok)
      die(std::string("qr production failed: ") +
          support::kind_name(qr_outcome.kind) + ": " + qr_outcome.message);
    if (request.inputs[step] != x_snapshot)
      die("qr production changed the input token");
    if (!fixture::tail_is(qr_codes, d, fixture::kFill8) ||
        !fixture::tail_is(qr_input_scales, d / kGroup, fixture::kFill8) ||
        !fixture::tail_is(q_a, r, fixture::kFill16) ||
        !fixture::tail_is(qr, r, fixture::kFill16) ||
        !fixture::tail_is(q_norm_normalized, r, fixture::kFill32) ||
        !fixture::tail_is(q_norm_weighted, r, fixture::kFill32))
      die("qr production wrote a workspace or output tail");

    fixture::CandidateInputs candidate_shape_source;
    candidate_shape_source.shape = candidate_fixture_shape;
    candidate_shape_source.position = position;
    fixture::CandidateArena candidate_arena(candidate_shape_source);
    attn::CandidateIndexerWorkspace candidate_work =
        candidate_arena.workspace();
    std::span<std::int32_t> selected = candidate_arena.selected_out_exact();
    std::span<std::int32_t> blocks_out = candidate_arena.blocks_out_exact();
    detail::CandidateIndexerTrace candidate_trace{};
    if (request.trace)
      candidate_trace =
          candidate_arena.trace_exact<detail::CandidateIndexerTrace>();

    const attn::FullIndexerHistory history{
        std::span<const std::uint8_t>(history_packed.data(),
                                      history_packed.size()),
        std::span<const std::uint8_t>(history_scales.data(),
                                      history_scales.size())};
    const std::vector<std::uint8_t> history_packed_snapshot = history_packed;
    const std::vector<std::uint8_t> history_scales_snapshot = history_scales;

    attn::CandidateIndexerOutput output{};
    const support::Outcome candidate_outcome = support::guarded(
        [&] {
          if (!request.test && !request.trace) {
            output = attn::candidate_indexer(
                x, prefix(qr, r), position, history, candidate_params,
                candidate_work, selected, blocks_out);
          } else if (request.trace) {
            output = detail::trace_candidate_indexer(
                x, prefix(qr, r), position, history, candidate_params,
                candidate_work, selected, blocks_out, candidate_trace,
                request.test ? test_candidate_shape
                             : detail::CandidateIndexerShape{});
          } else {
            output = detail::evaluate_candidate_indexer(
                x, prefix(qr, r), position, history, candidate_params,
                candidate_work, selected, blocks_out, nullptr,
                test_candidate_shape);
          }
        },
        program());
    if (candidate_outcome.kind != support::Outcome::ok)
      die(std::string("candidate retrieval failed: ") +
          support::kind_name(candidate_outcome.kind) + ": " +
          candidate_outcome.message);
    if (request.inputs[step] != x_snapshot)
      die("candidate retrieval changed the input token");
    if (history_packed != history_packed_snapshot ||
        history_scales != history_scales_snapshot)
      die("candidate retrieval changed the formal history");
    if (output.selected.data() != selected.data() ||
        output.selected.size() != selected.size())
      die("selected descriptor does not borrow the formal output");
    if (output.pool.blocks.data() != blocks_out.data() ||
        output.pool.blocks.size() != blocks_out.size())
      die("pool blocks descriptor does not borrow the formal output");
    if (output.pool.position != position)
      die("candidate pool position differs from the step");
    if (output.pool.visible_rows != rows)
      die("candidate pool visible rows differ from the step");
    if (selected.size() != emitted)
      die("candidate selection length differs from min(512, visible rows)");
    if (blocks_out.size() != pool)
      die("candidate block length differs from min(2048, block count)");
    if (!candidate_arena.tails_intact())
      die("candidate retrieval wrote a workspace or output tail");
    if (!request.trace && !candidate_trace_is_fill(candidate_arena))
      die("ordinary candidate retrieval wrote trace observations");

    std::string line(kVersion);
    line += " step=";
    line += std::to_string(step);
    line += " row_position=";
    line += std::to_string(row.position);
    line += " visible_rows=";
    line += std::to_string(rows);
    line += " block_count=";
    line += std::to_string(blocks);
    segment(line, "index_packed", row.packed, 1);
    segment(line, "index_scales", row.scales, 1);
    segment(line, "qr_bf16", prefix(qr, r), 2);
    segment(line, "history_packed", whole(history_packed), 1);
    segment(line, "history_scales", whole(history_scales), 1);
    segment(line, "selected", output.selected, 4);
    segment(line, "blocks", output.pool.blocks, 4);
    if (request.trace) {
      segment(line, "row_projected_bf16", row_trace.projected_bf16, 2);
      segment(line, "row_latent_bf16", row_trace.latent_bf16, 2);
      segment(line, "row_index_projected_bf16",
                       row_trace.index_projected_bf16, 2);
      segment(line, "row_index_normalized_bf16",
                       row_trace.index_normalized_bf16, 2);
      segment(line, "row_index_rotated_bf16",
                       row_trace.index_rotated_bf16, 2);
      segment(line, "q_projected_bf16",
                       candidate_trace.q_projected_bf16, 2);
      segment(line, "q_rotated_bf16", candidate_trace.q_rotated_bf16,
                       2);
      segment(line, "q_packed", candidate_trace.q_packed, 1);
      segment(line, "q_scales", candidate_trace.q_scales, 1);
      segment(line, "weights_projected_bf16",
                       candidate_trace.weights_projected_bf16, 2);
      segment(line, "weights_scaled_bf16",
                       candidate_trace.weights_scaled_bf16, 2);
      segment(line, "score_bf16", candidate_trace.score_bf16, 2);
      segment(line, "block_score_bf16",
                       candidate_trace.block_score_bf16, 2);
    }
    response += line;
    response += '\n';
  }

  for (std::size_t slot = 0; slot < kFiles; ++slot) {
    if (checksum(intervals[slot].bytes()) != readonly_before[slot])
      die("a read-only checkpoint interval changed during the run");
  }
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
