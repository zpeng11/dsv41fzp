// P0052 test-only layer.2 checkpoint executor: it independently threads the
// formal Compressor state and completed rows into the compressed-attention entry
// while every weight stays read-only mapped. Request grammar and response fields
// are defined by the parser and tests, not repeated here.

#include "../core/ckpt_exec_support.h"

#include "compressed_attention_detail.h"
#include "compressed_kv_detail.h"
#include "compressor_detail.h"
#include "df/attn/compressed_attention.h"
#include "df/attn/compressed_kv.h"
#include "df/attn/compressor.h"
#include "df/quant/dequant.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace core = df::core;
namespace quant = df::quant;
namespace support = df::test::ckpt;

constexpr std::string_view kProgram = "compressed_attention_ckpt_exec";
constexpr std::string_view kVersion = "p0052-compressed-attention-ckpt-v1";
constexpr std::string_view kSequenceMagic = "P52SEQ01";
constexpr std::size_t kLayer = 2;
constexpr std::size_t kRowCount = 20;
constexpr std::size_t kConvertRowCount = 2;
constexpr std::size_t kPad = 8;
constexpr std::size_t kGroup = 32;
constexpr std::size_t kRatio = 2;
constexpr std::size_t kWindow = attn::kCompressedAttentionWindow;
constexpr std::size_t kTopk = attn::kCompressedAttentionTopk;
constexpr std::size_t kRope = core::kRopeDim;
constexpr std::size_t kBlock = attn::kAttentionBlock;
constexpr std::size_t kMinSteps = 5;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxDescriptorBytes = 1u << 20;
constexpr std::size_t kMaxSequenceBytes = 1u << 22;

constexpr std::uint8_t kFill8 = 0x5Au;
constexpr std::uint16_t kFill16 = 0x5A5Au;
constexpr std::uint32_t kFill32 = 0x5A5A5A5Au;
constexpr std::int32_t kFillI32 = static_cast<std::int32_t>(0x5A5A5A5Au);

std::string sanitize(std::string text) {
  for (char& value : text) {
    if (value == '"' || value == '\n' || value == '\r') value = '\'';
  }
  return text;
}

[[noreturn]] void fail(std::string_view kind, const std::string& detail) {
  std::cout << "err kind=" << kind << " detail=\"" << sanitize(detail) << "\"\n";
  std::cout.flush();
  std::exit(2);
}

bool is_hex(char value) {
  return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f') ||
         (value >= 'A' && value <= 'F');
}

std::uint64_t decimal(std::string_view text, const char* name) {
  if (text.empty()) fail("protocol", std::string("empty ") + name);
  for (const char value : text) {
    if (value < '0' || value > '9') {
      fail("protocol", std::string("malformed ") + name);
    }
  }
  std::uint64_t value = 0;
  for (const char digit : text) {
    if (value > (std::numeric_limits<std::uint64_t>::max() - 9) / 10) {
      fail("protocol", std::string(name) + " overflows");
    }
    value = value * 10 + static_cast<std::uint64_t>(digit - '0');
  }
  return value;
}

std::size_t size_number(std::string_view text, const char* name) {
  const std::uint64_t value = decimal(text, name);
  if (value > std::numeric_limits<std::size_t>::max()) {
    fail("protocol", std::string(name) + " exceeds size_t");
  }
  return static_cast<std::size_t>(value);
}

std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0) {
    fail("protocol", "path must be nonempty even-length hex");
  }
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const std::string_view byte = text.substr(index, 2);
    if (!is_hex(byte[0]) || !is_hex(byte[1])) {
      fail("protocol", "path is not hexadecimal");
    }
    const std::uint64_t value =
        support::integer(byte, 16, "path byte", std::string(kProgram));
    if (value == 0) fail("protocol", "path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  if (path.empty() || path.front() != '/') {
    fail("protocol", "path must be absolute");
  }
  return path;
}

std::vector<std::size_t> shape_csv(std::string_view text) {
  std::vector<std::size_t> values;
  std::size_t start = 0;
  while (true) {
    const std::size_t comma = text.find(',', start);
    const std::size_t stop = comma == std::string_view::npos ? text.size() : comma;
    const std::string_view part = text.substr(start, stop - start);
    if (part.empty()) fail("protocol", "shape contains an empty dimension");
    for (const char value : part) {
      if (value < '0' || value > '9') fail("protocol", "shape is not decimal");
    }
    const std::size_t value = size_number(part, "shape dimension");
    if (value == 0) fail("protocol", "shape dimension must be positive");
    values.push_back(value);
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  return values;
}

std::uint64_t product(const std::vector<std::size_t>& shape, std::size_t element,
                      const char* name) {
  std::uint64_t result = element;
  for (const std::size_t extent : shape) {
    if (extent != 0 && result > std::numeric_limits<std::uint64_t>::max() / extent) {
      fail("protocol", std::string(name) + " length overflows");
    }
    result *= extent;
  }
  return result;
}

std::size_t checked_size(std::uint64_t value, const char* name) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    fail("protocol", std::string(name) + " exceeds size_t");
  }
  return static_cast<std::size_t>(value);
}

struct Header {
  std::string op;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0, h = 0, i = 0;
  std::size_t steps = 0;
  bool trace = false;
};

struct RowExpect {
  std::string key;
  std::string dtype;
  std::vector<std::size_t> shape;
};

struct Row {
  RowExpect expect;
  std::string path;
  std::size_t offset = 0;
  std::size_t length = 0;
};

struct Descriptor {
  Header header;
  std::vector<Row> rows;
  std::string output;
  bool output_seen = false;
  std::string sequence;
  bool sequence_seen = false;
  std::size_t sequence_bytes = 0;
  std::string sequence_sha;
};

std::size_t element_bytes(std::string_view dtype) {
  if (dtype == "bf16") return 2;
  if (dtype == "f32") return 4;
  if (dtype == "f8e4m3" || dtype == "f8e8m0") return 1;
  fail("protocol", "unsupported dtype token " + std::string(dtype));
}

std::vector<RowExpect> expected_rows(const Header& header, bool convert) {
  const std::size_t d = header.d, r = header.r, a = header.a, l = header.l;
  const std::size_t g = header.g, o = header.o, h = header.h, i = header.i;
  const std::size_t q = a * l;
  const std::size_t middle = g * o;
  const std::size_t group_k = q / g;
  if (convert) {
    return {{"woa_weight", "f8e4m3", {middle, group_k}},
            {"woa_scale", "f8e8m0", {middle / kGroup, group_k / kGroup}}};
  }
  return {
      {"wqa_weight", "f8e4m3", {r, d}},
      {"wqa_scale", "f8e8m0", {r / kGroup, d / kGroup}},
      {"wqb_weight", "f8e4m3", {q, r}},
      {"wqb_scale", "f8e8m0", {q / kGroup, r / kGroup}},
      {"wkv_weight", "f8e4m3", {l, d}},
      {"wkv_scale", "f8e8m0", {l / kGroup, d / kGroup}},
      {"woa_weight", "bf16", {middle, group_k}},
      {"wob_weight", "f8e4m3", {d, middle}},
      {"wob_scale", "f8e8m0", {d / kGroup, middle / kGroup}},
      {"qnorm_weight", "bf16", {r}},
      {"kvnorm_weight", "bf16", {l}},
      {"sink", "f32", {a}},
      {"indexer_wqb_weight", "f8e4m3", {h * i, r}},
      {"indexer_wqb_scale", "f8e8m0", {(h * i) / kGroup, r / kGroup}},
      {"indexer_weights_proj", "bf16", {h, d}},
      {"indexer_wk", "bf16", {i, l}},
      {"indexer_k_norm", "bf16", {i}},
      {"compressor_wkv", "bf16", {l, d}},
      {"compressor_wgate", "bf16", {l, d}},
      {"compressor_norm", "bf16", {l}},
  };
}

bool is_public_shape(const Header& header) {
  return header.d == attn::kCompressedAttentionDim &&
         header.r == attn::kCompressedAttentionQRank &&
         header.a == attn::kCompressedAttentionHeads &&
         header.l == attn::kCompressedAttentionHeadDim &&
         header.g == attn::kCompressedAttentionGroups &&
         header.o == attn::kCompressedAttentionORank &&
         header.h == attn::kCompressedAttentionIndexHeads &&
         header.i == attn::kCompressedAttentionIndexHeadDim;
}

bool is_private_shape(const Header& header) {
  const bool tool_small =
      (header.d == 32 || header.d == 96) && header.r == 32 &&
      header.a == 2 && header.l == 64 && header.g == 2 && header.o == 32 &&
      header.h == 2 && header.i == 64;
  const bool wide_fixture =
      header.d == 32 && header.r == 32 && header.a == 2 &&
      (header.l == 64 || header.l == 96) && header.l == header.i &&
      header.g == 2 && header.o == 32 && header.h == 2;
  return tool_small || wide_fixture;
}

void validate_header(Header& header) {
  if (header.op != "run" && header.op != "convert-woa") {
    fail("protocol", "op must be run or convert-woa");
  }
  if (header.d == 0 || header.r == 0 || header.a == 0 || header.l == 0 ||
      header.g == 0 || header.o == 0 || header.h == 0 || header.i == 0) {
    fail("protocol", "every shape dimension must be positive");
  }
  if (header.d % kGroup != 0 || header.r % kGroup != 0 ||
      header.l % 16 != 0 || header.l < kRope || header.i % kGroup != 0 ||
      header.i < kRope || (header.h * header.i) % kGroup != 0 ||
      (header.a * header.l) % kGroup != 0 ||
      (header.a * header.l) % header.g != 0 ||
      ((header.a * header.l) / header.g) % kGroup != 0 ||
      (header.g * header.o) % kGroup != 0 || header.a > attn::kAttentionHeads) {
    fail("shape", "descriptor shape is outside the component domains");
  }
  if (!is_public_shape(header) && !is_private_shape(header)) {
    fail("shape", "descriptor shape is neither the public model nor a private tiny shape");
  }
  const bool odd = header.steps % 2 == 1;
  if (!odd || header.steps < kMinSteps || header.steps > kMaxSteps) {
    fail("protocol", "steps must be odd and in [5, 63]");
  }
  if (header.op == "convert-woa" && header.trace) {
    fail("protocol", "convert-woa requires trace=0");
  }
}

Descriptor parse_descriptor(const std::string& path) {
  std::ifstream source(path, std::ios::binary);
  if (!source) fail("io", "cannot open descriptor " + path);
  source.seekg(0, std::ios::end);
  const std::streamoff length = source.tellg();
  if (length <= 0 || static_cast<std::uint64_t>(length) > kMaxDescriptorBytes) {
    fail("protocol", "descriptor size is outside the accepted range");
  }
  source.seekg(0);
  std::string text(static_cast<std::size_t>(length), '\0');
  source.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (!source) fail("io", "cannot read descriptor " + path);

  Descriptor descriptor;
  bool head_seen = false;
  std::vector<std::string_view> lines;
  std::size_t start = 0;
  while (start < text.size()) {
    const std::size_t end = text.find('\n', start);
    const std::size_t stop = end == std::string::npos ? text.size() : end;
    std::string_view line(text.data() + start, stop - start);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.empty()) fail("protocol", "descriptor contains an empty line");
    lines.push_back(line);
    if (end == std::string::npos) break;
    start = end + 1;
  }

  for (const std::string_view line : lines) {
    const auto fields = support::split(line);
    if (fields.empty()) fail("protocol", "empty descriptor line");
    if (fields[0] == "head") {
      if (head_seen) fail("protocol", "duplicate head line");
      if (fields.size() != 14 || fields[1] != kVersion) {
        fail("protocol", "head line has the wrong version or field count");
      }
      bool op_seen = false, layer_seen = false, d_seen = false, r_seen = false;
      bool a_seen = false, l_seen = false, g_seen = false, o_seen = false;
      bool h_seen = false, i_seen = false, steps_seen = false, trace_seen = false;
      for (std::size_t index = 2; index < fields.size(); ++index) {
        const std::size_t equal = fields[index].find('=');
        if (equal == std::string_view::npos) fail("protocol", "malformed head field");
        const std::string_view name = fields[index].substr(0, equal);
        const std::string_view value = fields[index].substr(equal + 1);
        if (name == "op") {
          if (op_seen) fail("protocol", "duplicate op");
          descriptor.header.op = std::string(value);
          op_seen = true;
        } else if (name == "layer") {
          if (layer_seen) fail("protocol", "duplicate layer");
          if (size_number(value, "layer") != kLayer) {
            fail("protocol", "layer must be the fixed layer.2 binding");
          }
          layer_seen = true;
        } else if (name == "d") {
          if (d_seen) fail("protocol", "duplicate d");
          descriptor.header.d = size_number(value, "d");
          d_seen = true;
        } else if (name == "r") {
          if (r_seen) fail("protocol", "duplicate r");
          descriptor.header.r = size_number(value, "r");
          r_seen = true;
        } else if (name == "a") {
          if (a_seen) fail("protocol", "duplicate a");
          descriptor.header.a = size_number(value, "a");
          a_seen = true;
        } else if (name == "l") {
          if (l_seen) fail("protocol", "duplicate l");
          descriptor.header.l = size_number(value, "l");
          l_seen = true;
        } else if (name == "g") {
          if (g_seen) fail("protocol", "duplicate g");
          descriptor.header.g = size_number(value, "g");
          g_seen = true;
        } else if (name == "o") {
          if (o_seen) fail("protocol", "duplicate o");
          descriptor.header.o = size_number(value, "o");
          o_seen = true;
        } else if (name == "h") {
          if (h_seen) fail("protocol", "duplicate h");
          descriptor.header.h = size_number(value, "h");
          h_seen = true;
        } else if (name == "i") {
          if (i_seen) fail("protocol", "duplicate i");
          descriptor.header.i = size_number(value, "i");
          i_seen = true;
        } else if (name == "steps") {
          if (steps_seen) fail("protocol", "duplicate steps");
          descriptor.header.steps = size_number(value, "steps");
          steps_seen = true;
        } else if (name == "trace") {
          if (trace_seen) fail("protocol", "duplicate trace");
          if (value == "0") descriptor.header.trace = false;
          else if (value == "1") descriptor.header.trace = true;
          else fail("protocol", "trace must be exactly 0 or 1");
          trace_seen = true;
        } else {
          fail("protocol", "unknown head field");
        }
      }
      if (!op_seen || !layer_seen || !d_seen || !r_seen || !a_seen ||
          !l_seen || !g_seen || !o_seen || !h_seen || !i_seen ||
          !steps_seen || !trace_seen) {
        fail("protocol", "head must specify every field exactly once");
      }
      head_seen = true;
      validate_header(descriptor.header);
    } else if (fields[0] == "row") {
      if (!head_seen) fail("protocol", "row precedes the head line");
      if (fields.size() != 7) fail("protocol", "row field count");
      const std::size_t index = descriptor.rows.size();
      const bool convert = descriptor.header.op == "convert-woa";
      const std::vector<RowExpect> expected =
          expected_rows(descriptor.header, convert);
      if (index >= expected.size()) fail("protocol", "too many rows");
      Row row;
      row.expect = expected[index];
      if (fields[1] != row.expect.key) {
        fail("protocol", "row key order or name mismatch at " + row.expect.key);
      }
      if (fields[2] != row.expect.dtype) {
        fail("protocol", "row dtype mismatch at " + row.expect.key);
      }
      const std::vector<std::size_t> shape = shape_csv(fields[3]);
      if (shape != row.expect.shape) {
        fail("protocol", "row shape mismatch at " + row.expect.key);
      }
      row.path = path_from_hex(fields[4]);
      row.offset = size_number(fields[5], "offset");
      row.length = size_number(fields[6], "length");
      const std::size_t wanted =
          checked_size(product(row.expect.shape, element_bytes(row.expect.dtype),
                               row.expect.key.c_str()),
                       "row length");
      if (row.length != wanted) {
        fail("protocol", "row byte length mismatch at " + row.expect.key);
      }
      descriptor.rows.push_back(std::move(row));
    } else if (fields[0] == "output") {
      if (fields.size() != 2) fail("protocol", "output field count");
      if (descriptor.output_seen) fail("protocol", "duplicate output line");
      descriptor.output = path_from_hex(fields[1]);
      descriptor.output_seen = true;
    } else if (fields[0] == "sequence") {
      if (fields.size() != 4) fail("protocol", "sequence field count");
      if (descriptor.sequence_seen) fail("protocol", "duplicate sequence line");
      descriptor.sequence = path_from_hex(fields[1]);
      descriptor.sequence_bytes = size_number(fields[2], "sequence bytes");
      if (fields[3].size() != 64) fail("protocol", "sequence sha256 width");
      for (const char value : fields[3]) {
        if (!is_hex(value)) fail("protocol", "sequence sha256 is not hexadecimal");
      }
      descriptor.sequence_sha = std::string(fields[3]);
      descriptor.sequence_seen = true;
    } else {
      fail("protocol", "unknown descriptor line");
    }
  }

  if (!head_seen) fail("protocol", "descriptor has no head line");
  const bool convert = descriptor.header.op == "convert-woa";
  const std::size_t count = convert ? kConvertRowCount : kRowCount;
  if (descriptor.rows.size() != count) {
    fail("protocol", "descriptor row count does not match its op");
  }
  if (convert != descriptor.output_seen) {
    fail("protocol", "only convert-woa has exactly one output line");
  }
  return descriptor;
}

struct MappedPath {
  std::string path;
  support::MappedFile file;
};

class Files {
 public:
  explicit Files(const std::vector<Row>& rows) {
    maps_.reserve(rows.size());
    for (const Row& row : rows) {
      bool found = false;
      for (const MappedPath& mapped : maps_) {
        if (mapped.path == row.path) {
          found = true;
          break;
        }
      }
      if (!found) {
        MappedPath mapped;
        mapped.path = row.path;
        mapped.file.fd = ::open(row.path.c_str(), O_RDONLY);
        if (mapped.file.fd < 0) fail("io", "cannot open " + row.path);
        struct stat info {};
        if (::fstat(mapped.file.fd, &info) != 0) {
          fail("io", "cannot stat " + row.path);
        }
        if (info.st_size <= 0) fail("io", "empty file " + row.path);
        mapped.file.size = static_cast<std::size_t>(info.st_size);
        mapped.file.base = ::mmap(nullptr, mapped.file.size, PROT_READ,
                                  MAP_PRIVATE, mapped.file.fd, 0);
        if (mapped.file.base == MAP_FAILED) fail("io", "cannot mmap " + row.path);
        maps_.push_back(std::move(mapped));
      }
    }
  }

  std::span<const std::uint8_t> bytes(const Row& row) const {
    const MappedPath* found = nullptr;
    for (const MappedPath& mapped : maps_) {
      if (mapped.path == row.path) {
        found = &mapped;
        break;
      }
    }
    if (found == nullptr) fail("io", "descriptor path was not mapped");
    if (row.offset > found->file.size ||
        row.length > found->file.size - row.offset) {
      fail("io", row.expect.key + ": descriptor leaves its file");
    }
    const auto* begin =
        static_cast<const std::uint8_t*>(found->file.base) + row.offset;
    return {begin, row.length};
  }

  std::size_t size(const std::string& path) const {
    for (const MappedPath& mapped : maps_) {
      if (mapped.path == path) return mapped.file.size;
    }
    fail("io", "sequence path was not mapped");
  }

 private:
  std::vector<MappedPath> maps_;
};

class Weights {
 public:
  Weights(const Files& files, const Descriptor& descriptor) {
    copies16_.reserve(descriptor.rows.size());
    copies32_.reserve(descriptor.rows.size());
    for (const Row& row : descriptor.rows) {
      const auto raw = files.bytes(row);
      if (row.expect.dtype == "bf16") {
        if (row.offset % 2 != 0) {
          copies16_.emplace_back(raw.size() / 2);
          std::memcpy(copies16_.back().data(), raw.data(), raw.size());
          set16(row.expect.key, copies16_.back());
        } else {
          set16(row.expect.key,
                {reinterpret_cast<const std::uint16_t*>(raw.data()),
                 raw.size() / 2});
        }
      } else if (row.expect.dtype == "f32") {
        if (row.offset % 4 != 0) {
          copies32_.emplace_back(raw.size() / 4);
          std::memcpy(copies32_.back().data(), raw.data(), raw.size());
          set32(row.expect.key, copies32_.back());
        } else {
          set32(row.expect.key,
                {reinterpret_cast<const std::uint32_t*>(raw.data()),
                 raw.size() / 4});
        }
      } else {
        set8(row.expect.key, raw);
      }
    }
  }

  std::span<const std::uint8_t> u8(std::string_view key) const {
    return get8(std::string(key));
  }
  std::span<const std::uint16_t> u16(std::string_view key) const {
    return get16(std::string(key));
  }
  std::span<const std::uint32_t> u32(std::string_view key) const {
    return get32(std::string(key));
  }

 private:
  void set8(const std::string& key, std::span<const std::uint8_t> value) {
    const std::size_t index = index_for(key);
    span8_[index] = value;
    kind_[index] = 8;
  }
  void set16(const std::string& key, std::span<const std::uint16_t> value) {
    const std::size_t index = index_for(key);
    span16_[index] = value;
    kind_[index] = 16;
  }
  void set32(const std::string& key, std::span<const std::uint32_t> value) {
    const std::size_t index = index_for(key);
    span32_[index] = value;
    kind_[index] = 32;
  }
  std::size_t index_for(const std::string& key) {
    static const std::array<std::string, kRowCount> keys = {
        "wqa_weight", "wqa_scale", "wqb_weight", "wqb_scale", "wkv_weight",
        "wkv_scale", "woa_weight", "wob_weight", "wob_scale", "qnorm_weight",
        "kvnorm_weight", "sink", "indexer_wqb_weight", "indexer_wqb_scale",
        "indexer_weights_proj", "indexer_wk", "indexer_k_norm",
        "compressor_wkv", "compressor_wgate", "compressor_norm"};
    for (std::size_t index = 0; index < keys.size(); ++index) {
      if (keys[index] == key) return index;
    }
    fail("protocol", "unknown weight key " + key);
  }
  std::span<const std::uint8_t> get8(const std::string& key) const {
    const std::size_t index = index_for_const(key);
    if (kind_[index] != 8) fail("protocol", "weight kind mismatch for " + key);
    return span8_[index];
  }
  std::span<const std::uint16_t> get16(const std::string& key) const {
    const std::size_t index = index_for_const(key);
    if (kind_[index] != 16) fail("protocol", "weight kind mismatch for " + key);
    return span16_[index];
  }
  std::span<const std::uint32_t> get32(const std::string& key) const {
    const std::size_t index = index_for_const(key);
    if (kind_[index] != 32) fail("protocol", "weight kind mismatch for " + key);
    return span32_[index];
  }
  static std::size_t index_for_const(const std::string& key) {
    static const std::array<std::string, kRowCount> keys = {
        "wqa_weight", "wqa_scale", "wqb_weight", "wqb_scale", "wkv_weight",
        "wkv_scale", "woa_weight", "wob_weight", "wob_scale", "qnorm_weight",
        "kvnorm_weight", "sink", "indexer_wqb_weight", "indexer_wqb_scale",
        "indexer_weights_proj", "indexer_wk", "indexer_k_norm",
        "compressor_wkv", "compressor_wgate", "compressor_norm"};
    for (std::size_t index = 0; index < keys.size(); ++index) {
      if (keys[index] == key) return index;
    }
    fail("protocol", "unknown weight key " + key);
  }

  std::array<std::span<const std::uint8_t>, kRowCount> span8_{};
  std::array<std::span<const std::uint16_t>, kRowCount> span16_{};
  std::array<std::span<const std::uint32_t>, kRowCount> span32_{};
  std::array<unsigned, kRowCount> kind_{};
  std::vector<std::vector<std::uint16_t>> copies16_;
  std::vector<std::vector<std::uint32_t>> copies32_;
};

std::size_t file_size(const std::string& path) {
  struct stat info {};
  if (::stat(path.c_str(), &info) != 0) fail("io", "cannot stat " + path);
  if (info.st_size <= 0) fail("io", "empty file " + path);
  return static_cast<std::size_t>(info.st_size);
}

std::vector<std::uint16_t> read_sequence(const std::string& path,
                                         const Header& header) {
  std::ifstream source(path, std::ios::binary);
  if (!source) fail("io", "cannot open sequence " + path);
  source.seekg(0, std::ios::end);
  const std::streamoff length = source.tellg();
  if (length < 16 || static_cast<std::uint64_t>(length) > kMaxSequenceBytes) {
    fail("protocol", "sequence size is outside the accepted range");
  }
  source.seekg(0);
  std::vector<std::uint8_t> raw(static_cast<std::size_t>(length));
  source.read(reinterpret_cast<char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
  if (!source) fail("io", "cannot read sequence " + path);

  if (std::memcmp(raw.data(), kSequenceMagic.data(), kSequenceMagic.size()) != 0) {
    fail("protocol", "sequence magic is not P52SEQ01");
  }
  const auto read_u32 = [&raw](std::size_t at) {
    return static_cast<std::uint32_t>(raw[at]) |
           (static_cast<std::uint32_t>(raw[at + 1]) << 8) |
           (static_cast<std::uint32_t>(raw[at + 2]) << 16) |
           (static_cast<std::uint32_t>(raw[at + 3]) << 24);
  };
  const std::uint32_t steps = read_u32(8);
  const std::uint32_t zero = read_u32(12);
  if (zero != 0) fail("protocol", "sequence reserved word is not zero");
  if (steps != header.steps) {
    fail("protocol", "sequence step count differs from the descriptor");
  }
  const std::uint64_t wanted =
      16 + static_cast<std::uint64_t>(steps) * header.d * 2;
  if (wanted != static_cast<std::uint64_t>(raw.size())) {
    fail("protocol", "sequence byte length does not match steps and D");
  }
  std::vector<std::uint16_t> values(static_cast<std::size_t>(steps) * header.d);
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::size_t at = 16 + index * 2;
    values[index] = static_cast<std::uint16_t>(raw[at]) |
                    (static_cast<std::uint16_t>(raw[at + 1]) << 8);
  }
  return values;
}

struct Counts {
  std::size_t local_rows = 0, source_rows = 0, compressed_rows = 0;
  std::size_t selected = 0, local_slots = 0, slots = 0, blocks = 0;
  std::size_t candidate_rows = 0;
};

Counts counts_for(std::size_t position) {
  Counts size;
  size.local_rows = std::min<std::size_t>(position, kWindow - 1);
  size.source_rows = size.local_rows + 1;
  size.compressed_rows = (position + 1) / kRatio;
  size.selected = std::min(kTopk, size.compressed_rows);
  size.local_slots = position == 0 ? 1 : kWindow;
  size.slots = size.local_slots + size.selected;
  size.blocks = size.slots / kBlock + (size.slots % kBlock != 0);
  size.candidate_rows = size.source_rows + size.selected;
  return size;
}

template <class T>
void fill(std::vector<T>& values, T value) {
  std::fill(values.begin(), values.end(), value);
}

template <class T>
bool all_is(const std::vector<T>& values, T value) {
  return std::all_of(values.begin(), values.end(),
                     [value](T item) { return item == value; });
}

template <class T>
bool all_is(std::span<const T> values, T value) {
  return std::all_of(values.begin(), values.end(),
                     [value](T item) { return item == value; });
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t used, T value) {
  if (used > values.size()) return false;
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                     values.end(),
                     [value](T item) { return item == value; });
}

template <class T>
bool tail_is(std::span<const T> values, std::size_t used, T value) {
  if (used > values.size()) return false;
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                     values.end(),
                     [value](T item) { return item == value; });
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
std::span<T> prefix(std::vector<T>& values, std::size_t count) {
  if (count > values.size()) fail("internal", "workspace prefix exceeds storage");
  return {values.data(), count};
}

template <class T>
std::span<const T> prefix(const std::vector<T>& values, std::size_t count) {
  if (count > values.size()) fail("internal", "workspace prefix exceeds storage");
  return {values.data(), count};
}

class Arena {
 public:
  Arena(const Header& header)
      : header_(header),
        q_(header.a * header.l),
        middle_(header.g * header.o),
        group_k_(header.a * header.l / header.g),
        index_q_(header.h * header.i),
        max_local_(std::min<std::size_t>(header.steps - 1, kWindow - 1)),
        max_source_(max_local_ + 1),
        max_compressed_(header.steps / kRatio),
        max_selected_(std::min(kTopk, max_compressed_)),
        max_slots_(kWindow + max_selected_),
        max_blocks_(max_slots_ / kBlock + (max_slots_ % kBlock != 0)),
        max_candidates_(max_source_ + max_selected_) {
    const std::size_t d = header.d, r = header.r, l = header.l;
    const std::size_t h = header.h, i = header.i;
    const std::size_t idx = h * i;

    for (std::size_t slot = 0; slot < 2; ++slot) {
      pending_kv_[slot].assign(l + kPad, static_cast<std::uint32_t>(0));
      pending_score_[slot].assign(l + kPad, static_cast<std::uint32_t>(0));
    }
    comp_kv_.assign(l + kPad, kFill32);
    comp_score_.assign(l + kPad, kFill32);
    comp_pooled_.assign(l + kPad, kFill32);
    comp_norm_input_.assign(l + kPad, kFill16);
    comp_norm_normalized_.assign(l + kPad, kFill32);
    comp_norm_weighted_.assign(l + kPad, kFill32);
    latent_.assign(l + kPad, kFill16);

    ckv_wk_.assign(i + kPad, kFill32);
    ckv_knorm_normalized_.assign(i + kPad, kFill32);
    ckv_knorm_weighted_.assign(i + kPad, kFill32);
    ckv_index_rope_.assign(kRope + kPad, kFill32);
    ckv_main_rope_.assign(kRope + kPad, kFill32);
    ckv_index_projected_.assign(i + kPad, kFill16);
    ckv_index_normalized_.assign(i + kPad, kFill16);
    ckv_index_rotated_.assign(i + kPad, kFill16);
    ckv_main_rotated_.assign(l + kPad, kFill16);
    ckv_staged_main_packed_.assign(l / 2 + kPad, kFill8);
    ckv_staged_main_scales_.assign(l / 16 + kPad, kFill8);
    ckv_staged_index_packed_.assign(i / 2 + kPad, kFill8);
    ckv_staged_index_scales_.assign(i / 32 + kPad, kFill8);
    ckv_out_main_packed_.assign(l / 2 + kPad, kFill8);
    ckv_out_main_scales_.assign(l / 16 + kPad, kFill8);
    ckv_out_index_packed_.assign(i / 2 + kPad, kFill8);
    ckv_out_index_scales_.assign(i / 32 + kPad, kFill8);

    q_a_codes_.assign(d + kPad, kFill8);
    q_a_scales_.assign(d / kGroup + kPad, kFill8);
    q_b_codes_.assign(r + kPad, kFill8);
    q_b_scales_.assign(r / kGroup + kPad, kFill8);
    kv_linear_codes_.assign(d + kPad, kFill8);
    kv_linear_scales_.assign(d / kGroup + kPad, kFill8);
    q_norm_normalized_.assign(r + kPad, kFill32);
    q_norm_weighted_.assign(r + kPad, kFill32);
    kv_norm_normalized_.assign(l + kPad, kFill32);
    kv_norm_weighted_.assign(l + kPad, kFill32);
    q_a_bf16_.assign(r + kPad, kFill16);
    inner_qr_bf16_.assign(r + kPad, kFill16);
    kv_projected_bf16_.assign(l + kPad, kFill16);
    q_bf16_.assign(q_ + kPad, kFill16);
    kv_bf16_.assign(l + kPad, kFill16);

    qr_bf16_.assign(r + kPad, kFill16);
    projected_q_bf16_.assign(q_ + kPad, kFill16);
    projected_kv_bf16_.assign(l + kPad, kFill16);
    forward_rope_.assign((header.a + 1) * kRope + kPad, kFill32);
    inverse_rope_.assign(header.a * kRope + kPad, kFill32);
    rotated_q_bf16_.assign(q_ + kPad, kFill16);
    rotated_kv_bf16_.assign(l + kPad, kFill16);
    attn_kv_codes_.assign(l + kPad, kFill8);
    attn_kv_scales_.assign(l / kGroup + kPad, kFill8);
    work_current_kv_.assign(l + kPad, kFill16);

    idx_q_codes_.assign(r + kPad, kFill8);
    idx_q_scales_.assign(r / kGroup + kPad, kFill8);
    idx_weights_accumulator_.assign(h + kPad, kFill32);
    idx_q_rope_.assign(kRope + kPad, kFill32);
    idx_q_projected_.assign(idx + kPad, kFill16);
    idx_q_rotated_.assign(idx + kPad, kFill16);
    idx_q_reconstructed_.assign(idx + kPad, kFill16);
    idx_q_packed_.assign(idx / 2 + kPad, kFill8);
    idx_q_scales_packed_.assign(idx / kGroup + kPad, kFill8);
    idx_weights_projected_.assign(h + kPad, kFill16);
    idx_weights_scaled_.assign(h + kPad, kFill16);
    idx_k_row_.assign(i + kPad, kFill16);
    idx_score_.assign(max_compressed_ + kPad, kFill16);
    idx_selected_.assign(max_selected_ + kPad, kFillI32);
    work_selected_.assign(max_selected_ + kPad, kFillI32);

    candidates_.assign(max_candidates_ * l + kPad, kFill16);
    indices_.assign(max_slots_ + kPad, kFillI32);
    score_bits_.assign(header.a * max_slots_ + kPad, kFill32);
    exp_bits_.assign(header.a * max_slots_ + kPad, kFill32);
    weight_bf16_.assign(header.a * max_slots_ + kPad, kFill16);
    max_bits_.assign(header.a * max_blocks_ + kPad, kFill32);
    rescale_bits_.assign(header.a * max_blocks_ + kPad, kFill32);
    block_sum_bits_.assign(header.a * max_blocks_ + kPad, kFill32);
    running_sum_bits_.assign(header.a * max_blocks_ + kPad, kFill32);
    numerator_bits_.assign(q_ + kPad, kFill32);
    normalized_bits_.assign(q_ + kPad, kFill32);
    sink_exp_bits_.assign(header.a + kPad, kFill32);
    normalizer_bits_.assign(header.a + kPad, kFill32);
    attention_bf16_.assign(q_ + kPad, kFill16);
    inverse_bf16_.assign(q_ + kPad, kFill16);

    wo_a_accumulator_bits_.assign(middle_ + kPad, kFill32);
    wo_a_bf16_.assign(middle_ + kPad, kFill16);
    wo_b_input_codes_.assign(middle_ + kPad, kFill8);
    wo_b_input_scales_.assign(middle_ / kGroup + kPad, kFill8);
    wo_b_result_bf16_.assign(d + kPad, kFill16);
    work_hidden_bf16_.assign(d + kPad, kFill16);

    hidden_out_.assign(d + kPad, kFill16);
    current_kv_out_.assign(l + kPad, kFill16);

    t_qr_bf16_.assign(r + kPad, kFill16);
    t_projected_q_bf16_.assign(q_ + kPad, kFill16);
    t_projected_kv_bf16_.assign(l + kPad, kFill16);
    t_rotated_q_bf16_.assign(q_ + kPad, kFill16);
    t_rotated_kv_bf16_.assign(l + kPad, kFill16);
    t_kv_codes_.assign(l + kPad, kFill8);
    t_kv_scales_.assign(l / kGroup + kPad, kFill8);
    t_selected_.assign(max_selected_ + kPad, kFillI32);
    t_candidates_bf16_.assign(max_candidates_ * l + kPad, kFill16);
    t_indices_.assign(max_slots_ + kPad, kFillI32);
    t_attention_bf16_.assign(q_ + kPad, kFill16);
    t_inverse_bf16_.assign(q_ + kPad, kFill16);
  }

  std::size_t q() const { return q_; }
  std::size_t middle() const { return middle_; }
  std::size_t group_k() const { return group_k_; }
  std::size_t index_q() const { return index_q_; }

  void poison(std::size_t output_slot) {
    fill(pending_kv_[output_slot], kFill32);
    fill(pending_score_[output_slot], kFill32);
    fill(comp_kv_, kFill32);
    fill(comp_score_, kFill32);
    fill(comp_pooled_, kFill32);
    fill(comp_norm_input_, kFill16);
    fill(comp_norm_normalized_, kFill32);
    fill(comp_norm_weighted_, kFill32);
    fill(latent_, kFill16);
    fill(ckv_wk_, kFill32);
    fill(ckv_knorm_normalized_, kFill32);
    fill(ckv_knorm_weighted_, kFill32);
    fill(ckv_index_rope_, kFill32);
    fill(ckv_main_rope_, kFill32);
    fill(ckv_index_projected_, kFill16);
    fill(ckv_index_normalized_, kFill16);
    fill(ckv_index_rotated_, kFill16);
    fill(ckv_main_rotated_, kFill16);
    fill(ckv_staged_main_packed_, kFill8);
    fill(ckv_staged_main_scales_, kFill8);
    fill(ckv_staged_index_packed_, kFill8);
    fill(ckv_staged_index_scales_, kFill8);
    fill(ckv_out_main_packed_, kFill8);
    fill(ckv_out_main_scales_, kFill8);
    fill(ckv_out_index_packed_, kFill8);
    fill(ckv_out_index_scales_, kFill8);
    poison_attention();
  }

  void poison_attention() {
    fill(q_a_codes_, kFill8);
    fill(q_a_scales_, kFill8);
    fill(q_b_codes_, kFill8);
    fill(q_b_scales_, kFill8);
    fill(kv_linear_codes_, kFill8);
    fill(kv_linear_scales_, kFill8);
    fill(q_norm_normalized_, kFill32);
    fill(q_norm_weighted_, kFill32);
    fill(kv_norm_normalized_, kFill32);
    fill(kv_norm_weighted_, kFill32);
    fill(q_a_bf16_, kFill16);
    fill(inner_qr_bf16_, kFill16);
    fill(kv_projected_bf16_, kFill16);
    fill(q_bf16_, kFill16);
    fill(kv_bf16_, kFill16);
    fill(qr_bf16_, kFill16);
    fill(projected_q_bf16_, kFill16);
    fill(projected_kv_bf16_, kFill16);
    fill(forward_rope_, kFill32);
    fill(inverse_rope_, kFill32);
    fill(rotated_q_bf16_, kFill16);
    fill(rotated_kv_bf16_, kFill16);
    fill(attn_kv_codes_, kFill8);
    fill(attn_kv_scales_, kFill8);
    fill(work_current_kv_, kFill16);
    fill(idx_q_codes_, kFill8);
    fill(idx_q_scales_, kFill8);
    fill(idx_weights_accumulator_, kFill32);
    fill(idx_q_rope_, kFill32);
    fill(idx_q_projected_, kFill16);
    fill(idx_q_rotated_, kFill16);
    fill(idx_q_reconstructed_, kFill16);
    fill(idx_q_packed_, kFill8);
    fill(idx_q_scales_packed_, kFill8);
    fill(idx_weights_projected_, kFill16);
    fill(idx_weights_scaled_, kFill16);
    fill(idx_k_row_, kFill16);
    fill(idx_score_, kFill16);
    fill(idx_selected_, kFillI32);
    fill(work_selected_, kFillI32);
    fill(candidates_, kFill16);
    fill(indices_, kFillI32);
    fill(score_bits_, kFill32);
    fill(exp_bits_, kFill32);
    fill(weight_bf16_, kFill16);
    fill(max_bits_, kFill32);
    fill(rescale_bits_, kFill32);
    fill(block_sum_bits_, kFill32);
    fill(running_sum_bits_, kFill32);
    fill(numerator_bits_, kFill32);
    fill(normalized_bits_, kFill32);
    fill(sink_exp_bits_, kFill32);
    fill(normalizer_bits_, kFill32);
    fill(attention_bf16_, kFill16);
    fill(inverse_bf16_, kFill16);
    fill(wo_a_accumulator_bits_, kFill32);
    fill(wo_a_bf16_, kFill16);
    fill(wo_b_input_codes_, kFill8);
    fill(wo_b_input_scales_, kFill8);
    fill(wo_b_result_bf16_, kFill16);
    fill(work_hidden_bf16_, kFill16);
    fill(hidden_out_, kFill16);
    fill(current_kv_out_, kFill16);
    fill(t_qr_bf16_, kFill16);
    fill(t_projected_q_bf16_, kFill16);
    fill(t_projected_kv_bf16_, kFill16);
    fill(t_rotated_q_bf16_, kFill16);
    fill(t_rotated_kv_bf16_, kFill16);
    fill(t_kv_codes_, kFill8);
    fill(t_kv_scales_, kFill8);
    fill(t_selected_, kFillI32);
    fill(t_candidates_bf16_, kFill16);
    fill(t_indices_, kFillI32);
    fill(t_attention_bf16_, kFill16);
    fill(t_inverse_bf16_, kFill16);
  }

  std::span<std::uint32_t> state_kv(std::size_t slot, std::size_t l) {
    return prefix(pending_kv_[slot], l);
  }
  std::span<const std::uint32_t> state_kv(std::size_t slot, std::size_t l) const {
    return prefix(pending_kv_[slot], l);
  }
  std::span<std::uint32_t> state_score(std::size_t slot, std::size_t l) {
    return prefix(pending_score_[slot], l);
  }
  std::span<const std::uint32_t> state_score(std::size_t slot,
                                             std::size_t l) const {
    return prefix(pending_score_[slot], l);
  }
  void zero_state(std::size_t slot, std::size_t l) {
    std::fill(pending_kv_[slot].begin(),
              pending_kv_[slot].begin() + static_cast<std::ptrdiff_t>(l),
              std::uint32_t{0});
    std::fill(pending_score_[slot].begin(),
              pending_score_[slot].begin() + static_cast<std::ptrdiff_t>(l),
              std::uint32_t{0});
  }

  attn::CompressorWorkspace compressor_work() {
    return {whole(comp_kv_), whole(comp_score_), whole(comp_pooled_),
            whole(comp_norm_input_),
            {whole(comp_norm_normalized_), whole(comp_norm_weighted_)}};
  }
  std::span<std::uint16_t> latent() { return prefix(latent_, header_.l); }

  attn::CompressedKvWorkspace ckv_work() {
    return {{whole(ckv_wk_)},
            {whole(ckv_knorm_normalized_), whole(ckv_knorm_weighted_)},
            {whole(ckv_index_rope_)},
            {whole(ckv_main_rope_)},
            whole(ckv_index_projected_),
            whole(ckv_index_normalized_),
            whole(ckv_index_rotated_),
            whole(ckv_main_rotated_),
            {whole(ckv_staged_main_packed_), whole(ckv_staged_main_scales_),
             whole(ckv_staged_index_packed_), whole(ckv_staged_index_scales_)}};
  }
  attn::CompressedKvRows ckv_out() {
    return {whole(ckv_out_main_packed_), whole(ckv_out_main_scales_),
            whole(ckv_out_index_packed_), whole(ckv_out_index_scales_)};
  }

  attn::CompressedAttentionWorkspace attention_work() {
    attn::CompressedAttentionWorkspace work{};
    work.projection = {{whole(q_a_codes_), whole(q_a_scales_)},
                       {whole(q_b_codes_), whole(q_b_scales_)},
                       {whole(kv_linear_codes_), whole(kv_linear_scales_)},
                       {whole(q_norm_normalized_), whole(q_norm_weighted_)},
                       {whole(kv_norm_normalized_), whole(kv_norm_weighted_)},
                       whole(q_a_bf16_),
                       whole(inner_qr_bf16_),
                       whole(kv_projected_bf16_),
                       whole(q_bf16_),
                       whole(kv_bf16_)};
    work.qr_bf16 = whole(qr_bf16_);
    work.projected_q_bf16 = whole(projected_q_bf16_);
    work.projected_kv_bf16 = whole(projected_kv_bf16_);
    work.forward_rope.rotated_bits = whole(forward_rope_);
    work.inverse_rope.rotated_bits = whole(inverse_rope_);
    work.rotated_q_bf16 = whole(rotated_q_bf16_);
    work.rotated_kv_bf16 = whole(rotated_kv_bf16_);
    work.kv_codes = whole(attn_kv_codes_);
    work.kv_scales = whole(attn_kv_scales_);
    work.current_kv_bf16 = whole(work_current_kv_);
    work.indexer = {df::quant::Fp8LinearWorkspace{whole(idx_q_codes_),
                                                 whole(idx_q_scales_)},
                    df::core::Bf16GroupedLinearWorkspace{
                        whole(idx_weights_accumulator_)},
                    df::core::RopeWorkspace{whole(idx_q_rope_)},
                    whole(idx_q_projected_),
                    whole(idx_q_rotated_),
                    whole(idx_q_reconstructed_),
                    whole(idx_q_packed_),
                    whole(idx_q_scales_packed_),
                    whole(idx_weights_projected_),
                    whole(idx_weights_scaled_),
                    whole(idx_k_row_),
                    whole(idx_score_),
                    whole(idx_selected_)};
    work.selected = whole(work_selected_);
    work.candidates_bf16 = whole(candidates_);
    work.indices = whole(indices_);
    work.attention = {whole(score_bits_), whole(exp_bits_),
                      whole(weight_bf16_), whole(max_bits_),
                      whole(rescale_bits_), whole(block_sum_bits_),
                      whole(running_sum_bits_), whole(numerator_bits_),
                      whole(normalized_bits_), whole(sink_exp_bits_),
                      whole(normalizer_bits_)};
    work.attention_bf16 = whole(attention_bf16_);
    work.inverse_bf16 = whole(inverse_bf16_);
    work.output_projection = {{whole(wo_a_accumulator_bits_)},
                              whole(wo_a_bf16_),
                              {whole(wo_b_input_codes_),
                               whole(wo_b_input_scales_)},
                              whole(wo_b_result_bf16_)};
    work.hidden_bf16 = whole(work_hidden_bf16_);
    return work;
  }

  attn::detail::CompressedAttentionTrace trace_view() {
    return {whole(t_qr_bf16_),
            whole(t_projected_q_bf16_),
            whole(t_projected_kv_bf16_),
            whole(t_rotated_q_bf16_),
            whole(t_rotated_kv_bf16_),
            whole(t_kv_codes_),
            whole(t_kv_scales_),
            whole(t_selected_),
            whole(t_candidates_bf16_),
            whole(t_indices_),
            whole(t_attention_bf16_),
            whole(t_inverse_bf16_)};
  }

  std::span<std::uint16_t> hidden_out() {
    return prefix(hidden_out_, header_.d);
  }
  std::span<std::uint16_t> current_out() {
    return prefix(current_kv_out_, header_.l);
  }
  std::span<std::uint16_t> hidden_full() { return whole(hidden_out_); }
  std::span<std::uint16_t> current_full() { return whole(current_kv_out_); }

  const Header& header() const { return header_; }

  // Tail and observation checks shared by both production paths.
  bool upstream_tails(std::size_t used_l, std::size_t used_i, bool completed) {
    const std::size_t l = header_.l, i = header_.i;
    (void)used_l;
    (void)used_i;
    if (!tail_is(comp_kv_, l, kFill32) || !tail_is(comp_score_, l, kFill32)) {
      return false;
    }
    if (!completed) {
      return all_is(comp_pooled_, kFill32) &&
             all_is(comp_norm_input_, kFill16) &&
             all_is(comp_norm_normalized_, kFill32) &&
             all_is(comp_norm_weighted_, kFill32) && all_is(latent_, kFill16) &&
             all_is(ckv_wk_, kFill32) &&
             all_is(ckv_knorm_normalized_, kFill32) &&
             all_is(ckv_knorm_weighted_, kFill32) &&
             all_is(ckv_index_rope_, kFill32) &&
             all_is(ckv_main_rope_, kFill32) &&
             all_is(ckv_index_projected_, kFill16) &&
             all_is(ckv_index_normalized_, kFill16) &&
             all_is(ckv_index_rotated_, kFill16) &&
             all_is(ckv_main_rotated_, kFill16) &&
             all_is(ckv_staged_main_packed_, kFill8) &&
             all_is(ckv_staged_main_scales_, kFill8) &&
             all_is(ckv_staged_index_packed_, kFill8) &&
             all_is(ckv_staged_index_scales_, kFill8) &&
             all_is(ckv_out_main_packed_, kFill8) &&
             all_is(ckv_out_main_scales_, kFill8) &&
             all_is(ckv_out_index_packed_, kFill8) &&
             all_is(ckv_out_index_scales_, kFill8);
    }
    return tail_is(comp_pooled_, l, kFill32) &&
           tail_is(comp_norm_input_, l, kFill16) &&
           tail_is(comp_norm_normalized_, l, kFill32) &&
           tail_is(comp_norm_weighted_, l, kFill32) &&
           tail_is(latent_, l, kFill16) && tail_is(ckv_wk_, i, kFill32) &&
           tail_is(ckv_knorm_normalized_, i, kFill32) &&
           tail_is(ckv_knorm_weighted_, i, kFill32) &&
           tail_is(ckv_index_rope_, kRope, kFill32) &&
           tail_is(ckv_main_rope_, kRope, kFill32) &&
           tail_is(ckv_index_projected_, i, kFill16) &&
           tail_is(ckv_index_normalized_, i, kFill16) &&
           tail_is(ckv_index_rotated_, i, kFill16) &&
           tail_is(ckv_main_rotated_, l, kFill16) &&
           tail_is(ckv_staged_main_packed_, l / 2, kFill8) &&
           tail_is(ckv_staged_main_scales_, l / 16, kFill8) &&
           tail_is(ckv_staged_index_packed_, i / 2, kFill8) &&
           tail_is(ckv_staged_index_scales_, i / 32, kFill8) &&
           tail_is(ckv_out_main_packed_, l / 2, kFill8) &&
           tail_is(ckv_out_main_scales_, l / 16, kFill8) &&
           tail_is(ckv_out_index_packed_, i / 2, kFill8) &&
           tail_is(ckv_out_index_scales_, i / 32, kFill8);
  }

  bool attention_tails(const Counts& size, bool trace) {
    const std::size_t a = header_.a, l = header_.l, i = header_.i;
    const std::size_t q = q_, h = header_.h, d = header_.d;
    const std::size_t compressed = size.compressed_rows;
    const std::size_t selected = size.selected;
    const std::size_t slots = size.slots;
    const std::size_t blocks = size.blocks;
    const std::size_t candidate_values = size.candidate_rows * l;
    const std::size_t slot_values = a * slots;
    const std::size_t block_values = a * blocks;
    const bool indexed = compressed != 0;
    const std::size_t index_prefix = indexed ? i : 0;

    if (!tail_is(q_a_codes_, d, kFill8) ||
        !tail_is(q_a_scales_, d / kGroup, kFill8) ||
        !tail_is(q_b_codes_, header_.r, kFill8) ||
        !tail_is(q_b_scales_, header_.r / kGroup, kFill8) ||
        !tail_is(kv_linear_codes_, d, kFill8) ||
        !tail_is(kv_linear_scales_, d / kGroup, kFill8) ||
        !tail_is(q_norm_normalized_, header_.r, kFill32) ||
        !tail_is(q_norm_weighted_, header_.r, kFill32) ||
        !tail_is(kv_norm_normalized_, l, kFill32) ||
        !tail_is(kv_norm_weighted_, l, kFill32) ||
        !tail_is(q_a_bf16_, header_.r, kFill16) ||
        !tail_is(inner_qr_bf16_, header_.r, kFill16) ||
        !tail_is(kv_projected_bf16_, l, kFill16) ||
        !tail_is(q_bf16_, q, kFill16) || !tail_is(kv_bf16_, l, kFill16) ||
        !tail_is(qr_bf16_, header_.r, kFill16) ||
        !tail_is(projected_q_bf16_, q, kFill16) ||
        !tail_is(projected_kv_bf16_, l, kFill16) ||
        !tail_is(forward_rope_, (a + 1) * kRope, kFill32) ||
        !tail_is(inverse_rope_, a * kRope, kFill32) ||
        !tail_is(rotated_q_bf16_, q, kFill16) ||
        !tail_is(rotated_kv_bf16_, l, kFill16) ||
        !tail_is(attn_kv_codes_, l, kFill8) ||
        !tail_is(attn_kv_scales_, l / kGroup, kFill8) ||
        !tail_is(work_current_kv_, l, kFill16) ||
        !tail_is(candidates_, candidate_values, kFill16) ||
        !tail_is(indices_, slots, kFillI32) ||
        !tail_is(score_bits_, slot_values, kFill32) ||
        !tail_is(exp_bits_, slot_values, kFill32) ||
        !tail_is(weight_bf16_, slot_values, kFill16) ||
        !tail_is(max_bits_, block_values, kFill32) ||
        !tail_is(rescale_bits_, block_values, kFill32) ||
        !tail_is(block_sum_bits_, block_values, kFill32) ||
        !tail_is(running_sum_bits_, block_values, kFill32) ||
        !tail_is(numerator_bits_, q, kFill32) ||
        !tail_is(normalized_bits_, q, kFill32) ||
        !tail_is(sink_exp_bits_, a, kFill32) ||
        !tail_is(normalizer_bits_, a, kFill32) ||
        !tail_is(attention_bf16_, q, kFill16) ||
        !tail_is(inverse_bf16_, q, kFill16) ||
        !tail_is(wo_a_accumulator_bits_, middle_, kFill32) ||
        !tail_is(wo_a_bf16_, middle_, kFill16) ||
        !tail_is(wo_b_input_codes_, middle_, kFill8) ||
        !tail_is(wo_b_input_scales_, middle_ / kGroup, kFill8) ||
        !tail_is(wo_b_result_bf16_, d, kFill16) ||
        !tail_is(work_hidden_bf16_, d, kFill16) ||
        !tail_is(hidden_out_, d, kFill16) ||
        !tail_is(current_kv_out_, l, kFill16)) {
      return false;
    }

    if (!indexed) {
      if (!all_is(idx_q_codes_, kFill8) || !all_is(idx_q_scales_, kFill8) ||
          !all_is(idx_weights_accumulator_, kFill32) ||
          !all_is(idx_q_rope_, kFill32) ||
          !all_is(idx_q_projected_, kFill16) ||
          !all_is(idx_q_rotated_, kFill16) ||
          !all_is(idx_q_reconstructed_, kFill16) ||
          !all_is(idx_q_packed_, kFill8) ||
          !all_is(idx_q_scales_packed_, kFill8) ||
          !all_is(idx_weights_projected_, kFill16) ||
          !all_is(idx_weights_scaled_, kFill16) ||
          !all_is(idx_k_row_, kFill16) || !all_is(idx_score_, kFill16) ||
          !all_is(idx_selected_, kFillI32) || !all_is(work_selected_, kFillI32)) {
        return false;
      }
    } else {
      if (!tail_is(idx_q_codes_, header_.r, kFill8) ||
          !tail_is(idx_q_scales_, header_.r / kGroup, kFill8) ||
          !tail_is(idx_weights_accumulator_, h, kFill32) ||
          !tail_is(idx_q_rope_, kRope, kFill32) ||
          !tail_is(idx_q_projected_, index_q_, kFill16) ||
          !tail_is(idx_q_rotated_, index_q_, kFill16) ||
          !tail_is(idx_q_reconstructed_, index_q_, kFill16) ||
          !tail_is(idx_q_packed_, index_q_ / 2, kFill8) ||
          !tail_is(idx_q_scales_packed_, index_q_ / kGroup, kFill8) ||
          !tail_is(idx_weights_projected_, h, kFill16) ||
          !tail_is(idx_weights_scaled_, h, kFill16) ||
          !tail_is(idx_k_row_, index_prefix, kFill16) ||
          !tail_is(idx_score_, compressed, kFill16) ||
          !tail_is(idx_selected_, selected, kFillI32) ||
          !tail_is(work_selected_, selected, kFillI32)) {
        return false;
      }
    }
    (void)i;

    if (trace) {
      return tail_is(t_qr_bf16_, header_.r, kFill16) &&
             tail_is(t_projected_q_bf16_, q, kFill16) &&
             tail_is(t_projected_kv_bf16_, l, kFill16) &&
             tail_is(t_rotated_q_bf16_, q, kFill16) &&
             tail_is(t_rotated_kv_bf16_, l, kFill16) &&
             tail_is(t_kv_codes_, l, kFill8) &&
             tail_is(t_kv_scales_, l / kGroup, kFill8) &&
             tail_is(t_selected_, selected, kFillI32) &&
             tail_is(t_candidates_bf16_, candidate_values, kFill16) &&
             tail_is(t_indices_, slots, kFillI32) &&
             tail_is(t_attention_bf16_, q, kFill16) &&
             tail_is(t_inverse_bf16_, q, kFill16);
    }
    return all_is(t_qr_bf16_, kFill16) &&
           all_is(t_projected_q_bf16_, kFill16) &&
           all_is(t_projected_kv_bf16_, kFill16) &&
           all_is(t_rotated_q_bf16_, kFill16) &&
           all_is(t_rotated_kv_bf16_, kFill16) &&
           all_is(t_kv_codes_, kFill8) && all_is(t_kv_scales_, kFill8) &&
           all_is(t_selected_, kFillI32) &&
           all_is(t_candidates_bf16_, kFill16) &&
           all_is(t_indices_, kFillI32) &&
           all_is(t_attention_bf16_, kFill16) &&
           all_is(t_inverse_bf16_, kFill16);
  }

  std::vector<std::uint8_t> history_main_packed;
  std::vector<std::uint8_t> history_main_scales;
  std::vector<std::uint8_t> history_index_packed;
  std::vector<std::uint8_t> history_index_scales;
  std::vector<std::uint16_t> local_history;

  std::span<const std::uint32_t> pending_kv(std::size_t slot) const {
    return prefix(pending_kv_[slot], header_.l);
  }
  std::span<const std::uint32_t> pending_score(std::size_t slot) const {
    return prefix(pending_score_[slot], header_.l);
  }

 private:
  Header header_;
  std::size_t q_, middle_, group_k_, index_q_;
  std::size_t max_local_, max_source_, max_compressed_, max_selected_;
  std::size_t max_slots_, max_blocks_, max_candidates_;

  std::array<std::vector<std::uint32_t>, 2> pending_kv_;
  std::array<std::vector<std::uint32_t>, 2> pending_score_;
  std::vector<std::uint32_t> comp_kv_, comp_score_, comp_pooled_;
  std::vector<std::uint16_t> comp_norm_input_;
  std::vector<std::uint32_t> comp_norm_normalized_, comp_norm_weighted_;
  std::vector<std::uint16_t> latent_;

  std::vector<std::uint32_t> ckv_wk_;
  std::vector<std::uint32_t> ckv_knorm_normalized_, ckv_knorm_weighted_;
  std::vector<std::uint32_t> ckv_index_rope_, ckv_main_rope_;
  std::vector<std::uint16_t> ckv_index_projected_, ckv_index_normalized_;
  std::vector<std::uint16_t> ckv_index_rotated_, ckv_main_rotated_;
  std::vector<std::uint8_t> ckv_staged_main_packed_, ckv_staged_main_scales_;
  std::vector<std::uint8_t> ckv_staged_index_packed_, ckv_staged_index_scales_;
  std::vector<std::uint8_t> ckv_out_main_packed_, ckv_out_main_scales_;
  std::vector<std::uint8_t> ckv_out_index_packed_, ckv_out_index_scales_;

  std::vector<std::uint8_t> q_a_codes_, q_a_scales_, q_b_codes_, q_b_scales_;
  std::vector<std::uint8_t> kv_linear_codes_, kv_linear_scales_;
  std::vector<std::uint32_t> q_norm_normalized_, q_norm_weighted_;
  std::vector<std::uint32_t> kv_norm_normalized_, kv_norm_weighted_;
  std::vector<std::uint16_t> q_a_bf16_, inner_qr_bf16_, kv_projected_bf16_;
  std::vector<std::uint16_t> q_bf16_, kv_bf16_;
  std::vector<std::uint16_t> qr_bf16_, projected_q_bf16_, projected_kv_bf16_;
  std::vector<std::uint32_t> forward_rope_, inverse_rope_;
  std::vector<std::uint16_t> rotated_q_bf16_, rotated_kv_bf16_;
  std::vector<std::uint8_t> attn_kv_codes_, attn_kv_scales_;
  std::vector<std::uint16_t> work_current_kv_;
  std::vector<std::uint8_t> idx_q_codes_, idx_q_scales_;
  std::vector<std::uint32_t> idx_weights_accumulator_, idx_q_rope_;
  std::vector<std::uint16_t> idx_q_projected_, idx_q_rotated_;
  std::vector<std::uint16_t> idx_q_reconstructed_;
  std::vector<std::uint8_t> idx_q_packed_, idx_q_scales_packed_;
  std::vector<std::uint16_t> idx_weights_projected_, idx_weights_scaled_;
  std::vector<std::uint16_t> idx_k_row_, idx_score_;
  std::vector<std::int32_t> idx_selected_, work_selected_;
  std::vector<std::uint16_t> candidates_;
  std::vector<std::int32_t> indices_;
  std::vector<std::uint32_t> score_bits_, exp_bits_;
  std::vector<std::uint16_t> weight_bf16_;
  std::vector<std::uint32_t> max_bits_, rescale_bits_, block_sum_bits_;
  std::vector<std::uint32_t> running_sum_bits_, numerator_bits_;
  std::vector<std::uint32_t> normalized_bits_, sink_exp_bits_, normalizer_bits_;
  std::vector<std::uint16_t> attention_bf16_, inverse_bf16_;
  std::vector<std::uint32_t> wo_a_accumulator_bits_;
  std::vector<std::uint16_t> wo_a_bf16_;
  std::vector<std::uint8_t> wo_b_input_codes_, wo_b_input_scales_;
  std::vector<std::uint16_t> wo_b_result_bf16_, work_hidden_bf16_;
  std::vector<std::uint16_t> hidden_out_, current_kv_out_;
  std::vector<std::uint16_t> t_qr_bf16_, t_projected_q_bf16_;
  std::vector<std::uint16_t> t_projected_kv_bf16_, t_rotated_q_bf16_;
  std::vector<std::uint16_t> t_rotated_kv_bf16_;
  std::vector<std::uint8_t> t_kv_codes_, t_kv_scales_;
  std::vector<std::int32_t> t_selected_;
  std::vector<std::uint16_t> t_candidates_bf16_;
  std::vector<std::int32_t> t_indices_;
  std::vector<std::uint16_t> t_attention_bf16_, t_inverse_bf16_;
};

support::Outcome guarded(const std::function<void()>& function) {
  const unsigned before = _mm_getcsr();
  support::Outcome result;
  try {
    function();
  } catch (const std::overflow_error& error) {
    result.kind = support::Outcome::overflow;
    result.message = error.what();
  } catch (const std::invalid_argument& error) {
    result.kind = support::Outcome::invalid;
    result.message = error.what();
  } catch (const std::runtime_error& error) {
    result.kind = support::Outcome::runtime;
    result.message = error.what();
  }
  if (_mm_getcsr() != before) fail("environment", "production call changed MXCSR");
  return result;
}

void require_ok(const support::Outcome& outcome, const char* stage) {
  if (outcome.kind != support::Outcome::ok) {
    fail(support::kind_name(outcome.kind),
         std::string(stage) + ": " + outcome.message);
  }
}

std::uint64_t checksum_rows(const Files& files, const Descriptor& descriptor) {
  std::uint64_t total = 1469598103934665603ull;
  for (const Row& row : descriptor.rows) {
    const auto bytes = files.bytes(row);
    for (const std::uint8_t value : bytes) {
      total ^= value;
      total *= 1099511628211ull;
    }
  }
  return total;
}

void write_all_exclusive(const std::string& path,
                         std::span<const std::uint16_t> values) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0) fail("io", "cannot create conversion output " + path);
  const auto* data = reinterpret_cast<const std::uint8_t*>(values.data());
  std::size_t remaining = values.size_bytes();
  bool ok = true;
  while (remaining != 0) {
    const ssize_t written = ::write(fd, data, remaining);
    if (written <= 0) {
      ok = false;
      break;
    }
    data += written;
    remaining -= static_cast<std::size_t>(written);
  }
  if (::close(fd) != 0) ok = false;
  if (!ok) {
    ::unlink(path.c_str());
    fail("io", "cannot write conversion output " + path);
  }
}

std::string convert_woa(const Descriptor& descriptor) {
  const Files files(descriptor.rows);
  const Header& header = descriptor.header;
  const Row& weight = descriptor.rows[0];
  const Row& scale = descriptor.rows[1];
  const auto codes = files.bytes(weight);
  const auto scales = files.bytes(scale);
  const std::size_t m = header.g * header.o;
  const std::size_t k = (header.a * header.l) / header.g;
  std::vector<std::uint16_t> output(m * k, 0xDEADu);
  const std::array<std::size_t, 2> code_shape{m, k};
  const std::array<std::size_t, 2> scale_shape{m / kGroup, k / kGroup};
  const support::Outcome outcome = guarded([&] {
    quant::dequantize_fp8_weights(codes, code_shape, scales, scale_shape, output);
  });
  require_ok(outcome, "wo_a conversion");
  write_all_exclusive(descriptor.output, output);
  return "ok ; converted_bytes=" + std::to_string(output.size() * 2);
}

template <class T>
void emit(std::string& output, std::string_view name, std::span<T> values,
          std::size_t width) {
  support::segment(output, name,
                   std::span<const T>(values.data(), values.size()), width);
}

std::string run(const Descriptor& descriptor, const std::string& sequence_path,
                bool trace_requested) {
  const Header& header = descriptor.header;
  if (trace_requested != header.trace) {
    fail("protocol", "--trace differs from the descriptor head");
  }
  if (descriptor.sequence_seen) {
    if (descriptor.sequence != sequence_path) {
      fail("protocol", "descriptor sequence path differs from --sequence");
    }
  }
  const Files files(descriptor.rows);
  if (descriptor.sequence_seen &&
      file_size(descriptor.sequence) != descriptor.sequence_bytes) {
    fail("protocol", "descriptor sequence byte count differs from the file");
  }
  const std::vector<std::uint16_t> sequence = read_sequence(sequence_path, header);
  const Weights weights(files, descriptor);
  const bool public_shape = is_public_shape(header);
  const std::uint64_t weights_start = checksum_rows(files, descriptor);

  Arena arena(header);
  const std::size_t d = header.d, l = header.l, r = header.r;
  const std::size_t index = header.i;
  const std::size_t index_q = header.h * header.i;
  const std::size_t group_k = (header.a * header.l) / header.g;
  const std::size_t middle = header.g * header.o;
  std::uint32_t input_slot = 0, output_slot = 1;
  arena.zero_state(input_slot, l);
  std::size_t compressed_rows = 0;

  arena.history_main_packed.reserve((header.steps / kRatio) * (l / 2));
  arena.history_main_scales.reserve((header.steps / kRatio) * (l / 16));
  arena.history_index_packed.reserve((header.steps / kRatio) * (index / 2));
  arena.history_index_scales.reserve((header.steps / kRatio) * (index / 32));
  arena.local_history.reserve((header.steps - 1) * l);

  const attn::CompressorParams compressor_params{
      weights.u16("compressor_wkv"), weights.u16("compressor_wgate"),
      weights.u16("compressor_norm")};
  const attn::CompressedKvParams compressed_params{
      weights.u16("indexer_wk"), weights.u16("indexer_k_norm")};
  const attn::CompressedAttentionParams attention_params{
      core::AttentionProjectionParams{
          {r, d, weights.u8("wqa_weight"), weights.u8("wqa_scale")},
          {header.a * l, r, weights.u8("wqb_weight"),
           weights.u8("wqb_scale")},
          {l, d, weights.u8("wkv_weight"), weights.u8("wkv_scale")},
          weights.u16("qnorm_weight"),
          weights.u16("kvnorm_weight")},
      attn::FullIndexerParams{
          {index_q, r, weights.u8("indexer_wqb_weight"),
           weights.u8("indexer_wqb_scale")},
          weights.u16("indexer_weights_proj")},
      core::AttentionOutputProjectionParams{
          {header.g, header.o, group_k, weights.u16("woa_weight")},
          {d, middle, weights.u8("wob_weight"), weights.u8("wob_scale")}},
      weights.u32("sink")};

  std::string response;
  response += kVersion;
  response += " response op=run layer=";
  response += std::to_string(kLayer);
  response += " d=";
  response += std::to_string(d);
  response += " r=";
  response += std::to_string(r);
  response += " a=";
  response += std::to_string(header.a);
  response += " l=";
  response += std::to_string(l);
  response += " g=";
  response += std::to_string(header.g);
  response += " o=";
  response += std::to_string(header.o);
  response += " h=";
  response += std::to_string(header.h);
  response += " i=";
  response += std::to_string(index);
  response += " steps=";
  response += std::to_string(header.steps);
  response += " trace=";
  response += header.trace ? "1" : "0";
  response += '\n';

  for (std::size_t step = 0; step < header.steps; ++step) {
    const std::uint32_t position = static_cast<std::uint32_t>(step);
    const Counts size = counts_for(step);
    const bool completed = step % kRatio == 1;
    arena.poison(output_slot);

    const auto input = std::span<const std::uint16_t>(
        sequence.data() + step * d, d);
    const std::vector<std::uint16_t> input_snapshot(input.begin(), input.end());
    const std::vector<std::uint32_t> state_kv_snapshot(
        arena.pending_kv(input_slot).begin(), arena.pending_kv(input_slot).end());
    const std::vector<std::uint32_t> state_score_snapshot(
        arena.pending_score(input_slot).begin(),
        arena.pending_score(input_slot).end());

    const attn::CompressorStateIn state_in{
        static_cast<std::uint32_t>(step), arena.pending_kv(input_slot),
        arena.pending_score(input_slot)};
    const attn::CompressorStateOut state_out{
        arena.state_kv(output_slot, l), arena.state_score(output_slot, l)};
    const auto latent = arena.latent();
    const auto compressor_work = arena.compressor_work();
    attn::CompressorStep compressor_result{};
    const support::Outcome compressor_outcome = guarded([&] {
      if (public_shape) {
        compressor_result = attn::compressor_step(
            input, position, state_in, compressor_params, state_out,
            compressor_work, latent);
      } else {
        compressor_result = attn::detail::evaluate_compressor_step(
            input, position, state_in, compressor_params, state_out,
            compressor_work, latent, nullptr,
            {header.d, header.l});
      }
    });
    require_ok(compressor_outcome, "Compressor");
    if (compressor_result.next_position != step + 1) {
      fail("executor", "Compressor returned the wrong next position");
    }
    if (compressor_result.completed != completed) {
      fail("executor", "Compressor returned the wrong completed flag");
    }
    if (!std::equal(input.begin(), input.end(), input_snapshot.begin())) {
      fail("executor", "Compressor changed the input token");
    }
    if (!std::equal(arena.pending_kv(input_slot).begin(),
                    arena.pending_kv(input_slot).end(),
                    state_kv_snapshot.begin()) ||
        !std::equal(arena.pending_score(input_slot).begin(),
                    arena.pending_score(input_slot).end(),
                    state_score_snapshot.begin())) {
      fail("executor", "Compressor changed the incoming state");
    }
    if (!tail_is(arena.pending_kv(output_slot), l, kFill32) ||
        !tail_is(arena.pending_score(output_slot), l, kFill32)) {
      fail("executor", "Compressor wrote a state tail");
    }
    if (completed && (!all_is(arena.pending_kv(output_slot), std::uint32_t{0}) ||
                      !all_is(arena.pending_score(output_slot),
                              std::uint32_t{0}))) {
      fail("executor", "completed step did not clear the state");
    }
    if (!arena.upstream_tails(l, index, completed)) {
      fail("executor", "Compressor or compressed KV wrote an invalid tail");
    }

    if (completed) {
      const auto rows = arena.ckv_out();
      const auto work = arena.ckv_work();
      attn::CompressedKvLocation location{};
      const support::Outcome kv_outcome = guarded([&] {
        if (public_shape) {
          location = attn::compressed_kv(latent, position, compressed_params,
                                         work, rows);
        } else {
          location = attn::detail::evaluate_compressed_kv(
              latent, position, compressed_params, work, rows, nullptr,
              {header.l, header.i});
        }
      });
      require_ok(kv_outcome, "compressed KV");
      if (location.group_start_position != step - 1 ||
          location.cache_slot != step / kRatio) {
        fail("executor", "compressed KV returned the wrong location");
      }
      if (compressed_rows != location.cache_slot) {
        fail("executor", "compressed history row progression mismatch");
      }
      arena.history_main_packed.insert(
          arena.history_main_packed.end(), rows.main_packed.begin(),
          rows.main_packed.begin() + static_cast<std::ptrdiff_t>(l / 2));
      arena.history_main_scales.insert(
          arena.history_main_scales.end(), rows.main_scales.begin(),
          rows.main_scales.begin() + static_cast<std::ptrdiff_t>(l / 16));
      arena.history_index_packed.insert(
          arena.history_index_packed.end(), rows.index_packed.begin(),
          rows.index_packed.begin() + static_cast<std::ptrdiff_t>(index / 2));
      arena.history_index_scales.insert(
          arena.history_index_scales.end(), rows.index_scales.begin(),
          rows.index_scales.begin() + static_cast<std::ptrdiff_t>(index / 32));
      ++compressed_rows;
    }
    if (!arena.upstream_tails(l, index, completed)) {
      fail("executor", "compressed KV wrote an invalid workspace or output tail");
    }

    if (arena.history_main_packed.size() != compressed_rows * (l / 2) ||
        arena.history_main_scales.size() != compressed_rows * (l / 16) ||
        arena.history_index_packed.size() != compressed_rows * (index / 2) ||
        arena.history_index_scales.size() != compressed_rows * (index / 32)) {
      fail("executor", "history row size does not match the completed groups");
    }
    if (arena.local_history.size() != size.local_rows * l) {
      fail("executor", "local history size does not match the position");
    }

    const attn::CompressedAttentionHistory history{
        whole(arena.local_history),
        whole(arena.history_main_packed),
        whole(arena.history_main_scales),
        {whole(arena.history_index_packed), whole(arena.history_index_scales)}};
    const std::vector<std::uint16_t> local_snapshot = arena.local_history;
    const std::vector<std::uint8_t> main_packed_snapshot =
        arena.history_main_packed;
    const std::vector<std::uint8_t> main_scales_snapshot =
        arena.history_main_scales;
    const std::vector<std::uint8_t> index_packed_snapshot =
        arena.history_index_packed;
    const std::vector<std::uint8_t> index_scales_snapshot =
        arena.history_index_scales;
    const std::vector<std::uint16_t> sequence_snapshot = sequence;

    auto work = arena.attention_work();
    auto hidden = arena.hidden_out();
    auto current = arena.current_out();
    auto trace = arena.trace_view();
    const support::Outcome attention_outcome = guarded([&] {
      if (public_shape) {
        if (header.trace) {
          attn::detail::trace_compressed_attention(
              input, position, history, attention_params, work, hidden,
              current, trace);
        } else {
          attn::compressed_attention(input, position, history,
                                     attention_params, work, hidden, current);
        }
      } else {
        const attn::detail::CompressedAttentionShape shape{
            header.d, header.r, header.a, header.l,
            header.g, header.o, header.h, header.i};
        if (header.trace) {
          attn::detail::evaluate_compressed_attention(
              input, position, history, attention_params, work, hidden,
              current, &trace, shape);
        } else {
          attn::detail::evaluate_compressed_attention(
              input, position, history, attention_params, work, hidden,
              current, nullptr, shape);
        }
      }
    });
    require_ok(attention_outcome, "compressed attention");
    if (!std::equal(sequence.begin(), sequence.end(), sequence_snapshot.begin())) {
      fail("executor", "compressed attention changed the sequence");
    }
    if (arena.local_history != local_snapshot ||
        arena.history_main_packed != main_packed_snapshot ||
        arena.history_main_scales != main_scales_snapshot ||
        arena.history_index_packed != index_packed_snapshot ||
        arena.history_index_scales != index_scales_snapshot) {
      fail("executor", "compressed attention changed the history");
    }
    if (!arena.attention_tails(size, header.trace)) {
      fail("executor", "compressed attention wrote an invalid tail");
    }

    std::string line;
    line += kVersion;
    line += " step ";
    line += std::to_string(step);
    line += " ; next=";
    line += std::to_string(compressor_result.next_position);
    line += " ; completed=";
    line += completed ? "1" : "0";
    line += " ; rows=";
    line += std::to_string(compressed_rows);
    emit(line, "pending_kv", arena.pending_kv(output_slot), 8);
    emit(line, "pending_score", arena.pending_score(output_slot), 8);
    if (completed) {
      const auto rows = arena.ckv_out();
      line += " ; start=";
      line += std::to_string(step - 1);
      line += " ; slot=";
      line += std::to_string(step / kRatio);
      emit(line, "latent", latent, 2);
      emit(line, "main_packed", rows.main_packed.first(l / 2), 1);
      emit(line, "main_scales", rows.main_scales.first(l / 16), 1);
      emit(line, "index_packed", rows.index_packed.first(index / 2), 1);
      emit(line, "index_scales", rows.index_scales.first(index / 32), 1);
    }
    emit(line, "hidden_bf16", hidden, 2);
    emit(line, "current_kv_bf16", current, 2);
    if (header.trace) {
      emit(line, "qr_bf16", trace.qr_bf16.first(r), 2);
      emit(line, "projected_q_bf16", trace.projected_q_bf16.first(header.a * l),
           2);
      emit(line, "projected_kv_bf16", trace.projected_kv_bf16.first(l), 2);
      emit(line, "rotated_q_bf16", trace.rotated_q_bf16.first(header.a * l), 2);
      emit(line, "rotated_kv_bf16", trace.rotated_kv_bf16.first(l), 2);
      emit(line, "kv_codes", trace.kv_codes.first(l), 1);
      emit(line, "kv_scales", trace.kv_scales.first(l / kGroup), 1);
      emit(line, "selected", trace.selected.first(size.selected), 4);
      emit(line, "candidates_bf16",
           trace.candidates_bf16.first(size.candidate_rows * l), 2);
      emit(line, "indices", trace.indices.first(size.slots), 4);
      emit(line, "attention_bf16", trace.attention_bf16.first(header.a * l),
           2);
      emit(line, "inverse_bf16", trace.inverse_bf16.first(header.a * l), 2);
    }
    response += line;
    response += '\n';

    arena.local_history.insert(arena.local_history.end(), current.begin(),
                               current.begin() + static_cast<std::ptrdiff_t>(l));
    std::swap(input_slot, output_slot);
  }

  if (checksum_rows(files, descriptor) != weights_start) {
    fail("readonly", "a read-only weight changed during the run");
  }
  return response;
}

}  // namespace

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  if (argc < 2) fail("protocol", "missing operation");
  const std::string op(argv[1]);
  std::string descriptor_path;
  std::string sequence_path;
  std::string trace_text;
  for (int index = 2; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option == "--descriptor") {
      if (index + 1 >= argc || !descriptor_path.empty()) {
        fail("protocol", "invalid --descriptor");
      }
      descriptor_path = argv[++index];
    } else if (option == "--sequence") {
      if (index + 1 >= argc || !sequence_path.empty() || op != "run") {
        fail("protocol", "invalid --sequence");
      }
      sequence_path = argv[++index];
    } else if (option == "--trace") {
      if (index + 1 >= argc || !trace_text.empty() || op != "run") {
        fail("protocol", "invalid --trace");
      }
      trace_text = argv[++index];
    } else {
      fail("protocol", "unknown command-line argument");
    }
  }
  if (descriptor_path.empty()) fail("protocol", "missing --descriptor");
  const Descriptor descriptor = parse_descriptor(descriptor_path);
  try {
    if (op == "convert-woa") {
      if (descriptor.header.op != "convert-woa" || !sequence_path.empty() ||
          !trace_text.empty()) {
        fail("protocol", "convert-woa argument or descriptor mismatch");
      }
      std::cout << convert_woa(descriptor) << '\n';
    } else if (op == "run") {
      if (descriptor.header.op != "run" || sequence_path.empty() ||
          trace_text.empty()) {
        fail("protocol", "run requires --sequence and --trace");
      }
      if (trace_text != "0" && trace_text != "1") {
        fail("protocol", "--trace must be 0 or 1");
      }
      std::cout << run(descriptor, sequence_path, trace_text == "1");
    } else {
      fail("protocol", "operation must be convert-woa or run");
    }
  } catch (const std::exception& error) {
    fail("executor", std::string("unexpected failure: ") + error.what());
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
