// P0054 test-only checkpoint binding for the layer.2 Full publish to layer.3
// Reuse handoff. The ordinary full-model entries run the real production path;
// bounded synthetic shapes use the private same-core entries and never count as
// formal evidence. This executor only maps request files to production inputs,
// runs the ordered handoff and emits raw observations.

#include "../core/ckpt_exec_support.h"

#include "compressed_attention_runtime_detail.h"
#include "compressed_attention_runtime_fixture.h"
#include "reuse_compressed_attention_detail.h"
#include "reuse_compressed_attention_fixture.h"
#include "df/attn/compressed_attention_runtime.h"
#include "df/attn/reuse_compressed_attention.h"
#include "df/quant/dequant.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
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
namespace source_test = runtime_test;
namespace reuse_test_ns = reuse_test;

constexpr std::string_view kVersion =
    "p0054-reuse-compressed-attention-ckpt-v1";
constexpr std::string_view kMagic = "P54SEQ01";
constexpr std::size_t kSourceLayer = 2;
constexpr std::size_t kReuseLayer = 3;
constexpr std::size_t kRunRowCount = 32;
constexpr std::size_t kConvertRowCount = 2;
constexpr std::size_t kPad = 2;
constexpr std::size_t kGroup = 32;
constexpr std::size_t kRatio = 2;
constexpr std::size_t kWindow = attn::kCompressedAttentionWindow;
constexpr std::size_t kTopk = attn::kCompressedAttentionTopk;
constexpr std::size_t kRope = core::kRopeDim;
constexpr std::size_t kBlock = attn::kAttentionBlock;
constexpr std::size_t kMinSteps = 5;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxDescriptorBytes = std::size_t{1} << 20;
constexpr std::size_t kMaxSequenceBytes = std::size_t{1} << 22;

constexpr std::uint8_t kFill8 = 0x5Au;
constexpr std::uint16_t kFill16 = 0x5A5Au;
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

int hex_value(char value) {
  if (value >= '0' && value <= '9') return value - '0';
  if (value >= 'a' && value <= 'f') return value - 'a' + 10;
  if (value >= 'A' && value <= 'F') return value - 'A' + 10;
  return -1;
}

std::uint64_t decimal(std::string_view text, const std::string& name) {
  if (text.empty()) fail("protocol", "empty " + name);
  std::uint64_t value = 0;
  for (const char digit : text) {
    if (digit < '0' || digit > '9') fail("protocol", "malformed " + name);
    if (value > (std::numeric_limits<std::uint64_t>::max() - 9) / 10) {
      fail("protocol", name + " overflows");
    }
    value = value * 10 + static_cast<std::uint64_t>(digit - '0');
  }
  return value;
}

std::size_t size_number(std::string_view text, const std::string& name) {
  const std::uint64_t value = decimal(text, name);
  if (value > std::numeric_limits<std::size_t>::max()) {
    fail("protocol", name + " exceeds size_t");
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
    const int high = hex_value(text[index]);
    const int low = hex_value(text[index + 1]);
    if (high < 0 || low < 0) fail("protocol", "path is not hexadecimal");
    const int value = high * 16 + low;
    if (value == 0) fail("protocol", "path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  if (path.front() != '/') fail("protocol", "path must be absolute");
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
    const std::size_t value = size_number(part, "shape dimension");
    if (value == 0) fail("protocol", "shape dimension must be positive");
    values.push_back(value);
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  return values;
}

std::uint64_t product(const std::vector<std::size_t>& shape,
                      std::size_t element, const std::string& name) {
  std::uint64_t result = element;
  for (const std::size_t extent : shape) {
    if (extent != 0 &&
        result > std::numeric_limits<std::uint64_t>::max() / extent) {
      fail("protocol", name + " length overflows");
    }
    result *= extent;
  }
  return result;
}

std::size_t checked_size(std::uint64_t value, const std::string& name) {
  if (value > std::numeric_limits<std::size_t>::max()) {
    fail("protocol", name + " exceeds size_t");
  }
  return static_cast<std::size_t>(value);
}

std::size_t element_bytes(std::string_view dtype) {
  if (dtype == "bf16") return 2;
  if (dtype == "f32") return 4;
  if (dtype == "f8e4m3" || dtype == "f8e8m0") return 1;
  fail("protocol", "unsupported dtype token " + std::string(dtype));
}

struct Header {
  std::string op;
  std::size_t layer = 0, reuse_layer = 0;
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
  std::string source_sequence;
  std::string reuse_sequence;
  std::size_t source_bytes = 0;
  std::size_t reuse_bytes = 0;
  std::string source_sha;
  std::string reuse_sha;
  bool source_seen = false;
  bool reuse_seen = false;
};

std::vector<RowExpect> expected_rows(const Header& header, bool convert) {
  const std::size_t d = header.d, r = header.r, a = header.a;
  const std::size_t l = header.l, g = header.g, o = header.o;
  const std::size_t h = header.h, i = header.i;
  const std::size_t q = a * l;
  const std::size_t middle = g * o;
  const std::size_t group_k = q / g;
  const std::size_t index_width = h * i;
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
      {"indexer_wqb_weight", "f8e4m3", {index_width, r}},
      {"indexer_wqb_scale", "f8e8m0", {index_width / kGroup, r / kGroup}},
      {"indexer_weights_proj", "bf16", {h, d}},
      {"indexer_wk", "bf16", {i, l}},
      {"indexer_k_norm", "bf16", {i}},
      {"compressor_wkv", "bf16", {l, d}},
      {"compressor_wgate", "bf16", {l, d}},
      {"compressor_norm", "bf16", {l}},
      {"reuse_wqa_weight", "f8e4m3", {r, d}},
      {"reuse_wqa_scale", "f8e8m0", {r / kGroup, d / kGroup}},
      {"reuse_wqb_weight", "f8e4m3", {q, r}},
      {"reuse_wqb_scale", "f8e8m0", {q / kGroup, r / kGroup}},
      {"reuse_wkv_weight", "f8e4m3", {l, d}},
      {"reuse_wkv_scale", "f8e8m0", {l / kGroup, d / kGroup}},
      {"reuse_woa_weight", "bf16", {middle, group_k}},
      {"reuse_wob_weight", "f8e4m3", {d, middle}},
      {"reuse_wob_scale", "f8e8m0", {d / kGroup, middle / kGroup}},
      {"reuse_qnorm_weight", "bf16", {r}},
      {"reuse_kvnorm_weight", "bf16", {l}},
      {"reuse_sink", "f32", {a}},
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
  const bool small =
      (header.d == 32 || header.d == 96) && header.r == 32 &&
      header.a == 2 && header.l == 64 && header.g == 2 &&
      header.o == 32 && header.h == 2 && header.i == 64;
  const bool wide =
      header.d == 32 && header.r == 32 && header.a == 2 &&
      (header.l == 64 || header.l == 96) && header.l == header.i &&
      header.g == 2 && header.o == 32 && header.h == 2;
  return small || wide;
}

std::size_t checked_mul(std::size_t left, std::size_t right,
                        const char* name) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    fail("shape", std::string(name) + " overflows");
  }
  return left * right;
}

void validate_header(const Header& header) {
  if (header.op != "run" && header.op != "convert-woa") {
    fail("protocol", "op must be run or convert-woa");
  }
  if (header.d == 0 || header.r == 0 || header.a == 0 || header.l == 0 ||
      header.g == 0 || header.o == 0 || header.h == 0 || header.i == 0) {
    fail("protocol", "every shape dimension must be positive");
  }
  const std::size_t q = checked_mul(header.a, header.l, "a*l");
  const std::size_t index_width = checked_mul(header.h, header.i, "h*i");
  const std::size_t middle = checked_mul(header.g, header.o, "g*o");
  if (header.d % kGroup != 0 || header.r % kGroup != 0 ||
      header.l % 16 != 0 || header.l < kRope || header.i % kGroup != 0 ||
      header.i < kRope || index_width % kGroup != 0 ||
      q % kGroup != 0 || q % header.g != 0 ||
      (q / header.g) % kGroup != 0 || middle % kGroup != 0 ||
      header.a > attn::kAttentionHeads) {
    fail("shape", "descriptor shape is outside the component domains");
  }
  if (!is_public_shape(header) && !is_private_shape(header)) {
    fail("shape", "descriptor shape is neither the public model nor a private tiny shape");
  }
  if (header.steps % 2 == 0 || header.steps < kMinSteps ||
      header.steps > kMaxSteps) {
    fail("protocol", "steps must be odd and in [5, 63]");
  }
  if (header.op == "run") {
    if (header.layer != kSourceLayer || header.reuse_layer != kReuseLayer) {
      fail("protocol", "run must bind layer=2 and reuse_layer=3");
    }
  } else {
    if (header.trace) fail("protocol", "convert-woa requires trace=0");
    if (header.layer != header.reuse_layer ||
        (header.layer != kSourceLayer && header.layer != kReuseLayer)) {
      fail("protocol", "convert-woa layer must equal reuse_layer and be 2 or 3");
    }
  }
}

void require_trailing(const std::vector<Row>& rows, std::string_view op) {
  const bool convert = op == "convert-woa";
  const std::size_t wanted = convert ? kConvertRowCount : kRunRowCount;
  if (rows.size() != wanted) fail("protocol", "descriptor row count does not match its op");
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
  std::size_t row_index = 0;
  std::size_t line_start = 0;
  while (line_start < text.size()) {
    const std::size_t newline = text.find('\n', line_start);
    const std::size_t line_stop =
        newline == std::string::npos ? text.size() : newline;
    std::string_view line(text.data() + line_start, line_stop - line_start);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    if (line.empty()) fail("protocol", "descriptor contains an empty line");
    const auto fields = support::split(line);
    if (fields.empty()) fail("protocol", "empty descriptor line");

    if (fields[0] == "head") {
      if (head_seen || row_index != 0) {
        fail("protocol", "head must be the first line");
      }
      if (fields.size() != 14 || fields[1] != kVersion) {
        fail("protocol", "head line has the wrong version or field count");
      }
      bool op_seen = false, layer_seen = false;
      bool d_seen = false, r_seen = false, a_seen = false, l_seen = false;
      bool g_seen = false, o_seen = false, h_seen = false, i_seen = false;
      bool steps_seen = false, trace_seen = false;
      for (std::size_t index = 2; index < fields.size(); ++index) {
        const std::size_t equal = fields[index].find('=');
        if (equal == std::string_view::npos) {
          fail("protocol", "malformed head field");
        }
        const std::string_view name = fields[index].substr(0, equal);
        const std::string_view value = fields[index].substr(equal + 1);
        if (name == "op") {
          if (op_seen) fail("protocol", "duplicate op");
          descriptor.header.op = std::string(value);
          op_seen = true;
        } else if (name == "layer") {
          if (layer_seen) fail("protocol", "duplicate layer");
          descriptor.header.layer = size_number(value, "layer");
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
        fail("protocol", "head must specify every required field exactly once");
      }
      descriptor.header.reuse_layer =
          descriptor.header.op == "convert-woa" ? descriptor.header.layer
                                                 : kReuseLayer;
      validate_header(descriptor.header);
      head_seen = true;
    } else if (fields[0] == "row") {
      if (!head_seen || descriptor.output_seen) {
        fail("protocol", "row must follow the head and precede the output line");
      }
      if (fields.size() != 7) fail("protocol", "row field count");
      const bool convert = descriptor.header.op == "convert-woa";
      const std::vector<RowExpect> expected =
          expected_rows(descriptor.header, convert);
      if (row_index >= expected.size()) fail("protocol", "too many rows");
      Row row;
      row.expect = expected[row_index];
      if (fields[1] != row.expect.key) {
        fail("protocol", "row key order or name mismatch at " + row.expect.key);
      }
      if (fields[2] != row.expect.dtype) {
        fail("protocol", "row dtype mismatch at " + row.expect.key);
      }
      if (shape_csv(fields[3]) != row.expect.shape) {
        fail("protocol", "row shape mismatch at " + row.expect.key);
      }
      row.path = path_from_hex(fields[4]);
      row.offset = size_number(fields[5], "offset");
      row.length = size_number(fields[6], "length");
      const std::uint64_t wanted =
          product(row.expect.shape, element_bytes(row.expect.dtype),
                  row.expect.key);
      if (static_cast<std::uint64_t>(row.length) != wanted) {
        fail("protocol", "row byte length mismatch at " + row.expect.key);
      }
      descriptor.rows.push_back(std::move(row));
      ++row_index;
    } else if (fields[0] == "sequence") {
      if (!head_seen || descriptor.header.op != "run" ||
          descriptor.output_seen) {
        fail("protocol", "sequence is only valid for run");
      }
      if (fields.size() != 5) fail("protocol", "sequence field count");
      const bool source = fields[1] == "source";
      const bool reuse = fields[1] == "reuse";
      if (!source && !reuse) fail("protocol", "sequence role must be source or reuse");
      if (reuse && !descriptor.source_seen) {
        fail("protocol", "sequence source must precede sequence reuse");
      }
      if ((source && descriptor.source_seen) ||
          (reuse && descriptor.reuse_seen)) {
        fail("protocol", "duplicate sequence line");
      }
      const std::string sequence_path = path_from_hex(fields[2]);
      const std::size_t bytes = size_number(fields[3], "sequence bytes");
      if (fields[4].size() != 64) fail("protocol", "sequence sha256 width");
      std::string sha(fields[4]);
      for (char& value : sha) {
        if (!is_hex(value)) fail("protocol", "sequence sha256 is not hexadecimal");
        if (value >= 'A' && value <= 'F') {
          value = static_cast<char>(value - 'A' + 'a');
        }
      }
      if (source) {
        descriptor.source_sequence = sequence_path;
        descriptor.source_bytes = bytes;
        descriptor.source_sha = sha;
        descriptor.source_seen = true;
      } else {
        descriptor.reuse_sequence = sequence_path;
        descriptor.reuse_bytes = bytes;
        descriptor.reuse_sha = sha;
        descriptor.reuse_seen = true;
      }
    } else if (fields[0] == "output") {
      if (!head_seen || descriptor.header.op != "convert-woa") {
        fail("protocol", "output is only valid for convert-woa");
      }
      if (row_index != kConvertRowCount) {
        fail("protocol", "output precedes the complete row set");
      }
      if (fields.size() != 2) fail("protocol", "output field count");
      if (descriptor.output_seen) fail("protocol", "duplicate output line");
      descriptor.output = path_from_hex(fields[1]);
      descriptor.output_seen = true;
    } else {
      fail("protocol", "unknown descriptor line");
    }

    if (newline == std::string::npos) break;
    line_start = newline + 1;
  }

  if (!head_seen) fail("protocol", "descriptor has no head line");
  require_trailing(descriptor.rows, descriptor.header.op);
  if (row_index != descriptor.rows.size()) fail("protocol", "row bookkeeping mismatch");
  if (descriptor.header.op == "run") {
    if (!descriptor.source_seen || !descriptor.reuse_seen ||
        descriptor.output_seen) {
      fail("protocol", "run requires exactly the source and reuse sequence lines");
    }
    if (descriptor.source_sequence == descriptor.reuse_sequence) {
      fail("protocol", "source and reuse sequences must be distinct files");
    }
  } else {
    if (!descriptor.output_seen || descriptor.source_seen ||
        descriptor.reuse_seen) {
      fail("protocol", "convert-woa requires exactly one output line");
    }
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
      if (found) continue;
      MappedPath mapped;
      mapped.path = row.path;
      mapped.file.fd = ::open(row.path.c_str(), O_RDONLY);
      if (mapped.file.fd < 0) fail("io", "cannot open " + row.path);
      struct stat info {};
      if (::fstat(mapped.file.fd, &info) != 0) {
        fail("io", "cannot stat " + row.path);
      }
      if (info.st_size <= 0) fail("map", "empty file " + row.path);
      mapped.file.size = static_cast<std::size_t>(info.st_size);
      mapped.file.base = ::mmap(nullptr, mapped.file.size, PROT_READ,
                                MAP_PRIVATE, mapped.file.fd, 0);
      if (mapped.file.base == MAP_FAILED) {
        fail("io", "cannot mmap " + row.path);
      }
      maps_.push_back(std::move(mapped));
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
    if (found == nullptr) fail("map", "descriptor path was not mapped");
    if (row.offset > found->file.size ||
        row.length > found->file.size - row.offset) {
      fail("map", row.expect.key + ": descriptor leaves its file");
    }
    const auto* begin =
        static_cast<const std::uint8_t*>(found->file.base) + row.offset;
    return {begin, row.length};
  }

 private:
  std::vector<MappedPath> maps_;
};

std::string sha256(std::span<const std::uint8_t> input) {
  constexpr std::array<std::uint32_t, 64> k{
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
      0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
      0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
      0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
      0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
      0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
      0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
      0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
      0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  std::array<std::uint32_t, 8> hash{0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u,
                                    0xa54ff53au, 0x510e527fu, 0x9b05688cu,
                                    0x1f83d9abu, 0x5be0cd19u};
  std::vector<std::uint8_t> data(input.begin(), input.end());
  data.push_back(0x80u);
  while (data.size() % 64 != 56) data.push_back(0);
  const auto bits = static_cast<std::uint64_t>(input.size()) * 8;
  for (int shift = 56; shift >= 0; shift -= 8) {
    data.push_back(static_cast<std::uint8_t>(bits >> shift));
  }
  for (std::size_t offset = 0; offset < data.size(); offset += 64) {
    std::array<std::uint32_t, 64> w{};
    for (std::size_t index = 0; index < 16; ++index) {
      for (std::size_t byte = 0; byte < 4; ++byte) {
        w[index] = (w[index] << 8) | data[offset + 4 * index + byte];
      }
    }
    for (std::size_t index = 16; index < 64; ++index) {
      const auto x = w[index - 15], y = w[index - 2];
      w[index] = w[index - 16] +
                 (std::rotr(x, 7) ^ std::rotr(x, 18) ^ (x >> 3)) +
                 w[index - 7] +
                 (std::rotr(y, 17) ^ std::rotr(y, 19) ^ (y >> 10));
    }
    auto a = hash[0], b = hash[1], c = hash[2], d = hash[3];
    auto e = hash[4], f = hash[5], g = hash[6], h = hash[7];
    for (std::size_t index = 0; index < 64; ++index) {
      const auto t1 = h + (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25)) +
                      ((e & f) ^ (~e & g)) + k[index] + w[index];
      const auto t2 = (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22)) +
                      ((a & b) ^ (a & c) ^ (b & c));
      h = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    hash[0] += a;
    hash[1] += b;
    hash[2] += c;
    hash[3] += d;
    hash[4] += e;
    hash[5] += f;
    hash[6] += g;
    hash[7] += h;
  }
  constexpr char hex[] = "0123456789abcdef";
  std::string result;
  for (const auto word : hash) {
    for (int shift = 28; shift >= 0; shift -= 4) {
      result += hex[(word >> shift) & 15];
    }
  }
  return result;
}

std::vector<std::uint16_t> read_sequence(const std::string& path,
                                         std::size_t steps, std::size_t dim,
                                         std::size_t declared_bytes,
                                         const std::string& declared_sha,
                                         const std::string& role) {
  std::ifstream source(path, std::ios::binary);
  if (!source) fail("io", "cannot open " + role + " sequence " + path);
  source.seekg(0, std::ios::end);
  const std::streamoff length = source.tellg();
  if (length < 16 || static_cast<std::uint64_t>(length) > kMaxSequenceBytes) {
    fail("protocol", role + " sequence size is outside the accepted range");
  }
  const std::size_t bytes = static_cast<std::size_t>(length);
  if (bytes != declared_bytes) {
    fail("protocol", role + " sequence byte count differs from the descriptor");
  }
  source.seekg(0);
  std::vector<std::uint8_t> raw(bytes);
  source.read(reinterpret_cast<char*>(raw.data()),
              static_cast<std::streamsize>(raw.size()));
  if (!source) fail("io", "cannot read " + role + " sequence " + path);
  if (sha256(raw) != declared_sha) {
    fail("protocol", role + " sequence sha256 mismatch");
  }
  if (std::memcmp(raw.data(), kMagic.data(), kMagic.size()) != 0) {
    fail("protocol", role + " sequence magic is not P54SEQ01");
  }
  const auto read_u32 = [&raw](std::size_t at) {
    return static_cast<std::uint32_t>(raw[at]) |
           (static_cast<std::uint32_t>(raw[at + 1]) << 8) |
           (static_cast<std::uint32_t>(raw[at + 2]) << 16) |
           (static_cast<std::uint32_t>(raw[at + 3]) << 24);
  };
  if (read_u32(8) != steps) {
    fail("protocol", role + " sequence step count differs from the descriptor");
  }
  if (read_u32(12) != 0) fail("protocol", role + " sequence reserved word is not zero");
  const std::uint64_t wanted =
      16 + static_cast<std::uint64_t>(steps) * dim * 2;
  if (wanted != static_cast<std::uint64_t>(raw.size())) {
    fail("protocol", role + " sequence byte length does not match steps and D");
  }
  std::vector<std::uint16_t> values(steps * dim);
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::size_t at = 16 + index * 2;
    values[index] = static_cast<std::uint16_t>(raw[at]) |
                    (static_cast<std::uint16_t>(raw[at + 1]) << 8);
  }
  return values;
}

struct RowView {
  std::span<const std::uint8_t> raw;
  std::vector<std::uint16_t> copy16;
  std::vector<std::uint32_t> copy32;

  std::span<const std::uint8_t> u8() const { return raw; }

  std::span<const std::uint16_t> u16() const {
    if (!copy16.empty()) return {copy16.data(), copy16.size()};
    if (raw.size() % 2 != 0) fail("map", "bf16 row is not element aligned");
    return {reinterpret_cast<const std::uint16_t*>(raw.data()), raw.size() / 2};
  }

  std::span<const std::uint32_t> u32() const {
    if (!copy32.empty()) return {copy32.data(), copy32.size()};
    if (raw.size() % 4 != 0) fail("map", "f32 row is not element aligned");
    return {reinterpret_cast<const std::uint32_t*>(raw.data()), raw.size() / 4};
  }
};

class Weights {
 public:
  Weights(const Files& files, const Descriptor& descriptor) {
    count_ = descriptor.rows.size();
    for (std::size_t index = 0; index < count_; ++index) {
      const Row& row = descriptor.rows[index];
      RowView& view = views_[index];
      view.raw = files.bytes(row);
      const auto address = reinterpret_cast<std::uintptr_t>(view.raw.data());
      if (row.expect.dtype == "bf16" &&
          address % alignof(std::uint16_t) != 0) {
        view.copy16.resize(view.raw.size() / 2);
        std::memcpy(view.copy16.data(), view.raw.data(), view.raw.size());
      } else if (row.expect.dtype == "f32" &&
                 address % alignof(std::uint32_t) != 0) {
        view.copy32.resize(view.raw.size() / 4);
        std::memcpy(view.copy32.data(), view.raw.data(), view.raw.size());
      }
    }
  }

  const RowView& operator[](std::size_t index) const {
    if (index >= count_) fail("protocol", "weight row index out of range");
    return views_[index];
  }

  std::uint64_t checksum() const {
    std::uint64_t hash = 1469598103934665603ull;
    for (std::size_t index = 0; index < count_; ++index) {
      const RowView& view = views_[index];
      if (!view.copy16.empty()) {
        hash_bytes(hash, view.copy16.data(),
                   view.copy16.size() * sizeof(std::uint16_t));
      } else if (!view.copy32.empty()) {
        hash_bytes(hash, view.copy32.data(),
                   view.copy32.size() * sizeof(std::uint32_t));
      } else {
        hash_bytes(hash, view.raw.data(), view.raw.size());
      }
    }
    return hash;
  }

 private:
  static void hash_bytes(std::uint64_t& hash, const void* data,
                         std::size_t size) {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    for (std::size_t index = 0; index < size; ++index) {
      hash ^= bytes[index];
      hash *= 1099511628211ull;
    }
  }

  std::array<RowView, kRunRowCount> views_{};
  std::size_t count_ = 0;
};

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

template <class Function>
support::Outcome guarded(Function&& function) {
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
  if (_mm_getcsr() != before) {
    fail("environment", "production call changed MXCSR");
  }
  return result;
}

void require_ok(const support::Outcome& outcome, const std::string& stage) {
  if (outcome.kind != support::Outcome::ok) {
    fail(support::kind_name(outcome.kind), stage + ": " + outcome.message);
  }
}

std::string convert_woa(const Descriptor& descriptor) {
  const Header& header = descriptor.header;
  const std::size_t middle = header.g * header.o;
  const std::size_t group_k = (header.a * header.l) / header.g;
  Files files(descriptor.rows);
  const auto codes = files.bytes(descriptor.rows[0]);
  const auto scales = files.bytes(descriptor.rows[1]);
  const std::vector<std::size_t> output_shape{middle, group_k};
  const std::size_t elements = checked_size(
      product(output_shape, 1, "converted wo_a"), "converted wo_a");
  std::vector<std::uint16_t> output(elements, 0xDEADu);
  const std::array<std::size_t, 2> code_shape{middle, group_k};
  const std::array<std::size_t, 2> scale_shape{middle / kGroup,
                                                group_k / kGroup};
  const support::Outcome outcome = guarded([&] {
    quant::dequantize_fp8_weights(codes, code_shape, scales, scale_shape,
                                  output);
  });
  require_ok(outcome, "wo_a conversion");
  write_all_exclusive(descriptor.output, output);
  return "ok ; converted_bytes=" + std::to_string(output.size() * 2);
}

struct StateView {
  std::span<const std::uint32_t> pending_kv, pending_score;
  std::span<const std::uint8_t> main_packed, main_scales;
  std::span<const std::uint8_t> index_packed, index_scales;
  std::span<const std::uint16_t> swa;
};

StateView view_state(const attn::CompressedAttentionRuntimeState& state) {
  return {state.pending_kv_bits, state.pending_score_bits,
          state.compressed.main_packed, state.compressed.main_scales,
          state.compressed.index_packed, state.compressed.index_scales,
          state.swa_bf16};
}

template <class T, class U>
bool same_span(std::span<T> left, std::span<U> right) {
  return left.data() == right.data() && left.size() == right.size();
}

bool same_state_spans(const StateView& view,
                      const attn::CompressedAttentionRuntimeState& state) {
  return same_span(view.pending_kv, state.pending_kv_bits) &&
         same_span(view.pending_score, state.pending_score_bits) &&
         same_span(view.main_packed, state.compressed.main_packed) &&
         same_span(view.main_scales, state.compressed.main_scales) &&
         same_span(view.index_packed, state.compressed.index_packed) &&
         same_span(view.index_scales, state.compressed.index_scales) &&
         same_span(view.swa, state.swa_bf16);
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t prefix, T fill) {
  if (prefix > values.size()) return false;
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                     values.end(),
                     [fill](T value) { return value == fill; });
}

template <class T>
bool all_is(const std::vector<T>& values, T fill) {
  return std::all_of(values.begin(), values.end(),
                     [fill](T value) { return value == fill; });
}

bool source_phase_ok(const source_test::Fixture& fixture,
                     std::uint32_t position, bool trace) {
  const std::size_t l = fixture.shape.head_dim;
  const std::size_t i = fixture.shape.index_head_dim;
  const bool completes = position % kRatio != 0;
  const std::size_t main_stride = l / 2;
  const std::size_t scale_stride = l / 16;
  const std::size_t index_stride = i / 2;
  const std::size_t index_scale_stride = i / 32;

  if (!tail_is(fixture.next_pending_kv, l, source_test::kFill32) ||
      !tail_is(fixture.next_pending_score, l, source_test::kFill32)) {
    return false;
  }
  if (!tail_is(fixture.pending_kv, l, 0u) ||
      !tail_is(fixture.pending_score, l, 0u)) return false;
  if (!tail_is(fixture.latent, completes ? l : 0, source_test::kFill16)) {
    return false;
  }
  if (!tail_is(fixture.new_main_packed, completes ? main_stride : 0,
               source_test::kFill8) ||
      !tail_is(fixture.new_main_scales, completes ? scale_stride : 0,
               source_test::kFill8) ||
      !tail_is(fixture.new_index_packed, completes ? index_stride : 0,
               source_test::kFill8) ||
      !tail_is(fixture.new_index_scales, completes ? index_scale_stride : 0,
               source_test::kFill8)) {
    return false;
  }
  if (!tail_is(fixture.work_hidden, fixture.shape.dim,
               source_test::kFill16) ||
      !tail_is(fixture.work_current, l, source_test::kFill16) ||
      !tail_is(fixture.hidden_out, fixture.shape.dim,
               source_test::kFill16) ||
      !tail_is(fixture.current_kv_out, l, source_test::kFill16)) {
    return false;
  }
  if (!tail_is(fixture.t_latent, (trace && completes) ? l : 0,
               source_test::kFill16) ||
      !all_is(fixture.t_selected, source_test::kFillI32)) {
    return false;
  }
  if (!all_is(fixture.attention.t_qr_bf16,
              compressed_attention_test::kFill16) ||
      !all_is(fixture.attention.t_projected_q_bf16,
              compressed_attention_test::kFill16) ||
      !all_is(fixture.attention.t_projected_kv_bf16,
              compressed_attention_test::kFill16) ||
      !all_is(fixture.attention.t_rotated_q_bf16,
              compressed_attention_test::kFill16) ||
      !all_is(fixture.attention.t_rotated_kv_bf16,
              compressed_attention_test::kFill16) ||
      !all_is(fixture.attention.t_kv_codes,
              compressed_attention_test::kFill8) ||
      !all_is(fixture.attention.t_kv_scales,
              compressed_attention_test::kFill8) ||
      !all_is(fixture.attention.t_selected,
              compressed_attention_test::kFillI32) ||
      !all_is(fixture.attention.t_candidates_bf16,
              compressed_attention_test::kFill16) ||
      !all_is(fixture.attention.t_indices,
              compressed_attention_test::kFillI32) ||
      !all_is(fixture.attention.t_attention_bf16,
              compressed_attention_test::kFill16) ||
      !all_is(fixture.attention.t_inverse_bf16,
              compressed_attention_test::kFill16)) {
    return false;
  }
  if (!all_is(fixture.compressor_work.t_kv, compressor_test::kFill32) ||
      !all_is(fixture.compressor_work.t_score, compressor_test::kFill32) ||
      !all_is(fixture.compressor_work.t_pooled, compressor_test::kFill32) ||
      !all_is(fixture.compressor_work.t_norm_input,
              compressor_test::kFill16)) {
    return false;
  }
  if (!all_is(fixture.compressed_kv_work.tr_index_projected,
              compressed_kv_test::kFill16) ||
      !all_is(fixture.compressed_kv_work.tr_index_normalized,
              compressed_kv_test::kFill16) ||
      !all_is(fixture.compressed_kv_work.tr_index_rotated,
              compressed_kv_test::kFill16) ||
      !all_is(fixture.compressed_kv_work.tr_main_rotated,
              compressed_kv_test::kFill16)) {
    return false;
  }
  if (!completes) {
    if (!all_is(fixture.compressed_kv_work.w_acc,
                compressed_kv_test::kFill32) ||
        !all_is(fixture.compressed_kv_work.w_norm_normalized,
                compressed_kv_test::kFill32) ||
        !all_is(fixture.compressed_kv_work.w_norm_weighted,
                compressed_kv_test::kFill32) ||
        !all_is(fixture.compressed_kv_work.w_index_rope,
                compressed_kv_test::kFill32) ||
        !all_is(fixture.compressed_kv_work.w_main_rope,
                compressed_kv_test::kFill32) ||
        !all_is(fixture.compressed_kv_work.w_index_projected,
                compressed_kv_test::kFill16) ||
        !all_is(fixture.compressed_kv_work.w_index_normalized,
                compressed_kv_test::kFill16) ||
        !all_is(fixture.compressed_kv_work.w_index_rotated,
                compressed_kv_test::kFill16) ||
        !all_is(fixture.compressed_kv_work.w_main_rotated,
                compressed_kv_test::kFill16) ||
        !all_is(fixture.compressed_kv_work.st_main_packed,
                compressed_kv_test::kFill8) ||
        !all_is(fixture.compressed_kv_work.st_main_scales,
                compressed_kv_test::kFill8) ||
        !all_is(fixture.compressed_kv_work.st_index_packed,
                compressed_kv_test::kFill8) ||
        !all_is(fixture.compressed_kv_work.st_index_scales,
                compressed_kv_test::kFill8) ||
        !all_is(fixture.compressed_kv_work.out_main_packed,
                compressed_kv_test::kFill8) ||
        !all_is(fixture.compressed_kv_work.out_main_scales,
                compressed_kv_test::kFill8) ||
        !all_is(fixture.compressed_kv_work.out_index_packed,
                compressed_kv_test::kFill8) ||
        !all_is(fixture.compressed_kv_work.out_index_scales,
                compressed_kv_test::kFill8)) {
      return false;
    }
  }
  return true;
}

bool reuse_phase_ok(const reuse_test_ns::Fixture& fixture, bool trace) {
  const auto& attention = fixture.attention;
  if (!trace) {
    return all_is(attention.t_qr_bf16, compressed_attention_test::kFill16) &&
           all_is(attention.t_projected_q_bf16,
                  compressed_attention_test::kFill16) &&
           all_is(attention.t_projected_kv_bf16,
                  compressed_attention_test::kFill16) &&
           all_is(attention.t_rotated_q_bf16,
                  compressed_attention_test::kFill16) &&
           all_is(attention.t_rotated_kv_bf16,
                  compressed_attention_test::kFill16) &&
           all_is(attention.t_kv_codes, compressed_attention_test::kFill8) &&
           all_is(attention.t_kv_scales, compressed_attention_test::kFill8) &&
           all_is(attention.t_selected,
                  compressed_attention_test::kFillI32) &&
           all_is(attention.t_candidates_bf16,
                  compressed_attention_test::kFill16) &&
           all_is(attention.t_indices,
                  compressed_attention_test::kFillI32) &&
           all_is(attention.t_attention_bf16,
                  compressed_attention_test::kFill16) &&
           all_is(attention.t_inverse_bf16,
                  compressed_attention_test::kFill16);
  }
  const std::size_t qcount = attention.heads * attention.head_dim;
  const std::size_t candidate_values =
      attention.candidate_rows * attention.head_dim;
  return tail_is(attention.t_rotated_q_bf16, qcount,
                 compressed_attention_test::kFill16) &&
         tail_is(attention.t_candidates_bf16, candidate_values,
                 compressed_attention_test::kFill16) &&
         tail_is(attention.t_indices, attention.slots,
                 compressed_attention_test::kFillI32) &&
         tail_is(attention.t_attention_bf16, qcount,
                 compressed_attention_test::kFill16) &&
         tail_is(attention.t_inverse_bf16, qcount,
                 compressed_attention_test::kFill16) &&
         all_is(attention.t_qr_bf16, compressed_attention_test::kFill16) &&
         all_is(attention.t_projected_q_bf16,
                compressed_attention_test::kFill16) &&
         all_is(attention.t_projected_kv_bf16,
                compressed_attention_test::kFill16) &&
         all_is(attention.t_rotated_kv_bf16,
                compressed_attention_test::kFill16) &&
         all_is(attention.t_kv_codes, compressed_attention_test::kFill8) &&
         all_is(attention.t_kv_scales, compressed_attention_test::kFill8) &&
         all_is(attention.t_selected, compressed_attention_test::kFillI32);
}

struct ReuseProtection {
  std::uint32_t next_position;
  StateView spans;
  std::vector<std::uint32_t> pending_kv, pending_score;
  std::vector<std::uint8_t> main_packed, main_scales;
  std::vector<std::uint8_t> index_packed, index_scales;
  std::vector<std::uint16_t> swa;
  std::vector<std::uint16_t> hidden_out, current_kv_out;
  std::vector<std::int32_t> selected;
  std::vector<std::uint16_t> local_window;
};

ReuseProtection protect_source(
    const source_test::Fixture& fixture,
    const attn::CompressedAttentionRuntimeState& state,
    const std::vector<std::int32_t>& selected,
    const std::vector<std::uint16_t>& local_window) {
  return {state.next_position,
          view_state(state),
          fixture.pending_kv,
          fixture.pending_score,
          fixture.main_packed,
          fixture.main_scales,
          fixture.index_packed,
          fixture.index_scales,
          fixture.swa,
          fixture.hidden_out,
          fixture.current_kv_out,
          selected,
          local_window};
}

bool source_unchanged(const ReuseProtection& protection,
                      const source_test::Fixture& fixture,
                      const attn::CompressedAttentionRuntimeState& state,
                      const std::vector<std::int32_t>& selected,
                      const std::vector<std::uint16_t>& local_window) {
  return state.next_position == protection.next_position &&
         same_state_spans(protection.spans, state) &&
         fixture.pending_kv == protection.pending_kv &&
         fixture.pending_score == protection.pending_score &&
         fixture.main_packed == protection.main_packed &&
         fixture.main_scales == protection.main_scales &&
         fixture.index_packed == protection.index_packed &&
         fixture.index_scales == protection.index_scales &&
         fixture.swa == protection.swa &&
         fixture.hidden_out == protection.hidden_out &&
         fixture.current_kv_out == protection.current_kv_out &&
         selected == protection.selected &&
         local_window == protection.local_window;
}

void set_counts(compressed_attention_test::Fixture& fixture,
                std::uint32_t position) {
  fixture.position = position;
  fixture.local_rows = std::min<std::size_t>(position, kWindow - 1);
  fixture.source_rows = fixture.local_rows + 1;
  fixture.compressed_rows = (static_cast<std::size_t>(position) + 1) / kRatio;
  fixture.selected_rows = std::min(kTopk, fixture.compressed_rows);
  fixture.slots = (position == 0 ? 1 : kWindow) + fixture.selected_rows;
  fixture.blocks = fixture.slots / kBlock + (fixture.slots % kBlock != 0);
  fixture.candidate_rows = fixture.source_rows + fixture.selected_rows;
  fixture.qcount = fixture.heads * fixture.head_dim;
}

void set_counts(source_test::Fixture& fixture, std::uint32_t position) {
  set_counts(fixture.attention, position);
  fixture.p = position;
  fixture.history_rows = static_cast<std::size_t>(position) / kRatio;
  fixture.next_rows = (static_cast<std::size_t>(position) + 1) / kRatio;
  fixture.local_rows_before = std::min<std::size_t>(position, kWindow - 1);
  fixture.local_rows_after =
      std::min<std::size_t>(static_cast<std::size_t>(position) + 1,
                            kWindow - 1);
  fixture.selected_rows = std::min(kTopk, fixture.next_rows);
}

void set_counts(reuse_test_ns::Fixture& fixture, std::uint32_t position) {
  set_counts(fixture.attention, position);
  fixture.p = position;
  fixture.history_rows = (static_cast<std::size_t>(position) + 1) / kRatio;
  fixture.next_rows = (static_cast<std::size_t>(position) + 1) / kRatio;
  fixture.local_rows_before = std::min<std::size_t>(position, kWindow - 1);
  fixture.selected_rows = std::min(kTopk, fixture.next_rows);
  fixture.selection_position = position;
  fixture.selection_visible = fixture.next_rows;
  fixture.selection_count = fixture.selected_rows;
}

std::string run(const Descriptor& descriptor, const std::string& source_path,
                const std::string& reuse_path, bool trace) {
  const Header& header = descriptor.header;
  if (header.op != "run") fail("protocol", "descriptor op is not run");
  if (trace != header.trace) {
    fail("protocol", "--trace differs from the descriptor head");
  }
  if (source_path != descriptor.source_sequence ||
      reuse_path != descriptor.reuse_sequence) {
    fail("protocol", "descriptor sequence path differs from the command line");
  }
  const bool public_shape = is_public_shape(header);
  const std::size_t d = header.d, r = header.r, a = header.a;
  const std::size_t l = header.l, g = header.g, o = header.o;
  const std::size_t hi = header.h, ii = header.i;
  const std::size_t q = a * l;
  const std::size_t middle = g * o;
  const std::size_t group_k = q / g;
  const std::size_t steps = header.steps;

  Files files(descriptor.rows);
  std::vector<std::uint16_t> source_tokens =
      read_sequence(source_path, steps, d, descriptor.source_bytes,
                    descriptor.source_sha, "source");
  std::vector<std::uint16_t> reuse_tokens =
      read_sequence(reuse_path, steps, d, descriptor.reuse_bytes,
                    descriptor.reuse_sha, "reuse");
  const std::vector<std::uint16_t> source_snapshot = source_tokens;
  const std::vector<std::uint16_t> reuse_snapshot = reuse_tokens;

  Weights weights(files, descriptor);
  const std::uint64_t readonly_start = weights.checksum();

  const core::AttentionProjectionParams source_projection{
      {r, d, weights[0].u8(), weights[1].u8()},
      {q, r, weights[2].u8(), weights[3].u8()},
      {l, d, weights[4].u8(), weights[5].u8()},
      weights[9].u16(),
      weights[10].u16()};
  const attn::FullIndexerParams source_indexer{
      {hi * ii, r, weights[12].u8(), weights[13].u8()},
      weights[14].u16()};
  const core::AttentionOutputProjectionParams source_output{
      {g, o, group_k, weights[6].u16()},
      {d, middle, weights[7].u8(), weights[8].u8()}};
  const attn::CompressedAttentionParams source_attention{
      source_projection, source_indexer, source_output, weights[11].u32()};
  const attn::CompressorParams source_compressor{
      weights[17].u16(), weights[18].u16(), weights[19].u16()};
  const attn::CompressedKvParams source_compressed{
      weights[15].u16(), weights[16].u16()};
  const attn::CompressedAttentionRuntimeParams source_params{
      source_compressor, source_compressed, source_attention};

  const core::AttentionProjectionParams reuse_projection{
      {r, d, weights[20].u8(), weights[21].u8()},
      {q, r, weights[22].u8(), weights[23].u8()},
      {l, d, weights[24].u8(), weights[25].u8()},
      weights[29].u16(),
      weights[30].u16()};
  const core::AttentionOutputProjectionParams reuse_output{
      {g, o, group_k, weights[26].u16()},
      {d, middle, weights[27].u8(), weights[28].u8()}};
  const attn::ReuseCompressedAttentionParams reuse_params{
      reuse_projection, reuse_output, weights[31].u32()};

  const detail::CompressedAttentionShape source_shape{d, r, a, l, g, o, hi, ii};
  const detail::ReuseCompressedAttentionShape reuse_shape{d, r, a, l, g, o};

  const std::uint32_t max_position = static_cast<std::uint32_t>(steps - 1);
  source_test::Fixture source_fixture(
      source_test::Shape{d, r, a, l, g, o, hi, ii}, max_position);
  reuse_test_ns::Fixture reuse_fixture(
      reuse_test_ns::Shape{d, r, a, l, g, o}, max_position);

  auto& state = source_fixture.state;
  state.next_position = 0;
  std::fill(source_fixture.pending_kv.begin(), source_fixture.pending_kv.end(),
            0u);
  std::fill(source_fixture.pending_score.begin(),
            source_fixture.pending_score.end(), 0u);
  std::fill(source_fixture.main_packed.begin(),
            source_fixture.main_packed.end(), source_test::kFill8);
  std::fill(source_fixture.main_scales.begin(),
            source_fixture.main_scales.end(), source_test::kFill8);
  std::fill(source_fixture.index_packed.begin(),
            source_fixture.index_packed.end(), source_test::kFill8);
  std::fill(source_fixture.index_scales.begin(),
            source_fixture.index_scales.end(), source_test::kFill8);
  std::fill(source_fixture.swa.begin(), source_fixture.swa.end(),
            source_test::kFill16);

  const std::size_t max_selected = std::min(kTopk, steps / kRatio);
  std::vector<std::uint16_t> consumer_window(steps * l + kPad, kFill16);
  std::vector<std::int32_t> selected_storage(max_selected + kPad, kFillI32);

  std::string response =
      std::string(kVersion) + " response op=run layer=" +
      std::to_string(header.layer) + " d=" + std::to_string(d) +
      " r=" + std::to_string(r) + " a=" + std::to_string(a) +
      " l=" + std::to_string(l) + " g=" + std::to_string(g) +
      " o=" + std::to_string(o) + " h=" + std::to_string(hi) +
      " i=" + std::to_string(ii) + " steps=" + std::to_string(steps) +
      " trace=" + (trace ? "1" : "0") + '\n';

  for (std::size_t step = 0; step < steps; ++step) {
    const auto position = static_cast<std::uint32_t>(step);
    if (state.next_position != position) {
      fail("state", "source state progress differs from the request");
    }
    const std::size_t rows = (step + 1) / kRatio;
    const std::size_t committed_rows = step / kRatio;
    const std::size_t local_rows = std::min<std::size_t>(step, kWindow - 1);
    const std::size_t next_local = std::min<std::size_t>(step + 1, kWindow - 1);
    const std::size_t selected_rows = std::min(kTopk, rows);
    const std::size_t main_stride = l / 2;
    const std::size_t scale_stride = l / 16;
    const std::size_t index_stride = ii / 2;
    const std::size_t index_scale_stride = ii / kGroup;

    const std::vector<std::uint8_t> previous_main(
        state.compressed.main_packed.begin(),
        state.compressed.main_packed.begin() +
            static_cast<std::ptrdiff_t>(committed_rows * main_stride));
    const std::vector<std::uint8_t> previous_scales(
        state.compressed.main_scales.begin(),
        state.compressed.main_scales.begin() +
            static_cast<std::ptrdiff_t>(committed_rows * scale_stride));
    const std::vector<std::uint8_t> previous_index(
        state.compressed.index_packed.begin(),
        state.compressed.index_packed.begin() +
            static_cast<std::ptrdiff_t>(committed_rows * index_stride));
    const std::vector<std::uint8_t> previous_index_scales(
        state.compressed.index_scales.begin(),
        state.compressed.index_scales.begin() +
            static_cast<std::ptrdiff_t>(committed_rows * index_scale_stride));

    set_counts(source_fixture, position);
    set_counts(reuse_fixture, position);
    source_fixture.reset_destinations();
    reuse_fixture.reset_destinations();
    std::fill(selected_storage.begin(), selected_storage.end(), kFillI32);

    const std::span<const std::uint16_t> source_input(
        source_tokens.data() + step * d, d);
    const std::span<const std::uint16_t> reuse_input(
        reuse_tokens.data() + step * d, d);

    auto source_work = source_fixture.workspace();
    auto source_hidden = source_fixture.hidden_prefix();
    auto source_current = source_fixture.current_prefix();
    std::span<std::int32_t> selected_out(selected_storage.data(),
                                         selected_rows + kPad);
    detail::CompressedAttentionPublishTrace source_trace{};
    if (trace) {
      source_trace.latent_bf16 = {source_fixture.t_latent.data(), l};
    }
    const StateView state_before = view_state(state);

    attn::CompressedAttentionSelection published{};
    support::Outcome outcome;
    if (trace) {
      outcome = guarded([&] {
        published = detail::trace_compressed_attention_step_publish(
            source_input, position, state, source_params, source_work,
            source_hidden, source_current, selected_out, source_trace,
            source_shape);
      });
    } else if (public_shape) {
      outcome = guarded([&] {
        published = attn::compressed_attention_step_publish(
            source_input, position, state, source_params, source_work,
            source_hidden, source_current, selected_out);
      });
    } else {
      outcome = guarded([&] {
        published = detail::evaluate_compressed_attention_step_publish(
            source_input, position, state, source_params, source_work,
            source_hidden, source_current, selected_out, nullptr, source_shape);
      });
    }
    require_ok(outcome, "source published step");

    if (!same_state_spans(state_before, state)) {
      fail("executor", "source publish changed a state span descriptor");
    }
    if (state.next_position != position + 1) {
      fail("executor", "source publish did not advance exactly one token");
    }
    if (!std::equal(previous_main.begin(), previous_main.end(),
                    state.compressed.main_packed.begin()) ||
        !std::equal(previous_scales.begin(), previous_scales.end(),
                    state.compressed.main_scales.begin()) ||
        !std::equal(previous_index.begin(), previous_index.end(),
                    state.compressed.index_packed.begin()) ||
        !std::equal(previous_index_scales.begin(), previous_index_scales.end(),
                    state.compressed.index_scales.begin())) {
      fail("executor", "source publish changed a committed compressed row");
    }
    if (published.position != position || published.visible_rows != rows) {
      fail("executor", "published selection position or visible rows mismatch");
    }
    if (published.selected.size() != selected_rows ||
        published.selected.data() != selected_storage.data()) {
      fail("executor", "published selection does not borrow the selected buffer");
    }
    if (!tail_is(selected_storage, selected_rows, kFillI32)) {
      fail("executor", "published selection changed its capacity tail");
    }
    if (!source_fixture.work_tails_intact()) {
      fail("executor", "source publish changed a workspace or observation tail");
    }
    if (!source_fixture.state_tail_intact()) {
      fail("executor", "source publish changed a state capacity tail");
    }
    if (!source_phase_ok(source_fixture, position, trace)) {
      fail("executor", "source publish changed an inactive phase buffer");
    }

    const std::span<const std::uint8_t> main_history(
        state.compressed.main_packed.data(), rows * main_stride);
    const std::span<const std::uint8_t> scale_history(
        state.compressed.main_scales.data(), rows * scale_stride);
    const std::span<const std::uint16_t> reuse_swa(
        consumer_window.data(), local_rows * l);
    const attn::ReuseCompressedAttentionHistory history{
        reuse_swa, main_history, scale_history};
    const attn::CompressedAttentionSelection selection = published;
    const ReuseProtection protection =
        protect_source(source_fixture, state, selected_storage,
                       consumer_window);

    auto reuse_work = reuse_fixture.workspace();
    auto reuse_hidden = reuse_fixture.hidden_prefix();
    auto reuse_current = reuse_fixture.current_prefix();
    detail::ReuseCompressedAttentionTrace reuse_trace{};
    if (trace) {
      reuse_trace =
          reuse_fixture.trace<detail::ReuseCompressedAttentionTrace>();
    }

    support::Outcome reuse_outcome;
    if (trace) {
      reuse_outcome = guarded([&] {
        detail::trace_reuse_compressed_attention(
            reuse_input, position, history, selection, reuse_params, reuse_work,
            reuse_hidden, reuse_current, reuse_trace, reuse_shape);
      });
    } else if (public_shape) {
      reuse_outcome = guarded([&] {
        attn::reuse_compressed_attention(
            reuse_input, position, history, selection, reuse_params, reuse_work,
            reuse_hidden, reuse_current);
      });
    } else {
      reuse_outcome = guarded([&] {
        detail::evaluate_reuse_compressed_attention(
            reuse_input, position, history, selection, reuse_params, reuse_work,
            reuse_hidden, reuse_current, nullptr, reuse_shape);
      });
    }
    require_ok(reuse_outcome, "reuse consumer step");

    if (!reuse_fixture.attention.tails_intact()) {
      fail("executor", "reuse consumer changed a workspace, output or observation tail");
    }
    if (!reuse_phase_ok(reuse_fixture, trace)) {
      fail("executor", "reuse consumer changed an inactive observation buffer");
    }
    if (!source_unchanged(protection, source_fixture, state, selected_storage,
                          consumer_window)) {
      fail("readonly",
           "reuse consumer changed source progress, spans, payloads, "
           "outputs, selection or local window");
    }

    std::copy(reuse_current.begin(), reuse_current.end(),
              consumer_window.begin() + static_cast<std::ptrdiff_t>(local_rows * l));
    if (!tail_is(consumer_window, next_local * l, kFill16)) {
      fail("executor", "reuse local window changed its capacity tail");
    }
    const std::span<const std::uint16_t> reuse_next_swa(
        consumer_window.data(), next_local * l);

    std::string line = std::string(kVersion) + " step " + std::to_string(step);
    line += " ; next=" + std::to_string(state.next_position);
    line += " ; completed=" + std::to_string(step % kRatio);
    line += " ; rows=" + std::to_string(rows);
    line += " ; sel_position=" + std::to_string(published.position);
    line += " ; sel_visible=" + std::to_string(published.visible_rows);
    support::segment(
        line, "pending_kv",
        std::span<const std::uint32_t>(state.pending_kv_bits.data(), l), 4);
    support::segment(
        line, "pending_score",
        std::span<const std::uint32_t>(state.pending_score_bits.data(), l), 4);
    support::segment(
        line, "main_packed",
        std::span<const std::uint8_t>(state.compressed.main_packed.data(),
                                      rows * main_stride),
        1);
    support::segment(
        line, "main_scales",
        std::span<const std::uint8_t>(state.compressed.main_scales.data(),
                                      rows * scale_stride),
        1);
    support::segment(
        line, "index_packed",
        std::span<const std::uint8_t>(state.compressed.index_packed.data(),
                                      rows * (ii / 2)),
        1);
    support::segment(
        line, "index_scales",
        std::span<const std::uint8_t>(state.compressed.index_scales.data(),
                                      rows * (ii / kGroup)),
        1);
    const std::size_t swa_rows = std::min<std::size_t>(step + 1, kWindow - 1);
    support::segment(
        line, "swa_bf16",
        std::span<const std::uint16_t>(state.swa_bf16.data(), swa_rows * l), 2);
    support::segment(
        line, "hidden_bf16",
        std::span<const std::uint16_t>(source_hidden.data(), d), 2);
    support::segment(
        line, "current_kv_bf16",
        std::span<const std::uint16_t>(source_current.data(), l), 2);
    support::segment(line, "selected", published.selected, 8);
    support::segment(line, "reuse_swa_bf16", reuse_swa, 2);
    support::segment(line, "reuse_next_swa_bf16", reuse_next_swa, 2);
    support::segment(
        line, "reuse_hidden_bf16",
        std::span<const std::uint16_t>(reuse_hidden.data(), d), 2);
    support::segment(
        line, "reuse_current_kv_bf16",
        std::span<const std::uint16_t>(reuse_current.data(), l), 2);
    if (trace) {
      if (step % kRatio == 1) {
        support::segment(
            line, "full_latent",
            std::span<const std::uint16_t>(source_fixture.t_latent.data(), l),
            2);
      }
      support::segment(
          line, "reuse_rotated_q_bf16",
          std::span<const std::uint16_t>(reuse_trace.rotated_q_bf16.data(),
                                         reuse_trace.rotated_q_bf16.size()),
          2);
      support::segment(
          line, "reuse_candidates_bf16",
          std::span<const std::uint16_t>(reuse_trace.candidates_bf16.data(),
                                         reuse_trace.candidates_bf16.size()),
          2);
      support::segment(
          line, "reuse_indices",
          std::span<const std::int32_t>(reuse_trace.indices.data(),
                                        reuse_trace.indices.size()),
          8);
      support::segment(
          line, "reuse_attention_bf16",
          std::span<const std::uint16_t>(reuse_trace.attention_bf16.data(),
                                         reuse_trace.attention_bf16.size()),
          2);
      support::segment(
          line, "reuse_inverse_bf16",
          std::span<const std::uint16_t>(reuse_trace.inverse_bf16.data(),
                                         reuse_trace.inverse_bf16.size()),
          2);
    }
    line += " ; tail=1";
    response += line + '\n';
  }

  if (weights.checksum() != readonly_start) {
    fail("readonly", "a read-only weight or conversion payload changed during the run");
  }
  if (source_tokens != source_snapshot || reuse_tokens != reuse_snapshot) {
    fail("readonly", "a read-only input sequence changed during the run");
  }
  if (!tail_is(consumer_window, steps * l, kFill16)) {
    fail("executor", "reuse local window capacity tail changed during the run");
  }
  return response;
}

}  // namespace

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  const unsigned initial_mxcsr = _mm_getcsr();
  if (argc < 2) fail("protocol", "missing operation");
  const std::string op(argv[1]);
  std::string descriptor_path;
  std::string source_path;
  std::string reuse_path;
  std::string trace_text;
  for (int index = 2; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option == "--descriptor") {
      if (index + 1 >= argc || !descriptor_path.empty()) {
        fail("protocol", "invalid --descriptor");
      }
      descriptor_path = argv[++index];
    } else if (option == "--sequence-source") {
      if (index + 1 >= argc || !source_path.empty() || op != "run") {
        fail("protocol", "invalid --sequence-source");
      }
      source_path = argv[++index];
    } else if (option == "--sequence-reuse") {
      if (index + 1 >= argc || !reuse_path.empty() || op != "run") {
        fail("protocol", "invalid --sequence-reuse");
      }
      reuse_path = argv[++index];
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
  try {
    const Descriptor descriptor = parse_descriptor(descriptor_path);
    if (op == "convert-woa") {
      if (descriptor.header.op != "convert-woa" || !source_path.empty() ||
          !reuse_path.empty() || !trace_text.empty()) {
        fail("protocol", "convert-woa argument or descriptor mismatch");
      }
      const std::string response = convert_woa(descriptor);
      if (_mm_getcsr() != initial_mxcsr) {
        fail("environment", "process changed MXCSR");
      }
      std::cout << response << '\n';
    } else if (op == "run") {
      if (descriptor.header.op != "run" || source_path.empty() ||
          reuse_path.empty() || trace_text.empty()) {
        fail("protocol", "run requires both sequence files and --trace");
      }
      if (trace_text != "0" && trace_text != "1") {
        fail("protocol", "--trace must be 0 or 1");
      }
      const std::string response =
          run(descriptor, source_path, reuse_path, trace_text == "1");
      if (_mm_getcsr() != initial_mxcsr) {
        fail("environment", "process changed MXCSR");
      }
      std::cout << response;
    } else {
      fail("protocol", "operation must be convert-woa or run");
    }
  } catch (const std::exception& error) {
    fail("executor", std::string("unexpected failure: ") + error.what());
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
