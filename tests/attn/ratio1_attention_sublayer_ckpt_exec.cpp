// P0064 test-only layer.20 checkpoint executor for the ratio-1 Full residual
// sublayer. One request advances the caller-owned canonical empty state through
// consecutive explicit residual/pre rows; only the production entry appends
// rows, rolls the window and publishes formal results. The full-model ordinary
// path calls the public step entry; traces and bounded private shapes call the
// same-core private entry.
//
// Wire p0064-ratio1-attention-sublayer-ckpt-v1:
//   head <version> op=<run|convert-woa> layer=20 d=<D> r=<R> a=<A> l=<L>
//        g=<G> o=<O> h=<index-heads> i=<index-head-dim> steps=<1..63>
//        trace=<0|1>
//   row <key> <dtype> <dims> <absolute-path-as-hex> <offset> <length>
//   output <new-absolute-path-as-hex>           (convert-woa only)
// Twenty attention/KV rows keep the P0061 order and dtypes; run appends
// hc_fn, hc_scale, hc_base (f32 or bf16) and attn_norm (bf16).
//   inputs: "P64SEQ01", u32 steps, u32 zero, then per step H*D little-endian
//           BF16 residual words followed by H little-endian FP32 pre words.
//   run success: one "<version> response ..." line, then per step
//   "<version> step <i> ; next= ; pool_position= ; pool_visible=
//    ; main_packed= ; main_scales= ; index_packed= ; index_scales=
//    ; swa_bf16= ; residual_bf16= ; next_pre_bits= ; current_kv_bf16=
//    ; selected= ; candidate_blocks=
//    [ ; collapsed_bf16= ; normalized_bf16= ; attention_hidden_bf16= ]".
// Descriptor, material, protocol, executor and environment faults exit 2 with
// empty stdout.

#include "../core/ckpt_exec_support.h"

#include "df/attn/ratio1_attention_sublayer.h"
#include "df/quant/dequant.h"
#include "ratio1_attention_production_fixture.h"
#include "ratio1_attention_sublayer_detail.h"
#include "ratio1_kv_production_fixture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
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
namespace detail = df::attn::detail;
namespace quant = df::quant;
namespace support = df::test::ckpt;
namespace fixture = ratio1_attention_test;
namespace kv_fixture = ratio1_kv_fixture;

constexpr std::string_view kProgram = "ratio1_attention_sublayer_ckpt_exec";
constexpr std::string_view kVersion =
    "p0064-ratio1-attention-sublayer-ckpt-v1";
constexpr std::string_view kInputMagic = "P64SEQ01";
constexpr std::size_t kLayer = 20;
constexpr std::size_t kGroup = 32;
constexpr std::size_t kWindow = attn::kRatio1AttentionWindow;
constexpr std::size_t kTopk = attn::kRatio1AttentionTopk;
constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
constexpr std::size_t kTopkBlocks = attn::kCandidateTopkBlocks;
constexpr std::size_t kH = core::kMhcCopies;
constexpr std::size_t kMix = core::kMhcMixCount;
constexpr std::size_t kMinSteps = 1;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kPad = 8;
constexpr std::size_t kMaxDescriptorBytes = std::size_t{1} << 20;
constexpr std::size_t kMaxInputBytes = std::size_t{1} << 22;
constexpr std::uint8_t kFill8 = 0x5Au;
constexpr std::uint16_t kFill16 = 0x5A5Au;
constexpr std::uint32_t kFill32 = 0x5A5A5A5Au;
constexpr std::int32_t kFillI32 = static_cast<std::int32_t>(0x5A5A5A5Au);
constexpr unsigned kDefaultBudget = 12288;

constexpr std::array<std::string_view, 24> kRunKeys = {
    "wqa_weight", "wqa_scale", "wqb_weight", "wqb_scale", "wkv_weight",
    "wkv_scale", "woa_weight", "woa_scale", "wob_weight", "wob_scale",
    "qnorm_weight", "kvnorm_weight", "sink", "indexer_wqb_weight",
    "indexer_wqb_scale", "indexer_weights_proj", "indexer_wk",
    "indexer_k_norm", "compressor_wkv", "compressor_norm", "hc_fn",
    "hc_scale", "hc_base", "attn_norm"};

enum RunRow : std::size_t {
  kWqaWeight,
  kWqaScale,
  kWqbWeight,
  kWqbScale,
  kWkvWeight,
  kWkvScale,
  kWoaWeight,
  kWoaScale,
  kWobWeight,
  kWobScale,
  kQNorm,
  kKvNorm,
  kSink,
  kIndexWqbWeight,
  kIndexWqbScale,
  kIndexWeightsProj,
  kIndexWk,
  kIndexKNorm,
  kCompressorWkv,
  kCompressorNorm,
  kHcFn,
  kHcScale,
  kHcBase,
  kAttnNorm,
  kRunRowCount
};

[[noreturn]] void fail(std::string_view kind, const std::string& detail) {
  support::die(std::string(kProgram),
               std::string(kind) + ": " + detail);
}

std::string program() { return std::string(kProgram); }

// Private counterpart to support::guarded: the frozen wire requires an
// environment KIND for an MXCSR change instead of the shared helper's bare die.
template <class Function>
support::Outcome checked(Function function) {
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
  if (_mm_getcsr() != before)
    fail("environment", "production call changed MXCSR");
  return result;
}

bool is_lower_hex(char value) {
  return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f');
}

bool valid_utf8(std::string_view text) {
  std::size_t index = 0;
  while (index < text.size()) {
    const auto lead = static_cast<unsigned char>(text[index]);
    std::size_t extra = 0;
    if (lead < 0x80) {
      extra = 0;
    } else if (lead >= 0xC2 && lead <= 0xDF) {
      extra = 1;
    } else if (lead >= 0xE0 && lead <= 0xEF) {
      extra = 2;
    } else if (lead >= 0xF0 && lead <= 0xF4) {
      extra = 3;
    } else {
      return false;
    }
    if (index + extra >= text.size()) return false;
    for (std::size_t offset = 1; offset <= extra; ++offset) {
      const auto next = static_cast<unsigned char>(text[index + offset]);
      if ((next & 0xC0u) != 0x80u) return false;
    }
    if (extra == 2) {
      const auto second = static_cast<unsigned char>(text[index + 1]);
      if (lead == 0xE0 && second < 0xA0) return false;
      if (lead == 0xED && second > 0x9F) return false;
    } else if (extra == 3) {
      const auto second = static_cast<unsigned char>(text[index + 1]);
      if (lead == 0xF0 && second < 0x90) return false;
      if (lead == 0xF4 && second > 0x8F) return false;
    }
    index += extra + 1;
  }
  return true;
}

std::uint64_t decimal(std::string_view text, const char* name) {
  if (text.empty()) fail("protocol", std::string("empty ") + name);
  if (text.size() > 1 && text.front() == '0')
    fail("protocol", std::string(name) + " is not canonical decimal");
  std::uint64_t value = 0;
  for (const char digit : text) {
    if (digit < '0' || digit > '9')
      fail("protocol", std::string("malformed ") + name);
    if (value > (std::numeric_limits<std::uint64_t>::max() -
                 static_cast<std::uint64_t>(digit - '0')) /
                    10)
      fail("protocol", std::string(name) + " overflows");
    value = value * 10 + static_cast<std::uint64_t>(digit - '0');
  }
  return value;
}

std::size_t size_number(std::string_view text, const char* name) {
  const std::uint64_t value = decimal(text, name);
  if (value > std::numeric_limits<std::size_t>::max())
    fail("protocol", std::string(name) + " exceeds size_t");
  return static_cast<std::size_t>(value);
}

std::uint64_t product(const std::vector<std::size_t>& shape,
                      std::size_t element, const char* name) {
  std::uint64_t result = element;
  for (const std::size_t extent : shape) {
    if (extent != 0 &&
        result > std::numeric_limits<std::uint64_t>::max() / extent)
      fail("protocol", std::string(name) + " length overflows");
    result *= extent;
  }
  return result;
}

std::size_t checked_size(std::uint64_t value, const char* name) {
  if (value > std::numeric_limits<std::size_t>::max())
    fail("protocol", std::string(name) + " exceeds size_t");
  return static_cast<std::size_t>(value);
}

std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0)
    fail("protocol", "path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    if (!is_lower_hex(text[index]) || !is_lower_hex(text[index + 1]))
      fail("protocol", "path is not lowercase hexadecimal");
    const auto value = static_cast<unsigned>(
        support::integer(text.substr(index, 2), 16, "path byte", program()));
    if (value == 0) fail("protocol", "path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  if (!valid_utf8(path)) fail("protocol", "path is not valid UTF-8");
  if (path.front() != '/') fail("protocol", "path must be absolute");
  return path;
}

std::vector<std::size_t> shape_csv(std::string_view text) {
  std::vector<std::size_t> values;
  std::size_t start = 0;
  while (true) {
    const std::size_t comma = text.find(',', start);
    const std::size_t stop =
        comma == std::string_view::npos ? text.size() : comma;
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

std::size_t element_bytes(std::string_view dtype) {
  if (dtype == "bf16") return 2;
  if (dtype == "f32") return 4;
  if (dtype == "f8e4m3" || dtype == "f8e8m0") return 1;
  fail("protocol", "unsupported dtype token " + std::string(dtype));
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

bool finite_bf32(std::uint32_t bits) {
  return (bits & 0x7F800000u) != 0x7F800000u;
}

bool nan_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) == 0x7F80u && (bits & 0x7Fu) != 0;
}

std::size_t div_ceil(std::size_t value, std::size_t divisor) {
  return value / divisor + (value % divisor != 0);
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
  bool flexible_dtype = false;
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
};

RowExpect expect_row(std::string_view key, std::string_view dtype,
                     std::vector<std::size_t> shape,
                     bool flexible_dtype = false) {
  return {std::string(key), std::string(dtype), std::move(shape),
          flexible_dtype};
}

bool is_public_shape(const Header& header) {
  return header.d == attn::kRatio1AttentionDim &&
         header.r == attn::kRatio1AttentionQRank &&
         header.a == attn::kRatio1AttentionHeads &&
         header.l == attn::kRatio1AttentionHeadDim &&
         header.g == attn::kRatio1AttentionGroups &&
         header.o == attn::kRatio1AttentionORank &&
         header.h == attn::kRatio1AttentionIndexHeads &&
         header.i == attn::kRatio1AttentionIndexHeadDim;
}

bool is_private_shape(const Header& header) {
  return header.d == 32 && header.r == 32 && header.a == 2 &&
         header.g == 2 && header.o == 32 && header.h == 2 &&
         ((header.l == 64 && header.i == 64) ||
          (header.l == 96 && header.i == 96));
}

void validate_header(Header& header) {
  if (header.op != "run" && header.op != "convert-woa")
    fail("protocol", "op must be run or convert-woa");
  if (header.d == 0 || header.r == 0 || header.a == 0 || header.l == 0 ||
      header.g == 0 || header.o == 0 || header.h == 0 || header.i == 0)
    fail("shape", "every shape dimension must be positive");
  if (!is_public_shape(header) && !is_private_shape(header))
    fail("shape", "descriptor shape is neither the model nor a private shape");
  if (header.d % kGroup != 0 || header.r % kGroup != 0 ||
      header.l % 16 != 0 || header.i % kGroup != 0 ||
      header.l < core::kRopeDim || header.i < core::kRopeDim ||
      header.i > 128 || header.a > attn::kAttentionHeads ||
      (header.a * header.l) % kGroup != 0 ||
      (header.a * header.l) % header.g != 0 ||
      ((header.a * header.l) / header.g) % kGroup != 0 ||
      (header.g * header.o) % kGroup != 0 ||
      (header.h * header.i) % kGroup != 0)
    fail("shape", "descriptor shape violates component divisibility");
  if (header.l != 64 && header.l != 96 && header.l != 512)
    fail("shape", "head_dim has no certified sparse scale");
  if (header.steps < kMinSteps || header.steps > kMaxSteps)
    fail("protocol", "steps must be in [1, 63]");
  if (header.op == "convert-woa") {
    if (header.trace) fail("protocol", "convert-woa requires trace=0");
    if (header.steps != 1) fail("protocol", "convert-woa requires steps=1");
  }
}

std::vector<RowExpect> expected_rows(const Header& header, bool convert) {
  const std::size_t q = header.a * header.l;
  const std::size_t middle = header.g * header.o;
  const std::size_t group_k = q / header.g;
  const std::size_t index_width = header.h * header.i;
  if (convert) {
    return {expect_row(kRunKeys[kWoaWeight], "f8e4m3", {middle, group_k}),
            expect_row(kRunKeys[kWoaScale], "f8e8m0",
                       {middle / kGroup, group_k / kGroup})};
  }
  return {
      expect_row(kRunKeys[kWqaWeight], "f8e4m3", {header.r, header.d}),
      expect_row(kRunKeys[kWqaScale], "f8e8m0",
                 {header.r / kGroup, header.d / kGroup}),
      expect_row(kRunKeys[kWqbWeight], "f8e4m3", {q, header.r}),
      expect_row(kRunKeys[kWqbScale], "f8e8m0",
                 {q / kGroup, header.r / kGroup}),
      expect_row(kRunKeys[kWkvWeight], "f8e4m3", {header.l, header.d}),
      expect_row(kRunKeys[kWkvScale], "f8e8m0",
                 {header.l / kGroup, header.d / kGroup}),
      expect_row(kRunKeys[kWoaWeight], "f8e4m3", {middle, group_k}),
      expect_row(kRunKeys[kWoaScale], "f8e8m0",
                 {middle / kGroup, group_k / kGroup}),
      expect_row(kRunKeys[kWobWeight], "f8e4m3", {header.d, middle}),
      expect_row(kRunKeys[kWobScale], "f8e8m0",
                 {header.d / kGroup, middle / kGroup}),
      expect_row(kRunKeys[kQNorm], "bf16", {header.r}),
      expect_row(kRunKeys[kKvNorm], "bf16", {header.l}),
      expect_row(kRunKeys[kSink], "f32", {header.a}),
      expect_row(kRunKeys[kIndexWqbWeight], "f8e4m3", {index_width, header.r}),
      expect_row(kRunKeys[kIndexWqbScale], "f8e8m0",
                 {index_width / kGroup, header.r / kGroup}),
      expect_row(kRunKeys[kIndexWeightsProj], "bf16",
                 {header.h, header.d}),
      expect_row(kRunKeys[kIndexWk], "bf16", {header.i, header.l}),
      expect_row(kRunKeys[kIndexKNorm], "bf16", {header.i}),
      expect_row(kRunKeys[kCompressorWkv], "bf16", {header.l, header.d}),
      expect_row(kRunKeys[kCompressorNorm], "bf16", {header.l}),
      expect_row(kRunKeys[kHcFn], "", {kMix, kH * header.d}, true),
      expect_row(kRunKeys[kHcScale], "", {3}, true),
      expect_row(kRunKeys[kHcBase], "", {kMix}, true),
      expect_row(kRunKeys[kAttnNorm], "bf16", {header.d})};
}

std::vector<std::uint8_t> read_file(const std::string& path, std::size_t limit,
                                    const char* what) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) fail("io", std::string("cannot open ") + what + " " + path);
  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    ::close(fd);
    fail("io", std::string("cannot stat ") + what + " " + path);
  }
  if (info.st_size <= 0 || static_cast<std::uint64_t>(info.st_size) > limit) {
    ::close(fd);
    fail("io", std::string(what) + " size is outside the accepted range");
  }
  std::vector<std::uint8_t> data(static_cast<std::size_t>(info.st_size));
  std::size_t done = 0;
  while (done < data.size()) {
    const ssize_t count =
        ::pread(fd, data.data() + done, data.size() - done,
                static_cast<off_t>(done));
    if (count <= 0) {
      ::close(fd);
      fail("io", std::string("cannot read ") + what + " " + path);
    }
    done += static_cast<std::size_t>(count);
  }
  ::close(fd);
  return data;
}

std::vector<std::uint8_t> read_interval(const std::string& path,
                                        std::size_t offset,
                                        std::size_t length,
                                        const char* what) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) fail("io", std::string("cannot open ") + what + " " + path);
  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    ::close(fd);
    fail("io", std::string("cannot stat ") + what + " " + path);
  }
  if (info.st_size <= 0 ||
      offset > static_cast<std::size_t>(info.st_size) ||
      length > static_cast<std::size_t>(info.st_size) - offset) {
    ::close(fd);
    fail("io", "cannot read " + std::string(what) +
                   ": interval leaves its file");
  }
  if (length == 0) {
    ::close(fd);
    fail("protocol", std::string(what) + " interval is empty");
  }
  std::vector<std::uint8_t> data(length);
  std::size_t done = 0;
  while (done < data.size()) {
    const ssize_t count =
        ::pread(fd, data.data() + done, data.size() - done,
                static_cast<off_t>(offset + done));
    if (count <= 0) {
      ::close(fd);
      fail("io", std::string("cannot read ") + what + " " + path);
    }
    done += static_cast<std::size_t>(count);
  }
  ::close(fd);
  return data;
}

void parse_row(Row& row, const std::vector<std::string_view>& fields,
               const RowExpect& expect) {
  if (fields.size() != 7) fail("protocol", "row field count");
  if (fields[1] != expect.key)
    fail("protocol", "row key order or name mismatch at " + expect.key);
  if (expect.flexible_dtype) {
    if (fields[2] != "f32" && fields[2] != "bf16")
      fail("protocol", "row dtype mismatch at " + expect.key);
  } else if (fields[2] != expect.dtype) {
    fail("protocol", "row dtype mismatch at " + expect.key);
  }
  if (shape_csv(fields[3]) != expect.shape)
    fail("protocol", "row shape mismatch at " + expect.key);
  row.expect = expect;
  row.expect.dtype = std::string(fields[2]);
  row.path = path_from_hex(fields[4]);
  row.offset = size_number(fields[5], "offset");
  row.length = size_number(fields[6], "length");
  const std::size_t wanted = checked_size(
      product(row.expect.shape, element_bytes(row.expect.dtype),
              row.expect.key.c_str()),
      "row length");
  if (row.length != wanted)
    fail("protocol", "row byte length mismatch at " + row.expect.key);
  if (row.offset > std::numeric_limits<std::size_t>::max() - row.length)
    fail("protocol", "row interval overflows size_t");
  if (row.offset % element_bytes(row.expect.dtype) != 0)
    fail("protocol", "row offset breaks dtype alignment");
}

bool ascii_line(std::string_view line) {
  for (const char value : line) {
    const auto byte = static_cast<unsigned char>(value);
    if (byte < 0x20 || byte > 0x7E) return false;
  }
  return true;
}

Descriptor parse_descriptor(const std::string& path) {
  std::vector<std::uint8_t> raw =
      read_file(path, kMaxDescriptorBytes, "descriptor");
  if (raw.empty()) fail("protocol", "descriptor is empty");
  const std::string_view text(reinterpret_cast<const char*>(raw.data()),
                              raw.size());
  if (!valid_utf8(text)) fail("protocol", "descriptor is not valid UTF-8");
  if (text.back() != '\n') fail("protocol", "descriptor must end with LF");
  if (text.find('\r') != std::string_view::npos)
    fail("protocol", "descriptor must not contain CR");
  if (text.find(std::string_view("\0", 1)) != std::string_view::npos)
    fail("protocol", "descriptor contains NUL");

  std::vector<std::string_view> lines;
  std::size_t start = 0;
  while (start < text.size()) {
    const std::size_t end = text.find('\n', start);
    const std::string_view line = text.substr(start, end - start);
    if (line.empty()) fail("protocol", "descriptor contains an empty line");
    if (!ascii_line(line)) fail("protocol", "descriptor line is not ASCII");
    if (line.find('\t') != std::string_view::npos ||
        line.find("  ") != std::string_view::npos ||
        line.front() == ' ' || line.back() == ' ')
      fail("protocol", "descriptor line has non-canonical spacing");
    lines.push_back(line);
    if (end == std::string_view::npos) break;
    start = end + 1;
  }

  Descriptor descriptor;
  const auto head = support::split(lines[0]);
  if (head.size() != 14 || head[0] != "head" || head[1] != kVersion)
    fail("protocol", "head line has the wrong version or field count");
  constexpr std::array<std::string_view, 12> kHeadFields = {
      "op", "layer", "d", "r", "a", "l", "g", "o", "h", "i", "steps",
      "trace"};
  for (std::size_t index = 0; index < kHeadFields.size(); ++index) {
    const std::string_view field = head[index + 2];
    const std::size_t equal = field.find('=');
    if (equal == std::string_view::npos ||
        field.substr(0, equal) != kHeadFields[index])
      fail("protocol", "head fields are out of the fixed order");
    const std::string_view value = field.substr(equal + 1);
    if (index == 0) {
      descriptor.header.op = std::string(value);
    } else if (index == 1) {
      if (size_number(value, "layer") != kLayer)
        fail("protocol", "layer must be the fixed layer.20 binding");
    } else if (index == 2) {
      descriptor.header.d = size_number(value, "d");
    } else if (index == 3) {
      descriptor.header.r = size_number(value, "r");
    } else if (index == 4) {
      descriptor.header.a = size_number(value, "a");
    } else if (index == 5) {
      descriptor.header.l = size_number(value, "l");
    } else if (index == 6) {
      descriptor.header.g = size_number(value, "g");
    } else if (index == 7) {
      descriptor.header.o = size_number(value, "o");
    } else if (index == 8) {
      descriptor.header.h = size_number(value, "h");
    } else if (index == 9) {
      descriptor.header.i = size_number(value, "i");
    } else if (index == 10) {
      descriptor.header.steps = size_number(value, "steps");
    } else {
      if (value == "0") descriptor.header.trace = false;
      else if (value == "1") descriptor.header.trace = true;
      else fail("protocol", "trace must be exactly 0 or 1");
    }
  }
  validate_header(descriptor.header);

  const bool convert = descriptor.header.op == "convert-woa";
  const std::vector<RowExpect> expected =
      expected_rows(descriptor.header, convert);
  if (lines.size() != 1 + expected.size() + (convert ? 1 : 0))
    fail("protocol", "descriptor rows line count does not match its op");
  descriptor.rows.resize(expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    const auto fields = support::split(lines[index + 1]);
    if (fields.empty() || fields[0] != "row")
      fail("protocol", "expected a row line");
    parse_row(descriptor.rows[index], fields, expected[index]);
  }
  if (convert) {
    const auto last = support::split(lines.back());
    if (last.size() != 2 || last[0] != "output")
      fail("protocol", "convert descriptor must end with one output line");
    descriptor.output = path_from_hex(last[1]);
  }
  return descriptor;
}

void validate_payload(const Row& row, std::span<const std::uint8_t> data) {
  const std::string_view dtype = row.expect.dtype;
  if (dtype == "bf16") {
    for (std::size_t index = 0; index + 1 < data.size(); index += 2) {
      const auto bits = static_cast<std::uint16_t>(
          static_cast<std::uint16_t>(data[index]) |
          (static_cast<std::uint16_t>(data[index + 1]) << 8));
      if (!finite_bf16(bits))
        fail("protocol", row.expect.key + " is not finite BF16");
    }
    return;
  }
  if (dtype == "f32") {
    for (std::size_t index = 0; index + 3 < data.size(); index += 4) {
      const auto bits = static_cast<std::uint32_t>(data[index]) |
                        (static_cast<std::uint32_t>(data[index + 1]) << 8) |
                        (static_cast<std::uint32_t>(data[index + 2]) << 16) |
                        (static_cast<std::uint32_t>(data[index + 3]) << 24);
      if (!finite_bf32(bits))
        fail("protocol", row.expect.key + " is not finite F32");
    }
    return;
  }
  if (dtype == "f8e4m3") {
    for (const std::uint8_t code : data)
      if (code == 0x7F || code == 0xFF)
        fail("protocol", row.expect.key + " contains an E4M3 NaN");
    return;
  }
  for (const std::uint8_t code : data)
    if (code == 0xFF)
      fail("protocol", row.expect.key + " contains an E8M0 NaN");
}

std::span<const std::uint8_t> bytes(const std::vector<std::uint8_t>& values) {
  return {values.data(), values.size()};
}

std::span<const std::uint16_t> halves(
    const std::vector<std::uint8_t>& values) {
  if (values.size() % 2 != 0) fail("protocol", "BF16 payload is misaligned");
  return {reinterpret_cast<const std::uint16_t*>(values.data()),
          values.size() / 2};
}

std::span<const std::uint32_t> words(
    const std::vector<std::uint8_t>& values) {
  if (values.size() % 4 != 0) fail("protocol", "F32 payload is misaligned");
  return {reinterpret_cast<const std::uint32_t*>(values.data()),
          values.size() / 4};
}

// Exact FP32 widening of one mHC row: stored F32 words are copied unchanged and
// BF16 codes move into the high half without rounding.
std::vector<std::uint32_t> widened_fp32(const Row& row,
                                        const std::vector<std::uint8_t>& raw) {
  std::vector<std::uint32_t> output;
  if (row.expect.dtype == "f32") {
    if (raw.size() % 4 != 0)
      fail("protocol", row.expect.key + " F32 payload is misaligned");
    output.resize(raw.size() / 4);
    if (!raw.empty()) std::memcpy(output.data(), raw.data(), raw.size());
  } else if (row.expect.dtype == "bf16") {
    if (raw.size() % 2 != 0)
      fail("protocol", row.expect.key + " BF16 payload is misaligned");
    output.resize(raw.size() / 2);
    for (std::size_t index = 0; index < output.size(); ++index) {
      const std::size_t at = 2 * index;
      const auto value = static_cast<std::uint32_t>(raw[at]) |
                         (static_cast<std::uint32_t>(raw[at + 1]) << 8);
      output[index] = value << 16;
    }
  } else {
    fail("protocol", row.expect.key + " has no FP32 widening rule");
  }
  return output;
}

struct Inputs {
  std::vector<std::uint8_t> raw;
  std::vector<std::uint16_t> residual;
  std::vector<std::uint32_t> incoming_pre;
};

Inputs read_inputs(const std::string& path, const Header& header) {
  Inputs inputs;
  inputs.raw = read_file(path, kMaxInputBytes, "inputs");
  if (inputs.raw.size() < 16) fail("protocol", "inputs length is below the header");
  if (std::memcmp(inputs.raw.data(), kInputMagic.data(),
                  kInputMagic.size()) != 0)
    fail("protocol", "inputs magic is not P64SEQ01");
  const auto read_u32 = [&inputs](std::size_t at) {
    return static_cast<std::uint32_t>(inputs.raw[at]) |
           (static_cast<std::uint32_t>(inputs.raw[at + 1]) << 8) |
           (static_cast<std::uint32_t>(inputs.raw[at + 2]) << 16) |
           (static_cast<std::uint32_t>(inputs.raw[at + 3]) << 24);
  };
  const std::uint32_t steps = read_u32(8);
  if (read_u32(12) != 0) fail("protocol", "inputs reserved word is not zero");
  if (steps != header.steps)
    fail("protocol", "inputs step count differs from the descriptor");
  const std::uint64_t step_bytes = static_cast<std::uint64_t>(kH) * header.d * 2 +
                                   static_cast<std::uint64_t>(kH) * 4;
  const std::uint64_t wanted = 16 + static_cast<std::uint64_t>(steps) * step_bytes;
  if (wanted != inputs.raw.size())
    fail("protocol", "inputs byte length does not match steps, H and D");
  inputs.residual.resize(static_cast<std::size_t>(steps) * kH * header.d);
  inputs.incoming_pre.resize(static_cast<std::size_t>(steps) * kH);
  std::size_t at = 16;
  for (std::size_t step = 0; step < steps; ++step) {
    for (std::size_t index = 0; index < kH * header.d; ++index) {
      const auto bits = static_cast<std::uint16_t>(
          static_cast<std::uint16_t>(inputs.raw[at]) |
          (static_cast<std::uint16_t>(inputs.raw[at + 1]) << 8));
      if (!finite_bf16(bits))
        fail("protocol", "input residual is not finite BF16");
      inputs.residual[step * kH * header.d + index] = bits;
      at += 2;
    }
    for (std::size_t index = 0; index < kH; ++index) {
      const auto bits = static_cast<std::uint32_t>(inputs.raw[at]) |
                        (static_cast<std::uint32_t>(inputs.raw[at + 1]) << 8) |
                        (static_cast<std::uint32_t>(inputs.raw[at + 2]) << 16) |
                        (static_cast<std::uint32_t>(inputs.raw[at + 3]) << 24);
      if (!finite_bf32(bits)) fail("protocol", "input pre is not finite F32");
      inputs.incoming_pre[step * kH + index] = bits;
      at += 4;
    }
  }
  return inputs;
}

std::vector<std::uint16_t> read_converted(const std::string& path,
                                         std::size_t count) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) fail("io", "cannot open converted wo_a " + path);
  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    ::close(fd);
    fail("io", "cannot stat converted wo_a " + path);
  }
  const std::uint64_t wanted = static_cast<std::uint64_t>(count) * 2;
  if (info.st_size <= 0 ||
      static_cast<std::uint64_t>(info.st_size) != wanted) {
    ::close(fd);
    fail("protocol", "converted wo_a length does not match the shape");
  }
  std::vector<std::uint16_t> values(count);
  auto* data = reinterpret_cast<std::uint8_t*>(values.data());
  std::size_t done = 0;
  while (done < wanted) {
    const ssize_t got = ::pread(fd, data + done, wanted - done,
                                static_cast<off_t>(done));
    if (got <= 0) {
      ::close(fd);
      fail("io", "cannot read converted wo_a " + path);
    }
    done += static_cast<std::size_t>(got);
  }
  ::close(fd);
  for (const std::uint16_t bits : values)
    if (!finite_bf16(bits))
      fail("protocol", "converted wo_a is not finite BF16");
  return values;
}

std::string hex_fixed(std::uint64_t value, std::size_t digits) {
  static constexpr std::string_view alphabet = "0123456789abcdef";
  std::string text(digits, '0');
  for (std::size_t index = 0; index < digits; ++index)
    text[digits - 1 - index] = alphabet[(value >> (4 * index)) & 0xFu];
  return text;
}

template <class T>
void emit(std::string& output, std::string_view name, std::span<T> values,
          std::size_t width) {
  support::segment(output, name,
                   std::span<const T>(values.data(), values.size()), width);
}

void write_all_exclusive(const std::string& path,
                         std::span<const std::uint8_t> values) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0) fail("io", "cannot create conversion output " + path);
  std::size_t done = 0;
  bool ok = true;
  while (done < values.size()) {
    const ssize_t written = ::write(fd, values.data() + done,
                                    values.size() - done);
    if (written <= 0) {
      ok = false;
      break;
    }
    done += static_cast<std::size_t>(written);
  }
  if (::close(fd) != 0) ok = false;
  if (!ok) {
    ::unlink(path.c_str());
    fail("io", "cannot write conversion output " + path);
  }
}

std::string convert_woa(const Descriptor& descriptor) {
  const Header& header = descriptor.header;
  std::array<std::vector<std::uint8_t>, 2> raw;
  for (std::size_t index = 0; index < raw.size(); ++index) {
    raw[index] = read_interval(descriptor.rows[index].path,
                               descriptor.rows[index].offset,
                               descriptor.rows[index].length,
                               descriptor.rows[index].expect.key.c_str());
    validate_payload(descriptor.rows[index], raw[index]);
  }
  const std::size_t m = header.g * header.o;
  const std::size_t k = (header.a * header.l) / header.g;
  std::vector<std::uint16_t> output(m * k, 0);
  const std::array<std::size_t, 2> code_shape{m, k};
  const std::array<std::size_t, 2> scale_shape{m / kGroup, k / kGroup};
  const support::Outcome outcome = checked(
      [&] {
        quant::dequantize_fp8_weights(
            bytes(raw[0]), std::span<const std::size_t>(code_shape),
            bytes(raw[1]), std::span<const std::size_t>(scale_shape),
            std::span<std::uint16_t>(output));
      });
  if (outcome.kind != support::Outcome::ok)
    fail("executor", "wo_a conversion: " + outcome.message);
  for (std::size_t index = 0; index < output.size(); ++index) {
    if (!finite_bf16(output[index]))
      fail("executor", "wo_a conversion produced a non-finite BF16 at index " +
                           std::to_string(index) + " bits=" +
                           hex_fixed(output[index], 4));
  }
  write_all_exclusive(descriptor.output,
                      {reinterpret_cast<const std::uint8_t*>(output.data()),
                       output.size() * 2});
  return "ok ; converted_bytes=" + std::to_string(output.size() * 2);
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t used, T fill) {
  if (used > values.size()) return false;
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                     values.end(), [fill](T value) { return value == fill; });
}

template <class T>
std::span<T> prefix(std::vector<T>& values, std::size_t count) {
  if (count > values.size()) fail("internal", "prefix exceeds storage");
  return {values.data(), count};
}

template <class T>
std::span<const T> prefix(const std::vector<T>& values, std::size_t count) {
  if (count > values.size()) fail("internal", "prefix exceeds storage");
  return {values.data(), count};
}

std::string run(const Descriptor& descriptor, const std::string& inputs_path,
                const std::string& converted_path, bool trace_requested) {
  const Header& header = descriptor.header;
  if (trace_requested != header.trace)
    fail("protocol", "--trace differs from the descriptor head");
  const std::size_t d = header.d, r = header.r, a = header.a, l = header.l;
  const std::size_t g = header.g, o = header.o, h = header.h, i = header.i;
  const std::size_t q_count = a * l;
  const std::size_t middle = g * o;
  const std::size_t group_k = q_count / g;
  const std::size_t index_width = h * i;
  const bool public_shape = is_public_shape(header);

  std::array<std::vector<std::uint8_t>, kRunRowCount> raw;
  for (std::size_t index = 0; index < raw.size(); ++index) {
    raw[index] = read_interval(descriptor.rows[index].path,
                               descriptor.rows[index].offset,
                               descriptor.rows[index].length,
                               descriptor.rows[index].expect.key.c_str());
    validate_payload(descriptor.rows[index], raw[index]);
  }
  const std::vector<std::uint16_t> converted =
      read_converted(converted_path, middle * group_k);
  const Inputs inputs = read_inputs(inputs_path, header);
  const std::vector<std::uint32_t> hc_fn =
      widened_fp32(descriptor.rows[kHcFn], raw[kHcFn]);
  const std::vector<std::uint32_t> hc_scale =
      widened_fp32(descriptor.rows[kHcScale], raw[kHcScale]);
  const std::vector<std::uint32_t> hc_base =
      widened_fp32(descriptor.rows[kHcBase], raw[kHcBase]);

  const attn::Ratio1KvParams kv_params{
      halves(raw[kCompressorWkv]), halves(raw[kCompressorNorm]),
      halves(raw[kIndexWk]), halves(raw[kIndexKNorm])};
  const attn::Ratio1AttentionParams attention_params{
      {quant::Fp8Matrix{r, d, bytes(raw[kWqaWeight]), bytes(raw[kWqaScale])},
       quant::Fp8Matrix{q_count, r, bytes(raw[kWqbWeight]),
                        bytes(raw[kWqbScale])},
       quant::Fp8Matrix{l, d, bytes(raw[kWkvWeight]), bytes(raw[kWkvScale])},
       halves(raw[kQNorm]), halves(raw[kKvNorm])},
      {quant::Fp8Matrix{index_width, r, bytes(raw[kIndexWqbWeight]),
                        bytes(raw[kIndexWqbScale])},
       halves(raw[kIndexWeightsProj])},
      {core::Bf16GroupedMatrix{g, o, group_k,
                               std::span<const std::uint16_t>(converted)},
       quant::Fp8Matrix{d, middle, bytes(raw[kWobWeight]),
                        bytes(raw[kWobScale])}},
      words(raw[kSink])};
  const core::HcParams hc_params{d, hc_fn, hc_scale, hc_base};
  const attn::Ratio1AttentionSublayerParams params{
      hc_params, halves(raw[kAttnNorm]), {kv_params, attention_params}};

  const std::size_t main_stride = l / 2;
  const std::size_t main_scale_stride = l / 16;
  const std::size_t index_stride = i / 2;
  const std::size_t index_scale_stride = i / 32;
  const std::size_t capacity_rows = header.steps;
  const std::size_t swa_capacity_rows =
      std::min<std::size_t>(header.steps, kWindow - 1);
  const std::size_t max_selected = std::min<std::size_t>(kTopk, header.steps);
  const std::size_t max_blocks =
      std::min<std::size_t>(kTopkBlocks,
                            div_ceil(header.steps, kBlockSize));

  std::vector<std::uint8_t> state_main(capacity_rows * main_stride + kPad,
                                       kFill8);
  std::vector<std::uint8_t> state_main_scales(
      capacity_rows * main_scale_stride + kPad, kFill8);
  std::vector<std::uint8_t> state_index(capacity_rows * index_stride + kPad,
                                        kFill8);
  std::vector<std::uint8_t> state_index_scales(
      capacity_rows * index_scale_stride + kPad, kFill8);
  std::vector<std::uint16_t> state_swa(swa_capacity_rows * l + kPad, kFill16);
  attn::Ratio1AttentionRuntimeState state{};
  state.next_position = 0;
  state.compressed = {
      {state_main.data(), capacity_rows * main_stride},
      {state_main_scales.data(), capacity_rows * main_scale_stride},
      {state_index.data(), capacity_rows * index_stride},
      {state_index_scales.data(), capacity_rows * index_scale_stride}};
  state.swa_bf16 = {state_swa.data(), swa_capacity_rows * l};

  std::vector<std::uint16_t> out_residual(kH * d + kPad, kFill16);
  std::vector<std::uint16_t> out_current(l + kPad, kFill16);
  std::vector<std::int32_t> out_selected(max_selected + kPad, kFillI32);
  std::vector<std::int32_t> out_blocks(max_blocks + kPad, kFillI32);
  std::vector<std::uint16_t> staged_hidden(d + kPad, kFill16);
  std::vector<std::uint16_t> staged_current(l + kPad, kFill16);
  std::vector<std::int32_t> staged_selected(max_selected + kPad, kFillI32);
  std::vector<std::int32_t> staged_blocks(max_blocks + kPad, kFillI32);
  std::vector<std::uint32_t> pre_collapsed(d + kPad, kFill32);
  std::vector<std::uint32_t> norm_normalized(d + kPad, kFill32);
  std::vector<std::uint32_t> norm_weighted(d + kPad, kFill32);
  std::vector<std::uint32_t> post_expanded(kH * d + kPad, kFill32);
  std::vector<std::uint32_t> post_mixed(kH * d + kPad, kFill32);
  std::vector<std::uint32_t> post_merged(kH * d + kPad, kFill32);
  std::vector<std::uint16_t> collapsed_work(d + kPad, kFill16);
  std::vector<std::uint16_t> normalized_work(d + kPad, kFill16);
  std::vector<std::uint16_t> trace_collapsed(d + kPad, kFill16);
  std::vector<std::uint16_t> trace_normalized(d + kPad, kFill16);
  std::vector<std::uint16_t> trace_hidden(d + kPad, kFill16);

  kv_fixture::Arena kv_arena(l, i);
  const fixture::Shape attention_shape{d, r, a, l, g, o, h, i};
  fixture::Inputs seed(attention_shape, 0);

  std::string response(kVersion);
  response += " response op=run layer=";
  response += std::to_string(kLayer);
  response += " d=";
  response += std::to_string(d);
  response += " r=";
  response += std::to_string(r);
  response += " a=";
  response += std::to_string(a);
  response += " l=";
  response += std::to_string(l);
  response += " g=";
  response += std::to_string(g);
  response += " o=";
  response += std::to_string(o);
  response += " h=";
  response += std::to_string(h);
  response += " i=";
  response += std::to_string(i);
  response += " steps=";
  response += std::to_string(header.steps);
  response += " trace=";
  response += trace_requested ? "1" : "0";
  response += '\n';

  for (std::size_t step = 0; step < header.steps; ++step) {
    const std::uint32_t position = static_cast<std::uint32_t>(step);
    const std::size_t rows_before = step;
    const std::size_t next_rows = step + 1;
    const std::size_t local_before = std::min<std::size_t>(step, kWindow - 1);
    const std::size_t local_after =
        std::min<std::size_t>(next_rows, kWindow - 1);
    const std::size_t selected_rows = std::min<std::size_t>(kTopk, next_rows);
    const std::size_t block_limit =
        std::min<std::size_t>(kTopkBlocks, div_ceil(next_rows, kBlockSize));

    const std::span<const std::uint16_t> residual(
        inputs.residual.data() + step * kH * d, kH * d);
    const std::span<const std::uint32_t> incoming_pre(
        inputs.incoming_pre.data() + step * kH, kH);
    const std::vector<std::uint16_t> residual_snapshot(residual.begin(),
                                                       residual.end());
    const std::vector<std::uint32_t> incoming_snapshot(incoming_pre.begin(),
                                                       incoming_pre.end());

    const std::vector<std::uint8_t> before_main(
        state_main.begin(),
        state_main.begin() + static_cast<std::ptrdiff_t>(rows_before *
                                                         main_stride));
    const std::vector<std::uint8_t> before_main_scales(
        state_main_scales.begin(),
        state_main_scales.begin() +
            static_cast<std::ptrdiff_t>(rows_before * main_scale_stride));
    const std::vector<std::uint8_t> before_index(
        state_index.begin(),
        state_index.begin() + static_cast<std::ptrdiff_t>(rows_before *
                                                          index_stride));
    const std::vector<std::uint8_t> before_index_scales(
        state_index_scales.begin(),
        state_index_scales.begin() +
            static_cast<std::ptrdiff_t>(rows_before * index_scale_stride));
    const std::vector<std::uint16_t> before_swa(
        state_swa.begin(),
        state_swa.begin() + static_cast<std::ptrdiff_t>(local_before * l));

    const std::array<const void*, 5> state_pointers = {
        state.compressed.main_packed.data(), state.compressed.main_scales.data(),
        state.compressed.index_packed.data(), state.compressed.index_scales.data(),
        state.swa_bf16.data()};
    const std::array<std::size_t, 5> state_sizes = {
        state.compressed.main_packed.size(), state.compressed.main_scales.size(),
        state.compressed.index_packed.size(), state.compressed.index_scales.size(),
        state.swa_bf16.size()};

    seed.position = position;
    seed.geo = fixture::make_geometry(attention_shape, position);
    fixture::Arena arena(seed);

    for (std::vector<std::uint32_t>* field :
         {&pre_collapsed, &norm_normalized, &norm_weighted, &post_expanded,
          &post_mixed, &post_merged})
      std::fill(field->begin(), field->end(), kFill32);
    for (std::vector<std::uint16_t>* field :
         {&collapsed_work, &normalized_work, &trace_collapsed,
          &trace_normalized, &trace_hidden})
      std::fill(field->begin(), field->end(), kFill16);

    const attn::Ratio1AttentionSublayerWorkspace work{
        {prefix(pre_collapsed, d)},
        {prefix(norm_normalized, d), prefix(norm_weighted, d)},
        {prefix(post_expanded, kH * d), prefix(post_mixed, kH * d),
         prefix(post_merged, kH * d)},
        prefix(collapsed_work, d),
        prefix(normalized_work, d),
        {kv_arena.workspace_exact(), arena.workspace_exact(),
         kv_arena.rows_exact(),
         {prefix(staged_hidden, d), prefix(staged_current, l),
          prefix(staged_selected, selected_rows),
          prefix(staged_blocks, block_limit)}}};
    const attn::Ratio1AttentionSublayerBuffers out{
        prefix(out_residual, kH * d), prefix(out_current, l),
        prefix(out_selected, selected_rows), prefix(out_blocks, block_limit)};
    detail::Ratio1AttentionSublayerTrace trace_value{
        prefix(trace_collapsed, d), prefix(trace_normalized, d),
        prefix(trace_hidden, d)};

    attn::Ratio1AttentionSublayerResult result{};
    const support::Outcome outcome = checked(
        [&] {
          if (public_shape && !trace_requested) {
            result = attn::ratio1_attention_sublayer_step(
                residual, incoming_pre, position, state, params, work, out);
          } else if (trace_requested) {
            result = detail::trace_ratio1_attention_sublayer_step(
                residual, incoming_pre, position, state, params, work, out,
                trace_value,
                public_shape ? detail::kRatio1AttentionModelShape
                             : detail::Ratio1AttentionShape{d, r, a, l, g, o,
                                                            h, i},
                kDefaultBudget);
          } else {
            result = detail::evaluate_ratio1_attention_sublayer_step(
                residual, incoming_pre, position, state, params, work, out,
                nullptr, detail::Ratio1AttentionShape{d, r, a, l, g, o, h, i},
                kDefaultBudget);
          }
        });
    if (outcome.kind != support::Outcome::ok)
      fail("executor", "ratio-1 attention sublayer: " + outcome.message);

    if (std::vector<std::uint16_t>(residual.begin(), residual.end()) !=
        residual_snapshot)
      fail("executor", "sublayer changed the input residual");
    if (std::vector<std::uint32_t>(incoming_pre.begin(), incoming_pre.end()) !=
        incoming_snapshot)
      fail("executor", "sublayer changed the input pre");
    if (inputs.residual.size() != header.steps * kH * d ||
        inputs.incoming_pre.size() != header.steps * kH)
      fail("executor", "sublayer changed the input stream");

    const std::array<const void*, 5> after_pointers = {
        state.compressed.main_packed.data(), state.compressed.main_scales.data(),
        state.compressed.index_packed.data(), state.compressed.index_scales.data(),
        state.swa_bf16.data()};
    const std::array<std::size_t, 5> after_sizes = {
        state.compressed.main_packed.size(), state.compressed.main_scales.size(),
        state.compressed.index_packed.size(), state.compressed.index_scales.size(),
        state.swa_bf16.size()};
    if (state_pointers != after_pointers || state_sizes != after_sizes)
      fail("executor", "sublayer replaced a state span descriptor");
    if (state.next_position != position + 1u)
      fail("executor", "sublayer did not advance next_position");
    if (state.compressed.main_packed.size() < next_rows * main_stride ||
        state.compressed.main_scales.size() < next_rows * main_scale_stride ||
        state.compressed.index_packed.size() < next_rows * index_stride ||
        state.compressed.index_scales.size() < next_rows * index_scale_stride ||
        state.swa_bf16.size() < local_after * l)
      fail("executor", "sublayer state capacity is short of its progress");

    if (!std::equal(before_main.begin(), before_main.end(),
                    state_main.begin()) ||
        !std::equal(before_main_scales.begin(), before_main_scales.end(),
                    state_main_scales.begin()) ||
        !std::equal(before_index.begin(), before_index.end(),
                    state_index.begin()) ||
        !std::equal(before_index_scales.begin(), before_index_scales.end(),
                    state_index_scales.begin()))
      fail("executor", "sublayer changed a committed dual prefix");

    std::vector<std::uint16_t> expected_swa;
    expected_swa.reserve(before_swa.size() + l);
    expected_swa.insert(expected_swa.end(), before_swa.begin(),
                        before_swa.end());
    expected_swa.insert(expected_swa.end(), result.current_kv_bf16.begin(),
                        result.current_kv_bf16.end());
    if (expected_swa.size() > local_after * l)
      expected_swa.erase(
          expected_swa.begin(),
          expected_swa.begin() +
              static_cast<std::ptrdiff_t>(expected_swa.size() - local_after * l));
    if (expected_swa.size() != local_after * l ||
        !std::equal(expected_swa.begin(), expected_swa.end(),
                    state_swa.begin()))
      fail("executor", "sublayer did not roll the local window correctly");

    if (result.current_kv_bf16.data() != out.current_kv_bf16.data() ||
        result.current_kv_bf16.size() != out.current_kv_bf16.size() ||
        result.selection.selected.data() != out.selected.data() ||
        result.selection.selected.size() != out.selected.size() ||
        result.selection.pool.blocks.data() != out.candidate_blocks.data() ||
        result.selection.pool.blocks.size() != out.candidate_blocks.size())
      fail("executor", "sublayer descriptors do not borrow the formal output");
    if (result.selection.pool.position != position ||
        result.selection.pool.visible_rows != next_rows)
      fail("executor", "sublayer published the wrong pool metadata");
    for (const std::uint16_t bits : result.current_kv_bf16)
      if (!finite_bf16(bits))
        fail("executor", "successful current KV is not finite");
    for (const std::uint32_t bits : result.next_pre_bits)
      if (!finite_bf32(bits))
        fail("executor", "successful next pre is not finite");
    for (std::size_t index = 0; index < kH * d; ++index)
      if (nan_bf16(out_residual[index]))
        fail("executor", "successful residual contains a NaN");

    if (!tail_is(state_main, next_rows * main_stride, kFill8) ||
        !tail_is(state_main_scales, next_rows * main_scale_stride, kFill8) ||
        !tail_is(state_index, next_rows * index_stride, kFill8) ||
        !tail_is(state_index_scales, next_rows * index_scale_stride, kFill8) ||
        !tail_is(state_swa, local_after * l, kFill16))
      fail("executor", "sublayer wrote an unused state tail");
    if (!tail_is(out_residual, kH * d, kFill16) ||
        !tail_is(out_current, l, kFill16) ||
        !tail_is(out_selected, selected_rows, kFillI32) ||
        !tail_is(out_blocks, block_limit, kFillI32))
      fail("executor", "sublayer wrote an unused formal output tail");
    if (!tail_is(staged_hidden, d, kFill16) ||
        !tail_is(staged_current, l, kFill16) ||
        !tail_is(staged_selected, selected_rows, kFillI32) ||
        !tail_is(staged_blocks, block_limit, kFillI32))
      fail("executor", "sublayer wrote an unused staged tail");
    if (!tail_is(pre_collapsed, d, kFill32) ||
        !tail_is(norm_normalized, d, kFill32) ||
        !tail_is(norm_weighted, d, kFill32) ||
        !tail_is(post_expanded, kH * d, kFill32) ||
        !tail_is(post_mixed, kH * d, kFill32) ||
        !tail_is(post_merged, kH * d, kFill32) ||
        !tail_is(collapsed_work, d, kFill16) ||
        !tail_is(normalized_work, d, kFill16))
      fail("executor", "sublayer wrote an unused workspace tail");
    if (!tail_is(trace_collapsed, d, kFill16) ||
        !tail_is(trace_normalized, d, kFill16) ||
        !tail_is(trace_hidden, d, kFill16))
      fail("executor", "sublayer wrote an unused observation tail");
    if (!trace_requested &&
        !(std::all_of(trace_collapsed.begin(), trace_collapsed.end(),
                      [](std::uint16_t value) { return value == kFill16; }) &&
          std::all_of(trace_normalized.begin(), trace_normalized.end(),
                      [](std::uint16_t value) { return value == kFill16; }) &&
          std::all_of(trace_hidden.begin(), trace_hidden.end(),
                      [](std::uint16_t value) { return value == kFill16; })))
      fail("executor", "ordinary sublayer wrote observations");
    if (!kv_arena.tails_intact())
      fail("executor", "sublayer wrote a KV workspace or row tail");
    if (!arena.tails_intact())
      fail("executor", "sublayer wrote an attention workspace or output tail");

    std::string line(kVersion);
    line += " step ";
    line += std::to_string(step);
    line += " ; next=";
    line += std::to_string(state.next_position);
    line += " ; pool_position=";
    line += std::to_string(result.selection.pool.position);
    line += " ; pool_visible=";
    line += std::to_string(result.selection.pool.visible_rows);
    emit(line, "main_packed",
         std::span<const std::uint8_t>(state.compressed.main_packed.data(),
                                       next_rows * main_stride),
         1);
    emit(line, "main_scales",
         std::span<const std::uint8_t>(state.compressed.main_scales.data(),
                                       next_rows * main_scale_stride),
         1);
    emit(line, "index_packed",
         std::span<const std::uint8_t>(state.compressed.index_packed.data(),
                                       next_rows * index_stride),
         1);
    emit(line, "index_scales",
         std::span<const std::uint8_t>(state.compressed.index_scales.data(),
                                       next_rows * index_scale_stride),
         1);
    emit(line, "swa_bf16",
         std::span<const std::uint16_t>(state.swa_bf16.data(), local_after * l),
         2);
    emit(line, "residual_bf16",
         std::span<const std::uint16_t>(out.residual_bf16.data(), kH * d), 2);
    emit(line, "next_pre_bits",
         std::span<const std::uint32_t>(result.next_pre_bits.data(),
                                        result.next_pre_bits.size()),
         4);
    emit(line, "current_kv_bf16", result.current_kv_bf16, 2);
    emit(line, "selected", result.selection.selected, 4);
    emit(line, "candidate_blocks", result.selection.pool.blocks, 4);
    if (trace_requested) {
      emit(line, "collapsed_bf16",
           std::span<const std::uint16_t>(trace_collapsed.data(), d), 2);
      emit(line, "normalized_bf16",
           std::span<const std::uint16_t>(trace_normalized.data(), d), 2);
      emit(line, "attention_hidden_bf16",
           std::span<const std::uint16_t>(trace_hidden.data(), d), 2);
    }
    response += line;
    response += '\n';
  }

  for (std::size_t index = 0; index < raw.size(); ++index) {
    if (read_interval(descriptor.rows[index].path,
                      descriptor.rows[index].offset,
                      descriptor.rows[index].length,
                      descriptor.rows[index].expect.key.c_str()) != raw[index])
      fail("io", "a read-only tensor changed during the run");
  }
  if (read_converted(converted_path, middle * group_k) != converted)
    fail("io", "the converted wo_a changed during the run");
  const Inputs fresh_inputs = read_inputs(inputs_path, header);
  if (fresh_inputs.raw != inputs.raw)
    fail("io", "the inputs file changed during the run");
  if (fresh_inputs.residual != inputs.residual ||
      fresh_inputs.incoming_pre != inputs.incoming_pre)
    fail("io", "the decoded input stream changed during the run");
  if (widened_fp32(descriptor.rows[kHcFn], raw[kHcFn]) != hc_fn ||
      widened_fp32(descriptor.rows[kHcScale], raw[kHcScale]) != hc_scale ||
      widened_fp32(descriptor.rows[kHcBase], raw[kHcBase]) != hc_base)
    fail("io", "a widened mHC parameter changed during the run");
  return response;
}

}  // namespace

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  const unsigned initial = _mm_getcsr();
  if (argc < 2) fail("protocol", "missing operation");
  const std::string op(argv[1]);
  std::string descriptor_path;
  std::string inputs_path;
  std::string converted_path;
  std::string trace_text;
  for (int index = 2; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option == "--descriptor") {
      if (index + 1 >= argc || !descriptor_path.empty())
        fail("protocol", "invalid --descriptor");
      descriptor_path = argv[++index];
    } else if (option == "--inputs") {
      if (index + 1 >= argc || !inputs_path.empty())
        fail("protocol", "invalid --inputs");
      inputs_path = argv[++index];
    } else if (option == "--converted-wo-a") {
      if (index + 1 >= argc || !converted_path.empty())
        fail("protocol", "invalid --converted-wo-a");
      converted_path = argv[++index];
    } else if (option == "--trace") {
      if (index + 1 >= argc || !trace_text.empty())
        fail("protocol", "invalid --trace");
      trace_text = argv[++index];
    } else {
      fail("protocol", "unknown command-line argument");
    }
  }
  if (descriptor_path.empty()) fail("protocol", "missing --descriptor");
  std::string output;
  try {
    const Descriptor descriptor = parse_descriptor(descriptor_path);
    if (op == "convert-woa") {
      if (descriptor.header.op != "convert-woa" || !inputs_path.empty() ||
          !converted_path.empty() || !trace_text.empty())
        fail("protocol", "convert-woa argument or descriptor mismatch");
      output = convert_woa(descriptor);
      output += '\n';
    } else if (op == "run") {
      if (descriptor.header.op != "run" || inputs_path.empty() ||
          converted_path.empty() || trace_text.empty())
        fail("protocol", "run requires --inputs, --converted-wo-a and --trace");
      if (trace_text != "0" && trace_text != "1")
        fail("protocol", "--trace must be 0 or 1");
      output = run(descriptor, inputs_path, converted_path,
                   trace_text == "1");
    } else {
      fail("protocol", "operation must be convert-woa or run");
    }
  } catch (const std::exception& error) {
    fail("executor", std::string("unexpected failure: ") + error.what());
  }
  if (_mm_getcsr() != initial) fail("environment", "process changed MXCSR");
  std::cout << output;
  std::cout.flush();
  if (!std::cout) fail("io", "response stdout write/flush failed");
  return 0;
}
