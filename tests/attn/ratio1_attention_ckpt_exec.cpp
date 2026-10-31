// P0058 test-only layer.20 checkpoint executor for ratio-1 Full attention.
// One request per process: every step independently produces its own formal
// ratio-1 KV row, appends both formal row encodings, and then invokes the
// production attention entry over the resulting N=p+1 histories.

#include "../core/ckpt_exec_support.h"

#include "df/attn/ratio1_attention.h"
#include "df/attn/ratio1_kv.h"
#include "df/quant/dequant.h"
#include "ratio1_attention_detail.h"
#include "ratio1_attention_production_fixture.h"
#include "ratio1_kv_detail.h"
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

constexpr std::string_view kProgram = "ratio1_attention_ckpt_exec";
constexpr std::string_view kVersion = "ratio1-attention-ckpt-v1";
constexpr std::string_view kInputMagic = "P58INP01";
constexpr std::size_t kLayer = 20;
constexpr std::size_t kGroup = 32;
constexpr std::size_t kWindow = attn::kRatio1AttentionWindow;
constexpr std::size_t kTopk = attn::kRatio1AttentionTopk;
constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
constexpr std::size_t kTopkBlocks = attn::kCandidateTopkBlocks;
constexpr std::size_t kMinSteps = 1;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxDescriptorBytes = std::size_t{1} << 20;
constexpr std::size_t kMaxInputBytes = std::size_t{1} << 22;
constexpr std::uint64_t kFnvOffset = 14695981039346656037ull;
constexpr std::uint64_t kFnvPrime = 1099511628211ull;

constexpr std::array<std::string_view, 20> kRunKeys = {
    "wqa_weight", "wqa_scale", "wqb_weight", "wqb_scale", "wkv_weight",
    "wkv_scale", "woa_weight", "woa_scale", "wob_weight", "wob_scale",
    "qnorm_weight", "kvnorm_weight", "sink", "indexer_wqb_weight",
    "indexer_wqb_scale", "indexer_weights_proj", "indexer_wk",
    "indexer_k_norm", "compressor_wkv", "compressor_norm"};

constexpr std::array<std::string_view, 20> kRunDtypes = {
    "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0",
    "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0", "bf16", "bf16",
    "f32", "f8e4m3", "f8e8m0", "bf16", "bf16", "bf16",
    "bf16", "bf16"};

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

struct Header {
  std::string op;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0, h = 0, i = 0;
  std::size_t steps = 0;
  bool trace = false;
};

struct RowExpect {
  std::string_view key;
  std::string_view dtype;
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
};

bool is_public_shape(const Header& h) {
  return h.d == attn::kRatio1AttentionDim &&
         h.r == attn::kRatio1AttentionQRank &&
         h.a == attn::kRatio1AttentionHeads &&
         h.l == attn::kRatio1AttentionHeadDim &&
         h.g == attn::kRatio1AttentionGroups &&
         h.o == attn::kRatio1AttentionORank &&
         h.h == attn::kRatio1AttentionIndexHeads &&
         h.i == attn::kRatio1AttentionIndexHeadDim;
}

bool is_private_shape(const Header& h) {
  return h.d == 32 && h.r == 32 && h.a == 2 && h.g == 2 && h.o == 32 &&
         h.h == 2 && ((h.l == 64 && h.i == 64) ||
                      (h.l == 96 && h.i == 96));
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

std::vector<RowExpect> expected_rows(const Header& h, bool convert) {
  const std::size_t q = h.a * h.l;
  const std::size_t middle = h.g * h.o;
  const std::size_t group_k = q / h.g;
  const std::size_t index_width = h.h * h.i;
  if (convert) {
    return {{kRunKeys[kWoaWeight], kRunDtypes[kWoaWeight],
             {middle, group_k}},
            {kRunKeys[kWoaScale], kRunDtypes[kWoaScale],
             {middle / kGroup, group_k / kGroup}}};
  }
  return {
      {kRunKeys[kWqaWeight], kRunDtypes[kWqaWeight], {h.r, h.d}},
      {kRunKeys[kWqaScale], kRunDtypes[kWqaScale],
       {h.r / kGroup, h.d / kGroup}},
      {kRunKeys[kWqbWeight], kRunDtypes[kWqbWeight], {q, h.r}},
      {kRunKeys[kWqbScale], kRunDtypes[kWqbScale],
       {q / kGroup, h.r / kGroup}},
      {kRunKeys[kWkvWeight], kRunDtypes[kWkvWeight], {h.l, h.d}},
      {kRunKeys[kWkvScale], kRunDtypes[kWkvScale],
       {h.l / kGroup, h.d / kGroup}},
      {kRunKeys[kWoaWeight], kRunDtypes[kWoaWeight], {middle, group_k}},
      {kRunKeys[kWoaScale], kRunDtypes[kWoaScale],
       {middle / kGroup, group_k / kGroup}},
      {kRunKeys[kWobWeight], kRunDtypes[kWobWeight], {h.d, middle}},
      {kRunKeys[kWobScale], kRunDtypes[kWobScale],
       {h.d / kGroup, middle / kGroup}},
      {kRunKeys[kQNorm], kRunDtypes[kQNorm], {h.r}},
      {kRunKeys[kKvNorm], kRunDtypes[kKvNorm], {h.l}},
      {kRunKeys[kSink], kRunDtypes[kSink], {h.a}},
      {kRunKeys[kIndexWqbWeight], kRunDtypes[kIndexWqbWeight],
       {index_width, h.r}},
      {kRunKeys[kIndexWqbScale], kRunDtypes[kIndexWqbScale],
       {index_width / kGroup, h.r / kGroup}},
      {kRunKeys[kIndexWeightsProj], kRunDtypes[kIndexWeightsProj],
       {h.h, h.d}},
      {kRunKeys[kIndexWk], kRunDtypes[kIndexWk], {h.i, h.l}},
      {kRunKeys[kIndexKNorm], kRunDtypes[kIndexKNorm], {h.i}},
      {kRunKeys[kCompressorWkv], kRunDtypes[kCompressorWkv], {h.l, h.d}},
      {kRunKeys[kCompressorNorm], kRunDtypes[kCompressorNorm], {h.l}}};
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
    fail("io", std::string(what) + " interval leaves its file");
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
    fail("protocol", "row key order or name mismatch at " +
                         std::string(expect.key));
  if (fields[2] != expect.dtype)
    fail("protocol", "row dtype mismatch at " + std::string(expect.key));
  if (shape_csv(fields[3]) != expect.shape)
    fail("protocol", "row shape mismatch at " + std::string(expect.key));
  row.expect = expect;
  row.path = path_from_hex(fields[4]);
  row.offset = size_number(fields[5], "offset");
  row.length = size_number(fields[6], "length");
  const std::size_t wanted = checked_size(
      product(expect.shape, element_bytes(expect.dtype), expect.key.data()),
      "row length");
  if (row.length != wanted)
    fail("protocol", "row byte length mismatch at " + std::string(expect.key));
  if (row.offset > std::numeric_limits<std::size_t>::max() - row.length)
    fail("protocol", "row interval overflows size_t");
  if (row.offset % element_bytes(expect.dtype) != 0)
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
  if (!convert) {
    if (lines.size() != 1 + expected.size())
      fail("protocol", "run descriptor must be head plus 20 rows");
  } else if (lines.size() != 1 + expected.size() + 1) {
    fail("protocol", "convert descriptor must be head, two rows and output");
  }
  descriptor.rows.resize(expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    const auto fields = support::split(lines[index + 1]);
    if (fields.empty() || fields[0] != "row")
      fail("protocol", "expected a row line");
    parse_row(descriptor.rows[index], fields, expected[index]);
  }
  if (convert) {
    const auto output = support::split(lines.back());
    if (output.size() != 2 || output[0] != "output")
      fail("protocol", "convert descriptor must end with one output line");
    descriptor.output = path_from_hex(output[1]);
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
        fail("protocol", std::string(row.expect.key) + " is not finite BF16");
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
        fail("protocol", std::string(row.expect.key) + " is not finite F32");
    }
    return;
  }
  if (dtype == "f8e4m3") {
    for (const std::uint8_t code : data)
      if (code == 0x7F || code == 0xFF)
        fail("protocol", std::string(row.expect.key) + " contains an E4M3 NaN");
    return;
  }
  for (const std::uint8_t code : data)
    if (code == 0xFF)
      fail("protocol", std::string(row.expect.key) + " contains an E8M0 NaN");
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

struct Inputs {
  std::vector<std::uint8_t> raw;
  std::vector<std::uint16_t> tokens;
};

Inputs read_inputs(const std::string& path, const Header& header) {
  Inputs inputs;
  inputs.raw = read_file(path, kMaxInputBytes, "inputs");
  if (inputs.raw.size() < 16) fail("protocol", "inputs file is too short");
  if (std::memcmp(inputs.raw.data(), kInputMagic.data(), kInputMagic.size()) !=
      0)
    fail("protocol", "inputs magic is not P58INP01");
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
  const std::uint64_t wanted =
      16 + static_cast<std::uint64_t>(steps) * header.d * 2;
  if (wanted != inputs.raw.size())
    fail("protocol", "inputs byte length does not match steps and D");
  inputs.tokens.resize(static_cast<std::size_t>(steps) * header.d);
  for (std::size_t index = 0; index < inputs.tokens.size(); ++index) {
    const std::size_t at = 16 + index * 2;
    const auto bits = static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(inputs.raw[at]) |
        (static_cast<std::uint16_t>(inputs.raw[at + 1]) << 8));
    if (!finite_bf16(bits)) fail("protocol", "input token is not finite BF16");
    inputs.tokens[index] = bits;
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

std::uint64_t fnv_bytes(std::uint64_t hash, const void* data,
                        std::size_t size) {
  const auto* values = static_cast<const std::uint8_t*>(data);
  for (std::size_t index = 0; index < size; ++index) {
    hash ^= values[index];
    hash *= kFnvPrime;
  }
  return hash;
}

std::uint64_t fnv_swa(const std::vector<std::uint16_t>& values) {
  std::uint64_t hash = kFnvOffset;
  for (const std::uint16_t value : values) {
    hash ^= static_cast<std::uint8_t>(value & 0xFFu);
    hash *= kFnvPrime;
    hash ^= static_cast<std::uint8_t>(value >> 8);
    hash *= kFnvPrime;
  }
  return hash;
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
                               descriptor.rows[index].expect.key.data());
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
                               descriptor.rows[index].expect.key.data());
    validate_payload(descriptor.rows[index], raw[index]);
  }
  const std::vector<std::uint16_t> converted =
      read_converted(converted_path, middle * group_k);
  const Inputs inputs = read_inputs(inputs_path, header);

  const attn::Ratio1KvParams kv_params{
      halves(raw[kCompressorWkv]), halves(raw[kCompressorNorm]),
      halves(raw[kIndexWk]), halves(raw[kIndexKNorm])};
  const attn::Ratio1AttentionParams params{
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

  fixture::Shape attention_shape{d, r, a, l, g, o, h, i};
  fixture::Inputs seed(attention_shape, 0);
  seed = fixture::Inputs();
  seed.shape = attention_shape;

  std::vector<std::uint8_t> history_main_packed;
  std::vector<std::uint8_t> history_main_scales;
  std::vector<std::uint8_t> history_index_packed;
  std::vector<std::uint8_t> history_index_scales;
  std::vector<std::uint16_t> local_history;
  history_main_packed.reserve(header.steps * (l / 2));
  history_main_scales.reserve(header.steps * (l / 16));
  history_index_packed.reserve(header.steps * (i / 2));
  history_index_scales.reserve(header.steps * (i / 32));
  local_history.reserve((kWindow - 1) * l);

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
    const std::span<const std::uint16_t> x(
        inputs.tokens.data() + step * d, d);
    const std::vector<std::uint16_t> x_snapshot(x.begin(), x.end());

    kv_fixture::Arena kv(l, i);
    attn::Ratio1KvRows kv_rows = kv.rows_exact();
    attn::Ratio1KvWorkspace kv_work = kv.workspace_exact();
    attn::Ratio1KvResult kv_result{};
    const support::Outcome kv_outcome = checked(
        [&] {
          if (public_shape) {
            kv_result = attn::ratio1_kv(x, position, kv_params, kv_work,
                                        kv_rows);
          } else {
            kv_result = detail::evaluate_ratio1_kv(
                x, position, kv_params, kv_work, kv_rows, nullptr,
                {d, l, i});
          }
        });
    if (kv_outcome.kind != support::Outcome::ok)
      fail("executor", "ratio-1 KV: " + kv_outcome.message);
    if (kv_result.position != position)
      fail("executor", "ratio-1 KV returned the wrong position");
    if (kv_result.main_packed.data() != kv_rows.main_packed.data() ||
        kv_result.main_packed.size() != l / 2 ||
        kv_result.main_scales.data() != kv_rows.main_scales.data() ||
        kv_result.main_scales.size() != l / 16 ||
        kv_result.index_packed.data() != kv_rows.index_packed.data() ||
        kv_result.index_packed.size() != i / 2 ||
        kv_result.index_scales.data() != kv_rows.index_scales.data() ||
        kv_result.index_scales.size() != i / 32)
      fail("executor", "ratio-1 KV descriptors do not borrow their output");
    if (!kv.tails_intact())
      fail("executor", "ratio-1 KV wrote a workspace or output tail");

    history_main_packed.insert(history_main_packed.end(),
                               kv_result.main_packed.begin(),
                               kv_result.main_packed.end());
    history_main_scales.insert(history_main_scales.end(),
                               kv_result.main_scales.begin(),
                               kv_result.main_scales.end());
    history_index_packed.insert(history_index_packed.end(),
                                kv_result.index_packed.begin(),
                                kv_result.index_packed.end());
    history_index_scales.insert(history_index_scales.end(),
                                kv_result.index_scales.begin(),
                                kv_result.index_scales.end());
    const std::size_t rows = step + 1;
    if (history_main_packed.size() != rows * (l / 2) ||
        history_main_scales.size() != rows * (l / 16) ||
        history_index_packed.size() != rows * (i / 2) ||
        history_index_scales.size() != rows * (i / 32))
      fail("executor", "formal row history size does not match N=p+1");

    seed.position = position;
    seed.geo = fixture::make_geometry(attention_shape, position);
    fixture::Arena arena(seed);
    const fixture::Geometry& geo = arena.geo;
    if (geo.rows != rows ||
        geo.source_rows != std::min<std::size_t>(step, kWindow - 1) + 1 ||
        geo.selected_rows != std::min(kTopk, rows) ||
        geo.block_count != rows / kBlockSize + (rows % kBlockSize != 0) ||
        geo.block_limit != std::min(kTopkBlocks, geo.block_count))
      fail("executor", "attention geometry does not match the protocol");

    if (local_history.size() !=
        std::min<std::size_t>(step, kWindow - 1) * l)
      fail("executor", "local history size does not match the position");
    if (history_main_packed.size() != rows * (l / 2) ||
        history_main_scales.size() != rows * (l / 16) ||
        history_index_packed.size() != rows * (i / 2) ||
        history_index_scales.size() != rows * (i / 32))
      fail("executor", "global history row size does not match N=p+1");

    const attn::Ratio1AttentionHistory history{
        {local_history.data(), local_history.size()},
        {history_main_packed.data(), history_main_packed.size()},
        {history_main_scales.data(), history_main_scales.size()},
        {{history_index_packed.data(), history_index_packed.size()},
         {history_index_scales.data(), history_index_scales.size()}}};

    const std::vector<std::uint16_t> local_snapshot = local_history;
    const std::vector<std::uint8_t> main_packed_snapshot =
        history_main_packed;
    const std::vector<std::uint8_t> main_scales_snapshot =
        history_main_scales;
    const std::vector<std::uint8_t> index_packed_snapshot =
        history_index_packed;
    const std::vector<std::uint8_t> index_scales_snapshot =
        history_index_scales;

    attn::Ratio1AttentionWorkspace work = arena.workspace_exact();
    attn::Ratio1AttentionBuffers out = arena.buffers_exact();
    detail::Ratio1AttentionTrace trace{};
    if (trace_requested)
      trace = arena.trace_exact<detail::Ratio1AttentionTrace>();
    attn::Ratio1AttentionResult result{};
    const support::Outcome attention_outcome = checked(
        [&] {
          if (public_shape) {
            if (trace_requested) {
              result = detail::trace_ratio1_attention(
                  x, position, history, params, work, out, trace);
            } else {
              result = attn::ratio1_attention(x, position, history, params,
                                              work, out);
            }
          } else {
            const detail::Ratio1AttentionShape private_shape{
                d, r, a, l, g, o, h, i};
            if (trace_requested) {
              result = detail::evaluate_ratio1_attention(
                  x, position, history, params, work, out, &trace,
                  private_shape);
            } else {
              result = detail::evaluate_ratio1_attention(
                  x, position, history, params, work, out, nullptr,
                  private_shape);
            }
          }
        });
    if (attention_outcome.kind != support::Outcome::ok)
      fail("executor", "ratio-1 attention: " + attention_outcome.message);
    if (std::vector<std::uint16_t>(x.begin(), x.end()) != x_snapshot)
      fail("executor", "ratio-1 attention changed the input token");
    if (local_history != local_snapshot ||
        history_main_packed != main_packed_snapshot ||
        history_main_scales != main_scales_snapshot ||
        history_index_packed != index_packed_snapshot ||
        history_index_scales != index_scales_snapshot)
      fail("executor", "ratio-1 attention changed a history");
    if (result.hidden_bf16.data() != out.hidden_bf16.data() ||
        result.hidden_bf16.size() != d ||
        result.current_kv_bf16.data() != out.current_kv_bf16.data() ||
        result.current_kv_bf16.size() != l ||
        result.selection.selected.data() != out.selected.data() ||
        result.selection.selected.size() != geo.selected_rows ||
        result.selection.pool.blocks.data() != out.candidate_blocks.data() ||
        result.selection.pool.blocks.size() != geo.block_limit)
      fail("executor", "ratio-1 attention descriptors do not borrow outputs");
    if (result.selection.pool.position != position ||
        result.selection.pool.visible_rows != rows)
      fail("executor", "ratio-1 attention published the wrong pool metadata");
    for (const std::uint16_t bits : result.current_kv_bf16)
      if (!finite_bf16(bits))
        fail("executor", "successful current KV is not finite");
    if (!arena.tails_intact())
      fail("executor", "ratio-1 attention wrote an invalid tail");
    if (!trace_requested && !arena.observation_fill())
      fail("executor", "ordinary ratio-1 attention wrote observations");

    std::uint64_t main_hash = fnv_bytes(
        kFnvOffset, history_main_packed.data(), history_main_packed.size());
    main_hash = fnv_bytes(main_hash, history_main_scales.data(),
                          history_main_scales.size());
    std::uint64_t index_hash = fnv_bytes(
        kFnvOffset, history_index_packed.data(), history_index_packed.size());
    index_hash = fnv_bytes(index_hash, history_index_scales.data(),
                            history_index_scales.size());
    const std::uint64_t swa_hash = fnv_swa(local_history);

    std::string line(kVersion);
    line += " step ";
    line += std::to_string(step);
    line += " ; position=";
    line += std::to_string(step);
    line += " ; n=";
    line += std::to_string(geo.source_rows);
    line += " ; rows=";
    line += std::to_string(geo.rows);
    line += " ; selected_rows=";
    line += std::to_string(geo.selected_rows);
    line += " ; blocks=";
    line += std::to_string(geo.block_count);
    line += " ; pool_blocks=";
    line += std::to_string(geo.block_limit);
    line += " ; kv_position=";
    line += std::to_string(kv_result.position);
    line += " ; history_main_fnv=";
    line += hex_fixed(main_hash, 16);
    line += " ; history_index_fnv=";
    line += hex_fixed(index_hash, 16);
    line += " ; history_swa_fnv=";
    line += hex_fixed(swa_hash, 16);
    emit(line, "kv_main_packed", kv_result.main_packed, 1);
    emit(line, "kv_main_scales", kv_result.main_scales, 1);
    emit(line, "kv_index_packed", kv_result.index_packed, 1);
    emit(line, "kv_index_scales", kv_result.index_scales, 1);
    emit(line, "hidden_bf16", result.hidden_bf16, 2);
    emit(line, "current_kv_bf16", result.current_kv_bf16, 2);
    emit(line, "selected", result.selection.selected, 4);
    line += " ; pool_position=";
    line += std::to_string(result.selection.pool.position);
    line += " ; pool_visible=";
    line += std::to_string(result.selection.pool.visible_rows);
    emit(line, "candidate_blocks",
                     result.selection.pool.blocks, 4);
    if (trace_requested) {
      emit(line, "qr_bf16", trace.qr_bf16.first(r), 2);
      emit(line, "rotated_q_bf16",
                       trace.rotated_q_bf16.first(q_count), 2);
      emit(line, "candidates_bf16",
                       trace.candidates_bf16.first(geo.candidate_rows * l), 2);
      emit(line, "indices", trace.indices.first(geo.slots), 4);
      emit(line, "attention_bf16",
                       trace.attention_bf16.first(q_count), 2);
      emit(line, "inverse_bf16", trace.inverse_bf16.first(q_count),
                       2);
    }
    response += line;
    response += '\n';

    local_history.insert(local_history.end(), result.current_kv_bf16.begin(),
                         result.current_kv_bf16.end());
    const std::size_t capacity = (kWindow - 1) * l;
    if (local_history.size() > capacity)
      local_history.erase(
          local_history.begin(),
          local_history.begin() +
              static_cast<std::ptrdiff_t>(local_history.size() - capacity));
  }

  for (std::size_t index = 0; index < raw.size(); ++index) {
    if (read_interval(descriptor.rows[index].path,
                      descriptor.rows[index].offset,
                      descriptor.rows[index].length,
                      descriptor.rows[index].expect.key.data()) != raw[index])
      fail("io", "a read-only tensor changed during the run");
  }
  if (read_converted(converted_path, middle * group_k) != converted)
    fail("io", "the converted wo_a changed during the run");
  if (read_file(inputs_path, kMaxInputBytes, "inputs") != inputs.raw)
    fail("io", "the inputs file changed during the run");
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
