// P0060 test-only checkpoint executor for the layer.20 -> layer.24 -> layer.25
// Reuse handoff. Every step runs the real layer.20 ratio1_kv row production,
// layer.20 ratio1_attention over the full shared prefix, layer.24
// reindex_attention over the unchanged formal pool, adapts that formal
// selection through the public handoff, and runs layer.25 ratio1_reuse_attention
// over the same shared main prefix with its own local SWA. One request per
// process; ordinary full-model calls use the public entries, trace uses the
// same core, and only the accepted small shapes use the private entries.

#include "../core/ckpt_exec_support.h"

#include "df/attn/ratio1_attention.h"
#include "df/attn/ratio1_kv.h"
#include "df/attn/ratio1_reuse_attention.h"
#include "df/attn/ratio1_reuse_attention_handoff.h"
#include "df/attn/ratio1_reuse_selection.h"
#include "df/attn/reindex_attention.h"
#include "df/quant/dequant.h"
#include "ratio1_attention_detail.h"
#include "ratio1_attention_production_fixture.h"
#include "ratio1_kv_detail.h"
#include "ratio1_kv_production_fixture.h"
#include "ratio1_reuse_attention_detail.h"
#include "ratio1_reuse_attention_fixture.h"
#include "reindex_attention_detail.h"
#include "reindex_attention_production_fixture.h"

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
namespace source_test = ratio1_attention_test;
namespace source_kv_test = ratio1_kv_fixture;
namespace consumer_test = reindex_attention_test;
namespace reuse_test = ratio1_reuse_test;

constexpr std::string_view kProgram = "ratio1_reuse_attention_ckpt_exec";
constexpr std::string_view kVersion = "ratio1-reuse-attention-ckpt-v1";
constexpr std::string_view kInputMagic = "P60INP01";
constexpr std::size_t kSourceLayer = 20;
constexpr std::size_t kConsumerLayer = 24;
constexpr std::size_t kReuseLayer = 25;
constexpr std::size_t kGroup = 32;
constexpr std::size_t kSourceWindow = attn::kRatio1AttentionWindow;
constexpr std::size_t kConsumerWindow = attn::kReindexAttentionWindow;
constexpr std::size_t kReuseWindow = attn::kRatio1ReuseAttentionWindow;
constexpr std::size_t kTopk = attn::kRatio1AttentionTopk;
constexpr std::size_t kReuseTopk = attn::kRatio1ReuseAttentionTopk;
constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
constexpr std::size_t kTopkBlocks = attn::kCandidateTopkBlocks;
constexpr std::size_t kMinSteps = 1;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxDescriptorBytes = std::size_t{1} << 20;
constexpr std::size_t kMaxInputBytes = std::size_t{1} << 23;
constexpr std::uint64_t kFnvOffset = 14695981039346656037ull;
constexpr std::uint64_t kFnvPrime = 1099511628211ull;

constexpr std::array<std::string_view, 20> kSourceKeys = {
    "wqa_weight", "wqa_scale", "wqb_weight", "wqb_scale", "wkv_weight",
    "wkv_scale", "woa_weight", "woa_scale", "wob_weight", "wob_scale",
    "qnorm_weight", "kvnorm_weight", "sink", "indexer_wqb_weight",
    "indexer_wqb_scale", "indexer_weights_proj", "indexer_wk",
    "indexer_k_norm", "compressor_wkv", "compressor_norm"};

constexpr std::array<std::string_view, 20> kSourceDtypes = {
    "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0",
    "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0", "bf16", "bf16",
    "f32", "f8e4m3", "f8e8m0", "bf16", "bf16", "bf16",
    "bf16", "bf16"};

constexpr std::array<std::string_view, 16> kConsumerKeys = {
    "c_wqa_weight", "c_wqa_scale", "c_wqb_weight", "c_wqb_scale",
    "c_wkv_weight", "c_wkv_scale", "c_woa_weight", "c_woa_scale",
    "c_wob_weight", "c_wob_scale", "c_qnorm_weight", "c_kvnorm_weight",
    "c_sink", "c_indexer_wqb_weight", "c_indexer_wqb_scale",
    "c_indexer_weights_proj"};

constexpr std::array<std::string_view, 13> kReuseKeys = {
    "r_wqa_weight", "r_wqa_scale", "r_wqb_weight", "r_wqb_scale",
    "r_wkv_weight", "r_wkv_scale", "r_woa_weight", "r_woa_scale",
    "r_wob_weight", "r_wob_scale", "r_qnorm_weight", "r_kvnorm_weight",
    "r_sink"};

enum SourceRow : std::size_t {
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
  kSourceRowCount
};

enum ConsumerRow : std::size_t {
  kCWqaWeight = kSourceRowCount,
  kCWqaScale,
  kCWqbWeight,
  kCWqbScale,
  kCWkvWeight,
  kCWkvScale,
  kCWoaWeight,
  kCWoaScale,
  kCWobWeight,
  kCWobScale,
  kCQNorm,
  kCKvNorm,
  kCSink,
  kCIndexWqbWeight,
  kCIndexWqbScale,
  kCIndexWeightsProj,
  kConsumerRowCount
};

enum ReuseRow : std::size_t {
  kRWqaWeight = kConsumerRowCount,
  kRWqaScale,
  kRWqbWeight,
  kRWqbScale,
  kRWkvWeight,
  kRWkvScale,
  kRWoaWeight,
  kRWoaScale,
  kRWobWeight,
  kRWobScale,
  kRQNorm,
  kRKvNorm,
  kRSink,
  kRunRowCount
};

static_assert(kSourceRowCount == 20);
static_assert(kConsumerRowCount == 36);
static_assert(kRunRowCount == 49);
static_assert(kSourceWindow == kConsumerWindow);
static_assert(kSourceWindow == kReuseWindow);
static_assert(kTopk == attn::kReindexAttentionTopk);
static_assert(kTopk == kReuseTopk);
static_assert(kInputMagic.size() == 8);

[[noreturn]] void fail(std::string_view kind, const std::string& text) {
  support::die(std::string(kProgram), std::string(kind) + ": " + text);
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
  if (_mm_getcsr() != before) fail("environment", "production call changed MXCSR");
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
  std::size_t source = 0, consumer = 0, reuse = 0;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0, h = 0, i = 0;
  std::size_t steps = 0;
  bool trace = false;
};

struct RowExpect {
  std::string key;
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

bool is_conversion(std::string_view op) {
  return op == "convert-source-woa" || op == "convert-consumer-woa" ||
         op == "convert-reuse-woa";
}

bool is_public_shape(const Header& h) {
  return h.d == attn::kReindexAttentionDim &&
         h.r == attn::kReindexAttentionQRank &&
         h.a == attn::kReindexAttentionHeads &&
         h.l == attn::kReindexAttentionHeadDim &&
         h.g == attn::kReindexAttentionGroups &&
         h.o == attn::kReindexAttentionORank &&
         h.h == attn::kReindexAttentionIndexHeads &&
         h.i == attn::kReindexAttentionIndexHeadDim;
}

bool is_private_shape(const Header& h) {
  return h.d == 32 && h.r == 32 && h.a == 2 && h.g == 2 && h.o == 32 &&
         h.h == 2 && ((h.l == 64 && h.i == 64) ||
                      (h.l == 96 && h.i == 96));
}

void validate_header(Header& header) {
  if (header.op != "run" && !is_conversion(header.op))
    fail("protocol", "op is not a frozen reuse checkpoint operation");
  if (header.source != kSourceLayer || header.consumer != kConsumerLayer ||
      header.reuse != kReuseLayer)
    fail("protocol",
         "header source/consumer/reuse differ from layer.20/layer.24/layer.25");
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
  if (is_conversion(header.op)) {
    if (header.trace) fail("protocol", "conversion requires trace=0");
    if (header.steps != 1) fail("protocol", "conversion requires steps=1");
  }
}

std::vector<RowExpect> source_rows(const Header& h) {
  const std::size_t q = h.a * h.l;
  const std::size_t middle = h.g * h.o;
  const std::size_t group_k = q / h.g;
  const std::size_t index_width = h.h * h.i;
  return {
      {std::string(kSourceKeys[kWqaWeight]), kSourceDtypes[kWqaWeight],
       {h.r, h.d}},
      {std::string(kSourceKeys[kWqaScale]), kSourceDtypes[kWqaScale],
       {h.r / kGroup, h.d / kGroup}},
      {std::string(kSourceKeys[kWqbWeight]), kSourceDtypes[kWqbWeight],
       {q, h.r}},
      {std::string(kSourceKeys[kWqbScale]), kSourceDtypes[kWqbScale],
       {q / kGroup, h.r / kGroup}},
      {std::string(kSourceKeys[kWkvWeight]), kSourceDtypes[kWkvWeight],
       {h.l, h.d}},
      {std::string(kSourceKeys[kWkvScale]), kSourceDtypes[kWkvScale],
       {h.l / kGroup, h.d / kGroup}},
      {std::string(kSourceKeys[kWoaWeight]), kSourceDtypes[kWoaWeight],
       {middle, group_k}},
      {std::string(kSourceKeys[kWoaScale]), kSourceDtypes[kWoaScale],
       {middle / kGroup, group_k / kGroup}},
      {std::string(kSourceKeys[kWobWeight]), kSourceDtypes[kWobWeight],
       {h.d, middle}},
      {std::string(kSourceKeys[kWobScale]), kSourceDtypes[kWobScale],
       {h.d / kGroup, middle / kGroup}},
      {std::string(kSourceKeys[kQNorm]), kSourceDtypes[kQNorm], {h.r}},
      {std::string(kSourceKeys[kKvNorm]), kSourceDtypes[kKvNorm], {h.l}},
      {std::string(kSourceKeys[kSink]), kSourceDtypes[kSink], {h.a}},
      {std::string(kSourceKeys[kIndexWqbWeight]),
       kSourceDtypes[kIndexWqbWeight], {index_width, h.r}},
      {std::string(kSourceKeys[kIndexWqbScale]),
       kSourceDtypes[kIndexWqbScale],
       {index_width / kGroup, h.r / kGroup}},
      {std::string(kSourceKeys[kIndexWeightsProj]),
       kSourceDtypes[kIndexWeightsProj], {h.h, h.d}},
      {std::string(kSourceKeys[kIndexWk]), kSourceDtypes[kIndexWk],
       {h.i, h.l}},
      {std::string(kSourceKeys[kIndexKNorm]), kSourceDtypes[kIndexKNorm],
       {h.i}},
      {std::string(kSourceKeys[kCompressorWkv]),
       kSourceDtypes[kCompressorWkv], {h.l, h.d}},
      {std::string(kSourceKeys[kCompressorNorm]),
       kSourceDtypes[kCompressorNorm], {h.l}}};
}

std::vector<RowExpect> consumer_rows(const Header& h) {
  std::vector<RowExpect> rows = source_rows(h);
  rows.resize(kConsumerKeys.size());
  for (std::size_t index = 0; index < rows.size(); ++index)
    rows[index].key = std::string(kConsumerKeys[index]);
  return rows;
}

std::vector<RowExpect> reuse_rows(const Header& h) {
  const std::size_t q = h.a * h.l;
  const std::size_t middle = h.g * h.o;
  const std::size_t group_k = q / h.g;
  return {
      {std::string(kReuseKeys[0]), kSourceDtypes[kWqaWeight], {h.r, h.d}},
      {std::string(kReuseKeys[1]), kSourceDtypes[kWqaScale],
       {h.r / kGroup, h.d / kGroup}},
      {std::string(kReuseKeys[2]), kSourceDtypes[kWqbWeight], {q, h.r}},
      {std::string(kReuseKeys[3]), kSourceDtypes[kWqbScale],
       {q / kGroup, h.r / kGroup}},
      {std::string(kReuseKeys[4]), kSourceDtypes[kWkvWeight], {h.l, h.d}},
      {std::string(kReuseKeys[5]), kSourceDtypes[kWkvScale],
       {h.l / kGroup, h.d / kGroup}},
      {std::string(kReuseKeys[6]), kSourceDtypes[kWoaWeight],
       {middle, group_k}},
      {std::string(kReuseKeys[7]), kSourceDtypes[kWoaScale],
       {middle / kGroup, group_k / kGroup}},
      {std::string(kReuseKeys[8]), kSourceDtypes[kWobWeight],
       {h.d, middle}},
      {std::string(kReuseKeys[9]), kSourceDtypes[kWobScale],
       {h.d / kGroup, middle / kGroup}},
      {std::string(kReuseKeys[10]), kSourceDtypes[kQNorm], {h.r}},
      {std::string(kReuseKeys[11]), kSourceDtypes[kKvNorm], {h.l}},
      {std::string(kReuseKeys[12]), kSourceDtypes[kSink], {h.a}}};
}

std::vector<RowExpect> run_rows(const Header& h) {
  std::vector<RowExpect> rows = source_rows(h);
  const std::vector<RowExpect> consumer = consumer_rows(h);
  const std::vector<RowExpect> reuse = reuse_rows(h);
  rows.insert(rows.end(), consumer.begin(), consumer.end());
  rows.insert(rows.end(), reuse.begin(), reuse.end());
  return rows;
}

std::vector<RowExpect> conversion_rows(const Header& h) {
  if (h.op == "convert-consumer-woa") {
    std::vector<RowExpect> rows = consumer_rows(h);
    return {rows[static_cast<std::size_t>(kCWoaWeight) -
                 static_cast<std::size_t>(kSourceRowCount)],
            rows[static_cast<std::size_t>(kCWoaScale) -
                 static_cast<std::size_t>(kSourceRowCount)]};
  }
  if (h.op == "convert-reuse-woa") {
    std::vector<RowExpect> rows = reuse_rows(h);
    return {rows[static_cast<std::size_t>(kRWoaWeight) -
                 static_cast<std::size_t>(kConsumerRowCount)],
            rows[static_cast<std::size_t>(kRWoaScale) -
                 static_cast<std::size_t>(kConsumerRowCount)]};
  }
  std::vector<RowExpect> rows = source_rows(h);
  return {rows[kWoaWeight], rows[kWoaScale]};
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
    fail("protocol", "row key order or name mismatch at " + expect.key);
  if (fields[2] != expect.dtype)
    fail("protocol", "row dtype mismatch at " + expect.key);
  if (shape_csv(fields[3]) != expect.shape)
    fail("protocol", "row shape mismatch at " + expect.key);
  row.expect = expect;
  row.path = path_from_hex(fields[4]);
  row.offset = size_number(fields[5], "offset");
  row.length = size_number(fields[6], "length");
  const std::size_t wanted = checked_size(
      product(expect.shape, element_bytes(expect.dtype), expect.key.c_str()),
      "row length");
  if (row.length != wanted)
    fail("protocol", "row byte length mismatch at " + expect.key);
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
  if (head.size() != 16 || head[0] != "head" || head[1] != kVersion)
    fail("protocol", "head line has the wrong version or field count");
  constexpr std::array<std::string_view, 14> kHeadFields = {
      "op", "source", "consumer", "reuse", "d", "r", "a", "l", "g", "o",
      "h", "i", "steps", "trace"};
  for (std::size_t index = 0; index < kHeadFields.size(); ++index) {
    const std::string_view field = head[index + 2];
    const std::size_t equal = field.find('=');
    if (equal == std::string_view::npos ||
        field.substr(0, equal) != kHeadFields[index])
      fail("protocol", "head fields are out of the fixed order");
    const std::string_view value = field.substr(equal + 1);
    switch (index) {
      case 0:
        descriptor.header.op = std::string(value);
        break;
      case 1:
        descriptor.header.source = size_number(value, "source");
        break;
      case 2:
        descriptor.header.consumer = size_number(value, "consumer");
        break;
      case 3:
        descriptor.header.reuse = size_number(value, "reuse");
        break;
      case 4:
        descriptor.header.d = size_number(value, "d");
        break;
      case 5:
        descriptor.header.r = size_number(value, "r");
        break;
      case 6:
        descriptor.header.a = size_number(value, "a");
        break;
      case 7:
        descriptor.header.l = size_number(value, "l");
        break;
      case 8:
        descriptor.header.g = size_number(value, "g");
        break;
      case 9:
        descriptor.header.o = size_number(value, "o");
        break;
      case 10:
        descriptor.header.h = size_number(value, "h");
        break;
      case 11:
        descriptor.header.i = size_number(value, "i");
        break;
      case 12:
        descriptor.header.steps = size_number(value, "steps");
        break;
      default:
        if (value == "0") descriptor.header.trace = false;
        else if (value == "1") descriptor.header.trace = true;
        else fail("protocol", "trace must be exactly 0 or 1");
        break;
    }
  }
  validate_header(descriptor.header);

  const bool convert = is_conversion(descriptor.header.op);
  const std::vector<RowExpect> expected =
      convert ? conversion_rows(descriptor.header)
              : run_rows(descriptor.header);
  if (convert) {
    if (lines.size() != expected.size() + 2)
      fail("protocol", "conversion descriptor must be head, two rows, output");
  } else if (lines.size() != expected.size() + 1) {
    fail("protocol", "run descriptor must be head plus 49 rows");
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
      fail("protocol", "conversion descriptor must end with one output line");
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
    fail("protocol", "inputs magic is not P60INP01");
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
      16 + static_cast<std::uint64_t>(steps) * header.d * 3 * 2;
  if (wanted != inputs.raw.size())
    fail("protocol", "inputs byte length does not match steps, D and three roles");
  inputs.tokens.resize(static_cast<std::size_t>(steps) * header.d * 3);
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
                                         std::size_t count,
                                         const char* what) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) fail("io", std::string("cannot open ") + what + " " + path);
  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    ::close(fd);
    fail("io", std::string("cannot stat ") + what + " " + path);
  }
  const std::uint64_t wanted = static_cast<std::uint64_t>(count) * 2;
  if (info.st_size <= 0 ||
      static_cast<std::uint64_t>(info.st_size) != wanted) {
    ::close(fd);
    fail("protocol", std::string(what) + " length does not match the shape");
  }
  std::vector<std::uint16_t> values(count);
  auto* data = reinterpret_cast<std::uint8_t*>(values.data());
  std::size_t done = 0;
  while (done < wanted) {
    const ssize_t got = ::pread(fd, data + done, wanted - done,
                                static_cast<off_t>(done));
    if (got <= 0) {
      ::close(fd);
      fail("io", std::string("cannot read ") + what + " " + path);
    }
    done += static_cast<std::size_t>(got);
  }
  ::close(fd);
  for (const std::uint16_t bits : values)
    if (!finite_bf16(bits))
      fail("protocol", std::string(what) + " is not finite BF16");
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

std::uint64_t fnv_halves(std::uint64_t hash,
                         std::span<const std::uint16_t> values) {
  for (const std::uint16_t value : values) {
    hash ^= static_cast<std::uint8_t>(value & 0xFFu);
    hash *= kFnvPrime;
    hash ^= static_cast<std::uint8_t>(value >> 8);
    hash *= kFnvPrime;
  }
  return hash;
}

std::uint64_t fnv_words(std::span<const std::int32_t> values) {
  std::uint64_t hash = kFnvOffset;
  for (const std::int32_t value : values) {
    const auto bits = static_cast<std::uint32_t>(value);
    for (std::size_t index = 0; index < 4; ++index) {
      hash ^= static_cast<std::uint8_t>((bits >> (8 * index)) & 0xFFu);
      hash *= kFnvPrime;
    }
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
bool all_fill(const std::vector<T>& values, T fill) {
  return std::all_of(values.begin(), values.end(),
                     [fill](T value) { return value == fill; });
}

std::string run(const Descriptor& descriptor, const std::string& inputs_path,
                const std::string& source_converted_path,
                const std::string& consumer_converted_path,
                const std::string& reuse_converted_path,
                bool trace_requested) {
  const Header& header = descriptor.header;
  if (trace_requested != header.trace)
    fail("protocol", "--trace differs from the descriptor head");
  if (descriptor.rows.size() != kRunRowCount)
    fail("protocol", "run descriptor must carry 49 rows");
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
  const std::vector<std::uint16_t> source_converted =
      read_converted(source_converted_path, middle * group_k,
                     "converted source wo_a");
  const std::vector<std::uint16_t> consumer_converted =
      read_converted(consumer_converted_path, middle * group_k,
                     "converted consumer wo_a");
  const std::vector<std::uint16_t> reuse_converted =
      read_converted(reuse_converted_path, middle * group_k,
                     "converted reuse wo_a");
  const Inputs inputs = read_inputs(inputs_path, header);
  const std::vector<std::uint16_t> input_tokens_snapshot = inputs.tokens;

  // Source layer.20 ratio1_kv row production parameters.
  const attn::Ratio1KvParams kv_params{
      halves(raw[kCompressorWkv]), halves(raw[kCompressorNorm]),
      halves(raw[kIndexWk]), halves(raw[kIndexKNorm])};
  const attn::Ratio1AttentionParams source_params{
      {quant::Fp8Matrix{r, d, bytes(raw[kWqaWeight]), bytes(raw[kWqaScale])},
       quant::Fp8Matrix{q_count, r, bytes(raw[kWqbWeight]),
                        bytes(raw[kWqbScale])},
       quant::Fp8Matrix{l, d, bytes(raw[kWkvWeight]), bytes(raw[kWkvScale])},
       halves(raw[kQNorm]), halves(raw[kKvNorm])},
      {quant::Fp8Matrix{index_width, r, bytes(raw[kIndexWqbWeight]),
                        bytes(raw[kIndexWqbScale])},
       halves(raw[kIndexWeightsProj])},
      {core::Bf16GroupedMatrix{g, o, group_k,
                               std::span<const std::uint16_t>(source_converted)},
       quant::Fp8Matrix{d, middle, bytes(raw[kWobWeight]),
                        bytes(raw[kWobScale])}},
      words(raw[kSink])};

  // Consumer layer.24 main-attention parameters; the raw wo_a rows stay raw and
  // the separately converted, independently verified BF16 artifact feeds the
  // grouped output projection.
  const attn::ReindexAttentionParams consumer_params{
      {quant::Fp8Matrix{r, d, bytes(raw[kCWqaWeight]),
                        bytes(raw[kCWqaScale])},
       quant::Fp8Matrix{q_count, r, bytes(raw[kCWqbWeight]),
                        bytes(raw[kCWqbScale])},
       quant::Fp8Matrix{l, d, bytes(raw[kCWkvWeight]),
                        bytes(raw[kCWkvScale])},
       halves(raw[kCQNorm]), halves(raw[kCKvNorm])},
      {quant::Fp8Matrix{index_width, r, bytes(raw[kCIndexWqbWeight]),
                        bytes(raw[kCIndexWqbScale])},
       halves(raw[kCIndexWeightsProj])},
      {core::Bf16GroupedMatrix{
           g, o, group_k, std::span<const std::uint16_t>(consumer_converted)},
       quant::Fp8Matrix{d, middle, bytes(raw[kCWobWeight]),
                        bytes(raw[kCWobScale])}},
      words(raw[kCSink])};

  // Reuse layer.25 parameters: same material roles, independent ratio-1 type,
  // and the layer.25 wo_a converted exactly once.
  const attn::Ratio1ReuseAttentionParams reuse_params{
      {quant::Fp8Matrix{r, d, bytes(raw[kRWqaWeight]),
                        bytes(raw[kRWqaScale])},
       quant::Fp8Matrix{q_count, r, bytes(raw[kRWqbWeight]),
                        bytes(raw[kRWqbScale])},
       quant::Fp8Matrix{l, d, bytes(raw[kRWkvWeight]),
                        bytes(raw[kRWkvScale])},
       halves(raw[kRQNorm]), halves(raw[kRKvNorm])},
      {core::Bf16GroupedMatrix{
           g, o, group_k, std::span<const std::uint16_t>(reuse_converted)},
       quant::Fp8Matrix{d, middle, bytes(raw[kRWobWeight]),
                        bytes(raw[kRWobScale])}},
      words(raw[kRSink])};

  const detail::Ratio1AttentionShape source_shape{d, r, a, l, g, o, h, i};
  const detail::ReindexAttentionShape consumer_shape{d, r, a, l, g, o, h, i};
  const detail::Ratio1ReuseAttentionShape reuse_shape{d, r, a, l, g, o};

  source_test::Shape source_fixture_shape;
  source_fixture_shape.dim = d;
  source_fixture_shape.q_rank = r;
  source_fixture_shape.heads = a;
  source_fixture_shape.head_dim = l;
  source_fixture_shape.groups = g;
  source_fixture_shape.o_rank = o;
  source_fixture_shape.index_heads = h;
  source_fixture_shape.index_head_dim = i;
  consumer_test::Shape consumer_fixture_shape;
  consumer_fixture_shape.dim = d;
  consumer_fixture_shape.q_rank = r;
  consumer_fixture_shape.heads = a;
  consumer_fixture_shape.head_dim = l;
  consumer_fixture_shape.groups = g;
  consumer_fixture_shape.o_rank = o;
  consumer_fixture_shape.index_heads = h;
  consumer_fixture_shape.index_head_dim = i;
  reuse_test::Shape reuse_fixture_shape;
  reuse_fixture_shape.dim = d;
  reuse_fixture_shape.q_rank = r;
  reuse_fixture_shape.heads = a;
  reuse_fixture_shape.head_dim = l;
  reuse_fixture_shape.groups = g;
  reuse_fixture_shape.o_rank = o;

  source_test::Inputs source_seed;
  consumer_test::Inputs consumer_seed;

  std::vector<std::uint8_t> history_main_packed;
  std::vector<std::uint8_t> history_main_scales;
  std::vector<std::uint8_t> history_index_packed;
  std::vector<std::uint8_t> history_index_scales;
  std::vector<std::uint16_t> source_local_history;
  std::vector<std::uint16_t> consumer_local_history;
  std::vector<std::uint16_t> reuse_local_history;
  history_main_packed.reserve(header.steps * (l / 2));
  history_main_scales.reserve(header.steps * (l / 16));
  history_index_packed.reserve(header.steps * (i / 2));
  history_index_scales.reserve(header.steps * (i / 32));
  source_local_history.reserve((kSourceWindow - 1) * l);
  consumer_local_history.reserve((kConsumerWindow - 1) * l);
  reuse_local_history.reserve((kReuseWindow - 1) * l);

  std::string response(kVersion);
  response += " response op=run";
  response += " source=";
  response += std::to_string(header.source);
  response += " consumer=";
  response += std::to_string(header.consumer);
  response += " reuse=";
  response += std::to_string(header.reuse);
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
    const std::size_t rows = step + 1;
    const std::size_t source_local_rows =
        std::min<std::size_t>(step, kSourceWindow - 1);
    const std::size_t consumer_local_rows =
        std::min<std::size_t>(step, kConsumerWindow - 1);
    const std::size_t reuse_local_rows =
        std::min<std::size_t>(step, kReuseWindow - 1);
    const std::size_t reuse_source_rows = reuse_local_rows + 1;
    const std::size_t reuse_selected_rows = std::min(kReuseTopk, rows);
    const std::size_t reuse_slots =
        (position == 0 ? 1 : kReuseWindow) + reuse_selected_rows;
    const std::size_t reuse_candidate_rows =
        reuse_source_rows + reuse_selected_rows;
    const std::size_t reuse_blocks =
        reuse_slots / attn::kAttentionBlock +
        (reuse_slots % attn::kAttentionBlock != 0);

    const std::span<const std::uint16_t> source_x(
        inputs.tokens.data() + step * 3 * d, d);
    const std::span<const std::uint16_t> consumer_x(
        inputs.tokens.data() + step * 3 * d + d, d);
    const std::span<const std::uint16_t> reuse_x(
        inputs.tokens.data() + step * 3 * d + 2 * d, d);
    const std::vector<std::uint16_t> source_x_snapshot(source_x.begin(),
                                                        source_x.end());
    const std::vector<std::uint16_t> consumer_x_snapshot(consumer_x.begin(),
                                                          consumer_x.end());
    const std::vector<std::uint16_t> reuse_x_snapshot(reuse_x.begin(),
                                                       reuse_x.end());

    // Source formal row production.
    source_kv_test::Arena kv(l, i);
    attn::Ratio1KvRows kv_rows = kv.rows_exact();
    attn::Ratio1KvWorkspace kv_work = kv.workspace_exact();
    attn::Ratio1KvResult kv_result{};
    const support::Outcome kv_outcome = checked(
        [&] {
          if (public_shape) {
            kv_result = attn::ratio1_kv(source_x, position, kv_params, kv_work,
                                        kv_rows);
          } else {
            kv_result = detail::evaluate_ratio1_kv(
                source_x, position, kv_params, kv_work, kv_rows, nullptr,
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
    if (history_main_packed.size() != rows * (l / 2) ||
        history_main_scales.size() != rows * (l / 16) ||
        history_index_packed.size() != rows * (i / 2) ||
        history_index_scales.size() != rows * (i / 32))
      fail("executor", "formal row history size does not match N=p+1");

    // Source attention context and geometry.
    source_seed.shape = source_fixture_shape;
    source_seed.position = position;
    source_seed.geo =
        source_test::make_geometry(source_fixture_shape, position);
    source_test::Arena source_arena(source_seed);
    const source_test::Geometry& geo = source_arena.geo;
    if (geo.rows != rows ||
        geo.source_rows != source_local_rows + 1 ||
        geo.selected_rows != std::min(kTopk, rows) ||
        geo.block_count != rows / kBlockSize + (rows % kBlockSize != 0) ||
        geo.block_limit != std::min(kTopkBlocks, geo.block_count))
      fail("executor", "source attention geometry does not match the protocol");

    if (source_local_history.size() != source_local_rows * l ||
        consumer_local_history.size() != consumer_local_rows * l ||
        reuse_local_history.size() != reuse_local_rows * l)
      fail("executor", "local history size does not match the position");

    const attn::Ratio1AttentionHistory history{
        {source_local_history.data(), source_local_history.size()},
        {history_main_packed.data(), history_main_packed.size()},
        {history_main_scales.data(), history_main_scales.size()},
        {{history_index_packed.data(), history_index_packed.size()},
         {history_index_scales.data(), history_index_scales.size()}}};

    const std::vector<std::uint16_t> source_local_snapshot =
        source_local_history;
    const std::vector<std::uint16_t> consumer_local_snapshot =
        consumer_local_history;
    const std::vector<std::uint16_t> reuse_local_snapshot =
        reuse_local_history;
    const std::vector<std::uint8_t> main_packed_snapshot =
        history_main_packed;
    const std::vector<std::uint8_t> main_scales_snapshot =
        history_main_scales;
    const std::vector<std::uint8_t> index_packed_snapshot =
        history_index_packed;
    const std::vector<std::uint8_t> index_scales_snapshot =
        history_index_scales;

    attn::Ratio1AttentionWorkspace source_work =
        source_arena.workspace_exact();
    attn::Ratio1AttentionBuffers source_out = source_arena.buffers_exact();
    detail::Ratio1AttentionTrace source_trace{};
    if (trace_requested)
      source_trace = source_arena.trace_exact<detail::Ratio1AttentionTrace>();
    attn::Ratio1AttentionResult source_result{};
    const support::Outcome source_outcome = checked(
        [&] {
          if (public_shape) {
            if (trace_requested) {
              source_result = detail::trace_ratio1_attention(
                  source_x, position, history, source_params, source_work,
                  source_out, source_trace);
            } else {
              source_result = attn::ratio1_attention(
                  source_x, position, history, source_params, source_work,
                  source_out);
            }
          } else if (trace_requested) {
            source_result = detail::evaluate_ratio1_attention(
                source_x, position, history, source_params, source_work,
                source_out, &source_trace, source_shape);
          } else {
            source_result = detail::evaluate_ratio1_attention(
                source_x, position, history, source_params, source_work,
                source_out, nullptr, source_shape);
          }
        });
    if (source_outcome.kind != support::Outcome::ok)
      fail("executor", "ratio-1 attention: " + source_outcome.message);
    if (std::vector<std::uint16_t>(source_x.begin(), source_x.end()) !=
        source_x_snapshot)
      fail("executor", "ratio-1 attention changed the source token");
    if (source_local_history != source_local_snapshot ||
        history_main_packed != main_packed_snapshot ||
        history_main_scales != main_scales_snapshot ||
        history_index_packed != index_packed_snapshot ||
        history_index_scales != index_scales_snapshot)
      fail("executor", "ratio-1 attention changed a history");
    if (source_result.hidden_bf16.data() != source_out.hidden_bf16.data() ||
        source_result.hidden_bf16.size() != d ||
        source_result.current_kv_bf16.data() !=
            source_out.current_kv_bf16.data() ||
        source_result.current_kv_bf16.size() != l ||
        source_result.selection.selected.data() !=
            source_out.selected.data() ||
        source_result.selection.selected.size() != geo.selected_rows ||
        source_result.selection.pool.blocks.data() !=
            source_out.candidate_blocks.data() ||
        source_result.selection.pool.blocks.size() != geo.block_limit)
      fail("executor", "ratio-1 attention descriptors do not borrow outputs");
    if (source_result.selection.pool.position != position ||
        source_result.selection.pool.visible_rows != rows)
      fail("executor", "ratio-1 attention published the wrong pool metadata");
    for (const std::uint16_t bits : source_result.current_kv_bf16)
      if (!finite_bf16(bits))
        fail("executor", "successful source current KV is not finite");
    if (!source_arena.tails_intact())
      fail("executor", "ratio-1 attention wrote an invalid tail");
    if (!trace_requested && !source_arena.observation_fill())
      fail("executor", "ordinary ratio-1 attention wrote observations");
    if (trace_requested &&
        (source_trace.qr_bf16.size() != r ||
         source_trace.rotated_q_bf16.size() != q_count ||
         source_trace.candidates_bf16.size() != geo.candidate_rows * l ||
         source_trace.indices.size() != geo.slots ||
         source_trace.attention_bf16.size() != q_count ||
         source_trace.inverse_bf16.size() != q_count))
      fail("executor", "ratio-1 trace lengths do not match the protocol");

    // The formal source pool is handed over unchanged.
    const attn::CandidatePool pool = source_result.selection.pool;
    const std::vector<std::int32_t> pool_snapshot(pool.blocks.begin(),
                                                   pool.blocks.end());
    const std::int32_t* const pool_data = pool.blocks.data();
    const std::size_t pool_size = pool.blocks.size();
    const std::size_t pool_position = pool.position;
    const std::size_t pool_visible = pool.visible_rows;
    const std::vector<std::uint16_t> source_hidden_snapshot(
        source_result.hidden_bf16.begin(), source_result.hidden_bf16.end());
    const std::vector<std::uint16_t> source_current_snapshot(
        source_result.current_kv_bf16.begin(),
        source_result.current_kv_bf16.end());
    const std::vector<std::int32_t> source_selected_snapshot(
        source_result.selection.selected.begin(),
        source_result.selection.selected.end());

    const attn::ReindexAttentionHistory consumer_history{
        {consumer_local_history.data(), consumer_local_history.size()},
        {history_main_packed.data(), history_main_packed.size()},
        {history_main_scales.data(), history_main_scales.size()},
        {{history_index_packed.data(), history_index_packed.size()},
         {history_index_scales.data(), history_index_scales.size()}}};

    consumer_seed.shape = consumer_fixture_shape;
    consumer_seed.position = position;
    consumer_seed.blocks = consumer_test::default_blocks(rows);
    consumer_seed.geo = consumer_test::make_geometry(
        consumer_fixture_shape, position, consumer_seed.blocks.size());
    consumer_test::Arena consumer_arena(consumer_seed);
    const consumer_test::Geometry& cgeo = consumer_arena.geo;
    if (cgeo.rows != rows || cgeo.source_rows != geo.source_rows ||
        cgeo.selected_rows != geo.selected_rows ||
        cgeo.block_count != geo.block_count ||
        cgeo.block_limit != geo.block_limit ||
        cgeo.candidate_rows != geo.candidate_rows ||
        cgeo.slots != geo.slots)
      fail("executor", "consumer geometry does not match the source pool");

    attn::ReindexAttentionWorkspace consumer_work =
        consumer_arena.workspace_exact();
    attn::ReindexAttentionBuffers consumer_out =
        consumer_arena.buffers_exact();
    detail::ReindexAttentionTrace consumer_trace{};
    if (trace_requested)
      consumer_trace =
          consumer_arena.trace_exact<detail::ReindexAttentionTrace>();
    attn::ReindexAttentionResult consumer_result{};
    const support::Outcome consumer_outcome = checked(
        [&] {
          if (public_shape) {
            if (trace_requested) {
              consumer_result = detail::trace_reindex_attention(
                  consumer_x, position, consumer_history, pool,
                  consumer_params, consumer_work, consumer_out,
                  consumer_trace);
            } else {
              consumer_result = attn::reindex_attention(
                  consumer_x, position, consumer_history, pool,
                  consumer_params, consumer_work, consumer_out);
            }
          } else if (trace_requested) {
            consumer_result = detail::evaluate_reindex_attention(
                consumer_x, position, consumer_history, pool,
                consumer_params, consumer_work, consumer_out, &consumer_trace,
                consumer_shape);
          } else {
            consumer_result = detail::evaluate_reindex_attention(
                consumer_x, position, consumer_history, pool,
                consumer_params, consumer_work, consumer_out, nullptr,
                consumer_shape);
          }
        });
    if (consumer_outcome.kind != support::Outcome::ok)
      fail("executor", "reindex attention: " + consumer_outcome.message);

    if (consumer_result.hidden_bf16.data() !=
            consumer_out.hidden_bf16.data() ||
        consumer_result.hidden_bf16.size() != d ||
        consumer_result.current_kv_bf16.data() !=
            consumer_out.current_kv_bf16.data() ||
        consumer_result.current_kv_bf16.size() != l ||
        consumer_result.selection.selected.data() !=
            consumer_out.selected.data() ||
        consumer_result.selection.selected.size() != geo.selected_rows)
      fail("executor", "consumer descriptors do not borrow their outputs");
    if (consumer_result.selection.position != position ||
        consumer_result.selection.visible_rows != rows)
      fail("executor", "consumer published the wrong selection metadata");
    if (consumer_result.selection.selected.data() == pool.blocks.data())
      fail("executor", "consumer result aliases the candidate pool");
    for (std::size_t index = 0;
         index < consumer_result.selection.selected.size(); ++index) {
      const std::int32_t slot = consumer_result.selection.selected[index];
      if (slot < 0 || static_cast<std::size_t>(slot) >= rows)
        fail("executor", "consumer selected slot is outside the visible rows");
      if (index != 0 && slot <= consumer_result.selection.selected[index - 1])
        fail("executor", "consumer selected slots are not strictly ascending");
    }
    for (const std::uint16_t bits : consumer_result.current_kv_bf16)
      if (!finite_bf16(bits))
        fail("executor", "successful consumer current KV is not finite");
    if (!consumer_arena.tails_intact())
      fail("executor", "reindex attention wrote an invalid tail");
    if (!source_arena.tails_intact())
      fail("executor", "reindex attention changed a source tail");
    if (!trace_requested && !consumer_arena.observation_fill())
      fail("executor", "ordinary reindex attention wrote observations");

    if (std::vector<std::uint16_t>(consumer_x.begin(), consumer_x.end()) !=
            consumer_x_snapshot ||
        consumer_local_history != consumer_local_snapshot)
      fail("executor", "reindex attention changed its input or local history");
    if (history_main_packed != main_packed_snapshot ||
        history_main_scales != main_scales_snapshot ||
        history_index_packed != index_packed_snapshot ||
        history_index_scales != index_scales_snapshot)
      fail("executor", "reindex attention changed a shared history");
    if (pool.blocks.data() != pool_data || pool.blocks.size() != pool_size ||
        pool.position != pool_position || pool.visible_rows != pool_visible ||
        std::vector<std::int32_t>(pool.blocks.begin(), pool.blocks.end()) !=
            pool_snapshot)
      fail("executor", "reindex attention changed the formal pool");
    if (std::vector<std::uint16_t>(source_result.hidden_bf16.begin(),
                                   source_result.hidden_bf16.end()) !=
            source_hidden_snapshot ||
        std::vector<std::uint16_t>(source_result.current_kv_bf16.begin(),
                                   source_result.current_kv_bf16.end()) !=
            source_current_snapshot ||
        std::vector<std::int32_t>(source_result.selection.selected.begin(),
                                  source_result.selection.selected.end()) !=
            source_selected_snapshot)
      fail("executor", "reindex attention changed a source formal product");
    if (trace_requested &&
        (consumer_trace.qr_bf16.size() != r ||
         consumer_trace.rotated_q_bf16.size() != q_count ||
         consumer_trace.candidates_bf16.size() != geo.candidate_rows * l ||
         consumer_trace.indices.size() != geo.slots ||
         consumer_trace.attention_bf16.size() != q_count ||
         consumer_trace.inverse_bf16.size() != q_count))
      fail("executor", "consumer trace lengths do not match the protocol");

    // The layer.24 formal selection is adapted through the public handoff and
    // borrowed for layer.25; the shared main prefix is the same formal bytes.
    const attn::Ratio1ReuseSelection reuse_selection =
        attn::make_ratio1_reuse_selection(consumer_result);
    const bool selection_identity =
        reuse_selection.position == consumer_result.selection.position &&
        reuse_selection.visible_rows == consumer_result.selection.visible_rows &&
        reuse_selection.selected.data() ==
            consumer_result.selection.selected.data() &&
        reuse_selection.selected.size() ==
            consumer_result.selection.selected.size();
    if (!selection_identity)
      fail("executor", "formal selection adapter did not borrow the consumer");
    if (reuse_selection.position != position ||
        reuse_selection.visible_rows != rows ||
        reuse_selection.selected.size() != reuse_selected_rows)
      fail("executor", "adapted selection metadata does not match the step");
    for (std::size_t index = 0; index < reuse_selection.selected.size();
         ++index) {
      const std::int32_t slot = reuse_selection.selected[index];
      if (slot < 0 || static_cast<std::size_t>(slot) >= rows)
        fail("executor", "reuse selected slot is outside the visible rows");
      if (index != 0 && slot <= reuse_selection.selected[index - 1])
        fail("executor", "reuse selected slots are not strictly ascending");
    }
    const std::int32_t* const consumer_selected_data =
        consumer_result.selection.selected.data();
    const std::size_t consumer_selected_size =
        consumer_result.selection.selected.size();
    const std::vector<std::int32_t> consumer_selected_snapshot(
        consumer_result.selection.selected.begin(),
        consumer_result.selection.selected.end());
    const std::vector<std::uint16_t> consumer_hidden_snapshot(
        consumer_result.hidden_bf16.begin(), consumer_result.hidden_bf16.end());
    const std::vector<std::uint16_t> consumer_current_snapshot(
        consumer_result.current_kv_bf16.begin(),
        consumer_result.current_kv_bf16.end());

    const attn::Ratio1ReuseAttentionHistory reuse_history{
        {reuse_local_history.data(), reuse_local_history.size()},
        {history_main_packed.data(), history_main_packed.size()},
        {history_main_scales.data(), history_main_scales.size()}};
    const bool main_identity =
        reuse_history.main_packed.data() ==
            consumer_history.main_packed.data() &&
        reuse_history.main_packed.size() ==
            consumer_history.main_packed.size() &&
        reuse_history.main_scales.data() ==
            consumer_history.main_scales.data() &&
        reuse_history.main_scales.size() ==
            consumer_history.main_scales.size();
    if (!main_identity)
      fail("executor", "reuse did not borrow the shared main prefix");

    reuse_test::Fixture reuse_fixture(reuse_fixture_shape, position);
    if (reuse_fixture.local_rows != reuse_local_rows ||
        reuse_fixture.rows != rows ||
        reuse_fixture.source_rows != reuse_source_rows ||
        reuse_fixture.selected_rows != reuse_selected_rows ||
        reuse_fixture.slots != reuse_slots ||
        reuse_fixture.candidate_rows != reuse_candidate_rows ||
        reuse_fixture.blocks != reuse_blocks)
      fail("executor", "reuse fixture geometry does not match the protocol");
    attn::Ratio1ReuseAttentionWorkspace reuse_work = reuse_fixture.workspace();
    const std::span<std::uint16_t> reuse_hidden =
        reuse_fixture.hidden_prefix();
    const std::span<std::uint16_t> reuse_current =
        reuse_fixture.current_prefix();
    detail::Ratio1ReuseAttentionTrace reuse_trace{};
    if (trace_requested)
      reuse_trace =
          reuse_fixture.trace<detail::Ratio1ReuseAttentionTrace>();
    const support::Outcome reuse_outcome = checked(
        [&] {
          if (public_shape) {
            if (trace_requested) {
              detail::trace_ratio1_reuse_attention(
                  reuse_x, position, reuse_history, reuse_selection,
                  reuse_params, reuse_work, reuse_hidden, reuse_current,
                  reuse_trace);
            } else {
              attn::ratio1_reuse_attention(
                  reuse_x, position, reuse_history, reuse_selection,
                  reuse_params, reuse_work, reuse_hidden, reuse_current);
            }
          } else if (trace_requested) {
            detail::evaluate_ratio1_reuse_attention(
                reuse_x, position, reuse_history, reuse_selection,
                reuse_params, reuse_work, reuse_hidden, reuse_current,
                &reuse_trace, reuse_shape);
          } else {
            detail::evaluate_ratio1_reuse_attention(
                reuse_x, position, reuse_history, reuse_selection,
                reuse_params, reuse_work, reuse_hidden, reuse_current, nullptr,
                reuse_shape);
          }
        });
    if (reuse_outcome.kind != support::Outcome::ok)
      fail("executor", "ratio-1 reuse attention: " + reuse_outcome.message);

    if (reuse_hidden.size() != d || reuse_current.size() != l)
      fail("executor", "reuse output span length differs from D/L");
    if (std::vector<std::uint16_t>(reuse_x.begin(), reuse_x.end()) !=
        reuse_x_snapshot)
      fail("executor", "reuse attention changed the reuse token");
    if (reuse_local_history != reuse_local_snapshot ||
        source_local_history != source_local_snapshot ||
        consumer_local_history != consumer_local_snapshot)
      fail("executor", "reuse attention changed a local history");
    if (history_main_packed != main_packed_snapshot ||
        history_main_scales != main_scales_snapshot ||
        history_index_packed != index_packed_snapshot ||
        history_index_scales != index_scales_snapshot)
      fail("executor", "reuse attention changed a shared history");
    if (std::vector<std::uint16_t>(consumer_x.begin(), consumer_x.end()) !=
            consumer_x_snapshot ||
        std::vector<std::uint16_t>(source_x.begin(), source_x.end()) !=
            source_x_snapshot)
      fail("executor", "reuse attention changed an upstream input");
    if (std::vector<std::uint16_t>(consumer_result.hidden_bf16.begin(),
                                   consumer_result.hidden_bf16.end()) !=
            consumer_hidden_snapshot ||
        std::vector<std::uint16_t>(consumer_result.current_kv_bf16.begin(),
                                   consumer_result.current_kv_bf16.end()) !=
            consumer_current_snapshot ||
        consumer_result.selection.selected.data() != consumer_selected_data ||
        consumer_result.selection.selected.size() != consumer_selected_size ||
        std::vector<std::int32_t>(consumer_result.selection.selected.begin(),
                                  consumer_result.selection.selected.end()) !=
            consumer_selected_snapshot)
      fail("executor", "reuse attention changed a consumer formal product");
    if (reuse_selection.selected.data() != consumer_selected_data ||
        reuse_selection.selected.size() != consumer_selected_size)
      fail("executor", "reuse selection stopped borrowing the consumer");
    if (std::vector<std::int32_t>(pool.blocks.begin(), pool.blocks.end()) !=
            pool_snapshot ||
        pool.blocks.data() != pool_data || pool.blocks.size() != pool_size ||
        pool.position != pool_position || pool.visible_rows != pool_visible)
      fail("executor", "reuse attention changed the formal pool");
    if (std::vector<std::uint16_t>(source_result.hidden_bf16.begin(),
                                   source_result.hidden_bf16.end()) !=
            source_hidden_snapshot ||
        std::vector<std::uint16_t>(source_result.current_kv_bf16.begin(),
                                   source_result.current_kv_bf16.end()) !=
            source_current_snapshot ||
        std::vector<std::int32_t>(source_result.selection.selected.begin(),
                                  source_result.selection.selected.end()) !=
            source_selected_snapshot)
      fail("executor", "reuse attention changed a source formal product");
    for (const std::uint16_t bits : reuse_current)
      if (!finite_bf16(bits))
        fail("executor", "successful reuse current KV is not finite");
    if (!reuse_fixture.tails_intact())
      fail("executor", "ratio-1 reuse attention wrote an invalid tail");
    if (!trace_requested &&
        !(all_fill(reuse_fixture.t_rotated_q, reuse_test::kFill16) &&
          all_fill(reuse_fixture.t_candidates, reuse_test::kFill16) &&
          all_fill(reuse_fixture.t_attention, reuse_test::kFill16) &&
          all_fill(reuse_fixture.t_inverse, reuse_test::kFill16) &&
          all_fill(reuse_fixture.t_indices, reuse_test::kFillI32)))
      fail("executor", "ordinary ratio-1 reuse attention wrote observations");
    if (trace_requested &&
        (reuse_trace.rotated_q_bf16.size() != q_count ||
         reuse_trace.candidates_bf16.size() != reuse_candidate_rows * l ||
         reuse_trace.indices.size() != reuse_slots ||
         reuse_trace.attention_bf16.size() != q_count ||
         reuse_trace.inverse_bf16.size() != q_count))
      fail("executor", "reuse trace lengths do not match the protocol");

    std::uint64_t main_hash = fnv_bytes(
        kFnvOffset, history_main_packed.data(), history_main_packed.size());
    main_hash = fnv_bytes(main_hash, history_main_scales.data(),
                          history_main_scales.size());
    std::uint64_t index_hash = fnv_bytes(
        kFnvOffset, history_index_packed.data(), history_index_packed.size());
    index_hash = fnv_bytes(index_hash, history_index_scales.data(),
                           history_index_scales.size());
    const std::uint64_t swa_hash = fnv_halves(
        kFnvOffset, {source_local_history.data(), source_local_history.size()});

    const std::uint64_t consumer_main_hash = fnv_bytes(
        kFnvOffset, consumer_history.main_packed.data(),
        consumer_history.main_packed.size());
    const std::uint64_t consumer_main_hash_scaled = fnv_bytes(
        consumer_main_hash, consumer_history.main_scales.data(),
        consumer_history.main_scales.size());
    const std::uint64_t consumer_index_hash = fnv_bytes(
        kFnvOffset, consumer_history.index.packed.data(),
        consumer_history.index.packed.size());
    const std::uint64_t consumer_index_hash_scaled = fnv_bytes(
        consumer_index_hash, consumer_history.index.scales.data(),
        consumer_history.index.scales.size());
    const std::uint64_t consumer_swa_hash =
        fnv_halves(kFnvOffset, consumer_history.swa_bf16);
    const std::uint64_t consumer_pool_hash = fnv_words(pool.blocks);

    const std::uint64_t reuse_main_hash = fnv_bytes(
        kFnvOffset, reuse_history.main_packed.data(),
        reuse_history.main_packed.size());
    const std::uint64_t reuse_main_hash_scaled = fnv_bytes(
        reuse_main_hash, reuse_history.main_scales.data(),
        reuse_history.main_scales.size());
    const std::uint64_t reuse_swa_hash =
        fnv_halves(kFnvOffset, reuse_history.swa_bf16);
    const std::uint64_t reuse_selection_hash =
        fnv_words(reuse_selection.selected);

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
    emit(line, "hidden_bf16", source_result.hidden_bf16, 2);
    emit(line, "current_kv_bf16", source_result.current_kv_bf16, 2);
    emit(line, "selected", source_result.selection.selected, 4);
    line += " ; pool_position=";
    line += std::to_string(source_result.selection.pool.position);
    line += " ; pool_visible=";
    line += std::to_string(source_result.selection.pool.visible_rows);
    emit(line, "candidate_blocks", source_result.selection.pool.blocks, 4);

    line += " ; c_history_main_fnv=";
    line += hex_fixed(consumer_main_hash_scaled, 16);
    line += " ; c_history_index_fnv=";
    line += hex_fixed(consumer_index_hash_scaled, 16);
    line += " ; c_history_swa_fnv=";
    line += hex_fixed(consumer_swa_hash, 16);
    line += " ; c_pool_position=";
    line += std::to_string(pool.position);
    line += " ; c_pool_visible=";
    line += std::to_string(pool.visible_rows);
    line += " ; c_pool_fnv=";
    line += hex_fixed(consumer_pool_hash, 16);
    emit(line, "c_hidden_bf16", consumer_result.hidden_bf16, 2);
    emit(line, "c_current_kv_bf16", consumer_result.current_kv_bf16, 2);
    line += " ; c_selection_position=";
    line += std::to_string(consumer_result.selection.position);
    line += " ; c_selection_visible=";
    line += std::to_string(consumer_result.selection.visible_rows);
    emit(line, "c_selected", consumer_result.selection.selected, 4);

    line += " ; r_history_main_fnv=";
    line += hex_fixed(reuse_main_hash_scaled, 16);
    line += " ; r_history_swa_fnv=";
    line += hex_fixed(reuse_swa_hash, 16);
    line += " ; r_selection_position=";
    line += std::to_string(reuse_selection.position);
    line += " ; r_selection_visible=";
    line += std::to_string(reuse_selection.visible_rows);
    line += " ; r_selected_fnv=";
    line += hex_fixed(reuse_selection_hash, 16);
    line += " ; r_selection_identity=";
    line += selection_identity ? "1" : "0";
    line += " ; r_main_identity=";
    line += main_identity ? "1" : "0";
    emit(line, "r_selected", reuse_selection.selected, 4);
    emit(line, "r_hidden_bf16", reuse_hidden, 2);
    emit(line, "r_current_kv_bf16", reuse_current, 2);

    if (trace_requested) {
      emit(line, "qr_bf16", source_trace.qr_bf16.first(r), 2);
      emit(line, "rotated_q_bf16", source_trace.rotated_q_bf16.first(q_count),
           2);
      emit(line, "candidates_bf16",
           source_trace.candidates_bf16.first(geo.candidate_rows * l), 2);
      emit(line, "indices", source_trace.indices.first(geo.slots), 4);
      emit(line, "attention_bf16",
           source_trace.attention_bf16.first(q_count), 2);
      emit(line, "inverse_bf16", source_trace.inverse_bf16.first(q_count), 2);
      emit(line, "c_qr_bf16", consumer_trace.qr_bf16.first(r), 2);
      emit(line, "c_rotated_q_bf16",
           consumer_trace.rotated_q_bf16.first(q_count), 2);
      emit(line, "c_candidates_bf16",
           consumer_trace.candidates_bf16.first(geo.candidate_rows * l), 2);
      emit(line, "c_indices", consumer_trace.indices.first(geo.slots), 4);
      emit(line, "c_attention_bf16",
           consumer_trace.attention_bf16.first(q_count), 2);
      emit(line, "c_inverse_bf16", consumer_trace.inverse_bf16.first(q_count),
           2);
      emit(line, "r_rotated_q_bf16",
           reuse_trace.rotated_q_bf16.first(q_count), 2);
      emit(line, "r_candidates_bf16",
           reuse_trace.candidates_bf16.first(reuse_candidate_rows * l), 2);
      emit(line, "r_indices", reuse_trace.indices.first(reuse_slots), 4);
      emit(line, "r_attention_bf16",
           reuse_trace.attention_bf16.first(q_count), 2);
      emit(line, "r_inverse_bf16", reuse_trace.inverse_bf16.first(q_count),
           2);
    }
    response += line;
    response += '\n';

    source_local_history.insert(source_local_history.end(),
                                source_result.current_kv_bf16.begin(),
                                source_result.current_kv_bf16.end());
    const std::size_t source_capacity = (kSourceWindow - 1) * l;
    if (source_local_history.size() > source_capacity)
      source_local_history.erase(
          source_local_history.begin(),
          source_local_history.begin() +
              static_cast<std::ptrdiff_t>(source_local_history.size() -
                                         source_capacity));
    consumer_local_history.insert(consumer_local_history.end(),
                                  consumer_result.current_kv_bf16.begin(),
                                  consumer_result.current_kv_bf16.end());
    const std::size_t consumer_capacity = (kConsumerWindow - 1) * l;
    if (consumer_local_history.size() > consumer_capacity)
      consumer_local_history.erase(
          consumer_local_history.begin(),
          consumer_local_history.begin() +
              static_cast<std::ptrdiff_t>(consumer_local_history.size() -
                                         consumer_capacity));
    reuse_local_history.insert(reuse_local_history.end(), reuse_current.begin(),
                               reuse_current.end());
    const std::size_t reuse_capacity = (kReuseWindow - 1) * l;
    if (reuse_local_history.size() > reuse_capacity)
      reuse_local_history.erase(
          reuse_local_history.begin(),
          reuse_local_history.begin() +
              static_cast<std::ptrdiff_t>(reuse_local_history.size() -
                                         reuse_capacity));
  }

  for (std::size_t index = 0; index < raw.size(); ++index) {
    if (read_interval(descriptor.rows[index].path,
                      descriptor.rows[index].offset,
                      descriptor.rows[index].length,
                      descriptor.rows[index].expect.key.c_str()) != raw[index])
      fail("io", "a read-only tensor changed during the run");
  }
  if (read_converted(source_converted_path, middle * group_k,
                     "converted source wo_a") != source_converted)
    fail("io", "the converted source wo_a changed during the run");
  if (read_converted(consumer_converted_path, middle * group_k,
                     "converted consumer wo_a") != consumer_converted)
    fail("io", "the converted consumer wo_a changed during the run");
  if (read_converted(reuse_converted_path, middle * group_k,
                     "converted reuse wo_a") != reuse_converted)
    fail("io", "the converted reuse wo_a changed during the run");
  if (inputs.tokens != input_tokens_snapshot)
    fail("executor", "a decoded input token changed during the run");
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
  std::string source_converted_path;
  std::string consumer_converted_path;
  std::string reuse_converted_path;
  std::string trace_text;
  bool descriptor_set = false;
  bool inputs_set = false;
  bool source_converted_set = false;
  bool consumer_converted_set = false;
  bool reuse_converted_set = false;
  bool trace_set = false;
  for (int index = 2; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option == "--descriptor") {
      if (index + 1 >= argc || descriptor_set)
        fail("protocol", "invalid --descriptor");
      descriptor_path = argv[++index];
      if (descriptor_path.empty())
        fail("protocol", "empty --descriptor");
      descriptor_set = true;
    } else if (option == "--inputs") {
      if (index + 1 >= argc || inputs_set)
        fail("protocol", "invalid --inputs");
      inputs_path = argv[++index];
      if (inputs_path.empty()) fail("protocol", "empty --inputs");
      inputs_set = true;
    } else if (option == "--converted-wo-a") {
      if (index + 1 >= argc || source_converted_set)
        fail("protocol", "invalid --converted-wo-a");
      source_converted_path = argv[++index];
      if (source_converted_path.empty())
        fail("protocol", "empty --converted-wo-a");
      source_converted_set = true;
    } else if (option == "--converted-consumer-wo-a") {
      if (index + 1 >= argc || consumer_converted_set)
        fail("protocol", "invalid --converted-consumer-wo-a");
      consumer_converted_path = argv[++index];
      if (consumer_converted_path.empty())
        fail("protocol", "empty --converted-consumer-wo-a");
      consumer_converted_set = true;
    } else if (option == "--converted-reuse-wo-a") {
      if (index + 1 >= argc || reuse_converted_set)
        fail("protocol", "invalid --converted-reuse-wo-a");
      reuse_converted_path = argv[++index];
      if (reuse_converted_path.empty())
        fail("protocol", "empty --converted-reuse-wo-a");
      reuse_converted_set = true;
    } else if (option == "--trace") {
      if (index + 1 >= argc || trace_set)
        fail("protocol", "invalid --trace");
      trace_text = argv[++index];
      if (trace_text.empty()) fail("protocol", "empty --trace");
      trace_set = true;
    } else {
      fail("protocol", "unknown command-line argument");
    }
  }
  if (!descriptor_set) fail("protocol", "missing --descriptor");
  std::string output;
  try {
    const Descriptor descriptor = parse_descriptor(descriptor_path);
    if (is_conversion(op)) {
      if (descriptor.header.op != op || inputs_set ||
          source_converted_set || consumer_converted_set ||
          reuse_converted_set || trace_set)
        fail("protocol", "conversion argument or descriptor mismatch");
      output = convert_woa(descriptor);
      output += '\n';
    } else if (op == "run") {
      if (descriptor.header.op != "run" || !inputs_set ||
          !source_converted_set || !consumer_converted_set ||
          !reuse_converted_set || !trace_set)
        fail("protocol",
             "run requires --inputs, --converted-wo-a, "
             "--converted-consumer-wo-a, --converted-reuse-wo-a and --trace");
      if (trace_text != "0" && trace_text != "1")
        fail("protocol", "--trace must be 0 or 1");
      output = run(descriptor, inputs_path, source_converted_path,
                   consumer_converted_path, reuse_converted_path,
                   trace_text == "1");
    } else {
      fail("protocol",
           "operation must be convert-source-woa, convert-consumer-woa, "
           "convert-reuse-woa or run");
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
