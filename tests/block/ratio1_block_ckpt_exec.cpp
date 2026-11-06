// P0065 test-only layer.20 complete ratio-1 Full Block checkpoint executor.
//
// One request advances a caller-owned canonical empty state through consecutive
// explicit residual/pre rows. The full-model ordinary path calls the production
// public Block entry; traces and bounded private shapes call the same-core
// private entry. Only the production entry commits state, formal outputs and
// observations.
//
// Wire p0065-ratio1-block-ckpt-v1:
//   head <version> op=<run|convert-woa> layer=20 d=<D> r=<R> a=<A> l=<L>
//        g=<G> o=<O> h=<index-heads> i=<index-head-dim> ffn_i=<I> ffn_e=<E>
//        steps=<1..63> trace=<0|1>
//   row <key> <dtype> <dims> <absolute-path-as-hex> <offset> <length>
//   output <new-absolute-path-as-hex>           (convert-woa only)
// Twenty-four Attention/KV rows keep the P0064 order and dtypes. Run then
// appends gate_weight, gate_bias, optional gate_bias_vl, hc_ffn_fn, hc_ffn_base,
// hc_ffn_scale, ffn_norm, the three shared weight/scale pairs and six rows per
// routed expert. Descriptor payloads are mapped read-only.
//   inputs: "P65SEQ01", u32 steps, u32 zero, then per step H*D little-endian
//           BF16 residual words followed by H little-endian FP32 pre words.
//   run success: one "<version> response ..." line, then per step
//   "<version> step <i> ; next= ; pool_position= ; pool_visible=
//    ; main_packed= ; main_scales= ; index_packed= ; index_scales=
//    ; swa_bf16= ; residual_bf16= ; next_pre_bits= ; current_kv_bf16=
//    ; selected= ; candidate_blocks=
//    [ ; attention_residual_bf16= ; attention_pre_bits= ]".
// Descriptor, material, protocol, executor and environment faults exit 2 with
// empty stdout.

#include "../core/ckpt_exec_support.h"

#include "df/block/ratio1_block.h"
#include "df/quant/dequant.h"
#include "ratio1_block_ckpt_support.h"
#include "ratio1_block_detail.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <optional>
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
namespace block = df::block;
namespace core = df::core;
namespace detail = df::attn::detail;
namespace quant = df::quant;
namespace support = df::test::ckpt;
namespace ckpt = df::test::ratio1_block_ckpt;

constexpr std::string_view kProgram = "ratio1_block_ckpt_exec";
constexpr std::string_view kVersion = "p0065-ratio1-block-ckpt-v1";
constexpr std::string_view kInputMagic = "P65SEQ01";
constexpr std::size_t kLayer = 20;
constexpr std::size_t kGroup = 32;
constexpr std::size_t kH = core::kMhcCopies;
constexpr std::size_t kMix = core::kMhcMixCount;
constexpr std::size_t kModelD = attn::kRatio1AttentionDim;
constexpr std::size_t kModelR = attn::kRatio1AttentionQRank;
constexpr std::size_t kModelHeads = attn::kRatio1AttentionHeads;
constexpr std::size_t kModelHeadDim = attn::kRatio1AttentionHeadDim;
constexpr std::size_t kModelGroups = attn::kRatio1AttentionGroups;
constexpr std::size_t kModelORank = attn::kRatio1AttentionORank;
constexpr std::size_t kModelIndexHeads = attn::kRatio1AttentionIndexHeads;
constexpr std::size_t kModelIndexHeadDim = attn::kRatio1AttentionIndexHeadDim;
constexpr std::size_t kModelIntermediate = 2304;
constexpr std::size_t kModelExperts = 384;
constexpr std::size_t kMinSteps = 1;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxDescriptorBytes = std::size_t{16} << 20;
constexpr std::size_t kMaxInputBytes = std::size_t{8} << 20;
constexpr std::size_t kMaxConvertedBytes = std::size_t{64} << 20;
constexpr std::size_t kMaxFiles = 64;
constexpr std::size_t kMaxRows = 4096;
constexpr std::uint64_t kMaxFileBytes = std::uint64_t{1} << 42;
constexpr std::uint64_t kMaxTotalBytes = std::uint64_t{1} << 43;
constexpr unsigned kDefaultBudget = 12288;

[[noreturn]] void fail(std::string_view kind, const std::string& detail) {
  support::die(std::string(kProgram), std::string(kind) + ": " + detail);
}

std::string program() { return std::string(kProgram); }

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

bool finite_bf32(std::uint32_t bits) {
  return (bits & 0x7F800000u) != 0x7F800000u;
}

bool nan_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) == 0x7F80u && (bits & 0x7Fu) != 0;
}

std::size_t size_number(std::string_view text, const char* name) {
  const std::uint64_t value = support::integer(text, 10, name, program());
  if (value > std::numeric_limits<std::size_t>::max())
    fail("protocol", std::string(name) + " exceeds size_t");
  return static_cast<std::size_t>(value);
}

bool lower_hex(char value) {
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

std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0)
    fail("protocol", "path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    if (!lower_hex(text[index]) || !lower_hex(text[index + 1]))
      fail("protocol", "path is not lowercase hexadecimal");
    const std::uint64_t value =
        support::integer(text.substr(index, 2), 16, "path byte", program());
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
  if (dtype == "f8e4m3" || dtype == "f8e8m0" || dtype == "i8") return 1;
  fail("protocol", "unsupported dtype token " + std::string(dtype));
}

std::vector<std::uint8_t> read_bounded(const std::string& path,
                                       std::size_t limit, const char* what) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) fail("io", std::string("cannot open ") + what + " " + path);
  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    ::close(fd);
    fail("io", std::string("cannot stat ") + what + " " + path);
  }
  if (info.st_size <= 0 ||
      static_cast<std::uint64_t>(info.st_size) > limit) {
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

// Read-only checkpoint mapping. Every referenced path is mapped once; neither
// the mapping nor the descriptor may leave its file.
class FileSet {
 public:
  FileSet() {
    paths_.reserve(kMaxFiles);
    files_.reserve(kMaxFiles);
  }

  void add(const std::string& path) {
    for (const std::string& seen : paths_)
      if (seen == path) return;
    if (paths_.size() >= kMaxFiles) fail("map", "too many checkpoint files");
    support::MappedFile file;
    file.fd = ::open(path.c_str(), O_RDONLY);
    if (file.fd < 0) fail("io", "cannot open checkpoint " + path);
    struct stat info {};
    if (::fstat(file.fd, &info) != 0) {
      ::close(file.fd);
      fail("io", "cannot stat checkpoint " + path);
    }
    if (info.st_size <= 0 ||
        static_cast<std::uint64_t>(info.st_size) > kMaxFileBytes) {
      ::close(file.fd);
      fail("map", "checkpoint size is outside the accepted range");
    }
    file.size = static_cast<std::size_t>(info.st_size);
    file.base = ::mmap(nullptr, file.size, PROT_READ, MAP_PRIVATE, file.fd, 0);
    if (file.base == MAP_FAILED) {
      ::close(file.fd);
      fail("io", "cannot map checkpoint " + path);
    }
    paths_.push_back(path);
    files_.push_back(std::move(file));
  }

  std::size_t index(const std::string& path) const {
    for (std::size_t index = 0; index < paths_.size(); ++index)
      if (paths_[index] == path) return index;
    fail("internal", "a row path was not mapped");
  }

  void validate_total() const {
    std::uint64_t total = 0;
    for (const support::MappedFile& file : files_) {
      total += static_cast<std::uint64_t>(file.size);
      if (total > kMaxTotalBytes)
        fail("map", "mapped checkpoint bytes exceed the accepted bound");
    }
  }

  const std::vector<support::MappedFile>& files() const { return files_; }

 private:
  std::vector<std::string> paths_;
  std::vector<support::MappedFile> files_;
};

std::span<const std::uint8_t> bytes_at(
    const FileSet& files, const support::Descriptor& value,
    const std::string& what) {
  if (value.file >= files.files().size())
    fail("map", what + ": file index out of range");
  const support::MappedFile& file = files.files()[value.file];
  if (value.offset > file.size || value.length > file.size - value.offset)
    fail("map", what + ": descriptor leaves its file");
  return {static_cast<const std::uint8_t*>(file.base) + value.offset,
          value.length};
}

std::vector<std::uint16_t> copy16(std::span<const std::uint8_t> raw,
                                  const std::string& what) {
  if (raw.size() % 2 != 0) fail("map", what + ": odd BF16 byte length");
  std::vector<std::uint16_t> output(raw.size() / 2);
  if (!raw.empty()) std::memcpy(output.data(), raw.data(), raw.size());
  return output;
}

std::vector<std::uint32_t> copy32(std::span<const std::uint8_t> raw,
                                  const std::string& what) {
  if (raw.size() % 4 != 0) fail("map", what + ": odd F32 byte length");
  std::vector<std::uint32_t> output(raw.size() / 4);
  if (!raw.empty()) std::memcpy(output.data(), raw.data(), raw.size());
  return output;
}

struct Header {
  std::string op;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0, h = 0, i = 0;
  std::size_t ffn_i = 0, ffn_e = 0, steps = 0;
  bool trace = false;
};

struct RowExpect {
  std::string key;
  std::string dtype;
  bool flexible_dtype = false;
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
  bool has_bias_vl = false;
};

RowExpect expect_row(std::string key, std::string dtype,
                     std::vector<std::size_t> shape, bool flexible = false) {
  return {std::move(key), std::move(dtype), flexible, std::move(shape)};
}

bool is_public_attention(const Header& header) {
  return header.d == kModelD && header.r == kModelR &&
         header.a == kModelHeads && header.l == kModelHeadDim &&
         header.g == kModelGroups && header.o == kModelORank &&
         header.h == kModelIndexHeads && header.i == kModelIndexHeadDim;
}

bool is_private_attention(const Header& header) {
  return header.d == 32 && header.r == 32 && header.o == 32 &&
         header.l == header.i && (header.l == 64 || header.l == 96) &&
         (header.a == 1 || header.a == 2) &&
         (header.g == 1 || header.g == 2) &&
         (header.h == 1 || header.h == 2);
}

void validate_header(const Header& header) {
  if (header.op != "run" && header.op != "convert-woa")
    fail("protocol", "op must be run or convert-woa");
  if (header.d == 0 || header.r == 0 || header.a == 0 || header.l == 0 ||
      header.g == 0 || header.o == 0 || header.h == 0 || header.i == 0 ||
      header.ffn_i == 0 || header.ffn_e == 0)
    fail("shape", "every shape dimension must be positive");
  if (!is_public_attention(header) && !is_private_attention(header))
    fail("shape", "descriptor shape is neither the model nor a private shape");
  if (is_public_attention(header) && header.op == "run" &&
      (header.ffn_i != kModelIntermediate || header.ffn_e != kModelExperts))
    fail("shape", "the public shape requires the full FFN shape");
  if (header.ffn_i % kGroup != 0 || header.ffn_i > kModelIntermediate)
    fail("shape", "ffn_i must be a certified 32-multiple at most 2304");
  if (header.ffn_e > kModelExperts)
    fail("shape", "ffn_e exceeds the certified expert table");
  if (header.d > (std::size_t{1} << 24) / kH)
    fail("shape", "D exceeds the H*D certification bound");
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
  if (header.op == "convert-woa" &&
      (header.trace || header.steps != 1))
    fail("protocol", "convert-woa requires trace=0 and steps=1");
}

std::vector<RowExpect> attention_rows(const Header& header) {
  const std::size_t q = header.a * header.l;
  const std::size_t middle = header.g * header.o;
  const std::size_t group_k = q / header.g;
  const std::size_t index_width = header.h * header.i;
  return {
      expect_row("wqa_weight", "f8e4m3", {header.r, header.d}),
      expect_row("wqa_scale", "f8e8m0",
                 {header.r / kGroup, header.d / kGroup}),
      expect_row("wqb_weight", "f8e4m3", {q, header.r}),
      expect_row("wqb_scale", "f8e8m0", {q / kGroup, header.r / kGroup}),
      expect_row("wkv_weight", "f8e4m3", {header.l, header.d}),
      expect_row("wkv_scale", "f8e8m0",
                 {header.l / kGroup, header.d / kGroup}),
      expect_row("woa_weight", "f8e4m3", {middle, group_k}),
      expect_row("woa_scale", "f8e8m0",
                 {middle / kGroup, group_k / kGroup}),
      expect_row("wob_weight", "f8e4m3", {header.d, middle}),
      expect_row("wob_scale", "f8e8m0",
                 {header.d / kGroup, middle / kGroup}),
      expect_row("qnorm_weight", "bf16", {header.r}),
      expect_row("kvnorm_weight", "bf16", {header.l}),
      expect_row("sink", "f32", {header.a}),
      expect_row("indexer_wqb_weight", "f8e4m3", {index_width, header.r}),
      expect_row("indexer_wqb_scale", "f8e8m0",
                 {index_width / kGroup, header.r / kGroup}),
      expect_row("indexer_weights_proj", "bf16", {header.h, header.d}),
      expect_row("indexer_wk", "bf16", {header.i, header.l}),
      expect_row("indexer_k_norm", "bf16", {header.i}),
      expect_row("compressor_wkv", "bf16", {header.l, header.d}),
      expect_row("compressor_norm", "bf16", {header.l}),
      expect_row("hc_fn", "", {kMix, kH * header.d}, true),
      expect_row("hc_scale", "", {3}, true),
      expect_row("hc_base", "", {kMix}, true),
      expect_row("attn_norm", "bf16", {header.d}),
  };
}

std::vector<RowExpect> convert_rows(const Header& header) {
  const std::size_t q = header.a * header.l;
  const std::size_t middle = header.g * header.o;
  const std::size_t group_k = q / header.g;
  return {expect_row("woa_weight", "f8e4m3", {middle, group_k}),
          expect_row("woa_scale", "f8e8m0",
                     {middle / kGroup, group_k / kGroup})};
}

std::vector<RowExpect> run_prefix_rows(const Header& header) {
  std::vector<RowExpect> rows = attention_rows(header);
  rows.push_back(expect_row("gate_weight", "bf16",
                            {header.ffn_e, header.d}));
  rows.push_back(expect_row("gate_bias", "f32", {header.ffn_e}));
  return rows;
}

std::vector<RowExpect> run_suffix_rows(const Header& header) {
  const std::size_t i = header.ffn_i, d = header.d, e = header.ffn_e;
  std::vector<RowExpect> rows;
  rows.push_back(expect_row("hc_ffn_fn", "", {kMix, kH * d}, true));
  rows.push_back(expect_row("hc_ffn_base", "", {kMix}, true));
  rows.push_back(expect_row("hc_ffn_scale", "", {3}, true));
  rows.push_back(expect_row("ffn_norm", "bf16", {d}));
  rows.push_back(expect_row("shared_w1_weight", "f8e4m3", {i, d}));
  rows.push_back(expect_row("shared_w1_scale", "f8e8m0",
                            {i / kGroup, d / kGroup}));
  rows.push_back(expect_row("shared_w2_weight", "f8e4m3", {d, i}));
  rows.push_back(expect_row("shared_w2_scale", "f8e8m0",
                            {d / kGroup, i / kGroup}));
  rows.push_back(expect_row("shared_w3_weight", "f8e4m3", {i, d}));
  rows.push_back(expect_row("shared_w3_scale", "f8e8m0",
                            {i / kGroup, d / kGroup}));
  for (std::size_t id = 0; id < e; ++id) {
    const std::string prefix = "expert_" + std::to_string(id) + "_";
    rows.push_back(expect_row(prefix + "w1_weight", "i8", {i, d / 2}));
    rows.push_back(expect_row(prefix + "w1_scale", "f8e8m0",
                              {i, d / kGroup}));
    rows.push_back(expect_row(prefix + "w2_weight", "i8", {d, i / 2}));
    rows.push_back(expect_row(prefix + "w2_scale", "f8e8m0",
                              {d, i / kGroup}));
    rows.push_back(expect_row(prefix + "w3_weight", "i8", {i, d / 2}));
    rows.push_back(expect_row(prefix + "w3_scale", "f8e8m0",
                              {i, d / kGroup}));
  }
  return rows;
}

void parse_row(Row& row, const std::vector<std::string_view>& fields,
               const RowExpect& expect) {
  if (fields.size() != 7 || fields[0] != "row")
    fail("protocol", "row field count or prefix mismatch");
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
  const std::size_t element = element_bytes(row.expect.dtype);
  std::size_t count = 1;
  for (const std::size_t extent : row.expect.shape)
    count = support::product(count, extent, program());
  const std::size_t wanted = support::product(count, element, program());
  if (row.length != wanted)
    fail("protocol", "row byte length mismatch at " + row.expect.key);
  if (row.offset > std::numeric_limits<std::size_t>::max() - row.length)
    fail("protocol", "row interval overflows size_t");
  if (row.offset % element != 0)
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
  const std::vector<std::uint8_t> raw =
      read_bounded(path, kMaxDescriptorBytes, "descriptor");
  if (raw.empty()) fail("protocol", "descriptor is empty");
  const std::string_view text(reinterpret_cast<const char*>(raw.data()),
                              raw.size());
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
      "op", "layer", "d", "r", "a", "l", "g", "o", "h", "i", "ffn_i",
      "ffn_e", "steps", "trace"};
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
      descriptor.header.ffn_i = size_number(value, "ffn_i");
    } else if (index == 11) {
      descriptor.header.ffn_e = size_number(value, "ffn_e");
    } else if (index == 12) {
      descriptor.header.steps = size_number(value, "steps");
    } else {
      if (value == "0") descriptor.header.trace = false;
      else if (value == "1") descriptor.header.trace = true;
      else fail("protocol", "trace must be exactly 0 or 1");
    }
  }
  validate_header(descriptor.header);

  if (descriptor.header.op == "convert-woa") {
    const std::vector<RowExpect> expected = convert_rows(descriptor.header);
    if (lines.size() != 1 + expected.size() + 1)
      fail("protocol", "convert descriptor line count does not match its op");
    descriptor.rows.resize(expected.size());
    for (std::size_t index = 0; index < expected.size(); ++index) {
      const auto fields = support::split(lines[index + 1]);
      if (fields.empty() || fields[0] != "row")
        fail("protocol", "expected a row line");
      parse_row(descriptor.rows[index], fields, expected[index]);
    }
    const auto last = support::split(lines.back());
    if (last.size() != 2 || last[0] != "output")
      fail("protocol", "convert descriptor must end with one output line");
    descriptor.output = path_from_hex(last[1]);
    return descriptor;
  }

  const std::vector<RowExpect> prefix = run_prefix_rows(descriptor.header);
  const std::vector<RowExpect> suffix = run_suffix_rows(descriptor.header);
  const std::size_t fixed_lines = 1 + prefix.size() + suffix.size();
  if (lines.size() < fixed_lines || lines.size() > fixed_lines + 1)
    fail("protocol", "run descriptor line count does not match its rows");
  descriptor.rows.reserve(prefix.size() + suffix.size() + 1);
  std::size_t line = 1;
  for (const RowExpect& expect : prefix) {
    const auto fields = support::split(lines[line]);
    if (fields.empty() || fields[0] != "row")
      fail("protocol", "expected a row line");
    Row row;
    parse_row(row, fields, expect);
    descriptor.rows.push_back(std::move(row));
    ++line;
  }
  if (line < lines.size()) {
    const auto fields = support::split(lines[line]);
    if (fields.size() == 7 && fields[0] == "row" &&
        fields[1] == "gate_bias_vl") {
      Row row;
      parse_row(row, fields, expect_row("gate_bias_vl", "f32",
                                        {descriptor.header.ffn_e}));
      descriptor.rows.push_back(std::move(row));
      descriptor.has_bias_vl = true;
      ++line;
    }
  }
  for (const RowExpect& expect : suffix) {
    if (line >= lines.size())
      fail("protocol", "run descriptor is missing a row");
    const auto fields = support::split(lines[line]);
    if (fields.empty() || fields[0] != "row")
      fail("protocol", "expected a row line");
    Row row;
    parse_row(row, fields, expect);
    descriptor.rows.push_back(std::move(row));
    ++line;
  }
  if (line != lines.size())
    fail("protocol", "run descriptor has trailing lines");
  if (descriptor.rows.size() > kMaxRows)
    fail("protocol", "descriptor row count exceeds the accepted bound");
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
  if (dtype == "f8e8m0") {
    for (const std::uint8_t code : data)
      if (code == 0xFF)
        fail("protocol", row.expect.key + " contains an E8M0 NaN");
    return;
  }
  if (dtype != "i8")
    fail("protocol", row.expect.key + " has an unsupported storage dtype");
}

// Exact FP32 widening of one mHC row: stored F32 words are copied unchanged and
// BF16 codes move into the high half without rounding.
std::vector<std::uint32_t> widened_fp32(
    const Row& row, std::span<const std::uint8_t> raw) {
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
  inputs.raw = read_bounded(path, kMaxInputBytes, "inputs");
  if (inputs.raw.size() < 16)
    fail("protocol", "inputs length is below the header");
  if (std::memcmp(inputs.raw.data(), kInputMagic.data(), kInputMagic.size()) !=
      0)
    fail("protocol", "inputs magic is not P65SEQ01");
  const auto read_u32 = [&inputs](std::size_t at) {
    return static_cast<std::uint32_t>(inputs.raw[at]) |
           (static_cast<std::uint32_t>(inputs.raw[at + 1]) << 8) |
           (static_cast<std::uint32_t>(inputs.raw[at + 2]) << 16) |
           (static_cast<std::uint32_t>(inputs.raw[at + 3]) << 24);
  };
  const std::uint32_t steps = read_u32(8);
  if (read_u32(12) != 0) fail("protocol", "inputs reserved word is not zero");
  if (static_cast<std::size_t>(steps) != header.steps)
    fail("protocol", "inputs step count differs from the descriptor");
  const std::uint64_t step_bytes =
      static_cast<std::uint64_t>(kH) * header.d * 2 +
      static_cast<std::uint64_t>(kH) * 4;
  const std::uint64_t wanted =
      16 + static_cast<std::uint64_t>(steps) * step_bytes;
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
  const std::uint64_t wanted = static_cast<std::uint64_t>(count) * 2;
  if (wanted == 0 || wanted > kMaxConvertedBytes)
    fail("protocol", "converted wo_a size is outside the accepted range");
  const std::vector<std::uint8_t> raw =
      read_bounded(path, kMaxConvertedBytes, "converted wo_a");
  if (raw.size() != wanted)
    fail("protocol", "converted wo_a length does not match the shape");
  std::vector<std::uint16_t> values(count);
  if (!raw.empty()) std::memcpy(values.data(), raw.data(), raw.size());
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
  if (fd < 0)
    fail("io", "cannot create conversion output: " +
                   std::string(std::strerror(errno)));
  std::size_t done = 0;
  bool ok = true;
  while (done < values.size()) {
    const ssize_t written =
        ::write(fd, values.data() + done, values.size() - done);
    if (written <= 0) {
      ok = false;
      break;
    }
    done += static_cast<std::size_t>(written);
  }
  if (::close(fd) != 0) ok = false;
  if (!ok) {
    ::unlink(path.c_str());
    fail("io", "cannot write conversion output");
  }
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t used, T fill) {
  if (used > values.size()) return false;
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                     values.end(), [fill](T value) { return value == fill; });
}

// Row layout differs only by the optional gate_bias_vl row.
struct RunLayout {
  std::size_t gate_weight, gate_bias, bias_vl, hc_fn, hc_base, hc_scale,
      ffn_norm, shared_w1, shared_w2, shared_w3, expert_base;
};

RunLayout run_layout(const Descriptor& descriptor) {
  RunLayout layout{};
  layout.gate_weight = 24;
  layout.gate_bias = 25;
  std::size_t at = 26;
  layout.bias_vl = at;
  if (descriptor.has_bias_vl) ++at;
  layout.hc_fn = at++;
  layout.hc_base = at++;
  layout.hc_scale = at++;
  layout.ffn_norm = at++;
  layout.shared_w1 = at;
  layout.shared_w2 = at + 2;
  layout.shared_w3 = at + 4;
  at += 6;
  layout.expert_base = at;
  return layout;
}

std::string convert_woa(const Descriptor& descriptor) {
  const Header& header = descriptor.header;
  FileSet files;
  for (const Row& row : descriptor.rows) files.add(row.path);
  files.validate_total();
  std::array<std::span<const std::uint8_t>, 2> raw;
  for (std::size_t index = 0; index < raw.size(); ++index) {
    const Row& row = descriptor.rows[index];
    const support::Descriptor value{files.index(row.path), row.offset,
                                    row.length};
    raw[index] = bytes_at(files, value, row.expect.key);
    validate_payload(row, raw[index]);
  }
  const std::size_t m = header.g * header.o;
  const std::size_t k = (header.a * header.l) / header.g;
  std::vector<std::uint16_t> output(m * k, 0);
  const std::array<std::size_t, 2> code_shape{m, k};
  const std::array<std::size_t, 2> scale_shape{m / kGroup, k / kGroup};
  const support::Outcome outcome = support::guarded(
      [&] {
        quant::dequantize_fp8_weights(
            raw[0], std::span<const std::size_t>(code_shape), raw[1],
            std::span<const std::size_t>(scale_shape),
            std::span<std::uint16_t>(output));
      },
      program());
  if (outcome.kind != support::Outcome::ok)
    fail("executor", "wo_a conversion: " + outcome.message);
  for (std::size_t index = 0; index < output.size(); ++index)
    if (!finite_bf16(output[index]))
      fail("executor", "wo_a conversion produced a non-finite BF16 at index " +
                           std::to_string(index) + " bits=" +
                           hex_fixed(output[index], 4));
  write_all_exclusive(
      descriptor.output,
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
  const std::size_t g = header.g, o = header.o, ih = header.h, ii = header.i;
  const std::size_t ffn_i = header.ffn_i, ffn_e = header.ffn_e;
  const std::size_t q_count = a * l;
  const std::size_t middle = g * o;
  const std::size_t group_k = q_count / g;
  const std::size_t index_width = ih * ii;
  const bool public_shape = is_public_attention(header);

  FileSet files;
  for (const Row& row : descriptor.rows) files.add(row.path);
  files.validate_total();

  const std::size_t row_count = descriptor.rows.size();
  std::vector<std::span<const std::uint8_t>> codes(row_count);
  std::vector<std::vector<std::uint16_t>> halves(row_count);
  std::vector<std::vector<std::uint32_t>> words(row_count);
  for (std::size_t index = 0; index < row_count; ++index) {
    const Row& row = descriptor.rows[index];
    const support::Descriptor value{files.index(row.path), row.offset,
                                    row.length};
    const auto raw = bytes_at(files, value, row.expect.key);
    validate_payload(row, raw);
    if (row.expect.flexible_dtype) {
      words[index] = widened_fp32(row, raw);
    } else if (row.expect.dtype == "bf16") {
      halves[index] = copy16(raw, row.expect.key);
    } else if (row.expect.dtype == "f32") {
      words[index] = copy32(raw, row.expect.key);
    } else {
      codes[index] = raw;
    }
  }

  const std::size_t converted_count =
      support::product(middle, group_k, program());
  const std::vector<std::uint16_t> converted =
      read_converted(converted_path, converted_count);
  const Inputs inputs = read_inputs(inputs_path, header);
  const RunLayout layout = run_layout(descriptor);

  const auto half = [&](std::size_t index) {
    return std::span<const std::uint16_t>(halves[index].data(),
                                          halves[index].size());
  };
  const auto word = [&](std::size_t index) {
    return std::span<const std::uint32_t>(words[index].data(),
                                          words[index].size());
  };

  const core::HcParams attention_hc{d, word(20), word(21), word(22)};
  const attn::Ratio1KvParams kv{half(18), half(19), half(16), half(17)};
  const attn::Ratio1AttentionParams attention_params{
      {quant::Fp8Matrix{r, d, codes[0], codes[1]},
       quant::Fp8Matrix{q_count, r, codes[2], codes[3]},
       quant::Fp8Matrix{l, d, codes[4], codes[5]},
       half(10), half(11)},
      {quant::Fp8Matrix{index_width, r, codes[13], codes[14]}, half(15)},
      {core::Bf16GroupedMatrix{g, o, group_k,
                               std::span<const std::uint16_t>(converted)},
       quant::Fp8Matrix{d, middle, codes[8], codes[9]}},
      word(12)};
  const attn::Ratio1AttentionSublayerParams attention{
      attention_hc, half(23), {kv, attention_params}};

  std::vector<core::RoutedExpert> experts(ffn_e);
  for (std::size_t id = 0; id < ffn_e; ++id) {
    const std::size_t at = layout.expert_base + id * 6;
    experts[id] = {{ffn_i, d, codes[at], codes[at + 1]},
                   {d, ffn_i, codes[at + 2], codes[at + 3]},
                   {ffn_i, d, codes[at + 4], codes[at + 5]}};
  }
  const df::quant::SharedExpertMatrix shared_w1{
      ffn_i, d, codes[layout.shared_w1], codes[layout.shared_w1 + 1]};
  const df::quant::SharedExpertMatrix shared_w2{
      d, ffn_i, codes[layout.shared_w2], codes[layout.shared_w2 + 1]};
  const df::quant::SharedExpertMatrix shared_w3{
      ffn_i, d, codes[layout.shared_w3], codes[layout.shared_w3 + 1]};
  const std::optional<std::span<const std::uint32_t>> bias_vl =
      descriptor.has_bias_vl
          ? std::optional<std::span<const std::uint32_t>>(word(layout.bias_vl))
          : std::nullopt;
  const std::span<const core::RoutedExpert> expert_span(experts);
  const core::FfnParams ffn{
      {d, word(layout.hc_fn), word(layout.hc_scale), word(layout.hc_base)},
      half(layout.ffn_norm),
      {ffn_e, d, half(layout.gate_weight)},
      word(layout.gate_bias),
      expert_span,
      shared_w1,
      shared_w2,
      shared_w3,
      false,
      bias_vl};

  const block::Ratio1BlockParams params{attention, ffn};
  const ckpt::Shape shape{d, r, a, l, g, o, ih, ii};
  const detail::Ratio1AttentionShape attention_shape{d, r, a, l, g, o, ih, ii};
  const std::uint32_t steps = static_cast<std::uint32_t>(header.steps);

  ckpt::Workspace storage(shape, ffn_i, ffn_e, steps);
  block::Ratio1BlockWorkspace work = storage.view();
  attn::Ratio1AttentionRuntimeState& state = storage.state();

  const std::size_t main_stride = l / 2;
  const std::size_t main_scale_stride = l / 16;
  const std::size_t index_stride = ii / 2;
  const std::size_t index_scale_stride = ii / 32;

  const std::array<const void*, 5> state_pointers = {
      state.compressed.main_packed.data(), state.compressed.main_scales.data(),
      state.compressed.index_packed.data(),
      state.compressed.index_scales.data(), state.swa_bf16.data()};
  const std::array<std::size_t, 5> state_sizes = {
      state.compressed.main_packed.size(), state.compressed.main_scales.size(),
      state.compressed.index_packed.size(),
      state.compressed.index_scales.size(), state.swa_bf16.size()};

  std::string response(kVersion);
  response += " response op=run layer=";
  response += std::to_string(kLayer);
  response += " d=" + std::to_string(d);
  response += " r=" + std::to_string(r);
  response += " a=" + std::to_string(a);
  response += " l=" + std::to_string(l);
  response += " g=" + std::to_string(g);
  response += " o=" + std::to_string(o);
  response += " h=" + std::to_string(ih);
  response += " i=" + std::to_string(ii);
  response += " ffn_i=" + std::to_string(ffn_i);
  response += " ffn_e=" + std::to_string(ffn_e);
  response += " steps=" + std::to_string(header.steps);
  response += " trace=";
  response += trace_requested ? "1" : "0";
  response += '\n';

  for (std::size_t step = 0; step < header.steps; ++step) {
    const std::uint32_t position = static_cast<std::uint32_t>(step);
    const std::size_t rows_before = step;
    const std::size_t next_rows = step + 1;
    const std::size_t local_after = std::min<std::size_t>(
        next_rows, attn::kRatio1AttentionWindow - 1);

    const std::span<const std::uint16_t> residual(
        inputs.residual.data() + step * kH * d, kH * d);
    const std::span<const std::uint32_t> incoming_pre(
        inputs.incoming_pre.data() + step * kH, kH);
    const std::vector<std::uint16_t> residual_snapshot(residual.begin(),
                                                       residual.end());
    const std::vector<std::uint32_t> incoming_snapshot(incoming_pre.begin(),
                                                       incoming_pre.end());

    const std::vector<std::uint8_t> before_main(
        state.compressed.main_packed.begin(),
        state.compressed.main_packed.begin() +
            static_cast<std::ptrdiff_t>(rows_before * main_stride));
    const std::vector<std::uint8_t> before_main_scales(
        state.compressed.main_scales.begin(),
        state.compressed.main_scales.begin() +
            static_cast<std::ptrdiff_t>(rows_before * main_scale_stride));
    const std::vector<std::uint8_t> before_index(
        state.compressed.index_packed.begin(),
        state.compressed.index_packed.begin() +
            static_cast<std::ptrdiff_t>(rows_before * index_stride));
    const std::vector<std::uint8_t> before_index_scales(
        state.compressed.index_scales.begin(),
        state.compressed.index_scales.begin() +
            static_cast<std::ptrdiff_t>(rows_before * index_scale_stride));

    const block::Ratio1BlockBuffers out = storage.out(position);
    block::detail::Ratio1BlockTrace trace = storage.trace();
    block::Ratio1BlockResult result{};

    const support::Outcome outcome = support::guarded(
        [&] {
          if (public_shape && !trace_requested) {
            result = block::ratio1_block_step(residual, incoming_pre, position,
                                              state, params, work, out);
          } else {
            result = block::detail::evaluate_ratio1_block_step(
                residual, incoming_pre, position, state, params, work, out,
                trace_requested ? &trace : nullptr, attention_shape, ffn_i,
                ffn_e, kDefaultBudget);
          }
        },
        program());
    if (outcome.kind != support::Outcome::ok)
      fail(support::kind_name(outcome.kind),
           "ratio-1 block: " + outcome.message);

    if (std::vector<std::uint16_t>(residual.begin(), residual.end()) !=
        residual_snapshot)
      fail("executor", "block changed the input residual");
    if (std::vector<std::uint32_t>(incoming_pre.begin(), incoming_pre.end()) !=
        incoming_snapshot)
      fail("executor", "block changed the input pre");
    if (state.compressed.main_packed.data() != state_pointers[0] ||
        state.compressed.main_scales.data() != state_pointers[1] ||
        state.compressed.index_packed.data() != state_pointers[2] ||
        state.compressed.index_scales.data() != state_pointers[3] ||
        state.swa_bf16.data() != state_pointers[4] ||
        state.compressed.main_packed.size() != state_sizes[0] ||
        state.compressed.main_scales.size() != state_sizes[1] ||
        state.compressed.index_packed.size() != state_sizes[2] ||
        state.compressed.index_scales.size() != state_sizes[3] ||
        state.swa_bf16.size() != state_sizes[4])
      fail("executor", "block replaced a state span descriptor");
    if (state.next_position != position + 1u)
      fail("executor", "block did not advance next_position");
    if (state.compressed.main_packed.size() < next_rows * main_stride ||
        state.compressed.main_scales.size() <
            next_rows * main_scale_stride ||
        state.compressed.index_packed.size() < next_rows * index_stride ||
        state.compressed.index_scales.size() <
            next_rows * index_scale_stride ||
        state.swa_bf16.size() < local_after * l)
      fail("executor", "state capacity is short of its progress");

    if (!std::equal(before_main.begin(), before_main.end(),
                    state.compressed.main_packed.begin()) ||
        !std::equal(before_main_scales.begin(), before_main_scales.end(),
                    state.compressed.main_scales.begin()) ||
        !std::equal(before_index.begin(), before_index.end(),
                    state.compressed.index_packed.begin()) ||
        !std::equal(before_index_scales.begin(), before_index_scales.end(),
                    state.compressed.index_scales.begin()))
      fail("executor", "block changed a committed state prefix");

    if (result.current_kv_bf16.data() != out.current_kv_bf16.data() ||
        result.current_kv_bf16.size() != out.current_kv_bf16.size() ||
        result.selection.selected.data() != out.selected.data() ||
        result.selection.selected.size() != out.selected.size() ||
        result.selection.pool.blocks.data() != out.candidate_blocks.data() ||
        result.selection.pool.blocks.size() != out.candidate_blocks.size())
      fail("executor", "block descriptors do not borrow the formal output");
    if (result.selection.pool.position != position ||
        result.selection.pool.visible_rows != next_rows)
      fail("executor", "block published the wrong pool metadata");
    for (const std::uint16_t bits : result.current_kv_bf16)
      if (!finite_bf16(bits))
        fail("executor", "successful current KV is not finite");
    for (const std::uint32_t bits : result.next_pre_bits)
      if (!finite_bf32(bits))
        fail("executor", "successful next pre is not finite");
    for (std::size_t index = 0; index < kH * d; ++index)
      if (nan_bf16(out.residual_bf16[index]))
        fail("executor", "successful residual contains a NaN");

    if (!tail_is(storage.residual(), kH * d, ckpt::kFill16) ||
        !tail_is(storage.current(), l, ckpt::kFill16) ||
        !tail_is(storage.selected(), out.selected.size(), ckpt::kFillI32) ||
        !tail_is(storage.blocks(), out.candidate_blocks.size(),
                 ckpt::kFillI32) ||
        !tail_is(storage.attention_residual(), kH * d, ckpt::kFill16))
      fail("executor", "block wrote an unused formal output tail");
    if (!tail_is(storage.trace_residual(), kH * d, ckpt::kFill16) ||
        !tail_is(storage.trace_pre(), kH, ckpt::kFill32))
      fail("executor", "block wrote an unused observation tail");
    if (!trace_requested &&
        !(std::all_of(storage.trace_residual().begin(),
                      storage.trace_residual().end(),
                      [](std::uint16_t value) {
                        return value == ckpt::kFill16;
                      }) &&
          std::all_of(storage.trace_pre().begin(), storage.trace_pre().end(),
                      [](std::uint32_t value) {
                        return value == ckpt::kFill32;
                      })))
      fail("executor", "ordinary block wrote observations");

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
      emit(line, "attention_residual_bf16",
           std::span<const std::uint16_t>(trace.attention_residual_bf16.data(),
                                          kH * d),
           2);
      emit(line, "attention_pre_bits",
           std::span<const std::uint32_t>(trace.attention_pre_bits.data(), kH),
           8);
    }
    response += line;
    response += '\n';
  }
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
      output = run(descriptor, inputs_path, converted_path, trace_text == "1");
    } else {
      fail("protocol", "operation must be convert-woa or run");
    }
  } catch (const std::exception& error) {
    fail("executor", std::string("unexpected failure: ") + error.what());
  }
  if (_mm_getcsr() != initial)
    fail("environment", "process changed MXCSR");
  std::cout << output;
  std::cout.flush();
  if (!std::cout) fail("io", "response stdout write/flush failed");
  return 0;
}
