// P0074/P0076 test-only checkpoint executor for the layer.20 decoder prefix.
// The harness owns only the read-only weight mapping, the input stream and the
// small-shape initial state; the production session owns every cross-layer
// state, workspace and borrowed result. Each step feeds one real H*D residual
// and H incoming pre through the requested layer prefix and reports the
// same-step private observations.
//
// Legacy wire p0074-decoder-group-ckpt-v1 keeps the original four-layer group:
//   head <protocol> op=<run-group|convert-woa> layer=<20..23> d=<D> r=<R>
//        a=<A> l=<L> g=<G> o=<O> h=<H> i=<I> ffn_i=<I> ffn_e=<E> steps=<1..63>
// Extended wire p0076-decoder-forward-ckpt-v1 carries a layer count:
//   head <protocol> op=<run-decoder|convert-woa> layer=<20..39>
//        layers=<4|6|20> d=<D> ... steps=<1..63>
//   row <key> <dtype> <dims> <absolute-path-as-hex> <offset> <length>
//   output <new-absolute-path-as-hex>           (conversion only)
// Run rows repeat per layer in ascending order: Attention projections (with the
// converted per-layer wo_a), mHC/norm and the shared FFN table. Full layers add
// the compressor and complete indexer; Reindex layers add only the indexer
// query and weights projection. Conversion descriptors carry only the two raw
// wo_a rows and name their layer in the head.
//   inputs: "P74GRP01"/"P76DEC01", u32 steps, u32 zero, then per step H*D
//           residual BF16 words and H incoming-pre FP32 words, little endian.
//   seed (private small shapes only): "P74SEED1"/"P76SEED1", u32 position,
//           u32 window rows, one BF16 window per layer, then main/index packed
//           and scale bytes.
//   run success: one "<protocol> response ..." line, then per step
//   "<protocol> step <i> ; group_next= ; main_packed= ; main_scales=
//    ; index_packed= ; index_scales= ; selected= ; candidate_blocks=
//    ; l<N>_next= ; l<N>_swa_bf16= ; l<N>_residual_bf16=
//    ; l<N>_current_kv_bf16= ; l<N>_next_pre_bits= (for each layer)
//    ; final_residual_bf16= ; final_next_pre_bits=". The extended wire adds
//    ; l<N>_selected= and l<N>_candidate_blocks= after each layer's pre line.
// Descriptor, material, protocol and environment faults exit 2 with empty
// stdout.

#include "../core/ckpt_exec_support.h"

#include "df/block/decoder_group.h"
#include "df/attn/candidate_pool.h"
#include "df/quant/dequant.h"
#include "decoder_group_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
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
namespace block = df::block;
namespace core = df::core;
namespace detail = df::block::detail;
namespace quant = df::quant;
namespace support = df::test::ckpt;

constexpr std::string_view kProgram = "ratio1_reuse_block_ckpt_exec";
constexpr std::string_view kVersion = "p0074-decoder-group-ckpt-v1";
constexpr std::string_view kExtendedVersion = "p0076-decoder-forward-ckpt-v1";
constexpr std::string_view kInputMagic = "P74GRP01";
constexpr std::string_view kExtendedInputMagic = "P76DEC01";
constexpr std::string_view kSeedMagic = "P74SEED1";
constexpr std::string_view kExtendedSeedMagic = "P76SEED1";
constexpr std::size_t kGroup = 32;
constexpr std::size_t kH = core::kMhcCopies;
constexpr std::size_t kMix = core::kMhcMixCount;
constexpr std::size_t kWindow = attn::kRatio1AttentionWindow;
constexpr std::size_t kLegacyLayers = 4;
constexpr std::size_t kFirstLayer = 20;
constexpr std::size_t kReindexFirstLayer = 24;
constexpr std::size_t kReindexStride = 4;
constexpr std::size_t kMinSteps = 1;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxDescriptorBytes = std::size_t{16} << 20;
constexpr std::size_t kMaxInputBytes = std::size_t{1} << 23;
constexpr std::size_t kMaxSeedBytes = std::size_t{1} << 23;

[[noreturn]] void fail(std::string_view kind, const std::string& detail) {
  support::die(std::string(kProgram), std::string(kind) + ": " + detail);
}

std::string program() { return std::string(kProgram); }

std::string layer_key(std::size_t layer, std::string_view name) {
  return "l" + std::to_string(layer) + "_" + std::string(name);
}

struct Header {
  std::string op;
  std::size_t layer = 0;
  std::size_t layers = kLegacyLayers;
  bool extended = false;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0, h = 0, i = 0;
  std::size_t ffn_i = 0, ffn_e = 0;
  std::size_t steps = 0;
};

// Model layer layout inside the decoding prefix: layer.20 is Full,
// 24/28/32/36 are Reindex, every other layer is Reuse.
bool is_reindex_layer(std::size_t layer) {
  return layer >= kReindexFirstLayer &&
         (layer - kReindexFirstLayer) % kReindexStride == 0;
}

struct RowExpect {
  std::string key;
  std::string dtype;
  std::vector<std::size_t> shape;
};

struct Row {
  RowExpect expect;
  std::size_t slot = 0;
  std::string path;
  std::size_t offset = 0;
  std::size_t length = 0;
};

struct Descriptor {
  Header header;
  std::vector<Row> rows;
  std::string output;
};

bool is_conversion(std::string_view op) { return op == "convert-woa"; }

bool is_run(std::string_view op) {
  return op == "run-group" || op == "run-decoder";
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
  if (!is_run(header.op) && !is_conversion(header.op))
    fail("protocol", "op is not a run or convert-woa");
  if (header.extended) {
    if (header.op == "run-group")
      fail("protocol", "run-group is only valid on the legacy wire");
    if (header.layers != 4 && header.layers != 6 && header.layers != 20)
      fail("protocol", "extended wire layer count must be 4, 6 or 20");
  } else {
    if (header.op == "run-decoder")
      fail("protocol", "run-decoder is only valid on the extended wire");
    header.layers = kLegacyLayers;
  }
  if (is_run(header.op)) {
    if (header.layer != kFirstLayer)
      fail("protocol", "a run must name layer.20");
  } else {
    if (header.layer < kFirstLayer ||
        header.layer >= kFirstLayer + header.layers)
      fail("protocol", "convert-woa layer is outside the declared prefix");
    if (header.steps != 1) fail("protocol", "conversion requires steps=1");
  }
  if (header.d == 0 || header.r == 0 || header.a == 0 || header.l == 0 ||
      header.g == 0 || header.o == 0 || header.h == 0 || header.i == 0 ||
      header.ffn_i == 0 || header.ffn_e == 0)
    fail("shape", "every shape dimension must be positive");
  if (header.ffn_i % kGroup != 0 || header.ffn_i > 2304 ||
      header.ffn_e > 384)
    fail("shape", "FFN shape is outside the certified table");
  if (is_public_shape(header) &&
      (header.ffn_i != 2304 || header.ffn_e != 384))
    fail("shape", "the public shape requires the full FFN shape");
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
    const std::size_t value = static_cast<std::size_t>(
        support::integer(part, 10, "shape dimension", program()));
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

std::size_t product(const std::vector<std::size_t>& shape) {
  std::size_t result = 0;
  for (const std::size_t extent : shape) {
    if (extent != 0 && result > std::numeric_limits<std::size_t>::max() / extent)
      fail("protocol", "row length overflows");
    result = result == 0 ? extent : result * extent;
  }
  return result;
}

std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0)
    fail("protocol", "path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const auto value = static_cast<unsigned>(
        support::integer(text.substr(index, 2), 16, "path byte", program()));
    if (value == 0) fail("protocol", "path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  if (path.front() != '/') fail("protocol", "path must be absolute");
  return path;
}

RowExpect expect_row(std::string key, std::string dtype,
                     std::vector<std::size_t> shape) {
  return {std::move(key), std::move(dtype), std::move(shape)};
}

std::vector<RowExpect> attention_rows(const Header& h, std::size_t layer) {
  const std::size_t q = h.a * h.l;
  const std::size_t middle = h.g * h.o;
  const std::size_t group_k = q / h.g;
  const std::size_t index_width = h.h * h.i;
  std::vector<RowExpect> rows;
  const auto add = [&rows, layer](std::string_view name, std::string dtype,
                                  std::vector<std::size_t> shape) {
    rows.push_back(expect_row(layer_key(layer, name), std::move(dtype),
                              std::move(shape)));
  };
  add("wqa_weight", "f8e4m3", {h.r, h.d});
  add("wqa_scale", "f8e8m0", {h.r / kGroup, h.d / kGroup});
  add("wqb_weight", "f8e4m3", {q, h.r});
  add("wqb_scale", "f8e8m0", {q / kGroup, h.r / kGroup});
  add("wkv_weight", "f8e4m3", {h.l, h.d});
  add("wkv_scale", "f8e8m0", {h.l / kGroup, h.d / kGroup});
  add("wob_weight", "f8e4m3", {h.d, middle});
  add("wob_scale", "f8e8m0", {h.d / kGroup, middle / kGroup});
  add("woa_bf16", "bf16", {middle, group_k});
  add("qnorm_weight", "bf16", {h.r});
  add("kvnorm_weight", "bf16", {h.l});
  add("sink", "f32", {h.a});
  if (layer == kFirstLayer) {
    add("indexer_wqb_weight", "f8e4m3", {index_width, h.r});
    add("indexer_wqb_scale", "f8e8m0",
        {index_width / kGroup, h.r / kGroup});
    add("indexer_weights_proj", "bf16", {h.h, h.d});
    add("indexer_wk", "bf16", {h.i, h.l});
    add("indexer_k_norm", "bf16", {h.i});
    add("compressor_wkv", "bf16", {h.l, h.d});
    add("compressor_norm", "bf16", {h.l});
  } else if (is_reindex_layer(layer)) {
    add("indexer_wqb_weight", "f8e4m3", {index_width, h.r});
    add("indexer_wqb_scale", "f8e8m0",
        {index_width / kGroup, h.r / kGroup});
    add("indexer_weights_proj", "bf16", {h.h, h.d});
  }
  add("hc_attn_fn", "", {kMix, kH * h.d});
  add("hc_attn_scale", "", {3});
  add("hc_attn_base", "", {kMix});
  add("attn_norm", "bf16", {h.d});
  return rows;
}

std::vector<RowExpect> ffn_rows(const Header& h, std::size_t layer) {
  const std::size_t d = h.d, fi = h.ffn_i, fe = h.ffn_e;
  std::vector<RowExpect> rows;
  const auto add = [&rows, layer](std::string_view name, std::string dtype,
                                  std::vector<std::size_t> shape) {
    rows.push_back(expect_row(layer_key(layer, name), std::move(dtype),
                              std::move(shape)));
  };
  add("gate_weight", "bf16", {fe, d});
  add("gate_bias", "f32", {fe});
  add("gate_bias_vl", "f32", {fe});
  add("hc_ffn_fn", "", {kMix, kH * d});
  add("hc_ffn_base", "", {kMix});
  add("hc_ffn_scale", "", {3});
  add("ffn_norm", "bf16", {d});
  add("shared_w1_weight", "f8e4m3", {fi, d});
  add("shared_w1_scale", "f8e8m0", {fi / kGroup, d / kGroup});
  add("shared_w2_weight", "f8e4m3", {d, fi});
  add("shared_w2_scale", "f8e8m0", {d / kGroup, fi / kGroup});
  add("shared_w3_weight", "f8e4m3", {fi, d});
  add("shared_w3_scale", "f8e8m0", {fi / kGroup, d / kGroup});
  for (std::size_t id = 0; id < fe; ++id) {
    const std::string prefix = "expert_" + std::to_string(id) + "_";
    add(prefix + "w1_weight", "i8", {fi, d / 2});
    add(prefix + "w1_scale", "f8e8m0", {fi, d / kGroup});
    add(prefix + "w2_weight", "i8", {d, fi / 2});
    add(prefix + "w2_scale", "f8e8m0", {d, fi / kGroup});
    add(prefix + "w3_weight", "i8", {fi, d / 2});
    add(prefix + "w3_scale", "f8e8m0", {fi, d / kGroup});
  }
  return rows;
}

std::vector<RowExpect> run_rows(const Header& h) {
  std::vector<RowExpect> rows;
  for (std::size_t layer = kFirstLayer; layer < kFirstLayer + h.layers;
       ++layer) {
    const std::vector<RowExpect> attention = attention_rows(h, layer);
    const std::vector<RowExpect> ffn = ffn_rows(h, layer);
    rows.insert(rows.end(), attention.begin(), attention.end());
    rows.insert(rows.end(), ffn.begin(), ffn.end());
  }
  return rows;
}

std::vector<RowExpect> conversion_rows(const Header& h) {
  const std::size_t q = h.a * h.l;
  const std::size_t middle = h.g * h.o;
  const std::size_t group_k = q / h.g;
  return {expect_row("woa_weight", "f8e4m3", {middle, group_k}),
          expect_row("woa_scale", "f8e8m0",
                     {middle / kGroup, group_k / kGroup})};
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
  if (fields[2] != expect.dtype && !(expect.dtype.empty() &&
                                     (fields[2] == "f32" || fields[2] == "bf16")))
    fail("protocol", "row dtype mismatch at " + expect.key);
  if (shape_csv(fields[3]) != expect.shape)
    fail("protocol", "row shape mismatch at " + expect.key);
  row.expect = expect;
  row.expect.dtype = std::string(fields[2]);
  row.path = path_from_hex(fields[4]);
  row.offset = static_cast<std::size_t>(
      support::integer(fields[5], 10, "offset", program()));
  row.length = static_cast<std::size_t>(
      support::integer(fields[6], 10, "length", program()));
  const std::size_t wanted =
      product(row.expect.shape) * element_bytes(row.expect.dtype);
  if (row.length != wanted)
    fail("protocol", "row byte length mismatch at " + row.expect.key);
  if (row.offset % element_bytes(row.expect.dtype) != 0)
    fail("protocol", "row offset breaks dtype alignment");
}

Descriptor parse_descriptor(const std::string& path) {
  const std::vector<std::uint8_t> bytes =
      read_file(path, kMaxDescriptorBytes, "descriptor");
  const std::string_view text(reinterpret_cast<const char*>(bytes.data()),
                              bytes.size());
  if (text.back() != '\n') fail("protocol", "descriptor must end with LF");
  std::vector<std::string_view> lines;
  std::size_t start = 0;
  while (start < text.size()) {
    const std::size_t end = text.find('\n', start);
    const std::string_view line = text.substr(start, end - start);
    if (line.empty()) fail("protocol", "descriptor contains an empty line");
    lines.push_back(line);
    if (end == std::string_view::npos) break;
    start = end + 1;
  }

  Descriptor descriptor;
  const auto head = support::split(lines[0]);
  if (head.size() < 3 || head[0] != "head")
    fail("protocol", "head line is missing its protocol or fields");
  const bool extended = head[1] == kExtendedVersion;
  if (!extended && head[1] != kVersion)
    fail("protocol", "head line has an unknown protocol version");
  const std::vector<std::string_view> fields = extended
      ? std::vector<std::string_view>{"op", "layer", "layers", "d", "r", "a",
                                      "l", "g", "o", "h", "i", "ffn_i",
                                      "ffn_e", "steps"}
      : std::vector<std::string_view>{"op", "layer", "d", "r", "a", "l", "g",
                                      "o", "h", "i", "ffn_i", "ffn_e",
                                      "steps"};
  if (head.size() != fields.size() + 2)
    fail("protocol", "head line has the wrong field count");
  descriptor.header.extended = extended;
  for (std::size_t index = 0; index < fields.size(); ++index) {
    const std::string_view field = head[index + 2];
    const std::size_t equal = field.find('=');
    if (equal == std::string_view::npos ||
        field.substr(0, equal) != fields[index])
      fail("protocol", "head fields are out of the fixed order");
    const std::string_view name = fields[index];
    const std::string_view value = field.substr(equal + 1);
    const auto number = [&value](std::string_view key) {
      return static_cast<std::size_t>(
          support::integer(value, 10, std::string(key), program()));
    };
    if (name == "op") {
      descriptor.header.op = std::string(value);
    } else if (name == "layer") {
      descriptor.header.layer = number(name);
    } else if (name == "layers") {
      descriptor.header.layers = number(name);
    } else if (name == "d") {
      descriptor.header.d = number(name);
    } else if (name == "r") {
      descriptor.header.r = number(name);
    } else if (name == "a") {
      descriptor.header.a = number(name);
    } else if (name == "l") {
      descriptor.header.l = number(name);
    } else if (name == "g") {
      descriptor.header.g = number(name);
    } else if (name == "o") {
      descriptor.header.o = number(name);
    } else if (name == "h") {
      descriptor.header.h = number(name);
    } else if (name == "i") {
      descriptor.header.i = number(name);
    } else if (name == "ffn_i") {
      descriptor.header.ffn_i = number(name);
    } else if (name == "ffn_e") {
      descriptor.header.ffn_e = number(name);
    } else if (name == "steps") {
      descriptor.header.steps = number(name);
    } else {
      fail("protocol", "unexpected head field");
    }
  }
  if (!extended) descriptor.header.layers = kLegacyLayers;
  validate_header(descriptor.header);

  const bool convert = is_conversion(descriptor.header.op);
  const std::vector<RowExpect> expected =
      convert ? conversion_rows(descriptor.header)
              : run_rows(descriptor.header);
  if (lines.size() != 1 + expected.size() + (convert ? 1 : 0))
    fail("protocol", "descriptor rows line count does not match its op");
  descriptor.rows.resize(expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    const auto fields = support::split(lines[index + 1]);
    if (fields.empty() || fields[0] != "row")
      fail("protocol", "expected a row line");
    descriptor.rows[index].slot = index;
    parse_row(descriptor.rows[index], fields, expected[index]);
  }
  if (convert) {
    const auto last = support::split(lines.back());
    if (last.size() != 2 || last[0] != "output")
      fail("protocol", "conversion descriptor must end with one output line");
    descriptor.output = path_from_hex(last[1]);
  }
  return descriptor;
}

std::span<const std::uint8_t> bytes(const std::vector<std::uint8_t>& values) {
  return {values.data(), values.size()};
}

std::span<const std::uint16_t> halves(const std::vector<std::uint8_t>& values) {
  if (values.size() % 2 != 0) fail("protocol", "BF16 payload is misaligned");
  return {reinterpret_cast<const std::uint16_t*>(values.data()),
          values.size() / 2};
}

std::span<const std::uint32_t> words(const std::vector<std::uint8_t>& values) {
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
    output.resize(raw.size() / 4);
    if (!raw.empty()) std::memcpy(output.data(), raw.data(), raw.size());
  } else if (row.expect.dtype == "bf16") {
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
  std::vector<std::uint16_t> residual;
  std::vector<std::uint32_t> incoming_pre;
};

std::uint32_t word_at(const std::vector<std::uint8_t>& raw, std::size_t at) {
  return static_cast<std::uint32_t>(raw[at]) |
         (static_cast<std::uint32_t>(raw[at + 1]) << 8) |
         (static_cast<std::uint32_t>(raw[at + 2]) << 16) |
         (static_cast<std::uint32_t>(raw[at + 3]) << 24);
}

Inputs read_inputs(const std::string& path, const Header& header) {
  const std::vector<std::uint8_t> raw =
      read_file(path, kMaxInputBytes, "inputs");
  if (raw.size() < 16) fail("protocol", "inputs length is below the header");
  const std::string_view magic =
      header.extended ? kExtendedInputMagic : kInputMagic;
  if (std::memcmp(raw.data(), magic.data(), magic.size()) != 0)
    fail("protocol", "inputs magic does not match the wire protocol");
  const std::uint32_t steps = word_at(raw, 8);
  if (word_at(raw, 12) != 0) fail("protocol", "inputs reserved word is not zero");
  if (steps != header.steps)
    fail("protocol", "inputs step count differs from the descriptor");
  const std::size_t residual_count = kH * header.d;
  const std::size_t step_bytes = residual_count * 2 + kH * 4;
  if (raw.size() != 16 + header.steps * step_bytes)
    fail("protocol", "inputs byte length does not match steps, H and D");
  Inputs inputs;
  inputs.residual.resize(header.steps * residual_count);
  inputs.incoming_pre.resize(header.steps * kH);
  std::size_t at = 16;
  for (std::size_t step = 0; step < header.steps; ++step) {
    std::memcpy(inputs.residual.data() + step * residual_count, raw.data() + at,
                residual_count * 2);
    at += residual_count * 2;
    std::memcpy(inputs.incoming_pre.data() + step * kH, raw.data() + at,
                kH * 4);
    at += kH * 4;
  }
  return inputs;
}

struct Seed {
  std::uint32_t position = 0;
  std::vector<std::uint16_t> window_values;
  std::vector<std::uint8_t> raw;
  std::vector<std::span<const std::uint16_t>> windows;
  std::span<const std::uint8_t> main_packed, main_scales, index_packed,
      index_scales;
};

std::unique_ptr<Seed> read_seed(const std::string& path, const Header& header) {
  auto seed = std::make_unique<Seed>();
  seed->raw = read_file(path, kMaxSeedBytes, "seed");
  const auto& raw = seed->raw;
  if (raw.size() < 16) fail("protocol", "seed length is below the header");
  const std::string_view magic =
      header.extended ? kExtendedSeedMagic : kSeedMagic;
  if (std::memcmp(raw.data(), magic.data(), magic.size()) != 0)
    fail("protocol", "seed magic does not match the wire protocol");
  seed->position = word_at(raw, 8);
  const std::uint32_t rows = word_at(raw, 12);
  if (rows != std::min<std::size_t>(seed->position, kWindow - 1))
    fail("protocol", "seed window rows do not match its position");
  const std::size_t window_count = rows * header.l;
  const std::size_t main = seed->position * (header.l / 2);
  const std::size_t main_scales = seed->position * (header.l / 16);
  const std::size_t index = seed->position * (header.i / 2);
  const std::size_t index_scales = seed->position * (header.i / 32);
  if (raw.size() != 16 + header.layers * window_count * 2 + main +
                        main_scales + index + index_scales)
    fail("protocol", "seed byte length does not match its position and shape");
  seed->window_values.resize(header.layers * window_count);
  seed->windows.resize(header.layers);
  std::size_t at = 16;
  for (std::size_t layer = 0; layer < header.layers; ++layer) {
    std::memcpy(seed->window_values.data() + layer * window_count,
                raw.data() + at, window_count * 2);
    seed->windows[layer] = {seed->window_values.data() + layer * window_count,
                            window_count};
    at += window_count * 2;
  }
  seed->main_packed = {raw.data() + at, main};
  at += main;
  seed->main_scales = {raw.data() + at, main_scales};
  at += main_scales;
  seed->index_packed = {raw.data() + at, index};
  at += index;
  seed->index_scales = {raw.data() + at, index_scales};
  return seed;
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
  if (descriptor.rows.size() != 2)
    fail("protocol", "conversion descriptor must carry exactly two rows");
  const std::vector<std::uint8_t> codes = read_interval(
      descriptor.rows[0].path, descriptor.rows[0].offset,
      descriptor.rows[0].length, descriptor.rows[0].expect.key.c_str());
  const std::vector<std::uint8_t> scales = read_interval(
      descriptor.rows[1].path, descriptor.rows[1].offset,
      descriptor.rows[1].length, descriptor.rows[1].expect.key.c_str());
  const std::size_t middle = header.g * header.o;
  const std::size_t group_k = (header.a * header.l) / header.g;
  std::vector<std::uint16_t> output(middle * group_k, 0);
  const std::array<std::size_t, 2> code_shape{middle, group_k};
  const std::array<std::size_t, 2> scale_shape{middle / kGroup,
                                               group_k / kGroup};
  const support::Outcome outcome = support::guarded(
      [&] {
        quant::dequantize_fp8_weights(
            bytes(codes), std::span<const std::size_t>(code_shape),
            bytes(scales), std::span<const std::size_t>(scale_shape),
            std::span<std::uint16_t>(output));
      },
      program());
  if (outcome.kind != support::Outcome::ok)
    fail("executor", "wo_a conversion: " + outcome.message);
  write_all_exclusive(
      descriptor.output,
      {reinterpret_cast<const std::uint8_t*>(output.data()),
       output.size() * 2});
  return "ok ; converted_bytes=" + std::to_string(output.size() * 2);
}

struct LayerStore {
  std::vector<std::uint32_t> hc_attn_fn, hc_attn_scale, hc_attn_base;
  std::vector<std::uint32_t> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
  std::vector<std::uint32_t> gate_bias, bias_vl;
  std::vector<core::RoutedExpert> experts;
  core::FfnParams ffn{};
};

std::string run(const Descriptor& descriptor, const std::string& inputs_path,
                const std::unique_ptr<Seed>& seed) {
  const Header& header = descriptor.header;
  const std::size_t count = header.layers;
  const std::size_t d = header.d, r = header.r, a = header.a, l = header.l;
  const std::size_t g = header.g, o = header.o, h = header.h, i = header.i;
  const std::size_t fi = header.ffn_i, fe = header.ffn_e;
  const std::size_t q = a * l;
  const std::size_t middle = g * o;
  const std::size_t group_k = q / g;

  std::vector<std::vector<std::uint8_t>> raw(descriptor.rows.size());
  std::map<std::string, std::size_t> index;
  for (std::size_t slot = 0; slot < descriptor.rows.size(); ++slot) {
    const Row& row = descriptor.rows[slot];
    raw[slot] = read_interval(row.path, row.offset, row.length,
                              row.expect.key.c_str());
    index.emplace(row.expect.key, slot);
  }
  const auto find = [&index, &descriptor](const std::string& key) -> const Row& {
    const auto position = index.find(key);
    if (position == index.end()) fail("internal", "missing row " + key);
    return descriptor.rows[position->second];
  };
  const auto raw_of = [&raw, &find,
                       &index](const std::string& key)
      -> const std::vector<std::uint8_t>& {
    const auto position = index.find(key);
    if (position == index.end()) fail("internal", "missing row " + key);
    (void)find;
    return raw[position->second];
  };
  const auto bf16_of = [&raw_of](const std::string& key) {
    return halves(raw_of(key));
  };
  const auto f32_of = [&raw_of](const std::string& key) {
    return words(raw_of(key));
  };
  const auto fp8 = [&raw_of](const std::string& base, std::size_t n,
                             std::size_t k) {
    return quant::Fp8Matrix{n, k, raw_of(base + "_weight"),
                            raw_of(base + "_scale")};
  };
  const auto projection = [&](const std::string& p) {
    return core::AttentionProjectionParams{
        fp8(p + "wqa", r, d), fp8(p + "wqb", q, r), fp8(p + "wkv", l, d),
        bf16_of(p + "qnorm_weight"), bf16_of(p + "kvnorm_weight")};
  };
  const auto output_projection = [&](const std::string& p) {
    return core::AttentionOutputProjectionParams{
        core::Bf16GroupedMatrix{g, o, group_k, bf16_of(p + "woa_bf16")},
        fp8(p + "wob", d, middle)};
  };

  std::vector<LayerStore> stores(count);
  for (std::size_t layer = 0; layer < count; ++layer) {
    const std::size_t id = kFirstLayer + layer;
    LayerStore& store = stores[layer];
    const std::string p = "l" + std::to_string(id) + "_";
    store.hc_attn_fn = widened_fp32(find(p + "hc_attn_fn"),
                                    raw_of(p + "hc_attn_fn"));
    store.hc_attn_scale = widened_fp32(find(p + "hc_attn_scale"),
                                       raw_of(p + "hc_attn_scale"));
    store.hc_attn_base = widened_fp32(find(p + "hc_attn_base"),
                                      raw_of(p + "hc_attn_base"));
    store.hc_ffn_fn = widened_fp32(find(p + "hc_ffn_fn"),
                                   raw_of(p + "hc_ffn_fn"));
    store.hc_ffn_base = widened_fp32(find(p + "hc_ffn_base"),
                                     raw_of(p + "hc_ffn_base"));
    store.hc_ffn_scale = widened_fp32(find(p + "hc_ffn_scale"),
                                      raw_of(p + "hc_ffn_scale"));
    store.gate_bias = widened_fp32(find(p + "gate_bias"),
                                   raw_of(p + "gate_bias"));
    store.bias_vl = widened_fp32(find(p + "gate_bias_vl"),
                                 raw_of(p + "gate_bias_vl"));
    store.experts.resize(fe);
    for (std::size_t expert = 0; expert < fe; ++expert) {
      const std::string base =
          p + "expert_" + std::to_string(expert) + "_";
      store.experts[expert] = {
          {fi, d, raw_of(base + "w1_weight"), raw_of(base + "w1_scale")},
          {d, fi, raw_of(base + "w2_weight"), raw_of(base + "w2_scale")},
          {fi, d, raw_of(base + "w3_weight"), raw_of(base + "w3_scale")}};
    }
    store.ffn = {
        core::HcParams{d, store.hc_ffn_fn, store.hc_ffn_scale,
                       store.hc_ffn_base},
        bf16_of(p + "ffn_norm"),
        core::GateMatrix{fe, d, bf16_of(p + "gate_weight")},
        store.gate_bias,
        store.experts,
        {fi, d, raw_of(p + "shared_w1_weight"), raw_of(p + "shared_w1_scale")},
        {d, fi, raw_of(p + "shared_w2_weight"), raw_of(p + "shared_w2_scale")},
        {fi, d, raw_of(p + "shared_w3_weight"), raw_of(p + "shared_w3_scale")},
        false,
        std::optional<std::span<const std::uint32_t>>(store.bias_vl)};
  }

  block::DecoderGroupWeights weights{};
  {
    const std::string p = "l" + std::to_string(kFirstLayer) + "_";
    const attn::Ratio1KvParams kv{
        bf16_of(p + "compressor_wkv"), bf16_of(p + "compressor_norm"),
        bf16_of(p + "indexer_wk"), bf16_of(p + "indexer_k_norm")};
    const attn::FullIndexerParams indexer{
        fp8(p + "indexer_wqb", h * i, r),
        bf16_of(p + "indexer_weights_proj")};
    const attn::Ratio1AttentionParams attention{
        projection(p), indexer, output_projection(p), f32_of(p + "sink")};
    const attn::Ratio1AttentionSublayerParams attention_params{
        core::HcParams{d, stores[0].hc_attn_fn, stores[0].hc_attn_scale,
                       stores[0].hc_attn_base},
        bf16_of(p + "attn_norm"),
        attn::Ratio1AttentionRuntimeParams{kv, attention}};
    weights.full = {attention_params, stores[0].ffn};
  }
  std::size_t reuse_index = 0, reindex_index = 0;
  for (std::size_t layer = 1; layer < count; ++layer) {
    const std::size_t id = kFirstLayer + layer;
    const std::string p = "l" + std::to_string(id) + "_";
    const core::HcParams hc{d, stores[layer].hc_attn_fn,
                            stores[layer].hc_attn_scale,
                            stores[layer].hc_attn_base};
    if (is_reindex_layer(id)) {
      const attn::FullIndexerParams indexer{
          fp8(p + "indexer_wqb", h * i, r),
          bf16_of(p + "indexer_weights_proj")};
      const attn::ReindexAttentionParams attention{
          projection(p), indexer, output_projection(p), f32_of(p + "sink")};
      const attn::ReindexAttentionSublayerParams attention_params{
          hc, bf16_of(p + "attn_norm"), attention};
      weights.reindex[reindex_index++] = {attention_params, stores[layer].ffn};
    } else {
      const attn::Ratio1ReuseAttentionParams attention{
          projection(p), output_projection(p), f32_of(p + "sink")};
      const attn::Ratio1ReuseAttentionSublayerParams attention_params{
          hc, bf16_of(p + "attn_norm"), attention};
      weights.reuse[reuse_index++] = {attention_params, stores[layer].ffn};
    }
  }

  const Inputs inputs = read_inputs(inputs_path, header);
  const std::uint32_t start = seed ? seed->position : 0;
  const std::uint32_t capacity = start + static_cast<std::uint32_t>(header.steps);
  std::unique_ptr<block::DecoderGroupSession> session;
  const support::Outcome created = support::guarded(
      [&] {
        session = detail::DecoderGroupAccess::create(
            weights, capacity,
            attn::detail::Ratio1AttentionShape{d, r, a, l, g, o, h, i}, fi,
            fe, 12288, count);
      },
      program());
  if (created.kind != support::Outcome::ok)
    fail("executor", "decoder group create: " + created.message);
  if (seed) {
    detail::DecoderGroupInitialState initial{};
    initial.position = seed->position;
    initial.swa_bf16 = seed->windows;
    initial.main_packed = seed->main_packed;
    initial.main_scales = seed->main_scales;
    initial.index_packed = seed->index_packed;
    initial.index_scales = seed->index_scales;
    const support::Outcome seeded = support::guarded(
        [&] { detail::DecoderGroupAccess::seed(*session, initial); }, program());
    if (seeded.kind != support::Outcome::ok)
      fail("executor", "decoder group seed: " + seeded.message);
  }

  std::string response(header.extended ? kExtendedVersion : kVersion);
  response += header.extended ? " response op=run-decoder layer="
                              : " response op=run-group layer=";
  response += std::to_string(kFirstLayer);
  if (header.extended) response += " layers=" + std::to_string(count);
  response += " d=" + std::to_string(d);
  response += " r=" + std::to_string(r);
  response += " a=" + std::to_string(a);
  response += " l=" + std::to_string(l);
  response += " g=" + std::to_string(g);
  response += " o=" + std::to_string(o);
  response += " h=" + std::to_string(h);
  response += " i=" + std::to_string(i);
  response += " ffn_i=" + std::to_string(fi);
  response += " ffn_e=" + std::to_string(fe);
  response += " steps=" + std::to_string(header.steps);
  response += '\n';

  for (std::size_t step = 0; step < header.steps; ++step) {
    const std::size_t at = step * kH * d;
    const std::span<const std::uint16_t> residual(
        inputs.residual.data() + at, kH * d);
    const std::span<const std::uint32_t> incoming_pre(
        inputs.incoming_pre.data() + step * kH, kH);
    block::DecoderGroupStepResult result{};
    const support::Outcome stepped = support::guarded(
        [&] { result = session->step(residual, incoming_pre); }, program());
    if (stepped.kind != support::Outcome::ok)
      fail("executor", "step " + std::to_string(step) + ": " + stepped.message);
    if (!session->valid() ||
        session->next_position() != start + step + 1)
      fail("executor", "step " + std::to_string(step) +
                           " did not publish a valid next position");

    detail::DecoderGroupObservation observed{};
    const support::Outcome seen = support::guarded(
        [&] { observed = detail::DecoderGroupAccess::observe(*session); },
        program());
    if (seen.kind != support::Outcome::ok)
      fail("executor", "step " + std::to_string(step) +
                           " observe: " + seen.message);
    if (observed.layers.size() != count)
      fail("executor", "step " + std::to_string(step) +
                           " observation layer count differs");
    const auto& last = observed.layers[count - 1];
    if (result.residual_bf16.size() != last.residual_bf16.size() ||
        !std::equal(result.residual_bf16.begin(), result.residual_bf16.end(),
                    last.residual_bf16.begin()))
      fail("executor", "step " + std::to_string(step) +
                           " public residual differs from the observed final layer");
    if (result.next_pre_bits != last.next_pre_bits)
      fail("executor", "step " + std::to_string(step) +
                           " public pre differs from the observed final layer");

    std::string line(header.extended ? kExtendedVersion : kVersion);
    line += " step " + std::to_string(step);
    line += " ; group_next=" + std::to_string(session->next_position());
    support::segment(line, "main_packed", observed.main_packed, 1);
    support::segment(line, "main_scales", observed.main_scales, 1);
    support::segment(line, "index_packed", observed.index_packed, 1);
    support::segment(line, "index_scales", observed.index_scales, 1);
    support::segment(line, "selected", observed.selected, 4);
    support::segment(line, "candidate_blocks", observed.candidate_blocks, 4);
    for (std::size_t layer = 0; layer < count; ++layer) {
      const std::size_t id = kFirstLayer + layer;
      const auto& value = observed.layers[layer];
      line += " ; " + layer_key(id, "next") + "=" +
              std::to_string(value.next_position);
      support::segment(line, layer_key(id, "swa_bf16"), value.swa_bf16, 2);
      support::segment(line, layer_key(id, "residual_bf16"),
                       value.residual_bf16, 2);
      support::segment(line, layer_key(id, "current_kv_bf16"),
                       value.current_kv_bf16, 2);
      support::segment(line, layer_key(id, "next_pre_bits"),
                       std::span<const std::uint32_t>(value.next_pre_bits), 4);
      if (header.extended) {
        support::segment(line, layer_key(id, "selected"), value.selected, 4);
        support::segment(line, layer_key(id, "candidate_blocks"),
                         value.candidate_blocks, 4);
      }
    }
    support::segment(line, "final_residual_bf16", result.residual_bf16, 2);
    support::segment(line, "final_next_pre_bits",
                     std::span<const std::uint32_t>(result.next_pre_bits), 4);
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
  std::string descriptor_path, inputs_path, seed_path;
  bool descriptor_set = false, inputs_set = false, seed_set = false;
  for (int index = 2; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option == "--descriptor") {
      if (index + 1 >= argc || descriptor_set)
        fail("protocol", "invalid --descriptor");
      descriptor_path = argv[++index];
      if (descriptor_path.empty()) fail("protocol", "empty --descriptor");
      descriptor_set = true;
    } else if (option == "--inputs") {
      if (index + 1 >= argc || inputs_set)
        fail("protocol", "invalid --inputs");
      inputs_path = argv[++index];
      if (inputs_path.empty()) fail("protocol", "empty --inputs");
      inputs_set = true;
    } else if (option == "--seed") {
      if (index + 1 >= argc || seed_set)
        fail("protocol", "invalid --seed");
      seed_path = argv[++index];
      if (seed_path.empty()) fail("protocol", "empty --seed");
      seed_set = true;
    } else {
      fail("protocol", "unknown command-line argument");
    }
  }
  if (!descriptor_set) fail("protocol", "missing --descriptor");
  std::string output;
  try {
    const Descriptor descriptor = parse_descriptor(descriptor_path);
    if (op != descriptor.header.op)
      fail("protocol", "operation differs from the descriptor head");
    if (is_conversion(op)) {
      if (inputs_set || seed_set)
        fail("protocol", "conversion does not take --inputs or --seed");
      output = convert_woa(descriptor);
    } else if (is_run(op)) {
      if (!inputs_set) fail("protocol", "run-group requires --inputs");
      std::unique_ptr<Seed> seed;
      if (seed_set) seed = read_seed(seed_path, descriptor.header);
      output = run(descriptor, inputs_path, seed);
    } else {
      fail("protocol", "operation must be run-group or convert-woa");
    }
    if (output.empty() || output.back() != '\n') output += '\n';
  } catch (const std::exception& error) {
    fail("executor", std::string("unexpected failure: ") + error.what());
  }
  if (_mm_getcsr() != initial) fail("environment", "process changed MXCSR");
  std::cout << output;
  std::cout.flush();
  if (!std::cout) fail("io", "response stdout write/flush failed");
  return 0;
}
