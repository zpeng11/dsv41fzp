// P0077 test-only checkpoint executor for the fixed encoder layer.0..19
// session and its fixed layer.14 Full -> layer.15 Reuse pair.
//
// The harness owns only read-only weight mapping, the per-step input stream and
// the small-shape initial state; the production session owns every cross-layer
// state, workspace and borrowed result.
//
// Wire p0077-encoder-forward-ckpt-v1:
//   head <protocol> op=<run-encoder|run-pair|convert-woa> layer=<0|14>
//        layers=<20|2> d=<D> r=<R> a=<A> l=<L> g=<G> o=<O> h=<H> i=<I>
//        ffn_i=<I> ffn_e=<E> c=<C> j=<J> steps=<1..63>
//   row <key> <dtype> <dims> <absolute-path-as-hex> <offset> <length>
//   output <new-absolute-path-as-hex>           (conversion only)
// Run rows repeat per layer in ascending order: Attention projections (with the
// converted per-layer wo_a), mHC/norm, Engram weights, ratio-2 compressor and
// indexer, then the shared FFN table. Layer.0/1 use the fixed SWA shape
// (heads 64, head_dim 512, groups 8); every other layer uses the descriptor
// ratio-2 shape.
//   inputs: "P77ENC01", u32 steps, u32 zero, then per step H*D residual BF16
//           words, H incoming-pre FP32 words, C layer.1 hash ids, C layer.14
//           hash ids, the C*J/C*J/32 layer.1 row bytes and the same layer.14
//           bytes.
//   seed (whole small shapes only): "P77SEED1", u32 position, u32 layer count,
//           u32 full count, u32 zero, one BF16 window per bound layer, then per
//           bound Full layer its two pending FP32 rows and main/index history.
//   run success: one "<protocol> response ..." line, then per step
//   "<protocol> step <i> ; l<N>_next= ; l<N>_swa_bf16=
//    ; l<N>_residual_bf16= ; l<N>_next_pre_bits= ; l<N>_current_kv_bf16=
//    ; l14_collapsed_bf16= ; l14_normalized_bf16= ; l1_/l14_engram_residual_bf16=
//    ; l<N>_pending_kv= ; l<N>_pending_score= ; l<N>_main_packed=
//    ; l<N>_main_scales= ; l<N>_index_packed= ; l<N>_index_scales=
//    ; l<N>_selected= ; final_residual_bf16= ; final_next_pre_bits=".
// Descriptor, material, protocol and environment faults exit 2 with empty
// stdout.

#include "../core/ckpt_exec_support.h"

#include "df/block/encoder_group.h"
#include "df/quant/dequant.h"
#include "encoder_group_detail.h"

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
#include <optional>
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

constexpr std::string_view kProgram = "encoder_forward_ckpt_exec";
constexpr std::string_view kProtocol = "p0077-encoder-forward-ckpt-v1";
constexpr std::string_view kInputMagic = "P77ENC01";
constexpr std::string_view kSeedMagic = "P77SEED1";
constexpr std::size_t kBlock = 32;
constexpr std::size_t kH = core::kMhcCopies;
constexpr std::size_t kMix = core::kMhcMixCount;
constexpr std::size_t kWindow = attn::kSwaWindow - 1;
constexpr std::size_t kSwaHeads = 64;
constexpr std::size_t kSwaHeadDim = 512;
constexpr std::size_t kSwaGroups = 8;
constexpr std::size_t kLayers = 20;
constexpr std::size_t kPairFirst = 14;
constexpr std::size_t kMinSteps = 1;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxPrecision = 12288;

constexpr std::array<std::size_t, 3> kFullLayers{2, 8, 14};
constexpr std::array<std::size_t, 2> kEngramLayers{1, 14};

[[noreturn]] void fail(std::string_view kind, const std::string& detail) {
  support::die(std::string(kProgram), std::string(kind) + ": " + detail);
}

std::string program() { return std::string(kProgram); }

bool is_full(std::size_t layer) {
  return std::find(kFullLayers.begin(), kFullLayers.end(), layer) !=
         kFullLayers.end();
}

bool is_swa(std::size_t layer) { return layer < 2; }

bool is_engram(std::size_t layer) {
  return std::find(kEngramLayers.begin(), kEngramLayers.end(), layer) !=
         kEngramLayers.end();
}

std::size_t full_slot(std::size_t layer) {
  const auto it = std::find(kFullLayers.begin(), kFullLayers.end(), layer);
  if (it == kFullLayers.end()) fail("internal", "layer has no Full slot");
  return static_cast<std::size_t>(it - kFullLayers.begin());
}

std::size_t reuse_slot(std::size_t layer) {
  if (is_swa(layer) || is_full(layer) || layer >= kLayers)
    fail("internal", "layer has no Reuse slot");
  std::size_t slot = 0;
  for (std::size_t id = 2; id < layer; ++id) {
    if (!is_full(id) && id != 1) ++slot;
  }
  return slot;
}

std::string layer_key(std::size_t layer, std::string_view name) {
  return "l" + std::to_string(layer) + "_" + std::string(name);
}

struct Header {
  std::string op;
  std::size_t layer = 0, layers = 0;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0, h = 0, i = 0;
  std::size_t ffn_i = 0, ffn_e = 0, c = 0, j = 0, steps = 0;
};

struct Dims {
  std::size_t d, r, a, l, g, o;
};

Dims layer_dims(const Header& h, std::size_t layer) {
  if (is_swa(layer))
    return {h.d, h.r, kSwaHeads, kSwaHeadDim, kSwaGroups, h.o};
  return {h.d, h.r, h.a, h.l, h.g, h.o};
}

bool is_conversion(std::string_view op) { return op == "convert-woa"; }
bool is_pair(std::string_view op) { return op == "run-pair"; }
bool is_run(std::string_view op) {
  return op == "run-encoder" || is_pair(op);
}

std::vector<std::size_t> bound_layers(const Header& h) {
  if (is_pair(h.op)) return {kPairFirst, kPairFirst + 1};
  if (is_run(h.op)) {
    std::vector<std::size_t> layers;
    for (std::size_t layer = 0; layer < kLayers; ++layer)
      layers.push_back(layer);
    return layers;
  }
  return {h.layer};
}

struct RowExpect {
  std::string key;
  std::string dtype;
  std::vector<std::size_t> shape;
};

struct Row {
  RowExpect expect;
  std::size_t file = 0;
  std::string path;
  std::size_t offset = 0;
  std::size_t length = 0;
};

struct Descriptor {
  Header header;
  std::vector<Row> rows;
  std::string output;
};

std::vector<std::size_t> shape_csv(std::string_view text) {
  std::vector<std::size_t> values;
  std::size_t start = 0;
  while (true) {
    const std::size_t comma = text.find(',', start);
    const std::size_t stop =
        comma == std::string_view::npos ? text.size() : comma;
    const std::string_view part = text.substr(start, stop - start);
    if (part.empty()) fail("protocol", "shape contains an empty dimension");
    values.push_back(static_cast<std::size_t>(
        support::integer(part, 10, "shape dimension", program())));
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
  std::size_t result = 1;
  for (const std::size_t extent : shape) {
    if (extent != 0 && result > std::numeric_limits<std::size_t>::max() / extent)
      fail("protocol", "row length overflows");
    result *= extent;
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

void validate_header(Header& h) {
  if (!is_run(h.op) && !is_conversion(h.op))
    fail("protocol", "op is not a run or convert-woa");
  if (h.d == 0 || h.r == 0 || h.a == 0 || h.l == 0 || h.g == 0 || h.o == 0 ||
      h.h == 0 || h.i == 0 || h.ffn_i == 0 || h.ffn_e == 0 || h.c == 0 ||
      h.j == 0)
    fail("shape", "every shape dimension must be positive");
  if (h.steps < kMinSteps || h.steps > kMaxSteps)
    fail("protocol", "steps must be in [1, 63]");
  if (h.op == "run-encoder") {
    if (h.layer != 0 || h.layers != kLayers)
      fail("protocol", "run-encoder fixes layer.0..19");
  } else if (is_pair(h.op)) {
    if (h.layer != kPairFirst || h.layers != 2)
      fail("protocol", "run-pair fixes layer.14..15");
  } else {
    const bool in_range = h.layers == kLayers
                              ? h.layer < kLayers
                              : h.layer >= kPairFirst &&
                                    h.layer < kPairFirst + 2;
    if (!in_range)
      fail("protocol", "convert-woa layer is outside the declared range");
    if (h.steps != 1) fail("protocol", "conversion requires steps=1");
  }
}

RowExpect expect_row(std::string key, std::string dtype,
                     std::vector<std::size_t> shape) {
  return {std::move(key), std::move(dtype), std::move(shape)};
}

void add_fp8(std::vector<RowExpect>& rows, const std::string& base,
             std::size_t n, std::size_t k) {
  rows.push_back(expect_row(base + "_weight", "f8e4m3", {n, k}));
  rows.push_back(expect_row(base + "_scale", "f8e8m0", {n / kBlock,
                                                        k / kBlock}));
}

std::vector<RowExpect> attention_rows(const Header& h, std::size_t layer) {
  const Dims dims = layer_dims(h, layer);
  const std::size_t q = dims.a * dims.l;
  const std::size_t middle = dims.g * dims.o;
  const std::string p = "l" + std::to_string(layer) + "_";
  std::vector<RowExpect> rows;
  add_fp8(rows, p + "wqa", dims.r, dims.d);
  add_fp8(rows, p + "wqb", q, dims.r);
  add_fp8(rows, p + "wkv", dims.l, dims.d);
  add_fp8(rows, p + "wob", dims.d, middle);
  rows.push_back(expect_row(p + "woa_bf16", "bf16", {middle, q / dims.g}));
  rows.push_back(expect_row(p + "qnorm_weight", "bf16", {dims.r}));
  rows.push_back(expect_row(p + "kvnorm_weight", "bf16", {dims.l}));
  rows.push_back(expect_row(p + "sink", "f32", {dims.a}));
  if (is_full(layer)) {
    const std::size_t index_width = h.h * h.i;
    add_fp8(rows, p + "indexer_wqb", index_width, dims.r);
    rows.push_back(expect_row(p + "indexer_weights_proj", "bf16",
                              {h.h, dims.d}));
    rows.push_back(expect_row(p + "indexer_wk", "bf16", {h.i, dims.l}));
    rows.push_back(expect_row(p + "indexer_k_norm", "bf16", {h.i}));
    rows.push_back(expect_row(p + "compressor_wkv", "bf16", {dims.l, dims.d}));
    rows.push_back(expect_row(p + "compressor_wgate", "bf16",
                              {dims.l, dims.d}));
    rows.push_back(expect_row(p + "compressor_norm", "bf16", {dims.l}));
  }
  if (is_engram(layer)) {
    const std::size_t n = (kH + 1) * dims.d;
    const std::size_t k = h.c * h.j;
    rows.push_back(expect_row(p + "engram_wkv_weight", "f8e4m3", {n, k}));
    rows.push_back(expect_row(p + "engram_wkv_scale", "f8e8m0",
                              {n / kBlock, k / kBlock}));
    rows.push_back(expect_row(p + "engram_q_weight", "bf16", {kH, dims.d}));
    rows.push_back(expect_row(p + "engram_k_weight", "bf16", {kH, dims.d}));
  }
  rows.push_back(expect_row(p + "hc_attn_fn", "", {kMix, kH * dims.d}));
  rows.push_back(expect_row(p + "hc_attn_scale", "", {3}));
  rows.push_back(expect_row(p + "hc_attn_base", "", {kMix}));
  rows.push_back(expect_row(p + "attn_norm", "bf16", {dims.d}));
  return rows;
}

std::vector<RowExpect> ffn_rows(const Header& h, std::size_t layer) {
  const std::string p = "l" + std::to_string(layer) + "_";
  std::vector<RowExpect> rows;
  rows.push_back(expect_row(p + "gate_weight", "bf16", {h.ffn_e, h.d}));
  rows.push_back(expect_row(p + "gate_bias", "f32", {h.ffn_e}));
  rows.push_back(expect_row(p + "gate_bias_vl", "f32", {h.ffn_e}));
  rows.push_back(expect_row(p + "hc_ffn_fn", "", {kMix, kH * h.d}));
  rows.push_back(expect_row(p + "hc_ffn_base", "", {kMix}));
  rows.push_back(expect_row(p + "hc_ffn_scale", "", {3}));
  rows.push_back(expect_row(p + "ffn_norm", "bf16", {h.d}));
  for (std::size_t matrix = 0; matrix < 3; ++matrix) {
    const std::size_t n = matrix == 1 ? h.d : h.ffn_i;
    const std::size_t k = matrix == 1 ? h.ffn_i : h.d;
    add_fp8(rows, p + "shared_w" + std::to_string(matrix + 1), n, k);
  }
  for (std::size_t expert = 0; expert < h.ffn_e; ++expert) {
    const std::string base = p + "expert_" + std::to_string(expert) + "_";
    for (std::size_t matrix = 0; matrix < 3; ++matrix) {
      const std::size_t n = matrix == 1 ? h.d : h.ffn_i;
      const std::size_t k = matrix == 1 ? h.ffn_i : h.d;
      const std::string name = base + "w" + std::to_string(matrix + 1);
      rows.push_back(expect_row(name + "_weight", "i8", {n, k / 2}));
      rows.push_back(expect_row(name + "_scale", "f8e8m0",
                                {n, k / kBlock}));
    }
  }
  return rows;
}

std::vector<RowExpect> run_rows(const Header& h) {
  std::vector<RowExpect> rows;
  for (const std::size_t layer : bound_layers(h)) {
    auto attention = attention_rows(h, layer);
    auto ffn = ffn_rows(h, layer);
    rows.insert(rows.end(), attention.begin(), attention.end());
    rows.insert(rows.end(), ffn.begin(), ffn.end());
  }
  return rows;
}

std::vector<RowExpect> conversion_rows(const Header& h) {
  const Dims dims = layer_dims(h, h.layer);
  const std::size_t q = dims.a * dims.l;
  const std::size_t middle = dims.g * dims.o;
  return {expect_row("woa_weight", "f8e4m3", {middle, q / dims.g}),
          expect_row("woa_scale", "f8e8m0",
                     {middle / kBlock, (q / dims.g) / kBlock})};
}

Descriptor parse_descriptor(const std::string& path) {
  auto mapped = support::map_all({path});
  const std::string text(static_cast<const char*>(mapped[0].base),
                         mapped[0].size);
  if (text.empty() || text.back() != '\n')
    fail("protocol", "descriptor must end with LF");
  std::vector<std::string_view> lines;
  std::size_t start = 0;
  while (start < text.size()) {
    const std::size_t end = text.find('\n', start);
    const std::string_view line = std::string_view(text).substr(start, end - start);
    if (line.empty()) fail("protocol", "descriptor contains an empty line");
    lines.push_back(line);
    if (end == std::string::npos) break;
    start = end + 1;
  }

  Descriptor descriptor;
  const auto head = support::split(lines[0]);
  constexpr std::array<std::string_view, 16> fields{
      "op", "layer", "layers", "d", "r", "a", "l", "g", "o", "h", "i",
      "ffn_i", "ffn_e", "c", "j", "steps"};
  if (head.size() != fields.size() + 2 || head[0] != "head" ||
      head[1] != kProtocol)
    fail("protocol", "head line framing or protocol version");
  for (std::size_t index = 0; index < fields.size(); ++index) {
    const std::string_view field = head[index + 2];
    const std::size_t equal = field.find('=');
    if (equal == std::string_view::npos ||
        field.substr(0, equal) != fields[index])
      fail("protocol", "head fields are out of the fixed order");
    const std::string_view value = field.substr(equal + 1);
    const auto number = [&value](std::string_view key) {
      return static_cast<std::size_t>(
          support::integer(value, 10, std::string(key), program()));
    };
    if (fields[index] == "op") {
      descriptor.header.op = std::string(value);
    } else if (fields[index] == "layer") {
      descriptor.header.layer = number(fields[index]);
    } else if (fields[index] == "layers") {
      descriptor.header.layers = number(fields[index]);
    } else if (fields[index] == "d") {
      descriptor.header.d = number(fields[index]);
    } else if (fields[index] == "r") {
      descriptor.header.r = number(fields[index]);
    } else if (fields[index] == "a") {
      descriptor.header.a = number(fields[index]);
    } else if (fields[index] == "l") {
      descriptor.header.l = number(fields[index]);
    } else if (fields[index] == "g") {
      descriptor.header.g = number(fields[index]);
    } else if (fields[index] == "o") {
      descriptor.header.o = number(fields[index]);
    } else if (fields[index] == "h") {
      descriptor.header.h = number(fields[index]);
    } else if (fields[index] == "i") {
      descriptor.header.i = number(fields[index]);
    } else if (fields[index] == "ffn_i") {
      descriptor.header.ffn_i = number(fields[index]);
    } else if (fields[index] == "ffn_e") {
      descriptor.header.ffn_e = number(fields[index]);
    } else if (fields[index] == "c") {
      descriptor.header.c = number(fields[index]);
    } else if (fields[index] == "j") {
      descriptor.header.j = number(fields[index]);
    } else if (fields[index] == "steps") {
      descriptor.header.steps = number(fields[index]);
    }
  }
  validate_header(descriptor.header);

  const bool convert = is_conversion(descriptor.header.op);
  const std::vector<RowExpect> expected =
      convert ? conversion_rows(descriptor.header)
              : run_rows(descriptor.header);
  if (lines.size() != 1 + expected.size() + (convert ? 1 : 0))
    fail("protocol", "descriptor rows line count does not match its op");
  descriptor.rows.resize(expected.size());
  for (std::size_t index = 0; index < expected.size(); ++index) {
    const auto fields_row = support::split(lines[index + 1]);
    if (fields_row.size() != 7 || fields_row[0] != "row")
      fail("protocol", "row line framing");
    Row& row = descriptor.rows[index];
    row.expect = expected[index];
    if (fields_row[1] != row.expect.key)
      fail("protocol", "row key order or name mismatch at " + row.expect.key);
    if (fields_row[2] != row.expect.dtype &&
        !(row.expect.dtype.empty() &&
          (fields_row[2] == "f32" || fields_row[2] == "bf16")))
      fail("protocol", "row dtype mismatch at " + row.expect.key);
    row.expect.dtype = std::string(fields_row[2]);
    if (shape_csv(fields_row[3]) != row.expect.shape)
      fail("protocol", "row shape mismatch at " + row.expect.key);
    row.path = path_from_hex(fields_row[4]);
    row.offset = static_cast<std::size_t>(
        support::integer(fields_row[5], 10, "offset", program()));
    row.length = static_cast<std::size_t>(
        support::integer(fields_row[6], 10, "length", program()));
    const std::size_t wanted =
        product(row.expect.shape) * element_bytes(row.expect.dtype);
    if (row.length != wanted)
      fail("protocol", "row byte length mismatch at " + row.expect.key);
  }
  if (convert) {
    const auto last = support::split(lines.back());
    if (last.size() != 2 || last[0] != "output")
      fail("protocol", "conversion descriptor must end with one output line");
    descriptor.output = path_from_hex(last[1]);
  }
  return descriptor;
}

class RowData {
 public:
  explicit RowData(const Descriptor& descriptor) : rows_(descriptor.rows) {
    std::vector<std::string> paths;
    for (Row& row : rows_) {
      const auto found = std::find(paths.begin(), paths.end(), row.path);
      if (found == paths.end()) {
        row.file = paths.size();
        paths.push_back(row.path);
      } else {
        row.file = static_cast<std::size_t>(found - paths.begin());
      }
    }
    files_ = support::map_all(paths);
    raw_.resize(rows_.size());
    for (std::size_t index = 0; index < rows_.size(); ++index) {
      const Row& row = rows_[index];
      raw_[index] = support::copy<std::uint8_t>(
          files_, {row.file, row.offset, row.length}, row.expect.key);
      index_.emplace(row.expect.key, index);
    }
  }

  const Row& row(std::string_view key) const {
    const auto found = index_.find(std::string(key));
    if (found == index_.end()) fail("internal", "missing row " + std::string(key));
    return rows_[found->second];
  }

  std::span<const std::uint8_t> raw(std::string_view key) const {
    const auto found = index_.find(std::string(key));
    if (found == index_.end()) fail("internal", "missing row " + std::string(key));
    return raw_[found->second];
  }

  std::span<const std::uint16_t> bf16(std::string_view key) const {
    const auto values = raw(key);
    if (values.size() % 2 != 0) fail("map", std::string(key) + ": odd BF16 length");
    return {reinterpret_cast<const std::uint16_t*>(values.data()),
            values.size() / 2};
  }

  std::span<const std::uint32_t> f32(std::string_view key) const {
    const auto values = raw(key);
    if (values.size() % 4 != 0) fail("map", std::string(key) + ": odd F32 length");
    return {reinterpret_cast<const std::uint32_t*>(values.data()),
            values.size() / 4};
  }

  std::vector<std::uint32_t> widened(std::string_view key) const {
    const Row& value = row(key);
    if (value.expect.dtype == "f32") {
      const auto values = f32(key);
      return std::vector<std::uint32_t>(values.begin(), values.end());
    }
    if (value.expect.dtype == "bf16") {
      const auto values = bf16(key);
      std::vector<std::uint32_t> output(values.size());
      for (std::size_t index = 0; index < values.size(); ++index)
        output[index] = static_cast<std::uint32_t>(values[index]) << 16;
      return output;
    }
    fail("map", std::string(key) + ": no FP32 widening rule");
  }

  quant::Fp8Matrix fp8(std::string_view base, std::size_t n,
                       std::size_t k) const {
    return {n, k, raw(std::string(base) + "_weight"),
            raw(std::string(base) + "_scale")};
  }

 private:
  std::vector<Row> rows_;
  std::vector<support::MappedFile> files_;
  std::vector<std::vector<std::uint8_t>> raw_;
  std::map<std::string, std::size_t> index_;
};

struct LayerStore {
  std::vector<std::uint32_t> hc_attn_fn, hc_attn_scale, hc_attn_base;
  std::vector<std::uint32_t> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
  std::vector<core::RoutedExpert> experts;
  core::FfnParams ffn{};
  block::SwaBlockParams swa{};
  block::Ratio2BlockParams full{};
  block::Ratio2ReuseBlockParams reuse{};
};

struct OwnedWeights {
  std::vector<LayerStore> stores;
  block::EncoderGroupWeights weights{};
};

core::AttentionProjectionParams projection(const RowData& rows,
                                           const std::string& p,
                                           const Dims& dims) {
  return {rows.fp8(p + "wqa", dims.r, dims.d),
          rows.fp8(p + "wqb", dims.a * dims.l, dims.r),
          rows.fp8(p + "wkv", dims.l, dims.d),
          rows.bf16(p + "qnorm_weight"), rows.bf16(p + "kvnorm_weight")};
}

core::AttentionOutputProjectionParams output_projection(const RowData& rows,
                                                        const std::string& p,
                                                        const Dims& dims) {
  const std::size_t q = dims.a * dims.l;
  const std::size_t middle = dims.g * dims.o;
  return {{dims.g, dims.o, q / dims.g, rows.bf16(p + "woa_bf16")},
          rows.fp8(p + "wob", dims.d, middle)};
}

core::HcParams hc(const std::vector<std::uint32_t>& fn,
                  const std::vector<std::uint32_t>& scale,
                  const std::vector<std::uint32_t>& base, std::size_t d) {
  return {d, fn, scale, base};
}

block::EncoderEngramWeights engram_weights(const RowData& rows,
                                           std::size_t layer,
                                           const Header& header) {
  if (!is_engram(layer)) return {};
  const std::string p = "l" + std::to_string(layer) + "_engram_";
  const std::size_t n = (kH + 1) * header.d;
  const std::size_t k = header.c * header.j;
  return {rows.fp8(p + "wkv", n, k), rows.bf16(p + "q_weight"),
          rows.bf16(p + "k_weight")};
}

OwnedWeights build_weights(const Header& header, const RowData& rows) {
  const std::vector<std::size_t> layers = bound_layers(header);
  OwnedWeights owned;
  owned.stores.resize(layers.size());
  for (std::size_t index = 0; index < layers.size(); ++index) {
    const std::size_t layer = layers[index];
    const Dims dims = layer_dims(header, layer);
    const std::string p = "l" + std::to_string(layer) + "_";
    LayerStore& store = owned.stores[index];
    store.hc_attn_fn = rows.widened(p + "hc_attn_fn");
    store.hc_attn_scale = rows.widened(p + "hc_attn_scale");
    store.hc_attn_base = rows.widened(p + "hc_attn_base");
    store.hc_ffn_fn = rows.widened(p + "hc_ffn_fn");
    store.hc_ffn_base = rows.widened(p + "hc_ffn_base");
    store.hc_ffn_scale = rows.widened(p + "hc_ffn_scale");
    store.experts.resize(header.ffn_e);
    for (std::size_t expert = 0; expert < header.ffn_e; ++expert) {
      const std::string base =
          p + "expert_" + std::to_string(expert) + "_";
      const std::array<std::size_t, 3> ns{
          header.ffn_i, header.d, header.ffn_i};
      const std::array<std::size_t, 3> ks{
          header.d, header.ffn_i, header.d};
      core::RoutedExpert& value = store.experts[expert];
      df::quant::ExpertMatrix* matrices[3] = {&value.w1, &value.w2, &value.w3};
      for (std::size_t matrix = 0; matrix < 3; ++matrix) {
        const std::string name = base + "w" + std::to_string(matrix + 1);
        matrices[matrix]->n = ns[matrix];
        matrices[matrix]->k = ks[matrix];
        matrices[matrix]->w_packed = rows.raw(name + "_weight");
        matrices[matrix]->scale_b = rows.raw(name + "_scale");
      }
    }
    std::array<quant::SharedExpertMatrix, 3> shared{};
    for (std::size_t matrix = 0; matrix < 3; ++matrix) {
      const std::size_t n = matrix == 1 ? header.d : header.ffn_i;
      const std::size_t k = matrix == 1 ? header.ffn_i : header.d;
      const std::string name = p + "shared_w" + std::to_string(matrix + 1);
      shared[matrix] = {n, k, rows.raw(name + "_weight"),
                        rows.raw(name + "_scale")};
    }
    const auto bias_vl = rows.f32(p + "gate_bias_vl");
    store.ffn = {
        hc(store.hc_ffn_fn, store.hc_ffn_scale, store.hc_ffn_base, header.d),
        rows.bf16(p + "ffn_norm"),
        core::GateMatrix{header.ffn_e, header.d, rows.bf16(p + "gate_weight")},
        rows.f32(p + "gate_bias"),
        store.experts,
        shared[0],
        shared[1],
        shared[2],
        false,
        std::optional<std::span<const std::uint32_t>>(bias_vl)};

    const core::HcParams hc_attn =
        hc(store.hc_attn_fn, store.hc_attn_scale, store.hc_attn_base,
           header.d);
    if (is_swa(layer)) {
      store.swa = {
          attn::SwaSublayerParams{
              hc_attn, rows.bf16(p + "attn_norm"),
              attn::SwaAttentionParams{
                  projection(rows, p, dims),
                  output_projection(rows, p, dims), rows.f32(p + "sink")}},
          store.ffn};
    } else if (is_full(layer)) {
      const attn::FullIndexerParams indexer{
          rows.fp8(p + "indexer_wqb", header.h * header.i, dims.r),
          rows.bf16(p + "indexer_weights_proj")};
      const attn::CompressedAttentionParams attention{
          projection(rows, p, dims), indexer,
          output_projection(rows, p, dims), rows.f32(p + "sink")};
      const attn::CompressedAttentionRuntimeParams runtime{
          attn::CompressorParams{rows.bf16(p + "compressor_wkv"),
                                 rows.bf16(p + "compressor_wgate"),
                                 rows.bf16(p + "compressor_norm")},
          attn::CompressedKvParams{rows.bf16(p + "indexer_wk"),
                                   rows.bf16(p + "indexer_k_norm")},
          attention};
      store.full = {
          attn::Ratio2AttentionSublayerParams{
              hc_attn, rows.bf16(p + "attn_norm"), runtime},
          store.ffn};
    } else {
      const attn::ReuseCompressedAttentionParams attention{
          projection(rows, p, dims), output_projection(rows, p, dims),
          rows.f32(p + "sink")};
      store.reuse = {
          attn::Ratio2ReuseAttentionSublayerParams{
              hc_attn, rows.bf16(p + "attn_norm"), attention},
          store.ffn};
    }
  }

  for (std::size_t index = 0; index < layers.size(); ++index) {
    const std::size_t layer = layers[index];
    LayerStore& store = owned.stores[index];
    if (layer == 0) {
      owned.weights.swa[0] = store.swa;
    } else if (layer == 1) {
      owned.weights.swa[1] = store.swa;
    } else if (is_full(layer)) {
      owned.weights.full[full_slot(layer)] = store.full;
    } else {
      owned.weights.reuse[reuse_slot(layer)] = store.reuse;
    }
  }
  if (header.op != "run-pair") {
    owned.weights.engram1 = engram_weights(rows, 1, header);
  }
  owned.weights.engram14 = engram_weights(rows, 14, header);
  return owned;
}

detail::EncoderGroupShape group_shape(const Header& header, bool pair) {
  return {
      {header.d, header.r, kSwaHeads, kSwaHeadDim, kSwaGroups, header.o},
      {header.d, header.r, header.a, header.l, header.g, header.o, header.h,
       header.i},
      {header.d, header.r, header.a, header.l, header.g, header.o},
      {header.d, header.c, header.j,
       pair ? attn::detail::EngramTableIdentity::layer14
            : attn::detail::EngramTableIdentity::layer1},
      header.ffn_i,
      header.ffn_e};
}

std::uint32_t word_at(std::span<const std::uint8_t> raw, std::size_t at) {
  return static_cast<std::uint32_t>(raw[at]) |
         (static_cast<std::uint32_t>(raw[at + 1]) << 8) |
         (static_cast<std::uint32_t>(raw[at + 2]) << 16) |
         (static_cast<std::uint32_t>(raw[at + 3]) << 24);
}

std::uint16_t half_at(std::span<const std::uint8_t> raw, std::size_t at) {
  return static_cast<std::uint16_t>(raw[at] |
                                    (static_cast<std::uint16_t>(raw[at + 1]) << 8));
}

struct StepInput {
  std::vector<std::uint16_t> residual;
  std::vector<std::uint32_t> pre;
  std::vector<std::int64_t> ids1, ids14;
  std::vector<std::uint8_t> codes1, scales1, codes14, scales14;
};

struct Inputs {
  std::vector<StepInput> steps;
};

Inputs read_inputs(const std::string& path, const Header& header) {
  auto files = support::map_all({path});
  const std::span<const std::uint8_t> raw(
      static_cast<const std::uint8_t*>(files[0].base), files[0].size);
  if (raw.size() < 16) fail("protocol", "inputs length is below the header");
  if (std::memcmp(raw.data(), kInputMagic.data(), kInputMagic.size()) != 0)
    fail("protocol", "inputs magic");
  const std::uint32_t steps = word_at(raw, 8);
  if (word_at(raw, 12) != 0) fail("protocol", "inputs reserved word is not zero");
  if (steps != header.steps)
    fail("protocol", "inputs step count differs from the descriptor");
  const std::size_t residual_count = kH * header.d;
  const std::size_t ids_bytes = header.c * 4;
  const std::size_t codes_bytes = header.c * header.j;
  const std::size_t scales_bytes = header.c * (header.j / kBlock);
  const std::size_t step_bytes = residual_count * 2 + kH * 4 +
                                 2 * ids_bytes +
                                 2 * (codes_bytes + scales_bytes);
  if (raw.size() != 16 + static_cast<std::size_t>(steps) * step_bytes)
    fail("protocol", "inputs byte length does not match steps and shape");
  Inputs inputs;
  inputs.steps.resize(steps);
  std::size_t at = 16;
  for (std::size_t step = 0; step < steps; ++step) {
    StepInput& value = inputs.steps[step];
    value.residual.resize(residual_count);
    for (std::size_t index = 0; index < residual_count; ++index)
      value.residual[index] = half_at(raw, at + 2 * index);
    at += residual_count * 2;
    value.pre.resize(kH);
    for (std::size_t index = 0; index < kH; ++index)
      value.pre[index] = word_at(raw, at + 4 * index);
    at += kH * 4;
    value.ids1.resize(header.c);
    value.ids14.resize(header.c);
    for (std::size_t index = 0; index < header.c; ++index)
      value.ids1[index] = word_at(raw, at + 4 * index);
    at += ids_bytes;
    for (std::size_t index = 0; index < header.c; ++index)
      value.ids14[index] = word_at(raw, at + 4 * index);
    at += ids_bytes;
    value.codes1.assign(raw.begin() + at, raw.begin() + at + codes_bytes);
    at += codes_bytes;
    value.scales1.assign(raw.begin() + at, raw.begin() + at + scales_bytes);
    at += scales_bytes;
    value.codes14.assign(raw.begin() + at, raw.begin() + at + codes_bytes);
    at += codes_bytes;
    value.scales14.assign(raw.begin() + at, raw.begin() + at + scales_bytes);
    at += scales_bytes;
  }
  return inputs;
}

struct SeedFull {
  std::vector<std::uint32_t> pending_kv, pending_score;
  std::vector<std::uint8_t> main_packed, main_scales, index_packed,
      index_scales;
};

struct Seed {
  std::uint32_t position = 0;
  std::vector<std::vector<std::uint16_t>> windows;
  std::array<SeedFull, 3> full{};
  detail::EncoderGroupInitialState initial{};
};

std::unique_ptr<Seed> read_seed(const std::string& path, const Header& header,
                                const std::vector<std::size_t>& layers) {
  auto seed = std::make_unique<Seed>();
  auto files = support::map_all({path});
  const std::span<const std::uint8_t> raw(
      static_cast<const std::uint8_t*>(files[0].base), files[0].size);
  if (raw.size() < 24) fail("protocol", "seed length is below the header");
  if (std::memcmp(raw.data(), kSeedMagic.data(), kSeedMagic.size()) != 0)
    fail("protocol", "seed magic");
  seed->position = word_at(raw, 8);
  const std::uint32_t layer_count = word_at(raw, 12);
  const std::uint32_t full_count = word_at(raw, 16);
  if (word_at(raw, 20) != 0) fail("protocol", "seed reserved word is not zero");
  if (layer_count != layers.size())
    fail("protocol", "seed layer count does not match the descriptor");
  std::size_t expected_full = 0;
  for (const std::size_t layer : layers)
    if (is_full(layer)) ++expected_full;
  if (full_count != expected_full)
    fail("protocol", "seed full count does not match the descriptor");
  const std::size_t rows = std::min<std::size_t>(seed->position, kWindow);
  std::size_t at = 24;
  seed->windows.resize(layers.size());
  for (std::size_t index = 0; index < layers.size(); ++index) {
    const Dims dims = layer_dims(header, layers[index]);
    const std::size_t count = rows * dims.l;
    if (at + 2 * count > raw.size())
      fail("protocol", "seed window leaves its file");
    seed->windows[index].resize(count);
    for (std::size_t value = 0; value < count; ++value)
      seed->windows[index][value] = half_at(raw, at + 2 * value);
    at += 2 * count;
  }
  const std::size_t compressed_rows = seed->position / 2;
  std::size_t slot = 0;
  for (std::size_t index = 0; index < layers.size(); ++index) {
    const std::size_t layer = layers[index];
    if (!is_full(layer)) continue;
    const std::size_t l = header.l;
    const std::size_t main = compressed_rows * (l / 2);
    const std::size_t main_scales = compressed_rows * (l / 16);
    const std::size_t index_bytes = compressed_rows * (header.i / 2);
    const std::size_t index_scales = compressed_rows * (header.i / kBlock);
    SeedFull& value = seed->full[slot];
    const std::size_t pending_bytes = 2 * l * 4;
    const std::size_t total = pending_bytes + main + main_scales +
                              index_bytes + index_scales;
    if (at + total > raw.size()) fail("protocol", "seed Full state leaves its file");
    value.pending_kv.resize(l);
    value.pending_score.resize(l);
    for (std::size_t column = 0; column < l; ++column)
      value.pending_kv[column] = word_at(raw, at + 4 * column);
    at += 4 * l;
    for (std::size_t column = 0; column < l; ++column)
      value.pending_score[column] = word_at(raw, at + 4 * column);
    at += 4 * l;
    value.main_packed.assign(raw.begin() + at, raw.begin() + at + main);
    at += main;
    value.main_scales.assign(raw.begin() + at, raw.begin() + at + main_scales);
    at += main_scales;
    value.index_packed.assign(raw.begin() + at, raw.begin() + at + index_bytes);
    at += index_bytes;
    value.index_scales.assign(raw.begin() + at,
                              raw.begin() + at + index_scales);
    at += index_scales;
    ++slot;
  }
  if (at != raw.size()) fail("protocol", "seed trailing bytes");
  seed->initial.position = seed->position;
  for (std::size_t index = 0; index < layers.size(); ++index)
    seed->initial.swa_bf16[layers[index]] = seed->windows[index];
  slot = 0;
  for (const std::size_t layer : layers) {
    if (!is_full(layer)) continue;
    SeedFull& value = seed->full[slot];
    seed->initial.full[full_slot(layer)] = {
        value.pending_kv, value.pending_score, value.main_packed,
        value.main_scales, value.index_packed, value.index_scales};
    ++slot;
  }
  return seed;
}

void write_all_exclusive(const std::string& path,
                         std::span<const std::uint16_t> values) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0) fail("io", "cannot create conversion output " + path);
  const auto* data = reinterpret_cast<const std::byte*>(values.data());
  std::size_t remaining = values.size_bytes();
  bool ok = true;
  while (remaining) {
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

std::string convert_woa(const Descriptor& descriptor, const RowData& rows) {
  const Header& header = descriptor.header;
  if (descriptor.rows.size() != 2)
    fail("protocol", "conversion descriptor must carry exactly two rows");
  const Dims dims = layer_dims(header, header.layer);
  const std::size_t middle = dims.g * dims.o;
  const std::size_t group_k = (dims.a * dims.l) / dims.g;
  std::vector<std::uint16_t> output(middle * group_k, 0);
  const std::array<std::size_t, 2> weight_shape{middle, group_k};
  const std::array<std::size_t, 2> scale_shape{middle / kBlock,
                                               group_k / kBlock};
  const support::Outcome outcome = support::guarded(
      [&] {
        quant::dequantize_fp8_weights(
            rows.raw("woa_weight"), weight_shape, rows.raw("woa_scale"),
            scale_shape, output);
      },
      program());
  if (outcome.kind != support::Outcome::ok)
    fail("executor", "wo_a conversion: " + outcome.message);
  write_all_exclusive(
      descriptor.output,
      {reinterpret_cast<const std::uint16_t*>(output.data()), output.size()});
  return "ok ; converted_bytes=" + std::to_string(output.size() * 2);
}

std::string run(const Descriptor& descriptor, const std::string& inputs_path,
                const std::unique_ptr<Seed>& seed) {
  const Header& header = descriptor.header;
  const bool pair = is_pair(header.op);
  const std::vector<std::size_t> layers = bound_layers(header);
  RowData rows(descriptor);
  OwnedWeights owned = build_weights(header, rows);
  const Inputs inputs = read_inputs(inputs_path, header);

  const std::uint32_t start = seed ? seed->position : 0;
  const std::uint32_t capacity =
      start + static_cast<std::uint32_t>(header.steps);
  const detail::EncoderGroupShape shape = group_shape(header, pair);
  std::unique_ptr<block::EncoderGroupSession> session;
  const support::Outcome created = support::guarded(
      [&] {
        if (pair) {
          detail::EncoderPairWeights weights{
              owned.weights.engram14, owned.weights.full[2],
              owned.weights.reuse[10]};
          session = detail::EncoderGroupAccess::create_pair(
              weights, capacity, shape, kMaxPrecision);
        } else {
          session = detail::EncoderGroupAccess::create(
              owned.weights, capacity, shape, kMaxPrecision);
        }
      },
      program());
  if (created.kind != support::Outcome::ok)
    fail("executor", "encoder group create: " + created.message);
  if (!session) fail("executor", "encoder group create returned no session");
  if (seed) {
    const support::Outcome seeded = support::guarded(
        [&] { detail::EncoderGroupAccess::seed(*session, seed->initial); },
        program());
    if (seeded.kind != support::Outcome::ok)
      fail("executor", "encoder group seed: " + seeded.message);
  }

  std::string response;
  response += kProtocol;
  response += pair ? " response op=run-pair layer=14 layers=2"
                   : " response op=run-encoder layer=0 layers=20";
  response += " d=" + std::to_string(header.d);
  response += " r=" + std::to_string(header.r);
  response += " a=" + std::to_string(header.a);
  response += " l=" + std::to_string(header.l);
  response += " g=" + std::to_string(header.g);
  response += " o=" + std::to_string(header.o);
  response += " h=" + std::to_string(header.h);
  response += " i=" + std::to_string(header.i);
  response += " ffn_i=" + std::to_string(header.ffn_i);
  response += " ffn_e=" + std::to_string(header.ffn_e);
  response += " c=" + std::to_string(header.c);
  response += " j=" + std::to_string(header.j);
  response += " steps=" + std::to_string(header.steps);
  response += '\n';

  for (std::size_t step = 0; step < header.steps; ++step) {
    const StepInput& input = inputs.steps[step];
    block::EncoderGroupInput group_input{
        input.residual, input.pre, {}, {}};
    if (!pair) {
      group_input.engram_layer1 = {
          input.ids1, input.codes1, input.scales1};
    }
    group_input.engram_layer14 = {
        input.ids14, input.codes14, input.scales14};
    block::EncoderGroupStepResult result{};
    const support::Outcome stepped = support::guarded(
        [&] { result = session->step(group_input); }, program());
    if (stepped.kind != support::Outcome::ok)
      fail("executor", "step " + std::to_string(step) + ": " + stepped.message);
    if (!session->valid() ||
        session->next_position() != start + step + 1)
      fail("executor", "step " + std::to_string(step) +
                           " did not publish a valid next position");

    detail::EncoderGroupObservation observed{};
    const support::Outcome seen = support::guarded(
        [&] { observed = detail::EncoderGroupAccess::observe(*session); },
        program());
    if (seen.kind != support::Outcome::ok)
      fail("executor", "step " + std::to_string(step) +
                           " observe: " + seen.message);
    if (observed.layers.size() != layers.size())
      fail("executor", "step " + std::to_string(step) +
                           " observation layer count differs");

    std::string line(kProtocol);
    line += " step " + std::to_string(step);
    for (std::size_t index = 0; index < layers.size(); ++index) {
      const std::size_t layer = layers[index];
      const auto& value = observed.layers[index];
      if (value.layer_index != layer && value.layer_index != index)
        fail("executor", "step " + std::to_string(step) +
                             " observation layer identity differs");
      line += " ; " + layer_key(layer, "next") + "=" +
              std::to_string(value.next_position);
      support::segment(line, layer_key(layer, "swa_bf16"), value.swa_bf16, 2);
      support::segment(line, layer_key(layer, "residual_bf16"),
                       value.residual_bf16, 2);
      support::segment(line, layer_key(layer, "next_pre_bits"),
                       std::span<const std::uint32_t>(value.next_pre_bits), 4);
      support::segment(line, layer_key(layer, "current_kv_bf16"),
                       value.current_kv_bf16, 2);
      if (layer == 14) {
        support::segment(line, layer_key(layer, "collapsed_bf16"),
                         value.collapsed_bf16, 2);
        support::segment(line, layer_key(layer, "normalized_bf16"),
                         value.normalized_bf16, 2);
      }
      if (layer == 1 && !observed.engram1_residual_bf16.empty())
        support::segment(line, layer_key(layer, "engram_residual_bf16"),
                         observed.engram1_residual_bf16, 2);
      if (layer == 14 && !observed.engram14_residual_bf16.empty())
        support::segment(line, layer_key(layer, "engram_residual_bf16"),
                         observed.engram14_residual_bf16, 2);
      if (is_full(layer)) {
        const auto& full = observed.full[full_slot(layer)];
        support::segment(line, layer_key(layer, "pending_kv"),
                         full.pending_kv_bits, 4);
        support::segment(line, layer_key(layer, "pending_score"),
                         full.pending_score_bits, 4);
        support::segment(line, layer_key(layer, "main_packed"),
                         full.main_packed, 1);
        support::segment(line, layer_key(layer, "main_scales"),
                         full.main_scales, 1);
        support::segment(line, layer_key(layer, "index_packed"),
                         full.index_packed, 1);
        support::segment(line, layer_key(layer, "index_scales"),
                         full.index_scales, 1);
        support::segment(line, layer_key(layer, "selected"), full.selected, 4);
      }
    }
    const auto& last = observed.layers.back();
    if (result.residual_bf16.size() != last.residual_bf16.size() ||
        !std::equal(result.residual_bf16.begin(), result.residual_bf16.end(),
                    last.residual_bf16.begin()))
      fail("executor", "step " + std::to_string(step) +
                           " public residual differs from the observed final layer");
    if (result.next_pre_bits != last.next_pre_bits)
      fail("executor", "step " + std::to_string(step) +
                           " public pre differs from the observed final layer");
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
  if (op != "run-encoder" && op != "run-pair" && op != "convert-woa")
    fail("protocol", "operation must be run-encoder, run-pair or convert-woa");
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
      RowData rows(descriptor);
      output = convert_woa(descriptor, rows);
    } else {
      if (!inputs_set) fail("protocol", "run requires --inputs");
      if (is_pair(op) && seed_set)
        fail("protocol", "the fixed layer.14 pair has no seeded state");
      std::unique_ptr<Seed> seed;
      if (seed_set)
        seed = read_seed(seed_path, descriptor.header, bound_layers(descriptor.header));
      output = run(descriptor, inputs_path, seed);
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
