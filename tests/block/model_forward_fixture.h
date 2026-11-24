#pragma once

// P0078 test-only model checkpoint fixture: binds the endpoint tables and the
// existing encoder/decoder weight rows, then assembles ModelWeights.

#include "df/block/decoder_group.h"
#include "df/block/encoder_group.h"
#include "df/block/model_forward.h"
#include "df/block/weights.h"
#include "df/quant/dequant.h"
#include "decoder_group_detail.h"
#include "encoder_group_detail.h"
#include "model_forward_detail.h"

#include "../core/ckpt_exec_support.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace df::test::model_forward_fixture {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace detail = df::block::detail;
namespace quant = df::quant;
namespace support = df::test::ckpt;

inline constexpr std::string_view kProtocol = "p0078-model-forward-ckpt-v1";
inline constexpr std::string_view kInputMagic = "P78MDL01";
inline constexpr std::size_t kBlock = 32;
inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kMix = core::kMhcMixCount;
inline constexpr std::size_t kSwaHeads = 64;
inline constexpr std::size_t kSwaHeadDim = 512;
inline constexpr std::size_t kSwaGroups = 8;
inline constexpr std::size_t kEncoderLayers = 20;
inline constexpr std::size_t kDecoderLayers = 20;
inline constexpr std::size_t kFirstDecoderLayer = 20;
inline constexpr std::size_t kMinSteps = 1;
inline constexpr std::size_t kMaxSteps = 63;
inline constexpr std::size_t kMaxPrecision = 12288;

inline constexpr std::array<std::size_t, 3> kEncoderFullLayers{2, 8, 14};
inline constexpr std::array<std::size_t, 2> kEncoderEngramLayers{1, 14};
inline constexpr std::array<std::size_t, 4> kDecoderReindexLayers{24, 28, 32, 36};

struct Header {
  std::string op;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0, h = 0, i = 0;
  std::size_t ffn_i = 0, ffn_e = 0, c = 0, j = 0;
  std::size_t vocabulary = 0, steps = 0;
};

struct Dims {
  std::size_t d, r, a, l, g, o;
};

inline bool is_encoder_swa(std::size_t layer) { return layer < 2; }

inline bool is_encoder_full(std::size_t layer) {
  return std::find(kEncoderFullLayers.begin(), kEncoderFullLayers.end(),
                   layer) != kEncoderFullLayers.end();
}

inline bool is_encoder_engram(std::size_t layer) {
  return std::find(kEncoderEngramLayers.begin(), kEncoderEngramLayers.end(),
                   layer) != kEncoderEngramLayers.end();
}

inline bool is_decoder_reindex(std::size_t layer) {
  return std::find(kDecoderReindexLayers.begin(), kDecoderReindexLayers.end(),
                   layer) != kDecoderReindexLayers.end();
}

inline Dims encoder_dims(const Header& h, std::size_t layer) {
  if (is_encoder_swa(layer))
    return {h.d, h.r, kSwaHeads, kSwaHeadDim, kSwaGroups, h.o};
  return {h.d, h.r, h.a, h.l, h.g, h.o};
}

inline Dims decoder_dims(const Header& h) {
  return {h.d, h.r, h.a, h.l, h.g, h.o};
}

inline std::size_t encoder_full_slot(std::size_t layer) {
  return static_cast<std::size_t>(
      std::find(kEncoderFullLayers.begin(), kEncoderFullLayers.end(), layer) -
      kEncoderFullLayers.begin());
}

inline std::size_t encoder_reuse_slot(std::size_t layer) {
  std::size_t slot = 0;
  for (std::size_t id = 2; id < layer; ++id)
    if (!is_encoder_full(id) && id != 1) ++slot;
  return slot;
}

struct Row {
  std::string key;
  std::string dtype;
  std::vector<std::size_t> shape;
  std::string path;
  std::size_t file = 0;
  std::size_t offset = 0;
  std::size_t length = 0;
};

inline std::size_t element_bytes(std::string_view dtype) {
  if (dtype == "bf16") return 2;
  if (dtype == "f32") return 4;
  if (dtype == "f8e4m3" || dtype == "f8e8m0" || dtype == "i8") return 1;
  throw std::invalid_argument("unsupported dtype token " + std::string(dtype));
}

inline std::size_t product(const std::vector<std::size_t>& shape) {
  std::size_t result = 1;
  for (const std::size_t extent : shape) {
    if (extent != 0 &&
        result > std::numeric_limits<std::size_t>::max() / extent)
      throw std::invalid_argument("row length overflows");
    result *= extent;
  }
  return result;
}

inline std::vector<std::size_t> shape_csv(std::string_view text) {
  std::vector<std::size_t> values;
  std::size_t start = 0;
  while (true) {
    const std::size_t comma = text.find(',', start);
    const std::size_t stop =
        comma == std::string_view::npos ? text.size() : comma;
    const std::string_view part = text.substr(start, stop - start);
    if (part.empty())
      throw std::invalid_argument("shape contains an empty dimension");
    values.push_back(static_cast<std::size_t>(
        support::integer(part, 10, "shape dimension", "model_forward_exec")));
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  return values;
}

inline std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0)
    throw std::invalid_argument("path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const auto value = static_cast<unsigned>(
        support::integer(text.substr(index, 2), 16, "path byte",
                         "model_forward_exec"));
    if (value == 0) throw std::invalid_argument("path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  if (path.front() != '/')
    throw std::invalid_argument("path must be absolute");
  return path;
}

inline void validate_header(const Header& h) {
  if (h.op != "run-model")
    throw std::invalid_argument("op must be run-model");
  if (h.d == 0 || h.r == 0 || h.a == 0 || h.l == 0 || h.g == 0 || h.o == 0 ||
      h.h == 0 || h.i == 0 || h.ffn_i == 0 || h.ffn_e == 0 || h.c == 0 ||
      h.j == 0 || h.vocabulary == 0)
    throw std::invalid_argument("every shape dimension must be positive");
  if (h.steps < kMinSteps || h.steps > kMaxSteps)
    throw std::invalid_argument("steps must be in [1, 63]");
  if (h.ffn_i % kBlock != 0 || h.d % kBlock != 0 || h.r % kBlock != 0 ||
      h.l % 16 != 0 || h.i % kBlock != 0)
    throw std::invalid_argument("descriptor shape violates component divisibility");
}

struct Descriptor {
  Header header;
  std::vector<Row> rows;
};

inline Descriptor parse_descriptor(const std::string& path) {
  auto mapped = support::map_all({path});
  const std::string text(static_cast<const char*>(mapped[0].base),
                         mapped[0].size);
  if (text.empty() || text.back() != '\n')
    throw std::invalid_argument("descriptor must end with LF");
  std::vector<std::string_view> lines;
  std::size_t start = 0;
  while (start < text.size()) {
    const std::size_t end = text.find('\n', start);
    const std::string_view line =
        std::string_view(text).substr(start, end - start);
    if (line.empty())
      throw std::invalid_argument("descriptor contains an empty line");
    lines.push_back(line);
    if (end == std::string::npos) break;
    start = end + 1;
  }

  Descriptor descriptor;
  const auto head = support::split(lines[0]);
  constexpr std::array<std::string_view, 15> fields{
      "op", "d", "r", "a", "l", "g", "o", "h", "i",
      "ffn_i", "ffn_e", "c", "j", "vocabulary", "steps"};
  if (head.size() != fields.size() + 2 || head[0] != "head" ||
      head[1] != kProtocol)
    throw std::invalid_argument("head line framing or protocol version");
  for (std::size_t index = 0; index < fields.size(); ++index) {
    const std::string_view field = head[index + 2];
    const std::size_t equal = field.find('=');
    if (equal == std::string_view::npos ||
        field.substr(0, equal) != fields[index])
      throw std::invalid_argument("head fields are out of the fixed order");
    const std::string_view value = field.substr(equal + 1);
    const auto number = [&value](std::string_view key) {
      return static_cast<std::size_t>(support::integer(
          value, 10, std::string(key), "model_forward_exec"));
    };
    if (fields[index] == "op") {
      descriptor.header.op = std::string(value);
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
    } else if (fields[index] == "vocabulary") {
      descriptor.header.vocabulary = number(fields[index]);
    } else if (fields[index] == "steps") {
      descriptor.header.steps = number(fields[index]);
    }
  }
  validate_header(descriptor.header);

  descriptor.rows.resize(lines.size() - 1);
  for (std::size_t index = 0; index < descriptor.rows.size(); ++index) {
    const auto values = support::split(lines[index + 1]);
    if (values.size() != 7 || values[0] != "row")
      throw std::invalid_argument("row line framing");
    Row& row = descriptor.rows[index];
    row.key = std::string(values[1]);
    row.dtype = std::string(values[2]);
    row.shape = shape_csv(values[3]);
    row.path = path_from_hex(values[4]);
    row.offset = static_cast<std::size_t>(
        support::integer(values[5], 10, "offset", "model_forward_exec"));
    row.length = static_cast<std::size_t>(
        support::integer(values[6], 10, "length", "model_forward_exec"));
    const std::size_t wanted = product(row.shape) * element_bytes(row.dtype);
    if (row.length != wanted)
      throw std::invalid_argument("row byte length mismatch at " + row.key);
    if (row.offset % element_bytes(row.dtype) != 0)
      throw std::invalid_argument("row offset breaks dtype alignment at " +
                                  row.key);
  }
  return descriptor;
}

class RowData {
 public:
  explicit RowData(const std::vector<Row>& rows) : rows_(rows) {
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
          files_, {row.file, row.offset, row.length}, row.key);
      if (!index_.emplace(row.key, index).second)
        throw std::invalid_argument("duplicate row " + row.key);
    }
  }

  const Row& row(std::string_view key) const {
    const auto found = index_.find(std::string(key));
    if (found == index_.end())
      throw std::invalid_argument("missing row " + std::string(key));
    return rows_[found->second];
  }

  std::span<const std::uint8_t> raw(std::string_view key) const {
    const auto found = index_.find(std::string(key));
    if (found == index_.end())
      throw std::invalid_argument("missing row " + std::string(key));
    return raw_[found->second];
  }

  std::span<const std::uint16_t> bf16(std::string_view key) const {
    const auto values = raw(key);
    if (values.size() % 2 != 0)
      throw std::invalid_argument(std::string(key) + ": odd BF16 length");
    return {reinterpret_cast<const std::uint16_t*>(values.data()),
            values.size() / 2};
  }

  std::span<const std::uint32_t> f32(std::string_view key) const {
    const auto values = raw(key);
    if (values.size() % 4 != 0)
      throw std::invalid_argument(std::string(key) + ": odd F32 length");
    return {reinterpret_cast<const std::uint32_t*>(values.data()),
            values.size() / 4};
  }

  std::vector<std::uint32_t> widened(std::string_view key) const {
    const Row& value = row(key);
    if (value.dtype == "f32") {
      const auto values = f32(key);
      return std::vector<std::uint32_t>(values.begin(), values.end());
    }
    if (value.dtype == "bf16") {
      const auto values = bf16(key);
      std::vector<std::uint32_t> output(values.size());
      for (std::size_t index = 0; index < values.size(); ++index)
        output[index] = static_cast<std::uint32_t>(values[index]) << 16;
      return output;
    }
    throw std::invalid_argument(std::string(key) +
                                ": no FP32 widening rule");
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

struct StepInput {
  std::uint32_t token_id = 0;
  std::vector<std::int64_t> ids1, ids14;
  std::vector<std::uint8_t> codes1, scales1, codes14, scales14;
};

inline std::uint32_t word_at(std::span<const std::uint8_t> raw,
                             std::size_t at) {
  return static_cast<std::uint32_t>(raw[at]) |
         (static_cast<std::uint32_t>(raw[at + 1]) << 8) |
         (static_cast<std::uint32_t>(raw[at + 2]) << 16) |
         (static_cast<std::uint32_t>(raw[at + 3]) << 24);
}

inline std::vector<StepInput> read_inputs(const std::string& path,
                                          const Header& header) {
  auto files = support::map_all({path});
  const std::span<const std::uint8_t> raw(
      static_cast<const std::uint8_t*>(files[0].base), files[0].size);
  if (raw.size() < 16)
    throw std::invalid_argument("inputs length is below the header");
  if (std::memcmp(raw.data(), kInputMagic.data(), kInputMagic.size()) != 0)
    throw std::invalid_argument("inputs magic");
  const std::uint32_t steps = word_at(raw, 8);
  if (word_at(raw, 12) != 0)
    throw std::invalid_argument("inputs reserved word is not zero");
  if (steps != header.steps)
    throw std::invalid_argument("inputs step count differs from the descriptor");
  const std::size_t ids_bytes = header.c * 4;
  const std::size_t codes_bytes = header.c * header.j;
  const std::size_t scales_bytes = header.c * (header.j / kBlock);
  const std::size_t step_bytes = 4 + 2 * ids_bytes +
                                 2 * (codes_bytes + scales_bytes);
  if (raw.size() != 16 + static_cast<std::size_t>(steps) * step_bytes)
    throw std::invalid_argument("inputs byte length does not match steps and shape");
  std::vector<StepInput> inputs(steps);
  std::size_t at = 16;
  for (std::size_t step = 0; step < steps; ++step) {
    StepInput& value = inputs[step];
    value.token_id = word_at(raw, at);
    at += 4;
    value.ids1.resize(header.c);
    value.ids14.resize(header.c);
    for (std::size_t index = 0; index < header.c; ++index)
      value.ids1[index] = static_cast<std::int64_t>(
          word_at(raw, at + 4 * index));
    at += ids_bytes;
    for (std::size_t index = 0; index < header.c; ++index)
      value.ids14[index] = static_cast<std::int64_t>(
          word_at(raw, at + 4 * index));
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

struct LayerStore {
  std::vector<std::uint32_t> hc_attn_fn, hc_attn_scale, hc_attn_base;
  std::vector<std::uint32_t> hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
  std::vector<core::RoutedExpert> experts;
  core::FfnParams ffn{};
  block::SwaBlockParams enc_swa{};
  block::Ratio2BlockParams enc_full{};
  block::Ratio2ReuseBlockParams enc_reuse{};
  block::Ratio1BlockParams dec_full{};
  block::Ratio1ReuseBlockParams dec_reuse{};
  block::ReindexBlockParams dec_reindex{};
};

struct ModelOwned {
  std::array<LayerStore, kEncoderLayers + kDecoderLayers> stores;
  block::ModelWeights weights{};
};

inline core::AttentionProjectionParams projection(const RowData& rows,
                                                  const std::string& p,
                                                  const Dims& dims) {
  return {rows.fp8(p + "wqa", dims.r, dims.d),
          rows.fp8(p + "wqb", dims.a * dims.l, dims.r),
          rows.fp8(p + "wkv", dims.l, dims.d),
          rows.bf16(p + "qnorm_weight"), rows.bf16(p + "kvnorm_weight")};
}

inline core::AttentionOutputProjectionParams output_projection(
    const RowData& rows, const std::string& p, const Dims& dims) {
  const std::size_t q = dims.a * dims.l;
  const std::size_t middle = dims.g * dims.o;
  return {{dims.g, dims.o, q / dims.g, rows.bf16(p + "woa_bf16")},
          rows.fp8(p + "wob", dims.d, middle)};
}

inline core::HcParams hc(const std::vector<std::uint32_t>& fn,
                         const std::vector<std::uint32_t>& scale,
                         const std::vector<std::uint32_t>& base,
                         std::size_t d) {
  return {d, fn, scale, base};
}

inline void fill_ffn(LayerStore& store, const RowData& rows,
                     const Header& header, std::size_t layer) {
  const std::string p = "l" + std::to_string(layer) + "_";
  store.hc_attn_fn = rows.widened(p + "hc_attn_fn");
  store.hc_attn_scale = rows.widened(p + "hc_attn_scale");
  store.hc_attn_base = rows.widened(p + "hc_attn_base");
  store.hc_ffn_fn = rows.widened(p + "hc_ffn_fn");
  store.hc_ffn_base = rows.widened(p + "hc_ffn_base");
  store.hc_ffn_scale = rows.widened(p + "hc_ffn_scale");
  store.experts.resize(header.ffn_e);
  for (std::size_t expert = 0; expert < header.ffn_e; ++expert) {
    const std::string base = p + "expert_" + std::to_string(expert) + "_";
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
}

inline block::EncoderEngramWeights encoder_engram(const RowData& rows,
                                                  std::size_t layer,
                                                  const Header& header) {
  const std::string p = "l" + std::to_string(layer) + "_engram_";
  const std::size_t n = (kH + 1) * header.d;
  const std::size_t k = header.c * header.j;
  return {rows.fp8(p + "wkv", n, k), rows.bf16(p + "q_weight"),
          rows.bf16(p + "k_weight")};
}

inline void build_encoder_layer(LayerStore& store, const RowData& rows,
                                const Header& header, std::size_t layer) {
  fill_ffn(store, rows, header, layer);
  const Dims dims = encoder_dims(header, layer);
  const std::string p = "l" + std::to_string(layer) + "_";
  const core::HcParams hc_attn =
      hc(store.hc_attn_fn, store.hc_attn_scale, store.hc_attn_base, header.d);
  if (is_encoder_swa(layer)) {
    store.enc_swa = {
        attn::SwaSublayerParams{
            hc_attn, rows.bf16(p + "attn_norm"),
            attn::SwaAttentionParams{
                projection(rows, p, dims),
                output_projection(rows, p, dims), rows.f32(p + "sink")}},
        store.ffn};
  } else if (is_encoder_full(layer)) {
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
    store.enc_full = {
        attn::Ratio2AttentionSublayerParams{
            hc_attn, rows.bf16(p + "attn_norm"), runtime},
        store.ffn};
  } else {
    const attn::ReuseCompressedAttentionParams attention{
        projection(rows, p, dims), output_projection(rows, p, dims),
        rows.f32(p + "sink")};
    store.enc_reuse = {
        attn::Ratio2ReuseAttentionSublayerParams{
            hc_attn, rows.bf16(p + "attn_norm"), attention},
        store.ffn};
  }
}

inline void build_decoder_layer(LayerStore& store, const RowData& rows,
                                const Header& header, std::size_t layer) {
  fill_ffn(store, rows, header, layer);
  const Dims dims = decoder_dims(header);
  const std::string p = "l" + std::to_string(layer) + "_";
  const core::HcParams hc_attn =
      hc(store.hc_attn_fn, store.hc_attn_scale, store.hc_attn_base, header.d);
  if (layer == kFirstDecoderLayer) {
    const attn::Ratio1KvParams kv{
        rows.bf16(p + "compressor_wkv"), rows.bf16(p + "compressor_norm"),
        rows.bf16(p + "indexer_wk"), rows.bf16(p + "indexer_k_norm")};
    const attn::FullIndexerParams indexer{
        rows.fp8(p + "indexer_wqb", header.h * header.i, dims.r),
        rows.bf16(p + "indexer_weights_proj")};
    const attn::Ratio1AttentionParams attention{
        projection(rows, p, dims), indexer,
        output_projection(rows, p, dims), rows.f32(p + "sink")};
    store.dec_full = {
        attn::Ratio1AttentionSublayerParams{
            hc_attn, rows.bf16(p + "attn_norm"),
            attn::Ratio1AttentionRuntimeParams{kv, attention}},
        store.ffn};
  } else if (is_decoder_reindex(layer)) {
    const attn::FullIndexerParams indexer{
        rows.fp8(p + "indexer_wqb", header.h * header.i, dims.r),
        rows.bf16(p + "indexer_weights_proj")};
    const attn::ReindexAttentionParams attention{
        projection(rows, p, dims), indexer,
        output_projection(rows, p, dims), rows.f32(p + "sink")};
    store.dec_reindex = {
        attn::ReindexAttentionSublayerParams{
            hc_attn, rows.bf16(p + "attn_norm"), attention},
        store.ffn};
  } else {
    const attn::Ratio1ReuseAttentionParams attention{
        projection(rows, p, dims), output_projection(rows, p, dims),
        rows.f32(p + "sink")};
    store.dec_reuse = {
        attn::Ratio1ReuseAttentionSublayerParams{
            hc_attn, rows.bf16(p + "attn_norm"), attention},
        store.ffn};
  }
}

inline ModelOwned build_weights(const Header& header, const RowData& rows) {
  ModelOwned owned;
  for (std::size_t layer = 0; layer < kEncoderLayers; ++layer) {
    LayerStore& store = owned.stores[layer];
    build_encoder_layer(store, rows, header, layer);
    if (layer == 0) {
      owned.weights.encoder.swa[0] = store.enc_swa;
    } else if (layer == 1) {
      owned.weights.encoder.swa[1] = store.enc_swa;
    } else if (is_encoder_full(layer)) {
      owned.weights.encoder.full[encoder_full_slot(layer)] = store.enc_full;
    } else {
      owned.weights.encoder.reuse[encoder_reuse_slot(layer)] =
          store.enc_reuse;
    }
  }
  owned.weights.encoder.engram1 = encoder_engram(rows, 1, header);
  owned.weights.encoder.engram14 = encoder_engram(rows, 14, header);

  std::size_t reuse_index = 0, reindex_index = 0;
  for (std::size_t layer = kFirstDecoderLayer;
       layer < kFirstDecoderLayer + kDecoderLayers; ++layer) {
    LayerStore& store = owned.stores[layer];
    build_decoder_layer(store, rows, header, layer);
    if (layer == kFirstDecoderLayer) {
      owned.weights.decoder.full = store.dec_full;
    } else if (is_decoder_reindex(layer)) {
      owned.weights.decoder.reindex[reindex_index++] = store.dec_reindex;
    } else {
      owned.weights.decoder.reuse[reuse_index++] = store.dec_reuse;
    }
  }

  owned.weights.embedding_bf16 = rows.bf16("model_embedding_weight");
  owned.weights.norm_bf16 = rows.bf16("model_norm_weight");
  owned.weights.head_bf16 = rows.bf16("model_head_weight");
  return owned;
}

inline detail::ModelShape model_shape(const Header& header) {
  return {
      {{header.d, header.r, kSwaHeads, kSwaHeadDim, kSwaGroups, header.o},
       {header.d, header.r, header.a, header.l, header.g, header.o, header.h,
        header.i},
       {header.d, header.r, header.a, header.l, header.g, header.o},
       {header.d, header.c, header.j,
        attn::detail::EngramTableIdentity::layer1},
       header.ffn_i,
       header.ffn_e},
      {header.d, header.r, header.a, header.l, header.g, header.o, header.h,
       header.i},
      header.vocabulary};
}

}  // namespace df::test::model_forward_fixture
