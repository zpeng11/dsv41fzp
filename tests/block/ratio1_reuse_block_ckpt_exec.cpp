// P0067 test-only checkpoint executor for the layer.20 Full runtime ->
// layer.21 Reuse complete block handoff. Each step advances both caller-
// owned canonical empty states: the layer.20 Full runtime first commits its
// own rows, window, formal hidden/current KV, pool and selection; the layer.21
// Reuse sublayer then borrows that exact committed main prefix and the
// documented handoff selection, runs the residual/pre wrapper, and commits its
// own window, pre, residual and current KV. Inputs are independent per step;
// no hidden crosses layers and the harness never advances either state.
//
// Wire p0067-ratio1-reuse-block-ckpt-v1:
//   head <protocol> op=<run|convert-source-woa|convert-reuse-woa> source=20
//        reuse=21 d=<D> r=<R> a=<A> l=<L> g=<G> o=<O> h=<H> i=<I>
//        steps=<1..63> trace=<0|1>
//   row <key> <dtype> <dims> <absolute-path-as-hex> <offset> <length>
//   output <new-absolute-path-as-hex>           (conversion only)
// Thirty-seven run rows: the twenty layer.20 attention/KV rows in the accepted
// P0061 order, thirteen layer.21 Reuse rows, then hc_fn, hc_scale, hc_base and
// attn_norm. A conversion descriptor carries only the two raw woa rows.
//   inputs: "P67SEQ01", u32 steps, u32 zero, then per step D source BF16 words,
//           H*D residual BF16 words and H incoming-pre FP32 words, little endian.
//   run success: one "<protocol> response ..." line, then per step
//   "<protocol> step <i> ; next= ; pool_position= ; pool_visible= ; r_next=
//    ; r_selection_position= ; r_selection_visible=
//    ; main_packed= ; main_scales= ; index_packed= ; index_scales=
//    ; swa_bf16= ; hidden_bf16= ; current_kv_bf16= ; selected=
//    ; candidate_blocks= ; r_swa_bf16= ; r_residual_bf16= ; r_next_pre_bits=
//    ; r_current_kv_bf16= ; r_selected=
//    [ ; collapsed_bf16= ; normalized_bf16= ; attention_hidden_bf16= ]".
// Ordinary full-shape calls use the two public entries; private small shapes
// use the same private cores. Descriptor, material, protocol, executor and
// environment faults exit 2 with empty stdout.

#include "../core/ckpt_exec_support.h"

#include "df/attn/ratio1_attention_runtime.h"
#include "df/block/ratio1_reuse_block.h"
#include "df/attn/ratio1_reuse_attention_handoff.h"
#include "df/attn/ratio1_reuse_attention_sublayer.h"
#include "df/quant/dequant.h"
#include "ratio1_attention_detail.h"
#include "ratio1_attention_production_fixture.h"
#include "ratio1_attention_runtime_detail.h"
#include "ratio1_kv_production_fixture.h"
#include "ratio1_reuse_attention_sublayer_detail.h"
#include "ratio1_reuse_block_detail.h"
#include "swa_block_ckpt_support.h"
#include "ratio1_reuse_attention_sublayer_production_fixture.h"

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
namespace block = df::block;
namespace core = df::core;
namespace detail = df::attn::detail;
namespace quant = df::quant;
namespace support = df::test::ckpt;
namespace source_test = ratio1_attention_test;
namespace source_kv_test = ratio1_kv_fixture;
namespace reuse_sublayer_test = ratio1_reuse_sublayer_test;

constexpr std::string_view kProgram =
    "ratio1_reuse_block_ckpt_exec";
constexpr std::string_view kVersion =
    "p0067-ratio1-reuse-block-ckpt-v1";
constexpr std::string_view kInputMagic = "P67SEQ01";
constexpr std::size_t kSourceLayer = 20;
constexpr std::size_t kReuseLayer = 21;
constexpr std::size_t kGroup = 32;
constexpr std::size_t kSourceWindow = attn::kRatio1AttentionWindow;
constexpr std::size_t kReuseWindow = attn::kRatio1ReuseAttentionWindow;
constexpr std::size_t kSourceTopk = attn::kRatio1AttentionTopk;
constexpr std::size_t kReuseTopk = attn::kRatio1ReuseAttentionTopk;
constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
constexpr std::size_t kTopkBlocks = attn::kCandidateTopkBlocks;
constexpr std::size_t kH = core::kMhcCopies;
constexpr std::size_t kMix = core::kMhcMixCount;
constexpr std::size_t kMinSteps = 1;
constexpr std::size_t kMaxSteps = 63;
constexpr std::size_t kMaxDescriptorBytes = std::size_t{1} << 20;
constexpr std::size_t kMaxInputBytes = std::size_t{1} << 23;
constexpr std::size_t kPad = 8;
constexpr std::uint8_t kFill8 = 0x5Au;
constexpr std::uint16_t kFill16 = 0x5A5Au;
constexpr std::uint32_t kFill32 = 0x5A5A5A5Au;
constexpr std::int32_t kFillI32 = static_cast<std::int32_t>(0x5A5A5A5Au);
constexpr unsigned kDefaultBudget = 12288;

constexpr std::array<std::string_view, 20> kSourceKeys = {
    "wqa_weight", "wqa_scale", "wqb_weight", "wqb_scale", "wkv_weight",
    "wkv_scale", "woa_weight", "woa_scale", "wob_weight", "wob_scale",
    "qnorm_weight", "kvnorm_weight", "sink", "indexer_wqb_weight",
    "indexer_wqb_scale", "indexer_weights_proj", "indexer_wk",
    "indexer_k_norm", "compressor_wkv", "compressor_norm"};

constexpr std::array<std::string_view, 20> kSourceDtypes = {
    "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0",
    "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0", "bf16",   "bf16",
    "f32",    "f8e4m3", "f8e8m0", "bf16",   "bf16",   "bf16",
    "bf16",   "bf16"};

constexpr std::array<std::string_view, 13> kReuseKeys = {
    "reuse_wqa_weight", "reuse_wqa_scale", "reuse_wqb_weight",
    "reuse_wqb_scale", "reuse_wkv_weight", "reuse_wkv_scale",
    "reuse_woa_weight", "reuse_woa_scale", "reuse_wob_weight",
    "reuse_wob_scale", "reuse_qnorm_weight", "reuse_kvnorm_weight",
    "reuse_sink"};

constexpr std::array<std::string_view, 13> kReuseDtypes = {
    "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0",
    "f8e4m3", "f8e8m0", "f8e4m3", "f8e8m0", "bf16",   "bf16",
    "f32"};

constexpr std::array<std::string_view, 4> kHcKeys = {
    "hc_fn", "hc_scale", "hc_base", "attn_norm"};

enum RowIndex : std::size_t {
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
  kRWqaWeight,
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
  kHcFn,
  kHcScale,
  kHcBase,
  kAttnNorm,
  kRunRowCount
};

static_assert(kRunRowCount == 37);
static_assert(kRWqaWeight == 20);
static_assert(kHcFn == 33);
static_assert(kHcFn + 4 == kRunRowCount);
static_assert(kSourceWindow == kReuseWindow);
static_assert(kSourceTopk == kReuseTopk);
static_assert(kInputMagic.size() == 8);

[[noreturn]] void fail(std::string_view kind, const std::string& detail) {
  support::die(std::string(kProgram), std::string(kind) + ": " + detail);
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
  if (dtype == "f8e4m3" || dtype == "f8e8m0" || dtype == "i8") return 1;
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
  std::size_t source = 0, reuse = 0;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0, h = 0, i = 0;
  std::size_t ffn_i = 0, ffn_e = 0;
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

bool is_conversion(std::string_view op) {
  return op == "convert-source-woa" || op == "convert-reuse-woa";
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
  if (header.op != "run" && header.op != "run-block" &&
      !is_conversion(header.op))
    fail("protocol",
         "op is not run, run-block, convert-source-woa or convert-reuse-woa");
  if (header.source != kSourceLayer || header.reuse != kReuseLayer)
    fail("protocol", "source/reuse differ from layer.20/layer.21");
  const bool block_mode = header.op == "run-block";
  if (header.d == 0 || header.r == 0 || header.a == 0 || header.l == 0 ||
      header.g == 0 || header.o == 0 || header.h == 0 || header.i == 0 ||
      (block_mode && (header.ffn_i == 0 || header.ffn_e == 0)))
    fail("shape", "every shape dimension must be positive");
  if (block_mode &&
      (header.ffn_i % kGroup != 0 || header.ffn_i > 2304 ||
       header.ffn_e == 0 || header.ffn_e > 384))
    fail("shape", "FFN shape is outside the certified table");
  if (block_mode && is_public_shape(header) &&
      (header.ffn_i != 2304 || header.ffn_e != 384))
    fail("shape", "the public block shape requires the full FFN shape");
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
      expect_row(kSourceKeys[0], kSourceDtypes[0], {h.r, h.d}),
      expect_row(kSourceKeys[1], kSourceDtypes[1],
                 {h.r / kGroup, h.d / kGroup}),
      expect_row(kSourceKeys[2], kSourceDtypes[2], {q, h.r}),
      expect_row(kSourceKeys[3], kSourceDtypes[3],
                 {q / kGroup, h.r / kGroup}),
      expect_row(kSourceKeys[4], kSourceDtypes[4], {h.l, h.d}),
      expect_row(kSourceKeys[5], kSourceDtypes[5],
                 {h.l / kGroup, h.d / kGroup}),
      expect_row(kSourceKeys[6], kSourceDtypes[6], {middle, group_k}),
      expect_row(kSourceKeys[7], kSourceDtypes[7],
                 {middle / kGroup, group_k / kGroup}),
      expect_row(kSourceKeys[8], kSourceDtypes[8], {h.d, middle}),
      expect_row(kSourceKeys[9], kSourceDtypes[9],
                 {h.d / kGroup, middle / kGroup}),
      expect_row(kSourceKeys[10], kSourceDtypes[10], {h.r}),
      expect_row(kSourceKeys[11], kSourceDtypes[11], {h.l}),
      expect_row(kSourceKeys[12], kSourceDtypes[12], {h.a}),
      expect_row(kSourceKeys[13], kSourceDtypes[13], {index_width, h.r}),
      expect_row(kSourceKeys[14], kSourceDtypes[14],
                 {index_width / kGroup, h.r / kGroup}),
      expect_row(kSourceKeys[15], kSourceDtypes[15], {h.h, h.d}),
      expect_row(kSourceKeys[16], kSourceDtypes[16], {h.i, h.l}),
      expect_row(kSourceKeys[17], kSourceDtypes[17], {h.i}),
      expect_row(kSourceKeys[18], kSourceDtypes[18], {h.l, h.d}),
      expect_row(kSourceKeys[19], kSourceDtypes[19], {h.l})};
}

std::vector<RowExpect> reuse_rows(const Header& h) {
  const std::size_t q = h.a * h.l;
  const std::size_t middle = h.g * h.o;
  const std::size_t group_k = q / h.g;
  return {
      expect_row(kReuseKeys[0], kReuseDtypes[0], {h.r, h.d}),
      expect_row(kReuseKeys[1], kReuseDtypes[1],
                 {h.r / kGroup, h.d / kGroup}),
      expect_row(kReuseKeys[2], kReuseDtypes[2], {q, h.r}),
      expect_row(kReuseKeys[3], kReuseDtypes[3],
                 {q / kGroup, h.r / kGroup}),
      expect_row(kReuseKeys[4], kReuseDtypes[4], {h.l, h.d}),
      expect_row(kReuseKeys[5], kReuseDtypes[5],
                 {h.l / kGroup, h.d / kGroup}),
      expect_row(kReuseKeys[6], kReuseDtypes[6], {middle, group_k}),
      expect_row(kReuseKeys[7], kReuseDtypes[7],
                 {middle / kGroup, group_k / kGroup}),
      expect_row(kReuseKeys[8], kReuseDtypes[8], {h.d, middle}),
      expect_row(kReuseKeys[9], kReuseDtypes[9],
                 {h.d / kGroup, middle / kGroup}),
      expect_row(kReuseKeys[10], kReuseDtypes[10], {h.r}),
      expect_row(kReuseKeys[11], kReuseDtypes[11], {h.l}),
      expect_row(kReuseKeys[12], kReuseDtypes[12], {h.a})};
}

std::vector<RowExpect> run_rows(const Header& h) {
  std::vector<RowExpect> rows = source_rows(h);
  const std::vector<RowExpect> reuse = reuse_rows(h);
  rows.insert(rows.end(), reuse.begin(), reuse.end());
  rows.push_back(expect_row(kHcKeys[0], "", {kMix, kH * h.d}, true));
  rows.push_back(expect_row(kHcKeys[1], "", {3}, true));
  rows.push_back(expect_row(kHcKeys[2], "", {kMix}, true));
  rows.push_back(expect_row(kHcKeys[3], "bf16", {h.d}));
  return rows;
}

std::vector<RowExpect> block_rows(const Header& h) {
  std::vector<RowExpect> rows = run_rows(h);
  const std::size_t i = h.ffn_i, d = h.d, e = h.ffn_e;
  rows.push_back(expect_row("gate_weight", "bf16", {e, d}));
  rows.push_back(expect_row("gate_bias", "f32", {e}));
  rows.push_back(expect_row("gate_bias_vl", "f32", {e}));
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

std::vector<RowExpect> conversion_rows(const Header& h,
                                       std::string_view op) {
  (void)op;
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
  if (head.size() != 17 || head[0] != "head" || head[1] != kVersion)
    fail("protocol", "head line has the wrong version or field count");
  constexpr std::array<std::string_view, 15> kHeadFields = {
      "op", "source", "reuse", "d", "r", "a", "l", "g", "o", "h", "i",
      "ffn_i", "ffn_e", "steps", "trace"};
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
        descriptor.header.reuse = size_number(value, "reuse");
        break;
      case 3:
        descriptor.header.d = size_number(value, "d");
        break;
      case 4:
        descriptor.header.r = size_number(value, "r");
        break;
      case 5:
        descriptor.header.a = size_number(value, "a");
        break;
      case 6:
        descriptor.header.l = size_number(value, "l");
        break;
      case 7:
        descriptor.header.g = size_number(value, "g");
        break;
      case 8:
        descriptor.header.o = size_number(value, "o");
        break;
      case 9:
        descriptor.header.h = size_number(value, "h");
        break;
      case 10:
        descriptor.header.i = size_number(value, "i");
        break;
      case 11:
        descriptor.header.ffn_i = size_number(value, "ffn_i");
        break;
      case 12:
        descriptor.header.ffn_e = size_number(value, "ffn_e");
        break;
      case 13:
        descriptor.header.steps = size_number(value, "steps");
        break;
      case 14:
        if (value == "0") descriptor.header.trace = false;
        else if (value == "1") descriptor.header.trace = true;
        else fail("protocol", "trace must be exactly 0 or 1");
        break;
    }
  }
  validate_header(descriptor.header);

  const bool convert = is_conversion(descriptor.header.op);
  const bool block_mode = descriptor.header.op == "run-block";
  const std::vector<RowExpect> expected =
      convert ? conversion_rows(descriptor.header, descriptor.header.op)
              : (block_mode ? block_rows(descriptor.header)
                            : run_rows(descriptor.header));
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
      fail("protocol", "conversion descriptor must end with one output line");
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
  if (dtype == "i8") return;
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
  std::vector<std::uint16_t> source;
  std::vector<std::uint16_t> residual;
  std::vector<std::uint32_t> incoming_pre;
};

Inputs read_inputs(const std::string& path, const Header& header) {
  Inputs inputs;
  inputs.raw = read_file(path, kMaxInputBytes, "inputs");
  if (inputs.raw.size() < 16)
    fail("protocol", "inputs length is below the header");
  if (std::memcmp(inputs.raw.data(), kInputMagic.data(),
                  kInputMagic.size()) != 0)
    fail("protocol", "inputs magic is not P67SEQ01");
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
  const std::uint64_t step_bytes =
      static_cast<std::uint64_t>(header.d) * 2 +
      static_cast<std::uint64_t>(kH) * header.d * 2 +
      static_cast<std::uint64_t>(kH) * 4;
  const std::uint64_t wanted =
      16 + static_cast<std::uint64_t>(steps) * step_bytes;
  if (wanted != inputs.raw.size())
    fail("protocol", "inputs byte length does not match steps, H and D");
  inputs.source.resize(static_cast<std::size_t>(steps) * header.d);
  inputs.residual.resize(static_cast<std::size_t>(steps) * kH * header.d);
  inputs.incoming_pre.resize(static_cast<std::size_t>(steps) * kH);
  std::size_t at = 16;
  for (std::size_t step = 0; step < steps; ++step) {
    for (std::size_t index = 0; index < header.d; ++index) {
      const auto bits = static_cast<std::uint16_t>(
          static_cast<std::uint16_t>(inputs.raw[at]) |
          (static_cast<std::uint16_t>(inputs.raw[at + 1]) << 8));
      if (!finite_bf16(bits))
        fail("protocol", "input source token is not finite BF16");
      inputs.source[step * header.d + index] = bits;
      at += 2;
    }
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
  if (descriptor.rows.size() != 2)
    fail("protocol", "conversion descriptor must carry exactly two rows");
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
std::span<T> prefix(std::vector<T>& values, std::size_t count) {
  if (count > values.size()) fail("internal", "prefix exceeds storage");
  return {values.data(), count};
}

template <class T>
std::span<const T> prefix(const std::vector<T>& values, std::size_t count) {
  if (count > values.size()) fail("internal", "prefix exceeds storage");
  return {values.data(), count};
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t used, T fill) {
  if (used > values.size()) return false;
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                     values.end(), [fill](T value) { return value == fill; });
}

template <class T>
bool all_fill(const std::vector<T>& values, T fill) {
  return std::all_of(values.begin(), values.end(),
                     [fill](T value) { return value == fill; });
}

// Reconstruct the window the runtime must have produced without ever writing
// the state: old effective rows followed by this step's formal current KV.
std::vector<std::uint16_t> rolled_window(
    std::span<const std::uint16_t> before,
    std::span<const std::uint16_t> current, std::size_t rows,
    std::size_t head_dim) {
  std::vector<std::uint16_t> expected(before.begin(), before.end());
  expected.insert(expected.end(), current.begin(), current.end());
  const std::size_t capacity = rows * head_dim;
  if (expected.size() > capacity)
    expected.erase(expected.begin(),
                   expected.begin() +
                       static_cast<std::ptrdiff_t>(expected.size() -
                                                   capacity));
  return expected;
}

std::string run(const Descriptor& descriptor, const std::string& inputs_path,
                const std::string& source_converted_path,
                const std::string& reuse_converted_path,
                bool trace_requested) {
  const Header& header = descriptor.header;
  if (trace_requested != header.trace)
    fail("protocol", "--trace differs from the descriptor head");
  const bool block_mode = header.op == "run-block";
  const std::size_t expected_rows =
      block_mode ? block_rows(header).size() : kRunRowCount;
  if (descriptor.rows.size() != expected_rows)
    fail("protocol", "run descriptor row count does not match its op");
  const std::size_t d = header.d, r = header.r, a = header.a, l = header.l;
  const std::size_t g = header.g, o = header.o, h = header.h, i = header.i;
  const std::size_t q_count = a * l;
  const std::size_t middle = g * o;
  const std::size_t group_k = q_count / g;
  const std::size_t index_width = h * i;
  const bool public_shape = is_public_shape(header);

  std::vector<std::vector<std::uint8_t>> raw(descriptor.rows.size());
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
  const std::vector<std::uint16_t> reuse_converted =
      read_converted(reuse_converted_path, middle * group_k,
                     "converted reuse wo_a");
  const Inputs inputs = read_inputs(inputs_path, header);
  const std::vector<std::uint8_t> inputs_raw_snapshot = inputs.raw;
  const std::vector<std::uint16_t> inputs_source_snapshot = inputs.source;
  const std::vector<std::uint16_t> inputs_residual_snapshot = inputs.residual;
  const std::vector<std::uint32_t> inputs_pre_snapshot = inputs.incoming_pre;
  const std::vector<std::uint32_t> hc_fn =
      widened_fp32(descriptor.rows[kHcFn], raw[kHcFn]);
  const std::vector<std::uint32_t> hc_scale =
      widened_fp32(descriptor.rows[kHcScale], raw[kHcScale]);
  const std::vector<std::uint32_t> hc_base =
      widened_fp32(descriptor.rows[kHcBase], raw[kHcBase]);

  // Layer.20 Full runtime parameters.
  const attn::Ratio1KvParams kv_params{
      halves(raw[kCompressorWkv]), halves(raw[kCompressorNorm]),
      halves(raw[kIndexWk]), halves(raw[kIndexKNorm])};
  const attn::Ratio1AttentionParams source_attention_params{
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
  const attn::Ratio1AttentionRuntimeParams source_params{
      kv_params, source_attention_params};

  // Layer.21 Reuse sublayer parameters, with the layer.21 wo_a converted once.
  const attn::Ratio1ReuseAttentionParams reuse_attention_params{
      {quant::Fp8Matrix{r, d, bytes(raw[kRWqaWeight]),
                        bytes(raw[kRWqaScale])},
       quant::Fp8Matrix{q_count, r, bytes(raw[kRWqbWeight]),
                        bytes(raw[kRWqbScale])},
       quant::Fp8Matrix{l, d, bytes(raw[kRWkvWeight]),
                        bytes(raw[kRWkvScale])},
       halves(raw[kRQNorm]), halves(raw[kRKvNorm])},
      {core::Bf16GroupedMatrix{g, o, group_k,
                               std::span<const std::uint16_t>(reuse_converted)},
       quant::Fp8Matrix{d, middle, bytes(raw[kRWobWeight]),
                        bytes(raw[kRWobScale])}},
      words(raw[kRSink])};
  const core::HcParams hc_params{d, hc_fn, hc_scale, hc_base};
  const attn::Ratio1ReuseAttentionSublayerParams reuse_params{
      hc_params, halves(raw[kAttnNorm]), reuse_attention_params};

  const std::size_t ffn_base = kRunRowCount;
  const std::size_t ffn_gate_weight = ffn_base;
  const std::size_t ffn_gate_bias = ffn_base + 1;
  const std::size_t ffn_bias_vl = ffn_base + 2;
  const std::size_t ffn_hc_fn = ffn_base + 3;
  const std::size_t ffn_hc_base = ffn_base + 4;
  const std::size_t ffn_hc_scale = ffn_base + 5;
  const std::size_t ffn_norm = ffn_base + 6;
  const std::size_t ffn_shared_w1 = ffn_base + 7;
  const std::size_t ffn_shared_w2 = ffn_base + 9;
  const std::size_t ffn_shared_w3 = ffn_base + 11;
  const std::size_t ffn_expert_base = ffn_base + 13;
  const std::size_t ffn_i = header.ffn_i, ffn_e = header.ffn_e;
  std::vector<core::RoutedExpert> ffn_experts;
  std::vector<std::uint32_t> ffn_hc_fn_values;
  std::vector<std::uint32_t> ffn_hc_scale_values;
  std::vector<std::uint32_t> ffn_hc_base_values;
  std::vector<std::uint32_t> ffn_gate_bias_values;
  core::FfnParams ffn_params{};
  std::optional<df::test::swa_block_ckpt::FfnStorage> ffn_storage;
  if (block_mode) {
    ffn_hc_fn_values =
        widened_fp32(descriptor.rows[ffn_hc_fn], raw[ffn_hc_fn]);
    ffn_hc_scale_values =
        widened_fp32(descriptor.rows[ffn_hc_scale], raw[ffn_hc_scale]);
    ffn_hc_base_values =
        widened_fp32(descriptor.rows[ffn_hc_base], raw[ffn_hc_base]);
    ffn_gate_bias_values =
        widened_fp32(descriptor.rows[ffn_gate_bias], raw[ffn_gate_bias]);
    ffn_experts.resize(ffn_e);
    for (std::size_t id = 0; id < ffn_e; ++id) {
      const std::size_t at = ffn_expert_base + id * 6;
      ffn_experts[id] = {
          {ffn_i, d, bytes(raw[at]), bytes(raw[at + 1])},
          {d, ffn_i, bytes(raw[at + 2]), bytes(raw[at + 3])},
          {ffn_i, d, bytes(raw[at + 4]), bytes(raw[at + 5])}};
    }
    const std::span<const core::RoutedExpert> expert_span(ffn_experts);
    const std::optional<std::span<const std::uint32_t>> bias_vl(
        words(raw[ffn_bias_vl]));
    ffn_params = {
        {d, ffn_hc_fn_values, ffn_hc_scale_values, ffn_hc_base_values},
        halves(raw[ffn_norm]),
        {ffn_e, d, halves(raw[ffn_gate_weight])},
        ffn_gate_bias_values,
        expert_span,
        {ffn_i, d, bytes(raw[ffn_shared_w1]), bytes(raw[ffn_shared_w1 + 1])},
        {d, ffn_i, bytes(raw[ffn_shared_w2]), bytes(raw[ffn_shared_w2 + 1])},
        {ffn_i, d, bytes(raw[ffn_shared_w3]), bytes(raw[ffn_shared_w3 + 1])},
        false,
        bias_vl};
    ffn_storage.emplace(ffn_e, d, ffn_i);
  }

  source_test::Shape source_fixture_shape{d, r, a, l, g, o, h, i};

  const std::size_t capacity_rows = header.steps;
  const std::size_t swa_capacity_rows =
      std::min<std::size_t>(header.steps, kSourceWindow - 1);
  const std::size_t max_selected =
      std::min<std::size_t>(kSourceTopk, header.steps);
  const std::size_t max_blocks =
      std::min<std::size_t>(kTopkBlocks, div_ceil(header.steps, kBlockSize));
  const std::size_t main_stride = l / 2;
  const std::size_t main_scale_stride = l / 16;
  const std::size_t index_stride = i / 2;
  const std::size_t index_scale_stride = i / 32;

  // Layer.20 caller-owned state, committed only by the Full runtime.
  std::vector<std::uint8_t> source_main(capacity_rows * main_stride + kPad,
                                        kFill8);
  std::vector<std::uint8_t> source_main_scales(
      capacity_rows * main_scale_stride + kPad, kFill8);
  std::vector<std::uint8_t> source_index(
      capacity_rows * index_stride + kPad, kFill8);
  std::vector<std::uint8_t> source_index_scales(
      capacity_rows * index_scale_stride + kPad, kFill8);
  std::vector<std::uint16_t> source_swa(swa_capacity_rows * l + kPad, kFill16);
  attn::Ratio1AttentionRuntimeState source_state{};
  source_state.next_position = 0;
  source_state.compressed = {
      {source_main.data(), capacity_rows * main_stride},
      {source_main_scales.data(), capacity_rows * main_scale_stride},
      {source_index.data(), capacity_rows * index_stride},
      {source_index_scales.data(), capacity_rows * index_scale_stride}};
  source_state.swa_bf16 = {source_swa.data(), swa_capacity_rows * l};

  std::vector<std::uint16_t> source_out_hidden(d + kPad, kFill16);
  std::vector<std::uint16_t> source_out_current(l + kPad, kFill16);
  std::vector<std::int32_t> source_out_selected(max_selected + kPad, kFillI32);
  std::vector<std::int32_t> source_out_blocks(max_blocks + kPad, kFillI32);
  std::vector<std::uint16_t> source_staged_hidden(d + kPad, kFill16);
  std::vector<std::uint16_t> source_staged_current(l + kPad, kFill16);
  std::vector<std::int32_t> source_staged_selected(max_selected + kPad,
                                                   kFillI32);
  std::vector<std::int32_t> source_staged_blocks(max_blocks + kPad, kFillI32);

  source_kv_test::Arena kv_arena(l, i);
  source_test::Inputs source_seed;
  source_seed.shape = source_fixture_shape;

  // Layer.21 caller-owned Reuse sublayer state and caller buffers. The fixture
  // supplies only the accepted workspace and output storage; parameters and
  // inputs come from the descriptor and the input sequence.
  reuse_sublayer_test::Shape reuse_fixture_shape{d, r, a, l, g, o};
  reuse_sublayer_test::Fixture reuse_fixture(
      reuse_fixture_shape, 0, static_cast<std::uint32_t>(header.steps - 1));
  reuse_fixture.base.state.next_position = 0;

  std::vector<std::uint16_t> block_attention_residual(kH * d + kPad,
                                                       kFill16);
  std::vector<std::uint16_t> block_trace_residual(kH * d + kPad, kFill16);
  std::vector<std::uint32_t> block_trace_pre(kH + kPad, kFill32);

  std::string response(kVersion);
  response += block_mode ? " response op=run-block source="
                         : " response op=run source=";
  response += std::to_string(kSourceLayer);
  response += " reuse=";
  response += std::to_string(kReuseLayer);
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
  response += " ffn_i=";
  response += std::to_string(ffn_i);
  response += " ffn_e=";
  response += std::to_string(ffn_e);
  response += " steps=";
  response += std::to_string(header.steps);
  response += " trace=";
  response += trace_requested ? "1" : "0";
  response += '\n';

  for (std::size_t step = 0; step < header.steps; ++step) {
    const std::uint32_t position = static_cast<std::uint32_t>(step);
    const std::size_t next_rows = step + 1;
    const std::size_t local_before =
        std::min<std::size_t>(step, kSourceWindow - 1);
    const std::size_t local_after =
        std::min<std::size_t>(next_rows, kSourceWindow - 1);
    const std::size_t reuse_local_before =
        std::min<std::size_t>(step, kReuseWindow - 1);
    const std::size_t reuse_local_after =
        std::min<std::size_t>(next_rows, kReuseWindow - 1);
    const std::size_t selected_rows =
        std::min<std::size_t>(kSourceTopk, next_rows);
    const std::size_t reuse_selected_rows =
        std::min<std::size_t>(kReuseTopk, next_rows);
    const std::size_t block_limit =
        std::min<std::size_t>(kTopkBlocks, div_ceil(next_rows, kBlockSize));

    const std::span<const std::uint16_t> source_x(
        inputs.source.data() + step * d, d);
    const std::span<const std::uint16_t> residual(
        inputs.residual.data() + step * kH * d, kH * d);
    const std::span<const std::uint32_t> incoming_pre(
        inputs.incoming_pre.data() + step * kH, kH);
    const std::vector<std::uint16_t> source_x_snapshot(source_x.begin(),
                                                        source_x.end());
    const std::vector<std::uint16_t> residual_snapshot(residual.begin(),
                                                       residual.end());
    const std::vector<std::uint32_t> incoming_snapshot(incoming_pre.begin(),
                                                       incoming_pre.end());

    const std::vector<std::uint8_t> before_main(
        source_main.begin(),
        source_main.begin() +
            static_cast<std::ptrdiff_t>(step * main_stride));
    const std::vector<std::uint8_t> before_main_scales(
        source_main_scales.begin(),
        source_main_scales.begin() +
            static_cast<std::ptrdiff_t>(step * main_scale_stride));
    const std::vector<std::uint8_t> before_index(
        source_index.begin(),
        source_index.begin() +
            static_cast<std::ptrdiff_t>(step * index_stride));
    const std::vector<std::uint8_t> before_index_scales(
        source_index_scales.begin(),
        source_index_scales.begin() +
            static_cast<std::ptrdiff_t>(step * index_scale_stride));
    const std::vector<std::uint16_t> before_source_swa(
        source_swa.begin(),
        source_swa.begin() + static_cast<std::ptrdiff_t>(local_before * l));

    const std::array<const void*, 5> source_pointers = {
        source_state.compressed.main_packed.data(),
        source_state.compressed.main_scales.data(),
        source_state.compressed.index_packed.data(),
        source_state.compressed.index_scales.data(),
        source_state.swa_bf16.data()};
    const std::array<std::size_t, 5> source_sizes = {
        source_state.compressed.main_packed.size(),
        source_state.compressed.main_scales.size(),
        source_state.compressed.index_packed.size(),
        source_state.compressed.index_scales.size(),
        source_state.swa_bf16.size()};

    source_seed.position = position;
    source_seed.geo =
        source_test::make_geometry(source_fixture_shape, position);
    source_test::Arena source_arena(source_seed);

    const attn::Ratio1AttentionRuntimeWorkspace source_work{
        kv_arena.workspace_exact(), source_arena.workspace_exact(),
        kv_arena.rows_exact(),
        {prefix(source_staged_hidden, d), prefix(source_staged_current, l),
         prefix(source_staged_selected, selected_rows),
         prefix(source_staged_blocks, block_limit)}};
    const attn::Ratio1AttentionBuffers source_out{
        prefix(source_out_hidden, d), prefix(source_out_current, l),
        prefix(source_out_selected, selected_rows),
        prefix(source_out_blocks, block_limit)};

    attn::Ratio1AttentionResult source_result{};
    const support::Outcome source_outcome = checked(
        [&] {
          if (public_shape) {
            source_result = attn::ratio1_attention_step(
                source_x, position, source_state, source_params, source_work,
                source_out);
          } else {
            source_result = detail::evaluate_ratio1_attention_step(
                source_x, position, source_state, source_params, source_work,
                source_out, nullptr,
                detail::Ratio1AttentionShape{d, r, a, l, g, o, h, i},
                kDefaultBudget);
          }
        });
    if (source_outcome.kind != support::Outcome::ok)
      fail("executor", "step " + std::to_string(step) +
                           " ratio-1 Full runtime: " +
                           source_outcome.message);
    if (std::vector<std::uint16_t>(source_x.begin(), source_x.end()) !=
        source_x_snapshot)
      fail("executor",
           "step " + std::to_string(step) +
               " Full runtime changed its input token");

    const std::array<const void*, 5> source_after_pointers = {
        source_state.compressed.main_packed.data(),
        source_state.compressed.main_scales.data(),
        source_state.compressed.index_packed.data(),
        source_state.compressed.index_scales.data(),
        source_state.swa_bf16.data()};
    const std::array<std::size_t, 5> source_after_sizes = {
        source_state.compressed.main_packed.size(),
        source_state.compressed.main_scales.size(),
        source_state.compressed.index_packed.size(),
        source_state.compressed.index_scales.size(),
        source_state.swa_bf16.size()};
    if (source_pointers != source_after_pointers ||
        source_sizes != source_after_sizes)
      fail("executor",
           "step " + std::to_string(step) +
               " Full runtime replaced a state span descriptor");
    if (source_state.next_position != position + 1u)
      fail("executor", "step " + std::to_string(step) +
                           " Full runtime did not advance next_position");
    if (source_state.compressed.main_packed.size() <
            next_rows * main_stride ||
        source_state.compressed.main_scales.size() <
            next_rows * main_scale_stride ||
        source_state.compressed.index_packed.size() <
            next_rows * index_stride ||
        source_state.compressed.index_scales.size() <
            next_rows * index_scale_stride ||
        source_state.swa_bf16.size() < local_after * l)
      fail("executor", "step " + std::to_string(step) +
                           " Full state capacity is short of its progress");
    if (!std::equal(before_main.begin(), before_main.end(),
                    source_main.begin()) ||
        !std::equal(before_main_scales.begin(), before_main_scales.end(),
                    source_main_scales.begin()) ||
        !std::equal(before_index.begin(), before_index.end(),
                    source_index.begin()) ||
        !std::equal(before_index_scales.begin(), before_index_scales.end(),
                    source_index_scales.begin()))
      fail("executor", "step " + std::to_string(step) +
                           " Full runtime changed a committed dual prefix");

    const std::vector<std::uint16_t> expected_source_swa =
        rolled_window(before_source_swa, source_result.current_kv_bf16,
                      local_after, l);
    if (expected_source_swa.size() != local_after * l ||
        !std::equal(expected_source_swa.begin(), expected_source_swa.end(),
                    source_swa.begin()))
      fail("executor", "step " + std::to_string(step) +
                           " Full runtime did not roll its local window");

    if (source_result.hidden_bf16.data() != source_out.hidden_bf16.data() ||
        source_result.hidden_bf16.size() != d ||
        source_result.current_kv_bf16.data() !=
            source_out.current_kv_bf16.data() ||
        source_result.current_kv_bf16.size() != l ||
        source_result.selection.selected.data() !=
            source_out.selected.data() ||
        source_result.selection.selected.size() != selected_rows ||
        source_result.selection.pool.blocks.data() !=
            source_out.candidate_blocks.data() ||
        source_result.selection.pool.blocks.size() != block_limit)
      fail("executor", "step " + std::to_string(step) +
                           " Full runtime descriptors do not borrow outputs");
    if (source_result.selection.pool.position != position ||
        source_result.selection.pool.visible_rows != next_rows)
      fail("executor", "step " + std::to_string(step) +
                           " Full runtime published the wrong pool");
    for (const std::uint16_t bits : source_result.current_kv_bf16)
      if (!finite_bf16(bits))
        fail("executor",
             "step " + std::to_string(step) +
                 " Full current KV is not finite");
    for (const std::uint16_t bits : source_result.hidden_bf16)
      if (nan_bf16(bits))
        fail("executor", "step " + std::to_string(step) +
                             " Full hidden contains a NaN");
    for (std::size_t index = 0;
         index < source_result.selection.selected.size(); ++index) {
      const std::int32_t slot = source_result.selection.selected[index];
      if (slot < 0 || static_cast<std::size_t>(slot) >= next_rows)
        fail("executor",
             "step " + std::to_string(step) +
                 " Full selected slot is outside the visible rows");
      if (index != 0 &&
          slot <= source_result.selection.selected[index - 1])
        fail("executor", "step " + std::to_string(step) +
                             " Full selected slots are not strictly ascending");
    }
    if (!tail_is(source_main, next_rows * main_stride, kFill8) ||
        !tail_is(source_main_scales, next_rows * main_scale_stride, kFill8) ||
        !tail_is(source_index, next_rows * index_stride, kFill8) ||
        !tail_is(source_index_scales, next_rows * index_scale_stride,
                 kFill8) ||
        !tail_is(source_swa, local_after * l, kFill16))
      fail("executor", "step " + std::to_string(step) +
                           " Full runtime wrote an unused state tail");
    if (!tail_is(source_out_hidden, d, kFill16) ||
        !tail_is(source_out_current, l, kFill16) ||
        !tail_is(source_out_selected, selected_rows, kFillI32) ||
        !tail_is(source_out_blocks, block_limit, kFillI32) ||
        !tail_is(source_staged_hidden, d, kFill16) ||
        !tail_is(source_staged_current, l, kFill16) ||
        !tail_is(source_staged_selected, selected_rows, kFillI32) ||
        !tail_is(source_staged_blocks, block_limit, kFillI32))
      fail("executor", "step " + std::to_string(step) +
                           " Full runtime wrote a staged/output tail");
    if (!kv_arena.tails_intact())
      fail("executor", "step " + std::to_string(step) +
                           " Full runtime wrote a KV workspace tail");
    if (!source_arena.tails_intact())
      fail("executor", "step " + std::to_string(step) +
                           " Full runtime wrote an attention tail");

    // Snapshot the formal Full products and the exact committed prefix that
    // layer.21 is allowed to borrow.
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
    const std::int32_t* const source_selected_data =
        source_result.selection.selected.data();
    const std::size_t source_selected_size =
        source_result.selection.selected.size();
    const std::vector<std::int32_t> source_selected_snapshot(
        source_result.selection.selected.begin(),
        source_result.selection.selected.end());

    const std::vector<std::uint8_t> source_after_main(
        source_main.begin(),
        source_main.begin() +
            static_cast<std::ptrdiff_t>(next_rows * main_stride));
    const std::vector<std::uint8_t> source_after_main_scales(
        source_main_scales.begin(),
        source_main_scales.begin() +
            static_cast<std::ptrdiff_t>(next_rows * main_scale_stride));
    const std::vector<std::uint8_t> source_after_index(
        source_index.begin(),
        source_index.begin() +
            static_cast<std::ptrdiff_t>(next_rows * index_stride));
    const std::vector<std::uint8_t> source_after_index_scales(
        source_index_scales.begin(),
        source_index_scales.begin() +
            static_cast<std::ptrdiff_t>(next_rows * index_scale_stride));
    const std::vector<std::uint16_t> source_after_swa(
        source_swa.begin(),
        source_swa.begin() + static_cast<std::ptrdiff_t>(local_after * l));

    // Layer.21 borrows exactly the committed N-row shared prefix and the
    // accepted formal selection adapter.
    const attn::Ratio1ReuseAttentionSharedHistory shared{
        {source_main.data(), next_rows * main_stride},
        {source_main_scales.data(), next_rows * main_scale_stride}};
    const attn::Ratio1ReuseSelection selection =
        attn::make_ratio1_reuse_selection(source_result);

    if (shared.main_packed.data() !=
            source_state.compressed.main_packed.data() ||
        shared.main_packed.size() != next_rows * main_stride ||
        shared.main_scales.data() !=
            source_state.compressed.main_scales.data() ||
        shared.main_scales.size() != next_rows * main_scale_stride)
      fail("executor", "step " + std::to_string(step) +
                           " shared history does not borrow the Full prefix");
    if (selection.position != source_result.selection.pool.position ||
        selection.visible_rows != source_result.selection.pool.visible_rows ||
        selection.selected.data() !=
            source_result.selection.selected.data() ||
        selection.selected.size() !=
            source_result.selection.selected.size())
      fail("executor", "step " + std::to_string(step) +
                           " selection adapter does not borrow the Full result");
    if (selection.position != position || selection.visible_rows != next_rows ||
        selection.selected.size() != reuse_selected_rows)
      fail("executor", "step " + std::to_string(step) +
                           " adapted selection metadata is inconsistent");
    for (std::size_t index = 0; index < selection.selected.size(); ++index) {
      const std::int32_t slot = selection.selected[index];
      if (slot < 0 || static_cast<std::size_t>(slot) >= next_rows)
        fail("executor",
             "step " + std::to_string(step) +
                 " Reuse selected slot is outside the visible rows");
      if (index != 0 && slot <= selection.selected[index - 1])
        fail("executor", "step " + std::to_string(step) +
                             " Reuse selected slots are not strictly ascending");
    }

    const std::vector<std::uint8_t> shared_main_snapshot(
        source_main.begin(),
        source_main.begin() +
            static_cast<std::ptrdiff_t>(next_rows * main_stride));
    const std::vector<std::uint8_t> shared_scales_snapshot(
        source_main_scales.begin(),
        source_main_scales.begin() +
            static_cast<std::ptrdiff_t>(next_rows * main_scale_stride));
    const std::vector<std::int32_t> selection_snapshot(
        selection.selected.begin(), selection.selected.end());

    auto& reuse_state = reuse_fixture.base.state;
    const std::uint16_t* const reuse_swa_data = reuse_state.swa_bf16.data();
    const std::size_t reuse_swa_size = reuse_state.swa_bf16.size();
    const std::vector<std::uint16_t> before_reuse_swa(
        reuse_fixture.base.swa.begin(),
        reuse_fixture.base.swa.begin() +
            static_cast<std::ptrdiff_t>(reuse_local_before * l));

    // Fresh sentinels for the caller workspace and observations. Resetting the
    // underlying accepted fixture never touches the runtime window or state.
    std::fill(reuse_fixture.pre.begin(), reuse_fixture.pre.end(), kFill32);
    std::fill(reuse_fixture.norm_a.begin(), reuse_fixture.norm_a.end(),
              kFill32);
    std::fill(reuse_fixture.norm_b.begin(), reuse_fixture.norm_b.end(),
              kFill32);
    std::fill(reuse_fixture.post_a.begin(), reuse_fixture.post_a.end(),
              kFill32);
    std::fill(reuse_fixture.post_b.begin(), reuse_fixture.post_b.end(),
              kFill32);
    std::fill(reuse_fixture.post_c.begin(), reuse_fixture.post_c.end(),
              kFill32);
    std::fill(reuse_fixture.collapsed.begin(), reuse_fixture.collapsed.end(),
              kFill16);
    std::fill(reuse_fixture.normalized.begin(), reuse_fixture.normalized.end(),
              kFill16);
    std::fill(reuse_fixture.output.begin(), reuse_fixture.output.end(),
              kFill16);
    std::fill(reuse_fixture.trace_collapsed.begin(),
              reuse_fixture.trace_collapsed.end(), kFill16);
    std::fill(reuse_fixture.trace_normalized.begin(),
              reuse_fixture.trace_normalized.end(), kFill16);
    std::fill(reuse_fixture.trace_hidden.begin(),
              reuse_fixture.trace_hidden.end(), kFill16);
    reuse_fixture.base.reset_destinations();

    std::span<std::uint16_t> reuse_residual_out(reuse_fixture.output.data(),
                                                reuse_fixture.output.size());
    std::span<std::uint16_t> reuse_current_out(
        reuse_fixture.base.current_full().data(), l);
    const attn::Ratio1ReuseAttentionSublayerBuffers reuse_out{
        reuse_residual_out, reuse_current_out};
    attn::Ratio1ReuseAttentionSublayerWorkspace reuse_work =
        reuse_fixture.workspace();
    detail::Ratio1ReuseAttentionSublayerTrace reuse_trace{
        std::span<std::uint16_t>(reuse_fixture.trace_collapsed.data(), d),
        std::span<std::uint16_t>(reuse_fixture.trace_normalized.data(), d),
        std::span<std::uint16_t>(reuse_fixture.trace_hidden.data(), d)};

    if (block_mode) {
      const block::Ratio1ReuseBlockParams block_params{reuse_params, ffn_params};
      const block::Ratio1ReuseBlockWorkspace block_work{
          reuse_work, ffn_storage->view(),
          std::span<std::uint16_t>(block_attention_residual.data(), kH * d)};
      const block::Ratio1ReuseBlockBuffers block_out{
          reuse_residual_out, reuse_current_out};
      block::Ratio1ReuseBlockResult block_result{};
      const support::Outcome block_outcome = checked([&] {
        if (public_shape && !trace_requested) {
          block_result = block::ratio1_reuse_block_step(
              residual, incoming_pre, position, reuse_state, shared, selection,
              block_params, block_work, block_out);
        } else if (trace_requested) {
          block::detail::Ratio1ReuseBlockTrace block_trace{
              {block_trace_residual.data(), kH * d},
              {block_trace_pre.data(), kH}};
          block_result = block::detail::trace_ratio1_reuse_block_step(
              residual, incoming_pre, position, reuse_state, shared, selection,
              block_params, block_work, block_out, block_trace,
              public_shape
                  ? detail::kRatio1ReuseAttentionModelShape
                  : detail::Ratio1ReuseAttentionShape{d, r, a, l, g, o},
              ffn_i, ffn_e, kDefaultBudget);
        } else {
          block_result = block::detail::evaluate_ratio1_reuse_block_step(
              residual, incoming_pre, position, reuse_state, shared, selection,
              block_params, block_work, block_out, nullptr,
              detail::Ratio1ReuseAttentionShape{d, r, a, l, g, o}, ffn_i,
              ffn_e, kDefaultBudget);
        }
      });
      if (block_outcome.kind != support::Outcome::ok)
        fail("executor", "step " + std::to_string(step) +
                             " ratio-1 Reuse block: " +
                             block_outcome.message);
      if (std::vector<std::uint16_t>(residual.begin(), residual.end()) !=
          residual_snapshot)
        fail("executor", "step " + std::to_string(step) +
                             " Reuse block changed its input residual");
      if (std::vector<std::uint32_t>(incoming_pre.begin(),
                                     incoming_pre.end()) != incoming_snapshot)
        fail("executor", "step " + std::to_string(step) +
                             " Reuse block changed its input pre");
      if (reuse_state.swa_bf16.data() != reuse_swa_data ||
          reuse_state.swa_bf16.size() != reuse_swa_size)
        fail("executor", "step " + std::to_string(step) +
                             " Reuse block replaced its state descriptor");
      if (reuse_state.next_position != position + 1u)
        fail("executor", "step " + std::to_string(step) +
                             " Reuse block did not advance next_position");
      if (reuse_state.swa_bf16.size() < reuse_local_after * l)
        fail("executor", "step " + std::to_string(step) +
                             " Reuse state capacity is short of progress");
      const std::vector<std::uint16_t> expected_block_swa =
          rolled_window(before_reuse_swa, block_result.current_kv_bf16,
                        reuse_local_after, l);
      if (expected_block_swa.size() != reuse_local_after * l ||
          !std::equal(expected_block_swa.begin(), expected_block_swa.end(),
                      reuse_fixture.base.swa.begin()))
        fail("executor", "step " + std::to_string(step) +
                             " Reuse block did not roll its own window");
      if (block_result.current_kv_bf16.data() !=
              block_out.current_kv_bf16.data() ||
          block_result.current_kv_bf16.size() != l)
        fail("executor", "step " + std::to_string(step) +
                             " Reuse block does not borrow the current KV out");
      for (const std::uint32_t bits : block_result.next_pre_bits)
        if (!finite_bf32(bits))
          fail("executor", "step " + std::to_string(step) +
                               " Reuse block next pre is not finite");
      for (const std::uint16_t bits : block_result.current_kv_bf16)
        if (!finite_bf16(bits))
          fail("executor", "step " + std::to_string(step) +
                               " Reuse block current KV is not finite");
      for (std::size_t index = 0; index < kH * d; ++index)
        if (nan_bf16(reuse_fixture.output[index]))
          fail("executor", "step " + std::to_string(step) +
                               " Reuse block residual contains a NaN");
      if (!tail_is(reuse_fixture.output, kH * d, kFill16) ||
          !tail_is(block_attention_residual, kH * d, kFill16) ||
          !tail_is(reuse_fixture.pre, d, kFill32) ||
          !tail_is(reuse_fixture.norm_a, d, kFill32) ||
          !tail_is(reuse_fixture.norm_b, d, kFill32) ||
          !tail_is(reuse_fixture.post_a, kH * d, kFill32) ||
          !tail_is(reuse_fixture.post_b, kH * d, kFill32) ||
          !tail_is(reuse_fixture.post_c, kH * d, kFill32) ||
          !tail_is(reuse_fixture.collapsed, d, kFill16) ||
          !tail_is(reuse_fixture.normalized, d, kFill16))
        fail("executor", "step " + std::to_string(step) +
                             " Reuse block wrote an unused workspace/output tail");
      if (!reuse_fixture.base.state_tail_intact() ||
          !reuse_fixture.base.work_tails_intact())
        fail("executor", "step " + std::to_string(step) +
                             " Reuse block wrote an unused runtime tail");
      if (trace_requested &&
          (!tail_is(block_trace_residual, kH * d, kFill16) ||
           !tail_is(block_trace_pre, kH, kFill32)))
        fail("executor", "step " + std::to_string(step) +
                             " Reuse block wrote an unused observation tail");
      if (std::vector<std::uint8_t>(
              source_main.begin(),
              source_main.begin() +
                  static_cast<std::ptrdiff_t>(next_rows * main_stride)) !=
              shared_main_snapshot ||
          std::vector<std::uint8_t>(
              source_main_scales.begin(),
              source_main_scales.begin() +
                  static_cast<std::ptrdiff_t>(next_rows * main_scale_stride)) !=
              shared_scales_snapshot ||
          std::vector<std::int32_t>(selection.selected.begin(),
                                    selection.selected.end()) !=
              selection_snapshot)
        fail("executor", "step " + std::to_string(step) +
                             " Reuse block mutated its borrowed handoff");
      if (source_result.selection.selected.data() != source_selected_data ||
          source_result.selection.selected.size() != source_selected_size ||
          std::vector<std::int32_t>(source_result.selection.selected.begin(),
                                    source_result.selection.selected.end()) !=
              source_selected_snapshot)
        fail("executor", "step " + std::to_string(step) +
                             " Reuse block changed a Full formal product");

      std::string line(kVersion);
      line += " step ";
      line += std::to_string(step);
      line += " ; next=";
      line += std::to_string(source_state.next_position);
      line += " ; pool_position=";
      line += std::to_string(source_result.selection.pool.position);
      line += " ; pool_visible=";
      line += std::to_string(source_result.selection.pool.visible_rows);
      line += " ; r_next=";
      line += std::to_string(reuse_state.next_position);
      line += " ; r_selection_position=";
      line += std::to_string(selection.position);
      line += " ; r_selection_visible=";
      line += std::to_string(selection.visible_rows);
      emit(line, "main_packed",
           std::span<const std::uint8_t>(source_main.data(),
                                         next_rows * main_stride),
           1);
      emit(line, "main_scales",
           std::span<const std::uint8_t>(source_main_scales.data(),
                                         next_rows * main_scale_stride),
           1);
      emit(line, "index_packed",
           std::span<const std::uint8_t>(source_index.data(),
                                         next_rows * index_stride),
           1);
      emit(line, "index_scales",
           std::span<const std::uint8_t>(source_index_scales.data(),
                                         next_rows * index_scale_stride),
           1);
      emit(line, "swa_bf16",
           std::span<const std::uint16_t>(source_swa.data(), local_after * l),
           2);
      emit(line, "hidden_bf16", source_result.hidden_bf16, 2);
      emit(line, "current_kv_bf16", source_result.current_kv_bf16, 2);
      emit(line, "selected", source_result.selection.selected, 4);
      emit(line, "candidate_blocks", source_result.selection.pool.blocks, 4);
      emit(line, "r_swa_bf16",
           std::span<const std::uint16_t>(reuse_fixture.base.swa.data(),
                                         reuse_local_after * l),
           2);
      emit(line, "r_residual_bf16",
           std::span<const std::uint16_t>(reuse_fixture.output.data(), kH * d),
           2);
      emit(line, "r_next_pre_bits",
           std::span<const std::uint32_t>(block_result.next_pre_bits.data(),
                                          block_result.next_pre_bits.size()),
           4);
      emit(line, "r_current_kv_bf16", block_result.current_kv_bf16, 2);
      if (trace_requested) {
        emit(line, "attention_residual_bf16",
             std::span<const std::uint16_t>(block_trace_residual.data(),
                                            kH * d),
             2);
        emit(line, "attention_pre_bits",
             std::span<const std::uint32_t>(block_trace_pre.data(), kH), 4);
      }
      response += line;
      response += '\n';
      continue;
    }

    attn::Ratio1ReuseAttentionSublayerResult reuse_result{};
    const support::Outcome reuse_outcome = checked(
        [&] {
          if (public_shape && !trace_requested) {
            reuse_result = attn::ratio1_reuse_attention_sublayer_step(
                residual, incoming_pre, position, reuse_state, shared,
                selection, reuse_params, reuse_work, reuse_out);
          } else if (trace_requested) {
            reuse_result =
                detail::trace_ratio1_reuse_attention_sublayer_step(
                    residual, incoming_pre, position, reuse_state, shared,
                    selection, reuse_params, reuse_work, reuse_out, reuse_trace,
                    public_shape ? detail::kRatio1ReuseAttentionModelShape
                                 : detail::Ratio1ReuseAttentionShape{
                                       d, r, a, l, g, o},
                    kDefaultBudget);
          } else {
            reuse_result =
                detail::evaluate_ratio1_reuse_attention_sublayer_step(
                    residual, incoming_pre, position, reuse_state, shared,
                    selection, reuse_params, reuse_work, reuse_out, nullptr,
                    detail::Ratio1ReuseAttentionShape{d, r, a, l, g, o},
                    kDefaultBudget);
          }
        });
    if (reuse_outcome.kind != support::Outcome::ok)
      fail("executor", "step " + std::to_string(step) +
                           " ratio-1 Reuse sublayer: " +
                           reuse_outcome.message);
    if (std::vector<std::uint16_t>(residual.begin(), residual.end()) !=
        residual_snapshot)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer changed its input residual");
    if (std::vector<std::uint32_t>(incoming_pre.begin(),
                                   incoming_pre.end()) != incoming_snapshot)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer changed its input pre");
    if (inputs.source.size() != header.steps * d ||
        inputs.residual.size() != header.steps * kH * d ||
        inputs.incoming_pre.size() != header.steps * kH)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer changed the input stream");

    if (reuse_state.swa_bf16.data() != reuse_swa_data ||
        reuse_state.swa_bf16.size() != reuse_swa_size)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer replaced its state descriptor");
    if (reuse_state.next_position != position + 1u)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer did not advance next_position");
    if (reuse_state.swa_bf16.size() < reuse_local_after * l)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse state capacity is short of progress");

    const std::vector<std::uint16_t> expected_reuse_swa =
        rolled_window(before_reuse_swa, reuse_result.current_kv_bf16,
                      reuse_local_after, l);
    if (expected_reuse_swa.size() != reuse_local_after * l ||
        !std::equal(expected_reuse_swa.begin(), expected_reuse_swa.end(),
                    reuse_fixture.base.swa.begin()))
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer did not roll its own window");

    if (reuse_result.current_kv_bf16.data() !=
            reuse_out.current_kv_bf16.data() ||
        reuse_result.current_kv_bf16.size() != l)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse result does not borrow the current KV out");
    for (const std::uint32_t bits : reuse_result.next_pre_bits)
      if (!finite_bf32(bits))
        fail("executor", "step " + std::to_string(step) +
                             " Reuse next pre is not finite");
    for (const std::uint16_t bits : reuse_result.current_kv_bf16)
      if (!finite_bf16(bits))
        fail("executor", "step " + std::to_string(step) +
                             " Reuse current KV is not finite");
    for (std::size_t index = 0; index < kH * d; ++index)
      if (nan_bf16(reuse_fixture.output[index]))
        fail("executor", "step " + std::to_string(step) +
                             " Reuse residual contains a NaN");

    if (!tail_is(reuse_fixture.output, kH * d, kFill16) ||
        !tail_is(reuse_fixture.pre, d, kFill32) ||
        !tail_is(reuse_fixture.norm_a, d, kFill32) ||
        !tail_is(reuse_fixture.norm_b, d, kFill32) ||
        !tail_is(reuse_fixture.post_a, kH * d, kFill32) ||
        !tail_is(reuse_fixture.post_b, kH * d, kFill32) ||
        !tail_is(reuse_fixture.post_c, kH * d, kFill32) ||
        !tail_is(reuse_fixture.collapsed, d, kFill16) ||
        !tail_is(reuse_fixture.normalized, d, kFill16))
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer wrote an unused workspace/output tail");
    if (!reuse_fixture.base.state_tail_intact())
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer wrote an unused state tail");
    if (!reuse_fixture.base.work_tails_intact())
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer wrote a workspace tail");
    if (!tail_is(reuse_fixture.trace_collapsed, d, kFill16) ||
        !tail_is(reuse_fixture.trace_normalized, d, kFill16) ||
        !tail_is(reuse_fixture.trace_hidden, d, kFill16))
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer wrote an unused observation tail");
    if (!trace_requested &&
        !(all_fill(reuse_fixture.trace_collapsed, kFill16) &&
          all_fill(reuse_fixture.trace_normalized, kFill16) &&
          all_fill(reuse_fixture.trace_hidden, kFill16)))
      fail("executor", "step " + std::to_string(step) +
                           " ordinary Reuse sublayer wrote observations");

    // The source layer must be byte-identical after the consumer call.
    if (std::vector<std::uint8_t>(
            source_main.begin(),
            source_main.begin() +
                static_cast<std::ptrdiff_t>(next_rows * main_stride)) !=
            source_after_main ||
        std::vector<std::uint8_t>(
            source_main_scales.begin(),
            source_main_scales.begin() +
                static_cast<std::ptrdiff_t>(next_rows * main_scale_stride)) !=
            source_after_main_scales ||
        std::vector<std::uint8_t>(
            source_index.begin(),
            source_index.begin() +
                static_cast<std::ptrdiff_t>(next_rows * index_stride)) !=
            source_after_index ||
        std::vector<std::uint8_t>(
            source_index_scales.begin(),
            source_index_scales.begin() +
                static_cast<std::ptrdiff_t>(next_rows * index_scale_stride)) !=
            source_after_index_scales ||
        std::vector<std::uint16_t>(
            source_swa.begin(),
            source_swa.begin() +
                static_cast<std::ptrdiff_t>(local_after * l)) !=
            source_after_swa)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer changed the Full state borrow");
    if (std::vector<std::uint8_t>(
            source_main.begin(),
            source_main.begin() +
                static_cast<std::ptrdiff_t>(next_rows * main_stride)) !=
            shared_main_snapshot ||
        std::vector<std::uint8_t>(
            source_main_scales.begin(),
            source_main_scales.begin() +
                static_cast<std::ptrdiff_t>(next_rows * main_scale_stride)) !=
            shared_scales_snapshot ||
        std::vector<std::int32_t>(selection.selected.begin(),
                                  selection.selected.end()) !=
            selection_snapshot)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer mutated its borrowed handoff");
    if (std::vector<std::uint16_t>(source_result.hidden_bf16.begin(),
                                   source_result.hidden_bf16.end()) !=
            source_hidden_snapshot ||
        std::vector<std::uint16_t>(source_result.current_kv_bf16.begin(),
                                   source_result.current_kv_bf16.end()) !=
            source_current_snapshot ||
        source_result.selection.selected.data() != source_selected_data ||
        source_result.selection.selected.size() != source_selected_size ||
        std::vector<std::int32_t>(source_result.selection.selected.begin(),
                                  source_result.selection.selected.end()) !=
            source_selected_snapshot)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer changed a Full formal product");
    if (pool.blocks.data() != pool_data || pool.blocks.size() != pool_size ||
        pool.position != pool_position || pool.visible_rows != pool_visible ||
        std::vector<std::int32_t>(pool.blocks.begin(), pool.blocks.end()) !=
            pool_snapshot)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse sublayer changed the Full pool");
    if (selection.selected.data() != source_selected_data ||
        selection.selected.size() != source_selected_size)
      fail("executor", "step " + std::to_string(step) +
                           " Reuse selection stopped borrowing the Full result");

    std::string line(kVersion);
    line += " step ";
    line += std::to_string(step);
    line += " ; next=";
    line += std::to_string(source_state.next_position);
    line += " ; pool_position=";
    line += std::to_string(source_result.selection.pool.position);
    line += " ; pool_visible=";
    line += std::to_string(source_result.selection.pool.visible_rows);
    line += " ; r_next=";
    line += std::to_string(reuse_state.next_position);
    line += " ; r_selection_position=";
    line += std::to_string(selection.position);
    line += " ; r_selection_visible=";
    line += std::to_string(selection.visible_rows);
    emit(line, "main_packed",
         std::span<const std::uint8_t>(source_main.data(),
                                       next_rows * main_stride),
         1);
    emit(line, "main_scales",
         std::span<const std::uint8_t>(source_main_scales.data(),
                                       next_rows * main_scale_stride),
         1);
    emit(line, "index_packed",
         std::span<const std::uint8_t>(source_index.data(),
                                       next_rows * index_stride),
         1);
    emit(line, "index_scales",
         std::span<const std::uint8_t>(source_index_scales.data(),
                                       next_rows * index_scale_stride),
         1);
    emit(line, "swa_bf16",
         std::span<const std::uint16_t>(source_swa.data(), local_after * l), 2);
    emit(line, "hidden_bf16", source_result.hidden_bf16, 2);
    emit(line, "current_kv_bf16", source_result.current_kv_bf16, 2);
    emit(line, "selected", source_result.selection.selected, 4);
    emit(line, "candidate_blocks", source_result.selection.pool.blocks, 4);
    emit(line, "r_swa_bf16",
         std::span<const std::uint16_t>(reuse_fixture.base.swa.data(),
                                       reuse_local_after * l),
         2);
    emit(line, "r_residual_bf16",
         std::span<const std::uint16_t>(reuse_fixture.output.data(), kH * d), 2);
    emit(line, "r_next_pre_bits",
         std::span<const std::uint32_t>(reuse_result.next_pre_bits.data(),
                                        reuse_result.next_pre_bits.size()),
         4);
    emit(line, "r_current_kv_bf16", reuse_result.current_kv_bf16, 2);
    emit(line, "r_selected", selection.selected, 4);
    if (trace_requested) {
      emit(line, "collapsed_bf16",
           std::span<const std::uint16_t>(
               reuse_fixture.trace_collapsed.data(), d),
           2);
      emit(line, "normalized_bf16",
           std::span<const std::uint16_t>(
               reuse_fixture.trace_normalized.data(), d),
           2);
      emit(line, "attention_hidden_bf16",
           std::span<const std::uint16_t>(
               reuse_fixture.trace_hidden.data(), d),
           2);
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
  if (read_converted(source_converted_path, middle * group_k,
                     "converted source wo_a") != source_converted)
    fail("io", "the converted source wo_a changed during the run");
  if (read_converted(reuse_converted_path, middle * group_k,
                     "converted reuse wo_a") != reuse_converted)
    fail("io", "the converted reuse wo_a changed during the run");
  if (read_file(inputs_path, kMaxInputBytes, "inputs") != inputs_raw_snapshot)
    fail("io", "the inputs file changed during the run");
  if (inputs.source != inputs_source_snapshot ||
      inputs.residual != inputs_residual_snapshot ||
      inputs.incoming_pre != inputs_pre_snapshot)
    fail("executor", "a decoded input changed during the run");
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
  std::string source_converted_path;
  std::string reuse_converted_path;
  std::string trace_text;
  bool descriptor_set = false;
  bool inputs_set = false;
  bool source_converted_set = false;
  bool reuse_converted_set = false;
  bool trace_set = false;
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
    } else if (option == "--converted-source-wo-a") {
      if (index + 1 >= argc || source_converted_set)
        fail("protocol", "invalid --converted-source-wo-a");
      source_converted_path = argv[++index];
      if (source_converted_path.empty())
        fail("protocol", "empty --converted-source-wo-a");
      source_converted_set = true;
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
      if (descriptor.header.op != op || inputs_set || source_converted_set ||
          reuse_converted_set || trace_set)
        fail("protocol", "conversion argument or descriptor mismatch");
      output = convert_woa(descriptor);
      output += '\n';
    } else if (op == "run" || op == "run-block") {
      if (descriptor.header.op != op || !inputs_set ||
          !source_converted_set || !reuse_converted_set || !trace_set)
        fail("protocol",
             "run requires --inputs, --converted-source-wo-a, "
             "--converted-reuse-wo-a and --trace");
      if (trace_text != "0" && trace_text != "1")
        fail("protocol", "--trace must be 0 or 1");
      output = run(descriptor, inputs_path, source_converted_path,
                   reuse_converted_path, trace_text == "1");
    } else {
      fail("protocol",
           "operation must be convert-source-woa, convert-reuse-woa or "
           "run/run-block");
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
