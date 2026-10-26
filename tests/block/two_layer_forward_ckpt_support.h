#pragma once

#include "../core/ckpt_exec_support.h"
#include "../attn/engram_detail.h"
#include "df/attn/swa_attention.h"
#include "df/block/two_layer_forward.h"
#include "df/core/rope.h"
#include "layer1_block_ckpt_support.h"
#include "swa_block_ckpt_support.h"
#include "two_layer_forward_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// P0047 test-only two-layer request protocol and storage owner. It reuses both
// accepted checkpoint workspaces unchanged for the nested layers, adds only the
// three staging spans required by two_layer_forward, and keeps the two trace
// copies separate from every workspace. The parser accepts the same per-layer
// tensor vocabulary as the P0046 executor with an explicit layer.0/layer.1
// prefix, so the two bound descriptor sets can never be confused by shape.
namespace df::test::two_layer_ckpt {

namespace support = df::test::ckpt;

using BlockShape = df::test::swa_ckpt::Shape;
using EngramShape = df::attn::detail::EngramShape;
using Descriptor = support::Descriptor;
using IntervalStore = df::test::layer1_ckpt::IntervalStore;

inline constexpr std::size_t kH = df::core::kMhcCopies;
inline constexpr std::size_t kMix = df::core::kMhcMixCount;
inline constexpr std::size_t kBlock = 32;
inline constexpr std::size_t kCopies = df::attn::detail::kEngramCopies;
inline constexpr std::size_t kTableRows = df::attn::detail::kEngramTableRows;
inline constexpr std::size_t kMaxExperts = 65536;

struct TypedDescriptor {
  Descriptor value{};
  std::string dtype;
  bool seen = false;
};

struct Row {
  std::size_t column = 0;
  std::int64_t hash_id = 0;
  Descriptor weight{};
  Descriptor scale{};
};

struct LayerRequest {
  TypedDescriptor wq_a_weight{}, wq_a_scale{}, wq_b_weight{}, wq_b_scale{};
  TypedDescriptor wkv_weight{}, wkv_scale{}, q_norm{}, kv_norm{}, sink{};
  TypedDescriptor wo_a_bf16{}, wo_b_weight{}, wo_b_scale{};
  TypedDescriptor hc_attn_fn{}, hc_attn_base{}, hc_attn_scale{}, attn_norm{};
  TypedDescriptor gate_weight{}, gate_bias{}, hc_ffn_fn{}, hc_ffn_base{},
      hc_ffn_scale{}, ffn_norm{};
  std::array<TypedDescriptor, 3> shared_weight{}, shared_scale{};
  std::vector<TypedDescriptor> experts;
};

struct Request {
  enum class Op { none, convert, run } op = Op::none;
  bool op_seen = false, protocol_seen = false, head_seen = false;
  bool test = false, test_seen = false;
  bool trace = false, trace_seen = false;
  bool residual_seen = false, pre_seen = false;
  bool history0_seen = false, history1_seen = false, output_seen = false;
  bool rows_seen = false, cols_seen = false;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0, n = 0, i = 0;
  std::size_t c = 0, j = 0, position = 0, rows = 0, cols = 0;
  bool d_seen = false, r_seen = false, a_seen = false, l_seen = false;
  bool g_seen = false, o_seen = false, n_seen = false, i_seen = false;
  bool c_seen = false, j_seen = false, position_seen = false;
  std::vector<std::string> paths;
  std::vector<std::uint16_t> residual, history0, history1;
  std::vector<std::uint32_t> incoming_pre;
  std::vector<Row> engram_rows;
  TypedDescriptor wo_a_weight{}, wo_a_scale{};
  TypedDescriptor engram_wkv_weight{}, engram_wkv_scale{}, engram_q_weight{},
      engram_k_weight{};
  LayerRequest layer0{}, layer1{};
  std::string output;
};

inline std::uint64_t decimal(std::string_view text, const char* name,
                             const std::string& program) {
  return support::integer(text, 10, name, program);
}

inline std::uint64_t hexadecimal(std::string_view text,
                                 const std::string& program,
                                 const char* name = "token") {
  return support::integer(text, 16, name, program);
}

inline bool flag(std::string_view text, const char* name,
                 const std::string& program) {
  if (text == "0") return false;
  if (text == "1") return true;
  support::die(program, std::string(name) + " must be exactly 0 or 1");
}

inline std::string path_from_hex(std::string_view text,
                                 const std::string& program) {
  if (text.empty() || text.size() % 2 != 0)
    support::die(program, "path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const std::uint64_t value =
        hexadecimal(text.substr(index, 2), program, "path byte");
    if (value == 0) support::die(program, "path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  if (path.front() != '/')
    support::die(program, "path must be absolute");
  return path;
}

inline void set_size(std::size_t& target, bool& seen, std::string_view text,
                     const char* name, const std::string& program) {
  if (seen)
    support::die(program, std::string("duplicate head field ") + name);
  target = static_cast<std::size_t>(decimal(text, name, program));
  seen = true;
}

inline void tokens16(std::vector<std::uint16_t>& output,
                     const std::vector<std::string_view>& fields,
                     const std::string& program) {
  for (std::size_t index = 1; index < fields.size(); ++index) {
    const auto value = hexadecimal(fields[index], program);
    if (value > 0xFFFFu)
      support::die(program, "BF16 token out of range");
    output.push_back(static_cast<std::uint16_t>(value));
  }
}

inline void tokens32(std::vector<std::uint32_t>& output,
                     const std::vector<std::string_view>& fields,
                     const std::string& program) {
  for (std::size_t index = 1; index < fields.size(); ++index) {
    const auto value = hexadecimal(fields[index], program);
    if (value > 0xFFFFFFFFu)
      support::die(program, "FP32 token out of range");
    output.push_back(static_cast<std::uint32_t>(value));
  }
}

inline void typed_descriptor(TypedDescriptor& target,
                             const std::vector<std::string_view>& fields,
                             std::size_t dtype_at, const char* expected,
                             const char* name, const std::string& program) {
  if (target.seen)
    support::die(program, std::string("duplicate ") + name);
  if (fields.size() != dtype_at + 4)
    support::die(program, std::string(name) + " field count");
  target.dtype = std::string(fields[dtype_at]);
  if (target.dtype != expected)
    support::die(program,
                 std::string(name) + " dtype must be " + expected);
  target.value = support::descriptor(fields, dtype_at + 1, program);
  target.seen = true;
}

inline void typed_hc_descriptor(TypedDescriptor& target,
                                const std::vector<std::string_view>& fields,
                                std::size_t dtype_at, const char* name,
                                const std::string& program) {
  if (target.seen)
    support::die(program, std::string("duplicate ") + name);
  if (fields.size() != dtype_at + 4)
    support::die(program, std::string(name) + " field count");
  target.dtype = std::string(fields[dtype_at]);
  if (target.dtype != "f32" && target.dtype != "bf16")
    support::die(program,
                 std::string(name) + " dtype must be f32 or bf16");
  target.value = support::descriptor(fields, dtype_at + 1, program);
  target.seen = true;
}

inline Descriptor row_descriptor(const std::vector<std::string_view>& fields,
                                 std::size_t first,
                                 const std::string& program) {
  return {static_cast<std::size_t>(decimal(fields[first], "file index", program)),
          static_cast<std::size_t>(decimal(fields[first + 1], "offset", program)),
          static_cast<std::size_t>(decimal(fields[first + 2], "length", program))};
}

inline std::size_t exact_bytes(std::size_t count, std::size_t element,
                               const std::string& program) {
  return support::product(count, element, program);
}

inline std::size_t element_bytes(const TypedDescriptor& descriptor,
                                 const std::string& program) {
  if (descriptor.dtype == "f32") return 4;
  if (descriptor.dtype == "bf16") return 2;
  support::die(program, "unsupported parameter storage dtype");
}

inline void expect_length(const TypedDescriptor& descriptor, std::size_t wanted,
                          const char* name, const std::string& program) {
  if (descriptor.value.length != wanted)
    support::die(program, std::string(name) + " length mismatch");
}

inline bool layer_empty(const LayerRequest& layer) {
  const std::array<const TypedDescriptor*, 22> fields{
      &layer.wq_a_weight, &layer.wq_a_scale, &layer.wq_b_weight,
      &layer.wq_b_scale, &layer.wkv_weight, &layer.wkv_scale, &layer.q_norm,
      &layer.kv_norm, &layer.sink, &layer.wo_a_bf16, &layer.wo_b_weight,
      &layer.wo_b_scale, &layer.hc_attn_fn, &layer.hc_attn_base,
      &layer.hc_attn_scale, &layer.attn_norm, &layer.gate_weight,
      &layer.gate_bias, &layer.hc_ffn_fn, &layer.hc_ffn_base,
      &layer.hc_ffn_scale, &layer.ffn_norm};
  if (std::any_of(fields.begin(), fields.end(),
                  [](const TypedDescriptor* item) { return item->seen; }))
    return false;
  if (std::any_of(layer.shared_weight.begin(), layer.shared_weight.end(),
                  [](const TypedDescriptor& item) { return item.seen; }) ||
      std::any_of(layer.shared_scale.begin(), layer.shared_scale.end(),
                  [](const TypedDescriptor& item) { return item.seen; }) ||
      std::any_of(layer.experts.begin(), layer.experts.end(),
                  [](const TypedDescriptor& item) { return item.seen; }))
    return false;
  return true;
}

inline void validate_layer(const LayerRequest& layer, std::size_t d,
                           std::size_t r, std::size_t a, std::size_t l,
                           std::size_t g, std::size_t o, std::size_t n,
                           std::size_t i, const std::string& program) {
  const std::array<const TypedDescriptor*, 22> required{
      &layer.wq_a_weight, &layer.wq_a_scale, &layer.wq_b_weight,
      &layer.wq_b_scale, &layer.wkv_weight, &layer.wkv_scale, &layer.q_norm,
      &layer.kv_norm, &layer.sink, &layer.wo_a_bf16, &layer.wo_b_weight,
      &layer.wo_b_scale, &layer.hc_attn_fn, &layer.hc_attn_base,
      &layer.hc_attn_scale, &layer.attn_norm, &layer.gate_weight,
      &layer.gate_bias, &layer.hc_ffn_fn, &layer.hc_ffn_base,
      &layer.hc_ffn_scale, &layer.ffn_norm};
  for (const TypedDescriptor* descriptor : required) {
    if (!descriptor->seen)
      support::die(program, "run request is missing a layer tensor");
  }
  if (!std::all_of(layer.shared_weight.begin(), layer.shared_weight.end(),
                   [](const TypedDescriptor& item) { return item.seen; }) ||
      !std::all_of(layer.shared_scale.begin(), layer.shared_scale.end(),
                   [](const TypedDescriptor& item) { return item.seen; }) ||
      !std::all_of(layer.experts.begin(), layer.experts.end(),
                   [](const TypedDescriptor& item) { return item.seen; }))
    support::die(program, "run request is missing a shared/expert tensor");

  const std::size_t q_count = support::product(a, l, program);
  const std::size_t middle = support::product(g, o, program);
  const std::size_t group_k = q_count / g;
  expect_length(layer.wq_a_weight, exact_bytes(r, d, program), "wq_a_weight", program);
  expect_length(layer.wq_a_scale,
                exact_bytes(r / kBlock, d / kBlock, program), "wq_a_scale", program);
  expect_length(layer.wq_b_weight, exact_bytes(q_count, r, program), "wq_b_weight", program);
  expect_length(layer.wq_b_scale,
                exact_bytes(q_count / kBlock, r / kBlock, program), "wq_b_scale", program);
  expect_length(layer.wkv_weight, exact_bytes(l, d, program), "wkv_weight", program);
  expect_length(layer.wkv_scale,
                exact_bytes(l / kBlock, d / kBlock, program), "wkv_scale", program);
  expect_length(layer.q_norm, exact_bytes(r, 2, program), "q_norm", program);
  expect_length(layer.kv_norm, exact_bytes(l, 2, program), "kv_norm", program);
  expect_length(layer.sink, exact_bytes(a, 4, program), "sink", program);
  expect_length(layer.wo_a_bf16,
                exact_bytes(middle, group_k * 2, program), "wo_a_bf16", program);
  expect_length(layer.wo_b_weight, exact_bytes(d, middle, program), "wo_b_weight", program);
  expect_length(layer.wo_b_scale,
                exact_bytes(d / kBlock, middle / kBlock, program), "wo_b_scale", program);

  const std::size_t hc_fn_extent =
      support::product(support::product(kMix, kH, program), d, program);
  const std::size_t gate_row_extent = support::product(d, 2, program);
  for (const auto& [descriptor, name] :
       {std::pair{std::cref(layer.hc_attn_fn), "hc_attn_fn"},
        std::pair{std::cref(layer.hc_ffn_fn), "hc_ffn_fn"}}) {
    expect_length(descriptor.get(),
                  exact_bytes(hc_fn_extent,
                              element_bytes(descriptor.get(), program), program),
                  name, program);
  }
  for (const auto& [descriptor, name] :
       {std::pair{std::cref(layer.hc_attn_base), "hc_attn_base"},
        std::pair{std::cref(layer.hc_ffn_base), "hc_ffn_base"}}) {
    expect_length(descriptor.get(),
                  exact_bytes(kMix, element_bytes(descriptor.get(), program), program),
                  name, program);
  }
  for (const auto& [descriptor, name] :
       {std::pair{std::cref(layer.hc_attn_scale), "hc_attn_scale"},
        std::pair{std::cref(layer.hc_ffn_scale), "hc_ffn_scale"}}) {
    expect_length(descriptor.get(),
                  exact_bytes(3, element_bytes(descriptor.get(), program), program),
                  name, program);
  }
  expect_length(layer.attn_norm, exact_bytes(d, 2, program), "attn_norm", program);
  expect_length(layer.ffn_norm, exact_bytes(d, 2, program), "ffn_norm", program);
  expect_length(layer.gate_weight,
                support::product(n, gate_row_extent, program),
                "gate_weight", program);
  expect_length(layer.gate_bias, support::product(n, 4, program),
                "gate_bias", program);

  const std::array<std::size_t, 3> shared_rows{i, d, i};
  const std::array<std::size_t, 3> shared_cols{d, i, d};
  for (std::size_t matrix = 0; matrix < 3; ++matrix) {
    expect_length(layer.shared_weight[matrix],
                  exact_bytes(shared_rows[matrix], shared_cols[matrix], program),
                  "shared weight", program);
    expect_length(layer.shared_scale[matrix],
                  exact_bytes(shared_rows[matrix] / kBlock,
                              shared_cols[matrix] / kBlock, program),
                  "shared scale", program);
  }
  const std::array<std::size_t, 3> expert_rows{i, d, i};
  const std::array<std::size_t, 3> expert_cols{d, i, d};
  if (layer.experts.size() != support::product(n, 6, program))
    support::die(program, "expert descriptor count mismatch");
  for (std::size_t id = 0; id < n; ++id) {
    for (std::size_t matrix = 0; matrix < 3; ++matrix) {
      const std::size_t index = id * 6 + matrix * 2;
      expect_length(layer.experts[index],
                    exact_bytes(expert_rows[matrix], expert_cols[matrix] / 2, program),
                    "expert weight", program);
      expect_length(layer.experts[index + 1],
                    exact_bytes(expert_rows[matrix], expert_cols[matrix] / kBlock,
                                program),
                    "expert scale", program);
    }
  }
}

inline Request parse(std::string_view text, const std::string& program) {
  Request request;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t end = text.find('\n', start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    std::string_view line = text.substr(start, stop - start);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    const auto fields = support::split(line);
    if (!fields.empty() && fields[0][0] != '#') {
      const auto key = fields[0];
      if (key == "head") {
        if (request.head_seen) support::die(program, "duplicate head");
        for (std::size_t index = 1; index < fields.size(); ++index) {
          const std::size_t equal = fields[index].find('=');
          if (equal == std::string_view::npos)
            support::die(program, "malformed head field");
          const auto name = fields[index].substr(0, equal);
          const auto value = fields[index].substr(equal + 1);
          if (name == "op") {
            if (request.op_seen) support::die(program, "duplicate op");
            if (value == "convert") request.op = Request::Op::convert;
            else if (value == "run") request.op = Request::Op::run;
            else support::die(program, "op must be convert or run");
            request.op_seen = true;
          } else if (name == "protocol") {
            if (request.protocol_seen || value != "two-layer-forward-v1")
              support::die(program, "protocol must be two-layer-forward-v1");
            request.protocol_seen = true;
          } else if (name == "d") set_size(request.d, request.d_seen, value, "d", program);
          else if (name == "r") set_size(request.r, request.r_seen, value, "r", program);
          else if (name == "a") set_size(request.a, request.a_seen, value, "a", program);
          else if (name == "l") set_size(request.l, request.l_seen, value, "l", program);
          else if (name == "g") set_size(request.g, request.g_seen, value, "g", program);
          else if (name == "o") set_size(request.o, request.o_seen, value, "o", program);
          else if (name == "n") set_size(request.n, request.n_seen, value, "n", program);
          else if (name == "i") set_size(request.i, request.i_seen, value, "i", program);
          else if (name == "c") set_size(request.c, request.c_seen, value, "c", program);
          else if (name == "j") set_size(request.j, request.j_seen, value, "j", program);
          else if (name == "position")
            set_size(request.position, request.position_seen, value, "position", program);
          else if (name == "rows") set_size(request.rows, request.rows_seen, value, "rows", program);
          else if (name == "cols") set_size(request.cols, request.cols_seen, value, "cols", program);
          else if (name == "trace") {
            if (request.trace_seen) support::die(program, "duplicate trace");
            request.trace = flag(value, "trace", program);
            request.trace_seen = true;
          } else if (name == "test") {
            if (request.test_seen) support::die(program, "duplicate test");
            request.test = flag(value, "test", program);
            request.test_seen = true;
          } else {
            support::die(program, "unknown head field");
          }
        }
        request.head_seen = true;
        if (request.n_seen) {
          if (request.n == 0 || request.n > kMaxExperts)
            support::die(program, "expert count is outside the supported range");
          if (request.n > std::numeric_limits<std::size_t>::max() / 6)
            support::die(program, "expert descriptor count overflows");
          request.layer0.experts.resize(6 * request.n);
          request.layer1.experts.resize(6 * request.n);
        }
      } else if (key == "file") {
        if (fields.size() != 3) support::die(program, "file field count");
        const std::size_t index =
            static_cast<std::size_t>(decimal(fields[1], "file index", program));
        if (index != request.paths.size())
          support::die(program, "file indices must be contiguous");
        request.paths.push_back(path_from_hex(fields[2], program));
      } else if (key == "residual") {
        if (request.residual_seen) support::die(program, "duplicate residual");
        tokens16(request.residual, fields, program);
        request.residual_seen = true;
      } else if (key == "pre") {
        if (request.pre_seen) support::die(program, "duplicate pre");
        tokens32(request.incoming_pre, fields, program);
        request.pre_seen = true;
      } else if (key == "history0") {
        if (request.history0_seen) support::die(program, "duplicate history0");
        tokens16(request.history0, fields, program);
        request.history0_seen = true;
      } else if (key == "history1") {
        if (request.history1_seen) support::die(program, "duplicate history1");
        tokens16(request.history1, fields, program);
        request.history1_seen = true;
      } else if (key == "row") {
        if (fields.size() != 11) support::die(program, "row field count");
        Row row;
        row.column = static_cast<std::size_t>(decimal(fields[1], "row column", program));
        const std::uint64_t id = decimal(fields[2], "hash id", program);
        if (id >= kTableRows)
          support::die(program, "hash id is outside the Engram table");
        row.hash_id = static_cast<std::int64_t>(id);
        if (fields[3] != "f8_e4m3" || fields[7] != "f8_e8m0")
          support::die(program, "row dtype mismatch");
        row.weight = row_descriptor(fields, 4, program);
        row.scale = row_descriptor(fields, 8, program);
        request.engram_rows.push_back(row);
      } else if (key == "output") {
        if (request.output_seen || fields.size() != 2)
          support::die(program, "invalid output");
        request.output = path_from_hex(fields[1], program);
        request.output_seen = true;
      } else if (key == "wo_a_weight") {
        typed_descriptor(request.wo_a_weight, fields, 1, "f8_e4m3",
                         "wo_a_weight", program);
      } else if (key == "wo_a_scale") {
        typed_descriptor(request.wo_a_scale, fields, 1, "f8_e8m0",
                         "wo_a_scale", program);
      } else if (key == "layer0" || key == "layer1") {
        if (fields.size() < 2) support::die(program, "empty layer field");
        const bool first = key == "layer0";
        LayerRequest& layer = first ? request.layer0 : request.layer1;
        const auto name = fields[1];
        const std::string tag = std::string(key) + " " + std::string(name);
        if (name == "wq_a_weight")
          typed_descriptor(layer.wq_a_weight, fields, 2, "f8_e4m3", tag.c_str(), program);
        else if (name == "wq_a_scale")
          typed_descriptor(layer.wq_a_scale, fields, 2, "f8_e8m0", tag.c_str(), program);
        else if (name == "wq_b_weight")
          typed_descriptor(layer.wq_b_weight, fields, 2, "f8_e4m3", tag.c_str(), program);
        else if (name == "wq_b_scale")
          typed_descriptor(layer.wq_b_scale, fields, 2, "f8_e8m0", tag.c_str(), program);
        else if (name == "wkv_weight")
          typed_descriptor(layer.wkv_weight, fields, 2, "f8_e4m3", tag.c_str(), program);
        else if (name == "wkv_scale")
          typed_descriptor(layer.wkv_scale, fields, 2, "f8_e8m0", tag.c_str(), program);
        else if (name == "q_norm")
          typed_descriptor(layer.q_norm, fields, 2, "bf16", tag.c_str(), program);
        else if (name == "kv_norm")
          typed_descriptor(layer.kv_norm, fields, 2, "bf16", tag.c_str(), program);
        else if (name == "sink")
          typed_descriptor(layer.sink, fields, 2, "f32", tag.c_str(), program);
        else if (name == "wo_a_bf16")
          typed_descriptor(layer.wo_a_bf16, fields, 2, "bf16", tag.c_str(), program);
        else if (name == "wo_b_weight")
          typed_descriptor(layer.wo_b_weight, fields, 2, "f8_e4m3", tag.c_str(), program);
        else if (name == "wo_b_scale")
          typed_descriptor(layer.wo_b_scale, fields, 2, "f8_e8m0", tag.c_str(), program);
        else if (name == "hc_attn_fn")
          typed_hc_descriptor(layer.hc_attn_fn, fields, 2, tag.c_str(), program);
        else if (name == "hc_attn_base")
          typed_hc_descriptor(layer.hc_attn_base, fields, 2, tag.c_str(), program);
        else if (name == "hc_attn_scale")
          typed_hc_descriptor(layer.hc_attn_scale, fields, 2, tag.c_str(), program);
        else if (name == "attn_norm")
          typed_descriptor(layer.attn_norm, fields, 2, "bf16", tag.c_str(), program);
        else if (name == "gate_weight")
          typed_descriptor(layer.gate_weight, fields, 2, "bf16", tag.c_str(), program);
        else if (name == "gate_bias")
          typed_descriptor(layer.gate_bias, fields, 2, "f32", tag.c_str(), program);
        else if (name == "hc_ffn_fn")
          typed_hc_descriptor(layer.hc_ffn_fn, fields, 2, tag.c_str(), program);
        else if (name == "hc_ffn_base")
          typed_hc_descriptor(layer.hc_ffn_base, fields, 2, tag.c_str(), program);
        else if (name == "hc_ffn_scale")
          typed_hc_descriptor(layer.hc_ffn_scale, fields, 2, tag.c_str(), program);
        else if (name == "ffn_norm")
          typed_descriptor(layer.ffn_norm, fields, 2, "bf16", tag.c_str(), program);
        else if (name == "shared") {
          if (fields.size() != 8) support::die(program, "shared field count");
          const std::size_t matrix =
              static_cast<std::size_t>(decimal(fields[2], "shared matrix", program));
          if (matrix < 1 || matrix > 3 || (fields[3] != "w" && fields[3] != "s"))
            support::die(program, "invalid shared matrix or part");
          TypedDescriptor& slot = fields[3] == "w"
              ? layer.shared_weight[matrix - 1] : layer.shared_scale[matrix - 1];
          const char* expected = fields[3] == "w" ? "f8_e4m3" : "f8_e8m0";
          if (slot.seen) support::die(program, "duplicate shared descriptor");
          slot.dtype = std::string(fields[4]);
          if (slot.dtype != expected)
            support::die(program, "shared descriptor dtype mismatch");
          slot.value = support::descriptor(fields, 5, program);
          slot.seen = true;
        } else if (name == "expert") {
          if (fields.size() != 9 || !request.n_seen)
            support::die(program, "expert field count or ordering");
          const std::size_t id =
              static_cast<std::size_t>(decimal(fields[2], "expert id", program));
          const std::size_t matrix =
              static_cast<std::size_t>(decimal(fields[3], "expert matrix", program));
          if (id >= request.n || matrix < 1 || matrix > 3 ||
              (fields[4] != "w" && fields[4] != "s"))
            support::die(program, "invalid expert descriptor");
          const std::size_t part = fields[4] == "w" ? 0 : 1;
          const std::size_t index = id * 6 + (matrix - 1) * 2 + part;
          if (layer.experts[index].seen)
            support::die(program, "duplicate expert descriptor");
          const char* expected = part == 0 ? "i8" : "f8_e8m0";
          layer.experts[index].dtype = std::string(fields[5]);
          if (layer.experts[index].dtype != expected)
            support::die(program, "expert descriptor dtype mismatch");
          layer.experts[index].value = support::descriptor(fields, 6, program);
          layer.experts[index].seen = true;
        } else if (first) {
          support::die(program, "unknown layer.0 request field");
        } else if (name == "engram_wkv_weight") {
          typed_descriptor(request.engram_wkv_weight, fields, 2, "f8_e4m3",
                           "engram_wkv_weight", program);
        } else if (name == "engram_wkv_scale") {
          typed_descriptor(request.engram_wkv_scale, fields, 2, "f8_e8m0",
                           "engram_wkv_scale", program);
        } else if (name == "engram_q_weight") {
          typed_descriptor(request.engram_q_weight, fields, 2, "bf16",
                           "engram_q_weight", program);
        } else if (name == "engram_k_weight") {
          typed_descriptor(request.engram_k_weight, fields, 2, "bf16",
                           "engram_k_weight", program);
        } else {
          support::die(program, "unknown layer.1 request field");
        }
      } else {
        support::die(program, "unknown request line");
      }
    }
    if (end == std::string_view::npos) break;
    start = end + 1;
  }

  if (!request.head_seen || !request.op_seen || !request.test_seen ||
      !request.protocol_seen)
    support::die(program, "head must specify protocol, op and test");
  if (request.op == Request::Op::convert) {
    if (!request.rows_seen || !request.cols_seen || request.rows == 0 ||
        request.cols == 0 || request.rows % kBlock || request.cols % kBlock ||
        request.residual_seen || request.pre_seen || request.history0_seen ||
        request.history1_seen || request.trace_seen || request.d_seen ||
        request.r_seen || request.a_seen || request.l_seen || request.g_seen ||
        request.o_seen || request.n_seen || request.i_seen || request.c_seen ||
        request.j_seen || request.position_seen || !request.engram_rows.empty() ||
        !request.wo_a_weight.seen || !request.wo_a_scale.seen ||
        !request.output_seen || !layer_empty(request.layer0) ||
        !layer_empty(request.layer1) || request.engram_wkv_weight.seen ||
        request.engram_wkv_scale.seen || request.engram_q_weight.seen ||
        request.engram_k_weight.seen)
      support::die(program, "invalid convert request structure");
    if (!request.test && (request.rows != 8192 || request.cols != 4096))
      support::die(program, "fixed conversion shape mismatch");
    if (request.wo_a_weight.value.length !=
        support::product(request.rows, request.cols, program))
      support::die(program, "wo_a weight length mismatch");
    if (request.wo_a_scale.value.length !=
        support::product(request.rows / kBlock, request.cols / kBlock, program))
      support::die(program, "wo_a scale length mismatch");
    return request;
  }

  if (!request.d_seen || !request.r_seen || !request.a_seen ||
      !request.l_seen || !request.g_seen || !request.o_seen ||
      !request.n_seen || !request.i_seen || !request.c_seen ||
      !request.j_seen || !request.position_seen || !request.trace_seen ||
      !request.trace || !request.residual_seen || !request.pre_seen ||
      !request.history0_seen || !request.history1_seen ||
      request.output_seen || request.rows_seen || request.cols_seen ||
      request.wo_a_weight.seen || request.wo_a_scale.seen ||
      !request.engram_wkv_weight.seen || !request.engram_wkv_scale.seen ||
      !request.engram_q_weight.seen || !request.engram_k_weight.seen)
    support::die(program, "invalid run request structure");

  if (!request.test) {
    if (request.d != 5120 || request.r != 1280 || request.a != 64 ||
        request.l != 512 || request.g != 8 || request.o != 1024 ||
        request.n != 384 || request.i != 2304 || request.c != 24 ||
        request.j != 256)
      support::die(program, "fixed run shape mismatch");
  } else {
    const std::size_t q_count =
        support::product(request.a, request.l, program);
    const std::size_t middle =
        support::product(request.g, request.o, program);
    const std::size_t engram_rows_extent =
        support::product(kCopies + 1, request.d, program);
    if (request.d == 0 || request.r == 0 || request.a == 0 || request.l == 0 ||
        request.g == 0 || request.o == 0 || request.n == 0 || request.i == 0 ||
        request.c == 0 || request.j == 0 || request.d % kBlock ||
        request.r % kBlock || request.i % kBlock || request.j % kBlock ||
        middle % kBlock || q_count % request.g ||
        (q_count / request.g) % kBlock || engram_rows_extent % kBlock)
      support::die(program, "invalid reduced run shape");
  }
  if (request.a != df::attn::kAttentionHeads ||
      request.l != df::attn::kAttentionHeadDim)
    support::die(program, "run fixes model heads and head_dim");
  if (request.position >= df::core::kRopeContext)
    support::die(program, "position is outside the model context");
  const std::size_t history_rows =
      std::min<std::size_t>(request.position, df::attn::kSwaWindow - 1);
  if (request.residual.size() !=
      support::product(kH, request.d, program))
    support::die(program, "residual length mismatch");
  if (request.incoming_pre.size() != kH)
    support::die(program, "pre length mismatch");
  const std::size_t history_extent =
      support::product(history_rows, request.l, program);
  if (request.history0.size() != history_extent ||
      request.history1.size() != history_extent)
    support::die(program, "history length mismatch");
  if (request.history0 == request.history1)
    support::die(program, "the two layer histories must be distinguishable");
  if (request.engram_rows.size() != request.c)
    support::die(program, "row count mismatch");
  for (std::size_t index = 0; index < request.engram_rows.size(); ++index) {
    const Row& row = request.engram_rows[index];
    if (row.column != index)
      support::die(program, "row columns must be contiguous in order");
    if (row.weight.length != request.j || row.scale.length != request.j / 32)
      support::die(program, "row interval length mismatch");
    if (row.weight.file >= request.paths.size() ||
        row.scale.file >= request.paths.size())
      support::die(program, "row file index out of range");
  }
  const std::size_t n_engram =
      support::product(kCopies + 1, request.d, program);
  const std::size_t k_engram =
      support::product(request.c, request.j, program);
  const std::size_t qk_extent =
      support::product(kCopies, request.d, program);
  if (request.engram_wkv_weight.value.length !=
      support::product(n_engram, k_engram, program))
    support::die(program, "wkv weight length mismatch");
  if (request.engram_wkv_scale.value.length !=
      support::product(n_engram / kBlock, k_engram / kBlock, program))
    support::die(program, "wkv scale length mismatch");
  if (request.engram_q_weight.value.length !=
          support::product(qk_extent, 2, program) ||
      request.engram_k_weight.value.length !=
          support::product(qk_extent, 2, program))
    support::die(program, "q/k length mismatch");
  for (const TypedDescriptor* descriptor :
       {&request.engram_wkv_weight, &request.engram_wkv_scale,
        &request.engram_q_weight, &request.engram_k_weight}) {
    if (descriptor->value.file >= request.paths.size())
      support::die(program, "Engram tensor file index out of range");
  }
  validate_layer(request.layer0, request.d, request.r, request.a, request.l,
                 request.g, request.o, request.n, request.i, program);
  validate_layer(request.layer1, request.d, request.r, request.a, request.l,
                 request.g, request.o, request.n, request.i, program);
  return request;
}

class Workspace {
 public:
  Workspace(BlockShape shape, EngramShape engram_shape,
            std::size_t intermediate, std::size_t experts,
            std::uint32_t position)
      : shape_(shape), engram_shape_(engram_shape),
        layer0_(shape, intermediate, experts, position),
        layer1_(shape, engram_shape, intermediate, experts, position),
        layer0_residual_(kH * shape.d),
        layer0_current_kv_(shape.head_dim),
        layer1_current_kv_(shape.head_dim),
        t_layer0_residual_(kH * shape.d),
        t_layer0_next_pre_(kH) {}

  df::block::TwoLayerForwardWorkspace view() {
    return {layer0_.view(), layer1_.view(),
            {layer0_residual_.data(), layer0_residual_.size()},
            {layer0_current_kv_.data(), layer0_current_kv_.size()},
            {layer1_current_kv_.data(), layer1_current_kv_.size()}};
  }

  df::block::detail::TwoLayerForwardTrace trace() {
    return {{t_layer0_residual_.data(), t_layer0_residual_.size()},
            {t_layer0_next_pre_.data(), t_layer0_next_pre_.size()}};
  }

  df::block::detail::TwoLayerForwardShape shape() const {
    return {layer0_.shape(), engram_shape_};
  }

  const std::vector<std::uint16_t>& t_layer0_residual() const {
    return t_layer0_residual_;
  }
  const std::vector<std::uint32_t>& t_layer0_next_pre() const {
    return t_layer0_next_pre_;
  }

 private:
  BlockShape shape_;
  EngramShape engram_shape_;
  df::test::swa_block_ckpt::Workspace layer0_;
  df::test::layer1_ckpt::Workspace layer1_;
  std::vector<std::uint16_t> layer0_residual_;
  std::vector<std::uint16_t> layer0_current_kv_;
  std::vector<std::uint16_t> layer1_current_kv_;
  std::vector<std::uint16_t> t_layer0_residual_;
  std::vector<std::uint32_t> t_layer0_next_pre_;
};

}  // namespace df::test::two_layer_ckpt
