// P0044 test-only checkpoint executor for the fixed layers.0 SWA Block.
//
// Two request modes share explicit file/offset/length descriptors:
//   head op=convert rows=<G*O> cols=<A*L/G> test=<0|1>
//   file <index> <absolute-path-as-hex>
//   wo_a_weight f8_e4m3 <file> <offset> <length>
//   wo_a_scale  f8_e8m0 <file> <offset> <length>
//   output <new-absolute-path-as-hex>
//
//   head op=run d=<D> r=<R> a=64 l=512 g=<G> o=<O> n=<E> i=<I>
//        position=<P> trace=1 test=<0|1>
//   file <index> <absolute-path-as-hex>
//   residual <H*D hexadecimal BF16 tokens>
//   pre <H hexadecimal FP32 tokens>
//   history <h*512 hexadecimal BF16 tokens>
//   wq_a_weight f8_e4m3 ... / wq_a_scale f8_e8m0 ...
//   wq_b_weight f8_e4m3 ... / wq_b_scale f8_e8m0 ...
//   wkv_weight  f8_e4m3 ... / wkv_scale  f8_e8m0 ...
//   q_norm bf16 ... / kv_norm bf16 ...
//   sink f32 ...
//   wo_a_bf16 bf16 <converted-file> <offset> <length>
//   wo_b_weight f8_e4m3 ... / wo_b_scale f8_e8m0 ...
//   hc_attn_fn <f32|bf16> ... / hc_attn_base ... / hc_attn_scale ...
//   attn_norm bf16 ...
//   hc_ffn_fn <f32|bf16> ... / hc_ffn_base ... / hc_ffn_scale ...
//   ffn_norm bf16 ...
//   gate_weight bf16 ... / gate_bias f32 ...
//   shared <1|2|3> <w|s> <dtype> <file> <offset> <length>
//   expert <id> <1|2|3> <w|s> <dtype> <file> <offset> <length>
//
// test=0 fixes the full model shape. Conversion uses the existing production
// dequantizer and creates its output exclusively. Run maps the real weights and
// the exact converted payload, then invokes ordinary and same-core trace calls;
// both next-pre results are the production return values.

#include "../core/ckpt_exec_support.h"
#include "df/block/swa_block.h"
#include "df/quant/dequant.h"
#include "swa_block_ckpt_support.h"
#include "swa_block_detail.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace quant = df::quant;
namespace support = df::test::ckpt;
namespace ckpt = df::test::swa_block_ckpt;

constexpr std::string_view kProgram = "swa_block_ckpt_exec";
constexpr std::size_t kBlock = 32;
constexpr std::size_t kModelD = 5120;
constexpr std::size_t kModelR = 1280;
constexpr std::size_t kModelGroups = 8;
constexpr std::size_t kModelORank = 1024;
constexpr std::size_t kModelIntermediate = 2304;
constexpr std::size_t kModelExperts = 384;
constexpr std::size_t kH = core::kMhcCopies;
constexpr std::size_t kMix = core::kMhcMixCount;

struct TypedDescriptor {
  support::Descriptor value{};
  std::string dtype;
  bool seen = false;
};

struct Request {
  enum class Op { none, convert, run } op = Op::none;
  bool op_seen = false, test = false, test_seen = false;
  bool trace = false, trace_seen = false, head_seen = false;
  bool residual_seen = false, pre_seen = false, history_seen = false;
  bool output_seen = false;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0, n = 0, i = 0;
  std::size_t position = 0;
  bool d_seen = false, r_seen = false, a_seen = false, l_seen = false;
  bool g_seen = false, o_seen = false, n_seen = false, i_seen = false;
  bool position_seen = false;
  std::size_t rows = 0, cols = 0;
  bool rows_seen = false, cols_seen = false;
  std::vector<std::string> paths;
  std::vector<std::uint16_t> residual, history;
  std::vector<std::uint32_t> incoming_pre;
  TypedDescriptor wq_a_weight{}, wq_a_scale{}, wq_b_weight{}, wq_b_scale{};
  TypedDescriptor wkv_weight{}, wkv_scale{}, q_norm{}, kv_norm{}, sink{};
  TypedDescriptor wo_a_weight{}, wo_a_scale{}, wo_a_bf16{}, wo_b_weight{}, wo_b_scale{};
  TypedDescriptor hc_attn_fn{}, hc_attn_base{}, hc_attn_scale{}, attn_norm{};
  TypedDescriptor gate_weight{}, gate_bias{}, hc_ffn_fn{}, hc_ffn_base{},
      hc_ffn_scale{}, ffn_norm{};
  std::array<TypedDescriptor, 3> shared_weight{}, shared_scale{};
  std::vector<TypedDescriptor> experts;
  std::string output;
};

std::uint64_t decimal(std::string_view text, const char* name) {
  return support::integer(text, 10, name, std::string(kProgram));
}

std::uint64_t hexadecimal(std::string_view text, const char* name = "token") {
  return support::integer(text, 16, name, std::string(kProgram));
}

bool flag(std::string_view text, const char* name) {
  if (text == "0") return false;
  if (text == "1") return true;
  support::die(std::string(kProgram), std::string(name) + " must be exactly 0 or 1");
}

std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0)
    support::die(std::string(kProgram), "path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const std::uint64_t value = hexadecimal(text.substr(index, 2), "path byte");
    if (value == 0) support::die(std::string(kProgram), "path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  return path;
}

void set_size(std::size_t& target, bool& seen, std::string_view text, const char* name) {
  if (seen) support::die(std::string(kProgram), std::string("duplicate head field ") + name);
  target = static_cast<std::size_t>(decimal(text, name));
  seen = true;
}

void typed_descriptor(TypedDescriptor& target, const std::vector<std::string_view>& fields,
                      const char* expected, const char* name) {
  if (target.seen) support::die(std::string(kProgram), std::string("duplicate ") + name);
  if (fields.size() != 5) support::die(std::string(kProgram), "descriptor field count");
  target.dtype = std::string(fields[1]);
  if (target.dtype != expected)
    support::die(std::string(kProgram), std::string(name) + " dtype must be " + expected);
  target.value = support::descriptor(fields, 2, std::string(kProgram));
  target.seen = true;
}

void typed_hc_descriptor(TypedDescriptor& target,
                         const std::vector<std::string_view>& fields, const char* name) {
  if (target.seen) support::die(std::string(kProgram), std::string("duplicate ") + name);
  if (fields.size() != 5) support::die(std::string(kProgram), "descriptor field count");
  target.dtype = std::string(fields[1]);
  if (target.dtype != "f32" && target.dtype != "bf16")
    support::die(std::string(kProgram), std::string(name) + " dtype must be f32 or bf16");
  target.value = support::descriptor(fields, 2, std::string(kProgram));
  target.seen = true;
}

void tokens16(std::vector<std::uint16_t>& output,
              const std::vector<std::string_view>& fields) {
  for (std::size_t index = 1; index < fields.size(); ++index) {
    const auto value = hexadecimal(fields[index]);
    if (value > 0xFFFFu) support::die(std::string(kProgram), "BF16 token out of range");
    output.push_back(static_cast<std::uint16_t>(value));
  }
}

void tokens32(std::vector<std::uint32_t>& output,
              const std::vector<std::string_view>& fields) {
  for (std::size_t index = 1; index < fields.size(); ++index) {
    const auto value = hexadecimal(fields[index]);
    if (value > 0xFFFFFFFFu)
      support::die(std::string(kProgram), "FP32 token out of range");
    output.push_back(static_cast<std::uint32_t>(value));
  }
}

Request parse(std::string_view text) {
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
        if (request.head_seen) support::die(std::string(kProgram), "duplicate head");
        for (std::size_t index = 1; index < fields.size(); ++index) {
          const std::size_t equal = fields[index].find('=');
          if (equal == std::string_view::npos)
            support::die(std::string(kProgram), "malformed head field");
          const auto name = fields[index].substr(0, equal);
          const auto value = fields[index].substr(equal + 1);
          if (name == "op") {
            if (request.op_seen) support::die(std::string(kProgram), "duplicate op");
            if (value == "convert") request.op = Request::Op::convert;
            else if (value == "run") request.op = Request::Op::run;
            else support::die(std::string(kProgram), "op must be convert or run");
            request.op_seen = true;
          } else if (name == "d") set_size(request.d, request.d_seen, value, "d");
          else if (name == "r") set_size(request.r, request.r_seen, value, "r");
          else if (name == "a") set_size(request.a, request.a_seen, value, "a");
          else if (name == "l") set_size(request.l, request.l_seen, value, "l");
          else if (name == "g") set_size(request.g, request.g_seen, value, "g");
          else if (name == "o") set_size(request.o, request.o_seen, value, "o");
          else if (name == "n") set_size(request.n, request.n_seen, value, "n");
          else if (name == "i") set_size(request.i, request.i_seen, value, "i");
          else if (name == "position")
            set_size(request.position, request.position_seen, value, "position");
          else if (name == "rows") set_size(request.rows, request.rows_seen, value, "rows");
          else if (name == "cols") set_size(request.cols, request.cols_seen, value, "cols");
          else if (name == "trace") {
            if (request.trace_seen) support::die(std::string(kProgram), "duplicate trace");
            request.trace = flag(value, "trace");
            request.trace_seen = true;
          } else if (name == "test") {
            if (request.test_seen) support::die(std::string(kProgram), "duplicate test");
            request.test = flag(value, "test");
            request.test_seen = true;
          } else {
            support::die(std::string(kProgram), "unknown head field");
          }
        }
        request.head_seen = true;
        if (request.n_seen) request.experts.resize(6 * request.n);
      } else if (key == "file") {
        if (fields.size() != 3) support::die(std::string(kProgram), "file field count");
        const std::size_t index = static_cast<std::size_t>(decimal(fields[1], "file index"));
        if (index != request.paths.size())
          support::die(std::string(kProgram), "file indices must be contiguous");
        request.paths.push_back(path_from_hex(fields[2]));
      } else if (key == "residual") {
        if (request.residual_seen) support::die(std::string(kProgram), "duplicate residual");
        tokens16(request.residual, fields);
        request.residual_seen = true;
      } else if (key == "pre") {
        if (request.pre_seen) support::die(std::string(kProgram), "duplicate pre");
        tokens32(request.incoming_pre, fields);
        request.pre_seen = true;
      } else if (key == "history") {
        if (request.history_seen) support::die(std::string(kProgram), "duplicate history");
        tokens16(request.history, fields);
        request.history_seen = true;
      } else if (key == "output") {
        if (request.output_seen || fields.size() != 2)
          support::die(std::string(kProgram), "invalid output");
        request.output = path_from_hex(fields[1]);
        request.output_seen = true;
      } else if (key == "wq_a_weight") {
        typed_descriptor(request.wq_a_weight, fields, "f8_e4m3", "wq_a_weight");
      } else if (key == "wq_a_scale") {
        typed_descriptor(request.wq_a_scale, fields, "f8_e8m0", "wq_a_scale");
      } else if (key == "wq_b_weight") {
        typed_descriptor(request.wq_b_weight, fields, "f8_e4m3", "wq_b_weight");
      } else if (key == "wq_b_scale") {
        typed_descriptor(request.wq_b_scale, fields, "f8_e8m0", "wq_b_scale");
      } else if (key == "wkv_weight") {
        typed_descriptor(request.wkv_weight, fields, "f8_e4m3", "wkv_weight");
      } else if (key == "wkv_scale") {
        typed_descriptor(request.wkv_scale, fields, "f8_e8m0", "wkv_scale");
      } else if (key == "q_norm") {
        typed_descriptor(request.q_norm, fields, "bf16", "q_norm");
      } else if (key == "kv_norm") {
        typed_descriptor(request.kv_norm, fields, "bf16", "kv_norm");
      } else if (key == "sink") {
        typed_descriptor(request.sink, fields, "f32", "sink");
      } else if (key == "wo_a_weight") {
        typed_descriptor(request.wo_a_weight, fields, "f8_e4m3", "wo_a_weight");
      } else if (key == "wo_a_scale") {
        typed_descriptor(request.wo_a_scale, fields, "f8_e8m0", "wo_a_scale");
      } else if (key == "wo_a_bf16") {
        typed_descriptor(request.wo_a_bf16, fields, "bf16", "wo_a_bf16");
      } else if (key == "wo_b_weight") {
        typed_descriptor(request.wo_b_weight, fields, "f8_e4m3", "wo_b_weight");
      } else if (key == "wo_b_scale") {
        typed_descriptor(request.wo_b_scale, fields, "f8_e8m0", "wo_b_scale");
      } else if (key == "hc_attn_fn") {
        typed_hc_descriptor(request.hc_attn_fn, fields, "hc_attn_fn");
      } else if (key == "hc_attn_base") {
        typed_hc_descriptor(request.hc_attn_base, fields, "hc_attn_base");
      } else if (key == "hc_attn_scale") {
        typed_hc_descriptor(request.hc_attn_scale, fields, "hc_attn_scale");
      } else if (key == "attn_norm") {
        typed_descriptor(request.attn_norm, fields, "bf16", "attn_norm");
      } else if (key == "gate_weight") {
        typed_descriptor(request.gate_weight, fields, "bf16", "gate_weight");
      } else if (key == "gate_bias") {
        typed_descriptor(request.gate_bias, fields, "f32", "gate_bias");
      } else if (key == "hc_ffn_fn") {
        typed_hc_descriptor(request.hc_ffn_fn, fields, "hc_ffn_fn");
      } else if (key == "hc_ffn_base") {
        typed_hc_descriptor(request.hc_ffn_base, fields, "hc_ffn_base");
      } else if (key == "hc_ffn_scale") {
        typed_hc_descriptor(request.hc_ffn_scale, fields, "hc_ffn_scale");
      } else if (key == "ffn_norm") {
        typed_descriptor(request.ffn_norm, fields, "bf16", "ffn_norm");
      } else if (key == "shared") {
        if (fields.size() != 7) support::die(std::string(kProgram), "shared field count");
        const std::size_t matrix = static_cast<std::size_t>(decimal(fields[1], "shared matrix"));
        if (matrix < 1 || matrix > 3 || (fields[2] != "w" && fields[2] != "s"))
          support::die(std::string(kProgram), "invalid shared matrix or part");
        TypedDescriptor& slot = fields[2] == "w" ? request.shared_weight[matrix - 1]
                                                : request.shared_scale[matrix - 1];
        if (slot.seen) support::die(std::string(kProgram), "duplicate shared descriptor");
        const char* expected = fields[2] == "w" ? "f8_e4m3" : "f8_e8m0";
        slot.dtype = std::string(fields[3]);
        if (slot.dtype != expected)
          support::die(std::string(kProgram), "shared descriptor dtype mismatch");
        slot.value = support::descriptor(fields, 4, std::string(kProgram));
        slot.seen = true;
      } else if (key == "expert") {
        if (fields.size() != 8 || !request.n_seen)
          support::die(std::string(kProgram), "expert field count or ordering");
        const std::size_t id = static_cast<std::size_t>(decimal(fields[1], "expert id"));
        const std::size_t matrix = static_cast<std::size_t>(decimal(fields[2], "expert matrix"));
        if (id >= request.n || matrix < 1 || matrix > 3 ||
            (fields[3] != "w" && fields[3] != "s"))
          support::die(std::string(kProgram), "invalid expert descriptor");
        const std::size_t part = fields[3] == "w" ? 0 : 1;
        const std::size_t index = id * 6 + (matrix - 1) * 2 + part;
        if (request.experts[index].seen)
          support::die(std::string(kProgram), "duplicate expert descriptor");
        const char* expected = part == 0 ? "i8" : "f8_e8m0";
        request.experts[index].dtype = std::string(fields[4]);
        if (request.experts[index].dtype != expected)
          support::die(std::string(kProgram), "expert descriptor dtype mismatch");
        request.experts[index].value =
            support::descriptor(fields, 5, std::string(kProgram));
        request.experts[index].seen = true;
      } else {
        support::die(std::string(kProgram), "unknown request line");
      }
    }
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  if (!request.head_seen || !request.op_seen || !request.test_seen)
    support::die(std::string(kProgram), "head must specify op and test exactly once");
  if (request.op == Request::Op::convert) {
    if (!request.rows_seen || !request.cols_seen || request.rows == 0 ||
        request.cols == 0 || request.rows % kBlock || request.cols % kBlock ||
        !request.wo_a_weight.seen || !request.wo_a_scale.seen ||
        !request.output_seen || request.residual_seen || request.pre_seen ||
        request.history_seen || request.trace_seen || request.d_seen ||
        request.r_seen || request.a_seen || request.l_seen || request.g_seen ||
        request.o_seen || request.n_seen || request.i_seen ||
        request.position_seen || request.hc_attn_fn.seen ||
        request.hc_attn_base.seen || request.hc_attn_scale.seen ||
        request.attn_norm.seen || request.wq_a_weight.seen ||
        request.wq_a_scale.seen || request.wq_b_weight.seen ||
        request.wq_b_scale.seen || request.wkv_weight.seen ||
        request.wkv_scale.seen || request.q_norm.seen ||
        request.kv_norm.seen || request.sink.seen || request.wo_a_bf16.seen ||
        request.wo_b_weight.seen || request.wo_b_scale.seen ||
        request.gate_weight.seen || request.gate_bias.seen ||
        request.hc_ffn_fn.seen || request.hc_ffn_base.seen ||
        request.hc_ffn_scale.seen || request.ffn_norm.seen ||
        !request.experts.empty()) {
      support::die(std::string(kProgram), "invalid convert request structure");
    }
    if (!request.test &&
        (request.rows != kModelGroups * kModelORank ||
         request.cols != 4096))
      support::die(std::string(kProgram), "fixed conversion shape mismatch");
  } else {
    if (!request.d_seen || !request.r_seen || !request.a_seen ||
        !request.l_seen || !request.g_seen || !request.o_seen ||
        !request.n_seen || !request.i_seen || !request.position_seen ||
        !request.trace_seen || !request.trace || !request.residual_seen ||
        !request.pre_seen || !request.history_seen || request.output_seen ||
        request.rows_seen || request.cols_seen || !request.wq_a_weight.seen ||
        !request.wq_a_scale.seen || !request.wq_b_weight.seen ||
        !request.wq_b_scale.seen || !request.wkv_weight.seen ||
        !request.wkv_scale.seen || !request.q_norm.seen ||
        !request.kv_norm.seen || !request.sink.seen || !request.wo_a_bf16.seen ||
        !request.wo_b_weight.seen || !request.wo_b_scale.seen ||
        !request.hc_attn_fn.seen || !request.hc_attn_base.seen ||
        !request.hc_attn_scale.seen || !request.attn_norm.seen ||
        !request.gate_weight.seen || !request.gate_bias.seen ||
        !request.hc_ffn_fn.seen || !request.hc_ffn_base.seen ||
        !request.hc_ffn_scale.seen || !request.ffn_norm.seen ||
        !std::all_of(request.shared_weight.begin(), request.shared_weight.end(),
                     [](const TypedDescriptor& item) { return item.seen; }) ||
        !std::all_of(request.shared_scale.begin(), request.shared_scale.end(),
                     [](const TypedDescriptor& item) { return item.seen; }) ||
        !std::all_of(request.experts.begin(), request.experts.end(),
                     [](const TypedDescriptor& item) { return item.seen; }) ||
        request.wo_a_weight.seen || request.wo_a_scale.seen) {
      support::die(std::string(kProgram), "invalid run request structure");
    }
    if (request.a != attn::kAttentionHeads || request.l != attn::kAttentionHeadDim)
      support::die(std::string(kProgram), "run fixes model heads and head_dim");
    if (request.d == 0 || request.r == 0 || request.g == 0 || request.o == 0 ||
        request.n == 0 || request.i == 0 || request.d % kBlock ||
        request.r % kBlock || request.i % kBlock ||
        (request.g * request.o) % kBlock ||
        (request.a * request.l) % request.g ||
        ((request.a * request.l) / request.g) % kBlock) {
      support::die(std::string(kProgram), "invalid reduced run shape");
    }
    if (!request.test &&
        (request.d != kModelD || request.r != kModelR ||
         request.g != kModelGroups || request.o != kModelORank ||
         request.n != kModelExperts || request.i != kModelIntermediate)) {
      support::die(std::string(kProgram), "fixed run shape mismatch");
    }
    if (request.position >= core::kRopeContext)
      support::die(std::string(kProgram), "position is outside the model context");
    const std::size_t history_rows =
        std::min<std::size_t>(request.position, attn::kSwaWindow - 1);
    if (request.residual.size() != kH * request.d)
      support::die(std::string(kProgram), "residual length mismatch");
    if (request.incoming_pre.size() != kH)
      support::die(std::string(kProgram), "pre length mismatch");
    if (request.history.size() != history_rows * request.l)
      support::die(std::string(kProgram), "history length mismatch");
    const std::size_t q_count =
        support::product(request.a, request.l, std::string(kProgram));
    const std::size_t middle =
        support::product(request.g, request.o, std::string(kProgram));
    const std::size_t group_k = q_count / request.g;
    const auto element_bytes = [](const TypedDescriptor& descriptor) {
      return descriptor.dtype == "f32" ? std::size_t{4} : std::size_t{2};
    };
    const auto exact_bytes = [](std::size_t count, std::size_t element) {
      return support::product(count, element, std::string(kProgram));
    };
    struct Expected {
      const TypedDescriptor& descriptor;
      const char* name;
      std::size_t length;
    };
    const std::array<Expected, 12> expected{{
        {request.wq_a_weight, "wq_a_weight", exact_bytes(request.r, request.d)},
        {request.wq_a_scale, "wq_a_scale",
         exact_bytes(request.r / kBlock, request.d / kBlock)},
        {request.wq_b_weight, "wq_b_weight", exact_bytes(q_count, request.r)},
        {request.wq_b_scale, "wq_b_scale",
         exact_bytes(q_count / kBlock, request.r / kBlock)},
        {request.wkv_weight, "wkv_weight", exact_bytes(request.l, request.d)},
        {request.wkv_scale, "wkv_scale",
         exact_bytes(request.l / kBlock, request.d / kBlock)},
        {request.q_norm, "q_norm", exact_bytes(request.r, 2)},
        {request.kv_norm, "kv_norm", exact_bytes(request.l, 2)},
        {request.sink, "sink", exact_bytes(request.a, 4)},
        {request.wo_a_bf16, "wo_a_bf16", exact_bytes(middle, group_k * 2)},
        {request.wo_b_weight, "wo_b_weight", exact_bytes(request.d, middle)},
        {request.wo_b_scale, "wo_b_scale",
         exact_bytes(request.d / kBlock, middle / kBlock)},
    }};
    for (const auto& item : expected) {
      if (item.descriptor.value.length != item.length)
        support::die(std::string(kProgram),
                     std::string(item.name) + " length mismatch");
    }
    for (const auto& [descriptor, name] :
         {std::pair{request.hc_attn_fn, "hc_attn_fn"},
          std::pair{request.hc_ffn_fn, "hc_ffn_fn"}}) {
      if (descriptor.value.length !=
          exact_bytes(kMix * kH * request.d, element_bytes(descriptor)))
        support::die(std::string(kProgram), name + std::string(" length mismatch"));
    }
    for (const auto& [descriptor, name] :
         {std::pair{request.hc_attn_base, "hc_attn_base"},
          std::pair{request.hc_ffn_base, "hc_ffn_base"}}) {
      if (descriptor.value.length != exact_bytes(kMix, element_bytes(descriptor)))
        support::die(std::string(kProgram), name + std::string(" length mismatch"));
    }
    for (const auto& [descriptor, name] :
         {std::pair{request.hc_attn_scale, "hc_attn_scale"},
          std::pair{request.hc_ffn_scale, "hc_ffn_scale"}}) {
      if (descriptor.value.length != exact_bytes(3, element_bytes(descriptor)))
        support::die(std::string(kProgram), name + std::string(" length mismatch"));
    }
    if (request.attn_norm.value.length != exact_bytes(request.d, 2) ||
        request.ffn_norm.value.length != exact_bytes(request.d, 2))
      support::die(std::string(kProgram), "norm length mismatch");
    if (request.gate_weight.value.length != exact_bytes(request.n, request.d * 2) ||
        request.gate_bias.value.length != exact_bytes(request.n, 4))
      support::die(std::string(kProgram), "gate length mismatch");
    const std::array<std::size_t, 3> shared_rows{
        request.i, request.d, request.i};
    const std::array<std::size_t, 3> shared_cols{
        request.d, request.i, request.d};
    for (std::size_t matrix = 0; matrix < 3; ++matrix) {
      if (request.shared_weight[matrix].value.length !=
          exact_bytes(shared_rows[matrix], shared_cols[matrix]) ||
          request.shared_scale[matrix].value.length !=
              exact_bytes(shared_rows[matrix] / kBlock,
                          shared_cols[matrix] / kBlock))
        support::die(std::string(kProgram), "shared length mismatch");
    }
    const std::array<std::size_t, 3> expert_rows{
        request.i, request.d, request.i};
    const std::array<std::size_t, 3> expert_cols{
        request.d, request.i, request.d};
    for (std::size_t id = 0; id < request.n; ++id) {
      for (std::size_t matrix = 0; matrix < 3; ++matrix) {
        const std::size_t index = id * 6 + matrix * 2;
        if (request.experts[index].value.length !=
                exact_bytes(expert_rows[matrix], expert_cols[matrix] / 2) ||
            request.experts[index + 1].value.length !=
                exact_bytes(expert_rows[matrix], expert_cols[matrix] / kBlock))
          support::die(std::string(kProgram), "expert length mismatch");
      }
    }
  }
  return request;
}

std::span<const std::uint16_t> aligned_bf16(
    const std::vector<support::MappedFile>& files,
    const support::Descriptor& descriptor, const std::string& what,
    std::vector<std::uint16_t>& copy) {
  const auto raw = support::bytes(files, descriptor, what);
  if (raw.size() % 2) support::fail("map", what + ": odd BF16 byte length");
  if (reinterpret_cast<std::uintptr_t>(raw.data()) % alignof(std::uint16_t) == 0)
    return {reinterpret_cast<const std::uint16_t*>(raw.data()), raw.size() / 2};
  copy.resize(raw.size() / 2);
  if (!raw.empty()) std::memcpy(copy.data(), raw.data(), raw.size());
  return copy;
}

std::vector<std::uint32_t> fp32_parameter(
    const std::vector<support::MappedFile>& files,
    const TypedDescriptor& descriptor, const std::string& what) {
  const auto raw = support::bytes(files, descriptor.value, what);
  std::vector<std::uint32_t> output;
  if (descriptor.dtype == "f32") {
    if (raw.size() % 4) support::fail("map", what + ": odd F32 byte length");
    output.resize(raw.size() / 4);
    if (!raw.empty()) std::memcpy(output.data(), raw.data(), raw.size());
  } else if (descriptor.dtype == "bf16") {
    if (raw.size() % 2) support::fail("map", what + ": odd BF16 byte length");
    output.resize(raw.size() / 2);
    for (std::size_t index = 0; index < output.size(); ++index) {
      const std::size_t at = 2 * index;
      const auto value = static_cast<std::uint32_t>(raw[at]) |
                         (static_cast<std::uint32_t>(raw[at + 1]) << 8);
      output[index] = value << 16;
    }
  } else {
    support::fail("map", what + ": unsupported storage dtype");
  }
  return output;
}

void write_all_exclusive(const std::string& path,
                         std::span<const std::uint16_t> values) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0)
    support::fail("io", "cannot create conversion output: " +
                            std::string(std::strerror(errno)));
  const auto* data = reinterpret_cast<const std::byte*>(values.data());
  std::size_t remaining = values.size_bytes();
  bool ok = true;
  while (remaining) {
    const ssize_t written = ::write(fd, data, remaining);
    if (written <= 0) { ok = false; break; }
    data += written;
    remaining -= static_cast<std::size_t>(written);
  }
  if (::close(fd) != 0) ok = false;
  if (!ok) {
    ::unlink(path.c_str());
    support::fail("io", "cannot write conversion output");
  }
}

std::string convert(const Request& request) {
  const auto files = support::map_all(request.paths);
  const auto weights = support::span<std::uint8_t>(files, request.wo_a_weight.value,
                                                   "wo_a.weight");
  const auto scales = support::span<std::uint8_t>(files, request.wo_a_scale.value,
                                                  "wo_a.scale");
  const std::size_t count = support::product(request.rows, request.cols,
                                              std::string(kProgram));
  std::vector<std::uint16_t> output(count, 0xDEADu);
  const std::array<std::size_t, 2> weight_shape{request.rows, request.cols};
  const std::array<std::size_t, 2> scale_shape{request.rows / kBlock,
                                               request.cols / kBlock};
  const support::Outcome outcome = support::guarded([&] {
    quant::dequantize_fp8_weights(weights, weight_shape, scales, scale_shape,
                                  output);
  }, std::string(kProgram));
  if (outcome.kind != support::Outcome::ok)
    support::fail(support::kind_name(outcome.kind),
                  "wo_a conversion rejected: " + outcome.message);
  write_all_exclusive(request.output, output);
  return "ok ; converted_bytes=" +
         std::to_string(output.size() * sizeof(std::uint16_t));
}

std::vector<std::uint32_t> sink_copy(
    const std::vector<support::MappedFile>& files,
    const support::Descriptor& descriptor) {
  const auto raw = support::copy<std::uint8_t>(files, descriptor, "sink");
  if (raw.size() % 4 != 0) support::fail("map", "sink length is not F32 aligned");
  std::vector<std::uint32_t> output(raw.size() / 4);
  for (std::size_t index = 0; index < output.size(); ++index) {
    const std::size_t at = 4 * index;
    output[index] = static_cast<std::uint32_t>(raw[at]) |
                    (static_cast<std::uint32_t>(raw[at + 1]) << 8) |
                    (static_cast<std::uint32_t>(raw[at + 2]) << 16) |
                    (static_cast<std::uint32_t>(raw[at + 3]) << 24);
  }
  return output;
}

std::string run(const Request& request) {
  const auto files = support::map_all(request.paths);
  const auto wq_a_weight = support::span<std::uint8_t>(
      files, request.wq_a_weight.value, "wq_a.weight");
  const auto wq_a_scale = support::span<std::uint8_t>(
      files, request.wq_a_scale.value, "wq_a.scale");
  const auto wq_b_weight = support::span<std::uint8_t>(
      files, request.wq_b_weight.value, "wq_b.weight");
  const auto wq_b_scale = support::span<std::uint8_t>(
      files, request.wq_b_scale.value, "wq_b.scale");
  const auto wkv_weight = support::span<std::uint8_t>(
      files, request.wkv_weight.value, "wkv.weight");
  const auto wkv_scale = support::span<std::uint8_t>(
      files, request.wkv_scale.value, "wkv.scale");
  std::vector<std::uint16_t> q_norm_copy, kv_norm_copy, wo_a_copy, attn_norm_copy,
      ffn_norm_copy, gate_copy;
  const auto q_norm = aligned_bf16(files, request.q_norm.value, "q_norm",
                                   q_norm_copy);
  const auto kv_norm = aligned_bf16(files, request.kv_norm.value, "kv_norm",
                                    kv_norm_copy);
  const auto wo_a = aligned_bf16(files, request.wo_a_bf16.value, "wo_a.bf16",
                                 wo_a_copy);
  const auto wo_b_weight = support::span<std::uint8_t>(
      files, request.wo_b_weight.value, "wo_b.weight");
  const auto wo_b_scale = support::span<std::uint8_t>(
      files, request.wo_b_scale.value, "wo_b.scale");
  const auto sink = sink_copy(files, request.sink.value);
  const auto attn_norm = aligned_bf16(files, request.attn_norm.value,
                                      "attn_norm.weight", attn_norm_copy);
  const auto hc_attn_fn = fp32_parameter(files, request.hc_attn_fn, "hc_attn_fn");
  const auto hc_attn_base = fp32_parameter(files, request.hc_attn_base,
                                           "hc_attn_base");
  const auto hc_attn_scale = fp32_parameter(files, request.hc_attn_scale,
                                            "hc_attn_scale");
  const auto gate_weight = aligned_bf16(files, request.gate_weight.value,
                                        "gate.weight", gate_copy);
  const auto gate_bias = support::copy<std::uint32_t>(
      files, request.gate_bias.value, "gate.bias");
  const auto ffn_norm = aligned_bf16(files, request.ffn_norm.value,
                                     "ffn_norm.weight", ffn_norm_copy);
  const auto hc_ffn_fn = fp32_parameter(files, request.hc_ffn_fn, "hc_ffn_fn");
  const auto hc_ffn_base = fp32_parameter(files, request.hc_ffn_base,
                                          "hc_ffn_base");
  const auto hc_ffn_scale = fp32_parameter(files, request.hc_ffn_scale,
                                           "hc_ffn_scale");

  const ckpt::Shape shape{request.d, request.r, request.a, request.l,
                          request.g, request.o};
  const std::size_t q_count = support::product(request.a, request.l,
                                               std::string(kProgram));
  const std::size_t middle = support::product(request.g, request.o,
                                              std::string(kProgram));

  const core::HcParams hc_attn{request.d, hc_attn_fn, hc_attn_scale,
                               hc_attn_base};
  const attn::SwaSublayerParams attention{
      hc_attn,
      attn_norm,
      attn::SwaAttentionParams{
          core::AttentionProjectionParams{
              {request.r, request.d, wq_a_weight, wq_a_scale},
              {q_count, request.r, wq_b_weight, wq_b_scale},
              {request.l, request.d, wkv_weight, wkv_scale},
              q_norm,
              kv_norm},
          core::AttentionOutputProjectionParams{
              {request.g, request.o, q_count / request.g, wo_a},
              {request.d, middle, wo_b_weight, wo_b_scale}},
          sink}};

  std::vector<core::RoutedExpert> experts(request.n);
  for (std::size_t id = 0; id < request.n; ++id) {
    core::RoutedExpert expert;
    df::quant::ExpertMatrix* matrices[3] = {&expert.w1, &expert.w2, &expert.w3};
    const std::array<std::size_t, 3> rows{request.i, request.d, request.i};
    const std::array<std::size_t, 3> cols{request.d, request.i, request.d};
    for (std::size_t matrix = 0; matrix < 3; ++matrix) {
      const std::string name = "expert " + std::to_string(id) + " w" +
                               std::to_string(matrix + 1);
      matrices[matrix]->n = rows[matrix];
      matrices[matrix]->k = cols[matrix];
      matrices[matrix]->w_packed = support::span<std::uint8_t>(
          files, request.experts[id * 6 + matrix * 2].value, name);
      matrices[matrix]->scale_b = support::span<std::uint8_t>(
          files, request.experts[id * 6 + matrix * 2 + 1].value,
          name + ".scale");
    }
    experts[id] = expert;
  }
  std::array<df::quant::SharedExpertMatrix, 3> shared{};
  const std::array<std::size_t, 3> shared_rows{request.i, request.d, request.i};
  const std::array<std::size_t, 3> shared_cols{request.d, request.i, request.d};
  for (std::size_t matrix = 0; matrix < 3; ++matrix) {
    const std::string name = "shared w" + std::to_string(matrix + 1);
    shared[matrix].n = shared_rows[matrix];
    shared[matrix].k = shared_cols[matrix];
    shared[matrix].w_codes = support::span<std::uint8_t>(
        files, request.shared_weight[matrix].value, name);
    shared[matrix].scale_b = support::span<std::uint8_t>(
        files, request.shared_scale[matrix].value, name + ".scale");
  }

  const core::FfnParams ffn{core::HcParams{request.d, hc_ffn_fn, hc_ffn_scale,
                                           hc_ffn_base},
                            ffn_norm,
                            core::GateMatrix{request.n, request.d, gate_weight},
                            gate_bias,
                            experts,
                            shared[0],
                            shared[1],
                            shared[2],
                            false,
                            std::nullopt};
  const block::SwaBlockParams params{attention, ffn};

  constexpr std::uint16_t poison16 = 0xDEADu;
  const auto position = static_cast<std::uint32_t>(request.position);

  ckpt::Workspace ordinary_work(shape, request.i, request.n, position);
  std::vector<std::uint16_t> ordinary_output(kH * request.d, poison16);
  std::vector<std::uint16_t> ordinary_current(request.l, poison16);
  std::array<std::uint32_t, kH> ordinary_next{};
  const support::Outcome ordinary_result = support::guarded([&] {
    if (request.test) {
      ordinary_next = block::detail::evaluate_swa_block(
          request.residual, request.incoming_pre, position, request.history,
          params, ordinary_work.view(), ordinary_output, ordinary_current,
          nullptr, ordinary_work.shape());
    } else {
      ordinary_next = block::swa_block(
          request.residual, request.incoming_pre, position, request.history,
          params, ordinary_work.view(), ordinary_output, ordinary_current);
    }
  }, std::string(kProgram));
  if (ordinary_result.kind != support::Outcome::ok)
    support::fail(support::kind_name(ordinary_result.kind),
                  ordinary_result.message);

  ckpt::Workspace trace_work(shape, request.i, request.n, position);
  std::vector<std::uint16_t> traced_output(kH * request.d, poison16);
  std::vector<std::uint16_t> traced_current(request.l, poison16);
  auto trace = trace_work.trace();
  std::array<std::uint32_t, kH> traced_next{};
  const support::Outcome trace_result = support::guarded([&] {
    if (request.test) {
      traced_next = block::detail::evaluate_swa_block(
          request.residual, request.incoming_pre, position, request.history,
          params, trace_work.view(), traced_output, traced_current, &trace,
          trace_work.shape());
    } else {
      traced_next = block::detail::trace_swa_block(
          request.residual, request.incoming_pre, position, request.history,
          params, trace_work.view(), traced_output, traced_current, trace);
    }
  }, std::string(kProgram));
  if (trace_result.kind != support::Outcome::ok)
    support::fail(support::kind_name(trace_result.kind), trace_result.message);

  std::string response = "ok";
  support::segment(response, "ordinary_output_bf16",
                   std::span<const std::uint16_t>(ordinary_output), 2);
  support::segment(response, "ordinary_next_pre",
                   std::span<const std::uint32_t>(ordinary_next.data(),
                                                  ordinary_next.size()), 8);
  support::segment(response, "ordinary_current_kv_bf16",
                   std::span<const std::uint16_t>(ordinary_current), 2);
  support::segment(response, "trace_output_bf16",
                   std::span<const std::uint16_t>(traced_output), 2);
  support::segment(response, "trace_next_pre",
                   std::span<const std::uint32_t>(traced_next.data(),
                                                  traced_next.size()), 8);
  support::segment(response, "trace_current_kv_bf16",
                   std::span<const std::uint16_t>(traced_current), 2);
  support::segment(response, "trace_attention_residual_bf16",
                   std::span<const std::uint16_t>(
                       trace_work.t_attention_residual()), 2);
  support::segment(response, "trace_attention_pre",
                   std::span<const std::uint32_t>(
                       trace_work.t_attention_pre()), 8);
  return response;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  const std::string input((std::istreambuf_iterator<char>(std::cin)),
                          std::istreambuf_iterator<char>());
  try {
    const Request request = parse(input);
    std::cout << (request.op == Request::Op::convert ? convert(request)
                                                     : run(request))
              << '\n';
  } catch (const std::exception& error) {
    support::die(std::string(kProgram),
                 "unexpected failure: " + std::string(error.what()));
  }
  return std::cout ? 0 : 2;
}
