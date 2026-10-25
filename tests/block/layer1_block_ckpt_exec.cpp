// P0046 test-only checkpoint executor for the fixed layers.1 complete Block.
//
// Request protocol (all paths are absolute and hex-encoded):
//   head op=convert protocol=layer1-block-v1 rows=<G*O> cols=<A*L/G> test=<0|1>
//   head op=run protocol=layer1-block-v1 d=<D> r=<R> a=<A> l=<L> g=<G> o=<O>
//        n=<N> i=<I> c=<C> j=<J> position=<P> trace=1 test=<0|1>
//   file <index> <absolute-path-as-hex>
//   residual <H*D hexadecimal BF16 tokens>
//   pre <H hexadecimal FP32 tokens>
//   history <h*L hexadecimal BF16 tokens>
//   row <column> <hash_id> f8_e4m3 <file> <offset> <length>
//       f8_e8m0 <file> <offset> <length>
//   wkv_weight f8_e4m3 ... / wkv_scale f8_e8m0 ...
//   q_weight bf16 ... / k_weight bf16 ...
//   wq_a_weight ... through expert <id> <slot> <w|s> ...
//
// Conversion uses the production FP8 dequantizer and creates its output
// exclusively. Run maps the real layers.1 payloads and the converted wo_a, then
// invokes the ordinary and same-core trace entries. Both next-pre results are
// production return values.

#include "../core/ckpt_exec_support.h"
#include "df/block/layer1_block.h"
#include "df/quant/dequant.h"
#include "layer1_block_ckpt_support.h"
#include "layer1_block_detail.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <iterator>
#include <limits>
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
namespace ckpt = df::test::layer1_ckpt;

constexpr std::string_view kProgram = "layer1_block_ckpt_exec";
constexpr std::string_view kProtocol = "layer1-block-v1";
constexpr std::size_t kBlock = 32;
constexpr std::size_t kModelD = 5120;
constexpr std::size_t kModelR = 1280;
constexpr std::size_t kModelGroups = 8;
constexpr std::size_t kModelORank = 1024;
constexpr std::size_t kModelIntermediate = 2304;
constexpr std::size_t kModelExperts = 384;
constexpr std::size_t kModelC = 24;
constexpr std::size_t kModelJ = 256;
constexpr std::size_t kH = core::kMhcCopies;
constexpr std::size_t kMix = core::kMhcMixCount;
constexpr std::size_t kCopies = attn::detail::kEngramCopies;
constexpr std::size_t kTableRows = attn::detail::kEngramTableRows;
constexpr std::size_t kMaxExperts = 65536;

struct TypedDescriptor {
  support::Descriptor value{};
  std::string dtype;
  bool seen = false;
};

struct Row {
  std::size_t column = 0;
  std::int64_t hash_id = 0;
  support::Descriptor weight{};
  support::Descriptor scale{};
};

struct Request {
  enum class Op { none, convert, run } op = Op::none;
  bool op_seen = false, test = false, test_seen = false;
  bool trace = false, trace_seen = false, head_seen = false;
  bool protocol_seen = false;
  bool residual_seen = false, pre_seen = false, history_seen = false;
  bool output_seen = false;
  std::size_t d = 0, r = 0, a = 0, l = 0, g = 0, o = 0, n = 0, i = 0;
  std::size_t c = 0, j = 0, position = 0;
  bool d_seen = false, r_seen = false, a_seen = false, l_seen = false;
  bool g_seen = false, o_seen = false, n_seen = false, i_seen = false;
  bool c_seen = false, j_seen = false, position_seen = false;
  std::size_t rows = 0, cols = 0;
  bool rows_seen = false, cols_seen = false;
  std::vector<std::string> paths;
  std::vector<std::uint16_t> residual, history;
  std::vector<std::uint32_t> incoming_pre;
  std::vector<Row> engram_rows;
  TypedDescriptor wkv_weight{}, wkv_scale{}, q_weight{}, k_weight{};
  TypedDescriptor wq_a_weight{}, wq_a_scale{}, wq_b_weight{}, wq_b_scale{};
  TypedDescriptor wkv_attn_weight{}, wkv_attn_scale{}, q_norm{}, kv_norm{},
      sink{};
  TypedDescriptor wo_a_weight{}, wo_a_scale{}, wo_a_bf16{}, wo_b_weight{},
      wo_b_scale{};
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

void set_size(std::size_t& target, bool& seen, std::string_view text,
              const char* name) {
  if (seen)
    support::die(std::string(kProgram), std::string("duplicate head field ") + name);
  target = static_cast<std::size_t>(decimal(text, name));
  seen = true;
}

void typed_descriptor(TypedDescriptor& target,
                      const std::vector<std::string_view>& fields,
                      const char* expected, const char* name) {
  if (target.seen) support::die(std::string(kProgram), std::string("duplicate ") + name);
  if (fields.size() != 5)
    support::die(std::string(kProgram), std::string(name) + " field count");
  target.dtype = std::string(fields[1]);
  if (target.dtype != expected)
    support::die(std::string(kProgram),
                 std::string(name) + " dtype must be " + expected);
  target.value = support::descriptor(fields, 2, std::string(kProgram));
  target.seen = true;
}

void typed_hc_descriptor(TypedDescriptor& target,
                         const std::vector<std::string_view>& fields,
                         const char* name) {
  if (target.seen) support::die(std::string(kProgram), std::string("duplicate ") + name);
  if (fields.size() != 5)
    support::die(std::string(kProgram), std::string(name) + " field count");
  target.dtype = std::string(fields[1]);
  if (target.dtype != "f32" && target.dtype != "bf16")
    support::die(std::string(kProgram),
                 std::string(name) + " dtype must be f32 or bf16");
  target.value = support::descriptor(fields, 2, std::string(kProgram));
  target.seen = true;
}

void tokens16(std::vector<std::uint16_t>& output,
              const std::vector<std::string_view>& fields) {
  for (std::size_t index = 1; index < fields.size(); ++index) {
    const auto value = hexadecimal(fields[index]);
    if (value > 0xFFFFu)
      support::die(std::string(kProgram), "BF16 token out of range");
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

support::Descriptor row_descriptor(const std::vector<std::string_view>& fields,
                                   std::size_t first) {
  return {static_cast<std::size_t>(decimal(fields[first], "file index")),
          static_cast<std::size_t>(decimal(fields[first + 1], "offset")),
          static_cast<std::size_t>(decimal(fields[first + 2], "length"))};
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
          } else if (name == "protocol") {
            if (request.protocol_seen || value != kProtocol)
              support::die(std::string(kProgram), "protocol must be layer1-block-v1");
            request.protocol_seen = true;
          } else if (name == "d") set_size(request.d, request.d_seen, value, "d");
          else if (name == "r") set_size(request.r, request.r_seen, value, "r");
          else if (name == "a") set_size(request.a, request.a_seen, value, "a");
          else if (name == "l") set_size(request.l, request.l_seen, value, "l");
          else if (name == "g") set_size(request.g, request.g_seen, value, "g");
          else if (name == "o") set_size(request.o, request.o_seen, value, "o");
          else if (name == "n") set_size(request.n, request.n_seen, value, "n");
          else if (name == "i") set_size(request.i, request.i_seen, value, "i");
          else if (name == "c") set_size(request.c, request.c_seen, value, "c");
          else if (name == "j") set_size(request.j, request.j_seen, value, "j");
          else if (name == "position")
            set_size(request.position, request.position_seen, value, "position");
          else if (name == "rows") set_size(request.rows, request.rows_seen, value, "rows");
          else if (name == "cols") set_size(request.cols, request.cols_seen, value, "cols");
          else if (name == "trace") {
            if (request.trace_seen)
              support::die(std::string(kProgram), "duplicate trace");
            request.trace = flag(value, "trace");
            request.trace_seen = true;
          } else if (name == "test") {
            if (request.test_seen)
              support::die(std::string(kProgram), "duplicate test");
            request.test = flag(value, "test");
            request.test_seen = true;
          } else {
            support::die(std::string(kProgram), "unknown head field");
          }
        }
        request.head_seen = true;
        if (request.n_seen) {
          if (request.n == 0 || request.n > kMaxExperts)
            support::die(std::string(kProgram),
                         "expert count is outside the supported range");
          if (request.n > std::numeric_limits<std::size_t>::max() / 6)
            support::die(std::string(kProgram), "expert descriptor count overflows");
          request.experts.resize(6 * request.n);
        }
      } else if (key == "file") {
        if (fields.size() != 3) support::die(std::string(kProgram), "file field count");
        const std::size_t index = static_cast<std::size_t>(decimal(fields[1], "file index"));
        if (index != request.paths.size())
          support::die(std::string(kProgram), "file indices must be contiguous");
        request.paths.push_back(path_from_hex(fields[2]));
      } else if (key == "residual") {
        if (request.residual_seen)
          support::die(std::string(kProgram), "duplicate residual");
        tokens16(request.residual, fields);
        request.residual_seen = true;
      } else if (key == "pre") {
        if (request.pre_seen) support::die(std::string(kProgram), "duplicate pre");
        tokens32(request.incoming_pre, fields);
        request.pre_seen = true;
      } else if (key == "history") {
        if (request.history_seen)
          support::die(std::string(kProgram), "duplicate history");
        tokens16(request.history, fields);
        request.history_seen = true;
      } else if (key == "row") {
        if (fields.size() != 11) support::die(std::string(kProgram), "row field count");
        Row row;
        row.column = static_cast<std::size_t>(decimal(fields[1], "row column"));
        const std::uint64_t id = decimal(fields[2], "hash id");
        if (id >= kTableRows)
          support::die(std::string(kProgram), "hash id is outside the Engram table");
        row.hash_id = static_cast<std::int64_t>(id);
        if (fields[3] != "f8_e4m3" || fields[7] != "f8_e8m0")
          support::die(std::string(kProgram), "row dtype mismatch");
        row.weight = row_descriptor(fields, 4);
        row.scale = row_descriptor(fields, 8);
        request.engram_rows.push_back(row);
      } else if (key == "engram_wkv_weight") {
        typed_descriptor(request.wkv_weight, fields, "f8_e4m3",
                         "engram_wkv_weight");
      } else if (key == "engram_wkv_scale") {
        typed_descriptor(request.wkv_scale, fields, "f8_e8m0",
                         "engram_wkv_scale");
      } else if (key == "engram_q_weight") {
        typed_descriptor(request.q_weight, fields, "bf16", "engram_q_weight");
      } else if (key == "engram_k_weight") {
        typed_descriptor(request.k_weight, fields, "bf16", "engram_k_weight");
      } else if (key == "wkv_weight") {
        typed_descriptor(request.wkv_attn_weight, fields, "f8_e4m3",
                         "wkv_weight");
      } else if (key == "wkv_scale") {
        typed_descriptor(request.wkv_attn_scale, fields, "f8_e8m0",
                         "wkv_scale");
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
  if (!request.head_seen || !request.op_seen || !request.test_seen ||
      !request.protocol_seen)
    support::die(std::string(kProgram), "head must specify protocol, op and test");
  if (request.op == Request::Op::convert) {
    if (!request.rows_seen || !request.cols_seen || request.rows == 0 ||
        request.cols == 0 || request.rows % kBlock || request.cols % kBlock ||
        !request.wo_a_weight.seen || !request.wo_a_scale.seen ||
        !request.output_seen || request.residual_seen || request.pre_seen ||
        request.history_seen || request.trace_seen || request.d_seen ||
        request.r_seen || request.a_seen || request.l_seen || request.g_seen ||
        request.o_seen || request.n_seen || request.i_seen || request.c_seen ||
        request.j_seen || request.position_seen || !request.engram_rows.empty() ||
        request.wq_a_weight.seen || request.wq_a_scale.seen ||
        request.wq_b_weight.seen || request.wq_b_scale.seen ||
        request.wkv_weight.seen || request.wkv_scale.seen ||
        request.q_weight.seen || request.k_weight.seen ||
        request.wkv_attn_weight.seen || request.wkv_attn_scale.seen ||
        request.q_norm.seen || request.kv_norm.seen || request.sink.seen ||
        request.wo_a_bf16.seen || request.wo_b_weight.seen ||
        request.wo_b_scale.seen || request.hc_attn_fn.seen ||
        request.hc_attn_base.seen || request.hc_attn_scale.seen ||
        request.attn_norm.seen || request.gate_weight.seen ||
        request.gate_bias.seen || request.hc_ffn_fn.seen ||
        request.hc_ffn_base.seen || request.hc_ffn_scale.seen ||
        request.ffn_norm.seen ||
        !std::all_of(request.shared_weight.begin(),
                     request.shared_weight.end(),
                     [](const TypedDescriptor& item) { return !item.seen; }) ||
        !std::all_of(request.shared_scale.begin(),
                     request.shared_scale.end(),
                     [](const TypedDescriptor& item) { return !item.seen; }) ||
        !std::all_of(request.experts.begin(), request.experts.end(),
                     [](const TypedDescriptor& item) { return !item.seen; }))
      support::die(std::string(kProgram), "invalid convert request structure");
    if (!request.test &&
        (request.rows != kModelGroups * kModelORank || request.cols != 4096))
      support::die(std::string(kProgram), "fixed conversion shape mismatch");
    return request;
  }
  if (!request.d_seen || !request.r_seen || !request.a_seen ||
      !request.l_seen || !request.g_seen || !request.o_seen ||
      !request.n_seen || !request.i_seen || !request.c_seen ||
      !request.j_seen || !request.position_seen || !request.trace_seen ||
      !request.trace || !request.residual_seen || !request.pre_seen ||
      !request.history_seen || request.output_seen || request.rows_seen ||
      request.cols_seen || !request.wq_a_weight.seen ||
      !request.wq_a_scale.seen || !request.wq_b_weight.seen ||
      !request.wq_b_scale.seen || !request.wkv_attn_weight.seen ||
      !request.wkv_attn_scale.seen || !request.q_norm.seen ||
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
      !request.wkv_weight.seen || !request.wkv_scale.seen ||
      !request.q_weight.seen || !request.k_weight.seen ||
      request.wo_a_weight.seen || request.wo_a_scale.seen)
    support::die(std::string(kProgram), "invalid run request structure");
  if (!request.test) {
    if (request.d != kModelD || request.r != kModelR ||
        request.a != 64 || request.l != 512 || request.g != kModelGroups ||
        request.o != kModelORank || request.n != kModelExperts ||
        request.i != kModelIntermediate || request.c != kModelC ||
        request.j != kModelJ)
      support::die(std::string(kProgram), "fixed run shape mismatch");
  } else {
    if (request.d == 0 || request.r == 0 || request.g == 0 || request.o == 0 ||
        request.n == 0 || request.i == 0 || request.c == 0 || request.j == 0 ||
        request.d % kBlock || request.r % kBlock || request.j % kBlock ||
        (request.g * request.o) % kBlock ||
        (request.a * request.l) % request.g ||
        ((request.a * request.l) / request.g) % kBlock ||
        ((request.c + 1) * request.d) % kBlock)
      support::die(std::string(kProgram), "invalid reduced run shape");
  }
  if (request.a != attn::kAttentionHeads || request.l != attn::kAttentionHeadDim)
    support::die(std::string(kProgram), "run fixes model heads and head_dim");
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
  if (request.engram_rows.size() != request.c)
    support::die(std::string(kProgram), "row count mismatch");
  for (std::size_t index = 0; index < request.engram_rows.size(); ++index) {
    const Row& row = request.engram_rows[index];
    if (row.column != index)
      support::die(std::string(kProgram), "row columns must be contiguous in order");
    if (row.weight.length != request.j || row.scale.length != request.j / 32)
      support::die(std::string(kProgram), "row interval length mismatch");
    if (row.weight.file >= request.paths.size() ||
        row.scale.file >= request.paths.size())
      support::die(std::string(kProgram), "row file index out of range");
  }
  const std::size_t n_engram = (kCopies + 1) * request.d;
  const std::size_t k_engram = request.c * request.j;
  if (request.wkv_weight.value.length != n_engram * k_engram)
    support::die(std::string(kProgram), "wkv weight length mismatch");
  if (request.wkv_scale.value.length != (n_engram / 32) * (k_engram / 32))
    support::die(std::string(kProgram), "wkv scale length mismatch");
  if (request.q_weight.value.length != kCopies * request.d * 2 ||
      request.k_weight.value.length != kCopies * request.d * 2)
    support::die(std::string(kProgram), "q/k length mismatch");
  for (const TypedDescriptor* descriptor : {
           &request.wkv_weight, &request.wkv_scale, &request.q_weight,
           &request.k_weight}) {
    if (descriptor->value.file >= request.paths.size())
      support::die(std::string(kProgram),
                   "Engram tensor file index out of range");
  }
  const std::size_t q_count = support::product(request.a, request.l,
                                               std::string(kProgram));
  const std::size_t middle = support::product(request.g, request.o,
                                              std::string(kProgram));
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
      {request.wkv_attn_weight, "wkv_weight_attn",
       exact_bytes(request.l, request.d)},
      {request.wkv_attn_scale, "wkv_scale_attn",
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
  return request;
}

std::span<const std::uint16_t> aligned_bf16(
    ckpt::IntervalStore& files,
    const support::Descriptor& descriptor, const std::string& what,
    std::vector<std::uint16_t>& copy) {
  const auto raw = files.bytes(descriptor, what);
  if (raw.size() % 2) support::fail("map", what + ": odd BF16 byte length");
  if (reinterpret_cast<std::uintptr_t>(raw.data()) % alignof(std::uint16_t) == 0)
    return {reinterpret_cast<const std::uint16_t*>(raw.data()), raw.size() / 2};
  copy.resize(raw.size() / 2);
  if (!raw.empty()) std::memcpy(copy.data(), raw.data(), raw.size());
  return copy;
}

std::vector<std::uint32_t> fp32_parameter(
    ckpt::IntervalStore& files,
    const TypedDescriptor& descriptor, const std::string& what) {
  const auto raw = files.bytes(descriptor.value, what);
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
  ckpt::IntervalStore files(request.paths);
  const auto weights = files.span<std::uint8_t>(request.wo_a_weight.value, "wo_a.weight");
  const auto scales = files.span<std::uint8_t>(request.wo_a_scale.value, "wo_a.scale");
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
    ckpt::IntervalStore& files,
    const support::Descriptor& descriptor) {
  const auto raw = files.copy<std::uint8_t>(descriptor, "sink");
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
  ckpt::IntervalStore files(request.paths);
  const auto wq_a_weight = files.span<std::uint8_t>(request.wq_a_weight.value, "wq_a.weight");
  const auto wq_a_scale = files.span<std::uint8_t>(request.wq_a_scale.value, "wq_a.scale");
  const auto wq_b_weight = files.span<std::uint8_t>(request.wq_b_weight.value, "wq_b.weight");
  const auto wq_b_scale = files.span<std::uint8_t>(request.wq_b_scale.value, "wq_b.scale");
  const auto wkv_weight = files.span<std::uint8_t>(request.wkv_attn_weight.value, "wkv.weight");
  const auto wkv_scale = files.span<std::uint8_t>(request.wkv_attn_scale.value, "wkv.scale");
  std::vector<std::uint16_t> q_norm_copy, kv_norm_copy, wo_a_copy,
      attn_norm_copy, ffn_norm_copy, gate_copy;
  const auto q_norm = aligned_bf16(files, request.q_norm.value, "q_norm",
                                   q_norm_copy);
  const auto kv_norm = aligned_bf16(files, request.kv_norm.value, "kv_norm",
                                    kv_norm_copy);
  const auto wo_a = aligned_bf16(files, request.wo_a_bf16.value, "wo_a.bf16",
                                 wo_a_copy);
  const auto wo_b_weight = files.span<std::uint8_t>(request.wo_b_weight.value, "wo_b.weight");
  const auto wo_b_scale = files.span<std::uint8_t>(request.wo_b_scale.value, "wo_b.scale");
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
  const auto gate_bias = files.copy<std::uint32_t>(request.gate_bias.value, "gate.bias");
  const auto ffn_norm = aligned_bf16(files, request.ffn_norm.value,
                                     "ffn_norm.weight", ffn_norm_copy);
  const auto hc_ffn_fn = fp32_parameter(files, request.hc_ffn_fn, "hc_ffn_fn");
  const auto hc_ffn_base = fp32_parameter(files, request.hc_ffn_base,
                                          "hc_ffn_base");
  const auto hc_ffn_scale = fp32_parameter(files, request.hc_ffn_scale,
                                           "hc_ffn_scale");

  const std::size_t n_engram = (kCopies + 1) * request.d;
  const std::size_t k_engram = request.c * request.j;
  const std::size_t row_bytes = request.j;
  const std::size_t scale_bytes = request.j / 32;
  std::vector<std::int64_t> hash_ids;
  std::vector<std::uint8_t> codes(k_engram), scales(request.c * scale_bytes);
  hash_ids.reserve(request.c);
  for (const Row& row : request.engram_rows) {
    const auto weight = df::test::engram_ckpt::read_exact(
        request.paths[row.weight.file], row.weight.offset, row.weight.length,
        "Engram row weight");
    const auto scale = df::test::engram_ckpt::read_exact(
        request.paths[row.scale.file], row.scale.offset, row.scale.length,
        "Engram row scale");
    if (weight.size() != row_bytes || scale.size() != scale_bytes)
      support::fail("map", "row interval length mismatch");
    std::copy(weight.begin(), weight.end(), codes.begin() + row.column * row_bytes);
    std::copy(scale.begin(), scale.end(), scales.begin() + row.column * scale_bytes);
    hash_ids.push_back(row.hash_id);
  }
  df::test::engram_ckpt::MappedInterval wkv_engram_weight(
      request.paths[request.wkv_weight.value.file],
      request.wkv_weight.value.offset, request.wkv_weight.value.length,
      "engram wkv.weight");
  df::test::engram_ckpt::MappedInterval wkv_engram_scale(
      request.paths[request.wkv_scale.value.file],
      request.wkv_scale.value.offset, request.wkv_scale.value.length,
      "engram wkv.scale");
  const auto q_bytes = df::test::engram_ckpt::read_exact(
      request.paths[request.q_weight.value.file],
      request.q_weight.value.offset, request.q_weight.value.length, "q_weight");
  const auto k_bytes = df::test::engram_ckpt::read_exact(
      request.paths[request.k_weight.value.file],
      request.k_weight.value.offset, request.k_weight.value.length, "k_weight");
  if (q_bytes.size() % 2 || k_bytes.size() % 2)
    support::fail("map", "q/k byte length is not BF16 aligned");
  std::vector<std::uint16_t> q(q_bytes.size() / 2), kt(k_bytes.size() / 2);
  std::memcpy(q.data(), q_bytes.data(), q_bytes.size());
  std::memcpy(kt.data(), k_bytes.data(), k_bytes.size());
  const attn::EngramParams engram_params{
      {hash_ids, codes, scales},
      {n_engram, k_engram, wkv_engram_weight.bytes(), wkv_engram_scale.bytes()},
      q, kt};

  const ckpt::BlockShape block_shape{request.d, request.r, request.a, request.l,
                                     request.g, request.o};
  const ckpt::EngramShape engram_shape{request.d, request.c, request.j};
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
      matrices[matrix]->w_packed = files.span<std::uint8_t>(request.experts[id * 6 + matrix * 2].value, name);
      matrices[matrix]->scale_b = files.span<std::uint8_t>(request.experts[id * 6 + matrix * 2 + 1].value, name + ".scale");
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
    shared[matrix].w_codes = files.span<std::uint8_t>(request.shared_weight[matrix].value, name);
    shared[matrix].scale_b = files.span<std::uint8_t>(request.shared_scale[matrix].value, name + ".scale");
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
  const block::Layer1BlockParams params{engram_params, {attention, ffn}};

  constexpr std::uint16_t poison16 = 0xDEADu;
  const auto position = static_cast<std::uint32_t>(request.position);
  ckpt::Workspace ordinary_work(block_shape, engram_shape, request.i,
                                request.n, position);
  std::vector<std::uint16_t> ordinary_output(kH * request.d, poison16);
  std::vector<std::uint16_t> ordinary_current(request.l, poison16);
  std::array<std::uint32_t, kH> ordinary_next{};
  const support::Outcome ordinary = support::guarded([&] {
    if (request.test) {
      ordinary_next = block::detail::evaluate_layer1_block(
          request.residual, request.incoming_pre, position, request.history,
          params, ordinary_work.view(), ordinary_output, ordinary_current,
          nullptr, ordinary_work.shape());
    } else {
      ordinary_next = block::layer1_block(
          request.residual, request.incoming_pre, position, request.history,
          params, ordinary_work.view(), ordinary_output, ordinary_current);
    }
  }, std::string(kProgram));
  if (ordinary.kind != support::Outcome::ok)
    support::fail(support::kind_name(ordinary.kind), ordinary.message);

  ckpt::Workspace trace_work(block_shape, engram_shape, request.i, request.n,
                             position);
  std::vector<std::uint16_t> traced_output(kH * request.d, poison16);
  std::vector<std::uint16_t> traced_current(request.l, poison16);
  auto trace = trace_work.trace();
  std::array<std::uint32_t, kH> traced_next{};
  const support::Outcome traced = support::guarded([&] {
    if (request.test) {
      traced_next = block::detail::evaluate_layer1_block(
          request.residual, request.incoming_pre, position, request.history,
          params, trace_work.view(), traced_output, traced_current, &trace,
          trace_work.shape());
    } else {
      traced_next = block::detail::trace_layer1_block(
          request.residual, request.incoming_pre, position, request.history,
          params, trace_work.view(), traced_output, traced_current, trace);
    }
  }, std::string(kProgram));
  if (traced.kind != support::Outcome::ok)
    support::fail(support::kind_name(traced.kind), traced.message);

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
  support::segment(response, "trace_engram_residual_bf16",
                   std::span<const std::uint16_t>(
                       trace_work.t_engram_residual()), 2);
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
