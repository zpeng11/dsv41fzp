// P0045 test-only checkpoint executor for fixed layers.1 Engram consumption.
//
// Request protocol (all paths are absolute and hex-encoded):
//   head op=run test=<0|1> d=<D> c=<C> j=<J> trace=1
//   file <index> <absolute-path-as-hex>
//   residual <4*D hexadecimal BF16 tokens>
//   row <column> <hash_id> f8_e4m3 <file> <offset> <length>
//       f8_e8m0 <file> <offset> <length>
//   wkv_weight f8_e4m3 <file> <offset> <length>
//   wkv_scale  f8_e8m0 <file> <offset> <length>
//   q_weight bf16 <file> <offset> <length>
//   k_weight bf16 <file> <offset> <length>
//
// Each row line reads exactly J weight bytes and J/32 scale bytes from the
// same selected table row.  test=0 fixes the full model shape and calls the
// public fixed-full entries; test=1 uses the same private core with a reduced
// shape.  The table is never mapped or traversed as a whole.

#include "../core/ckpt_exec_support.h"
#include "df/attn/engram.h"
#include "engram_ckpt_support.h"
#include "engram_detail.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace attn = df::attn;
namespace support = df::test::ckpt;
namespace ckpt = df::test::engram_ckpt;

constexpr std::string_view kProgram = "engram_ckpt_exec";
constexpr std::size_t kCopies = ckpt::kCopies;
constexpr std::size_t kModelD = 5120;
constexpr std::size_t kModelC = 24;
constexpr std::size_t kModelJ = 256;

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
  bool op_seen = false, test = false, test_seen = false;
  bool trace = false, trace_seen = false, head_seen = false;
  bool residual_seen = false;
  std::size_t d = 0, c = 0, j = 0;
  bool d_seen = false, c_seen = false, j_seen = false;
  std::vector<std::string> paths;
  std::vector<std::uint16_t> residual;
  std::vector<Row> rows;
  TypedDescriptor wkv_weight{}, wkv_scale{}, q_weight{}, k_weight{};
};

std::uint64_t decimal(std::string_view text, const char* name) {
  return support::integer(text, 10, name, std::string(kProgram));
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
    const std::uint64_t value = support::integer(
        text.substr(index, 2), 16, "path byte", std::string(kProgram));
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

void tokens16(std::vector<std::uint16_t>& output,
              const std::vector<std::string_view>& fields) {
  for (std::size_t index = 1; index < fields.size(); ++index) {
    const auto value = support::integer(fields[index], 16, "BF16 token",
                                        std::string(kProgram));
    if (value > 0xFFFFu) support::die(std::string(kProgram), "BF16 token out of range");
    output.push_back(static_cast<std::uint16_t>(value));
  }
}

support::Descriptor row_descriptor(const std::vector<std::string_view>& fields,
                                   std::size_t first) {
  return {static_cast<std::size_t>(decimal(fields[first], "file index")),
          static_cast<std::size_t>(decimal(fields[first + 1], "offset")),
          static_cast<std::size_t>(decimal(fields[first + 2], "length"))};
}

void typed_descriptor(TypedDescriptor& target,
                      const std::vector<std::string_view>& fields,
                      const char* expected, const char* name) {
  if (target.seen) support::die(std::string(kProgram), std::string("duplicate ") + name);
  if (fields.size() != 5)
    support::die(std::string(kProgram), std::string(name) + " field count");
  target.dtype = std::string(fields[1]);
  if (target.dtype != expected)
    support::die(std::string(kProgram), std::string(name) + " dtype must be " + expected);
  target.value = support::descriptor(fields, 2, std::string(kProgram));
  target.seen = true;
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
            if (value != "run") support::die(std::string(kProgram), "op must be run");
            request.op_seen = true;
          } else if (name == "d") set_size(request.d, request.d_seen, value, "d");
          else if (name == "c") set_size(request.c, request.c_seen, value, "c");
          else if (name == "j") set_size(request.j, request.j_seen, value, "j");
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
      } else if (key == "row") {
        if (fields.size() != 11)
          support::die(std::string(kProgram), "row field count");
        Row row;
        row.column = static_cast<std::size_t>(decimal(fields[1], "row column"));
        const std::uint64_t id = decimal(fields[2], "hash id");
        if (id >= ckpt::kTableRows)
          support::die(std::string(kProgram), "hash id is outside the Engram table");
        row.hash_id = static_cast<std::int64_t>(id);
        if (fields[3] != "f8_e4m3" || fields[7] != "f8_e8m0")
          support::die(std::string(kProgram), "row dtype mismatch");
        row.weight = row_descriptor(fields, 4);
        row.scale = row_descriptor(fields, 8);
        request.rows.push_back(row);
      } else if (key == "wkv_weight") {
        typed_descriptor(request.wkv_weight, fields, "f8_e4m3", "wkv_weight");
      } else if (key == "wkv_scale") {
        typed_descriptor(request.wkv_scale, fields, "f8_e8m0", "wkv_scale");
      } else if (key == "q_weight") {
        typed_descriptor(request.q_weight, fields, "bf16", "q_weight");
      } else if (key == "k_weight") {
        typed_descriptor(request.k_weight, fields, "bf16", "k_weight");
      } else {
        support::die(std::string(kProgram), "unknown request line");
      }
    }
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  if (!request.head_seen || !request.op_seen || !request.test_seen || !request.trace_seen)
    support::die(std::string(kProgram), "head must specify op, trace and test exactly once");
  if (!request.trace)
    support::die(std::string(kProgram), "trace must be 1");
  if (!request.d_seen || !request.c_seen || !request.j_seen ||
      !request.residual_seen || !request.wkv_weight.seen || !request.wkv_scale.seen ||
      !request.q_weight.seen || !request.k_weight.seen)
    support::die(std::string(kProgram), "incomplete request");
  if (request.test) {
    if (request.d == 0 || request.c == 0 || request.j == 0 ||
        request.d % 32 || request.j % 32 || (request.c * request.j) % 32)
      support::die(std::string(kProgram), "invalid reduced shape");
  } else if (request.d != kModelD || request.c != kModelC || request.j != kModelJ) {
    support::die(std::string(kProgram), "fixed model shape mismatch");
  }
  if (request.residual.size() != kCopies * request.d)
    support::die(std::string(kProgram), "residual length mismatch");
  if (request.rows.size() != request.c)
    support::die(std::string(kProgram), "row count mismatch");
  for (std::size_t index = 0; index < request.rows.size(); ++index) {
    const Row& row = request.rows[index];
    if (row.column != index)
      support::die(std::string(kProgram), "row columns must be contiguous in order");
    if (row.weight.length != request.j || row.scale.length != request.j / 32)
      support::die(std::string(kProgram), "row interval length mismatch");
  }
  const std::size_t n = (kCopies + 1) * request.d;
  const std::size_t k = request.c * request.j;
  if (request.wkv_weight.value.length != n * k)
    support::die(std::string(kProgram), "wkv weight length mismatch");
  if (request.wkv_scale.value.length != (n / 32) * (k / 32))
    support::die(std::string(kProgram), "wkv scale length mismatch");
  if (request.q_weight.value.length != kCopies * request.d * 2 ||
      request.k_weight.value.length != kCopies * request.d * 2)
    support::die(std::string(kProgram), "q/k length mismatch");
  for (const Row& row : request.rows) {
    if (row.weight.file >= request.paths.size() || row.scale.file >= request.paths.size())
      support::die(std::string(kProgram), "row file index out of range");
  }
  for (const support::Descriptor* descriptor : {
           &request.wkv_weight.value, &request.wkv_scale.value,
           &request.q_weight.value, &request.k_weight.value}) {
    if (descriptor->file >= request.paths.size())
      support::die(std::string(kProgram), "tensor file index out of range");
  }
  return request;
}

std::string run(const Request& request) {
  const ckpt::Shape shape{request.d, request.c, request.j};
  const std::size_t n = (kCopies + 1) * request.d;
  const std::size_t k = request.c * request.j;
  const std::size_t row_bytes = request.j;
  const std::size_t scale_bytes = request.j / 32;

  std::vector<std::int64_t> hash_ids;
  std::vector<std::uint8_t> codes(k), scales(request.c * scale_bytes);
  hash_ids.reserve(request.c);
  for (const Row& row : request.rows) {
    if (row.weight.file >= request.paths.size() || row.scale.file >= request.paths.size())
      support::fail("map", "row file index out of range");
    const auto weight = ckpt::read_exact(request.paths[row.weight.file], row.weight.offset,
                                         row.weight.length, "Engram row weight");
    const auto scale = ckpt::read_exact(request.paths[row.scale.file], row.scale.offset,
                                        row.scale.length, "Engram row scale");
    if (weight.size() != row_bytes || scale.size() != scale_bytes)
      support::fail("map", "row interval length mismatch");
    std::copy(weight.begin(), weight.end(), codes.begin() + row.column * row_bytes);
    std::copy(scale.begin(), scale.end(), scales.begin() + row.column * scale_bytes);
    hash_ids.push_back(row.hash_id);
  }

  if (request.wkv_weight.value.file >= request.paths.size() ||
      request.wkv_scale.value.file >= request.paths.size())
    support::fail("map", "wkv file index out of range");
  ckpt::MappedInterval wkv_weight(
      request.paths[request.wkv_weight.value.file], request.wkv_weight.value.offset,
      request.wkv_weight.value.length, "wkv.weight");
  ckpt::MappedInterval wkv_scale(
      request.paths[request.wkv_scale.value.file], request.wkv_scale.value.offset,
      request.wkv_scale.value.length, "wkv.scale");

  const auto q_bytes = ckpt::read_exact(request.paths[request.q_weight.value.file],
                                        request.q_weight.value.offset,
                                        request.q_weight.value.length, "q_weight");
  const auto k_bytes = ckpt::read_exact(request.paths[request.k_weight.value.file],
                                        request.k_weight.value.offset,
                                        request.k_weight.value.length, "k_weight");
  std::vector<std::uint16_t> q(q_bytes.size() / 2), kt(k_bytes.size() / 2);
  if (q_bytes.size() % 2 || k_bytes.size() % 2)
    support::fail("map", "q/k byte length is not BF16 aligned");
  std::memcpy(q.data(), q_bytes.data(), q_bytes.size());
  std::memcpy(kt.data(), k_bytes.data(), k_bytes.size());

  const attn::EngramParams params{
      {hash_ids, codes, scales},
      {n, k, wkv_weight.bytes(), wkv_scale.bytes()},
      q, kt};

  constexpr std::uint16_t poison = 0xDEADu;
  ckpt::Workspace ordinary_work(shape);
  std::vector<std::uint16_t> ordinary_output(kCopies * request.d, poison);
  const support::Outcome ordinary = support::guarded([&] {
    if (request.test) {
      attn::detail::evaluate_engram(request.residual, params, ordinary_work.view(),
                                    ordinary_output, nullptr, shape);
    } else {
      attn::engram_consume(request.residual, params, ordinary_work.view(),
                           ordinary_output);
    }
  }, std::string(kProgram));
  if (ordinary.kind != support::Outcome::ok)
    support::fail(support::kind_name(ordinary.kind), ordinary.message);

  ckpt::Workspace trace_work(shape);
  std::vector<std::uint16_t> traced_output(kCopies * request.d, poison);
  auto trace = trace_work.trace();
  const support::Outcome traced = support::guarded([&] {
    if (request.test) {
      attn::detail::evaluate_engram(request.residual, params, trace_work.view(),
                                    traced_output, &trace, shape);
    } else {
      attn::detail::trace_engram_consume(request.residual, params, trace_work.view(),
                                         traced_output, trace);
    }
  }, std::string(kProgram));
  if (traced.kind != support::Outcome::ok)
    support::fail(support::kind_name(traced.kind), traced.message);

  std::string response = "ok";
  support::segment(response, "ordinary_output_bf16",
                   std::span<const std::uint16_t>(ordinary_output), 2);
  support::segment(response, "trace_output_bf16",
                   std::span<const std::uint16_t>(traced_output), 2);
  support::segment(response, "trace_rows_bf16",
                   std::span<const std::uint16_t>(trace_work.t_rows()), 2);
  support::segment(response, "trace_kv_bf16",
                   std::span<const std::uint16_t>(trace_work.t_kv()), 2);
  support::segment(response, "trace_h_mean_bits",
                   std::span<const std::uint32_t>(trace_work.t_h_mean()), 4);
  support::segment(response, "trace_h_denominator_bits",
                   std::span<const std::uint32_t>(trace_work.t_h_denominator()), 4);
  support::segment(response, "trace_h_inverse_bits",
                   std::span<const std::uint32_t>(trace_work.t_h_inverse()), 4);
  support::segment(response, "trace_key_mean_bits",
                   std::span<const std::uint32_t>(trace_work.t_key_mean()), 4);
  support::segment(response, "trace_key_denominator_bits",
                   std::span<const std::uint32_t>(trace_work.t_key_denominator()), 4);
  support::segment(response, "trace_key_inverse_bits",
                   std::span<const std::uint32_t>(trace_work.t_key_inverse()), 4);
  support::segment(response, "trace_rstd_bits",
                   std::span<const std::uint32_t>(trace_work.t_rstd()), 4);
  support::segment(response, "trace_dot_accumulator_bits",
                   std::span<const std::uint32_t>(trace_work.t_dot_accumulator()), 4);
  support::segment(response, "trace_dot_rstd_bits",
                   std::span<const std::uint32_t>(trace_work.t_dot_rstd()), 4);
  support::segment(response, "trace_dot_bits",
                   std::span<const std::uint32_t>(trace_work.t_dot()), 4);
  support::segment(response, "trace_sqrt_bits",
                   std::span<const std::uint32_t>(trace_work.t_sqrt()), 4);
  support::segment(response, "trace_gate_bits",
                   std::span<const std::uint32_t>(trace_work.t_gate()), 4);
  support::segment(response, "trace_merged_bits",
                   std::span<const std::uint32_t>(trace_work.t_merged()), 4);
  return response;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  const std::string input((std::istreambuf_iterator<char>(std::cin)),
                          std::istreambuf_iterator<char>());
  try {
    const Request request = parse(input);
    std::cout << run(request) << '\n';
  } catch (const std::exception& error) {
    support::die(std::string(kProgram), "unexpected failure: " + std::string(error.what()));
  }
  return std::cout ? 0 : 2;
}
