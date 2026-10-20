// P0038 test-only executor: production attention projection over file-mapped tensors.
//
// The executor maps each request file once, read-only, and binds one span per tensor
// from an explicit (file, absolute offset, length) descriptor.  The ordinary public
// entry and the private observed entry run on disjoint workspaces over the same stable
// mapped reads; outputs start poisoned so a missing write is observable.
//
//   head [d=.. r=.. a=.. l=..] trace=1 test=<0|1>
//   file <index> <absolute-path as hex>
//   input <D hexadecimal BF16 tokens>
//   wq_a <w|s> <dtype> <file> <offset> <length>
//   wq_b <w|s> <dtype> <file> <offset> <length>
//   wkv  <w|s> <dtype> <file> <offset> <length>
//   q_norm  <file> <offset> <length>
//   kv_norm <file> <offset> <length>
//
// test=0 is the fixed public model shape and ignores the optional dimension fields,
// which must agree when present.  test=1 selects the private same-core `_for_shape`
// entry used only by synthetic tests.  Descriptor lengths are passed through
// unchanged, so production preflight rejects short or mismatched payloads; a
// descriptor leaving its file is a mapping rejection.  Output is one `ok` response
// with both outputs and every observed stage, or `err kind=<...>`; malformed requests
// exit non-zero.

#include "ckpt_exec_support.h"
#include "df/core/attention_projection.h"
#include "attention_projection_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace core = df::core;
namespace support = df::test::ckpt;

constexpr std::string_view kProgram = "attention_projection_ckpt_exec";
constexpr std::size_t kGroup = 32;

struct Descriptor {
  support::Descriptor value;
  std::string dtype;
};

struct Table {
  std::size_t d = 0, r = 0, a = 0, l = 0;
  bool trace = false, test = false, has_head = false, has_input = false;
  bool trace_given = false, test_given = false;
  bool d_given = false, r_given = false, a_given = false, l_given = false;
  std::vector<std::string> paths;
  std::vector<std::uint16_t> input;
  std::array<Descriptor, 3> weight{}, scale{};
  std::array<bool, 3> weight_seen{}, scale_seen{};
  Descriptor q_norm{}, kv_norm{};
  bool q_norm_seen = false, kv_norm_seen = false;
};

std::uint64_t decimal(std::string_view text, const char* name) {
  return support::integer(text, 10, name, std::string(kProgram));
}

std::uint64_t hexadecimal(std::string_view text, const char* name = "token") {
  return support::integer(text, 16, name, std::string(kProgram));
}

bool exact_flag(std::string_view text, const char* name) {
  if (text == "0") return false;
  if (text == "1") return true;
  support::die(std::string(kProgram), std::string(name) + " must be exactly 0 or 1");
}

// BF16 norm payloads are copied into aligned storage; their absolute file offsets
// need not satisfy uint16_t alignment. Weight/scale bytes stay zero-copy.
std::vector<std::uint16_t> bf16_copy(const std::vector<support::MappedFile>& files,
                                     const support::Descriptor& descriptor,
                                     const std::string& what) {
  const auto bytes = support::copy<std::uint8_t>(files, descriptor, what);
  if (bytes.size() % 2 != 0) support::fail("map", what + ": length is not BF16 aligned");
  std::vector<std::uint16_t> result(bytes.size() / 2);
  for (std::size_t index = 0; index < result.size(); ++index) {
    result[index] = static_cast<std::uint16_t>(
        static_cast<std::uint16_t>(bytes[2 * index])
        | (static_cast<std::uint16_t>(bytes[2 * index + 1]) << 8));
  }
  return result;
}

std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0)
    support::die(std::string(kProgram), "file path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const std::uint64_t value = hexadecimal(text.substr(index, 2), "path byte");
    if (value == 0) support::die(std::string(kProgram), "file path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  return path;
}

std::size_t matrix_slot(std::string_view name) {
  if (name == "wq_a") return 0;
  if (name == "wq_b") return 1;
  if (name == "wkv") return 2;
  support::die(std::string(kProgram), "unknown matrix '" + std::string(name) + "'");
}

void set_dimension(std::size_t& target, bool& given, std::string_view value,
                   const char* name) {
  if (given) support::die(std::string(kProgram), std::string("duplicate head field ") + name);
  target = decimal(value, name);
  given = true;
}

Table parse(std::string_view text) {
  Table table;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t end = text.find('\n', start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    std::string_view line = text.substr(start, stop - start);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    const auto fields = support::split(line);
    if (!fields.empty() && fields[0][0] != '#') {
      const std::string_view key = fields[0];
      if (key == "head") {
        if (table.has_head) support::die(std::string(kProgram), "duplicate head");
        for (std::size_t index = 1; index < fields.size(); ++index) {
          const std::size_t equal = fields[index].find('=');
          if (equal == std::string_view::npos)
            support::die(std::string(kProgram), "malformed head field");
          const auto name = fields[index].substr(0, equal);
          const auto value = fields[index].substr(equal + 1);
          if (name == "d") set_dimension(table.d, table.d_given, value, "d");
          else if (name == "r") set_dimension(table.r, table.r_given, value, "r");
          else if (name == "a") set_dimension(table.a, table.a_given, value, "a");
          else if (name == "l") set_dimension(table.l, table.l_given, value, "l");
          else if (name == "trace") {
            if (table.trace_given) support::die(std::string(kProgram), "duplicate trace field");
            table.trace_given = true;
            table.trace = exact_flag(value, "trace");
          } else if (name == "test") {
            if (table.test_given) support::die(std::string(kProgram), "duplicate test field");
            table.test_given = true;
            table.test = exact_flag(value, "test");
          }
          else support::die(std::string(kProgram), "unknown head field");
        }
        table.has_head = true;
      } else if (key == "file") {
        if (fields.size() != 3) support::die(std::string(kProgram), "file field count");
        const std::size_t index = decimal(fields[1], "file index");
        if (index != table.paths.size())
          support::die(std::string(kProgram), "file indices must be contiguous from zero");
        table.paths.push_back(path_from_hex(fields[2]));
      } else if (key == "input") {
        if (table.has_input) support::die(std::string(kProgram), "duplicate input");
        for (std::size_t index = 1; index < fields.size(); ++index) {
          const std::uint64_t value = hexadecimal(fields[index]);
          if (value > 0xFFFFu) support::die(std::string(kProgram), "BF16 token out of range");
          table.input.push_back(static_cast<std::uint16_t>(value));
        }
        table.has_input = true;
      } else if (key == "wq_a" || key == "wq_b" || key == "wkv") {
        if (fields.size() != 6) support::die(std::string(kProgram), "matrix descriptor field count");
        const std::size_t slot = matrix_slot(key);
        const std::string_view part = fields[1];
        if (part != "w" && part != "s")
          support::die(std::string(kProgram), "matrix part must be w or s");
        const std::string_view dtype = fields[2];
        const bool weight = part == "w";
        Descriptor& target = weight ? table.weight[slot] : table.scale[slot];
        bool& seen = weight ? table.weight_seen[slot] : table.scale_seen[slot];
        if (seen) support::die(std::string(kProgram), "duplicate matrix descriptor");
        seen = true;
        target.dtype = std::string(dtype);
        target.value = support::descriptor(fields, 3, std::string(kProgram));
        const std::string expected = weight ? "f8_e4m3" : "f8_e8m0";
        if (target.dtype != expected)
          support::die(std::string(kProgram),
                       std::string(key) + (weight ? " weight" : " scale") +
                           " dtype must be " + expected);
      } else if (key == "q_norm" || key == "kv_norm") {
        if (fields.size() != 4) support::die(std::string(kProgram), "norm descriptor field count");
        bool& seen = key == "q_norm" ? table.q_norm_seen : table.kv_norm_seen;
        if (seen) support::die(std::string(kProgram), "duplicate norm descriptor");
        seen = true;
        (key == "q_norm" ? table.q_norm : table.kv_norm).value =
            support::descriptor(fields, 1, std::string(kProgram));
      } else {
        support::die(std::string(kProgram), "unknown request line");
      }
    }
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  if (!table.has_head || !table.has_input)
    support::die(std::string(kProgram), "missing head or input");
  if (!table.trace_given || !table.test_given)
    support::die(std::string(kProgram), "head must specify trace and test exactly once");
  if (!table.trace) support::die(std::string(kProgram), "trace=1 is required");
  for (std::size_t slot = 0; slot < 3; ++slot) {
    if (!table.weight_seen[slot] || !table.scale_seen[slot])
      support::die(std::string(kProgram), "every matrix must supply weight and scale");
  }
  if (!table.q_norm_seen || !table.kv_norm_seen)
    support::die(std::string(kProgram), "missing norm descriptor");

  if (!table.test) {
    const bool matches = (!table.d_given || table.d == core::kAttentionDim) &&
                         (!table.r_given || table.r == core::kAttentionRank) &&
                         (!table.a_given || table.a == core::kAttentionHeads) &&
                         (!table.l_given || table.l == core::kAttentionHeadDim);
    if (!matches)
      support::die(std::string(kProgram),
                   "test=0 is the fixed public shape; dimension fields must match");
    table.d = core::kAttentionDim;
    table.r = core::kAttentionRank;
    table.a = core::kAttentionHeads;
    table.l = core::kAttentionHeadDim;
  } else {
    if (!table.d_given || !table.r_given || !table.a_given || !table.l_given ||
        table.d == 0 || table.r == 0 || table.a == 0 || table.l == 0)
      support::die(std::string(kProgram), "test=1 requires positive d, r, a and l");
    if (table.d % kGroup != 0 || table.r % kGroup != 0 || table.l % kGroup != 0)
      support::die(std::string(kProgram), "test dimensions must be multiples of 32");
  }
  if (table.input.size() != table.d) support::die(std::string(kProgram), "input length must equal D");
  return table;
}

struct WorkspaceStorage {
  std::size_t d, r, rows, l;
  std::vector<std::uint8_t> q_a_codes, q_a_scales, q_b_codes, q_b_scales, kv_codes, kv_scales;
  std::vector<std::uint32_t> q_norm_normalized, q_norm_weighted, kv_norm_normalized,
      kv_norm_weighted;
  std::vector<std::uint16_t> q_a_bf16, qr_bf16, kv_projected_bf16, q_bf16, kv_bf16;

  WorkspaceStorage(std::size_t d_value, std::size_t r_value, std::size_t rows_value,
                   std::size_t l_value)
      : d(d_value), r(r_value), rows(rows_value), l(l_value), q_a_codes(d),
        q_a_scales(d / kGroup), q_b_codes(r), q_b_scales(r / kGroup), kv_codes(d),
        kv_scales(d / kGroup), q_norm_normalized(r), q_norm_weighted(r),
        kv_norm_normalized(l), kv_norm_weighted(l), q_a_bf16(r), qr_bf16(r),
        kv_projected_bf16(l), q_bf16(rows), kv_bf16(l) {}

  core::AttentionProjectionWorkspace view() {
    return {
        df::quant::Fp8LinearWorkspace{q_a_codes, q_a_scales},
        df::quant::Fp8LinearWorkspace{q_b_codes, q_b_scales},
        df::quant::Fp8LinearWorkspace{kv_codes, kv_scales},
        core::RmsNormWorkspace{q_norm_normalized, q_norm_weighted},
        core::RmsNormWorkspace{kv_norm_normalized, kv_norm_weighted},
        q_a_bf16,
        qr_bf16,
        kv_projected_bf16,
        q_bf16,
        kv_bf16};
  }
};

template <class T>
void poison(std::vector<T>& values, T sentinel) {
  std::fill(values.begin(), values.end(), sentinel);
}

std::string run(const Table& table) {
  const auto files = support::map_all(table.paths);
  const std::size_t d = table.d, r = table.r, l = table.l;
  const std::size_t rows = support::product(table.a, table.l, std::string(kProgram));
  const std::size_t groups = d / kGroup, rank_groups = r / kGroup;

  const auto load_codes = [&](const Descriptor& descriptor, const std::string& name) {
    return support::span<std::uint8_t>(files, descriptor.value, name);
  };
  std::array<df::quant::Fp8Matrix, 3> matrices{};
  const std::size_t dims[3][2] = {{r, d}, {rows, r}, {l, d}};
  const char* names[3] = {"wq_a", "wq_b", "wkv"};
  for (std::size_t slot = 0; slot < 3; ++slot) {
    matrices[slot].n = dims[slot][0];
    matrices[slot].k = dims[slot][1];
    matrices[slot].w_codes = load_codes(table.weight[slot], std::string(names[slot]) + ".weight");
    matrices[slot].scale_b = load_codes(table.scale[slot], std::string(names[slot]) + ".scale");
  }
  const std::vector<std::uint16_t> q_norm_weight =
      bf16_copy(files, table.q_norm.value, "q_norm");
  const std::vector<std::uint16_t> kv_norm_weight =
      bf16_copy(files, table.kv_norm.value, "kv_norm");
  const core::AttentionProjectionParams params{matrices[0], matrices[1], matrices[2],
                                               q_norm_weight, kv_norm_weight};
  const core::detail::AttentionProjectionShape shape{d, r, table.a, l};
  if (table.test) (void)core::detail::check_attention_projection_shape(shape);

  constexpr std::uint16_t sentinel16 = 0xDEADu;
  constexpr std::uint8_t sentinel8 = 0xCDu;

  WorkspaceStorage ordinary_storage(d, r, rows, l);
  std::vector<std::uint16_t> ordinary_q(rows, sentinel16), ordinary_kv(l, sentinel16);
  const support::Outcome ordinary = support::guarded([&] {
    if (table.test) {
      core::detail::attention_projection_for_shape(
          table.input, params, ordinary_storage.view(), ordinary_q, ordinary_kv, shape);
    } else {
      core::attention_projection(table.input, params, ordinary_storage.view(), ordinary_q,
                                 ordinary_kv);
    }
  }, std::string(kProgram));
  if (ordinary.kind != support::Outcome::ok)
    support::fail(support::kind_name(ordinary.kind),
                  "ordinary attention projection rejected: " + ordinary.message);

  WorkspaceStorage observed_storage(d, r, rows, l);
  std::vector<std::uint16_t> traced_q(rows, sentinel16), traced_kv(l, sentinel16);
  std::vector<std::uint8_t> q_a_codes(d, sentinel8), q_a_scales(groups, sentinel8);
  std::vector<std::uint16_t> q_a_bf16(r, sentinel16), qr_bf16(r, sentinel16);
  std::vector<std::uint8_t> q_b_codes(r, sentinel8), q_b_scales(rank_groups, sentinel8);
  std::vector<std::uint8_t> kv_codes(d, sentinel8), kv_scales(groups, sentinel8);
  std::vector<std::uint16_t> kv_projected_bf16(l, sentinel16);
  const core::detail::AttentionProjectionTrace trace{q_a_codes, q_a_scales, q_a_bf16,
                                                     qr_bf16, q_b_codes, q_b_scales,
                                                     kv_codes, kv_scales,
                                                     kv_projected_bf16};
  const support::Outcome observed = support::guarded([&] {
    if (table.test) {
      core::detail::trace_attention_projection_for_shape(
          table.input, params, observed_storage.view(), traced_q, traced_kv, trace, shape);
    } else {
      core::detail::trace_attention_projection(table.input, params, observed_storage.view(),
                                               traced_q, traced_kv, trace);
    }
  }, std::string(kProgram));
  if (observed.kind != support::Outcome::ok)
    support::fail(support::kind_name(observed.kind),
                  "trace attention projection rejected: " + observed.message);

  std::string response = "ok";
  support::segment(response, "q", std::span<const std::uint16_t>(ordinary_q), 2);
  support::segment(response, "kv", std::span<const std::uint16_t>(ordinary_kv), 2);
  support::segment(response, "trace_q", std::span<const std::uint16_t>(traced_q), 2);
  support::segment(response, "trace_kv", std::span<const std::uint16_t>(traced_kv), 2);
  support::segment(response, "q_a_codes", std::span<const std::uint8_t>(q_a_codes), 1);
  support::segment(response, "q_a_scales", std::span<const std::uint8_t>(q_a_scales), 1);
  support::segment(response, "q_a_bf16", std::span<const std::uint16_t>(q_a_bf16), 2);
  support::segment(response, "qr_bf16", std::span<const std::uint16_t>(qr_bf16), 2);
  support::segment(response, "q_b_codes", std::span<const std::uint8_t>(q_b_codes), 1);
  support::segment(response, "q_b_scales", std::span<const std::uint8_t>(q_b_scales), 1);
  support::segment(response, "kv_codes", std::span<const std::uint8_t>(kv_codes), 1);
  support::segment(response, "kv_scales", std::span<const std::uint8_t>(kv_scales), 1);
  support::segment(response, "kv_projected_bf16",
                   std::span<const std::uint16_t>(kv_projected_bf16), 2);
  return response;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  const std::string input((std::istreambuf_iterator<char>(std::cin)),
                          std::istreambuf_iterator<char>());
  try {
    std::cout << run(parse(input)) << '\n';
  } catch (const std::exception& error) {
    support::die(std::string(kProgram), "unexpected failure: " + std::string(error.what()));
  }
  return std::cout ? 0 : 2;
}
