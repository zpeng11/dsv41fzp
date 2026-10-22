// P0041 test-only executor for fixed-sink sparse-attention checkpoint parity.
#include "../core/ckpt_exec_support.h"
#include "df/attn/sparse_attention.h"
#include "sparse_attention_detail.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace attn = df::attn;
namespace support = df::test::ckpt;
constexpr std::string_view kProgram = "sparse_attention_ckpt_exec";

struct Table {
  bool head = false, trace = false, test = false;
  bool trace_given = false, test_given = false;
  bool heads_given = false, dim_given = false, rows_given = false, slots_given = false,
       scale_given = false;
  std::size_t heads = 0, dim = 0, rows = 0, slots = 0;
  std::uint32_t scale = 0;
  std::vector<std::string> files;
  support::Descriptor sink{};
  bool sink_given = false;
  std::vector<std::uint16_t> q, kv;
  std::vector<std::int32_t> indices;
  bool q_given = false, kv_given = false, indices_given = false;
};

std::uint64_t number(std::string_view text, int base, const char* name) {
  return support::integer(text, base, name, std::string(kProgram));
}

bool flag(std::string_view text, const char* name) {
  if (text == "0") return false;
  if (text == "1") return true;
  support::die(std::string(kProgram), std::string(name) + " must be exactly 0 or 1");
}

std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0)
    support::die(std::string(kProgram), "file path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const auto byte = number(text.substr(index, 2), 16, "path byte");
    if (byte == 0) support::die(std::string(kProgram), "file path contains NUL");
    path.push_back(static_cast<char>(byte));
  }
  return path;
}

void set_size(std::size_t& target, bool& given, std::string_view text, const char* name) {
  if (given) support::die(std::string(kProgram), std::string("duplicate head field ") + name);
  target = static_cast<std::size_t>(number(text, 10, name));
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
    if (!fields.empty()) {
      if (fields[0] == "head") {
        if (table.head) support::die(std::string(kProgram), "duplicate head");
        for (std::size_t index = 1; index < fields.size(); ++index) {
          const auto equal = fields[index].find('=');
          if (equal == std::string_view::npos)
            support::die(std::string(kProgram), "malformed head field");
          const auto name = fields[index].substr(0, equal);
          const auto value = fields[index].substr(equal + 1);
          if (name == "a") set_size(table.heads, table.heads_given, value, "a");
          else if (name == "l") set_size(table.dim, table.dim_given, value, "l");
          else if (name == "n") set_size(table.rows, table.rows_given, value, "n");
          else if (name == "s") set_size(table.slots, table.slots_given, value, "s");
          else if (name == "scale") {
            if (table.scale_given) support::die(std::string(kProgram), "duplicate scale");
            const auto parsed = number(value, 16, "scale");
            if (parsed > 0xFFFFFFFFu) support::die(std::string(kProgram), "scale out of range");
            table.scale = static_cast<std::uint32_t>(parsed);
            table.scale_given = true;
          } else if (name == "trace") {
            if (table.trace_given) support::die(std::string(kProgram), "duplicate trace");
            table.trace = flag(value, "trace");
            table.trace_given = true;
          } else if (name == "test") {
            if (table.test_given) support::die(std::string(kProgram), "duplicate test");
            table.test = flag(value, "test");
            table.test_given = true;
          } else {
            support::die(std::string(kProgram), "unknown head field");
          }
        }
        table.head = true;
      } else if (fields[0] == "file") {
        if (fields.size() != 3) support::die(std::string(kProgram), "file field count");
        const auto index = number(fields[1], 10, "file index");
        if (index != table.files.size())
          support::die(std::string(kProgram), "file indices must be contiguous from zero");
        table.files.push_back(path_from_hex(fields[2]));
      } else if (fields[0] == "sink") {
        if (table.sink_given || fields.size() != 5 || fields[1] != "f32")
          support::die(std::string(kProgram), "malformed or duplicate sink descriptor");
        table.sink = support::descriptor(fields, 2, std::string(kProgram));
        table.sink_given = true;
      } else if (fields[0] == "q" || fields[0] == "kv") {
        bool& given = fields[0] == "q" ? table.q_given : table.kv_given;
        auto& output = fields[0] == "q" ? table.q : table.kv;
        if (given) support::die(std::string(kProgram), "duplicate encoded input");
        for (std::size_t index = 1; index < fields.size(); ++index) {
          const auto value = number(fields[index], 16, "BF16 token");
          if (value > 0xFFFFu) support::die(std::string(kProgram), "BF16 token out of range");
          output.push_back(static_cast<std::uint16_t>(value));
        }
        given = true;
      } else if (fields[0] == "indices") {
        if (table.indices_given) support::die(std::string(kProgram), "duplicate indices");
        for (std::size_t index = 1; index < fields.size(); ++index) {
          const std::string token(fields[index]);
          std::size_t consumed = 0;
          long long value = 0;
          try {
            value = std::stoll(token, &consumed, 10);
          } catch (...) {
            support::die(std::string(kProgram), "malformed index");
          }
          if (consumed != token.size() || value < INT32_MIN || value > INT32_MAX)
            support::die(std::string(kProgram), "index out of int32 range");
          table.indices.push_back(static_cast<std::int32_t>(value));
        }
        table.indices_given = true;
      } else {
        support::die(std::string(kProgram), "unknown request line");
      }
    }
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  if (!table.head || !table.trace_given || !table.test_given || !table.trace)
    support::die(std::string(kProgram), "head with trace=1 and test flag is required");
  if (!table.rows_given || !table.slots_given || !table.sink_given || !table.q_given ||
      !table.kv_given || !table.indices_given)
    support::die(std::string(kProgram), "incomplete request");
  if (table.test) {
    if (!table.heads_given || !table.dim_given || !table.scale_given || table.heads == 0 ||
        table.dim == 0)
      support::die(std::string(kProgram), "test=1 requires a, l and scale");
  } else {
    if ((table.heads_given && table.heads != attn::kAttentionHeads) ||
        (table.dim_given && table.dim != attn::kAttentionHeadDim))
      support::die(std::string(kProgram), "test=0 dimensions must match the public shape");
    table.heads = attn::kAttentionHeads;
    table.dim = attn::kAttentionHeadDim;
    table.scale = attn::detail::kScaleBits;
  }
  if (table.q.size() != support::product(table.heads, table.dim, std::string(kProgram)) ||
      table.kv.size() != support::product(table.rows, table.dim, std::string(kProgram)) ||
      table.indices.size() != table.slots)
    support::die(std::string(kProgram), "declared input lengths do not match");
  return table;
}

std::vector<std::uint32_t> sink_copy(const std::vector<support::MappedFile>& files,
                                     support::Descriptor descriptor) {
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

struct Storage {
  std::vector<std::uint32_t> score, exp, max, rescale, block_sum, running_sum, numerator,
      normalized, sink_exp, normalizer;
  std::vector<std::uint16_t> weight;

  Storage(std::size_t heads, std::size_t dim, std::size_t slots)
      : score(heads * slots), exp(heads * slots), max(heads * ((slots + 63) / 64)),
        rescale(max.size()), block_sum(max.size()), running_sum(max.size()),
        numerator(heads * dim), normalized(heads * dim), sink_exp(heads), normalizer(heads),
        weight(heads * slots) {}

  attn::SparseAttentionWorkspace view() {
    return {score, exp, weight, max, rescale, block_sum, running_sum, numerator, normalized,
            sink_exp, normalizer};
  }
};

void emit(std::string& response, std::string_view name, const std::vector<std::uint32_t>& values) {
  support::segment(response, name, std::span<const std::uint32_t>(values), 4);
}

std::string run(const Table& table) {
  const auto files = support::map_all(table.files);
  const auto sink = sink_copy(files, table.sink);
  const std::size_t output_size = table.heads * table.dim;
  constexpr std::uint16_t poison = 0xDEADu;

  Storage ordinary_work(table.heads, table.dim, table.slots);
  std::vector<std::uint16_t> ordinary(output_size, poison);
  const auto ordinary_result = support::guarded([&] {
    if (table.test) {
      const attn::detail::Shape shape{table.heads, table.dim, table.rows, table.slots,
                                      table.scale};
      attn::detail::evaluate_sparse_attention(table.q, table.kv, table.rows, table.indices, sink,
                                               ordinary_work.view(), ordinary, nullptr, shape);
    } else {
      attn::sparse_attention(table.q, table.kv, table.rows, table.indices, sink,
                             ordinary_work.view(), ordinary);
    }
  }, std::string(kProgram));
  if (ordinary_result.kind != support::Outcome::ok)
    support::fail(support::kind_name(ordinary_result.kind), ordinary_result.message);

  Storage trace_work(table.heads, table.dim, table.slots);
  Storage trace_storage(table.heads, table.dim, table.slots);
  std::vector<std::uint16_t> traced(output_size, poison);
  auto trace = trace_storage.view();
  const auto trace_result = support::guarded([&] {
    if (table.test) {
      const attn::detail::Shape shape{table.heads, table.dim, table.rows, table.slots,
                                      table.scale};
      attn::detail::evaluate_sparse_attention(table.q, table.kv, table.rows, table.indices, sink,
                                               trace_work.view(), traced, &trace, shape);
    } else {
      attn::detail::trace_sparse_attention(table.q, table.kv, table.rows, table.indices, sink,
                                            trace_work.view(), traced, trace);
    }
  }, std::string(kProgram));
  if (trace_result.kind != support::Outcome::ok)
    support::fail(support::kind_name(trace_result.kind), trace_result.message);

  std::string response = "ok";
  support::segment(response, "output_bf16", std::span<const std::uint16_t>(ordinary), 2);
  support::segment(response, "trace_output_bf16", std::span<const std::uint16_t>(traced), 2);
  emit(response, "score_bits", trace_storage.score);
  emit(response, "exp_bits", trace_storage.exp);
  support::segment(response, "weight_bf16", std::span<const std::uint16_t>(trace_storage.weight), 2);
  emit(response, "max_bits", trace_storage.max);
  emit(response, "rescale_bits", trace_storage.rescale);
  emit(response, "block_sum_bits", trace_storage.block_sum);
  emit(response, "running_sum_bits", trace_storage.running_sum);
  emit(response, "numerator_bits", trace_storage.numerator);
  emit(response, "normalized_bits", trace_storage.normalized);
  emit(response, "sink_exp_bits", trace_storage.sink_exp);
  emit(response, "normalizer_bits", trace_storage.normalizer);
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
