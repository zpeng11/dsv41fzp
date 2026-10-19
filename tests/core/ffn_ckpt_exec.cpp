// P0037 test-only executor for a file-backed layer-0 production FFN.
// Every routed expert is bound from an explicit read-only descriptor.  mHC parameters
// stored as BF16 are widened to their runtime FP32 encoding before the production call.

#include "ckpt_exec_support.h"
#include "df/core/ffn.h"
#include "ffn_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace core = df::core;
namespace support = df::test::ckpt;

constexpr std::string_view kProgram = "ffn_ckpt_exec";
constexpr std::size_t kGroup = 32;
constexpr std::size_t kMaxExperts = 1u << 20;

enum class DType { none, f32, bf16 };

struct TypedDescriptor {
  DType dtype = DType::none;
  support::Descriptor value;
};

struct Table {
  std::size_t n = 0, d = 0, h = 0;
  bool trace = false;
  std::vector<std::string> paths;
  std::vector<std::uint16_t> residual;
  std::vector<std::uint32_t> pre;
  TypedDescriptor hc_fn, hc_base, hc_scale;
  support::Descriptor norm, gate_weight, gate_bias;
  std::array<support::Descriptor, 3> shared_weight{}, shared_scale{};
  std::vector<support::Descriptor> experts;
  std::array<bool, 6> fixed{};
  std::array<bool, 6> shared_seen{};
  std::vector<bool> expert_seen;
  bool has_head = false, has_residual = false, has_pre = false;
};

std::uint64_t decimal(std::string_view text, const char* name) {
  return support::integer(text, 10, name, std::string(kProgram));
}

std::uint64_t hexadecimal(std::string_view text) {
  return support::integer(text, 16, "token", std::string(kProgram));
}

std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0)
    support::die(std::string(kProgram), "file path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const std::uint64_t value = hexadecimal(text.substr(index, 2));
    if (value == 0) support::die(std::string(kProgram), "file path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  return path;
}

DType dtype(std::string_view text) {
  if (text == "f32") return DType::f32;
  if (text == "bf16") return DType::bf16;
  support::die(std::string(kProgram), "parameter dtype must be f32 or bf16");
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
          if (name == "n") table.n = decimal(value, "n");
          else if (name == "k") table.d = decimal(value, "k");
          else if (name == "h") table.h = decimal(value, "h");
          else if (name == "trace") table.trace = decimal(value, "trace") != 0;
          else support::die(std::string(kProgram), "unknown head field");
        }
        table.has_head = true;
        if (table.n == 0 || table.n > kMaxExperts || table.d == 0 || table.h == 0 ||
            table.d % kGroup != 0 || table.h % kGroup != 0)
          support::die(std::string(kProgram),
                       "head dimensions must be positive with K and H divisible by 32");
        table.experts.resize(support::product(table.n, 6, std::string(kProgram)));
        table.expert_seen.resize(table.experts.size());
      } else if (key == "file") {
        if (fields.size() != 3) support::die(std::string(kProgram), "file field count");
        const std::size_t index = decimal(fields[1], "file index");
        if (index != table.paths.size())
          support::die(std::string(kProgram), "file indices must be contiguous from zero");
        table.paths.push_back(path_from_hex(fields[2]));
      } else if (key == "residual" || key == "pre") {
        const bool residual = key == "residual";
        bool& present = residual ? table.has_residual : table.has_pre;
        if (present) support::die(std::string(kProgram), "duplicate input line");
        present = true;
        for (std::size_t index = 1; index < fields.size(); ++index) {
          const std::uint64_t value = hexadecimal(fields[index]);
          if (residual) {
            if (value > 0xFFFFu) support::die(std::string(kProgram), "BF16 token out of range");
            table.residual.push_back(static_cast<std::uint16_t>(value));
          } else {
            if (value > 0xFFFFFFFFu) support::die(std::string(kProgram), "FP32 token out of range");
            table.pre.push_back(static_cast<std::uint32_t>(value));
          }
        }
      } else if (key == "hc.fn" || key == "hc.base" || key == "hc.scale") {
        if (fields.size() != 5) support::die(std::string(kProgram), "HC descriptor field count");
        TypedDescriptor* target = key == "hc.fn" ? &table.hc_fn :
                                  key == "hc.base" ? &table.hc_base : &table.hc_scale;
        const std::size_t slot = key == "hc.fn" ? 0 : key == "hc.base" ? 1 : 2;
        if (table.fixed[slot]) support::die(std::string(kProgram), "duplicate HC descriptor");
        table.fixed[slot] = true;
        target->dtype = dtype(fields[1]);
        target->value = support::descriptor(fields, 2, std::string(kProgram));
      } else if (key == "norm" || key == "gate.weight" || key == "gate.bias") {
        const std::size_t slot = key == "norm" ? 3 : key == "gate.weight" ? 4 : 5;
        if (table.fixed[slot]) support::die(std::string(kProgram), "duplicate fixed descriptor");
        table.fixed[slot] = true;
        support::Descriptor value = support::descriptor(fields, 1, std::string(kProgram));
        if (key == "norm") table.norm = value;
        else if (key == "gate.weight") table.gate_weight = value;
        else table.gate_bias = value;
      } else if (key == "shared") {
        if (fields.size() != 6) support::die(std::string(kProgram), "shared field count");
        const std::size_t matrix = decimal(fields[1], "shared matrix");
        if (matrix < 1 || matrix > 3 || (fields[2] != "w" && fields[2] != "s"))
          support::die(std::string(kProgram), "invalid shared matrix or part");
        const std::size_t part = fields[2] == "w" ? 0 : 1;
        const std::size_t seen = (matrix - 1) * 2 + part;
        if (table.shared_seen[seen]) support::die(std::string(kProgram), "duplicate shared descriptor");
        table.shared_seen[seen] = true;
        (part == 0 ? table.shared_weight : table.shared_scale)[matrix - 1] =
            support::descriptor(fields, 3, std::string(kProgram));
      } else if (key == "expert") {
        if (fields.size() != 7 || !table.has_head)
          support::die(std::string(kProgram), "expert field count or ordering");
        const std::size_t id = decimal(fields[1], "expert id");
        const std::size_t matrix = decimal(fields[2], "expert matrix");
        if (id >= table.n || matrix < 1 || matrix > 3 ||
            (fields[3] != "w" && fields[3] != "s"))
          support::die(std::string(kProgram), "invalid expert descriptor");
        const std::size_t part = fields[3] == "w" ? 0 : 1;
        const std::size_t index = id * 6 + (matrix - 1) * 2 + part;
        if (table.expert_seen[index]) support::die(std::string(kProgram), "duplicate expert descriptor");
        table.expert_seen[index] = true;
        table.experts[index] = support::descriptor(fields, 4, std::string(kProgram));
      } else {
        support::die(std::string(kProgram), "unknown request line");
      }
    }
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  if (!table.has_head || !table.has_residual || !table.has_pre)
    support::die(std::string(kProgram), "missing head or input");
  if (table.residual.size() != core::kMhcCopies * table.d ||
      table.pre.size() != core::kMhcCopies)
    support::die(std::string(kProgram), "input lengths do not match H and D");
  if (!std::all_of(table.fixed.begin(), table.fixed.end(), [](bool value) { return value; }) ||
      !std::all_of(table.shared_seen.begin(), table.shared_seen.end(), [](bool value) { return value; }) ||
      !std::all_of(table.expert_seen.begin(), table.expert_seen.end(), [](bool value) { return value; }))
    support::die(std::string(kProgram), "incomplete tensor table");
  return table;
}

std::vector<std::uint32_t> fp32_parameter(const std::vector<support::MappedFile>& files,
                                          const TypedDescriptor& descriptor,
                                          const std::string& name) {
  if (descriptor.dtype == DType::f32)
    return support::copy<std::uint32_t>(files, descriptor.value, name);
  if (descriptor.dtype == DType::bf16) {
    const auto source = support::copy<std::uint16_t>(files, descriptor.value, name);
    std::vector<std::uint32_t> result(source.size());
    std::transform(source.begin(), source.end(), result.begin(),
                   [](std::uint16_t value) { return static_cast<std::uint32_t>(value) << 16; });
    return result;
  }
  support::fail("map", name + ": missing dtype");
}

struct WorkspaceStorage {
  std::size_t n, d, h;
  std::vector<std::uint32_t> pre_collapsed;
  std::vector<std::uint32_t> norm_normalized, norm_weighted;
  std::vector<std::uint32_t> router_linear, router_temp, router_softplus, router_score,
      router_selection;
  std::vector<std::uint8_t> expert_input_codes, expert_input_scales;
  std::vector<std::uint16_t> expert_gate, expert_up, expert_hidden;
  std::vector<std::uint8_t> expert_hidden_codes, expert_hidden_scales;
  std::vector<std::uint16_t> expert_output;
  std::vector<std::uint32_t> accumulator;
  std::vector<std::uint8_t> shared_input_codes, shared_input_scales;
  std::vector<std::uint16_t> shared_gate, shared_up, shared_hidden;
  std::vector<std::uint8_t> shared_hidden_codes, shared_hidden_scales;
  std::vector<std::uint32_t> routed_bits, merged;
  std::vector<std::uint16_t> shared_output;
  std::vector<std::uint32_t> post_expanded, post_mixed, post_merged;
  std::vector<std::uint16_t> collapsed, normalized, moe;

  WorkspaceStorage(std::size_t n_value, std::size_t d_value, std::size_t h_value)
      : n(n_value), d(d_value), h(h_value), pre_collapsed(d), norm_normalized(d),
        norm_weighted(d), router_linear(n), router_temp(n), router_softplus(n), router_score(n),
        router_selection(n), expert_input_codes(d), expert_input_scales(d / kGroup), expert_gate(h),
        expert_up(h), expert_hidden(h), expert_hidden_codes(h), expert_hidden_scales(h / kGroup),
        expert_output(d), accumulator(d), shared_input_codes(d), shared_input_scales(d / kGroup),
        shared_gate(h), shared_up(h), shared_hidden(h), shared_hidden_codes(h),
        shared_hidden_scales(h / kGroup), routed_bits(d), merged(d), shared_output(d),
        post_expanded(core::kMhcCopies * d), post_mixed(core::kMhcCopies * d),
        post_merged(core::kMhcCopies * d), collapsed(d), normalized(d), moe(d) {}

  core::FfnWorkspace view() {
    const core::RouterWorkspace router{router_linear, router_temp, router_softplus, router_score,
                                      router_selection};
    const df::quant::ExpertWorkspace expert{expert_input_codes, expert_input_scales, expert_gate,
                                            expert_up, expert_hidden, expert_hidden_codes,
                                            expert_hidden_scales};
    const core::RoutedWorkspace routed{router, expert, expert_output, accumulator};
    const df::quant::SharedExpertWorkspace shared{shared_input_codes, shared_input_scales,
                                                  shared_gate, shared_up, shared_hidden,
                                                  shared_hidden_codes, shared_hidden_scales};
    return {core::HcPreWorkspace{pre_collapsed}, core::RmsNormWorkspace{norm_normalized,
                                                                       norm_weighted},
            core::FullMoEWorkspace{routed, shared, routed_bits, shared_output, merged},
            core::HcPostWorkspace{post_expanded, post_mixed, post_merged},
            collapsed, normalized, moe};
  }
};

template <class T>
void poison(std::vector<T>& values, T sentinel) {
  std::fill(values.begin(), values.end(), sentinel);
}

std::string run(const Table& table) {
  if (!table.trace) support::die(std::string(kProgram), "trace=1 is required");
  const auto files = support::map_all(table.paths);
  const std::size_t n = table.n, d = table.d, h = table.h;
  const auto fn = fp32_parameter(files, table.hc_fn, "hc.fn");
  const auto base = fp32_parameter(files, table.hc_base, "hc.base");
  const auto scale = fp32_parameter(files, table.hc_scale, "hc.scale");
  const auto norm = support::copy<std::uint16_t>(files, table.norm, "norm");
  const auto gate_weight = support::copy<std::uint16_t>(files, table.gate_weight, "gate.weight");
  const auto gate_bias = support::copy<std::uint32_t>(files, table.gate_bias, "gate.bias");

  std::vector<core::RoutedExpert> experts(n);
  for (std::size_t id = 0; id < n; ++id) {
    core::RoutedExpert expert;
    df::quant::ExpertMatrix* matrices[3] = {&expert.w1, &expert.w2, &expert.w3};
    const std::size_t dims[3][2] = {{h, d}, {d, h}, {h, d}};
    for (std::size_t matrix = 0; matrix < 3; ++matrix) {
      const std::string name = "expert " + std::to_string(id) + " w" + std::to_string(matrix + 1);
      matrices[matrix]->n = dims[matrix][0];
      matrices[matrix]->k = dims[matrix][1];
      matrices[matrix]->w_packed = support::span<std::uint8_t>(
          files, table.experts[id * 6 + matrix * 2], name);
      matrices[matrix]->scale_b = support::span<std::uint8_t>(
          files, table.experts[id * 6 + matrix * 2 + 1], name + ".scale");
    }
    experts[id] = expert;
  }
  std::array<df::quant::SharedExpertMatrix, 3> shared{};
  for (std::size_t matrix = 0; matrix < 3; ++matrix) {
    const std::string name = "shared w" + std::to_string(matrix + 1);
    shared[matrix].n = matrix == 1 ? d : h;
    shared[matrix].k = matrix == 1 ? h : d;
    shared[matrix].w_codes = support::span<std::uint8_t>(files, table.shared_weight[matrix], name);
    shared[matrix].scale_b = support::span<std::uint8_t>(files, table.shared_scale[matrix],
                                                        name + ".scale");
  }

  const core::FfnParams params{core::HcParams{d, fn, scale, base}, norm,
                               core::GateMatrix{n, d, gate_weight}, gate_bias, experts,
                               shared[0], shared[1], shared[2], false, std::nullopt};
  constexpr std::uint16_t sentinel16 = 0xDEADu;
  constexpr std::uint32_t sentinel32 = 0xDEADBEEFu;

  WorkspaceStorage ordinary_storage(n, d, h);
  std::vector<std::uint16_t> ordinary_out(core::kMhcCopies * d, sentinel16);
  poison(ordinary_storage.collapsed, sentinel16);
  poison(ordinary_storage.normalized, sentinel16);
  poison(ordinary_storage.moe, sentinel16);
  std::array<std::uint32_t, core::kMhcCopies> ordinary_next{};
  ordinary_next.fill(sentinel32);
  const support::Outcome ordinary = support::guarded([&] {
    ordinary_next = core::ffn(table.residual, table.pre, params, ordinary_storage.view(),
                              ordinary_out);
  }, std::string(kProgram));
  if (ordinary.kind != support::Outcome::ok)
    support::fail(support::kind_name(ordinary.kind), "ordinary ffn rejected: " + ordinary.message);

  WorkspaceStorage traced_storage(n, d, h);
  std::vector<std::uint16_t> traced_out(core::kMhcCopies * d, sentinel16);
  std::vector<std::uint32_t> traced_post(core::kMhcCopies, sentinel32);
  std::vector<std::uint32_t> traced_comb(core::kMhcCopies * core::kMhcCopies, sentinel32);
  std::vector<std::uint16_t> traced_collapsed(d, sentinel16), traced_normalized(d, sentinel16),
      traced_moe(d, sentinel16);
  const core::detail::FfnTrace trace{traced_post, traced_comb, traced_collapsed,
                                     traced_normalized, traced_moe};
  std::array<std::uint32_t, core::kMhcCopies> traced_next{};
  traced_next.fill(sentinel32);
  const support::Outcome observed = support::guarded([&] {
    traced_next = core::detail::trace_ffn(table.residual, table.pre, params,
                                          traced_storage.view(), traced_out, trace);
  }, std::string(kProgram));
  if (observed.kind != support::Outcome::ok)
    support::fail(support::kind_name(observed.kind), "trace ffn rejected: " + observed.message);

  std::string response = "ok";
  support::segment(response, "ordinary_out", std::span<const std::uint16_t>(ordinary_out), 2);
  support::segment(response, "ordinary_next_pre",
                   std::span<const std::uint32_t>(ordinary_next), 4);
  support::segment(response, "ordinary_collapsed",
                   std::span<const std::uint16_t>(ordinary_storage.collapsed), 2);
  support::segment(response, "ordinary_normalized",
                   std::span<const std::uint16_t>(ordinary_storage.normalized), 2);
  support::segment(response, "ordinary_moe",
                   std::span<const std::uint16_t>(ordinary_storage.moe), 2);
  support::segment(response, "trace_out", std::span<const std::uint16_t>(traced_out), 2);
  support::segment(response, "trace_next_pre", std::span<const std::uint32_t>(traced_next), 4);
  support::segment(response, "trace_post", std::span<const std::uint32_t>(traced_post), 4);
  support::segment(response, "trace_comb", std::span<const std::uint32_t>(traced_comb), 4);
  support::segment(response, "trace_collapsed", std::span<const std::uint16_t>(traced_collapsed), 2);
  support::segment(response, "trace_normalized", std::span<const std::uint16_t>(traced_normalized), 2);
  support::segment(response, "trace_moe", std::span<const std::uint16_t>(traced_moe), 2);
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
