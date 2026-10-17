// P0034 test-only executor: production full MoE over a file-backed real expert table.
//
// This is not a production protocol.  It maps each request file once, read-only, and
// binds one span per tensor from an explicit (file, absolute offset, length)
// descriptor, so the caller never inlines the payloads.  Every expert listed in the
// full N-row table is bound, so the production union preflight sees a complete real
// expert table; only the router-selected experts are consumed numerically.
//
//   head n=<N> k=<D> h=<H> trace=<0|1>
//   file <index> <absolute-path>
//   input <D hexadecimal BF16 tokens>
//   gate.weight <file> <offset> <length>
//   gate.bias <file> <offset> <length>
//   shared <m> <w|s> <file> <offset> <length>          m in 1..3
//   expert <id> <m> <w|s> <file> <offset> <length>     id in 0..N-1
//
// Matrix metadata is derived from the head: routed and shared w1/w3 are H-by-D, w2 is
// D-by-H.  Descriptor lengths are passed through unchanged, so a short or mismatched
// payload is rejected by the production preflight rather than by this executor; a
// descriptor that leaves its file is a mapping rejection.  The three production entries
// run on separate workspaces and share only the stable mapped reads: the public ordinary
// full MoE, the observed full MoE, and the observed routed branch that exposes the
// production expert order and per-slot partial sums.  Output is one `ok` response with
// every observed span, or `err kind=<...>`; malformed requests exit non-zero.

#include "df/core/full_moe.h"
#include "df/core/moe.h"
#include "full_moe_detail.h"
#include "moe_detail.h"

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace core = df::core;

constexpr std::size_t kGroup = 32;

[[noreturn]] void die(const std::string& message) {
  std::cerr << "full_moe_ckpt_exec: " << message << '\n';
  std::exit(2);
}

[[noreturn]] void fail(const std::string& kind, const std::string& detail) {
  std::cout << "err kind=" << kind << " detail=\"" << detail << "\"\n";
  std::exit(0);
}

std::vector<std::string_view> split(std::string_view text) {
  std::vector<std::string_view> fields;
  std::size_t start = 0;
  while (start < text.size()) {
    while (start < text.size() && (text[start] == ' ' || text[start] == '\t')) ++start;
    if (start >= text.size()) break;
    std::size_t end = start;
    while (end < text.size() && text[end] != ' ' && text[end] != '\t') ++end;
    fields.push_back(text.substr(start, end - start));
    start = end;
  }
  return fields;
}

std::uint64_t decimal(std::string_view text, const char* name) {
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 10);
  if (text.empty() || error != std::errc() || end != text.data() + text.size())
    die(std::string("malformed ") + name + " '" + std::string(text) + "'");
  return value;
}

std::uint64_t hex(std::string_view text) {
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
  if (text.empty() || error != std::errc() || end != text.data() + text.size())
    die("malformed token '" + std::string(text) + "'");
  return value;
}

std::size_t checked_product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right)
    die("executor extent overflow");
  return left * right;
}

// The real table has 384 experts; the bound keeps a hostile head from asking for an
// address-space-sized descriptor table before any payload is touched.
constexpr std::size_t kMaxExperts = 1u << 20;

struct Descriptor {
  std::size_t file = 0;
  std::size_t offset = 0;
  std::size_t length = 0;
};

struct Table {
  std::size_t n = 0;
  std::size_t k = 0;
  std::size_t h = 0;
  bool trace = false;
  std::vector<std::string> paths;
  Descriptor gate_weight, gate_bias;
  std::array<Descriptor, 3> shared_weight{}, shared_scale{};
  // Expert descriptors indexed [expert * 6 + (matrix * 2 + part)], part 0=weight 1=scale.
  std::vector<Descriptor> experts;
  std::vector<std::uint16_t> input;
  bool has_head = false, has_input = false, has_gate_weight = false, has_gate_bias = false;
};

Descriptor parse_descriptor(const std::vector<std::string_view>& fields, std::size_t first) {
  if (fields.size() != first + 3) die("tensor descriptor has the wrong field count");
  Descriptor descriptor;
  descriptor.file = decimal(fields[first], "file index");
  descriptor.offset = decimal(fields[first + 1], "offset");
  descriptor.length = decimal(fields[first + 2], "length");
  return descriptor;
}

Table parse(std::string_view text) {
  Table table;
  std::size_t start = 0;
  while (start <= text.size()) {
    const std::size_t end = text.find('\n', start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    std::string_view line = text.substr(start, stop - start);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    const auto fields = split(line);
    if (!fields.empty() && fields[0][0] != '#') {
      const std::string_view key = fields[0];
      if (key == "head") {
        if (table.has_head) die("duplicate head");
        for (std::size_t i = 1; i < fields.size(); ++i) {
          const std::string_view field = fields[i];
          const std::size_t eq = field.find('=');
          if (eq == std::string_view::npos) die("malformed head field");
          const std::string_view name = field.substr(0, eq), value = field.substr(eq + 1);
          if (name == "n") table.n = decimal(value, "n");
          else if (name == "k") table.k = decimal(value, "k");
          else if (name == "h") table.h = decimal(value, "h");
          else if (name == "trace") table.trace = decimal(value, "trace") != 0;
          else die("unknown head field '" + std::string(name) + "'");
        }
        table.has_head = true;
        if (table.n == 0 || table.k == 0 || table.h == 0 || table.n > kMaxExperts ||
            table.k % kGroup != 0 || table.h % kGroup != 0)
          die("head dimensions must be positive with K and H divisible by 32");
      } else if (key == "file") {
        if (fields.size() != 3) die("file has the wrong field count");
        const std::size_t index = decimal(fields[1], "file index");
        if (index != table.paths.size()) die("file indices must be contiguous from zero");
        table.paths.emplace_back(fields[2]);
      } else if (key == "input") {
        if (table.has_input) die("duplicate input");
        for (std::size_t i = 1; i < fields.size(); ++i)
          table.input.push_back(static_cast<std::uint16_t>(hex(fields[i])));
        table.has_input = true;
      } else if (key == "gate.weight") {
        if (table.has_gate_weight) die("duplicate gate.weight");
        table.gate_weight = parse_descriptor(fields, 1);
        table.has_gate_weight = true;
      } else if (key == "gate.bias") {
        if (table.has_gate_bias) die("duplicate gate.bias");
        table.gate_bias = parse_descriptor(fields, 1);
        table.has_gate_bias = true;
      } else if (key == "shared") {
        if (fields.size() != 6) die("shared has the wrong field count");
        const std::size_t m = decimal(fields[1], "shared matrix");
        if (m < 1 || m > 3) die("shared matrix must be 1..3");
        const std::string_view part = fields[2];
        const Descriptor descriptor = parse_descriptor(fields, 3);
        if (part == "w") table.shared_weight[m - 1] = descriptor;
        else if (part == "s") table.shared_scale[m - 1] = descriptor;
        else die("shared part must be w or s");
      } else if (key == "expert") {
        if (fields.size() != 7) die("expert has the wrong field count");
        const std::size_t id = decimal(fields[1], "expert id");
        const std::size_t m = decimal(fields[2], "expert matrix");
        const std::string_view part = fields[3];
        const Descriptor descriptor = parse_descriptor(fields, 4);
        if (m < 1 || m > 3) die("expert matrix must be 1..3");
        if (part != "w" && part != "s") die("expert part must be w or s");
        if (!table.has_head || id >= table.n) die("expert id out of range");
        if (table.experts.empty()) table.experts.resize(checked_product(table.n, 6));
        table.experts[checked_product(id, 6) + (m - 1) * 2 + (part == "w" ? 0 : 1)] = descriptor;
      } else {
        die("unknown line '" + std::string(key) + "'");
      }
    }
    if (end == std::string_view::npos) break;
    start = end + 1;
  }
  if (!table.has_head) die("missing head");
  if (!table.has_input) die("missing input");
  if (table.input.size() != table.k) die("input length must equal K");
  if (!table.has_gate_weight || !table.has_gate_bias) die("missing gate weight or bias");
  if (table.experts.size() != table.n * 6) die("every expert must supply six tensors");
  for (std::size_t m = 0; m < 3; ++m) {
    if (table.shared_weight[m].length == 0 || table.shared_scale[m].length == 0)
      die("shared expert must supply weight and scale for w1/w2/w3");
  }
  return table;
}

struct MappedFile {
  void* base = MAP_FAILED;
  std::size_t size = 0;
  int fd = -1;

  MappedFile() = default;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile() {
    if (base != MAP_FAILED) ::munmap(base, size == 0 ? 1 : size);
    if (fd >= 0) ::close(fd);
  }
};

std::vector<MappedFile> map_all(const std::vector<std::string>& paths) {
  std::vector<MappedFile> files(paths.size());
  for (std::size_t i = 0; i < paths.size(); ++i) {
    MappedFile& file = files[i];
    file.fd = ::open(paths[i].c_str(), O_RDONLY);
    if (file.fd < 0) fail("io", "cannot open " + paths[i]);
    struct stat info {};
    if (::fstat(file.fd, &info) != 0) fail("io", "cannot stat " + paths[i]);
    if (info.st_size <= 0) fail("map", "empty file " + paths[i]);
    file.size = static_cast<std::size_t>(info.st_size);
    file.base = ::mmap(nullptr, file.size, PROT_READ, MAP_PRIVATE, file.fd, 0);
    if (file.base == MAP_FAILED) fail("io", "cannot mmap " + paths[i]);
  }
  return files;
}

template <class T>
std::span<const T> as_span(const std::vector<MappedFile>& files, const Descriptor& descriptor,
                           const std::string& what) {
  if (descriptor.file >= files.size()) fail("map", what + ": file index out of range");
  const MappedFile& file = files[descriptor.file];
  if (descriptor.offset > file.size || descriptor.length > file.size - descriptor.offset)
    fail("map", what + ": descriptor leaves its file");
  if (descriptor.length % sizeof(T) != 0) fail("map", what + ": length is not element aligned");
  const auto* pointer = static_cast<const std::byte*>(file.base) + descriptor.offset;
  return {reinterpret_cast<const T*>(pointer), descriptor.length / sizeof(T)};
}

// Tensor file offsets are not guaranteed to satisfy the element alignment of the typed
// gate weights and bias, so those two are copied into aligned storage; the expert and
// shared payloads stay zero-copy byte spans.
template <class T>
std::vector<T> copy_elements(const std::vector<MappedFile>& files, const Descriptor& descriptor,
                             const std::string& what) {
  if (descriptor.file >= files.size()) fail("map", what + ": file index out of range");
  const MappedFile& file = files[descriptor.file];
  if (descriptor.offset > file.size || descriptor.length > file.size - descriptor.offset)
    fail("map", what + ": descriptor leaves its file");
  if (descriptor.length % sizeof(T) != 0) fail("map", what + ": length is not element aligned");
  std::vector<T> values(descriptor.length / sizeof(T));
  if (descriptor.length != 0)
    std::memcpy(values.data(), static_cast<const std::byte*>(file.base) + descriptor.offset,
                descriptor.length);
  return values;
}

void append_hex(std::string& output, std::uint32_t value, std::size_t width) {
  char buffer[9];
  std::snprintf(buffer, sizeof buffer, width == 1 ? "%02x" : width == 2 ? "%04x" : "%08x",
                static_cast<unsigned>(value));
  if (output.back() != '=') output += ' ';
  output += buffer;
}

template <class T>
void segment(std::string& output, std::string_view name, std::span<const T> values, std::size_t width) {
  output += " ; ";
  output += name;
  output += '=';
  for (const T value : values) append_hex(output, static_cast<std::uint32_t>(value), width);
}

// One production call, classified so the caller can separate a preflight rejection
// from a mapping or protocol fault.  The MXCSR guard matches the existing executors.
struct Outcome {
  enum Kind { ok, invalid, overflow, runtime } kind = ok;
  std::string message;
};

template <class Function>
Outcome guarded(Function function) {
  const unsigned before = _mm_getcsr();
  Outcome result;
  try {
    function();
  } catch (const std::overflow_error& error) {
    result.kind = Outcome::overflow;
    result.message = error.what();
  } catch (const std::invalid_argument& error) {
    result.kind = Outcome::invalid;
    result.message = error.what();
  } catch (const std::runtime_error& error) {
    result.kind = Outcome::runtime;
    result.message = error.what();
  }
  if (_mm_getcsr() != before) die("production call changed MXCSR");
  return result;
}

const char* kind_name(Outcome::Kind kind) {
  return kind == Outcome::invalid ? "invalid_argument" :
         kind == Outcome::overflow ? "overflow_error" : "runtime_error";
}

std::string run(const Table& table) {
  const std::vector<MappedFile> files = map_all(table.paths);
  const std::size_t n = table.n, d = table.k, h = table.h;
  const std::size_t input_groups = d / kGroup, hidden_groups = h / kGroup;

  const std::vector<std::uint16_t> gate_weight =
      copy_elements<std::uint16_t>(files, table.gate_weight, "gate.weight");
  const std::vector<std::uint32_t> gate_bias_values =
      copy_elements<std::uint32_t>(files, table.gate_bias, "gate.bias");
  const core::GateMatrix gate{n, d, gate_weight};
  const std::span<const std::uint32_t> bias(gate_bias_values);
  const std::span<const std::uint16_t> input(table.input.data(), table.input.size());

  std::vector<core::RoutedExpert> experts(n);
  for (std::size_t id = 0; id < n; ++id) {
    core::RoutedExpert expert;
    df::quant::ExpertMatrix* matrices[3] = {&expert.w1, &expert.w2, &expert.w3};
    const std::size_t dims[3][2] = {{h, d}, {d, h}, {h, d}};
    for (std::size_t m = 0; m < 3; ++m) {
      const std::string name = "expert " + std::to_string(id) + " w" + std::to_string(m + 1);
      matrices[m]->n = dims[m][0];
      matrices[m]->k = dims[m][1];
      matrices[m]->w_packed =
          as_span<std::uint8_t>(files, table.experts[id * 6 + m * 2], name);
      matrices[m]->scale_b =
          as_span<std::uint8_t>(files, table.experts[id * 6 + m * 2 + 1], name + ".scale");
    }
    experts[id] = expert;
  }

  std::array<df::quant::SharedExpertMatrix, 3> shared{};
  for (std::size_t m = 0; m < 3; ++m) {
    const std::string name = "shared w" + std::to_string(m + 1);
    shared[m].n = m == 1 ? d : h;
    shared[m].k = m == 1 ? h : d;
    shared[m].w_codes = as_span<std::uint8_t>(files, table.shared_weight[m], name);
    shared[m].scale_b = as_span<std::uint8_t>(files, table.shared_scale[m], name + ".scale");
  }

  // The ordinary and observed entries get disjoint workspaces; nothing written by one call
  // is visible to the other, so residual state cannot stand in for a missing write.
  std::vector<std::uint32_t> router_linear(n), router_temp(n), router_softplus(n), router_score(n),
      router_selection(n);
  std::vector<std::uint8_t> expert_input_codes(d), expert_input_scales(input_groups);
  std::vector<std::uint16_t> expert_gate(h), expert_up(h), expert_hidden(h);
  std::vector<std::uint8_t> expert_hidden_codes(h), expert_hidden_scales(hidden_groups);
  std::vector<std::uint16_t> expert_output(d);
  std::vector<std::uint32_t> accumulator(d);
  std::vector<std::uint8_t> shared_input_codes(d), shared_input_scales(input_groups);
  std::vector<std::uint16_t> shared_gate(h), shared_up(h), shared_hidden(h);
  std::vector<std::uint8_t> shared_hidden_codes(h), shared_hidden_scales(hidden_groups);
  std::vector<std::uint32_t> routed_bits(d), merged(d);
  std::vector<std::uint16_t> shared_output(d), out(d);

  const core::RouterWorkspace router_work{router_linear, router_temp, router_softplus, router_score,
                                          router_selection};
  const df::quant::ExpertWorkspace expert_work{expert_input_codes, expert_input_scales,
                                               expert_gate, expert_up, expert_hidden,
                                               expert_hidden_codes, expert_hidden_scales};
  const core::RoutedWorkspace routed_work{router_work, expert_work, expert_output, accumulator};
  const df::quant::SharedExpertWorkspace shared_work{
      shared_input_codes, shared_input_scales, shared_gate, shared_up, shared_hidden,
      shared_hidden_codes, shared_hidden_scales};
  const core::FullMoEWorkspace work{routed_work, shared_work, routed_bits, shared_output, merged};

  // Distinct sentinels make a missing write observable: each entry must overwrite its outputs.
  constexpr std::uint16_t kSentinel16 = 0xDEADu;
  constexpr std::uint32_t kSentinel32 = 0xDEADBEEFu;
  const auto poison = [](auto& span, auto value) { std::fill(span.begin(), span.end(), value); };
  poison(routed_bits, kSentinel32);
  poison(shared_output, kSentinel16);
  poison(merged, kSentinel32);
  poison(out, kSentinel16);

  const Outcome ordinary = guarded([&] {
    core::full_moe(input, gate, bias, experts, shared[0], shared[1], shared[2], work, out, false,
                   std::nullopt);
  });
  if (ordinary.kind != Outcome::ok)
    fail(kind_name(ordinary.kind), "ordinary full_moe rejected the request: " + ordinary.message);
  const std::vector<std::uint32_t> ordinary_routed = routed_bits;
  const std::vector<std::uint16_t> ordinary_shared = shared_output;
  const std::vector<std::uint32_t> ordinary_merged = merged;
  const std::vector<std::uint16_t> ordinary_out = out;

  std::vector<std::uint32_t> observed_linear(n), observed_temp(n), observed_softplus(n),
      observed_score(n), observed_selection(n);
  std::vector<std::uint8_t> observed_expert_input_codes(d), observed_expert_input_scales(input_groups);
  std::vector<std::uint16_t> observed_expert_gate(h), observed_expert_up(h),
      observed_expert_hidden(h);
  std::vector<std::uint8_t> observed_expert_hidden_codes(h),
      observed_expert_hidden_scales(hidden_groups);
  std::vector<std::uint16_t> observed_expert_output(d);
  std::vector<std::uint32_t> observed_accumulator(d);
  std::vector<std::uint8_t> observed_shared_input_codes(d),
      observed_shared_input_scales(input_groups);
  std::vector<std::uint16_t> observed_shared_gate(h), observed_shared_up(h), observed_shared_hidden(h);
  std::vector<std::uint8_t> observed_shared_hidden_codes(h),
      observed_shared_hidden_scales(hidden_groups);
  std::vector<std::uint32_t> observed_routed_bits(d), observed_merged(d);
  std::vector<std::uint16_t> observed_shared_output(d);
  std::vector<std::uint32_t> trace_routed(d), trace_merged(d);
  std::vector<std::uint16_t> trace_shared(d), trace_out(d);

  const core::RouterWorkspace observed_router{observed_linear, observed_temp, observed_softplus,
                                              observed_score, observed_selection};
  const df::quant::ExpertWorkspace observed_expert{
      observed_expert_input_codes, observed_expert_input_scales, observed_expert_gate,
      observed_expert_up, observed_expert_hidden, observed_expert_hidden_codes,
      observed_expert_hidden_scales};
  const core::RoutedWorkspace observed_routed_work{observed_router, observed_expert,
                                                   observed_expert_output, observed_accumulator};
  const df::quant::SharedExpertWorkspace observed_shared_work{
      observed_shared_input_codes, observed_shared_input_scales, observed_shared_gate,
      observed_shared_up, observed_shared_hidden, observed_shared_hidden_codes,
      observed_shared_hidden_scales};
  const core::FullMoEWorkspace observed_work{observed_routed_work, observed_shared_work,
                                             observed_routed_bits, observed_shared_output,
                                             observed_merged};
  core::detail::FullMoETrace trace{};
  trace.routed_bits = trace_routed;
  trace.shared_bf16 = trace_shared;
  trace.merged_bits = trace_merged;
  poison(trace_routed, kSentinel32);
  poison(trace_shared, kSentinel16);
  poison(trace_merged, kSentinel32);
  poison(trace_out, kSentinel16);
  poison(observed_routed_bits, kSentinel32);
  poison(observed_shared_output, kSentinel16);
  poison(observed_merged, kSentinel32);
  const Outcome observed = guarded([&] {
    core::detail::trace_full_moe(input, gate, bias, experts, shared[0], shared[1], shared[2],
                                 observed_work, trace_out, trace, false, std::nullopt);
  });
  if (observed.kind != Outcome::ok)
    fail(kind_name(observed.kind), "observed full_moe rejected the request: " + observed.message);

  // The observed routed branch exposes the production expert order and per-slot sums.
  std::vector<std::uint32_t> routed_partial_sums(static_cast<std::size_t>(core::kRouterTopK) * d);
  std::vector<std::uint32_t> routed_trace_work(static_cast<std::size_t>(core::kRouterTopK) * d);
  std::vector<std::uint32_t> probe_linear(n), probe_temp(n), probe_softplus(n), probe_score(n),
      probe_selection(n);
  std::vector<std::uint8_t> probe_input_codes(d), probe_input_scales(input_groups);
  std::vector<std::uint16_t> probe_gate(h), probe_up(h), probe_hidden(h);
  std::vector<std::uint8_t> probe_hidden_codes(h), probe_hidden_scales(hidden_groups);
  std::vector<std::uint16_t> probe_expert_output(d);
  std::vector<std::uint32_t> probe_accumulator(d), routed_out(d);
  const core::RouterWorkspace probe_router{probe_linear, probe_temp, probe_softplus, probe_score,
                                           probe_selection};
  const df::quant::ExpertWorkspace probe_expert{
      probe_input_codes, probe_input_scales, probe_gate, probe_up, probe_hidden,
      probe_hidden_codes, probe_hidden_scales};
  const core::RoutedWorkspace probe_work{probe_router, probe_expert, probe_expert_output,
                                         probe_accumulator};
  core::detail::RoutedTrace routed_trace{};
  routed_trace.partial_sums_bits = routed_partial_sums;
  const Outcome routed_observed = guarded([&] {
    core::detail::trace_routed(input, gate, bias, experts, probe_work, routed_out, routed_trace,
                               routed_trace_work, false, std::nullopt);
  });
  if (routed_observed.kind != Outcome::ok)
    fail(kind_name(routed_observed.kind), "observed routed branch rejected the request: " + routed_observed.message);

  std::array<std::uint32_t, core::kRouterTopK> indices{};
  for (std::size_t i = 0; i < indices.size(); ++i)
    indices[i] = static_cast<std::uint32_t>(routed_trace.expert_indices[i]);
  std::array<std::uint32_t, core::kRouterTopK> route_order{};
  for (std::size_t i = 0; i < route_order.size(); ++i)
    route_order[i] = static_cast<std::uint32_t>(routed_trace.route.indices[i]);

  std::string response = "ok";
  segment(response, "routed_bits", std::span<const std::uint32_t>(ordinary_routed), 4);
  segment(response, "shared_output", std::span<const std::uint16_t>(ordinary_shared), 2);
  segment(response, "merged", std::span<const std::uint32_t>(ordinary_merged), 4);
  segment(response, "out", std::span<const std::uint16_t>(ordinary_out), 2);
  segment(response, "trace_routed", std::span<const std::uint32_t>(trace_routed), 4);
  segment(response, "trace_shared", std::span<const std::uint16_t>(trace_shared), 2);
  segment(response, "trace_merged", std::span<const std::uint32_t>(trace_merged), 4);
  segment(response, "trace_out", std::span<const std::uint16_t>(trace_out), 2);
  segment(response, "route_indices", std::span<const std::uint32_t>(indices), 4);
  segment(response, "route_order", std::span<const std::uint32_t>(route_order), 4);
  segment(response, "route_weights",
          std::span<const std::uint32_t>(routed_trace.route.weights_bits), 4);
  // Router stage spans come straight from the observed full-MoE call's own workspace.
  segment(response, "router_linear", std::span<const std::uint32_t>(observed_linear), 4);
  segment(response, "router_temp", std::span<const std::uint32_t>(observed_temp), 4);
  segment(response, "router_softplus", std::span<const std::uint32_t>(observed_softplus), 4);
  segment(response, "router_score", std::span<const std::uint32_t>(observed_score), 4);
  segment(response, "router_selection", std::span<const std::uint32_t>(observed_selection), 4);
  segment(response, "routed_out", std::span<const std::uint32_t>(routed_out), 4);
  segment(response, "partial_sums", std::span<const std::uint32_t>(routed_partial_sums), 4);
  return response;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  const std::string input((std::istreambuf_iterator<char>(std::cin)),
                          std::istreambuf_iterator<char>());
  std::string response;
  try {
    response = run(parse(input));
  } catch (const std::exception& error) {
    die(std::string("unexpected failure: ") + error.what());
  }
  std::cout << response << '\n';
  return std::cout ? 0 : 2;
}
