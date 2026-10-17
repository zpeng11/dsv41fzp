// P0032 test executor for the production single-token full-MoE scalar.
//
// This is not a production protocol.  It drives the public entry and the private
// same-core observation entry with test-owned storage, reports the declared
// observation spans and workspace outputs, and reports which caller storage
// changed.  Every read-only material byte and every descriptor comes from the
// request payload; capacities and options come from the head fields.
//
//   op field=value ... : section ; section ; ...
//
// Head numbers are decimal, payload tokens hexadecimal.  For `full_moe` the
// sections are the four common ones (input, gate weights, bias, vision bias),
// then per routed expert (descriptor, packed, scales) three times, then the same
// three descriptors and payload pairs for the shared expert.
//
// `overlap=name,name in_offset=<bytes> out_offset=<bytes>` rebinds two named
// spans onto one backing buffer at the requested byte offsets.  Widths may
// differ, so cross-branch, cross-width, read-only-sharing, exact-adjacency and
// prefix/tail storage cases all run through one request shape.

#include "df/core/full_moe.h"
#include "full_moe_detail.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>
#include <xmmintrin.h>

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>
#endif

namespace {

namespace core = df::core;

constexpr std::uint8_t kFill8 = 0xA5u;
constexpr std::uint16_t kFill16 = 0xA5A5u;
constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;
constexpr std::size_t kGroup = 32;
constexpr unsigned kStatusMask = 0x3Fu;

[[noreturn]] void die(const std::string& message) {
  std::cerr << "full_moe_exec: " << message << '\n';
  std::exit(2);
}

std::string_view trim(std::string_view text) {
  while (!text.empty() && text.front() == ' ') text.remove_prefix(1);
  while (!text.empty() && text.back() == ' ') text.remove_suffix(1);
  return text;
}

std::vector<std::string_view> split(std::string_view text, char separator,
                                    bool keep_empty = false) {
  std::vector<std::string_view> result;
  std::size_t start = 0;
  while (true) {
    const std::size_t end = text.find(separator, start);
    const std::size_t stop = end == std::string_view::npos ? text.size() : end;
    const auto item = trim(text.substr(start, stop - start));
    if (keep_empty || !item.empty()) result.push_back(item);
    if (end == std::string_view::npos) return result;
    start = end + 1;
  }
}

std::uint64_t number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() || end != text.data() + text.size()) {
    die("malformed number '" + std::string(text) + "'");
  }
  return value;
}

std::vector<std::uint64_t> tokens(std::string_view text) {
  std::vector<std::uint64_t> result;
  for (const auto item : split(text, ' ')) result.push_back(number(item, 16));
  return result;
}

template <class T>
T narrow(std::uint64_t value) {
  if (value > std::numeric_limits<std::make_unsigned_t<T>>::max()) die("token exceeds width");
  return static_cast<T>(value);
}

template <class T>
std::vector<T> narrow_all(const std::vector<std::uint64_t>& section) {
  std::vector<T> result(section.size());
  for (std::size_t i = 0; i < section.size(); ++i) result[i] = narrow<T>(section[i]);
  return result;
}

std::size_t checked_add(std::size_t left, std::size_t right) {
  if (left > std::numeric_limits<std::size_t>::max() - right) die("executor extent overflow");
  return left + right;
}

std::size_t checked_product(std::size_t left, std::size_t right) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right)
    die("executor extent overflow");
  return left * right;
}

template <std::size_t N>
std::array<std::size_t, N> parse_counts(std::string_view text, std::string_view name) {
  const auto values = split(text, ',');
  if (values.size() != N) die(std::string(name) + " needs " + std::to_string(N) + " counts");
  std::array<std::size_t, N> result{};
  for (std::size_t i = 0; i < result.size(); ++i) result[i] = number(values[i], 10);
  return result;
}

struct Request {
  std::string op;
  std::size_t n = 0, k = 0, h = 0;
  bool has_n = false, has_k = false, has_h = false;
  bool image = false, has_image = false;
  bool vl_present = false, has_vl_present = false;
  bool trace = false, has_trace = false;
  bool poison = false;
  std::size_t routed_bits_cap = 0, shared_out_cap = 0, merged_cap = 0;
  std::size_t out_cap = 0, expert_out_cap = 0, accumulator_cap = 0;
  std::size_t trace_routed_cap = 0, trace_shared_cap = 0, trace_merged_cap = 0;
  bool has_routed_bits_cap = false, has_shared_out_cap = false, has_merged_cap = false;
  bool has_out_cap = false, has_expert_out_cap = false, has_accumulator_cap = false;
  bool has_trace_routed_cap = false, has_trace_shared_cap = false, has_trace_merged_cap = false;
  std::array<std::size_t, 5> router_caps{};
  std::array<std::size_t, 7> expert_caps{}, shared_caps{};
  bool has_router_caps = false, has_expert_caps = false, has_shared_caps = false;
  bool has_overlap = false;
  std::string bind_first, bind_second;
  std::size_t in_offset = 0, out_offset = 0;
  bool has_in_offset = false, has_out_offset = false;
  std::size_t read_size = 0, write_size = 0, read_offset = 0;
  bool has_read_size = false, has_write_size = false, has_read_offset = false;
  std::vector<std::vector<std::uint64_t>> sections;
};

Request parse(std::string_view line) {
  const std::size_t colon = line.find(':');
  if (colon == std::string_view::npos) die("request lacks ':'");
  const auto head = split(line.substr(0, colon), ' ');
  if (head.empty()) die("request lacks op");
  Request request;
  request.op = std::string(head.front());
  const auto assign_bool = [&](std::string_view value, bool& target, bool& present) {
    if (present || (value != "0" && value != "1")) die("invalid or duplicate boolean field");
    target = value == "1";
    present = true;
  };
  const auto assign_count = [&](std::string_view field, std::size_t offset, std::size_t& target,
                                bool& present, std::string_view name) {
    if (present) die("duplicate " + std::string(name));
    target = number(field.substr(offset), 10);
    present = true;
  };
  for (std::size_t i = 1; i < head.size(); ++i) {
    const auto field = head[i];
    if (field.starts_with("n=")) assign_count(field, 2, request.n, request.has_n, "n");
    else if (field.starts_with("h=")) assign_count(field, 2, request.h, request.has_h, "h");
    else if (field.starts_with("k=")) assign_count(field, 2, request.k, request.has_k, "k");
    else if (field.starts_with("routed_bits_cap="))
      assign_count(field, 16, request.routed_bits_cap, request.has_routed_bits_cap,
                   "routed_bits_cap");
    else if (field.starts_with("shared_out_cap="))
      assign_count(field, 15, request.shared_out_cap, request.has_shared_out_cap,
                   "shared_out_cap");
    else if (field.starts_with("merged_cap="))
      assign_count(field, 11, request.merged_cap, request.has_merged_cap, "merged_cap");
    else if (field.starts_with("trace_routed_cap="))
      assign_count(field, 17, request.trace_routed_cap, request.has_trace_routed_cap,
                   "trace_routed_cap");
    else if (field.starts_with("trace_shared_cap="))
      assign_count(field, 17, request.trace_shared_cap, request.has_trace_shared_cap,
                   "trace_shared_cap");
    else if (field.starts_with("trace_merged_cap="))
      assign_count(field, 17, request.trace_merged_cap, request.has_trace_merged_cap,
                   "trace_merged_cap");
    else if (field.starts_with("out_cap="))
      assign_count(field, 8, request.out_cap, request.has_out_cap, "out_cap");
    else if (field.starts_with("expert_out_cap="))
      assign_count(field, 15, request.expert_out_cap, request.has_expert_out_cap,
                   "expert_out_cap");
    else if (field.starts_with("accumulator_cap="))
      assign_count(field, 16, request.accumulator_cap, request.has_accumulator_cap,
                   "accumulator_cap");
    else if (field.starts_with("router_caps=")) {
      if (request.has_router_caps) die("duplicate router_caps");
      request.router_caps = parse_counts<5>(field.substr(12), "router_caps");
      request.has_router_caps = true;
    } else if (field.starts_with("expert_caps=")) {
      if (request.has_expert_caps) die("duplicate expert_caps");
      request.expert_caps = parse_counts<7>(field.substr(12), "expert_caps");
      request.has_expert_caps = true;
    } else if (field.starts_with("shared_caps=")) {
      if (request.has_shared_caps) die("duplicate shared_caps");
      request.shared_caps = parse_counts<7>(field.substr(12), "shared_caps");
      request.has_shared_caps = true;
    } else if (field.starts_with("image=")) {
      assign_bool(field.substr(6), request.image, request.has_image);
    } else if (field.starts_with("vl_present=")) {
      assign_bool(field.substr(11), request.vl_present, request.has_vl_present);
    } else if (field.starts_with("trace=")) {
      assign_bool(field.substr(6), request.trace, request.has_trace);
    } else if (field.starts_with("overlap=")) {
      if (request.has_overlap) die("duplicate overlap");
      const auto pair = split(field.substr(8), ',', true);
      if (pair.size() != 2 || pair[0].empty() || pair[1].empty() || pair[0] == pair[1])
        die("overlap needs two distinct names");
      request.bind_first = std::string(pair[0]);
      request.bind_second = std::string(pair[1]);
      request.has_overlap = true;
    } else if (field.starts_with("in_offset=")) {
      assign_count(field, 10, request.in_offset, request.has_in_offset, "in_offset");
    } else if (field.starts_with("out_offset=")) {
      assign_count(field, 11, request.out_offset, request.has_out_offset, "out_offset");
    } else if (field.starts_with("read_size=")) {
      assign_count(field, 10, request.read_size, request.has_read_size, "read_size");
    } else if (field.starts_with("write_size=")) {
      assign_count(field, 11, request.write_size, request.has_write_size, "write_size");
    } else if (field.starts_with("read_offset=")) {
      assign_count(field, 12, request.read_offset, request.has_read_offset, "read_offset");
    } else if (field == "poison") {
      if (request.poison) die("duplicate poison");
      request.poison = true;
    } else {
      die("unknown field '" + std::string(field) + "'");
    }
  }
  for (const auto section : split(line.substr(colon + 1), ';', true)) {
    request.sections.push_back(tokens(section));
  }
  return request;
}

void append_hex(std::string& output, std::uint32_t value, std::size_t width) {
  char buffer[9];
  std::snprintf(buffer, sizeof buffer, width == 4 ? "%08x" : width == 2 ? "%04x" : "%02x",
                static_cast<unsigned>(value));
  if (output.back() != '=') output += ' ';
  output += buffer;
}

template <class Range>
void segment(std::string& output, std::string_view name, const Range& values, std::size_t width) {
  output += " ; ";
  output += name;
  output += '=';
  for (const auto value : values) append_hex(output, static_cast<std::uint32_t>(value), width);
}

void scalar(std::string& output, std::string_view name, std::uint32_t value) {
  const std::array values{value};
  segment(output, name, values, 4);
}

struct Outcome {
  enum Kind { ok, invalid, overflow, runtime } kind = ok;
};

template <class Function>
Outcome guarded(Function function) {
  const unsigned before = _mm_getcsr();
  Outcome result;
  try {
    function();
  } catch (const std::overflow_error&) {
    result.kind = Outcome::overflow;
  } catch (const std::invalid_argument&) {
    result.kind = Outcome::invalid;
  } catch (const std::runtime_error&) {
    result.kind = Outcome::runtime;
  }
  if (_mm_getcsr() != before) die("production call changed MXCSR");
  return result;
}

void poison_bytes(const void* pointer, std::size_t bytes, bool poison) {
#if defined(__SANITIZE_ADDRESS__)
  if (bytes == 0) return;
  if (poison) ASAN_POISON_MEMORY_REGION(pointer, bytes);
  else ASAN_UNPOISON_MEMORY_REGION(pointer, bytes);
#else
  (void)pointer; (void)bytes; (void)poison;
#endif
}

enum class Role { read_only, work, observation, out };

// One caller object.  Two slots may share one backing buffer when the request
// declares an overlap, so bytes are always compared through the slot's own view.
struct Slot {
  std::string name;
  std::size_t width = 0;
  std::size_t count = 0;
  std::size_t used = 0;
  Role role = Role::read_only;
  std::shared_ptr<std::vector<std::byte>> store;
  std::size_t offset = 0;
  std::vector<std::byte> before;

  std::byte* data() { return store->data() + offset; }
  const std::byte* data() const { return store->data() + offset; }
  std::size_t size_bytes() const { return checked_product(count, width); }
  std::size_t used_bytes() const { return checked_product(std::min(used, count), width); }

  template <class T>
  std::span<T> view() {
    return {reinterpret_cast<T*>(data()), count};
  }

  template <class T>
  std::span<const T> const_view() const {
    return {reinterpret_cast<const T*>(data()), count};
  }
};

struct Change {
  bool prefix = false;
  bool tail = false;
};

Change compare(const Slot& entry, const std::vector<Slot>& all) {
  Change change;
  const std::size_t prefix = entry.used_bytes();
  const std::size_t total = entry.size_bytes();
  change.prefix = prefix != 0 && std::memcmp(entry.before.data(), entry.data(), prefix) != 0;
  // Bytes outside this slot's effective prefix are guard bytes. A workspace slot's
  // non-effective tail may legitimately be covered by another declared write prefix
  // (its own span is not a write range there), so it is exempt exactly when some other
  // writable span's effective prefix reaches it. A formal output or observation tail is
  // never exempt: those spans commit only their prefix and nothing may change past it.
  const auto covered = [&](std::size_t index) {
    if (entry.role != Role::work) return false;
    for (const Slot& other : all) {
      if (other.store != entry.store || other.role == Role::read_only) continue;
      const std::size_t begin = other.offset;
      const std::size_t end = begin + other.used_bytes();
      const std::size_t target = entry.offset + index;
      if (target >= begin && target < end) return true;
    }
    return false;
  };
  for (std::size_t index = prefix; index < total; ++index) {
    if (!covered(index) && entry.before[index] != entry.data()[index]) {
      change.tail = true;
      break;
    }
  }
  return change;
}

struct Fixture {
  std::vector<Slot> slots;
  std::vector<std::array<std::array<std::size_t, 2>, 3>> expert_dims;
  std::array<std::array<std::size_t, 2>, 3> shared_dims{};
  std::vector<core::RoutedExpert> experts;
  std::array<df::quant::SharedExpertMatrix, 3> shared{};

  Slot& slot(std::string_view name) {
    for (auto& candidate : slots) {
      if (candidate.name == name) return candidate;
    }
    die("unknown span name '" + std::string(name) + "'");
  }

  const Slot& slot(std::string_view name) const {
    for (const auto& candidate : slots) {
      if (candidate.name == name) return candidate;
    }
    die("unknown span name '" + std::string(name) + "'");
  }

  void add(std::string name, std::size_t width, std::size_t count, std::size_t used, Role role) {
    Slot entry;
    entry.name = std::move(name);
    entry.width = width;
    entry.count = count;
    entry.used = std::min(used, count);
    entry.role = role;
    entry.store = std::make_shared<std::vector<std::byte>>(checked_product(count, width),
                                                          std::byte{kFill8});
    slots.push_back(std::move(entry));
  }

  template <class T>
  void write(std::string_view name, const std::vector<T>& values) {
    Slot& entry = slot(name);
    if (entry.width != sizeof(T) || entry.count != values.size())
      die("payload for '" + std::string(name) + "' does not match its declared span");
    if (!values.empty()) std::memcpy(entry.data(), values.data(), entry.size_bytes());
  }

  // Rebinds two spans onto one backing buffer.  Two read-only spans must agree byte
  // for byte on the region they share, which is what makes this genuine cross-branch
  // read sharing rather than two value-equal copies; a pair that includes a writable
  // span instead keeps each declared payload and just declares the aliasing.
  void apply_overlap(std::string_view first, std::string_view second, std::size_t in_offset,
                     std::size_t out_offset) {
    Slot& left = slot(first);
    Slot& right = slot(second);
    if (in_offset % left.width != 0 || out_offset % right.width != 0)
      die("overlap offsets must be aligned for the bound span widths");
    const std::size_t total = std::max(checked_add(in_offset, left.size_bytes()),
                                       checked_add(out_offset, right.size_bytes()));
    const bool read_only_pair = left.role == Role::read_only && right.role == Role::read_only;
    auto store = std::make_shared<std::vector<std::byte>>(total, std::byte{kFill8});
    const auto fill = [&](const Slot& entry, std::size_t offset) {
      if (entry.size_bytes() == 0) return;
      std::memcpy(store->data() + offset, entry.data(), entry.size_bytes());
    };
    if (!read_only_pair) {
      fill(left, in_offset);
      fill(right, out_offset);
    } else {
      fill(right, out_offset);
      for (std::size_t index = 0; index < left.size_bytes(); ++index) {
        const std::size_t target = in_offset + index;
        const bool covered = target >= out_offset && target - out_offset < right.size_bytes();
        if (covered && store->data()[target] != left.data()[index]) {
          die("shared read-only binding disagrees over the overlapping region");
        }
      }
      fill(left, in_offset);
    }
    left.store = store;
    left.offset = in_offset;
    right.store = store;
    right.offset = out_offset;
  }

  void snapshot() {
    for (auto& entry : slots) {
      const std::byte* begin = entry.data();
      entry.before.assign(begin, begin + entry.size_bytes());
    }
  }

  void build_views(std::size_t n) {
    experts.clear();
    experts.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      core::RoutedExpert expert;
      df::quant::ExpertMatrix* targets[3] = {&expert.w1, &expert.w2, &expert.w3};
      for (std::size_t m = 0; m < 3; ++m) {
        const std::string suffix = "e" + std::to_string(i) + "m" + std::to_string(m + 1);
        targets[m]->n = expert_dims[i][m][0];
        targets[m]->k = expert_dims[i][m][1];
        targets[m]->w_packed = slot(suffix + "p").const_view<std::uint8_t>();
        targets[m]->scale_b = slot(suffix + "s").const_view<std::uint8_t>();
      }
      experts.push_back(expert);
    }
    for (std::size_t m = 0; m < 3; ++m) {
      const std::string prefix = "sm" + std::to_string(m + 1);
      shared[m].n = shared_dims[m][0];
      shared[m].k = shared_dims[m][1];
      shared[m].w_codes = slot(prefix + "c").const_view<std::uint8_t>();
      shared[m].scale_b = slot(prefix + "s").const_view<std::uint8_t>();
    }
  }
};

std::string error_response(Outcome outcome, bool input_changed, bool guard_changed,
                           bool trace_changed, bool work_changed, bool out_changed) {
  std::string result = "err kind=";
  result += outcome.kind == Outcome::invalid ? "invalid_argument" :
            outcome.kind == Outcome::overflow ? "overflow_error" : "runtime_error";
  result += " changed=" + std::to_string(input_changed || guard_changed || trace_changed ||
                                         work_changed || out_changed);
  result += " inputchanged=" + std::to_string(input_changed);
  result += " guardchanged=" + std::to_string(guard_changed);
  result += " tracechanged=" + std::to_string(trace_changed);
  result += " workchanged=" + std::to_string(work_changed);
  result += " outchanged=" + std::to_string(out_changed);
  return result;
}

struct Report {
  bool input_changed = false;
  bool work_changed = false;
  bool guard_changed = false;
  bool trace_changed = false;
  bool out_changed = false;
};

Report summarise(const Fixture& fixture) {
  Report report;
  for (const Slot& entry : fixture.slots) {
    const Change change = compare(entry, fixture.slots);
    switch (entry.role) {
      case Role::read_only: report.input_changed |= change.prefix || change.tail; break;
      case Role::work:
        report.work_changed |= change.prefix;
        report.guard_changed |= change.tail;
        break;
      case Role::observation:
        report.trace_changed |= change.prefix;
        report.guard_changed |= change.tail;
        break;
      case Role::out:
        report.out_changed |= change.prefix;
        report.guard_changed |= change.tail;
        break;
    }
  }
  return report;
}

constexpr std::array<std::string_view, 5> kRouterNames = {"linear", "temp", "softplus", "score",
                                                          "selection"};
constexpr std::array<std::string_view, 7> kExpertNames = {"input_codes", "input_scales",
                                                          "expert_gate", "expert_up",
                                                          "expert_hidden", "hidden_codes",
                                                          "hidden_scales"};
constexpr std::array<std::string_view, 7> kSharedNames = {
    "shared_input_codes", "shared_input_scales", "shared_gate", "shared_up", "shared_hidden",
    "shared_hidden_codes", "shared_hidden_scales"};

std::size_t slot_width(std::string_view name) {
  constexpr std::array<std::string_view, 8> kBytes = {
      "input_codes", "input_scales", "hidden_codes", "hidden_scales",
      "shared_input_codes", "shared_input_scales", "shared_hidden_codes", "shared_hidden_scales"};
  constexpr std::array<std::string_view, 10> kHalves = {
      "expert_gate", "expert_up", "expert_hidden", "expert_output", "shared_gate",
      "shared_up", "shared_hidden", "shared_output", "out", "trace_shared"};
  constexpr std::array<std::string_view, 4> kWords = {"routed_bits", "merged", "trace_routed",
                                                      "trace_merged"};
  constexpr std::array<std::string_view, 6> kRouterWords = {"linear", "temp", "softplus", "score",
                                                            "selection", "accumulator"};
  if (std::find(kBytes.begin(), kBytes.end(), name) != kBytes.end()) return 1;
  if (std::find(kHalves.begin(), kHalves.end(), name) != kHalves.end()) return 2;
  if (std::find(kWords.begin(), kWords.end(), name) != kWords.end()) return 4;
  if (std::find(kRouterWords.begin(), kRouterWords.end(), name) != kRouterWords.end()) return 4;
  die("unknown slot width for '" + std::string(name) + "'");
}

// Every observed field of a descriptor table, so a write through the caller's own
// table is detected rather than compared against a copy of itself.
bool descriptors_equal(const std::vector<core::RoutedExpert>& left,
                       const std::vector<core::RoutedExpert>& right) {
  if (left.size() != right.size()) return false;
  for (std::size_t i = 0; i < left.size(); ++i) {
    const std::array<df::quant::ExpertMatrix, 3> a{left[i].w1, left[i].w2, left[i].w3};
    const std::array<df::quant::ExpertMatrix, 3> b{right[i].w1, right[i].w2, right[i].w3};
    for (std::size_t m = 0; m < a.size(); ++m) {
      if (a[m].n != b[m].n || a[m].k != b[m].k ||
          a[m].w_packed.data() != b[m].w_packed.data() ||
          a[m].w_packed.size() != b[m].w_packed.size() ||
          a[m].scale_b.data() != b[m].scale_b.data() ||
          a[m].scale_b.size() != b[m].scale_b.size())
        return false;
    }
  }
  return true;
}

// Spans reported with a failed call: the routed result that survived plus the shared
// branch's own progress markers, which is what makes the failure boundary checkable
// against the oracle rather than merely observed to have changed.
constexpr std::array<std::pair<std::string_view, std::size_t>, 8> kProgressSpans = {{
    {"routed_bits", 4}, {"shared_output", 2}, {"shared_input_codes", 1},
    {"shared_input_scales", 1}, {"shared_gate", 2}, {"shared_up", 2}, {"shared_hidden", 2},
    {"selection", 4}}};

std::string run_full_moe(const Request& request) {
  const std::array<std::pair<std::string_view, bool>, 15> required = {{
      {"n", request.has_n}, {"k", request.has_k}, {"h", request.has_h},
      {"image", request.has_image}, {"vl_present", request.has_vl_present},
      {"trace", request.has_trace}, {"routed_bits_cap", request.has_routed_bits_cap},
      {"shared_out_cap", request.has_shared_out_cap}, {"merged_cap", request.has_merged_cap},
      {"out_cap", request.has_out_cap}, {"router_caps", request.has_router_caps},
      {"expert_caps", request.has_expert_caps}, {"shared_caps", request.has_shared_caps},
      {"expert_out_cap", request.has_expert_out_cap},
      {"accumulator_cap", request.has_accumulator_cap}}};
  for (const auto& [name, present] : required) {
    if (!present) die("full_moe requires " + std::string(name));
  }
  if (request.trace) {
    const std::array<std::pair<std::string_view, bool>, 3> caps = {{
        {"trace_routed_cap", request.has_trace_routed_cap},
        {"trace_shared_cap", request.has_trace_shared_cap},
        {"trace_merged_cap", request.has_trace_merged_cap}}};
    for (const auto& [name, present] : caps) {
      if (!present) die("traced full_moe requires " + std::string(name));
    }
  }
  if ((request.has_in_offset || request.has_out_offset) && !request.has_overlap)
    die("offsets require overlap");
  // The payload fixes how many expert triples follow, so a request may declare a
  // gate N that disagrees with the expert count and let production reject it.
  if (request.sections.size() < 13 || (request.sections.size() - 13) % 9 != 0)
    die("full_moe needs four common, nine shared and nine sections per expert");
  const std::size_t expert_count = (request.sections.size() - 13) / 9;
  if (!request.vl_present && !request.sections[3].empty())
    die("absent vision bias requires an empty fourth section");

  const std::size_t d = request.k;
  const std::size_t h = request.h;
  const std::size_t n = request.n;
  Fixture fixture;

  fixture.add("input", 2, request.sections[0].size(), d, Role::read_only);
  fixture.write("input", narrow_all<std::uint16_t>(request.sections[0]));
  fixture.add("gate", 2, request.sections[1].size(), checked_product(n, d), Role::read_only);
  fixture.write("gate", narrow_all<std::uint16_t>(request.sections[1]));
  fixture.add("bias", 4, request.sections[2].size(), n, Role::read_only);
  fixture.write("bias", narrow_all<std::uint32_t>(request.sections[2]));
  if (request.vl_present) {
    fixture.add("bias_vl", 4, request.sections[3].size(), n, Role::read_only);
    fixture.write("bias_vl", narrow_all<std::uint32_t>(request.sections[3]));
  }

  std::size_t section = 4;
  fixture.expert_dims.resize(expert_count);
  const auto read_pair = [&](std::string prefix, std::string_view payload_suffix,
                             std::array<std::size_t, 2>& dims) {
    const auto& descriptor = request.sections[section++];
    if (descriptor.size() != 2) die("each matrix descriptor needs n and k");
    dims = {narrow<std::size_t>(descriptor[0]), narrow<std::size_t>(descriptor[1])};
    fixture.add(prefix + std::string(payload_suffix), 1, request.sections[section].size(),
                request.sections[section].size(), Role::read_only);
    fixture.write(prefix + std::string(payload_suffix),
                  narrow_all<std::uint8_t>(request.sections[section++]));
    fixture.add(prefix + "s", 1, request.sections[section].size(),
                request.sections[section].size(), Role::read_only);
    fixture.write(prefix + "s", narrow_all<std::uint8_t>(request.sections[section++]));
  };
  for (std::size_t i = 0; i < expert_count; ++i) {
    for (std::size_t m = 0; m < 3; ++m)
      read_pair("e" + std::to_string(i) + "m" + std::to_string(m + 1), "p",
                fixture.expert_dims[i][m]);
  }
  for (std::size_t m = 0; m < 3; ++m)
    read_pair("sm" + std::to_string(m + 1), "c", fixture.shared_dims[m]);

  const std::array<std::size_t, 7> expert_used = {d, d / kGroup, h, h, h, h, h / kGroup};
  for (std::size_t i = 0; i < kRouterNames.size(); ++i)
    fixture.add(std::string(kRouterNames[i]), 4, request.router_caps[i], n, Role::work);
  for (std::size_t i = 0; i < kExpertNames.size(); ++i)
    fixture.add(std::string(kExpertNames[i]), slot_width(kExpertNames[i]), request.expert_caps[i],
                expert_used[i], Role::work);
  const std::array<std::size_t, 7> shared_used = {d, d / kGroup, h, h, h, h, h / kGroup};
  for (std::size_t i = 0; i < kSharedNames.size(); ++i)
    fixture.add(std::string(kSharedNames[i]), slot_width(kSharedNames[i]), request.shared_caps[i],
                shared_used[i], Role::work);
  fixture.add("expert_output", 2, request.expert_out_cap, d, Role::work);
  fixture.add("accumulator", 4, request.accumulator_cap, d, Role::work);
  fixture.add("routed_bits", 4, request.routed_bits_cap, d, Role::work);
  fixture.add("shared_output", 2, request.shared_out_cap, d, Role::work);
  fixture.add("merged", 4, request.merged_cap, d, Role::work);
  fixture.add("out", 2, request.out_cap, d, Role::out);
  if (request.trace) {
    fixture.add("trace_routed", 4, request.trace_routed_cap, d, Role::observation);
    fixture.add("trace_shared", 2, request.trace_shared_cap, d, Role::observation);
    fixture.add("trace_merged", 4, request.trace_merged_cap, d, Role::observation);
  }

  if (request.has_overlap)
    fixture.apply_overlap(request.bind_first, request.bind_second, request.in_offset,
                         request.out_offset);
  fixture.build_views(expert_count);
  fixture.snapshot();
  // The caller's descriptor table is read-only material that production snapshots by
  // value: the real vector is copied here and its bytes are compared afterwards, so a
  // write through the table the call actually received is caught.
  const std::vector<core::RoutedExpert> experts_before = fixture.experts;

  const core::GateMatrix matrix{n, d, fixture.slot("gate").const_view<std::uint16_t>()};
  const core::RouterWorkspace router_work{fixture.slot("linear").view<std::uint32_t>(),
                                          fixture.slot("temp").view<std::uint32_t>(),
                                          fixture.slot("softplus").view<std::uint32_t>(),
                                          fixture.slot("score").view<std::uint32_t>(),
                                          fixture.slot("selection").view<std::uint32_t>()};
  const df::quant::ExpertWorkspace expert_work{
      fixture.slot("input_codes").view<std::uint8_t>(),
      fixture.slot("input_scales").view<std::uint8_t>(),
      fixture.slot("expert_gate").view<std::uint16_t>(),
      fixture.slot("expert_up").view<std::uint16_t>(),
      fixture.slot("expert_hidden").view<std::uint16_t>(),
      fixture.slot("hidden_codes").view<std::uint8_t>(),
      fixture.slot("hidden_scales").view<std::uint8_t>()};
  const core::RoutedWorkspace routed_work{router_work, expert_work,
                                          fixture.slot("expert_output").view<std::uint16_t>(),
                                          fixture.slot("accumulator").view<std::uint32_t>()};
  const df::quant::SharedExpertWorkspace shared_work{
      fixture.slot("shared_input_codes").view<std::uint8_t>(),
      fixture.slot("shared_input_scales").view<std::uint8_t>(),
      fixture.slot("shared_gate").view<std::uint16_t>(),
      fixture.slot("shared_up").view<std::uint16_t>(),
      fixture.slot("shared_hidden").view<std::uint16_t>(),
      fixture.slot("shared_hidden_codes").view<std::uint8_t>(),
      fixture.slot("shared_hidden_scales").view<std::uint8_t>()};
  const core::FullMoEWorkspace work{routed_work, shared_work,
                                    fixture.slot("routed_bits").view<std::uint32_t>(),
                                    fixture.slot("shared_output").view<std::uint16_t>(),
                                    fixture.slot("merged").view<std::uint32_t>()};
  const auto out = fixture.slot("out").view<std::uint16_t>();
  const auto input = fixture.slot("input").const_view<std::uint16_t>();
  const auto bias = fixture.slot("bias").const_view<std::uint32_t>();
  std::optional<std::span<const std::uint32_t>> bias_vl;
  if (request.vl_present) bias_vl = fixture.slot("bias_vl").const_view<std::uint32_t>();

  core::detail::FullMoETrace trace{};
  if (request.trace) {
    trace.routed_bits = fixture.slot("trace_routed").view<std::uint32_t>();
    trace.shared_bf16 = fixture.slot("trace_shared").view<std::uint16_t>();
    trace.merged_bits = fixture.slot("trace_merged").view<std::uint32_t>();
  }

  if (request.poison) {
    for (const Slot& entry : fixture.slots) {
      if (entry.role == Role::read_only)
        poison_bytes(entry.data(), entry.size_bytes(), true);
    }
  }
  const Outcome outcome = guarded([&] {
    if (request.trace) {
      core::detail::trace_full_moe(input, matrix, bias, fixture.experts, fixture.shared[0],
                                   fixture.shared[1], fixture.shared[2], work, out, trace,
                                   request.image, bias_vl);
    } else {
      core::full_moe(input, matrix, bias, fixture.experts, fixture.shared[0], fixture.shared[1],
                     fixture.shared[2], work, out, request.image, bias_vl);
    }
  });
  if (request.poison) {
    for (const Slot& entry : fixture.slots) {
      if (entry.role == Role::read_only)
        poison_bytes(entry.data(), entry.size_bytes(), false);
    }
  }

  const Report report = summarise(fixture);
  // The caller's descriptor table is read-only material too, so a write through it
  // belongs to the same input-changed verdict and the same `changed` aggregate rather
  // than to a separate flag a caller might forget to check.
  const bool experts_changed = !descriptors_equal(experts_before, fixture.experts);
  const bool input_changed = report.input_changed || experts_changed;
  if (outcome.kind != Outcome::ok) {
    // A partially completed call must be checkable against the oracle, so the routed
    // prefix and the shared branch's own visible work (its activation codes and the
    // gate/up/hidden bridge) are reported alongside the failure classification.
    const Change routed = compare(fixture.slot("routed_bits"), fixture.slots);
    const Change shared = compare(fixture.slot("shared_output"), fixture.slots);
    std::string response = error_response(outcome, input_changed, report.guard_changed,
                                          report.trace_changed, report.work_changed,
                                          report.out_changed);
    response += " routedprogress=" + std::to_string(routed.prefix || routed.tail);
    response += " sharedprogress=" + std::to_string(shared.prefix || shared.tail);
    response += " expertschanged=" + std::to_string(experts_changed);
    for (const auto& [name, width] : kProgressSpans) {
      const Slot& entry = fixture.slot(name);
      response += " ; ";
      response += name;
      response += '=';
      const std::size_t count = std::min(entry.used, entry.count);
      for (std::size_t index = 0; index < count; ++index) {
        std::uint32_t value = 0;
        std::memcpy(&value, entry.data() + index * entry.width, entry.width);
        append_hex(response, value, width);
      }
    }
    return response;
  }
  if (report.guard_changed) die("full_moe changed bytes outside a declared write prefix");
  if (input_changed) die("full_moe changed read-only material on success");

  std::string response = "ok";
  segment(response, "routed_bits", fixture.slot("routed_bits").const_view<std::uint32_t>(), 4);
  segment(response, "shared_output", fixture.slot("shared_output").const_view<std::uint16_t>(), 2);
  segment(response, "merged", fixture.slot("merged").const_view<std::uint32_t>(), 4);
  segment(response, "out", fixture.slot("out").const_view<std::uint16_t>(), 2);
  if (request.trace) {
    segment(response, "trace_routed", fixture.slot("trace_routed").const_view<std::uint32_t>(), 4);
    segment(response, "trace_shared", fixture.slot("trace_shared").const_view<std::uint16_t>(), 2);
    segment(response, "trace_merged", fixture.slot("trace_merged").const_view<std::uint32_t>(), 4);
  }
  return response;
}

// The private scalar byte-range check: a count*width byte overflow and a range that
// cannot be addressed are rejections, while a valid neighbourhood is accepted. The
// values arrive as plain integers so no invalid span is ever constructed.
std::string run_range(const Request& request) {
  if (!request.has_read_size || !request.has_write_size || !request.has_read_offset ||
      request.sections.size() != 1 || !request.sections[0].empty())
    die("full_moe_range requires read_size,write_size,read_offset and no payload");
  const Outcome outcome = guarded([&] {
    core::detail::check_scratch_range(static_cast<std::uintptr_t>(request.read_offset),
                                      request.read_size, request.write_size);
  });
  if (outcome.kind != Outcome::ok)
    return error_response(outcome, false, false, false, false, false);
  return "ok";
}

// Directed special-value evidence through the private join node.
std::string run_merge(const Request& request) {
  if (!request.has_merged_cap || !request.has_out_cap || request.sections.size() != 2)
    die("full_moe_merge requires merged_cap,out_cap and two payload sections");
  const std::vector<std::uint32_t> routed_bits = narrow_all<std::uint32_t>(request.sections[0]);
  const std::vector<std::uint16_t> shared_bf16 = narrow_all<std::uint16_t>(request.sections[1]);
  std::vector<std::uint32_t> merged(request.merged_cap, kFill32);
  std::vector<std::uint16_t> out(request.out_cap, kFill16);
  const auto merged_before = merged;
  const auto out_before = out;
  const Outcome outcome = guarded([&] {
    core::detail::merge_full_moe(routed_bits, shared_bf16, merged, out);
  });
  const std::size_t d = routed_bits.size();
  const bool merged_changed = merged != merged_before;
  const bool out_changed = out != out_before;
  const auto tail_changed = [](const auto& before, const auto& after, std::size_t used) {
    using Value = typename std::decay_t<decltype(after)>::value_type;
    const std::size_t prefix = std::min(used, after.size());
    const std::size_t bytes = (after.size() - prefix) * sizeof(Value);
    return bytes != 0 && std::memcmp(before.data() + prefix, after.data() + prefix, bytes) != 0;
  };
  const bool guard_changed = tail_changed(merged_before, merged, d) ||
                             tail_changed(out_before, out, d);
  if (outcome.kind != Outcome::ok)
    return error_response(outcome, false, guard_changed, false, merged_changed, out_changed);
  if (guard_changed) die("merge changed bytes outside the D prefix");
  std::string response = "ok";
  segment(response, "merged", merged, 4);
  segment(response, "out", out, 2);
  return response;
}

std::string dispatch(const Request& request) {
  if (request.op == "full_moe") return run_full_moe(request);
  if (request.op == "full_moe_merge") return run_merge(request);
  if (request.op == "full_moe_range") return run_range(request);
  if (request.op == "mxcsr" || request.op == "asan") {
    if (request.sections.size() != 1 || !request.sections[0].empty())
      die("probe takes no payload");
    const std::uint32_t value = request.op == "mxcsr" ? _mm_getcsr() :
#if defined(__SANITIZE_ADDRESS__)
        1u;
#else
        0u;
#endif
    std::string response = "ok";
    scalar(response, "value", value);
    return response;
  }
  if (request.op == "poison_probe") {
    if (request.sections.size() != 1 || !request.sections[0].empty())
      die("poison_probe takes no payload");
#if defined(__SANITIZE_ADDRESS__)
    const auto byte = std::make_unique<unsigned char>(0x5Au);
    ASAN_POISON_MEMORY_REGION(byte.get(), 1);
    const volatile unsigned char value = *byte;
    (void)value;
    ASAN_UNPOISON_MEMORY_REGION(byte.get(), 1);
#endif
    return "ok";
  }
  die("unknown op '" + request.op + "'");
  return {};
}

constexpr unsigned kRoundingMask = 0x6000u;
constexpr unsigned kFtz = 0x8000u;
constexpr unsigned kDaz = 0x40u;
constexpr unsigned kOverflowMask = 0x400u;

unsigned mxcsr_for(std::string_view name) {
  unsigned value = (_mm_getcsr() & ~(kRoundingMask | kFtz | kDaz | kStatusMask)) | 0x1F80u;
  if (name == "default") return value;
  if (name == "up") return value | 0x4000u;
  if (name == "down") return value | 0x2000u;
  if (name == "zero") return value | 0x6000u;
  if (name == "ftz") return value | kFtz;
  if (name == "daz") return value | kDaz;
  if (name == "ftz_daz") return value | kFtz | kDaz;
  if (name == "overflow_unmasked") return value & ~kOverflowMask;
  die("unknown MXCSR environment");
}

std::string wrong(std::string response) {
  for (char& character : response) {
    if (character >= '0' && character <= '9') {
      character = character == '0' ? '1' : '0';
      break;
    }
  }
  return response;
}

}  // namespace

int main(int argc, char** argv) {
  std::string mxcsr = "default";
  std::string fault = "none";
  unsigned status = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument = argv[i];
    if (argument.starts_with("--mxcsr=")) mxcsr = argument.substr(8);
    else if (argument.starts_with("--status=")) {
      const auto value = number(argument.substr(9), 16);
      if (value & ~kStatusMask) die("status exceeds MXCSR flags");
      status = static_cast<unsigned>(value);
    } else if (argument.starts_with("--fault=")) fault = argument.substr(8);
    else die("unknown argument");
  }
  if (fault != "none" && fault != "crash" && fault != "exit" && fault != "malformed" &&
      fault != "missing" && fault != "wrong" && fault != "short")
    die("unknown fault");
  const unsigned initial = mxcsr_for(mxcsr) | status;
  _mm_setcsr(initial);

  std::ios::sync_with_stdio(false);
  std::string line;
  std::size_t served = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (fault == "crash") std::abort();
    std::string response = dispatch(parse(line));
    if (served == 0 && fault == "malformed") response = "not-a-response";
    if (fault == "wrong") response = wrong(std::move(response));
    if (fault == "short") {
      // Drop the final value of the last reported field, so a caller that only
      // compares prefixes would still see a plausible response.
      const std::size_t cut = response.find_last_of(' ');
      if (cut != std::string::npos && cut > response.find('=')) response.resize(cut);
    }
    if (!(fault == "missing" && std::cin.peek() == EOF)) std::cout << response << '\n';
    if (fault == "exit") {
      std::cout.flush();
      std::exit(3);
    }
    ++served;
  }
  std::cout.flush();
  if (_mm_getcsr() != initial) die("MXCSR changed while serving requests");
  return std::cout ? 0 : 2;
}
