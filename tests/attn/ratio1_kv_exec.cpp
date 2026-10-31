// P0057 production ratio-1 same-latent main-KV/index-K executor. Test
// protocol only.
//
// One request evaluates the two fixed rows for one token. The full-model
// ordinary path calls the public entry; bounded private shapes, trace requests
// and reduced certification budgets call the private same-core entry. No row,
// seam or failure state is reimplemented here.

#include "df/attn/ratio1_kv.h"
#include "ratio1_kv_detail.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;

constexpr std::string_view kVersion = "ratio1-kv-v1";
constexpr std::size_t kPublicDim = 5120;
constexpr std::size_t kPublicHead = 512;
constexpr std::size_t kPublicIndex = 128;
constexpr std::size_t kPad = 4;
constexpr std::size_t kRope = df::core::kRopeDim;
constexpr std::size_t kMaxRequestBytes = std::size_t{32} << 20;
constexpr unsigned kDefaultBudget = 12288;
constexpr std::uint16_t kFill16 = 0xA55Au;
constexpr std::uint32_t kFill32 = 0xA55AA55Au;
constexpr std::uint8_t kFill8 = 0xA5u;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "ratio1_kv_exec: " << message << '\n';
  std::exit(2);
}

std::vector<std::string_view> split(std::string_view line,
                                    std::string_view separator) {
  std::vector<std::string_view> fields;
  while (true) {
    const auto end = line.find(separator);
    fields.push_back(line.substr(0, end));
    if (end == std::string_view::npos) break;
    line.remove_prefix(end + separator.size());
  }
  return fields;
}

void require_digits(std::string_view text, int base) {
  if (text.empty()) die("malformed number");
  for (const char value : text) {
    const bool digit = value >= '0' && value <= '9';
    const bool lower = base == 16 && value >= 'a' && value <= 'f';
    if (!digit && !lower) die("malformed number");
  }
}

std::uint64_t number(std::string_view text, int base) {
  require_digits(text, base);
  std::uint64_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (error != std::errc() || end != text.data() + text.size())
    die("malformed number");
  return value;
}

std::uint32_t uint32_number(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<std::uint32_t>::max())
    die("number exceeds uint32");
  return static_cast<std::uint32_t>(value);
}

unsigned unsigned_number(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<unsigned>::max())
    die("number exceeds unsigned");
  return static_cast<unsigned>(value);
}

std::size_t dimension(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<std::size_t>::max())
    die("dimension exceeds size_t");
  return static_cast<std::size_t>(value);
}

std::uint64_t hex_token(std::string_view text, std::size_t width) {
  if (text.size() != width) die("malformed hex width");
  return number(text, 16);
}

template <class T>
void parse_contiguous(std::string_view text, std::vector<T>& values,
                      std::size_t count, std::size_t width) {
  if (count > std::numeric_limits<std::size_t>::max() / width)
    die("payload count overflows");
  if (text.size() != count * width) die("payload length does not match shape");
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too wide");
    values[index] = static_cast<T>(value);
  }
}

struct Shape {
  std::size_t dim = 0, head = 0, index = 0;

  bool operator==(const Shape&) const = default;
};

Shape parse_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 3) die("shape needs three dimensions");
  const bool private_shape =
      parts[0] == "32" && ((parts[1] == "96" && parts[2] == "64") ||
                           (parts[1] == "128" && parts[2] == "96"));
  const bool public_shape = parts[0] == "5120" && parts[1] == "512" &&
                            parts[2] == "128";
  if (!private_shape && !public_shape)
    die("shape is outside the test protocol");
  return Shape{dimension(parts[0]), dimension(parts[1]),
               dimension(parts[2])};
}

struct Request {
  Shape shape;
  std::uint32_t position = 0;
  bool trace = false;
  std::string variant = "correct";
  unsigned budget = kDefaultBudget;
  std::vector<std::uint16_t> x, wkv, norm, wk, k_norm;
};

constexpr std::array<std::string_view, 3> kVariants = {{
    "correct",
    "short-out",
    "alias-work",
}};

bool is_variant(std::string_view value) {
  return std::find(kVariants.begin(), kVariants.end(), value) != kVariants.end();
}

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 7 || header[0] != kVersion ||
      header[1] != "op=evaluate")
    die("expected one ratio1-kv-v1 evaluate header");

  Request request;
  if (!header[2].starts_with("shape=")) die("missing shape");
  request.shape = parse_shape(header[2].substr(6));
  if (!header[3].starts_with("position=")) die("missing position");
  request.position = uint32_number(header[3].substr(9));
  if (!header[4].starts_with("trace=")) die("missing trace");
  const auto trace_text = header[4].substr(6);
  if (trace_text == "0") request.trace = false;
  else if (trace_text == "1") request.trace = true;
  else die("trace must be 0 or 1");
  if (!header[5].starts_with("variant=")) die("missing variant");
  request.variant = std::string(header[5].substr(8));
  if (!is_variant(request.variant)) die("unknown variant");
  if (!header[6].starts_with("budget=")) die("missing budget");
  request.budget = unsigned_number(header[6].substr(7));

  const auto segments = split(line.substr(payload_at + 3), " ; ");
  constexpr std::array<std::string_view, 5> names = {
      "x", "wkv_weight_bf16", "norm_weight_bf16", "wk_weight_bf16",
      "k_norm_weight_bf16"};
  if (segments.size() != names.size())
    die("payload needs five segments");
  std::array<std::string_view, 5> values{};
  for (std::size_t index = 0; index < segments.size(); ++index) {
    const auto equal = segments[index].find('=');
    if (equal == std::string_view::npos ||
        segments[index].find('=', equal + 1) != std::string_view::npos)
      die("malformed payload segment");
    if (segments[index].substr(0, equal) != names[index])
      die("payload segments are out of order");
    values[index] = segments[index].substr(equal + 1);
  }
  const Shape& shape = request.shape;
  parse_contiguous(values[0], request.x, shape.dim, 4);
  parse_contiguous(values[1], request.wkv, shape.head * shape.dim, 4);
  parse_contiguous(values[2], request.norm, shape.head, 4);
  parse_contiguous(values[3], request.wk, shape.index * shape.head, 4);
  parse_contiguous(values[4], request.k_norm, shape.index, 4);
  return request;
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                     values.end(), [fill](T value) { return value == fill; });
}

class Arena {
 public:
  Shape shape;
  std::uint32_t position = 0;

  std::vector<std::uint32_t> w_projection, w_index_projection;
  std::vector<std::uint32_t> w_norm_normalized, w_norm_weighted;
  std::vector<std::uint32_t> w_index_normalized, w_index_weighted;
  std::vector<std::uint32_t> w_index_rope, w_main_rope;
  std::vector<std::uint16_t> work_projected, work_latent;
  std::vector<std::uint16_t> work_index_projected, work_index_normalized,
      work_index_rotated, work_main_rotated;
  std::vector<std::uint8_t> staged_main_packed, staged_main_scales,
      staged_index_packed, staged_index_scales;
  std::vector<std::uint8_t> out_main_packed, out_main_scales,
      out_index_packed, out_index_scales;
  std::vector<std::uint16_t> tr_latent, tr_main_rotated;
  std::vector<std::uint16_t> tr_index_projected, tr_index_normalized,
      tr_index_rotated;

  explicit Arena(const Request& request)
      : shape(request.shape), position(request.position) {
    w_projection.assign(shape.head + kPad, 0);
    w_index_projection.assign(shape.index + kPad, 0);
    w_norm_normalized.assign(shape.head + kPad, 0);
    w_norm_weighted.assign(shape.head + kPad, 0);
    w_index_normalized.assign(shape.index + kPad, 0);
    w_index_weighted.assign(shape.index + kPad, 0);
    w_index_rope.assign(kRope + kPad, 0);
    w_main_rope.assign(kRope + kPad, 0);
    work_projected.assign(shape.head + kPad, 0);
    work_latent.assign(shape.head + kPad, 0);
    work_index_projected.assign(shape.index + kPad, 0);
    work_index_normalized.assign(shape.index + kPad, 0);
    work_index_rotated.assign(shape.index + kPad, 0);
    work_main_rotated.assign(shape.head + kPad, 0);
    staged_main_packed.assign(shape.head / 2 + kPad, 0);
    staged_main_scales.assign(shape.head / 16 + kPad, 0);
    staged_index_packed.assign(shape.index / 2 + kPad, 0);
    staged_index_scales.assign(shape.index / 32 + kPad, 0);
    out_main_packed.assign(shape.head / 2 + kPad, 0);
    out_main_scales.assign(shape.head / 16 + kPad, 0);
    out_index_packed.assign(shape.index / 2 + kPad, 0);
    out_index_scales.assign(shape.index / 32 + kPad, 0);
    tr_latent.assign(shape.head + kPad, 0);
    tr_main_rotated.assign(shape.head + kPad, 0);
    tr_index_projected.assign(shape.index + kPad, 0);
    tr_index_normalized.assign(shape.index + kPad, 0);
    tr_index_rotated.assign(shape.index + kPad, 0);
    reset();
  }

  attn::Ratio1KvRows rows(std::span<std::uint8_t> main_packed,
                          std::span<std::uint8_t> main_scales,
                          std::span<std::uint8_t> index_packed,
                          std::span<std::uint8_t> index_scales) const {
    return attn::Ratio1KvRows{main_packed, main_scales, index_packed,
                              index_scales};
  }

  attn::Ratio1KvRows workset(bool exact) {
    if (exact) {
      return rows(first(staged_main_packed, shape.head / 2),
                  first(staged_main_scales, shape.head / 16),
                  first(staged_index_packed, shape.index / 2),
                  first(staged_index_scales, shape.index / 32));
    }
    return rows(staged_main_packed, staged_main_scales, staged_index_packed,
                staged_index_scales);
  }

  attn::Ratio1KvRows outset(bool exact) {
    if (exact) {
      return rows(first(out_main_packed, shape.head / 2),
                  first(out_main_scales, shape.head / 16),
                  first(out_index_packed, shape.index / 2),
                  first(out_index_scales, shape.index / 32));
    }
    return rows(out_main_packed, out_main_scales, out_index_packed,
                out_index_scales);
  }

  attn::Ratio1KvWorkspace workspace(bool exact) {
    attn::Ratio1KvWorkspace result{};
    result.projection.accumulator_bits =
        exact ? first(w_projection, shape.head) : span(w_projection);
    result.index_projection.accumulator_bits =
        exact ? first(w_index_projection, shape.index)
              : span(w_index_projection);
    result.norm.normalized_bits =
        exact ? first(w_norm_normalized, shape.head) : span(w_norm_normalized);
    result.norm.weighted_bits =
        exact ? first(w_norm_weighted, shape.head) : span(w_norm_weighted);
    result.index_norm.normalized_bits =
        exact ? first(w_index_normalized, shape.index)
              : span(w_index_normalized);
    result.index_norm.weighted_bits =
        exact ? first(w_index_weighted, shape.index) : span(w_index_weighted);
    result.index_rope.rotated_bits =
        exact ? first(w_index_rope, kRope) : span(w_index_rope);
    result.main_rope.rotated_bits =
        exact ? first(w_main_rope, kRope) : span(w_main_rope);
    result.projected_bf16 =
        exact ? first(work_projected, shape.head) : span(work_projected);
    result.latent_bf16 =
        exact ? first(work_latent, shape.head) : span(work_latent);
    result.index_projected_bf16 =
        exact ? first(work_index_projected, shape.index)
              : span(work_index_projected);
    result.index_normalized_bf16 =
        exact ? first(work_index_normalized, shape.index)
              : span(work_index_normalized);
    result.index_rotated_bf16 =
        exact ? first(work_index_rotated, shape.index)
              : span(work_index_rotated);
    result.main_rotated_bf16 =
        exact ? first(work_main_rotated, shape.head)
              : span(work_main_rotated);
    result.staged = workset(exact);
    return result;
  }

  detail::Ratio1KvTrace trace(bool exact) {
    detail::Ratio1KvTrace result{};
    result.latent_bf16 =
        exact ? first(tr_latent, shape.head) : span(tr_latent);
    result.main_rotated_bf16 =
        exact ? first(tr_main_rotated, shape.head) : span(tr_main_rotated);
    result.index_projected_bf16 =
        exact ? first(tr_index_projected, shape.index)
              : span(tr_index_projected);
    result.index_normalized_bf16 =
        exact ? first(tr_index_normalized, shape.index)
              : span(tr_index_normalized);
    result.index_rotated_bf16 =
        exact ? first(tr_index_rotated, shape.index)
              : span(tr_index_rotated);
    return result;
  }

  template <class ShapeT>
  ShapeT shape_value() const {
    ShapeT result{};
    result.dim = shape.dim;
    result.head_dim = shape.head;
    result.index_head_dim = shape.index;
    return result;
  }

  void reset() {
    for (std::vector<std::uint32_t>* field :
         {&w_projection, &w_index_projection, &w_norm_normalized,
          &w_norm_weighted, &w_index_normalized, &w_index_weighted,
          &w_index_rope, &w_main_rope})
      std::fill(field->begin(), field->end(), kFill32);
    for (std::vector<std::uint16_t>* field :
         {&work_projected, &work_latent, &work_index_projected,
          &work_index_normalized, &work_index_rotated, &work_main_rotated,
          &tr_latent, &tr_main_rotated, &tr_index_projected,
          &tr_index_normalized, &tr_index_rotated})
      std::fill(field->begin(), field->end(), kFill16);
    for (std::vector<std::uint8_t>* field :
         {&staged_main_packed, &staged_main_scales, &staged_index_packed,
          &staged_index_scales, &out_main_packed, &out_main_scales,
          &out_index_packed, &out_index_scales})
      std::fill(field->begin(), field->end(), kFill8);
  }

  bool tails_intact() const {
    return tail_is(w_projection, shape.head, kFill32) &&
           tail_is(w_index_projection, shape.index, kFill32) &&
           tail_is(w_norm_normalized, shape.head, kFill32) &&
           tail_is(w_norm_weighted, shape.head, kFill32) &&
           tail_is(w_index_normalized, shape.index, kFill32) &&
           tail_is(w_index_weighted, shape.index, kFill32) &&
           tail_is(w_index_rope, kRope, kFill32) &&
           tail_is(w_main_rope, kRope, kFill32) &&
           tail_is(work_projected, shape.head, kFill16) &&
           tail_is(work_latent, shape.head, kFill16) &&
           tail_is(work_index_projected, shape.index, kFill16) &&
           tail_is(work_index_normalized, shape.index, kFill16) &&
           tail_is(work_index_rotated, shape.index, kFill16) &&
           tail_is(work_main_rotated, shape.head, kFill16) &&
           tail_is(staged_main_packed, shape.head / 2, kFill8) &&
           tail_is(staged_main_scales, shape.head / 16, kFill8) &&
           tail_is(staged_index_packed, shape.index / 2, kFill8) &&
           tail_is(staged_index_scales, shape.index / 32, kFill8) &&
           tail_is(out_main_packed, shape.head / 2, kFill8) &&
           tail_is(out_main_scales, shape.head / 16, kFill8) &&
           tail_is(out_index_packed, shape.index / 2, kFill8) &&
           tail_is(out_index_scales, shape.index / 32, kFill8) &&
           tail_is(tr_latent, shape.head, kFill16) &&
           tail_is(tr_main_rotated, shape.head, kFill16) &&
           tail_is(tr_index_projected, shape.index, kFill16) &&
           tail_is(tr_index_normalized, shape.index, kFill16) &&
           tail_is(tr_index_rotated, shape.index, kFill16);
  }

  bool workspace_equal(const Arena& other) const {
    return w_projection == other.w_projection &&
           w_index_projection == other.w_index_projection &&
           w_norm_normalized == other.w_norm_normalized &&
           w_norm_weighted == other.w_norm_weighted &&
           w_index_normalized == other.w_index_normalized &&
           w_index_weighted == other.w_index_weighted &&
           w_index_rope == other.w_index_rope &&
           w_main_rope == other.w_main_rope &&
           work_projected == other.work_projected &&
           work_latent == other.work_latent &&
           work_index_projected == other.work_index_projected &&
           work_index_normalized == other.work_index_normalized &&
           work_index_rotated == other.work_index_rotated &&
           work_main_rotated == other.work_main_rotated &&
           staged_main_packed == other.staged_main_packed &&
           staged_main_scales == other.staged_main_scales &&
           staged_index_packed == other.staged_index_packed &&
           staged_index_scales == other.staged_index_scales;
  }

  bool output_equal(const Arena& other) const {
    return out_main_packed == other.out_main_packed &&
           out_main_scales == other.out_main_scales &&
           out_index_packed == other.out_index_packed &&
           out_index_scales == other.out_index_scales;
  }

  bool trace_equal(const Arena& other) const {
    return tr_latent == other.tr_latent &&
           tr_main_rotated == other.tr_main_rotated &&
           tr_index_projected == other.tr_index_projected &&
           tr_index_normalized == other.tr_index_normalized &&
           tr_index_rotated == other.tr_index_rotated;
  }

 private:
  template <class T>
  static std::span<T> span(std::vector<T>& values) {
    return {values.data(), values.size()};
  }
  template <class T>
  static std::span<T> first(std::vector<T>& values, std::size_t count) {
    return {values.data(), count};
  }
};

std::string sentinels(bool workspace_changed, bool formal_changed,
                      bool trace_changed, bool readonly_changed,
                      bool tails_intact, bool mxcsr_changed) {
  std::string result;
  result += workspace_changed ? " workspace_changed=1" : " workspace_changed=0";
  result += formal_changed ? " formal_changed=1" : " formal_changed=0";
  result += trace_changed ? " trace_changed=1" : " trace_changed=0";
  result += readonly_changed ? " readonly_changed=1" : " readonly_changed=0";
  result += tails_intact ? " tails_intact=1" : " tails_intact=0";
  result += mxcsr_changed ? " mxcsr_changed=1" : " mxcsr_changed=0";
  return result;
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<const T> values, std::size_t width) {
  result += " ; ";
  result += name;
  result += '=';
  char text[17];
  for (const auto value : values) {
    const auto encoded = static_cast<std::uint64_t>(value);
    std::snprintf(text, sizeof text, width == 2 ? "%02llx" : "%04llx",
                  static_cast<unsigned long long>(encoded));
    result += text;
  }
}

std::string error_response(std::string_view kind, bool workspace_changed,
                           bool formal_changed, bool trace_changed,
                           bool readonly_changed, bool tails_intact) {
  std::string result(kVersion);
  result += " err ";
  result += kind;
  result += sentinels(workspace_changed, formal_changed, trace_changed,
                      readonly_changed, tails_intact, false);
  return result;
}

std::string run_request(Request& request) {
  const Shape& shape = request.shape;
  Arena arena(request);

  const bool public_call =
      shape == Shape{kPublicDim, kPublicHead, kPublicIndex} && !request.trace &&
      request.variant == "correct" && request.budget == kDefaultBudget;

  attn::Ratio1KvRows work_rows = arena.workset(!public_call);
  attn::Ratio1KvRows out_rows = arena.outset(!public_call);
  attn::Ratio1KvWorkspace work = arena.workspace(!public_call);
  detail::Ratio1KvTrace trace = arena.trace(!public_call);

  if (request.variant == "short-out") {
    if (!out_rows.main_packed.empty())
      out_rows.main_packed =
          out_rows.main_packed.first(out_rows.main_packed.size() - 1);
  } else if (request.variant == "alias-work") {
    work.projected_bf16 = work.latent_bf16;
  }
  work.staged = work_rows;

  const Request before_request = request;
  const Arena before = arena;

  const unsigned before_csr = _mm_getcsr();
  std::string kind;
  attn::Ratio1KvResult result{};
  bool succeeded = false;
  try {
    if (public_call) {
      result = attn::ratio1_kv(
          std::span<const std::uint16_t>(request.x), request.position,
          attn::Ratio1KvParams{
              std::span<const std::uint16_t>(request.wkv),
              std::span<const std::uint16_t>(request.norm),
              std::span<const std::uint16_t>(request.wk),
              std::span<const std::uint16_t>(request.k_norm)},
          arena.workspace(false), arena.outset(false));
    } else if (request.trace) {
      result = detail::trace_ratio1_kv(
          std::span<const std::uint16_t>(request.x), request.position,
          attn::Ratio1KvParams{
              std::span<const std::uint16_t>(request.wkv),
              std::span<const std::uint16_t>(request.norm),
              std::span<const std::uint16_t>(request.wk),
              std::span<const std::uint16_t>(request.k_norm)},
          work, out_rows, trace, arena.shape_value<detail::Ratio1KvShape>(),
          request.budget);
    } else {
      result = detail::evaluate_ratio1_kv(
          std::span<const std::uint16_t>(request.x), request.position,
          attn::Ratio1KvParams{
              std::span<const std::uint16_t>(request.wkv),
              std::span<const std::uint16_t>(request.norm),
              std::span<const std::uint16_t>(request.wk),
              std::span<const std::uint16_t>(request.k_norm)},
          work, out_rows, nullptr,
          arena.shape_value<detail::Ratio1KvShape>(), request.budget);
    }
    succeeded = true;
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from ratio-1 production");
  }

  if (_mm_getcsr() != before_csr) die("ratio-1 call changed MXCSR");

  const bool readonly_changed =
      request.x != before_request.x || request.wkv != before_request.wkv ||
      request.norm != before_request.norm || request.wk != before_request.wk ||
      request.k_norm != before_request.k_norm;
  const bool workspace_changed = !arena.workspace_equal(before);
  const bool formal_changed = !arena.output_equal(before);
  const bool trace_changed = request.trace && !arena.trace_equal(before);
  const bool tails_intact = arena.tails_intact();

  if (!succeeded) {
    if (request.variant != "correct" && kind != "invalid_argument")
      die("rejection variant raised a non-external error kind");
    if (readonly_changed) die("failure changed read-only materials");
    if (!tails_intact) die("failure wrote a protected tail");
    if (formal_changed) die("failure changed formal outputs");
    if (trace_changed) die("failure changed trace observations");
    if (request.variant != "correct" && workspace_changed)
      die("external rejection changed the workspace");
    return error_response(kind, workspace_changed, formal_changed,
                          trace_changed, readonly_changed, tails_intact);
  }

  if (request.variant != "correct")
    die("rejection variant unexpectedly succeeded");
  if (readonly_changed) die("successful call changed read-only materials");
  if (!tails_intact) die("successful call wrote a protected tail");

  const auto effective = arena.outset(true);
  if (result.main_packed.data() != effective.main_packed.data() ||
      result.main_packed.size() != effective.main_packed.size())
    die("returned main_packed descriptor does not borrow the formal output");
  if (result.main_scales.data() != effective.main_scales.data() ||
      result.main_scales.size() != effective.main_scales.size())
    die("returned main_scales descriptor does not borrow the formal output");
  if (result.index_packed.data() != effective.index_packed.data() ||
      result.index_packed.size() != effective.index_packed.size())
    die("returned index_packed descriptor does not borrow the formal output");
  if (result.index_scales.data() != effective.index_scales.data() ||
      result.index_scales.size() != effective.index_scales.size())
    die("returned index_scales descriptor does not borrow the formal output");

  std::string response(kVersion);
  response += " ok n=";
  response += std::to_string(result.main_packed.size());
  response += sentinels(workspace_changed, formal_changed, trace_changed,
                        readonly_changed, tails_intact, false);
  response += " ; position=";
  response += std::to_string(result.position);
  segment(response, "main_packed", result.main_packed, 2);
  segment(response, "main_scales", result.main_scales, 2);
  segment(response, "index_packed", result.index_packed, 2);
  segment(response, "index_scales", result.index_scales, 2);
  if (request.trace) {
    segment(response, "latent_bf16",
            std::span<const std::uint16_t>(trace.latent_bf16.data(),
                                           shape.head),
            4);
    segment(response, "main_rotated_bf16",
            std::span<const std::uint16_t>(trace.main_rotated_bf16.data(),
                                           shape.head),
            4);
    segment(response, "index_projected_bf16",
            std::span<const std::uint16_t>(
                trace.index_projected_bf16.data(), shape.index),
            4);
    segment(response, "index_normalized_bf16",
            std::span<const std::uint16_t>(
                trace.index_normalized_bf16.data(), shape.index),
            4);
    segment(response, "index_rotated_bf16",
            std::span<const std::uint16_t>(trace.index_rotated_bf16.data(),
                                           shape.index),
            4);
  }
  return response;
}

}  // namespace

int main(int argc, char**) {
  if (argc != 1) die("unknown argument");

  const unsigned initial = _mm_getcsr();
  std::ios::sync_with_stdio(false);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (line.size() > kMaxRequestBytes) die("request too large");
    lines.push_back(line);
  }

  for (const std::string& request_line : lines) {
    const unsigned before = _mm_getcsr();
    Request request = parse(request_line);
    std::string response = run_request(request);
    if (_mm_getcsr() != before) die("request changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  if (_mm_getcsr() != initial) die("process changed MXCSR");
  return std::cout ? 0 : 2;
}
