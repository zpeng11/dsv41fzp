// P0053 production compressed-attention runtime executor. Test protocol only.
//
// One request advances one token through the public runtime state. The public
// full-model ordinary path calls the public entry; bounded private shapes,
// trace requests and numeric probes call the private same-core entry. The
// composition is never reimplemented here. A numeric rejection answers
// "err <kind>". --mxcsr=<mode> and --status=<hex flags> set the floating-point
// environment for every request; a request that changes MXCSR exits non-zero.

#include "df/attn/compressed_attention_runtime.h"
#include "compressed_attention_runtime_detail.h"
#include "compressed_attention_runtime_fixture.h"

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
namespace core = df::core;
namespace detail = df::attn::detail;
using runtime_test::Fixture;
using runtime_test::Shape;

constexpr std::string_view kVersion = "compressed-attention-runtime-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{1} << 30;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "compressed_attention_runtime_exec: " << message << '\n';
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

std::size_t size_number(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<std::size_t>::max())
    die("number exceeds size_t");
  return static_cast<std::size_t>(value);
}

unsigned unsigned_number(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<unsigned>::max())
    die("number exceeds unsigned");
  return static_cast<unsigned>(value);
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
  if (text.size() != count * width)
    die("payload length does not match shape, state and capacity");
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too wide");
    values[index] = static_cast<T>(value);
  }
}

Shape parse_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 8) die("shape needs D,R,A,L,G,O,H,I");
  std::array<std::size_t, 8> values{};
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::uint64_t value = number(parts[index], 10);
    if (value == 0 || value > std::numeric_limits<std::size_t>::max())
      die("shape dimension is out of range");
    values[index] = static_cast<std::size_t>(value);
  }
  const Shape shape{values[0], values[1], values[2], values[3],
                    values[4], values[5], values[6], values[7]};
  const bool public_shape =
      shape == Shape{attn::kCompressedAttentionDim,
                     attn::kCompressedAttentionQRank,
                     attn::kCompressedAttentionHeads,
                     attn::kCompressedAttentionHeadDim,
                     attn::kCompressedAttentionGroups,
                     attn::kCompressedAttentionORank,
                     attn::kCompressedAttentionIndexHeads,
                     attn::kCompressedAttentionIndexHeadDim};
  const bool private_shape =
      shape.dim == 32 && shape.q_rank == 32 &&
      (shape.head_dim == 64 || shape.head_dim == 96) &&
      shape.o_rank == 32 &&
      (shape.index_head_dim == 64 || shape.index_head_dim == 96) &&
      (shape.heads == 1 || shape.heads == 2) &&
      (shape.groups == 1 || shape.groups == 2) &&
      (shape.index_heads == 1 || shape.index_heads == 2);
  if (!public_shape && !private_shape)
    die("shape is outside the test protocol");
  if (shape.dim % 32 || shape.q_rank % 32 || shape.head_dim % 32 ||
      shape.index_head_dim % 32 || shape.head_dim < core::kRopeDim ||
      shape.index_head_dim < core::kRopeDim ||
      (shape.heads * shape.head_dim) % 32 ||
      (shape.heads * shape.head_dim) % shape.groups ||
      (shape.groups * shape.o_rank) % 32)
    die("shape violates component divisibility");
  return shape;
}

constexpr std::array<std::string_view, 11> kVariants = {{
    "correct", "bad-input", "bad-pending", "bad-pending-phase",
    "bad-history", "bad-scale", "bad-index-scale", "bad-sink",
    "bad-weight", "runtime-failure", "exhaust",
}};

bool is_variant(std::string_view value) {
  return std::find(kVariants.begin(), kVariants.end(), value) != kVariants.end();
}

struct Request {
  Shape shape;
  std::uint32_t position = 0;
  bool trace = false;
  std::string variant = "correct";
  std::size_t capacity_rows = 0;
  unsigned budget = 12288;
  std::array<std::string_view, 28> payload{};
};

constexpr std::array<std::string_view, 28> kPayloadNames = {{
    "input", "pending_kv", "pending_score", "main_packed", "main_scales",
    "index_packed", "index_scales", "swa",
    "compressor_wkv", "compressor_wgate", "compressor_norm",
    "kv_wk", "kv_k_norm", "q_norm", "kv_norm", "index_weights",
    "wq_a_codes", "wq_a_scales", "wq_b_codes", "wq_b_scales",
    "wkv_codes", "wkv_scales", "wo_b_codes", "wo_b_scales", "wo_a",
    "index_wq_b_codes", "index_wq_b_scales", "sink",
}};

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 8 ||
      header[0] != kVersion || header[1] != "op=step")
    die("expected one runtime-v1 step header");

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
  if (!header[6].starts_with("capacity=")) die("missing capacity");
  request.capacity_rows = size_number(header[6].substr(9));
  if (!header[7].starts_with("budget=")) die("missing budget");
  request.budget = unsigned_number(header[7].substr(7));

  const auto segments = split(line.substr(payload_at + 3), " ; ");
  if (segments.size() != kPayloadNames.size())
    die("payload segment count differs");
  for (std::size_t index = 0; index < segments.size(); ++index) {
    const auto equal = segments[index].find('=');
    if (equal == std::string_view::npos) die("malformed payload segment");
    if (segments[index].find('=', equal + 1) != std::string_view::npos)
      die("malformed payload segment");
    if (segments[index].substr(0, equal) != kPayloadNames[index])
      die("payload segments are out of order");
    request.payload[index] = segments[index].substr(equal + 1);
  }
  return request;
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<const T> values, std::size_t width) {
  using U = std::make_unsigned_t<T>;
  result += " ; ";
  result += name;
  result += '=';
  char text[17];
  for (const auto value : values) {
    const auto encoded = static_cast<std::uint64_t>(static_cast<U>(value));
    std::snprintf(text, sizeof text,
                  width == 2 ? "%02llx" : width == 4 ? "%04llx" : "%08llx",
                  static_cast<unsigned long long>(encoded));
    result += text;
  }
}

template <class T>
void assign(std::string_view text, std::vector<T>& values, std::size_t count,
            std::size_t width) {
  parse_contiguous(text, values, count, width);
}

template <class T>
void assign_prefix(std::string_view text, std::vector<T>& values,
                   std::size_t count, std::size_t width) {
  if (count > values.size()) die("state capacity is shorter than its prefix");
  if (text.size() != count * width)
    die("payload length does not match shape, state and capacity");
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too wide");
    values[index] = static_cast<T>(value);
  }
}

void load_payload(const Request& request, Fixture& fixture,
                  std::size_t capacity_rows) {
  const auto& p = request.payload;
  const std::size_t dim = request.shape.dim;
  const std::size_t q_rank = request.shape.q_rank;
  const std::size_t heads = request.shape.heads;
  const std::size_t head_dim = request.shape.head_dim;
  const std::size_t groups = request.shape.groups;
  const std::size_t o_rank = request.shape.o_rank;
  const std::size_t index_heads = request.shape.index_heads;
  const std::size_t index_head_dim = request.shape.index_head_dim;
  const std::size_t qcount = heads * head_dim;
  const std::size_t local_rows =
      std::min<std::size_t>(request.position, attn::kCompressedAttentionWindow - 1);
  const std::size_t middle = groups * o_rank;

  assign(p[0], fixture.input, dim, 4);
  assign_prefix(p[1], fixture.pending_kv, head_dim, 8);
  assign_prefix(p[2], fixture.pending_score, head_dim, 8);
  assign(p[3], fixture.main_packed, capacity_rows * head_dim / 2, 2);
  assign(p[4], fixture.main_scales, capacity_rows * head_dim / 16, 2);
  assign(p[5], fixture.index_packed, capacity_rows * index_head_dim / 2, 2);
  assign(p[6], fixture.index_scales, capacity_rows * index_head_dim / 32, 2);
  assign_prefix(p[7], fixture.swa, local_rows * head_dim, 4);
  assign(p[8], fixture.compressor_work.wkv, head_dim * dim, 4);
  assign(p[9], fixture.compressor_work.wgate, head_dim * dim, 4);
  assign(p[10], fixture.compressor_work.norm, head_dim, 4);
  assign(p[11], fixture.compressed_kv_work.wk, index_head_dim * head_dim, 4);
  assign(p[12], fixture.compressed_kv_work.norm, index_head_dim, 4);
  assign(p[13], fixture.attention.q_norm_weight, q_rank, 4);
  assign(p[14], fixture.attention.kv_norm_weight, head_dim, 4);
  assign(p[15], fixture.attention.index_weights_proj, index_heads * dim, 4);
  assign(p[16], fixture.attention.wq_a_codes, q_rank * dim, 2);
  assign(p[17], fixture.attention.wq_a_scales, (q_rank / 32) * (dim / 32), 2);
  assign(p[18], fixture.attention.wq_b_codes, qcount * q_rank, 2);
  assign(p[19], fixture.attention.wq_b_scales, (qcount / 32) * (q_rank / 32), 2);
  assign(p[20], fixture.attention.wkv_codes, head_dim * dim, 2);
  assign(p[21], fixture.attention.wkv_scales, (head_dim / 32) * (dim / 32), 2);
  assign(p[22], fixture.attention.wo_b_codes, dim * middle, 2);
  assign(p[23], fixture.attention.wo_b_scales, (dim / 32) * (middle / 32), 2);
  assign(p[24], fixture.attention.wo_a_weight, o_rank * qcount, 4);
  assign(p[25], fixture.attention.index_wq_b_codes,
         index_heads * index_head_dim * q_rank, 2);
  assign(p[26], fixture.attention.index_wq_b_scales,
         (index_heads * index_head_dim / 32) * (q_rank / 32), 2);
  assign(p[27], fixture.attention.sink, heads, 8);
  fixture.rebind_state();
}

void inject_variant(const Request& request, Fixture& fixture) {
  const auto& variant = request.variant;
  if (variant == "bad-input") {
    fixture.input[0] = 0x7F80u;
  } else if (variant == "bad-pending") {
    fixture.pending_kv[0] = 0x7F800000u;
  } else if (variant == "bad-pending-phase") {
    fixture.pending_kv[0] = request.position % 2 == 0 ? 0x3F800000u
                                                      : 0x7F800000u;
  } else if (variant == "bad-history") {
    if (!fixture.swa.empty()) fixture.swa[0] = 0x7F80u;
    else if (!fixture.main_scales.empty()) fixture.main_scales[0] = 0;
    else fixture.attention.q_norm_weight[0] = 0x7F80u;
  } else if (variant == "bad-scale") {
    if (!fixture.main_scales.empty()) fixture.main_scales[0] = 0;
    else if (!fixture.index_scales.empty()) fixture.index_scales[0] = 0;
    else fixture.attention.q_norm_weight[0] = 0x7F80u;
  } else if (variant == "bad-index-scale") {
    if (!fixture.index_scales.empty()) fixture.index_scales[0] = 0xFFu;
    else fixture.attention.index_wq_b_scales[0] = 0x7Fu;
  } else if (variant == "bad-sink") {
    fixture.attention.sink[0] = 0x7F800000u;
  } else if (variant == "bad-weight") {
    fixture.attention.wq_a_codes[0] = 0x7Fu;
  } else if (variant == "runtime-failure") {
    // Keep the Compressor input and its own weights legal so the runtime
    // reaches the downstream attention core and fails there, not earlier.
    std::fill(fixture.attention.wq_a_codes.begin(),
              fixture.attention.wq_a_codes.end(), std::uint8_t{0x7E});
    std::fill(fixture.attention.wq_a_scales.begin(),
              fixture.attention.wq_a_scales.end(), std::uint8_t{0xFE});
    std::fill(fixture.attention.wkv_codes.begin(),
              fixture.attention.wkv_codes.end(), std::uint8_t{0x7E});
    std::fill(fixture.attention.wkv_scales.begin(),
              fixture.attention.wkv_scales.end(), std::uint8_t{0xFE});
  }
}

std::string run_request(Request& request) {
  if (request.position >= core::kRopeContext)
    die("position is outside the model context");
  const std::size_t visible_rows =
      (static_cast<std::size_t>(request.position) + 1) / 2;
  const std::size_t effective_capacity =
      request.capacity_rows == 0 ? visible_rows : request.capacity_rows;
  if (effective_capacity < visible_rows)
    die("state capacity is shorter than the visible rows");

  Fixture fixture(request.shape, request.position, effective_capacity);
  load_payload(request, fixture, effective_capacity);

  attn::CompressedAttentionRuntimeState& state = fixture.state;
  attn::CompressedAttentionRuntimeParams params = fixture.params();
  attn::CompressedAttentionRuntimeWorkspace work = fixture.workspace();
  std::span<std::uint16_t> hidden = fixture.hidden_prefix();
  std::span<std::uint16_t> current_kv = fixture.current_prefix();
  detail::CompressedAttentionRuntimeTrace trace_value{};
  if (request.trace)
    trace_value =
        fixture.template trace<detail::CompressedAttentionRuntimeTrace>();

  inject_variant(request, fixture);
  const std::vector<std::uint16_t> latent_before =
      request.trace ? fixture.t_latent : std::vector<std::uint16_t>{};

  const bool public_call =
      request.shape == Shape{attn::kCompressedAttentionDim,
                             attn::kCompressedAttentionQRank,
                             attn::kCompressedAttentionHeads,
                             attn::kCompressedAttentionHeadDim,
                             attn::kCompressedAttentionGroups,
                             attn::kCompressedAttentionORank,
                             attn::kCompressedAttentionIndexHeads,
                             attn::kCompressedAttentionIndexHeadDim} &&
      !request.trace && request.variant == "correct" &&
      request.budget == 12288;

  unsigned budget = request.budget;
  if (request.variant == "exhaust") budget = 1;

  try {
    if (public_call) {
      attn::compressed_attention_step(
          fixture.input_span(), request.position, state, params, work, hidden,
          current_kv);
    } else {
      detail::evaluate_compressed_attention_step(
          fixture.input_span(), request.position, state, params, work, hidden,
          current_kv, request.trace ? &trace_value : nullptr,
          fixture.template shape_value<detail::CompressedAttentionShape>(),
          budget);
    }
  } catch (const std::overflow_error&) {
    return std::string(kVersion) + " err overflow_error";
  } catch (const std::invalid_argument&) {
    return std::string(kVersion) + " err invalid_argument";
  } catch (const std::runtime_error&) {
    return std::string(kVersion) + " err runtime_error";
  }

  if (request.variant != "correct")
    die("probe variant unexpectedly succeeded");
  if (request.trace && request.position % 2 == 0 &&
      fixture.t_latent != latent_before)
    die("even-position trace changed the latent observation span");

  const bool tail_intact = fixture.tails_intact();
  const auto state_main = state.compressed.main_packed.first(
      fixture.next_rows * fixture.shape.head_dim / 2);
  const auto state_main_scales = state.compressed.main_scales.first(
      fixture.next_rows * fixture.shape.head_dim / 16);
  const auto state_index = state.compressed.index_packed.first(
      fixture.next_rows * fixture.shape.index_head_dim / 2);
  const auto state_index_scales = state.compressed.index_scales.first(
      fixture.next_rows * fixture.shape.index_head_dim / 32);
  const auto state_swa = state.swa_bf16.first(
      fixture.local_rows_after * fixture.shape.head_dim);

  std::string result(kVersion);
  result += " ok";
  const std::array<std::uint32_t, 1> state_position{state.next_position};
  segment(result, "state_position", std::span<const std::uint32_t>(
                                        state_position.data(),
                                        state_position.size()), 8);
  segment(result, "pending_kv", std::span<const std::uint32_t>(
                                    state.pending_kv_bits.data(),
                                    state.pending_kv_bits.size()), 8);
  segment(result, "pending_score", std::span<const std::uint32_t>(
                                       state.pending_score_bits.data(),
                                       state.pending_score_bits.size()), 8);
  segment(result, "main_packed", std::span<const std::uint8_t>(state_main), 2);
  segment(result, "main_scales",
          std::span<const std::uint8_t>(state_main_scales), 2);
  segment(result, "index_packed",
          std::span<const std::uint8_t>(state_index), 2);
  segment(result, "index_scales",
          std::span<const std::uint8_t>(state_index_scales), 2);
  segment(result, "swa", std::span<const std::uint16_t>(state_swa), 4);
  segment(result, "hidden", std::span<const std::uint16_t>(hidden), 4);
  segment(result, "current_kv", std::span<const std::uint16_t>(current_kv), 4);
  if (request.trace) {
    const std::size_t latent_size =
        request.position % 2 == 0 ? 0 : request.shape.head_dim;
    segment(result, "latent",
            std::span<const std::uint16_t>(trace_value.latent_bf16.data(),
                                           latent_size), 4);
    segment(result, "selected",
            std::span<const std::int32_t>(trace_value.selected.data(),
                                          fixture.selected_rows), 8);
  }
  result += tail_intact ? " ; tail=1" : " ; tail=0";
  return result;
}

unsigned csr(std::string_view name) {
  const unsigned value = (_mm_getcsr() & ~0xE07Fu) | 0x1F80u;
  if (name == "default") return value;
  if (name == "up") return value | 0x4000u;
  if (name == "down") return value | 0x2000u;
  if (name == "zero") return value | 0x6000u;
  if (name == "ftz") return value | 0x8000u;
  if (name == "daz") return value | 0x0040u;
  if (name == "ftz_daz") return value | 0x8040u;
  die("unknown MXCSR mode");
}

}  // namespace

int main(int argc, char** argv) {
  std::string_view mode = "default";
  unsigned status = 0;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    if (argument.starts_with("--mxcsr=")) {
      mode = argument.substr(8);
    } else if (argument.starts_with("--status=")) {
      const std::uint64_t value = number(argument.substr(9), 16);
      if (value & ~0x3Fu) die("status exceeds MXCSR flags");
      status = static_cast<unsigned>(value);
    } else {
      die("unknown argument");
    }
  }
  const unsigned initial = csr(mode) | status;
  _mm_setcsr(initial);

  std::ios::sync_with_stdio(false);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (line.size() > kMaxRequestBytes) die("request too large");
    Request request = parse(line);
    const std::string response = run_request(request);
    if (_mm_getcsr() != initial) die("request changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
