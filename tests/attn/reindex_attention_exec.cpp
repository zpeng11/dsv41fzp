// P0059 production Reindex main-attention executor. Test protocol only.
//
// One request evaluates one explicit-history, explicit-pool single-token
// Reindex attention call. Bounded private shapes call the private same-core
// entry; the public full-model ordinary path calls the public official entry.
// Composition, pool validation, selection ownership and commit order are never
// reimplemented here.
//
// Wire `reindex-attention-v1`:
//   request : reindex-attention-v1 op=evaluate shape=DxRxAxLxGxOxIxJ
//             position=<u32> pool_position=<u32> pool_visible=<u32>
//             trace=<0|1> variant=<name> budget=<u32>
//             " : " 21 named contiguous lowercase-hex payloads plus `blocks`.
//   success : reindex-attention-v1 ok n=<selected> <six fixed flags>
//             ; hidden ; current_kv ; selected ; selection_position ;
//             selection_visible [ ; qr ; rotated_q ; candidates ; indices ;
//             attention ; inverse ]
//   error   : reindex-attention-v1 err <kind> <six fixed flags> (no payload).
// A library rejection is a completed response (process rc 0). Protocol,
// executor and unexpected-exception faults exit 2 with empty stdout.
//
// The `guarded-history` variant places the four large history payloads in
// end-aligned mmap regions whose following page is PROT_NONE, so a read past
// the declared prefix (including the absent latest-block tail) faults in the
// native process rather than being silently served by padded storage.

#include "df/attn/reindex_attention.h"
#include "reindex_attention_detail.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include <xmmintrin.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

namespace attn = df::attn;
namespace core = df::core;
namespace detail = df::attn::detail;

constexpr std::string_view kVersion = "reindex-attention-v1";
constexpr std::size_t kMaxRequestBytes = std::size_t{1} << 30;
constexpr std::size_t kPad = 2;
constexpr std::uint8_t kFill8 = 0xA5u;
constexpr std::uint16_t kFill16 = 0xA5A5u;
constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;
constexpr std::int32_t kFillI32 = static_cast<std::int32_t>(0x5A5A5A5Au);
constexpr std::size_t kSparseBlock = attn::kAttentionBlock;
constexpr std::size_t kBlock = attn::kCandidateBlockSize;
constexpr std::size_t kBlockCap = attn::kCandidateTopkBlocks;
constexpr std::size_t kWindow = attn::kReindexAttentionWindow;
constexpr std::size_t kTopk = attn::kReindexAttentionTopk;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "reindex_attention_exec: " << message << '\n';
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
    die("payload length does not match shape, position and capacity");
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too wide");
    values[index] = static_cast<T>(value);
  }
}

template <class T>
void parse_unknown(std::string_view text, std::vector<T>& values,
                   std::size_t width) {
  if (text.size() % width != 0) die("payload is not a whole number of items");
  parse_contiguous(text, values, text.size() / width, width);
}

void parse_int32_unknown(std::string_view text,
                         std::vector<std::int32_t>& values) {
  if (text.size() % 8 != 0) die("block payload is not a whole number of items");
  values.resize(text.size() / 8);
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::uint64_t raw = hex_token(text.substr(index * 8, 8), 8);
    values[index] = static_cast<std::int32_t>(
        static_cast<std::uint32_t>(raw));
  }
}

struct Shape {
  std::size_t dim = 0, q_rank = 0, heads = 0, head_dim = 0, groups = 0,
              o_rank = 0, index_heads = 0, index_head_dim = 0;

  bool operator==(const Shape&) const = default;
};

Shape parse_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 8) die("shape needs D,R,A,L,G,O,I,J");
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
      shape == Shape{attn::kReindexAttentionDim,
                     attn::kReindexAttentionQRank,
                     attn::kReindexAttentionHeads,
                     attn::kReindexAttentionHeadDim,
                     attn::kReindexAttentionGroups,
                     attn::kReindexAttentionORank,
                     attn::kReindexAttentionIndexHeads,
                     attn::kReindexAttentionIndexHeadDim};
  const bool private_shape =
      shape.dim == 32 && shape.q_rank == 32 &&
      (shape.heads == 1 || shape.heads == 2) &&
      (shape.head_dim == 64 || shape.head_dim == 96) && shape.groups == 2 &&
      shape.o_rank == 32 &&
      (shape.index_heads == 1 || shape.index_heads == 2) &&
      (shape.index_head_dim == 64 || shape.index_head_dim == 96);
  if (!public_shape && !private_shape)
    die("shape is outside the test protocol");
  if (shape.dim % 32 || shape.q_rank % 32 || shape.head_dim % 32 ||
      shape.index_head_dim % 32 || shape.head_dim < core::kRopeDim ||
      shape.index_head_dim < core::kRopeDim ||
      (shape.heads * shape.head_dim) % 32 ||
      (shape.heads * shape.head_dim) % shape.groups ||
      (shape.groups * shape.o_rank) % 32 ||
      (shape.index_heads * shape.index_head_dim) % 32)
    die("shape violates component divisibility");
  return shape;
}

constexpr std::array<std::string_view, 18> kRejectVariants = {{
    "bad-input",
    "bad-history",
    "bad-scale",
    "bad-index-scale",
    "bad-sink",
    "bad-weight",
    "bad-position",
    "bad-metadata",
    "bad-pool-position",
    "bad-pool-visible",
    "bad-pool-count",
    "bad-pool-duplicate",
    "bad-pool-descending",
    "bad-pool-out-of-range",
    "bad-pool-negative",
    "bad-pool-latest",
    "bad-pool-main-scale",
    "bad-pool-index-scale",
}};

constexpr std::array<std::string_view, 6> kCapacityVariants = {{
    "short-hidden", "short-current", "short-selected", "alias-work",
    "alias-selected", "alias-out",
}};

constexpr std::array<std::string_view, 3> kRuntimeVariants = {{
    "late-failure", "runtime-failure", "exhaust",
}};

bool is_reject_variant(std::string_view value) {
  return std::find(kRejectVariants.begin(), kRejectVariants.end(), value) !=
         kRejectVariants.end();
}

bool is_variant(std::string_view value) {
  return value == "correct" || value == "guarded-history" ||
         is_reject_variant(value) ||
         std::find(kCapacityVariants.begin(), kCapacityVariants.end(), value) !=
             kCapacityVariants.end() ||
         std::find(kRuntimeVariants.begin(), kRuntimeVariants.end(), value) !=
             kRuntimeVariants.end();
}

struct Request {
  Shape shape;
  std::uint32_t position = 0;
  std::uint32_t pool_position = 0;
  std::uint32_t pool_visible = 0;
  bool trace = false;
  std::string variant = "correct";
  unsigned budget = 12288;
  std::array<std::string_view, 22> payload{};
};

constexpr std::array<std::string_view, 22> kPayloadNames = {{
    "input", "swa", "main_packed", "main_scales", "index_packed",
    "index_scales", "q_norm", "kv_norm", "index_weights", "wq_a_codes",
    "wq_a_scales", "wq_b_codes", "wq_b_scales", "wkv_codes", "wkv_scales",
    "wo_b_codes", "wo_b_scales", "wo_a", "index_wq_b_codes",
    "index_wq_b_scales", "sink", "blocks",
}};

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 9 || header[0] != kVersion ||
      header[1] != "op=evaluate")
    die("expected one reindex-attention-v1 evaluate header");

  Request request;
  if (!header[2].starts_with("shape=")) die("missing shape");
  request.shape = parse_shape(header[2].substr(6));
  if (!header[3].starts_with("position=")) die("missing position");
  request.position = uint32_number(header[3].substr(9));
  if (!header[4].starts_with("pool_position=")) die("missing pool_position");
  request.pool_position = uint32_number(header[4].substr(14));
  if (!header[5].starts_with("pool_visible=")) die("missing pool_visible");
  request.pool_visible = uint32_number(header[5].substr(13));
  if (!header[6].starts_with("trace=")) die("missing trace");
  const auto trace_text = header[6].substr(6);
  if (trace_text == "0") request.trace = false;
  else if (trace_text == "1") request.trace = true;
  else die("trace must be 0 or 1");
  if (!header[7].starts_with("variant=")) die("missing variant");
  request.variant = std::string(header[7].substr(8));
  if (!is_variant(request.variant)) die("unknown variant");
  if (!header[8].starts_with("budget=")) die("missing budget");
  request.budget = unsigned_number(header[8].substr(7));
  if (request.variant == "guarded-history" && request.trace)
    die("guarded-history must be ordinary");

  const auto segments = split(line.substr(payload_at + 3), " ; ");
  if (segments.size() != kPayloadNames.size())
    die("payload needs twenty-two segments");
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
  using Value = std::remove_const_t<T>;
  using U = std::make_unsigned_t<Value>;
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

constexpr std::array<std::string_view, 6> kFlagNames = {{
    "workspace_changed", "formal_changed", "trace_changed",
    "readonly_changed", "tail_intact", "mxcsr_changed",
}};

std::string flags(bool workspace_changed, bool formal_changed,
                  bool trace_changed, bool readonly_changed, bool tail_intact,
                  bool mxcsr_changed) {
  const std::array<int, 6> values = {
      workspace_changed ? 1 : 0, formal_changed ? 1 : 0,
      trace_changed ? 1 : 0, readonly_changed ? 1 : 0,
      tail_intact ? 1 : 0, mxcsr_changed ? 1 : 0};
  std::string result;
  for (std::size_t index = 0; index < values.size(); ++index) {
    result += ' ';
    result += kFlagNames[index];
    result += values[index] ? "=1" : "=0";
  }
  return result;
}

// One complete arena. Vectors carry padded sentinels; descriptors handed to the
// core always describe the effective prefixes only, so a guarded tail write is
// visible after the call.
class Arena {
 public:
  Shape shape;
  std::uint32_t position;
  std::uint32_t pool_position;
  std::uint32_t pool_visible;
  std::size_t rows, local_rows, source_rows, selected_rows, slots;
  std::size_t block_count, pool_block_count, pool_slots_capacity;
  std::size_t qcount, middle, index_width, sparse_rows;

  std::vector<std::uint16_t> input, swa, q_norm, kv_norm, index_weights, wo_a;
  std::vector<std::uint32_t> sink;
  std::vector<std::uint8_t> main_packed, main_scales, index_packed, index_scales;
  std::vector<std::int32_t> pool_blocks;

  std::vector<std::uint8_t> wq_a_codes, wq_a_scales, wq_b_codes, wq_b_scales;
  std::vector<std::uint8_t> wkv_codes, wkv_scales, wo_b_codes, wo_b_scales;
  std::vector<std::uint8_t> index_wq_b_codes, index_wq_b_scales;

  std::vector<std::uint8_t> q_a_codes, q_a_scales, q_b_codes, q_b_scales;
  std::vector<std::uint8_t> kv_linear_codes, kv_linear_scales;
  std::vector<std::uint32_t> q_norm_normalized, q_norm_weighted;
  std::vector<std::uint32_t> kv_norm_normalized, kv_norm_weighted;
  std::vector<std::uint16_t> q_a_bf16, inner_qr_bf16, kv_projected_bf16;
  std::vector<std::uint16_t> q_bf16, kv_bf16;

  std::vector<std::uint16_t> qr_bf16, projected_q_bf16, projected_kv_bf16;
  std::vector<std::uint32_t> forward_rope_bits, inverse_rope_bits;
  std::vector<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::vector<std::uint8_t> kv_codes, kv_scales;
  std::vector<std::uint16_t> work_current_kv_bf16;

  std::vector<std::uint8_t> index_q_codes, index_q_scales;
  std::vector<std::uint32_t> index_weights_accumulator;
  std::vector<std::uint32_t> index_q_rope_bits;
  std::vector<std::uint16_t> index_q_projected, index_q_rotated;
  std::vector<std::uint16_t> index_q_reconstructed;
  std::vector<std::uint8_t> index_q_packed, index_q_scales_packed;
  std::vector<std::uint16_t> index_weights_projected, index_weights_scaled;
  std::vector<std::uint16_t> index_k_row, index_score;
  std::vector<std::uint16_t> pool_score;
  std::vector<std::int32_t> index_pool_slots, index_selected;

  std::vector<std::int32_t> work_selected;
  std::vector<std::uint16_t> candidates_bf16;
  std::vector<std::int32_t> indices;
  std::vector<std::uint32_t> score_bits, exp_bits, max_bits, rescale_bits;
  std::vector<std::uint32_t> block_sum_bits, running_sum_bits;
  std::vector<std::uint32_t> numerator_bits, normalized_bits;
  std::vector<std::uint32_t> sink_exp_bits, normalizer_bits;
  std::vector<std::uint16_t> weight_bf16;
  std::vector<std::uint16_t> attention_bf16, inverse_bf16;

  std::vector<std::uint32_t> wo_a_accumulator_bits;
  std::vector<std::uint16_t> wo_a_bf16;
  std::vector<std::uint8_t> wo_b_input_codes, wo_b_input_scales;
  std::vector<std::uint16_t> wo_b_result_bf16;
  std::vector<std::uint16_t> work_hidden_bf16;

  std::vector<std::uint16_t> out_hidden, out_current;
  std::vector<std::int32_t> out_selected;
  std::vector<std::uint16_t> t_qr, t_rotated_q, t_candidates;
  std::vector<std::int32_t> t_indices;
  std::vector<std::uint16_t> t_attention, t_inverse;

  Arena(const Shape& shape_, std::uint32_t position_,
        std::uint32_t pool_position_, std::uint32_t pool_visible_)
      : shape(shape_), position(position_), pool_position(pool_position_),
        pool_visible(pool_visible_) {
    rows = static_cast<std::size_t>(position_) + 1;
    local_rows = std::min<std::size_t>(position_, kWindow - 1);
    source_rows = local_rows + 1;
    selected_rows = std::min(kTopk, rows);
    block_count = (rows + kBlock - 1) / kBlock;
    pool_block_count = std::min(kBlockCap, block_count);
    const std::size_t latest = (rows - 1) / kBlock;
    pool_slots_capacity =
        (pool_block_count - 1) * kBlock + (rows - latest * kBlock);
    qcount = shape.heads * shape.head_dim;
    middle = shape.groups * shape.o_rank;
    index_width = shape.index_heads * shape.index_head_dim;
    slots = (position_ == 0 ? 1 : kWindow) + selected_rows;
    sparse_rows = (slots + kSparseBlock - 1) / kSparseBlock;
    allocate();
    reset();
  }

  attn::ReindexAttentionHistory history() const {
    return {std::span<const std::uint16_t>(swa.data(),
                                           local_rows * shape.head_dim),
            std::span<const std::uint8_t>(main_packed.data(),
                                          rows * shape.head_dim / 2),
            std::span<const std::uint8_t>(main_scales.data(),
                                          rows * shape.head_dim / 16),
            {std::span<const std::uint8_t>(index_packed.data(),
                                           rows * shape.index_head_dim / 2),
             std::span<const std::uint8_t>(index_scales.data(),
                                           rows * shape.index_head_dim / 32)}};
  }

  attn::CandidatePool pool() const {
    return {pool_position, static_cast<std::size_t>(pool_visible),
            std::span<const std::int32_t>(pool_blocks)};
  }

  attn::ReindexAttentionParams params() const {
    return {.projection = {{shape.q_rank, shape.dim, wq_a_codes, wq_a_scales},
                           {qcount, shape.q_rank, wq_b_codes, wq_b_scales},
                           {shape.head_dim, shape.dim, wkv_codes, wkv_scales},
                           q_norm,
                           kv_norm},
            .indexer = {{index_width, shape.q_rank, index_wq_b_codes,
                         index_wq_b_scales},
                        index_weights},
            .output_projection = {{shape.groups, shape.o_rank,
                                   qcount / shape.groups, wo_a},
                                  {shape.dim, middle, wo_b_codes, wo_b_scales}},
            .sink = sink};
  }

  attn::ReindexAttentionWorkspace workspace() {
    attn::ReindexAttentionWorkspace result{};
    result.projection = {
        {std::span<std::uint8_t>(q_a_codes.data(), shape.dim),
         std::span<std::uint8_t>(q_a_scales.data(), shape.dim / 32)},
        {std::span<std::uint8_t>(q_b_codes.data(), shape.q_rank),
         std::span<std::uint8_t>(q_b_scales.data(), shape.q_rank / 32)},
        {std::span<std::uint8_t>(kv_linear_codes.data(), shape.dim),
         std::span<std::uint8_t>(kv_linear_scales.data(), shape.dim / 32)},
        {std::span<std::uint32_t>(q_norm_normalized.data(), shape.q_rank),
         std::span<std::uint32_t>(q_norm_weighted.data(), shape.q_rank)},
        {std::span<std::uint32_t>(kv_norm_normalized.data(), shape.head_dim),
         std::span<std::uint32_t>(kv_norm_weighted.data(), shape.head_dim)},
        std::span<std::uint16_t>(q_a_bf16.data(), shape.q_rank),
        std::span<std::uint16_t>(inner_qr_bf16.data(), shape.q_rank),
        std::span<std::uint16_t>(kv_projected_bf16.data(), shape.head_dim),
        std::span<std::uint16_t>(q_bf16.data(), qcount),
        std::span<std::uint16_t>(kv_bf16.data(), shape.head_dim)};
    result.qr_bf16 = std::span<std::uint16_t>(qr_bf16.data(), shape.q_rank);
    result.projected_q_bf16 =
        std::span<std::uint16_t>(projected_q_bf16.data(), qcount);
    result.projected_kv_bf16 =
        std::span<std::uint16_t>(projected_kv_bf16.data(), shape.head_dim);
    result.forward_rope = {
        {std::span<std::uint32_t>(forward_rope_bits.data(),
                                  (shape.heads + 1) * core::kRopeDim)}};
    result.inverse_rope = {
        {std::span<std::uint32_t>(inverse_rope_bits.data(),
                                  shape.heads * core::kRopeDim)}};
    result.rotated_q_bf16 =
        std::span<std::uint16_t>(rotated_q_bf16.data(), qcount);
    result.rotated_kv_bf16 =
        std::span<std::uint16_t>(rotated_kv_bf16.data(), shape.head_dim);
    result.kv_codes = std::span<std::uint8_t>(kv_codes.data(), shape.head_dim);
    result.kv_scales =
        std::span<std::uint8_t>(kv_scales.data(), shape.head_dim / 32);
    result.current_kv_bf16 =
        std::span<std::uint16_t>(work_current_kv_bf16.data(),
                                 shape.head_dim);

    attn::ReindexIndexerWorkspace indexer{};
    indexer.q_projection = {
        std::span<std::uint8_t>(index_q_codes.data(), shape.q_rank),
        std::span<std::uint8_t>(index_q_scales.data(), shape.q_rank / 32)};
    indexer.weights_projection = {
        {std::span<std::uint32_t>(index_weights_accumulator.data(),
                                  shape.index_heads)}};
    indexer.q_rope = {
        {std::span<std::uint32_t>(index_q_rope_bits.data(), core::kRopeDim)}};
    indexer.q_projected_bf16 =
        std::span<std::uint16_t>(index_q_projected.data(), index_width);
    indexer.q_rotated_bf16 =
        std::span<std::uint16_t>(index_q_rotated.data(), index_width);
    indexer.q_reconstructed_bf16 =
        std::span<std::uint16_t>(index_q_reconstructed.data(), index_width);
    indexer.q_packed =
        std::span<std::uint8_t>(index_q_packed.data(), index_width / 2);
    indexer.q_scales =
        std::span<std::uint8_t>(index_q_scales_packed.data(),
                                index_width / 32);
    indexer.weights_projected_bf16 =
        std::span<std::uint16_t>(index_weights_projected.data(),
                                 shape.index_heads);
    indexer.weights_scaled_bf16 =
        std::span<std::uint16_t>(index_weights_scaled.data(),
                                 shape.index_heads);
    indexer.k_row_bf16 =
        std::span<std::uint16_t>(index_k_row.data(), shape.index_head_dim);
    indexer.pool_score_bf16 =
        std::span<std::uint16_t>(pool_score.data(), pool_slots_capacity);
    indexer.pool_slots =
        std::span<std::int32_t>(index_pool_slots.data(), pool_slots_capacity);
    indexer.selected =
        std::span<std::int32_t>(index_selected.data(), selected_rows);
    result.indexer = indexer;

    result.selected =
        std::span<std::int32_t>(work_selected.data(), selected_rows);
    result.candidates_bf16 =
        std::span<std::uint16_t>(candidates_bf16.data(),
                                 (source_rows + selected_rows) *
                                     shape.head_dim);
    result.indices = std::span<std::int32_t>(indices.data(), slots);
    result.attention = {
        .score_bits = {score_bits.data(), shape.heads * slots},
        .exp_bits = {exp_bits.data(), shape.heads * slots},
        .weight_bf16 = {weight_bf16.data(), shape.heads * slots},
        .max_bits = {max_bits.data(), shape.heads * sparse_rows},
        .rescale_bits = {rescale_bits.data(), shape.heads * sparse_rows},
        .block_sum_bits = {block_sum_bits.data(), shape.heads * sparse_rows},
        .running_sum_bits = {running_sum_bits.data(), shape.heads * sparse_rows},
        .numerator_bits = {numerator_bits.data(), qcount},
        .normalized_bits = {normalized_bits.data(), qcount},
        .sink_exp_bits = {sink_exp_bits.data(), shape.heads},
        .normalizer_bits = {normalizer_bits.data(), shape.heads}};
    result.attention_bf16 =
        std::span<std::uint16_t>(attention_bf16.data(), qcount);
    result.inverse_bf16 =
        std::span<std::uint16_t>(inverse_bf16.data(), qcount);
    result.output_projection = {
        {{wo_a_accumulator_bits.data(), middle}},
        {wo_a_bf16.data(), middle},
        {{wo_b_input_codes.data(), middle},
         {wo_b_input_scales.data(), middle / 32}},
        {wo_b_result_bf16.data(), shape.dim}};
    result.hidden_bf16 =
        std::span<std::uint16_t>(work_hidden_bf16.data(), shape.dim);
    return result;
  }

  attn::ReindexAttentionBuffers buffers() {
    return {std::span<std::uint16_t>(out_hidden.data(), shape.dim),
            std::span<std::uint16_t>(out_current.data(), shape.head_dim),
            std::span<std::int32_t>(out_selected.data(), selected_rows)};
  }

  detail::ReindexAttentionTrace trace() {
    return {std::span<std::uint16_t>(t_qr.data(), shape.q_rank),
            std::span<std::uint16_t>(t_rotated_q.data(), qcount),
            std::span<std::uint16_t>(t_candidates.data(),
                                     (source_rows + selected_rows) *
                                         shape.head_dim),
            std::span<std::int32_t>(t_indices.data(), slots),
            std::span<std::uint16_t>(t_attention.data(), qcount),
            std::span<std::uint16_t>(t_inverse.data(), qcount)};
  }

  template <class ShapeValue>
  ShapeValue shape_value() const {
    return {shape.dim, shape.q_rank, shape.heads, shape.head_dim,
            shape.groups, shape.o_rank, shape.index_heads,
            shape.index_head_dim};
  }

  std::span<const std::uint16_t> input_span() const {
    return {input.data(), shape.dim};
  }

  void reset() {
    for (auto* values :
         {&swa, &q_norm, &kv_norm, &index_weights, &wo_a, &q_a_bf16,
          &inner_qr_bf16, &kv_projected_bf16, &q_bf16, &kv_bf16, &qr_bf16,
          &projected_q_bf16, &projected_kv_bf16, &rotated_q_bf16,
          &rotated_kv_bf16, &work_current_kv_bf16, &index_q_projected,
          &index_q_rotated, &index_q_reconstructed, &index_weights_projected,
          &index_weights_scaled, &index_k_row, &index_score, &pool_score,
          &candidates_bf16, &weight_bf16, &attention_bf16, &inverse_bf16,
          &wo_a_bf16, &wo_b_result_bf16, &work_hidden_bf16, &out_hidden,
          &out_current, &t_qr, &t_rotated_q, &t_candidates, &t_attention,
          &t_inverse}) {
      std::fill(values->begin(), values->end(), kFill16);
    }
    for (auto* values :
         {&main_packed, &main_scales, &index_packed, &index_scales,
          &wq_a_codes, &wq_a_scales, &wq_b_codes, &wq_b_scales, &wkv_codes,
          &wkv_scales, &wo_b_codes, &wo_b_scales, &index_wq_b_codes,
          &index_wq_b_scales, &q_a_codes, &q_a_scales, &q_b_codes,
          &q_b_scales, &kv_linear_codes, &kv_linear_scales, &kv_codes,
          &kv_scales, &index_q_codes, &index_q_scales, &index_q_packed,
          &index_q_scales_packed, &wo_b_input_codes, &wo_b_input_scales}) {
      std::fill(values->begin(), values->end(), kFill8);
    }
    for (auto* values :
         {&q_norm_normalized, &q_norm_weighted, &kv_norm_normalized,
          &kv_norm_weighted, &forward_rope_bits, &inverse_rope_bits,
          &index_weights_accumulator, &index_q_rope_bits, &score_bits,
          &exp_bits, &max_bits, &rescale_bits, &block_sum_bits,
          &running_sum_bits, &numerator_bits, &normalized_bits,
          &sink_exp_bits, &normalizer_bits, &wo_a_accumulator_bits}) {
      std::fill(values->begin(), values->end(), kFill32);
    }
    for (auto* values :
         {&index_pool_slots, &index_selected, &work_selected, &indices,
          &out_selected, &t_indices}) {
      std::fill(values->begin(), values->end(), kFillI32);
    }
    std::fill(pool_blocks.begin(), pool_blocks.end(), static_cast<std::int32_t>(0));
    std::fill(sink.begin(), sink.end(), kFill32);
    std::fill(input.begin(), input.end(), kFill16);
  }

  template <class T>
  static bool any_not_fill(const std::vector<T>& values, std::size_t used,
                           T fill) {
    return std::any_of(values.begin(),
                       values.begin() + static_cast<std::ptrdiff_t>(used),
                       [fill](T value) { return value != fill; });
  }

  template <class T>
  static bool tail_is(const std::vector<T>& values, std::size_t used, T fill) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                       values.end(), [fill](T value) { return value == fill; });
  }

  bool external_equal(const Arena& other) const {
    return shape == other.shape && position == other.position &&
           pool_position == other.pool_position &&
           pool_visible == other.pool_visible && pool_blocks == other.pool_blocks &&
           rows == other.rows && local_rows == other.local_rows &&
           source_rows == other.source_rows &&
           selected_rows == other.selected_rows &&
           block_count == other.block_count &&
           pool_block_count == other.pool_block_count &&
           pool_slots_capacity == other.pool_slots_capacity &&
           slots == other.slots && input == other.input && swa == other.swa &&
           main_packed == other.main_packed &&
           main_scales == other.main_scales &&
           index_packed == other.index_packed &&
           index_scales == other.index_scales && q_norm == other.q_norm &&
           kv_norm == other.kv_norm && index_weights == other.index_weights &&
           sink == other.sink && wo_a == other.wo_a &&
           wq_a_codes == other.wq_a_codes &&
           wq_a_scales == other.wq_a_scales &&
           wq_b_codes == other.wq_b_codes &&
           wq_b_scales == other.wq_b_scales &&
           wkv_codes == other.wkv_codes && wkv_scales == other.wkv_scales &&
           wo_b_codes == other.wo_b_codes &&
           wo_b_scales == other.wo_b_scales &&
           index_wq_b_codes == other.index_wq_b_codes &&
           index_wq_b_scales == other.index_wq_b_scales;
  }

  bool workspace_equal(const Arena& other) const {
    return q_a_codes == other.q_a_codes &&
           q_a_scales == other.q_a_scales &&
           q_b_codes == other.q_b_codes &&
           q_b_scales == other.q_b_scales &&
           kv_linear_codes == other.kv_linear_codes &&
           kv_linear_scales == other.kv_linear_scales &&
           q_norm_normalized == other.q_norm_normalized &&
           q_norm_weighted == other.q_norm_weighted &&
           kv_norm_normalized == other.kv_norm_normalized &&
           kv_norm_weighted == other.kv_norm_weighted &&
           q_a_bf16 == other.q_a_bf16 &&
           inner_qr_bf16 == other.inner_qr_bf16 &&
           kv_projected_bf16 == other.kv_projected_bf16 &&
           q_bf16 == other.q_bf16 && kv_bf16 == other.kv_bf16 &&
           qr_bf16 == other.qr_bf16 &&
           projected_q_bf16 == other.projected_q_bf16 &&
           projected_kv_bf16 == other.projected_kv_bf16 &&
           forward_rope_bits == other.forward_rope_bits &&
           inverse_rope_bits == other.inverse_rope_bits &&
           rotated_q_bf16 == other.rotated_q_bf16 &&
           rotated_kv_bf16 == other.rotated_kv_bf16 &&
           kv_codes == other.kv_codes && kv_scales == other.kv_scales &&
           work_current_kv_bf16 == other.work_current_kv_bf16 &&
           index_q_codes == other.index_q_codes &&
           index_q_scales == other.index_q_scales &&
           index_weights_accumulator == other.index_weights_accumulator &&
           index_q_rope_bits == other.index_q_rope_bits &&
           index_q_projected == other.index_q_projected &&
           index_q_rotated == other.index_q_rotated &&
           index_q_reconstructed == other.index_q_reconstructed &&
           index_q_packed == other.index_q_packed &&
           index_q_scales_packed == other.index_q_scales_packed &&
           index_weights_projected == other.index_weights_projected &&
           index_weights_scaled == other.index_weights_scaled &&
           index_k_row == other.index_k_row &&
           index_score == other.index_score &&
           pool_score == other.pool_score &&
           index_pool_slots == other.index_pool_slots &&
           index_selected == other.index_selected &&
           work_selected == other.work_selected &&
           candidates_bf16 == other.candidates_bf16 &&
           indices == other.indices && score_bits == other.score_bits &&
           exp_bits == other.exp_bits && max_bits == other.max_bits &&
           rescale_bits == other.rescale_bits &&
           block_sum_bits == other.block_sum_bits &&
           running_sum_bits == other.running_sum_bits &&
           numerator_bits == other.numerator_bits &&
           normalized_bits == other.normalized_bits &&
           sink_exp_bits == other.sink_exp_bits &&
           normalizer_bits == other.normalizer_bits &&
           weight_bf16 == other.weight_bf16 &&
           attention_bf16 == other.attention_bf16 &&
           inverse_bf16 == other.inverse_bf16 &&
           wo_a_accumulator_bits == other.wo_a_accumulator_bits &&
           wo_a_bf16 == other.wo_a_bf16 &&
           wo_b_input_codes == other.wo_b_input_codes &&
           wo_b_input_scales == other.wo_b_input_scales &&
           wo_b_result_bf16 == other.wo_b_result_bf16 &&
           work_hidden_bf16 == other.work_hidden_bf16;
  }

  bool output_equal(const Arena& other) const {
    return out_hidden == other.out_hidden &&
           out_current == other.out_current &&
           out_selected == other.out_selected;
  }

  bool trace_equal(const Arena& other) const {
    return t_qr == other.t_qr && t_rotated_q == other.t_rotated_q &&
           t_candidates == other.t_candidates &&
           t_indices == other.t_indices &&
           t_attention == other.t_attention && t_inverse == other.t_inverse;
  }

  bool tails_intact() const {
    return tail_is(q_a_codes, shape.dim, kFill8) &&
           tail_is(q_a_scales, shape.dim / 32, kFill8) &&
           tail_is(q_b_codes, shape.q_rank, kFill8) &&
           tail_is(q_b_scales, shape.q_rank / 32, kFill8) &&
           tail_is(kv_linear_codes, shape.dim, kFill8) &&
           tail_is(kv_linear_scales, shape.dim / 32, kFill8) &&
           tail_is(q_norm_normalized, shape.q_rank, kFill32) &&
           tail_is(q_norm_weighted, shape.q_rank, kFill32) &&
           tail_is(kv_norm_normalized, shape.head_dim, kFill32) &&
           tail_is(kv_norm_weighted, shape.head_dim, kFill32) &&
           tail_is(q_a_bf16, shape.q_rank, kFill16) &&
           tail_is(inner_qr_bf16, shape.q_rank, kFill16) &&
           tail_is(kv_projected_bf16, shape.head_dim, kFill16) &&
           tail_is(q_bf16, qcount, kFill16) &&
           tail_is(kv_bf16, shape.head_dim, kFill16) &&
           tail_is(qr_bf16, shape.q_rank, kFill16) &&
           tail_is(projected_q_bf16, qcount, kFill16) &&
           tail_is(projected_kv_bf16, shape.head_dim, kFill16) &&
           tail_is(forward_rope_bits, (shape.heads + 1) * core::kRopeDim,
                   kFill32) &&
           tail_is(inverse_rope_bits, shape.heads * core::kRopeDim, kFill32) &&
           tail_is(rotated_q_bf16, qcount, kFill16) &&
           tail_is(rotated_kv_bf16, shape.head_dim, kFill16) &&
           tail_is(kv_codes, shape.head_dim, kFill8) &&
           tail_is(kv_scales, shape.head_dim / 32, kFill8) &&
           tail_is(work_current_kv_bf16, shape.head_dim, kFill16) &&
           tail_is(index_q_codes, shape.q_rank, kFill8) &&
           tail_is(index_q_scales, shape.q_rank / 32, kFill8) &&
           tail_is(index_weights_accumulator, shape.index_heads, kFill32) &&
           tail_is(index_q_rope_bits, core::kRopeDim, kFill32) &&
           tail_is(index_q_projected, index_width, kFill16) &&
           tail_is(index_q_rotated, index_width, kFill16) &&
           tail_is(index_q_reconstructed, index_width, kFill16) &&
           tail_is(index_q_packed, index_width / 2, kFill8) &&
           tail_is(index_q_scales_packed, index_width / 32, kFill8) &&
           tail_is(index_weights_projected, shape.index_heads, kFill16) &&
           tail_is(index_weights_scaled, shape.index_heads, kFill16) &&
           tail_is(index_k_row, shape.index_head_dim, kFill16) &&
           tail_is(index_score, rows, kFill16) &&
           tail_is(pool_score, pool_slots_capacity, kFill16) &&
           tail_is(index_pool_slots, pool_slots_capacity, kFillI32) &&
           tail_is(index_selected, selected_rows, kFillI32) &&
           tail_is(work_selected, selected_rows, kFillI32) &&
           tail_is(candidates_bf16, (source_rows + selected_rows) *
                                       shape.head_dim, kFill16) &&
           tail_is(indices, slots, kFillI32) &&
           tail_is(score_bits, shape.heads * slots, kFill32) &&
           tail_is(exp_bits, shape.heads * slots, kFill32) &&
           tail_is(weight_bf16, shape.heads * slots, kFill16) &&
           tail_is(max_bits, shape.heads * sparse_rows, kFill32) &&
           tail_is(rescale_bits, shape.heads * sparse_rows, kFill32) &&
           tail_is(block_sum_bits, shape.heads * sparse_rows, kFill32) &&
           tail_is(running_sum_bits, shape.heads * sparse_rows, kFill32) &&
           tail_is(numerator_bits, qcount, kFill32) &&
           tail_is(normalized_bits, qcount, kFill32) &&
           tail_is(sink_exp_bits, shape.heads, kFill32) &&
           tail_is(normalizer_bits, shape.heads, kFill32) &&
           tail_is(attention_bf16, qcount, kFill16) &&
           tail_is(inverse_bf16, qcount, kFill16) &&
           tail_is(wo_a_accumulator_bits, middle, kFill32) &&
           tail_is(wo_a_bf16, middle, kFill16) &&
           tail_is(wo_b_input_codes, middle, kFill8) &&
           tail_is(wo_b_input_scales, middle / 32, kFill8) &&
           tail_is(wo_b_result_bf16, shape.dim, kFill16) &&
           tail_is(work_hidden_bf16, shape.dim, kFill16) &&
           tail_is(out_hidden, shape.dim, kFill16) &&
           tail_is(out_current, shape.head_dim, kFill16) &&
           tail_is(out_selected, selected_rows, kFillI32) &&
           tail_is(t_qr, shape.q_rank, kFill16) &&
           tail_is(t_rotated_q, qcount, kFill16) &&
           tail_is(t_candidates, (source_rows + selected_rows) *
                                     shape.head_dim, kFill16) &&
           tail_is(t_indices, slots, kFillI32) &&
           tail_is(t_attention, qcount, kFill16) &&
           tail_is(t_inverse, qcount, kFill16);
  }

 private:
  static std::size_t padded(std::size_t count) { return count + kPad; }

  void allocate() {
    input.assign(padded(shape.dim), kFill16);
    swa.assign(padded(local_rows * shape.head_dim), kFill16);
    main_packed.assign(padded(rows * shape.head_dim / 2), kFill8);
    main_scales.assign(padded(rows * shape.head_dim / 16), kFill8);
    index_packed.assign(padded(rows * shape.index_head_dim / 2), kFill8);
    index_scales.assign(padded(rows * shape.index_head_dim / 32), kFill8);
    q_norm.assign(padded(shape.q_rank), kFill16);
    kv_norm.assign(padded(shape.head_dim), kFill16);
    index_weights.assign(padded(shape.index_heads * shape.dim), kFill16);
    sink.assign(padded(shape.heads), kFill32);
    wo_a.assign(padded(shape.o_rank * qcount), kFill16);

    wq_a_codes.assign(padded(shape.q_rank * shape.dim), kFill8);
    wq_a_scales.assign(padded((shape.q_rank / 32) * (shape.dim / 32)), kFill8);
    wq_b_codes.assign(padded(qcount * shape.q_rank), kFill8);
    wq_b_scales.assign(padded((qcount / 32) * (shape.q_rank / 32)), kFill8);
    wkv_codes.assign(padded(shape.head_dim * shape.dim), kFill8);
    wkv_scales.assign(padded((shape.head_dim / 32) * (shape.dim / 32)), kFill8);
    wo_b_codes.assign(padded(shape.dim * middle), kFill8);
    wo_b_scales.assign(padded((shape.dim / 32) * (middle / 32)), kFill8);
    index_wq_b_codes.assign(padded(index_width * shape.q_rank), kFill8);
    index_wq_b_scales.assign(
        padded((index_width / 32) * (shape.q_rank / 32)), kFill8);

    q_a_codes.assign(padded(shape.dim), kFill8);
    q_a_scales.assign(padded(shape.dim / 32), kFill8);
    q_b_codes.assign(padded(shape.q_rank), kFill8);
    q_b_scales.assign(padded(shape.q_rank / 32), kFill8);
    kv_linear_codes.assign(padded(shape.dim), kFill8);
    kv_linear_scales.assign(padded(shape.dim / 32), kFill8);
    q_norm_normalized.assign(padded(shape.q_rank), kFill32);
    q_norm_weighted.assign(padded(shape.q_rank), kFill32);
    kv_norm_normalized.assign(padded(shape.head_dim), kFill32);
    kv_norm_weighted.assign(padded(shape.head_dim), kFill32);
    q_a_bf16.assign(padded(shape.q_rank), kFill16);
    inner_qr_bf16.assign(padded(shape.q_rank), kFill16);
    kv_projected_bf16.assign(padded(shape.head_dim), kFill16);
    q_bf16.assign(padded(qcount), kFill16);
    kv_bf16.assign(padded(shape.head_dim), kFill16);

    qr_bf16.assign(padded(shape.q_rank), kFill16);
    projected_q_bf16.assign(padded(qcount), kFill16);
    projected_kv_bf16.assign(padded(shape.head_dim), kFill16);
    forward_rope_bits.assign(padded((shape.heads + 1) * core::kRopeDim),
                             kFill32);
    inverse_rope_bits.assign(padded(shape.heads * core::kRopeDim), kFill32);
    rotated_q_bf16.assign(padded(qcount), kFill16);
    rotated_kv_bf16.assign(padded(shape.head_dim), kFill16);
    kv_codes.assign(padded(shape.head_dim), kFill8);
    kv_scales.assign(padded(shape.head_dim / 32), kFill8);
    work_current_kv_bf16.assign(padded(shape.head_dim), kFill16);

    index_q_codes.assign(padded(shape.q_rank), kFill8);
    index_q_scales.assign(padded(shape.q_rank / 32), kFill8);
    index_weights_accumulator.assign(padded(shape.index_heads), kFill32);
    index_q_rope_bits.assign(padded(core::kRopeDim), kFill32);
    index_q_projected.assign(padded(index_width), kFill16);
    index_q_rotated.assign(padded(index_width), kFill16);
    index_q_reconstructed.assign(padded(index_width), kFill16);
    index_q_packed.assign(padded(index_width / 2), kFill8);
    index_q_scales_packed.assign(padded(index_width / 32), kFill8);
    index_weights_projected.assign(padded(shape.index_heads), kFill16);
    index_weights_scaled.assign(padded(shape.index_heads), kFill16);
    index_k_row.assign(padded(shape.index_head_dim), kFill16);
    index_score.assign(padded(rows), kFill16);
    pool_score.assign(padded(pool_slots_capacity), kFill16);
    index_pool_slots.assign(padded(pool_slots_capacity), kFillI32);
    index_selected.assign(padded(selected_rows), kFillI32);

    work_selected.assign(padded(selected_rows), kFillI32);
    candidates_bf16.assign(
        padded((source_rows + selected_rows) * shape.head_dim), kFill16);
    indices.assign(padded(slots), kFillI32);
    score_bits.assign(padded(shape.heads * slots), kFill32);
    exp_bits.assign(padded(shape.heads * slots), kFill32);
    weight_bf16.assign(padded(shape.heads * slots), kFill16);
    max_bits.assign(padded(shape.heads * sparse_rows), kFill32);
    rescale_bits.assign(padded(shape.heads * sparse_rows), kFill32);
    block_sum_bits.assign(padded(shape.heads * sparse_rows), kFill32);
    running_sum_bits.assign(padded(shape.heads * sparse_rows), kFill32);
    numerator_bits.assign(padded(qcount), kFill32);
    normalized_bits.assign(padded(qcount), kFill32);
    sink_exp_bits.assign(padded(shape.heads), kFill32);
    normalizer_bits.assign(padded(shape.heads), kFill32);
    attention_bf16.assign(padded(qcount), kFill16);
    inverse_bf16.assign(padded(qcount), kFill16);

    wo_a_accumulator_bits.assign(padded(middle), kFill32);
    wo_a_bf16.assign(padded(middle), kFill16);
    wo_b_input_codes.assign(padded(middle), kFill8);
    wo_b_input_scales.assign(padded(middle / 32), kFill8);
    wo_b_result_bf16.assign(padded(shape.dim), kFill16);
    work_hidden_bf16.assign(padded(shape.dim), kFill16);

    out_hidden.assign(padded(shape.dim), kFill16);
    out_current.assign(padded(shape.head_dim), kFill16);
    out_selected.assign(padded(selected_rows), kFillI32);

    t_qr.assign(padded(shape.q_rank), kFill16);
    t_rotated_q.assign(padded(qcount), kFill16);
    t_candidates.assign(
        padded((source_rows + selected_rows) * shape.head_dim), kFill16);
    t_indices.assign(padded(slots), kFillI32);
    t_attention.assign(padded(qcount), kFill16);
    t_inverse.assign(padded(qcount), kFill16);
  }
};

void load_payload(const Request& request, Arena& arena,
                  std::uint32_t size_position) {
  const auto& p = request.payload;
  const auto& shape = request.shape;
  const std::size_t dim = shape.dim;
  const std::size_t q_rank = shape.q_rank;
  const std::size_t heads = shape.heads;
  const std::size_t head_dim = shape.head_dim;
  const std::size_t groups = shape.groups;
  const std::size_t o_rank = shape.o_rank;
  const std::size_t index_heads = shape.index_heads;
  const std::size_t index_head_dim = shape.index_head_dim;
  const std::size_t qcount = heads * head_dim;
  const std::size_t local_rows =
      std::min<std::size_t>(size_position, kWindow - 1);
  const std::size_t rows = static_cast<std::size_t>(size_position) + 1;
  const std::size_t middle = groups * o_rank;
  const std::size_t index_width = index_heads * index_head_dim;

  parse_contiguous(p[0], arena.input, dim, 4);
  parse_contiguous(p[1], arena.swa, local_rows * head_dim, 4);
  parse_contiguous(p[2], arena.main_packed, rows * head_dim / 2, 2);
  parse_contiguous(p[3], arena.main_scales, rows * head_dim / 16, 2);
  parse_contiguous(p[4], arena.index_packed, rows * index_head_dim / 2, 2);
  parse_contiguous(p[5], arena.index_scales, rows * index_head_dim / 32, 2);
  parse_contiguous(p[6], arena.q_norm, q_rank, 4);
  parse_contiguous(p[7], arena.kv_norm, head_dim, 4);
  parse_contiguous(p[8], arena.index_weights, index_heads * dim, 4);
  parse_contiguous(p[9], arena.wq_a_codes, q_rank * dim, 2);
  parse_contiguous(p[10], arena.wq_a_scales, (q_rank / 32) * (dim / 32), 2);
  parse_contiguous(p[11], arena.wq_b_codes, qcount * q_rank, 2);
  parse_contiguous(p[12], arena.wq_b_scales, (qcount / 32) * (q_rank / 32), 2);
  parse_contiguous(p[13], arena.wkv_codes, head_dim * dim, 2);
  parse_contiguous(p[14], arena.wkv_scales, (head_dim / 32) * (dim / 32), 2);
  parse_contiguous(p[15], arena.wo_b_codes, dim * middle, 2);
  parse_contiguous(p[16], arena.wo_b_scales, (dim / 32) * (middle / 32), 2);
  parse_contiguous(p[17], arena.wo_a, o_rank * qcount, 4);
  parse_contiguous(p[18], arena.index_wq_b_codes, index_width * q_rank, 2);
  parse_contiguous(p[19], arena.index_wq_b_scales,
                   (index_width / 32) * (q_rank / 32), 2);
  parse_contiguous(p[20], arena.sink, heads, 8);
  parse_int32_unknown(p[21], arena.pool_blocks);
}

void load_payload_unknown(const Request& request, Arena& arena) {
  const auto& p = request.payload;
  parse_unknown(p[0], arena.input, 4);
  parse_unknown(p[1], arena.swa, 4);
  parse_unknown(p[2], arena.main_packed, 2);
  parse_unknown(p[3], arena.main_scales, 2);
  parse_unknown(p[4], arena.index_packed, 2);
  parse_unknown(p[5], arena.index_scales, 2);
  parse_unknown(p[6], arena.q_norm, 4);
  parse_unknown(p[7], arena.kv_norm, 4);
  parse_unknown(p[8], arena.index_weights, 4);
  parse_unknown(p[9], arena.wq_a_codes, 2);
  parse_unknown(p[10], arena.wq_a_scales, 2);
  parse_unknown(p[11], arena.wq_b_codes, 2);
  parse_unknown(p[12], arena.wq_b_scales, 2);
  parse_unknown(p[13], arena.wkv_codes, 2);
  parse_unknown(p[14], arena.wkv_scales, 2);
  parse_unknown(p[15], arena.wo_b_codes, 2);
  parse_unknown(p[16], arena.wo_b_scales, 2);
  parse_unknown(p[17], arena.wo_a, 4);
  parse_unknown(p[18], arena.index_wq_b_codes, 2);
  parse_unknown(p[19], arena.index_wq_b_scales, 2);
  parse_unknown(p[20], arena.sink, 8);
  parse_int32_unknown(p[21], arena.pool_blocks);
}

std::size_t first_pooled_row(const Arena& arena) {
  if (!arena.pool_blocks.empty()) {
    const std::int32_t block = arena.pool_blocks.front();
    if (block >= 0 &&
        static_cast<std::size_t>(block) <
            static_cast<std::size_t>(arena.block_count))
      return static_cast<std::size_t>(block) * kBlock;
  }
  return 0;
}

void inject_environment(const Request& request, Arena& arena) {
  const auto& variant = request.variant;
  if (variant == "bad-input") {
    arena.input[0] = 0x7F80u;
  } else if (variant == "bad-history") {
    if (!arena.swa.empty()) arena.swa[0] = 0x7F80u;
    else if (!arena.main_scales.empty()) arena.main_scales[0] = 0;
    else arena.q_norm[0] = 0x7F80u;
  } else if (variant == "bad-scale") {
    if (!arena.main_scales.empty()) arena.main_scales[0] = 0;
    else arena.q_norm[0] = 0x7F80u;
  } else if (variant == "bad-index-scale") {
    if (!arena.index_scales.empty()) arena.index_scales[0] = 0xFFu;
    else arena.index_wq_b_scales[0] = 0x7Fu;
  } else if (variant == "bad-pool-main-scale") {
    const std::size_t row = first_pooled_row(arena);
    const std::size_t stride = arena.shape.head_dim / 16;
    if (row * stride < arena.main_scales.size())
      arena.main_scales[row * stride] = 0x7Fu;
  } else if (variant == "bad-pool-index-scale") {
    const std::size_t row = first_pooled_row(arena);
    const std::size_t stride = arena.shape.index_head_dim / 32;
    if (row * stride < arena.index_scales.size())
      arena.index_scales[row * stride] = 0xFEu;
  } else if (variant == "bad-sink") {
    arena.sink[0] = 0x7F800000u;
  } else if (variant == "bad-weight") {
    arena.wq_a_codes[0] = 0x7Fu;
  } else if (variant == "runtime-failure") {
    std::fill(arena.input.begin(), arena.input.end(), std::uint16_t{0x7F7Fu});
    std::fill(arena.q_norm.begin(), arena.q_norm.end(), std::uint16_t{0x7F7Fu});
    std::fill(arena.kv_norm.begin(), arena.kv_norm.end(),
              std::uint16_t{0x7F7Fu});
    std::fill(arena.wq_a_codes.begin(), arena.wq_a_codes.end(),
              std::uint8_t{0x7E});
    std::fill(arena.wq_a_scales.begin(), arena.wq_a_scales.end(),
              std::uint8_t{0xFE});
    std::fill(arena.wkv_codes.begin(), arena.wkv_codes.end(),
              std::uint8_t{0x7E});
    std::fill(arena.wkv_scales.begin(), arena.wkv_scales.end(),
              std::uint8_t{0xFE});
  } else if (variant == "late-failure") {
    const std::size_t group_k = arena.qcount / arena.shape.groups;
    const std::size_t last_row = arena.shape.o_rank - 1;
    for (std::size_t group = 0; group < arena.shape.groups; ++group) {
      const std::size_t base =
          (group * arena.shape.o_rank + last_row) * group_k;
      std::fill(arena.wo_a.begin() + static_cast<std::ptrdiff_t>(base),
                arena.wo_a.begin() +
                    static_cast<std::ptrdiff_t>(base + group_k),
                std::uint16_t{0x7F7Fu});
    }
  }
}

bool external_variant(std::string_view variant) {
  return is_reject_variant(variant) ||
         std::find(kCapacityVariants.begin(), kCapacityVariants.end(),
                   variant) != kCapacityVariants.end();
}

// End-aligned mmap buffer: the byte after the declared prefix is PROT_NONE, so
// a read past the prefix faults natively instead of reading padded storage.
class GuardedBuffer {
 public:
  explicit GuardedBuffer(std::size_t bytes) {
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0) die("cannot determine the page size");
    page_ = static_cast<std::size_t>(page);
    pages_ = (bytes + page_ - 1) / page_ + 2;
    raw_ = ::mmap(nullptr, pages_ * page_, PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw_ == MAP_FAILED) die("cannot map guarded history storage");
    auto* base = static_cast<std::uint8_t*>(raw_);
    end_ = base + (pages_ - 1) * page_;
    data_ = end_ - bytes;
    if (::mprotect(base, page_, PROT_NONE) != 0)
      die("cannot protect the leading history guard page");
    if (::mprotect(end_, page_, PROT_NONE) != 0)
      die("cannot protect the trailing history guard page");
    bytes_ = bytes;
  }

  ~GuardedBuffer() {
    if (raw_ != nullptr) ::munmap(raw_, pages_ * page_);
  }

  GuardedBuffer(const GuardedBuffer&) = delete;
  GuardedBuffer& operator=(const GuardedBuffer&) = delete;
  GuardedBuffer(GuardedBuffer&& other) noexcept
      : raw_(other.raw_), data_(other.data_), end_(other.end_),
        page_(other.page_), pages_(other.pages_), bytes_(other.bytes_) {
    other.raw_ = nullptr;
  }
  GuardedBuffer& operator=(GuardedBuffer&& other) noexcept {
    if (this != &other) {
      if (raw_ != nullptr) ::munmap(raw_, pages_ * page_);
      raw_ = other.raw_;
      data_ = other.data_;
      end_ = other.end_;
      page_ = other.page_;
      pages_ = other.pages_;
      bytes_ = other.bytes_;
      other.raw_ = nullptr;
    }
    return *this;
  }

  void copy_from(const std::vector<std::uint8_t>& source,
                 std::size_t bytes) {
    if (bytes > source.size()) die("guarded history source is short");
    if (bytes) std::memcpy(data_, source.data(), bytes);
  }

  void seal() {
    const std::uintptr_t begin =
        reinterpret_cast<std::uintptr_t>(data_) &
        ~static_cast<std::uintptr_t>(page_ - 1);
    const std::size_t length = static_cast<std::size_t>(
        end_ - reinterpret_cast<std::uint8_t*>(begin));
    if (length && ::mprotect(reinterpret_cast<void*>(begin), length,
                             PROT_READ) != 0)
      die("cannot seal the guarded history prefix");
  }

  std::uint64_t digest() const {
    std::uint64_t hash = 1469598103934665603ull;
    for (std::size_t index = 0; index < bytes_; ++index) {
      hash ^= data_[index];
      hash *= 1099511628211ull;
    }
    return hash;
  }

  std::uint8_t* data() { return data_; }
  const std::uint8_t* data() const { return data_; }

 private:
  void* raw_ = nullptr;
  std::uint8_t* data_ = nullptr;
  std::uint8_t* end_ = nullptr;
  std::size_t page_ = 0, pages_ = 0, bytes_ = 0;
};

struct GuardedHistory {
  GuardedBuffer main_packed, main_scales, index_packed, index_scales;
  std::span<const std::uint16_t> swa;

  explicit GuardedHistory(Arena& arena)
      : main_packed(arena.rows * arena.shape.head_dim / 2),
        main_scales(arena.rows * arena.shape.head_dim / 16),
        index_packed(arena.rows * arena.shape.index_head_dim / 2),
        index_scales(arena.rows * arena.shape.index_head_dim / 32),
        swa(arena.swa.data(), arena.local_rows * arena.shape.head_dim),
        rows_(arena.rows), head_dim_(arena.shape.head_dim),
        index_dim_(arena.shape.index_head_dim) {
    main_packed.copy_from(arena.main_packed, arena.rows * arena.shape.head_dim / 2);
    main_scales.copy_from(arena.main_scales, arena.rows * arena.shape.head_dim / 16);
    index_packed.copy_from(arena.index_packed,
                           arena.rows * arena.shape.index_head_dim / 2);
    index_scales.copy_from(arena.index_scales,
                           arena.rows * arena.shape.index_head_dim / 32);
    seal();
  }

  void seal() {
    main_packed.seal();
    main_scales.seal();
    index_packed.seal();
    index_scales.seal();
    digests_ = {main_packed.digest(), main_scales.digest(),
                index_packed.digest(), index_scales.digest()};
  }

  bool readonly_intact() const {
    return digests_ == std::array<std::uint64_t, 4>{
                           main_packed.digest(), main_scales.digest(),
                           index_packed.digest(), index_scales.digest()};
  }

  attn::ReindexAttentionHistory history() const {
    return {swa,
            std::span<const std::uint8_t>(main_packed.data(),
                                          rows_ * head_dim_ / 2),
            std::span<const std::uint8_t>(main_scales.data(),
                                          rows_ * head_dim_ / 16),
            {std::span<const std::uint8_t>(index_packed.data(),
                                           rows_ * index_dim_ / 2),
             std::span<const std::uint8_t>(index_scales.data(),
                                           rows_ * index_dim_ / 32)}};
  }

  std::size_t rows_ = 0, head_dim_ = 0, index_dim_ = 0;
  std::array<std::uint64_t, 4> digests_{};
};

std::string error_response(std::string_view kind, bool workspace_changed,
                           bool formal_changed, bool trace_changed,
                           bool readonly_changed, bool tail_intact,
                           bool mxcsr_changed) {
  std::string result(kVersion);
  result += " err ";
  result += kind;
  result += flags(workspace_changed, formal_changed, trace_changed,
                  readonly_changed, tail_intact, mxcsr_changed);
  return result;
}

std::string run_request(Request& request) {
  const bool invalid_position = request.position >= core::kRopeContext;
  const std::uint32_t size_position =
      invalid_position ? 0u : request.position;
  Arena arena(request.shape, size_position, request.pool_position,
              request.pool_visible);
  if (invalid_position) {
    load_payload_unknown(request, arena);
  } else {
    load_payload(request, arena, size_position);
  }
  inject_environment(request, arena);

  const bool guarded = request.variant == "guarded-history";
  std::optional<GuardedHistory> guarded_history;
  if (guarded) guarded_history.emplace(arena);
  attn::ReindexAttentionHistory history =
      guarded ? guarded_history->history() : arena.history();
  attn::CandidatePool pool = arena.pool();
  attn::ReindexAttentionParams params = arena.params();
  attn::ReindexAttentionWorkspace work = arena.workspace();
  attn::ReindexAttentionBuffers out = arena.buffers();
  detail::ReindexAttentionTrace trace_value = arena.trace();

  if (request.variant == "bad-metadata") {
    if (history.main_packed.size() > 1)
      history.main_packed = history.main_packed.first(
          history.main_packed.size() - 1);
    else
      history.index.packed = history.index.packed.first(
          history.index.packed.size() - 1);
  }
  if (request.variant == "short-hidden") {
    out.hidden_bf16 = out.hidden_bf16.first(out.hidden_bf16.size() - 1);
  } else if (request.variant == "short-current") {
    out.current_kv_bf16 =
        out.current_kv_bf16.first(out.current_kv_bf16.size() - 1);
  } else if (request.variant == "short-selected") {
    out.selected = out.selected.first(out.selected.size() - 1);
  } else if (request.variant == "alias-work") {
    work.hidden_bf16 = work.current_kv_bf16;
  } else if (request.variant == "alias-selected") {
    out.selected = work.selected;
  } else if (request.variant == "alias-out") {
    out.hidden_bf16 = out.current_kv_bf16;
  }

  const Arena before = arena;
  const std::uint32_t call_position =
      request.variant == "bad-position" ? core::kRopeContext : request.position;
  const bool public_call =
      request.shape == Shape{attn::kReindexAttentionDim,
                             attn::kReindexAttentionQRank,
                             attn::kReindexAttentionHeads,
                             attn::kReindexAttentionHeadDim,
                             attn::kReindexAttentionGroups,
                             attn::kReindexAttentionORank,
                             attn::kReindexAttentionIndexHeads,
                             attn::kReindexAttentionIndexHeadDim} &&
      !request.trace && request.variant == "correct" && request.budget == 12288;

  unsigned budget = request.budget;
  if (request.variant == "exhaust") budget = 1;

  const unsigned before_csr = _mm_getcsr();
  attn::ReindexAttentionResult result{};
  std::string kind;
  try {
    if (public_call) {
      result = attn::reindex_attention(arena.input_span(), call_position,
                                       history, pool, params, work, out);
    } else if (request.trace) {
      result = detail::trace_reindex_attention(
          arena.input_span(), call_position, history, pool, params, work, out,
          trace_value,
          arena.shape_value<detail::ReindexAttentionShape>(), budget);
    } else {
      result = detail::evaluate_reindex_attention(
          arena.input_span(), call_position, history, pool, params, work, out,
          nullptr, arena.shape_value<detail::ReindexAttentionShape>(), budget);
    }
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from Reindex attention production");
  }
  const bool mxcsr_changed = _mm_getcsr() != before_csr;
  if (mxcsr_changed) die("Reindex attention call changed MXCSR");

  const bool guarded_readonly =
      !guarded || guarded_history->readonly_intact();
  const bool readonly_changed =
      !arena.external_equal(before) || !guarded_readonly;
  const bool workspace_changed = !arena.workspace_equal(before);
  const bool formal_changed = !arena.output_equal(before);
  const bool trace_changed =
      request.trace && !arena.trace_equal(before);
  const bool tail_intact = arena.tails_intact();

  if (!kind.empty()) {
    if (guarded) die("guarded-history request was rejected");
    if (request.variant == "late-failure" && kind == "invalid_argument") {
      if (!Arena::any_not_fill(arena.index_selected, arena.selected_rows,
                        kFillI32) ||
          !Arena::any_not_fill(arena.work_selected, arena.selected_rows, kFillI32))
        die("late failure did not stage both selection buffers");
      for (std::size_t index = 0; index < arena.selected_rows; ++index)
        if (arena.index_selected[index] != arena.work_selected[index])
          die("late failure selection staging buffers differ");
      if (!Arena::any_not_fill(arena.pool_score, arena.pool_slots_capacity,
                        kFill16) ||
          !Arena::any_not_fill(arena.index_pool_slots, arena.pool_slots_capacity,
                        kFillI32) ||
          !Arena::any_not_fill(arena.candidates_bf16,
                        (arena.source_rows + arena.selected_rows) *
                            arena.shape.head_dim,
                        kFill16) ||
          !Arena::any_not_fill(arena.indices, arena.slots, kFillI32) ||
          !Arena::any_not_fill(arena.attention_bf16, arena.qcount, kFill16) ||
          !Arena::any_not_fill(arena.inverse_bf16, arena.qcount, kFill16))
        die("late failure did not reach pool, candidates, indices, attention "
            "and inverse");
      if (!Arena::any_not_fill(arena.wo_a_accumulator_bits, arena.middle, kFill32))
        die("late failure did not start the wo_a accumulator stage");
    }
    if (request.variant == "correct" && kind == "invalid_argument")
      die("correct request was rejected");
    if (request.variant == "exhaust" && kind != "runtime_error")
      die("certification exhaustion raised an unexpected error kind");
    if (request.variant != "exhaust" && external_variant(request.variant) &&
        kind != "invalid_argument")
      die("external rejection raised a non-external error kind");
    if (request.variant != "exhaust" && !external_variant(request.variant) &&
        kind != "invalid_argument")
      die("runtime domain failure raised an unexpected error kind");
    if (readonly_changed) die("failure changed read-only materials");
    if (!tail_intact) die("failure wrote a protected tail");
    if (formal_changed) die("failure changed formal outputs");
    if (trace_changed) die("failure changed trace observations");
    if (external_variant(request.variant) && workspace_changed)
      die("external rejection changed the workspace");
    return error_response(kind, workspace_changed, formal_changed,
                          trace_changed, readonly_changed, tail_intact,
                          mxcsr_changed);
  }

  if (request.variant != "correct" && !guarded)
    die("rejection variant unexpectedly succeeded");
  if (readonly_changed) die("successful call changed read-only materials");
  if (!tail_intact) die("successful call wrote a protected tail");
  if (!formal_changed) die("successful call did not commit formal outputs");
  if (trace_changed != request.trace)
    die("successful call trace write flag differs");

  const auto expected = arena.buffers();
  if (result.hidden_bf16.data() != expected.hidden_bf16.data() ||
      result.hidden_bf16.size() != expected.hidden_bf16.size())
    die("returned hidden descriptor does not borrow the formal output");
  if (result.current_kv_bf16.data() != expected.current_kv_bf16.data() ||
      result.current_kv_bf16.size() != expected.current_kv_bf16.size())
    die("returned current_kv descriptor does not borrow the formal output");
  if (result.selection.selected.data() != expected.selected.data() ||
      result.selection.selected.size() != expected.selected.size())
    die("returned selected descriptor does not borrow the formal output");
  if (result.selection.position != request.position ||
      result.selection.visible_rows != arena.rows)
    die("returned selection position or visible rows differ");

  const std::size_t selected_rows = result.selection.selected.size();
  std::string response(kVersion);
  response += " ok n=";
  response += std::to_string(selected_rows);
  response += flags(workspace_changed, formal_changed, trace_changed,
                    readonly_changed, tail_intact, mxcsr_changed);
  segment(response, "hidden", result.hidden_bf16, 4);
  segment(response, "current_kv", result.current_kv_bf16, 4);
  segment(response, "selected", result.selection.selected, 8);
  response += " ; selection_position=";
  response += std::to_string(result.selection.position);
  response += " ; selection_visible=";
  response += std::to_string(result.selection.visible_rows);
  if (request.trace) {
    segment(response, "qr",
            std::span<const std::uint16_t>(trace_value.qr_bf16.data(),
                                           request.shape.q_rank),
            4);
    segment(response, "rotated_q",
            std::span<const std::uint16_t>(trace_value.rotated_q_bf16.data(),
                                           request.shape.heads *
                                               request.shape.head_dim),
            4);
    const std::size_t local_rows = std::min<std::size_t>(
        request.position, kWindow - 1);
    const std::size_t source_rows = local_rows + 1;
    segment(response, "candidates",
            std::span<const std::uint16_t>(
                trace_value.candidates_bf16.data(),
                (source_rows + selected_rows) * request.shape.head_dim),
            4);
    segment(response, "indices",
            std::span<const std::int32_t>(trace_value.indices.data(),
                                          trace_value.indices.size()),
            8);
    segment(response, "attention",
            std::span<const std::uint16_t>(trace_value.attention_bf16.data(),
                                           request.shape.heads *
                                               request.shape.head_dim),
            4);
    segment(response, "inverse",
            std::span<const std::uint16_t>(trace_value.inverse_bf16.data(),
                                           request.shape.heads *
                                               request.shape.head_dim),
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

  std::vector<std::string> responses;
  responses.reserve(lines.size());
  for (const std::string& request_line : lines) {
    const unsigned before = _mm_getcsr();
    Request request = parse(request_line);
    responses.push_back(run_request(request));
    if (_mm_getcsr() != before) die("request changed MXCSR");
  }
  if (_mm_getcsr() != initial) die("process changed MXCSR");
  for (const std::string& response : responses)
    std::cout << response << '\n';
  std::cout.flush();
  return std::cout ? 0 : 2;
}
