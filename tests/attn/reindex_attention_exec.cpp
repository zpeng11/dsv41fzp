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
//   success : reindex-attention-v1 ok n=<selected> ; hidden ; current_kv ;
//             selected ; selection_position ; selection_visible [ ; qr ;
//             rotated_q ; candidates ; indices ; attention ; inverse ]
//   error   : reindex-attention-v1 err <kind> (no payload).
// A library rejection is a completed response (process rc 0). Protocol,
// executor and unexpected-exception faults exit 2 with empty stdout.
// --mxcsr=<mode> and --status=<hex flags> set the floating-point environment
// for every request; a request that changes MXCSR exits 2.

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

constexpr std::array<std::string_view, 11> kVariants = {{
    "correct", "bad-input", "bad-history", "bad-scale", "bad-index-scale",
    "bad-pool-index-scale", "bad-sink", "bad-weight", "late-failure",
    "runtime-failure", "exhaust",
}};

bool is_variant(std::string_view value) {
  return std::find(kVariants.begin(), kVariants.end(), value) !=
         kVariants.end();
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


// One complete arena; descriptors handed to the core describe the effective
// prefixes only.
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

void load_payload(const Request& request, Arena& arena) {
  const std::uint32_t size_position = request.position;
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


std::string run_request(const Request& request) {
  Arena arena(request.shape, request.position, request.pool_position,
              request.pool_visible);
  load_payload(request, arena);
  inject_environment(request, arena);

  const attn::ReindexAttentionHistory history = arena.history();
  const attn::CandidatePool pool = arena.pool();
  const attn::ReindexAttentionParams params = arena.params();
  const attn::ReindexAttentionWorkspace work = arena.workspace();
  const attn::ReindexAttentionBuffers out = arena.buffers();
  const detail::ReindexAttentionTrace trace_value = arena.trace();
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
  const unsigned budget = request.variant == "exhaust" ? 1u : request.budget;

  attn::ReindexAttentionResult result{};
  std::string kind;
  try {
    if (public_call) {
      result = attn::reindex_attention(arena.input_span(), request.position,
                                       history, pool, params, work, out);
    } else if (request.trace) {
      result = detail::trace_reindex_attention(
          arena.input_span(), request.position, history, pool, params, work,
          out, trace_value,
          arena.shape_value<detail::ReindexAttentionShape>(), budget);
    } else {
      result = detail::evaluate_reindex_attention(
          arena.input_span(), request.position, history, pool, params, work,
          out, nullptr, arena.shape_value<detail::ReindexAttentionShape>(),
          budget);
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
  if (!kind.empty()) {
    return std::string(kVersion) + " err " + kind;
  }

  const std::size_t selected_rows = result.selection.selected.size();
  std::string response(kVersion);
  response += " ok n=";
  response += std::to_string(selected_rows);
  segment(response, "hidden", result.hidden_bf16, 4);
  segment(response, "current_kv", result.current_kv_bf16, 4);
  segment(response, "selected", result.selection.selected, 8);
  response += " ; selection_position=";
  response += std::to_string(result.selection.position);
  response += " ; selection_visible=";
  response += std::to_string(result.selection.visible_rows);
  if (request.trace) {
    const std::size_t qcount = request.shape.heads * request.shape.head_dim;
    const std::size_t local_rows =
        std::min<std::size_t>(request.position, kWindow - 1);
    segment(response, "qr", std::span<const std::uint16_t>(
        trace_value.qr_bf16.data(), request.shape.q_rank), 4);
    segment(response, "rotated_q", std::span<const std::uint16_t>(
        trace_value.rotated_q_bf16.data(), qcount), 4);
    segment(response, "candidates", std::span<const std::uint16_t>(
        trace_value.candidates_bf16.data(),
        (local_rows + 1 + selected_rows) * request.shape.head_dim), 4);
    segment(response, "indices", std::span<const std::int32_t>(
        trace_value.indices.data(), trace_value.indices.size()), 8);
    segment(response, "attention", std::span<const std::uint16_t>(
        trace_value.attention_bf16.data(), qcount), 4);
    segment(response, "inverse", std::span<const std::uint16_t>(
        trace_value.inverse_bf16.data(), qcount), 4);
  }
  return response;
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
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument = argv[i];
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
    const std::string response = run_request(parse(line));
    if (_mm_getcsr() != initial) die("production call changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
