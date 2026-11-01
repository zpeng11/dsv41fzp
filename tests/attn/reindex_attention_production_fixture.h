#pragma once

#include "df/attn/reindex_attention.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <utility>
#include <vector>
#include <xmmintrin.h>

// P0059 shared Reindex main-attention fixture. Only the public production
// header is included; private shapes and traces are supplied through
// shape_value<>() and trace<>(). The local source is n=min(p,W-1)+1 rows, the
// selection cap is M=min(512,N), the block grid is ceil(N/8), and the explicit
// candidate pool contributes U=(P-1)*8+(N-latest*8) expanded slots. Histories
// stay exactly N=p+1 rows in both paths, while the pool may skip interior
// blocks as long as it stays ascending and ends with the latest block.
namespace reindex_attention_test {

namespace attn = df::attn;
namespace core = df::core;
namespace quant = df::quant;

inline constexpr std::size_t kPad = 3;
inline constexpr std::size_t kRope = core::kRopeDim;
inline constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
inline constexpr std::size_t kTopkBlocks = attn::kCandidateTopkBlocks;
inline constexpr std::uint8_t kFill8 = 0xA5u;
inline constexpr std::uint16_t kFill16 = 0xA5A5u;
inline constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;
inline constexpr std::int32_t kFillI32 = static_cast<std::int32_t>(0x5A5A5A5Au);
inline constexpr std::uint16_t kSharedHalf = 0x3F3Fu;
inline constexpr std::uint32_t kSharedSink = 0x3F3F3F3Fu;

inline constexpr std::array<std::uint16_t, 12> kInputAnchors = {
    0x3F81u, 0xBF42u, 0x3EA7u, 0x4001u, 0xBE93u, 0x3D81u,
    0x8000u, 0x0001u, 0x4123u, 0xC0A0u, 0x3F00u, 0xBF80u};
inline constexpr std::array<std::uint16_t, 12> kNormAnchors = {
    0x3F80u, 0xBF40u, 0x4040u, 0x3F00u, 0xBE80u, 0x3E80u,
    0x4080u, 0xC000u, 0x3FC0u, 0x4000u, 0xBF00u, 0x3F20u};
inline constexpr std::array<std::uint16_t, 12> kGroupAnchors = {
    0x3F80u, 0xBF00u, 0x3E80u, 0xBE00u, 0x4000u, 0xBF80u,
    0x3D80u, 0xBD00u, 0x4080u, 0xC000u, 0x3F40u, 0xBE80u};
inline constexpr std::array<std::uint32_t, 4> kSinkAnchors = {
    0x3F800000u, 0xBF800000u, 0x3F000000u, 0xBF000000u};

class MxcsrRestore {
 public:
  MxcsrRestore() : saved_(_mm_getcsr()) {}
  ~MxcsrRestore() { _mm_setcsr(saved_); }
  MxcsrRestore(const MxcsrRestore&) = delete;
  MxcsrRestore& operator=(const MxcsrRestore&) = delete;

 private:
  unsigned saved_;
};

struct Shape {
  std::size_t dim = 32;
  std::size_t q_rank = 32;
  std::size_t heads = 2;
  std::size_t head_dim = 64;
  std::size_t groups = 2;
  std::size_t o_rank = 32;
  std::size_t index_heads = 2;
  std::size_t index_head_dim = 64;

  bool operator==(const Shape&) const = default;
};

struct Geometry {
  std::size_t local_rows = 0;
  std::size_t source_rows = 0;
  std::size_t rows = 0;
  std::size_t selected_rows = 0;
  std::size_t block_count = 0;
  std::size_t block_limit = 0;
  std::size_t latest_block = 0;
  std::size_t pool_slots = 0;
  std::size_t slots = 0;
  std::size_t attention_blocks = 0;
  std::size_t candidate_rows = 0;
  std::size_t q_count = 0;
  std::size_t index_width = 0;
  std::size_t group_k = 0;
  std::size_t middle = 0;

  bool operator==(const Geometry&) const = default;
};

inline std::size_t div_ceil(std::size_t value, std::size_t divisor) {
  return value / divisor + (value % divisor != 0);
}

inline std::size_t default_block_count(std::size_t rows) {
  return div_ceil(rows, kBlockSize);
}

inline std::size_t default_block_limit(std::size_t rows) {
  return std::min(kTopkBlocks, default_block_count(rows));
}

inline std::vector<std::int32_t> default_blocks(std::size_t rows) {
  const std::size_t count = default_block_count(rows);
  const std::size_t limit = default_block_limit(rows);
  std::vector<std::int32_t> blocks;
  blocks.reserve(limit);
  if (limit == count) {
    for (std::size_t block = 0; block < count; ++block)
      blocks.push_back(static_cast<std::int32_t>(block));
    return blocks;
  }
  for (std::size_t block = 0; block + 1 < limit; ++block)
    blocks.push_back(static_cast<std::int32_t>(block));
  blocks.push_back(static_cast<std::int32_t>(count - 1));
  return blocks;
}

inline Geometry make_geometry(const Shape& shape, std::uint32_t position,
                              std::size_t block_limit) {
  Geometry geo;
  geo.local_rows =
      std::min<std::size_t>(position, attn::kReindexAttentionWindow - 1);
  geo.source_rows = geo.local_rows + 1;
  geo.rows = static_cast<std::size_t>(position) + 1;
  geo.selected_rows = std::min(attn::kReindexAttentionTopk, geo.rows);
  geo.block_count = default_block_count(geo.rows);
  geo.block_limit = std::min(kTopkBlocks, geo.block_count);
  geo.latest_block = (geo.rows - 1) / kBlockSize;
  geo.pool_slots = (block_limit - 1) * kBlockSize +
                   (geo.rows - geo.latest_block * kBlockSize);
  geo.slots = (position == 0 ? 1 : attn::kReindexAttentionWindow) +
              geo.selected_rows;
  geo.attention_blocks = div_ceil(geo.slots, attn::kAttentionBlock);
  geo.candidate_rows = geo.source_rows + geo.selected_rows;
  geo.q_count = shape.heads * shape.head_dim;
  geo.index_width = shape.index_heads * shape.index_head_dim;
  geo.group_k = geo.q_count / shape.groups;
  geo.middle = shape.groups * shape.o_rank;
  return geo;
}

inline std::vector<std::int32_t> expand_blocks(
    const std::vector<std::int32_t>& blocks, std::size_t visible_rows) {
  std::vector<std::int32_t> slots;
  for (const std::int32_t block : blocks) {
    if (block < 0) continue;
    const std::size_t start = static_cast<std::size_t>(block) * kBlockSize;
    if (start >= visible_rows) continue;
    const std::size_t stop = std::min(start + kBlockSize, visible_rows);
    for (std::size_t slot = start; slot < stop; ++slot)
      slots.push_back(static_cast<std::int32_t>(slot));
  }
  return slots;
}

inline std::uint8_t valid_code(std::size_t index) {
  index %= 254;
  return static_cast<std::uint8_t>(index < 127 ? index : index + 1);
}

inline std::vector<std::uint16_t> sequence(
    std::size_t length, const std::array<std::uint16_t, 12>& anchors,
    std::size_t offset) {
  std::vector<std::uint16_t> result(length);
  for (std::size_t index = 0; index < length; ++index)
    result[index] = anchors[(index + offset) % anchors.size()];
  return result;
}

inline std::vector<std::uint16_t> local_history(std::size_t rows,
                                                std::size_t head_dim) {
  std::vector<std::uint16_t> result(rows * head_dim);
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t channel = 0; channel < head_dim; ++channel)
      result[row * head_dim + channel] =
          kInputAnchors[(channel + 7 + row * 5) % kInputAnchors.size()];
  return result;
}

inline void fill_matrix(std::vector<std::uint8_t>& codes,
                        std::vector<std::uint8_t>& scales, std::size_t n,
                        std::size_t k, std::size_t seed,
                        std::uint8_t scale_base = 0x7Au) {
  codes.resize(n * k);
  scales.resize((n / 32) * (k / 32));
  for (std::size_t row = 0; row < n; ++row)
    for (std::size_t column = 0; column < k; ++column)
      codes[row * k + column] =
          valid_code(row * 5 + column * 3 + column / 11 + seed);
  const std::size_t stride = k / 32;
  for (std::size_t band = 0; band < n / 32; ++band)
    for (std::size_t block = 0; block < stride; ++block)
      scales[band * stride + block] =
          static_cast<std::uint8_t>(scale_base + (band * 3 + block + seed) % 4);
}

inline void fill_grouped(std::vector<std::uint16_t>& weight,
                         std::size_t groups, std::size_t rows,
                         std::size_t width, std::size_t seed = 0) {
  weight.resize(groups * rows * width);
  for (std::size_t group = 0; group < groups; ++group)
    for (std::size_t row = 0; row < rows; ++row)
      for (std::size_t column = 0; column < width; ++column)
        weight[(group * rows + row) * width + column] =
            kGroupAnchors[(group * 7 + row * 5 + column * 3 + column / 9 +
                           seed) %
                          kGroupAnchors.size()];
}

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                     values.end(), [fill](T value) { return value == fill; });
}

template <class T>
bool all_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::all_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value == fill; });
}

template <class T>
bool any_not_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

template <class T>
bool prefix_equal(const std::vector<T>& left, const std::vector<T>& right,
                  std::size_t count) {
  return std::equal(left.begin(),
                    left.begin() + static_cast<std::ptrdiff_t>(count),
                    right.begin());
}

class Inputs {
 public:
  Shape shape;
  std::uint32_t position;
  std::vector<std::int32_t> blocks;
  Geometry geo;

  // Borrowed read-only materials.
  std::vector<std::uint16_t> input, swa;
  std::vector<std::uint8_t> main_packed, main_scales;
  std::vector<std::uint8_t> index_packed, index_scales;
  std::vector<std::uint16_t> q_norm_weight, kv_norm_weight;
  std::vector<std::uint32_t> sink;
  std::vector<std::uint8_t> wq_a_codes, wq_a_scales;
  std::vector<std::uint8_t> wq_b_codes, wq_b_scales;
  std::vector<std::uint8_t> wkv_codes, wkv_scales;
  std::vector<std::uint16_t> wo_a_weight;
  std::vector<std::uint8_t> wo_b_codes, wo_b_scales;
  std::vector<std::uint8_t> index_wq_b_codes, index_wq_b_scales;
  std::vector<std::uint16_t> index_weights_proj;

  explicit Inputs(Shape shape_ = Shape{}, std::uint32_t position_ = 7)
      : shape(shape_), position(position_) {
    blocks = default_blocks(static_cast<std::size_t>(position_) + 1);
    geo = make_geometry(shape_, position_, blocks.size());
    reset();
  }

  Inputs(Shape shape_, std::uint32_t position_,
         std::vector<std::int32_t> blocks_)
      : shape(shape_), position(position_), blocks(std::move(blocks_)) {
    geo = make_geometry(shape_, position_, blocks.size());
    reset();
  }

  std::size_t rows() const { return static_cast<std::size_t>(position) + 1; }
  std::size_t pool_size() const { return geo.pool_slots; }

  void reset() {
    input = sequence(shape.dim, kInputAnchors, 0);
    swa = local_history(geo.local_rows, shape.head_dim);
    q_norm_weight = sequence(shape.q_rank, kNormAnchors, 2);
    kv_norm_weight = sequence(shape.head_dim, kNormAnchors, 7);
    sink.resize(shape.heads);
    for (std::size_t head = 0; head < shape.heads; ++head)
      sink[head] = kSinkAnchors[head % kSinkAnchors.size()];

    main_packed.resize(geo.rows * (shape.head_dim / 2));
    main_scales.resize(geo.rows * (shape.head_dim / 16));
    for (std::size_t row = 0; row < geo.rows; ++row) {
      for (std::size_t byte = 0; byte < shape.head_dim / 2; ++byte)
        main_packed[row * (shape.head_dim / 2) + byte] =
            static_cast<std::uint8_t>(((row * 53 + byte * 29) ^ (byte * 11)) &
                                      0xFF);
      for (std::size_t group = 0; group < shape.head_dim / 16; ++group)
        main_scales[row * (shape.head_dim / 16) + group] =
            static_cast<std::uint8_t>(118 + ((row * 3 + 1) % 5));
    }
    index_packed.resize(geo.rows * (shape.index_head_dim / 2));
    index_scales.resize(geo.rows * (shape.index_head_dim / 32));
    for (std::size_t row = 0; row < geo.rows; ++row) {
      for (std::size_t byte = 0; byte < shape.index_head_dim / 2; ++byte)
        index_packed[row * (shape.index_head_dim / 2) + byte] =
            static_cast<std::uint8_t>(
                ((row * 37 + byte * 17) ^ (byte * 5)) & 0xFF);
      for (std::size_t group = 0; group < shape.index_head_dim / 32; ++group)
        index_scales[row * (shape.index_head_dim / 32) + group] =
            static_cast<std::uint8_t>(125 + ((row * 3 + 1) % 3));
    }

    fill_matrix(wq_a_codes, wq_a_scales, shape.q_rank, shape.dim, 1);
    fill_matrix(wq_b_codes, wq_b_scales, geo.q_count, shape.q_rank, 2, 0x74u);
    fill_matrix(wkv_codes, wkv_scales, shape.head_dim, shape.dim, 7);
    fill_grouped(wo_a_weight, shape.groups, shape.o_rank, geo.group_k, 2);
    fill_matrix(wo_b_codes, wo_b_scales, shape.dim, geo.middle, 3);
    fill_matrix(index_wq_b_codes, index_wq_b_scales, geo.index_width,
                shape.q_rank, 11, 0x74u);
    index_weights_proj = sequence(shape.index_heads * shape.dim,
                                  kInputAnchors, 3);
  }

  // Zero every parameter payload while preserving real dimensions and a finite,
  // valid history.
  void zero_weights() {
    const auto zero_fp8 = [](std::vector<std::uint8_t>& codes,
                             std::vector<std::uint8_t>& scales) {
      std::fill(codes.begin(), codes.end(), std::uint8_t{0});
      std::fill(scales.begin(), scales.end(), std::uint8_t{0x7F});
    };
    zero_fp8(wq_a_codes, wq_a_scales);
    zero_fp8(wq_b_codes, wq_b_scales);
    zero_fp8(wkv_codes, wkv_scales);
    zero_fp8(wo_b_codes, wo_b_scales);
    zero_fp8(index_wq_b_codes, index_wq_b_scales);
    std::fill(wo_a_weight.begin(), wo_a_weight.end(), std::uint16_t{0});
    std::fill(index_weights_proj.begin(), index_weights_proj.end(),
              std::uint16_t{0});
    std::fill(sink.begin(), sink.end(), std::uint32_t{0});
  }

  // All-zero scenario: every read-only payload becomes zero except the scale
  // codes, which keep the accepted positive domains.
  void zero_material() {
    std::fill(input.begin(), input.end(), std::uint16_t{0});
    std::fill(swa.begin(), swa.end(), std::uint16_t{0});
    std::fill(main_packed.begin(), main_packed.end(), std::uint8_t{0});
    std::fill(main_scales.begin(), main_scales.end(), std::uint8_t{0x38});
    std::fill(index_packed.begin(), index_packed.end(), std::uint8_t{0});
    std::fill(index_scales.begin(), index_scales.end(), std::uint8_t{0x7F});
    std::fill(q_norm_weight.begin(), q_norm_weight.end(), std::uint16_t{0});
    std::fill(kv_norm_weight.begin(), kv_norm_weight.end(), std::uint16_t{0});
    std::fill(sink.begin(), sink.end(), std::uint32_t{0});
    const auto zero_fp8 = [](std::vector<std::uint8_t>& codes,
                             std::vector<std::uint8_t>& scales) {
      std::fill(codes.begin(), codes.end(), std::uint8_t{0});
      std::fill(scales.begin(), scales.end(), std::uint8_t{0x7F});
    };
    zero_fp8(wq_a_codes, wq_a_scales);
    zero_fp8(wq_b_codes, wq_b_scales);
    zero_fp8(wkv_codes, wkv_scales);
    zero_fp8(wo_b_codes, wo_b_scales);
    zero_fp8(index_wq_b_codes, index_wq_b_scales);
    std::fill(wo_a_weight.begin(), wo_a_weight.end(), std::uint16_t{0});
    std::fill(index_weights_proj.begin(), index_weights_proj.end(),
              std::uint16_t{0});
  }

  void make_public_probe() { zero_weights(); }

  std::span<const std::uint16_t> input_span() const {
    return {input.data(), shape.dim};
  }
  std::span<const std::uint16_t> swa_span() const {
    return {swa.data(), geo.local_rows * shape.head_dim};
  }

  attn::ReindexAttentionHistory history() const {
    return {swa_span(),
            std::span<const std::uint8_t>(main_packed),
            std::span<const std::uint8_t>(main_scales),
            {std::span<const std::uint8_t>(index_packed),
             std::span<const std::uint8_t>(index_scales)}};
  }

  attn::CandidatePool pool() const {
    return {position, geo.rows, blocks};
  }

  attn::ReindexAttentionParams params() const {
    return {
        {quant::Fp8Matrix{shape.q_rank, shape.dim, wq_a_codes, wq_a_scales},
         quant::Fp8Matrix{geo.q_count, shape.q_rank, wq_b_codes, wq_b_scales},
         quant::Fp8Matrix{shape.head_dim, shape.dim, wkv_codes, wkv_scales},
         q_norm_weight, kv_norm_weight},
        {quant::Fp8Matrix{geo.index_width, shape.q_rank, index_wq_b_codes,
                          index_wq_b_scales},
         index_weights_proj},
        {core::Bf16GroupedMatrix{shape.groups, shape.o_rank, geo.group_k,
                                 wo_a_weight},
         quant::Fp8Matrix{shape.dim, geo.middle, wo_b_codes, wo_b_scales}},
        sink};
  }

  template <class ShapeT>
  ShapeT shape_value() const {
    return {shape.dim, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
            shape.o_rank, shape.index_heads, shape.index_head_dim};
  }

  bool readonly_equal(const Inputs& other) const {
    return shape == other.shape && position == other.position &&
           blocks == other.blocks && input == other.input &&
           swa == other.swa && main_packed == other.main_packed &&
           main_scales == other.main_scales &&
           index_packed == other.index_packed &&
           index_scales == other.index_scales &&
           q_norm_weight == other.q_norm_weight &&
           kv_norm_weight == other.kv_norm_weight && sink == other.sink &&
           wq_a_codes == other.wq_a_codes && wq_a_scales == other.wq_a_scales &&
           wq_b_codes == other.wq_b_codes && wq_b_scales == other.wq_b_scales &&
           wkv_codes == other.wkv_codes && wkv_scales == other.wkv_scales &&
           wo_a_weight == other.wo_a_weight && wo_b_codes == other.wo_b_codes &&
           wo_b_scales == other.wo_b_scales &&
           index_wq_b_codes == other.index_wq_b_codes &&
           index_wq_b_scales == other.index_wq_b_scales &&
           index_weights_proj == other.index_weights_proj;
  }
};

// Shared read-only descriptors: every half-typed material and every byte view
// share one actual uint16_t buffer whose 0x3F bytes are simultaneously a finite
// FP8 code, an accepted positive history/weight scale, a legal E2M1 nibble pair
// and a finite BF16 pattern. The sink keeps an independent uint32_t buffer so no
// cross-type reinterpretation is required. Block ids are a separate valid
// ascending vector.
class SharedReadonly {
 public:
  Shape shape;
  std::uint32_t position;
  std::vector<std::int32_t> blocks;
  Geometry geo;
  std::vector<std::uint16_t> storage;
  std::vector<std::uint32_t> sink_storage;

  explicit SharedReadonly(Shape shape_ = Shape{}, std::uint32_t position_ = 7)
      : shape(shape_),
        position(position_),
        blocks(default_blocks(static_cast<std::size_t>(position_) + 1)),
        geo(make_geometry(shape_, position_, blocks.size())) {
    const std::size_t bytes = shared_bytes();
    storage.assign((bytes + 1) / 2, kSharedHalf);
    sink_storage.assign(shape.heads, kSharedSink);
  }

  std::span<const std::uint8_t> bytes(std::size_t count) const {
    return {reinterpret_cast<const std::uint8_t*>(storage.data()), count};
  }
  std::span<const std::uint16_t> halves(std::size_t count) const {
    return {reinterpret_cast<const std::uint16_t*>(storage.data()), count};
  }
  std::span<const std::uint32_t> words(std::size_t count) const {
    return {sink_storage.data(), count};
  }

  std::span<const std::uint16_t> input_span() const {
    return halves(shape.dim);
  }
  std::span<const std::uint16_t> swa_span() const {
    return halves(geo.local_rows * shape.head_dim);
  }

  attn::ReindexAttentionHistory history() const {
    return {swa_span(),
            bytes(geo.rows * (shape.head_dim / 2)),
            bytes(geo.rows * (shape.head_dim / 16)),
            {bytes(geo.rows * (shape.index_head_dim / 2)),
             bytes(geo.rows * (shape.index_head_dim / 32))}};
  }

  attn::CandidatePool pool() const {
    return {position, geo.rows, blocks};
  }

  attn::ReindexAttentionParams params() const {
    return {
        {quant::Fp8Matrix{shape.q_rank, shape.dim,
                          bytes(shape.q_rank * shape.dim),
                          bytes((shape.q_rank / 32) * (shape.dim / 32))},
         quant::Fp8Matrix{geo.q_count, shape.q_rank,
                          bytes(geo.q_count * shape.q_rank),
                          bytes((geo.q_count / 32) * (shape.q_rank / 32))},
         quant::Fp8Matrix{shape.head_dim, shape.dim,
                          bytes(shape.head_dim * shape.dim),
                          bytes((shape.head_dim / 32) * (shape.dim / 32))},
         halves(shape.q_rank), halves(shape.head_dim)},
        {quant::Fp8Matrix{geo.index_width, shape.q_rank,
                          bytes(geo.index_width * shape.q_rank),
                          bytes((geo.index_width / 32) * (shape.q_rank / 32))},
         halves(shape.index_heads * shape.dim)},
        {core::Bf16GroupedMatrix{shape.groups, shape.o_rank, geo.group_k,
                                 halves(shape.groups * shape.o_rank *
                                        geo.group_k)},
         quant::Fp8Matrix{shape.dim, geo.middle,
                          bytes(shape.dim * geo.middle),
                          bytes((shape.dim / 32) * (geo.middle / 32))}},
        words(shape.heads)};
  }

 private:
  std::size_t shared_bytes() const {
    const std::size_t half_count = std::max(
        {shape.dim, geo.local_rows * shape.head_dim, shape.q_rank,
         shape.head_dim, shape.groups * shape.o_rank * geo.group_k,
         shape.index_heads * shape.dim});
    const std::size_t byte_count = std::max(
        {geo.rows * (shape.head_dim / 2), geo.rows * (shape.head_dim / 16),
         geo.rows * (shape.index_head_dim / 2),
         geo.rows * (shape.index_head_dim / 32), shape.dim * geo.middle,
         (shape.dim / 32) * (geo.middle / 32), geo.q_count * shape.q_rank,
         (geo.q_count / 32) * (shape.q_rank / 32), geo.index_width * shape.q_rank,
         (geo.index_width / 32) * (shape.q_rank / 32),
         shape.q_rank * shape.dim, (shape.q_rank / 32) * (shape.dim / 32),
         shape.head_dim * shape.dim, (shape.head_dim / 32) * (shape.dim / 32)});
    return std::max(half_count * sizeof(std::uint16_t),
                    std::max(byte_count, shape.heads * sizeof(std::uint32_t)));
  }
};

inline constexpr int kWorkRoleCount = 62;
inline constexpr int kOutRoleCount = 3;
inline constexpr int kTraceRoleCount = 6;

inline std::size_t work_required(const Shape& shape, const Geometry& geo,
                                 int role) {
  const std::size_t slot_values = shape.heads * geo.slots;
  const std::size_t attention_block_values = shape.heads * geo.attention_blocks;
  switch (role) {
    case 0: return shape.dim;
    case 1: return shape.dim / 32;
    case 2: return shape.q_rank;
    case 3: return shape.q_rank / 32;
    case 4: return shape.dim;
    case 5: return shape.dim / 32;
    case 6: return shape.q_rank;
    case 7: return shape.q_rank;
    case 8: return shape.head_dim;
    case 9: return shape.head_dim;
    case 10: return shape.q_rank;
    case 11: return shape.q_rank;
    case 12: return shape.head_dim;
    case 13: return geo.q_count;
    case 14: return shape.head_dim;
    case 15: return shape.q_rank;
    case 16: return geo.q_count;
    case 17: return shape.head_dim;
    case 18: return (shape.heads + 1) * kRope;
    case 19: return shape.heads * kRope;
    case 20: return geo.q_count;
    case 21: return shape.head_dim;
    case 22: return shape.head_dim;
    case 23: return shape.head_dim / 32;
    case 24: return shape.head_dim;
    case 25: return shape.q_rank;
    case 26: return shape.q_rank / 32;
    case 27: return shape.index_heads;
    case 28: return kRope;
    case 29: return geo.index_width;
    case 30: return geo.index_width;
    case 31: return geo.index_width;
    case 32: return geo.index_width / 2;
    case 33: return geo.index_width / 32;
    case 34: return shape.index_heads;
    case 35: return shape.index_heads;
    case 36: return shape.index_head_dim;
    case 37: return geo.pool_slots;
    case 38: return geo.pool_slots;
    case 39: return geo.selected_rows;
    case 40: return geo.selected_rows;
    case 41: return geo.candidate_rows * shape.head_dim;
    case 42: return geo.slots;
    case 43: return slot_values;
    case 44: return slot_values;
    case 45: return slot_values;
    case 46: return attention_block_values;
    case 47: return attention_block_values;
    case 48: return attention_block_values;
    case 49: return attention_block_values;
    case 50: return geo.q_count;
    case 51: return geo.q_count;
    case 52: return shape.heads;
    case 53: return shape.heads;
    case 54: return geo.q_count;
    case 55: return geo.q_count;
    case 56: return geo.middle;
    case 57: return geo.middle;
    case 58: return geo.middle;
    case 59: return geo.middle / 32;
    case 60: return shape.dim;
    default: return shape.dim;
  }
}

inline std::size_t out_required(const Shape& shape, const Geometry& geo,
                                int role) {
  switch (role) {
    case 0: return shape.dim;
    case 1: return shape.head_dim;
    default: return geo.selected_rows;
  }
}

inline std::size_t trace_required(const Shape& shape, const Geometry& geo,
                                  int role) {
  switch (role) {
    case 0: return shape.q_rank;
    case 1: return geo.q_count;
    case 2: return geo.candidate_rows * shape.head_dim;
    case 3: return geo.slots;
    case 4: return geo.q_count;
    default: return geo.q_count;
  }
}

inline std::size_t work_size(const Shape& shape, const Geometry& geo, int role) {
  return work_required(shape, geo, role);
}

inline void shrink_work(attn::ReindexAttentionWorkspace& work, int role,
                        std::size_t size);
inline void shrink_out(attn::ReindexAttentionBuffers& out, int role,
                       std::size_t size);
template <class Trace>
void shrink_trace(Trace& trace, int role, std::size_t size);

class Arena {
 public:
  Shape shape;
  std::uint32_t position;
  std::vector<std::int32_t> blocks;
  Geometry geo;

  // Nested projection workspace.
  std::vector<std::uint8_t> q_a_codes, q_a_scales, q_b_codes, q_b_scales;
  std::vector<std::uint8_t> kv_linear_codes, kv_linear_scales;
  std::vector<std::uint32_t> q_norm_normalized, q_norm_weighted;
  std::vector<std::uint32_t> kv_norm_normalized, kv_norm_weighted;
  std::vector<std::uint16_t> q_a_bf16, inner_qr_bf16, kv_projected_bf16;
  std::vector<std::uint16_t> q_bf16, kv_bf16;

  // Top-level composition workspace.
  std::vector<std::uint16_t> qr_bf16, projected_q_bf16, projected_kv_bf16;
  std::vector<std::uint32_t> forward_rope_bits, inverse_rope_bits;
  std::vector<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::vector<std::uint8_t> kv_codes, kv_scales;
  std::vector<std::uint16_t> work_current_kv_bf16;

  // Nested Reindex indexer workspace.
  std::vector<std::uint8_t> index_q_codes, index_q_scales;
  std::vector<std::uint32_t> index_weights_accumulator, index_q_rope_bits;
  std::vector<std::uint16_t> index_q_projected, index_q_rotated;
  std::vector<std::uint16_t> index_q_reconstructed;
  std::vector<std::uint8_t> index_q_packed, index_q_scales_packed;
  std::vector<std::uint16_t> index_weights_projected, index_weights_scaled;
  std::vector<std::uint16_t> index_k_row;
  std::vector<std::uint16_t> index_pool_score;
  std::vector<std::int32_t> index_pool_slots;
  std::vector<std::int32_t> index_selected;

  // Top-level selection staging, kept apart from the nested indexer buffer.
  std::vector<std::int32_t> work_selected;
  std::vector<std::uint16_t> candidates_bf16;
  std::vector<std::int32_t> indices;

  // Sparse attention workspace.
  std::vector<std::uint32_t> score_bits, exp_bits;
  std::vector<std::uint16_t> weight_bf16;
  std::vector<std::uint32_t> max_bits, rescale_bits, block_sum_bits;
  std::vector<std::uint32_t> running_sum_bits, numerator_bits, normalized_bits;
  std::vector<std::uint32_t> sink_exp_bits, normalizer_bits;
  std::vector<std::uint16_t> attention_bf16, inverse_bf16;

  // Nested output-projection workspace.
  std::vector<std::uint32_t> wo_a_accumulator_bits;
  std::vector<std::uint16_t> wo_a_bf16;
  std::vector<std::uint8_t> wo_b_input_codes, wo_b_input_scales;
  std::vector<std::uint16_t> wo_b_result_bf16;
  std::vector<std::uint16_t> work_hidden_bf16;

  // Formal outputs; each carries an explicit tail canary.
  std::vector<std::uint16_t> hidden_out, current_kv_out;
  std::vector<std::int32_t> selected_out;

  // Observation buffers, one per trace field.
  std::vector<std::uint16_t> t_qr_bf16, t_rotated_q_bf16, t_candidates_bf16;
  std::vector<std::int32_t> t_indices;
  std::vector<std::uint16_t> t_attention_bf16, t_inverse_bf16;

  explicit Arena(const Inputs& inputs)
      : shape(inputs.shape),
        position(inputs.position),
        blocks(inputs.blocks),
        geo(inputs.geo) {
    allocate();
    reset();
  }

  attn::ReindexAttentionWorkspace workspace() {
    attn::ReindexAttentionWorkspace result{};
    result.projection.q_a_linear = {q_a_codes, q_a_scales};
    result.projection.q_b_linear = {q_b_codes, q_b_scales};
    result.projection.kv_linear = {kv_linear_codes, kv_linear_scales};
    result.projection.q_norm = {q_norm_normalized, q_norm_weighted};
    result.projection.kv_norm = {kv_norm_normalized, kv_norm_weighted};
    result.projection.q_a_bf16 = q_a_bf16;
    result.projection.qr_bf16 = inner_qr_bf16;
    result.projection.kv_projected_bf16 = kv_projected_bf16;
    result.projection.q_bf16 = q_bf16;
    result.projection.kv_bf16 = kv_bf16;
    result.qr_bf16 = qr_bf16;
    result.projected_q_bf16 = projected_q_bf16;
    result.projected_kv_bf16 = projected_kv_bf16;
    result.forward_rope.rotated_bits = forward_rope_bits;
    result.inverse_rope.rotated_bits = inverse_rope_bits;
    result.rotated_q_bf16 = rotated_q_bf16;
    result.rotated_kv_bf16 = rotated_kv_bf16;
    result.kv_codes = kv_codes;
    result.kv_scales = kv_scales;
    result.current_kv_bf16 = work_current_kv_bf16;
    result.indexer.q_projection = {index_q_codes, index_q_scales};
    result.indexer.weights_projection.accumulator_bits =
        index_weights_accumulator;
    result.indexer.q_rope.rotated_bits = index_q_rope_bits;
    result.indexer.q_projected_bf16 = index_q_projected;
    result.indexer.q_rotated_bf16 = index_q_rotated;
    result.indexer.q_reconstructed_bf16 = index_q_reconstructed;
    result.indexer.q_packed = index_q_packed;
    result.indexer.q_scales = index_q_scales_packed;
    result.indexer.weights_projected_bf16 = index_weights_projected;
    result.indexer.weights_scaled_bf16 = index_weights_scaled;
    result.indexer.k_row_bf16 = index_k_row;
    result.indexer.pool_score_bf16 = index_pool_score;
    result.indexer.pool_slots = index_pool_slots;
    result.indexer.selected = index_selected;
    result.selected = work_selected;
    result.candidates_bf16 = candidates_bf16;
    result.indices = indices;
    result.attention.score_bits = score_bits;
    result.attention.exp_bits = exp_bits;
    result.attention.weight_bf16 = weight_bf16;
    result.attention.max_bits = max_bits;
    result.attention.rescale_bits = rescale_bits;
    result.attention.block_sum_bits = block_sum_bits;
    result.attention.running_sum_bits = running_sum_bits;
    result.attention.numerator_bits = numerator_bits;
    result.attention.normalized_bits = normalized_bits;
    result.attention.sink_exp_bits = sink_exp_bits;
    result.attention.normalizer_bits = normalizer_bits;
    result.attention_bf16 = attention_bf16;
    result.inverse_bf16 = inverse_bf16;
    result.output_projection.wo_a.accumulator_bits = wo_a_accumulator_bits;
    result.output_projection.wo_a_bf16 = wo_a_bf16;
    result.output_projection.wo_b.input_codes = wo_b_input_codes;
    result.output_projection.wo_b.input_scales = wo_b_input_scales;
    result.output_projection.result_bf16 = wo_b_result_bf16;
    result.hidden_bf16 = work_hidden_bf16;
    return result;
  }

  attn::ReindexAttentionWorkspace workspace_exact() {
    attn::ReindexAttentionWorkspace result = workspace();
    for (int role = 0; role < kWorkRoleCount; ++role)
      shrink_work(result, role, work_required(shape, geo, role));
    return result;
  }

  attn::ReindexAttentionBuffers buffers() {
    return {hidden_out, current_kv_out, selected_out};
  }

  attn::ReindexAttentionBuffers buffers_exact() {
    attn::ReindexAttentionBuffers result = buffers();
    for (int role = 0; role < kOutRoleCount; ++role)
      shrink_out(result, role, out_required(shape, geo, role));
    return result;
  }

  template <class Trace>
  Trace trace() {
    return Trace{.qr_bf16 = t_qr_bf16,
                 .rotated_q_bf16 = t_rotated_q_bf16,
                 .candidates_bf16 = t_candidates_bf16,
                 .indices = t_indices,
                 .attention_bf16 = t_attention_bf16,
                 .inverse_bf16 = t_inverse_bf16};
  }

  template <class Trace>
  Trace trace_exact() {
    Trace result = trace<Trace>();
    for (int role = 0; role < kTraceRoleCount; ++role)
      shrink_trace(result, role, trace_required(shape, geo, role));
    return result;
  }

  std::span<std::uint16_t> hidden_prefix() {
    return {hidden_out.data(), shape.dim};
  }
  std::span<std::uint16_t> current_prefix() {
    return {current_kv_out.data(), shape.head_dim};
  }
  std::span<std::int32_t> selected_prefix() {
    return {selected_out.data(), geo.selected_rows};
  }

  void reset() {
    for (std::vector<std::uint8_t>* field :
         {&q_a_codes, &q_a_scales, &q_b_codes, &q_b_scales,
          &kv_linear_codes, &kv_linear_scales, &kv_codes, &kv_scales,
          &index_q_codes, &index_q_scales, &index_q_packed,
          &index_q_scales_packed, &wo_b_input_codes, &wo_b_input_scales})
      std::fill(field->begin(), field->end(), kFill8);
    for (std::vector<std::uint32_t>* field :
         {&q_norm_normalized, &q_norm_weighted, &kv_norm_normalized,
          &kv_norm_weighted, &forward_rope_bits, &inverse_rope_bits,
          &index_weights_accumulator, &index_q_rope_bits, &score_bits,
          &exp_bits, &max_bits, &rescale_bits, &block_sum_bits,
          &running_sum_bits, &numerator_bits, &normalized_bits, &sink_exp_bits,
          &normalizer_bits, &wo_a_accumulator_bits})
      std::fill(field->begin(), field->end(), kFill32);
    for (std::vector<std::uint16_t>* field :
         {&q_a_bf16, &inner_qr_bf16, &kv_projected_bf16, &q_bf16, &kv_bf16,
          &qr_bf16, &projected_q_bf16, &projected_kv_bf16, &rotated_q_bf16,
          &rotated_kv_bf16, &work_current_kv_bf16, &index_q_projected,
          &index_q_rotated, &index_q_reconstructed, &index_weights_projected,
          &index_weights_scaled, &index_k_row, &index_pool_score,
          &candidates_bf16, &weight_bf16, &attention_bf16, &inverse_bf16,
          &wo_a_bf16, &wo_b_result_bf16, &work_hidden_bf16, &hidden_out,
          &current_kv_out, &t_qr_bf16, &t_rotated_q_bf16, &t_candidates_bf16,
          &t_attention_bf16, &t_inverse_bf16})
      std::fill(field->begin(), field->end(), kFill16);
    for (std::vector<std::int32_t>* field :
         {&index_pool_slots, &index_selected, &work_selected, &indices,
          &selected_out, &t_indices})
      std::fill(field->begin(), field->end(), kFillI32);
  }

  bool tails_intact() const {
    return tail_is(q_a_codes, work_size(shape, geo, 0), kFill8) &&
           tail_is(q_a_scales, work_size(shape, geo, 1), kFill8) &&
           tail_is(q_b_codes, work_size(shape, geo, 2), kFill8) &&
           tail_is(q_b_scales, work_size(shape, geo, 3), kFill8) &&
           tail_is(kv_linear_codes, work_size(shape, geo, 4), kFill8) &&
           tail_is(kv_linear_scales, work_size(shape, geo, 5), kFill8) &&
           tail_is(q_norm_normalized, work_size(shape, geo, 6), kFill32) &&
           tail_is(q_norm_weighted, work_size(shape, geo, 7), kFill32) &&
           tail_is(kv_norm_normalized, work_size(shape, geo, 8), kFill32) &&
           tail_is(kv_norm_weighted, work_size(shape, geo, 9), kFill32) &&
           tail_is(q_a_bf16, work_size(shape, geo, 10), kFill16) &&
           tail_is(inner_qr_bf16, work_size(shape, geo, 11), kFill16) &&
           tail_is(kv_projected_bf16, work_size(shape, geo, 12), kFill16) &&
           tail_is(q_bf16, work_size(shape, geo, 13), kFill16) &&
           tail_is(kv_bf16, work_size(shape, geo, 14), kFill16) &&
           tail_is(qr_bf16, work_size(shape, geo, 15), kFill16) &&
           tail_is(projected_q_bf16, work_size(shape, geo, 16), kFill16) &&
           tail_is(projected_kv_bf16, work_size(shape, geo, 17), kFill16) &&
           tail_is(forward_rope_bits, work_size(shape, geo, 18), kFill32) &&
           tail_is(inverse_rope_bits, work_size(shape, geo, 19), kFill32) &&
           tail_is(rotated_q_bf16, work_size(shape, geo, 20), kFill16) &&
           tail_is(rotated_kv_bf16, work_size(shape, geo, 21), kFill16) &&
           tail_is(kv_codes, work_size(shape, geo, 22), kFill8) &&
           tail_is(kv_scales, work_size(shape, geo, 23), kFill8) &&
           tail_is(work_current_kv_bf16, work_size(shape, geo, 24), kFill16) &&
           tail_is(index_q_codes, work_size(shape, geo, 25), kFill8) &&
           tail_is(index_q_scales, work_size(shape, geo, 26), kFill8) &&
           tail_is(index_weights_accumulator, work_size(shape, geo, 27),
                   kFill32) &&
           tail_is(index_q_rope_bits, work_size(shape, geo, 28), kFill32) &&
           tail_is(index_q_projected, work_size(shape, geo, 29), kFill16) &&
           tail_is(index_q_rotated, work_size(shape, geo, 30), kFill16) &&
           tail_is(index_q_reconstructed, work_size(shape, geo, 31), kFill16) &&
           tail_is(index_q_packed, work_size(shape, geo, 32), kFill8) &&
           tail_is(index_q_scales_packed, work_size(shape, geo, 33), kFill8) &&
           tail_is(index_weights_projected, work_size(shape, geo, 34),
                   kFill16) &&
           tail_is(index_weights_scaled, work_size(shape, geo, 35), kFill16) &&
           tail_is(index_k_row, work_size(shape, geo, 36), kFill16) &&
           tail_is(index_pool_score, work_size(shape, geo, 37), kFill16) &&
           tail_is(index_pool_slots, work_size(shape, geo, 38), kFillI32) &&
           tail_is(index_selected, work_size(shape, geo, 39), kFillI32) &&
           tail_is(work_selected, work_size(shape, geo, 40), kFillI32) &&
           tail_is(candidates_bf16, work_size(shape, geo, 41), kFill16) &&
           tail_is(indices, work_size(shape, geo, 42), kFillI32) &&
           tail_is(score_bits, work_size(shape, geo, 43), kFill32) &&
           tail_is(exp_bits, work_size(shape, geo, 44), kFill32) &&
           tail_is(weight_bf16, work_size(shape, geo, 45), kFill16) &&
           tail_is(max_bits, work_size(shape, geo, 46), kFill32) &&
           tail_is(rescale_bits, work_size(shape, geo, 47), kFill32) &&
           tail_is(block_sum_bits, work_size(shape, geo, 48), kFill32) &&
           tail_is(running_sum_bits, work_size(shape, geo, 49), kFill32) &&
           tail_is(numerator_bits, work_size(shape, geo, 50), kFill32) &&
           tail_is(normalized_bits, work_size(shape, geo, 51), kFill32) &&
           tail_is(sink_exp_bits, work_size(shape, geo, 52), kFill32) &&
           tail_is(normalizer_bits, work_size(shape, geo, 53), kFill32) &&
           tail_is(attention_bf16, work_size(shape, geo, 54), kFill16) &&
           tail_is(inverse_bf16, work_size(shape, geo, 55), kFill16) &&
           tail_is(wo_a_accumulator_bits, work_size(shape, geo, 56), kFill32) &&
           tail_is(wo_a_bf16, work_size(shape, geo, 57), kFill16) &&
           tail_is(wo_b_input_codes, work_size(shape, geo, 58), kFill8) &&
           tail_is(wo_b_input_scales, work_size(shape, geo, 59), kFill8) &&
           tail_is(wo_b_result_bf16, work_size(shape, geo, 60), kFill16) &&
           tail_is(work_hidden_bf16, work_size(shape, geo, 61), kFill16) &&
           tail_is(hidden_out, out_required(shape, geo, 0), kFill16) &&
           tail_is(current_kv_out, out_required(shape, geo, 1), kFill16) &&
           tail_is(selected_out, out_required(shape, geo, 2), kFillI32) &&
           tail_is(t_qr_bf16, trace_required(shape, geo, 0), kFill16) &&
           tail_is(t_rotated_q_bf16, trace_required(shape, geo, 1), kFill16) &&
           tail_is(t_candidates_bf16, trace_required(shape, geo, 2), kFill16) &&
           tail_is(t_indices, trace_required(shape, geo, 3), kFillI32) &&
           tail_is(t_attention_bf16, trace_required(shape, geo, 4), kFill16) &&
           tail_is(t_inverse_bf16, trace_required(shape, geo, 5), kFill16);
  }

  bool workspace_equal(const Arena& other) const {
    return q_a_codes == other.q_a_codes && q_a_scales == other.q_a_scales &&
           q_b_codes == other.q_b_codes && q_b_scales == other.q_b_scales &&
           kv_linear_codes == other.kv_linear_codes &&
           kv_linear_scales == other.kv_linear_scales &&
           q_norm_normalized == other.q_norm_normalized &&
           q_norm_weighted == other.q_norm_weighted &&
           kv_norm_normalized == other.kv_norm_normalized &&
           kv_norm_weighted == other.kv_norm_weighted &&
           q_a_bf16 == other.q_a_bf16 && inner_qr_bf16 == other.inner_qr_bf16 &&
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
           index_pool_score == other.index_pool_score &&
           index_pool_slots == other.index_pool_slots &&
           index_selected == other.index_selected &&
           work_selected == other.work_selected &&
           candidates_bf16 == other.candidates_bf16 &&
           indices == other.indices && score_bits == other.score_bits &&
           exp_bits == other.exp_bits && weight_bf16 == other.weight_bf16 &&
           max_bits == other.max_bits && rescale_bits == other.rescale_bits &&
           block_sum_bits == other.block_sum_bits &&
           running_sum_bits == other.running_sum_bits &&
           numerator_bits == other.numerator_bits &&
           normalized_bits == other.normalized_bits &&
           sink_exp_bits == other.sink_exp_bits &&
           normalizer_bits == other.normalizer_bits &&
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
    return hidden_out == other.hidden_out &&
           current_kv_out == other.current_kv_out &&
           selected_out == other.selected_out;
  }

  bool trace_equal(const Arena& other) const {
    return t_qr_bf16 == other.t_qr_bf16 &&
           t_rotated_q_bf16 == other.t_rotated_q_bf16 &&
           t_candidates_bf16 == other.t_candidates_bf16 &&
           t_indices == other.t_indices &&
           t_attention_bf16 == other.t_attention_bf16 &&
           t_inverse_bf16 == other.t_inverse_bf16;
  }

  bool full_equal(const Arena& other) const {
    return shape == other.shape && position == other.position &&
           workspace_equal(other) && output_equal(other) && trace_equal(other);
  }

  // True when the public ordinary entry left every observation buffer untouched.
  bool observation_fill() const {
    return all_fill(t_qr_bf16, t_qr_bf16.size(), kFill16) &&
           all_fill(t_rotated_q_bf16, t_rotated_q_bf16.size(), kFill16) &&
           all_fill(t_candidates_bf16, t_candidates_bf16.size(), kFill16) &&
           all_fill(t_indices, t_indices.size(), kFillI32) &&
           all_fill(t_attention_bf16, t_attention_bf16.size(), kFill16) &&
           all_fill(t_inverse_bf16, t_inverse_bf16.size(), kFill16);
  }

 private:
  void allocate() {
    const std::size_t pad = kPad;
    const std::size_t slot_values = shape.heads * geo.slots;
    const std::size_t block_values = shape.heads * geo.attention_blocks;

    q_a_codes.assign(shape.dim + pad, 0);
    q_a_scales.assign(shape.dim / 32 + pad, 0);
    q_b_codes.assign(shape.q_rank + pad, 0);
    q_b_scales.assign(shape.q_rank / 32 + pad, 0);
    kv_linear_codes.assign(shape.dim + pad, 0);
    kv_linear_scales.assign(shape.dim / 32 + pad, 0);
    q_norm_normalized.assign(shape.q_rank + pad, 0);
    q_norm_weighted.assign(shape.q_rank + pad, 0);
    kv_norm_normalized.assign(shape.head_dim + pad, 0);
    kv_norm_weighted.assign(shape.head_dim + pad, 0);
    q_a_bf16.assign(shape.q_rank + pad, 0);
    inner_qr_bf16.assign(shape.q_rank + pad, 0);
    kv_projected_bf16.assign(shape.head_dim + pad, 0);
    q_bf16.assign(geo.q_count + pad, 0);
    kv_bf16.assign(shape.head_dim + pad, 0);

    qr_bf16.assign(shape.q_rank + pad, 0);
    projected_q_bf16.assign(geo.q_count + pad, 0);
    projected_kv_bf16.assign(shape.head_dim + pad, 0);
    forward_rope_bits.assign((shape.heads + 1) * kRope + pad, 0);
    inverse_rope_bits.assign(shape.heads * kRope + pad, 0);
    rotated_q_bf16.assign(geo.q_count + pad, 0);
    rotated_kv_bf16.assign(shape.head_dim + pad, 0);
    kv_codes.assign(shape.head_dim + pad, 0);
    kv_scales.assign(shape.head_dim / 32 + pad, 0);
    work_current_kv_bf16.assign(shape.head_dim + pad, 0);

    index_q_codes.assign(shape.q_rank + pad, 0);
    index_q_scales.assign(shape.q_rank / 32 + pad, 0);
    index_weights_accumulator.assign(shape.index_heads + pad, 0);
    index_q_rope_bits.assign(kRope + pad, 0);
    index_q_projected.assign(geo.index_width + pad, 0);
    index_q_rotated.assign(geo.index_width + pad, 0);
    index_q_reconstructed.assign(geo.index_width + pad, 0);
    index_q_packed.assign(geo.index_width / 2 + pad, 0);
    index_q_scales_packed.assign(geo.index_width / 32 + pad, 0);
    index_weights_projected.assign(shape.index_heads + pad, 0);
    index_weights_scaled.assign(shape.index_heads + pad, 0);
    index_k_row.assign(shape.index_head_dim + pad, 0);
    index_pool_score.assign(geo.pool_slots + pad, 0);
    index_pool_slots.assign(geo.pool_slots + pad, 0);
    index_selected.assign(geo.selected_rows + pad, 0);

    work_selected.assign(geo.selected_rows + pad, 0);
    candidates_bf16.assign(geo.candidate_rows * shape.head_dim + pad, 0);
    indices.assign(geo.slots + pad, 0);

    score_bits.assign(slot_values + pad, 0);
    exp_bits.assign(slot_values + pad, 0);
    weight_bf16.assign(slot_values + pad, 0);
    max_bits.assign(block_values + pad, 0);
    rescale_bits.assign(block_values + pad, 0);
    block_sum_bits.assign(block_values + pad, 0);
    running_sum_bits.assign(block_values + pad, 0);
    numerator_bits.assign(geo.q_count + pad, 0);
    normalized_bits.assign(geo.q_count + pad, 0);
    sink_exp_bits.assign(shape.heads + pad, 0);
    normalizer_bits.assign(shape.heads + pad, 0);
    attention_bf16.assign(geo.q_count + pad, 0);
    inverse_bf16.assign(geo.q_count + pad, 0);

    wo_a_accumulator_bits.assign(geo.middle + pad, 0);
    wo_a_bf16.assign(geo.middle + pad, 0);
    wo_b_input_codes.assign(geo.middle + pad, 0);
    wo_b_input_scales.assign(geo.middle / 32 + pad, 0);
    wo_b_result_bf16.assign(shape.dim + pad, 0);
    work_hidden_bf16.assign(shape.dim + pad, 0);

    hidden_out.assign(shape.dim + pad, 0);
    current_kv_out.assign(shape.head_dim + pad, 0);
    selected_out.assign(geo.selected_rows + pad, 0);

    t_qr_bf16.assign(shape.q_rank + pad, 0);
    t_rotated_q_bf16.assign(geo.q_count + pad, 0);
    t_candidates_bf16.assign(geo.candidate_rows * shape.head_dim + pad, 0);
    t_indices.assign(geo.slots + pad, 0);
    t_attention_bf16.assign(geo.q_count + pad, 0);
    t_inverse_bf16.assign(geo.q_count + pad, 0);
  }
};

inline void shrink_work(attn::ReindexAttentionWorkspace& work, int role,
                        std::size_t size) {
  switch (role) {
    case 0: work.projection.q_a_linear.input_codes =
                work.projection.q_a_linear.input_codes.first(size); break;
    case 1: work.projection.q_a_linear.input_scales =
                work.projection.q_a_linear.input_scales.first(size); break;
    case 2: work.projection.q_b_linear.input_codes =
                work.projection.q_b_linear.input_codes.first(size); break;
    case 3: work.projection.q_b_linear.input_scales =
                work.projection.q_b_linear.input_scales.first(size); break;
    case 4: work.projection.kv_linear.input_codes =
                work.projection.kv_linear.input_codes.first(size); break;
    case 5: work.projection.kv_linear.input_scales =
                work.projection.kv_linear.input_scales.first(size); break;
    case 6: work.projection.q_norm.normalized_bits =
                work.projection.q_norm.normalized_bits.first(size); break;
    case 7: work.projection.q_norm.weighted_bits =
                work.projection.q_norm.weighted_bits.first(size); break;
    case 8: work.projection.kv_norm.normalized_bits =
                work.projection.kv_norm.normalized_bits.first(size); break;
    case 9: work.projection.kv_norm.weighted_bits =
                work.projection.kv_norm.weighted_bits.first(size); break;
    case 10: work.projection.q_a_bf16 =
                 work.projection.q_a_bf16.first(size); break;
    case 11: work.projection.qr_bf16 =
                 work.projection.qr_bf16.first(size); break;
    case 12: work.projection.kv_projected_bf16 =
                 work.projection.kv_projected_bf16.first(size); break;
    case 13: work.projection.q_bf16 =
                 work.projection.q_bf16.first(size); break;
    case 14: work.projection.kv_bf16 =
                 work.projection.kv_bf16.first(size); break;
    case 15: work.qr_bf16 = work.qr_bf16.first(size); break;
    case 16: work.projected_q_bf16 = work.projected_q_bf16.first(size); break;
    case 17: work.projected_kv_bf16 = work.projected_kv_bf16.first(size); break;
    case 18: work.forward_rope.rotated_bits =
                 work.forward_rope.rotated_bits.first(size); break;
    case 19: work.inverse_rope.rotated_bits =
                 work.inverse_rope.rotated_bits.first(size); break;
    case 20: work.rotated_q_bf16 = work.rotated_q_bf16.first(size); break;
    case 21: work.rotated_kv_bf16 = work.rotated_kv_bf16.first(size); break;
    case 22: work.kv_codes = work.kv_codes.first(size); break;
    case 23: work.kv_scales = work.kv_scales.first(size); break;
    case 24: work.current_kv_bf16 = work.current_kv_bf16.first(size); break;
    case 25: work.indexer.q_projection.input_codes =
                 work.indexer.q_projection.input_codes.first(size); break;
    case 26: work.indexer.q_projection.input_scales =
                 work.indexer.q_projection.input_scales.first(size); break;
    case 27: work.indexer.weights_projection.accumulator_bits =
                 work.indexer.weights_projection.accumulator_bits
                     .first(size);
             break;
    case 28: work.indexer.q_rope.rotated_bits =
                 work.indexer.q_rope.rotated_bits.first(size); break;
    case 29: work.indexer.q_projected_bf16 =
                 work.indexer.q_projected_bf16.first(size); break;
    case 30: work.indexer.q_rotated_bf16 =
                 work.indexer.q_rotated_bf16.first(size); break;
    case 31: work.indexer.q_reconstructed_bf16 =
                 work.indexer.q_reconstructed_bf16.first(size); break;
    case 32: work.indexer.q_packed =
                 work.indexer.q_packed.first(size); break;
    case 33: work.indexer.q_scales =
                 work.indexer.q_scales.first(size); break;
    case 34: work.indexer.weights_projected_bf16 =
                 work.indexer.weights_projected_bf16.first(size); break;
    case 35: work.indexer.weights_scaled_bf16 =
                 work.indexer.weights_scaled_bf16.first(size); break;
    case 36: work.indexer.k_row_bf16 =
                 work.indexer.k_row_bf16.first(size); break;
    case 37: work.indexer.pool_score_bf16 =
                 work.indexer.pool_score_bf16.first(size); break;
    case 38: work.indexer.pool_slots =
                 work.indexer.pool_slots.first(size); break;
    case 39: work.indexer.selected =
                 work.indexer.selected.first(size); break;
    case 40: work.selected = work.selected.first(size); break;
    case 41: work.candidates_bf16 = work.candidates_bf16.first(size); break;
    case 42: work.indices = work.indices.first(size); break;
    case 43: work.attention.score_bits =
                 work.attention.score_bits.first(size); break;
    case 44: work.attention.exp_bits =
                 work.attention.exp_bits.first(size); break;
    case 45: work.attention.weight_bf16 =
                 work.attention.weight_bf16.first(size); break;
    case 46: work.attention.max_bits =
                 work.attention.max_bits.first(size); break;
    case 47: work.attention.rescale_bits =
                 work.attention.rescale_bits.first(size); break;
    case 48: work.attention.block_sum_bits =
                 work.attention.block_sum_bits.first(size); break;
    case 49: work.attention.running_sum_bits =
                 work.attention.running_sum_bits.first(size); break;
    case 50: work.attention.numerator_bits =
                 work.attention.numerator_bits.first(size); break;
    case 51: work.attention.normalized_bits =
                 work.attention.normalized_bits.first(size); break;
    case 52: work.attention.sink_exp_bits =
                 work.attention.sink_exp_bits.first(size); break;
    case 53: work.attention.normalizer_bits =
                 work.attention.normalizer_bits.first(size); break;
    case 54: work.attention_bf16 = work.attention_bf16.first(size); break;
    case 55: work.inverse_bf16 = work.inverse_bf16.first(size); break;
    case 56: work.output_projection.wo_a.accumulator_bits =
                 work.output_projection.wo_a.accumulator_bits.first(size);
             break;
    case 57: work.output_projection.wo_a_bf16 =
                 work.output_projection.wo_a_bf16.first(size); break;
    case 58: work.output_projection.wo_b.input_codes =
                 work.output_projection.wo_b.input_codes.first(size); break;
    case 59: work.output_projection.wo_b.input_scales =
                 work.output_projection.wo_b.input_scales.first(size); break;
    case 60: work.output_projection.result_bf16 =
                 work.output_projection.result_bf16.first(size); break;
    default: work.hidden_bf16 = work.hidden_bf16.first(size); break;
  }
}

inline void shrink_out(attn::ReindexAttentionBuffers& out, int role,
                       std::size_t size) {
  switch (role) {
    case 0: out.hidden_bf16 = out.hidden_bf16.first(size); break;
    case 1: out.current_kv_bf16 = out.current_kv_bf16.first(size); break;
    default: out.selected = out.selected.first(size); break;
  }
}

template <class Trace>
void shrink_trace(Trace& trace, int role, std::size_t size) {
  switch (role) {
    case 0: trace.qr_bf16 = trace.qr_bf16.first(size); break;
    case 1: trace.rotated_q_bf16 = trace.rotated_q_bf16.first(size); break;
    case 2: trace.candidates_bf16 = trace.candidates_bf16.first(size); break;
    case 3: trace.indices = trace.indices.first(size); break;
    case 4: trace.attention_bf16 = trace.attention_bf16.first(size); break;
    default: trace.inverse_bf16 = trace.inverse_bf16.first(size); break;
  }
}

}  // namespace reindex_attention_test
