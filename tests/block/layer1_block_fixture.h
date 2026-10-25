#pragma once

#include "df/block/layer1_block.h"
#include "../attn/engram_fixture.h"
#include "swa_block_fixture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0046 shared layer.1 composition fixture. It joins the accepted Engram
// fixture (fixed H=4; D, C and J may shrink) with the accepted SWA-Block
// fixture (model heads/head_dim stay fixed; D, Q, groups, O, I and E may
// shrink) and adds only the Engram-to-Block BF16 staging buffer. Every buffer
// is caller-owned; the fixture itself allocates nothing during a production
// call.
namespace layer1_block_test {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace quant = df::quant;

using EngramFixture = engram_test::Fixture;
using BlockFixture = swa_block_test::Fixture;

inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kPad = swa_block_test::kPad;
inline constexpr std::uint16_t kFill16 = swa_block_test::kFill16;
inline constexpr std::uint32_t kFill32 = swa_block_test::kFill32;
inline constexpr std::uint8_t kFill8 = swa_block_test::kFill8;

struct Shape {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank, intermediate,
      experts, c, j;
};

// Real small chain: fixed 64 heads / 512 head_dim, shrinking D/Q/G/O/I/E and
// Engram C/J. Full model shape is only used by the public consumer.
inline constexpr Shape kTinyShape{32, 32, 64, 512, 64, 1, 32, 9, 3, 32};
inline constexpr Shape kPublicShape{5120, 1280, 64, 512, 8, 1024, 2304, 384,
                                    24, 256};

inline swa_block_test::Shape block_shape(const Shape& shape) {
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
          shape.o_rank, shape.intermediate, shape.experts};
}

class Fixture {
 public:
  EngramFixture engram;
  BlockFixture block;
  Shape shape;
  std::size_t d, l, intermediate, expert_count, c, j, position;
  bool image_token;

  // Engram-to-Block staging, one write/read range. Separated from the Block
  // seam temporaries and from every nested workspace.
  std::vector<std::uint16_t> engram_residual_work;
  std::vector<std::uint16_t> t_engram_residual_bf16;

  explicit Fixture(Shape shape_ = kTinyShape, std::uint32_t position_ = 0,
                   bool image_token_ = false, bool sparse_wkv = false)
      : engram(shape_.d, shape_.c, shape_.j, sparse_wkv),
        block(block_shape(shape_), position_, image_token_),
        shape(shape_),
        d(shape_.d),
        l(shape_.head_dim),
        intermediate(shape_.intermediate),
        expert_count(shape_.experts),
        c(shape_.c),
        j(shape_.j),
        position(position_),
        image_token(image_token_) {
    engram_residual_work.assign(kH * d + kPad, kFill16);
    t_engram_residual_bf16.assign(kH * d + kPad, kFill16);
  }

  Fixture(const Fixture& other) : Fixture() { *this = other; }
  Fixture& operator=(const Fixture& other) {
    if (this != &other) {
      engram = other.engram;
      block = other.block;
      shape = other.shape;
      d = other.d;
      l = other.l;
      intermediate = other.intermediate;
      expert_count = other.expert_count;
      c = other.c;
      j = other.j;
      position = other.position;
      image_token = other.image_token;
      engram_residual_work = other.engram_residual_work;
      t_engram_residual_bf16 = other.t_engram_residual_bf16;
    }
    return *this;
  }

  block::Layer1BlockParams params() const {
    return {engram.params(), block.params()};
  }

  // Shallow snapshot of the complete routed-expert descriptor table: every
  // n/k and every borrowed span pointer+size, without reading its payload.
  // Comparing two fixture copies by pointer is meaningless because a copy
  // refreshes its descriptors onto its own payload vectors.
  struct ExpertDescriptorSnapshot {
    std::vector<core::RoutedExpert> descriptors;
    std::size_t count = 0;
  };

  ExpertDescriptorSnapshot expert_descriptors() const {
    return {block.experts, block.experts.size()};
  }

  bool expert_descriptors_unchanged(
      const ExpertDescriptorSnapshot& saved) const {
    if (block.experts.size() != saved.count) return false;
    const auto same = [](const core::RoutedExpert& left,
                         const core::RoutedExpert& right) {
      const auto same_matrix = [](const quant::ExpertMatrix& a,
                                  const quant::ExpertMatrix& b) {
        return a.n == b.n && a.k == b.k &&
               a.w_packed.data() == b.w_packed.data() &&
               a.w_packed.size() == b.w_packed.size() &&
               a.scale_b.data() == b.scale_b.data() &&
               a.scale_b.size() == b.scale_b.size();
      };
      return same_matrix(left.w1, right.w1) &&
             same_matrix(left.w2, right.w2) &&
             same_matrix(left.w3, right.w3);
    };
    for (std::size_t index = 0; index < block.experts.size(); ++index)
      if (!same(block.experts[index], saved.descriptors[index])) return false;
    return true;
  }

  block::Layer1BlockWorkspace workspace() {
    block::Layer1BlockWorkspace result{};
    result.engram = engram.workspace();
    result.block = block.workspace();
    result.engram_residual_bf16 = {engram_residual_work.data(), kH * d};
    return result;
  }

  block::Layer1BlockWorkspace workspace_full() {
    block::Layer1BlockWorkspace result{};
    result.engram = engram.workspace_full();
    result.block = block.workspace_full();
    result.engram_residual_bf16 = engram_residual_work;
    return result;
  }

  template <class Trace>
  Trace trace() {
    return Trace{.engram_residual_bf16 = {t_engram_residual_bf16.data(),
                                          kH * d},
                 .attention_residual_bf16 =
                     {block.t_attention_residual_bf16.data(), kH * d},
                 .attention_pre_bits = {block.t_attention_pre_bits.data(), kH}};
  }

  template <class Trace>
  Trace trace_full() {
    return Trace{.engram_residual_bf16 = t_engram_residual_bf16,
                 .attention_residual_bf16 = block.t_attention_residual_bf16,
                 .attention_pre_bits = block.t_attention_pre_bits};
  }

  template <class Trace>
  Trace block_trace() {
    return Trace{.attention_residual_bf16 =
                     {block.t_attention_residual_bf16.data(), kH * d},
                 .attention_pre_bits = {block.t_attention_pre_bits.data(), kH}};
  }

  template <class ShapeT>
  ShapeT shape_of() const {
    return {{{d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
              shape.o_rank},
             intermediate, expert_count},
            {d, c, j}};
  }

  std::span<const std::uint16_t> residual_span() const {
    return {engram.residual.data(), engram.residual.size()};
  }
  std::span<const std::uint32_t> incoming_span() const {
    return {block.swa.incoming_pre.data(), block.swa.incoming_pre.size()};
  }
  std::span<const std::uint16_t> history_span() const {
    return {block.swa.swa.history.data(), block.swa.swa.history.size()};
  }

  std::span<std::uint16_t> out_prefix() { return block.out_prefix(); }
  std::span<std::uint16_t> out_span() { return block.out_span(); }
  const std::span<const std::uint16_t> out_prefix() const {
    return block.out_prefix();
  }
  std::span<const std::uint16_t> out_span() const { return block.out_span(); }
  std::span<std::uint16_t> current_prefix() { return block.current_prefix(); }
  std::span<std::uint16_t> current_span() { return block.current_span(); }
  const std::span<const std::uint16_t> current_prefix() const {
    return block.current_prefix();
  }
  std::span<const std::uint16_t> current_span() const {
    return block.current_span();
  }

  std::span<std::uint16_t> engram_residual_prefix() {
    return {engram_residual_work.data(), kH * d};
  }
  std::span<const std::uint16_t> engram_residual_prefix() const {
    return {engram_residual_work.data(), kH * d};
  }
  std::span<const std::uint16_t> t_engram_prefix() const {
    return {t_engram_residual_bf16.data(), kH * d};
  }
  std::span<const std::uint16_t> attention_residual_prefix() const {
    return block.attention_residual_prefix();
  }
  std::span<const std::uint16_t> current_work_prefix() const {
    return block.current_work_prefix();
  }
  std::span<const std::uint16_t> t_seam_residual_prefix() const {
    return block.t_seam_residual_prefix();
  }
  std::span<const std::uint32_t> t_seam_pre_prefix() const {
    return block.t_seam_pre_prefix();
  }

  void reset_destinations() {
    engram.reset_destinations();
    block.reset_destinations();
    std::fill(engram_residual_work.begin(), engram_residual_work.end(),
              kFill16);
    std::fill(t_engram_residual_bf16.begin(), t_engram_residual_bf16.end(),
              kFill16);
  }

  void make_zero_weights() {
    std::fill(engram.row_codes.begin(), engram.row_codes.end(), 0);
    std::fill(engram.row_scales.begin(), engram.row_scales.end(), 0x7Fu);
    std::fill(engram.wkv_codes.begin(), engram.wkv_codes.end(), 0);
    std::fill(engram.wkv_scales.begin(), engram.wkv_scales.end(), 0x7Fu);
    std::fill(engram.q_weight.begin(), engram.q_weight.end(), 0);
    std::fill(engram.k_weight.begin(), engram.k_weight.end(), 0);
    block.make_zero_weights();
  }

  void make_shared_zero_weights() {
    make_zero_weights();
    block.make_shared_zero_weights();
  }

  // Finite materials whose Engram row dequantization overflows BF16.
  void make_runtime_engram() { engram.make_runtime_rows(); }

  // Finite SWA parameters whose mHC projection overflows after Engram succeeds.
  void make_runtime_swa() { block.make_ffn_mhc_overflow(); }

  bool readonly_equal(const Fixture& other) const {
    return shape.d == other.shape.d && shape.q_rank == other.shape.q_rank &&
           shape.heads == other.shape.heads &&
           shape.head_dim == other.shape.head_dim &&
           shape.groups == other.shape.groups &&
           shape.o_rank == other.shape.o_rank &&
           shape.intermediate == other.shape.intermediate &&
           shape.experts == other.shape.experts && shape.c == other.shape.c &&
           shape.j == other.shape.j && position == other.position &&
           image_token == other.image_token &&
           engram.readonly_equal(other.engram) &&
           block.readonly_equal(other.block);
  }

  bool workspace_equal(const Fixture& other) const {
    return engram.workspace_equal(other.engram) &&
           block.workspace_equal(other.block) &&
           engram_residual_work == other.engram_residual_work;
  }

  // Formal results and every observation buffer. The Engram staging row is a
  // workspace range, not a formal result.
  bool formal_equal(const Fixture& other) const {
    return block.formal_equal(other.block) &&
           t_engram_residual_bf16 == other.t_engram_residual_bf16;
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) &&
           formal_equal(other);
  }

  bool tails_intact() const {
    return engram.tails_intact() && block.tails_intact() &&
           std::all_of(engram_residual_work.begin() +
                           static_cast<std::ptrdiff_t>(kH * d),
                       engram_residual_work.end(),
                       [](std::uint16_t value) { return value == kFill16; }) &&
           std::all_of(t_engram_residual_bf16.begin() +
                           static_cast<std::ptrdiff_t>(kH * d),
                       t_engram_residual_bf16.end(),
                       [](std::uint16_t value) { return value == kFill16; });
  }
};

}  // namespace layer1_block_test
