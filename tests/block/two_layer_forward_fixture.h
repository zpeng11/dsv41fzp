#pragma once

#include "df/block/two_layer_forward.h"
#include "layer1_block_fixture.h"
#include "swa_block_fixture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0047 shared layer.0 -> layer.1 fixture. It combines the accepted P0044
// SWA-Block fixture (layer.0) with the accepted P0046 layer.1 fixture, adds
// the three new staging rows, the three formal outputs, the two cross-layer
// observations and two independent histories. Only public headers are included;
// private shape and trace aggregates are supplied by the caller through
// shape_of<>() and trace<>().
namespace two_layer_forward_test {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace quant = df::quant;

using Layer0Fixture = swa_block_test::Fixture;
using Layer1Fixture = layer1_block_test::Fixture;

inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kPad = layer1_block_test::kPad;
inline constexpr std::uint16_t kFill16 = layer1_block_test::kFill16;
inline constexpr std::uint32_t kFill32 = layer1_block_test::kFill32;
inline constexpr std::uint8_t kFill8 = layer1_block_test::kFill8;

struct Shape {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank, intermediate,
      experts, c, j;
};

// Shared real small chain: fixed 64 heads / 512 head_dim and the accepted
// layer.1 tiny matrices. Full model shape is used only by the public consumer.
inline constexpr Shape kTinyShape{32, 32, 64, 512, 64, 1, 32, 9, 3, 32};
inline constexpr Shape kPublicShape{5120, 1280, 64, 512, 8, 1024, 2304, 384,
                                    24, 256};

inline swa_block_test::Shape to_swa_shape(const Shape& shape) {
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
          shape.o_rank, shape.intermediate, shape.experts};
}

inline layer1_block_test::Shape to_layer1_shape(const Shape& shape) {
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
          shape.o_rank, shape.intermediate, shape.experts, shape.c, shape.j};
}

class Fixture {
 public:
  Layer0Fixture layer0;
  Layer1Fixture layer1;
  Shape shape;
  std::size_t d, l, intermediate, expert_count, c, j, position;
  bool image_token;

  // Three new staging rows, one write/read range per contracted field.
  std::vector<std::uint16_t> layer0_residual_work;
  std::vector<std::uint16_t> layer0_current_kv_work;
  std::vector<std::uint16_t> layer1_current_kv_work;

  // Formal outputs.
  std::vector<std::uint16_t> out;
  std::vector<std::uint16_t> layer0_current_kv_out;
  std::vector<std::uint16_t> layer1_current_kv_out;

  // Cross-layer observations, one buffer per contracted seam.
  std::vector<std::uint16_t> t_layer0_residual_bf16;
  std::vector<std::uint32_t> t_layer0_next_pre_bits;

  explicit Fixture(Shape shape_ = kTinyShape, std::uint32_t position_ = 0,
                   bool image_token_ = false, bool sparse_wkv = false)
      : layer0(to_swa_shape(shape_), position_, image_token_),
        layer1(to_layer1_shape(shape_), position_, image_token_, sparse_wkv),
        shape(shape_),
        d(shape_.d),
        l(shape_.head_dim),
        intermediate(shape_.intermediate),
        expert_count(shape_.experts),
        c(shape_.c),
        j(shape_.j),
        position(position_),
        image_token(image_token_) {
    layer0_residual_work.assign(kH * d + kPad, kFill16);
    layer0_current_kv_work.assign(l + kPad, kFill16);
    layer1_current_kv_work.assign(l + kPad, kFill16);
    out.assign(kH * d + kPad, kFill16);
    layer0_current_kv_out.assign(l + kPad, kFill16);
    layer1_current_kv_out.assign(l + kPad, kFill16);
    t_layer0_residual_bf16.assign(kH * d + kPad, kFill16);
    t_layer0_next_pre_bits.assign(kH + kPad, kFill32);
    make_histories_distinct();
  }

  // Both fixtures seed the same finite history. Layer.1 keeps the same window
  // length but a distinguishable finite sequence, so crossed-history wiring is
  // observable without introducing a new input rule.
  void make_histories_distinct() {
    auto& history = layer1.block.swa.swa.history;
    for (std::size_t index = 0; index < history.size(); ++index)
      if (index % 5 == 2) history[index] ^= 0x8000u;
  }

  block::TwoLayerForwardParams params() const {
    return {layer0.params(), layer1.params()};
  }

  block::TwoLayerForwardWorkspace workspace() {
    block::TwoLayerForwardWorkspace result{};
    result.layer0 = layer0.workspace();
    result.layer1 = layer1.workspace();
    result.layer0_residual_bf16 = {layer0_residual_work.data(), kH * d};
    result.layer0_current_kv_bf16 = {layer0_current_kv_work.data(), l};
    result.layer1_current_kv_bf16 = {layer1_current_kv_work.data(), l};
    return result;
  }

  block::TwoLayerForwardWorkspace workspace_full() {
    block::TwoLayerForwardWorkspace result{};
    result.layer0 = layer0.workspace_full();
    result.layer1 = layer1.workspace_full();
    result.layer0_residual_bf16 = layer0_residual_work;
    result.layer0_current_kv_bf16 = layer0_current_kv_work;
    result.layer1_current_kv_bf16 = layer1_current_kv_work;
    return result;
  }

  template <class Trace>
  Trace trace() {
    return Trace{.layer0_residual_bf16 = {t_layer0_residual_bf16.data(),
                                          kH * d},
                 .layer0_next_pre_bits = {t_layer0_next_pre_bits.data(), kH}};
  }

  template <class Trace>
  Trace trace_full() {
    return Trace{.layer0_residual_bf16 = t_layer0_residual_bf16,
                 .layer0_next_pre_bits = t_layer0_next_pre_bits};
  }

  template <class ShapeT>
  ShapeT shape_of() const {
    return {{{d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
              shape.o_rank},
             intermediate, expert_count},
            {d, c, j}};
  }

  std::span<const std::uint16_t> residual_span() const {
    return layer0.residual_span();
  }
  std::span<const std::uint32_t> incoming_span() const {
    return layer0.incoming_span();
  }
  std::span<const std::uint16_t> layer0_history_span() const {
    return layer0.history_span();
  }
  std::span<const std::uint16_t> layer1_history_span() const {
    return layer1.history_span();
  }

  std::span<std::uint16_t> out_prefix() { return {out.data(), kH * d}; }
  std::span<std::uint16_t> out_span() { return out; }
  const std::span<const std::uint16_t> out_prefix() const {
    return {out.data(), kH * d};
  }
  std::span<const std::uint16_t> out_span() const { return out; }
  std::span<std::uint16_t> layer0_current_prefix() {
    return {layer0_current_kv_out.data(), l};
  }
  std::span<std::uint16_t> layer0_current_span() {
    return layer0_current_kv_out;
  }
  const std::span<const std::uint16_t> layer0_current_prefix() const {
    return {layer0_current_kv_out.data(), l};
  }
  std::span<const std::uint16_t> layer0_current_span() const {
    return layer0_current_kv_out;
  }
  std::span<std::uint16_t> layer1_current_prefix() {
    return {layer1_current_kv_out.data(), l};
  }
  std::span<std::uint16_t> layer1_current_span() {
    return layer1_current_kv_out;
  }
  const std::span<const std::uint16_t> layer1_current_prefix() const {
    return {layer1_current_kv_out.data(), l};
  }
  std::span<const std::uint16_t> layer1_current_span() const {
    return layer1_current_kv_out;
  }

  std::span<const std::uint16_t> layer0_residual_prefix() const {
    return {layer0_residual_work.data(), kH * d};
  }
  std::span<const std::uint16_t> layer0_current_work_prefix() const {
    return {layer0_current_kv_work.data(), l};
  }
  std::span<const std::uint16_t> layer1_current_work_prefix() const {
    return {layer1_current_kv_work.data(), l};
  }
  std::span<const std::uint16_t> t_layer0_residual_prefix() const {
    return {t_layer0_residual_bf16.data(), kH * d};
  }
  std::span<const std::uint32_t> t_layer0_pre_prefix() const {
    return {t_layer0_next_pre_bits.data(), kH};
  }

  void set_incoming(bool initial) { layer0.set_incoming(initial); }

  void reset_destinations() {
    layer0.reset_destinations();
    layer1.reset_destinations();
    std::fill(layer0_residual_work.begin(), layer0_residual_work.end(),
              kFill16);
    std::fill(layer0_current_kv_work.begin(), layer0_current_kv_work.end(),
              kFill16);
    std::fill(layer1_current_kv_work.begin(), layer1_current_kv_work.end(),
              kFill16);
    std::fill(out.begin(), out.end(), kFill16);
    std::fill(layer0_current_kv_out.begin(), layer0_current_kv_out.end(),
              kFill16);
    std::fill(layer1_current_kv_out.begin(), layer1_current_kv_out.end(),
              kFill16);
    std::fill(t_layer0_residual_bf16.begin(), t_layer0_residual_bf16.end(),
              kFill16);
    std::fill(t_layer0_next_pre_bits.begin(), t_layer0_next_pre_bits.end(),
              kFill32);
  }

  void make_zero_weights() {
    layer0.make_zero_weights();
    layer1.make_zero_weights();
  }

  void make_shared_zero_weights() {
    layer0.make_shared_zero_weights();
    layer1.make_shared_zero_weights();
  }

  // Legal layer.0 materials whose real output projection overflows BF16.
  void make_runtime_layer0() { layer0.swa.make_hidden_overflow(); }

  // Legal layer.1 Engram rows whose dequantization overflows BF16.
  void make_runtime_engram() { layer1.make_runtime_engram(); }

  // Legal layer.1 SWA parameters whose mHC projection overflows after Engram.
  void make_runtime_layer1_swa() { layer1.make_runtime_swa(); }

  // Shallow snapshot of both complete routed-expert descriptor tables. A
  // fixture copy refreshes descriptors onto its own payload vectors, so raw
  // pointers must be compared only against the source object snapshot.
  struct ExpertDescriptorSnapshot {
    std::vector<core::RoutedExpert> layer0;
    std::size_t layer0_count = 0;
    std::vector<core::RoutedExpert> layer1;
    std::size_t layer1_count = 0;
  };

  ExpertDescriptorSnapshot expert_descriptors() const {
    return {layer0.experts, layer0.experts.size(), layer1.block.experts,
            layer1.block.experts.size()};
  }

  bool expert_descriptors_unchanged(
      const ExpertDescriptorSnapshot& saved) const {
    return same_descriptors(layer0.experts, saved.layer0, saved.layer0_count) &&
           same_descriptors(layer1.block.experts, saved.layer1,
                            saved.layer1_count);
  }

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
           layer0.readonly_equal(other.layer0) &&
           layer1.readonly_equal(other.layer1);
  }

  bool workspace_equal(const Fixture& other) const {
    return layer0.workspace_equal(other.layer0) &&
           layer1.workspace_equal(other.layer1) &&
           layer0_residual_work == other.layer0_residual_work &&
           layer0_current_kv_work == other.layer0_current_kv_work &&
           layer1_current_kv_work == other.layer1_current_kv_work;
  }

  bool formal_equal(const Fixture& other) const {
    return layer0.formal_equal(other.layer0) &&
           layer1.formal_equal(other.layer1) && out == other.out &&
           layer0_current_kv_out == other.layer0_current_kv_out &&
           layer1_current_kv_out == other.layer1_current_kv_out &&
           t_layer0_residual_bf16 == other.t_layer0_residual_bf16 &&
           t_layer0_next_pre_bits == other.t_layer0_next_pre_bits;
  }

  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) &&
           formal_equal(other);
  }

  bool tails_intact() const {
    const auto tail = [](const auto& values, std::size_t prefix, auto fill) {
      return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix),
                         values.end(),
                         [fill](auto value) { return value == fill; });
    };
    return layer0.tails_intact() && layer1.tails_intact() &&
           tail(layer0_residual_work, kH * d, kFill16) &&
           tail(layer0_current_kv_work, l, kFill16) &&
           tail(layer1_current_kv_work, l, kFill16) &&
           tail(out, kH * d, kFill16) &&
           tail(layer0_current_kv_out, l, kFill16) &&
           tail(layer1_current_kv_out, l, kFill16) &&
           tail(t_layer0_residual_bf16, kH * d, kFill16) &&
           tail(t_layer0_next_pre_bits, kH, kFill32);
  }

 private:
  static bool same_descriptors(
      const std::vector<core::RoutedExpert>& actual,
      const std::vector<core::RoutedExpert>& saved, std::size_t saved_count) {
    if (actual.size() != saved_count) return false;
    const auto same_matrix = [](const quant::ExpertMatrix& left,
                                const quant::ExpertMatrix& right) {
      return left.n == right.n && left.k == right.k &&
             left.w_packed.data() == right.w_packed.data() &&
             left.w_packed.size() == right.w_packed.size() &&
             left.scale_b.data() == right.scale_b.data() &&
             left.scale_b.size() == right.scale_b.size();
    };
    const auto same_expert = [&](const core::RoutedExpert& left,
                                 const core::RoutedExpert& right) {
      return same_matrix(left.w1, right.w1) &&
             same_matrix(left.w2, right.w2) &&
             same_matrix(left.w3, right.w3);
    };
    for (std::size_t index = 0; index < actual.size(); ++index)
      if (!same_expert(actual[index], saved[index])) return false;
    return true;
  }
};

}  // namespace two_layer_forward_test
