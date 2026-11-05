#pragma once

#include "df/block/ratio1_block.h"
#include "ratio1_block_detail.h"
#include "swa_block_ckpt_support.h"

#include "../attn/ratio1_attention_sublayer_production_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0065 checkpoint executor storage owner. The accepted ratio-1 Full sublayer
// fixture supplies the canonical empty state, the one-row staged runtime and
// every Attention workspace prefix; it is constructed through the shared-zero
// tag so no model-sized real-weight vector is allocated. The FFN half reuses the
// accepted P0044 FfnStorage without instantiating the SWA workspace. The Block
// seam, formal outputs and the two observations are independent storage.
namespace df::test::ratio1_block_ckpt {

namespace attn = df::attn;
namespace core = df::core;

using Shape = ratio1_sublayer_test::Shape;

inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kPad = ratio1_runtime_test::kPad;
inline constexpr std::uint16_t kFill16 = ratio1_runtime_test::kFill16;
inline constexpr std::uint32_t kFill32 = ratio1_attention_test::kFill32;
inline constexpr std::int32_t kFillI32 = ratio1_runtime_test::kFillI32;

inline std::size_t div_ceil(std::size_t value, std::size_t divisor) {
  return value / divisor + (value % divisor != 0);
}

class Workspace {
 public:
  Workspace(Shape shape, std::size_t intermediate, std::size_t experts,
            std::uint32_t steps)
      : shape_(shape),
        l_(shape.head_dim),
        attention_(ratio1_runtime_test::SharedZeroTag{}, shape, 0, steps,
                   steps == 0 ? 0u : steps - 1),
        ffn_(experts, shape.dim, intermediate),
        attention_residual_(kH * shape.dim + kPad, kFill16),
        residual_(kH * shape.dim + kPad, kFill16),
        current_(shape.head_dim + kPad, kFill16),
        selected_(std::min(attn::kRatio1AttentionTopk,
                           static_cast<std::size_t>(steps)) +
                      kPad,
                  kFillI32),
        blocks_(std::min(attn::kCandidateTopkBlocks,
                         div_ceil(static_cast<std::size_t>(steps),
                                  attn::kCandidateBlockSize)) +
                    kPad,
                kFillI32),
        trace_residual_(kH * shape.dim + kPad, kFill16),
        trace_pre_(kH + kPad, kFill32) {}

  Workspace(const Workspace&) = delete;
  Workspace& operator=(const Workspace&) = delete;
  Workspace(Workspace&&) = delete;
  Workspace& operator=(Workspace&&) = delete;

  df::block::Ratio1BlockWorkspace view() {
    df::block::Ratio1BlockWorkspace work{};
    work.attention = attention_.workspace();
    work.ffn = ffn_.view();
    work.attention_residual_bf16 = {attention_residual_.data(),
                                    kH * shape_.dim};
    return work;
  }

  df::block::Ratio1BlockBuffers out(std::uint32_t step) {
    const std::size_t rows = static_cast<std::size_t>(step) + 1;
    df::block::Ratio1BlockBuffers result{};
    result.residual_bf16 = {residual_.data(), kH * shape_.dim};
    result.current_kv_bf16 = {current_.data(), l_};
    result.selected = {selected_.data(),
                       std::min(attn::kRatio1AttentionTopk, rows)};
    result.candidate_blocks = {
        blocks_.data(),
        std::min(attn::kCandidateTopkBlocks,
                 div_ceil(rows, attn::kCandidateBlockSize))};
    return result;
  }

  df::block::detail::Ratio1BlockTrace trace() {
    return {{trace_residual_.data(), kH * shape_.dim},
            {trace_pre_.data(), kH}};
  }

  attn::Ratio1AttentionRuntimeState& state() { return attention_.state(); }

  const std::vector<std::uint16_t>& attention_residual() const {
    return attention_residual_;
  }
  const std::vector<std::uint16_t>& residual() const { return residual_; }
  const std::vector<std::uint16_t>& current() const { return current_; }
  const std::vector<std::int32_t>& selected() const { return selected_; }
  const std::vector<std::int32_t>& blocks() const { return blocks_; }
  const std::vector<std::uint16_t>& trace_residual() const {
    return trace_residual_;
  }
  const std::vector<std::uint32_t>& trace_pre() const { return trace_pre_; }

 private:
  Shape shape_;
  std::size_t l_;
  ratio1_sublayer_test::Fixture attention_;
  df::test::swa_block_ckpt::FfnStorage ffn_;
  std::vector<std::uint16_t> attention_residual_;
  std::vector<std::uint16_t> residual_, current_;
  std::vector<std::int32_t> selected_, blocks_;
  std::vector<std::uint16_t> trace_residual_;
  std::vector<std::uint32_t> trace_pre_;
};

}  // namespace df::test::ratio1_block_ckpt
