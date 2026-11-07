#pragma once

#include "df/attn/ratio1_reuse_attention_sublayer.h"
#include "ratio1_reuse_attention_runtime_production_fixture.h"

#include <array>
#include <bit>
#include <vector>

// P0066 outer residual material layered on the existing Reuse runtime fixture.
namespace ratio1_reuse_sublayer_test {

namespace attn = df::attn;
namespace core = df::core;
using Shape = ratio1_reuse_runtime_test::Shape;
inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kPad = 7;
inline constexpr std::uint16_t kFill = 0xABCD;

struct Fixture {
  ratio1_reuse_runtime_test::Fixture base;
  std::size_t d, length;
  std::vector<std::uint16_t> residual, norm, collapsed, normalized, output;
  std::vector<std::uint16_t> trace_collapsed, trace_normalized, trace_hidden;
  std::vector<std::uint32_t> incoming, fn, scale, bias;
  std::vector<std::uint32_t> pre, norm_a, norm_b, post_a, post_b, post_c;

  explicit Fixture(Shape shape = Shape{}, std::uint32_t position = 3,
                   std::uint32_t max_position = ratio1_reuse_runtime_test::kAutoPosition)
      : base(shape, position, 0, max_position), d(shape.dim), length(kH * d),
        residual(length), norm(d, 0x3F80), collapsed(d + kPad, kFill),
        normalized(d + kPad, kFill), output(length + kPad, kFill),
        trace_collapsed(d + kPad, kFill), trace_normalized(d + kPad, kFill),
        trace_hidden(d + kPad, kFill), incoming(kH),
        fn(core::kMhcMixCount * length, 0), scale(3, 0x3F800000),
        bias(core::kMhcMixCount, 0), pre(d + kPad), norm_a(d + kPad),
        norm_b(d + kPad), post_a(length + kPad), post_b(length + kPad),
        post_c(length + kPad) {
    for (std::size_t i = 0; i < length; ++i)
      residual[i] = static_cast<std::uint16_t>(0x3E00 + ((i * 17) % 127));
    incoming = {0x3F000000, 0xBE800000, 0x3FA00000, 0x3F400000};
  }

  attn::Ratio1ReuseAttentionSublayerParams params() const {
    return {{d, fn, scale, bias}, norm, base.params()};
  }
  attn::Ratio1ReuseAttentionSublayerWorkspace workspace() {
    return {{pre}, {norm_a, norm_b}, {post_a, post_b, post_c}, collapsed,
            normalized, base.base.workspace_full()};
  }
  attn::Ratio1ReuseAttentionSublayerBuffers out() {
    return {output, base.current_full()};
  }
  template <class Trace>
  Trace trace() { return {trace_collapsed, trace_normalized, trace_hidden}; }
};

}  // namespace ratio1_reuse_sublayer_test
