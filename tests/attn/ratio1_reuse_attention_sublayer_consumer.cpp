// P0066 public-header-only fixed-model success and caller-owned state probe.
#include "ratio1_reuse_attention_sublayer_production_fixture.h"

#include <iostream>
#include <stdexcept>

int main() {
  using namespace ratio1_reuse_sublayer_test;
  const Shape shape{attn::kRatio1ReuseAttentionDim,
                    attn::kRatio1ReuseAttentionQRank,
                    attn::kRatio1ReuseAttentionHeads,
                    attn::kRatio1ReuseAttentionHeadDim,
                    attn::kRatio1ReuseAttentionGroups,
                    attn::kRatio1ReuseAttentionORank};
  try {
    Fixture fixture(shape, 0, 1);
    fixture.base.make_public_probe();
    const auto residual = fixture.residual;
    const auto pre = fixture.incoming;
    for (std::uint32_t position : {0u, 1u}) {
      const auto result = attn::ratio1_reuse_attention_sublayer_step(
          fixture.residual, fixture.incoming, position, fixture.base.state,
          fixture.base.shared(), fixture.base.selection(), fixture.params(),
          fixture.workspace(), fixture.out());
      if (fixture.base.state.next_position != position + 1 ||
          result.current_kv_bf16.data() != fixture.base.current_full().data() ||
          fixture.residual != residual || fixture.incoming != pre) return 1;
      if (position == 0) fixture.base.advance();
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  std::cout << "P0066 public header consumer passed (full-model two-step zero weights)\n";
}
