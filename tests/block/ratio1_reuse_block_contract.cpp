// P0067 ratio-1 Reuse block public-entry contract test. The correct path is
// compared with the accepted public Reuse sublayer followed by the accepted
// public FFN on the same material. Numeric cases mutate a valid shared prefix,
// hc/norm or layer.21 attention material and require the formal result to
// change; structural cases verify rejection without a state advance. The
// private fixture's zero MoE material is not numerically separable for the FFN
// norm/material, which the real formal run and the FFN oracle cover instead.
// This is a C++ composition check, not the full-model numeric oracle.

#include "df/block/ratio1_reuse_block.h"
#include "df/core/ffn.h"
#include "ratio1_reuse_block_detail.h"
#include "ratio1_reuse_attention_sublayer_detail.h"
#include "ratio1_reuse_attention_sublayer_production_fixture.h"
#include "ffn_fixture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace reuse_fixture = ratio1_reuse_sublayer_test;
namespace ffn_fixture = ffn_test;

using ReuseTreatment = reuse_fixture::Fixture;
using FfnTreatment = ffn_fixture::Fixture;

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

df::attn::detail::Ratio1ReuseAttentionShape shape_of(const ReuseTreatment& f) {
  return {f.base.shape.dim, f.base.shape.q_rank, f.base.shape.heads,
          f.base.shape.head_dim, f.base.shape.groups, f.base.shape.o_rank};
}

template <class T>
concept HasSelection = requires(T value) { value.selection; };
static_assert(!HasSelection<block::Ratio1ReuseBlockResult>);

struct BlockCall {
  ReuseTreatment reuse;
  FfnTreatment ffn;
  std::vector<std::uint16_t> attention_residual;
  block::Ratio1ReuseBlockParams params;
  block::Ratio1ReuseBlockWorkspace work;
  block::Ratio1ReuseBlockBuffers out;
  bool trace_enabled;
  std::vector<std::uint16_t> trace_residual;
  std::vector<std::uint32_t> trace_pre;
  std::optional<attn::Ratio1ReuseSelection> selection_override;

  explicit BlockCall(bool trace = false)
      : reuse(), ffn(),
        attention_residual(reuse.length + reuse_fixture::kPad,
                           ratio1_reuse_runtime_test::kFill16),
        params{reuse.params(), ffn.params(true, true)},
        work{reuse.workspace(), ffn.workspace(), attention_residual},
        out{reuse.output, reuse.base.current_full()},
        trace_enabled(trace) {
    if (trace) {
      trace_residual.assign(reuse.length + reuse_fixture::kPad,
                            ratio1_reuse_runtime_test::kFill16);
      trace_pre.assign(core::kMhcCopies, ratio1_reuse_runtime_test::kFill32);
    }
  }

  block::Ratio1ReuseBlockResult run() {
    const attn::Ratio1ReuseSelection selection =
        selection_override.has_value() ? *selection_override
                                       : reuse.base.selection();
    if (trace_enabled) {
      return block::detail::trace_ratio1_reuse_block_step(
          reuse.residual, reuse.incoming, reuse.base.p, reuse.base.state,
          reuse.base.shared(), selection, params, work, out,
          {trace_residual, trace_pre}, shape_of(reuse), ffn_fixture::kI,
          ffn_fixture::kN);
    }
    return block::detail::evaluate_ratio1_reuse_block_step(
        reuse.residual, reuse.incoming, reuse.base.p, reuse.base.state,
        reuse.base.shared(), selection, params, work, out,
        nullptr, shape_of(reuse), ffn_fixture::kI, ffn_fixture::kN);
  }

  std::vector<std::uint16_t> state_window() const {
    return {reuse.base.state.swa_bf16.begin(),
            reuse.base.state.swa_bf16.end()};
  }
};

void check_state_unchanged(const BlockCall& call,
                           std::uint32_t position,
                           const std::vector<std::uint16_t>& window,
                           std::string_view label) {
  require(call.reuse.base.state.next_position == position,
          std::string(label) + ": rejected call advanced the Reuse state");
  require(std::equal(window.begin(), window.end(),
                     call.reuse.base.state.swa_bf16.begin()),
          std::string(label) + ": rejected call changed the Reuse window");
}

void expect_invalid(BlockCall& call, std::string_view label,
                    auto mutate) {
  mutate(call);
  const std::uint32_t position = call.reuse.base.state.next_position;
  const auto window = call.state_window();
  bool rejected = false;
  try {
    (void)call.run();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, std::string(label) + " was not rejected");
  check_state_unchanged(call, position, window, label);
}

struct BlockOutputs {
  std::vector<std::uint16_t> residual;
  std::vector<std::uint16_t> window;
  std::vector<std::uint16_t> current_kv;
  std::vector<std::uint32_t> next_pre;
  std::vector<std::uint16_t> seam_residual;
  std::vector<std::uint32_t> seam_pre;

  bool operator==(const BlockOutputs&) const = default;
};

BlockOutputs capture(BlockCall& call) {
  const block::Ratio1ReuseBlockResult result = call.run();
  BlockOutputs out;
  out.residual.assign(call.out.residual_bf16.begin(),
                      call.out.residual_bf16.begin() + call.reuse.length);
  out.window = call.state_window();
  out.current_kv.assign(result.current_kv_bf16.begin(),
                        result.current_kv_bf16.end());
  out.next_pre.assign(result.next_pre_bits.begin(),
                      result.next_pre_bits.end());
  out.seam_residual.assign(call.trace_residual.begin(),
                           call.trace_residual.begin() + call.reuse.length);
  out.seam_pre.assign(call.trace_pre.begin(), call.trace_pre.end());
  return out;
}

void expect_differs(BlockCall& call, std::string_view label, auto mutate,
                    const BlockOutputs& baseline) {
  mutate(call);
  BlockOutputs got;
  bool completed = false;
  try {
    got = capture(call);
    completed = true;
  } catch (const std::exception&) {
  }
  require(completed, std::string(label) + " did not complete");
  require(!(got == baseline),
          std::string(label) + " did not change the formal result");
}

void composition_matches_public_sublayers() {
  constexpr std::size_t kPad = reuse_fixture::kPad;

  ReuseTreatment baseline_reuse;
  FfnTreatment baseline_ffn;
  std::vector<std::uint16_t> baseline_ffn_out(
      baseline_reuse.length + kPad, ratio1_reuse_runtime_test::kFill16);
  const auto baseline_attention =
      attn::detail::evaluate_ratio1_reuse_attention_sublayer_step(
          baseline_reuse.residual, baseline_reuse.incoming,
          baseline_reuse.base.p, baseline_reuse.base.state,
          baseline_reuse.base.shared(), baseline_reuse.base.selection(),
          baseline_reuse.params(), baseline_reuse.workspace(),
          baseline_reuse.out(), nullptr, shape_of(baseline_reuse));
  const auto baseline_ffn_params = baseline_ffn.params(true, true);
  const std::array<std::uint32_t, core::kMhcCopies> baseline_pre =
      core::ffn(std::span<const std::uint16_t>(baseline_reuse.output.data(),
                                               baseline_reuse.length),
                baseline_attention.next_pre_bits, baseline_ffn_params,
                baseline_ffn.workspace(),
                std::span<std::uint16_t>(baseline_ffn_out.data(),
                                         baseline_reuse.length));

  BlockCall call;
  const block::Ratio1ReuseBlockResult result = call.run();

  require(call.reuse.base.state.next_position ==
              baseline_reuse.base.state.next_position,
          "block state advance differs from the public sublayer");
  const std::size_t used =
      std::min<std::size_t>(call.reuse.base.p + 1,
                            attn::kRatio1ReuseAttentionWindow - 1) *
      call.reuse.base.shape.head_dim;
  require(std::equal(call.reuse.base.state.swa_bf16.begin(),
                     call.reuse.base.state.swa_bf16.begin() + used,
                     baseline_reuse.base.state.swa_bf16.begin()),
          "block window differs from the public sublayer");
  require(std::equal(baseline_ffn_out.begin(),
                     baseline_ffn_out.begin() + call.reuse.length,
                     call.out.residual_bf16.begin()),
          "block final residual differs from the public FFN");
  require(std::equal(baseline_pre.begin(), baseline_pre.end(),
                     result.next_pre_bits.begin()),
          "block next pre differs from the public FFN");
  require(result.current_kv_bf16.size() == call.reuse.base.shape.head_dim,
          "block current KV has the wrong length");
  require(std::equal(result.current_kv_bf16.begin(),
                     result.current_kv_bf16.end(),
                     baseline_attention.current_kv_bf16.begin()),
          "block current KV differs from the public sublayer");
}

void trace_seams_match_attention() {
  ReuseTreatment baseline_reuse;
  const auto baseline_attention =
      attn::detail::evaluate_ratio1_reuse_attention_sublayer_step(
          baseline_reuse.residual, baseline_reuse.incoming,
          baseline_reuse.base.p, baseline_reuse.base.state,
          baseline_reuse.base.shared(), baseline_reuse.base.selection(),
          baseline_reuse.params(), baseline_reuse.workspace(),
          baseline_reuse.out(), nullptr, shape_of(baseline_reuse));

  BlockCall call(true);
  const block::Ratio1ReuseBlockResult result = call.run();
  require(std::equal(baseline_reuse.output.begin(),
                     baseline_reuse.output.begin() + call.reuse.length,
                     call.trace_residual.begin()),
          "trace residual seam differs from Attention");
  require(std::equal(baseline_attention.next_pre_bits.begin(),
                     baseline_attention.next_pre_bits.end(),
                     call.trace_pre.begin()),
          "trace pre seam differs from Attention");
  require(result.next_pre_bits.size() == core::kMhcCopies,
          "trace result has the wrong next-pre length");
}


void late_ffn_failure_preserves_state_and_retries() {
  BlockCall failed;
  std::array<std::uint32_t, 64> saved{};
  for (std::size_t index = 0; index < saved.size(); ++index) {
    saved[index] = failed.ffn.fn[index];
    failed.ffn.fn[index] = 0x7F7FFFFFu;
  }
  const std::uint32_t position = failed.reuse.base.state.next_position;
  const auto window = failed.state_window();
  bool rejected = false;
  try {
    (void)failed.run();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  for (std::size_t index = 0; index < saved.size(); ++index) {
    failed.ffn.fn[index] = saved[index];
  }
  require(rejected, "late FFN overflow was not rejected");
  check_state_unchanged(failed, position, window, "late FFN failure");

  BlockCall reference;
  const block::Ratio1ReuseBlockResult expected = reference.run();
  const block::Ratio1ReuseBlockResult actual = failed.run();
  require(std::equal(expected.next_pre_bits.begin(),
                     expected.next_pre_bits.end(),
                     actual.next_pre_bits.begin()),
          "retry next pre differs from the clean baseline");
  require(std::equal(expected.current_kv_bf16.begin(),
                     expected.current_kv_bf16.end(),
                     actual.current_kv_bf16.begin()),
          "retry current KV differs from the clean baseline");
  require(std::equal(reference.out.residual_bf16.begin(),
                     reference.out.residual_bf16.begin() +
                         reference.reuse.length,
                     failed.out.residual_bf16.begin()),
          "retry final residual differs from the clean baseline");
}

void numeric_error_detection() {
  BlockCall baseline_call(true);
  const BlockOutputs baseline = capture(baseline_call);

  {
    BlockCall call(true);
    expect_differs(call, "wrong shared main prefix", [](BlockCall& value) {
      for (auto& byte : value.reuse.base.base.main_packed) byte ^= 0xFFu;
    }, baseline);
  }
  {
    BlockCall call(true);
    expect_differs(call, "wrong attention mHC fn", [](BlockCall& value) {
      std::fill_n(value.reuse.fn.begin(), 8, 0x3F000000u);
      value.params.attention = value.reuse.params();
    }, baseline);
  }
  {
    BlockCall call(true);
    expect_differs(call, "wrong attention norm", [](BlockCall& value) {
      std::fill_n(value.reuse.norm.begin(), 8, 0x3F00u);
      value.params.attention = value.reuse.params();
    }, baseline);
  }
  {
    BlockCall call(true);
    expect_differs(call, "wrong layer.21 attention material",
                   [](BlockCall& value) {
      std::fill_n(value.reuse.base.base.base.wkv_codes.begin(), 32,
                  std::uint8_t{0x7E});
      value.params.attention = value.reuse.params();
    }, baseline);
  }
  {
    BlockCall call(true);
    expect_differs(call, "wrong FFN mHC fn", [](BlockCall& value) {
      std::fill_n(value.ffn.fn.begin(), 8, 0x3F000000u);
      value.params.ffn = value.ffn.params(true, true);
    }, baseline);
  }
  // The private fixture's zero MoE material and per-block activation
  // quantization absorb FFN norm/material changes; their numeric effect is
  // covered by the real layer.21 formal run and the FFN oracle, not here.
}

void boundary_rejections() {
  {
    BlockCall call;
    expect_invalid(call, "short attention residual", [](BlockCall& value) {
      value.attention_residual.resize(value.reuse.length - 1);
      value.work.attention_residual_bf16 = value.attention_residual;
    });
  }
  {
    BlockCall call;
    expect_invalid(call, "attention residual/output alias", [](BlockCall& value) {
      value.work.attention_residual_bf16 = value.out.residual_bf16;
    });
  }
  {
    BlockCall call;
    expect_invalid(call, "short current KV", [](BlockCall& value) {
      value.out.current_kv_bf16 = value.out.current_kv_bf16.first(1);
    });
  }
  {
    BlockCall call;
    expect_invalid(call, "state position mismatch", [](BlockCall& value) {
      value.reuse.base.state.next_position += 1;
    });
  }
  {
    BlockCall call;
    expect_invalid(call, "short FFN expert table", [](BlockCall& value) {
      auto bad = value.params;
      bad.ffn.experts = bad.ffn.experts.first(ffn_fixture::kN - 1);
      value.params = bad;
    });
  }
  {
    BlockCall call;
    expect_invalid(call, "short FFN norm", [](BlockCall& value) {
      auto bad = value.params;
      bad.ffn.norm_weight = bad.ffn.norm_weight.first(ffn_fixture::kD - 1);
      value.params = bad;
    });
  }
  {
    BlockCall call;
    expect_invalid(call, "selection slot out of range", [](BlockCall& value) {
      value.reuse.base.base.selected[0] = -1;
    });
  }
  {
    BlockCall call;
    expect_invalid(call, "selection position mismatch", [](BlockCall& value) {
      const auto base = value.reuse.base.selection();
      value.selection_override = attn::Ratio1ReuseSelection{
          .position = base.position + 1, .visible_rows = base.visible_rows,
          .selected = base.selected};
    });
  }
}

}  // namespace

int main() {
  try {
    composition_matches_public_sublayers();
    trace_seams_match_attention();
    late_ffn_failure_preserves_state_and_retries();
    numeric_error_detection();
    boundary_rejections();
  } catch (const std::exception& error) {
    std::cerr << "ratio1_reuse_block_contract: " << error.what() << '\n';
    return 1;
  }
  std::cout << "ratio1_reuse_block_contract: PASS\n";
  return 0;
}
