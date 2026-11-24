// P0077 ratio-2 Block late FFN failure, unchanged committed state and formal
// outputs, same-input retry, and same-step Full-to-Reuse handoff.

#include "ratio2_block_detail.h"

#include "compressed_attention_runtime_fixture.h"
#include "ffn_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace detail = df::block::detail;

constexpr std::size_t kD = 32;
constexpr std::size_t kL = 64;
constexpr std::size_t kI = 64;
constexpr std::size_t kH = core::kMhcCopies;
constexpr std::uint32_t kPosition = 3;
constexpr std::uint16_t kFill16 = 0xA5A5u;

[[noreturn]] void fail(const char* message) {
  std::fprintf(stderr, "ratio2_block_failure_exec: %s\n", message);
  std::exit(2);
}

detail::Ratio2BlockShape shape() {
  return {{kD, 32, 2, kL, 2, 32, 2, kI}, 32, 8};
}

detail::Ratio2ReuseBlockShape reuse_shape() {
  return {{kD, 32, 2, kL, 2, 32}, 32, 8};
}

struct Harness {
  runtime_test::Fixture attention;
  ffn_test::Fixture ffn;

  std::vector<std::uint32_t> pre_collapsed, norm_normalized, norm_weighted;
  std::vector<std::uint32_t> post_expanded, post_mixed, post_merged;
  std::vector<std::uint16_t> collapsed, normalized, attention_residual;
  std::vector<std::uint32_t> staged_pending_kv, staged_pending_score;
  std::vector<std::uint8_t> new_main_packed, new_main_scales, new_index_packed,
      new_index_scales;
  std::vector<std::uint16_t> staged_hidden, staged_current_kv;
  std::vector<std::int32_t> staged_selected;
  std::vector<std::uint16_t> out_residual, out_current_kv;
  std::vector<std::int32_t> out_selected;

  Harness()
      : attention(runtime_test::Shape{32, 32, 2, 64, 2, 32, 2, 64}, kPosition) {
    pre_collapsed.assign(kD, 0);
    norm_normalized.assign(kD, 0);
    norm_weighted.assign(kD, 0);
    post_expanded.assign(kH * kD, 0);
    post_mixed.assign(kH * kD, 0);
    post_merged.assign(kH * kD, 0);
    collapsed.assign(kD, 0);
    normalized.assign(kD, 0);
    attention_residual.assign(kH * kD, 0);
    staged_pending_kv.assign(kL, 0);
    staged_pending_score.assign(kL, 0);
    new_main_packed.assign(kL / 2, 0);
    new_main_scales.assign(kL / 16, 0);
    new_index_packed.assign(kI / 2, 0);
    new_index_scales.assign(kI / 32, 0);
    staged_hidden.assign(kD, 0);
    staged_current_kv.assign(kL, 0);
    staged_selected.assign(8, 0);
    out_residual.assign(kH * kD, kFill16);
    out_current_kv.assign(kL, kFill16);
    out_selected.assign(8, -1);
  }

  block::Ratio2BlockParams params() const {
    block::Ratio2BlockParams result{};
    result.attention.hc = ffn.hc();
    result.attention.norm_weight = ffn.norm_weight;
    result.attention.attention = attention.params();
    result.ffn = ffn.params();
    return result;
  }

  block::Ratio2BlockWorkspace workspace() {
    block::Ratio2BlockWorkspace result{};
    result.pre.collapsed_bits = {pre_collapsed.data(), pre_collapsed.size()};
    result.norm.normalized_bits = {norm_normalized.data(),
                                   norm_normalized.size()};
    result.norm.weighted_bits = {norm_weighted.data(), norm_weighted.size()};
    result.post.expanded_bits = {post_expanded.data(), post_expanded.size()};
    result.post.mixed_bits = {post_mixed.data(), post_mixed.size()};
    result.post.merged_bits = {post_merged.data(), post_merged.size()};
    result.collapsed_bf16 = {collapsed.data(), collapsed.size()};
    result.normalized_bf16 = {normalized.data(), normalized.size()};
    result.attention = attention.workspace();
    result.staging = {{staged_pending_kv.data(), staged_pending_kv.size()},
                      {staged_pending_score.data(), staged_pending_score.size()},
                      {{new_main_packed.data(), new_main_packed.size()},
                       {new_main_scales.data(), new_main_scales.size()},
                       {new_index_packed.data(), new_index_packed.size()},
                       {new_index_scales.data(), new_index_scales.size()}},
                      {staged_hidden.data(), staged_hidden.size()},
                      {staged_current_kv.data(), staged_current_kv.size()},
                      {staged_selected.data(), staged_selected.size()}};
    result.ffn = ffn.workspace();
    result.attention_residual_bf16 = {attention_residual.data(),
                                      attention_residual.size()};
    return result;
  }

  block::Ratio2BlockBuffers buffers() {
    return {{out_residual.data(), out_residual.size()},
            {out_current_kv.data(), out_current_kv.size()},
            {out_selected.data(), out_selected.size()}};
  }

  std::span<const std::uint16_t> residual() const {
    return {ffn.residual.data(), ffn.residual.size()};
  }
  std::span<const std::uint32_t> incoming_pre() const {
    return {ffn.incoming_pre.data(), ffn.incoming_pre.size()};
  }
};

struct ReuseHarness {
  ffn_test::Fixture ffn;
  compressed_attention_test::Fixture attention;
  attn::ReuseCompressedAttentionWorkspace attention_work{};
  std::vector<std::uint16_t> window;
  block::Ratio2ReuseBlockState state{};

  std::vector<std::uint32_t> pre_collapsed, norm_normalized, norm_weighted;
  std::vector<std::uint32_t> post_expanded, post_mixed, post_merged;
  std::vector<std::uint16_t> collapsed, normalized, attention_hidden,
      current_kv, attention_residual;
  std::vector<std::uint16_t> out_residual, out_current_kv;

  ReuseHarness()
      : attention(32, 32, 2, 64, 2, 32, 2, 64, kPosition) {
    window.assign((attn::kCompressedAttentionWindow - 1) * kL, 0);
    state.next_position = kPosition;
    state.swa_bf16 = {window.data(), window.size()};

    const attn::CompressedAttentionWorkspace source = attention.workspace();
    attention_work.projection = source.projection;
    attention_work.projected_q_bf16 = source.projected_q_bf16;
    attention_work.projected_kv_bf16 = source.projected_kv_bf16;
    attention_work.forward_rope = source.forward_rope;
    attention_work.inverse_rope = source.inverse_rope;
    attention_work.rotated_q_bf16 = source.rotated_q_bf16;
    attention_work.rotated_kv_bf16 = source.rotated_kv_bf16;
    attention_work.kv_codes = source.kv_codes;
    attention_work.kv_scales = source.kv_scales;
    attention_work.candidates_bf16 = source.candidates_bf16;
    attention_work.indices = source.indices;
    attention_work.attention = source.attention;
    attention_work.attention_bf16 = source.attention_bf16;
    attention_work.inverse_bf16 = source.inverse_bf16;
    attention_work.output_projection = source.output_projection;

    pre_collapsed.assign(kD, 0);
    norm_normalized.assign(kD, 0);
    norm_weighted.assign(kD, 0);
    post_expanded.assign(kH * kD, 0);
    post_mixed.assign(kH * kD, 0);
    post_merged.assign(kH * kD, 0);
    collapsed.assign(kD, 0);
    normalized.assign(kD, 0);
    attention_hidden.assign(kD, 0);
    current_kv.assign(kL, 0);
    attention_residual.assign(kH * kD, 0);
    out_residual.assign(kH * kD, kFill16);
    out_current_kv.assign(kL, kFill16);
  }

  block::Ratio2ReuseBlockParams params() const {
    block::Ratio2ReuseBlockParams result{};
    result.attention.hc = ffn.hc();
    result.attention.norm_weight = ffn.norm_weight;
    const attn::CompressedAttentionParams source = attention.params();
    result.attention.attention = {source.projection, source.output_projection,
                                  source.sink};
    result.ffn = ffn.params();
    return result;
  }

  block::Ratio2ReuseBlockWorkspace workspace() {
    block::Ratio2ReuseBlockWorkspace result{};
    result.pre.collapsed_bits = {pre_collapsed.data(), pre_collapsed.size()};
    result.norm.normalized_bits = {norm_normalized.data(),
                                   norm_normalized.size()};
    result.norm.weighted_bits = {norm_weighted.data(), norm_weighted.size()};
    result.post.expanded_bits = {post_expanded.data(), post_expanded.size()};
    result.post.mixed_bits = {post_mixed.data(), post_mixed.size()};
    result.post.merged_bits = {post_merged.data(), post_merged.size()};
    result.collapsed_bf16 = {collapsed.data(), collapsed.size()};
    result.normalized_bf16 = {normalized.data(), normalized.size()};
    result.attention = attention_work;
    result.attention_hidden_bf16 = {attention_hidden.data(),
                                    attention_hidden.size()};
    result.current_kv_bf16 = {current_kv.data(), current_kv.size()};
    result.ffn = ffn.workspace();
    result.attention_residual_bf16 = {attention_residual.data(),
                                      attention_residual.size()};
    return result;
  }

  block::Ratio2ReuseBlockBuffers buffers() {
    return {{out_residual.data(), out_residual.size()},
            {out_current_kv.data(), out_current_kv.size()}};
  }

  std::span<const std::uint16_t> residual() const {
    return {ffn.residual.data(), ffn.residual.size()};
  }
  std::span<const std::uint32_t> incoming_pre() const {
    return {ffn.incoming_pre.data(), ffn.incoming_pre.size()};
  }
};

block::Ratio2BlockResult run(Harness& harness,
                             const block::Ratio2BlockParams& params) {
  return detail::run_ratio2_block_step(
      harness.residual(), harness.incoming_pre(), kPosition,
      harness.attention.state, params, harness.workspace(), harness.buffers(),
      shape(), 12288);
}

bool same_state(const runtime_test::Fixture& left,
                const runtime_test::Fixture& right) {
  return left.state_equal(right);
}

bool same_outputs(const Harness& left, const Harness& right) {
  return left.out_residual == right.out_residual &&
         left.out_current_kv == right.out_current_kv &&
         left.out_selected == right.out_selected;
}

void poison_ffn(block::Ratio2BlockParams& params,
                std::vector<std::uint32_t>& projection) {
  projection.assign(core::kMhcMixCount * kH * kD, 0x7F7FFFFFu);
  params.ffn.hc.fn_bits = projection;
}

}  // namespace

int main() {
  Harness pristine;
  const block::Ratio2BlockParams valid = pristine.params();
  detail::validate_ratio2_block_binding(
      valid, pristine.workspace(), pristine.buffers(), shape(), 12288);

  Harness fresh;
  const block::Ratio2BlockResult expected = run(fresh, fresh.params());

  Harness retry;
  const runtime_test::Fixture state_before = retry.attention;
  const std::vector<std::uint16_t> residual_before = retry.out_residual;
  const std::vector<std::uint16_t> current_before = retry.out_current_kv;
  const std::vector<std::int32_t> selected_before = retry.out_selected;

  block::Ratio2BlockParams poisoned = retry.params();
  std::vector<std::uint32_t> overflow_projection;
  poison_ffn(poisoned, overflow_projection);
  detail::validate_ratio2_block_binding(
      poisoned, retry.workspace(), retry.buffers(), shape(), 12288);
  bool rejected = false;
  try {
    (void)run(retry, poisoned);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  if (!rejected) fail("poisoned FFN was not rejected");
  if (!same_state(retry.attention, state_before)) {
    fail("FFN failure changed the committed state");
  }
  if (retry.out_residual != residual_before ||
      retry.out_current_kv != current_before ||
      retry.out_selected != selected_before) {
    fail("FFN failure changed the formal outputs");
  }

  const block::Ratio2BlockResult retried = run(retry, retry.params());
  if (!same_state(retry.attention, fresh.attention) ||
      !same_outputs(retry, fresh) || retried.next_pre_bits != expected.next_pre_bits ||
      retried.current_kv_bf16.size() != expected.current_kv_bf16.size() ||
      !std::equal(retried.selection.selected.begin(),
                  retried.selection.selected.end(),
                  expected.selection.selected.begin(),
                  expected.selection.selected.end())) {
    fail("retry after FFN failure differs from a fresh run");
  }

  Harness full;
  const block::Ratio2BlockResult full_result = run(full, full.params());
  if (full_result.selection.position != kPosition ||
      full_result.selection.visible_rows != 2) {
    fail("Full did not publish this position's selection");
  }
  const block::Ratio2ReuseSharedHistory shared =
      block::ratio2_reuse_shared_history(full.attention.state, kPosition);
  if (shared.main_packed.size() != 2 * (kL / 2) ||
      shared.main_scales.size() != 2 * (kL / 16)) {
    fail("Full published an unexpected committed main prefix");
  }

  ReuseHarness reuse;
  block::Ratio2ReuseBlockParams reuse_params = reuse.params();
  block::Ratio2ReuseBlockWorkspace reuse_work = reuse.workspace();
  block::Ratio2ReuseBlockBuffers reuse_out = reuse.buffers();
  detail::validate_ratio2_reuse_block_binding(
      reuse_params, reuse_work, reuse_out, reuse_shape(), 12288);
  const block::Ratio2ReuseBlockResult reuse_result =
      detail::run_ratio2_reuse_block_step(
          reuse.residual(), reuse.incoming_pre(), kPosition, reuse.state,
          shared, full_result.selection, reuse_params, reuse_work, reuse_out,
          reuse_shape(), 12288);
  if (reuse.state.next_position != kPosition + 1) {
    fail("Reuse did not advance its own position");
  }
  if (!std::equal(reuse_result.current_kv_bf16.begin(),
                  reuse_result.current_kv_bf16.end(),
                  reuse.current_kv.begin()) ||
      !std::equal(reuse.current_kv.begin(), reuse.current_kv.end(),
                  reuse.window.begin() + kPosition * kL)) {
    fail("Reuse did not commit its own current KV");
  }

  std::puts("ratio2_block_failure: ok");
  return 0;
}
