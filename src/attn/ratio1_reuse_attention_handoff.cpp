#include "df/attn/ratio1_reuse_attention_handoff.h"

#include "df/attn/ratio1_attention.h"
#include "df/attn/reindex_attention.h"

// P0060 formal-result adapters. Only the published selection fields are
// borrowed; no payload, trace or workspace is read.
namespace df::attn {

Ratio1ReuseSelection make_ratio1_reuse_selection(
    const Ratio1AttentionResult& result) noexcept {
  return {result.selection.pool.position, result.selection.pool.visible_rows,
          result.selection.selected};
}

Ratio1ReuseSelection make_ratio1_reuse_selection(
    const ReindexAttentionResult& result) noexcept {
  return {result.selection.position, result.selection.visible_rows,
          result.selection.selected};
}

}  // namespace df::attn
