#pragma once

#include "df/attn/ratio1_reuse_selection.h"

// P0060 minimal formal-result adapters. Producer result types are only
// forward-declared here; the definitions depend on their public headers, so
// Reuse consumers do not construct producer parameters or workspaces.
namespace df::attn {

struct Ratio1AttentionResult;
struct ReindexAttentionResult;

Ratio1ReuseSelection make_ratio1_reuse_selection(
    const Ratio1AttentionResult& result) noexcept;
Ratio1ReuseSelection make_ratio1_reuse_selection(
    const ReindexAttentionResult& result) noexcept;

}  // namespace df::attn
