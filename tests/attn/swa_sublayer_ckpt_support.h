#pragma once

#include "df/attn/swa_sublayer.h"
#include "df/core/mhc.h"
#include "swa_ckpt_support.h"
#include "swa_sublayer_detail.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0043 checkpoint executor storage owner.  It borrows every real-weight
// payload from the caller's mapped files and allocates only the production
// workspaces.  The nested attention workspace remains internal; the sublayer
// SWA hidden and current-KV stages have their own storage as required by
// docs/SWA_SUBLAYER.md section 4.1.
namespace df::test::swa_sublayer_ckpt {

using Shape = df::test::swa_ckpt::Shape;

inline constexpr std::size_t kH = df::core::kMhcCopies;

class Workspace {
 public:
  Workspace(Shape shape, std::uint32_t position)
      : shape_(shape), position_(position), d_(shape.d), l_(shape.head_dim),
        attention_(shape, position),
        pre_collapsed_bits_(d_),
        norm_normalized_bits_(d_), norm_weighted_bits_(d_),
        post_expanded_bits_(kH * d_), post_mixed_bits_(kH * d_),
        post_merged_bits_(kH * d_),
        collapsed_bf16_(d_), normalized_bf16_(d_), swa_hidden_bf16_(d_),
        current_kv_bf16_(l_),
        t_post_bits_(kH), t_comb_bits_(kH * kH),
        t_collapsed_bf16_(d_), t_normalized_bf16_(d_),
        t_swa_hidden_bf16_(d_) {}

  df::attn::SwaSublayerWorkspace view() {
    df::attn::SwaSublayerWorkspace work{};
    work.pre.collapsed_bits = {pre_collapsed_bits_.data(), pre_collapsed_bits_.size()};
    work.norm.normalized_bits = {norm_normalized_bits_.data(), norm_normalized_bits_.size()};
    work.norm.weighted_bits = {norm_weighted_bits_.data(), norm_weighted_bits_.size()};
    work.attention = attention_.view();
    work.post.expanded_bits = {post_expanded_bits_.data(), post_expanded_bits_.size()};
    work.post.mixed_bits = {post_mixed_bits_.data(), post_mixed_bits_.size()};
    work.post.merged_bits = {post_merged_bits_.data(), post_merged_bits_.size()};
    work.collapsed_bf16 = {collapsed_bf16_.data(), collapsed_bf16_.size()};
    work.normalized_bf16 = {normalized_bf16_.data(), normalized_bf16_.size()};
    work.swa_hidden_bf16 = {swa_hidden_bf16_.data(), swa_hidden_bf16_.size()};
    work.current_kv_bf16 = {current_kv_bf16_.data(), current_kv_bf16_.size()};
    return work;
  }

  df::attn::detail::SwaSublayerTrace trace() {
    df::attn::detail::SwaSublayerTrace trace{};
    trace.post_bits = {t_post_bits_.data(), t_post_bits_.size()};
    trace.comb_bits = {t_comb_bits_.data(), t_comb_bits_.size()};
    trace.collapsed_bf16 = {t_collapsed_bf16_.data(), t_collapsed_bf16_.size()};
    trace.normalized_bf16 = {t_normalized_bf16_.data(), t_normalized_bf16_.size()};
    trace.swa_hidden_bf16 = {t_swa_hidden_bf16_.data(), t_swa_hidden_bf16_.size()};
    return trace;
  }

  const std::vector<std::uint32_t>& t_post() const { return t_post_bits_; }
  const std::vector<std::uint32_t>& t_comb() const { return t_comb_bits_; }
  const std::vector<std::uint16_t>& t_collapsed() const { return t_collapsed_bf16_; }
  const std::vector<std::uint16_t>& t_normalized() const { return t_normalized_bf16_; }
  const std::vector<std::uint16_t>& t_swa_hidden() const { return t_swa_hidden_bf16_; }

 private:
  Shape shape_;
  std::uint32_t position_;
  std::size_t d_, l_;
  df::test::swa_ckpt::Workspace attention_;
  std::vector<std::uint32_t> pre_collapsed_bits_;
  std::vector<std::uint32_t> norm_normalized_bits_, norm_weighted_bits_;
  std::vector<std::uint32_t> post_expanded_bits_, post_mixed_bits_, post_merged_bits_;
  std::vector<std::uint16_t> collapsed_bf16_, normalized_bf16_, swa_hidden_bf16_;
  std::vector<std::uint16_t> current_kv_bf16_;
  std::vector<std::uint32_t> t_post_bits_, t_comb_bits_;
  std::vector<std::uint16_t> t_collapsed_bf16_, t_normalized_bf16_;
  std::vector<std::uint16_t> t_swa_hidden_bf16_;
};

}  // namespace df::test::swa_sublayer_ckpt
