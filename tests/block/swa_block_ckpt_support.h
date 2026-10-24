#pragma once

#include "df/block/swa_block.h"
#include "swa_block_detail.h"
#include "../attn/swa_sublayer_ckpt_support.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// P0044 checkpoint executor storage owner. It borrows every real-weight payload
// from the caller's mapped files and allocates only the production workspaces.
// The accepted P0043 sublayer workspace is reused unchanged; the FFN storage
// mirrors the accepted P0037 executor because the production FfnWorkspace is
// assembled from the same caller-owned vectors. The two Block temporaries stay
// separate from both nested sublayer workspaces as required by
// docs/SWA_BLOCK.md section 4.1.
namespace df::test::swa_block_ckpt {

namespace core = df::core;

using Shape = df::test::swa_ckpt::Shape;

inline constexpr std::size_t kH = core::kMhcCopies;

class FfnStorage {
 public:
  FfnStorage(std::size_t n, std::size_t d, std::size_t h)
      : n_(n), d_(d), h_(h), pre_collapsed_(d), norm_normalized_(d),
        norm_weighted_(d), router_linear_(n), router_temp_(n),
        router_softplus_(n), router_score_(n), router_selection_(n),
        expert_input_codes_(d), expert_input_scales_(d / 32), expert_gate_(h),
        expert_up_(h), expert_hidden_(h), expert_hidden_codes_(h),
        expert_hidden_scales_(h / 32), expert_output_(d), accumulator_(d),
        shared_input_codes_(d), shared_input_scales_(d / 32), shared_gate_(h),
        shared_up_(h), shared_hidden_(h), shared_hidden_codes_(h),
        shared_hidden_scales_(h / 32), routed_bits_(d), merged_(d),
        shared_output_(d), post_expanded_(kH * d), post_mixed_(kH * d),
        post_merged_(kH * d), collapsed_(d), normalized_(d), moe_(d) {}

  core::FfnWorkspace view() {
    const core::RouterWorkspace router{
        router_linear_, router_temp_, router_softplus_, router_score_,
        router_selection_};
    const df::quant::ExpertWorkspace expert{
        expert_input_codes_, expert_input_scales_, expert_gate_, expert_up_,
        expert_hidden_, expert_hidden_codes_, expert_hidden_scales_};
    const core::RoutedWorkspace routed{router, expert, expert_output_,
                                       accumulator_};
    const df::quant::SharedExpertWorkspace shared{
        shared_input_codes_, shared_input_scales_, shared_gate_, shared_up_,
        shared_hidden_, shared_hidden_codes_, shared_hidden_scales_};
    return {core::HcPreWorkspace{pre_collapsed_},
            core::RmsNormWorkspace{norm_normalized_, norm_weighted_},
            core::FullMoEWorkspace{routed, shared, routed_bits_,
                                   shared_output_, merged_},
            core::HcPostWorkspace{post_expanded_, post_mixed_, post_merged_},
            collapsed_, normalized_, moe_};
  }

  std::vector<std::uint16_t>& collapsed() { return collapsed_; }
  std::vector<std::uint16_t>& normalized() { return normalized_; }
  std::vector<std::uint16_t>& moe() { return moe_; }

 private:
  std::size_t n_, d_, h_;
  std::vector<std::uint32_t> pre_collapsed_;
  std::vector<std::uint32_t> norm_normalized_, norm_weighted_;
  std::vector<std::uint32_t> router_linear_, router_temp_, router_softplus_,
      router_score_, router_selection_;
  std::vector<std::uint8_t> expert_input_codes_, expert_input_scales_;
  std::vector<std::uint16_t> expert_gate_, expert_up_, expert_hidden_;
  std::vector<std::uint8_t> expert_hidden_codes_, expert_hidden_scales_;
  std::vector<std::uint16_t> expert_output_;
  std::vector<std::uint32_t> accumulator_;
  std::vector<std::uint8_t> shared_input_codes_, shared_input_scales_;
  std::vector<std::uint16_t> shared_gate_, shared_up_, shared_hidden_;
  std::vector<std::uint8_t> shared_hidden_codes_, shared_hidden_scales_;
  std::vector<std::uint32_t> routed_bits_, merged_;
  std::vector<std::uint16_t> shared_output_;
  std::vector<std::uint32_t> post_expanded_, post_mixed_, post_merged_;
  std::vector<std::uint16_t> collapsed_, normalized_, moe_;
};

class Workspace {
 public:
  Workspace(Shape shape, std::size_t intermediate, std::size_t experts,
            std::uint32_t position)
      : shape_(shape), intermediate_(intermediate), experts_(experts),
        l_(shape.head_dim),
        attention_(shape, position),
        ffn_(experts, shape.d, intermediate),
        attention_residual_(kH * shape.d), current_kv_(shape.head_dim),
        t_attention_residual_(kH * shape.d), t_attention_pre_(kH) {}

  df::block::SwaBlockWorkspace view() {
    df::block::SwaBlockWorkspace work{};
    work.attention = attention_.view();
    work.ffn = ffn_.view();
    work.attention_residual_bf16 = {attention_residual_.data(), kH * shape_.d};
    work.current_kv_bf16 = {current_kv_.data(), l_};
    return work;
  }

  df::block::detail::SwaBlockTrace trace() {
    return {{t_attention_residual_.data(), kH * shape_.d},
            {t_attention_pre_.data(), kH}};
  }

  df::block::detail::SwaBlockShape shape() const {
    return {{shape_.d, shape_.q_rank, shape_.heads, shape_.head_dim,
             shape_.groups, shape_.o_rank},
            intermediate_, experts_};
  }

  const std::vector<std::uint16_t>& t_attention_residual() const {
    return t_attention_residual_;
  }
  const std::vector<std::uint32_t>& t_attention_pre() const {
    return t_attention_pre_;
  }
  std::span<std::uint16_t> attention_residual_prefix() {
    return {attention_residual_.data(), kH * shape_.d};
  }
  std::span<std::uint16_t> current_kv_prefix() {
    return {current_kv_.data(), l_};
  }

 private:
  Shape shape_;
  std::size_t intermediate_, experts_, l_;
  df::test::swa_sublayer_ckpt::Workspace attention_;
  FfnStorage ffn_;
  std::vector<std::uint16_t> attention_residual_, current_kv_;
  std::vector<std::uint16_t> t_attention_residual_;
  std::vector<std::uint32_t> t_attention_pre_;
};

}  // namespace df::test::swa_block_ckpt
