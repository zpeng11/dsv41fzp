#pragma once

#include "df/core/ffn.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

// P0077 shared FFN workspace for fixed-layer sessions. Layers run through one
// instance in order, so each view() borrow is stable for exactly one Block
// step.
namespace df::block::detail {

class FfnStorage {
 public:
  FfnStorage(std::size_t experts, std::size_t dim, std::size_t intermediate)
      : experts_(experts), dim_(dim), intermediate_(intermediate) {
    assert(experts_ > 0 && dim_ > 0 && intermediate_ > 0);
    const std::size_t length = core::kMhcCopies * dim_;

    pre_collapsed_.assign(dim_, 0);
    norm_normalized_.assign(dim_, 0);
    norm_weighted_.assign(dim_, 0);
    router_linear_.assign(experts_, 0);
    router_temp_.assign(experts_, 0);
    router_softplus_.assign(experts_, 0);
    router_score_.assign(experts_, 0);
    router_selection_.assign(experts_, 0);
    expert_input_codes_.assign(dim_, 0);
    expert_input_scales_.assign(dim_ / 32, 0);
    expert_gate_.assign(intermediate_, 0);
    expert_up_.assign(intermediate_, 0);
    expert_hidden_.assign(intermediate_, 0);
    expert_hidden_codes_.assign(intermediate_, 0);
    expert_hidden_scales_.assign(intermediate_ / 32, 0);
    expert_output_.assign(dim_, 0);
    accumulator_.assign(dim_, 0);
    shared_input_codes_.assign(dim_, 0);
    shared_input_scales_.assign(dim_ / 32, 0);
    shared_gate_.assign(intermediate_, 0);
    shared_up_.assign(intermediate_, 0);
    shared_hidden_.assign(intermediate_, 0);
    shared_hidden_codes_.assign(intermediate_, 0);
    shared_hidden_scales_.assign(intermediate_ / 32, 0);
    routed_bits_.assign(dim_, 0);
    merged_.assign(dim_, 0);
    shared_output_.assign(dim_, 0);
    post_expanded_.assign(length, 0);
    post_mixed_.assign(length, 0);
    post_merged_.assign(length, 0);
    collapsed_.assign(dim_, 0);
    normalized_.assign(dim_, 0);
    moe_.assign(dim_, 0);
  }

  FfnStorage(const FfnStorage&) = delete;
  FfnStorage& operator=(const FfnStorage&) = delete;
  FfnStorage(FfnStorage&&) = delete;
  FfnStorage& operator=(FfnStorage&&) = delete;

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

 private:
  std::size_t experts_, dim_, intermediate_;
  std::vector<std::uint32_t> pre_collapsed_, norm_normalized_, norm_weighted_;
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

}  // namespace df::block::detail
