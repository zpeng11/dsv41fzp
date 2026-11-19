#pragma once

#include "df/block/decoder_group.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

// P0076 fixed-model twenty-layer zero payload for the public consumer: one
// anonymous mapping and one expert table back every descriptor.
// Byte zero is a finite FP8 code, a legal positive UE8M0 scale and a finite
// BF16/FP32 value.
namespace decoder_group_consumer_test {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace quant = df::quant;

// docs/MODEL.md §1: hc_mult 4 and (2 + hc_mult) * hc_mult mixes.
inline constexpr std::size_t kH = 4;
inline constexpr std::size_t kMixCount = (2 + kH) * kH;
inline constexpr std::size_t kDim = 5120;
inline constexpr std::size_t kQRank = 1280;
inline constexpr std::size_t kHeads = 64;
inline constexpr std::size_t kHeadDim = 512;
inline constexpr std::size_t kGroups = 8;
inline constexpr std::size_t kORank = 1024;
inline constexpr std::size_t kIndexHeads = 32;
inline constexpr std::size_t kIndexHeadDim = 128;
inline constexpr std::size_t kIntermediate = 2304;
inline constexpr std::size_t kExperts = 384;

inline constexpr std::size_t kQn = kHeads * kHeadDim;
inline constexpr std::size_t kGroupK = kQn / kGroups;
inline constexpr std::size_t kMiddle = kGroups * kORank;

inline constexpr std::size_t kMappingBytes = [] {
  constexpr std::size_t sizes[] = {
      kIntermediate * kDim,                 // shared expert codes
      kDim * kIntermediate,                 // shared expert w2 codes
      kQn * kQRank,                         // wq_b packed
      kDim * kMiddle,                       // wo_b packed
      kGroups * kORank * kGroupK * 2,       // wo_a BF16
      kHeadDim * kDim * 2,                  // KV wkv BF16
      kExperts * kDim * 2,                  // gate BF16
      kMixCount * kH * kDim * 4,            // hc fn FP32
      kIntermediate * kDim / 2,             // routed expert w1 packed
      kDim * kIntermediate / 2,             // routed expert w2 packed
      kIndexHeads * kDim * 2,               // indexer weights_proj BF16
      kIndexHeads * kIndexHeadDim * kQRank, // indexer wq_b packed
  };
  std::size_t maximum = 0;
  for (const std::size_t size : sizes) {
    if (size > maximum) maximum = size;
  }
  return maximum;
}();

class ZeroWeights {
 public:
  ZeroWeights() {
    void* mapping = ::mmap(nullptr, kMappingBytes, PROT_READ,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED) {
      throw std::runtime_error("decoder group fixture mmap failed");
    }
    base_ = static_cast<std::uint8_t*>(mapping);
    initialize_experts();
  }

  ~ZeroWeights() {
    if (base_ != nullptr) ::munmap(base_, kMappingBytes);
  }

  ZeroWeights(const ZeroWeights&) = delete;
  ZeroWeights& operator=(const ZeroWeights&) = delete;

  block::DecoderGroupWeights weights() const {
    block::DecoderGroupWeights result{};
    result.full.attention = full_attention();
    result.full.ffn = ffn();
    for (auto& reuse : result.reuse) {
      reuse.attention = reuse_attention();
      reuse.ffn = ffn();
    }
    for (auto& reindex : result.reindex) {
      reindex.attention = reindex_attention();
      reindex.ffn = ffn();
    }
    return result;
  }

 private:
  std::span<const std::uint8_t> bytes(std::size_t count) const {
    if (count > kMappingBytes) {
      throw std::logic_error("decoder group fixture span exceeds mapping");
    }
    return {base_, count};
  }

  std::span<const std::uint16_t> halves(std::size_t count) const {
    if (count > kMappingBytes / 2) {
      throw std::logic_error("decoder group fixture span exceeds mapping");
    }
    return {reinterpret_cast<const std::uint16_t*>(base_), count};
  }

  std::span<const std::uint32_t> words(std::size_t count) const {
    if (count > kMappingBytes / 4) {
      throw std::logic_error("decoder group fixture span exceeds mapping");
    }
    return {reinterpret_cast<const std::uint32_t*>(base_), count};
  }

  quant::Fp8Matrix fp8(std::size_t rows, std::size_t cols) const {
    return {rows, cols, bytes(rows * cols),
            bytes((rows / 32) * (cols / 32))};
  }

  core::HcParams hc() const {
    return {kDim, words(kMixCount * kH * kDim), words(3), words(kMixCount)};
  }

  core::AttentionProjectionParams projection() const {
    return {fp8(kQRank, kDim), fp8(kQn, kQRank), fp8(kHeadDim, kDim),
            halves(kQRank), halves(kHeadDim)};
  }

  core::AttentionOutputProjectionParams output_projection() const {
    return {{kGroups, kORank, kGroupK, halves(kGroups * kORank * kGroupK)},
            fp8(kDim, kMiddle)};
  }

  attn::Ratio1AttentionSublayerParams full_attention() const {
    attn::Ratio1AttentionSublayerParams result{};
    result.hc = hc();
    result.norm_weight = halves(kDim);
    result.attention.kv = {halves(kHeadDim * kDim), halves(kHeadDim),
                           halves(kIndexHeadDim * kHeadDim),
                           halves(kIndexHeadDim)};
    result.attention.attention = {
        projection(),
        {fp8(kIndexHeads * kIndexHeadDim, kQRank),
         halves(kIndexHeads * kDim)},
        output_projection(), words(kHeads)};
    return result;
  }

  attn::Ratio1ReuseAttentionSublayerParams reuse_attention() const {
    attn::Ratio1ReuseAttentionSublayerParams result{};
    result.hc = hc();
    result.norm_weight = halves(kDim);
    result.attention = {projection(), output_projection(), words(kHeads)};
    return result;
  }

  attn::ReindexAttentionSublayerParams reindex_attention() const {
    const attn::Ratio1AttentionSublayerParams source = full_attention();
    const attn::Ratio1AttentionParams& attention = source.attention.attention;
    return {source.hc, source.norm_weight,
            {attention.projection, attention.indexer,
             attention.output_projection, attention.sink}};
  }

  core::FfnParams ffn() const {
    core::FfnParams result{};
    result.hc = hc();
    result.norm_weight = halves(kDim);
    result.gate = {kExperts, kDim, halves(kExperts * kDim)};
    result.bias = words(kExperts);
    result.experts = experts_;
    result.shared_w1 = {kIntermediate, kDim, bytes(kIntermediate * kDim),
                        bytes((kIntermediate / 32) * (kDim / 32))};
    result.shared_w2 = {kDim, kIntermediate, bytes(kDim * kIntermediate),
                        bytes((kDim / 32) * (kIntermediate / 32))};
    result.shared_w3 = result.shared_w1;
    result.image_token = false;
    result.bias_vl = words(kExperts);
    return result;
  }

  void initialize_experts() {
    const quant::ExpertMatrix w1{kIntermediate, kDim,
                                 bytes(kIntermediate * kDim / 2),
                                 bytes(kIntermediate * (kDim / 32))};
    const quant::ExpertMatrix w2{kDim, kIntermediate,
                                 bytes(kDim * kIntermediate / 2),
                                 bytes(kDim * (kIntermediate / 32))};
    for (auto& expert : experts_) {
      expert = {w1, w2, w1};
    }
  }

  std::uint8_t* base_ = nullptr;
  std::array<core::RoutedExpert, kExperts> experts_{};
};

}  // namespace decoder_group_consumer_test
