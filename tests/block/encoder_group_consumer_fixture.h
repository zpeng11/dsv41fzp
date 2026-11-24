#pragma once

#include "df/block/encoder_group.h"

#include "decoder_group_consumer_fixture.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>

// P0077 fixed-model twenty-layer encoder payload for the public consumer. The
// accepted decoder consumer fixture supplies every FFN and shared-attention
// payload, including the shared expert descriptors. One additional anonymous
// zero mapping supplies only the ratio-2 compressor/compressed-KV and Engram
// weights. Engram rows stay per-step and are not weights.
namespace encoder_group_consumer_test {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace quant = df::quant;

inline constexpr std::size_t kH = decoder_group_consumer_test::kH;
inline constexpr std::size_t kDim = decoder_group_consumer_test::kDim;

// docs/MODEL.md §2.1 and §2.6: 24 columns of 256 values, two fixed row counts.
inline constexpr std::size_t kC = 24;
inline constexpr std::size_t kJ = 256;
inline constexpr std::size_t kEngramRows = kC * kJ;

inline constexpr std::size_t kMappingBytes = [] {
  constexpr std::size_t sizes[] = {
      (kH + 1) * kDim * kEngramRows,             // Engram wkv codes
      ((kH + 1) * kDim / 32) * (kEngramRows / 32),  // Engram wkv scales
      kH * kDim * 2,                             // Engram q/k weights BF16
      attn::kCompressorHeadDim * attn::kCompressorDim * 2,
      attn::kCompressorHeadDim * 2,
      attn::kCompressedKvHeadDim * attn::kCompressedKvIndexHeadDim * 2,
      attn::kCompressedKvIndexHeadDim * 2,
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
      throw std::runtime_error("encoder group fixture mmap failed");
    }
    base_ = static_cast<std::uint8_t*>(mapping);
  }

  ~ZeroWeights() {
    if (base_ != nullptr) ::munmap(base_, kMappingBytes);
  }

  ZeroWeights(const ZeroWeights&) = delete;
  ZeroWeights& operator=(const ZeroWeights&) = delete;

  block::EncoderGroupWeights weights() const {
    const block::DecoderGroupWeights source = decoder_.weights();
    const core::FfnParams ffn = source.full.ffn;
    const attn::Ratio1AttentionSublayerParams& full_source =
        source.full.attention;
    const attn::Ratio1ReuseAttentionSublayerParams& reuse_source =
        source.reuse[0].attention;

    block::EncoderGroupWeights result{};
    for (auto& swa : result.swa) {
      swa.attention.hc = full_source.hc;
      swa.attention.norm_weight = full_source.norm_weight;
      swa.attention.attention = {
          full_source.attention.attention.projection,
          full_source.attention.attention.output_projection,
          full_source.attention.attention.sink};
      swa.ffn = ffn;
    }
    for (auto& full : result.full) {
      full.attention.hc = full_source.hc;
      full.attention.norm_weight = full_source.norm_weight;
      full.attention.attention = {
          compressor(), compressed_kv(),
          {full_source.attention.attention.projection,
           full_source.attention.attention.indexer,
           full_source.attention.attention.output_projection,
           full_source.attention.attention.sink}};
      full.ffn = ffn;
    }
    for (auto& reuse : result.reuse) {
      reuse.attention.hc = reuse_source.hc;
      reuse.attention.norm_weight = reuse_source.norm_weight;
      reuse.attention.attention = {reuse_source.attention.projection,
                                   reuse_source.attention.output_projection,
                                   reuse_source.attention.sink};
      reuse.ffn = ffn;
    }
    result.engram1 = engram();
    result.engram14 = result.engram1;
    return result;
  }

 private:
  std::span<const std::uint8_t> bytes(std::size_t count) const {
    if (count > kMappingBytes) {
      throw std::logic_error("encoder group fixture span exceeds mapping");
    }
    return {base_, count};
  }

  std::span<const std::uint16_t> halves(std::size_t count) const {
    if (count > kMappingBytes / 2) {
      throw std::logic_error("encoder group fixture span exceeds mapping");
    }
    return {reinterpret_cast<const std::uint16_t*>(base_), count};
  }

  quant::Fp8Matrix fp8(std::size_t rows, std::size_t cols) const {
    return {rows, cols, bytes(rows * cols),
            bytes((rows / 32) * (cols / 32))};
  }

  attn::CompressorParams compressor() const {
    return {halves(attn::kCompressorHeadDim * attn::kCompressorDim),
            halves(attn::kCompressorHeadDim * attn::kCompressorDim),
            halves(attn::kCompressorHeadDim)};
  }

  attn::CompressedKvParams compressed_kv() const {
    return {halves(attn::kCompressedKvHeadDim *
                   attn::kCompressedKvIndexHeadDim),
            halves(attn::kCompressedKvIndexHeadDim)};
  }

  block::EncoderEngramWeights engram() const {
    block::EncoderEngramWeights result{};
    result.wkv = fp8((kH + 1) * kDim, kEngramRows);
    result.q_weight_bf16 = halves(kH * kDim);
    result.k_weight_bf16 = halves(kH * kDim);
    return result;
  }

  decoder_group_consumer_test::ZeroWeights decoder_;
  std::uint8_t* base_ = nullptr;
};

}  // namespace encoder_group_consumer_test
