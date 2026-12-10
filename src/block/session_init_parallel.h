#pragma once

#include "df/attn/compressed_attention.h"
#include "df/attn/engram.h"
#include "df/attn/swa_attention.h"
#include "df/block/encoder_group.h"
#include "df/core/ffn.h"
#include "df/core/mhc.h"
#include "df/core/rope.h"
#include "df/quant/weights.h"

#include "../attn/compressed_attention_detail.h"
#include "../attn/engram_detail.h"
#include "../attn/swa_attention_detail.h"
#include "../platform/cpu_thread_pool.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

// Two-phase parallel weight validation for EncoderGroupSession and
// DecoderGroupSession: serial metadata/shape preflight followed by chunked
// read-only payload scanning on df_platform.
namespace df::block::detail {

enum class WeightKind : std::uint8_t { bf16, fp32, fp8_code, e8m0_scale };

struct ScanChunk {
  WeightKind kind;
  const void* ptr;
  std::size_t count;
  const char* message;
};

inline bool session_init_parallel_enabled() noexcept {
  const char* enabled = std::getenv("DF_SESSION_INIT_PARALLEL");
  return enabled != nullptr && std::strcmp(enabled, "1") == 0 &&
         df::platform::threadpool_enabled();
}

inline void require_meta(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(message);
}

inline std::size_t checked_mul(std::size_t left, std::size_t right,
                               const char* message) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
    throw std::invalid_argument(message);
  }
  return left * right;
}

template <class T>
inline void check_nonnull(std::span<T> span, const char* message) {
  require_meta(span.empty() || span.data() != nullptr, message);
}

inline void append_chunks(std::vector<ScanChunk>& chunks, WeightKind kind,
                          const void* data, std::size_t count,
                          std::size_t elem_bytes, const char* message) {
  if (count == 0) return;
  constexpr std::size_t kChunkBytes = 256u * 1024u;
  const std::size_t max_elems = kChunkBytes / elem_bytes;
  const auto* base = static_cast<const std::uint8_t*>(data);
  for (std::size_t offset = 0; offset < count; offset += max_elems) {
    const std::size_t slice = std::min(max_elems, count - offset);
    chunks.push_back(
        {kind, base + offset * elem_bytes, slice, message});
  }
}

inline void append_bf16(std::vector<ScanChunk>& chunks,
                        std::span<const std::uint16_t> span,
                        const char* message) {
  check_nonnull(span, message);
  append_chunks(chunks, WeightKind::bf16, span.data(), span.size(),
                sizeof(std::uint16_t), message);
}

inline void append_fp32(std::vector<ScanChunk>& chunks,
                        std::span<const std::uint32_t> span,
                        const char* message) {
  check_nonnull(span, message);
  append_chunks(chunks, WeightKind::fp32, span.data(), span.size(),
                sizeof(std::uint32_t), message);
}

inline void append_fp8(std::vector<ScanChunk>& chunks,
                       std::span<const std::uint8_t> span,
                       const char* message) {
  check_nonnull(span, message);
  append_chunks(chunks, WeightKind::fp8_code, span.data(), span.size(), 1,
                message);
}

inline void append_scale(std::vector<ScanChunk>& chunks,
                         std::span<const std::uint8_t> span,
                         const char* message) {
  check_nonnull(span, message);
  append_chunks(chunks, WeightKind::e8m0_scale, span.data(), span.size(), 1,
                message);
}

inline void collect_fp8_matrix(std::vector<ScanChunk>& chunks,
                               const df::quant::Fp8Matrix& matrix,
                               std::size_t expected_n, std::size_t expected_k,
                               const char* shape_msg) {
  require_meta(matrix.n == expected_n && matrix.k == expected_k, shape_msg);
  require_meta(matrix.n != 0 && matrix.k != 0 && matrix.n % 32 == 0 &&
                   matrix.k % 32 == 0,
               shape_msg);
  const std::size_t weight_bytes = checked_mul(matrix.n, matrix.k, shape_msg);
  const std::size_t scale_bytes =
      checked_mul(matrix.n / 32, matrix.k / 32, shape_msg);
  require_meta(matrix.w_codes.size() == weight_bytes &&
                   matrix.scale_b.size() == scale_bytes,
               shape_msg);
  append_fp8(chunks, matrix.w_codes, "NaN FP8 matrix weight codes are not accepted");
  append_scale(chunks, matrix.scale_b, "NaN FP8 matrix scale codes are not accepted");
}

inline void collect_hc(std::vector<ScanChunk>& chunks, const df::core::HcParams& hc,
                       std::span<const std::uint16_t> norm_weight,
                       std::size_t d) {
  const std::size_t length = checked_mul(df::core::kMhcCopies, d, "mHC count overflows");
  require_meta(hc.dim == d && norm_weight.size() == d,
               "block mHC dim or norm length must equal D");
  require_meta(hc.scale_bits.size() == 3 &&
                   hc.base_bits.size() == df::core::kMhcMixCount &&
                   hc.fn_bits.size() ==
                       checked_mul(df::core::kMhcMixCount, length, "mHC count overflows"),
               "block mHC shapes are invalid");
  append_fp32(chunks, hc.fn_bits, "block mHC projection is nonfinite");
  append_fp32(chunks, hc.scale_bits, "block mHC scale is nonfinite");
  append_fp32(chunks, hc.base_bits, "block mHC base is nonfinite");
  append_bf16(chunks, norm_weight, "block norm weight is nonfinite");
}

inline void collect_attention_core(
    std::vector<ScanChunk>& chunks,
    const df::core::AttentionProjectionParams& proj,
    const df::core::AttentionOutputProjectionParams& out_proj,
    std::span<const std::uint32_t> sink, std::size_t d, std::size_t q_rank,
    std::size_t heads, std::size_t head_dim, std::size_t groups,
    std::size_t o_rank) {
  require_meta(heads != 0 && heads <= df::attn::kAttentionHeads &&
                   head_dim >= df::core::kRopeDim &&
                   (head_dim == 64 || head_dim == 96 || head_dim == 512),
               "attention shape is outside certified domain");
  const std::size_t q_count = checked_mul(heads, head_dim, "attention count overflows");
  require_meta(groups != 0 && q_count % groups == 0,
               "attention groups must divide width");
  const std::size_t group_k = q_count / groups;
  const std::size_t middle = checked_mul(groups, o_rank, "attention count overflows");
  require_meta(proj.q_norm_weight.size() == q_rank &&
                   proj.kv_norm_weight.size() == head_dim,
               "attention norm lengths do not match shape");
  append_bf16(chunks, proj.q_norm_weight, "attention q norm is nonfinite");
  append_bf16(chunks, proj.kv_norm_weight, "attention kv norm is nonfinite");
  collect_fp8_matrix(chunks, proj.wq_a, q_rank, d,
                     "attention wq_a does not match shape");
  collect_fp8_matrix(chunks, proj.wq_b, q_count, q_rank,
                     "attention wq_b does not match shape");
  collect_fp8_matrix(chunks, proj.wkv, head_dim, d,
                     "attention wkv does not match shape");
  require_meta(out_proj.wo_a.g == groups && out_proj.wo_a.n == o_rank &&
                   out_proj.wo_a.k == group_k &&
                   out_proj.wo_a.weight_bf16.size() ==
                       checked_mul(middle, group_k, "attention count overflows"),
               "attention wo_a does not match shape");
  append_bf16(chunks, out_proj.wo_a.weight_bf16, "attention wo_a is nonfinite");
  collect_fp8_matrix(chunks, out_proj.wo_b, d, middle,
                     "attention wo_b does not match shape");
  require_meta(sink.size() == heads, "attention sink length must equal heads");
  append_fp32(chunks, sink, "attention sink is nonfinite");
}

inline void collect_indexer(std::vector<ScanChunk>& chunks,
                            const df::attn::FullIndexerParams& indexer,
                            std::size_t d, std::size_t q_rank,
                            std::size_t index_heads,
                            std::size_t index_head_dim) {
  require_meta(index_heads != 0 && index_head_dim >= df::core::kRopeDim &&
                   index_head_dim <= 128 && index_head_dim % 32 == 0,
               "indexer shape is invalid");
  const std::size_t index_width =
      checked_mul(index_heads, index_head_dim, "indexer count overflows");
  const std::size_t weight_count =
      checked_mul(index_heads, d, "indexer count overflows");
  require_meta(indexer.weights_proj_bf16.size() == weight_count,
               "indexer weights_proj length does not match shape");
  collect_fp8_matrix(chunks, indexer.wq_b, index_width, q_rank,
                     "indexer wq_b does not match shape");
  append_bf16(chunks, indexer.weights_proj_bf16,
              "indexer weights_proj is nonfinite");
}

inline void collect_ffn(std::vector<ScanChunk>& chunks,
                        const df::core::FfnParams& ffn, std::size_t d,
                        std::size_t intermediate, std::size_t expert_count) {
  require_meta(d != 0 && d <= (std::size_t{1} << 24) / df::core::kMhcCopies &&
                   d % 32 == 0 && intermediate != 0 && intermediate % 32 == 0,
               "FFN shape is invalid");
  require_meta(!ffn.image_token && expert_count >= df::core::kRouterTopK &&
                   ffn.experts.size() == expert_count &&
                   ffn.experts.data() != nullptr,
               "FFN expert table does not match shape");
  collect_hc(chunks, ffn.hc, ffn.norm_weight, d);
  require_meta(ffn.gate.n == expert_count && ffn.gate.k == d &&
                   ffn.gate.weight_bf16.size() ==
                       checked_mul(expert_count, d, "gate count overflows"),
               "FFN gate does not match shape");
  require_meta(ffn.bias.size() == expert_count &&
                   (!ffn.bias_vl.has_value() || ffn.bias_vl->size() == expert_count),
               "FFN router bias length does not match expert count");
  append_bf16(chunks, ffn.gate.weight_bf16, "FFN gate weight is nonfinite");
  append_fp32(chunks, ffn.bias, "FFN gate bias is nonfinite");
  if (ffn.bias_vl.has_value()) {
    append_fp32(chunks, *ffn.bias_vl, "FFN gate bias_vl is nonfinite");
  }

  auto check_expert_mat = [](const df::quant::ExpertMatrix& mat, std::size_t n,
                             std::size_t k) {
    require_meta(mat.n == n && mat.k == k && mat.n % 32 == 0 && mat.k % 32 == 0,
                 "FFN routed expert matrix shape mismatch");
    require_meta(mat.w_packed.size() == n * (k / 2) &&
                     mat.scale_b.size() == n * (k / 32),
                 "FFN routed expert matrix payload length mismatch");
    check_nonnull(mat.w_packed, "FFN routed expert w_packed is null");
  };
  for (const auto& expert : ffn.experts) {
    check_expert_mat(expert.w1, intermediate, d);
    check_expert_mat(expert.w2, d, intermediate);
    check_expert_mat(expert.w3, intermediate, d);
    append_scale(chunks, expert.w1.scale_b,
                 "NaN expert weight scale codes are not accepted");
    append_scale(chunks, expert.w2.scale_b,
                 "NaN expert weight scale codes are not accepted");
    append_scale(chunks, expert.w3.scale_b,
                 "NaN expert weight scale codes are not accepted");
  }

  auto collect_shared = [&](const df::quant::SharedExpertMatrix& mat,
                            std::size_t n, std::size_t k) {
    require_meta(mat.n == n && mat.k == k && mat.n % 32 == 0 && mat.k % 32 == 0,
                 "FFN shared expert matrix shape mismatch");
    require_meta(mat.w_codes.size() == n * k &&
                     mat.scale_b.size() == (n / 32) * (k / 32),
                 "FFN shared expert matrix payload length mismatch");
    append_fp8(chunks, mat.w_codes,
               "NaN shared expert FP8 weight codes are not accepted");
    append_scale(chunks, mat.scale_b,
                 "NaN shared expert weight scale codes are not accepted");
  };
  collect_shared(ffn.shared_w1, intermediate, d);
  collect_shared(ffn.shared_w2, d, intermediate);
  collect_shared(ffn.shared_w3, intermediate, d);
}

inline void collect_engram(std::vector<ScanChunk>& chunks,
                           const df::block::EncoderEngramWeights& weights,
                           const df::attn::detail::EngramShape& shape) {
  require_meta(shape.d != 0 && shape.c != 0 && shape.j != 0 &&
                   shape.d % 32 == 0 && shape.j % 32 == 0 &&
                   shape.d <= (std::size_t{1} << 24),
               "Engram shape is invalid");
  const std::size_t hidden = df::core::kMhcCopies * shape.d;
  const std::size_t key_len = checked_mul(shape.c, shape.j, "Engram C*J overflows");
  collect_fp8_matrix(chunks, weights.wkv, hidden + shape.d, key_len,
                     "Engram wkv does not match shape");
  require_meta(weights.q_weight_bf16.size() == hidden &&
                   weights.k_weight_bf16.size() == hidden,
               "Engram gate weights must have length H*D");
  append_bf16(chunks, weights.q_weight_bf16, "Engram q weight is nonfinite");
  append_bf16(chunks, weights.k_weight_bf16, "Engram k weight is nonfinite");
}

inline void scan_chunk(const ScanChunk& task) {
  switch (task.kind) {
    case WeightKind::bf16: {
      const auto* values = static_cast<const std::uint16_t*>(task.ptr);
      for (std::size_t i = 0; i < task.count; ++i) {
        if ((values[i] & 0x7F80u) == 0x7F80u) {
          throw std::invalid_argument(task.message);
        }
      }
      return;
    }
    case WeightKind::fp32: {
      const auto* values = static_cast<const std::uint32_t*>(task.ptr);
      for (std::size_t i = 0; i < task.count; ++i) {
        if ((values[i] & 0x7FFFFFFFu) >= 0x7F800000u) {
          throw std::invalid_argument(task.message);
        }
      }
      return;
    }
    case WeightKind::fp8_code: {
      const auto* values = static_cast<const std::uint8_t*>(task.ptr);
      for (std::size_t i = 0; i < task.count; ++i) {
        if ((values[i] & 0x7Fu) == 0x7Fu) {
          throw std::invalid_argument(task.message);
        }
      }
      return;
    }
    case WeightKind::e8m0_scale: {
      const auto* values = static_cast<const std::uint8_t*>(task.ptr);
      for (std::size_t i = 0; i < task.count; ++i) {
        if (values[i] == 0xFFu) {
          throw std::invalid_argument(task.message);
        }
      }
      return;
    }
  }
}

inline void parallel_scan_chunks(std::span<const ScanChunk> chunks) {
  df::platform::parallel_for_domain(
      "DF_SESSION_INIT_PARALLEL", chunks.size(), 1,
      [&](df::platform::ParallelRange range) {
        for (std::size_t i = range.begin; i < range.end; ++i) {
          scan_chunk(chunks[i]);
        }
      });
}

}  // namespace df::block::detail
