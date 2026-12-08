#include "model_detail.h"

#include "safetensors.h"
#include "../platform/cpu_thread_pool.h"

#include "df/quant/dequant.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

// P0080 fixed-model binding. Names, dtypes, shapes and byte ranges are checked
// once against the checkpoint index; descriptors borrow the checkpoint mapping
// except wo_a, which owns its FP8-to-BF16 conversion. Sessions may borrow the
// views until the artifact is destroyed.
namespace df::artifact {

namespace {

namespace block = df::block;
namespace attn = df::attn;
namespace core = df::core;
namespace quant = df::quant;

constexpr std::size_t kH = core::kMhcCopies;
constexpr std::size_t kMix = core::kMhcMixCount;
constexpr std::size_t kEncoderLayers = block::kEncoderGroupLayers;
constexpr std::size_t kDecoderLayers = block::kDecoderGroupLayers;
constexpr std::size_t kFirstDecoderLayer = kEncoderLayers;
constexpr std::size_t kEngramColumns = 256;
constexpr std::size_t kEngramScaleColumns = kEngramColumns / 32;

[[noreturn]] void fail(std::string_view name, const char* message) {
  throw std::invalid_argument("model checkpoint " + std::string(name) + ": " + message);
}

void require_shape(const detail::Tensor& tensor, std::string_view name,
                   std::initializer_list<std::size_t> shape) {
  if (tensor.shape.size() != shape.size() ||
      !std::equal(shape.begin(), shape.end(), tensor.shape.begin())) {
    fail(name, "unexpected shape");
  }
}

const detail::Tensor& bind(detail::Checkpoint& checkpoint,
                           std::string_view name, std::string_view dtype,
                           std::initializer_list<std::size_t> shape) {
  const detail::Tensor& tensor = checkpoint.tensor(name);
  if (std::string_view(tensor.dtype) != dtype) fail(name, "unexpected dtype");
  require_shape(tensor, name, shape);
  return tensor;
}

std::span<const std::uint16_t> as_bf16(const detail::Tensor& tensor) {
  assert(tensor.bytes.size() % 2 == 0);
  return {reinterpret_cast<const std::uint16_t*>(tensor.bytes.data()),
          tensor.bytes.size() / 2};
}

std::span<const std::uint32_t> as_f32(const detail::Tensor& tensor) {
  assert(tensor.bytes.size() % 4 == 0);
  return {reinterpret_cast<const std::uint32_t*>(tensor.bytes.data()),
          tensor.bytes.size() / 4};
}

std::string layer_prefix(std::size_t layer) {
  return "layers." + std::to_string(layer) + ".";
}

// Common ratio-1/ratio-2 attention extents. Indexer widths stay zero for Reuse
// layers, which carry no indexer material.
struct Dims {
  std::size_t d, q_rank, heads, head_dim, groups, o_rank, index_heads,
      index_head_dim;
};

Dims make_dims(const attn::detail::SwaAttentionShape& shape) {
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
          shape.o_rank, 0, 0};
}

Dims make_dims(const attn::detail::ReuseCompressedAttentionShape& shape) {
  return {shape.d, shape.q_rank, shape.heads, shape.head_dim, shape.groups,
          shape.o_rank, 0, 0};
}

Dims make_dims(const attn::detail::CompressedAttentionShape& shape) {
  return {shape.d,          shape.q_rank,    shape.heads, shape.head_dim,
          shape.groups,     shape.o_rank,    shape.index_heads,
          shape.index_head_dim};
}

Dims make_dims(const attn::detail::Ratio1AttentionShape& shape) {
  return {shape.d,          shape.q_rank,    shape.heads, shape.head_dim,
          shape.groups,     shape.o_rank,    shape.index_heads,
          shape.index_head_dim};
}

constexpr std::size_t kWoAChunkRows = 32;

struct PendingWoA {
  quant::Fp8Matrix matrix;
  std::span<std::uint16_t> out;
};

bool artifact_load_parallel_enabled() noexcept {
  const char* enabled = std::getenv("DF_ARTIFACT_LOAD_PARALLEL");
  return enabled != nullptr && std::strcmp(enabled, "1") == 0;
}

enum class PrefetchMode { off, sequential, willneed };

PrefetchMode artifact_prefetch_mode() noexcept {
  const char* value = std::getenv("DF_ARTIFACT_PREFETCH");
  if (value == nullptr) return PrefetchMode::off;
  if (std::strcmp(value, "sequential") == 0) return PrefetchMode::sequential;
  if (std::strcmp(value, "1") == 0 || std::strcmp(value, "willneed") == 0) {
    return PrefetchMode::willneed;
  }
  return PrefetchMode::off;
}

void apply_prefetch(const std::vector<std::span<const std::uint8_t>>& ranges,
                    PrefetchMode mode) noexcept {
  if (mode == PrefetchMode::off || ranges.empty()) return;
  const long raw_page = ::sysconf(_SC_PAGESIZE);
  const std::uintptr_t page =
      raw_page > 0 ? static_cast<std::uintptr_t>(raw_page) : 4096u;
  const std::uintptr_t mask = page - 1;
  struct Interval {
    std::uintptr_t begin;
    std::uintptr_t end;
  };
  std::vector<Interval> intervals;
  intervals.reserve(ranges.size());
  for (const auto span : ranges) {
    if (span.empty()) continue;
    const auto start = reinterpret_cast<std::uintptr_t>(span.data());
    const auto stop = start + span.size();
    const auto aligned_begin = start & ~mask;
    const auto aligned_end =
        stop > std::numeric_limits<std::uintptr_t>::max() - mask
            ? stop
            : ((stop + mask) & ~mask);
    if (aligned_end > aligned_begin) {
      intervals.push_back({aligned_begin, aligned_end});
    }
  }
  if (intervals.empty()) return;
  std::sort(intervals.begin(), intervals.end(),
            [](const Interval& a, const Interval& b) {
              return a.begin < b.begin || (a.begin == b.begin && a.end < b.end);
            });
  const int advice =
      mode == PrefetchMode::sequential ? MADV_SEQUENTIAL : MADV_WILLNEED;
  std::uintptr_t cur_begin = intervals[0].begin;
  std::uintptr_t cur_end = intervals[0].end;
  for (std::size_t i = 1; i < intervals.size(); ++i) {
    if (intervals[i].begin <= cur_end) {
      cur_end = std::max(cur_end, intervals[i].end);
    } else {
      (void)::madvise(reinterpret_cast<void*>(cur_begin), cur_end - cur_begin,
                      advice);
      cur_begin = intervals[i].begin;
      cur_end = intervals[i].end;
    }
  }
  (void)::madvise(reinterpret_cast<void*>(cur_begin), cur_end - cur_begin,
                  advice);
}

// Dequantizes collected wo_a matrices in 32-row scale-aligned chunks via the
// shared CPU thread pool so each chunk matches the serial FP8->BF16 output.
void dequantize_wo_a_parallel(std::span<const PendingWoA> items) {
  std::vector<std::size_t> chunk_offsets;
  chunk_offsets.reserve(items.size() + 1);
  std::size_t total_chunks = 0;
  for (const PendingWoA& item : items) {
    chunk_offsets.push_back(total_chunks);
    assert(item.matrix.n % kWoAChunkRows == 0);
    assert(item.matrix.k % kWoAChunkRows == 0);
    total_chunks += item.matrix.n / kWoAChunkRows;
  }
  chunk_offsets.push_back(total_chunks);
  if (total_chunks == 0) {
    return;
  }

  df::platform::parallel_for_domain(
      "DF_ARTIFACT_LOAD_PARALLEL", total_chunks, 1,
      [&](df::platform::ParallelRange range) {
        if (range.begin >= range.end) {
          return;
        }
        auto upper = std::upper_bound(chunk_offsets.begin() + 1,
                                      chunk_offsets.end(), range.begin);
        std::size_t item_index =
            static_cast<std::size_t>((upper - chunk_offsets.begin()) - 1);
        std::size_t row_block = range.begin - chunk_offsets[item_index];
        for (std::size_t chunk = range.begin; chunk < range.end; ++chunk) {
          while (chunk >= chunk_offsets[item_index + 1]) {
            ++item_index;
            row_block = 0;
          }
          const PendingWoA& item = items[item_index];
          const std::size_t k = item.matrix.k;
          const std::size_t chunk_elems = kWoAChunkRows * k;
          const std::size_t scale_cols = k / kWoAChunkRows;
          const std::array<std::size_t, 2> data_shape{kWoAChunkRows, k};
          const std::array<std::size_t, 2> scale_shape{1, scale_cols};
          quant::dequantize_fp8_weights(
              item.matrix.w_codes.subspan(row_block * chunk_elems, chunk_elems),
              data_shape,
              item.matrix.scale_b.subspan(row_block * scale_cols, scale_cols),
              scale_shape,
              item.out.subspan(row_block * chunk_elems, chunk_elems));
          ++row_block;
        }
      });
}

}  // namespace

struct ModelArtifact::Impl {
  detail::Checkpoint checkpoint;
  block::detail::ModelShape shape;

  // FP8 wo_a conversions outlive every descriptor; each inner buffer keeps its
  // address across container growth.
  std::vector<std::vector<std::uint16_t>> owned_bf16;
  std::array<std::vector<core::RoutedExpert>, kEncoderLayers + kDecoderLayers>
      expert_store;
  std::vector<PendingWoA>* pending_wo_a = nullptr;
  PrefetchMode prefetch_mode = PrefetchMode::off;
  std::vector<std::span<const std::uint8_t>> prefetch_ranges;

  block::EncoderGroupWeights encoder_weights{};
  block::DecoderGroupWeights decoder_weights{};
  std::span<const std::uint16_t> embedding_bf16, norm_bf16, head_bf16;
  std::array<attn::EngramTableSource, 2> sources{};

  Impl(const std::filesystem::path& path, block::detail::ModelShape dimensions);

  void build();

  quant::Fp8Matrix fp8(const std::string& base, std::size_t n, std::size_t k);
  quant::ExpertMatrix expert_matrix(const std::string& base, std::size_t n,
                                    std::size_t k);
  std::span<const std::uint16_t> convert_wo_a(const std::string& base,
                                              std::size_t n, std::size_t k);
  std::span<const std::uint16_t> bf16_tensor(
      const std::string& name, std::initializer_list<std::size_t> lengths);
  std::span<const std::uint32_t> f32_tensor(
      const std::string& name, std::initializer_list<std::size_t> lengths);
  core::HcParams hc(const std::string& prefix, std::size_t d);
  core::AttentionProjectionParams projection(const std::string& prefix,
                                             const Dims& dims);
  core::AttentionOutputProjectionParams output_projection(
      const std::string& prefix, const Dims& dims);
  core::FfnParams ffn(std::size_t layer, std::size_t d,
                      std::vector<core::RoutedExpert>& experts);
  block::EncoderEngramWeights engram_weights(std::size_t layer);
  block::SwaBlockParams swa_block(std::size_t layer);
  block::Ratio2BlockParams full_block(std::size_t layer);
  block::Ratio2ReuseBlockParams reuse_block(std::size_t layer);
  block::Ratio1BlockParams ratio1_full_block(std::size_t layer);
  block::ReindexBlockParams reindex_block(std::size_t layer);
  block::Ratio1ReuseBlockParams ratio1_reuse_block(std::size_t layer);
};

ModelArtifact::Impl::Impl(const std::filesystem::path& path,
                          block::detail::ModelShape dimensions)
    : checkpoint(path), shape(dimensions) {
  assert(shape.encoder.swa.d == shape.encoder.full.d);
  assert(shape.encoder.swa.d == shape.encoder.reuse.d);
  assert(shape.encoder.swa.d == shape.decoder.d);
  assert(shape.encoder.engram.d == shape.decoder.d);
  assert(shape.encoder.engram.c != 0 && shape.encoder.engram.j != 0);
  build();
}

void ModelArtifact::Impl::build() {
  std::vector<PendingWoA> deferred_wo_a;
  struct PendingGuard {
    std::vector<PendingWoA>*& slot;
    ~PendingGuard() noexcept { slot = nullptr; }
  } pending_guard{pending_wo_a};
  if (artifact_load_parallel_enabled() && df::platform::threadpool_enabled()) {
    owned_bf16.reserve(kEncoderLayers + kDecoderLayers);
    deferred_wo_a.reserve(kEncoderLayers + kDecoderLayers);
    pending_wo_a = &deferred_wo_a;
  }
  prefetch_mode = artifact_prefetch_mode();
  if (prefetch_mode != PrefetchMode::off) {
    prefetch_ranges.reserve(2048);
  }

  const std::size_t d = shape.decoder.d;
  embedding_bf16 =
      bf16_tensor("embed.weight", {shape.vocabulary, d});
  head_bf16 = bf16_tensor("head.weight", {shape.vocabulary, d});
  norm_bf16 = bf16_tensor("norm.weight", {d});

  std::size_t full_slot = 0, reuse_slot = 0;
  for (std::size_t layer = 0; layer < kEncoderLayers; ++layer) {
    if (layer < 2) {
      encoder_weights.swa[layer] = swa_block(layer);
    } else if (layer == 2 || layer == 8 || layer == 14) {
      encoder_weights.full[full_slot++] = full_block(layer);
    } else {
      encoder_weights.reuse[reuse_slot++] = reuse_block(layer);
    }
  }
  assert(full_slot == encoder_weights.full.size());
  assert(reuse_slot == encoder_weights.reuse.size());
  encoder_weights.engram1 = engram_weights(1);
  encoder_weights.engram14 = engram_weights(14);

  std::size_t reindex_slot = 0;
  reuse_slot = 0;
  for (std::size_t layer = kFirstDecoderLayer;
       layer < kFirstDecoderLayer + kDecoderLayers; ++layer) {
    if (layer == kFirstDecoderLayer) {
      decoder_weights.full = ratio1_full_block(layer);
    } else if (layer == 24 || layer == 28 || layer == 32 || layer == 36) {
      decoder_weights.reindex[reindex_slot++] = reindex_block(layer);
    } else {
      decoder_weights.reuse[reuse_slot++] = ratio1_reuse_block(layer);
    }
  }
  assert(reindex_slot == decoder_weights.reindex.size());
  assert(reuse_slot == decoder_weights.reuse.size());

  for (std::size_t index = 0; index < sources.size(); ++index) {
    const std::size_t layer = index == 0 ? 1 : 14;
    const std::size_t rows = index == 0
                                 ? attn::detail::kEngramLayer1TableRows
                                 : attn::detail::kEngramLayer14TableRows;
    const std::string base = layer_prefix(layer) + "engram.embed";
    const detail::Tensor& weight = bind(checkpoint, base + ".weight",
                                        "F8_E4M3",
                                        {rows, kEngramColumns});
    const detail::Tensor& scale = bind(checkpoint, base + ".scale", "F8_E8M0",
                                       {rows, kEngramScaleColumns});
    if (weight.path != scale.path) fail(base, "Engram codes and scales must share a shard");
    sources[index] = {weight.path, weight.offset, scale.offset};
  }

  apply_prefetch(prefetch_ranges, prefetch_mode);
  std::vector<std::span<const std::uint8_t>>().swap(prefetch_ranges);

  if (!deferred_wo_a.empty()) {
    dequantize_wo_a_parallel(deferred_wo_a);
  }
}

quant::Fp8Matrix ModelArtifact::Impl::fp8(const std::string& base,
                                          std::size_t n, std::size_t k) {
  assert(n % 32 == 0 && k % 32 == 0);
  const detail::Tensor& weight =
      bind(checkpoint, base + ".weight", "F8_E4M3", {n, k});
  const detail::Tensor& scale =
      bind(checkpoint, base + ".scale", "F8_E8M0", {n / 32, k / 32});
  if (prefetch_mode != PrefetchMode::off) {
    prefetch_ranges.push_back(weight.bytes);
    prefetch_ranges.push_back(scale.bytes);
  }
  return {n, k, weight.bytes, scale.bytes};
}

quant::ExpertMatrix ModelArtifact::Impl::expert_matrix(const std::string& base,
                                                       std::size_t n,
                                                       std::size_t k) {
  assert(n % 32 == 0 && k % 32 == 0 && k % 2 == 0);
  const detail::Tensor& weight =
      bind(checkpoint, base + ".weight", "I8", {n, k / 2});
  const detail::Tensor& scale =
      bind(checkpoint, base + ".scale", "F8_E8M0", {n, k / 32});
  if (prefetch_mode != PrefetchMode::off) {
    prefetch_ranges.push_back(scale.bytes);
  }
  return {n, k, weight.bytes, scale.bytes};
}

std::span<const std::uint16_t> ModelArtifact::Impl::convert_wo_a(
    const std::string& base, std::size_t n, std::size_t k) {
  const quant::Fp8Matrix matrix = fp8(base, n, k);
  std::vector<std::uint16_t> converted(n * k);
  if (pending_wo_a == nullptr) {
    const std::array<std::size_t, 2> data_shape{n, k};
    const std::array<std::size_t, 2> scale_shape{n / 32, k / 32};
    quant::dequantize_fp8_weights(matrix.w_codes, data_shape, matrix.scale_b,
                                  scale_shape, converted);
    owned_bf16.push_back(std::move(converted));
    return owned_bf16.back();
  }
  owned_bf16.push_back(std::move(converted));
  const std::span<std::uint16_t> out(owned_bf16.back());
  pending_wo_a->push_back({matrix, out});
  return out;
}

std::span<const std::uint16_t> ModelArtifact::Impl::bf16_tensor(
    const std::string& name, std::initializer_list<std::size_t> lengths) {
  const detail::Tensor& tensor = bind(checkpoint, name, "BF16", lengths);
  if (prefetch_mode != PrefetchMode::off) prefetch_ranges.push_back(tensor.bytes);
  return as_bf16(tensor);
}

std::span<const std::uint32_t> ModelArtifact::Impl::f32_tensor(
    const std::string& name, std::initializer_list<std::size_t> lengths) {
  const detail::Tensor& tensor = bind(checkpoint, name, "F32", lengths);
  if (prefetch_mode != PrefetchMode::off) prefetch_ranges.push_back(tensor.bytes);
  return as_f32(tensor);
}

core::HcParams ModelArtifact::Impl::hc(const std::string& prefix,
                                       std::size_t d) {
  return {d, f32_tensor(prefix + "_fn", {kMix, kH * d}),
          f32_tensor(prefix + "_scale", {3}),
          f32_tensor(prefix + "_base", {kMix})};
}

core::AttentionProjectionParams ModelArtifact::Impl::projection(
    const std::string& prefix, const Dims& dims) {
  const std::size_t q = dims.heads * dims.head_dim;
  return {fp8(prefix + "wq_a", dims.q_rank, dims.d),
          fp8(prefix + "wq_b", q, dims.q_rank),
          fp8(prefix + "wkv", dims.head_dim, dims.d),
          bf16_tensor(prefix + "q_norm.weight", {dims.q_rank}),
          bf16_tensor(prefix + "kv_norm.weight", {dims.head_dim})};
}

core::AttentionOutputProjectionParams ModelArtifact::Impl::output_projection(
    const std::string& prefix, const Dims& dims) {
  const std::size_t q = dims.heads * dims.head_dim;
  const std::size_t middle = dims.groups * dims.o_rank;
  return {{dims.groups, dims.o_rank, q / dims.groups,
           convert_wo_a(prefix + "wo_a", middle, q / dims.groups)},
          fp8(prefix + "wo_b", dims.d, middle)};
}

core::FfnParams ModelArtifact::Impl::ffn(
    std::size_t layer, std::size_t d,
    std::vector<core::RoutedExpert>& experts) {
  const std::string p = layer_prefix(layer) + "ffn.";
  const std::size_t fi = shape.encoder.intermediate;
  const std::size_t fe = shape.encoder.experts;
  experts.resize(fe);
  for (std::size_t expert = 0; expert < fe; ++expert) {
    const std::string base =
        p + "experts." + std::to_string(expert) + ".";
    experts[expert].w1 = expert_matrix(base + "w1", fi, d);
    experts[expert].w2 = expert_matrix(base + "w2", d, fi);
    experts[expert].w3 = expert_matrix(base + "w3", fi, d);
  }
  return {hc(layer_prefix(layer) + "hc_ffn", d),
          bf16_tensor(layer_prefix(layer) + "ffn_norm.weight", {d}),
          core::GateMatrix{fe, d, bf16_tensor(p + "gate.weight", {fe, d})},
          f32_tensor(p + "gate.bias", {fe}),
          experts,
          fp8(p + "shared_experts.w1", fi, d),
          fp8(p + "shared_experts.w2", d, fi),
          fp8(p + "shared_experts.w3", fi, d),
          false,
          std::optional<std::span<const std::uint32_t>>(
              f32_tensor(p + "gate.bias_vl", {fe}))};
}

block::EncoderEngramWeights ModelArtifact::Impl::engram_weights(
    std::size_t layer) {
  const auto& engram = shape.encoder.engram;
  const std::string p = layer_prefix(layer) + "engram.";
  return {fp8(p + "wkv", (kH + 1) * engram.d, engram.c * engram.j),
          bf16_tensor(p + "q_weight", {kH, engram.d}),
          bf16_tensor(p + "k_weight", {kH, engram.d})};
}

block::SwaBlockParams ModelArtifact::Impl::swa_block(std::size_t layer) {
  const Dims dims = make_dims(shape.encoder.swa);
  const std::string p = layer_prefix(layer) + "attn.";
  const attn::SwaAttentionParams attention{
      projection(p, dims), output_projection(p, dims),
      f32_tensor(p + "attn_sink", {dims.heads})};
  return {{hc(layer_prefix(layer) + "hc_attn", dims.d),
           bf16_tensor(layer_prefix(layer) + "attn_norm.weight", {dims.d}),
           attention},
          ffn(layer, dims.d, expert_store[layer])};
}

block::Ratio2BlockParams ModelArtifact::Impl::full_block(std::size_t layer) {
  const Dims dims = make_dims(shape.encoder.full);
  const std::string p = layer_prefix(layer) + "attn.";
  const attn::CompressorParams compressor{
      bf16_tensor(p + "compressor.wkv.weight", {dims.head_dim, dims.d}),
      bf16_tensor(p + "compressor.wgate.weight", {dims.head_dim, dims.d}),
      bf16_tensor(p + "compressor.norm.weight", {dims.head_dim})};
  const attn::CompressedKvParams compressed_kv{
      bf16_tensor(p + "indexer.wk.weight",
                  {dims.index_head_dim, dims.head_dim}),
      bf16_tensor(p + "indexer.k_norm.weight", {dims.index_head_dim})};
  const attn::FullIndexerParams indexer{
      fp8(p + "indexer.wq_b", dims.index_heads * dims.index_head_dim,
          dims.q_rank),
      bf16_tensor(p + "indexer.weights_proj.weight",
                  {dims.index_heads, dims.d})};
  const attn::CompressedAttentionRuntimeParams runtime{
      compressor, compressed_kv,
      attn::CompressedAttentionParams{
          projection(p, dims), indexer, output_projection(p, dims),
          f32_tensor(p + "attn_sink", {dims.heads})}};
  return {{hc(layer_prefix(layer) + "hc_attn", dims.d),
           bf16_tensor(layer_prefix(layer) + "attn_norm.weight", {dims.d}),
           runtime},
          ffn(layer, dims.d, expert_store[layer])};
}

block::Ratio2ReuseBlockParams ModelArtifact::Impl::reuse_block(
    std::size_t layer) {
  const Dims dims = make_dims(shape.encoder.reuse);
  const std::string p = layer_prefix(layer) + "attn.";
  const attn::ReuseCompressedAttentionParams attention{
      projection(p, dims), output_projection(p, dims),
      f32_tensor(p + "attn_sink", {dims.heads})};
  return {{hc(layer_prefix(layer) + "hc_attn", dims.d),
           bf16_tensor(layer_prefix(layer) + "attn_norm.weight", {dims.d}),
           attention},
          ffn(layer, dims.d, expert_store[layer])};
}

block::Ratio1BlockParams ModelArtifact::Impl::ratio1_full_block(
    std::size_t layer) {
  const Dims dims = make_dims(shape.decoder);
  const std::string p = layer_prefix(layer) + "attn.";
  const attn::Ratio1KvParams kv{
      bf16_tensor(p + "compressor.wkv.weight", {dims.head_dim, dims.d}),
      bf16_tensor(p + "compressor.norm.weight", {dims.head_dim}),
      bf16_tensor(p + "indexer.wk.weight",
                  {dims.index_head_dim, dims.head_dim}),
      bf16_tensor(p + "indexer.k_norm.weight", {dims.index_head_dim})};
  const attn::FullIndexerParams indexer{
      fp8(p + "indexer.wq_b", dims.index_heads * dims.index_head_dim,
          dims.q_rank),
      bf16_tensor(p + "indexer.weights_proj.weight",
                  {dims.index_heads, dims.d})};
  const attn::Ratio1AttentionParams attention{
      projection(p, dims), indexer, output_projection(p, dims),
      f32_tensor(p + "attn_sink", {dims.heads})};
  return {{hc(layer_prefix(layer) + "hc_attn", dims.d),
           bf16_tensor(layer_prefix(layer) + "attn_norm.weight", {dims.d}),
           attn::Ratio1AttentionRuntimeParams{kv, attention}},
          ffn(layer, dims.d, expert_store[layer])};
}

block::ReindexBlockParams ModelArtifact::Impl::reindex_block(
    std::size_t layer) {
  const Dims dims = make_dims(shape.decoder);
  const std::string p = layer_prefix(layer) + "attn.";
  const attn::FullIndexerParams indexer{
      fp8(p + "indexer.wq_b", dims.index_heads * dims.index_head_dim,
          dims.q_rank),
      bf16_tensor(p + "indexer.weights_proj.weight",
                  {dims.index_heads, dims.d})};
  const attn::ReindexAttentionParams attention{
      projection(p, dims), indexer, output_projection(p, dims),
      f32_tensor(p + "attn_sink", {dims.heads})};
  return {{hc(layer_prefix(layer) + "hc_attn", dims.d),
           bf16_tensor(layer_prefix(layer) + "attn_norm.weight", {dims.d}),
           attention},
          ffn(layer, dims.d, expert_store[layer])};
}

block::Ratio1ReuseBlockParams ModelArtifact::Impl::ratio1_reuse_block(
    std::size_t layer) {
  const Dims dims = make_dims(shape.decoder);
  const std::string p = layer_prefix(layer) + "attn.";
  const attn::Ratio1ReuseAttentionParams attention{
      projection(p, dims), output_projection(p, dims),
      f32_tensor(p + "attn_sink", {dims.heads})};
  return {{hc(layer_prefix(layer) + "hc_attn", dims.d),
           bf16_tensor(layer_prefix(layer) + "attn_norm.weight", {dims.d}),
           attention},
          ffn(layer, dims.d, expert_store[layer])};
}

ModelArtifact::ModelArtifact(const std::filesystem::path& checkpoint)
    : impl_(std::make_unique<Impl>(checkpoint, block::detail::kModelShape)) {}

ModelArtifact::ModelArtifact(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

ModelArtifact::~ModelArtifact() = default;

block::ModelWeights ModelArtifact::weights() const noexcept {
  return {impl_->encoder_weights, impl_->decoder_weights,
          impl_->embedding_bf16, impl_->norm_bf16, impl_->head_bf16};
}

std::array<attn::EngramTableSource, 2> ModelArtifact::engram_sources() const {
  return impl_->sources;
}

namespace detail {

std::unique_ptr<ModelArtifact> ModelArtifactAccess::create(
    const std::filesystem::path& checkpoint, block::detail::ModelShape shape) {
  auto impl = std::make_unique<ModelArtifact::Impl>(checkpoint, shape);
  return std::unique_ptr<ModelArtifact>(new ModelArtifact(std::move(impl)));
}

}  // namespace detail

}  // namespace df::artifact
