#include "df/block/encoder_group.h"

#include "../attn/engram_detail.h"
#include "../attn/swa_sublayer_detail.h"
#include "../core/ffn_detail.h"
#include "../profile.h"
#include "../trace.h"
#include "encoder_group_detail.h"
#include "encoder_group_storage.h"
#include "encoder_weight_borrows.h"
#include "ffn_storage.h"
#include "ratio2_block_detail.h"
#include "session_init_parallel.h"
#include "swa_block_detail.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

// Fixed layer.0..19 encoder. Layers commit independently in order; a failed
// evaluation invalidates the session instead of rolling back successful layers.
namespace df::block {
namespace {

using Shape = detail::EncoderGroupShape;
using EngramShape = df::attn::detail::EngramShape;
using EngramTable = df::attn::detail::EngramTableIdentity;
constexpr std::size_t kCopies = df::core::kMhcCopies;
constexpr std::size_t kSwaLayers = 2;
constexpr std::size_t kFullLayers = 3;
constexpr std::size_t kReuseLayers = 15;

bool is_full(std::size_t layer) {
  return layer == 2 || layer == 8 || layer == 14;
}

std::size_t full_index(std::size_t layer) {
  assert(is_full(layer));
  return layer == 2 ? 0 : (layer == 8 ? 1 : 2);
}

std::size_t reuse_index(std::size_t layer) {
  assert(layer >= 2 && !is_full(layer));
  if (layer < 8) return layer - 3;
  if (layer < 14) return layer - 4;
  return layer - 5;
}

std::size_t group_full_index(std::size_t layer) {
  assert(layer >= 2 && !is_full(layer));
  if (layer < 8) return 0;
  if (layer < 14) return 1;
  return 2;
}

std::uint32_t checked_capacity(std::uint32_t capacity) {
  if (capacity == 0 || capacity > df::core::kRopeContext) {
    throw std::invalid_argument("encoder group capacity is outside the context");
  }
  return capacity;
}

bool finite_bf16(std::uint16_t bits) noexcept {
  return (bits & 0x7F80u) != 0x7F80u;
}

bool finite_fp32(std::uint32_t bits) noexcept {
  return (bits & 0x7FFFFFFFu) < 0x7F800000u;
}

template <class T>
void require_finite(std::span<const T> values, const char* message);

template <>
void require_finite(std::span<const std::uint16_t> values,
                    const char* message) {
  for (const std::uint16_t value : values) {
    if (!finite_bf16(value)) throw std::invalid_argument(message);
  }
}

template <>
void require_finite(std::span<const std::uint32_t> values,
                    const char* message) {
  for (const std::uint32_t value : values) {
    if (!finite_fp32(value)) throw std::invalid_argument(message);
  }
}

EngramShape engram_shape(const EngramShape& shape, EngramTable table) {
  return {shape.d, shape.c, shape.j, table};
}

void validate_step_engram(const df::attn::EngramRows& rows,
                          const EngramShape& shape, EngramTable table) {
  df::attn::detail::validate_engram_rows(rows, engram_shape(shape, table));
}

void validate_shape([[maybe_unused]] const Shape& shape) {
  assert(shape.swa.d == shape.full.d && shape.full.d == shape.reuse.d &&
         shape.reuse.d == shape.engram.d);
  assert(shape.swa.q_rank == shape.full.q_rank &&
         shape.full.q_rank == shape.reuse.q_rank);
  assert(shape.full.heads == shape.reuse.heads &&
         shape.full.head_dim == shape.reuse.head_dim &&
         shape.full.groups == shape.reuse.groups &&
         shape.full.o_rank == shape.reuse.o_rank);
  assert(shape.intermediate != 0 && shape.experts != 0);
}

void roll_window(std::span<std::uint16_t> window, std::size_t local_rows,
                 std::size_t window_rows, std::size_t head_dim,
                 std::span<const std::uint16_t> current_kv) {
  assert(local_rows <= window_rows && current_kv.size() >= head_dim);
  if (local_rows < window_rows) {
    std::copy_n(current_kv.begin(), head_dim,
                window.begin() + static_cast<std::ptrdiff_t>(local_rows * head_dim));
  } else {
    assert(window_rows > 0);
    std::memmove(window.data(), window.data() + head_dim,
                 (window_rows - 1) * head_dim * sizeof(std::uint16_t));
    std::copy_n(current_kv.begin(), head_dim,
                window.begin() +
                    static_cast<std::ptrdiff_t>((window_rows - 1) * head_dim));
  }
}

detail::Ratio2BlockShape ratio2_shape(const Shape& shape) {
  return {shape.full, shape.intermediate, shape.experts};
}

detail::Ratio2ReuseBlockShape ratio2_reuse_shape(const Shape& shape) {
  return {shape.reuse, shape.intermediate, shape.experts};
}

}  // namespace

struct EncoderGroupSession::Impl {
  enum class Layout { all, pair14 };

  Shape shape;
  std::size_t intermediate, experts;
  unsigned max_precision;
  std::uint32_t capacity, position = 0;
  bool usable = true;
  Layout layout;
  EncoderGroupWeights weights;
  std::array<std::vector<df::core::RoutedExpert>, kEncoderGroupLayers>
      expert_tables;
  detail::FfnStorage ffn;
  std::array<std::unique_ptr<detail::EncoderSwaStorage>, kSwaLayers> swa;
  std::array<std::unique_ptr<detail::EncoderEngramStorage>, 2> engram;
  std::array<std::unique_ptr<detail::EncoderFullStorage>, kFullLayers> full;
  std::array<std::unique_ptr<detail::EncoderReuseStorage>, kReuseLayers> reuse;
  std::array<std::array<std::uint32_t, kCopies>, kEncoderGroupLayers> next_pre_{};
  std::array<std::span<const std::int32_t>, kEncoderGroupLayers> layer_selected{};
  std::array<detail::EncoderGroupReuseBorrow, kReuseLayers> reuse_borrow{};

  Impl(EncoderGroupWeights bound, std::uint32_t limit, Shape dimensions,
       unsigned precision, Layout mode)
      : shape(dimensions), intermediate(dimensions.intermediate),
        experts(dimensions.experts), max_precision(precision),
        capacity(checked_capacity(limit)), layout(mode), weights(std::move(bound)),
        ffn(dimensions.experts, dimensions.swa.d, dimensions.intermediate) {
    validate_shape(shape);
    detail::validate_encoder_weight_borrows(weights, layout == Layout::pair14,
                                            experts);
    allocate_layers();
    bind_expert_tables();
    validate_binding();
  }

  std::span<const std::size_t> layers() const {
    static constexpr std::array<std::size_t, kEncoderGroupLayers> all{
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    static constexpr std::array<std::size_t, 2> pair{14, 15};
    return layout == Layout::all ? std::span<const std::size_t>(all)
                                  : std::span<const std::size_t>(pair);
  }

  df::core::FfnParams& ffn_params(std::size_t layer) {
    if (layer < 2) return weights.swa[layer].ffn;
    if (is_full(layer)) return weights.full[full_index(layer)].ffn;
    return weights.reuse[reuse_index(layer)].ffn;
  }

  void allocate_layers() {
    auto allocate_swa = [this](std::size_t layer) {
      swa[layer] = std::make_unique<detail::EncoderSwaStorage>(shape.swa, capacity);
    };
    auto allocate_full = [this](std::size_t layer) {
      full[full_index(layer)] =
          std::make_unique<detail::EncoderFullStorage>(shape.full, capacity);
    };
    auto allocate_reuse = [this](std::size_t layer) {
      reuse[reuse_index(layer)] =
          std::make_unique<detail::EncoderReuseStorage>(shape.reuse, capacity);
    };
    auto allocate_engram = [this](std::size_t slot, EngramTable table) {
      engram[slot] = std::make_unique<detail::EncoderEngramStorage>(
          engram_shape(shape.engram, table), shape.engram.d);
    };
    if (layout == Layout::all) {
      allocate_swa(0);
      allocate_swa(1);
      allocate_engram(0, EngramTable::layer1);
      allocate_engram(1, EngramTable::layer14);
      for (std::size_t layer = 2; layer < kEncoderGroupLayers; ++layer) {
        if (is_full(layer)) {
          allocate_full(layer);
        } else {
          allocate_reuse(layer);
        }
      }
    } else {
      allocate_engram(1, EngramTable::layer14);
      allocate_full(14);
      allocate_reuse(15);
    }
  }

  void bind_expert_tables() {
    for (const std::size_t layer : layers()) {
      auto& params = ffn_params(layer);
      if (params.image_token) {
        throw std::invalid_argument("encoder group only accepts text FFN");
      }
      expert_tables[layer].assign(params.experts.begin(), params.experts.end());
      params.experts = expert_tables[layer];
    }
  }

  void validate_swa_binding(std::size_t layer,
                            std::span<const std::uint16_t> residual,
                            std::span<const std::uint32_t> pre) {
    auto work = swa[layer]->view(ffn.view());
    const auto counts = detail::validate_swa_block_metadata(
        residual, pre, 0, {}, weights.swa[layer], work,
        swa[layer]->residual(), swa[layer]->current_kv(), nullptr,
        detail::SwaBlockShape{shape.swa, intermediate, experts},
        max_precision);
    detail::check_swa_block_capacity(work, counts);
    df::attn::detail::validate_swa_sublayer_contents(
        residual, pre, {}, weights.swa[layer].attention);
    df::core::detail::validate_ffn_parameter_contents(weights.swa[layer].ffn);
  }

  void validate_engram_binding(const EncoderEngramWeights& source,
                               EngramTable table) {
    const EngramShape current = engram_shape(shape.engram, table);
    const df::attn::EngramParams bound{
        df::attn::EngramRows{}, source.wkv, source.q_weight_bf16,
        source.k_weight_bf16};
    df::attn::detail::validate_engram_weights(bound, current);
  }

  void validate_binding() {
    if (detail::session_init_parallel_enabled()) {
      validate_binding_parallel();
      return;
    }
    const std::size_t length = kCopies * shape.swa.d;
    std::vector<std::uint16_t> residual(length, 0);
    std::vector<std::uint32_t> pre(kCopies, 0);
    for (const std::size_t layer : layers()) {
      if (layer < 2) {
        validate_swa_binding(layer, residual, pre);
      } else if (is_full(layer)) {
        const std::size_t index = full_index(layer);
        auto work = full[index]->view(ffn.view());
        auto out = full[index]->out();
        detail::validate_ratio2_block_binding(
            weights.full[index], work, out, ratio2_shape(shape), max_precision);
      } else {
        const std::size_t index = reuse_index(layer);
        auto work = reuse[index]->view(ffn.view());
        auto out = reuse[index]->out();
        detail::validate_ratio2_reuse_block_binding(
            weights.reuse[index], work, out, ratio2_reuse_shape(shape),
            max_precision);
      }
    }
    if (layout == Layout::all) {
      validate_engram_binding(weights.engram1, EngramTable::layer1);
      validate_engram_binding(weights.engram14, EngramTable::layer14);
    } else {
      validate_engram_binding(weights.engram14, EngramTable::layer14);
    }
  }

  void validate_binding_parallel() {
    detail::require_meta(max_precision != 0 && max_precision <= 12288,
                         "encoder group precision must be in [1, 12288]");
    std::vector<detail::ScanChunk> chunks;
    chunks.reserve(layers().size() * 1200);
    for (const std::size_t layer : layers()) {
      if (layer < 2) {
        const auto& p = weights.swa[layer];
        detail::collect_hc(chunks, p.attention.hc, p.attention.norm_weight,
                           shape.swa.d);
        detail::collect_attention_core(
            chunks, p.attention.attention.projection,
            p.attention.attention.output_projection,
            p.attention.attention.sink, shape.swa.d, shape.swa.q_rank,
            shape.swa.heads, shape.swa.head_dim, shape.swa.groups,
            shape.swa.o_rank);
        detail::collect_ffn(chunks, p.ffn, shape.swa.d, intermediate, experts);
      } else if (is_full(layer)) {
        const auto& p = weights.full[full_index(layer)];
        const auto& attn = p.attention.attention;
        detail::collect_hc(chunks, p.attention.hc, p.attention.norm_weight,
                           shape.full.d);
        detail::require_meta(
            attn.compressor.wkv_weight_bf16.size() ==
                    detail::checked_mul(shape.full.head_dim, shape.full.d,
                                        "compressor count overflows") &&
                attn.compressor.wgate_weight_bf16.size() ==
                    shape.full.head_dim * shape.full.d &&
                attn.compressor.norm_weight_bf16.size() == shape.full.head_dim,
            "encoder full compressor lengths do not match shape");
        detail::append_bf16(chunks, attn.compressor.wkv_weight_bf16,
                            "ratio2 block compressor wkv is nonfinite");
        detail::append_bf16(chunks, attn.compressor.wgate_weight_bf16,
                            "ratio2 block compressor wgate is nonfinite");
        detail::append_bf16(chunks, attn.compressor.norm_weight_bf16,
                            "ratio2 block compressor norm is nonfinite");
        detail::require_meta(
            attn.compressed_kv.wk_weight_bf16.size() ==
                    detail::checked_mul(shape.full.index_head_dim,
                                        shape.full.head_dim,
                                        "compressed kv count overflows") &&
                attn.compressed_kv.k_norm_weight_bf16.size() ==
                    shape.full.index_head_dim,
            "encoder full compressed-KV lengths do not match shape");
        detail::append_bf16(chunks, attn.compressed_kv.wk_weight_bf16,
                            "ratio2 block index-K wk is nonfinite");
        detail::append_bf16(chunks, attn.compressed_kv.k_norm_weight_bf16,
                            "ratio2 block index-K norm is nonfinite");
        detail::collect_indexer(
            chunks, attn.attention.indexer, shape.full.d, shape.full.q_rank,
            shape.full.index_heads, shape.full.index_head_dim);
        detail::collect_attention_core(
            chunks, attn.attention.projection,
            attn.attention.output_projection, attn.attention.sink, shape.full.d,
            shape.full.q_rank, shape.full.heads, shape.full.head_dim,
            shape.full.groups, shape.full.o_rank);
        detail::collect_ffn(chunks, p.ffn, shape.full.d, intermediate, experts);
      } else {
        const auto& p = weights.reuse[reuse_index(layer)];
        detail::collect_hc(chunks, p.attention.hc, p.attention.norm_weight,
                           shape.reuse.d);
        detail::collect_attention_core(
            chunks, p.attention.attention.projection,
            p.attention.attention.output_projection,
            p.attention.attention.sink, shape.reuse.d, shape.reuse.q_rank,
            shape.reuse.heads, shape.reuse.head_dim, shape.reuse.groups,
            shape.reuse.o_rank);
        detail::collect_ffn(chunks, p.ffn, shape.reuse.d, intermediate,
                            experts);
      }
    }
    if (layout == Layout::all) {
      detail::collect_engram(chunks, weights.engram1,
                             engram_shape(shape.engram, EngramTable::layer1));
    }
    detail::collect_engram(chunks, weights.engram14,
                           engram_shape(shape.engram, EngramTable::layer14));
    detail::parallel_scan_chunks(chunks);
  }

  std::span<const std::uint16_t> run_engram(std::size_t slot,
                                            std::span<const std::uint16_t> residual,
                                            const df::attn::EngramRows& rows) {
    const EngramTable table =
        slot == 0 ? EngramTable::layer1 : EngramTable::layer14;
    const auto& source = slot == 0 ? weights.engram1 : weights.engram14;
    const df::attn::EngramParams bound{rows, source.wkv, source.q_weight_bf16,
                                       source.k_weight_bf16};
    df::attn::detail::evaluate_engram(
        residual, bound, engram[slot]->view(), engram[slot]->residual(), nullptr,
        engram_shape(shape.engram, table), max_precision);
    require_finite(std::span<const std::uint16_t>(engram[slot]->residual()),
                   "encoder group Engram residual is nonfinite");
    return engram[slot]->residual();
  }

  std::span<const std::uint16_t> run_swa(std::size_t layer,
                                         std::span<const std::uint16_t> residual,
                                         std::span<const std::uint32_t> pre) {
    auto work = swa[layer]->view(ffn.view());
    const std::size_t local = std::min<std::size_t>(position,
        df::attn::kSwaWindow - 1);
    const std::size_t window_rows =
        std::min<std::size_t>(capacity, df::attn::kSwaWindow - 1);
    const std::array<std::uint32_t, kCopies> attention_pre =
        df::attn::detail::evaluate_swa_sublayer(
            residual, pre, position,
            std::span<const std::uint16_t>(swa[layer]->window())
                .first(local * shape.swa.head_dim),
            weights.swa[layer].attention, work.attention,
            work.attention_residual_bf16, work.current_kv_bf16, nullptr,
            shape.swa, max_precision, true);
    const std::array<std::uint32_t, kCopies> pre_out = df::core::detail::run_ffn(
        work.attention_residual_bf16,
        std::span<const std::uint32_t>(attention_pre.data(), kCopies),
        weights.swa[layer].ffn, work.ffn, swa[layer]->residual());
    std::copy_n(work.current_kv_bf16.begin(), shape.swa.head_dim,
                swa[layer]->current_kv().begin());
    roll_window(swa[layer]->window(), local, window_rows, shape.swa.head_dim,
                swa[layer]->current_kv());
    next_pre_[layer] = pre_out;
    swa[layer]->position() = position + 1;
    return swa[layer]->residual();
  }

  void run_full(std::size_t layer, std::span<const std::uint16_t> residual,
                std::span<const std::uint32_t> pre,
                df::attn::CompressedAttentionSelection& selection) {
    const std::size_t index = full_index(layer);
    auto work = full[index]->view(ffn.view());
    auto out = full[index]->out();
    const Ratio2BlockResult result = detail::run_ratio2_block_step(
        residual, pre, position, full[index]->state(), weights.full[index], work,
        out, ratio2_shape(shape), max_precision);
    next_pre_[layer] = result.next_pre_bits;
    layer_selected[layer] = result.selection.selected;
    selection = result.selection;
  }

  std::span<const std::uint16_t> run_reuse(
      std::size_t layer, std::span<const std::uint16_t> residual,
      std::span<const std::uint32_t> pre,
      df::attn::CompressedAttentionSelection selection) {
    const std::size_t index = reuse_index(layer);
    const std::size_t group = group_full_index(layer);
    const Ratio2ReuseSharedHistory shared =
        ratio2_reuse_shared_history(full[group]->state(), position);
    const detail::EncoderGroupReuseBorrow borrow{
        shared.main_packed, shared.main_scales};
    auto work = reuse[index]->view(ffn.view());
    auto out = reuse[index]->out();
    const Ratio2ReuseBlockResult result =
        detail::run_ratio2_reuse_block_step(
            residual, pre, position, reuse[index]->state(), shared, selection,
            weights.reuse[index], work, out, ratio2_reuse_shape(shape),
            max_precision);
    next_pre_[layer] = result.next_pre_bits;
    layer_selected[layer] = selection.selected;
    reuse_borrow[index] = borrow;
    return reuse[index]->residual();
  }

  EncoderGroupStepResult step(EncoderGroupInput input) {
    if (!usable) throw std::logic_error("encoder group session is invalid");
    if (position == capacity) {
      throw std::out_of_range("encoder group capacity is exhausted");
    }
    const std::size_t length = kCopies * shape.swa.d;
    if (input.residual_bf16.size() != length ||
        input.residual_bf16.data() == nullptr ||
        input.incoming_pre.size() != kCopies ||
        input.incoming_pre.data() == nullptr) {
      throw std::invalid_argument(
          "encoder group input shape does not match the model");
    }
    require_finite(input.residual_bf16,
                   "encoder group residual must be finite");
    require_finite(input.incoming_pre, "encoder group pre must be finite");
    if (layout == Layout::all) {
      validate_step_engram(input.engram_layer1, shape.engram,
                           EngramTable::layer1);
    }
    validate_step_engram(input.engram_layer14, shape.engram,
                         EngramTable::layer14);

    try {
      std::span<const std::uint16_t> residual = input.residual_bf16;
      std::array<std::uint32_t, kCopies> pre{};
      std::copy_n(input.incoming_pre.begin(), kCopies, pre.begin());
      if (layout == Layout::all) {
        {
          profile::Layer guard(0);
          trace::Layer trace_guard(0);
          residual = run_swa(0, residual, pre);
        }
        pre = next_pre_[0];
        {
          profile::Layer guard(1);
          trace::Layer trace_guard(1);
          residual = run_engram(0, residual, input.engram_layer1);
        }
        {
          profile::Layer guard(1);
          trace::Layer trace_guard(1);
          residual = run_swa(1, residual, pre);
        }
        pre = next_pre_[1];
        df::attn::CompressedAttentionSelection selection{};
        for (std::size_t layer = 2; layer < kEncoderGroupLayers; ++layer) {
          profile::Layer guard(static_cast<int>(layer));
          trace::Layer trace_guard(static_cast<int>(layer));
          if (layer == 14) {
            residual = run_engram(1, residual, input.engram_layer14);
          }
          if (is_full(layer)) {
            run_full(layer, residual, pre, selection);
            residual = full[full_index(layer)]->residual();
          } else {
            residual = run_reuse(layer, residual, pre, selection);
          }
          pre = next_pre_[layer];
        }
      } else {
        {
          profile::Layer guard(14);
          trace::Layer trace_guard(14);
          residual = run_engram(1, residual, input.engram_layer14);
        }
        df::attn::CompressedAttentionSelection selection{};
        {
          profile::Layer guard(14);
          trace::Layer trace_guard(14);
          run_full(14, residual, pre, selection);
        }
        residual = full[full_index(14)]->residual();
        pre = next_pre_[14];
        {
          profile::Layer guard(15);
          trace::Layer trace_guard(15);
          residual = run_reuse(15, residual, pre, selection);
        }
      }
      ++position;
      return {residual, next_pre_[layout == Layout::all ? kEncoderGroupLayers - 1
                                                        : 15]};
    } catch (...) {
      usable = false;
      throw;
    }
  }

  void reset() noexcept {
    position = 0;
    usable = true;
    for (const std::size_t layer : layers()) {
      if (layer < 2) {
        swa[layer]->reset_state();
      } else if (is_full(layer)) {
        full[full_index(layer)]->reset_state();
      } else {
        reuse[reuse_index(layer)]->reset_state();
      }
    }
    next_pre_.fill({});
    layer_selected.fill({});
    reuse_borrow.fill({});
  }
};

EncoderGroupSession::EncoderGroupSession(EncoderGroupWeights weights,
                                         std::uint32_t capacity)
    : impl_(std::make_unique<Impl>(weights, capacity,
                                   detail::kEncoderGroupModelShape, 12288,
                                   Impl::Layout::all)) {}

EncoderGroupSession::EncoderGroupSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

EncoderGroupSession::~EncoderGroupSession() = default;

EncoderGroupStepResult EncoderGroupSession::step(EncoderGroupInput input) {
  return impl_->step(input);
}

void EncoderGroupSession::reset() noexcept { impl_->reset(); }

std::uint32_t EncoderGroupSession::next_position() const noexcept {
  return impl_->position;
}

bool EncoderGroupSession::valid() const noexcept { return impl_->usable; }

namespace detail {

std::unique_ptr<EncoderGroupSession> EncoderGroupAccess::create(
    EncoderGroupWeights weights, std::uint32_t capacity, EncoderGroupShape shape,
    unsigned max_precision) {
  auto impl = std::make_unique<EncoderGroupSession::Impl>(
      weights, capacity, shape, max_precision,
      EncoderGroupSession::Impl::Layout::all);
  return std::unique_ptr<EncoderGroupSession>(
      new EncoderGroupSession(std::move(impl)));
}

std::unique_ptr<EncoderGroupSession> EncoderGroupAccess::create_pair(
    EncoderPairWeights weights, std::uint32_t capacity, EncoderGroupShape shape,
    unsigned max_precision) {
  EncoderGroupWeights bound{};
  bound.full[2] = weights.full14;
  bound.reuse[10] = weights.reuse15;
  bound.engram14 = weights.engram14;
  auto impl = std::make_unique<EncoderGroupSession::Impl>(
      bound, capacity, shape, max_precision,
      EncoderGroupSession::Impl::Layout::pair14);
  return std::unique_ptr<EncoderGroupSession>(
      new EncoderGroupSession(std::move(impl)));
}

void EncoderGroupAccess::seed(EncoderGroupSession& session,
                              const EncoderGroupInitialState& initial) {
  auto& impl = *session.impl_;
  assert(impl.usable && impl.position == 0 && initial.position < impl.capacity);
  const std::size_t local =
      std::min<std::size_t>(initial.position, df::attn::kSwaWindow - 1);
  const std::size_t ratio_local =
      std::min<std::size_t>(initial.position,
                            df::attn::kCompressedAttentionWindow - 1);
  const std::size_t rows = initial.position / 2;
  const auto copy = [](auto from, auto to, std::size_t count) {
    assert(from.size() == count && to.size() >= count);
    std::copy_n(from.begin(), count, to.begin());
  };
  for (const std::size_t layer : impl.layers()) {
    if (layer < 2) {
      copy(initial.swa_bf16[layer], impl.swa[layer]->window(),
           local * impl.shape.swa.head_dim);
      impl.swa[layer]->position() = initial.position;
    } else if (is_full(layer)) {
      const std::size_t index = full_index(layer);
      auto& storage = *impl.full[index];
      auto& state = storage.state();
      copy(initial.swa_bf16[layer], storage.window(),
           ratio_local * impl.shape.full.head_dim);
      copy(initial.full[index].pending_kv_bits, state.pending_kv_bits,
           impl.shape.full.head_dim);
      copy(initial.full[index].pending_score_bits, state.pending_score_bits,
           impl.shape.full.head_dim);
      copy(initial.full[index].main_packed, state.compressed.main_packed,
           rows * (impl.shape.full.head_dim / 2));
      copy(initial.full[index].main_scales, state.compressed.main_scales,
           rows * (impl.shape.full.head_dim / 16));
      copy(initial.full[index].index_packed, state.compressed.index_packed,
           rows * (impl.shape.full.index_head_dim / 2));
      copy(initial.full[index].index_scales, state.compressed.index_scales,
           rows * (impl.shape.full.index_head_dim / 32));
      state.next_position = initial.position;
    } else {
      const std::size_t index = reuse_index(layer);
      copy(initial.swa_bf16[layer], impl.reuse[index]->window(),
           ratio_local * impl.shape.reuse.head_dim);
      impl.reuse[index]->state().next_position = initial.position;
    }
  }
  impl.position = initial.position;
}

EncoderGroupObservation EncoderGroupAccess::observe(
    const EncoderGroupSession& session) {
  auto& impl = *session.impl_;
  assert(impl.usable && impl.position != 0);
  EncoderGroupObservation result{};
  for (const std::size_t layer : impl.layers()) {
    EncoderGroupLayerObservation observation{};
    observation.layer_index = layer;
    observation.next_pre_bits = impl.next_pre_[layer];
    observation.selected = impl.layer_selected[layer];
    if (layer < 2) {
      const auto& storage = *impl.swa[layer];
      const std::size_t local = std::min<std::size_t>(
          storage.position(), df::attn::kSwaWindow - 1);
      observation.next_position = storage.position();
      observation.swa_bf16 =
          std::span<const std::uint16_t>(storage.window())
              .first(local * impl.shape.swa.head_dim);
      observation.residual_bf16 = storage.residual();
      observation.current_kv_bf16 = storage.current_kv();
      observation.collapsed_bf16 = storage.collapsed();
      observation.normalized_bf16 = storage.normalized();
    } else if (is_full(layer)) {
      const auto& storage = *impl.full[full_index(layer)];
      const std::size_t local = storage.local_window_rows(
          storage.position());
      observation.next_position = storage.position();
      observation.swa_bf16 =
          std::span<const std::uint16_t>(storage.window())
              .first(local * impl.shape.full.head_dim);
      observation.residual_bf16 = storage.residual();
      observation.current_kv_bf16 = storage.current_kv();
      observation.collapsed_bf16 = storage.collapsed();
      observation.normalized_bf16 = storage.normalized();
    } else {
      const std::size_t index = reuse_index(layer);
      const auto& storage = *impl.reuse[index];
      const std::size_t local = storage.local_window_rows(
          storage.position());
      observation.next_position = storage.position();
      observation.swa_bf16 =
          std::span<const std::uint16_t>(storage.window())
              .first(local * impl.shape.reuse.head_dim);
      observation.residual_bf16 = storage.residual();
      observation.current_kv_bf16 = storage.current_kv();
      observation.collapsed_bf16 = storage.collapsed();
      observation.normalized_bf16 = storage.normalized();
    }
    result.layers.push_back(observation);
  }

  for (std::size_t index = 0; index < kFullLayers; ++index) {
    if (impl.full[index] == nullptr) continue;
    auto& full = result.full[index];
    const auto& storage = *impl.full[index];
    const std::size_t rows = storage.position() / 2;
    full.next_position = storage.position();
    full.pending_kv_bits = storage.pending_kv();
    full.pending_score_bits = storage.pending_score();
    full.main_packed = storage.main_packed(rows);
    full.main_scales = storage.main_scales(rows);
    full.index_packed = storage.index_packed(rows);
    full.index_scales = storage.index_scales(rows);
    const std::size_t layer = index == 0 ? 2 : (index == 1 ? 8 : 14);
    full.selected = impl.layer_selected[layer];
  }

  for (std::size_t index = 0; index < kReuseLayers; ++index) {
    if (impl.reuse[index] != nullptr) {
      result.reuse_borrow[index] = impl.reuse_borrow[index];
    }
  }

  if (impl.engram[0] != nullptr) {
    result.engram1_residual_bf16 = impl.engram[0]->residual();
  }
  if (impl.engram[1] != nullptr) {
    result.engram14_residual_bf16 = impl.engram[1]->residual();
  }
  return result;
}

std::vector<std::uint32_t> EncoderGroupAccess::layer_positions(
    const EncoderGroupSession& session) {
  auto& impl = *session.impl_;
  std::vector<std::uint32_t> result;
  for (const std::size_t layer : impl.layers()) {
    if (layer < 2) {
      result.push_back(impl.swa[layer]->position());
    } else if (is_full(layer)) {
      result.push_back(impl.full[full_index(layer)]->position());
    } else {
      result.push_back(impl.reuse[reuse_index(layer)]->position());
    }
  }
  return result;
}

}  // namespace detail
}  // namespace df::block
