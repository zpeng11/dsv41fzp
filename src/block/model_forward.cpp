#include "df/block/model_forward.h"

#include "model_forward_detail.h"
#include "model_io.h"

#include "../profile.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

// The groups commit independently. The model publishes a token only after the
// closing head succeeds, and invalidates itself if either group or head fails.
namespace df::block {
namespace {

constexpr std::size_t kCopies = df::core::kMhcCopies;
constexpr std::array<std::uint32_t, kCopies> kInitialPre{0x3F800000u, 0, 0, 0};

}  // namespace

struct ModelSession::Impl {
  detail::ModelShape shape;
  detail::ModelIoWeights io;
  std::uint32_t capacity, position = 0;
  bool usable = true;
  std::unique_ptr<EncoderGroupSession> encoder;
  std::unique_ptr<DecoderGroupSession> decoder;
  std::vector<std::uint16_t> residual, collapsed, normalized;
  std::vector<std::uint32_t> collapsed_bits, normalized_bits, weighted_bits,
      logits;
  EncoderGroupStepResult encoded{};
  DecoderGroupStepResult decoded{};

  Impl(ModelWeights weights, std::uint32_t limit, detail::ModelShape dimensions,
       unsigned max_precision)
      : shape(dimensions),
        io{weights.embedding_bf16, weights.norm_bf16, weights.head_bf16},
        capacity(limit) {
    assert(shape.encoder.swa.d == shape.decoder.d);
    assert(shape.encoder.swa.d == shape.encoder.full.d);
    detail::validate_model_io_weights(io, {shape.decoder.d, shape.vocabulary});
    encoder = detail::EncoderGroupAccess::create(
        weights.encoder, capacity, shape.encoder, max_precision);
    decoder = detail::DecoderGroupAccess::create(
        weights.decoder, capacity, shape.decoder, shape.encoder.intermediate,
        shape.encoder.experts, max_precision);
    const std::size_t d = shape.decoder.d;
    residual.resize(kCopies * d);
    collapsed.resize(d);
    normalized.resize(d);
    collapsed_bits.resize(d);
    normalized_bits.resize(d);
    weighted_bits.resize(d);
    logits.resize(shape.vocabulary);
  }

  detail::ModelIoWorkspace workspace() {
    return {collapsed_bits, normalized_bits, weighted_bits, collapsed, normalized};
  }

  detail::ModelIoShape step_encoder(ModelInput input) {
    if (!usable) throw std::logic_error("model session is invalid");
    if (position == capacity) {
      throw std::out_of_range("model capacity is exhausted");
    }
    if (input.token_id >= shape.vocabulary) {
      throw std::invalid_argument("model token is outside the vocabulary");
    }
    assert(encoder->valid() && decoder->valid());
    assert(encoder->next_position() == position &&
           decoder->next_position() == position);
    const detail::ModelIoShape io_shape{shape.decoder.d, shape.vocabulary};
    detail::run_model_embedding(input.token_id, io, io_shape, residual);
    try {
      encoded = encoder->step(
          {residual, kInitialPre, input.engram_layer1, input.engram_layer14});
    } catch (...) {
      if (!encoder->valid()) usable = false;
      throw;
    }
    return io_shape;
  }

  ModelStepResult step(ModelInput input) {
    const detail::ModelIoShape io_shape = step_encoder(input);
    try {
      decoded = decoder->step(encoded.residual_bf16, encoded.next_pre_bits);
      const std::uint32_t greedy = [&] {
        profile::Layer guard(-1);
        return detail::run_model_finish(
            decoded.residual_bf16, decoded.next_pre_bits, io, io_shape,
            workspace(), logits);
      }();
      ++position;
      return {logits, greedy};
    } catch (...) {
      usable = false;
      throw;
    }
  }

  void reset() noexcept {
    encoder->reset();
    decoder->reset();
    position = 0;
    usable = true;
    encoded = {};
    decoded = {};
  }

  void step_prefix_kv_only(ModelInput input) {
    (void)step_encoder(input);
    try {
      detail::DecoderGroupAccess::step_kv_only(
          *decoder, encoded.residual_bf16, encoded.next_pre_bits);
      ++position;
    } catch (...) {
      usable = false;
      throw;
    }
  }

  void step_replay_no_head(ModelInput input) {
    (void)step_encoder(input);
    try {
      decoded = decoder->step(encoded.residual_bf16, encoded.next_pre_bits);
      ++position;
    } catch (...) {
      usable = false;
      throw;
    }
  }
};

ModelSession::ModelSession(ModelWeights weights, std::uint32_t capacity)
    : impl_(std::make_unique<Impl>(weights, capacity, detail::kModelShape, 12288)) {}

ModelSession::ModelSession(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

ModelSession::~ModelSession() = default;

ModelStepResult ModelSession::step(ModelInput input) { return impl_->step(input); }

void ModelSession::reset() noexcept { impl_->reset(); }

std::uint32_t ModelSession::next_position() const noexcept {
  return impl_->position;
}

bool ModelSession::valid() const noexcept { return impl_->usable; }

namespace detail {

std::unique_ptr<ModelSession> ModelAccess::create(
    ModelWeights weights, std::uint32_t capacity, ModelShape shape,
    unsigned max_precision) {
  auto impl = std::make_unique<ModelSession::Impl>(weights, capacity, shape,
                                                  max_precision);
  return std::unique_ptr<ModelSession>(new ModelSession(std::move(impl)));
}

ModelObservation ModelAccess::observe(const ModelSession& session) {
  const auto& impl = *session.impl_;
  assert(impl.usable && impl.position != 0);
  return {std::span<const std::uint16_t>(impl.residual).first(impl.shape.decoder.d),
          impl.encoded.residual_bf16,
          impl.decoded.residual_bf16,
          impl.collapsed,
          impl.normalized,
          kInitialPre,
          impl.encoded.next_pre_bits,
          impl.decoded.next_pre_bits,
          impl.encoder->next_position(),
          impl.decoder->next_position(),
          impl.encoder->valid(),
          impl.decoder->valid()};
}

void ModelAccess::step_prefix_kv_only(ModelSession& session, ModelInput input) {
  session.impl_->step_prefix_kv_only(input);
}

void ModelAccess::step_replay_no_head(ModelSession& session, ModelInput input) {
  session.impl_->step_replay_no_head(input);
}

std::uint32_t ModelAccess::capacity(const ModelSession& session) noexcept {
  return session.impl_->capacity;
}

std::size_t ModelAccess::vocabulary(const ModelSession& session) noexcept {
  return session.impl_->shape.vocabulary;
}

const EncoderGroupSession& ModelAccess::encoder(
    const ModelSession& session) noexcept {
  return *session.impl_->encoder;
}

const DecoderGroupSession& ModelAccess::decoder(
    const ModelSession& session) noexcept {
  return *session.impl_->decoder;
}

}  // namespace detail
}  // namespace df::block
