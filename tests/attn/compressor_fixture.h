#pragma once

#include "df/attn/compressor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <xmmintrin.h>

// P0049 shared Compressor fixture. Includes only the public production header;
// the private shape and trace aggregates are supplied by the caller through
// shape<>() and trace<>(). The tiny default is D=4, L=3 with nonzero and signed
// anchors; the model-sized public path is built from the checked public
// constants and may share one zero projection matrix between both weights.
namespace compressor_test {

namespace attn = df::attn;

inline constexpr std::size_t kPad = 3;
inline constexpr std::uint16_t kFill16 = 0xA55Au;
inline constexpr std::uint32_t kFill32 = 0xA55AA55Au;
inline constexpr std::uint16_t kMax16 = 0x7F7Fu;
inline constexpr std::uint32_t kMax32 = 0x7F7FFFFFu;

class MxcsrRestore {
 public:
  MxcsrRestore() : saved_(_mm_getcsr()) {}
  ~MxcsrRestore() { _mm_setcsr(saved_); }
  MxcsrRestore(const MxcsrRestore&) = delete;
  MxcsrRestore& operator=(const MxcsrRestore&) = delete;

 private:
  unsigned saved_;
};

inline constexpr std::array<std::uint16_t, 12> kAnchors = {
    0x3F80u, 0xBF80u, 0x3F33u, 0xBF33u, 0x3E99u, 0xBE99u,
    0x3F00u, 0xBF00u, 0x3D80u, 0xBD80u, 0x3FC0u, 0xBFC0u};

inline std::uint16_t anchor(std::size_t index, std::size_t offset = 0) {
  return kAnchors[(index + offset) % kAnchors.size()];
}

class Fixture {
 public:
  std::size_t dim, head_dim;
  std::uint32_t position = 0;
  bool share_zero_weights = false;

  // Borrowed read-only material. `shared_zero` covers both projections when
  // share_zero_weights is set.
  std::vector<std::uint16_t> input, wkv, wgate, norm, shared_zero;
  std::vector<std::uint32_t> pending_kv, pending_score;

  // Formal output and production workspace, one padded buffer per field.
  std::vector<std::uint32_t> next_kv, next_score, kv_work, score_work;
  std::vector<std::uint32_t> pooled_work, norm_normalized, norm_weighted;
  std::vector<std::uint16_t> norm_input_work, latent;

  // Observation buffers, one per trace field.
  std::vector<std::uint32_t> t_kv, t_score, t_pooled;
  std::vector<std::uint16_t> t_norm_input;

  explicit Fixture(std::size_t dim_ = 4, std::size_t head_dim_ = 3)
      : dim(dim_), head_dim(head_dim_) {
    const std::size_t projection = dim * head_dim;
    input.resize(dim + kPad);
    wkv.resize(projection + kPad);
    wgate.resize(projection + kPad);
    norm.resize(head_dim + kPad);
    for (std::size_t index = 0; index < dim + kPad; ++index)
      input[index] = anchor(index);
    for (std::size_t index = 0; index < projection + kPad; ++index) {
      wkv[index] = anchor(index, 1);
      wgate[index] = anchor(index, 5);
    }
    for (std::size_t index = 0; index < head_dim + kPad; ++index)
      norm[index] = anchor(index, 7);
    pending_kv.assign(head_dim + kPad, 0);
    pending_score.assign(head_dim + kPad, 0);

    next_kv.assign(head_dim + kPad, kFill32);
    next_score.assign(head_dim + kPad, kFill32);
    kv_work.assign(head_dim + kPad, kFill32);
    score_work.assign(head_dim + kPad, kFill32);
    pooled_work.assign(head_dim + kPad, kFill32);
    norm_input_work.assign(head_dim + kPad, kFill16);
    norm_normalized.assign(head_dim + kPad, kFill32);
    norm_weighted.assign(head_dim + kPad, kFill32);
    latent.assign(head_dim + kPad, kFill16);
    t_kv.assign(head_dim + kPad, kFill32);
    t_score.assign(head_dim + kPad, kFill32);
    t_pooled.assign(head_dim + kPad, kFill32);
    t_norm_input.assign(head_dim + kPad, kFill16);
  }

  // Public full-model call material: one shared all-zero projection matrix.
  void set_shared_zero_weights() {
    shared_zero.assign(dim * head_dim + kPad, 0);
    share_zero_weights = true;
  }

  void set_zero_projection() {
    share_zero_weights = false;
    std::fill(wkv.begin(), wkv.end(), std::uint16_t{0});
    std::fill(wgate.begin(), wgate.end(), std::uint16_t{0});
  }

  attn::CompressorParams params() const {
    const std::span<const std::uint16_t> projection =
        share_zero_weights ? std::span<const std::uint16_t>(shared_zero).first(dim * head_dim)
                           : std::span<const std::uint16_t>(wkv).first(dim * head_dim);
    return {.wkv_weight_bf16 = projection,
            .wgate_weight_bf16 =
                share_zero_weights
                    ? projection
                    : std::span<const std::uint16_t>(wgate).first(dim * head_dim),
            .norm_weight_bf16 =
                std::span<const std::uint16_t>(norm).first(head_dim)};
  }

  attn::CompressorParams params_full() const {
    attn::CompressorParams result = params();
    result.norm_weight_bf16 = norm;
    return result;
  }

  attn::CompressorStateIn state() const {
    return {position, {pending_kv.data(), head_dim},
            {pending_score.data(), head_dim}};
  }
  attn::CompressorStateIn state_full() const {
    return {position, pending_kv, pending_score};
  }
  attn::CompressorStateOut next_state() {
    return {{next_kv.data(), head_dim}, {next_score.data(), head_dim}};
  }
  attn::CompressorStateOut next_state_full() {
    return {next_kv, next_score};
  }

  attn::CompressorWorkspace workspace() {
    attn::CompressorWorkspace result{};
    result.kv_projected_bits = {kv_work.data(), head_dim};
    result.score_projected_bits = {score_work.data(), head_dim};
    result.pooled_bits = {pooled_work.data(), head_dim};
    result.norm_input_bf16 = {norm_input_work.data(), head_dim};
    result.norm.normalized_bits = {norm_normalized.data(), head_dim};
    result.norm.weighted_bits = {norm_weighted.data(), head_dim};
    return result;
  }
  attn::CompressorWorkspace workspace_full() {
    attn::CompressorWorkspace result{};
    result.kv_projected_bits = kv_work;
    result.score_projected_bits = score_work;
    result.pooled_bits = pooled_work;
    result.norm_input_bf16 = norm_input_work;
    result.norm.normalized_bits = norm_normalized;
    result.norm.weighted_bits = norm_weighted;
    return result;
  }

  template <class Trace>
  Trace trace() {
    return {.kv_projected_bits = {t_kv.data(), head_dim},
            .score_projected_bits = {t_score.data(), head_dim},
            .pooled_bits = {t_pooled.data(), head_dim},
            .norm_input_bf16 = {t_norm_input.data(), head_dim}};
  }
  template <class Trace>
  Trace trace_full() {
    return {.kv_projected_bits = t_kv,
            .score_projected_bits = t_score,
            .pooled_bits = t_pooled,
            .norm_input_bf16 = t_norm_input};
  }
  template <class Shape>
  Shape shape() const {
    return {dim, head_dim};
  }

  std::span<const std::uint16_t> input_span() const {
    return {input.data(), dim};
  }
  std::span<const std::uint16_t> wkv_span() const { return params().wkv_weight_bf16; }
  std::span<const std::uint16_t> wgate_span() const {
    return params().wgate_weight_bf16;
  }
  std::span<const std::uint16_t> norm_span() const {
    return {norm.data(), head_dim};
  }
  std::span<const std::uint32_t> pending_kv_span() const {
    return {pending_kv.data(), head_dim};
  }
  std::span<const std::uint32_t> pending_score_span() const {
    return {pending_score.data(), head_dim};
  }
  std::span<std::uint16_t> latent_prefix() {
    return {latent.data(), head_dim};
  }
  std::span<std::uint16_t> latent_span() { return latent; }

  void accept_next_state() {
    std::copy_n(next_kv.begin(), head_dim, pending_kv.begin());
    std::copy_n(next_score.begin(), head_dim, pending_score.begin());
    position = static_cast<std::uint32_t>(position + 1);
  }

  void reset_destinations() {
    for (std::vector<std::uint32_t>* field :
         {&next_kv, &next_score, &kv_work, &score_work, &pooled_work,
          &norm_normalized, &norm_weighted, &t_kv, &t_score, &t_pooled})
      std::fill(field->begin(), field->end(), kFill32);
    for (std::vector<std::uint16_t>* field :
         {&norm_input_work, &latent, &t_norm_input})
      std::fill(field->begin(), field->end(), kFill16);
  }

  static bool tail_is(const std::vector<std::uint32_t>& values, std::size_t used) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                       values.end(),
                       [](std::uint32_t value) { return value == kFill32; });
  }
  static bool tail_is(const std::vector<std::uint16_t>& values, std::size_t used) {
    return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(used),
                       values.end(),
                       [](std::uint16_t value) { return value == kFill16; });
  }

  bool tails_intact() const {
    return tail_is(next_kv, head_dim) && tail_is(next_score, head_dim) &&
           tail_is(kv_work, head_dim) && tail_is(score_work, head_dim) &&
           tail_is(pooled_work, head_dim) && tail_is(norm_input_work, head_dim) &&
           tail_is(norm_normalized, head_dim) &&
           tail_is(norm_weighted, head_dim) && tail_is(latent, head_dim) &&
           tail_is(t_kv, head_dim) && tail_is(t_score, head_dim) &&
           tail_is(t_pooled, head_dim) && tail_is(t_norm_input, head_dim);
  }

  bool readonly_equal(const Fixture& other) const {
    return dim == other.dim && head_dim == other.head_dim &&
           position == other.position && input == other.input &&
           wkv == other.wkv && wgate == other.wgate && norm == other.norm &&
           shared_zero == other.shared_zero &&
           share_zero_weights == other.share_zero_weights &&
           pending_kv == other.pending_kv && pending_score == other.pending_score;
  }
  bool workspace_equal(const Fixture& other) const {
    return kv_work == other.kv_work && score_work == other.score_work &&
           pooled_work == other.pooled_work &&
           norm_input_work == other.norm_input_work &&
           norm_normalized == other.norm_normalized &&
           norm_weighted == other.norm_weighted;
  }
  bool formal_equal(const Fixture& other) const {
    return next_kv == other.next_kv && next_score == other.next_score &&
           latent == other.latent && t_kv == other.t_kv &&
           t_score == other.t_score && t_pooled == other.t_pooled &&
           t_norm_input == other.t_norm_input;
  }
  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && workspace_equal(other) &&
           formal_equal(other);
  }

  void set_pending(std::uint32_t kv, std::uint32_t score) {
    std::fill(pending_kv.begin(), pending_kv.end(), kv);
    std::fill(pending_score.begin(), pending_score.end(), score);
  }
};

}  // namespace compressor_test
