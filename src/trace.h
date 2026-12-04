#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>

// Opt-in per-step routing trace observer matching src/profile.h. When no
// Capture is active on the calling thread, hooks perform a single null check:
// no allocation, no lock, no floating-point or MXCSR effect.
namespace df::trace {

inline constexpr std::size_t kLayers = 40;
inline constexpr std::size_t kTopK = 6;
inline constexpr int kMinLayer = -1;
inline constexpr int kMaxLayer = 39;

struct RoutingEntry {
  std::array<std::uint32_t, kTopK> experts{};
  std::array<std::uint32_t, kTopK> weights_bits{};
  bool recorded = false;
};

class Capture {
 public:
  Capture() = default;
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;
  Capture(Capture&&) noexcept = default;
  Capture& operator=(Capture&&) noexcept = default;

  int layer() const noexcept { return layer_; }

  void set_layer(int layer) noexcept {
    assert(layer >= kMinLayer && layer <= kMaxLayer);
    layer_ = layer;
  }

  void reset() noexcept {
    routing_.fill({});
    layer_ = kMinLayer;
  }

  void record_routing(int layer, std::span<const std::size_t> indices,
                      std::span<const std::uint32_t> weights_bits) noexcept {
    if (layer < 0 || layer >= static_cast<int>(kLayers)) return;
    assert(indices.size() == kTopK && weights_bits.size() == kTopK);
    if (indices.size() != kTopK || weights_bits.size() != kTopK) return;
    RoutingEntry& dst = routing_[static_cast<std::size_t>(layer)];
    for (std::size_t slot = 0; slot < kTopK; ++slot) {
      dst.experts[slot] = static_cast<std::uint32_t>(indices[slot]);
      dst.weights_bits[slot] = weights_bits[slot];
    }
    dst.recorded = true;
  }

  const RoutingEntry& routing(std::size_t layer) const noexcept {
    assert(layer < kLayers);
    return routing_[layer];
  }

 private:
  std::array<RoutingEntry, kLayers> routing_{};
  int layer_ = kMinLayer;
};

namespace detail {

inline thread_local Capture* active_capture = nullptr;

}  // namespace detail

inline Capture* current_capture() noexcept { return detail::active_capture; }

// Installs a capture on the calling thread for the lifetime of the guard.
// A nullptr capture leaves tracing inactive.
class Activation {
 public:
  explicit Activation(Capture* capture) noexcept
      : previous_(detail::active_capture) {
    detail::active_capture = capture;
  }

  ~Activation() { detail::active_capture = previous_; }

  Activation(const Activation&) = delete;
  Activation& operator=(const Activation&) = delete;

 private:
  Capture* previous_;
};

// Selects the layer recorded by subsequent trace hooks, restoring the previous
// layer on destruction.
class Layer {
 public:
  explicit Layer(int layer) noexcept : capture_(current_capture()) {
    if (capture_ != nullptr) {
      previous_ = capture_->layer();
      capture_->set_layer(layer);
    }
  }

  ~Layer() {
    if (capture_ != nullptr) {
      capture_->set_layer(previous_);
    }
  }

  Layer(const Layer&) = delete;
  Layer& operator=(const Layer&) = delete;

 private:
  Capture* capture_;
  int previous_ = kMinLayer;
};

inline void record_routing(int layer, std::span<const std::size_t> indices,
                           std::span<const std::uint32_t> weights_bits) noexcept {
  Capture* capture = current_capture();
  if (capture == nullptr) return;
  capture->record_routing(layer, indices, weights_bits);
}

inline void record_routing(std::span<const std::size_t> indices,
                           std::span<const std::uint32_t> weights_bits) noexcept {
  Capture* capture = current_capture();
  if (capture == nullptr) return;
  capture->record_routing(capture->layer(), indices, weights_bits);
}

}  // namespace df::trace
