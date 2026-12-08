#pragma once

#include <array>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

// P0085 opt-in component profiling. A Capture is activated on the calling
// thread for one model step; every Scope then accumulates exclusive steady-clock
// ticks into a per-layer component slot. With no active capture a Scope is a
// null check: no clock read, no allocation, no floating point and therefore no
// MXCSR or FTZ dependence on the measured path.
namespace df::profile {

enum class Component : std::uint8_t {
  routed_experts,
  shared_expert,
  attention_projection,
  attention_body,
  mhc,
  head,
  engram,
  other,
  routed_router,
  routed_act_quant,
  routed_fp4_gemv,
  routed_swiglu,
  attention_compressor,
  attention_indexer,
  attention_sparse,
};

inline constexpr std::size_t kComponentCount = 15;
// Model-level stages use -1; encoder layers are 0..19 and decoder layers 20..39.
inline constexpr int kMinLayer = -1;
inline constexpr int kMaxLayer = 39;
inline constexpr std::size_t kLayerSlots =
    static_cast<std::size_t>(kMaxLayer - kMinLayer + 1);
inline constexpr std::size_t kMaxScopeDepth = 16;

inline const char* component_name(Component component) noexcept {
  switch (component) {
    case Component::routed_experts:
      return "routed_experts";
    case Component::shared_expert:
      return "shared_expert";
    case Component::attention_projection:
      return "attention_projection";
    case Component::attention_body:
      return "attention_body";
    case Component::mhc:
      return "mhc";
    case Component::head:
      return "head";
    case Component::engram:
      return "engram";
    case Component::other:
      return "other";
    case Component::routed_router:
      return "routed_router";
    case Component::routed_act_quant:
      return "routed_act_quant";
    case Component::routed_fp4_gemv:
      return "routed_fp4_gemv";
    case Component::routed_swiglu:
      return "routed_swiglu";
    case Component::attention_compressor:
      return "attention_compressor";
    case Component::attention_indexer:
      return "attention_indexer";
    case Component::attention_sparse:
      return "attention_sparse";
  }
  return "other";
}

class Capture {
 public:
  using Clock = std::chrono::steady_clock;
  using Tick = Clock::duration::rep;

  struct Entry {
    std::uint64_t exclusive_ticks = 0;
    std::uint32_t calls = 0;
  };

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

  static constexpr std::size_t slot(int layer, Component component) noexcept {
    return static_cast<std::size_t>(layer - kMinLayer) * kComponentCount +
           static_cast<std::size_t>(component);
  }

  const Entry& entry(int layer, Component component) const noexcept {
    assert(layer >= kMinLayer && layer <= kMaxLayer);
    assert(static_cast<std::size_t>(component) < kComponentCount);
    return entries_[slot(layer, component)];
  }

  static Tick ticks_now() noexcept {
    return Clock::now().time_since_epoch().count();
  }

 private:
  friend class Scope;
  friend class DetailScope;

  struct Frame {
    std::size_t slot = 0;
    Tick start = 0;
    Tick child = 0;
  };

  bool push(Component component, Tick start) noexcept {
    assert(static_cast<std::size_t>(component) < kComponentCount);
    assert(depth_ != stack_.size());
    if (depth_ == stack_.size()) {
      return false;
    }
    stack_[depth_++] = Frame{slot(layer_, component), start, 0};
    return true;
  }

  void pop(Tick now) noexcept {
    assert(depth_ != 0);
    const Frame frame = stack_[--depth_];
    const Tick elapsed = now - frame.start;
    Entry& record = entries_[frame.slot];
    record.exclusive_ticks += static_cast<std::uint64_t>(elapsed - frame.child);
    ++record.calls;
    if (depth_ != 0) {
      stack_[depth_ - 1].child += elapsed;
    }
  }

  std::array<Entry, kLayerSlots * kComponentCount> entries_{};
  std::array<Frame, kMaxScopeDepth> stack_{};
  std::size_t depth_ = 0;
  int layer_ = kMinLayer;
};

namespace detail {

inline thread_local Capture* active_capture = nullptr;

}  // namespace detail

inline Capture* current_capture() noexcept { return detail::active_capture; }

// Installs a capture on the calling thread for the lifetime of the guard.
// A nullptr capture leaves instrumentation inactive.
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

// Selects the layer recorded by subsequent scopes, restoring the previous one
// on destruction so nested groups cannot leak a layer id.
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

// Times one component on the current layer. Nested scopes subtract their own
// elapsed time from the parent's exclusive total; destruction on unwind keeps
// the accumulated profile consistent.
class Scope {
 public:
  explicit Scope(Component component) noexcept : capture_(current_capture()) {
    if (capture_ != nullptr) {
      active_ = capture_->push(component, Capture::ticks_now());
    }
  }

  ~Scope() {
    if (active_) {
      capture_->pop(Capture::ticks_now());
    }
  }

  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

 private:
  Capture* capture_ = nullptr;
  bool active_ = false;
};

inline bool detail_enabled() noexcept {
  const char* value = std::getenv("DF_MODEL_PROFILE_DETAIL");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

// Opt-in sub-component timer active only when DF_MODEL_PROFILE=1 and
// DF_MODEL_PROFILE_DETAIL=1; a null capture short-circuits without env lookup.
class DetailScope {
 public:
  explicit DetailScope(Component component) noexcept : capture_(current_capture()) {
    if (capture_ != nullptr && detail_enabled()) {
      active_ = capture_->push(component, Capture::ticks_now());
    }
  }

  ~DetailScope() {
    if (active_) {
      capture_->pop(Capture::ticks_now());
    }
  }

  DetailScope(const DetailScope&) = delete;
  DetailScope& operator=(const DetailScope&) = delete;

 private:
  Capture* capture_ = nullptr;
  bool active_ = false;
};

}  // namespace df::profile
