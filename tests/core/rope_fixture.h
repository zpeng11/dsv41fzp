#pragma once

#include "df/core/rope.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rope_test {

namespace core = df::core;

inline constexpr std::size_t kPad = 4;
inline constexpr std::size_t kQCount = core::kRopeHeads * core::kRopeHeadDim;
inline constexpr std::size_t kKvCount = core::kRopeHeadDim;
inline constexpr std::size_t kForwardRotated = (core::kRopeHeads + 1) * core::kRopeDim;
inline constexpr std::size_t kInverseRotated = core::kRopeHeads * core::kRopeDim;
inline constexpr std::size_t kPrefix = core::kRopeHeadDim - core::kRopeDim;
inline constexpr std::uint16_t kFill16 = 0xA5A5u;
inline constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;

inline constexpr std::array<std::uint16_t, 16> kAnchors = {
    0x3F81u, 0xBF42u, 0x3EA7u, 0x4001u, 0xBE93u, 0x3D81u,
    0x8000u, 0x0001u, 0x8001u, 0x4123u, 0xC0A0u, 0x3F00u,
    0xBF80u, 0x0080u, 0x8080u, 0x7E80u};

template <class T>
bool tail_is(const std::vector<T>& values, std::size_t prefix, T fill) {
  return std::all_of(values.begin() + static_cast<std::ptrdiff_t>(prefix), values.end(),
                     [fill](T value) { return value == fill; });
}

template <class T>
bool prefix_equal(const std::vector<T>& left, const std::vector<T>& right,
                  std::size_t count) {
  return std::equal(left.begin(), left.begin() + static_cast<std::ptrdiff_t>(count),
                    right.begin());
}

class Fixture {
 public:
  std::vector<std::uint16_t> q, kv, q_out, kv_out, inverse_out;
  std::vector<std::uint32_t> work;
  std::vector<std::uint32_t> frequency, phase, cosine, sine, rotated;

  Fixture()
      : q(kQCount), kv(kKvCount), q_out(kQCount + kPad, kFill16),
        kv_out(kKvCount + kPad, kFill16), inverse_out(kQCount + kPad, kFill16),
        work(kForwardRotated + kPad, kFill32),
        frequency(core::kRopePairs + kPad, kFill32),
        phase(core::kRopePairs + kPad, kFill32),
        cosine(core::kRopePairs + kPad, kFill32),
        sine(core::kRopePairs + kPad, kFill32),
        rotated(kForwardRotated + kPad, kFill32) {
    for (std::size_t i = 0; i < q.size(); ++i)
      q[i] = kAnchors[(i * 5 + i / 17 + 1) % kAnchors.size()];
    for (std::size_t i = 0; i < kv.size(); ++i)
      kv[i] = kAnchors[(i * 7 + i / 13 + 9) % kAnchors.size()];
  }

  void reset_destinations() {
    std::fill(q_out.begin(), q_out.end(), kFill16);
    std::fill(kv_out.begin(), kv_out.end(), kFill16);
    std::fill(inverse_out.begin(), inverse_out.end(), kFill16);
    std::fill(work.begin(), work.end(), kFill32);
    std::fill(frequency.begin(), frequency.end(), kFill32);
    std::fill(phase.begin(), phase.end(), kFill32);
    std::fill(cosine.begin(), cosine.end(), kFill32);
    std::fill(sine.begin(), sine.end(), kFill32);
    std::fill(rotated.begin(), rotated.end(), kFill32);
  }

  std::span<const std::uint16_t> q_input() const { return q; }
  std::span<const std::uint16_t> kv_input() const { return kv; }
  std::span<std::uint16_t> q_output() { return {q_out.data(), kQCount}; }
  std::span<std::uint16_t> kv_output() { return {kv_out.data(), kKvCount}; }
  std::span<std::uint16_t> inverse_output() { return {inverse_out.data(), kQCount}; }
  std::span<std::uint16_t> q_output_full() { return q_out; }
  std::span<std::uint16_t> kv_output_full() { return kv_out; }
  std::span<std::uint16_t> inverse_output_full() { return inverse_out; }
  core::RopeWorkspace forward_workspace() {
    return {{work.data(), kForwardRotated}};
  }
  core::RopeWorkspace inverse_workspace() {
    return {{work.data(), kInverseRotated}};
  }
  core::RopeWorkspace forward_workspace_full() { return {work}; }
  core::RopeWorkspace inverse_workspace_full() {
    return {{work.data(), kInverseRotated + kPad}};
  }

  bool readonly_equal(const Fixture& other) const { return q == other.q && kv == other.kv; }
  bool formal_equal(const Fixture& other) const {
    return q_out == other.q_out && kv_out == other.kv_out &&
           inverse_out == other.inverse_out && frequency == other.frequency &&
           phase == other.phase && cosine == other.cosine && sine == other.sine &&
           rotated == other.rotated;
  }
  bool full_equal(const Fixture& other) const {
    return readonly_equal(other) && formal_equal(other) && work == other.work;
  }
  bool forward_tails_intact() const {
    return tail_is(q_out, kQCount, kFill16) && tail_is(kv_out, kKvCount, kFill16) &&
           tail_is(work, kForwardRotated, kFill32) &&
           tail_is(frequency, core::kRopePairs, kFill32) &&
           tail_is(phase, core::kRopePairs, kFill32) &&
           tail_is(cosine, core::kRopePairs, kFill32) &&
           tail_is(sine, core::kRopePairs, kFill32) &&
           tail_is(rotated, kForwardRotated, kFill32);
  }
  bool inverse_tails_intact() const {
    return tail_is(inverse_out, kQCount, kFill16) &&
           tail_is(work, kInverseRotated, kFill32) &&
           tail_is(frequency, core::kRopePairs, kFill32) &&
           tail_is(phase, core::kRopePairs, kFill32) &&
           tail_is(cosine, core::kRopePairs, kFill32) &&
           tail_is(sine, core::kRopePairs, kFill32) &&
           tail_is(rotated, kInverseRotated, kFill32);
  }
};

inline bool prefixes_preserved(const std::vector<std::uint16_t>& input,
                               const std::vector<std::uint16_t>& output,
                               std::size_t heads) {
  for (std::size_t head = 0; head < heads; ++head) {
    const std::size_t row = head * core::kRopeHeadDim;
    if (!std::equal(input.begin() + static_cast<std::ptrdiff_t>(row),
                    input.begin() + static_cast<std::ptrdiff_t>(row + kPrefix),
                    output.begin() + static_cast<std::ptrdiff_t>(row)))
      return false;
  }
  return true;
}

}  // namespace rope_test
