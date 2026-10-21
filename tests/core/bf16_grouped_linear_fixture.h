#pragma once

#include "df/core/bf16_grouped_linear.h"
#include "bf16_grouped_linear_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace bf16_grouped_test {

namespace core = df::core;
namespace detail = df::core::detail;

inline constexpr std::size_t kG = 2;
inline constexpr std::size_t kN = 3;
inline constexpr std::size_t kK = 3;
inline constexpr std::size_t kInputCount = kG * kK;
inline constexpr std::size_t kWeightCount = kG * kN * kK;
inline constexpr std::size_t kOutputCount = kG * kN;
inline constexpr std::size_t kPad = 3;
inline constexpr std::uint16_t kFill16 = 0xA5A5u;
inline constexpr std::uint32_t kFill32 = 0xA5A5A5A5u;
inline constexpr std::uint16_t kOne = 0x3F80u;

struct Fixture {
  std::array<std::uint16_t, kInputCount> input{
      0x3F80u, 0x4000u, 0x4040u, 0x4080u, 0x40A0u, 0x40C0u};
  std::array<std::uint16_t, kWeightCount> weights{
      kOne, 0, 0, 0, kOne, 0, 0, 0, kOne,
      kOne, kOne, 0, 0, kOne, kOne, kOne, 0, kOne};
  std::array<std::uint32_t, kOutputCount + kPad> work{};
  std::array<std::uint16_t, kOutputCount + kPad> out{};
  std::array<std::uint32_t, kOutputCount + kPad> observed{};

  Fixture() {
    work.fill(kFill32);
    out.fill(kFill16);
    observed.fill(kFill32);
  }

  core::Bf16GroupedMatrix matrix() const { return {kG, kN, kK, weights}; }
  core::Bf16GroupedLinearWorkspace workspace() {
    return {{work.data(), kOutputCount}};
  }
  core::Bf16GroupedLinearWorkspace workspace_full() { return {{work.data(), work.size()}}; }
  detail::Bf16GroupedLinearTrace trace() {
    return {{observed.data(), kOutputCount}};
  }
  detail::Bf16GroupedLinearTrace trace_full() { return {{observed.data(), observed.size()}}; }
  std::span<std::uint16_t> output() { return {out.data(), kOutputCount}; }
  std::span<std::uint16_t> output_full() { return out; }

  bool read_only_equal(const Fixture& other) const {
    return input == other.input && weights == other.weights;
  }
  bool formal_equal(const Fixture& other) const {
    return out == other.out && observed == other.observed;
  }
  bool full_equal(const Fixture& other) const {
    return input == other.input && weights == other.weights && work == other.work &&
           out == other.out && observed == other.observed;
  }

  bool tails_intact() const {
    return std::all_of(work.begin() + static_cast<std::ptrdiff_t>(kOutputCount), work.end(),
                       [](std::uint32_t value) { return value == kFill32; }) &&
           std::all_of(out.begin() + static_cast<std::ptrdiff_t>(kOutputCount), out.end(),
                       [](std::uint16_t value) { return value == kFill16; }) &&
           std::all_of(observed.begin() + static_cast<std::ptrdiff_t>(kOutputCount), observed.end(),
                       [](std::uint32_t value) { return value == kFill32; });
  }
};

inline constexpr std::array<std::uint16_t, kOutputCount> kExpectedOutput{
    0x3F80u, 0x4000u, 0x4040u, 0x4110u, 0x4130u, 0x4120u};
inline constexpr std::array<std::uint32_t, kOutputCount> kExpectedAccumulator{
    0x3F800000u, 0x40000000u, 0x40400000u,
    0x41100000u, 0x41300000u, 0x41200000u};

}  // namespace bf16_grouped_test
