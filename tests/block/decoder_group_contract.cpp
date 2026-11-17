// P0074 decoder-group contract. Small-shape four-layer sessions check input
// rejection without state change, capacity exhaustion without invalidation,
// expert descriptor-table copying, seeded window rolling over three steps and
// the failure-invalidation boundary. There is no group rollback or retry.

#include "df/block/decoder_group.h"

#include "decoder_group_detail.h"
#include "decoder_group_contract_fixture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace group_fixture = decoder_group_contract_test;

using Fixture = group_fixture::Fixture;
using Session = block::DecoderGroupSession;
using Access = block::detail::DecoderGroupAccess;
using Observation = block::detail::DecoderGroupObservation;

inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kWindow = attn::kRatio1AttentionWindow;
inline constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
inline constexpr std::size_t kTopk = attn::kRatio1AttentionTopk;
inline constexpr std::size_t kBlockLimit = attn::kCandidateTopkBlocks;

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

bool finite_bf16(std::uint16_t value) {
  return (value & 0x7F80u) != 0x7F80u;
}

bool finite_fp32(std::uint32_t value) {
  return (value & 0x7FFFFFFFu) < 0x7F800000u;
}

std::unique_ptr<Session> create(Fixture& fixture, std::uint32_t capacity) {
  return Access::create(fixture.weights(), capacity, fixture.attention_shape(),
                        ffn_test::kI, ffn_test::kN);
}

std::unique_ptr<Session> create_with(block::DecoderGroupWeights weights,
                                     Fixture& fixture,
                                     std::uint32_t capacity) {
  return Access::create(weights, capacity, fixture.attention_shape(),
                        ffn_test::kI, ffn_test::kN);
}

std::vector<std::uint16_t> residual_input(const Fixture& fixture) {
  return fixture.full.attention.residual;
}

std::vector<std::uint32_t> pre_input(const Fixture& fixture) {
  return fixture.full.attention.incoming;
}

std::vector<std::uint16_t> rolled_window(
    const std::vector<std::uint16_t>& before,
    std::span<const std::uint16_t> current, std::size_t rows,
    std::size_t head_dim) {
  std::vector<std::uint16_t> expected(before.begin(), before.end());
  expected.insert(expected.end(), current.begin(), current.end());
  const std::size_t capacity = rows * head_dim;
  if (expected.size() > capacity) {
    expected.erase(expected.begin(),
                   expected.begin() +
                       static_cast<std::ptrdiff_t>(expected.size() - capacity));
  }
  return expected;
}

void check_observation(const Observation& observation, std::uint32_t position,
                       const Fixture& fixture) {
  const std::size_t d = fixture.full.shape.dim;
  const std::size_t head_dim = fixture.full.shape.head_dim;
  const std::size_t index_head_dim = fixture.full.shape.index_head_dim;
  const std::size_t local = std::min<std::size_t>(position, kWindow - 1);
  const std::size_t block_count =
      (static_cast<std::size_t>(position) + kBlockSize - 1) / kBlockSize;

  for (const auto& layer : observation.layers) {
    require(layer.next_position == position,
            "observed layer did not reach the group position");
    require(layer.swa_bf16.size() == local * head_dim,
            "observed layer window has the wrong length");
    require(layer.residual_bf16.size() == kH * d,
            "observed layer residual has the wrong length");
    require(layer.current_kv_bf16.size() == head_dim,
            "observed layer current KV has the wrong length");
    for (const std::uint16_t value : layer.swa_bf16) {
      require(finite_bf16(value), "observed layer window is not finite");
    }
    for (const std::uint16_t value : layer.residual_bf16) {
      require(finite_bf16(value), "observed layer residual is not finite");
    }
    for (const std::uint16_t value : layer.current_kv_bf16) {
      require(finite_bf16(value), "observed layer current KV is not finite");
    }
    for (const std::uint32_t value : layer.next_pre_bits) {
      require(finite_fp32(value), "observed layer next pre is not finite");
    }
  }

  require(observation.main_packed.size() ==
              static_cast<std::size_t>(position) * head_dim / 2,
          "group main packed rows have the wrong length");
  require(observation.main_scales.size() ==
              static_cast<std::size_t>(position) * head_dim / 16,
          "group main scale rows have the wrong length");
  require(observation.index_packed.size() ==
              static_cast<std::size_t>(position) * index_head_dim / 2,
          "group index packed rows have the wrong length");
  require(observation.index_scales.size() ==
              static_cast<std::size_t>(position) * index_head_dim / 32,
          "group index scale rows have the wrong length");
  require(observation.selected.size() ==
              std::min<std::size_t>(position, kTopk),
          "group selection has the wrong length");
  for (std::size_t index = 0; index < observation.selected.size(); ++index) {
    const std::int32_t slot = observation.selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < position,
            "group selection slot is outside the visible rows");
    require(index == 0 || slot > observation.selected[index - 1],
            "group selection slots are not strictly ascending");
  }
  require(observation.candidate_blocks.size() ==
              std::min(block_count, kBlockLimit),
          "group candidate blocks have the wrong length");
  for (std::size_t index = 0; index < observation.candidate_blocks.size();
       ++index) {
    const std::int32_t block = observation.candidate_blocks[index];
    require(block >= 0 && static_cast<std::size_t>(block) < block_count,
            "group candidate block is outside the block grid");
    require(index == 0 || block > observation.candidate_blocks[index - 1],
            "group candidate blocks are not strictly ascending");
  }
}

void input_rejections_leave_position_zero_usable() {
  Fixture fixture;
  auto session = create(fixture, 4);
  const std::vector<std::uint16_t> residual = residual_input(fixture);
  const std::vector<std::uint32_t> pre = pre_input(fixture);

  const auto expect_rejected = [&session](std::span<const std::uint16_t> values,
                                          std::span<const std::uint32_t> bits,
                                          std::string_view label) {
    bool rejected = false;
    try {
      (void)session->step(values, bits);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, std::string(label) + " was not rejected");
    require(session->next_position() == 0,
            std::string(label) + " advanced the session position");
    require(session->valid(),
            std::string(label) + " invalidated the session");
  };

  expect_rejected(std::span<const std::uint16_t>(residual.data(),
                                                 kH * fixture.full.shape.dim - 1),
                  pre, "short residual");
  {
    std::vector<std::uint16_t> nonfinite = residual;
    nonfinite[0] = 0x7FC0u;
    expect_rejected(nonfinite, pre, "nonfinite residual");
  }
  expect_rejected(residual,
                  std::span<const std::uint32_t>(pre.data(), kH - 1),
                  "short pre");
  {
    std::vector<std::uint32_t> nonfinite = pre;
    nonfinite[0] = 0x7F800000u;
    expect_rejected(residual, nonfinite, "nonfinite pre");
  }

  (void)session->step(residual, pre);
  require(session->next_position() == 1,
          "normal step after rejection did not advance");
  require(session->valid(), "normal step after rejection invalidated the session");
}

void capacity_exhaustion_keeps_session_valid() {
  Fixture fixture;
  auto session = create(fixture, 1);
  const std::vector<std::uint16_t> residual = residual_input(fixture);
  const std::vector<std::uint32_t> pre = pre_input(fixture);

  (void)session->step(residual, pre);
  require(session->next_position() == 1, "first step did not reach capacity");

  bool rejected = false;
  try {
    (void)session->step(residual, pre);
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, "capacity-exhausted step was not rejected");
  require(session->next_position() == 1,
          "capacity-exhausted step changed the position");
  require(session->valid(), "capacity exhaustion invalidated the session");
}

void expert_descriptor_tables_are_copied() {
  Fixture fixture;
  block::DecoderGroupWeights weights = fixture.weights();
  std::array<std::vector<core::RoutedExpert>, 4> tables;
  tables[0].assign(weights.full.ffn.experts.begin(),
                   weights.full.ffn.experts.end());
  for (std::size_t index = 0; index < 3; ++index) {
    tables[index + 1].assign(weights.reuse[index].ffn.experts.begin(),
                             weights.reuse[index].ffn.experts.end());
  }

  std::unique_ptr<Session> session;
  {
    std::array<std::vector<core::RoutedExpert>, 4> temporary = tables;
    weights.full.ffn.experts = std::span<const core::RoutedExpert>(temporary[0]);
    for (std::size_t index = 0; index < 3; ++index) {
      weights.reuse[index].ffn.experts =
          std::span<const core::RoutedExpert>(temporary[index + 1]);
    }
    session = create_with(weights, fixture, 4);
    for (auto& table : temporary) {
      for (auto& expert : table) {
        expert.w1.n = 0;
        expert.w1.k = 0;
        expert.w1.w_packed = {};
        expert.w1.scale_b = {};
        expert.w2 = {};
        expert.w3 = {};
      }
    }
  }
  weights = {};

  const std::vector<std::uint16_t> residual = residual_input(fixture);
  const std::vector<std::uint32_t> pre = pre_input(fixture);
  (void)session->step(residual, pre);
  require(session->next_position() == 1,
          "copied expert descriptors did not allow a normal step");
  require(session->valid(), "copied expert descriptors invalidated the session");
}

void runtime_failure_invalidates_without_retry() {
  Fixture fixture;
  fixture.make_last_ffn_overflow();
  auto session = create(fixture, 4);
  require(session->valid(), "constructor rejected finite overflow weights");
  const std::vector<std::uint16_t> residual = residual_input(fixture);
  const std::vector<std::uint32_t> pre = pre_input(fixture);

  bool failed = false;
  try {
    (void)session->step(residual, pre);
  } catch (const std::exception&) {
    failed = true;
  }
  require(failed, "numeric overflow did not fail the step");
  require(!session->valid(), "numeric failure did not invalidate the session");

  bool rejected = false;
  try {
    (void)session->step(residual, pre);
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, "invalid session accepted another step");
  require(!session->valid(), "rejected step restored the invalid session");
}

void seeded_steps_observe_rolling_windows() {
  Fixture fixture;
  constexpr std::uint32_t kCapacity = 131;
  constexpr std::uint32_t kSeedPosition = 127;
  auto session = create(fixture, kCapacity);
  require(session->valid(), "seeded session is invalid");

  const std::size_t head_dim = fixture.full.shape.head_dim;
  const std::size_t index_head_dim = fixture.full.shape.index_head_dim;
  const std::size_t local = std::min<std::size_t>(kSeedPosition, kWindow - 1);
  std::array<std::vector<std::uint16_t>, 4> seed_swa;
  for (std::size_t layer = 0; layer < 4; ++layer) {
    seed_swa[layer].resize(local * head_dim);
    for (std::size_t index = 0; index < seed_swa[layer].size(); ++index) {
      seed_swa[layer][index] =
          static_cast<std::uint16_t>(index + 0x0100u * layer);
    }
  }
  std::vector<std::uint8_t> main_packed(kSeedPosition * head_dim / 2, 0);
  std::vector<std::uint8_t> main_scales(kSeedPosition * head_dim / 16, 118);
  std::vector<std::uint8_t> index_packed(kSeedPosition * index_head_dim / 2, 0);
  std::vector<std::uint8_t> index_scales(kSeedPosition * index_head_dim / 32,
                                         127);

  block::detail::DecoderGroupInitialState initial{};
  initial.position = kSeedPosition;
  for (std::size_t layer = 0; layer < 4; ++layer) {
    initial.swa_bf16[layer] =
        std::span<const std::uint16_t>(seed_swa[layer]);
  }
  initial.main_packed = main_packed;
  initial.main_scales = main_scales;
  initial.index_packed = index_packed;
  initial.index_scales = index_scales;
  Access::seed(*session, initial);
  require(session->next_position() == kSeedPosition,
          "seed did not set the initial position");

  std::array<std::vector<std::uint16_t>, 4> previous;
  for (std::size_t layer = 0; layer < 4; ++layer) {
    previous[layer].assign(seed_swa[layer].begin(), seed_swa[layer].end());
  }

  const std::vector<std::uint16_t> residual = residual_input(fixture);
  const std::vector<std::uint32_t> pre = pre_input(fixture);
  for (std::uint32_t offset = 0; offset < 3; ++offset) {
    const std::uint32_t position = kSeedPosition + offset;
    const block::DecoderGroupStepResult result = session->step(residual, pre);
    require(session->next_position() == position + 1,
            "seeded step did not advance the position");
    require(session->valid(), "seeded step invalidated the session");

    const Observation observation = Access::observe(*session);
    check_observation(observation, position + 1, fixture);
    for (std::size_t layer = 0; layer < 4; ++layer) {
      const std::vector<std::uint16_t> expected = rolled_window(
          previous[layer], observation.layers[layer].current_kv_bf16, local,
          head_dim);
      require(std::equal(expected.begin(), expected.end(),
                         observation.layers[layer].swa_bf16.begin()),
              "seeded window did not roll by one row");
      previous[layer].assign(observation.layers[layer].swa_bf16.begin(),
                             observation.layers[layer].swa_bf16.end());
    }

    require(std::equal(result.residual_bf16.begin(), result.residual_bf16.end(),
                       observation.layers[3].residual_bf16.begin()),
            "group result does not borrow the last layer residual");
    require(result.next_pre_bits == observation.layers[3].next_pre_bits,
            "group result does not expose the last layer pre");
    for (std::size_t layer = 1; layer < 4; ++layer) {
      require(!std::equal(observation.layers[0].current_kv_bf16.begin(),
                          observation.layers[0].current_kv_bf16.end(),
                          observation.layers[layer].current_kv_bf16.begin()),
              "distinct layer payloads produced the same current KV");
      require(!std::equal(observation.layers[0].residual_bf16.begin(),
                          observation.layers[0].residual_bf16.end(),
                          observation.layers[layer].residual_bf16.begin()),
              "distinct layer payloads produced the same residual");
    }
  }
}

}  // namespace

int main() {
  try {
    input_rejections_leave_position_zero_usable();
    capacity_exhaustion_keeps_session_valid();
    expert_descriptor_tables_are_copied();
    runtime_failure_invalidates_without_retry();
    seeded_steps_observe_rolling_windows();
  } catch (const std::exception& error) {
    std::cerr << "decoder_group_contract: " << error.what() << '\n';
    return 1;
  }
  std::cout << "decoder_group_contract: PASS\n";
  return 0;
}
