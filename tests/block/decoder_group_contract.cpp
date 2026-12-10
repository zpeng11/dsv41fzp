// P0076 small-shape twenty-layer decoder-group boundary: construction
// rejection, storage bounds, per-layer wiring, failure positions and seeding.

#include "df/block/decoder_group.h"

#include "decoder_group_detail.h"
#include "decoder_group_storage.h"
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
using LayerKind = group_fixture::LayerKind;
using Session = block::DecoderGroupSession;
using Access = block::detail::DecoderGroupAccess;
using Observation = block::detail::DecoderGroupObservation;

inline constexpr std::size_t kLayers = group_fixture::kLayers;
inline constexpr std::size_t kH = core::kMhcCopies;
inline constexpr std::size_t kWindow = attn::kRatio1AttentionWindow;
inline constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
inline constexpr std::size_t kTopk = attn::kRatio1AttentionTopk;
inline constexpr std::size_t kBlockLimit = attn::kCandidateTopkBlocks;
inline constexpr unsigned kMaxPrecision = 12288;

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
                        ffn_test::kI, ffn_test::kN, kMaxPrecision, kLayers);
}

std::unique_ptr<Session> create_with(block::DecoderGroupWeights weights,
                                     Fixture& fixture,
                                     std::uint32_t capacity) {
  return Access::create(weights, capacity, fixture.attention_shape(),
                        ffn_test::kI, ffn_test::kN, kMaxPrecision, kLayers);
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

void check_selection(std::span<const std::int32_t> selected,
                     std::uint32_t visible_rows) {
  require(selected.size() <= kTopk, "layer selection has the wrong length");
  for (std::size_t index = 0; index < selected.size(); ++index) {
    const std::int32_t slot = selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < visible_rows,
            "layer selection slot is outside the visible rows");
    require(index == 0 || slot > selected[index - 1],
            "layer selection slots are not strictly ascending");
  }
}

bool same_source(std::span<const std::int32_t> left,
                 std::span<const std::int32_t> right) {
  return left.data() == right.data() && left.size() == right.size();
}

void check_observation(const Observation& observation, std::uint32_t position,
                       const Fixture& fixture) {
  const std::size_t d = fixture.full.shape.dim;
  const std::size_t head_dim = fixture.full.shape.head_dim;
  const std::size_t index_head_dim = fixture.full.shape.index_head_dim;
  const std::size_t local = std::min<std::size_t>(position, kWindow - 1);
  const std::size_t block_count =
      (static_cast<std::size_t>(position) + kBlockSize - 1) / kBlockSize;

  require(observation.layers.size() == kLayers,
          "observation layer count does not match the fixed group");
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
  check_selection(observation.selected, position);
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

  require(same_source(observation.layers[0].selected, observation.selected),
          "group selection does not borrow the Full layer selection");
  require(same_source(observation.layers[0].candidate_blocks,
                      observation.candidate_blocks),
          "group candidates do not borrow the Full layer pool");

  std::span<const std::int32_t> expected_selection =
      observation.layers[0].selected;
  for (std::size_t lane = 0; lane < kLayers; ++lane) {
    const auto& layer = observation.layers[lane];
    check_selection(layer.selected, position);
    if (group_fixture::kLayerPlan[lane] == LayerKind::reuse) {
      require(layer.candidate_blocks.empty(),
              "Reuse layer unexpectedly published candidate blocks");
      require(same_source(layer.selected, expected_selection),
              "Reuse layer did not borrow the latest index-source selection");
    } else {
      require(same_source(layer.candidate_blocks,
                          observation.candidate_blocks),
              "index layer did not consume the same-step Full candidate pool");
      expected_selection = layer.selected;
    }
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
  require(session->valid(),
          "normal step after rejection invalidated the session");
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

void reindex_storage_covers_full_pool() {
  constexpr std::size_t kCapacity = 16385;
  constexpr std::size_t kFullPool = 16384;
  constexpr attn::detail::Ratio1AttentionShape kShape{32, 32, 1, 64, 1, 32,
                                                      1, 64};
  block::detail::ReindexStorage storage(kShape, kCapacity);
  std::vector<std::uint16_t> attention_residual(4 * kShape.d);
  const auto work =
      storage.view(core::FfnWorkspace{}, attention_residual);
  require(work.attention.indexer.pool_score_bf16.size() >= kFullPool,
          "Reindex pool score buffer is below the full-block pool");
  require(work.attention.indexer.pool_slots.size() >= kFullPool,
          "Reindex pool slot buffer is below the full-block pool");
  require(work.attention.selected.size() >= attn::kReindexAttentionTopk,
          "Reindex formal selection buffer is below the top-k bound");
  require(work.attention.indexer.selected.size() >= attn::kReindexAttentionTopk,
          "Reindex indexer selection buffer is below the top-k bound");
}

void expect_create_rejected(block::DecoderGroupWeights weights,
                            Fixture& fixture, std::string_view label) {
  bool rejected = false;
  try {
    (void)create_with(weights, fixture, 4);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, std::string(label) + " was not rejected at construction");
}

void reindex_weight_binding_rejections() {
  Fixture fixture;
  {
    block::DecoderGroupWeights weights = fixture.weights();
    weights.reindex[0].attention.attention.projection.wq_a.n += 32;
    expect_create_rejected(weights, fixture, "malformed Reindex projection");
  }
  {
    block::DecoderGroupWeights weights = fixture.weights();
    weights.reindex[1].attention.attention.indexer.weights_proj_bf16 = {};
    expect_create_rejected(weights, fixture, "null Reindex indexer weights");
  }
  {
    block::DecoderGroupWeights weights = fixture.weights();
    const auto& matrix = weights.reindex[2].attention.attention.indexer.wq_b;
    std::vector<std::uint8_t> codes(matrix.w_codes.begin(),
                                    matrix.w_codes.end());
    codes[0] = 0x7Fu;
    weights.reindex[2].attention.attention.indexer.wq_b.w_codes =
        std::span<const std::uint8_t>(codes);
    expect_create_rejected(weights, fixture, "nonfinite Reindex indexer code");
  }
  {
    block::DecoderGroupWeights weights = fixture.weights();
    const auto& matrix = weights.reindex[3].attention.attention.indexer.wq_b;
    std::vector<std::uint8_t> scales(matrix.scale_b.begin(),
                                     matrix.scale_b.end());
    scales[0] = 0xFFu;
    weights.reindex[3].attention.attention.indexer.wq_b.scale_b =
        std::span<const std::uint8_t>(scales);
    expect_create_rejected(weights, fixture, "nonfinite Reindex indexer scale");
  }
}

void expert_descriptor_tables_are_copied() {
  Fixture fixture;
  block::DecoderGroupWeights weights = fixture.weights();
  std::array<std::vector<core::RoutedExpert>, kLayers> tables;
  std::size_t table = 0;
  const auto bind = [&tables, &table](
                        std::span<const core::RoutedExpert> source)
      -> std::span<const core::RoutedExpert> {
    const std::size_t index = table++;
    tables[index].assign(source.begin(), source.end());
    return tables[index];
  };

  weights.full.ffn.experts = bind(weights.full.ffn.experts);
  for (auto& layer : weights.reuse) layer.ffn.experts = bind(layer.ffn.experts);
  for (auto& layer : weights.reindex) {
    layer.ffn.experts = bind(layer.ffn.experts);
  }
  require(table == kLayers, "expert table fixture did not cover every layer");

  std::unique_ptr<Session> session = create_with(weights, fixture, 4);
  for (auto& experts : tables) {
    for (auto& expert : experts) {
      expert.w1.n = 0;
      expert.w1.k = 0;
      expert.w1.w_packed = {};
      expert.w1.scale_b = {};
      expert.w2 = {};
      expert.w3 = {};
    }
  }
  weights = {};

  const std::vector<std::uint16_t> residual = residual_input(fixture);
  const std::vector<std::uint32_t> pre = pre_input(fixture);
  (void)session->step(residual, pre);
  require(session->next_position() == 1,
          "copied expert descriptors did not allow a normal step");
  require(session->valid(),
          "copied expert descriptors invalidated the session");
}

void check_failure_layer_positions(std::size_t failing_lane) {
  Fixture fixture;
  fixture.make_ffn_overflow(failing_lane);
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
  require(session->next_position() == 0,
          "failed step published the group position");

  const std::vector<std::uint32_t> positions = Access::layer_positions(*session);
  require(positions.size() == kLayers,
          "failed session did not report every layer position");
  for (std::size_t lane = 0; lane < kLayers; ++lane) {
    const std::uint32_t expected = lane < failing_lane ? 1u : 0u;
    require(positions[lane] == expected,
            "failed step published the wrong per-layer position");
  }

  bool rejected = false;
  try {
    (void)session->step(residual, pre);
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, "invalid session accepted another step");
  require(!session->valid(), "rejected step restored the invalid session");
}

void last_layer_failure_invalidates_without_retry() {
  check_failure_layer_positions(kLayers - 1);
}

void reindex_failure_keeps_later_layers_uncommitted() {
  check_failure_layer_positions(4);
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
  std::array<std::vector<std::uint16_t>, kLayers> seed_swa;
  for (std::size_t lane = 0; lane < kLayers; ++lane) {
    seed_swa[lane].resize(local * head_dim);
    for (std::size_t index = 0; index < seed_swa[lane].size(); ++index) {
      seed_swa[lane][index] =
          static_cast<std::uint16_t>(index + 0x0100u * lane);
    }
  }
  std::vector<std::uint8_t> main_packed(kSeedPosition * head_dim / 2, 0);
  std::vector<std::uint8_t> main_scales(kSeedPosition * head_dim / 16, 118);
  std::vector<std::uint8_t> index_packed(kSeedPosition * index_head_dim / 2, 0);
  std::vector<std::uint8_t> index_scales(kSeedPosition * index_head_dim / 32,
                                         127);

  block::detail::DecoderGroupInitialState initial{};
  initial.position = kSeedPosition;
  initial.swa_bf16.resize(kLayers);
  for (std::size_t lane = 0; lane < kLayers; ++lane) {
    initial.swa_bf16[lane] =
        std::span<const std::uint16_t>(seed_swa[lane]);
  }
  initial.main_packed = main_packed;
  initial.main_scales = main_scales;
  initial.index_packed = index_packed;
  initial.index_scales = index_scales;
  Access::seed(*session, initial);
  require(session->next_position() == kSeedPosition,
          "seed did not set the initial position");

  std::array<std::vector<std::uint16_t>, kLayers> previous;
  for (std::size_t lane = 0; lane < kLayers; ++lane) {
    previous[lane].assign(seed_swa[lane].begin(), seed_swa[lane].end());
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
    for (std::size_t lane = 0; lane < kLayers; ++lane) {
      const std::vector<std::uint16_t> expected = rolled_window(
          previous[lane], observation.layers[lane].current_kv_bf16, local,
          head_dim);
      require(std::equal(expected.begin(), expected.end(),
                         observation.layers[lane].swa_bf16.begin(),
                         observation.layers[lane].swa_bf16.end()),
              "seeded window did not roll by one row");
      previous[lane].assign(observation.layers[lane].swa_bf16.begin(),
                            observation.layers[lane].swa_bf16.end());
    }

    require(std::equal(result.residual_bf16.begin(), result.residual_bf16.end(),
                       observation.layers.back().residual_bf16.begin(),
                       observation.layers.back().residual_bf16.end()),
            "group result does not borrow the last layer residual");
    require(result.next_pre_bits == observation.layers.back().next_pre_bits,
            "group result does not expose the last layer pre");
    for (std::size_t lane = 1; lane < kLayers; ++lane) {
      require(!std::equal(observation.layers[0].residual_bf16.begin(),
                          observation.layers[0].residual_bf16.end(),
                          observation.layers[lane].residual_bf16.begin(),
                          observation.layers[lane].residual_bf16.end()),
              "distinct layer payloads produced the same residual");
    }
  }
}

void reset_restores_active_and_invalid_sessions() {
  Fixture fixture;
  auto session = create(fixture, 2);
  const std::vector<std::uint16_t> residual = residual_input(fixture);
  const std::vector<std::uint32_t> pre = pre_input(fixture);
  const auto first = session->step(residual, pre);
  const std::vector<std::uint16_t> first_res(first.residual_bf16.begin(),
                                             first.residual_bf16.end());
  (void)session->step(residual, pre);
  session->reset();
  require(session->valid() && session->next_position() == 0,
          "reset did not restore active decoder");
  for (const auto p : Access::layer_positions(*session)) {
    require(p == 0, "reset left nonzero decoder layer position");
  }
  const auto re_first = session->step(residual, pre);
  require(std::equal(first_res.begin(), first_res.end(),
                     re_first.residual_bf16.begin(),
                     re_first.residual_bf16.end()) &&
              first.next_pre_bits == re_first.next_pre_bits,
          "reset decoder step differed from fresh session");

  fixture.make_ffn_overflow(4);
  auto failing = create(fixture, 2);
  bool failed = false;
  try {
    (void)failing->step(residual, pre);
  } catch (const std::invalid_argument&) {
    failed = true;
  }
  require(failed && !failing->valid(), "expected decoder failure");
  failing->reset();
  require(failing->valid() && failing->next_position() == 0,
          "reset did not recover invalidated decoder");
}

}  // namespace

int main() {
  try {
    input_rejections_leave_position_zero_usable();
    capacity_exhaustion_keeps_session_valid();
    reindex_storage_covers_full_pool();
    reindex_weight_binding_rejections();
    expert_descriptor_tables_are_copied();
    last_layer_failure_invalidates_without_retry();
    reindex_failure_keeps_later_layers_uncommitted();
    seeded_steps_observe_rolling_windows();
    reset_restores_active_and_invalid_sessions();
  } catch (const std::exception& error) {
    std::cerr << "decoder_group_contract: " << error.what() << '\n';
    return 1;
  }
  std::cout << "decoder_group_contract: PASS\n";
  return 0;
}
