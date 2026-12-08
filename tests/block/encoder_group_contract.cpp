// P0077 small-shape encoder-group boundary: capacity and input rejection,
// expert-table copying, fixed layer wiring, same-step borrow identity, Engram
// table identities and FFN-failure invalidation with per-layer commit.

#include "df/block/encoder_group.h"

#include "encoder_group_contract_fixture.h"
#include "encoder_group_detail.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <xmmintrin.h>

#define DF_THREAD_PROBE_IMPLEMENTATION
#include "thread_probe.h"

namespace {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace fixture = encoder_group_contract_test;

using Fixture = fixture::Fixture;
using Session = block::EncoderGroupSession;
using Access = block::detail::EncoderGroupAccess;
using Observation = block::detail::EncoderGroupObservation;
using LayerObservation = block::detail::EncoderGroupLayerObservation;

inline constexpr std::size_t kLayers = fixture::kLayers;
inline constexpr std::size_t kH = fixture::kH;
inline constexpr std::size_t kD = fixture::kD;
inline constexpr std::size_t kSwaHeadDim = fixture::kSwaHeadDim;
inline constexpr std::size_t kR2HeadDim = fixture::kR2HeadDim;
inline constexpr unsigned kMaxPrecision = 12288;

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

bool finite_bf16(std::uint16_t value) {
  return (value & 0x7F80u) != 0x7F80u;
}

std::vector<std::uint16_t> residual_input() {
  std::vector<std::uint16_t> residual(kH * kD, 0x3C00u);
  for (std::size_t index = 0; index < residual.size(); ++index) {
    residual[index] = static_cast<std::uint16_t>(0x3C00u + index % 13);
  }
  return residual;
}

std::array<std::uint32_t, kH> pre_input() {
  return {0x3F000000u, 0xBE800000u, 0x3FA00000u, 0x3F400000u};
}

std::unique_ptr<Session> create(Fixture& material, std::uint32_t capacity) {
  return Access::create(material.weights(), capacity, material.shape(),
                        kMaxPrecision);
}

std::unique_ptr<Session> create_with(block::EncoderGroupWeights weights,
                                     Fixture& material, std::uint32_t capacity) {
  return Access::create(weights, capacity, material.shape(), kMaxPrecision);
}

void check_selection(std::span<const std::int32_t> selected,
                     std::uint32_t visible_rows) {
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

void input_rejections_leave_session_usable() {
  Fixture material;
  auto session = create(material, 4);
  const std::vector<std::uint16_t> residual = residual_input();
  const std::array<std::uint32_t, kH> pre = pre_input();
  const attn::EngramRows rows = material.rows();

  const auto expect_rejected = [&](std::span<const std::uint16_t> values,
                                   std::span<const std::uint32_t> bits,
                                   const attn::EngramRows& first,
                                   const attn::EngramRows& second,
                                   std::string_view label) {
    bool rejected = false;
    try {
      (void)session->step({values, bits, first, second});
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
                                                 kH * kD - 1),
                  pre, rows, rows, "short residual");
  {
    std::vector<std::uint16_t> nonfinite = residual;
    nonfinite[0] = 0x7FC0u;
    expect_rejected(nonfinite, pre, rows, rows, "nonfinite residual");
  }
  expect_rejected(residual, std::span<const std::uint32_t>(pre.data(), kH - 1),
                  rows, rows, "short pre");
  {
    std::array<std::uint32_t, kH> nonfinite = pre;
    nonfinite[0] = 0x7F800000u;
    expect_rejected(residual, nonfinite, rows, rows, "nonfinite pre");
  }
  {
    attn::EngramRows short_rows = rows;
    short_rows.hash_ids = rows.hash_ids.first(fixture::kC - 1);
    expect_rejected(residual, pre, short_rows, rows, "short Engram rows");
  }
  {
    attn::EngramRows null_rows = rows;
    null_rows.hash_ids =
        std::span<const std::int64_t>(static_cast<const std::int64_t*>(nullptr),
                                     fixture::kC);
    expect_rejected(residual, pre, rows, null_rows,
                    "null Engram row pointer");
  }
  {
    std::vector<std::int64_t> ids(rows.hash_ids.begin(), rows.hash_ids.end());
    ids[0] = static_cast<std::int64_t>(
        attn::detail::kEngramLayer14TableRows);
    attn::EngramRows bad = rows;
    bad.hash_ids = ids;
    expect_rejected(residual, pre, rows, bad,
                    "Engram row outside the layer.14 table");
  }

  const block::EncoderGroupStepResult result =
      session->step({residual, pre, rows, rows});
  require(session->next_position() == 1,
          "normal step after rejection did not advance");
  require(session->valid(),
          "normal step after rejection invalidated the session");
  require(!result.residual_bf16.empty(),
          "normal step returned an empty residual");
}

void capacity_exhaustion_keeps_session_valid() {
  Fixture material;
  auto session = create(material, 1);
  const std::vector<std::uint16_t> residual = residual_input();
  const std::array<std::uint32_t, kH> pre = pre_input();
  const attn::EngramRows rows = material.rows();

  (void)session->step({residual, pre, rows, rows});
  require(session->next_position() == 1, "first step did not reach capacity");

  bool rejected = false;
  try {
    (void)session->step({residual, pre, rows, rows});
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, "capacity-exhausted step was not rejected");
  require(session->next_position() == 1,
          "capacity-exhausted step changed the position");
  require(session->valid(), "capacity exhaustion invalidated the session");
}

void construction_rejections() {
  Fixture material;
  {
    block::EncoderGroupWeights weights = material.weights();
    weights.swa[0].ffn.image_token = true;
    bool rejected = false;
    try {
      (void)create_with(weights, material, 4);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "image-token FFN was not rejected at construction");
  }
  {
    block::EncoderGroupWeights weights = material.weights();
    weights.full[1].ffn.gate.n += 1;
    bool rejected = false;
    try {
      (void)create_with(weights, material, 4);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "gate-count mismatch was not rejected at construction");
  }
  {
    block::EncoderGroupWeights weights = material.weights();
    const auto sink = weights.full[1].attention.attention.attention.sink;
    weights.full[1].attention.attention.attention.sink =
        std::span<const std::uint32_t>(
            static_cast<const std::uint32_t*>(nullptr), sink.size());
    bool rejected = false;
    try {
      (void)create_with(weights, material, 4);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, "null weight borrow was not rejected at construction");
  }

  const auto null_bytes = [](auto values) {
    return decltype(values)(static_cast<const std::uint8_t*>(nullptr),
                            values.size());
  };
  const auto expect_rejected = [&](auto mutate, std::string_view label) {
    block::EncoderGroupWeights weights = material.weights();
    mutate(weights);
    bool rejected = false;
    try {
      (void)create_with(weights, material, 4);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected,
            std::string(label) + " was not rejected at construction");
  };

  using SharedMember = df::quant::SharedExpertMatrix core::FfnParams::*;
  constexpr std::array<SharedMember, 3> shared_members{
      &core::FfnParams::shared_w1, &core::FfnParams::shared_w2,
      &core::FfnParams::shared_w3};
  constexpr std::array<std::string_view, 3> shared_names{
      "shared_w1", "shared_w2", "shared_w3"};
  for (std::size_t index = 0; index < shared_members.size(); ++index) {
    expect_rejected(
        [&, index](block::EncoderGroupWeights& weights) {
          auto& matrix = weights.full[1].ffn.*shared_members[index];
          matrix.w_codes = null_bytes(matrix.w_codes);
        },
        std::string(shared_names[index]) + " codes");
    expect_rejected(
        [&, index](block::EncoderGroupWeights& weights) {
          auto& matrix = weights.full[1].ffn.*shared_members[index];
          matrix.scale_b = null_bytes(matrix.scale_b);
        },
        std::string(shared_names[index]) + " scales");
  }

  using ExpertMember = df::quant::ExpertMatrix core::RoutedExpert::*;
  constexpr std::array<ExpertMember, 3> expert_members{
      &core::RoutedExpert::w1, &core::RoutedExpert::w2,
      &core::RoutedExpert::w3};
  constexpr std::array<std::string_view, 3> expert_names{
      "routed w1", "routed w2", "routed w3"};
  for (std::size_t index = 0; index < expert_members.size(); ++index) {
    for (const bool codes : {true, false}) {
      Fixture local;
      block::EncoderGroupWeights weights = local.weights();
      auto& matrix =
          local.ffn[fixture::kFullLayers[1]].experts[0].*expert_members[index];
      if (codes) {
        matrix.w_packed = null_bytes(matrix.w_packed);
      } else {
        matrix.scale_b = null_bytes(matrix.scale_b);
      }
      bool rejected = false;
      try {
        (void)create_with(weights, local, 4);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, std::string(expert_names[index]) +
                            (codes ? " codes" : " scales") +
                            " were not rejected at construction");
    }
  }
}

void expert_descriptor_tables_are_copied() {
  Fixture material;
  block::EncoderGroupWeights weights = material.weights();
  std::array<std::vector<core::RoutedExpert>, kLayers> tables;
  const auto bind = [&tables](std::size_t layer,
                              std::span<const core::RoutedExpert> source) {
    tables[layer].assign(source.begin(), source.end());
    return std::span<const core::RoutedExpert>(tables[layer]);
  };

  for (std::size_t layer = 0; layer < 2; ++layer) {
    weights.swa[layer].ffn.experts =
        bind(layer, weights.swa[layer].ffn.experts);
  }
  for (std::size_t index = 0; index < 3; ++index) {
    const std::size_t layer = fixture::kFullLayers[index];
    weights.full[index].ffn.experts =
        bind(layer, weights.full[index].ffn.experts);
  }
  for (std::size_t index = 0; index < 15; ++index) {
    const std::size_t layer = fixture::kReuseLayers[index];
    weights.reuse[index].ffn.experts =
        bind(layer, weights.reuse[index].ffn.experts);
  }

  std::unique_ptr<Session> session = create_with(weights, material, 4);
  for (auto& experts : tables) {
    for (auto& expert : experts) {
      expert = {};
    }
  }
  weights = {};

  const std::vector<std::uint16_t> residual = residual_input();
  const std::array<std::uint32_t, kH> pre = pre_input();
  const attn::EngramRows rows = material.rows();
  (void)session->step({residual, pre, rows, rows});
  require(session->next_position() == 1,
          "copied expert descriptors did not allow a normal step");
  require(session->valid(),
          "copied expert descriptors invalidated the session");
}

void layer_wiring_and_borrow_identity() {
  Fixture material;
  const std::uint32_t capacity = 8;
  auto session = create(material, capacity);
  const std::vector<std::uint16_t> residual = residual_input();
  const std::array<std::uint32_t, kH> pre = pre_input();
  const attn::EngramRows rows = material.rows();
  for (std::uint32_t step = 0; step < 4; ++step) {
    (void)session->step({residual, pre, rows, rows});
  }
  require(session->next_position() == 4, "four steps did not advance");

  const Observation observation = Access::observe(*session);
  require(observation.layers.size() == kLayers,
          "observation layer count does not match the fixed group");
  const std::uint32_t visible = 4 / 2;
  for (std::size_t layer = 0; layer < kLayers; ++layer) {
    const LayerObservation& observed = observation.layers[layer];
    require(observed.layer_index == layer,
            "observation layer index does not match the fixed order");
    require(observed.next_position == 4,
            "observed layer did not reach the group position");
    require(observed.residual_bf16.size() == kH * kD,
            "observed layer residual has the wrong length");
    require(observed.current_kv_bf16.size() ==
                (layer < 2 ? kSwaHeadDim : kR2HeadDim),
            "observed layer current KV has the wrong length");
    require(observed.collapsed_bf16.size() == kD,
            "observed layer collapsed value has the wrong length");
    require(observed.normalized_bf16.size() == kD,
            "observed layer normalized value has the wrong length");
    const std::size_t head_dim = layer < 2 ? kSwaHeadDim : kR2HeadDim;
    require(observed.swa_bf16.size() == 4 * head_dim,
            "observed layer window has the wrong length");
    for (const std::uint16_t value : observed.residual_bf16) {
      require(finite_bf16(value), "observed layer residual is not finite");
    }
    for (const std::uint16_t value : observed.current_kv_bf16) {
      require(finite_bf16(value), "observed layer current KV is not finite");
    }
    if (layer >= 2) {
      check_selection(observed.selected, visible);
    } else {
      require(observed.selected.empty(),
              "SWA layer unexpectedly published a selection");
    }
  }

  require(!observation.engram1_residual_bf16.empty(),
          "layer.1 Engram output was not observed");
  require(!observation.engram14_residual_bf16.empty(),
          "layer.14 Engram output was not observed");

  for (std::size_t index = 0; index < 3; ++index) {
    const std::size_t layer = fixture::kFullLayers[index];
    require(observation.layers[layer].selected.size() == visible,
            "Full layer selection has the wrong length");
    require(observation.full[index].next_position == 4,
            "Full layer observation has the wrong position");
    require(observation.full[index].main_packed.size() ==
                visible * (kR2HeadDim / 2),
            "Full layer main packed prefix has the wrong length");
    require(observation.full[index].main_scales.size() ==
                visible * (kR2HeadDim / 16),
            "Full layer main scale prefix has the wrong length");
    require(observation.full[index].index_packed.size() ==
                visible * (fixture::kR2IndexDim / 2),
            "Full layer index packed prefix has the wrong length");
    require(observation.full[index].index_scales.size() ==
                visible * (fixture::kR2IndexDim / 32),
            "Full layer index scale prefix has the wrong length");
    require(same_source(observation.full[index].selected,
                        observation.layers[layer].selected),
            "Full observation does not expose its own selection");
  }
  for (std::size_t left = 0; left < 3; ++left) {
    for (std::size_t right = left + 1; right < 3; ++right) {
      require(observation.full[left].main_packed.data() !=
                  observation.full[right].main_packed.data(),
              "Full layers share one compressed history");
    }
  }

  for (std::size_t index = 0; index < 15; ++index) {
    const std::size_t layer = fixture::kReuseLayers[index];
    const std::size_t group = fixture::group_full_index(layer);
    const LayerObservation& observed = observation.layers[layer];
    require(same_source(observed.selected,
                        observation.full[group].selected),
            "Reuse layer did not borrow the group Full selection");
    const auto& borrow = observation.reuse_borrow[index];
    require(borrow.main_packed.data() ==
                observation.full[group].main_packed.data(),
            "Reuse layer did not borrow the group Full main prefix");
    require(borrow.main_packed.size() ==
                visible * (kR2HeadDim / 2),
            "Reuse layer borrowed the wrong main prefix length");
    require(borrow.main_scales.data() ==
                observation.full[group].main_scales.data(),
            "Reuse layer did not borrow the group Full scale prefix");
    require(observed.swa_bf16.data() !=
                observation.layers[fixture::kFullLayers[group]].swa_bf16.data(),
            "Reuse layer shares the group Full window");
  }
}

void engram_table_identities_and_tail_rows() {
  Fixture material;
  const std::vector<std::uint16_t> residual = residual_input();
  const std::array<std::uint32_t, kH> pre = pre_input();
  const attn::EngramRows source = material.rows();

  {
    auto session = create(material, 2);
    std::vector<std::int64_t> layer1_ids(source.hash_ids.begin(),
                                          source.hash_ids.end());
    std::vector<std::int64_t> layer14_ids(source.hash_ids.begin(),
                                          source.hash_ids.end());
    layer1_ids[0] = static_cast<std::int64_t>(
        attn::detail::kEngramLayer1TableRows - 1);
    layer14_ids[0] = static_cast<std::int64_t>(
        attn::detail::kEngramLayer14TableRows - 1);
    attn::EngramRows layer1 = source;
    attn::EngramRows layer14 = source;
    layer1.hash_ids = layer1_ids;
    layer14.hash_ids = layer14_ids;
    (void)session->step({residual, pre, layer1, layer14});
    require(session->next_position() == 1,
            "legal Engram tail row did not allow a step");
    require(session->valid(), "legal Engram tail row invalidated the session");
  }

  auto session = create(material, 2);
  const auto expect_rejected = [&](const attn::EngramRows& layer1,
                                   const attn::EngramRows& layer14,
                                   std::string_view label) {
    bool rejected = false;
    try {
      (void)session->step({residual, pre, layer1, layer14});
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    require(rejected, std::string(label) + " was not rejected");
    require(session->valid(),
            std::string(label) + " invalidated the session");
    require(session->next_position() == 0,
            std::string(label) + " advanced the session");
  };

  {
    std::vector<std::int64_t> ids(source.hash_ids.begin(),
                                  source.hash_ids.end());
    ids[0] = static_cast<std::int64_t>(
        attn::detail::kEngramLayer14TableRows - 1);
    attn::EngramRows layer1 = source;
    layer1.hash_ids = ids;
    expect_rejected(layer1, source, "layer.1 row outside its table");
  }
  {
    std::vector<std::int64_t> ids(source.hash_ids.begin(),
                                  source.hash_ids.end());
    ids[0] = static_cast<std::int64_t>(
        attn::detail::kEngramLayer14TableRows);
    attn::EngramRows layer14 = source;
    layer14.hash_ids = ids;
    expect_rejected(source, layer14, "layer.14 row outside its table");
  }
}

void check_failure_layer_positions(std::size_t failing_layer) {
  Fixture material;
  material.make_ffn_overflow(failing_layer);
  auto session = create(material, 4);
  require(session->valid(), "constructor rejected finite overflow weights");
  const std::vector<std::uint16_t> residual = residual_input();
  const std::array<std::uint32_t, kH> pre = pre_input();
  const attn::EngramRows rows = material.rows();

  bool failed = false;
  try {
    (void)session->step({residual, pre, rows, rows});
  } catch (const std::exception&) {
    failed = true;
  }
  require(failed, "numeric overflow did not fail the step");
  require(!session->valid(), "numeric failure did not invalidate the session");
  require(session->next_position() == 0,
          "failed step published the group position");

  const std::vector<std::uint32_t> positions =
      Access::layer_positions(*session);
  require(positions.size() == kLayers,
          "failed session did not report every layer position");
  for (std::size_t layer = 0; layer < kLayers; ++layer) {
    const std::uint32_t expected = layer < failing_layer ? 1u : 0u;
    require(positions[layer] == expected,
            "failed step published the wrong per-layer position");
  }

  bool rejected = false;
  try {
    (void)session->step({residual, pre, rows, rows});
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, "invalid session accepted another step");
  require(!session->valid(), "rejected step restored the invalid session");
}

// P0082: the bound FFN behind this pair shares the public expert row dispatcher.
// Fixed weights and one-step input must stay bitwise identical to serial for
// every worker split, including counts above the 32 output rows.
void row_parallel_matches_serial() {
  const char* configured_projection = std::getenv("DF_PROJECTION_ROW_PARALLEL");
  const bool had_projection = configured_projection != nullptr;
  const std::string saved_projection = had_projection ? configured_projection : "";
  require(unsetenv("DF_PROJECTION_ROW_PARALLEL") == 0,
          "cannot isolate the expert row-parallel environment");
  Fixture material;
  const block::EncoderGroupWeights weights = material.weights();
  const block::detail::EncoderPairWeights pair{
      weights.engram14, weights.full[2], weights.reuse[10]};
  const std::vector<std::uint16_t> residual = residual_input();
  const std::array<std::uint32_t, kH> pre = pre_input();
  const block::EncoderGroupInput input{residual, pre, {}, material.rows()};

  struct Run {
    std::vector<std::byte> bytes;
    df_test::ThreadProbeReport probe;
  };
  const auto run = [&](const char* workers) {
    if (workers == nullptr) {
      require(unsetenv("DF_EXPERT_ROW_PARALLEL") == 0 &&
                  unsetenv("DF_EXPERT_ROW_WORKERS") == 0,
              "cannot clear the row-parallel environment");
    } else {
      require(setenv("DF_EXPERT_ROW_PARALLEL", "1", 1) == 0 &&
                  setenv("DF_EXPERT_ROW_WORKERS", workers, 1) == 0,
              "cannot set the row-parallel environment");
    }
    auto session = Access::create_pair(pair, 1, material.shape(), kMaxPrecision);
    df_test::thread_probe_reset();
    const block::EncoderGroupStepResult step = session->step(input);
    const df_test::ThreadProbeReport probe = df_test::thread_probe_report();
    const Observation observation = Access::observe(*session);
    std::vector<std::byte> bytes;
    const auto append = [&bytes](auto values) {
      if (values.empty()) return;
      const auto raw = std::as_bytes(values);
      bytes.insert(bytes.end(), raw.begin(), raw.end());
    };
    const auto append_scalar = [&bytes](auto value) {
      const auto raw = std::as_bytes(std::span<const decltype(value)>(&value, 1));
      bytes.insert(bytes.end(), raw.begin(), raw.end());
    };
    append(step.residual_bf16);
    append(std::span<const std::uint32_t>(step.next_pre_bits));
    for (const LayerObservation& layer : observation.layers) {
      append_scalar(layer.layer_index);
      append_scalar(layer.next_position);
      append(layer.residual_bf16);
      append(layer.current_kv_bf16);
      append(layer.swa_bf16);
      append(layer.collapsed_bf16);
      append(layer.normalized_bf16);
      append(std::span<const std::uint32_t>(layer.next_pre_bits));
      append(layer.selected);
    }
    for (const auto& full : observation.full) {
      append_scalar(full.next_position);
      append(full.pending_kv_bits);
      append(full.pending_score_bits);
      append(full.main_packed);
      append(full.main_scales);
      append(full.index_packed);
      append(full.index_scales);
      append(full.selected);
    }
    for (const auto& borrow : observation.reuse_borrow) {
      append(borrow.main_packed);
      append(borrow.main_scales);
    }
    append(observation.engram1_residual_bf16);
    append(observation.engram14_residual_bf16);
    return Run{std::move(bytes), probe};
  };

  const Run serial = run(nullptr);
  require(!serial.bytes.empty(), "serial pair snapshot is empty");
  require(serial.probe.attempts == 0,
          "serial row dispatch created a worker thread");
  for (const char* workers : {static_cast<const char*>(nullptr), "1", "2", "3", "5", "256"}) {
    const Run parallel = run(workers);
    const bool enabled = workers != nullptr && std::string_view(workers) != "1";
    require(parallel.bytes == serial.bytes,
            std::string("row-parallel pair step differs at workers=") +
                (workers == nullptr ? "unset" : workers));
    if (enabled) {
      require(parallel.probe.created > 0 &&
                  parallel.probe.started == parallel.probe.created &&
                  parallel.probe.finished == parallel.probe.created &&
                  parallel.probe.failed == 0 &&
                  parallel.probe.create_env_mismatch == 0 &&
                  parallel.probe.end_env_mismatch == 0 &&
                  parallel.probe.status_flags_changed == 0,
              std::string("row workers did not run at workers=") + workers);
    } else {
      require(parallel.probe.attempts == 0,
              std::string("effective-serial dispatch created a worker at workers=") +
                  (workers == nullptr ? "unset" : workers));
    }
  }
  require(unsetenv("DF_EXPERT_ROW_PARALLEL") == 0 &&
              unsetenv("DF_EXPERT_ROW_WORKERS") == 0,
          "cannot restore serial row dispatch");
  if (had_projection) {
    require(setenv("DF_PROJECTION_ROW_PARALLEL", saved_projection.c_str(), 1) == 0,
            "cannot restore the projection row-parallel environment");
  }
}

// P0077 fixed pair: eight MXCSR controls and one default sticky-set probe across
// success, input/capacity rejection and independent Full/Reuse FFN failures.
void environment_modes() {
  constexpr std::array<unsigned, 9> settings{
      0x1F80u, 0x5F80u, 0x3F80u, 0x7F80u, 0x9F80u,
      0x1FC0u, 0x9FC0u, 0x1B80u, 0x1FBFu};
  const auto with_csr = [](unsigned setting, auto call) {
    const unsigned saved = _mm_getcsr();
    _mm_setcsr(setting);
    const auto check = [&] {
      const bool unchanged = _mm_getcsr() == setting;
      _mm_setcsr(saved);
      require(unchanged, "encoder pair call changed MXCSR");
    };
    try {
      call();
    } catch (...) {
      check();
      throw;
    }
    check();
  };

  Fixture material;
  const block::EncoderGroupWeights weights = material.weights();
  const block::detail::EncoderPairWeights pair{
      weights.engram14, weights.full[2], weights.reuse[10]};
  const auto create_pair = [&](block::detail::EncoderPairWeights bound) {
    return Access::create_pair(bound, 1, material.shape(), kMaxPrecision);
  };
  const std::vector<std::uint16_t> residual = residual_input();
  const std::array<std::uint32_t, kH> pre = pre_input();
  const block::EncoderGroupInput input{residual, pre, {}, material.rows()};
  block::EncoderGroupInput null_input = input;
  null_input.residual_bf16 = std::span<const std::uint16_t>(
      static_cast<const std::uint16_t*>(nullptr), residual.size());
  std::array<std::uint32_t, core::kMhcMixCount * kH * kD> overflow_fn;
  overflow_fn.fill(0x7F7FFFFFu);
  std::vector<std::uint16_t> baseline_residual;
  std::array<std::uint32_t, kH> baseline_pre{};

  for (const unsigned setting : settings) {
    auto session = create_pair(pair);
    bool rejected = false;
    with_csr(setting, [&] {
      try {
        (void)session->step(null_input);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
    });
    require(rejected && session->valid() && session->next_position() == 0,
            "environment input rejection damaged the pair session");

    block::EncoderGroupStepResult result{};
    with_csr(setting, [&] { result = session->step(input); });
    require(session->valid() && session->next_position() == 1,
            "environment success did not advance the pair session");
    if (baseline_residual.empty()) {
      baseline_residual.assign(result.residual_bf16.begin(),
                               result.residual_bf16.end());
      baseline_pre = result.next_pre_bits;
    }
    require(std::equal(result.residual_bf16.begin(), result.residual_bf16.end(),
                       baseline_residual.begin(), baseline_residual.end()) &&
                result.next_pre_bits == baseline_pre,
            "pair result depends on MXCSR");

    rejected = false;
    with_csr(setting, [&] {
      try {
        (void)session->step(input);
      } catch (const std::out_of_range&) {
        rejected = true;
      }
    });
    require(rejected && session->valid() && session->next_position() == 1,
            "environment capacity rejection damaged the pair session");

    for (const std::size_t failing_layer : {14u, 15u}) {
      auto failing_pair = pair;
      auto& ffn = failing_layer == 14 ? failing_pair.full14.ffn
                                      : failing_pair.reuse15.ffn;
      ffn.hc.fn_bits = overflow_fn;
      auto failing = create_pair(failing_pair);
      bool failed = false;
      with_csr(setting, [&] {
        try {
          (void)failing->step(input);
        } catch (const std::invalid_argument&) {
          failed = true;
        }
      });
      require(failed && !failing->valid() && failing->next_position() == 0,
              "environment FFN failure did not invalidate the pair session");
      const auto positions = Access::layer_positions(*failing);
      require(positions == std::vector<std::uint32_t>{
                               failing_layer == 14 ? 0u : 1u, 0u},
              "environment FFN failure committed the wrong layer positions");
      with_csr(setting, [&] { failing->reset(); });
      require(failing->valid() && failing->next_position() == 0,
              "environment reset did not restore the pair session");
    }
  }
}

void reset_restores_active_and_invalid_sessions() {
  Fixture material;
  auto session = create(material, 2);
  const std::vector<std::uint16_t> residual = residual_input();
  const std::array<std::uint32_t, kH> pre = pre_input();
  const attn::EngramRows rows = material.rows();
  const auto first = session->step({residual, pre, rows, rows});
  const std::vector<std::uint16_t> first_res(first.residual_bf16.begin(),
                                             first.residual_bf16.end());
  (void)session->step({residual, pre, rows, rows});
  require(session->next_position() == 2, "expected capacity-full encoder");
  session->reset();
  require(session->valid() && session->next_position() == 0,
          "reset did not restore active encoder");
  for (const auto p : Access::layer_positions(*session)) {
    require(p == 0, "reset left nonzero encoder layer position");
  }
  const auto re_first = session->step({residual, pre, rows, rows});
  require(std::equal(first_res.begin(), first_res.end(),
                     re_first.residual_bf16.begin(),
                     re_first.residual_bf16.end()) &&
              first.next_pre_bits == re_first.next_pre_bits,
          "reset encoder step differed from fresh session");

  material.make_ffn_overflow(4);
  auto failing = create(material, 2);
  bool failed = false;
  try {
    (void)failing->step({residual, pre, rows, rows});
  } catch (const std::invalid_argument&) {
    failed = true;
  }
  require(failed && !failing->valid(), "expected failure invalidation");
  failing->reset();
  require(failing->valid() && failing->next_position() == 0,
          "reset did not recover invalidated encoder");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string_view suite = argc == 1 ? "all" :
      argc == 3 && std::string_view(argv[1]) == "--suite" ? argv[2] : "";
  if (suite != "all" && suite != "contract" &&
      suite != "row_parallel" && suite != "environment") {
    std::cerr << "usage: encoder_group_contract [--suite all|contract|row_parallel|environment]\n";
    return 2;
  }
  try {
    if (suite == "all" || suite == "contract") {
      input_rejections_leave_session_usable();
      capacity_exhaustion_keeps_session_valid();
      construction_rejections();
      expert_descriptor_tables_are_copied();
      layer_wiring_and_borrow_identity();
      engram_table_identities_and_tail_rows();
      check_failure_layer_positions(kLayers - 1);
      check_failure_layer_positions(4);
      reset_restores_active_and_invalid_sessions();
    }
    if (suite == "all" || suite == "row_parallel") row_parallel_matches_serial();
    if (suite == "all" || suite == "environment") environment_modes();
  } catch (const std::exception& error) {
    std::cerr << "encoder_group_contract: " << error.what() << '\n';
    return 1;
  }
  std::cout << "encoder_group_contract: PASS\n";
  return 0;
}
