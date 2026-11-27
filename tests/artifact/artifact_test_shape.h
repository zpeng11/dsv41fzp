#pragma once

#include "encoder_group_detail.h"
#include "model_forward_detail.h"

// P0080 shared small shape. All trunk dimensions follow the accepted P0078
// model fixture; SWA stays at the model's 64 heads x 512; Engram keeps the
// model's C=24, J=256 and real table row counts so the public lookup needs no
// slicing and the sparse fixtures stay small.
namespace df::test::artifact {

namespace block = df::block;
namespace attn = df::attn;

inline constexpr std::size_t kD = 32;
inline constexpr std::size_t kR = 32;
inline constexpr std::size_t kA = 2;
inline constexpr std::size_t kL = 64;
inline constexpr std::size_t kG = 2;
inline constexpr std::size_t kO = 32;
inline constexpr std::size_t kSwaHeads = 64;
inline constexpr std::size_t kSwaHeadDim = 512;
inline constexpr std::size_t kSwaGroups = 8;
inline constexpr std::size_t kIndexHeads = 2;
inline constexpr std::size_t kIndexDim = 64;
inline constexpr std::size_t kIntermediate = 32;
inline constexpr std::size_t kExperts = 8;
inline constexpr std::size_t kC = 24;
inline constexpr std::size_t kJ = 256;
inline constexpr std::size_t kVocabulary = 32;
// P0083 schedule: two prompt tokens plus two greedy feedback steps.
inline constexpr std::size_t kSteps = 4;

inline block::detail::ModelShape test_shape() {
  return {
      {{kD, kR, kSwaHeads, kSwaHeadDim, kSwaGroups, kO},
       {kD, kR, kA, kL, kG, kO, kIndexHeads, kIndexDim},
       {kD, kR, kA, kL, kG, kO},
       {kD, kC, kJ, attn::detail::EngramTableIdentity::layer1},
       kIntermediate,
       kExperts},
      {kD, kR, kA, kL, kG, kO, kIndexHeads, kIndexDim},
      kVocabulary};
}

}  // namespace df::test::artifact
