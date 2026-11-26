#pragma once

#include "df/artifact/model.h"

#include "../block/model_forward_detail.h"

#include <filesystem>
#include <memory>

// P0080 reduced-shape binding used by the artifact consumer tests. The shape
// port only narrows the model dimensions; the Engram tables stay at their
// production row counts and 256 columns.
namespace df::artifact::detail {

struct ModelArtifactAccess {
  static std::unique_ptr<ModelArtifact> create(
      const std::filesystem::path& checkpoint,
      df::block::detail::ModelShape shape);
};

}  // namespace df::artifact::detail
