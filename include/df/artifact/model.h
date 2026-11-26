#pragma once

#include "df/attn/engram_lookup.h"
#include "df/block/model_forward.h"

#include <array>
#include <filesystem>
#include <memory>

// P0080 fixed-model checkpoint owner. Weight views remain valid and immutable
// until the artifact is destroyed; sessions borrowing them must be destroyed first.
namespace df::artifact {

namespace detail {
struct ModelArtifactAccess;
}

class ModelArtifact {
 public:
  explicit ModelArtifact(const std::filesystem::path& checkpoint);
  ~ModelArtifact();

  ModelArtifact(const ModelArtifact&) = delete;
  ModelArtifact& operator=(const ModelArtifact&) = delete;
  ModelArtifact(ModelArtifact&&) = delete;
  ModelArtifact& operator=(ModelArtifact&&) = delete;

  df::block::ModelWeights weights() const noexcept;
  std::array<df::attn::EngramTableSource, 2> engram_sources() const;

 private:
  struct Impl;
  explicit ModelArtifact(std::unique_ptr<Impl> impl);
  friend struct detail::ModelArtifactAccess;
  std::unique_ptr<Impl> impl_;
};

}  // namespace df::artifact
