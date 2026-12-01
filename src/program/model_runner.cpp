// P0085 fixed-model CLI entry. The shared runner owns argument handling, the
// step protocol, logits and metrics; this factory binds the production shape.
#include "model_runner.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>

namespace {

struct ProductionFactory {
  static constexpr std::string_view name = "df_model_run";
  static constexpr std::uint32_t vocabulary = 129280;

  static std::unique_ptr<df::artifact::ModelArtifact> create_artifact(
      const std::filesystem::path& checkpoint) {
    return std::make_unique<df::artifact::ModelArtifact>(checkpoint);
  }

  static std::unique_ptr<df::block::ModelSession> create_session(
      df::block::ModelWeights weights, std::uint32_t capacity) {
    return std::make_unique<df::block::ModelSession>(weights, capacity);
  }
};

}  // namespace

int main(int argc, char** argv) {
  return df::program::detail::run_main<ProductionFactory>(argc, argv);
}
