// P0085 test-only fixed-model runner. It drives the same artifact, automatic
// Engram supply and ModelSession path as df_model_run, but binds the small test
// shape through the internal access seams. The command line, stdout JSON, logits
// file and metrics schema match the production CLI byte for byte.
#include "artifact_test_shape.h"
#include "model_detail.h"

#include "model_runner.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string_view>

namespace {

namespace artifact = df::artifact;
namespace block = df::block;

struct TestFactory {
  static constexpr std::string_view name = "df_model_runner_exec";
  static constexpr std::uint32_t vocabulary = df::test::artifact::kVocabulary;

  static std::unique_ptr<artifact::ModelArtifact> create_artifact(
      const std::filesystem::path& checkpoint) {
    return artifact::detail::ModelArtifactAccess::create(
        checkpoint, df::test::artifact::test_shape());
  }

  static std::unique_ptr<block::ModelSession> create_session(
      block::ModelWeights weights, std::uint32_t capacity) {
    return block::detail::ModelAccess::create(
        weights, capacity, df::test::artifact::test_shape());
  }
};

}  // namespace

int main(int argc, char** argv) {
  return df::program::detail::run_main<TestFactory>(argc, argv);
}
