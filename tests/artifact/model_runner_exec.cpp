// Reduced-shape model runner sharing the production CLI and stdio protocol.
#include "artifact_test_shape.h"
#include "df/version_info.h"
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
  static constexpr std::string_view version_string = DF_VERSION_STRING;
  static constexpr std::string_view git_sha = DF_GIT_SHA;
  static constexpr bool git_dirty = DF_GIT_DIRTY != 0;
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
