// P0080 artifact boundary: one target for the public entry and the internal
// small-shape access. It checks loader rejection of missing, wrong-shape and
// unreadable inputs, then binding and ownership of a valid artifact: borrowed
// views keep their payload until the artifact is destroyed, repeated weight
// queries alias the same mapping, and the two Engram sources stay readable.
#include "artifact_test_shape.h"
#include "model_detail.h"

#include "df/artifact/model.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

namespace artifact = df::artifact;

constexpr std::size_t kD = df::test::artifact::kD;
constexpr std::size_t kVocabulary = df::test::artifact::kVocabulary;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <class Function>
void rejects(Function&& function) {
  bool rejected = false;
  try {
    function();
  } catch (const std::exception&) {
    rejected = true;
  }
  require(rejected, "expected the artifact loader to reject the input");
}

std::vector<std::uint8_t> hex_bytes(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0)
    throw std::invalid_argument("--probe must be nonempty even-length hex");
  std::vector<std::uint8_t> bytes;
  bytes.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    unsigned value = 0;
    const auto part = text.substr(index, 2);
    for (const char digit : part) {
      value <<= 4;
      if (digit >= '0' && digit <= '9') value |= static_cast<unsigned>(digit - '0');
      else if (digit >= 'a' && digit <= 'f') value |= static_cast<unsigned>(digit - 'a' + 10);
      else throw std::invalid_argument("--probe is not lowercase hex");
    }
    bytes.push_back(static_cast<std::uint8_t>(value));
  }
  return bytes;
}

std::string_view value_after(int argc, char** argv, int& index,
                             std::string_view option) {
  if (index + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(option));
  return argv[++index];
}

struct Options {
  std::filesystem::path valid, missing, wrong_shape, empty, file;
  std::vector<std::uint8_t> probe;
  bool valid_set = false, missing_set = false, wrong_shape_set = false,
       empty_set = false, file_set = false, probe_set = false;
};

Options parse(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string_view option(argv[index]);
    const auto take = [&] { return std::filesystem::path(value_after(argc, argv, index, option)); };
    if (option == "--valid") { options.valid = take(); options.valid_set = true; }
    else if (option == "--missing") { options.missing = take(); options.missing_set = true; }
    else if (option == "--wrong-shape") { options.wrong_shape = take(); options.wrong_shape_set = true; }
    else if (option == "--empty") { options.empty = take(); options.empty_set = true; }
    else if (option == "--file") { options.file = take(); options.file_set = true; }
    else if (option == "--probe") { options.probe = hex_bytes(value_after(argc, argv, index, option)); options.probe_set = true; }
    else throw std::invalid_argument("unknown argument " + std::string(option));
  }
  require(options.valid_set && options.missing_set && options.wrong_shape_set &&
              options.empty_set && options.file_set && options.probe_set,
          "every contract input must be supplied");
  return options;
}

void public_boundary(const Options& options) {
  rejects([&] { artifact::ModelArtifact rejected(options.empty); });
  rejects([&] { artifact::ModelArtifact rejected(options.file); });
}

void loader_errors(const Options& options) {
  const auto shape = df::test::artifact::test_shape();
  rejects([&] { (void)artifact::detail::ModelArtifactAccess::create(options.missing, shape); });
  rejects([&] { (void)artifact::detail::ModelArtifactAccess::create(options.wrong_shape, shape); });
  rejects([&] { (void)artifact::detail::ModelArtifactAccess::create(options.empty, shape); });
  rejects([&] { (void)artifact::detail::ModelArtifactAccess::create(options.file, shape); });
  rejects([&] { (void)artifact::detail::ModelArtifactAccess::create(options.valid / "absent", shape); });
}

void binding_and_ownership(const Options& options) {
  const auto shape = df::test::artifact::test_shape();
  auto loaded = artifact::detail::ModelArtifactAccess::create(options.valid, shape);
  require(loaded != nullptr, "valid artifact did not load");

  const df::block::ModelWeights weights = loaded->weights();
  require(weights.embedding_bf16.size() == kVocabulary * kD, "embedding extent");
  require(weights.norm_bf16.size() == kD, "norm extent");
  require(weights.head_bf16.size() == kVocabulary * kD, "head extent");
  require(weights.embedding_bf16.data() != nullptr, "embedding view is null");
  require(options.probe.size() <= weights.embedding_bf16.size() * 2,
          "probe longer than the embedding");
  require(std::memcmp(weights.embedding_bf16.data(), options.probe.data(),
                      options.probe.size()) == 0,
          "embedding view does not borrow the checkpoint payload");

  const df::block::ModelWeights again = loaded->weights();
  require(again.embedding_bf16.data() == weights.embedding_bf16.data() &&
              again.norm_bf16.data() == weights.norm_bf16.data() &&
              again.head_bf16.data() == weights.head_bf16.data(),
          "repeated weight queries do not alias the same mapping");

  const auto sources = loaded->engram_sources();
  for (const auto& source : sources) {
    require(std::filesystem::is_regular_file(source.path),
            "Engram source is not a readable file");
    require(source.codes_offset != source.scales_offset,
            "Engram code and scale intervals are identical");
    const std::uint64_t size = std::filesystem::file_size(source.path);
    require(size > source.codes_offset || size > source.scales_offset,
            "Engram source interval leaves its file");
  }

  require(std::memcmp(weights.embedding_bf16.data(), options.probe.data(),
                      options.probe.size()) == 0,
          "earlier rejected loads damaged the valid mapping");
}

}  // namespace

int main(int argc, char** argv) {
  static_assert(!std::is_copy_constructible_v<artifact::ModelArtifact> &&
                    !std::is_move_constructible_v<artifact::ModelArtifact> &&
                    !std::is_copy_assignable_v<artifact::ModelArtifact> &&
                    !std::is_move_assignable_v<artifact::ModelArtifact>,
                "ModelArtifact must stay pinned to its checkpoint mapping");
  try {
    const Options options = parse(argc, argv);
    public_boundary(options);
    loader_errors(options);
    binding_and_ownership(options);
  } catch (const std::exception& error) {
    std::cerr << "model_artifact_contract: " << error.what() << '\n';
    return 1;
  }
  std::cout << "model_artifact_contract: PASS\n";
  return 0;
}
