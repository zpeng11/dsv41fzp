// P0080 fixed-model CLI: bind the checkpoint artifact and Engram tables to a
// ModelSession, feed prompt tokens, then feed each greedy token back.
#include "df/artifact/model.h"
#include "df/attn/engram_lookup.h"
#include "df/block/model_forward.h"

#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace {

// docs/MODEL.md sections 1 and 2.6: fixed vocabulary and Engram token map size.
constexpr std::uint32_t kVocabulary = 129280;

constexpr std::string_view kUsage =
    "Usage: df_model_run --checkpoint DIR --engram-tables FILE\n"
    "                    --tokens ID[,ID...] --capacity N --generate N\n"
    "                    [--logits FILE]\n"
    "\n"
    "Runs the fixed model from empty state. Each prompt token is stepped once;\n"
    "--generate N appends N greedy-feedback steps. Capacity must cover all\n"
    "steps. Token ids are decimal and must be below 129280.\n"
    "\n"
    "stdout: one JSON line per step, in step order,\n"
    "  {\"position\":P,\"token_id\":T,\"greedy_token\":G}\n"
    "where position is the model position after the step (1-based).\n"
    "--logits FILE: if given, write every step's full logits as little-endian\n"
    "uint32 bit patterns, concatenated in step order. The file must not exist.\n";

struct Options {
  std::filesystem::path checkpoint;
  std::filesystem::path engram_tables;
  std::optional<std::filesystem::path> logits;
  std::vector<std::uint32_t> tokens;
  std::uint32_t capacity = 0;
  std::uint64_t generate = 0;
};

[[noreturn]] void usage_error(const std::string& message) {
  throw std::invalid_argument(message + "; run --help for usage");
}

std::string_view value_after(int argc, char** argv, int& index,
                             std::string_view option) {
  if (index + 1 >= argc) {
    usage_error("missing value for " + std::string(option));
  }
  const std::string_view value(argv[++index]);
  if (value.empty()) {
    usage_error("empty value for " + std::string(option));
  }
  return value;
}

std::uint64_t parse_unsigned(std::string_view text, std::string_view name) {
  std::uint64_t value = 0;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value, 10);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
    usage_error("invalid unsigned decimal for " + std::string(name));
  }
  return value;
}

std::vector<std::uint32_t> parse_tokens(std::string_view text) {
  std::vector<std::uint32_t> tokens;
  while (true) {
    const auto comma = text.find(',');
    const std::string_view item = text.substr(0, comma);
    if (item.empty()) usage_error("empty token id in --tokens");
    const std::uint64_t parsed = parse_unsigned(item, "--tokens");
    if (parsed >= kVocabulary) {
      usage_error("token id " + std::to_string(parsed) +
                  " is outside the vocabulary");
    }
    tokens.push_back(static_cast<std::uint32_t>(parsed));
    if (comma == std::string_view::npos) break;
    text.remove_prefix(comma + 1);
  }
  return tokens;
}

Options parse_options(int argc, char** argv) {
  Options options;
  bool checkpoint_set = false, engram_set = false, tokens_set = false,
       capacity_set = false, generate_set = false, logits_set = false;
  for (int index = 1; index < argc; ++index) {
    const std::string_view option(argv[index]);
    if (option == "--checkpoint") {
      if (checkpoint_set) usage_error("duplicate --checkpoint");
      options.checkpoint = value_after(argc, argv, index, option);
      checkpoint_set = true;
    } else if (option == "--engram-tables") {
      if (engram_set) usage_error("duplicate --engram-tables");
      options.engram_tables = value_after(argc, argv, index, option);
      engram_set = true;
    } else if (option == "--tokens") {
      if (tokens_set) usage_error("duplicate --tokens");
      options.tokens = parse_tokens(value_after(argc, argv, index, option));
      tokens_set = true;
    } else if (option == "--capacity") {
      if (capacity_set) usage_error("duplicate --capacity");
      const std::uint64_t capacity =
          parse_unsigned(value_after(argc, argv, index, option), option);
      if (capacity == 0) usage_error("--capacity must be at least 1");
      if (capacity > std::numeric_limits<std::uint32_t>::max()) {
        usage_error("--capacity exceeds the model limit");
      }
      options.capacity = static_cast<std::uint32_t>(capacity);
      capacity_set = true;
    } else if (option == "--generate") {
      if (generate_set) usage_error("duplicate --generate");
      options.generate =
          parse_unsigned(value_after(argc, argv, index, option), option);
      generate_set = true;
    } else if (option == "--logits") {
      if (logits_set) usage_error("duplicate --logits");
      options.logits =
          std::filesystem::path(value_after(argc, argv, index, option));
      logits_set = true;
    } else {
      usage_error("unknown argument " + std::string(option));
    }
  }
  if (!checkpoint_set) usage_error("missing --checkpoint");
  if (!engram_set) usage_error("missing --engram-tables");
  if (!tokens_set) usage_error("missing --tokens");
  if (!capacity_set) usage_error("missing --capacity");
  if (!generate_set) usage_error("missing --generate");

  const std::uint64_t prompt_steps = options.tokens.size();
  if (options.generate > std::numeric_limits<std::uint64_t>::max() - prompt_steps) {
    usage_error("step count overflows");
  }
  const std::uint64_t steps = prompt_steps + options.generate;
  if (steps > options.capacity) {
    usage_error("--capacity " + std::to_string(options.capacity) +
                " cannot hold " + std::to_string(steps) + " steps");
  }
  return options;
}

class LogitsWriter {
 public:
  explicit LogitsWriter(const std::filesystem::path& path) {
    fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd_ == -1) {
      throw std::system_error(errno, std::generic_category(),
                              "open logits file");
    }
  }

  ~LogitsWriter() {
    if (fd_ != -1) ::close(fd_);
  }

  LogitsWriter(const LogitsWriter&) = delete;
  LogitsWriter& operator=(const LogitsWriter&) = delete;

  void finish() {
    const int descriptor = fd_;
    fd_ = -1;
    if (::close(descriptor) == -1) {
      throw std::system_error(errno, std::generic_category(), "close logits file");
    }
  }

  void write(std::span<const std::uint32_t> bits) {
    static_assert(std::endian::native == std::endian::little,
                  "logits output is defined as little-endian");
    const auto* data = reinterpret_cast<const char*>(bits.data());
    std::size_t written = 0;
    const std::size_t bytes = bits.size_bytes();
    while (written != bytes) {
      const auto count = ::write(fd_, data + written, bytes - written);
      if (count < 0) {
        if (errno == EINTR) continue;
        throw std::system_error(errno, std::generic_category(),
                                "write logits file");
      }
      if (count == 0) throw std::runtime_error("zero-length logits write");
      written += static_cast<std::size_t>(count);
    }
  }

 private:
  int fd_ = -1;
};

void emit_step(std::uint32_t position, std::uint32_t token,
               std::uint32_t greedy) {
  std::cout << "{\"position\":" << position << ",\"token_id\":" << token
            << ",\"greedy_token\":" << greedy << "}\n"
            << std::flush;
  if (!std::cout) throw std::runtime_error("stdout write failed");
}

}  // namespace

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  try {
    if (argc == 1) usage_error("missing arguments");
    for (int index = 1; index < argc; ++index) {
      const std::string_view argument(argv[index]);
      if (argument == "--help" || argument == "-h") {
        std::cout << kUsage;
        return 0;
      }
    }
    const Options options = parse_options(argc, argv);

    std::unique_ptr<LogitsWriter> logits;
    if (options.logits) logits = std::make_unique<LogitsWriter>(*options.logits);

    df::artifact::ModelArtifact artifact(options.checkpoint);
    df::attn::EngramLookup lookup(options.engram_tables,
                                  artifact.engram_sources());
    df::block::ModelSession session(artifact.weights(), options.capacity);

    const std::uint64_t prompt_steps = options.tokens.size();
    const std::uint64_t steps = prompt_steps + options.generate;
    std::uint32_t token = 0;
    std::uint32_t greedy = 0;
    for (std::uint64_t step = 0; step != steps; ++step) {
      token = step < prompt_steps ? options.tokens[step] : greedy;
      const std::array<df::attn::EngramRows, 2> rows = lookup.step(token);
      const df::block::ModelStepResult result =
          session.step({token, rows[0], rows[1]});
      greedy = result.greedy_token;
      emit_step(session.next_position(), token, greedy);
      if (logits) logits->write(result.logits_bits);
    }
    if (logits) logits->finish();
  } catch (const std::exception& error) {
    std::cerr << "df_model_run: " << error.what() << '\n';
    return 1;
  } catch (...) {
    std::cerr << "df_model_run: unknown failure\n";
    return 1;
  }
  return 0;
}
