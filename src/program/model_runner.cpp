// P0080 fixed-model CLI: bind the checkpoint artifact and Engram tables to a
// ModelSession, feed prompt tokens, then feed each greedy token back. Optional
// --metrics reports steady-clock phase timings and peak RSS.
#include "df/artifact/model.h"
#include "df/attn/engram_lookup.h"
#include "df/block/model_forward.h"

#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

namespace {

// docs/MODEL.md sections 1 and 2.6: fixed vocabulary and Engram token map size.
constexpr std::uint32_t kVocabulary = 129280;

constexpr std::string_view kUsage =
    "Usage: df_model_run --checkpoint DIR --engram-tables FILE\n"
    "                    --tokens ID[,ID...] --capacity N --generate N\n"
    "                    [--logits FILE] [--metrics FILE]\n"
    "\n"
    "Runs the fixed model from empty state. Each prompt token is stepped once;\n"
    "--generate N appends N greedy-feedback steps. Capacity must cover all\n"
    "steps. Token ids are decimal and must be below 129280.\n"
    "\n"
    "stdout: one JSON line per step, in step order,\n"
    "  {\"position\":P,\"token_id\":T,\"greedy_token\":G}\n"
    "where position is the model position after the step (1-based).\n"
    "--logits FILE: if given, write every step's full logits as little-endian\n"
    "uint32 bit patterns, concatenated in step order. The file must not exist.\n"
    "--metrics FILE: if given, write one JSON summary, then close it. The file\n"
    "must not exist. Schema:\n"
    "  {\"schema\":\"df_model_run.metrics/1\",\n"
    "   \"load\":{\"artifact_seconds\":S,\"lookup_init_seconds\":S,\n"
    "           \"session_init_seconds\":S,\"load_seconds\":S},\n"
    "   \"steps\":[{\"position\":P,\"phase\":\"prompt\"|\"generation\",\n"
    "             \"lookup_seconds\":S,\"model_seconds\":S,\n"
    "             \"output_seconds\":S},...],\n"
    "   \"summary\":{\"prompt_seconds\":S,\"generation_seconds\":S,\n"
    "              \"lookup_seconds\":S,\"model_seconds\":S,\n"
    "              \"total_seconds\":S,\"peak_rss_kib\":N}}\n"
    "Seconds are steady-clock wall time within the measured regions.\n"
    "load_seconds sums the three load parts; total_seconds is\n"
    "load_seconds+prompt_seconds+generation_seconds, i.e. the sum of timed\n"
    "phases, not process wall time (measure that outside the process).\n"
    "peak_rss_kib is Linux getrusage ru_maxrss.\n";

struct Options {
  std::filesystem::path checkpoint;
  std::filesystem::path engram_tables;
  std::optional<std::filesystem::path> logits;
  std::optional<std::filesystem::path> metrics;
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
       capacity_set = false, generate_set = false, logits_set = false,
       metrics_set = false;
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
    } else if (option == "--metrics") {
      if (metrics_set) usage_error("duplicate --metrics");
      options.metrics =
          std::filesystem::path(value_after(argc, argv, index, option));
      metrics_set = true;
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

// Exclusive-create output file shared by logits and the metrics summary. The
// file must not exist; every write is retried until complete.
class OutputFile {
 public:
  OutputFile(const std::filesystem::path& path, const char* what) : what_(what) {
    fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd_ == -1) {
      throw std::system_error(errno, std::generic_category(),
                              std::string("open ") + what_);
    }
  }

  ~OutputFile() {
    if (fd_ != -1) ::close(fd_);
  }

  OutputFile(const OutputFile&) = delete;
  OutputFile& operator=(const OutputFile&) = delete;

  void finish() {
    const int descriptor = fd_;
    fd_ = -1;
    if (::close(descriptor) == -1) {
      throw std::system_error(errno, std::generic_category(),
                              std::string("close ") + what_);
    }
  }

  void write(std::span<const std::uint32_t> bits) {
    static_assert(std::endian::native == std::endian::little,
                  "logits output is defined as little-endian");
    write(reinterpret_cast<const char*>(bits.data()), bits.size_bytes());
  }

  void write(std::span<const char> bytes) { write(bytes.data(), bytes.size()); }

 private:
  void write(const char* data, std::size_t bytes) {
    std::size_t written = 0;
    while (written != bytes) {
      const auto count = ::write(fd_, data + written, bytes - written);
      if (count < 0) {
        if (errno == EINTR) continue;
        throw std::system_error(errno, std::generic_category(),
                                std::string("write ") + what_);
      }
      if (count == 0) {
        throw std::runtime_error(std::string("zero-length ") + what_ + " write");
      }
      written += static_cast<std::size_t>(count);
    }
  }

  const char* what_;
  int fd_ = -1;
};

// One step's wall time split by the CLI's own boundaries; no model internals
// are instrumented.
struct StepTiming {
  std::uint32_t position = 0;
  bool generation = false;
  double lookup_seconds = 0.0;
  double model_seconds = 0.0;
  double output_seconds = 0.0;

  double total_seconds() const {
    return lookup_seconds + model_seconds + output_seconds;
  }
};

struct LoadTiming {
  double artifact_seconds = 0.0;
  double lookup_init_seconds = 0.0;
  double session_init_seconds = 0.0;

  double total_seconds() const {
    return artifact_seconds + lookup_init_seconds + session_init_seconds;
  }
};

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

// Samples the steady clock only when measurement is requested, so the default
// CLI path performs no extra clock reads.
class PhaseTimer {
 public:
  explicit PhaseTimer(bool enabled) : enabled_(enabled) { restart(); }

  void restart() {
    if (enabled_) start_ = std::chrono::steady_clock::now();
  }

  double stop() const {
    return enabled_ ? seconds_since(start_) : 0.0;
  }

 private:
  bool enabled_;
  std::chrono::steady_clock::time_point start_{};
};

// Linux ru_maxrss is in kibibytes.
std::uint64_t peak_rss_kib() {
  struct rusage usage {};
  if (::getrusage(RUSAGE_SELF, &usage) == -1) {
    throw std::system_error(errno, std::generic_category(), "getrusage");
  }
  return static_cast<std::uint64_t>(usage.ru_maxrss);
}

// Renders the summary. total_seconds is the sum of the timed load and step
// phases, excluding untimed gaps and process startup.
std::string metrics_json(const LoadTiming& load,
                         const std::vector<StepTiming>& steps,
                         std::uint64_t peak_rss) {
  double prompt_seconds = 0.0, generation_seconds = 0.0;
  double lookup_seconds = 0.0, model_seconds = 0.0;
  for (const StepTiming& step : steps) {
    (step.generation ? generation_seconds : prompt_seconds) +=
        step.total_seconds();
    lookup_seconds += step.lookup_seconds;
    model_seconds += step.model_seconds;
  }
  const double total_seconds =
      load.total_seconds() + prompt_seconds + generation_seconds;

  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::fixed << std::setprecision(9);
  out << "{\"schema\":\"df_model_run.metrics/1\"";
  out << ",\"load\":{\"artifact_seconds\":" << load.artifact_seconds
      << ",\"lookup_init_seconds\":" << load.lookup_init_seconds
      << ",\"session_init_seconds\":" << load.session_init_seconds
      << ",\"load_seconds\":" << load.total_seconds() << "}";
  out << ",\"steps\":[";
  for (std::size_t index = 0; index != steps.size(); ++index) {
    const StepTiming& step = steps[index];
    if (index != 0) out << ',';
    out << "{\"position\":" << step.position << ",\"phase\":\""
        << (step.generation ? "generation" : "prompt")
        << "\",\"lookup_seconds\":" << step.lookup_seconds
        << ",\"model_seconds\":" << step.model_seconds
        << ",\"output_seconds\":" << step.output_seconds << "}";
  }
  out << "],\"summary\":{\"prompt_seconds\":" << prompt_seconds
      << ",\"generation_seconds\":" << generation_seconds
      << ",\"lookup_seconds\":" << lookup_seconds
      << ",\"model_seconds\":" << model_seconds
      << ",\"total_seconds\":" << total_seconds
      << ",\"peak_rss_kib\":" << peak_rss << "}}\n";
  return out.str();
}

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

    // Both output files must not pre-exist; opening before load fails fast.
    std::unique_ptr<OutputFile> logits;
    if (options.logits) {
      logits = std::make_unique<OutputFile>(*options.logits, "logits file");
    }
    std::unique_ptr<OutputFile> metrics;
    if (options.metrics) {
      metrics = std::make_unique<OutputFile>(*options.metrics, "metrics file");
    }

    const bool measure = metrics != nullptr;
    LoadTiming load;
    PhaseTimer phase(measure);
    df::artifact::ModelArtifact artifact(options.checkpoint);
    load.artifact_seconds = phase.stop();
    phase.restart();
    df::attn::EngramLookup lookup(options.engram_tables,
                                  artifact.engram_sources());
    load.lookup_init_seconds = phase.stop();
    phase.restart();
    df::block::ModelSession session(artifact.weights(), options.capacity);
    load.session_init_seconds = phase.stop();

    const std::uint64_t prompt_steps = options.tokens.size();
    const std::uint64_t steps = prompt_steps + options.generate;
    std::uint32_t token = 0;
    std::uint32_t greedy = 0;
    std::vector<StepTiming> timings;
    if (measure) timings.reserve(static_cast<std::size_t>(steps));
    for (std::uint64_t step = 0; step != steps; ++step) {
      token = step < prompt_steps ? options.tokens[step] : greedy;
      StepTiming timing;
      timing.generation = step >= prompt_steps;

      PhaseTimer lookup_timer(measure);
      const std::array<df::attn::EngramRows, 2> rows = lookup.step(token);
      timing.lookup_seconds = lookup_timer.stop();

      PhaseTimer model_timer(measure);
      const df::block::ModelStepResult result =
          session.step({token, rows[0], rows[1]});
      timing.model_seconds = model_timer.stop();
      greedy = result.greedy_token;

      PhaseTimer output_timer(measure);
      const std::uint32_t position = session.next_position();
      emit_step(position, token, greedy);
      if (logits) logits->write(result.logits_bits);
      timing.output_seconds = output_timer.stop();

      if (measure) {
        timing.position = position;
        timings.push_back(timing);
      }
    }
    if (metrics) {
      const std::string json = metrics_json(load, timings, peak_rss_kib());
      metrics->write(std::span<const char>(json.data(), json.size()));
      metrics->finish();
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
