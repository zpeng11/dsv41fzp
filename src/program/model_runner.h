#pragma once

#include "df/artifact/model.h"
#include "df/attn/engram_lookup.h"
#include "df/block/model_forward.h"

#include "../profile.h"
#include "sampler.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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

// Shared fixed-model CLI and persistent stdio runner. The factory binds the
// executable name, vocabulary, version metadata and artifact/session creation
// so production and test-shape binaries share one protocol implementation.
namespace df::program {
namespace detail {

struct Options {
  bool serve_stdio = false;
  std::filesystem::path checkpoint;
  std::filesystem::path engram_tables;
  std::optional<std::filesystem::path> logits;
  std::optional<std::filesystem::path> metrics;
  std::vector<std::uint32_t> tokens;
  std::vector<std::uint32_t> stop_token_ids;
  std::uint32_t capacity = 0;
  std::uint64_t generate = 0;
  SamplingConfig sampling{};
};

template <class Factory>
std::string usage_text() {
  std::ostringstream out;
  out << "Usage:\n  " << Factory::name
      << " --checkpoint DIR --engram-tables FILE\n"
         "    --tokens ID[,ID...] --capacity N --generate N\n"
         "    [--logits FILE] [--metrics FILE] [--stop-token-id ID[,ID...]]\n"
         "    [--temperature F] [--top-p F] [--top-k N] [--seed N]\n  "
      << Factory::name
      << " --serve-stdio --checkpoint DIR --engram-tables FILE --capacity N\n"
         "\n"
         "One-shot mode runs from empty state, stepping each prompt token then\n"
         "appending up to --generate feedback steps. stdout emits one JSON line\n"
         "per step: {\"position\":P,\"token_id\":T,\"greedy_token\":G} (plus\n"
         "\"sampled_token\":S when sampling is active). --logits and --metrics\n"
         "create new files exclusively; metrics follow df_model_run.metrics/1.\n"
         "--serve-stdio loads the artifact once and serves NDJSON requests on\n"
         "stdin/stdout under protocol df_model_run.stdio/1.\n";
  return out.str();
}

[[noreturn]] inline void usage_error(const std::string& message) {
  throw std::invalid_argument(message + "; run --help for usage");
}

inline std::string_view value_after(int argc, char** argv, int& index,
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

inline std::uint64_t parse_unsigned(std::string_view text,
                                    std::string_view name) {
  std::uint64_t value = 0;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value, 10);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
    usage_error("invalid unsigned decimal for " + std::string(name));
  }
  return value;
}

inline double parse_double(std::string_view text, std::string_view name) {
  double value = 0.0;
  const auto result =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
      !std::isfinite(value)) {
    usage_error("invalid finite number for " + std::string(name));
  }
  return value;
}

template <class Factory>
std::vector<std::uint32_t> parse_token_list(std::string_view text,
                                            std::string_view name) {
  std::vector<std::uint32_t> tokens;
  while (true) {
    const auto comma = text.find(',');
    const std::string_view item = text.substr(0, comma);
    if (item.empty()) usage_error("empty token id in " + std::string(name));
    const std::uint64_t parsed = parse_unsigned(item, name);
    if (parsed >= Factory::vocabulary) {
      usage_error("token id " + std::to_string(parsed) +
                  " is outside the vocabulary");
    }
    tokens.push_back(static_cast<std::uint32_t>(parsed));
    if (comma == std::string_view::npos) break;
    text.remove_prefix(comma + 1);
  }
  return tokens;
}

template <class Factory>
Options parse_options(int argc, char** argv) {
  Options options;
  bool checkpoint_set = false, engram_set = false, tokens_set = false,
       capacity_set = false, generate_set = false, logits_set = false,
       metrics_set = false, stop_set = false, temp_set = false,
       top_p_set = false, top_k_set = false, seed_set = false;
  for (int index = 1; index < argc; ++index) {
    const std::string_view option(argv[index]);
    if (option == "--serve-stdio") {
      if (options.serve_stdio) usage_error("duplicate --serve-stdio");
      options.serve_stdio = true;
    } else if (option == "--checkpoint") {
      if (checkpoint_set) usage_error("duplicate --checkpoint");
      options.checkpoint = value_after(argc, argv, index, option);
      checkpoint_set = true;
    } else if (option == "--engram-tables") {
      if (engram_set) usage_error("duplicate --engram-tables");
      options.engram_tables = value_after(argc, argv, index, option);
      engram_set = true;
    } else if (option == "--tokens") {
      if (tokens_set) usage_error("duplicate --tokens");
      options.tokens = parse_token_list<Factory>(
          value_after(argc, argv, index, option), option);
      tokens_set = true;
    } else if (option == "--stop-token-id") {
      if (stop_set) usage_error("duplicate --stop-token-id");
      options.stop_token_ids = parse_token_list<Factory>(
          value_after(argc, argv, index, option), option);
      stop_set = true;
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
    } else if (option == "--temperature") {
      if (temp_set) usage_error("duplicate --temperature");
      options.sampling.temperature =
          parse_double(value_after(argc, argv, index, option), option);
      temp_set = true;
    } else if (option == "--top-p") {
      if (top_p_set) usage_error("duplicate --top-p");
      options.sampling.top_p =
          parse_double(value_after(argc, argv, index, option), option);
      top_p_set = true;
    } else if (option == "--top-k") {
      if (top_k_set) usage_error("duplicate --top-k");
      const std::uint64_t k =
          parse_unsigned(value_after(argc, argv, index, option), option);
      if (k > std::numeric_limits<std::uint32_t>::max()) {
        usage_error("--top-k exceeds uint32");
      }
      options.sampling.top_k = static_cast<std::uint32_t>(k);
      top_k_set = true;
    } else if (option == "--seed") {
      if (seed_set) usage_error("duplicate --seed");
      options.sampling.seed =
          parse_unsigned(value_after(argc, argv, index, option), option);
      seed_set = true;
    } else {
      usage_error("unknown argument " + std::string(option));
    }
  }
  if (!checkpoint_set) usage_error("missing --checkpoint");
  if (!engram_set) usage_error("missing --engram-tables");
  if (!capacity_set) usage_error("missing --capacity");

  if (options.serve_stdio) {
    if (tokens_set || generate_set || logits_set || metrics_set || stop_set ||
        temp_set || top_p_set || top_k_set || seed_set) {
      usage_error("--serve-stdio cannot be combined with one-shot options");
    }
    return options;
  }

  if (!tokens_set) usage_error("missing --tokens");
  if (!generate_set) usage_error("missing --generate");
  validate_sampling(options.sampling);

  const std::uint64_t prompt_steps = options.tokens.size();
  if (options.generate >
      std::numeric_limits<std::uint64_t>::max() - prompt_steps) {
    usage_error("step count overflows");
  }
  const std::uint64_t steps = prompt_steps + options.generate;
  if (steps > options.capacity) {
    usage_error("--capacity " + std::to_string(options.capacity) +
                " cannot hold " + std::to_string(steps) + " steps");
  }
  return options;
}

// Exclusive-create output file shared by logits and the metrics summary.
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

struct StepTiming {
  std::uint32_t position = 0;
  bool generation = false;
  double lookup_seconds = 0.0;
  double model_seconds = 0.0;
  double output_seconds = 0.0;
  std::unique_ptr<profile::Capture> profile;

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

inline double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
      .count();
}

// Samples steady_clock only when measurement is requested.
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

inline std::uint64_t peak_rss_kib() {
  struct rusage usage {};
  if (::getrusage(RUSAGE_SELF, &usage) == -1) {
    throw std::system_error(errno, std::generic_category(), "getrusage");
  }
  return static_cast<std::uint64_t>(usage.ru_maxrss);
}

inline bool profile_requested() {
  const char* value = std::getenv("DF_MODEL_PROFILE");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

inline double ticks_to_seconds(std::uint64_t ticks) {
  return std::chrono::duration<double>(
             profile::Capture::Clock::duration(static_cast<
                 profile::Capture::Clock::duration::rep>(ticks)))
      .count();
}

inline void append_profile_components(std::ostringstream& out,
                                      const profile::Capture& capture) {
  out << ",\"components\":[";
  bool first = true;
  for (int layer = profile::kMinLayer; layer <= profile::kMaxLayer; ++layer) {
    for (std::size_t component = 0; component < profile::kComponentCount;
         ++component) {
      const auto kind = static_cast<profile::Component>(component);
      const profile::Capture::Entry& entry = capture.entry(layer, kind);
      if (entry.calls == 0) continue;
      if (!first) out << ',';
      first = false;
      out << "{\"layer\":" << layer << ",\"component\":\""
          << profile::component_name(kind) << "\",\"calls\":" << entry.calls
          << ",\"seconds\":" << ticks_to_seconds(entry.exclusive_ticks) << '}';
    }
  }
  out << ']';
}

inline std::string metrics_json(const LoadTiming& load,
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
        << ",\"output_seconds\":" << step.output_seconds;
    if (step.profile) append_profile_components(out, *step.profile);
    out << '}';
  }
  out << "],\"summary\":{\"prompt_seconds\":" << prompt_seconds
      << ",\"generation_seconds\":" << generation_seconds
      << ",\"lookup_seconds\":" << lookup_seconds
      << ",\"model_seconds\":" << model_seconds
      << ",\"total_seconds\":" << total_seconds
      << ",\"peak_rss_kib\":" << peak_rss << "}}\n";
  return out.str();
}

inline void emit_step(std::uint32_t position, std::uint32_t token,
                      std::uint32_t greedy,
                      std::optional<std::uint32_t> sampled) {
  std::cout << "{\"position\":" << position << ",\"token_id\":" << token
            << ",\"greedy_token\":" << greedy;
  if (sampled) std::cout << ",\"sampled_token\":" << *sampled;
  std::cout << "}\n" << std::flush;
  if (!std::cout) throw std::runtime_error("stdout write failed");
}

}  // namespace detail
}  // namespace df::program

#include "stdio_protocol.h"

namespace df::program {
namespace detail {

template <class Factory>
int run_main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  try {
    if (argc == 1) usage_error("missing arguments");
    for (int index = 1; index < argc; ++index) {
      const std::string_view argument(argv[index]);
      if (argument == "--help" || argument == "-h") {
        std::cout << usage_text<Factory>();
        return 0;
      }
    }
    const Options options = parse_options<Factory>(argc, argv);
    if (options.serve_stdio) {
      return run_serve_stdio<Factory>(options.checkpoint, options.engram_tables,
                                      options.capacity);
    }

    std::unique_ptr<OutputFile> logits;
    if (options.logits) {
      logits = std::make_unique<OutputFile>(*options.logits, "logits file");
    }
    std::unique_ptr<OutputFile> metrics;
    if (options.metrics) {
      metrics = std::make_unique<OutputFile>(*options.metrics, "metrics file");
    }

    const bool measure = metrics != nullptr;
    const bool profile_enabled = measure && profile_requested();
    LoadTiming load;
    PhaseTimer phase(measure);
    std::unique_ptr<df::artifact::ModelArtifact> artifact =
        Factory::create_artifact(options.checkpoint);
    load.artifact_seconds = phase.stop();
    phase.restart();
    df::attn::EngramLookup lookup(options.engram_tables,
                                  artifact->engram_sources());
    load.lookup_init_seconds = phase.stop();
    phase.restart();
    std::unique_ptr<df::block::ModelSession> session =
        Factory::create_session(artifact->weights(), options.capacity);
    load.session_init_seconds = phase.stop();

    Sampler sampler(options.sampling);
    const std::uint64_t prompt_steps = options.tokens.size();
    const std::uint64_t steps = prompt_steps + options.generate;
    std::uint32_t token = 0;
    std::uint32_t selected = 0;
    std::vector<StepTiming> timings;
    if (measure) timings.reserve(static_cast<std::size_t>(steps));
    for (std::uint64_t step = 0; step != steps; ++step) {
      token = step < prompt_steps ? options.tokens[step] : selected;
      StepTiming timing;
      timing.generation = step >= prompt_steps;

      PhaseTimer lookup_timer(measure);
      const std::array<df::attn::EngramRows, 2> rows = lookup.step(token);
      timing.lookup_seconds = lookup_timer.stop();

      if (profile_enabled) timing.profile = std::make_unique<profile::Capture>();
      PhaseTimer model_timer(measure);
      df::block::ModelStepResult result{};
      {
        profile::Activation activation(timing.profile.get());
        result = session->step({token, rows[0], rows[1]});
      }
      timing.model_seconds = model_timer.stop();

      const bool output_step = step + 1 >= prompt_steps;
      std::optional<std::uint32_t> sampled;
      if (output_step && sampler.active()) {
        selected = sampler.select(result.logits_bits, result.greedy_token);
        sampled = selected;
      } else {
        selected = result.greedy_token;
      }

      PhaseTimer output_timer(measure);
      const std::uint32_t position = session->next_position();
      emit_step(position, token, result.greedy_token, sampled);
      if (logits) logits->write(result.logits_bits);
      timing.output_seconds = output_timer.stop();

      if (measure) {
        timing.position = position;
        timings.push_back(std::move(timing));
      }
      if (output_step && !options.stop_token_ids.empty() &&
          std::find(options.stop_token_ids.begin(), options.stop_token_ids.end(),
                    selected) != options.stop_token_ids.end()) {
        break;
      }
    }
    if (metrics) {
      const std::string json = metrics_json(load, timings, peak_rss_kib());
      metrics->write(std::span<const char>(json.data(), json.size()));
      metrics->finish();
    }
    if (logits) logits->finish();
  } catch (const std::exception& error) {
    std::cerr << Factory::name << ": " << error.what() << '\n';
    return 1;
  } catch (...) {
    std::cerr << Factory::name << ": unknown failure\n";
    return 1;
  }
  return 0;
}

}  // namespace detail
}  // namespace df::program
