#pragma once

#include "df/artifact/model.h"
#include "df/attn/engram_lookup.h"
#include "df/block/model_forward.h"
#include "df/prefill/ced_prefill.h"

#include "../profile.h"
#include "../trace.h"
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

struct TraceFields {
  bool routing = true;
  bool engram = true;
};

struct Options {
  bool serve_stdio = false;
  std::filesystem::path checkpoint;
  std::filesystem::path engram_tables;
  std::optional<std::filesystem::path> logits;
  std::optional<std::filesystem::path> metrics;
  std::optional<std::filesystem::path> trace;
  TraceFields trace_fields{};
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
         "    [--logits FILE] [--metrics FILE]\n"
         "    [--trace FILE] [--trace-fields routing,engram]\n"
         "    [--stop-token-id ID[,ID...]]\n"
         "    [--temperature F] [--top-p F] [--top-k N] [--seed N]\n  "
      << Factory::name
      << " --serve-stdio --checkpoint DIR --engram-tables FILE --capacity N\n"
         "\n"
         "One-shot mode runs from empty state, stepping each prompt token then\n"
         "appending up to --generate feedback steps. stdout emits one JSON line\n"
         "per step: {\"position\":P,\"token_id\":T,\"greedy_token\":G} (plus\n"
         "\"sampled_token\":S when sampling is active). --logits, --metrics\n"
         "and --trace create new files exclusively; metrics follow\n"
         "df_model_run.metrics/1 and trace follows df_model_run.trace/1.\n"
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

inline TraceFields parse_trace_fields(std::string_view text) {
  TraceFields fields{false, false};
  while (true) {
    const auto comma = text.find(',');
    const std::string_view item = text.substr(0, comma);
    if (item.empty()) usage_error("empty field in --trace-fields");
    if (item == "routing") {
      if (fields.routing) {
        usage_error("duplicate field routing in --trace-fields");
      }
      fields.routing = true;
    } else if (item == "engram") {
      if (fields.engram) {
        usage_error("duplicate field engram in --trace-fields");
      }
      fields.engram = true;
    } else {
      usage_error("unknown field in --trace-fields: " + std::string(item));
    }
    if (comma == std::string_view::npos) break;
    text.remove_prefix(comma + 1);
  }
  if (!fields.routing && !fields.engram) {
    usage_error("--trace-fields must select at least one field");
  }
  return fields;
}

template <class Factory>
Options parse_options(int argc, char** argv) {
  Options options;
  bool checkpoint_set = false, engram_set = false, tokens_set = false,
       capacity_set = false, generate_set = false, logits_set = false,
       metrics_set = false, trace_set = false, trace_fields_set = false,
       stop_set = false, temp_set = false, top_p_set = false,
       top_k_set = false, seed_set = false;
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
    } else if (option == "--trace") {
      if (trace_set) usage_error("duplicate --trace");
      options.trace =
          std::filesystem::path(value_after(argc, argv, index, option));
      trace_set = true;
    } else if (option == "--trace-fields") {
      if (trace_fields_set) usage_error("duplicate --trace-fields");
      options.trace_fields =
          parse_trace_fields(value_after(argc, argv, index, option));
      trace_fields_set = true;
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
    if (tokens_set || generate_set || logits_set || metrics_set || trace_set ||
        trace_fields_set || stop_set || temp_set || top_p_set || top_k_set ||
        seed_set) {
      usage_error("--serve-stdio cannot be combined with one-shot options");
    }
    return options;
  }

  if (trace_fields_set && !trace_set) {
    usage_error("--trace-fields requires --trace");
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

  void write_str(std::string_view text) { write(text.data(), text.size()); }

  std::uint64_t bytes_written() const noexcept { return bytes_written_; }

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
    bytes_written_ += written;
  }

  const char* what_;
  int fd_ = -1;
  std::uint64_t bytes_written_ = 0;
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

inline std::string json_quote(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 2);
  out.push_back('"');
  for (const unsigned char c : text) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[c >> 4]);
          out.push_back(kHex[c & 0x0Fu]);
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
  return out;
}

template <class Factory>
inline std::string trace_header_json() {
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << "{\"schema\":\"df_model_run.trace/1\""
      << ",\"version\":" << json_quote(Factory::version_string)
      << ",\"git_sha\":" << json_quote(Factory::git_sha)
      << ",\"dirty\":" << (Factory::git_dirty ? "true" : "false")
      << ",\"layers\":" << trace::kLayers
      << ",\"topk\":" << trace::kTopK
      << ",\"engram_layers\":[1,14]"
      << ",\"engram_columns\":24}\n";
  return out.str();
}

inline void append_hex_u32(std::string& out, std::uint32_t value) {
  static constexpr char kHex[] = "0123456789abcdef";
  for (int shift = 28; shift >= 0; shift -= 4) {
    out.push_back(kHex[(value >> shift) & 0x0Fu]);
  }
}

inline std::string trace_fields_array_json(TraceFields fields) {
  std::string out = "[";
  bool first = true;
  if (fields.routing) {
    out += "\"routing\"";
    first = false;
  }
  if (fields.engram) {
    if (!first) out.push_back(',');
    out += "\"engram\"";
  }
  out.push_back(']');
  return out;
}

inline std::string trace_step_json(
    std::uint32_t position, bool is_generation, std::uint32_t token_id,
    TraceFields fields, const trace::Capture* capture,
    const std::array<df::attn::EngramRows, 2>& rows) {
  std::string out;
  out.reserve(fields.routing ? 4096 : 512);
  out += "{\"position\":";
  out += std::to_string(position);
  out += ",\"phase\":\"";
  out += (is_generation ? "generation" : "prompt");
  out += "\",\"token_id\":";
  out += std::to_string(token_id);

  if (fields.routing) {
    if (capture == nullptr) {
      throw std::runtime_error("missing routing trace capture");
    }
    out += ",\"routing\":[";
    for (std::size_t layer = 0; layer < trace::kLayers; ++layer) {
      const trace::RoutingEntry& entry = capture->routing(layer);
      if (!entry.recorded) {
        throw std::runtime_error("missing routing trace for layer " +
                                 std::to_string(layer));
      }
      if (layer != 0) out.push_back(',');
      out += "{\"layer\":";
      out += std::to_string(layer);
      out += ",\"experts\":[";
      for (std::size_t slot = 0; slot < trace::kTopK; ++slot) {
        if (slot != 0) out.push_back(',');
        out += std::to_string(entry.experts[slot]);
      }
      out += "],\"weights_hex\":[";
      for (std::size_t slot = 0; slot < trace::kTopK; ++slot) {
        if (slot != 0) out.push_back(',');
        out.push_back('"');
        append_hex_u32(out, entry.weights_bits[slot]);
        out.push_back('"');
      }
      out += "]}";
    }
    out.push_back(']');
  }

  if (fields.engram) {
    static constexpr std::array<const char*, 2> kEngramKeys{"1", "14"};
    out += ",\"engram\":{";
    for (std::size_t table = 0; table < 2; ++table) {
      if (rows[table].hash_ids.size() != 24) {
        throw std::runtime_error("unexpected Engram hash_ids column count");
      }
      if (table != 0) out.push_back(',');
      out.push_back('"');
      out += kEngramKeys[table];
      out += "\":[";
      for (std::size_t col = 0; col < 24; ++col) {
        if (col != 0) out.push_back(',');
        out += std::to_string(rows[table].hash_ids[col]);
      }
      out.push_back(']');
    }
    out.push_back('}');
  }

  out += "}\n";
  return out;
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
    std::unique_ptr<OutputFile> trace_file;
    if (options.trace) {
      trace_file = std::make_unique<OutputFile>(*options.trace, "trace file");
      trace_file->write_str(trace_header_json<Factory>());
    }

    const bool measure = metrics != nullptr;
    const bool profile_enabled = measure && profile_requested();
    std::unique_ptr<trace::Capture> trace_capture;
    if (trace_file && options.trace_fields.routing) {
      trace_capture = std::make_unique<trace::Capture>();
    }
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

    df::prefill::CedPrefillConfig ced_cfg =
        df::prefill::ced_prefill_config_from_env();
    if (trace_file && options.trace_fields.routing) {
      ced_cfg.enabled = false;
    }

    Sampler sampler(options.sampling);
    const std::uint64_t prompt_steps = options.tokens.size();
    std::uint32_t selected = 0;
    std::vector<StepTiming> timings;
    if (measure) timings.reserve(static_cast<std::size_t>(prompt_steps + options.generate));

    struct CliPrefillCtx {
      bool measure;
      bool profile_enabled;
      std::uint64_t prompt_steps;
      Sampler& sampler;
      OutputFile* logits;
      OutputFile* trace_file;
      TraceFields trace_fields;
      trace::Capture* trace_capture;
      const std::vector<std::uint32_t>& stop_token_ids;
      std::vector<StepTiming>& timings;
      std::uint32_t& selected;
      bool stopped = false;
      std::unique_ptr<profile::Capture> active_profile;
    } prefill_ctx{measure,
                  profile_enabled,
                  prompt_steps,
                  sampler,
                  logits.get(),
                  trace_file.get(),
                  options.trace_fields,
                  trace_capture.get(),
                  options.stop_token_ids,
                  timings,
                  selected,
                  false,
                  {}};

    df::prefill::CedPrefillCallbacks callbacks{};
    callbacks.context = &prefill_ctx;
    callbacks.wrap_step = [](void* raw, std::uint32_t, df::prefill::CedPrefillPhase,
                             void (*run)(void*), void* step_ctx) {
      auto* ctx = static_cast<CliPrefillCtx*>(raw);
      if (ctx->profile_enabled) {
        ctx->active_profile = std::make_unique<profile::Capture>();
      }
      if (ctx->trace_capture != nullptr) ctx->trace_capture->reset();
      profile::Activation activation(ctx->active_profile.get());
      trace::Activation trace_activation(ctx->trace_capture);
      run(step_ctx);
    };
    callbacks.after_step = [](void* raw,
                              const df::prefill::CedPrefillStepEvent& event) {
      auto* ctx = static_cast<CliPrefillCtx*>(raw);
      const bool output_step = (event.prompt_index + 1 == ctx->prompt_steps);
      std::optional<std::uint32_t> sampled;
      if (event.result != nullptr) {
        if (output_step && ctx->sampler.active()) {
          ctx->selected = ctx->sampler.select(event.result->logits_bits,
                                              event.result->greedy_token);
          sampled = ctx->selected;
        } else {
          ctx->selected = event.result->greedy_token;
        }
      }

      PhaseTimer output_timer(ctx->measure);
      if (event.result != nullptr) {
        emit_step(event.position, event.token_id, event.result->greedy_token,
                  sampled);
        if (ctx->logits != nullptr) {
          ctx->logits->write(event.result->logits_bits);
        }
      }
      if (ctx->trace_file != nullptr) {
        ctx->trace_file->write_str(trace_step_json(
            event.position, false, event.token_id, ctx->trace_fields,
            ctx->trace_capture, event.engram_rows));
      }
      const double output_seconds = output_timer.stop();

      if (ctx->measure) {
        StepTiming timing;
        timing.position = event.position;
        timing.generation = false;
        timing.lookup_seconds = static_cast<double>(event.lookup_nanos) * 1e-9;
        timing.model_seconds = static_cast<double>(event.model_nanos) * 1e-9;
        timing.output_seconds = output_seconds;
        timing.profile = std::move(ctx->active_profile);
        ctx->timings.push_back(std::move(timing));
      }
      if (output_step && event.result != nullptr &&
          !ctx->stop_token_ids.empty() &&
          std::find(ctx->stop_token_ids.begin(), ctx->stop_token_ids.end(),
                    ctx->selected) != ctx->stop_token_ids.end()) {
        ctx->stopped = true;
        return false;
      }
      return true;
    };

    const auto prefill_res = df::prefill::ced_prefill(
        *session, lookup, options.tokens, ced_cfg, callbacks);

    if (prefill_res.completed && !prefill_ctx.stopped) {
      for (std::uint64_t g = 0; g != options.generate; ++g) {
        const std::uint32_t token = selected;
        StepTiming timing;
        timing.generation = true;

        PhaseTimer lookup_timer(measure);
        const std::array<df::attn::EngramRows, 2> rows = lookup.step(token);
        timing.lookup_seconds = lookup_timer.stop();

        if (profile_enabled) timing.profile = std::make_unique<profile::Capture>();
        if (trace_capture) trace_capture->reset();
        PhaseTimer model_timer(measure);
        df::block::ModelStepResult result{};
        {
          profile::Activation activation(timing.profile.get());
          trace::Activation trace_activation(trace_capture.get());
          result = session->step({token, rows[0], rows[1]});
        }
        timing.model_seconds = model_timer.stop();

        std::optional<std::uint32_t> sampled;
        if (sampler.active()) {
          selected = sampler.select(result.logits_bits, result.greedy_token);
          sampled = selected;
        } else {
          selected = result.greedy_token;
        }

        PhaseTimer output_timer(measure);
        const std::uint32_t position = session->next_position();
        emit_step(position, token, result.greedy_token, sampled);
        if (logits) logits->write(result.logits_bits);
        if (trace_file) {
          trace_file->write_str(trace_step_json(
              position, true, token, options.trace_fields, trace_capture.get(),
              rows));
        }
        timing.output_seconds = output_timer.stop();

        if (measure) {
          timing.position = position;
          timings.push_back(std::move(timing));
        }
        if (!options.stop_token_ids.empty() &&
            std::find(options.stop_token_ids.begin(),
                      options.stop_token_ids.end(),
                      selected) != options.stop_token_ids.end()) {
          break;
        }
      }
    }
    if (metrics) {
      const std::string json = metrics_json(load, timings, peak_rss_kib());
      metrics->write(std::span<const char>(json.data(), json.size()));
      metrics->finish();
    }
    if (logits) logits->finish();
    if (trace_file) trace_file->finish();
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
