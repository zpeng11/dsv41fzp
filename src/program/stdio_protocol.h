#pragma once

#include "df/artifact/model.h"
#include "df/attn/engram_lookup.h"
#include "df/block/model_forward.h"

#include "../profile.h"
#include "../trace.h"
#include "sampler.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <optional>
#include <poll.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <variant>
#include <vector>

// Persistent NDJSON IPC loop (df_model_run.stdio/1) sharing ModelArtifact
// across requests with non-blocking inter-step cancellation.
namespace df::program::detail {

namespace stdio_json {

constexpr std::size_t kMaxLineBytes = 16u << 20;
constexpr int kMaxDepth = 16;

struct Value;
using Array = std::vector<Value>;
using Object = std::map<std::string, Value, std::less<>>;

struct Value {
  std::variant<std::nullptr_t, bool, std::int64_t, std::uint64_t, double,
               std::string, Array, Object>
      data = nullptr;
};

struct ParseError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

class Parser {
 public:
  explicit Parser(std::string_view input) : input_(input) {}

  Value parse() {
    skip_ws();
    Value value = parse_value(0);
    skip_ws();
    if (pos_ != input_.size()) throw ParseError("trailing characters");
    return value;
  }

 private:
  void skip_ws() noexcept {
    while (pos_ != input_.size()) {
      const char c = input_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  char peek() const {
    if (pos_ == input_.size()) throw ParseError("unexpected end of JSON");
    return input_[pos_];
  }

  void consume(std::string_view literal) {
    if (input_.substr(pos_, literal.size()) != literal) {
      throw ParseError("invalid JSON literal");
    }
    pos_ += literal.size();
  }

  Value parse_value(int depth) {
    if (depth > kMaxDepth) throw ParseError("JSON nesting exceeds limit");
    const char c = peek();
    if (c == '{') return Value{parse_object(depth + 1)};
    if (c == '[') return Value{parse_array(depth + 1)};
    if (c == '"') return Value{parse_string()};
    if (c == 't') {
      consume("true");
      return Value{true};
    }
    if (c == 'f') {
      consume("false");
      return Value{false};
    }
    if (c == 'n') {
      consume("null");
      return Value{nullptr};
    }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    throw ParseError("unexpected JSON token");
  }

  Object parse_object(int depth) {
    ++pos_;
    skip_ws();
    Object object;
    if (peek() == '}') {
      ++pos_;
      return object;
    }
    while (true) {
      if (peek() != '"') throw ParseError("expected object key");
      std::string key = parse_string();
      skip_ws();
      if (peek() != ':') throw ParseError("expected ':'");
      ++pos_;
      skip_ws();
      Value val = parse_value(depth);
      if (!object.emplace(std::move(key), std::move(val)).second) {
        throw ParseError("duplicate object key");
      }
      skip_ws();
      const char next = peek();
      if (next == '}') {
        ++pos_;
        return object;
      }
      if (next != ',') throw ParseError("expected ',' or '}'");
      ++pos_;
      skip_ws();
    }
  }

  Array parse_array(int depth) {
    ++pos_;
    skip_ws();
    Array array;
    if (peek() == ']') {
      ++pos_;
      return array;
    }
    while (true) {
      array.push_back(parse_value(depth));
      skip_ws();
      const char next = peek();
      if (next == ']') {
        ++pos_;
        return array;
      }
      if (next != ',') throw ParseError("expected ',' or ']'");
      ++pos_;
      skip_ws();
    }
  }

  static void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  std::uint32_t parse_hex4() {
    if (pos_ + 4 > input_.size()) throw ParseError("truncated unicode escape");
    std::uint32_t value = 0;
    for (int i = 0; i != 4; ++i) {
      const char c = input_[pos_++];
      value <<= 4;
      if (c >= '0' && c <= '9') value |= static_cast<std::uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') value |= static_cast<std::uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') value |= static_cast<std::uint32_t>(c - 'A' + 10);
      else throw ParseError("invalid hex escape");
    }
    return value;
  }

  std::string parse_string() {
    ++pos_;
    std::string out;
    while (pos_ != input_.size()) {
      const unsigned char c = static_cast<unsigned char>(input_[pos_++]);
      if (c == '"') return out;
      if (c < 0x20u) throw ParseError("unescaped control character");
      if (c != '\\') {
        out.push_back(static_cast<char>(c));
        continue;
      }
      if (pos_ == input_.size()) throw ParseError("truncated string escape");
      switch (input_[pos_++]) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          std::uint32_t cp = parse_hex4();
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 2 > input_.size() || input_[pos_] != '\\' ||
                input_[pos_ + 1] != 'u') {
              throw ParseError("missing low surrogate");
            }
            pos_ += 2;
            const std::uint32_t low = parse_hex4();
            if (low < 0xDC00u || low > 0xDFFFu) {
              throw ParseError("invalid low surrogate");
            }
            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            throw ParseError("unpaired low surrogate");
          }
          append_utf8(out, cp);
          break;
        }
        default: throw ParseError("unknown string escape");
      }
    }
    throw ParseError("unterminated string");
  }

  Value parse_number() {
    const std::size_t start = pos_;
    const bool neg = input_[pos_] == '-';
    if (neg) ++pos_;
    if (pos_ == input_.size()) throw ParseError("invalid number");
    if (input_[pos_] == '0') {
      ++pos_;
    } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
      while (pos_ != input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
        ++pos_;
      }
    } else {
      throw ParseError("invalid number");
    }
    bool is_float = false;
    if (pos_ != input_.size() && input_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ == input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
        throw ParseError("invalid fraction");
      }
      while (pos_ != input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
        ++pos_;
      }
    }
    if (pos_ != input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ != input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) {
        ++pos_;
      }
      if (pos_ == input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
        throw ParseError("invalid exponent");
      }
      while (pos_ != input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
        ++pos_;
      }
    }

    const std::string_view token = input_.substr(start, pos_ - start);
    if (!is_float) {
      if (!neg) {
        std::uint64_t u = 0;
        const auto res = std::from_chars(token.data(), token.data() + token.size(), u, 10);
        if (res.ec == std::errc{} && res.ptr == token.data() + token.size()) {
          return Value{u};
        }
      } else {
        std::int64_t s = 0;
        const auto res = std::from_chars(token.data(), token.data() + token.size(), s, 10);
        if (res.ec == std::errc{} && res.ptr == token.data() + token.size()) {
          return Value{s};
        }
      }
    }
    double d = 0.0;
    const auto res = std::from_chars(token.data(), token.data() + token.size(), d);
    if (res.ec != std::errc{} || res.ptr != token.data() + token.size() ||
        !std::isfinite(d)) {
      throw ParseError("number out of range");
    }
    return Value{d};
  }

  std::string_view input_;
  std::size_t pos_ = 0;
};

inline std::string quote(std::string_view text) {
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

inline std::string format_id(const Value& id) {
  if (const auto* s = std::get_if<std::string>(&id.data)) return quote(*s);
  if (const auto* u = std::get_if<std::uint64_t>(&id.data)) {
    return std::to_string(*u);
  }
  throw std::invalid_argument("request id must be a string or unsigned integer");
}

inline bool as_bool(const Value& v, std::string_view field) {
  if (const auto* b = std::get_if<bool>(&v.data)) return *b;
  throw std::invalid_argument(std::string(field) + " must be a boolean");
}

inline std::uint64_t as_u64(const Value& v, std::string_view field) {
  if (const auto* u = std::get_if<std::uint64_t>(&v.data)) return *u;
  throw std::invalid_argument(std::string(field) + " must be an unsigned integer");
}

inline std::uint32_t as_u32(const Value& v, std::string_view field) {
  const std::uint64_t u = as_u64(v, field);
  if (u > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument(std::string(field) + " exceeds uint32");
  }
  return static_cast<std::uint32_t>(u);
}

inline double as_double(const Value& v, std::string_view field) {
  if (const auto* d = std::get_if<double>(&v.data)) return *d;
  if (const auto* u = std::get_if<std::uint64_t>(&v.data)) {
    return static_cast<double>(*u);
  }
  if (const auto* s = std::get_if<std::int64_t>(&v.data)) {
    return static_cast<double>(*s);
  }
  throw std::invalid_argument(std::string(field) + " must be a finite number");
}

inline std::string_view as_string(const Value& v, std::string_view field) {
  if (const auto* s = std::get_if<std::string>(&v.data)) return *s;
  throw std::invalid_argument(std::string(field) + " must be a string");
}

inline const Array& as_array(const Value& v, std::string_view field) {
  if (const auto* a = std::get_if<Array>(&v.data)) return *a;
  throw std::invalid_argument(std::string(field) + " must be an array");
}

inline const Object& as_object(const Value& v, std::string_view field) {
  if (const auto* o = std::get_if<Object>(&v.data)) return *o;
  throw std::invalid_argument(std::string(field) + " must be an object");
}

}  // namespace stdio_json

// Buffered fd reader keeping poll() and line framing coherent without stdio
// buffer desynchronization.
class FdLineReader {
 public:
  explicit FdLineReader(int fd) : fd_(fd) {}

  enum class Status { ok, eof, line_too_long };

  Status next_line(std::string& out) {
    if (!queued_.empty()) {
      out = std::move(queued_.front());
      queued_.pop_front();
      return Status::ok;
    }
    while (true) {
      if (extract_line(out)) return Status::ok;
      if (buf_.size() > stdio_json::kMaxLineBytes) {
        discard_until_newline();
        return Status::line_too_long;
      }
      if (eof_) {
        if (buf_.empty()) return Status::eof;
        out = std::move(buf_);
        buf_.clear();
        return Status::ok;
      }
      read_chunk();
    }
  }

  bool try_read_line(std::string& out) {
    if (extract_line(out)) return true;
    while (!eof_) {
      struct pollfd pfd {fd_, POLLIN, 0};
      const int ready = ::poll(&pfd, 1, 0);
      if (ready < 0) {
        if (errno == EINTR) continue;
        throw std::system_error(errno, std::generic_category(), "poll stdin");
      }
      if (ready == 0) return false;
      read_chunk();
      if (extract_line(out)) return true;
      if (buf_.size() > stdio_json::kMaxLineBytes) return false;
    }
    if (!buf_.empty()) {
      out = std::move(buf_);
      buf_.clear();
      return true;
    }
    return false;
  }

  bool eof() const noexcept { return eof_; }

  void push_back(std::string line) { queued_.push_back(std::move(line)); }

  template <class Pred>
  bool consume_queued(Pred&& pred) {
    for (auto it = queued_.begin(); it != queued_.end(); ++it) {
      if (pred(*it)) {
        queued_.erase(it);
        return true;
      }
    }
    return false;
  }

 private:
  bool extract_line(std::string& out) {
    const std::size_t nl = buf_.find('\n');
    if (nl == std::string::npos) return false;
    out.assign(buf_.data(), nl);
    if (!out.empty() && out.back() == '\r') out.pop_back();
    buf_.erase(0, nl + 1);
    return true;
  }

  void read_chunk() {
    char tmp[4096];
    while (true) {
      const ssize_t n = ::read(fd_, tmp, sizeof(tmp));
      if (n < 0) {
        if (errno == EINTR) continue;
        throw std::system_error(errno, std::generic_category(), "read stdin");
      }
      if (n == 0) {
        eof_ = true;
        return;
      }
      buf_.append(tmp, static_cast<std::size_t>(n));
      return;
    }
  }

  void discard_until_newline() {
    buf_.clear();
    while (!eof_) {
      read_chunk();
      const std::size_t nl = buf_.find('\n');
      if (nl != std::string::npos) {
        buf_.erase(0, nl + 1);
        return;
      }
      buf_.clear();
    }
  }

  int fd_;
  bool eof_ = false;
  std::string buf_;
  std::deque<std::string> queued_;
};

inline void emit_ndjson(const std::string& line) {
  std::cout << line << '\n' << std::flush;
  if (!std::cout) throw std::runtime_error("stdout write failed");
}

inline void emit_ipc_error(std::string_view id_json, std::string_view code,
                           std::string_view message, bool session_valid) {
  std::ostringstream out;
  out << "{\"id\":" << id_json << ",\"type\":\"error\",\"code\":"
      << stdio_json::quote(code) << ",\"message\":" << stdio_json::quote(message)
      << ",\"session_valid\":" << (session_valid ? "true" : "false") << '}';
  emit_ndjson(out.str());
}

inline void append_profile_components(std::ostringstream& out,
                                      const profile::Capture& capture);

struct StdioRequestError {
  std::string code;
  std::string message;
};

template <class Factory>
int run_serve_stdio(const std::filesystem::path& checkpoint,
                    const std::filesystem::path& engram_tables,
                    std::uint32_t default_capacity) {
  LoadTiming load;
  PhaseTimer phase(true);
  std::unique_ptr<df::artifact::ModelArtifact> artifact =
      Factory::create_artifact(checkpoint);
  load.artifact_seconds = phase.stop();

  phase.restart();
  auto lookup = std::make_unique<df::attn::EngramLookup>(
      engram_tables, artifact->engram_sources());
  load.lookup_init_seconds = phase.stop();

  phase.restart();
  auto session = Factory::create_session(artifact->weights(), default_capacity);
  load.session_init_seconds = phase.stop();
  std::uint32_t current_capacity = default_capacity;

  // Single seam for session reset; preserves resident ModelArtifact and skips
  // redundant reconstruction when the session is already clean at position 0.
  auto reset_session = [&](std::uint32_t capacity) -> double {
    if (session && session->valid() && session->next_position() == 0 &&
        current_capacity == capacity && lookup && lookup->next_position() == 0) {
      return 0.0;
    }
    PhaseTimer timer(true);
    if (session && lookup && current_capacity == capacity) {
      lookup->reset();
      session->reset();
      return timer.stop();
    }
    auto next_session = Factory::create_session(artifact->weights(), capacity);
    if (lookup) {
      lookup->reset();
    } else {
      lookup = std::make_unique<df::attn::EngramLookup>(
          engram_tables, artifact->engram_sources());
    }
    session.swap(next_session);
    current_capacity = capacity;
    return timer.stop();
  };

  {
    std::ostringstream ready;
    ready.imbue(std::locale::classic());
    ready << std::fixed << std::setprecision(9);
    ready << "{\"type\":\"ready\",\"protocol\":\"df_model_run.stdio/1\""
          << ",\"engine_version\":" << stdio_json::quote(Factory::version_string)
          << ",\"git_sha\":" << stdio_json::quote(Factory::git_sha)
          << ",\"dirty\":" << (Factory::git_dirty ? "true" : "false")
          << ",\"vocabulary\":" << Factory::vocabulary
          << ",\"capacity\":" << current_capacity
          << ",\"load\":{\"artifact_seconds\":" << load.artifact_seconds
          << ",\"lookup_init_seconds\":" << load.lookup_init_seconds
          << ",\"session_init_seconds\":" << load.session_init_seconds
          << ",\"load_seconds\":" << load.total_seconds() << '}'
          << ",\"capabilities\":{\"sampling\":[\"greedy\",\"temperature\","
             "\"top_p\",\"top_k\",\"seed\"],\"stop_token_ids\":true,"
             "\"session_continue\":true,\"session_reset\":true,"
             "\"cancel\":true,\"profile\":true,"
             "\"trace_hooks\":[\"routing\",\"engram\"],"
             "\"extensions\":[\"trace\",\"logits\"]}}";
    emit_ndjson(ready.str());
  }

  FdLineReader reader(STDIN_FILENO);
  std::string line;
  while (true) {
    const auto status = reader.next_line(line);
    if (status == FdLineReader::Status::eof) {
      emit_ndjson("{\"id\":null,\"type\":\"bye\"}");
      return 0;
    }
    if (status == FdLineReader::Status::line_too_long ||
        line.size() > stdio_json::kMaxLineBytes) {
      emit_ipc_error("null", "invalid_request", "request line exceeds 16 MiB",
                     session && session->valid());
      continue;
    }
    if (line.empty()) continue;

    stdio_json::Value root;
    try {
      root = stdio_json::Parser(line).parse();
    } catch (const std::exception& error) {
      emit_ipc_error("null", "invalid_json", error.what(),
                     session && session->valid());
      continue;
    }

    const auto* obj = std::get_if<stdio_json::Object>(&root.data);
    if (!obj) {
      emit_ipc_error("null", "invalid_request", "request must be a JSON object",
                     session && session->valid());
      continue;
    }

    std::string id_json = "null";
    try {
      const auto id_it = obj->find("id");
      if (id_it == obj->end()) {
        throw StdioRequestError{"invalid_request", "missing request id"};
      }
      id_json = stdio_json::format_id(id_it->second);
      const auto op_it = obj->find("op");
      if (op_it == obj->end()) {
        throw StdioRequestError{"invalid_request", "missing op"};
      }
      const std::string_view op = stdio_json::as_string(op_it->second, "op");

      if (op == "ping") {
        if (obj->size() != 2) {
          throw StdioRequestError{"invalid_request", "unexpected fields in ping"};
        }
        std::ostringstream out;
        out << "{\"id\":" << id_json << ",\"type\":\"pong\",\"position\":"
            << (session ? session->next_position() : 0u)
            << ",\"capacity\":" << current_capacity << ",\"session_valid\":"
            << ((session && session->valid()) ? "true" : "false")
            << ",\"peak_rss_kib\":" << peak_rss_kib() << '}';
        emit_ndjson(out.str());
        continue;
      }

      if (op == "shutdown") {
        if (obj->size() != 2) {
          throw StdioRequestError{"invalid_request", "unexpected fields in shutdown"};
        }
        emit_ndjson("{\"id\":" + id_json + ",\"type\":\"bye\"}");
        return 0;
      }

      if (op == "cancel") {
        if (obj->size() != 2) {
          throw StdioRequestError{"invalid_request", "unexpected fields in cancel"};
        }
        emit_ndjson("{\"id\":" + id_json +
                    ",\"type\":\"ok\",\"cancelled\":false}");
        continue;
      }

      if (op == "reset") {
        std::uint32_t capacity = default_capacity;
        for (const auto& [k, v] : *obj) {
          if (k == "id" || k == "op") continue;
          if (k == "capacity") {
            capacity = stdio_json::as_u32(v, "capacity");
            if (capacity == 0) {
              throw StdioRequestError{"invalid_request", "capacity must be >= 1"};
            }
          } else {
            throw StdioRequestError{"invalid_request",
                                    "unknown field in reset: " + k};
          }
        }
        const double reset_s = reset_session(capacity);
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::fixed << std::setprecision(9);
        out << "{\"id\":" << id_json << ",\"type\":\"ok\",\"position\":0"
            << ",\"capacity\":" << current_capacity
            << ",\"reset_seconds\":" << reset_s << '}';
        emit_ndjson(out.str());
        continue;
      }

      if (op != "generate") {
        throw StdioRequestError{"invalid_request",
                                "unknown op: " + std::string(op)};
      }

      bool do_reset = true;
      std::optional<std::uint32_t> req_capacity;
      std::vector<std::uint32_t> tokens;
      bool tokens_set = false;
      std::uint32_t max_new_tokens = 0;
      bool max_new_set = false;
      SamplingConfig sampling{};
      std::vector<std::uint32_t> stop_ids;
      bool include_prompt_steps = false;
      bool want_profile = false;
      struct TraceExtensionRequest {
        std::filesystem::path path;
        TraceFields fields{};
      };
      struct LogitsExtensionRequest {
        std::filesystem::path path;
      };
      std::optional<TraceExtensionRequest> trace_req;
      std::optional<LogitsExtensionRequest> logits_req;

      for (const auto& [k, v] : *obj) {
        if (k == "id" || k == "op") continue;
        if (k == "reset") {
          do_reset = stdio_json::as_bool(v, "reset");
        } else if (k == "capacity") {
          const std::uint32_t cap = stdio_json::as_u32(v, "capacity");
          if (cap == 0) {
            throw StdioRequestError{"invalid_request", "capacity must be >= 1"};
          }
          req_capacity = cap;
        } else if (k == "tokens") {
          const auto& arr = stdio_json::as_array(v, "tokens");
          if (arr.empty()) {
            throw StdioRequestError{"invalid_request", "tokens must not be empty"};
          }
          tokens.reserve(arr.size());
          for (const auto& item : arr) {
            const std::uint32_t tid = stdio_json::as_u32(item, "tokens[]");
            if (tid >= Factory::vocabulary) {
              throw StdioRequestError{"invalid_request",
                                      "token id " + std::to_string(tid) +
                                          " is outside the vocabulary"};
            }
            tokens.push_back(tid);
          }
          tokens_set = true;
        } else if (k == "max_new_tokens") {
          max_new_tokens = stdio_json::as_u32(v, "max_new_tokens");
          max_new_set = true;
        } else if (k == "sampling") {
          const auto& s = stdio_json::as_object(v, "sampling");
          for (const auto& [sk, sv] : s) {
            if (sk == "temperature") sampling.temperature = stdio_json::as_double(sv, "temperature");
            else if (sk == "top_p") sampling.top_p = stdio_json::as_double(sv, "top_p");
            else if (sk == "top_k") sampling.top_k = stdio_json::as_u32(sv, "top_k");
            else if (sk == "seed") sampling.seed = stdio_json::as_u64(sv, "seed");
            else throw StdioRequestError{"invalid_request", "unknown sampling field: " + sk};
          }
        } else if (k == "stop_token_ids") {
          const auto& arr = stdio_json::as_array(v, "stop_token_ids");
          stop_ids.reserve(arr.size());
          for (const auto& item : arr) {
            const std::uint32_t tid = stdio_json::as_u32(item, "stop_token_ids[]");
            if (tid >= Factory::vocabulary) {
              throw StdioRequestError{"invalid_request",
                                      "stop token id outside vocabulary"};
            }
            stop_ids.push_back(tid);
          }
        } else if (k == "include_prompt_steps") {
          include_prompt_steps = stdio_json::as_bool(v, "include_prompt_steps");
        } else if (k == "profile") {
          want_profile = stdio_json::as_bool(v, "profile");
        } else if (k == "extensions") {
          const auto& ext = stdio_json::as_object(v, "extensions");
          for (const auto& [ek, ev] : ext) {
            if (ek == "trace") {
              const auto& cfg = stdio_json::as_object(ev, "extensions.trace");
              std::optional<std::filesystem::path> path;
              TraceFields fields{};
              for (const auto& [tk, tv] : cfg) {
                if (tk == "path") {
                  const std::string_view p =
                      stdio_json::as_string(tv, "extensions.trace.path");
                  if (p.empty()) {
                    throw StdioRequestError{
                        "invalid_request",
                        "extensions.trace.path must not be empty"};
                  }
                  path = std::filesystem::path(p);
                } else if (tk == "fields") {
                  const auto& arr =
                      stdio_json::as_array(tv, "extensions.trace.fields");
                  if (arr.empty()) {
                    throw StdioRequestError{
                        "invalid_request",
                        "extensions.trace.fields must not be empty"};
                  }
                  fields = TraceFields{false, false};
                  for (const auto& item : arr) {
                    const std::string_view fname =
                        stdio_json::as_string(item, "extensions.trace.fields[]");
                    if (fname == "routing") {
                      if (fields.routing) {
                        throw StdioRequestError{
                            "invalid_request",
                            "duplicate field routing in extensions.trace.fields"};
                      }
                      fields.routing = true;
                    } else if (fname == "engram") {
                      if (fields.engram) {
                        throw StdioRequestError{
                            "invalid_request",
                            "duplicate field engram in extensions.trace.fields"};
                      }
                      fields.engram = true;
                    } else {
                      throw StdioRequestError{
                          "invalid_request",
                          "unknown trace field: " + std::string(fname)};
                    }
                  }
                } else {
                  throw StdioRequestError{
                      "invalid_request",
                      "unknown field in extensions.trace: " + tk};
                }
              }
              if (!path) {
                throw StdioRequestError{"invalid_request",
                                        "missing extensions.trace.path"};
              }
              trace_req = TraceExtensionRequest{*path, fields};
            } else if (ek == "logits") {
              const auto& cfg = stdio_json::as_object(ev, "extensions.logits");
              std::optional<std::filesystem::path> path;
              for (const auto& [lk, lv] : cfg) {
                if (lk == "path") {
                  const std::string_view p =
                      stdio_json::as_string(lv, "extensions.logits.path");
                  if (p.empty()) {
                    throw StdioRequestError{
                        "invalid_request",
                        "extensions.logits.path must not be empty"};
                  }
                  path = std::filesystem::path(p);
                } else {
                  throw StdioRequestError{
                      "invalid_request",
                      "unknown field in extensions.logits: " + lk};
                }
              }
              if (!path) {
                throw StdioRequestError{"invalid_request",
                                        "missing extensions.logits.path"};
              }
              logits_req = LogitsExtensionRequest{*path};
            } else {
              throw StdioRequestError{"unsupported_extension",
                                      "unsupported extension: " + ek};
            }
          }
        } else {
          throw StdioRequestError{"invalid_request",
                                  "unknown field in generate: " + k};
        }
      }

      if (!tokens_set) {
        throw StdioRequestError{"invalid_request", "missing tokens"};
      }
      if (!max_new_set) {
        throw StdioRequestError{"invalid_request", "missing max_new_tokens"};
      }
      validate_sampling(sampling);

      df::prefill::CedPrefillConfig ced_cfg =
          df::prefill::ced_prefill_config_from_env();

      if (!do_reset) {
        if (req_capacity && *req_capacity != current_capacity) {
          throw StdioRequestError{"invalid_request",
                                  "cannot change capacity with reset=false"};
        }
        if (!session || !session->valid()) {
          throw StdioRequestError{"session_invalid",
                                  "session is invalid; reset required"};
        }
        const std::uint64_t needed =
            static_cast<std::uint64_t>(session->next_position()) + tokens.size();
        if (needed > current_capacity) {
          throw StdioRequestError{"capacity_exceeded",
                                  "prompt tokens exceed remaining session capacity"};
        }
      } else {
        const std::uint32_t cap = req_capacity.value_or(default_capacity);
        if (tokens.size() > cap) {
          throw StdioRequestError{"capacity_exceeded",
                                  "prompt tokens exceed session capacity"};
        }
      }

      std::unique_ptr<OutputFile> trace_file;
      std::unique_ptr<OutputFile> logits_file;
      if (trace_req) {
        try {
          trace_file =
              std::make_unique<OutputFile>(trace_req->path, "trace file");
        } catch (const std::system_error& err) {
          throw StdioRequestError{"invalid_request", err.what()};
        }
      }
      if (logits_req) {
        try {
          logits_file =
              std::make_unique<OutputFile>(logits_req->path, "logits file");
        } catch (const std::system_error& err) {
          if (trace_file) {
            trace_file.reset();
            std::error_code ec;
            std::filesystem::remove(trace_req->path, ec);
          }
          throw StdioRequestError{"invalid_request", err.what()};
        }
      }

      const double reset_s =
          do_reset ? reset_session(req_capacity.value_or(default_capacity)) : 0.0;

      if (trace_file) {
        trace_file->write_str(trace_header_json<Factory>());
      }
      std::unique_ptr<trace::Capture> trace_capture;
      if (trace_file && trace_req->fields.routing) {
        trace_capture = std::make_unique<trace::Capture>();
      }
      std::uint64_t trace_steps = 0;
      std::uint64_t logits_steps = 0;

      Sampler sampler(sampling);
      auto is_stop = [&](std::uint32_t tid) noexcept {
        return std::find(stop_ids.begin(), stop_ids.end(), tid) != stop_ids.end();
      };

      auto is_cancel_for_id = [&](std::string_view candidate) -> bool {
        if (candidate.empty()) return false;
        try {
          const auto parsed = stdio_json::Parser(candidate).parse();
          if (const auto* po = std::get_if<stdio_json::Object>(&parsed.data)) {
            const auto pit = po->find("op");
            const auto pid = po->find("id");
            if (pit != po->end() && pid != po->end()) {
              if (const auto* s = std::get_if<std::string>(&pit->second.data);
                  s && *s == "cancel" && po->size() == 2 &&
                  stdio_json::format_id(pid->second) == id_json) {
                return true;
              }
            }
          }
        } catch (...) {
        }
        return false;
      };

      auto poll_cancelled = [&]() -> bool {
        if (reader.consume_queued(is_cancel_for_id)) return true;
        std::string incoming;
        while (reader.try_read_line(incoming)) {
          if (incoming.empty()) continue;
          if (is_cancel_for_id(incoming)) return true;
          reader.push_back(std::move(incoming));
        }
        return reader.eof();
      };

      std::vector<StepTiming> profile_steps;
      double prompt_seconds = 0.0, generation_seconds = 0.0;
      double lookup_total = 0.0, model_total = 0.0, sampling_total = 0.0;
      std::uint32_t completion_tokens = 0;
      std::uint32_t next_token = 0;
      std::string finish_reason = "length";
      std::optional<std::uint32_t> stop_token_id;

      if (trace_file && trace_req->fields.routing) {
        ced_cfg.enabled = false;
      }

      auto emit_recorded_step = [&](bool is_generation, std::uint32_t pos,
                                    std::uint32_t input_token,
                                    const df::block::ModelStepResult* result,
                                    const std::array<df::attn::EngramRows, 2>& rows,
                                    double lookup_s, double model_s,
                                    bool produce_output, std::uint32_t gen_idx,
                                    std::unique_ptr<profile::Capture> cap) -> bool {
        double sample_s = 0.0;
        std::uint32_t out_token = 0;
        bool sampled = false;
        bool stop_hit = false;
        if (result != nullptr) {
          out_token = result->greedy_token;
          if (produce_output) {
            PhaseTimer t_sample(true);
            out_token = sampler.select(result->logits_bits, result->greedy_token);
            sample_s = t_sample.stop();
            sampled = sampler.active();
          }
          stop_hit = produce_output && is_stop(out_token);
        }

        PhaseTimer t_out(true);
        if (trace_file) {
          trace_file->write_str(trace_step_json(
              pos, is_generation, input_token, trace_req->fields,
              trace_capture.get(), rows));
          ++trace_steps;
        }
        if (logits_file && result != nullptr) {
          logits_file->write(result->logits_bits);
          ++logits_steps;
        }
        double out_s = 0.0;
        if (result != nullptr && (produce_output || include_prompt_steps)) {
          std::ostringstream ev;
          ev.imbue(std::locale::classic());
          ev << std::fixed << std::setprecision(9);
          ev << "{\"id\":" << id_json << ",\"type\":\"token\",\"position\":"
             << pos << ",\"phase\":\""
             << (is_generation ? "generation" : "prompt") << '"';
          if (produce_output) ev << ",\"generated_index\":" << gen_idx;
          ev << ",\"input_token_id\":" << input_token
             << ",\"output_token_id\":" << out_token
             << ",\"greedy_token\":" << result->greedy_token
             << ",\"sampled\":" << (sampled ? "true" : "false")
             << ",\"is_stop\":" << (stop_hit ? "true" : "false")
             << ",\"lookup_seconds\":" << lookup_s
             << ",\"model_seconds\":" << model_s
             << ",\"sampling_seconds\":" << sample_s;
          out_s = t_out.stop();
          ev << ",\"output_seconds\":" << out_s << '}';
          emit_ndjson(ev.str());
        } else {
          out_s = t_out.stop();
        }
        if (want_profile) {
          profile_steps.push_back(StepTiming{pos, is_generation, lookup_s,
                                             model_s, out_s, std::move(cap)});
        }
        (is_generation ? generation_seconds : prompt_seconds) +=
            lookup_s + model_s + sample_s + out_s;

        lookup_total += lookup_s;
        model_total += model_s;
        sampling_total += sample_s;
        if (result != nullptr) next_token = out_token;
        if (produce_output) ++completion_tokens;
        if (stop_hit) {
          finish_reason = "stop";
          stop_token_id = out_token;
          return false;
        }
        return true;
      };

      struct StdioPrefillCtx {
        decltype(poll_cancelled)& poll_fn;
        decltype(emit_recorded_step)& emit_fn;
        bool want_profile;
        std::size_t prompt_len;
        std::uint32_t max_new_tokens;
        trace::Capture* trace_capture;
        std::unique_ptr<profile::Capture> active_profile;
        bool stopped = false;
      } prefill_ctx{poll_cancelled, emit_recorded_step, want_profile,
                    tokens.size(), max_new_tokens, trace_capture.get(),
                    {}, false};

      df::prefill::CedPrefillCallbacks callbacks{};
      callbacks.context = &prefill_ctx;
      callbacks.should_cancel = [](void* raw, std::uint32_t prompt_index) {
        auto* ctx = static_cast<StdioPrefillCtx*>(raw);
        return prompt_index != 0 && ctx->poll_fn();
      };
      callbacks.wrap_step = [](void* raw, std::uint32_t,
                               df::prefill::CedPrefillPhase,
                               void (*run)(void*), void* step_ctx) {
        auto* ctx = static_cast<StdioPrefillCtx*>(raw);
        if (ctx->want_profile) {
          ctx->active_profile = std::make_unique<profile::Capture>();
        }
        if (ctx->trace_capture != nullptr) ctx->trace_capture->reset();
        profile::Activation activation(ctx->active_profile.get());
        trace::Activation trace_activation(ctx->trace_capture);
        run(step_ctx);
      };
      callbacks.after_step = [](void* raw,
                                const df::prefill::CedPrefillStepEvent& event) {
        auto* ctx = static_cast<StdioPrefillCtx*>(raw);
        const bool last_prompt = (event.prompt_index + 1 == ctx->prompt_len);
        const bool produce_output = last_prompt && ctx->max_new_tokens > 0;
        const bool ok = ctx->emit_fn(
            false, event.position, event.token_id, event.result,
            event.engram_rows, static_cast<double>(event.lookup_nanos) * 1e-9,
            static_cast<double>(event.model_nanos) * 1e-9, produce_output, 0,
            std::move(ctx->active_profile));
        if (!ok) ctx->stopped = true;
        return ok;
      };

      const auto prefill_res = df::prefill::ced_prefill(
          *session, *lookup, tokens, ced_cfg, callbacks);
      bool keep_going = prefill_res.completed && !prefill_ctx.stopped;
      if (prefill_res.cancelled) {
        finish_reason = "cancelled";
        keep_going = false;
      }

      if (keep_going && max_new_tokens > 1) {
        for (std::uint32_t k = 1; k != max_new_tokens; ++k) {
          if (session->next_position() == current_capacity) {
            finish_reason = "capacity";
            break;
          }
          if (poll_cancelled()) {
            finish_reason = "cancelled";
            break;
          }
          std::unique_ptr<profile::Capture> gen_cap;
          if (want_profile) gen_cap = std::make_unique<profile::Capture>();
          if (trace_capture) trace_capture->reset();
          PhaseTimer t_lookup(true);
          const auto rows = lookup->step(next_token);
          const double lookup_s = t_lookup.stop();
          PhaseTimer t_model(true);
          df::block::ModelStepResult result{};
          {
            profile::Activation activation(gen_cap.get());
            trace::Activation trace_activation(trace_capture.get());
            result = session->step({next_token, rows[0], rows[1]});
          }
          const double model_s = t_model.stop();
          if (!emit_recorded_step(true, session->next_position(), next_token,
                                  &result, rows, lookup_s, model_s, true, k,
                                  std::move(gen_cap))) {
            break;
          }
        }
      }

      if (trace_file) trace_file->finish();
      if (logits_file) logits_file->finish();

      std::ostringstream done;
      done.imbue(std::locale::classic());
      done << std::fixed << std::setprecision(9);
      done << "{\"id\":" << id_json << ",\"type\":\"done\",\"finish_reason\":"
           << stdio_json::quote(finish_reason) << ",\"stop_token_id\":";
      if (stop_token_id) done << *stop_token_id;
      else done << "null";
      done << ",\"prompt_tokens\":" << tokens.size()
           << ",\"completion_tokens\":" << completion_tokens
           << ",\"position\":" << session->next_position()
           << ",\"metrics\":{\"reset_seconds\":" << reset_s
           << ",\"prompt_seconds\":" << prompt_seconds
           << ",\"generation_seconds\":" << generation_seconds
           << ",\"lookup_seconds\":" << lookup_total
           << ",\"model_seconds\":" << model_total
           << ",\"sampling_seconds\":" << sampling_total
           << ",\"peak_rss_kib\":" << peak_rss_kib();
      if (ced_cfg.enabled) {
        done << ",\"ced_prefill\":{\"enabled\":true,\"replay_window\":"
             << prefill_res.stats.replay_window
             << ",\"skipped_prompt_tokens\":" << prefill_res.stats.skipped_tokens
             << ",\"replayed_prompt_tokens\":" << prefill_res.stats.replayed_tokens
             << ",\"prefix_seconds\":"
             << (static_cast<double>(prefill_res.stats.prefix_nanos) * 1e-9)
             << ",\"replay_seconds\":"
             << (static_cast<double>(prefill_res.stats.replay_nanos) * 1e-9)
             << '}';
      }
      if (trace_file || logits_file) {
        done << ",\"extensions\":{";
        bool first_ext = true;
        if (trace_file) {
          done << "\"trace\":{\"path\":"
               << stdio_json::quote(trace_req->path.string())
               << ",\"fields\":" << trace_fields_array_json(trace_req->fields)
               << ",\"steps\":" << trace_steps
               << ",\"bytes\":" << trace_file->bytes_written() << '}';
          first_ext = false;
        }
        if (logits_file) {
          if (!first_ext) done << ',';
          done << "\"logits\":{\"path\":"
               << stdio_json::quote(logits_req->path.string())
               << ",\"steps\":" << logits_steps
               << ",\"bytes\":" << logits_file->bytes_written();
          if (prefill_res.stats.logits_start_step > 0) {
            done << ",\"start_step\":" << prefill_res.stats.logits_start_step;
          }
          done << '}';
        }
        done << '}';
      }
      if (want_profile) {
        done << ",\"steps\":[";
        for (std::size_t idx = 0; idx != profile_steps.size(); ++idx) {
          const auto& st = profile_steps[idx];
          if (idx != 0) done << ',';
          done << "{\"position\":" << st.position << ",\"phase\":\""
               << (st.generation ? "generation" : "prompt")
               << "\",\"lookup_seconds\":" << st.lookup_seconds
               << ",\"model_seconds\":" << st.model_seconds
               << ",\"output_seconds\":" << st.output_seconds;
          if (st.profile) append_profile_components(done, *st.profile);
          done << '}';
        }
        done << ']';
      }
      done << "}}";
      emit_ndjson(done.str());
    } catch (const StdioRequestError& error) {
      emit_ipc_error(id_json, error.code, error.message,
                     session && session->valid());
    } catch (const std::invalid_argument& error) {
      emit_ipc_error(id_json, "invalid_request", error.what(),
                     session && session->valid());
    } catch (const std::exception& error) {
      emit_ipc_error(id_json, "runtime_error", error.what(),
                     session && session->valid());
    }
  }
}

}  // namespace df::program::detail
