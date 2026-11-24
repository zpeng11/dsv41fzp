// P0078 test-only checkpoint executor for the model first/last stages.
//
// The harness owns only the packed read-only rows and the artificial finite
// residual/pre; the production core owns embedding expansion, hc_pre, RMSNorm,
// head logits and greedy selection.
//
// Wire p0078-model-io-ckpt-v1 (stdin text, absolute paths hex-encoded):
//   head op=run protocol=p0078-model-io-ckpt-v1 d=<D> vocabulary=<V> tokens=<N>
//   file <index> <absolute-path-as-hex>
//   embed|head_w|norm <file-index> <offset> <length>
//   token <packed-index>                 (exactly N lines)
//   residual <H*D little-endian BF16 words>
//   pre <H little-endian FP32 words>
// The three weight descriptors are packed BF16 rows: embed/head are V*D words,
// norm is D words. The packed index selects an embedding row directly; the real
// checkpoint row ids are reported by the Python spec. Success prints one line:
//   ok ; collapsed_bf16= ; normalized_bf16= ; logits_bits= ; greedy=
//      ; embed_0= ; ... ; embed_<N-1>=
// Descriptor, material, protocol and environment faults exit 2 with empty stdout.

#include "../core/ckpt_exec_support.h"
#include "df/core/mhc.h"
#include "model_io.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace detail = df::block::detail;
namespace core = df::core;
namespace support = df::test::ckpt;

constexpr std::string_view kProgram = "model_io_ckpt_exec";
constexpr std::string_view kProtocol = "p0078-model-io-ckpt-v1";
constexpr std::size_t kH = core::kMhcCopies;
constexpr std::size_t kMaxExtent = std::size_t{1} << 20;

[[noreturn]] void fail(std::string_view kind, const std::string& detail) {
  support::die(std::string(kProgram), std::string(kind) + ": " + detail);
}

std::string program() { return std::string(kProgram); }

std::string path_from_hex(std::string_view text) {
  if (text.empty() || text.size() % 2 != 0)
    fail("protocol", "path must be nonempty even-length hex");
  std::string path;
  path.reserve(text.size() / 2);
  for (std::size_t index = 0; index < text.size(); index += 2) {
    const auto value = static_cast<unsigned>(
        support::integer(text.substr(index, 2), 16, "path byte", program()));
    if (value == 0) fail("protocol", "path contains NUL");
    path.push_back(static_cast<char>(value));
  }
  if (path.front() != '/') fail("protocol", "path must be absolute");
  return path;
}

std::size_t number(std::string_view text, const char* name) {
  const std::uint64_t value = support::integer(text, 10, name, program());
  if (value > std::numeric_limits<std::size_t>::max())
    fail("protocol", std::string(name) + " exceeds size_t");
  return static_cast<std::size_t>(value);
}

std::string_view field(const std::vector<std::string_view>& fields, std::string_view key) {
  for (const std::string_view item : fields) {
    if (item.size() > key.size() && item.substr(0, key.size()) == key &&
        item[key.size()] == '=')
      return item.substr(key.size() + 1);
  }
  fail("protocol", "missing field " + std::string(key));
}

std::uint32_t word(std::string_view text, std::size_t bytes) {
  if (text.size() != 2 * bytes) fail("protocol", "hex word has wrong width");
  return static_cast<std::uint32_t>(support::integer(text, 16, "hex word", program()));
}

struct Request {
  std::size_t d = 0;
  std::size_t vocabulary = 0;
  std::vector<std::string> paths;
  support::Descriptor embedding{};
  support::Descriptor head{};
  support::Descriptor norm{};
  std::vector<std::size_t> tokens;
  std::vector<std::uint16_t> residual;
  std::vector<std::uint32_t> pre;
};

Request parse(std::string_view input) {
  std::vector<std::vector<std::string_view>> lines;
  std::size_t start = 0;
  while (start <= input.size()) {
    std::size_t end = input.find('\n', start);
    if (end == std::string_view::npos) end = input.size();
    const auto line = input.substr(start, end - start);
    if (!line.empty()) lines.push_back(support::split(line));
    if (end == input.size()) break;
    start = end + 1;
  }
  if (lines.empty()) fail("protocol", "empty request");
  const auto& header = lines.front();
  if (header.empty() || header[0] != "head") fail("protocol", "missing head line");
  if (field(header, "op") != "run") fail("protocol", "op is not run");
  if (field(header, "protocol") != kProtocol) fail("protocol", "protocol mismatch");
  Request request;
  request.d = number(field(header, "d"), "d");
  request.vocabulary = number(field(header, "vocabulary"), "vocabulary");
  const std::size_t tokens = number(field(header, "tokens"), "tokens");
  if (request.d == 0 || request.d > kMaxExtent || request.vocabulary == 0 ||
      request.vocabulary > kMaxExtent)
    fail("shape", "d and vocabulary must be in [1, 2^20]");
  if (tokens == 0 || tokens > kMaxExtent) fail("protocol", "tokens out of range");
  for (std::size_t index = 1; index < lines.size(); ++index) {
    const auto& fields = lines[index];
    if (fields.empty()) continue;
    if (fields[0] == "file") {
      if (fields.size() != 3) fail("protocol", "file line field count");
      if (number(fields[1], "file index") != request.paths.size())
        fail("protocol", "file indices must be consecutive from zero");
      request.paths.push_back(path_from_hex(fields[2]));
    } else if (fields[0] == "embed") {
      request.embedding = support::descriptor(fields, 1, program());
    } else if (fields[0] == "head_w") {
      request.head = support::descriptor(fields, 1, program());
    } else if (fields[0] == "norm") {
      request.norm = support::descriptor(fields, 1, program());
    } else if (fields[0] == "token") {
      if (fields.size() != 2) fail("protocol", "token line field count");
      const std::size_t token = number(fields[1], "token");
      if (token >= request.vocabulary) fail("protocol", "token outside packed rows");
      request.tokens.push_back(token);
    } else if (fields[0] == "residual") {
      if (fields.size() != 1 + kH * request.d) fail("protocol", "residual width");
      request.residual.clear();
      for (std::size_t index = 1; index < fields.size(); ++index)
        request.residual.push_back(static_cast<std::uint16_t>(word(fields[index], 2)));
    } else if (fields[0] == "pre") {
      if (fields.size() != 1 + kH) fail("protocol", "pre width");
      request.pre.clear();
      for (std::size_t index = 1; index < fields.size(); ++index)
        request.pre.push_back(word(fields[index], 4));
    } else {
      fail("protocol", "unknown line " + std::string(fields[0]));
    }
  }
  if (request.paths.size() != 3 || request.tokens.size() != tokens ||
      request.residual.empty() || request.pre.empty())
    fail("protocol", "missing file, token, residual or pre lines");
  return request;
}

std::string run(const Request& request) {
  const std::vector<support::MappedFile> files = support::map_all(request.paths);
  const std::size_t rows = request.vocabulary * request.d;
  const std::vector<std::uint16_t> embedding =
      support::copy<std::uint16_t>(files, request.embedding, "embedding");
  const std::vector<std::uint16_t> head =
      support::copy<std::uint16_t>(files, request.head, "head");
  const std::vector<std::uint16_t> norm =
      support::copy<std::uint16_t>(files, request.norm, "norm");
  if (embedding.size() != rows || head.size() != rows || norm.size() != request.d)
    fail("shape", "packed weight extents do not match d/vocabulary");

  const detail::ModelIoShape shape{request.d, request.vocabulary};
  detail::ModelIoWeights weights{
      std::span<const std::uint16_t>(embedding.data(), embedding.size()),
      std::span<const std::uint16_t>(norm.data(), norm.size()),
      std::span<const std::uint16_t>(head.data(), head.size())};
  std::vector<std::uint32_t> collapsed_bits(request.d);
  std::vector<std::uint32_t> normalized_bits(request.d);
  std::vector<std::uint32_t> weighted_bits(request.d);
  std::vector<std::uint16_t> collapsed_bf16(request.d);
  std::vector<std::uint16_t> normalized_bf16(request.d);
  detail::ModelIoWorkspace workspace{
      std::span<std::uint32_t>(collapsed_bits.data(), collapsed_bits.size()),
      std::span<std::uint32_t>(normalized_bits.data(), normalized_bits.size()),
      std::span<std::uint32_t>(weighted_bits.data(), weighted_bits.size()),
      std::span<std::uint16_t>(collapsed_bf16.data(), collapsed_bf16.size()),
      std::span<std::uint16_t>(normalized_bf16.data(), normalized_bf16.size())};
  std::vector<std::uint32_t> logits(request.vocabulary);
  std::vector<std::vector<std::uint16_t>> embedded(
      request.tokens.size(), std::vector<std::uint16_t>(kH * request.d));
  std::size_t greedy = 0;

  const support::Outcome outcome = support::guarded([&] {
    detail::validate_model_io_weights(weights, shape);
    for (std::size_t index = 0; index < request.tokens.size(); ++index) {
      (void)detail::run_model_embedding(
          static_cast<std::uint32_t>(request.tokens[index]), weights, shape,
          embedded[index]);
    }
    greedy = detail::run_model_finish(
        std::span<const std::uint16_t>(request.residual.data(), request.residual.size()),
        std::span<const std::uint32_t>(request.pre.data(), request.pre.size()),
        weights, shape, workspace, logits);
  }, program());
  if (outcome.kind != support::Outcome::ok)
    support::fail(support::kind_name(outcome.kind), outcome.message);

  std::string response = "ok";
  support::segment(response, "collapsed_bf16",
                   std::span<const std::uint16_t>(collapsed_bf16), 2);
  support::segment(response, "normalized_bf16",
                   std::span<const std::uint16_t>(normalized_bf16), 2);
  support::segment(response, "logits_bits",
                   std::span<const std::uint32_t>(logits), 4);
  response += " ; greedy=" + std::to_string(greedy);
  for (std::size_t index = 0; index < embedded.size(); ++index)
    support::segment(response, "embed_" + std::to_string(index),
                     std::span<const std::uint16_t>(embedded[index]), 2);
  return response;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  const std::string input((std::istreambuf_iterator<char>(std::cin)),
                          std::istreambuf_iterator<char>());
  try {
    std::cout << run(parse(input)) << '\n';
  } catch (const std::exception& error) {
    support::die(std::string(kProgram),
                 "unexpected failure: " + std::string(error.what()));
  }
  return std::cout ? 0 : 2;
}
