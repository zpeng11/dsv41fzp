// P0056 production executor for the explicit-pool ratio-1 Reindex entry.
// Test protocol only.
//
// One request performs exactly one production call. The public full-model entry
// serves ordinary default-budget requests at the model shape; bounded private
// shapes and trace requests use the private same-core entry. The pool operation
// calls the shared select_reindex_pool helper and never scores history.
// --mxcsr=<mode> and --status=<hex flags> set the floating-point environment
// for every request; a request that changes MXCSR is a protocol fault.

#include "df/attn/reindex_indexer.h"
#include "reindex_indexer_detail.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;

constexpr std::size_t kRope = df::core::kRopeDim;
constexpr std::size_t kTopk = attn::kFullIndexerTopk;
constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
constexpr unsigned kDefaultBudget = 12288;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "reindex_indexer_exec: " << message << '\n';
  std::exit(2);
}

std::vector<std::string_view> split(std::string_view line,
                                    std::string_view separator) {
  std::vector<std::string_view> fields;
  while (true) {
    const auto end = line.find(separator);
    fields.push_back(line.substr(0, end));
    if (end == std::string_view::npos) break;
    line.remove_prefix(end + separator.size());
  }
  return fields;
}

std::uint64_t number(std::string_view text, int base) {
  std::uint64_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() || end != text.data() + text.size())
    die("malformed number");
  return value;
}

template <class T>
std::vector<T> parse_hex(std::string_view text) {
  constexpr std::size_t width = sizeof(T) * 2;
  if (text.size() % width) die("payload length is not a whole token count");
  std::vector<T> values(text.size() / width);
  for (std::size_t index = 0; index < values.size(); ++index)
    values[index] = static_cast<T>(number(text.substr(index * width, width), 16));
  return values;
}

template <class T>
std::vector<T> parse_hex(std::string_view text, std::size_t count) {
  if (text.size() != count * sizeof(T) * 2)
    die("payload length does not match shape");
  return parse_hex<T>(text);
}

std::string_view keyed(std::string_view token, std::string_view key) {
  if (!token.starts_with(key)) die("unexpected token");
  return token.substr(key.size());
}

struct Request {
  std::string_view op;
  std::vector<std::size_t> shape;
  std::uint32_t position = 0;
  bool trace = false;
  unsigned budget = kDefaultBudget;
  std::vector<std::string_view> payload;

  std::size_t rows() const { return static_cast<std::size_t>(position) + 1; }
};

Request parse(std::string_view line) {
  const auto halves = split(line, " : ");
  if (halves.size() != 2) die("request needs one payload separator");
  const auto header = split(halves[0], " ");
  if (header.size() != 5) die("expected a five-token header");
  Request request;
  request.op = header[0];
  if (request.op == "index") {
    for (const auto part : split(keyed(header[1], "shape="), "x"))
      request.shape.push_back(number(part, 10));
    if (request.shape.size() != 4) die("index shape needs four dimensions");
  } else if (request.op != "pool") {
    die("unknown operation");
  }
  const auto position = number(keyed(header[2], "position="), 10);
  if (position > std::numeric_limits<std::uint32_t>::max())
    die("position exceeds uint32");
  request.position = static_cast<std::uint32_t>(position);
  request.trace = number(keyed(header[3], "trace="), 10) != 0;
  request.budget = static_cast<unsigned>(number(keyed(header[4], "budget="), 10));
  request.payload = split(halves[1], " ; ");
  return request;
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<const T> values) {
  result += " ; ";
  result += name;
  result += '=';
  char text[12];
  for (const auto value : values) {
    std::snprintf(text, sizeof text,
                  sizeof(T) == 1 ? "%02x" : sizeof(T) == 2 ? "%04x" : "%08x",
                  static_cast<unsigned>(value));
    result += text;
  }
}

template <class T>
std::span<const T> view(const std::vector<T>& values) {
  return values;
}

std::string run_index(const Request& request) {
  if (request.payload.size() != 8) die("index payload needs eight segments");
  const std::size_t dim = request.shape[0];
  const std::size_t q_rank = request.shape[1];
  const std::size_t heads = request.shape[2];
  const std::size_t index = request.shape[3];
  const std::size_t q_width = heads * index;
  const std::size_t rows = request.rows();
  const auto x = parse_hex<std::uint16_t>(keyed(request.payload[0], "x="), dim);
  const auto qr =
      parse_hex<std::uint16_t>(keyed(request.payload[1], "qr="), q_rank);
  const auto wq_codes = parse_hex<std::uint8_t>(
      keyed(request.payload[2], "wq_codes="), q_width * q_rank);
  const auto wq_scales = parse_hex<std::uint8_t>(
      keyed(request.payload[3], "wq_scales="), (q_width / 32) * (q_rank / 32));
  const auto weights = parse_hex<std::uint16_t>(
      keyed(request.payload[4], "weights_proj_bf16="), heads * dim);
  const auto history_packed = parse_hex<std::uint8_t>(
      keyed(request.payload[5], "history_packed="), rows * index / 2);
  const auto history_scales = parse_hex<std::uint8_t>(
      keyed(request.payload[6], "history_scales="), rows * index / 32);
  const auto raw_blocks =
      parse_hex<std::uint32_t>(keyed(request.payload[7], "pool_blocks="));
  std::vector<std::int32_t> blocks(raw_blocks.size());
  std::size_t pool_slots = 0;
  for (std::size_t item = 0; item < raw_blocks.size(); ++item) {
    blocks[item] = static_cast<std::int32_t>(raw_blocks[item]);
    const std::size_t begin = raw_blocks[item] * kBlockSize;
    pool_slots += std::min(begin + kBlockSize, rows) - begin;
  }
  const std::size_t emitted = std::min(kTopk, rows);

  std::vector<std::uint8_t> q_codes(q_rank), q_input_scales(q_rank / 32);
  std::vector<std::uint32_t> accumulators(heads), rope(kRope);
  std::vector<std::uint16_t> q_projected(q_width), q_rotated(q_width),
      q_reconstructed(q_width);
  std::vector<std::uint8_t> q_packed(q_width / 2), q_scales(q_width / 32);
  std::vector<std::uint16_t> weights_projected(heads), weights_scaled(heads);
  std::vector<std::uint16_t> k_row(index), pool_scores(pool_slots);
  std::vector<std::int32_t> slots(pool_slots), work_selected(emitted);
  std::vector<std::int32_t> selected(emitted);
  std::vector<std::uint16_t> tr_q_projected(q_width), tr_q_rotated(q_width);
  std::vector<std::uint8_t> tr_q_packed(q_width / 2), tr_q_scales(q_width / 32);
  std::vector<std::uint16_t> tr_weights_projected(heads),
      tr_weights_scaled(heads), tr_pool_scores(pool_slots);
  std::vector<std::int32_t> tr_slots(pool_slots);

  attn::ReindexIndexerWorkspace work{};
  work.q_projection = {q_codes, q_input_scales};
  work.weights_projection.accumulator_bits = accumulators;
  work.q_rope.rotated_bits = rope;
  work.q_projected_bf16 = q_projected;
  work.q_rotated_bf16 = q_rotated;
  work.q_reconstructed_bf16 = q_reconstructed;
  work.q_packed = q_packed;
  work.q_scales = q_scales;
  work.weights_projected_bf16 = weights_projected;
  work.weights_scaled_bf16 = weights_scaled;
  work.k_row_bf16 = k_row;
  work.pool_score_bf16 = pool_scores;
  work.pool_slots = slots;
  work.selected = work_selected;
  const detail::ReindexIndexerTrace trace{
      tr_q_projected,       tr_q_rotated,      tr_q_packed, tr_q_scales,
      tr_weights_projected, tr_weights_scaled, tr_slots,    tr_pool_scores};
  const attn::FullIndexerHistory history{history_packed, history_scales};
  const attn::CandidatePool pool{request.position, rows, blocks};
  const attn::FullIndexerParams params{
      df::quant::Fp8Matrix{q_width, q_rank, wq_codes, wq_scales}, weights};
  const detail::ReindexIndexerShape shape{dim, q_rank, heads, index};
  const bool public_call =
      dim == attn::kFullIndexerDim && q_rank == attn::kFullIndexerQRank &&
      heads == attn::kFullIndexerHeads &&
      index == attn::kFullIndexerIndexHeadDim && !request.trace &&
      request.budget == kDefaultBudget;

  std::span<const std::int32_t> returned;
  if (public_call) {
    returned = attn::reindex_indexer(x, qr, request.position, history, pool,
                                     params, work, selected);
  } else if (request.trace) {
    returned = detail::trace_reindex_indexer(x, qr, request.position, history,
                                             pool, params, work, selected,
                                             trace, shape, request.budget);
  } else {
    returned = detail::evaluate_reindex_indexer(
        x, qr, request.position, history, pool, params, work, selected,
        nullptr, shape, request.budget);
  }

  std::string result = "ok";
  segment(result, "selected", returned);
  if (request.trace) {
    segment(result, "q_projected_bf16", view(tr_q_projected));
    segment(result, "q_rotated_bf16", view(tr_q_rotated));
    segment(result, "q_packed", view(tr_q_packed));
    segment(result, "q_scales", view(tr_q_scales));
    segment(result, "weights_projected_bf16", view(tr_weights_projected));
    segment(result, "weights_scaled_bf16", view(tr_weights_scaled));
    segment(result, "pool_slots", view(tr_slots));
    segment(result, "pool_score_bf16", view(tr_pool_scores));
  }
  return result;
}

std::string run_pool(const Request& request) {
  if (request.payload.size() != 2) die("pool payload needs two segments");
  const auto scores =
      parse_hex<std::uint16_t>(keyed(request.payload[0], "score_bf16="));
  const auto raw_slots =
      parse_hex<std::uint32_t>(keyed(request.payload[1], "pool_slots="));
  if (scores.empty() || scores.size() != raw_slots.size())
    die("pool scores and slots differ in length");
  std::vector<std::int32_t> slots(raw_slots.begin(), raw_slots.end());
  std::vector<std::int32_t> selected(std::min(kTopk, scores.size()));
  const std::size_t returned =
      detail::select_reindex_pool(scores, slots, selected);
  std::string result = "ok";
  segment(result, "selected",
          std::span<const std::int32_t>(selected).first(returned));
  return result;
}

std::string run_request(const Request& request) {
  try {
    return request.op == "index" ? run_index(request) : run_pool(request);
  } catch (const std::invalid_argument&) {
    return "err kind=invalid_argument";
  } catch (const std::runtime_error&) {
    return "err kind=runtime_error";
  }
}

unsigned csr(std::string_view name) {
  const unsigned value = (_mm_getcsr() & ~0xE07Fu) | 0x1F80u;
  if (name == "default") return value;
  if (name == "up") return value | 0x4000u;
  if (name == "down") return value | 0x2000u;
  if (name == "zero") return value | 0x6000u;
  if (name == "ftz") return value | 0x8000u;
  if (name == "daz") return value | 0x0040u;
  if (name == "ftz_daz") return value | 0x8040u;
  die("unknown MXCSR mode");
}

}  // namespace

int main(int argc, char** argv) {
  std::string_view mode = "default";
  unsigned status = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string_view argument = argv[i];
    if (argument.starts_with("--mxcsr=")) mode = argument.substr(8);
    else if (argument.starts_with("--status=")) {
      const auto value = number(argument.substr(9), 16);
      if (value & ~0x3Fu) die("status exceeds MXCSR flags");
      status = static_cast<unsigned>(value);
    } else die("unknown argument");
  }
  const unsigned initial = csr(mode) | status;
  _mm_setcsr(initial);

  std::ios::sync_with_stdio(false);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    const std::string response = run_request(parse(line));
    if (_mm_getcsr() != initial) die("production call changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  return std::cout ? 0 : 2;
}
