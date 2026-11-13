// P0055 production executor for ratio-1 index rows, explicit-history candidate
// retrieval and pure block selection. Test protocol only.
//
// One request performs exactly one production call. The public full-model
// entries serve ordinary default-budget requests at the model shape; bounded
// private shapes and trace requests use the private same-core entries; the
// pool operation calls the shared block-selection helper. --mxcsr=<mode> and
// --status=<hex flags> set the floating-point environment for every request;
// a request that changes MXCSR is a protocol fault.

#include "candidate_indexer_detail.h"
#include "df/attn/candidate_indexer.h"
#include "df/attn/ratio1_index_k.h"
#include "ratio1_index_k_detail.h"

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
constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
constexpr std::size_t kTopkBlocks = attn::kCandidateTopkBlocks;
constexpr unsigned kDefaultBudget = 12288;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "candidate_indexer_exec: " << message << '\n';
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
std::vector<T> parse_hex(std::string_view text, std::size_t count) {
  constexpr std::size_t width = sizeof(T) * 2;
  if (text.size() != count * width) die("payload length does not match shape");
  std::vector<T> values(count);
  for (std::size_t index = 0; index < count; ++index)
    values[index] = static_cast<T>(number(text.substr(index * width, width), 16));
  return values;
}

std::string_view keyed(std::string_view token, std::string_view key) {
  if (!token.starts_with(key)) die("unexpected token");
  return token.substr(key.size());
}

std::vector<std::size_t> dims(std::string_view text, std::size_t count) {
  const auto parts = split(text, "x");
  if (parts.size() != count) die("shape has the wrong rank");
  std::vector<std::size_t> values;
  for (const auto part : parts) values.push_back(number(part, 10));
  return values;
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
  const std::size_t rank =
      request.op == "row" ? 3 : request.op == "index" ? 4 : 0;
  if (rank == 0 && request.op != "pool") die("unknown operation");
  if (rank != 0) request.shape = dims(keyed(header[1], "shape="), rank);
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

std::string run_row(const Request& request) {
  if (request.payload.size() != 5) die("row payload needs five segments");
  const std::size_t dim = request.shape[0];
  const std::size_t head = request.shape[1];
  const std::size_t index = request.shape[2];
  const auto x = parse_hex<std::uint16_t>(keyed(request.payload[0], "x="), dim);
  const auto wkv = parse_hex<std::uint16_t>(
      keyed(request.payload[1], "wkv_weight_bf16="), head * dim);
  const auto norm = parse_hex<std::uint16_t>(
      keyed(request.payload[2], "norm_weight_bf16="), head);
  const auto wk = parse_hex<std::uint16_t>(
      keyed(request.payload[3], "wk_weight_bf16="), index * head);
  const auto k_norm = parse_hex<std::uint16_t>(
      keyed(request.payload[4], "k_norm_weight_bf16="), index);

  std::vector<std::uint32_t> projection(head), index_projection(index);
  std::vector<std::uint32_t> norm_normalized(head), norm_weighted(head);
  std::vector<std::uint32_t> index_normalized(index), index_weighted(index);
  std::vector<std::uint32_t> rope(kRope);
  std::vector<std::uint16_t> projected(head), latent(head);
  std::vector<std::uint16_t> index_projected(index), index_norm(index),
      index_rotated(index);
  std::vector<std::uint8_t> packed(index / 2), scales(index / 32);
  std::vector<std::uint16_t> tr_projected(head), tr_latent(head);
  std::vector<std::uint16_t> tr_index_projected(index),
      tr_index_normalized(index), tr_index_rotated(index);

  attn::Ratio1IndexKWorkspace work{};
  work.projection.accumulator_bits = projection;
  work.index_projection.accumulator_bits = index_projection;
  work.norm = {norm_normalized, norm_weighted};
  work.index_norm = {index_normalized, index_weighted};
  work.rope.rotated_bits = rope;
  work.projected_bf16 = projected;
  work.latent_bf16 = latent;
  work.index_projected_bf16 = index_projected;
  work.index_normalized_bf16 = index_norm;
  work.index_rotated_bf16 = index_rotated;
  const detail::Ratio1IndexKTrace trace{tr_projected, tr_latent,
                                        tr_index_projected,
                                        tr_index_normalized, tr_index_rotated};
  const attn::Ratio1IndexKParams params{wkv, norm, wk, k_norm};
  const detail::Ratio1IndexKShape shape{dim, head, index};
  const bool public_call =
      dim == attn::kRatio1IndexKDim && head == attn::kRatio1IndexKHeadDim &&
      index == attn::kRatio1IndexKIndexHeadDim && !request.trace &&
      request.budget == kDefaultBudget;

  attn::Ratio1IndexKRow row{};
  if (public_call) {
    row = attn::ratio1_index_k(x, request.position, params, work, packed,
                               scales);
  } else if (request.trace) {
    row = detail::trace_ratio1_index_k(x, request.position, params, work,
                                       packed, scales, trace, shape,
                                       request.budget);
  } else {
    row = detail::evaluate_ratio1_index_k(x, request.position, params, work,
                                          packed, scales, nullptr, shape,
                                          request.budget);
  }

  std::string result = "ok";
  segment(result, "packed", row.packed);
  segment(result, "scales", row.scales);
  result += " ; row_position=" + std::to_string(row.position);
  if (request.trace) {
    segment(result, "projected_bf16", view(tr_projected));
    segment(result, "latent_bf16", view(tr_latent));
    segment(result, "index_projected_bf16", view(tr_index_projected));
    segment(result, "index_normalized_bf16", view(tr_index_normalized));
    segment(result, "index_rotated_bf16", view(tr_index_rotated));
  }
  return result;
}

std::string run_index(const Request& request) {
  if (request.payload.size() != 7) die("index payload needs seven segments");
  const std::size_t dim = request.shape[0];
  const std::size_t q_rank = request.shape[1];
  const std::size_t heads = request.shape[2];
  const std::size_t index = request.shape[3];
  const std::size_t q_width = heads * index;
  const std::size_t rows = request.rows();
  const std::size_t emitted = std::min(rows, attn::kFullIndexerTopk);
  const std::size_t blocks = (rows + kBlockSize - 1) / kBlockSize;
  const std::size_t pool = std::min(blocks, kTopkBlocks);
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

  std::vector<std::uint8_t> q_codes(q_rank), q_input_scales(q_rank / 32);
  std::vector<std::uint32_t> accumulators(heads), rope(kRope);
  std::vector<std::uint16_t> q_projected(q_width), q_rotated(q_width),
      q_reconstructed(q_width);
  std::vector<std::uint8_t> q_packed(q_width / 2), q_scales(q_width / 32);
  std::vector<std::uint16_t> weights_projected(heads), weights_scaled(heads);
  std::vector<std::uint16_t> k_row(index), scores(rows), block_scores(blocks);
  std::vector<std::int32_t> work_selected(emitted), work_blocks(pool);
  std::vector<std::int32_t> selected(emitted), candidate_blocks(pool);
  std::vector<std::uint16_t> tr_q_projected(q_width), tr_q_rotated(q_width);
  std::vector<std::uint8_t> tr_q_packed(q_width / 2), tr_q_scales(q_width / 32);
  std::vector<std::uint16_t> tr_weights_projected(heads),
      tr_weights_scaled(heads), tr_scores(rows), tr_block_scores(blocks);

  attn::CandidateIndexerWorkspace work{};
  work.indexer.q_projection = {q_codes, q_input_scales};
  work.indexer.weights_projection.accumulator_bits = accumulators;
  work.indexer.q_rope.rotated_bits = rope;
  work.indexer.q_projected_bf16 = q_projected;
  work.indexer.q_rotated_bf16 = q_rotated;
  work.indexer.q_reconstructed_bf16 = q_reconstructed;
  work.indexer.q_packed = q_packed;
  work.indexer.q_scales = q_scales;
  work.indexer.weights_projected_bf16 = weights_projected;
  work.indexer.weights_scaled_bf16 = weights_scaled;
  work.indexer.k_row_bf16 = k_row;
  work.indexer.score_bf16 = scores;
  work.indexer.selected = work_selected;
  work.block_score_bf16 = block_scores;
  work.candidate_blocks = work_blocks;
  const detail::CandidateIndexerTrace trace{
      tr_q_projected,       tr_q_rotated,      tr_q_packed, tr_q_scales,
      tr_weights_projected, tr_weights_scaled, tr_scores,   tr_block_scores};
  const attn::FullIndexerHistory history{history_packed, history_scales};
  const attn::FullIndexerParams params{
      df::quant::Fp8Matrix{q_width, q_rank, wq_codes, wq_scales}, weights};
  const detail::CandidateIndexerShape shape{dim, q_rank, heads, index};
  const bool public_call =
      dim == attn::kFullIndexerDim && q_rank == attn::kFullIndexerQRank &&
      heads == attn::kFullIndexerHeads &&
      index == attn::kFullIndexerIndexHeadDim && !request.trace &&
      request.budget == kDefaultBudget;

  attn::CandidateIndexerOutput output{};
  if (public_call) {
    output = attn::candidate_indexer(x, qr, request.position, history, params,
                                     work, selected, candidate_blocks);
  } else if (request.trace) {
    output = detail::trace_candidate_indexer(
        x, qr, request.position, history, params, work, selected,
        candidate_blocks, trace, shape, request.budget);
  } else {
    output = detail::evaluate_candidate_indexer(
        x, qr, request.position, history, params, work, selected,
        candidate_blocks, nullptr, shape, request.budget);
  }

  std::string result = "ok";
  segment(result, "selected", output.selected);
  segment(result, "blocks", output.pool.blocks);
  result += " ; pool_position=" + std::to_string(output.pool.position);
  result += " ; visible_rows=" + std::to_string(output.pool.visible_rows);
  if (request.trace) {
    segment(result, "q_projected_bf16", view(tr_q_projected));
    segment(result, "q_rotated_bf16", view(tr_q_rotated));
    segment(result, "q_packed", view(tr_q_packed));
    segment(result, "q_scales", view(tr_q_scales));
    segment(result, "weights_projected_bf16", view(tr_weights_projected));
    segment(result, "weights_scaled_bf16", view(tr_weights_scaled));
    segment(result, "score_bf16", view(tr_scores));
    segment(result, "block_score_bf16", view(tr_block_scores));
  }
  return result;
}

std::string run_pool(const Request& request) {
  if (request.payload.size() != 1) die("pool payload needs one segment");
  const std::size_t rows = request.rows();
  const std::size_t blocks = (rows + kBlockSize - 1) / kBlockSize;
  const auto scores =
      parse_hex<std::uint16_t>(keyed(request.payload[0], "score_bf16="), rows);
  std::vector<std::uint16_t> block_scores(blocks);
  std::vector<std::int32_t> pool(std::min(blocks, kTopkBlocks));
  const std::size_t returned =
      detail::select_candidate_blocks(scores, block_scores, pool);
  std::string result = "ok";
  segment(result, "block_score_bf16", view(block_scores));
  segment(result, "blocks", std::span<const std::int32_t>(pool).first(returned));
  return result;
}

std::string run_request(const Request& request) {
  try {
    if (request.op == "row") return run_row(request);
    if (request.op == "index") return run_index(request);
    return run_pool(request);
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
