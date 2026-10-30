// P0055 unified production executor for ratio-1 row, explicit-history retrieval
// and pure block selection. Test protocol only.
//
// One request performs exactly one production call. The public full-model
// entries are used only for an ordinary correct request; bounded private shapes
// and trace requests use the private same-core entries; the pool operation calls
// the shared block-selection helper and never reruns the Q history path. No
// numerical result, trace or hidden output is derived or repaired here.

#include "candidate_indexer_detail.h"
#include "candidate_indexer_production_fixture.h"
#include "df/attn/candidate_indexer.h"
#include "df/attn/ratio1_index_k.h"
#include "ratio1_index_k_detail.h"

#include <algorithm>
#include <array>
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
#include <type_traits>
#include <utility>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;
using candidate_indexer_test::CandidateArena;
using candidate_indexer_test::CandidateInputs;
using candidate_indexer_test::CandidateShape;
using candidate_indexer_test::PoolArena;
using candidate_indexer_test::Ratio1Arena;
using candidate_indexer_test::Ratio1Inputs;
using candidate_indexer_test::Ratio1Shape;
using candidate_indexer_test::kBlockSize;
using candidate_indexer_test::kTopkBlocks;

constexpr std::string_view kVersion = "candidate-indexer-v1";
constexpr std::size_t kPublicRowDim = 5120;
constexpr std::size_t kPublicRowHeadDim = 512;
constexpr std::size_t kPublicRowIndexHeadDim = 128;
constexpr std::size_t kPublicDim = 5120;
constexpr std::size_t kPublicQRank = 1280;
constexpr std::size_t kPublicHeads = 32;
constexpr std::size_t kPublicIndex = 128;
constexpr std::size_t kMaxRequestBytes = std::size_t{32} << 20;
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

void require_digits(std::string_view text, int base) {
  if (text.empty()) die("malformed number");
  for (const char value : text) {
    const bool digit = value >= '0' && value <= '9';
    const bool lower = base == 16 && value >= 'a' && value <= 'f';
    if (!digit && !lower) die("malformed number");
  }
}

std::uint64_t number(std::string_view text, int base) {
  require_digits(text, base);
  std::uint64_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (error != std::errc() || end != text.data() + text.size())
    die("malformed number");
  return value;
}

std::uint32_t uint32_number(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<std::uint32_t>::max())
    die("number exceeds uint32");
  return static_cast<std::uint32_t>(value);
}

unsigned unsigned_number(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<unsigned>::max())
    die("number exceeds unsigned");
  return static_cast<unsigned>(value);
}

std::size_t dimension(std::string_view text) {
  const std::uint64_t value = number(text, 10);
  if (value > std::numeric_limits<std::size_t>::max())
    die("dimension exceeds size_t");
  return static_cast<std::size_t>(value);
}

std::uint64_t hex_token(std::string_view text, std::size_t width) {
  if (text.size() != width) die("malformed hex width");
  return number(text, 16);
}

template <class T>
void parse_contiguous(std::string_view text, std::vector<T>& values,
                      std::size_t count, std::size_t width) {
  if (count > std::numeric_limits<std::size_t>::max() / width)
    die("payload count overflows");
  if (text.size() != count * width) die("payload length does not match shape");
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t value =
        hex_token(text.substr(index * width, width), width);
    if (value > std::numeric_limits<T>::max()) die("payload value is too wide");
    values[index] = static_cast<T>(value);
  }
}

struct Request {
  enum class Op { kRow, kIndex, kPool };

  Op op = Op::kRow;
  Ratio1Shape row_shape;
  CandidateShape index_shape;
  std::size_t pool_block_size = kBlockSize;
  std::size_t pool_topk_blocks = kTopkBlocks;
  std::uint32_t position = 0;
  bool trace = false;
  std::string variant = "correct";
  unsigned budget = kDefaultBudget;

  std::vector<std::uint16_t> x, qr, weights_proj;
  std::vector<std::uint16_t> wkv, norm, wk, k_norm;
  std::vector<std::uint8_t> wq_codes, wq_scales;
  std::vector<std::uint8_t> history_packed, history_scales;
  std::vector<std::uint16_t> scores;
};

constexpr std::array<std::string_view, 3> kVariants = {{
    "correct",
    "short-out",
    "alias-work",
}};

bool is_variant(std::string_view value) {
  return std::find(kVariants.begin(), kVariants.end(), value) != kVariants.end();
}

Ratio1Shape parse_row_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 3) die("row shape needs three dimensions");
  const bool private_shape =
      parts[0] == "32" && parts[1] == "64" &&
      (parts[2] == "64" || parts[2] == "96");
  const bool public_shape = parts[0] == "5120" && parts[1] == "512" &&
                            parts[2] == "128";
  if (!private_shape && !public_shape)
    die("row shape is outside the test protocol");
  return Ratio1Shape{dimension(parts[0]), dimension(parts[1]),
                     dimension(parts[2])};
}

CandidateShape parse_index_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 4) die("index shape needs four dimensions");
  const bool private_shape =
      parts[0] == "32" && parts[1] == "32" && parts[2] == "2" &&
      (parts[3] == "64" || parts[3] == "96");
  const bool public_shape = parts[0] == "5120" && parts[1] == "1280" &&
                            parts[2] == "32" && parts[3] == "128";
  if (!private_shape && !public_shape)
    die("index shape is outside the test protocol");
  return CandidateShape{dimension(parts[0]), dimension(parts[1]),
                        dimension(parts[2]), dimension(parts[3])};
}

std::pair<std::size_t, std::size_t> parse_pool_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 2) die("pool shape needs block size and block limit");
  if (parts[0] != "8" || parts[1] != "2048")
    die("pool shape is outside the test protocol");
  return {dimension(parts[0]), dimension(parts[1])};
}

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 7 || header[0] != kVersion || !header[1].starts_with("op="))
    die("expected one candidate-indexer-v1 request header");

  Request request;
  const auto op_text = header[1].substr(3);
  if (op_text == "row") request.op = Request::Op::kRow;
  else if (op_text == "index") request.op = Request::Op::kIndex;
  else if (op_text == "pool") request.op = Request::Op::kPool;
  else die("unknown operation");

  if (!header[2].starts_with("shape=")) die("missing shape");
  const auto shape_text = header[2].substr(6);
  if (request.op == Request::Op::kRow)
    request.row_shape = parse_row_shape(shape_text);
  else if (request.op == Request::Op::kIndex)
    request.index_shape = parse_index_shape(shape_text);
  else {
    const auto pool = parse_pool_shape(shape_text);
    request.pool_block_size = pool.first;
    request.pool_topk_blocks = pool.second;
  }

  if (!header[3].starts_with("position=")) die("missing position");
  request.position = uint32_number(header[3].substr(9));
  if (!header[4].starts_with("trace=")) die("missing trace");
  const auto trace_text = header[4].substr(6);
  if (trace_text == "0") request.trace = false;
  else if (trace_text == "1") request.trace = true;
  else die("trace must be 0 or 1");
  if (!header[5].starts_with("variant=")) die("missing variant");
  request.variant = std::string(header[5].substr(8));
  if (!is_variant(request.variant)) die("unknown variant");
  if (!header[6].starts_with("budget=")) die("missing budget");
  request.budget = unsigned_number(header[6].substr(7));

  if (request.op == Request::Op::kPool) {
    if (request.trace) die("pool trace must be 0");
    if (request.budget != kDefaultBudget)
      die("pool budget must be 12288");
  }

  const auto payload = line.substr(payload_at + 3);
  const auto segments = split(payload, " ; ");

  if (request.op == Request::Op::kRow) {
    constexpr std::array<std::string_view, 5> names = {
        "x", "wkv_weight_bf16", "norm_weight_bf16", "wk_weight_bf16",
        "k_norm_weight_bf16"};
    if (segments.size() != names.size()) die("row payload needs five segments");
    std::array<std::string_view, 5> values{};
    for (std::size_t index = 0; index < segments.size(); ++index) {
      const auto equal = segments[index].find('=');
      if (equal == std::string_view::npos ||
          segments[index].find('=', equal + 1) != std::string_view::npos)
        die("malformed payload segment");
      if (segments[index].substr(0, equal) != names[index])
        die("payload segments are out of order");
      values[index] = segments[index].substr(equal + 1);
    }
    const Ratio1Shape& shape = request.row_shape;
    parse_contiguous(values[0], request.x, shape.dim, 4);
    parse_contiguous(values[1], request.wkv, shape.head_dim * shape.dim, 4);
    parse_contiguous(values[2], request.norm, shape.head_dim, 4);
    parse_contiguous(values[3], request.wk,
                     shape.index_head_dim * shape.head_dim, 4);
    parse_contiguous(values[4], request.k_norm, shape.index_head_dim, 4);
  } else if (request.op == Request::Op::kIndex) {
    constexpr std::array<std::string_view, 7> names = {
        "x", "qr", "wq_codes", "wq_scales", "weights_proj_bf16",
        "history_packed", "history_scales"};
    if (segments.size() != names.size())
      die("index payload needs seven segments");
    std::array<std::string_view, 7> values{};
    for (std::size_t index = 0; index < segments.size(); ++index) {
      const auto equal = segments[index].find('=');
      if (equal == std::string_view::npos ||
          segments[index].find('=', equal + 1) != std::string_view::npos)
        die("malformed payload segment");
      if (segments[index].substr(0, equal) != names[index])
        die("payload segments are out of order");
      values[index] = segments[index].substr(equal + 1);
    }
    const CandidateShape& shape = request.index_shape;
    const std::size_t rows = static_cast<std::size_t>(request.position) + 1;
    const std::size_t q_width = shape.heads * shape.index_head_dim;
    parse_contiguous(values[0], request.x, shape.dim, 4);
    parse_contiguous(values[1], request.qr, shape.q_rank, 4);
    parse_contiguous(values[2], request.wq_codes, q_width * shape.q_rank, 2);
    parse_contiguous(values[3], request.wq_scales,
                     (q_width / 32) * (shape.q_rank / 32), 2);
    parse_contiguous(values[4], request.weights_proj,
                     shape.heads * shape.dim, 4);
    parse_contiguous(values[5], request.history_packed,
                     rows * shape.index_head_dim / 2, 2);
    parse_contiguous(values[6], request.history_scales,
                     rows * shape.index_head_dim / 32, 2);
  } else {
    if (segments.size() != 1) die("pool payload needs one segment");
    const auto equal = segments[0].find('=');
    if (equal == std::string_view::npos ||
        segments[0].substr(0, equal) != "score_bf16")
      die("pool payload must be score_bf16");
    const std::size_t rows = static_cast<std::size_t>(request.position) + 1;
    parse_contiguous(segments[0].substr(equal + 1), request.scores, rows, 4);
  }
  return request;
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<const T> values, std::size_t width) {
  result += " ; ";
  result += name;
  result += '=';
  char text[17];
  using U = std::make_unsigned_t<T>;
  for (const auto value : values) {
    const auto encoded = static_cast<std::uint64_t>(static_cast<U>(value));
    std::snprintf(text, sizeof text,
                  width == 2 ? "%02llx" : width == 4 ? "%04llx" : "%08llx",
                  static_cast<unsigned long long>(encoded));
    result += text;
  }
}

std::string sentinels(bool workspace_changed, bool formal_changed,
                      bool trace_changed, bool readonly_changed,
                      bool tails_intact, bool mxcsr_changed) {
  std::string result;
  result += workspace_changed ? " workspace_changed=1" : " workspace_changed=0";
  result += formal_changed ? " formal_changed=1" : " formal_changed=0";
  result += trace_changed ? " trace_changed=1" : " trace_changed=0";
  result += readonly_changed ? " readonly_changed=1" : " readonly_changed=0";
  result += tails_intact ? " tails_intact=1" : " tails_intact=0";
  result += mxcsr_changed ? " mxcsr_changed=1" : " mxcsr_changed=0";
  return result;
}

std::string error_response(std::string_view kind, bool workspace_changed,
                           bool formal_changed, bool trace_changed,
                           bool readonly_changed, bool tails_intact,
                           bool mxcsr_changed) {
  std::string result(kVersion);
  result += " err ";
  result += kind;
  result += sentinels(workspace_changed, formal_changed, trace_changed,
                      readonly_changed, tails_intact, mxcsr_changed);
  return result;
}

std::string run_row(Request& request) {
  Ratio1Inputs inputs;
  inputs.shape = request.row_shape;
  inputs.position = request.position;
  inputs.x = std::move(request.x);
  inputs.wkv = std::move(request.wkv);
  inputs.norm = std::move(request.norm);
  inputs.wk = std::move(request.wk);
  inputs.k_norm = std::move(request.k_norm);

  Ratio1Arena arena(inputs);
  attn::Ratio1IndexKParams params = inputs.params();
  attn::Ratio1IndexKWorkspace work = arena.workspace_exact();
  std::span<std::uint8_t> packed = arena.packed_out_exact();
  std::span<std::uint8_t> scales = arena.scales_out_exact();
  detail::Ratio1IndexKTrace trace =
      arena.trace_exact<detail::Ratio1IndexKTrace>();

  if (request.variant == "short-out") {
    if (!packed.empty()) packed = packed.first(packed.size() - 1);
  } else if (request.variant == "alias-work") {
    work.projected_bf16 = work.latent_bf16;
  }

  const Ratio1Inputs before_inputs = inputs;
  const Ratio1Arena before = arena;

  const bool public_call =
      request.row_shape == Ratio1Shape{kPublicRowDim, kPublicRowHeadDim,
                                       kPublicRowIndexHeadDim} &&
      !request.trace && request.variant == "correct" &&
      request.budget == kDefaultBudget;

  unsigned before_csr = _mm_getcsr();
  std::string kind;
  attn::Ratio1IndexKRow row{};
  bool succeeded = false;
  try {
    if (public_call) {
      row = attn::ratio1_index_k(inputs.x_span(), request.position, params,
                                 arena.workspace(), arena.packed_out(),
                                 arena.scales_out());
    } else if (request.trace) {
      row = detail::trace_ratio1_index_k(
          inputs.x_span(), request.position, params, work, packed, scales,
          trace, arena.shape_value<detail::Ratio1IndexKShape>(), request.budget);
    } else {
      row = detail::evaluate_ratio1_index_k(
          inputs.x_span(), request.position, params, work, packed, scales,
          nullptr, arena.shape_value<detail::Ratio1IndexKShape>(),
          request.budget);
    }
    succeeded = true;
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from ratio-1 production");
  }

  const bool mxcsr_changed = _mm_getcsr() != before_csr;
  if (mxcsr_changed) die("ratio-1 call changed MXCSR");
  const bool readonly_changed = !inputs.readonly_equal(before_inputs);
  const bool workspace_changed = !arena.workspace_equal(before);
  const bool formal_changed = !arena.output_equal(before);
  const bool trace_changed = !arena.trace_equal(before);
  const bool tails_intact = arena.tails_intact();

  if (!succeeded) {
    if (request.variant != "correct" && kind != "invalid_argument")
      die("rejection variant raised a non-external error kind");
    if (readonly_changed) die("failure changed read-only materials");
    if (!tails_intact) die("failure wrote a protected tail");
    if (formal_changed) die("failure changed formal outputs");
    if (trace_changed) die("failure changed trace observations");
    if (request.variant != "correct" && workspace_changed)
      die("external rejection changed the workspace");
    return error_response(kind, workspace_changed, formal_changed,
                          trace_changed, readonly_changed, tails_intact, false);
  }

  if (request.variant != "correct")
    die("rejection variant unexpectedly succeeded");
  if (readonly_changed) die("successful call changed read-only materials");
  if (!tails_intact) die("successful call wrote a protected tail");
  if (row.position != request.position)
    die("returned row position differs from the request");
  if (row.packed.data() != packed.data() || row.packed.size() != packed.size())
    die("returned packed descriptor does not borrow the formal output");
  if (row.scales.data() != scales.data() || row.scales.size() != scales.size())
    die("returned scales descriptor does not borrow the formal output");

  std::string result(kVersion);
  result += " ok n=";
  result += std::to_string(packed.size());
  result += sentinels(workspace_changed, formal_changed, trace_changed,
                      readonly_changed, tails_intact, false);
  segment(result, "packed", std::span<const std::uint8_t>(row.packed), 2);
  segment(result, "scales", std::span<const std::uint8_t>(row.scales), 2);
  result += " ; row_position=";
  result += std::to_string(row.position);
  if (request.trace) {
    const std::size_t h = inputs.shape.head_dim;
    const std::size_t i = inputs.shape.index_head_dim;
    segment(result, "projected_bf16",
            std::span<const std::uint16_t>(trace.projected_bf16.data(), h), 4);
    segment(result, "latent_bf16",
            std::span<const std::uint16_t>(trace.latent_bf16.data(), h), 4);
    segment(result, "index_projected_bf16",
            std::span<const std::uint16_t>(
                trace.index_projected_bf16.data(), i),
            4);
    segment(result, "index_normalized_bf16",
            std::span<const std::uint16_t>(
                trace.index_normalized_bf16.data(), i),
            4);
    segment(result, "index_rotated_bf16",
            std::span<const std::uint16_t>(trace.index_rotated_bf16.data(), i),
            4);
  }
  return result;
}

std::string run_index(Request& request) {
  CandidateInputs inputs;
  inputs.shape = request.index_shape;
  inputs.position = request.position;
  inputs.x = std::move(request.x);
  inputs.qr = std::move(request.qr);
  inputs.weights_proj = std::move(request.weights_proj);
  inputs.wq_codes = std::move(request.wq_codes);
  inputs.wq_scales = std::move(request.wq_scales);
  inputs.history_packed = std::move(request.history_packed);
  inputs.history_scales = std::move(request.history_scales);

  CandidateArena arena(inputs);
  const attn::FullIndexerHistory history = inputs.history();
  const attn::FullIndexerParams params = inputs.params();
  attn::CandidateIndexerWorkspace work = arena.workspace_exact();
  std::span<std::int32_t> selected = arena.selected_out_exact();
  std::span<std::int32_t> blocks = arena.blocks_out_exact();
  detail::CandidateIndexerTrace trace =
      arena.trace_exact<detail::CandidateIndexerTrace>();

  if (request.variant == "short-out") {
    if (!selected.empty()) selected = selected.first(selected.size() - 1);
  } else if (request.variant == "alias-work") {
    work.indexer.q_projected_bf16 = work.indexer.q_rotated_bf16;
  }

  const CandidateInputs before_inputs = inputs;
  const CandidateArena before = arena;

  const bool public_call =
      request.index_shape == CandidateShape{kPublicDim, kPublicQRank,
                                            kPublicHeads, kPublicIndex} &&
      !request.trace && request.variant == "correct" &&
      request.budget == kDefaultBudget;

  unsigned before_csr = _mm_getcsr();
  std::string kind;
  attn::CandidateIndexerOutput output{};
  bool succeeded = false;
  try {
    if (public_call) {
      output = attn::candidate_indexer(
          inputs.x_span(), inputs.qr_span(), request.position, history, params,
          arena.workspace(), arena.selected_out(), arena.blocks_out());
    } else if (request.trace) {
      output = detail::trace_candidate_indexer(
          inputs.x_span(), inputs.qr_span(), request.position, history, params,
          work, selected, blocks, trace,
          arena.shape_value<detail::CandidateIndexerShape>(), request.budget);
    } else {
      output = detail::evaluate_candidate_indexer(
          inputs.x_span(), inputs.qr_span(), request.position, history, params,
          work, selected, blocks, nullptr,
          arena.shape_value<detail::CandidateIndexerShape>(), request.budget);
    }
    succeeded = true;
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from candidate production");
  }

  const bool mxcsr_changed = _mm_getcsr() != before_csr;
  if (mxcsr_changed) die("candidate call changed MXCSR");
  const bool readonly_changed = !inputs.readonly_equal(before_inputs);
  const bool workspace_changed = !arena.workspace_equal(before);
  const bool formal_changed = !arena.output_equal(before);
  const bool trace_changed = !arena.trace_equal(before);
  const bool tails_intact = arena.tails_intact();

  if (!succeeded) {
    if (request.variant != "correct" && kind != "invalid_argument")
      die("rejection variant raised a non-external error kind");
    if (readonly_changed) die("failure changed read-only materials");
    if (!tails_intact) die("failure wrote a protected tail");
    if (formal_changed) die("failure changed formal outputs");
    if (trace_changed) die("failure changed trace observations");
    if (request.variant != "correct" && workspace_changed)
      die("external rejection changed the workspace");
    return error_response(kind, workspace_changed, formal_changed,
                          trace_changed, readonly_changed, tails_intact, false);
  }

  if (request.variant != "correct")
    die("rejection variant unexpectedly succeeded");
  if (readonly_changed) die("successful call changed read-only materials");
  if (!tails_intact) die("successful call wrote a protected tail");
  if (output.selected.data() != selected.data() ||
      output.selected.size() != selected.size())
    die("selected descriptor does not borrow the formal output");
  if (output.pool.blocks.data() != blocks.data() ||
      output.pool.blocks.size() != blocks.size())
    die("pool blocks descriptor does not borrow the formal output");
  if (output.pool.position != request.position)
    die("returned pool position differs from the request");
  if (output.pool.visible_rows != inputs.rows())
    die("returned pool visible rows differ from the history");
  if (selected.size() != inputs.capacity())
    die("returned selection length differs from min(top-k, visible rows)");
  if (blocks.size() != inputs.block_limit())
    die("returned block length differs from min(top-k blocks, block count)");

  std::string result(kVersion);
  result += " ok n=";
  result += std::to_string(selected.size());
  result += sentinels(workspace_changed, formal_changed, trace_changed,
                      readonly_changed, tails_intact, false);
  segment(result, "selected",
          std::span<const std::int32_t>(output.selected), 8);
  segment(result, "blocks",
          std::span<const std::int32_t>(output.pool.blocks), 8);
  result += " ; pool_position=";
  result += std::to_string(output.pool.position);
  result += " ; visible_rows=";
  result += std::to_string(output.pool.visible_rows);
  result += " ; block_count=";
  result += std::to_string(inputs.block_count());
  if (request.trace) {
    const std::size_t h = inputs.shape.heads;
    const std::size_t i = inputs.shape.index_head_dim;
    const std::size_t q_width = h * i;
    segment(result, "q_projected_bf16",
            std::span<const std::uint16_t>(trace.q_projected_bf16.data(),
                                           q_width),
            4);
    segment(result, "q_rotated_bf16",
            std::span<const std::uint16_t>(trace.q_rotated_bf16.data(),
                                           q_width),
            4);
    segment(result, "q_packed",
            std::span<const std::uint8_t>(trace.q_packed.data(),
                                          q_width / 2),
            2);
    segment(result, "q_scales",
            std::span<const std::uint8_t>(trace.q_scales.data(),
                                          q_width / 32),
            2);
    segment(result, "weights_projected_bf16",
            std::span<const std::uint16_t>(
                trace.weights_projected_bf16.data(), h),
            4);
    segment(result, "weights_scaled_bf16",
            std::span<const std::uint16_t>(trace.weights_scaled_bf16.data(), h),
            4);
    segment(result, "score_bf16",
            std::span<const std::uint16_t>(trace.score_bf16.data(), inputs.rows()),
            4);
    segment(result, "block_score_bf16",
            std::span<const std::uint16_t>(trace.block_score_bf16.data(),
                                           inputs.block_count()),
            4);
  }
  return result;
}

std::string run_pool(Request& request) {
  const std::size_t rows = static_cast<std::size_t>(request.position) + 1;
  if (rows != request.scores.size()) die("pool score count mismatch");

  PoolArena arena(rows);
  arena.scores = std::move(request.scores);
  std::span<const std::uint16_t> scores = arena.score_span();
  std::span<std::uint16_t> block_score = arena.block_score_exact();
  std::span<std::int32_t> blocks = arena.blocks_exact();

  std::vector<std::uint16_t> shared_scores;
  if (request.variant == "short-out") {
    if (!blocks.empty()) blocks = blocks.first(blocks.size() - 1);
  } else if (request.variant == "alias-work") {
    // The block-score observation and the input score share one backing span.
    // The helper must reject this read-only/output overlap before writing.
    shared_scores = arena.scores;
    scores = {shared_scores.data(), shared_scores.size()};
    block_score = {shared_scores.data(), shared_scores.size()};
  }

  const PoolArena before = arena;
  const auto scores_before = arena.scores;

  unsigned before_csr = _mm_getcsr();
  std::string kind;
  std::size_t returned = 0;
  bool succeeded = false;
  try {
    returned = detail::select_candidate_blocks(scores, block_score, blocks);
    succeeded = true;
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from block selection");
  }

  const bool mxcsr_changed = _mm_getcsr() != before_csr;
  if (mxcsr_changed) die("pool call changed MXCSR");
  const bool readonly_changed =
      request.variant == "alias-work" ? shared_scores != scores_before
                                      : arena.scores != scores_before;
  const bool formal_changed = !arena.output_equal(before);
  const bool tails_intact = arena.tails_intact();

  if (!succeeded) {
    if (request.variant != "correct" && kind != "invalid_argument")
      die("rejection variant raised a non-external error kind");
    if (readonly_changed) die("failure changed read-only scores");
    if (!tails_intact) die("failure wrote a protected tail");
    if (formal_changed) die("failure changed formal outputs");
    return error_response(kind, false, formal_changed, false, readonly_changed,
                          tails_intact, false);
  }

  if (request.variant != "correct")
    die("rejection variant unexpectedly succeeded");
  if (readonly_changed) die("successful call changed read-only scores");
  if (!tails_intact) die("successful call wrote a protected tail");
  if (returned != arena.block_limit) die("pool returned the wrong block count");

  std::string result(kVersion);
  result += " ok n=";
  result += std::to_string(returned);
  result += sentinels(false, formal_changed, false, readonly_changed,
                      tails_intact, false);
  segment(result, "block_score_bf16",
          std::span<const std::uint16_t>(block_score.data(), returned == 0
                                                              ? 0
                                                              : arena.block_count),
          4);
  segment(result, "blocks",
          std::span<const std::int32_t>(blocks.data(), returned), 8);
  result += " ; pool_position=";
  result += std::to_string(request.position);
  result += " ; visible_rows=";
  result += std::to_string(arena.visible_rows);
  result += " ; block_count=";
  result += std::to_string(arena.block_count);
  return result;
}

std::string run_request(Request& request) {
  switch (request.op) {
    case Request::Op::kRow:
      return run_row(request);
    case Request::Op::kIndex:
      return run_index(request);
    default:
      return run_pool(request);
  }
}

}  // namespace

int main(int argc, char**) {
  if (argc != 1) die("unknown argument");

  const unsigned initial = _mm_getcsr();
  std::ios::sync_with_stdio(false);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    if (line.size() > kMaxRequestBytes) die("request too large");
    lines.push_back(line);
  }

  for (const std::string& request_line : lines) {
    const unsigned before = _mm_getcsr();
    Request request = parse(request_line);
    std::string response = run_request(request);
    if (_mm_getcsr() != before) die("request changed MXCSR");
    std::cout << response << '\n';
  }
  std::cout.flush();
  if (_mm_getcsr() != initial) die("process changed MXCSR");
  return std::cout ? 0 : 2;
}
