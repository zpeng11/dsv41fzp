// P0056 production executor for the explicit-pool ratio-1 Reindex entry.
// Test protocol only.
//
// One request performs exactly one production call. The public full-model entry
// is used only for an ordinary correct request; bounded private shapes and trace
// requests use the private same-core entry. The pool operation calls the shared
// select_reindex_pool helper and never scores history. No numerical result,
// trace observation or formal output is derived or repaired here; every mutation
// flag is the actual before/after comparison of the caller storage.

#include "df/attn/reindex_indexer.h"
#include "reindex_indexer_detail.h"
#include "reindex_indexer_production_fixture.h"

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
using reindex_indexer_test::ReindexArena;
using reindex_indexer_test::ReindexInputs;
using reindex_indexer_test::ReindexShape;

constexpr std::string_view kVersion = "reindex-indexer-v1";
constexpr std::size_t kPublicDim = 5120;
constexpr std::size_t kPublicQRank = 1280;
constexpr std::size_t kPublicHeads = 32;
constexpr std::size_t kPublicIndex = 128;
constexpr std::size_t kMaxRequestBytes = std::size_t{32} << 20;
constexpr unsigned kDefaultBudget = 12288;
constexpr std::size_t kTopk = attn::kFullIndexerTopk;
constexpr std::size_t kBlockSize = attn::kCandidateBlockSize;
constexpr std::size_t kTopkBlocks = attn::kCandidateTopkBlocks;
constexpr std::size_t kPad = 4;
constexpr std::int32_t kFill32 = static_cast<std::int32_t>(0xA55AA55Au);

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

void parse_int32(std::string_view text, std::vector<std::int32_t>& values,
                 std::size_t count) {
  if (count > std::numeric_limits<std::size_t>::max() / 8)
    die("payload count overflows");
  if (text.size() != count * 8) die("pool payload length does not match shape");
  values.resize(count);
  for (std::size_t index = 0; index < count; ++index) {
    const std::uint64_t raw = hex_token(text.substr(index * 8, 8), 8);
    const std::uint32_t low = static_cast<std::uint32_t>(raw);
    values[index] = static_cast<std::int32_t>(low);
  }
}

struct Request {
  enum class Op { kIndex, kPool };

  Op op = Op::kIndex;
  ReindexShape shape;
  std::uint32_t position = 0;
  bool trace = false;
  std::string variant = "correct";
  unsigned budget = kDefaultBudget;

  std::vector<std::uint16_t> x, qr, weights_proj;
  std::vector<std::uint8_t> wq_codes, wq_scales;
  std::vector<std::uint8_t> history_packed, history_scales;
  std::vector<std::int32_t> pool_blocks;
  std::vector<std::uint16_t> scores;
  std::vector<std::int32_t> slots;
};

constexpr std::array<std::string_view, 3> kVariants = {{
    "correct",
    "short-out",
    "alias-work",
}};

bool is_variant(std::string_view value) {
  return std::find(kVariants.begin(), kVariants.end(), value) != kVariants.end();
}

ReindexShape parse_index_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 4) die("index shape needs four dimensions");
  const bool private_shape =
      parts[0] == "32" && parts[1] == "32" &&
      (parts[2] == "1" || parts[2] == "2") &&
      (parts[3] == "64" || parts[3] == "96");
  const bool public_shape = parts[0] == "5120" && parts[1] == "1280" &&
                            parts[2] == "32" && parts[3] == "128";
  if (!private_shape && !public_shape)
    die("index shape is outside the test protocol");
  return ReindexShape{dimension(parts[0]), dimension(parts[1]),
                      dimension(parts[2]), dimension(parts[3])};
}

void parse_pool_shape(std::string_view text) {
  const auto parts = split(text, "x");
  if (parts.size() != 2 || parts[0] != "8" || parts[1] != "2048")
    die("pool shape is outside the test protocol");
}

Request parse(std::string_view line) {
  const auto payload_at = line.find(" : ");
  if (payload_at == std::string_view::npos) die("missing payload separator");
  if (line.find(" : ", payload_at + 3) != std::string_view::npos)
    die("payload separator is not unique");
  const auto header = split(line.substr(0, payload_at), " ");
  if (header.size() != 7 || header[0] != kVersion || !header[1].starts_with("op="))
    die("expected one reindex-indexer-v1 request header");

  Request request;
  const auto op_text = header[1].substr(3);
  if (op_text == "index") request.op = Request::Op::kIndex;
  else if (op_text == "pool") request.op = Request::Op::kPool;
  else die("unknown operation");

  if (!header[2].starts_with("shape=")) die("missing shape");
  if (request.op == Request::Op::kIndex)
    request.shape = parse_index_shape(header[2].substr(6));
  else
    parse_pool_shape(header[2].substr(6));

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
    if (request.budget != kDefaultBudget) die("pool budget must be 12288");
  }
  if (request.position >= attn::kFullIndexerContext)
    die("position is outside the model context");

  const auto payload = line.substr(payload_at + 3);
  const auto segments = split(payload, " ; ");

  if (request.op == Request::Op::kIndex) {
    constexpr std::array<std::string_view, 8> names = {
        "x", "qr", "wq_codes", "wq_scales", "weights_proj_bf16",
        "history_packed", "history_scales", "pool_blocks"};
    if (segments.size() != names.size())
      die("index payload needs eight segments");
    std::array<std::string_view, 8> values{};
    for (std::size_t index = 0; index < segments.size(); ++index) {
      const auto equal = segments[index].find('=');
      if (equal == std::string_view::npos ||
          segments[index].find('=', equal + 1) != std::string_view::npos)
        die("malformed payload segment");
      if (segments[index].substr(0, equal) != names[index])
        die("payload segments are out of order");
      values[index] = segments[index].substr(equal + 1);
    }
    const ReindexShape& shape = request.shape;
    const std::size_t rows = static_cast<std::size_t>(request.position) + 1;
    const std::size_t q_width = shape.heads * shape.index_head_dim;
    parse_contiguous(values[0], request.x, shape.dim, 4);
    parse_contiguous(values[1], request.qr, shape.q_rank, 4);
    parse_contiguous(values[2], request.wq_codes, q_width * shape.q_rank, 2);
    parse_contiguous(values[3], request.wq_scales,
                     (q_width / 32) * (shape.q_rank / 32), 2);
    parse_contiguous(values[4], request.weights_proj, shape.heads * shape.dim,
                     4);
    parse_contiguous(values[5], request.history_packed,
                     rows * shape.index_head_dim / 2, 2);
    parse_contiguous(values[6], request.history_scales,
                     rows * shape.index_head_dim / 32, 2);
    if (values[7].size() % 8 != 0) die("pool block encoding is not aligned");
    parse_int32(values[7], request.pool_blocks, values[7].size() / 8);
  } else {
    constexpr std::array<std::string_view, 2> names = {
        "score_bf16", "pool_slots"};
    if (segments.size() != names.size())
      die("pool payload needs two segments");
    std::array<std::string_view, 2> values{};
    for (std::size_t index = 0; index < segments.size(); ++index) {
      const auto equal = segments[index].find('=');
      if (equal == std::string_view::npos ||
          segments[index].find('=', equal + 1) != std::string_view::npos)
        die("malformed payload segment");
      if (segments[index].substr(0, equal) != names[index])
        die("payload segments are out of order");
      values[index] = segments[index].substr(equal + 1);
    }
    if (values[0].size() % 4 != 0 || values[1].size() % 8 != 0)
      die("pool payload length is not aligned");
    const std::size_t slots = values[1].size() / 8;
    if (values[0].size() / 4 != slots) die("pool score and slot counts differ");
    parse_contiguous(values[0], request.scores, slots, 4);
    parse_int32(values[1], request.slots, slots);
  }
  return request;
}

template <class T>
void segment(std::string& result, std::string_view name,
             std::span<T> values, std::size_t width) {
  result += " ; ";
  result += name;
  result += '=';
  char text[17];
  using U = std::make_unsigned_t<std::remove_const_t<T>>;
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

std::string run_index(Request& request) {
  ReindexInputs inputs;
  inputs.shape = request.shape;
  inputs.position = request.position;
  inputs.x = std::move(request.x);
  inputs.qr = std::move(request.qr);
  inputs.weights = std::move(request.weights_proj);
  inputs.wq_codes = std::move(request.wq_codes);
  inputs.wq_scales = std::move(request.wq_scales);
  inputs.history_packed = std::move(request.history_packed);
  inputs.history_scales = std::move(request.history_scales);
  inputs.blocks = std::move(request.pool_blocks);

  ReindexArena arena(inputs);
  const attn::FullIndexerHistory history = inputs.history();
  const attn::FullIndexerParams params = inputs.params();
  const attn::CandidatePool pool = inputs.pool();
  attn::ReindexIndexerWorkspace work = arena.workspace_exact();
  std::span<std::int32_t> selected = arena.selected_out_exact();
  detail::ReindexIndexerTrace trace =
      arena.trace_exact<detail::ReindexIndexerTrace>();

  if (request.variant == "short-out") {
    if (!selected.empty()) selected = selected.first(selected.size() - 1);
  } else if (request.variant == "alias-work") {
    work.pool_score_bf16 = work.k_row_bf16;
  }

  const ReindexInputs before_inputs = inputs;
  const ReindexArena before = arena;
  const std::size_t pool_size = arena.workspace_exact().pool_slots.size();

  const bool public_call =
      request.shape.dim == kPublicDim &&
      request.shape.q_rank == kPublicQRank &&
      request.shape.heads == kPublicHeads &&
      request.shape.index_head_dim == kPublicIndex &&
      !request.trace && request.variant == "correct" &&
      request.budget == kDefaultBudget;

  unsigned before_csr = _mm_getcsr();
  std::string kind;
  std::span<const std::int32_t> returned{};
  bool succeeded = false;
  try {
    if (public_call) {
      returned = attn::reindex_indexer(
          inputs.x_span(), inputs.qr_span(), request.position, history, pool,
          params, arena.workspace(), arena.selected_out());
    } else if (request.trace) {
      returned = detail::trace_reindex_indexer(
          inputs.x_span(), inputs.qr_span(), request.position, history, pool,
          params, work, selected, trace,
          arena.shape_value<detail::ReindexIndexerShape>(), request.budget);
    } else {
      returned = detail::evaluate_reindex_indexer(
          inputs.x_span(), inputs.qr_span(), request.position, history, pool,
          params, work, selected, nullptr,
          arena.shape_value<detail::ReindexIndexerShape>(), request.budget);
    }
    succeeded = true;
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from reindex production");
  }

  const bool mxcsr_changed = _mm_getcsr() != before_csr;
  if (mxcsr_changed) die("reindex call changed MXCSR");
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
  if (returned.data() != selected.data() || returned.size() != selected.size())
    die("returned span does not borrow the formal selection prefix");

  std::string result(kVersion);
  result += " ok n=";
  result += std::to_string(returned.size());
  result += sentinels(workspace_changed, formal_changed, trace_changed,
                      readonly_changed, tails_intact, false);
  segment(result, "selected", returned, 8);
  result += " ; pool_position=";
  result += std::to_string(request.position);
  result += " ; visible_rows=";
  result += std::to_string(inputs.rows());
  result += " ; block_count=";
  result += std::to_string(inputs.block_count());
  result += " ; pool_size=";
  result += std::to_string(pool_size);
  if (request.trace) {
    segment(result, "q_projected_bf16", trace.q_projected_bf16, 4);
    segment(result, "q_rotated_bf16", trace.q_rotated_bf16, 4);
    segment(result, "q_packed", trace.q_packed, 2);
    segment(result, "q_scales", trace.q_scales, 2);
    segment(result, "weights_projected_bf16", trace.weights_projected_bf16, 4);
    segment(result, "weights_scaled_bf16", trace.weights_scaled_bf16, 4);
    segment(result, "pool_slots", trace.pool_slots, 8);
    segment(result, "pool_score_bf16", trace.pool_score_bf16, 4);
  }
  return result;
}

std::string run_pool(Request& request) {
  const std::size_t count = request.scores.size();
  const std::size_t capacity = std::min(kTopk, count);
  std::vector<std::uint16_t> scores = std::move(request.scores);
  std::vector<std::int32_t> slots = std::move(request.slots);
  std::vector<std::int32_t> selected(capacity + kPad, kFill32);
  std::span<std::int32_t> selected_out =
      std::span<std::int32_t>(selected).first(capacity);

  std::span<std::int32_t> alias_slots{};
  if (request.variant == "short-out") {
    if (!selected_out.empty())
      selected_out = selected_out.first(selected_out.size() - 1);
  } else if (request.variant == "alias-work") {
    alias_slots = std::span<std::int32_t>(slots).first(capacity);
    selected_out = alias_slots;
  }

  const auto scores_before = scores;
  const auto slots_before = slots;
  const auto selected_before = selected;

  unsigned before_csr = _mm_getcsr();
  std::string kind;
  std::size_t returned = 0;
  bool succeeded = false;
  try {
    returned = detail::select_reindex_pool(scores, slots, selected_out);
    succeeded = true;
  } catch (const std::overflow_error&) {
    kind = "overflow_error";
  } catch (const std::invalid_argument&) {
    kind = "invalid_argument";
  } catch (const std::runtime_error&) {
    kind = "runtime_error";
  } catch (const std::exception&) {
    die("unexpected exception from pool selection");
  }

  const bool mxcsr_changed = _mm_getcsr() != before_csr;
  if (mxcsr_changed) die("pool call changed MXCSR");
  const bool readonly_changed =
      scores != scores_before || slots != slots_before;
  const bool formal_changed = selected != selected_before;
  const bool tails_intact =
      std::all_of(selected.begin() + static_cast<std::ptrdiff_t>(capacity),
                  selected.end(),
                  [](std::int32_t value) { return value == kFill32; });

  if (!succeeded) {
    if (request.variant != "correct" && kind != "invalid_argument")
      die("pool rejection variant raised a non-external error kind");
    if (readonly_changed) die("failure changed read-only pool material");
    if (formal_changed) die("failure changed the pool output");
    if (!tails_intact) die("failure wrote a pool output tail");
    return error_response(kind, false, formal_changed, false, readonly_changed,
                          tails_intact, false);
  }

  if (request.variant != "correct")
    die("pool rejection variant unexpectedly succeeded");
  if (readonly_changed) die("successful pool call changed read-only material");
  if (!tails_intact) die("successful pool call wrote an output tail");
  if (returned != capacity) die("pool returned the wrong selection count");

  std::string result(kVersion);
  result += " ok n=";
  result += std::to_string(returned);
  result += sentinels(false, formal_changed, false, readonly_changed,
                      tails_intact, false);
  segment(result, "selected",
          std::span<const std::int32_t>(selected_out.data(), returned), 8);
  result += " ; pool_position=";
  result += std::to_string(request.position);
  result += " ; pool_size=";
  result += std::to_string(count);
  return result;
}

std::string run_request(Request& request) {
  return request.op == Request::Op::kIndex ? run_index(request)
                                           : run_pool(request);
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
