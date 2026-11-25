// P0079 Engram lookup executor. Test protocol only.
//
// argv: [--consume] tables.bin path1 codes1 scales1 path14 codes14 scales14.
// stdin: one request per line, "token [active] [consume]" (active defaults to 1,
// consume defaults to the --consume flag). stdout: one response per request:
//
//   engram-lookup-v1 step=<i> ; position=<n> ; token=<t> ; active=<0|1>
//     ; ids1=<24 x 16 hex> ; codes1=<6144 x 2 hex> ; scales1=<192 x 2 hex>
//     ; bf16_1=<6144 x 4 hex> ; <same four fields for layer 14>
//     [ ; consume1=<128 x 4 hex> ; consume14=<128 x 4 hex>]
//
// Values are separated by one space inside a field, fields by " ; ", matching
// tools/ckpt_lib.parse_fields.  consume uses the private D=32, C=24, J=256
// evaluate entry with fixed nonzero weights so a wrong auto-selected row
// changes the answer; the model-sized consume is never run here.

#include "df/attn/engram_lookup.h"

#include "df/quant/dequant.h"
#include "engram_detail.h"

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace attn = df::attn;
namespace detail = df::attn::detail;

constexpr std::string_view kVersion = "engram-lookup-v1";
constexpr std::size_t kLayers = 2;
constexpr std::size_t kColumns = 24;
constexpr std::size_t kRowBytes = 256;
constexpr std::size_t kScaleBytes = 8;
constexpr std::size_t kConsumeD = 32;
constexpr std::size_t kConsumeH = 4;
constexpr std::size_t kConsumeK = kColumns * kRowBytes;
constexpr std::size_t kConsumeN = (kConsumeH + 1) * kConsumeD;
constexpr std::size_t kConsumeScaleStride = kConsumeK / 32;
constexpr std::uint32_t kMaxPrecision = 12288;

[[noreturn]] void die(std::string_view message) {
  std::cerr << "engram_lookup_exec: " << message << '\n';
  std::exit(2);
}

std::uint64_t number(std::string_view text, const char* what) {
  std::uint64_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (text.empty() || error != std::errc() || end != text.data() + text.size())
    throw std::invalid_argument(what);
  return value;
}

void append_hex(std::string& out, std::uint64_t value, unsigned digits) {
  static constexpr char kHex[] = "0123456789abcdef";
  for (unsigned shift = digits; shift != 0; --shift)
    out += kHex[(value >> ((shift - 1) * 4)) & 0x0Fu];
}

void append_bytes(std::string& out, std::string_view name,
                  std::span<const std::uint8_t> values) {
  out += " ; ";
  out += name;
  out += '=';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) out += ' ';
    append_hex(out, values[index], 2);
  }
}

void append_ids(std::string& out, std::string_view name,
                std::span<const std::int64_t> values) {
  out += " ; ";
  out += name;
  out += '=';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) out += ' ';
    if (values[index] < 0) throw std::runtime_error("negative Engram row");
    append_hex(out, static_cast<std::uint64_t>(values[index]), 16);
  }
}

void append_bf16(std::string& out, std::string_view name,
                 std::span<const std::uint16_t> values) {
  out += " ; ";
  out += name;
  out += '=';
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index != 0) out += ' ';
    append_hex(out, values[index], 4);
  }
}

void append_decimal(std::string& out, std::string_view name, std::uint64_t value) {
  out += " ; ";
  out += name;
  out += '=';
  out += std::to_string(value);
}

// Fixed nonzero material for the small consumption combination.  The same
// formulas are rebuilt by tests/attn/test_engram_lookup.py, which obtains the
// numeric truth from ref/engram._evaluate on the reference-selected rows.
struct ConsumeFixture {
  std::array<std::uint16_t, kConsumeH * kConsumeD> residual{};
  std::array<std::uint16_t, kConsumeH * kConsumeD> q{}, k{};
  std::vector<std::uint8_t> wkv_codes;
  std::vector<std::uint8_t> wkv_scales;

  ConsumeFixture()
      : wkv_codes(kConsumeN * kConsumeK),
        wkv_scales((kConsumeN / 32) * kConsumeScaleStride) {
    for (std::size_t index = 0; index != residual.size(); ++index) {
      residual[index] = index % 3 == 0 ? 0xBF00u : 0x3F00u;
      q[index] = index % 2 == 0 ? 0x3F80u : 0xBF80u;
      k[index] = index % 5 == 0 ? 0xBF00u : 0x3F00u;
    }
    for (std::size_t row = 0; row != kConsumeN; ++row) {
      for (std::size_t column = 0; column != kConsumeK; ++column) {
        wkv_codes[row * kConsumeK + column] =
            static_cast<std::uint8_t>((97 * row + 31 * column + 11) & 0x3Fu);
      }
    }
    for (std::size_t row = 0; row != kConsumeN; row += 32) {
      for (std::size_t column = 0; column != kConsumeK; column += 32) {
        wkv_scales[(row / 32) * kConsumeScaleStride + column / 32] =
            static_cast<std::uint8_t>(0x7Eu + (((row / 32) + (column / 32)) & 1u));
      }
    }
  }

  std::array<std::uint16_t, kConsumeH * kConsumeD> evaluate(
      const attn::EngramRows& rows, detail::EngramTableIdentity table) const {
    std::array<std::uint16_t, kConsumeK> row_bf16{};
    std::array<std::uint8_t, kConsumeK> input_codes{};
    std::array<std::uint8_t, kConsumeK / 32> input_scales{};
    std::array<std::uint16_t, kConsumeN> kv{};
    std::array<std::uint32_t, kConsumeH * kConsumeD> merged{};
    std::array<std::uint16_t, kConsumeH * kConsumeD> out{};
    attn::EngramWorkspace work{
        {row_bf16.data(), row_bf16.size()},
        {{input_codes.data(), input_codes.size()},
         {input_scales.data(), input_scales.size()}},
        {kv.data(), kv.size()},
        {merged.data(), merged.size()}};
    attn::EngramParams params{
        rows,
        df::quant::Fp8Matrix{kConsumeN, kConsumeK,
                             {wkv_codes.data(), wkv_codes.size()},
                             {wkv_scales.data(), wkv_scales.size()}},
        {q.data(), q.size()},
        {k.data(), k.size()}};
    const detail::EngramShape shape{kConsumeD, kColumns, kRowBytes, table};
    detail::evaluate_engram({residual.data(), residual.size()}, params, work,
                            {out.data(), out.size()}, nullptr, shape,
                            kMaxPrecision);
    return out;
  }
};

std::string error_response(bool invalid) {
  std::string result(kVersion);
  result += " err ";
  result += invalid ? "invalid_argument" : "runtime_error";
  return result;
}

std::string run_step(attn::EngramLookup& lookup, std::uint32_t token,
                     bool active, bool consume, ConsumeFixture* fixture) {
  const std::uint64_t step = lookup.next_position();
  const auto rows = lookup.step(token, active);
  std::string result(kVersion);
  result.reserve(120000);
  result += " step=";
  result += std::to_string(step);
  append_decimal(result, "position", lookup.next_position());
  append_decimal(result, "token", token);
  append_decimal(result, "active", active ? 1 : 0);

  std::array<std::array<std::uint16_t, kColumns * kRowBytes>, kLayers> bf16{};
  const std::array<std::size_t, 2> data_shape{kColumns, kRowBytes};
  const std::array<std::size_t, 2> scale_shape{kColumns, kScaleBytes};
  for (std::size_t layer = 0; layer != kLayers; ++layer) {
    df::quant::dequantize_engram(rows[layer].w_codes, data_shape,
                                 rows[layer].scales, scale_shape, bf16[layer]);
    const std::string suffix = layer == 0 ? "1" : "14";
    append_ids(result, "ids" + suffix, rows[layer].hash_ids);
    append_bytes(result, "codes" + suffix, rows[layer].w_codes);
    append_bytes(result, "scales" + suffix, rows[layer].scales);
    append_bf16(result, "bf16_" + suffix, bf16[layer]);
  }
  if (consume) {
    if (fixture == nullptr) throw std::logic_error("missing consume fixture");
    const auto first = fixture->evaluate(rows[0], detail::EngramTableIdentity::layer1);
    const auto second = fixture->evaluate(rows[1], detail::EngramTableIdentity::layer14);
    append_bf16(result, "consume1", first);
    append_bf16(result, "consume14", second);
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  bool consume_default = false;
  std::vector<std::string_view> arguments;
  for (int index = 1; index < argc; ++index) {
    const std::string_view argument = argv[index];
    if (argument == "--consume") {
      consume_default = true;
    } else {
      arguments.push_back(argument);
    }
  }
  if (arguments.size() != 7) die("expected tables and two source descriptors");

  const std::array<attn::EngramTableSource, 2> sources{{
      {std::string(arguments[1]), number(arguments[2], "malformed codes offset"),
       number(arguments[3], "malformed scales offset")},
      {std::string(arguments[4]), number(arguments[5], "malformed codes offset"),
       number(arguments[6], "malformed scales offset")}}};

  std::ios::sync_with_stdio(false);
  try {
    attn::EngramLookup lookup(arguments[0], sources);
    ConsumeFixture fixture;
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      std::size_t cursor = 0;
      std::array<std::string_view, 3> fields{};
      std::size_t count = 0;
      while (cursor < line.size() && count != fields.size()) {
        while (cursor < line.size() && (line[cursor] == ' ' || line[cursor] == '\t'))
          ++cursor;
        const std::size_t begin = cursor;
        while (cursor < line.size() && line[cursor] != ' ' && line[cursor] != '\t')
          ++cursor;
        if (begin != cursor) fields[count++] = std::string_view(line).substr(
            begin, cursor - begin);
      }
      while (cursor < line.size() && (line[cursor] == ' ' || line[cursor] == '\t'))
        ++cursor;
      if (count == 0 || cursor != line.size()) die("malformed request line");

      std::string response;
      try {
        const auto token_value = number(fields[0], "malformed token");
        if (token_value > UINT32_MAX) throw std::invalid_argument("malformed token");
        const bool active = count < 2 ? true : number(fields[1], "malformed active") != 0;
        const bool consume = count < 3 ? consume_default
                                       : number(fields[2], "malformed consume") != 0;
        response = run_step(lookup, static_cast<std::uint32_t>(token_value), active,
                            consume, consume ? &fixture : nullptr);
      } catch (const std::invalid_argument&) {
        response = error_response(true);
      } catch (const std::exception&) {
        response = error_response(false);
      }
      std::cout << response << '\n';
    }
    std::cout.flush();
  } catch (const std::exception& error) {
    std::cerr << "engram_lookup_exec: " << error.what() << '\n';
    return 2;
  }
  return std::cout ? 0 : 2;
}
