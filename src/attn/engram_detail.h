#pragma once

#include "df/attn/engram.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// P0045 private same-core observation and bounded test shapes. The two model
// tables are fixed by layer identity; only the model dimensions D, C and J may
// shrink. Callers select one of the two identities, never an arbitrary size.
namespace df::attn::detail {

inline constexpr std::size_t kEngramCopies = 4;

enum class EngramTableIdentity : std::uint8_t {
  layer1,
  layer14,
};

inline constexpr std::size_t kEngramLayer1TableRows = 384'006'168;
inline constexpr std::size_t kEngramLayer14TableRows = 384'016'682;

// The historical name denotes the layer.1 table used by the public entry.
inline constexpr std::size_t kEngramTableRows = kEngramLayer1TableRows;

constexpr std::size_t engram_table_rows(EngramTableIdentity identity) noexcept {
  return identity == EngramTableIdentity::layer14 ? kEngramLayer14TableRows
                                                  : kEngramLayer1TableRows;
}

struct EngramShape {
  std::size_t d, c, j;
  EngramTableIdentity table = EngramTableIdentity::layer1;
};

inline constexpr EngramShape kEngramModelShape{5120, 24, 256};

struct EngramTrace {
  std::span<std::uint16_t> rows_bf16, kv_bf16;
  std::span<std::uint32_t> h_mean_bits, h_denominator_bits, h_inverse_bits;
  std::span<std::uint32_t> key_mean_bits, key_denominator_bits, key_inverse_bits;
  std::span<std::uint32_t> rstd_bits, dot_accumulator_bits, dot_rstd_bits;
  std::span<std::uint32_t> dot_bits, sqrt_bits, gate_bits, merged_bits;
};

// Effective counts used by a composing caller's union preflight.
struct EngramCounts {
  std::size_t d, c, j;
  std::size_t hidden, key_length, scale_length, n;
};

EngramCounts validate_engram_metadata(std::span<const std::uint16_t> residual_bf16,
                                      const EngramParams& params,
                                      const EngramWorkspace& work,
                                      std::span<std::uint16_t> out,
                                      const EngramTrace* trace,
                                      EngramShape shape = kEngramModelShape,
                                      unsigned max_precision = 12288);

// Step-boundary rows: fixed lengths, row bounds by table identity, and row
// code/scale encodings. It never reads wkv or the gate weights.
void validate_engram_rows(const EngramRows& rows,
                          EngramShape shape = kEngramModelShape);

// Row bounds only, for callers that already checked lengths and encodings.
void validate_engram_rows(
    std::span<const std::int64_t> hash_ids,
    EngramTableIdentity table = EngramTableIdentity::layer1);

// Construction-boundary weights: fixed wkv/q/k shapes and encodings once. It
// never reads the per-step rows.
void validate_engram_weights(const EngramParams& params,
                             EngramShape shape = kEngramModelShape);

// Row ranges are selected by the fixed table identity, never by an arbitrary
// size. The layer.1 default preserves the existing composing callers.
void validate_engram_contents(
    std::span<const std::uint16_t> residual_bf16, const EngramParams& params,
    EngramTableIdentity table = EngramTableIdentity::layer1);

void validate_engram_parameter_contents(
    const EngramParams& params,
    EngramTableIdentity table = EngramTableIdentity::layer1);

// Trace spans may exceed their stage; only the effective prefix is written. A private budget of
// zero or one legal doubling attempt exercises certification failure.
void evaluate_engram(std::span<const std::uint16_t> residual_bf16,
                     EngramParams params, EngramWorkspace work,
                     std::span<std::uint16_t> out, const EngramTrace* trace,
                     EngramShape shape = kEngramModelShape,
                     unsigned max_precision = 12288);

void trace_engram_consume(std::span<const std::uint16_t> residual_bf16,
                          EngramParams params, EngramWorkspace work,
                          std::span<std::uint16_t> out, EngramTrace trace,
                          EngramShape shape = kEngramModelShape,
                          unsigned max_precision = 12288);

}  // namespace df::attn::detail
