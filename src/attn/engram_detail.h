#pragma once

#include "df/attn/engram.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

// P0045 private same-core observation and bounded test shapes. The layer and its
// table identity remain fixed; only the model dimensions D, C and J may shrink.
namespace df::attn::detail {

inline constexpr std::size_t kEngramCopies = 4;
inline constexpr std::size_t kEngramTableRows = 384'006'168;

struct EngramShape {
  std::size_t d, c, j;
};

inline constexpr EngramShape kEngramModelShape{5120, 24, 256};

struct EngramTrace {
  std::span<std::uint16_t> rows_bf16, kv_bf16;
  std::span<std::uint32_t> h_mean_bits, h_denominator_bits, h_inverse_bits;
  std::span<std::uint32_t> key_mean_bits, key_denominator_bits, key_inverse_bits;
  std::span<std::uint32_t> rstd_bits, dot_accumulator_bits, dot_rstd_bits;
  std::span<std::uint32_t> dot_bits, sqrt_bits, gate_bits, merged_bits;
};

// Effective counts and range inventory used by a composing caller's union
// preflight. Reads are borrowed material; writes are workspace prefixes only.
struct EngramCounts {
  std::size_t d, c, j;
  std::size_t hidden, key_length, scale_length, n;
};

struct EngramRange {
  std::uintptr_t begin, end;
};

inline constexpr std::size_t kEngramReadCount = 8;
inline constexpr std::size_t kEngramWriteCount = 5;

struct EngramInventory {
  std::array<EngramRange, kEngramReadCount> reads;
  std::array<EngramRange, kEngramWriteCount> writes;
};

EngramCounts validate_engram_metadata(std::span<const std::uint16_t> residual_bf16,
                                      const EngramParams& params,
                                      const EngramWorkspace& work,
                                      std::span<std::uint16_t> out,
                                      const EngramTrace* trace,
                                      EngramShape shape = kEngramModelShape,
                                      unsigned max_precision = 12288);

EngramInventory engram_inventory(std::span<const std::uint16_t> residual_bf16,
                                 const EngramParams& params,
                                 const EngramWorkspace& work,
                                 const EngramCounts& counts);

void validate_engram_storage(std::span<const std::uint16_t> residual_bf16,
                             const EngramParams& params,
                             const EngramWorkspace& work,
                             std::span<std::uint16_t> out,
                             const EngramTrace* trace,
                             const EngramCounts& counts);

void validate_engram_contents(std::span<const std::uint16_t> residual_bf16,
                              const EngramParams& params);

void validate_engram_parameter_contents(const EngramParams& params);

// Trace spans may exceed their stage; only the effective prefix is written while
// the complete span stays protected from every other output. A private budget of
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
