#pragma once

#include "df/attn/engram.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>

// P0079 caller-side Engram supply. The generated tables and checkpoint payloads
// are opened read-only and owned by the lookup. Each successful step returns
// layer.1 then layer.14 rows, borrowed until the next successful step. Failed
// reads preserve both history and the previous result. Inactive tokens insert
// DEAD into the hash history; the consumer's image-span gate is separate.
namespace df::attn {

struct EngramTableSource {
  std::filesystem::path path;
  std::uint64_t codes_offset;
  std::uint64_t scales_offset;
};

class EngramLookup {
 public:
  EngramLookup(const std::filesystem::path& tables,
               const std::array<EngramTableSource, 2>& sources);
  ~EngramLookup();

  EngramLookup(const EngramLookup&) = delete;
  EngramLookup& operator=(const EngramLookup&) = delete;
  EngramLookup(EngramLookup&&) = delete;
  EngramLookup& operator=(EngramLookup&&) = delete;

  std::array<EngramRows, 2> step(std::uint32_t token_id, bool active = true);
  void reset() noexcept;
  std::uint64_t next_position() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace df::attn
