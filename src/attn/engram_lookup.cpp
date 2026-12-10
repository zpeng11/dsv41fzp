#include "df/attn/engram_lookup.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <span>
#include <stdexcept>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <vector>

// Hash state and row buffers commit together after both table reads succeed.
namespace df::attn {
namespace {

constexpr std::size_t kVocabulary = 129280;
constexpr std::size_t kCompressed = 99092;
constexpr std::size_t kColumns = 24;
constexpr std::size_t kRowBytes = 256;
constexpr std::size_t kScaleBytes = 8;
constexpr std::size_t kArtifactBytes = 32 + (kVocabulary + 8 + 48) * 8;
constexpr std::array<std::uint64_t, 2> kTableRows{384006168, 384016682};

class File {
 public:
  explicit File(const std::filesystem::path& path)
      : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
    if (fd_ == -1) throw std::system_error(errno, std::generic_category(), "open Engram file");
  }
  ~File() { ::close(fd_); }
  File(const File&) = delete;
  File& operator=(const File&) = delete;

  std::uint64_t size() const {
    struct stat info {};
    if (::fstat(fd_, &info) == -1) {
      throw std::system_error(errno, std::generic_category(), "stat Engram file");
    }
    return static_cast<std::uint64_t>(info.st_size);
  }

  void read(std::uint64_t offset, std::span<std::uint8_t> out) const {
    std::size_t done = 0;
    while (done != out.size()) {
      const auto count = ::pread(fd_, out.data() + done, out.size() - done,
                                 static_cast<off_t>(offset + done));
      if (count < 0) {
        if (errno == EINTR) continue;
        throw std::system_error(errno, std::generic_category(), "read Engram row");
      }
      if (count == 0) throw std::runtime_error("short Engram read");
      done += static_cast<std::size_t>(count);
    }
  }

 private:
  int fd_;
};

struct RowBuffer {
  std::array<std::int64_t, kColumns> ids;
  std::array<std::uint8_t, kColumns * kRowBytes> codes;
  std::array<std::uint8_t, kColumns * kScaleBytes> scales;

  EngramRows view() const { return {ids, codes, scales}; }
};

}  // namespace

struct EngramLookup::Impl {
  std::vector<std::uint64_t> token_map;
  std::array<std::array<std::uint64_t, 4>, 2> multipliers;
  std::array<std::array<std::uint64_t, kColumns>, 2> primes, offsets;
  std::uint64_t pad, position = 0;
  std::array<std::int64_t, 3> history{-1, -1, -1};
  std::array<EngramTableSource, 2> sources;
  std::array<std::unique_ptr<File>, 2> files;
  std::array<RowBuffer, 2> result{};

  Impl(const std::filesystem::path& tables,
       const std::array<EngramTableSource, 2>& input_sources)
      : sources(input_sources) {
    File artifact(tables);
    if (artifact.size() != kArtifactBytes) {
      throw std::invalid_argument("Engram table artifact size");
    }
    std::vector<std::uint8_t> bytes(kArtifactBytes);
    artifact.read(0, bytes);
    if (std::memcmp(bytes.data(), "DFENGR01", 8) != 0) {
      throw std::invalid_argument("Engram table artifact version");
    }
    std::size_t cursor = 8;
    const auto next = [&]() {
      std::uint64_t value = 0;
      for (unsigned shift = 0; shift != 64; shift += 8) {
        value |= static_cast<std::uint64_t>(bytes[cursor++]) << shift;
      }
      return value;
    };
    if (next() != kVocabulary || next() != kCompressed) {
      throw std::invalid_argument("Engram vocabulary shape");
    }
    const auto pad_token = next();
    if (pad_token >= kVocabulary) throw std::invalid_argument("Engram pad token");
    token_map.resize(kVocabulary);
    for (auto& value : token_map) {
      value = next();
      if (value >= kCompressed) throw std::invalid_argument("Engram compressed token");
    }
    pad = token_map[pad_token];
    for (auto& layer : multipliers) {
      for (auto& value : layer) {
        value = next();
        if (!(value & 1) || value >= static_cast<std::uint64_t>(INT64_MAX) / kCompressed) {
          throw std::invalid_argument("Engram multiplier");
        }
      }
    }
    for (std::size_t layer = 0; layer != 2; ++layer) {
      std::uint64_t total = 0;
      for (std::size_t column = 0; column != kColumns; ++column) {
        const auto value = next();
        if (!value || value > kTableRows[layer] - total) {
          throw std::invalid_argument("Engram bucket size");
        }
        primes[layer][column] = value;
        offsets[layer][column] = total;
        total += value;
      }
      if (total != kTableRows[layer]) throw std::invalid_argument("Engram table rows");
      const auto& source = sources[layer];
      const std::uint64_t codes_size = total * kRowBytes;
      const std::uint64_t scales_size = total * kScaleBytes;
      const auto limit = static_cast<std::uint64_t>(std::numeric_limits<off_t>::max());
      if (source.codes_offset > limit - codes_size ||
          source.scales_offset > limit - scales_size) {
        throw std::invalid_argument("Engram file interval");
      }
      if (source.codes_offset < source.scales_offset + scales_size &&
          source.scales_offset < source.codes_offset + codes_size) {
        throw std::invalid_argument("Engram payload overlap");
      }
      files[layer] = std::make_unique<File>(source.path);
      const auto size = files[layer]->size();
      if (size < source.codes_offset + codes_size ||
          size < source.scales_offset + scales_size) {
        throw std::invalid_argument("Engram file extent");
      }
    }
  }

  std::array<EngramRows, 2> step(std::uint32_t token, bool active) {
    if (token >= kVocabulary) throw std::invalid_argument("Engram token outside vocabulary");
    if (position == UINT64_MAX) throw std::overflow_error("Engram position exhausted");
    const std::int64_t current = active ? static_cast<std::int64_t>(token_map[token]) : -1;
    const std::array<std::int64_t, 4> ids{current, history[0], history[1], history[2]};
    std::array<std::uint64_t, 4> inputs{};
    bool blocked = false;
    for (std::size_t shift = 0; shift != inputs.size(); ++shift) {
      blocked = blocked || ids[shift] == -1;
      inputs[shift] = blocked ? pad : static_cast<std::uint64_t>(ids[shift]);
    }
    std::array<RowBuffer, 2> pending{};
    for (std::size_t layer = 0; layer != 2; ++layer) {
      auto rolling = inputs[0] * multipliers[layer][0];
      for (std::size_t order = 1; order != 4; ++order) {
        rolling ^= inputs[order] * multipliers[layer][order];
        for (std::size_t head = 0; head != 8; ++head) {
          const auto column = (order - 1) * 8 + head;
          pending[layer].ids[column] = static_cast<std::int64_t>(
              offsets[layer][column] + rolling % primes[layer][column]);
        }
      }
      for (std::size_t column = 0; column != kColumns; ++column) {
        const auto row = static_cast<std::uint64_t>(pending[layer].ids[column]);
        files[layer]->read(sources[layer].codes_offset + row * kRowBytes,
                           std::span(pending[layer].codes).subspan(column * kRowBytes, kRowBytes));
        files[layer]->read(sources[layer].scales_offset + row * kScaleBytes,
                           std::span(pending[layer].scales).subspan(column * kScaleBytes, kScaleBytes));
      }
    }
    result = pending;
    history = {current, history[0], history[1]};
    ++position;
    return {result[0].view(), result[1].view()};
  }

  void reset() noexcept {
    position = 0;
    history = {-1, -1, -1};
    result = {};
  }
};

EngramLookup::EngramLookup(const std::filesystem::path& tables,
                           const std::array<EngramTableSource, 2>& sources)
    : impl_(std::make_unique<Impl>(tables, sources)) {}

EngramLookup::~EngramLookup() = default;

std::array<EngramRows, 2> EngramLookup::step(std::uint32_t token_id, bool active) {
  return impl_->step(token_id, active);
}

void EngramLookup::reset() noexcept { impl_->reset(); }

std::uint64_t EngramLookup::next_position() const noexcept { return impl_->position; }

}  // namespace df::attn
