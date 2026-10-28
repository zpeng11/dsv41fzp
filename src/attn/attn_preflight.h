#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

// P0053 private preflight seams shared by the existing attention components and
// the cross-step runtime. Components enumerate their reads, effective workspace
// prefixes, formal outputs and observations into one fixed-capacity collector;
// the runtime can then register every component into a single collector and
// validate cross-component separation without duplicating those enumerations.
namespace df::attn::detail {

struct ByteRange {
  std::uintptr_t begin = 0;
  std::uintptr_t end = 0;

  bool empty() const noexcept { return begin == end; }
};

inline bool overlaps(ByteRange left, ByteRange right) noexcept {
  return !left.empty() && !right.empty() && left.begin < right.end &&
         right.begin < left.end;
}

template <class T>
ByteRange checked_byte_range(std::span<T> values, const char* message) {
  if (!values.empty() && values.data() == nullptr) {
    throw std::invalid_argument(message);
  }
  const auto begin = reinterpret_cast<std::uintptr_t>(values.data());
  const std::size_t bytes = values.size() * sizeof(T);
  if (sizeof(T) != 0 && values.size() >
                             (std::numeric_limits<std::uintptr_t>::max() - begin) /
                                 sizeof(T)) {
    throw std::invalid_argument(message);
  }
  return {begin, begin + bytes};
}

// Reads may share storage with other reads. Every other category is separated
// from reads, effective workspace prefixes are pairwise separated, and formal
// output/observation full ranges are pairwise separated. State payloads are
// protected in full; the runtime adds them explicitly because their effective
// prefixes are also read by the components.
class RangeCollector {
 public:
  enum Kind : unsigned char {
    kRead,
    kWorkspaceWrite,
    kOutputFull,
    kOutputPrefix,
    kObservationFull,
    kObservationPrefix,
    kStrictOutputFull,
    kStrictObservationFull,
    kStateFull,
    kProtected,
  };

  static constexpr std::size_t kCapacity = 512;

  void add(Kind kind, ByteRange range, const char* message) {
    if (size_ == entries_.size()) {
      throw std::overflow_error(
          "attention preflight range capacity is insufficient");
    }
    for (std::size_t index = 0; index < size_; ++index) {
      if ((conflict(kind, entries_[index].kind) ||
           conflict(entries_[index].kind, kind)) &&
          overlaps(range, entries_[index].range)) {
        throw std::invalid_argument(message);
      }
    }
    entries_[size_++] = Entry{range, kind};
  }

  template <class T>
  void add_read(std::span<T> values, const char* message) {
    add(kRead, checked_byte_range(values, message), message);
  }

  template <class T>
  void add_write(std::span<T> values, std::size_t used, const char* message) {
    if (values.size() < used) {
      throw std::invalid_argument(message);
    }
    add(kWorkspaceWrite, checked_byte_range(values.first(used), message),
        message);
  }

  template <class T>
  void add_output(std::span<T> values, std::size_t used, bool as_workspace,
                  const char* message) {
    if (values.size() < used) {
      throw std::invalid_argument(message);
    }
    const ByteRange full = checked_byte_range(values, message);
    const ByteRange prefix = checked_byte_range(values.first(used), message);
    if (as_workspace) {
      add(kWorkspaceWrite, prefix, message);
    } else {
      add(kOutputFull, full, message);
      add(kOutputPrefix, prefix, message);
    }
  }

  template <class T>
  void add_observation(std::span<T> values, std::size_t used,
                       const char* message) {
    if (values.size() < used) {
      throw std::invalid_argument(message);
    }
    add(kObservationFull, checked_byte_range(values, message), message);
    add(kObservationPrefix,
        checked_byte_range(values.first(used), message), message);
  }

  template <class T>
  void add_strict_output(std::span<T> values, const char* message) {
    add(kStrictOutputFull, checked_byte_range(values, message), message);
  }

  template <class T>
  void add_strict_observation(std::span<T> values, const char* message) {
    add(kStrictObservationFull, checked_byte_range(values, message), message);
  }

  template <class T>
  void add_state_full(std::span<T> values, const char* message) {
    add(kStateFull, checked_byte_range(values, message), message);
  }

  template <class T>
  void add_protected(std::span<T> values, const char* message) {
    add(kProtected, checked_byte_range(values, message), message);
  }

 private:
  struct Entry {
    ByteRange range;
    Kind kind;
  };

  static bool conflict(Kind left, Kind right) noexcept {
    switch (left) {
      case kRead:
        return right == kWorkspaceWrite || right == kOutputPrefix ||
               right == kObservationPrefix || right == kStrictOutputFull ||
               right == kStrictObservationFull || right == kProtected;
      case kWorkspaceWrite:
        return true;
      case kOutputFull:
        return right == kWorkspaceWrite || right == kOutputFull ||
               right == kObservationFull || right == kStateFull ||
               right == kStrictObservationFull || right == kProtected;
      case kOutputPrefix:
        return right == kRead || right == kObservationFull ||
               right == kStateFull || right == kStrictOutputFull ||
               right == kStrictObservationFull || right == kProtected;
      case kObservationFull:
        return right == kWorkspaceWrite || right == kOutputFull ||
               right == kOutputPrefix || right == kObservationFull ||
               right == kStateFull || right == kStrictOutputFull ||
               right == kStrictObservationFull || right == kProtected;
      case kObservationPrefix:
        return right == kRead || right == kOutputFull ||
               right == kStateFull || right == kStrictOutputFull ||
               right == kStrictObservationFull || right == kProtected;
      case kStrictOutputFull:
        return right != kOutputFull && right != kOutputPrefix;
      case kStrictObservationFull:
        return right != kObservationFull && right != kObservationPrefix;
      case kStateFull:
        return right != kRead;
      case kProtected:
        return right != kProtected;
    }
    return false;
  }

  std::array<Entry, kCapacity> entries_{};
  std::size_t size_ = 0;
};

// One committed contiguous prefix plus an optional single generated row. Row
// access never copies history: prefix bytes stay in the caller's state, the
// optional tail stays in the step workspace.
struct SplitRows {
  std::span<const std::uint8_t> prefix;
  std::span<const std::uint8_t> tail;
  std::size_t prefix_rows = 0;

  bool has_tail() const noexcept { return !tail.empty(); }
  std::size_t rows() const noexcept { return prefix_rows + (has_tail() ? 1 : 0); }

  std::span<const std::uint8_t> row(std::size_t index,
                                    std::size_t stride) const noexcept {
    if (index < prefix_rows) {
      return prefix.subspan(index * stride, stride);
    }
    return tail.first(stride);
  }
};

struct FullIndexerHistoryView {
  SplitRows packed, scales;
  bool prefix_is_external = true;
  bool check_prefix_contents = true;
  bool tail_generated = false;
};

struct CompressedAttentionHistoryView {
  std::span<const std::uint16_t> swa_bf16;
  SplitRows main_packed, main_scales, index_packed, index_scales;
  bool prefix_is_external = true;
  bool check_prefix_contents = true;
  bool tail_generated = false;
};

}  // namespace df::attn::detail
