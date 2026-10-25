#pragma once

#include "../core/ckpt_exec_support.h"
#include "df/attn/engram.h"
#include "engram_detail.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <span>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// P0045 checkpoint executor storage owner.  Real-weight payloads are borrowed
// through exact read-only intervals; the table is never mapped or traversed as
// a whole.  Only production workspaces are allocated.
namespace df::test::engram_ckpt {

namespace support = df::test::ckpt;

inline constexpr std::size_t kCopies = df::attn::detail::kEngramCopies;
inline constexpr std::size_t kTableRows = df::attn::detail::kEngramTableRows;
using Shape = df::attn::detail::EngramShape;

inline std::size_t product(std::size_t left, std::size_t right,
                           const std::string& what) {
  if (right != 0 && left > static_cast<std::size_t>(-1) / right)
    support::fail("map", what + ": extent overflow");
  return left * right;
}

inline std::vector<std::uint8_t> read_exact(const std::string& path,
                                            std::size_t offset,
                                            std::size_t length,
                                            const std::string& what) {
  std::vector<std::uint8_t> output(length);
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) support::fail("io", what + ": cannot open " + path);
  std::size_t done = 0;
  while (done < length) {
    const ssize_t got = ::pread(fd, output.data() + done, length - done,
                                static_cast<off_t>(offset + done));
    if (got <= 0) {
      ::close(fd);
      support::fail("map", what + ": short read");
    }
    done += static_cast<std::size_t>(got);
  }
  if (::close(fd) != 0) support::fail("io", what + ": close failed");
  return output;
}

class MappedInterval {
 public:
  MappedInterval(const std::string& path, std::size_t offset,
                 std::size_t length, const std::string& what)
      : offset_(offset), length_(length) {
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) support::fail("io", what + ": cannot open " + path);
    struct stat info {};
    if (::fstat(fd_, &info) != 0) support::fail("io", what + ": cannot stat " + path);
    if (info.st_size < 0 ||
        static_cast<std::uint64_t>(offset) > static_cast<std::uint64_t>(info.st_size) ||
        static_cast<std::uint64_t>(length) >
            static_cast<std::uint64_t>(info.st_size) - static_cast<std::uint64_t>(offset))
      support::fail("map", what + ": interval leaves its file");
    if (length == 0) return;
    const long page_value = ::sysconf(_SC_PAGESIZE);
    if (page_value <= 0) support::fail("io", what + ": page size unavailable");
    const std::size_t page = static_cast<std::size_t>(page_value);
    const std::size_t aligned = offset - offset % page;
    delta_ = offset - aligned;
    if (delta_ > std::numeric_limits<std::size_t>::max() - length)
      support::fail("map", what + ": mapped interval overflows");
    map_length_ = delta_ + length;
    base_ = ::mmap(nullptr, map_length_, PROT_READ, MAP_PRIVATE, fd_,
                   static_cast<off_t>(aligned));
    if (base_ == MAP_FAILED) support::fail("io", what + ": cannot mmap interval");
  }

  MappedInterval(const MappedInterval&) = delete;
  MappedInterval& operator=(const MappedInterval&) = delete;
  MappedInterval(MappedInterval&&) = delete;
  MappedInterval& operator=(MappedInterval&&) = delete;

  ~MappedInterval() {
    if (base_ != MAP_FAILED) ::munmap(base_, map_length_);
    if (fd_ >= 0) ::close(fd_);
  }

  std::span<const std::uint8_t> bytes() const {
    if (length_ == 0) return {};
    return {static_cast<const std::uint8_t*>(base_) + delta_, length_};
  }

 private:
  int fd_ = -1;
  void* base_ = MAP_FAILED;
  std::size_t offset_ = 0, length_ = 0, delta_ = 0, map_length_ = 0;
};

class Workspace {
 public:
  explicit Workspace(Shape shape)
      : shape_(shape),
        rows_(product(shape.c, shape.j, "rows_bf16")),
        kv_(product(kCopies + 1, shape.d, "kv_bf16")),
        t_rows_(rows_.size()), t_kv_(kv_.size()),
        wkv_codes_(product(shape.c, shape.j, "wkv input codes")),
        wkv_scales_(product(shape.c, shape.j, "wkv input scales") / 32),
        merged_(product(kCopies, shape.d, "merged_bits")),
        t_h_mean_(kCopies), t_h_denominator_(kCopies), t_h_inverse_(kCopies),
        t_key_mean_(kCopies), t_key_denominator_(kCopies), t_key_inverse_(kCopies),
        t_rstd_(kCopies), t_dot_accumulator_(kCopies), t_dot_rstd_(kCopies),
        t_dot_(kCopies), t_sqrt_(kCopies), t_gate_(kCopies),
        t_merged_(merged_.size()) {}

  df::attn::EngramWorkspace view() {
    df::attn::EngramWorkspace work{};
    work.rows_bf16 = {rows_.data(), rows_.size()};
    work.wkv_linear = {{wkv_codes_.data(), wkv_codes_.size()},
                       {wkv_scales_.data(), wkv_scales_.size()}};
    work.kv_bf16 = {kv_.data(), kv_.size()};
    work.merged_bits = {merged_.data(), merged_.size()};
    return work;
  }

  df::attn::detail::EngramTrace trace() {
    df::attn::detail::EngramTrace trace{};
    trace.rows_bf16 = {t_rows_.data(), t_rows_.size()};
    trace.kv_bf16 = {t_kv_.data(), t_kv_.size()};
    trace.h_mean_bits = {t_h_mean_.data(), t_h_mean_.size()};
    trace.h_denominator_bits = {t_h_denominator_.data(), t_h_denominator_.size()};
    trace.h_inverse_bits = {t_h_inverse_.data(), t_h_inverse_.size()};
    trace.key_mean_bits = {t_key_mean_.data(), t_key_mean_.size()};
    trace.key_denominator_bits = {t_key_denominator_.data(), t_key_denominator_.size()};
    trace.key_inverse_bits = {t_key_inverse_.data(), t_key_inverse_.size()};
    trace.rstd_bits = {t_rstd_.data(), t_rstd_.size()};
    trace.dot_accumulator_bits = {t_dot_accumulator_.data(), t_dot_accumulator_.size()};
    trace.dot_rstd_bits = {t_dot_rstd_.data(), t_dot_rstd_.size()};
    trace.dot_bits = {t_dot_.data(), t_dot_.size()};
    trace.sqrt_bits = {t_sqrt_.data(), t_sqrt_.size()};
    trace.gate_bits = {t_gate_.data(), t_gate_.size()};
    trace.merged_bits = {t_merged_.data(), t_merged_.size()};
    return trace;
  }

  const std::vector<std::uint16_t>& t_rows() const { return t_rows_; }
  const std::vector<std::uint16_t>& t_kv() const { return t_kv_; }
  const std::vector<std::uint32_t>& t_h_mean() const { return t_h_mean_; }
  const std::vector<std::uint32_t>& t_h_denominator() const { return t_h_denominator_; }
  const std::vector<std::uint32_t>& t_h_inverse() const { return t_h_inverse_; }
  const std::vector<std::uint32_t>& t_key_mean() const { return t_key_mean_; }
  const std::vector<std::uint32_t>& t_key_denominator() const { return t_key_denominator_; }
  const std::vector<std::uint32_t>& t_key_inverse() const { return t_key_inverse_; }
  const std::vector<std::uint32_t>& t_rstd() const { return t_rstd_; }
  const std::vector<std::uint32_t>& t_dot_accumulator() const { return t_dot_accumulator_; }
  const std::vector<std::uint32_t>& t_dot_rstd() const { return t_dot_rstd_; }
  const std::vector<std::uint32_t>& t_dot() const { return t_dot_; }
  const std::vector<std::uint32_t>& t_sqrt() const { return t_sqrt_; }
  const std::vector<std::uint32_t>& t_gate() const { return t_gate_; }
  const std::vector<std::uint32_t>& t_merged() const { return t_merged_; }

 private:
  Shape shape_;
  std::vector<std::uint16_t> rows_, kv_, t_rows_, t_kv_;
  std::vector<std::uint8_t> wkv_codes_, wkv_scales_;
  std::vector<std::uint32_t> merged_;
  std::vector<std::uint32_t> t_h_mean_, t_h_denominator_, t_h_inverse_;
  std::vector<std::uint32_t> t_key_mean_, t_key_denominator_, t_key_inverse_;
  std::vector<std::uint32_t> t_rstd_, t_dot_accumulator_, t_dot_rstd_, t_dot_;
  std::vector<std::uint32_t> t_sqrt_, t_gate_, t_merged_;
};

}  // namespace df::test::engram_ckpt
