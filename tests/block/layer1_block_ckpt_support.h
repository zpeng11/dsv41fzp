#pragma once

#include "df/block/layer1_block.h"

#include "../attn/engram_ckpt_support.h"
#include "layer1_block_detail.h"
#include "swa_block_ckpt_support.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <vector>

// P0046 checkpoint executor storage owner. It reuses the accepted P0044 Block
// workspace unchanged for the Attention/FFN half and the accepted P0045 Engram
// workspace for the prefix. The only new storage is the H*D Engram residual
// staging plus its trace copy, kept separate from both nested workspaces.
namespace df::test::layer1_ckpt {

namespace core = df::core;
namespace support = df::test::ckpt;
namespace engram_support = df::test::engram_ckpt;

using BlockShape = df::test::swa_ckpt::Shape;
using EngramShape = df::attn::detail::EngramShape;

inline constexpr std::size_t kH = core::kMhcCopies;


// Exact descriptor-interval mapping. A table shard may also hold Block tensors,
// so mapping the whole file would defeat the bounded Engram read contract. The
// file descriptor is closed immediately after mmap so a large expert table does
// not exhaust the process descriptor limit.
class Interval {
 public:
  Interval(const std::string& path, std::size_t offset, std::size_t length,
           const std::string& what)
      : length_(length) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) support::fail("io", what + ": cannot open " + path);
    struct stat info {};
    if (::fstat(fd, &info) != 0)
      support::fail("io", what + ": cannot stat " + path);
    if (info.st_size < 0
        || static_cast<std::uint64_t>(offset)
               > static_cast<std::uint64_t>(info.st_size)
        || static_cast<std::uint64_t>(length)
               > static_cast<std::uint64_t>(info.st_size)
                     - static_cast<std::uint64_t>(offset)) {
      ::close(fd);
      support::fail("map", what + ": interval leaves its file");
    }
    if (length != 0) {
      const long page_value = ::sysconf(_SC_PAGESIZE);
      if (page_value <= 0) {
        ::close(fd);
        support::fail("io", what + ": page size unavailable");
      }
      const std::size_t page = static_cast<std::size_t>(page_value);
      const std::size_t aligned = offset - offset % page;
      delta_ = offset - aligned;
      map_length_ = delta_ + length;
      base_ = ::mmap(nullptr, map_length_, PROT_READ, MAP_PRIVATE, fd,
                     static_cast<off_t>(aligned));
      if (base_ == MAP_FAILED) {
        ::close(fd);
        support::fail("io", what + ": cannot mmap interval");
      }
    }
    if (::close(fd) != 0) support::fail("io", what + ": close failed");
  }

  Interval(const Interval&) = delete;
  Interval& operator=(const Interval&) = delete;
  ~Interval() {
    if (base_ != MAP_FAILED) ::munmap(base_, map_length_);
  }

  std::span<const std::uint8_t> bytes() {
    if (length_ == 0) return {};
    return {static_cast<const std::uint8_t*>(base_) + delta_, length_};
  }

 private:
  void* base_ = MAP_FAILED;
  std::size_t delta_ = 0, length_ = 0, map_length_ = 0;
};

class IntervalStore {
 public:
  explicit IntervalStore(const std::vector<std::string>& paths) : paths_(paths) {}

  std::span<const std::uint8_t> bytes(const support::Descriptor& descriptor,
                                     const std::string& what) {
    if (descriptor.file >= paths_.size())
      support::fail("map", what + ": file index out of range");
    const auto key = std::make_tuple(descriptor.file, descriptor.offset,
                                     descriptor.length);
    auto found = maps_.find(key);
    if (found == maps_.end()) {
      auto owner = std::make_unique<Interval>(
          paths_[descriptor.file], descriptor.offset, descriptor.length, what);
      found = maps_.emplace(key, std::move(owner)).first;
    }
    return found->second->bytes();
  }

  template <class T>
  std::span<const T> span(const support::Descriptor& descriptor,
                          const std::string& what) {
    const auto raw = bytes(descriptor, what);
    if (raw.size() % sizeof(T) != 0)
      support::fail("map", what + ": length is not element aligned");
    if (reinterpret_cast<std::uintptr_t>(raw.data()) % alignof(T) == 0)
      return {reinterpret_cast<const T*>(raw.data()), raw.size() / sizeof(T)};
    auto copy = std::make_shared<std::vector<T>>(raw.size() / sizeof(T));
    if (!raw.empty()) std::memcpy(copy->data(), raw.data(), raw.size());
    copies_.push_back(copy);
    return {copy->data(), copy->size()};
  }

  template <class T>
  std::vector<T> copy(const support::Descriptor& descriptor,
                      const std::string& what) {
    const auto raw = bytes(descriptor, what);
    if (raw.size() % sizeof(T) != 0)
      support::fail("map", what + ": length is not element aligned");
    std::vector<T> result(raw.size() / sizeof(T));
    if (!raw.empty()) std::memcpy(result.data(), raw.data(), raw.size());
    return result;
  }

 private:
  const std::vector<std::string>& paths_;
  std::map<std::tuple<std::size_t, std::size_t, std::size_t>,
           std::unique_ptr<Interval>> maps_;
  std::deque<std::shared_ptr<void>> copies_;
};

class Workspace {
 public:
  Workspace(BlockShape block_shape, EngramShape engram_shape,
            std::size_t intermediate, std::size_t experts,
            std::uint32_t position)
      : block_shape_(block_shape), engram_shape_(engram_shape),
        block_(block_shape, intermediate, experts, position),
        engram_(engram_shape),
        engram_residual_(kH * block_shape.d),
        t_engram_residual_(kH * block_shape.d),
        t_attention_residual_(kH * block_shape.d),
        t_attention_pre_(kH) {}

  df::block::Layer1BlockWorkspace view() {
    return {engram_.view(), block_.view(),
            {engram_residual_.data(), engram_residual_.size()}};
  }

  df::block::detail::Layer1BlockTrace trace() {
    return {{t_engram_residual_.data(), t_engram_residual_.size()},
            {t_attention_residual_.data(), t_attention_residual_.size()},
            {t_attention_pre_.data(), t_attention_pre_.size()}};
  }

  df::block::detail::Layer1BlockShape shape() const {
    return {block_.shape(), engram_shape_};
  }

  std::span<std::uint16_t> attention_residual_prefix() {
    return block_.attention_residual_prefix();
  }
  std::span<std::uint16_t> current_kv_prefix() {
    return block_.current_kv_prefix();
  }
  const std::vector<std::uint16_t>& t_engram_residual() const {
    return t_engram_residual_;
  }
  const std::vector<std::uint16_t>& t_attention_residual() const {
    return t_attention_residual_;
  }
  const std::vector<std::uint32_t>& t_attention_pre() const {
    return t_attention_pre_;
  }

 private:
  BlockShape block_shape_;
  EngramShape engram_shape_;
  df::test::swa_block_ckpt::Workspace block_;
  df::test::engram_ckpt::Workspace engram_;
  std::vector<std::uint16_t> engram_residual_;
  std::vector<std::uint16_t> t_engram_residual_;
  std::vector<std::uint16_t> t_attention_residual_;
  std::vector<std::uint32_t> t_attention_pre_;
};

}  // namespace df::test::layer1_ckpt
