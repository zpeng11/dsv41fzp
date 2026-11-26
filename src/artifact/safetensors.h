#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// P0080 checkpoint shard access. The index is parsed at construction; each
// shard is opened, mapped read-only and validated on first access. Tensor views
// borrow the checkpoint's mappings and remain valid until destruction. Shard
// headers and the index are checked at the external file boundary, including
// dtype widths, shape products, offset ranges, contiguity and dtype alignment.
namespace df::artifact::detail {

struct Tensor {
  std::string dtype;
  std::vector<std::size_t> shape;
  std::span<const std::uint8_t> bytes;
  std::filesystem::path path;
  std::uint64_t offset;
};

class Checkpoint {
 public:
  explicit Checkpoint(const std::filesystem::path& checkpoint);
  ~Checkpoint();

  Checkpoint(const Checkpoint&) = delete;
  Checkpoint& operator=(const Checkpoint&) = delete;
  Checkpoint(Checkpoint&&) = delete;
  Checkpoint& operator=(Checkpoint&&) = delete;

  const Tensor& tensor(std::string_view name);

 private:
  struct Impl;

  std::unique_ptr<Impl> impl_;
};

}  // namespace df::artifact::detail
