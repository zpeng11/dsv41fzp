#pragma once

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <xmmintrin.h>

namespace df::test::ckpt {

[[noreturn]] inline void die(const std::string& program, const std::string& message) {
  std::cerr << program << ": " << message << '\n';
  std::exit(2);
}

[[noreturn]] inline void fail(const std::string& kind, const std::string& detail) {
  std::cout << "err kind=" << kind << " detail=\"" << detail << "\"\n";
  std::exit(0);
}

inline std::vector<std::string_view> split(std::string_view text) {
  std::vector<std::string_view> fields;
  std::size_t start = 0;
  while (start < text.size()) {
    while (start < text.size() && (text[start] == ' ' || text[start] == '\t')) ++start;
    if (start >= text.size()) break;
    std::size_t end = start;
    while (end < text.size() && text[end] != ' ' && text[end] != '\t') ++end;
    fields.push_back(text.substr(start, end - start));
    start = end;
  }
  return fields;
}

inline std::uint64_t integer(std::string_view text, int base, const std::string& name,
                             const std::string& program) {
  std::uint64_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value, base);
  if (text.empty() || error != std::errc() || end != text.data() + text.size())
    die(program, "malformed " + name + " '" + std::string(text) + "'");
  return value;
}

inline std::size_t product(std::size_t left, std::size_t right, const std::string& program) {
  if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right)
    die(program, "executor extent overflow");
  return left * right;
}

struct Descriptor {
  std::size_t file = 0;
  std::size_t offset = 0;
  std::size_t length = 0;
};

inline Descriptor descriptor(const std::vector<std::string_view>& fields, std::size_t first,
                             const std::string& program) {
  if (fields.size() != first + 3) die(program, "tensor descriptor has wrong field count");
  return {static_cast<std::size_t>(integer(fields[first], 10, "file index", program)),
          static_cast<std::size_t>(integer(fields[first + 1], 10, "offset", program)),
          static_cast<std::size_t>(integer(fields[first + 2], 10, "length", program))};
}

struct MappedFile {
  void* base = MAP_FAILED;
  std::size_t size = 0;
  int fd = -1;

  MappedFile() = default;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& other) noexcept : base(other.base), size(other.size), fd(other.fd) {
    other.base = MAP_FAILED;
    other.size = 0;
    other.fd = -1;
  }
  MappedFile& operator=(MappedFile&&) = delete;
  ~MappedFile() {
    if (base != MAP_FAILED) ::munmap(base, size);
    if (fd >= 0) ::close(fd);
  }
};

inline std::vector<MappedFile> map_all(const std::vector<std::string>& paths) {
  std::vector<MappedFile> files(paths.size());
  for (std::size_t index = 0; index < paths.size(); ++index) {
    MappedFile& file = files[index];
    file.fd = ::open(paths[index].c_str(), O_RDONLY);
    if (file.fd < 0) fail("io", "cannot open " + paths[index]);
    struct stat info {};
    if (::fstat(file.fd, &info) != 0) fail("io", "cannot stat " + paths[index]);
    if (info.st_size <= 0) fail("map", "empty file " + paths[index]);
    file.size = static_cast<std::size_t>(info.st_size);
    file.base = ::mmap(nullptr, file.size, PROT_READ, MAP_PRIVATE, file.fd, 0);
    if (file.base == MAP_FAILED) fail("io", "cannot mmap " + paths[index]);
  }
  return files;
}

inline std::span<const std::byte> bytes(const std::vector<MappedFile>& files,
                                        const Descriptor& value, const std::string& what) {
  if (value.file >= files.size()) fail("map", what + ": file index out of range");
  const MappedFile& file = files[value.file];
  if (value.offset > file.size || value.length > file.size - value.offset)
    fail("map", what + ": descriptor leaves its file");
  return {static_cast<const std::byte*>(file.base) + value.offset, value.length};
}

template <class T>
inline std::span<const T> span(const std::vector<MappedFile>& files, const Descriptor& value,
                               const std::string& what) {
  const auto raw = bytes(files, value, what);
  if (raw.size() % sizeof(T) != 0) fail("map", what + ": length is not element aligned");
  return {reinterpret_cast<const T*>(raw.data()), raw.size() / sizeof(T)};
}

template <class T>
inline std::vector<T> copy(const std::vector<MappedFile>& files, const Descriptor& value,
                           const std::string& what) {
  const auto raw = bytes(files, value, what);
  if (raw.size() % sizeof(T) != 0) fail("map", what + ": length is not element aligned");
  std::vector<T> result(raw.size() / sizeof(T));
  if (!raw.empty()) std::memcpy(result.data(), raw.data(), raw.size());
  return result;
}

inline void append_hex(std::string& output, std::uint32_t value, std::size_t width) {
  char buffer[9];
  std::snprintf(buffer, sizeof buffer, width == 1 ? "%02x" : width == 2 ? "%04x" : "%08x",
                static_cast<unsigned>(value));
  if (output.back() != '=') output += ' ';
  output += buffer;
}

template <class T>
inline void segment(std::string& output, std::string_view name, std::span<const T> values,
                    std::size_t width) {
  output += " ; ";
  output += name;
  output += '=';
  for (const T value : values) append_hex(output, static_cast<std::uint32_t>(value), width);
}

struct Outcome {
  enum Kind { ok, invalid, overflow, runtime } kind = ok;
  std::string message;
};

template <class Function>
inline Outcome guarded(Function function, const std::string& program) {
  const unsigned before = _mm_getcsr();
  Outcome result;
  try {
    function();
  } catch (const std::overflow_error& error) {
    result.kind = Outcome::overflow;
    result.message = error.what();
  } catch (const std::invalid_argument& error) {
    result.kind = Outcome::invalid;
    result.message = error.what();
  } catch (const std::runtime_error& error) {
    result.kind = Outcome::runtime;
    result.message = error.what();
  }
  if (_mm_getcsr() != before) die(program, "production call changed MXCSR");
  return result;
}

inline const char* kind_name(Outcome::Kind kind) {
  return kind == Outcome::invalid ? "invalid_argument" :
         kind == Outcome::overflow ? "overflow_error" : "runtime_error";
}

}  // namespace df::test::ckpt
