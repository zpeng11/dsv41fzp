#include "safetensors.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace df::artifact::detail {
namespace {

constexpr std::string_view kIndexName = "model.safetensors.index.json";
constexpr std::uint64_t kMaxHeaderBytes = 100'000'000;
constexpr std::uint64_t kMaxIndexBytes = 1ull << 30;
constexpr int kMaxJsonDepth = 64;

struct StringLess {
  using is_transparent = void;
  bool operator()(std::string_view left, std::string_view right) const noexcept {
    return left < right;
  }
};

struct DTypeInfo {
  std::string_view name;
  std::uint8_t bytes;
};

constexpr DTypeInfo kDTypes[] = {
    {"I8", 1}, {"F8_E4M3", 1}, {"F8_E8M0", 1}, {"BF16", 2}, {"F32", 4},
};

const DTypeInfo* find_dtype(std::string_view name) {
  for (const DTypeInfo& type : kDTypes) {
    if (type.name == name) return &type;
  }
  return nullptr;
}

[[noreturn]] void invalid(const std::string& message) {
  throw std::invalid_argument("checkpoint: " + message);
}

[[noreturn]] void invalid_tensor(const std::string& name, const char* message) {
  throw std::invalid_argument("checkpoint tensor " + name + ": " + message);
}

bool valid_utf8(std::span<const std::uint8_t> bytes) {
  std::size_t cursor = 0;
  while (cursor != bytes.size()) {
    const std::uint8_t lead = bytes[cursor];
    if (lead < 0x80) {
      ++cursor;
      continue;
    }
    std::size_t extra = 0;
    std::uint8_t low = 0x80;
    std::uint8_t high = 0xBF;
    if (lead >= 0xC2 && lead <= 0xDF) {
      extra = 1;
    } else if (lead == 0xE0) {
      extra = 2;
      low = 0xA0;
    } else if (lead >= 0xE1 && lead <= 0xEC) {
      extra = 2;
    } else if (lead == 0xED) {
      extra = 2;
      high = 0x9F;
    } else if (lead >= 0xEE && lead <= 0xEF) {
      extra = 2;
    } else if (lead == 0xF0) {
      extra = 3;
      low = 0x90;
    } else if (lead >= 0xF1 && lead <= 0xF3) {
      extra = 3;
    } else if (lead == 0xF4) {
      extra = 3;
      high = 0x8F;
    } else {
      return false;
    }
    if (cursor + extra >= bytes.size()) return false;
    const std::uint8_t second = bytes[cursor + 1];
    if (second < low || second > high) return false;
    for (std::size_t index = 2; index <= extra; ++index) {
      const std::uint8_t continuation = bytes[cursor + index];
      if (continuation < 0x80 || continuation > 0xBF) return false;
    }
    cursor += extra + 1;
  }
  return true;
}

struct Json {
  enum class Type { null, boolean, integer, real, string, array, object };

  Type type = Type::null;
  bool boolean = false;
  std::int64_t integer = 0;
  double real = 0;
  std::string string;
  std::vector<Json> array;
  std::vector<std::pair<std::string, Json>> object;
};

const Json* member(const Json& value, std::string_view key) {
  if (value.type != Json::Type::object) return nullptr;
  for (const auto& item : value.object) {
    if (std::string_view(item.first) == key) return &item.second;
  }
  return nullptr;
}

class JsonParser {
 public:
  explicit JsonParser(std::span<const std::uint8_t> bytes)
      : text_(reinterpret_cast<const char*>(bytes.data()), bytes.size()) {}

  Json parse_document() {
    Json value = parse_value(0);
    skip_whitespace();
    if (cursor_ != text_.size()) fail("trailing bytes");
    return value;
  }

 private:
  [[noreturn]] void fail(const char* message) const {
    throw std::invalid_argument("checkpoint JSON: " + std::string(message) + " at byte " +
                                std::to_string(cursor_));
  }

  void skip_whitespace() {
    while (cursor_ != text_.size()) {
      const char value = text_[cursor_];
      if (value != ' ' && value != '\t' && value != '\n' && value != '\r') break;
      ++cursor_;
    }
  }

  void expect_literal(std::string_view literal) {
    if (text_.substr(cursor_, literal.size()) != literal) fail("invalid literal");
    cursor_ += literal.size();
  }

  Json parse_value(int depth) {
    if (depth > kMaxJsonDepth) fail("nesting is too deep");
    skip_whitespace();
    if (cursor_ == text_.size()) fail("unexpected end of input");
    switch (text_[cursor_]) {
      case '{':
        return parse_object(depth);
      case '[':
        return parse_array(depth);
      case '"':
        return parse_string();
      case 't': {
        expect_literal("true");
        Json value;
        value.type = Json::Type::boolean;
        value.boolean = true;
        return value;
      }
      case 'f': {
        expect_literal("false");
        Json value;
        value.type = Json::Type::boolean;
        return value;
      }
      case 'n':
        expect_literal("null");
        return Json{};
      default:
        if (text_[cursor_] == '-' || (text_[cursor_] >= '0' && text_[cursor_] <= '9')) {
          return parse_number();
        }
        fail("unexpected character");
    }
  }

  Json parse_object(int depth) {
    ++cursor_;
    Json value;
    value.type = Json::Type::object;
    skip_whitespace();
    if (cursor_ != text_.size() && text_[cursor_] == '}') {
      ++cursor_;
      return value;
    }
    while (true) {
      skip_whitespace();
      if (cursor_ == text_.size() || text_[cursor_] != '"') fail("expected object key");
      std::string key = parse_string().string;
      skip_whitespace();
      if (cursor_ == text_.size() || text_[cursor_] != ':') fail("expected ':'");
      ++cursor_;
      value.object.emplace_back(std::move(key), parse_value(depth + 1));
      skip_whitespace();
      if (cursor_ == text_.size()) fail("unterminated object");
      const char separator = text_[cursor_++];
      if (separator == '}') break;
      if (separator != ',') fail("expected ',' or '}'");
    }
    std::vector<std::string_view> keys;
    keys.reserve(value.object.size());
    for (const auto& item : value.object) keys.push_back(item.first);
    std::sort(keys.begin(), keys.end());
    for (std::size_t index = 1; index < keys.size(); ++index) {
      if (keys[index] == keys[index - 1]) fail("duplicate object key");
    }
    return value;
  }

  Json parse_array(int depth) {
    ++cursor_;
    Json value;
    value.type = Json::Type::array;
    skip_whitespace();
    if (cursor_ != text_.size() && text_[cursor_] == ']') {
      ++cursor_;
      return value;
    }
    while (true) {
      value.array.push_back(parse_value(depth + 1));
      skip_whitespace();
      if (cursor_ == text_.size()) fail("unterminated array");
      const char separator = text_[cursor_++];
      if (separator == ']') break;
      if (separator != ',') fail("expected ',' or ']'");
    }
    return value;
  }

  static void append_utf8(std::string& out, std::uint32_t code) {
    if (code <= 0x7F) {
      out.push_back(static_cast<char>(code));
    } else if (code <= 0x7FF) {
      out.push_back(static_cast<char>(0xC0 | (code >> 6)));
      out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else if (code <= 0xFFFF) {
      out.push_back(static_cast<char>(0xE0 | (code >> 12)));
      out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    } else {
      out.push_back(static_cast<char>(0xF0 | (code >> 18)));
      out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
      out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
    }
  }

  std::uint32_t read_hex4() {
    if (text_.size() - cursor_ < 4) fail("short unicode escape");
    std::uint32_t code = 0;
    for (int index = 0; index != 4; ++index) {
      const char digit = text_[cursor_++];
      code <<= 4;
      if (digit >= '0' && digit <= '9') {
        code |= static_cast<std::uint32_t>(digit - '0');
      } else if (digit >= 'a' && digit <= 'f') {
        code |= static_cast<std::uint32_t>(digit - 'a' + 10);
      } else if (digit >= 'A' && digit <= 'F') {
        code |= static_cast<std::uint32_t>(digit - 'A' + 10);
      } else {
        fail("invalid unicode escape");
      }
    }
    return code;
  }

  void append_unicode(std::string& out) {
    std::uint32_t code = read_hex4();
    if (code >= 0xD800 && code <= 0xDBFF) {
      if (text_.size() - cursor_ < 2 || text_[cursor_] != '\\' || text_[cursor_ + 1] != 'u') {
        fail("unpaired surrogate");
      }
      cursor_ += 2;
      const std::uint32_t low = read_hex4();
      if (low < 0xDC00 || low > 0xDFFF) fail("unpaired surrogate");
      code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
    } else if (code >= 0xDC00 && code <= 0xDFFF) {
      fail("unpaired surrogate");
    }
    append_utf8(out, code);
  }

  Json parse_string() {
    ++cursor_;
    Json value;
    value.type = Json::Type::string;
    while (true) {
      if (cursor_ == text_.size()) fail("unterminated string");
      const unsigned char byte = static_cast<unsigned char>(text_[cursor_++]);
      if (byte == '"') return value;
      if (byte == '\\') {
        if (cursor_ == text_.size()) fail("unterminated escape");
        const char escape = text_[cursor_++];
        switch (escape) {
          case '"':
            value.string.push_back('"');
            break;
          case '\\':
            value.string.push_back('\\');
            break;
          case '/':
            value.string.push_back('/');
            break;
          case 'b':
            value.string.push_back('\b');
            break;
          case 'f':
            value.string.push_back('\f');
            break;
          case 'n':
            value.string.push_back('\n');
            break;
          case 'r':
            value.string.push_back('\r');
            break;
          case 't':
            value.string.push_back('\t');
            break;
          case 'u':
            append_unicode(value.string);
            break;
          default:
            fail("invalid escape");
        }
      } else if (byte < 0x20) {
        fail("control character in string");
      } else {
        value.string.push_back(static_cast<char>(byte));
      }
    }
  }

  Json parse_number() {
    const std::size_t start = cursor_;
    bool negative = false;
    if (text_[cursor_] == '-') {
      negative = true;
      ++cursor_;
    }
    if (cursor_ == text_.size()) fail("invalid number");
    if (text_[cursor_] == '0') {
      ++cursor_;
      if (cursor_ != text_.size() && text_[cursor_] >= '0' && text_[cursor_] <= '9') {
        fail("leading zero in number");
      }
    } else if (text_[cursor_] >= '1' && text_[cursor_] <= '9') {
      while (cursor_ != text_.size() && text_[cursor_] >= '0' && text_[cursor_] <= '9') ++cursor_;
    } else {
      fail("invalid number");
    }
    bool integral = true;
    if (cursor_ != text_.size() && text_[cursor_] == '.') {
      integral = false;
      ++cursor_;
      if (cursor_ == text_.size() || text_[cursor_] < '0' || text_[cursor_] > '9') {
        fail("invalid number");
      }
      while (cursor_ != text_.size() && text_[cursor_] >= '0' && text_[cursor_] <= '9') ++cursor_;
    }
    if (cursor_ != text_.size() && (text_[cursor_] == 'e' || text_[cursor_] == 'E')) {
      integral = false;
      ++cursor_;
      if (cursor_ != text_.size() && (text_[cursor_] == '+' || text_[cursor_] == '-')) ++cursor_;
      if (cursor_ == text_.size() || text_[cursor_] < '0' || text_[cursor_] > '9') {
        fail("invalid number");
      }
      while (cursor_ != text_.size() && text_[cursor_] >= '0' && text_[cursor_] <= '9') ++cursor_;
    }
    Json value;
    if (!integral) {
      double parsed = 0;
      const auto result = std::from_chars(text_.data() + start, text_.data() + cursor_, parsed);
      if (result.ec != std::errc{} || result.ptr != text_.data() + cursor_) {
        fail("number out of range");
      }
      value.type = Json::Type::real;
      value.real = parsed;
      return value;
    }
    std::uint64_t magnitude = 0;
    for (std::size_t index = start + (negative ? 1 : 0); index != cursor_; ++index) {
      const std::uint64_t digit = static_cast<std::uint64_t>(text_[index] - '0');
      if (magnitude > (std::numeric_limits<std::uint64_t>::max() - digit) / 10) {
        fail("integer out of range");
      }
      magnitude = magnitude * 10 + digit;
    }
    if (negative) {
      constexpr std::uint64_t kInt64Magnitude = 1ull << 63;
      if (magnitude > kInt64Magnitude) fail("integer out of range");
      value.integer = magnitude == kInt64Magnitude
                          ? std::numeric_limits<std::int64_t>::min()
                          : -static_cast<std::int64_t>(magnitude);
    } else {
      if (magnitude > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        fail("integer out of range");
      }
      value.integer = static_cast<std::int64_t>(magnitude);
    }
    value.type = Json::Type::integer;
    return value;
  }

  std::string_view text_;
  std::size_t cursor_ = 0;
};

class Mapping {
 public:
  Mapping(const std::filesystem::path& path, std::string_view what, std::uint64_t limit) {
    const int descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (descriptor == -1) {
      throw std::system_error(errno, std::generic_category(),
                              "open checkpoint " + std::string(what) + " " + path.string());
    }
    struct stat info {};
    if (::fstat(descriptor, &info) == -1) {
      const int error = errno;
      ::close(descriptor);
      throw std::system_error(error, std::generic_category(),
                              "stat checkpoint " + std::string(what) + " " + path.string());
    }
    const std::uint64_t length = static_cast<std::uint64_t>(info.st_size);
    if (length == 0) {
      ::close(descriptor);
      invalid(std::string(what) + " is empty: " + path.string());
    }
    if (limit != 0 && length > limit) {
      ::close(descriptor);
      invalid(std::string(what) + " exceeds the size limit: " + path.string());
    }
    if (length > std::numeric_limits<std::size_t>::max()) {
      ::close(descriptor);
      invalid(std::string(what) + " is too large to map: " + path.string());
    }
    void* data = ::mmap(nullptr, static_cast<std::size_t>(length), PROT_READ, MAP_PRIVATE,
                        descriptor, 0);
    const int error = errno;
    ::close(descriptor);
    if (data == MAP_FAILED) {
      throw std::system_error(error, std::generic_category(),
                              "mmap checkpoint " + std::string(what) + " " + path.string());
    }
    data_ = static_cast<const std::uint8_t*>(data);
    size_ = static_cast<std::size_t>(length);
  }

  ~Mapping() {
    if (data_ != nullptr) ::munmap(const_cast<std::uint8_t*>(data_), size_);
  }

  Mapping(const Mapping&) = delete;
  Mapping& operator=(const Mapping&) = delete;
  Mapping(Mapping&&) = delete;
  Mapping& operator=(Mapping&&) = delete;

  std::span<const std::uint8_t> bytes() const noexcept { return {data_, size_}; }

 private:
  const std::uint8_t* data_ = nullptr;
  std::size_t size_ = 0;
};

void validate_shard_name(std::string_view name) {
  if (name.empty()) invalid("index shard name is empty");
  if (name.find('\0') != std::string_view::npos) invalid("index shard name contains NUL");
  const std::filesystem::path shard{std::string(name)};
  if (shard.is_absolute() || shard.has_parent_path() || shard.filename().empty() ||
      shard.filename() == "." || shard.filename() == "..") {
    invalid("index shard name is not a checkpoint directory file name: " + std::string(name));
  }
}

std::uint64_t read_le64(const std::uint8_t* bytes) {
  std::uint64_t value = 0;
  for (unsigned index = 0; index != 8; ++index) {
    value |= static_cast<std::uint64_t>(bytes[index]) << (8 * index);
  }
  return value;
}

std::map<std::string, std::string, StringLess> read_index(const std::filesystem::path& directory) {
  Mapping mapping(directory / std::string(kIndexName), "index", kMaxIndexBytes);
  const std::span<const std::uint8_t> bytes = mapping.bytes();
  if (!valid_utf8(bytes)) invalid("index is not valid UTF-8");
  const Json root = JsonParser(bytes).parse_document();
  if (root.type != Json::Type::object) invalid("index is not a JSON object");
  const Json* weight_map = member(root, "weight_map");
  if (weight_map == nullptr || weight_map->type != Json::Type::object) {
    invalid("index weight_map is not a JSON object");
  }
  std::map<std::string, std::string, StringLess> result;
  for (const auto& item : weight_map->object) {
    if (item.first.empty()) invalid("index weight_map contains an empty tensor name");
    if (item.second.type != Json::Type::string) {
      invalid("index weight_map entry is not a string for tensor " + item.first);
    }
    validate_shard_name(item.second.string);
    result.emplace(item.first, item.second.string);
  }
  const Json* metadata = member(root, "metadata");
  if (metadata != nullptr) {
    if (metadata->type != Json::Type::object) invalid("index metadata is not a JSON object");
    const Json* total_size = member(*metadata, "total_size");
    if (total_size != nullptr &&
        (total_size->type != Json::Type::integer || total_size->integer < 0)) {
      invalid("index metadata total_size is not a nonnegative integer");
    }
  }
  return result;
}

struct Shard {
  explicit Shard(const std::filesystem::path& path) : mapping(path, "shard", 0) {}

  Mapping mapping;
  std::map<std::string, Tensor, StringLess> tensors;
};

std::uint64_t read_count(const Json& value, const std::string& name, const char* message) {
  if (value.type != Json::Type::integer || value.integer < 0) {
    invalid_tensor(name, message);
  }
  return static_cast<std::uint64_t>(value.integer);
}

struct Entry {
  std::string name;
  const DTypeInfo* type;
  std::vector<std::size_t> shape;
  std::uint64_t begin;
  std::uint64_t end;
  std::uint64_t length;
};

std::unique_ptr<Shard> open_shard(const std::filesystem::path& path) {
  auto shard = std::make_unique<Shard>(path);
  const std::span<const std::uint8_t> file = shard->mapping.bytes();
  const std::uint64_t file_size = file.size();
  if (file_size < 8) invalid("shard is smaller than its header length field: " + path.string());
  const std::uint64_t header_size = read_le64(file.data());
  if (header_size > kMaxHeaderBytes) {
    invalid("shard header exceeds the size limit: " + path.string());
  }
  if (header_size > file_size - 8) {
    invalid("shard header is truncated: " + path.string());
  }
  const std::span<const std::uint8_t> header = file.subspan(8, header_size);
  if (header.empty() || header.front() != '{') {
    invalid("shard header is not a JSON object: " + path.string());
  }
  std::size_t content_size = header.size();
  while (content_size != 0 && header[content_size - 1] == ' ') --content_size;
  if (content_size == 0 || header[content_size - 1] != '}') {
    invalid("shard header is not a JSON object padded with spaces: " + path.string());
  }
  if (!valid_utf8(header)) invalid("shard header is not valid UTF-8: " + path.string());
  const Json root = JsonParser(header).parse_document();
  if (root.type != Json::Type::object) {
    invalid("shard header is not a JSON object: " + path.string());
  }

  const std::uint64_t data_start = 8 + header_size;
  std::vector<Entry> entries;
  entries.reserve(root.object.size());
  for (const auto& item : root.object) {
    if (item.first == "__metadata__") {
      if (item.second.type != Json::Type::object) {
        invalid("shard metadata is not a JSON object: " + path.string());
      }
      for (const auto& value : item.second.object) {
        if (value.second.type != Json::Type::string) {
          invalid("shard metadata does not map strings to strings: " + path.string());
        }
      }
      continue;
    }
    const std::string& name = item.first;
    const Json& info = item.second;
    if (info.type != Json::Type::object || info.object.size() != 3) {
      invalid_tensor(name, "entry must hold exactly dtype, shape and data_offsets");
    }
    const Json* dtype = member(info, "dtype");
    const Json* shape = member(info, "shape");
    const Json* offsets = member(info, "data_offsets");
    if (dtype == nullptr || shape == nullptr || offsets == nullptr) {
      invalid_tensor(name, "entry must hold exactly dtype, shape and data_offsets");
    }
    if (dtype->type != Json::Type::string) invalid_tensor(name, "dtype is not a string");
    const DTypeInfo* type = find_dtype(dtype->string);
    if (type == nullptr) invalid_tensor(name, "dtype is not supported");
    if (shape->type != Json::Type::array) invalid_tensor(name, "shape is not an array");
    std::vector<std::size_t> dimensions;
    dimensions.reserve(shape->array.size());
    std::uint64_t count = 1;
    for (const Json& dimension : shape->array) {
      const std::uint64_t extent = read_count(dimension, name, "shape is not a list of nonnegative integers");
      if (extent > std::numeric_limits<std::size_t>::max()) {
        invalid_tensor(name, "shape dimension exceeds the address space");
      }
      if (extent != 0 && count > std::numeric_limits<std::uint64_t>::max() / extent) {
        invalid_tensor(name, "shape product overflows");
      }
      count *= extent;
      dimensions.push_back(static_cast<std::size_t>(extent));
    }
    if (count > std::numeric_limits<std::uint64_t>::max() / type->bytes) {
      invalid_tensor(name, "payload byte length overflows");
    }
    const std::uint64_t length = count * type->bytes;
    if (offsets->type != Json::Type::array || offsets->array.size() != 2) {
      invalid_tensor(name, "data_offsets is not a pair");
    }
    const std::uint64_t begin = read_count(offsets->array[0], name,
                                           "data_offsets is not a pair of nonnegative integers");
    const std::uint64_t end = read_count(offsets->array[1], name,
                                         "data_offsets is not a pair of nonnegative integers");
    if (end < begin) invalid_tensor(name, "data_offsets is reversed");
    if (end - begin != length) invalid_tensor(name, "payload length disagrees with dtype and shape");
    entries.push_back({name, type, std::move(dimensions), begin, end, length});
  }

  std::sort(entries.begin(), entries.end(), [](const Entry& left, const Entry& right) {
    if (left.begin != right.begin) return left.begin < right.begin;
    return left.end < right.end;
  });
  std::uint64_t cursor = 0;
  for (const Entry& entry : entries) {
    if (entry.begin != cursor) invalid("shard tensor payloads have a gap or overlap: " + path.string());
    cursor = entry.end;
    const std::uint64_t absolute = data_start + entry.begin;
    if (entry.type->bytes > 1 && absolute % entry.type->bytes != 0) {
      invalid_tensor(entry.name, "payload offset does not satisfy dtype alignment");
    }
  }
  if (cursor != file_size - data_start) {
    invalid("shard tensor payloads do not end at the file end: " + path.string());
  }

  for (Entry& entry : entries) {
    const std::uint64_t absolute = data_start + entry.begin;
    Tensor tensor;
    tensor.dtype = std::string(entry.type->name);
    tensor.shape = std::move(entry.shape);
    tensor.bytes = std::span<const std::uint8_t>(
        file.data() + static_cast<std::size_t>(absolute), static_cast<std::size_t>(entry.length));
    tensor.path = path;
    tensor.offset = absolute;
    shard->tensors.emplace(std::move(entry.name), std::move(tensor));
  }
  return shard;
}

}  // namespace

struct Checkpoint::Impl {
  explicit Impl(const std::filesystem::path& checkpoint)
      : directory(checkpoint), weight_map(read_index(directory)) {}

  const Tensor& tensor(std::string_view name) {
    const auto indexed = weight_map.find(name);
    if (indexed == weight_map.end()) {
      throw std::invalid_argument("checkpoint: tensor is not in the index: " + std::string(name));
    }
    const std::string& shard_name = indexed->second;
    auto shard = shards.find(shard_name);
    if (shard == shards.end()) {
      shard = shards.emplace(shard_name, open_shard(directory / shard_name)).first;
    }
    const auto tensor = shard->second->tensors.find(name);
    if (tensor == shard->second->tensors.end()) {
      throw std::invalid_argument("checkpoint: index names a tensor absent from its shard: " +
                                  std::string(name));
    }
    return tensor->second;
  }

  std::filesystem::path directory;
  std::map<std::string, std::string, StringLess> weight_map;
  std::map<std::string, std::unique_ptr<Shard>, StringLess> shards;
};

Checkpoint::Checkpoint(const std::filesystem::path& checkpoint)
    : impl_(std::make_unique<Impl>(checkpoint)) {}

Checkpoint::~Checkpoint() = default;

const Tensor& Checkpoint::tensor(std::string_view name) { return impl_->tensor(name); }

}  // namespace df::artifact::detail
