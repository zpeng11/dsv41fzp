// P0078 public-header consumer on the complete model shape with borrowed zero
// weights, explicit Engram rows and one token-to-logits step.
#include "df/block/model_forward.h"

#include "decoder_group_consumer_fixture.h"
#include "encoder_group_consumer_fixture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <sys/mman.h>
#include <vector>
#include <xmmintrin.h>

namespace {
constexpr std::size_t kD = decoder_group_consumer_test::kDim;
// docs/MODEL.md §1: fixed vocabulary.
constexpr std::size_t kVocabulary = 129280;
constexpr std::size_t kTableElements = kVocabulary * kD;

class ZeroTable {
 public:
  ZeroTable() {
    void* memory = ::mmap(nullptr, kTableElements * sizeof(std::uint16_t),
                          PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) throw std::runtime_error("model table mmap failed");
    data_ = static_cast<const std::uint16_t*>(memory);
  }
  ~ZeroTable() { ::munmap(const_cast<std::uint16_t*>(data_),
                          kTableElements * sizeof(std::uint16_t)); }
  ZeroTable(const ZeroTable&) = delete;
  ZeroTable& operator=(const ZeroTable&) = delete;
  std::span<const std::uint16_t> view() const { return {data_, kTableElements}; }
 private:
  const std::uint16_t* data_;
};

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
}  // namespace

int main() {
  try {
    encoder_group_consumer_test::ZeroWeights encoder;
    decoder_group_consumer_test::ZeroWeights decoder;
    ZeroTable table;
    std::array<std::uint16_t, kD> norm{};
    const unsigned saved = _mm_getcsr();
    df::block::ModelSession session(
        {encoder.weights(), decoder.weights(), table.view(), norm, table.view()},
        1);
    constexpr std::size_t columns = encoder_group_consumer_test::kC;
    constexpr std::size_t width = encoder_group_consumer_test::kJ;
    std::array<std::int64_t, columns> ids{};
    std::vector<std::uint8_t> codes(columns * width), scales(columns * width / 32);
    const df::attn::EngramRows rows{ids, codes, scales};
    const auto result = session.step({kVocabulary - 1, rows, rows});
    require(_mm_getcsr() == saved, "model consumer changed MXCSR");
    require(session.valid() && session.next_position() == 1,
            "model did not complete the step");
    require(result.logits_bits.size() == kVocabulary && result.greedy_token == 0,
            "model returned an invalid vocabulary or greedy token");
    require(std::all_of(result.logits_bits.begin(), result.logits_bits.end(),
                        [](std::uint32_t bits) { return bits == 0; }),
            "zero model returned nonzero logits");
  } catch (const std::exception& error) {
    std::cerr << "model_forward_consumer: " << error.what() << '\n';
    return 1;
  }
  std::cout << "model_forward_consumer: PASS\n";
  return 0;
}
