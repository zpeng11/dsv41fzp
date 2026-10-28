// P0051 public full-model Full indexer consumer: complete model shape, non-empty
// explicit history and only the public production header or the shared fixture
// that includes it.

#include "df/attn/full_indexer.h"
#include "full_indexer_fixture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace attn = df::attn;
using full_indexer_test::Arena;
using full_indexer_test::Inputs;
using full_indexer_test::Shape;

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

template <class T>
bool any_not_fill(const std::vector<T>& values, std::size_t used, T fill) {
  return std::any_of(values.begin(),
                     values.begin() + static_cast<std::ptrdiff_t>(used),
                     [fill](T value) { return value != fill; });
}

void check_selection(const Arena& arena, std::size_t returned) {
  require(returned == arena.capacity,
          "public result length does not match min(top-k, visible slots)");
  for (std::size_t index = 0; index < returned; ++index) {
    const std::int32_t slot = arena.out_selected[index];
    require(slot >= 0 && static_cast<std::size_t>(slot) < arena.rows,
            "public result contains an out-of-range slot");
    if (index != 0)
      require(arena.out_selected[index - 1] < slot,
              "public result is not strictly ascending");
  }
  if (arena.rows <= attn::kFullIndexerTopk)
    for (std::size_t index = 0; index < returned; ++index)
      require(arena.out_selected[index] == static_cast<std::int32_t>(index),
              "complete visible history was not returned in slot order");
}

void check_real_workspace(const Arena& arena, std::size_t rows) {
  const std::size_t q_width =
      attn::kFullIndexerHeads * attn::kFullIndexerIndexHeadDim;
  require(any_not_fill(arena.work_projected, q_width,
                       full_indexer_test::kFill16) &&
              any_not_fill(arena.work_rotated, q_width,
                           full_indexer_test::kFill16) &&
              any_not_fill(arena.work_reconstructed, q_width,
                           full_indexer_test::kFill16) &&
              any_not_fill(arena.work_q_packed, q_width / 2,
                           full_indexer_test::kFill8) &&
              any_not_fill(arena.work_q_scales, q_width / 32,
                           full_indexer_test::kFill8) &&
              any_not_fill(arena.work_weights_projected,
                           attn::kFullIndexerHeads,
                           full_indexer_test::kFill16) &&
              any_not_fill(arena.work_weights_scaled, attn::kFullIndexerHeads,
                           full_indexer_test::kFill16),
          "public call left a numerical workspace prefix untouched");
  require(rows != 0, "the public consumer requires a non-empty history");
  require(any_not_fill(arena.work_score, rows, full_indexer_test::kFill16),
          "public call left every score untouched");
  for (std::size_t index = 0; index < rows; ++index)
    require(finite_bf16(arena.work_score[index]),
            "public call produced a non-finite score");
}

void public_full_model_call(std::uint32_t position, std::size_t expected_rows,
                            std::size_t expected_result) {
  Inputs inputs(Shape{attn::kFullIndexerDim, attn::kFullIndexerQRank,
                      attn::kFullIndexerHeads,
                      attn::kFullIndexerIndexHeadDim},
                position);
  Arena arena(inputs);
  arena.reset();
  const Inputs before = inputs;

  const std::size_t returned =
      attn::full_indexer(inputs.x_span(), inputs.qr_span(), inputs.position,
                         inputs.history(), inputs.params(), arena.workspace(),
                         arena.out());
  require(returned == expected_result,
          "public full-model result length is unexpected");
  require(arena.rows == expected_rows,
          "public full-model history row count is unexpected");
  require(inputs.readonly_equal(before),
          "public full-model call changed read-only material");
  check_selection(arena, returned);
  check_real_workspace(arena, arena.rows);
  require(arena.tails_intact(),
          "public full-model call changed an unused tail");
}

}  // namespace

int main() {
  try {
    static_assert(attn::kFullIndexerDim == 5120);
    static_assert(attn::kFullIndexerQRank == 1280);
    static_assert(attn::kFullIndexerHeads == 32);
    static_assert(attn::kFullIndexerIndexHeadDim == 128);
    static_assert(attn::kFullIndexerTopk == 512);
    static_assert(attn::kFullIndexerContext == 1'048'576);
    public_full_model_call(1, 1, 1);
    public_full_model_call(3, 2, 2);
    std::cout << "P0051 public full-model Full indexer consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P0051 public Full indexer consumer: " << error.what() << '\n';
    return 1;
  }
}
