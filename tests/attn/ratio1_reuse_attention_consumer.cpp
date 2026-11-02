// P0060 public ratio-1 Reuse smoke consumer. The new public headers are
// included first, before any producer or test-fixture header, so this
// translation unit fails if the selection/entry/handoff surface needs an
// indexer, candidate-pool or runtime declaration. The full model shape is
// exercised at p=0/1 with zero (shared) parameters: a wiring smoke, not a
// numeric-parity or source-authentication claim. Small-shape arithmetic is
// carried by the contract/driver; the formal adapters are checked only for
// borrowed metadata and spans on PROT_NONE payloads.

#include "df/attn/ratio1_reuse_attention.h"
#include "df/attn/ratio1_reuse_attention_handoff.h"
#include "df/attn/ratio1_reuse_selection.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unistd.h>
#include <xmmintrin.h>

// Public producer definitions are needed only to build the two formal result
// descriptors. No private header, trace or workspace is used.
#include "df/attn/ratio1_attention.h"
#include "df/attn/reindex_attention.h"
#include "ratio1_reuse_attention_fixture.h"

namespace {

namespace attn = df::attn;

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

bool all_zero_magnitude(std::span<const std::uint16_t> values) {
  return std::all_of(values.begin(), values.end(), [](std::uint16_t bits) {
    return (bits & 0x7FFFu) == 0;
  });
}

// Structural handoff adapters. Both payload spans are PROT_NONE: a factory that
// validates, evaluates or re-selects would fault, so only the four borrowed
// metadata fields may be read.
void adapter_contract() {
  const long page = ::sysconf(_SC_PAGESIZE);
  require(page > 0, "page size is unavailable");
  void* guard = ::mmap(nullptr, static_cast<std::size_t>(page), PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  require(guard != MAP_FAILED, "guarded mmap failed");
  const auto* slots = static_cast<const std::int32_t*>(guard);
  try {
    constexpr std::uint32_t kPosition = 7;
    constexpr std::size_t kVisible = 8;
    constexpr std::size_t kSelected = 2;

    {
      attn::Ratio1AttentionResult result{
          {}, {}, {std::span<const std::int32_t>(slots, kSelected),
                   {kPosition, kVisible,
                    std::span<const std::int32_t>(slots, 1)}}};
      const attn::Ratio1ReuseSelection borrowed =
          attn::make_ratio1_reuse_selection(result);
      require(borrowed.position == kPosition &&
                  borrowed.visible_rows == kVisible &&
                  borrowed.selected.data() == slots &&
                  borrowed.selected.size() == kSelected,
              "Full result adapter did not borrow the formal selection");
    }
    {
      attn::ReindexAttentionResult result{
          {}, {}, {kPosition, kVisible,
                   std::span<const std::int32_t>(slots, kSelected)}};
      const attn::Ratio1ReuseSelection borrowed =
          attn::make_ratio1_reuse_selection(result);
      require(borrowed.position == kPosition &&
                  borrowed.visible_rows == kVisible &&
                  borrowed.selected.data() == slots &&
                  borrowed.selected.size() == kSelected,
              "Reindex result adapter did not borrow the formal selection");
    }
  } catch (...) {
    ::munmap(guard, static_cast<std::size_t>(page));
    throw;
  }
  require(::munmap(guard, static_cast<std::size_t>(page)) == 0,
          "guarded munmap failed");
}

void public_smoke(std::uint32_t position) {
  const ratio1_reuse_test::Shape full{
      attn::kRatio1ReuseAttentionDim,    attn::kRatio1ReuseAttentionQRank,
      attn::kRatio1ReuseAttentionHeads,  attn::kRatio1ReuseAttentionHeadDim,
      attn::kRatio1ReuseAttentionGroups, attn::kRatio1ReuseAttentionORank};
  ratio1_reuse_test::Fixture f(full, position);
  f.make_public_probe();
  f.reset_destinations();
  require(f.rows == static_cast<std::size_t>(position) + 1 &&
              f.selected_rows == std::min<std::size_t>(512, f.rows) &&
              f.candidate_rows == f.source_rows + f.selected_rows,
          "ratio-1 geometry is inconsistent");

  const auto input_before = f.input;
  const auto swa_before = f.swa;
  const auto main_before = f.main_packed;
  const auto scales_before = f.main_scales;
  const auto selected_before = f.selected;
  attn::ratio1_reuse_attention(f.input_span(), position, f.history(),
                               f.selection(), f.params(), f.workspace_full(),
                               f.hidden_full(), f.current_full());

  require(f.input == input_before && f.swa == swa_before &&
              f.main_packed == main_before &&
              f.main_scales == scales_before &&
              f.selected == selected_before,
          "public entry changed read-only material");
  const auto hidden =
      std::span<const std::uint16_t>(f.hidden_out).first(f.shape.dim);
  const auto current =
      std::span<const std::uint16_t>(f.current_kv_out).first(f.shape.head_dim);
  require(all_zero_magnitude(hidden) && all_zero_magnitude(current),
          "zero-parameter public entry did not produce zero outputs");
  require(std::all_of(current.begin(), current.end(), finite_bf16),
          "public entry returned a nonfinite current KV row");
  require(ratio1_reuse_test::Fixture::tail_is(
              f.hidden_out, f.shape.dim, ratio1_reuse_test::kFill16) &&
              ratio1_reuse_test::Fixture::tail_is(
                  f.current_kv_out, f.shape.head_dim,
                  ratio1_reuse_test::kFill16),
          "public entry changed an output tail");
  require(f.tails_intact(), "public entry changed a workspace/observation tail");
}

}  // namespace

int main() {
  try {
    static_assert(attn::kRatio1ReuseAttentionDim == 5120);
    static_assert(attn::kRatio1ReuseAttentionQRank == 1280);
    static_assert(attn::kRatio1ReuseAttentionHeads == 64);
    static_assert(attn::kRatio1ReuseAttentionHeadDim == 512);
    static_assert(attn::kRatio1ReuseAttentionGroups == 8);
    static_assert(attn::kRatio1ReuseAttentionORank == 1024);
    static_assert(attn::kRatio1ReuseAttentionWindow == 128);
    static_assert(attn::kRatio1ReuseAttentionTopk == 512);
    adapter_contract();
    for (const std::uint32_t position : {0u, 1u}) public_smoke(position);
    std::cout << "P0060 public ratio-1 Reuse smoke consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P0060 public ratio-1 Reuse consumer: " << error.what()
              << '\n';
    return 1;
  }
}
