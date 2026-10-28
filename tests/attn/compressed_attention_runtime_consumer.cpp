// P0053 public-header full-model runtime consumer. Two real consecutive steps
// (the canonical empty p=0 save followed by the first completion at p=1) use
// the complete model shape, zero/shared weight payloads and the accepted runtime
// fixture only; no private header, trace buffer or mock.

#include "df/attn/compressed_attention_runtime.h"
#include "compressed_attention_runtime_fixture.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
using runtime_test::Fixture;
using runtime_test::Shape;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

template <class Call>
void without_allocations(Call call) {
  g_allocations.store(0, std::memory_order_relaxed);
  g_count_allocations.store(true, std::memory_order_relaxed);
  try {
    call();
  } catch (...) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    throw;
  }
  g_count_allocations.store(false, std::memory_order_relaxed);
  require(g_allocations.load(std::memory_order_relaxed) == 0,
          "successful public runtime step allocated storage");
}

void allocation_positive_controls() {
  bool ordinary = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t) = &::operator new;
      void (*volatile release)(void*) noexcept = &::operator delete;
      void* pointer = allocate(32);
      release(pointer);
    });
  } catch (const std::runtime_error&) {
    ordinary = true;
  }
  require(ordinary, "ordinary allocation positive control failed");

  bool array = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t) = &::operator new[];
      void (*volatile release)(void*) noexcept = &::operator delete[];
      void* pointer = allocate(32);
      release(pointer);
    });
  } catch (const std::runtime_error&) {
    array = true;
  }
  require(array, "array allocation positive control failed");

  bool aligned = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t, std::align_val_t) =
          static_cast<void* (*)(std::size_t, std::align_val_t)>(&::operator new);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(&::operator delete);
      void* pointer = allocate(64, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned = true;
  }
  require(aligned, "aligned allocation positive control failed");

  bool aligned_array = false;
  try {
    without_allocations([] {
      void* (*volatile allocate)(std::size_t, std::align_val_t) =
          static_cast<void* (*)(std::size_t, std::align_val_t)>(&::operator new[]);
      void (*volatile release)(void*, std::align_val_t) noexcept =
          static_cast<void (*)(void*, std::align_val_t) noexcept>(&::operator delete[]);
      void* pointer = allocate(96, std::align_val_t{64});
      release(pointer, std::align_val_t{64});
    });
  } catch (const std::runtime_error&) {
    aligned_array = true;
  }
  require(aligned_array, "aligned array allocation positive control failed");
}

bool finite_bf16(std::uint16_t bits) {
  return (bits & 0x7F80u) != 0x7F80u;
}

bool all_fill16(const std::vector<std::uint16_t>& values) {
  return std::all_of(values.begin(), values.end(), [](std::uint16_t value) {
    return value == runtime_test::kFill16;
  });
}

bool all_fill8(const std::vector<std::uint8_t>& values) {
  return std::all_of(values.begin(), values.end(), [](std::uint8_t value) {
    return value == runtime_test::kFill8;
  });
}

bool any_not_fill16(std::span<const std::uint16_t> values) {
  return std::any_of(values.begin(), values.end(), [](std::uint16_t value) {
    return value != runtime_test::kFill16;
  });
}

bool any_not_fill8(std::span<const std::uint8_t> values) {
  return std::any_of(values.begin(), values.end(), [](std::uint8_t value) {
    return value != runtime_test::kFill8;
  });
}

// Zero every weight through the accepted fixtures while keeping the compressor
// projections shared. The allocation guarantee below applies to the runtime
// call, not to fixture construction or this preparation.
void make_zero_shared_weights(Fixture& f) {
  f.attention.make_public_probe();
  f.compressor_work.set_shared_zero_weights();
  std::fill(f.compressed_kv_work.wk.begin(), f.compressed_kv_work.wk.end(),
            std::uint16_t{0});
  std::fill(f.compressed_kv_work.norm.begin(), f.compressed_kv_work.norm.end(),
            std::uint16_t{0});
}

void check_appended_row(const std::vector<std::uint16_t>& after,
                        std::size_t row, std::span<const std::uint16_t> current,
                        std::size_t head_dim) {
  require(after.size() >= (row + 1) * head_dim,
          "runtime window capacity does not cover the appended row");
  const auto newest = std::span<const std::uint16_t>(after)
                          .subspan(row * head_dim, head_dim);
  require(std::equal(newest.begin(), newest.end(), current.begin()),
          "runtime window did not append this step's current KV");
}

void check_window_prefix(const std::vector<std::uint16_t>& before,
                         std::size_t before_rows,
                         const std::vector<std::uint16_t>& after,
                         std::size_t after_rows,
                         std::span<const std::uint16_t> current,
                         std::size_t head_dim) {
  require(after_rows == before_rows + 1,
          "runtime window did not append exactly one row");
  for (std::size_t row = 0; row < before_rows; ++row) {
    const auto old = std::span<const std::uint16_t>(before)
                         .subspan(row * head_dim, head_dim);
    const auto kept = std::span<const std::uint16_t>(after)
                          .subspan(row * head_dim, head_dim);
    require(std::equal(old.begin(), old.end(), kept.begin()),
            "runtime window changed or reordered an existing row");
  }
  check_appended_row(after, before_rows, current, head_dim);
}

template <class FixtureType>
void public_tails_intact(const FixtureType& f) {
  require(f.state_tail_intact() &&
              FixtureType::tail_is(f.pending_kv, f.shape.head_dim, 0u) &&
              FixtureType::tail_is(f.pending_score, f.shape.head_dim, 0u) &&
              FixtureType::tail_is(f.next_pending_kv, f.shape.head_dim,
                                   runtime_test::kFill32) &&
              FixtureType::tail_is(f.next_pending_score, f.shape.head_dim,
                                   runtime_test::kFill32) &&
              FixtureType::tail_is(f.latent, f.shape.head_dim,
                                   runtime_test::kFill16) &&
              FixtureType::tail_is(f.new_main_packed, f.shape.head_dim / 2,
                                   runtime_test::kFill8) &&
              FixtureType::tail_is(f.new_main_scales, f.shape.head_dim / 16,
                                   runtime_test::kFill8) &&
              FixtureType::tail_is(f.new_index_packed,
                                   f.shape.index_head_dim / 2,
                                   runtime_test::kFill8) &&
              FixtureType::tail_is(f.new_index_scales,
                                   f.shape.index_head_dim / 32,
                                   runtime_test::kFill8) &&
              FixtureType::tail_is(f.work_hidden, f.shape.dim,
                                   runtime_test::kFill16) &&
              FixtureType::tail_is(f.work_current, f.shape.head_dim,
                                   runtime_test::kFill16) &&
              FixtureType::tail_is(f.hidden_out, f.shape.dim,
                                   runtime_test::kFill16) &&
              FixtureType::tail_is(f.current_kv_out, f.shape.head_dim,
                                   runtime_test::kFill16) &&
              FixtureType::tail_is(f.t_latent, f.shape.head_dim,
                                   runtime_test::kFill16) &&
              FixtureType::tail_is(f.t_selected, f.selected_rows,
                                   runtime_test::kFillI32),
          "public runtime step changed a state, work or output tail");
}

void public_full_model_two_steps() {
  const Shape full{attn::kCompressedAttentionDim,
                   attn::kCompressedAttentionQRank,
                   attn::kCompressedAttentionHeads,
                   attn::kCompressedAttentionHeadDim,
                   attn::kCompressedAttentionGroups,
                   attn::kCompressedAttentionORank,
                   attn::kCompressedAttentionIndexHeads,
                   attn::kCompressedAttentionIndexHeadDim};
  // One capacity row covers the p=0 -> 1 -> 2 progression; the fixture's
  // p=1 attention workspace is also sufficient for the empty p=0 step.
  Fixture f(full, 1, 1);
  make_zero_shared_weights(f);
  f.state.next_position = 0;
  std::fill(f.pending_kv.begin(), f.pending_kv.end(), std::uint32_t{0});
  std::fill(f.pending_score.begin(), f.pending_score.end(), std::uint32_t{0});
  f.reset_destinations();

  const std::size_t head_dim = f.shape.head_dim;
  const std::size_t index_dim = f.shape.index_head_dim;
  const std::size_t main_stride = head_dim / 2;
  const std::size_t main_scale_stride = head_dim / 16;
  const std::size_t index_stride = index_dim / 2;
  const std::size_t index_scale_stride = index_dim / 32;

  const std::vector<std::uint16_t> input_before = f.input;
  const std::vector<std::uint8_t> main_empty = f.main_packed;
  const std::vector<std::uint8_t> main_scale_empty = f.main_scales;
  const std::vector<std::uint8_t> index_empty = f.index_packed;
  const std::vector<std::uint8_t> index_scale_empty = f.index_scales;

  const unsigned saved = _mm_getcsr();
  const unsigned setting =
      (saved & ~0xE07Fu) | 0x1F80u | 0x6000u | 0x8040u | 0x1Fu;
  _mm_setcsr(setting);
  try {
    without_allocations([&] {
      attn::compressed_attention_step(f.input_span(), 0, f.state, f.params(),
                                      f.workspace(), f.hidden_prefix(),
                                      f.current_prefix());
      require(_mm_getcsr() == setting,
              "public runtime step changed MXCSR");
    });
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }

  require(f.state.next_position == 1,
          "empty step did not advance the runtime position");
  require(f.state.pending_kv_bits.data() == f.pending_kv.data() &&
              f.state.pending_kv_bits.size() == head_dim &&
              f.state.pending_score_bits.data() == f.pending_score.data() &&
              f.state.pending_score_bits.size() == head_dim &&
              f.state.compressed.main_packed.data() == f.main_packed.data() &&
              f.state.compressed.main_scales.data() == f.main_scales.data() &&
              f.state.compressed.index_packed.data() == f.index_packed.data() &&
              f.state.compressed.index_scales.data() == f.index_scales.data() &&
              f.state.swa_bf16.data() == f.swa.data(),
          "runtime step rebound a state descriptor");
  require(std::all_of(f.state.pending_kv_bits.begin(),
                      f.state.pending_kv_bits.end(),
                      [](std::uint32_t value) { return value == 0; }) &&
              std::all_of(f.state.pending_score_bits.begin(),
                          f.state.pending_score_bits.end(),
                          [](std::uint32_t value) { return value == 0; }),
          "empty zero-weight step did not save zero pending rows");
  require(f.main_packed == main_empty && f.main_scales == main_scale_empty &&
              f.index_packed == index_empty &&
              f.index_scales == index_scale_empty,
          "empty step wrote a compressed row");
  require(all_fill16(f.latent) && all_fill8(f.new_main_packed) &&
              all_fill8(f.new_main_scales) &&
              all_fill8(f.new_index_packed) &&
              all_fill8(f.new_index_scales),
          "empty step wrote the unused latent or new-row staging ranges");
  check_appended_row(f.swa, 0, f.work_current, head_dim);
  require(any_not_fill16(f.hidden_prefix()) &&
              any_not_fill16(f.current_prefix()),
          "empty step did not write both formal outputs");
  require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(),
                      finite_bf16),
          "empty step returned a nonfinite current KV row");
  public_tails_intact(f);
  require(Fixture::tail_is(f.swa, head_dim, runtime_test::kFill16),
          "empty step wrote the unused second local row or its pad");
  require(f.input == input_before,
          "empty step changed the read-only input");

  const std::vector<std::uint16_t> swa_after_empty = f.swa;
  f.reset_destinations();

  try {
    without_allocations([&] {
      attn::compressed_attention_step(f.input_span(), f.state.next_position,
                                      f.state, f.params(), f.workspace(),
                                      f.hidden_prefix(), f.current_prefix());
      require(_mm_getcsr() == setting,
              "public completing runtime step changed MXCSR");
    });
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);

  require(f.state.next_position == 2,
          "completing step did not advance the runtime position");
  require(any_not_fill8(
              std::span<const std::uint8_t>(f.main_packed)
                  .subspan(0, main_stride)) &&
              any_not_fill8(
                  std::span<const std::uint8_t>(f.main_scales)
                      .subspan(0, main_scale_stride)) &&
              any_not_fill8(
                  std::span<const std::uint8_t>(f.index_packed)
                      .subspan(0, index_stride)) &&
              any_not_fill8(
                  std::span<const std::uint8_t>(f.index_scales)
                      .subspan(0, index_scale_stride)),
          "completing step did not commit the first compressed row");
  require(std::all_of(f.state.pending_kv_bits.begin(),
                      f.state.pending_kv_bits.end(),
                      [](std::uint32_t value) { return value == 0; }) &&
              std::all_of(f.state.pending_score_bits.begin(),
                          f.state.pending_score_bits.end(),
                          [](std::uint32_t value) { return value == 0; }),
          "completing zero-weight step did not save zero pending rows");
  check_window_prefix(swa_after_empty, 1, f.swa, 2, f.work_current, head_dim);
  require(any_not_fill16(f.hidden_prefix()) &&
              any_not_fill16(f.current_prefix()),
          "completing step did not write both formal outputs");
  require(std::all_of(f.current_prefix().begin(), f.current_prefix().end(),
                      finite_bf16),
          "completing step returned a nonfinite current KV row");
  require(f.tails_intact(),
          "completing step changed a component, state, work or output tail");
  require(f.input == input_before,
          "completing step changed the read-only input");
  require(f.shape.dim == attn::kCompressedAttentionDim &&
              head_dim == attn::kCompressedAttentionHeadDim,
          "the public consumer used a non-default shape");
}

}  // namespace

namespace {
[[gnu::noinline]] void free_storage(void* pointer) noexcept {
  std::free(pointer);
}
}  // namespace

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { free_storage(pointer); }
void operator delete[](void* pointer) noexcept { free_storage(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { free_storage(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { free_storage(pointer); }
void* operator new(std::size_t size, std::align_val_t alignment) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  void* pointer = nullptr;
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment),
                       size == 0 ? 1 : size) == 0)
    return pointer;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
  return ::operator new(size, alignment);
}
void operator delete(void* pointer, std::align_val_t) noexcept {
  free_storage(pointer);
}
void operator delete[](void* pointer, std::align_val_t) noexcept {
  free_storage(pointer);
}
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept {
  free_storage(pointer);
}
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept {
  free_storage(pointer);
}

int main() {
  try {
    static_assert(attn::kCompressedAttentionDim == 5120);
    static_assert(attn::kCompressedAttentionQRank == 1280);
    static_assert(attn::kCompressedAttentionHeads == 64);
    static_assert(attn::kCompressedAttentionHeadDim == 512);
    static_assert(attn::kCompressedAttentionGroups == 8);
    static_assert(attn::kCompressedAttentionORank == 1024);
    static_assert(attn::kCompressedAttentionIndexHeads == 32);
    static_assert(attn::kCompressedAttentionIndexHeadDim == 128);
    allocation_positive_controls();
    public_full_model_two_steps();
    std::cout << "P0053 public full-model compressed attention runtime consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    std::cerr << "P0053 public compressed attention runtime consumer: "
              << error.what() << '\n';
    return 1;
  }
}
