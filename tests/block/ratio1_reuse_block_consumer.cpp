// P0067 full-model ratio-1 Reuse block public-entry consumer. One real
// model-sized call uses the accepted Reuse material and the shared all-zero FFN
// mapping; it exercises the public entry, full-model capacities, borrowed
// descriptors and the no-allocation success path. It is a wiring/resource
// probe, not a trained-weight or activation claim.

#include "df/block/ratio1_reuse_block.h"
#include "ratio1_block_production_fixture.h"
#include "ratio1_reuse_attention_sublayer_production_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace reuse_fixture = ratio1_reuse_sublayer_test;
namespace full_fixture = ratio1_block_test;

std::atomic<std::size_t> g_allocations{0};
std::atomic<bool> g_count_allocations{false};

void* allocate(std::size_t size, std::size_t alignment = 0) {
  if (alignment == 0) return std::malloc(size == 0 ? 1 : size);
  void* pointer = nullptr;
  if (::posix_memalign(&pointer, alignment, size == 0 ? 1 : size) == 0) {
    return pointer;
  }
  throw std::bad_alloc();
}

}  // namespace

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsized-deallocation"
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed)) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  }
  return allocate(size);
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new(std::size_t size, std::align_val_t alignment) {
  if (g_count_allocations.load(std::memory_order_relaxed)) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  }
  return allocate(size, static_cast<std::size_t>(alignment));
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
  return ::operator new(size, alignment);
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, std::size_t) noexcept {
  std::free(pointer);
}
void operator delete(void* pointer, std::align_val_t) noexcept {
  std::free(pointer);
}
void operator delete[](void* pointer, std::align_val_t) noexcept {
  std::free(pointer);
}

#pragma GCC diagnostic pop

namespace {

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

bool finite_bf16(std::uint16_t value) {
  return (value & 0x7F80u) != 0x7F80u;
}

bool finite_fp32(std::uint32_t value) {
  return (value & 0x7FFFFFFFu) < 0x7F800000u;
}

struct Result {
  block::Ratio1ReuseBlockResult value;
};

Result run_public_probe(reuse_fixture::Fixture& reuse,
                        full_fixture::Fixture& ffn_fixture,
                        std::vector<std::uint16_t>& attention_residual,
                        std::vector<std::uint16_t>& residual_out,
                        std::vector<std::uint16_t>& current_kv_out) {
  const block::Ratio1BlockParams full_params = ffn_fixture.params();
  const block::Ratio1BlockWorkspace full_work =
      ffn_fixture.workspace_full();
  const block::Ratio1ReuseBlockParams params{reuse.params(), full_params.ffn};
  const block::Ratio1ReuseBlockWorkspace work{
      reuse.workspace(), full_work.ffn, attention_residual};
  const block::Ratio1ReuseBlockBuffers out{residual_out, current_kv_out};

  const unsigned saved_csr = _mm_getcsr();
  const unsigned probe_csr = (saved_csr & ~0x6000u) | 0x8040u;
  _mm_setcsr(probe_csr);
  g_allocations.store(0, std::memory_order_relaxed);
  g_count_allocations.store(true, std::memory_order_relaxed);
  block::Ratio1ReuseBlockResult result;
  try {
    result = block::ratio1_reuse_block_step(
        reuse.residual, reuse.incoming, reuse.base.p, reuse.base.state,
        reuse.base.shared(), reuse.base.selection(), params, work, out);
  } catch (...) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    _mm_setcsr(saved_csr);
    throw;
  }
  g_count_allocations.store(false, std::memory_order_relaxed);
  const unsigned final_csr = _mm_getcsr();
  _mm_setcsr(saved_csr);
  require(g_allocations.load(std::memory_order_relaxed) == 0,
          "successful public block allocated storage");
  require(final_csr == probe_csr, "public block changed the caller MXCSR");
  return {result};
}

}  // namespace

int main() {
  try {
    using ReuseShape = ratio1_reuse_test::Shape;
    using FullShape = ratio1_attention_test::Shape;
    constexpr std::size_t kPad = reuse_fixture::kPad;
    const ReuseShape reuse_shape{5120, 1280, 64, 512, 8, 1024};
    const FullShape full_shape{5120, 1280, 64, 512, 8, 1024, 32, 128};
    const std::uint32_t position = 3;

    reuse_fixture::Fixture reuse(reuse_shape, position);
    reuse.base.make_public_probe();
    full_fixture::Fixture ffn_fixture(full_fixture::rt::SharedZeroTag{},
                                      full_shape, {2304, 384}, 0);
    std::vector<std::uint16_t> attention_residual(reuse.length + kPad,
                                                   ratio1_reuse_runtime_test::kFill16);
    std::vector<std::uint16_t> residual_out(reuse.length + kPad,
                                             ratio1_reuse_runtime_test::kFill16);
    std::vector<std::uint16_t> current_kv_out(reuse.base.shape.head_dim + kPad,
                                               ratio1_reuse_runtime_test::kFill16);

    const Result result = run_public_probe(
        reuse, ffn_fixture, attention_residual, residual_out, current_kv_out);

    require(result.value.next_pre_bits.size() == core::kMhcCopies,
            "next-pre length does not match H");
    require(result.value.current_kv_bf16.size() == reuse.base.shape.head_dim,
            "current KV length does not match L");
    require(result.value.current_kv_bf16.data() == current_kv_out.data(),
            "current KV does not borrow the caller output");
    require(reuse.base.state.next_position == position + 1,
            "public block did not advance the Reuse state");
    const std::size_t used =
        std::min<std::size_t>(position + 1,
                              attn::kRatio1ReuseAttentionWindow - 1) *
        reuse.base.shape.head_dim;
    for (std::size_t index = 0; index < used; ++index) {
      require(finite_bf16(reuse.base.state.swa_bf16[index]),
              "committed window is not finite");
    }
    for (std::size_t index = 0; index < reuse.length; ++index) {
      require(finite_bf16(residual_out[index]),
              "final residual is not finite");
    }
    for (std::size_t index = 0; index < reuse.base.shape.head_dim; ++index) {
      require(finite_bf16(result.value.current_kv_bf16[index]),
              "current KV is not finite");
    }
    require(residual_out[reuse.length] == ratio1_reuse_runtime_test::kFill16,
            "block wrote beyond the final residual prefix");
    require(current_kv_out[reuse.base.shape.head_dim] ==
                ratio1_reuse_runtime_test::kFill16,
            "block wrote beyond the current KV prefix");
    for (const std::uint32_t pre : result.value.next_pre_bits) {
      require(finite_fp32(pre), "next pre is not finite");
    }
  } catch (const std::exception& error) {
    std::cerr << "ratio1_reuse_block_consumer: " << error.what() << '\n';
    return 1;
  }
  std::cout << "ratio1_reuse_block_consumer: PASS\n";
  return 0;
}
