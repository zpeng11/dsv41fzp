// P0066 focused production preflight, late-failure and state-commit probes.
#include "ratio1_reuse_attention_sublayer_detail.h"
#include "ratio1_reuse_attention_sublayer_production_fixture.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <new>
#include <pthread.h>
#include <stdexcept>
#include <string_view>
#include <xmmintrin.h>

namespace {
using namespace ratio1_reuse_sublayer_test;
namespace detail = df::attn::detail;
std::atomic<bool> count_allocations{false};
std::atomic<std::size_t> allocation_count{0};

void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

auto run(Fixture& f, unsigned budget = 12288) {
  auto trace = f.trace<detail::Ratio1ReuseAttentionSublayerTrace>();
  return detail::trace_ratio1_reuse_attention_sublayer_step(
      f.residual, f.incoming, f.base.p, f.base.state, f.base.shared(),
      f.base.selection(), f.params(), f.workspace(), f.out(), trace,
      f.base.shape_value<detail::Ratio1ReuseAttentionShape>(), budget);
}

void success() {
  for (std::uint32_t position : {0u, 3u, 127u, 128u}) {
    Fixture f(Shape{}, position);
    const auto source = f.base.swa;
    const auto old = f.base.old_rows();
    const auto result = run(f);
    require(f.base.state.next_position == position + 1, "position not committed");
    require(result.current_kv_bf16.data() == f.base.current_full().data(), "bad borrow");
    const std::size_t L = f.base.shape.head_dim;
    const std::size_t count = std::min<std::size_t>(position + 1, 127);
    require(std::equal(result.current_kv_bf16.begin(), result.current_kv_bf16.end(),
                       f.base.swa.begin() + (count - 1) * L), "wrong current row");
    if (old == 127)
      require(std::equal(source.begin() + L, source.begin() + old * L,
                         f.base.swa.begin()), "wrong window roll");
    require(std::all_of(f.output.begin() + f.length, f.output.end(),
                        [](auto v) { return v == kFill; }), "output tail changed");
  }
}

void rejection() {
  Fixture f;
  const auto before = f.base.swa;
  const auto output = f.output;
  auto params = f.params();
  params.norm_weight = params.norm_weight.first(f.d - 1);
  try {
    (void)detail::evaluate_ratio1_reuse_attention_sublayer_step(
        f.residual, f.incoming, f.base.p, f.base.state, f.base.shared(),
        f.base.selection(), params, f.workspace(), f.out(), nullptr,
        f.base.shape_value<detail::Ratio1ReuseAttentionShape>());
    throw std::runtime_error("invalid metadata accepted");
  } catch (const std::invalid_argument&) {}
  require(before == f.base.swa && output == f.output, "rejection published");
  auto out = f.out();
  out.residual_bf16 = f.residual;
  try {
    (void)detail::evaluate_ratio1_reuse_attention_sublayer_step(
        f.residual, f.incoming, f.base.p, f.base.state, f.base.shared(),
        f.base.selection(), f.params(), f.workspace(), out, nullptr,
        f.base.shape_value<detail::Ratio1ReuseAttentionShape>());
    throw std::runtime_error("alias accepted");
  } catch (const std::invalid_argument&) {}
  for (unsigned role = 0; role < 11; ++role) {
    auto work = f.workspace();
    auto buffers = f.out();
    auto trace = f.trace<detail::Ratio1ReuseAttentionSublayerTrace>();
    switch (role) {
      case 0: work.pre.collapsed_bits = {}; break;
      case 1: work.norm.normalized_bits = {}; break;
      case 2: work.norm.weighted_bits = {}; break;
      case 3: work.post.expanded_bits = {}; break;
      case 4: work.post.mixed_bits = {}; break;
      case 5: work.post.merged_bits = {}; break;
      case 6: work.collapsed_bf16 = {}; break;
      case 7: work.normalized_bf16 = {}; break;
      case 8: buffers.residual_bf16 = {}; break;
      case 9: buffers.current_kv_bf16 = {}; break;
      default: trace.attention_hidden_bf16 = {}; break;
    }
    try {
      (void)detail::evaluate_ratio1_reuse_attention_sublayer_step(
          f.residual, f.incoming, f.base.p, f.base.state, f.base.shared(),
          f.base.selection(), f.params(), work, buffers, &trace,
          f.base.shape_value<detail::Ratio1ReuseAttentionShape>());
      throw std::runtime_error("short capacity accepted");
    } catch (const std::invalid_argument&) {}
    require(before == f.base.swa && output == f.output, "capacity published");
  }
}

void late_failure() {
  Fixture f;
  const auto before = f.base.swa;
  const auto output = f.output;
  const auto current = f.base.base.current_kv_out;
  const auto progress = f.base.state.next_position;
  auto& weights = f.base.base.base.wo_b_codes;
  auto& scales = f.base.base.base.wo_b_scales;
  const auto saved_weights = weights;
  const auto saved_scales = scales;
  std::fill(weights.begin(), weights.end(), std::uint8_t{0x7E});
  std::fill(scales.begin(), scales.end(), std::uint8_t{0xFE});
  bool failed = false;
  try { (void)run(f); }
  catch (const std::invalid_argument&) { failed = true; }
  catch (const std::overflow_error&) { failed = true; }
  require(failed, "late overflow did not fail");
  require(before == f.base.swa && output == f.output &&
          current == f.base.base.current_kv_out && progress == f.base.state.next_position,
          "late failure published");
  weights = saved_weights;
  scales = saved_scales;
  (void)run(f);
}

void resources() {
  Fixture f;
  allocation_count = 0;
  count_allocations = true;
  try { (void)run(f); }
  catch (...) { count_allocations = false; throw; }
  count_allocations = false;
  require(allocation_count == 0, "successful sublayer allocated");
  count_allocations = true;
  void* (*volatile allocate)(std::size_t) = &::operator new;
  void* control = allocate(32);
  ::operator delete(control);
  count_allocations = false;
  require(allocation_count != 0, "allocation guard did not detect control");
  struct Probe { Fixture* f; std::exception_ptr error; } probe{&f, {}};
  f.base.state.next_position = f.base.p;
  pthread_attr_t attributes;
  require(pthread_attr_init(&attributes) == 0, "thread attributes");
  require(pthread_attr_setstacksize(&attributes, 256 * 1024) == 0, "stack size");
  pthread_t thread;
  const auto entry = +[](void* value) -> void* {
    auto& item = *static_cast<Probe*>(value);
    try { (void)run(*item.f); } catch (...) { item.error = std::current_exception(); }
    return nullptr;
  };
  const int result = pthread_create(&thread, &attributes, entry, &probe);
  pthread_attr_destroy(&attributes);
  require(result == 0 && pthread_join(thread, nullptr) == 0, "bounded stack thread");
  if (probe.error) std::rethrow_exception(probe.error);
}

void certification() {
  Fixture f;
  const auto before = f.base.swa;
  const auto output = f.output;
  bool failed = false;
  try { (void)run(f, 1); }
  catch (const std::runtime_error&) { failed = true; }
  require(failed, "reduced certification did not fail");
  require(before == f.base.swa && output == f.output &&
          f.base.state.next_position == f.base.p, "exhaustion published");
  (void)run(f);
}
}  // namespace

void* operator new(std::size_t size) {
  if (count_allocations) ++allocation_count;
  if (void* memory = std::malloc(size ? size : 1)) return memory;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
[[gnu::noinline]] void release(void* memory) noexcept { std::free(memory); }
void operator delete(void* memory) noexcept { release(memory); }
void operator delete[](void* memory) noexcept { release(memory); }
void operator delete(void* memory, std::size_t) noexcept { release(memory); }
void operator delete[](void* memory, std::size_t) noexcept { release(memory); }

int main(int argc, char** argv) {
  if (argc != 3 || std::string_view(argv[1]) != "--suite") return 2;
  const std::string_view suite = argv[2];
  try {
    if (suite == "contract") { success(); rejection(); late_failure(); }
    else if (suite == "resources") resources();
    else if (suite == "certification") certification();
    else if (suite == "environment") {
      const auto original = _mm_getcsr();
      for (unsigned mode : {0u, 0x2000u, 0x4000u, 0x6000u, 0x8000u, 0x40u,
                            0x8040u, 0x2020u}) {
        const auto configured = (original & ~0xE07Fu) | mode | 0x1F80u;
        _mm_setcsr(configured);
        success(); rejection(); late_failure(); certification();
        require(_mm_getcsr() == configured, "MXCSR changed");
      }
      _mm_setcsr(original);
    } else return 2;
    std::cout << "P0066 Reuse sublayer " << suite << " passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
