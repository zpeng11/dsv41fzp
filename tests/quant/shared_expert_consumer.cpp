// P0030 public-header consumer for the single-token FP8 shared expert.
#include "df/quant/shared_expert.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

std::atomic<std::size_t> g_allocation_count{0};
std::atomic<bool> g_count_allocations{false};

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

template <class Call>
void rejects(Call call) {
  bool rejected = false;
  try {
    call();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected, "expected std::invalid_argument");
}

template <class Call>
void without_allocations(Call call) {
  g_allocation_count.store(0, std::memory_order_relaxed);
  g_count_allocations.store(true, std::memory_order_relaxed);
  try {
    call();
  } catch (...) {
    g_count_allocations.store(false, std::memory_order_relaxed);
    throw;
  }
  g_count_allocations.store(false, std::memory_order_relaxed);
  require(g_allocation_count.load(std::memory_order_relaxed) == 0,
          "successful shared expert allocated storage");
}

template <std::size_t D = 32, std::size_t H = 32>
struct Fixture {
  std::array<std::uint16_t, D> input{};
  std::array<std::uint8_t, H * D> w1{};
  std::array<std::uint8_t, D * H> w2{};
  std::array<std::uint8_t, H * D> w3{};
  std::array<std::uint8_t, (H / 32) * (D / 32)> s1{};
  std::array<std::uint8_t, (D / 32) * (H / 32)> s2{};
  std::array<std::uint8_t, (H / 32) * (D / 32)> s3{};
  std::array<std::uint8_t, D + 3> input_codes{};
  std::array<std::uint8_t, D / 32 + 2> input_scales{};
  std::array<std::uint16_t, H + 2> gate{};
  std::array<std::uint16_t, H + 2> up{};
  std::array<std::uint16_t, H + 2> hidden{};
  std::array<std::uint8_t, H + 3> hidden_codes{};
  std::array<std::uint8_t, H / 32 + 2> hidden_scales{};
  std::array<std::uint16_t, D + 2> out{};

  Fixture() {
    input.fill(0x3F80u);
    s1.fill(127);
    s2.fill(127);
    s3.fill(127);
    for (std::size_t row = 0; row < H; ++row) {
      w1[row * D] = 0x38u;
      w3[row * D] = 0x40u;
    }
    for (std::size_t row = 0; row < D; ++row) w2[row * H] = 0x38u;
    fill_destinations();
  }

  void fill_destinations() {
    input_codes.fill(0xA5u);
    input_scales.fill(0xA5u);
    gate.fill(0xA5A5u);
    up.fill(0xA5A5u);
    hidden.fill(0xA5A5u);
    hidden_codes.fill(0xA5u);
    hidden_scales.fill(0xA5u);
    out.fill(0xA5A5u);
  }

  df::quant::SharedExpertMatrix matrix1() const { return {H, D, w1, s1}; }
  df::quant::SharedExpertMatrix matrix2() const { return {D, H, w2, s2}; }
  df::quant::SharedExpertMatrix matrix3() const { return {H, D, w3, s3}; }
  df::quant::SharedExpertWorkspace workspace() {
    return {input_codes, input_scales, gate, up, hidden, hidden_codes, hidden_scales};
  }
  void run() {
    df::quant::shared_expert(input, matrix1(), matrix2(), matrix3(), workspace(), out);
  }

  bool same_storage(const Fixture& other) const {
    return input == other.input && w1 == other.w1 && w2 == other.w2 && w3 == other.w3 &&
           s1 == other.s1 && s2 == other.s2 && s3 == other.s3 &&
           input_codes == other.input_codes && input_scales == other.input_scales &&
           gate == other.gate && up == other.up && hidden == other.hidden &&
           hidden_codes == other.hidden_codes && hidden_scales == other.hidden_scales &&
           out == other.out;
  }

  void require_tails() const {
    const auto tail_is = [](const auto& values, std::size_t prefix, auto fill) {
      return std::all_of(values.begin() + prefix, values.end(),
                         [=](auto value) { return value == fill; });
    };
    require(tail_is(input_codes, D, 0xA5u) && tail_is(input_scales, D / 32, 0xA5u) &&
                tail_is(gate, H, 0xA5A5u) && tail_is(up, H, 0xA5A5u) &&
                tail_is(hidden, H, 0xA5A5u) && tail_is(hidden_codes, H, 0xA5u) &&
                tail_is(hidden_scales, H / 32, 0xA5u) && tail_is(out, D, 0xA5A5u),
            "shared expert changed a destination tail");
  }
};

void ordinary_call() {
  Fixture f;
  const auto before = f;
  without_allocations([&] { f.run(); });
  require(std::all_of(f.out.begin(), f.out.begin() + 32,
                      [](auto value) { return value == 0x3FC0u; }),
          "shared expert output mismatch");
  require(std::all_of(f.gate.begin(), f.gate.begin() + 32,
                      [](auto value) { return value == 0x3F80u; }) &&
              std::all_of(f.up.begin(), f.up.begin() + 32,
                          [](auto value) { return value == 0x4000u; }) &&
              std::all_of(f.hidden.begin(), f.hidden.begin() + 32,
                          [](auto value) { return value == 0x3FBBu; }),
          "shared expert BF16 boundaries mismatch");
  require(std::all_of(f.input_codes.begin(), f.input_codes.begin() + 32,
                      [](auto value) { return value == 0x78u; }) &&
              f.input_scales[0] == 119 && f.hidden_scales[0] == 119 &&
              std::all_of(f.hidden_codes.begin(), f.hidden_codes.begin() + 32,
                          [](auto value) { return value == 0x7Cu; }),
          "shared expert quantization boundaries mismatch");
  f.require_tails();
  require(f.input == before.input && f.w1 == before.w1 && f.w2 == before.w2 &&
              f.w3 == before.w3 && f.s1 == before.s1 && f.s2 == before.s2 && f.s3 == before.s3,
          "shared expert changed read-only storage");
}

void rectangular_row_scales() {
  Fixture<64, 96> f;
  f.s3[2] = 128;
  f.s2[4] = 128;
  for (std::size_t row = 0; row < 64; ++row) {
    f.w2[row * 96] = 0;
    f.w2[row * 96 + 32] = 0x38u;
  }
  without_allocations([&] { f.run(); });
  for (std::size_t row = 0; row < 96; ++row) {
    const bool middle = row >= 32 && row < 64;
    require(f.gate[row] == 0x3F80u && f.up[row] == (middle ? 0x4080u : 0x4000u) &&
                f.hidden[row] == (middle ? 0x403Bu : 0x3FBBu) && f.hidden_codes[row] == 0x7Cu,
            "shared expert row32 scale mapping mismatch");
  }
  require(f.hidden_scales[0] == 119 && f.hidden_scales[1] == 120 &&
              f.hidden_scales[2] == 119,
          "rectangular hidden quantization mismatch");
  for (std::size_t row = 0; row < 64; ++row)
    require(f.out[row] == (row < 32 ? 0x4040u : 0x40C0u),
            "rectangular W2 scale mapping mismatch");
  f.require_tails();
}

void parameter_rejections() {
  Fixture f;
  const auto check = [&](auto call) {
    const auto before = f;
    rejects(call);
    require(f.same_storage(before), "parameter rejection changed storage");
  };
  check([&] {
    auto bad = f.matrix1();
    bad.n = 0;
    df::quant::shared_expert(f.input, bad, f.matrix2(), f.matrix3(), f.workspace(), f.out);
  });
  check([&] {
    auto bad = f.matrix2();
    bad.k = 64;
    df::quant::shared_expert(f.input, f.matrix1(), bad, f.matrix3(), f.workspace(), f.out);
  });
  check([&] {
    auto bad = f.matrix3();
    bad.w_codes = bad.w_codes.first(bad.w_codes.size() - 1);
    df::quant::shared_expert(f.input, f.matrix1(), f.matrix2(), bad, f.workspace(), f.out);
  });
  check([&] {
    auto bad = f.matrix1();
    bad.scale_b = {};
    df::quant::shared_expert(f.input, bad, f.matrix2(), f.matrix3(), f.workspace(), f.out);
  });
  check([&] {
    auto work = f.workspace();
    work.hidden_codes = work.hidden_codes.first(31);
    df::quant::shared_expert(f.input, f.matrix1(), f.matrix2(), f.matrix3(), work, f.out);
  });
  check([&] {
    df::quant::shared_expert(f.input, f.matrix1(), f.matrix2(), f.matrix3(), f.workspace(),
                             std::span(f.out).first(31));
  });
  f.input.back() = 0x7F80u;
  check([&] { f.run(); });
  f.input.back() = 0x3F80u;
  f.w2.back() = 0x7Fu;
  check([&] { f.run(); });
  f.w2.back() = 0xFFu;
  check([&] { f.run(); });
  f.w2.back() = 0;
  f.s2.back() = 0xFFu;
  check([&] { f.run(); });
}

void storage_boundaries() {
  Fixture f;
  const auto check = [&](df::quant::SharedExpertWorkspace work, std::span<std::uint16_t> out) {
    const auto before = f;
    rejects([&] {
      df::quant::shared_expert(f.input, f.matrix1(), f.matrix2(), f.matrix3(), work, out);
    });
    require(f.same_storage(before), "overlap rejection changed storage");
  };
  auto work = f.workspace();
  work.input_scales = std::span(f.input_codes).subspan(31, 1);
  check(work, f.out);
  {
    std::array<std::uint16_t, 63> shared{};
    shared.fill(0xA5A5u);
    const auto before = shared;
    work = f.workspace();
    work.gate = std::span(shared).first(32);
    work.hidden = std::span(shared).subspan(31, 32);
    check(work, f.out);
    require(shared == before, "overlapping gate/hidden backing changed");
  }
  {
    std::array<std::uint16_t, 64> shared{};
    shared.fill(0xA5A5u);
    const auto before = shared;
    work = f.workspace();
    work.gate = std::span(shared).subspan(32, 32);
    check(work, std::span(shared).first(33));
    require(shared == before, "output-tail/scratch backing changed");
  }
  {
    std::array<std::uint16_t, 66> shared{};
    shared.fill(0xA5A5u);
    work = f.workspace();
    work.gate = std::span(shared).subspan(34, 32);
    df::quant::shared_expert(f.input, f.matrix1(), f.matrix2(), f.matrix3(), work,
                             std::span(shared).first(34));
    require(shared[0] == 0x3FC0u && shared[32] == 0xA5A5u && shared[33] == 0xA5A5u &&
                shared[34] == 0x3F80u,
            "adjacent output/workspace mishandled");
  }
  {
    std::array<std::uint16_t, 64> shared{};
    shared.fill(0xA5A5u);
    std::fill(shared.begin() + 32, shared.end(), 0x3F80u);
    const auto input = std::span(shared).subspan(32, 32);
    df::quant::shared_expert(input, f.matrix1(), f.matrix2(), f.matrix3(), f.workspace(), shared);
    require(std::all_of(shared.begin(), shared.begin() + 32,
                        [](auto value) { return value == 0x3FC0u; }) &&
                std::all_of(input.begin(), input.end(),
                            [](auto value) { return value == 0x3F80u; }),
            "read-only input in unused output tail mishandled");
  }
  f.fill_destinations();
  auto w3 = f.matrix3();
  w3.w_codes = f.w1;
  w3.scale_b = f.s1;
  df::quant::shared_expert(f.input, f.matrix1(), f.matrix2(), w3, f.workspace(), f.out);
  require(std::all_of(f.out.begin(), f.out.begin() + 32,
                      [](auto value) { return value == 0x3F40u; }),
          "shared read-only matrix storage mishandled");
  f.require_tails();
}

}  // namespace

void* operator new(std::size_t size) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocation_count.fetch_add(1, std::memory_order_relaxed);
  if (void* pointer = std::malloc(size == 0 ? 1 : size)) return pointer;
  throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

void* operator new(std::size_t size, std::align_val_t alignment) {
  if (g_count_allocations.load(std::memory_order_relaxed))
    g_allocation_count.fetch_add(1, std::memory_order_relaxed);
  void* pointer = nullptr;
  if (::posix_memalign(&pointer, static_cast<std::size_t>(alignment), size == 0 ? 1 : size) == 0)
    return pointer;
  throw std::bad_alloc();
}

void* operator new[](std::size_t size, std::align_val_t alignment) {
  return ::operator new(size, alignment);
}
void operator delete(void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::align_val_t) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t, std::align_val_t) noexcept { std::free(pointer); }

void allocation_probe() {
  for (bool aligned : {false, true}) {
    bool detected = false;
    try {
      without_allocations([&] {
        if (aligned) {
          void* pointer = ::operator new(1, std::align_val_t{64});
          ::operator delete(pointer, std::align_val_t{64});
        } else {
          void* pointer = ::operator new(1);
          ::operator delete(pointer);
        }
      });
    } catch (const std::runtime_error&) {
      detected = true;
    }
    require(detected && g_allocation_count.load(std::memory_order_relaxed) == 1,
            "allocation probe failed to detect a control allocation");
  }
}

int main() {
  try {
    allocation_probe();
    ordinary_call();
    rectangular_row_scales();
    parameter_rejections();
    storage_boundaries();
    std::cout << "P0030 public shared expert consumer passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "P0030 public shared expert consumer: " << error.what() << '\n';
    return 1;
  }
}
