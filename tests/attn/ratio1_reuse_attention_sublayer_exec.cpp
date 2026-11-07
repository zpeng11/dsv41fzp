// P0066 bounded numeric executor. Decimal length-prefixed encoded vectors follow
// six shape dimensions and the absolute position; output vectors retain raw bits.
#include "ratio1_reuse_attention_sublayer_detail.h"
#include "ratio1_reuse_attention_sublayer_production_fixture.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace ratio1_reuse_sublayer_test;
namespace detail = df::attn::detail;

template <class T>
void input(std::vector<T>& values, std::size_t expected) {
  std::size_t count = 0;
  if (!(std::cin >> count) || count != expected)
    throw std::runtime_error("payload count");
  values.resize(count);
  for (auto& value : values) {
    std::uint64_t number;
    if (!(std::cin >> number) || number > static_cast<std::uint64_t>(std::numeric_limits<T>::max()))
      throw std::runtime_error("payload encoding");
    value = static_cast<T>(number);
  }
}

template <class T, std::size_t Extent>
void output(std::span<T, Extent> values) {
  std::cout << values.size();
  for (auto value : values) std::cout << ' ' << static_cast<std::uint64_t>(value);
  std::cout << '\n';
}
}  // namespace

int main() {
  try {
    std::string marker;
    Shape shape;
    std::uint32_t position;
    unsigned observed;
    if (!(std::cin >> marker >> shape.dim >> shape.q_rank >> shape.heads >>
          shape.head_dim >> shape.groups >> shape.o_rank >> position >> observed) ||
        marker != "p0066-v1" || observed > 1 || position > 512 ||
        shape.dim != 32 || shape.q_rank != 32 || shape.o_rank != 32 ||
        (shape.heads != 1 && shape.heads != 2) || shape.groups != shape.heads ||
        (shape.head_dim != 64 && shape.head_dim != 96))
      throw std::runtime_error("request metadata");
    Fixture f(shape, position);
    const auto load = [](auto& values) { input(values, values.size()); };
    load(f.residual); load(f.incoming); load(f.fn); load(f.scale);
    load(f.bias); load(f.norm);
    std::vector<std::uint16_t> window;
    input(window, f.base.old_rows() * shape.head_dim);
    std::copy(window.begin(), window.end(), f.base.swa.begin());
    input(f.base.base.main_packed, f.base.rows * shape.head_dim / 2);
    input(f.base.base.main_scales, f.base.rows * shape.head_dim / 16);
    std::vector<std::int32_t> selected;
    input(selected, f.base.selected_rows);
    std::copy(selected.begin(), selected.end(), f.base.base.selected.begin());
    auto& p = f.base.base.base;
    load(p.wq_a_codes); load(p.wq_a_scales); load(p.q_norm_weight);
    load(p.wq_b_codes); load(p.wq_b_scales); load(p.wkv_codes);
    load(p.wkv_scales); load(p.kv_norm_weight); load(p.wo_a_weight);
    load(p.wo_b_codes); load(p.wo_b_scales); load(p.sink);
    std::string excess;
    if (std::cin >> excess) throw std::runtime_error("trailing payload");
    auto trace = f.trace<detail::Ratio1ReuseAttentionSublayerTrace>();
    const auto result = detail::evaluate_ratio1_reuse_attention_sublayer_step(
        f.residual, f.incoming, position, f.base.state, f.base.shared(),
        f.base.selection(), f.params(), f.workspace(), f.out(),
        observed ? &trace : nullptr,
        f.base.shape_value<detail::Ratio1ReuseAttentionShape>());
    std::cout << "p0066-v1 ok " << f.base.state.next_position << '\n';
    output(f.base.window_span().first(f.base.window_used() * shape.head_dim));
    output(std::span(f.output).first(f.length));
    output(std::span(result.next_pre_bits));
    output(result.current_kv_bf16);
    if (observed) {
      output(std::span(f.trace_collapsed).first(f.d));
      output(std::span(f.trace_normalized).first(f.d));
      output(std::span(f.trace_hidden).first(f.d));
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
