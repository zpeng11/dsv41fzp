// P0047 test-only checkpoint executor for the fixed layer.0 -> layer.1 forward.
//
// Request protocol (all paths are absolute and hex-encoded):
//   head op=convert protocol=two-layer-forward-v1 rows=<G*O> cols=<Q/G> test=<0|1>
//   head op=run protocol=two-layer-forward-v1 d=<D> r=<R> a=<A> l=<L> g=<G>
//        o=<O> n=<N> i=<I> c=<C> j=<J> position=<P> trace=1 test=<0|1>
//   file <index> <absolute-path-as-hex>
//   residual <H*D BF16 tokens> / pre <H FP32 tokens>
//   history0 <h*L BF16 tokens> / history1 <h*L BF16 tokens>
//   layer0|layer1 <tensor-key> <dtype> <file> <offset> <length>
//   layer1 shared|expert ... / layer1 engram_* ...
//   row <column> <hash_id> f8_e4m3 ... f8_e8m0 ...   (layer.1 only)
//
// Conversion uses the production FP8 dequantizer and creates its output
// exclusively. Run maps both real layer descriptor sets and the two converted
// wo_a files, then invokes the public two_layer_forward entry and the same-core
// detail trace entry. The trace seams are the actual cross-layer handoff.

#include "../core/ckpt_exec_support.h"
#include "df/block/two_layer_forward.h"
#include "df/quant/dequant.h"
#include "two_layer_forward_ckpt_support.h"
#include "two_layer_forward_detail.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

namespace attn = df::attn;
namespace block = df::block;
namespace core = df::core;
namespace quant = df::quant;
namespace support = df::test::ckpt;
namespace ckpt = df::test::two_layer_ckpt;

constexpr std::string_view kProgram = "two_layer_forward_ckpt_exec";
constexpr std::size_t kBlock = 32;
constexpr std::size_t kH = core::kMhcCopies;
constexpr std::size_t kMix = core::kMhcMixCount;

std::span<const std::uint16_t> aligned_bf16(
    ckpt::IntervalStore& files, const support::Descriptor& descriptor,
    const std::string& what, std::vector<std::uint16_t>& copy) {
  const auto raw = files.bytes(descriptor, what);
  if (raw.size() % 2) support::fail("map", what + ": odd BF16 byte length");
  if (reinterpret_cast<std::uintptr_t>(raw.data()) % alignof(std::uint16_t) == 0)
    return {reinterpret_cast<const std::uint16_t*>(raw.data()), raw.size() / 2};
  copy.resize(raw.size() / 2);
  if (!raw.empty()) std::memcpy(copy.data(), raw.data(), raw.size());
  return copy;
}

std::vector<std::uint32_t> fp32_parameter(
    ckpt::IntervalStore& files, const ckpt::TypedDescriptor& descriptor,
    const std::string& what) {
  const auto raw = files.bytes(descriptor.value, what);
  std::vector<std::uint32_t> output;
  if (descriptor.dtype == "f32") {
    if (raw.size() % 4) support::fail("map", what + ": odd F32 byte length");
    output.resize(raw.size() / 4);
    if (!raw.empty()) std::memcpy(output.data(), raw.data(), raw.size());
  } else if (descriptor.dtype == "bf16") {
    if (raw.size() % 2) support::fail("map", what + ": odd BF16 byte length");
    output.resize(raw.size() / 2);
    for (std::size_t index = 0; index < output.size(); ++index) {
      const std::size_t at = 2 * index;
      const auto value = static_cast<std::uint32_t>(raw[at]) |
                         (static_cast<std::uint32_t>(raw[at + 1]) << 8);
      output[index] = value << 16;
    }
  } else {
    support::fail("map", what + ": unsupported storage dtype");
  }
  return output;
}

std::vector<std::uint32_t> sink_copy(
    ckpt::IntervalStore& files, const support::Descriptor& descriptor) {
  const auto raw = files.copy<std::uint8_t>(descriptor, "sink");
  if (raw.size() % 4 != 0)
    support::fail("map", "sink length is not F32 aligned");
  std::vector<std::uint32_t> output(raw.size() / 4);
  for (std::size_t index = 0; index < output.size(); ++index) {
    const std::size_t at = 4 * index;
    output[index] = static_cast<std::uint32_t>(raw[at]) |
                    (static_cast<std::uint32_t>(raw[at + 1]) << 8) |
                    (static_cast<std::uint32_t>(raw[at + 2]) << 16) |
                    (static_cast<std::uint32_t>(raw[at + 3]) << 24);
  }
  return output;
}

void write_all_exclusive(const std::string& path,
                         std::span<const std::uint16_t> values) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (fd < 0)
    support::fail("io", "cannot create conversion output: " +
                            std::string(std::strerror(errno)));
  const auto* data = reinterpret_cast<const std::byte*>(values.data());
  std::size_t remaining = values.size_bytes();
  bool ok = true;
  while (remaining) {
    const ssize_t written = ::write(fd, data, remaining);
    if (written <= 0) { ok = false; break; }
    data += written;
    remaining -= static_cast<std::size_t>(written);
  }
  if (::close(fd) != 0) ok = false;
  if (!ok) {
    ::unlink(path.c_str());
    support::fail("io", "cannot write conversion output");
  }
}

std::string convert(const ckpt::Request& request) {
  ckpt::IntervalStore files(request.paths);
  const auto weights =
      files.span<std::uint8_t>(request.wo_a_weight.value, "wo_a.weight");
  const auto scales =
      files.span<std::uint8_t>(request.wo_a_scale.value, "wo_a.scale");
  const std::size_t count =
      support::product(request.rows, request.cols, std::string(kProgram));
  std::vector<std::uint16_t> output(count, 0xDEADu);
  const std::array<std::size_t, 2> weight_shape{request.rows, request.cols};
  const std::array<std::size_t, 2> scale_shape{request.rows / kBlock,
                                               request.cols / kBlock};
  const support::Outcome outcome = support::guarded([&] {
    quant::dequantize_fp8_weights(weights, weight_shape, scales, scale_shape,
                                  output);
  }, std::string(kProgram));
  if (outcome.kind != support::Outcome::ok)
    support::fail(support::kind_name(outcome.kind),
                  "wo_a conversion rejected: " + outcome.message);
  write_all_exclusive(request.output, output);
  return "ok ; converted_bytes=" +
         std::to_string(output.size() * sizeof(std::uint16_t));
}

// Owns every copied payload of one Swa Block; borrowed FP8 payloads stay in the
// caller's IntervalStore for the whole production call.
class BlockStorage {
 public:
  BlockStorage(ckpt::IntervalStore& files, const ckpt::LayerRequest& layer,
               std::size_t d, std::size_t q_rank, std::size_t heads,
               std::size_t head_dim, std::size_t groups, std::size_t o_rank,
               std::size_t experts, std::size_t intermediate,
               const std::string& tag)
      : d_(d), q_rank_(q_rank), heads_(heads), head_dim_(head_dim),
        groups_(groups), o_rank_(o_rank), experts_(experts),
        intermediate_(intermediate),
        q_norm_(aligned_bf16(files, layer.q_norm.value, tag + " q_norm",
                             q_norm_copy_)),
        kv_norm_(aligned_bf16(files, layer.kv_norm.value, tag + " kv_norm",
                              kv_norm_copy_)),
        wo_a_(aligned_bf16(files, layer.wo_a_bf16.value, tag + " wo_a.bf16",
                           wo_a_copy_)),
        attn_norm_(aligned_bf16(files, layer.attn_norm.value,
                                tag + " attn_norm", attn_norm_copy_)),
        ffn_norm_(aligned_bf16(files, layer.ffn_norm.value, tag + " ffn_norm",
                               ffn_norm_copy_)),
        gate_(aligned_bf16(files, layer.gate_weight.value, tag + " gate.weight",
                           gate_copy_)),
        gate_bias_(files.copy<std::uint32_t>(layer.gate_bias.value,
                                             tag + " gate.bias")),
        sink_(sink_copy(files, layer.sink.value)),
        hc_attn_fn_(fp32_parameter(files, layer.hc_attn_fn, tag + " hc_attn_fn")),
        hc_attn_base_(fp32_parameter(files, layer.hc_attn_base,
                                     tag + " hc_attn_base")),
        hc_attn_scale_(fp32_parameter(files, layer.hc_attn_scale,
                                      tag + " hc_attn_scale")),
        hc_ffn_fn_(fp32_parameter(files, layer.hc_ffn_fn, tag + " hc_ffn_fn")),
        hc_ffn_base_(fp32_parameter(files, layer.hc_ffn_base,
                                    tag + " hc_ffn_base")),
        hc_ffn_scale_(fp32_parameter(files, layer.hc_ffn_scale,
                                     tag + " hc_ffn_scale")),
        wq_a_weight_(files.span<std::uint8_t>(layer.wq_a_weight.value,
                                              tag + " wq_a.weight")),
        wq_a_scale_(files.span<std::uint8_t>(layer.wq_a_scale.value,
                                             tag + " wq_a.scale")),
        wq_b_weight_(files.span<std::uint8_t>(layer.wq_b_weight.value,
                                              tag + " wq_b.weight")),
        wq_b_scale_(files.span<std::uint8_t>(layer.wq_b_scale.value,
                                             tag + " wq_b.scale")),
        wkv_weight_(files.span<std::uint8_t>(layer.wkv_weight.value,
                                             tag + " wkv.weight")),
        wkv_scale_(files.span<std::uint8_t>(layer.wkv_scale.value,
                                            tag + " wkv.scale")),
        wo_b_weight_(files.span<std::uint8_t>(layer.wo_b_weight.value,
                                              tag + " wo_b.weight")),
        wo_b_scale_(files.span<std::uint8_t>(layer.wo_b_scale.value,
                                             tag + " wo_b.scale")) {
    routed_.resize(experts_);
    const std::array<std::size_t, 3> rows{intermediate_, d_, intermediate_};
    const std::array<std::size_t, 3> cols{d_, intermediate_, d_};
    for (std::size_t id = 0; id < experts_; ++id) {
      core::RoutedExpert& expert = routed_[id];
      df::quant::ExpertMatrix* matrices[3] = {&expert.w1, &expert.w2, &expert.w3};
      for (std::size_t matrix = 0; matrix < 3; ++matrix) {
        const std::string name = tag + " expert " + std::to_string(id) +
                                 " w" + std::to_string(matrix + 1);
        matrices[matrix]->n = rows[matrix];
        matrices[matrix]->k = cols[matrix];
        matrices[matrix]->w_packed = files.span<std::uint8_t>(
            layer.experts[id * 6 + matrix * 2].value, name);
        matrices[matrix]->scale_b = files.span<std::uint8_t>(
            layer.experts[id * 6 + matrix * 2 + 1].value, name + ".scale");
      }
    }
    for (std::size_t matrix = 0; matrix < 3; ++matrix) {
      const std::string name = tag + " shared w" + std::to_string(matrix + 1);
      shared_[matrix].n = rows[matrix];
      shared_[matrix].k = cols[matrix];
      shared_[matrix].w_codes = files.span<std::uint8_t>(
          layer.shared_weight[matrix].value, name);
      shared_[matrix].scale_b = files.span<std::uint8_t>(
          layer.shared_scale[matrix].value, name + ".scale");
    }
  }

  block::SwaBlockParams params() const {
    const core::HcParams hc_attn{d_, hc_attn_fn_, hc_attn_scale_,
                                 hc_attn_base_};
    const std::size_t q_count = support::product(heads_, head_dim_,
                                                 std::string(kProgram));
    const std::size_t middle = support::product(groups_, o_rank_,
                                                std::string(kProgram));
    const attn::SwaSublayerParams attention{
        hc_attn,
        attn_norm_,
        attn::SwaAttentionParams{
            core::AttentionProjectionParams{
                {q_rank_, d_, wq_a_weight_, wq_a_scale_},
                {q_count, q_rank_, wq_b_weight_, wq_b_scale_},
                {head_dim_, d_, wkv_weight_, wkv_scale_},
                q_norm_,
                kv_norm_},
            core::AttentionOutputProjectionParams{
                {groups_, o_rank_, q_count / groups_, wo_a_},
                {d_, middle, wo_b_weight_, wo_b_scale_}},
            sink_}};
    const core::FfnParams ffn{
        core::HcParams{d_, hc_ffn_fn_, hc_ffn_scale_, hc_ffn_base_},
        ffn_norm_,
        core::GateMatrix{experts_, d_, gate_},
        gate_bias_,
        routed_,
        shared_[0],
        shared_[1],
        shared_[2],
        false,
        std::nullopt};
    return {attention, ffn};
  }

 private:
  std::size_t d_, q_rank_, heads_, head_dim_, groups_, o_rank_, experts_,
      intermediate_;
  std::vector<std::uint16_t> q_norm_copy_, kv_norm_copy_, wo_a_copy_,
      attn_norm_copy_, ffn_norm_copy_, gate_copy_;
  std::span<const std::uint16_t> q_norm_, kv_norm_, wo_a_, attn_norm_, ffn_norm_,
      gate_;
  std::vector<std::uint32_t> gate_bias_, sink_;
  std::vector<std::uint32_t> hc_attn_fn_, hc_attn_base_, hc_attn_scale_;
  std::vector<std::uint32_t> hc_ffn_fn_, hc_ffn_base_, hc_ffn_scale_;
  std::span<const std::uint8_t> wq_a_weight_, wq_a_scale_, wq_b_weight_,
      wq_b_scale_, wkv_weight_, wkv_scale_, wo_b_weight_, wo_b_scale_;
  std::vector<core::RoutedExpert> routed_;
  std::array<df::quant::SharedExpertMatrix, 3> shared_{};
};

// Owns the selected Engram rows and the q/k payload copies for layer.1.
class EngramStorage {
 public:
  EngramStorage(ckpt::IntervalStore& files, const ckpt::Request& request)
      : d_(request.d), c_(request.c), j_(request.j),
        n_((ckpt::kCopies + 1) * request.d),
        k_dim_(request.c * request.j),
        wkv_weight_(files.span<std::uint8_t>(request.engram_wkv_weight.value,
                                             "engram wkv.weight")),
        wkv_scale_(files.span<std::uint8_t>(request.engram_wkv_scale.value,
                                            "engram wkv.scale")) {
    const std::size_t row_bytes = j_;
    const std::size_t scale_bytes = j_ / 32;
    codes_.resize(k_dim_);
    scales_.resize(c_ * scale_bytes);
    hash_ids_.reserve(c_);
    for (const ckpt::Row& row : request.engram_rows) {
      const auto weight = df::test::engram_ckpt::read_exact(
          request.paths[row.weight.file], row.weight.offset, row.weight.length,
          "Engram row weight");
      const auto scale = df::test::engram_ckpt::read_exact(
          request.paths[row.scale.file], row.scale.offset, row.scale.length,
          "Engram row scale");
      if (weight.size() != row_bytes || scale.size() != scale_bytes)
        support::fail("map", "row interval length mismatch");
      std::copy(weight.begin(), weight.end(),
                codes_.begin() + row.column * row_bytes);
      std::copy(scale.begin(), scale.end(),
                scales_.begin() + row.column * scale_bytes);
      hash_ids_.push_back(row.hash_id);
    }
    const auto q_bytes = df::test::engram_ckpt::read_exact(
        request.paths[request.engram_q_weight.value.file],
        request.engram_q_weight.value.offset,
        request.engram_q_weight.value.length, "q_weight");
    const auto k_bytes = df::test::engram_ckpt::read_exact(
        request.paths[request.engram_k_weight.value.file],
        request.engram_k_weight.value.offset,
        request.engram_k_weight.value.length, "k_weight");
    if (q_bytes.size() % 2 || k_bytes.size() % 2)
      support::fail("map", "q/k byte length is not BF16 aligned");
    q_.resize(q_bytes.size() / 2);
    k_.resize(k_bytes.size() / 2);
    std::memcpy(q_.data(), q_bytes.data(), q_bytes.size());
    std::memcpy(k_.data(), k_bytes.data(), k_bytes.size());
  }

  attn::EngramParams params() const {
    return {{hash_ids_, codes_, scales_}, {n_, k_dim_, wkv_weight_, wkv_scale_},
            q_, k_};
  }

 private:
  std::size_t d_, c_, j_, n_, k_dim_;
  std::span<const std::uint8_t> wkv_weight_, wkv_scale_;
  std::vector<std::int64_t> hash_ids_;
  std::vector<std::uint8_t> codes_, scales_;
  std::vector<std::uint16_t> q_, k_;
};

std::string run(const ckpt::Request& request) {
  ckpt::IntervalStore files(request.paths);
  const ckpt::BlockShape shape{request.d, request.r, request.a, request.l,
                               request.g, request.o};
  const ckpt::EngramShape engram_shape{request.d, request.c, request.j};
  BlockStorage layer0(files, request.layer0, request.d, request.r, request.a,
                      request.l, request.g, request.o, request.n, request.i,
                      "layer0");
  EngramStorage engram(files, request);
  BlockStorage layer1(files, request.layer1, request.d, request.r, request.a,
                      request.l, request.g, request.o, request.n, request.i,
                      "layer1");
  const block::TwoLayerForwardParams params{
      layer0.params(), block::Layer1BlockParams{engram.params(), layer1.params()}};

  const auto position = static_cast<std::uint32_t>(request.position);
  constexpr std::uint16_t poison16 = 0xDEADu;

  ckpt::Workspace ordinary_work(shape, engram_shape, request.i, request.n,
                                position);
  std::vector<std::uint16_t> ordinary_output(kH * request.d, poison16);
  std::vector<std::uint16_t> ordinary_layer0_kv(request.l, poison16);
  std::vector<std::uint16_t> ordinary_layer1_kv(request.l, poison16);
  std::array<std::uint32_t, kH> ordinary_next{};
  const support::Outcome ordinary = support::guarded([&] {
    if (request.test) {
      ordinary_next = block::detail::evaluate_two_layer_forward(
          request.residual, request.incoming_pre, position, request.history0,
          request.history1, params, ordinary_work.view(), ordinary_output,
          ordinary_layer0_kv, ordinary_layer1_kv, nullptr,
          ordinary_work.shape());
    } else {
      ordinary_next = block::two_layer_forward(
          request.residual, request.incoming_pre, position, request.history0,
          request.history1, params, ordinary_work.view(), ordinary_output,
          ordinary_layer0_kv, ordinary_layer1_kv);
    }
  }, std::string(kProgram));
  if (ordinary.kind != support::Outcome::ok)
    support::fail(support::kind_name(ordinary.kind), ordinary.message);

  ckpt::Workspace trace_work(shape, engram_shape, request.i, request.n,
                             position);
  std::vector<std::uint16_t> traced_output(kH * request.d, poison16);
  std::vector<std::uint16_t> traced_layer0_kv(request.l, poison16);
  std::vector<std::uint16_t> traced_layer1_kv(request.l, poison16);
  auto trace = trace_work.trace();
  std::array<std::uint32_t, kH> traced_next{};
  const support::Outcome traced = support::guarded([&] {
    if (request.test) {
      traced_next = block::detail::evaluate_two_layer_forward(
          request.residual, request.incoming_pre, position, request.history0,
          request.history1, params, trace_work.view(), traced_output,
          traced_layer0_kv, traced_layer1_kv, &trace, trace_work.shape());
    } else {
      traced_next = block::detail::trace_two_layer_forward(
          request.residual, request.incoming_pre, position, request.history0,
          request.history1, params, trace_work.view(), traced_output,
          traced_layer0_kv, traced_layer1_kv, trace);
    }
  }, std::string(kProgram));
  if (traced.kind != support::Outcome::ok)
    support::fail(support::kind_name(traced.kind), traced.message);

  std::string response = "ok";
  support::segment(response, "ordinary_output_bf16",
                   std::span<const std::uint16_t>(ordinary_output), 2);
  support::segment(response, "ordinary_next_pre",
                   std::span<const std::uint32_t>(ordinary_next.data(),
                                                  ordinary_next.size()), 8);
  support::segment(response, "ordinary_layer0_current_kv_bf16",
                   std::span<const std::uint16_t>(ordinary_layer0_kv), 2);
  support::segment(response, "ordinary_layer1_current_kv_bf16",
                   std::span<const std::uint16_t>(ordinary_layer1_kv), 2);
  support::segment(response, "trace_output_bf16",
                   std::span<const std::uint16_t>(traced_output), 2);
  support::segment(response, "trace_next_pre",
                   std::span<const std::uint32_t>(traced_next.data(),
                                                  traced_next.size()), 8);
  support::segment(response, "trace_layer0_current_kv_bf16",
                   std::span<const std::uint16_t>(traced_layer0_kv), 2);
  support::segment(response, "trace_layer1_current_kv_bf16",
                   std::span<const std::uint16_t>(traced_layer1_kv), 2);
  support::segment(response, "trace_layer0_residual_bf16",
                   std::span<const std::uint16_t>(
                       trace_work.t_layer0_residual()), 2);
  support::segment(response, "trace_layer0_next_pre",
                   std::span<const std::uint32_t>(
                       trace_work.t_layer0_next_pre()), 8);
  return response;
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  const std::string input((std::istreambuf_iterator<char>(std::cin)),
                          std::istreambuf_iterator<char>());
  try {
    const ckpt::Request request = ckpt::parse(input, std::string(kProgram));
    std::cout << (request.op == ckpt::Request::Op::convert ? convert(request)
                                                           : run(request))
              << '\n';
  } catch (const std::exception& error) {
    support::die(std::string(kProgram),
                 "unexpected failure: " + std::string(error.what()));
  }
  return std::cout ? 0 : 2;
}
