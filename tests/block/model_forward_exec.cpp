// P0078 test-only complete-model executor. The fixture binds the shared
// synthetic checkpoint; the production ModelSession owns embedding, both
// groups, the closing stages and continuity.
//
// Wire p0078-model-forward-ckpt-v1: head/row descriptor (model endpoints plus
// encoder_forward/decoder_forward rows), then a P78MDL01 input stream of
// token id and layer.1/14 Engram rows per step. The response reports the
// model seams, full logits, greedy token and model position per step.

#include "model_forward_fixture.h"

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <xmmintrin.h>

namespace {

namespace block = df::block;
namespace detail = df::block::detail;
namespace fixture = df::test::model_forward_fixture;
namespace support = df::test::ckpt;

constexpr std::string_view kProgram = "model_forward_exec";

[[noreturn]] void fail(std::string_view kind, const std::string& detail) {
  support::die(std::string(kProgram), std::string(kind) + ": " + detail);
}

std::string program() { return std::string(kProgram); }

void append_decimal(std::string& output, std::string_view name,
                    std::size_t value) {
  output += " ; ";
  output += name;
  output += '=';
  output += std::to_string(value);
}

std::string run(const fixture::Descriptor& descriptor,
                const std::string& inputs_path) {
  const fixture::Header& header = descriptor.header;
  fixture::RowData rows(descriptor.rows);
  fixture::ModelOwned owned = fixture::build_weights(header, rows);
  const std::vector<fixture::StepInput> inputs =
      fixture::read_inputs(inputs_path, header);

  const std::uint32_t capacity = static_cast<std::uint32_t>(header.steps);
  const detail::ModelShape shape = fixture::model_shape(header);
  std::unique_ptr<block::ModelSession> session;
  const support::Outcome created = support::guarded(
      [&] {
        session = detail::ModelAccess::create(
            owned.weights, capacity, shape, fixture::kMaxPrecision);
      },
      program());
  if (created.kind != support::Outcome::ok)
    fail("executor", "model create: " + created.message);
  if (!session) fail("executor", "model create returned no session");

  std::string response(fixture::kProtocol);
  response += " response op=run-model";
  response += " d=" + std::to_string(header.d);
  response += " r=" + std::to_string(header.r);
  response += " a=" + std::to_string(header.a);
  response += " l=" + std::to_string(header.l);
  response += " g=" + std::to_string(header.g);
  response += " o=" + std::to_string(header.o);
  response += " h=" + std::to_string(header.h);
  response += " i=" + std::to_string(header.i);
  response += " ffn_i=" + std::to_string(header.ffn_i);
  response += " ffn_e=" + std::to_string(header.ffn_e);
  response += " c=" + std::to_string(header.c);
  response += " j=" + std::to_string(header.j);
  response += " vocabulary=" + std::to_string(header.vocabulary);
  response += " steps=" + std::to_string(header.steps);
  response += '\n';

  for (std::size_t step = 0; step < header.steps; ++step) {
    const fixture::StepInput& input = inputs[step];
    const block::ModelInput model_input{
        input.token_id,
        df::attn::EngramRows{input.ids1, input.codes1, input.scales1},
        df::attn::EngramRows{input.ids14, input.codes14, input.scales14}};
    block::ModelStepResult result{};
    const support::Outcome stepped = support::guarded(
        [&] { result = session->step(model_input); }, program());
    if (stepped.kind != support::Outcome::ok)
      fail("executor", "step " + std::to_string(step) + ": " + stepped.message);
    if (!session->valid() || session->next_position() != step + 1)
      fail("executor", "step " + std::to_string(step) +
                           " did not publish a valid next position");

    detail::ModelObservation observed{};
    const support::Outcome seen = support::guarded(
        [&] { observed = detail::ModelAccess::observe(*session); }, program());
    if (seen.kind != support::Outcome::ok)
      fail("executor", "step " + std::to_string(step) +
                           " observe: " + seen.message);

    std::string line(fixture::kProtocol);
    line += " step " + std::to_string(step);
    support::segment(line, "embedding_bf16", observed.embedding_bf16, 2);
    support::segment(line, "initial_pre_bits",
                     std::span<const std::uint32_t>(observed.initial_pre_bits),
                     4);
    support::segment(line, "encoder_residual_bf16",
                     observed.encoder_residual_bf16, 2);
    support::segment(line, "encoder_pre_bits",
                     std::span<const std::uint32_t>(observed.encoder_pre_bits),
                     4);
    append_decimal(line, "encoder_position", observed.encoder_position);
    support::segment(line, "decoder_residual_bf16",
                     observed.decoder_residual_bf16, 2);
    support::segment(line, "decoder_pre_bits",
                     std::span<const std::uint32_t>(observed.decoder_pre_bits),
                     4);
    append_decimal(line, "decoder_position", observed.decoder_position);
    support::segment(line, "collapsed_bf16", observed.collapsed_bf16, 2);
    support::segment(line, "normalized_bf16", observed.normalized_bf16, 2);
    support::segment(line, "logits_bits", result.logits_bits, 4);
    append_decimal(line, "greedy_token", result.greedy_token);
    append_decimal(line, "model_next", session->next_position());
    append_decimal(line, "encoder_valid", observed.encoder_valid ? 1 : 0);
    append_decimal(line, "decoder_valid", observed.decoder_valid ? 1 : 0);
    response += line;
    response += '\n';
  }
  return response;
}

}  // namespace

int main(int argc, char** argv) {
  std::ios::sync_with_stdio(false);
  const unsigned initial = _mm_getcsr();
  if (argc < 2) fail("protocol", "missing operation");
  const std::string op(argv[1]);
  if (op != "run-model")
    fail("protocol", "operation must be run-model");
  std::string descriptor_path, inputs_path;
  bool descriptor_set = false, inputs_set = false;
  for (int index = 2; index < argc; ++index) {
    const std::string option(argv[index]);
    if (option == "--descriptor") {
      if (index + 1 >= argc || descriptor_set)
        fail("protocol", "invalid --descriptor");
      descriptor_path = argv[++index];
      if (descriptor_path.empty()) fail("protocol", "empty --descriptor");
      descriptor_set = true;
    } else if (option == "--inputs") {
      if (index + 1 >= argc || inputs_set)
        fail("protocol", "invalid --inputs");
      inputs_path = argv[++index];
      if (inputs_path.empty()) fail("protocol", "empty --inputs");
      inputs_set = true;
    } else {
      fail("protocol", "unknown command-line argument");
    }
  }
  if (!descriptor_set) fail("protocol", "missing --descriptor");
  if (!inputs_set) fail("protocol", "missing --inputs");
  std::string output;
  try {
    const fixture::Descriptor descriptor =
        fixture::parse_descriptor(descriptor_path);
    if (op != descriptor.header.op)
      fail("protocol", "operation differs from the descriptor head");
    output = run(descriptor, inputs_path);
    if (output.empty() || output.back() != '\n') output += '\n';
  } catch (const std::exception& error) {
    fail("executor", std::string("unexpected failure: ") + error.what());
  }
  if (_mm_getcsr() != initial) fail("environment", "process changed MXCSR");
  std::cout << output;
  std::cout.flush();
  if (!std::cout) fail("io", "response stdout write/flush failed");
  return 0;
}
