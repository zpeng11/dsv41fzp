// P0078 model boundary: token/row rejection, continuous progress and whole-model
// invalidation after encoder, decoder or closing-head evaluation fails.
#include "df/block/model_forward.h"

#include "model_forward_detail.h"
#include "decoder_group_contract_fixture.h"
#include "encoder_group_contract_fixture.h"

#include <string_view>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <xmmintrin.h>

namespace {
namespace block = df::block;
namespace detail = df::block::detail;
constexpr std::size_t kD = encoder_group_contract_test::kD;
constexpr std::size_t kVocabulary = 3;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <class Exception, class Function>
void rejects(Function&& function) {
  const unsigned saved = _mm_getcsr();
  bool rejected = false;
  try {
    function();
  } catch (const Exception&) {
    rejected = true;
  }
  require(_mm_getcsr() == saved, "rejection changed MXCSR");
  require(rejected, "expected rejection");
}

struct Fixture {
  encoder_group_contract_test::Fixture encoder;
  decoder_group_contract_test::Fixture decoder;
  std::vector<std::uint16_t> embedding, norm, head;

  Fixture() : embedding(kVocabulary * kD, 0x3F80u), norm(kD, 0x3F80u),
              head(kVocabulary * kD) {
    std::fill_n(head.begin() + kD, kD, std::uint16_t{0x3F80u});
  }

  block::ModelWeights weights() {
    return {encoder.weights(), decoder.weights(), embedding, norm, head};
  }

  detail::ModelShape shape() {
    return {encoder.shape(), decoder.attention_shape(), kVocabulary};
  }

  block::ModelInput input(std::uint32_t token = 0) {
    return {token, encoder.rows(), encoder.rows()};
  }

  std::unique_ptr<block::ModelSession> create(std::uint32_t capacity = 2) {
    return detail::ModelAccess::create(weights(), capacity, shape());
  }
};

void construction() {
  auto material = std::make_unique<Fixture>();
  rejects<std::invalid_argument>([&] { (void)material->create(0); });
  auto weights = material->weights();
  weights.head_bf16 = weights.head_bf16.first(weights.head_bf16.size() - 1);
  rejects<std::invalid_argument>([&] {
    (void)detail::ModelAccess::create(weights, 1, material->shape());
  });
  material->norm[0] = 0x7FC0u;
  rejects<std::invalid_argument>([&] { (void)material->create(1); });
}

void continuous_and_rejections() {
  auto material = std::make_unique<Fixture>();
  auto session = material->create();
  rejects<std::invalid_argument>([&] {
    (void)session->step(material->input(kVocabulary));
  });
  auto bad = material->input();
  bad.engram_layer14 = {};
  rejects<std::invalid_argument>([&] { (void)session->step(bad); });
  require(session->valid() && session->next_position() == 0,
          "preflight rejection damaged the model");
  const unsigned saved = _mm_getcsr();
  const auto first = session->step(material->input(0));
  require(_mm_getcsr() == saved, "step changed MXCSR");
  require(first.logits_bits.size() == kVocabulary,
          "model returned the wrong logits length");
  const std::vector<std::uint32_t> snapshot(first.logits_bits.begin(),
                                             first.logits_bits.end());
  bad = material->input();
  bad.engram_layer1 = {};
  rejects<std::invalid_argument>([&] { (void)session->step(bad); });
  require(std::equal(snapshot.begin(), snapshot.end(), first.logits_bits.begin()),
          "rejection changed borrowed logits");
  require(session->valid() && session->next_position() == 1,
          "rejected step advanced the model");
  const auto second = session->step(material->input(2));
  require(_mm_getcsr() == saved, "second step changed MXCSR");
  require(second.greedy_token < kVocabulary && session->next_position() == 2,
          "second step did not finish");
  const auto observation = detail::ModelAccess::observe(*session);
  require(observation.encoder_position == 2 && observation.decoder_position == 2,
          "model groups are not in lockstep");
  require(observation.initial_pre_bits ==
              std::array<std::uint32_t, 4>{0x3F800000u, 0, 0, 0},
          "new token did not reset the initial pre");
  rejects<std::out_of_range>([&] { (void)session->step(material->input()); });
  require(session->valid() && session->next_position() == 2,
          "capacity rejection damaged the model");

  const std::vector<std::uint32_t> second_snapshot(second.logits_bits.begin(),
                                                    second.logits_bits.end());
  constexpr unsigned kBase = 0x1F80u;
  constexpr std::array<unsigned, 8> kModes{
      kBase,           kBase | 0x4000u, kBase | 0x2000u, kBase | 0x6000u,
      kBase | 0x8000u, kBase | 0x0040u, kBase | 0x8040u, kBase & ~0x0400u};
  for (unsigned mode : kModes) {
    for (unsigned sticky : std::array<unsigned, 2>{0u, 0x003Fu}) {
      const unsigned target =
          (saved & ~(0x6000u | 0x8040u | 0x003Fu | 0x0400u)) | mode | sticky;
      _mm_setcsr(target);
      session->reset();
      const unsigned observed = _mm_getcsr();
      _mm_setcsr(saved);
      require(observed == target, "reset changed MXCSR");
    }
  }
  require(session->valid() && session->next_position() == 0,
          "reset did not clear model position");
  const auto re_first = session->step(material->input(0));
  require(std::equal(snapshot.begin(), snapshot.end(), re_first.logits_bits.begin()),
          "reset step 0 logits differed from fresh session");
  const auto re_second = session->step(material->input(2));
  require(std::equal(second_snapshot.begin(), second_snapshot.end(),
                     re_second.logits_bits.begin()),
          "reset step 1 logits differed from fresh session");
}

void evaluation_failure(unsigned stage) {
  auto material = std::make_unique<Fixture>();
  if (stage == 0) {
    material->encoder.make_ffn_overflow(0);
  } else if (stage == 1) {
    material->decoder.make_ffn_overflow(0);
  } else {
    std::fill(material->norm.begin(), material->norm.end(),
              std::uint16_t{0x4080u});
    std::fill(material->head.begin(), material->head.end(),
              std::uint16_t{0x7F7Fu});
  }
  auto session = material->create(1);
  rejects<std::invalid_argument>([&] { (void)session->step(material->input()); });
  require(!session->valid() && session->next_position() == 0,
          "evaluation failure left the model usable or advanced");
  rejects<std::logic_error>([&] { (void)session->step(material->input()); });
  const unsigned saved = _mm_getcsr();
  session->reset();
  require(_mm_getcsr() == saved, "failure reset changed MXCSR");
  require(session->valid() && session->next_position() == 0,
          "reset did not recover invalidated model session");
}
}  // namespace

int main(int argc, char** argv) {
  const std::string_view suite = argc == 1 ? "all" :
      argc == 2 && std::string_view(argv[1]) == "--quick" ? "construction" :
      argc == 3 && std::string_view(argv[1]) == "--suite" ? argv[2] : "";
  constexpr std::array<std::string_view, 3> failures = {
      "failure_encoder", "failure_decoder", "failure_head"};
  if (suite != "all" && suite != "construction" && suite != "continuous" &&
      std::find(failures.begin(), failures.end(), suite) == failures.end()) {
    std::cerr << "model_forward_contract: unknown suite or arguments\n";
    return 2;
  }
  try {
    if (suite == "all" || suite == "construction") construction();
    if (suite == "all" || suite == "continuous") continuous_and_rejections();
    for (unsigned stage = 0; stage < failures.size(); ++stage) {
      if (suite == "all" || suite == failures[stage]) evaluation_failure(stage);
    }
  } catch (const std::exception& error) {
    std::cerr << "model_forward_contract: " << error.what() << '\n';
    return 1;
  }
  std::cout << "model_forward_contract: PASS\n";
  return 0;
}
