#pragma once

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

// Deterministic post-logits token sampler. Greedy paths bypass floating-point
// work and return ModelStepResult::greedy_token unchanged.
namespace df::program::detail {

struct SamplingConfig {
  double temperature = 0.0;
  double top_p = 1.0;
  std::uint32_t top_k = 0;
  std::uint64_t seed = 0;
};

inline void validate_sampling(const SamplingConfig& config) {
  if (!std::isfinite(config.temperature) || config.temperature < 0.0) {
    throw std::invalid_argument("temperature must be finite and >= 0");
  }
  if (!std::isfinite(config.top_p) || config.top_p <= 0.0 || config.top_p > 1.0) {
    throw std::invalid_argument("top_p must be finite and in (0, 1]");
  }
}

class Sampler {
 public:
  explicit Sampler(const SamplingConfig& config)
      : config_(config), state_(config.seed) {
    assert(std::isfinite(config_.temperature) && config_.temperature >= 0.0);
    assert(std::isfinite(config_.top_p) && config_.top_p > 0.0 &&
           config_.top_p <= 1.0);
  }

  bool active() const noexcept {
    return config_.temperature > 0.0 && config_.top_k != 1;
  }

  std::uint32_t select(std::span<const std::uint32_t> logits_bits,
                       std::uint32_t greedy_token) {
    assert(!logits_bits.empty());
    if (!active()) return greedy_token;

    const std::size_t vocab = logits_bits.size();
    candidates_.resize(vocab);
    bool scaled_finite = true;
    for (std::size_t i = 0; i != vocab; ++i) {
      candidates_[i] = {
          static_cast<double>(std::bit_cast<float>(logits_bits[i])) /
              config_.temperature,
          static_cast<std::uint32_t>(i)};
      scaled_finite = scaled_finite && std::isfinite(candidates_[i].logit);
    }
    if (!scaled_finite) {
      for (std::size_t i = 0; i != vocab; ++i) {
        candidates_[i].logit =
            static_cast<double>(std::bit_cast<float>(logits_bits[i]));
      }
    }

    auto higher = [](const Candidate& a, const Candidate& b) noexcept {
      return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    };

    std::size_t count =
        (config_.top_k == 0 || config_.top_k >= vocab) ? vocab : config_.top_k;
    if (count < vocab) {
      std::partial_sort(candidates_.begin(),
                        candidates_.begin() + static_cast<std::ptrdiff_t>(count),
                        candidates_.end(), higher);
    } else {
      std::sort(candidates_.begin(), candidates_.end(), higher);
    }

    const double max_logit = candidates_[0].logit;
    weights_.resize(count);
    double total = 0.0;
    for (std::size_t i = 0; i != count; ++i) {
      const double w = scaled_finite
                           ? std::exp(candidates_[i].logit - max_logit)
                           : std::exp((candidates_[i].logit - max_logit) /
                                      config_.temperature);
      weights_[i] = w;
      total += w;
    }

    if (config_.top_p < 1.0) {
      double kept = 0.0;
      double probability = 0.0;
      std::size_t cut = 0;
      for (std::size_t i = 0; i != count; ++i) {
        kept += weights_[i];
        probability += weights_[i] / total;
        cut = i;
        if (probability >= config_.top_p) break;
      }
      count = cut + 1;
      total = kept;
    }

    const double target = next_uniform() * total;
    double accum = 0.0;
    for (std::size_t i = 0; i != count; ++i) {
      accum += weights_[i];
      if (accum > target) return candidates_[i].id;
    }
    return candidates_[count - 1].id;
  }

 private:
  struct Candidate {
    double logit;
    std::uint32_t id;
  };

  double next_uniform() noexcept {
    std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return static_cast<double>(z >> 11) * 0x1.0p-53;
  }

  SamplingConfig config_;
  std::uint64_t state_;
  std::vector<Candidate> candidates_;
  std::vector<double> weights_;
};

}  // namespace df::program::detail
