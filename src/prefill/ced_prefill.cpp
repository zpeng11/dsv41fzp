#include "df/prefill/ced_prefill.h"

#include "model_forward_detail.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

// Chunked CED prefill driver: short prompts (L <= W) run ModelSession::step
// untouched; long prompts run encoder + layer-20 KV-only on 0..S-1 then replay
// decoder layers 20..39 on the trailing W tokens.
namespace df::prefill {
namespace {

std::uint32_t parse_positive_u32_env(const char* name,
                                     std::uint32_t fallback) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') {
    return fallback;
  }
  const std::string_view text(raw);
  std::uint64_t value = 0;
  const auto res =
      std::from_chars(text.data(), text.data() + text.size(), value, 10);
  if (res.ec != std::errc{} || res.ptr != text.data() + text.size() ||
      value == 0 || value > std::numeric_limits<std::uint32_t>::max()) {
    throw std::invalid_argument(std::string(name) +
                                " must be a positive uint32");
  }
  return static_cast<std::uint32_t>(value);
}

std::uint64_t elapsed_nanos(
    std::chrono::steady_clock::time_point start) noexcept {
  const auto delta = std::chrono::steady_clock::now() - start;
  const auto ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(delta).count();
  return ns > 0 ? static_cast<std::uint64_t>(ns) : 0u;
}

struct StepInvoke {
  df::block::ModelSession* session;
  df::block::ModelInput input;
  CedPrefillPhase phase;
  df::block::ModelStepResult result{};
  bool has_result = false;
  std::uint64_t model_nanos = 0;
};

void invoke_step(void* raw) {
  auto* ctx = static_cast<StepInvoke*>(raw);
  const auto t_model = std::chrono::steady_clock::now();
  if (ctx->phase == CedPrefillPhase::prefix_kv_only) {
    df::block::detail::ModelAccess::step_prefix_kv_only(*ctx->session,
                                                        ctx->input);
  } else if (ctx->phase == CedPrefillPhase::replay_warmup) {
    df::block::detail::ModelAccess::step_replay_no_head(*ctx->session,
                                                        ctx->input);
  } else {
    ctx->result = ctx->session->step(ctx->input);
    ctx->has_result = true;
  }
  ctx->model_nanos = elapsed_nanos(t_model);
}

}  // namespace

CedPrefillConfig ced_prefill_config_from_env() {
  CedPrefillConfig config{};
  const char* flag = std::getenv("DF_CED_PREFILL");
  config.enabled = (flag != nullptr && std::strcmp(flag, "1") == 0);
  config.replay_window = parse_positive_u32_env("DF_CED_REPLAY_WINDOW", 128);
  config.chunk_size = parse_positive_u32_env("DF_CED_CHUNK_SIZE", 64);
  return config;
}

CedPrefillResult ced_prefill(df::block::ModelSession& session,
                             df::attn::EngramLookup& lookup,
                             std::span<const std::uint32_t> tokens,
                             CedPrefillConfig config,
                             CedPrefillCallbacks callbacks) {
  if (config.replay_window == 0) {
    throw std::invalid_argument("ced prefill replay_window must be >= 1");
  }
  if (config.chunk_size == 0) {
    throw std::invalid_argument("ced prefill chunk_size must be >= 1");
  }
  if (tokens.empty()) {
    throw std::invalid_argument("ced prefill tokens must not be empty");
  }
  if (!session.valid()) {
    throw std::logic_error("model session is invalid");
  }
  const std::uint32_t capacity = df::block::detail::ModelAccess::capacity(session);
  const std::uint32_t current_pos = session.next_position();
  if (tokens.size() > static_cast<std::size_t>(capacity - current_pos)) {
    throw std::out_of_range("ced prefill tokens exceed remaining session capacity");
  }
  const std::size_t vocab = df::block::detail::ModelAccess::vocabulary(session);
  for (const std::uint32_t token_id : tokens) {
    if (token_id >= vocab) {
      throw std::invalid_argument("ced prefill token is outside the vocabulary");
    }
  }

  const std::size_t length = tokens.size();
  const bool use_ced = config.enabled && length > config.replay_window;
  const std::size_t skip = use_ced ? (length - config.replay_window) : 0;

  CedPrefillResult out{};
  out.stats.used_ced = use_ced;
  out.stats.replay_window = config.replay_window;
  out.stats.logits_start_step =
      use_ced ? static_cast<std::uint32_t>(length - 1) : 0u;

  for (std::size_t chunk_start = 0; chunk_start < length;
       chunk_start += config.chunk_size) {
    const std::size_t chunk_end =
        std::min(length, chunk_start + config.chunk_size);
    for (std::size_t index = chunk_start; index < chunk_end; ++index) {
      const auto prompt_index = static_cast<std::uint32_t>(index);
      if (callbacks.should_cancel != nullptr &&
          callbacks.should_cancel(callbacks.context, prompt_index)) {
        out.cancelled = true;
        return out;
      }

      CedPrefillPhase phase = CedPrefillPhase::exact;
      if (use_ced) {
        if (index < skip) {
          phase = CedPrefillPhase::prefix_kv_only;
        } else if (index + 1 < length) {
          phase = CedPrefillPhase::replay_warmup;
        } else {
          phase = CedPrefillPhase::replay_tail;
        }
      }

      const auto t_lookup = std::chrono::steady_clock::now();
      const auto rows = lookup.step(tokens[index]);
      const std::uint64_t lookup_nanos = elapsed_nanos(t_lookup);

      StepInvoke step{&session, {tokens[index], rows[0], rows[1]}, phase};
      if (callbacks.wrap_step != nullptr) {
        callbacks.wrap_step(callbacks.context, prompt_index, phase,
                            &invoke_step, &step);
      } else {
        invoke_step(&step);
      }

      if (step.has_result) {
        out.last_step = step.result;
      }
      if (phase == CedPrefillPhase::prefix_kv_only) {
        ++out.stats.skipped_tokens;
        out.stats.prefix_nanos += lookup_nanos + step.model_nanos;
      } else {
        ++out.stats.replayed_tokens;
        out.stats.replay_nanos += lookup_nanos + step.model_nanos;
      }

      if (callbacks.after_step != nullptr) {
        const CedPrefillStepEvent event{
            prompt_index,
            session.next_position(),
            tokens[index],
            phase,
            rows,
            step.has_result ? &step.result : nullptr,
            lookup_nanos,
            step.model_nanos};
        if (!callbacks.after_step(callbacks.context, event)) {
          return out;
        }
      }
    }
  }

  out.completed = true;
  return out;
}

}  // namespace df::prefill
