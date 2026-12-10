// P0096 CED prefill contract: boundary checks, L<=W parity, L>W global-KV
// parity, SWA-128 cold-start isolation, 8-mode MXCSR, cancellation, failure.
#include "df/prefill/ced_prefill.h"

#include "artifact_test_shape.h"
#include "decoder_group_contract_fixture.h"
#include "decoder_group_detail.h"
#include "encoder_group_detail.h"
#include "model_detail.h"
#include "model_forward_detail.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>
#include <xmmintrin.h>

namespace {

namespace artifact = df::artifact;
namespace attn = df::attn;
namespace block = df::block;
namespace prefill = df::prefill;

void require(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(msg);
}

template <class Exc, class Fn>
void expect_throw(Fn&& fn, const char* msg) {
  bool caught = false;
  try {
    fn();
  } catch (const Exc&) {
    caught = true;
  }
  require(caught, msg);
}

std::vector<std::uint32_t> make_tokens(std::size_t n) {
  static constexpr std::array<std::uint32_t, 3> kValid{3u, 2u, 0u};
  std::vector<std::uint32_t> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = kValid[(i * 7 + i / 3) % kValid.size()];
  }
  return out;
}

template <class T>
bool span_eq(std::span<const T> a, std::span<const T> b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

void assert_encoder_eq(const block::EncoderGroupSession& a,
                       const block::EncoderGroupSession& b) {
  require(a.next_position() == b.next_position(), "encoder pos mismatch");
  const auto oa = block::detail::EncoderGroupAccess::observe(a);
  const auto ob = block::detail::EncoderGroupAccess::observe(b);
  require(oa.layers.size() == ob.layers.size(), "encoder layer count mismatch");
  for (std::size_t i = 0; i < oa.layers.size(); ++i) {
    require(oa.layers[i].next_position == ob.layers[i].next_position &&
                span_eq(oa.layers[i].swa_bf16, ob.layers[i].swa_bf16) &&
                span_eq(oa.layers[i].residual_bf16, ob.layers[i].residual_bf16) &&
                oa.layers[i].next_pre_bits == ob.layers[i].next_pre_bits,
            "encoder layer state mismatch");
  }
  for (std::size_t g = 0; g < oa.full.size(); ++g) {
    require(span_eq(oa.full[g].main_packed, ob.full[g].main_packed) &&
                span_eq(oa.full[g].main_scales, ob.full[g].main_scales) &&
                span_eq(oa.full[g].index_packed, ob.full[g].index_packed) &&
                span_eq(oa.full[g].index_scales, ob.full[g].index_scales) &&
                span_eq(oa.full[g].pending_kv_bits, ob.full[g].pending_kv_bits) &&
                span_eq(oa.full[g].pending_score_bits, ob.full[g].pending_score_bits),
            "encoder full state mismatch");
  }
}

void assert_decoder_global_eq(const block::DecoderGroupSession& a,
                              const block::DecoderGroupSession& b) {
  require(a.next_position() == b.next_position(), "decoder pos mismatch");
  const auto oa = block::detail::DecoderGroupAccess::observe(a);
  const auto ob = block::detail::DecoderGroupAccess::observe(b);
  require(span_eq(oa.main_packed, ob.main_packed) &&
              span_eq(oa.main_scales, ob.main_scales) &&
              span_eq(oa.index_packed, ob.index_packed) &&
              span_eq(oa.index_scales, ob.index_scales),
          "decoder global KV mismatch");
}

void assert_decoder_full_eq(const block::DecoderGroupSession& a,
                            const block::DecoderGroupSession& b) {
  assert_decoder_global_eq(a, b);
  const auto oa = block::detail::DecoderGroupAccess::observe(a);
  const auto ob = block::detail::DecoderGroupAccess::observe(b);
  require(block::detail::DecoderGroupAccess::swa_valid_rows(a) ==
              block::detail::DecoderGroupAccess::swa_valid_rows(b),
          "decoder swa_valid_rows mismatch");
  for (std::size_t i = 0; i < oa.layers.size(); ++i) {
    require(span_eq(oa.layers[i].swa_bf16, ob.layers[i].swa_bf16) &&
                span_eq(oa.layers[i].residual_bf16, ob.layers[i].residual_bf16) &&
                oa.layers[i].next_pre_bits == ob.layers[i].next_pre_bits,
            "decoder layer state mismatch");
  }
}

struct EnvCtx {
  const artifact::ModelArtifact& art;
  const std::filesystem::path& tables;
  const df::block::detail::ModelShape& shape;

  std::unique_ptr<block::ModelSession> make_session(std::uint32_t cap) const {
    return block::detail::ModelAccess::create(art.weights(), cap, shape);
  }
  attn::EngramLookup make_lookup() const {
    return attn::EngramLookup(tables, art.engram_sources());
  }
};

void test_env_and_boundaries(const EnvCtx& ctx) {
  setenv("DF_CED_PREFILL", "1", 1);
  setenv("DF_CED_REPLAY_WINDOW", "16", 1);
  setenv("DF_CED_CHUNK_SIZE", "8", 1);
  const auto cfg = prefill::ced_prefill_config_from_env();
  require(cfg.enabled && cfg.replay_window == 16 && cfg.chunk_size == 8,
          "env config mismatch");
  setenv("DF_CED_REPLAY_WINDOW", "0", 1);
  expect_throw<std::invalid_argument>(
      [] { (void)prefill::ced_prefill_config_from_env(); }, "window=0");
  setenv("DF_CED_REPLAY_WINDOW", "16", 1);
  setenv("DF_CED_CHUNK_SIZE", "abc", 1);
  expect_throw<std::invalid_argument>(
      [] { (void)prefill::ced_prefill_config_from_env(); }, "chunk=abc");
  unsetenv("DF_CED_PREFILL");
  unsetenv("DF_CED_REPLAY_WINDOW");
  unsetenv("DF_CED_CHUNK_SIZE");

  auto session = ctx.make_session(8);
  auto lookup = ctx.make_lookup();
  const auto toks = make_tokens(2);
  expect_throw<std::invalid_argument>(
      [&] { (void)prefill::ced_prefill(*session, lookup, toks, {true, 0, 1}); },
      "zero window");
  expect_throw<std::invalid_argument>(
      [&] { (void)prefill::ced_prefill(*session, lookup, toks, {true, 4, 0}); },
      "zero chunk");
  expect_throw<std::invalid_argument>(
      [&] { (void)prefill::ced_prefill(*session, lookup, {}, {true, 4, 2}); },
      "empty tokens");
  const std::array<std::uint32_t, 2> bad_tok{3u, df::test::artifact::kVocabulary};
  expect_throw<std::invalid_argument>(
      [&] { (void)prefill::ced_prefill(*session, lookup, bad_tok, {true, 4, 2}); },
      "oob token rejects atomically");
  require(session->valid() && session->next_position() == 0,
          "oob token mutated or invalidated session");

  const auto overflow_toks = make_tokens(9);
  expect_throw<std::out_of_range>(
      [&] { (void)prefill::ced_prefill(*session, lookup, overflow_toks, {true, 4, 2}); },
      "capacity overflow rejects atomically");
  require(session->valid() && session->next_position() == 0,
          "capacity overflow mutated or invalidated session");
}

void test_short_exact_parity(const EnvCtx& ctx) {
  for (const std::size_t len : {std::size_t{1}, std::size_t{2}}) {
    const auto toks = make_tokens(len);
    auto s_off = ctx.make_session(8);
    auto s_on = ctx.make_session(8);
    auto l_off = ctx.make_lookup();
    auto l_on = ctx.make_lookup();
    const auto r_off = prefill::ced_prefill(*s_off, l_off, toks, {false, 3, 2});
    const auto r_on = prefill::ced_prefill(*s_on, l_on, toks, {true, 3, 2});
    require(r_off.completed && r_on.completed &&
                !r_on.stats.used_ced &&
                r_on.stats.skipped_tokens == 0 &&
                r_on.stats.replayed_tokens == len &&
                r_on.stats.logits_start_step == 0 &&
                r_off.last_step.greedy_token == r_on.last_step.greedy_token &&
                span_eq(r_off.last_step.logits_bits, r_on.last_step.logits_bits),
            "short exact parity mismatch");
    assert_encoder_eq(block::detail::ModelAccess::encoder(*s_off),
                      block::detail::ModelAccess::encoder(*s_on));
    assert_decoder_full_eq(block::detail::ModelAccess::decoder(*s_off),
                           block::detail::ModelAccess::decoder(*s_on));
    if (len == 2) {
      const auto t_eq_w = make_tokens(3);
      const auto c0 = prefill::ced_prefill(*s_off, l_off, t_eq_w, {false, 3, 2});
      const auto c1 = prefill::ced_prefill(*s_on, l_on, t_eq_w, {true, 3, 2});
      require(!c1.stats.used_ced && c1.stats.skipped_tokens == 0 &&
                  c1.stats.replayed_tokens == 3 &&
                  span_eq(c0.last_step.logits_bits, c1.last_step.logits_bits),
              "continuation L==W exact logits mismatch");
      const std::uint32_t g = c0.last_step.greedy_token;
      const auto dr0 = l_off.step(g);
      const auto dr1 = l_on.step(g);
      const auto d0 = s_off->step({g, dr0[0], dr0[1]});
      const auto d1 = s_on->step({g, dr1[0], dr1[1]});
      require(span_eq(d0.logits_bits, d1.logits_bits), "decode logits mismatch");
    }
  }
}

void test_long_replay_and_isolation(const EnvCtx& ctx) {
  struct Case {
    std::size_t len;
    std::uint32_t win;
    std::uint32_t chunk;
  };
  for (const auto& tc : std::array<Case, 2>{{{3, 1, 2}, {5, 4, 2}}}) {
    const auto toks = make_tokens(tc.len);
    auto s_off = ctx.make_session(static_cast<std::uint32_t>(tc.len + 2));
    auto s_on = ctx.make_session(static_cast<std::uint32_t>(tc.len + 2));
    auto l_off = ctx.make_lookup();
    auto l_on = ctx.make_lookup();
    (void)prefill::ced_prefill(*s_off, l_off, toks, {false, tc.win, tc.chunk});

    const auto r_on =
        prefill::ced_prefill(*s_on, l_on, toks, {true, tc.win, tc.chunk});
    require(r_on.completed && r_on.stats.used_ced &&
                r_on.stats.skipped_tokens == tc.len - tc.win &&
                r_on.stats.replayed_tokens == tc.win &&
                r_on.stats.logits_start_step == tc.len - 1,
            "long prefill stats mismatch");
    assert_encoder_eq(block::detail::ModelAccess::encoder(*s_off),
                      block::detail::ModelAccess::encoder(*s_on));
    assert_decoder_global_eq(block::detail::ModelAccess::decoder(*s_off),
                             block::detail::ModelAccess::decoder(*s_on));
    require(block::detail::DecoderGroupAccess::swa_valid_rows(
                block::detail::ModelAccess::decoder(*s_on)) == tc.win,
            "post-replay swa_valid_rows mismatch");

    const std::uint32_t tok = r_on.last_step.greedy_token;
    const auto dr = l_on.step(tok);
    const auto out = s_on->step({tok, dr[0], dr[1]});
    for (std::uint32_t bits : out.logits_bits) {
      require((bits & 0x7FFFFFFFu) < 0x7F800000u, "decode logit nonfinite");
    }
  }

  // Non-read proof for stale SWA slots after prefix KV-only: Session A runs
  // 1 normal step (populating SWA slot 0), then CED (skip 2, replay 1);
  // Session B runs CED over all 4 tokens (skip 3, replay 1). Outputs match.
  const auto toks4 = make_tokens(4);
  auto sa = ctx.make_session(6);
  auto sb = ctx.make_session(6);
  auto la = ctx.make_lookup();
  auto lb = ctx.make_lookup();
  (void)prefill::ced_prefill(*sa, la, std::span(toks4).first(1), {false, 4, 2});
  const auto ra =
      prefill::ced_prefill(*sa, la, std::span(toks4).subspan(1), {true, 1, 2});
  const auto rb = prefill::ced_prefill(*sb, lb, toks4, {true, 1, 2});
  require(span_eq(ra.last_step.logits_bits, rb.last_step.logits_bits),
          "stale SWA slot leaked into replay");
  assert_decoder_full_eq(block::detail::ModelAccess::decoder(*sa),
                         block::detail::ModelAccess::decoder(*sb));

  // Verify P0095 in-place reset() resets decoder swa_valid_rows and matches a
  // fresh session bit-for-bit on a subsequent CED run.
  const std::vector<std::uint32_t> saved_rb_logits(
      rb.last_step.logits_bits.begin(), rb.last_step.logits_bits.end());
  sa->reset();
  la.reset();
  require(block::detail::DecoderGroupAccess::swa_valid_rows(
              block::detail::ModelAccess::decoder(*sa)) == 0,
          "reset() must clear decoder swa_valid_rows");
  const auto ra_reset = prefill::ced_prefill(*sa, la, toks4, {true, 1, 2});
  require(ra_reset.completed &&
              span_eq(ra_reset.last_step.logits_bits,
                      std::span<const std::uint32_t>(saved_rb_logits)),
          "post-reset CED logits mismatch fresh session");
  assert_decoder_full_eq(block::detail::ModelAccess::decoder(*sa),
                         block::detail::ModelAccess::decoder(*sb));
}

void test_decoder_window_boundaries() {
  // NaN-poisoned SWA zero-read proof on all 20 decoder layers (Full 20,
  // Reindex 24/28/32/36, Reuse remaining 15) + W=128 and W=256 warm-up /
  // steady-state boundaries with layer-20 global KV bit-exact parity.
  decoder_group_contract_test::Fixture dec_fix;
  const std::vector<std::uint16_t> enc_res(4 * dec_fix.attention_shape().d, 0x3C00u);
  const std::array<std::uint32_t, 4> enc_pre{0x3F800000u, 0, 0, 0};
  {
    auto d20_ref = block::detail::DecoderGroupAccess::create(
        dec_fix.weights(), 8, dec_fix.attention_shape(),
        ffn_test::kI, ffn_test::kN, 12288);
    auto d20_zero = block::detail::DecoderGroupAccess::create(
        dec_fix.weights(), 8, dec_fix.attention_shape(),
        ffn_test::kI, ffn_test::kN, 12288);
    auto d20_poison = block::detail::DecoderGroupAccess::create(
        dec_fix.weights(), 8, dec_fix.attention_shape(),
        ffn_test::kI, ffn_test::kN, 12288);
    for (int i = 0; i < 2; ++i) {
      (void)d20_ref->step(enc_res, enc_pre);
      block::detail::DecoderGroupAccess::step_kv_only(*d20_zero, enc_res, enc_pre);
      block::detail::DecoderGroupAccess::step_kv_only(*d20_poison, enc_res, enc_pre);
      require(block::detail::DecoderGroupAccess::swa_valid_rows(*d20_zero) == 0,
              "kv_only must keep swa_valid_rows == 0");
    }
    block::detail::DecoderGroupAccess::fill_swa(*d20_poison, 0x7FC0u);
    for (std::size_t r = 0; r < 4; ++r) {
      (void)d20_ref->step(enc_res, enc_pre);
      const auto dz = d20_zero->step(enc_res, enc_pre);
      const auto dp = d20_poison->step(enc_res, enc_pre);
      require(span_eq(dz.residual_bf16, dp.residual_bf16) &&
                  dz.next_pre_bits == dp.next_pre_bits &&
                  block::detail::DecoderGroupAccess::swa_valid_rows(*d20_poison) == r + 1,
              "20-layer poisoned SWA leaked into replay");
    }
    assert_decoder_global_eq(*d20_ref, *d20_zero);
    assert_decoder_full_eq(*d20_zero, *d20_poison);
  }
  {
    const std::size_t skip = 2;
    const std::size_t win = 256;
    const std::uint32_t cap = static_cast<std::uint32_t>(skip + win + 1);
    auto dec_ref = block::detail::DecoderGroupAccess::create(
        dec_fix.weights(), cap, dec_fix.attention_shape(),
        ffn_test::kI, ffn_test::kN, 12288, 1);
    auto dec_poison = block::detail::DecoderGroupAccess::create(
        dec_fix.weights(), cap, dec_fix.attention_shape(),
        ffn_test::kI, ffn_test::kN, 12288, 1);
    for (std::size_t i = 0; i < skip; ++i) {
      (void)dec_ref->step(enc_res, enc_pre);
      block::detail::DecoderGroupAccess::step_kv_only(*dec_poison, enc_res, enc_pre);
    }
    block::detail::DecoderGroupAccess::fill_swa(*dec_poison, 0x7FC0u);
    for (std::size_t r = 0; r < win; ++r) {
      (void)dec_ref->step(enc_res, enc_pre);
      const auto dp = dec_poison->step(enc_res, enc_pre);
      for (std::uint16_t bits : dp.residual_bf16) {
        require((bits & 0x7F80u) != 0x7F80u, "W=128/256 replay nonfinite");
      }
      require(block::detail::DecoderGroupAccess::swa_valid_rows(*dec_poison) ==
                  std::min<std::size_t>(r + 1, 127),
              "W=128/256 replay swa_valid_rows mismatch");
      if (r == 127) {
        assert_decoder_global_eq(*dec_ref, *dec_poison);
      }
    }
    assert_decoder_global_eq(*dec_ref, *dec_poison);
    (void)dec_poison->step(enc_res, enc_pre);
    require(block::detail::DecoderGroupAccess::swa_valid_rows(*dec_poison) == 127,
            "post-W=256 decode swa_valid_rows must stay 127");
  }
}

void test_cancel_and_failure(const EnvCtx& ctx) {
  auto sc = ctx.make_session(8);
  auto lc = ctx.make_lookup();
  const auto toks6 = make_tokens(6);
  prefill::CedPrefillCallbacks cancel_cb{};
  cancel_cb.should_cancel = [](void*, std::uint32_t idx) { return idx == 3; };
  const auto rc =
      prefill::ced_prefill(*sc, lc, toks6, {true, 2, 2}, cancel_cb);
  require(rc.cancelled && !rc.completed && sc->valid() &&
              sc->next_position() == 3 &&
              rc.stats.skipped_tokens == 3 && rc.stats.replayed_tokens == 0,
          "cancellation state mismatch");

  auto sd = block::detail::DecoderGroupAccess::create(
      ctx.art.weights().decoder, 4, ctx.shape.decoder,
      ctx.shape.encoder.intermediate, ctx.shape.encoder.experts);
  std::vector<std::uint16_t> inf_res(4 * ctx.shape.decoder.d, 0x7C00u);
  std::array<std::uint32_t, 4> pre{0x3F800000u, 0, 0, 0};
  expect_throw<std::invalid_argument>(
      [&] { block::detail::DecoderGroupAccess::step_kv_only(*sd, inf_res, pre); },
      "kv-only must reject Inf residual");
  require(!sd->valid(), "failed kv-only must invalidate decoder");
}

void test_mxcsr_modes(const EnvCtx& ctx) {
  static constexpr std::array<unsigned, 8> kModes{
      0x1F80u, 0x3F80u, 0x5F80u, 0x7F80u, 0x9FC0u, 0xBFC0u, 0xDFC0u, 0xFFC0u};
  const unsigned saved = _mm_getcsr();
  auto s_off = ctx.make_session(8);
  auto s_on = ctx.make_session(8);
  auto s_ced = ctx.make_session(16);
  auto l_off = ctx.make_lookup();
  auto l_on = ctx.make_lookup();
  auto l_ced = ctx.make_lookup();
  try {
    for (std::size_t i = 0; i < kModes.size(); ++i) {
      const unsigned mode = kModes[i];
      const std::array<std::uint32_t, 1> short_tok{make_tokens(i + 1).back()};
      _mm_setcsr(mode);
      const auto r_off =
          prefill::ced_prefill(*s_off, l_off, short_tok, {false, 2, 1});
      require(_mm_getcsr() == mode, "default prefill mutated MXCSR");
      const auto r_on =
          prefill::ced_prefill(*s_on, l_on, short_tok, {true, 2, 1});
      require(_mm_getcsr() == mode, "short ced_prefill mutated MXCSR");
      require(r_off.completed && r_on.completed &&
                  span_eq(r_off.last_step.logits_bits, r_on.last_step.logits_bits),
              "short MXCSR parity mismatch");

      const auto long_toks = make_tokens(2);
      _mm_setcsr(mode);
      const auto r_ced =
          prefill::ced_prefill(*s_ced, l_ced, long_toks, {true, 1, 1});
      require(_mm_getcsr() == mode, "long ced_prefill mutated MXCSR");
      require(r_ced.completed, "long mxcsr run incomplete");
    }
  } catch (...) {
    _mm_setcsr(saved);
    throw;
  }
  _mm_setcsr(saved);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::filesystem::path ckpt, tables;
    std::string mode = "all";
    for (int i = 1; i + 1 < argc; i += 2) {
      const std::string arg = argv[i];
      if (arg == "--checkpoint") ckpt = argv[i + 1];
      else if (arg == "--engram-tables") tables = argv[i + 1];
      else if (arg == "--case") mode = argv[i + 1];
    }
    if (ckpt.empty() || tables.empty()) {
      throw std::invalid_argument("missing --checkpoint or --engram-tables");
    }
    const auto shape = df::test::artifact::test_shape();
    auto art = artifact::detail::ModelArtifactAccess::create(ckpt, shape);
    const EnvCtx ctx{*art, tables, shape};
    if (mode == "all" || mode == "short") {
      test_env_and_boundaries(ctx);
      test_short_exact_parity(ctx);
      test_cancel_and_failure(ctx);
    }
    if (mode == "all" || mode == "long_model") {
      test_long_replay_and_isolation(ctx);
    }
    if (mode == "all" || mode == "long_decoder") {
      test_decoder_window_boundaries();
    }
    if (mode == "all" || mode == "mxcsr") {
      test_mxcsr_modes(ctx);
    }
    if (mode != "all" && mode != "short" && mode != "long_model" &&
        mode != "long_decoder" && mode != "mxcsr") {
      throw std::invalid_argument("unknown --case: " + mode);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "df_ced_prefill_contract: " << e.what() << '\n';
    return 1;
  }
}
