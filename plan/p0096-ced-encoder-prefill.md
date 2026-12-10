---
id: P0096
title: CED 编码器预填充与解码器 SWA 有界重放（DF_CED_PREFILL）
status: completed
created: 2026-12-07
updated: 2026-12-10
decisions: [D0061, D0062, D0069]
followups: []
---

## 意图

在 `src/prefill/`（`df_prefill`）与 `include/df/prefill/` 落地 [MODEL §2.8–2.9](../docs/MODEL.md#28-ced-与-mhc残差流) 的 CED 编码器预填充与解码器 SWA 有界重放，以默认关闭开关 `DF_CED_PREFILL=1` 将长提示词前缀降至编码器 0–19 + 层 20 KV-only 投影，仅末尾 `W` token 重放解码器 20–39，保持短提示词逐位一致并显著压低长提示词预填充耗时。

## 验收

- [x] **模块化实现与接缝（[D0069](decisions/d0069-ced-prefill-bounded-replay.md)）**：新增 `include/df/prefill/ced_prefill.h` 与 `src/prefill/`（`df_prefill`）；经私有 friend 接缝为 `DecoderGroupSession` / `ModelSession` 接入层 20 KV-only 步、`reset()` 清零 `swa_valid_rows` 与重放感知前置 `127 - local_rows` 个 `-1` 槽；在 `df_model_run` 接入默认关 `DF_CED_PREFILL=1`（及 `DF_CED_REPLAY_WINDOW`/`DF_CED_CHUNK_SIZE`），不改既有 `include/df/{attn,core,quant,block}/*.h`，启用 `routing` trace 自动回退 40 层。
- [x] **小尺寸结构与位精确验证（`tests/prefill/`，0 Python 推理）**：`L <= W`（含 `1, 2, W`、`reset=false` 与 8 态 MXCSR）逐位一致；`L > W`（含 `W = 1, 4, 128, 256`）编码器 0–19 与层 20 全部槽逐位一致，覆盖 `-1` 掩码、20 层 SWA 槽注 NaN 零读取、满窗衔接 decode、取消、失败原子性与 `reset()` 后逐位一致。
- [x] **真实权重受控质量门禁（D0062 分钟级门禁，0 Python 推理）**：`bench/quality_gate.py` 支持 `start_step` 对齐、post-warmup continuation NLL 与 AB/BA 复用；依用户确认方案在真实权重验证 `short_text_hello` 逐位一致（`max_abs=0, cosine=1.0`）及 `code_cpp_algorithm` 受控切片（`L=16, W=4`）`non_finite=0` 与 `reset: true` 后逐位一致；全长 608 tok DSML 与 5,339 tok needle（默认 `W=128`）门禁记入剩余义务。
- [x] **真实权重受控 AB/BA 实测**：ENV-A 58 核（`0.1.95` + P0094/P0095）持双独占锁测 `code_cpp_algorithm`（`L=16, W=4, max_new=4`），`prompt_seconds` 加速 `>= 1.65×` 且 decode 无退化，归档至 `bench/results/2026-12-10-p0096-ced-prefill/`。
- [x] **黄金回归**：`prefill.*`、全量 Debug/Release、`cpu-asan-core`（`^(prefill\.|block\.|artifact\.)`）零泄漏/零 UB，`check_repo.py --strict` 零错误。

## 证据

- 2026-12-09 · `6201086`（rebase 前基线）· `ctest --preset cpu-release -j 16` · 320/320 通过（1672.49 s）
- 2026-12-09 · `6201086` · `ctest --preset cpu-debug -j 16` · 320/320 通过（6595.69 s）
- 2026-12-09 · `6201086` · `ctest --test-dir build/cpu-asan-core -R '^(prefill\.|block\.|artifact\.|core\.compile_flags$)' -j 16` · 84/84 通过（零泄漏/零 UB）
- 2026-12-10 · `352b754`（rebase `0.1.95`）· `ctest --test-dir build/cpu-release -R '^(prefill\.|artifact\.(session_reset_init|serve_stdio\.)|kernels\.avx512_|block\.(model_forward|encoder_group|decoder_group)\.contract|tools\.quality_gate$|bb\.(version|compile_flags)$)'` · 24/24 通过
- 2026-12-10 · `ed387f2` · `ctest --test-dir build/cpu-release -R '^tools\.quality_gate$'` · 1/1 通过（505.50 s，含 AB/BA 复用等价性单测）
- 2026-12-10 · `658edbf` · `cpu-debug` 4/4（1603.14 s，`prefill.ced_prefill.contract.{short,long_model}` + `decoder_group.contract` + `bb.compile_flags`）与 `cpu-asan-core` 3/3（2091.69 s，`prefill.ced_prefill.contract.short` + `decoder_group.contract` + `core.compile_flags`）通过
- 2026-12-10 · `658edbf` · `bench/p0096_ced_prefill_bench.py` 归档至 `bench/results/2026-12-10-p0096-ced-prefill/` · `short_text_hello` 逐位一致 PASS（`dirty=false`）；`L=16/W=4` 58 核 AB/BA `prompt_seconds` 230.561→88.915 s（2.59×，前缀 2.79 s/tok，decode 47.170→45.099 s），`non_finite=0`；同基线 `L=8/W=2` 验证 `reset: true`（0.32 ms）后逐字节一致

## 收尾

- 验收或停止依据：五项验收（含用户确认的 D0062 分钟级受控门禁）全通过；全量 Release/Debug 320/320、ASan 84/84 与 rebase 后三配置复验全绿，58 核实测提速 2.59×。
- 知识处置：已更新 `docs/BUILD.md` §3.1/§4，测量归档于 `bench/results/2026-12-10-p0096-ced-prefill/`。
- 剩余义务：待后续批量 prefill / VNNI / GPU 后端落地后，于默认 `W=128` 补跑 608 tok `chat_dsml_tools` 与 5,339 tok `long_context_needle_4k` 全量质量门禁（`DF_CED_PREFILL` 保持默认关闭）。
