---
id: P0096
title: CED 编码器预填充与解码器 SWA 有界重放（DF_CED_PREFILL）
status: active
created: 2026-12-07
updated: 2026-12-08
decisions: [D0061, D0062, D0069]
followups: []
---

## 意图

在 `src/prefill/`（`df_prefill`）与 `include/df/prefill/` 落地 [MODEL §2.8–2.9](../docs/MODEL.md#28-ced-与-mhc残差流) 的 CED 编码器预填充与解码器 SWA 有界重放（`K-C1`、`K-A5` 解码侧），以默认关闭开关 `DF_CED_PREFILL=1` 将长提示词主体预填充降至编码器 0–19 + 层 20 KV-only 投影（~8B 激活），仅末尾 `W = 128` token 重放解码器 20–39，在保证短提示词逐位一致与长上下文质量门禁通过的前提下将长提示词预填充耗时近似减半。

## 验收

- [ ] **模块化实现与接缝（按 [D0069](decisions/d0069-ced-prefill-bounded-replay.md)）**：新增 `include/df/prefill/ced_prefill.h`、`src/prefill/`（`df_prefill`）及分块预填充驱动；经私有 friend 接缝（`P0095` 合入后）为 `DecoderGroupSession` / `ModelSession` 接入层 20 KV-only 投影步（`hc_pre → attn_norm → ratio1_kv`）与重放感知 `swa_valid_rows`（`r = 0..W-1` 前置 `127 - local_rows` 个 `-1` 无效槽，不读未写入槽），在 `df_model_run`（CLI 与 `--serve-stdio`）接入默认关闭开关 `DF_CED_PREFILL=1`（及可选 `DF_CED_REPLAY_WINDOW`、`DF_CED_CHUNK_SIZE`），不修改既有 `include/df/{attn,core,quant,block}/*.h` 公开契约；启用 `routing` trace 时自动走完整 40 层。
- [ ] **小尺寸结构、位精确与安全验证（`tests/prefill/`，0 Python 推理）**：
  - `L <= W`（含 `L = 1, 2, W` 与 `reset=false` 续接）：`DF_CED_PREFILL=1` vs 默认 40 层 C++ 完整 logits、编码器/解码器状态与八模式 MXCSR 逐位一致；
  - `L > W`（含 `W = 1, 4, 128, 256`）：编码器 0–19 全状态及层 20 全部 `0..L-1` 槽 `main_packed/scales`、`index_packed/scales` 相对 40 层 C++ 逐位一致；验证重放起点 `-1` 局部无效槽掩码、非初始化 SWA 槽零读取、满窗无缝衔接 decode、chunk 取消与失败失效原子性。
- [ ] **真实权重受控质量门禁（`bench/quality_gate.py`，D0062 分钟级门禁，0 Python 推理）**：支持 `extensions.logits.start_step` 对齐、post-warmup continuation NLL 与 AB/BA 复用；按用户确认的减负方案，在真实 checkpoint 上验证短提示词 `short_text_hello`（`L <= W`）完整 logits 逐位一致（`max_abs == 0`、`cosine == 1.0`、`greedy_agreement == 1.0`），并验证 `L > W` 受控切片（`code_cpp_algorithm`，`L=16, W=4`）`non_finite == 0`、continuation NLL 与 logits 相似度及 `reset: true` 后逐位一致，归档至 `bench/results/<日期>-p0096-ced-prefill/`；全长 608 tok `chat_dsml_tools` 与 5,339 tok `long_context_needle_4k`（默认 `W=128`）质量门禁登记为剩余义务，待后续批量 prefill / GPU 后端落地后执行。
- [ ] **真实权重受控 AB/BA 性能实测**：持双独占锁于 ENV-A 58 核（`0.1.95` + P0094/P0095）按 AB/BA（`DF_CED_PREFILL=0/1/1/0`）测量 `code_cpp_algorithm` 受控长于窗口切片（`L=16, W=4, max_new=4`），验证 `prompt_seconds` 加速 `>= 1.65×` 且跳过前缀单 token 显著低于 40 层、decode 无退化，归档至 `bench/results/<日期>-p0096-ced-prefill/`（含 `version`、`git_sha`、`dirty` 与硬件环境）。
- [ ] **黄金回归**：`prefill.*`、全量 Debug/Release CTest、`cpu-asan-core` 覆盖 `^(prefill\.|block\.|artifact\.)` 零泄漏/零 UB，以及 `python3 tools/check_repo.py --strict` 零错误。

## 证据

待实现后填充。

## 收尾

- 验收或停止依据：待定
- 知识处置：待定
- 剩余义务：待定
