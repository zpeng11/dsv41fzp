---
id: P0092
title: D0062 质量门禁工具链、服务前缀续跑与 Anthropic API 兼容
status: completed
created: 2026-12-04
updated: 2026-12-04
decisions: [D0061, D0062, D0064]
followups: []
---

## 意图

落地面向 [D0062](decisions/d0062-cpu-accel-verification-chain.md) Tier B2 的纯标准库质量门禁评测工具 `bench/quality_gate.py`，并在 `serve/` 补齐多轮会话前缀缓存增量续跑与 `POST /v1/messages`（Anthropic Messages API 兼容），使后续 VNNI（`K-E6`）与 CED prefill 具备自动化 C++ 关/开质量门禁与完整服务接口。零数值核改动（D0062 Class C）。

## 验收

- [x] **自动化质量门禁（`bench/quality_gate.py`）**：消费冻结 [bench/prompts/manifest.json](../bench/prompts/manifest.json)，对比 `--baseline-env` 与 `--candidate-env`，支持 `--categories`/`--prompt-ids`/`--max-prompt-tokens`/`--max-new-tokens`；token/needle/DSML 复用 `--serve-stdio`，logits/NLL 自动探测 `ready.capabilities` 支持 `logits` 扩展或回退 CLI `--logits`；输出贪心一致率、top-1 匹配率、logits 最大绝对/相对误差与余弦相似度、NLL/PPL 偏差、needle 命中率、DSML 解析率及带版本/指纹的判定报告。
- [x] **前缀缓存增量续跑（`serve/`）**：在 `ChatService` 维护最近会话已消费 `token_ids` 历史；新请求严格扩展该前缀且容量允许时发 `reset: false` 仅喂增量后缀，不命中/异常/取消安全回退 `reset: true`；`/metrics`（JSON/Prometheus）暴露 `prefix_cache_hits`、`prefix_cache_misses`、`prefix_cache_tokens_reused`。
- [x] **Anthropic Messages API（`serve/anthropic_api.py` + `serve/server.py`）**：支持 `POST /v1/messages`（`system`、多模态拒绝边界、`thinking`、`tool_use`/`tool_result` ⇄ DSML、`stop_sequences`、非流式与 Anthropic SSE 事件流、断连取消与 Anthropic 错误 JSON），零新增第三方依赖。
- [x] **自测与黄金回归（0 Python 全模型推理）**：`tests/tools/test_quality_gate.py`、`serve/test_serve.py` 与 `serve/test_anthropic_api.py` 在小尺寸 `df_model_runner_exec` 覆盖零误差同侧、人工扰动判 fail、前缀续跑与全量重算逐 token 一致、Anthropic 协议/流式/工具往返；`serve.*`、`tools.{bench_prompts,text_codec,quality_gate}` 及全量 Debug/Release CTest 通过，`check_repo --strict` 零错误。

## 证据

- **定向回归（`cpu-release`）**：`ctest --preset cpu-release -R '^(serve\.|tools\.(bench_prompts|text_codec|quality_gate))'` 5/5 通过（`tools.bench_prompts` 0.16 s、`tools.text_codec` 2.16 s、`serve.anthropic` 65.92 s、`serve.unit` 76.64 s、`tools.quality_gate` 220.93 s），含小尺寸 `df_model_runner_exec` 同侧零误差 PASS、logits 扰动 FAIL、SHA-256 完整性、前缀续跑与 `reset=True` 逐 token 一致及 Anthropic 非流式/SSE/工具/断连取消。
- **全量回归（`cpu-release` / `cpu-debug`，`-j 12`）**：Release 309/309 通过（1699.05 s），Debug 309/309 通过（4529.91 s）。
- **仓库检查**：`python3 tools/check_repo.py --repo /root/dsv41fzp-p0092 --range 82c9f98..HEAD --strict` 输出 `E=0 W=0`。

## 收尾

- 验收或停止依据：D0062 Class C 零数值核变更；`bench/quality_gate.py`、`serve/` 前缀续跑与 `POST /v1/messages` 四项验收全部满足，定向与全量 Debug/Release 309/309 CTest 及 `--strict` 检查通过。
- 知识处置：实现契约记录于本条目与代码注释，零新建 docs 页或数值规格变更；`docs/` 入口补充可在后续合入或专项统一收口。
- 剩余义务：待合入 `main`（合入时按规则递增 `VERSION`）。
