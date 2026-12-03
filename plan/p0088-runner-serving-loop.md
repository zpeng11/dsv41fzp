---
id: P0088
title: 常驻模型运行器、确定性采样/早停与最小 OpenAI 兼容服务闭环
status: active
created: 2026-12-02
updated: 2026-12-02
decisions: [D0061, D0065]
followups: []
---

## 意图

为 `df_model_run` 增加 `--serve-stdio` 常驻 NDJSON 协议、确定性采样（`temperature`/`top_p`/`top_k`/`seed`）与 EOS 早停，并在 `serve/` 落地零新增依赖的最小 OpenAI 兼容 `/v1/chat/completions`（含非流式/SSE 流式、`reasoning_content` 与经 `tools/text_codec.py` 的 DSML `tool_calls`）及 `/health`、`/metrics` 监控入口。复用已完成的模型前向与 DSML codec，分摊 41.5 s 冷加载并打通交互式评测与监控，零数值核改动。

## 验收

- [ ] `df_model_run`（与 `df_model_runner_exec` 共享 `src/program/model_runner.h`）实现 D0064 的 `--serve-stdio`（`df_model_run.stdio/1`）：启动一次加载 `ModelArtifact` 并输出 `ready`（含 `df_use_version_info` 版本/SHA/dirty）；支持 `ping`、`reset`、`generate`（`reset:true/false` 会话重置与续跑）、`cancel` 非阻塞中止、`shutdown`/EOF 退出及输入/运行期错误隔离。既有一次性 CLI 与 `df_model_run.metrics/1` 保持逐位兼容。
- [ ] `src/program/sampler.h` 实现确定性采样与 `stop_token_ids` 早停：`temperature=0`（及 `top_k=1`）直通 `result.greedy_token` 保持逐位一致；`temperature>0` 按 D0064（FP64 缩放、降序分数/升序 id 排序、`top_k`/`top_p`、`SplitMix64`）与独立 Python 参照逐 token 一致；命中 `stop_token_ids` 立即停步不回喂；保留 `--trace`/IPC `extensions` 与 `ModelArtifact` 非破坏扩展接缝。
- [ ] `serve/` 落地纯标准库 HTTP/SSE 服务（仅复用 `tools/text_codec.py` 与已锁定 `tokenizers==0.22.1`）：支持 `POST /v1/chat/completions`（流式/非流式、`reasoning_content`、DSML `tool_calls` 完整与截断处理、文本 `stop` 序列截断+取消、非法输入 HTTP 400、单序列队列背压 HTTP 429）、`GET /v1/models`、`GET /health`（无阻塞）与 `GET /metrics`（JSON/Prometheus）。
- [ ] 可选兼容透传：`tools/text_generate.py` 保持既有参数与输出契约不变，并支持显式开启 `--stop-on-eos` 与采样参数。
- [ ] 黄金回归：`tests/artifact/` 新增常驻协议/采样/早停测试（覆盖小尺寸 `df_model_runner_exec` 真实前向、贪心逐位等价、采样对照、取消与错误恢复）+ `serve/` 协议/SSE/DSML/监控单元与小尺寸端到端测试 + 既有 `tools.text_codec`、`artifact.cli.smoke`、`artifact.model_runner.test_shape` 回归；全量 Debug/Release CTest 及 `cpu-asan-core` 的 `^artifact\.` 组通过。数值核影响面为零，按 D0061 不触发真实权重 Python 参照门禁。

工作边界：本项仅修改 `src/program/`、`serve/`、`tools/text_generate.py`、新增 `tests/artifact/` 协议测试与 `serve/` 测试，并在 `tests/CMakeLists.txt`、`tests/artifact/CMakeLists.txt` 尾部追加注册；不触碰 W1（`src/platform/`、`src/quant/`、`src/attn/`、`src/block/`）与 W3（`plan/decisions/d0062*`、`bench/prompts/`、`tests/` golden 拆分及 `test_model_artifact.py`）。`docs/BUILD.md`、`plan/STATUS.md`、`VERSION` 在合入关口串行协调。详细协议与边界见 `scratch/p0088-boundary-design.md`。

门禁按 D0061 分层（排期预算，不作超时线）：

| 时点 | 门禁 | 预期代价 |
| --- | --- | --- |
| 每提交 | `check_repo --range <base>..HEAD --strict` + `serve.*`、`tools.text_codec`、`artifact.cli.smoke`、新增 `artifact.serve_stdio` 定向 CTest | 秒级（<30 s），远低于 2 分钟目标 |
| P 收尾 | Debug/Release 全量 CTest（优先待 W3 拆分合入后并行执行）+ `cpu-asan-core` `^artifact\.` 组 | 遵循 D0061 收尾门禁；零真实权重 Python 参照 |

## 证据

- 待启动关口批准后执行并回填。

## 收尾

- 验收或停止依据：待完成
- 知识处置：待完成（预期更新 `docs/BUILD.md` §3.1/§3.3/§7.5）
- 剩余义务：待完成
