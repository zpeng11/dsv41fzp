---
id: P0086
title: 纯文本 DSML 工具调用编解码闭环
status: completed
created: 2026-11-30
updated: 2026-12-01
decisions: [D0061]
followups: []
---

## 意图

扩展 `tools/text_codec.py`：将工具定义、assistant 调用历史与 tool 结果编码为文本/token，将完整 completion 解析为正文、推理内容、工具名与参数，供调用方消费。保持既有无工具输入的字节与 token 行为。参照来源为只读官方 `encoding/` 实现及冻结用例（[MODEL §6](../docs/MODEL.md#6-官方推理栈已收编third_partyreference)）。

## 验收

- [x] 编码支持工具定义、`assistant.tool_calls` 与 `role: tool` 结果，遵守官方 DSML 渲染与消息顺序语义；现有文本生成入口可消费编码结果。
- [x] 完整 completion 解析返回 `content`、`reasoning_content`、工具名与参数；CLI 增加最简解析入口。对照官方样例验证字节和参数语义，往返作为补充，覆盖调用方边界的必要错误输入。
- [x] 在现有 `tools.text_codec` 测试组内加入 DSML 正向对照和真实 codec CLI 消费，既有无工具字节/token 回归通过；官方镜像保持只读，生产 codec 自持实现。
- [x] 黄金回归：官方 DSML 冻结例对照＋既有 codec 回归＋`artifact.model_runner.test_shape` 小尺寸文本消费。数值影响面为零，真实权重门禁按 D0061 不触发，收尾记录此依据。

工作边界：本项负责 `tools/text_codec.py` 与 `tests/tools/test_text_codec.py`，保持 `text_generate.py`/runner 的执行协议；P0085 负责数值路径与 metrics。小用例并入现有测试，复用已有公共输入检查。各树 build/scratch 独立，收尾重测试避让 `/tmp/dsv41fzp-benchmark.lock` 的性能测量窗口；BUILD §7.5 文本工具段由本项更新，STATUS/VERSION 按各 P 串行合入协调。

门禁按 D0061 结论 3–4 分层；以下为排期预算，不作为超时线：

| 时点 | 门禁 | 大致代价 |
| --- | --- | --- |
| 每提交 | `check_repo --range <base>..HEAD --strict`＋`ctest --preset cpu-release -R '^tools\.text_codec$'` | 既有本地 CTest 成本约 0.3–1 秒；新增用例按秒级至 1 分钟排期，增量合计目标 <2 分钟 |
| P 收尾 | Debug/Release 全量各一次，含小尺寸 artifact golden | 历史约 104/70 分钟，见 [BUILD §3.3](../docs/BUILD.md#33-文本连续生成与-cpu-测量)，ENV-A、0.1.82+dirty |
| P 收尾 | `cpu-asan-core` 的 `^artifact\.` 组，复用已注册的三项消费接缝测试 | 历史约 21 分钟，见 [P0084 集成验证](../bench/results/2026-11-27-p0084-text-lookup/README.md#集成验证)，ENV-A、0.1.83 |

预算不含首次构建；artifact 黄金已含在全量内，不另跑一遍。局部开发复用 codec/CLI 对照，收尾才运行模型消费与 sanitizer。

## 证据

- `tests/tools/test_text_codec.py`：15 项通过；官方冻结例 1/2 字节、固定 token、工具结果排序、namespace、参数语义及真实 codec CLI 对照；非法分隔与深层 JSON 稳定拒绝。
- ENV-A、`0.1.84+dirty`、base `53a0e08`：真实 `text_generate.py --messages` 经无损合成词表消费 DSML 并调用小尺寸 `ModelArtifact`，生成一步通过；本地证据 `scratch/p0086-dsml-consumer.6gmY31/manifest.json`。
- Debug/Release 各覆盖 225/225：其余全量 224 项加最终 codec CTest 1 项，含 `artifact.model_runner.test_shape`；`cpu-asan-core` 的 `^artifact\.` 3/3 通过。日志、源码摘要与版本清单：`scratch/p0086-validation.38g33O/manifest.json`。
- `check_repo --range 53a0e08..HEAD --strict`：E=0/W=0。
- P0085 合入后的 `77aa01b`、ENV-A、`0.1.85`、clean：Debug/Release 的 codec＋artifact＋构建基线各 10/10，artifact ASan 3/3，DSML 经共享运行器生成一步通过；源码与原全量证据摘要一致。集成日志与清单：`scratch/p0086-integration.6kCkuw/manifest.json`。

## 收尾

- 验收或停止依据：四项验收验证通过；修改仅涉及文本编解码，数值影响面为零，按 D0061 不触发真实权重门禁。
- 知识处置：docs/BUILD.md §7.5 已更新输入、解析与 CLI 契约，docs/MODEL.md §6 已登记自持 DSML 实现与官方参照。
- 剩余义务：无。
