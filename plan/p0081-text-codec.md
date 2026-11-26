---
id: P0081
title: 文本与聊天消息的 token 编码解码工具
status: completed
created: 2026-11-26
updated: 2026-11-26
decisions: [D0060, D0061]
followups: []
---

## 意图

在工具层把原始文本或文本聊天消息编码为 token ids，并将输出 ids 解码为文本，形成 token-id 运行器的输入与输出接口。
依据 docs/MODEL.md §5–6 的官方聊天编码与 tokenizer 工件，保持引擎只消费 token ids。
从已合入 main 独立开发；编码验收不依赖 P0080 的权重加载或模型求值结果。

## 验收

- [x] `tools/text_codec.py` 提供原始文本编码、文本聊天编码与 token-id 解码；编码输出支持 JSON 数组和逗号分隔格式，解码明确区分保留与跳过特殊 token。
- [x] 聊天支持 system/user/assistant 文本消息及历史 assistant 内容、reasoning 内容、生成前缀、thinking 模式与 reasoning effort。BOS/EOS 和特殊 token 的处理遵守官方文本规则；工具调用、图像及其他未支持输入在 CLI 边界给出明确错误。
- [x] 采用 `tokenizers==0.22.1` 与调用方指定的 tokenizer 工件，沿用 `tools/gen_engram_tables.py` 的加载方式；聊天规则在工具层实现，`third_party/reference/encoding/encoding.py`、`chat_template.jinja` 与样例只作仲裁。引擎不新增 tokenizer 依赖。
- [x] `tests/tools/test_text_codec.py` 用一组对照检查渲染字节、token ids、解码结果及必要 CLI 错误。优先采用适用的官方固定输出，其余用依据官方规则的独立期望；编码/解码往返仅作补充，不替代独立对照。样例覆盖空文本、中文/Unicode、多轮、thinking 开关和特殊 token。
- [x] 黄金回归为上述编码/解码对照与薄 CLI 协议检查，注册至现有测试体系；无需模型运行即可复现。
- [x] 按分层门禁收尾，更新 docs/BUILD.md 工具依赖、使用与复现入口，按需更新 docs/MODEL.md 编码覆盖及 plan/STATUS.md。

### 门禁与代价预算

按 D0061 §结论 3–4 执行；预算是 ENV-A 排程参考，不是超时验收线。新测试首次记录耗时，依赖安装与构建另计。

| 时点 | 门禁 | 大致代价与依据 |
| --- | --- | --- |
| 草案准备 | 编号、模板、4000 字符上限与 worktree 检查；check_repo | 秒至分钟级估计，不构建 |
| 每个实现提交 | check_repo --range；文本编码对照与 CLI 定向 | 目标 <2 分钟；新工具预计秒至分钟级，待首测 |
| P 收尾 | Debug / Release 全量 CTest 各一次，含本项黄金回归 | 既有 ENV-A 基线约 32 分钟/配置（-j32），顺序预留 65–80 分钟；新增测试另计 |
| P 收尾 | 受影响组的 sanitizer 适用性确认 | 本项为 Python 工具，无新增 C++ 组；不启动无关模型组 ASan。若实现引入 C++，启动前明确该组预算 |
| P 收尾 | 真实权重适用性确认 | 不改变模型数值路径，黄金回归不含真实权重；收尾记录此依据 |

全量成本来源：`scratch/p0079-validation/validation-summary.json` 与 `scratch/p0078-validation/gate-summary.json`（原工作树的 ENV-A 记录）。测试按一组对照与薄协议组织，不新增 HarnessTests 或测试替身自测。每提交不跑全量或模型真实对照。

### 并行安排

分支 `p0081-text-codec`，工作树 `/root/dsv41fzp-p0081-text-codec`，基线 `ba38fda`。本树独立使用 build/scratch；P0080 在原树继续验证。本项启动时与首个实现提交同步 active/STATUS，收尾和合入各按既有工作流执行。

## 证据

- 实现：`tools/text_codec.py`；独立字节/token ids/解码与 CLI 对照：`tests/tools/test_text_codec.py`（8 项），CTest 名 `tools.text_codec`。
- ENV-A，基线 `ba38fda`，引擎 `0.1.79+dirty`：Debug 构建通过；既有 tools 组 4/4、构建基线与编译标志 7/7 通过。新增黄金回归在 Debug/Release CTest 均通过，分别 1.02/1.01 秒；Python 3.12.8、tokenizers 0.22.1。CTest 日志：`build/{cpu-debug,cpu-release}/Testing/Temporary/LastTest.log`。
- 官方 `encoding/tests/test_output_2.txt` 纯文本字节手工仲裁通过；CTest 固定该期望且使用临时小词表，不读取官方镜像。

- 2026-11-26 · eb4f8bb · Debug/Release 全量 CTest · 均 221/221 通过，2157.46/2072.80 s；scratch/p0081-validation/ctest-{debug,release}-all.log。
- 2026-11-26 · P0080 合入基线 69915fa 与 eb4f8bb 组合 · tools.text_codec、artifact.model.contract、artifact.cli.smoke · 3/3 通过。

## 收尾

- 验收或停止依据：定向黄金回归与两配置全量 CTest 通过，2026-11-26 用户批准合入。纯 Python 文本工具未改变模型数值路径，无受影响 C++ sanitizer 组或真实权重 spec。
- 知识处置：docs/BUILD.md 已登记依赖、工具使用与定向测试入口。
- 剩余义务：无。
