---
id: P0080
title: 真实权重最小模型运行器与首步全模型对照
status: completed
created: 2026-11-25
updated: 2026-11-26
decisions: [D0060, D0061]
followups: []
---

## 意图

从现有 checkpoint、Engram 三表与 token id 序列启动 CPU 模型，自动供行并连续输出 logits / 贪心 token。
复用 ModelSession、EngramLookup 与现有 ref，补齐生产权重绑定和可执行入口，将真实 token 接入完整模型数值链。
模型布局与格式按 docs/MODEL.md §2，数值验证链按 §4。

## 验收

- [x] 在 src/artifact 实现固定模型加载，经 include/df 的入口提供会话所需权重与 Engram 来源；按 checkpoint 名称、shape、dtype、区间绑定材料，完成规定的运行时转换。加载对象持有映射与转换缓冲，覆盖会话借用期；专家保留压缩表示，Engram 按行读取。
- [x] 在 src/program 提供 token-id CLI：输入 checkpoint、Engram 三表、token ids、容量与生成步数，自动组合 EngramLookup 与 ModelSession，输出每步位置、贪心 token 和可选 logits。输入合法性在入口处理；运行中模型求值失败则结束本次运行。内部组合复用既有校验与状态语义。
- [x] 一组小尺寸多步 parity 贯穿加载、自动供行、完整层序与输出，对照现有 ref；覆盖 ratio-2 完整组的产生与消费及贪心回喂。公共加载入口的 consumer / contract 复用该夹具，检查材料绑定、所有权与输入错误；CLI 保留协议冒烟。
- [x] 复用 tools/ckpt_check.py 与共享库，新增一个 model_runner spec：真实 token 从空状态经过全部主干权重，首步完整 logits 位模式与贪心 token 对照现有 ref；同次 C++ 运行继续回喂两个贪心 token，验证三步位置、输出与正常结束。后两步的数值状态正确性由小尺寸 parity 验收。
- [x] 黄金回归为上述小尺寸多步 parity 与 model_runner 首步真实对照；长 CTest 标记 golden，真实权重对照保持离线。验收报告记录输入、快照、Engram 工件、version / git_sha / dirty 与比较计数。
- [x] 按下述分层门禁收尾，更新 docs/BUILD.md 的运行和复现入口、docs/MODEL.md §4 覆盖边界及 plan/STATUS.md。

### 门禁与代价预算

以下为 ENV-A 上的排程预算；沿用 D0061 §结论 4。新门禁耗时在首轮记录，预算不是超时验收线。

| 时点 | 门禁 | 大致代价与依据 |
| --- | --- | --- |
| 每个实现提交 | check_repo --range；变更组件与直接下游定向测试，排除无关 golden；受影响长测用 --case 定向，必要时运行对应 golden | 测试目标 <2 分钟；按实际变更选例 |
| P 收尾 | Debug / Release 全量 CTest 各一次 | P0079 基线 220 项，各约 32 分钟（-j32）；顺序预留 65–80 分钟，另计新增测试与构建 |
| P 收尾 | 加载 / 运行器及模型组合的组级 ASan | P0078 模型组约 30 分钟；本项预留 30–60 分钟 |
| 首轮集成及收尾证据 | model_runner，单个 Release 执行器，Python 全模型首步参照只算一次 | 启动预算 15–50 小时，按 1–3 天排程；本次离线验收共 105745.6 s（29.37 小时），见 real-model-runner.json |

成本依据：docs/BUILD.md §7.7；scratch/p0076-decoder-forward-real.json、scratch/p0077-validation/real-encoder-forward.json、scratch/p0078-validation/gate-summary.json、scratch/p0079-validation/validation-summary.json。真实全模型预算是层组外推，实际 token 激活与全权重绑定可能改变代价。

本项新增真实权重绑定、转换与全模型接线，真实首步对照用于验收这条新增路径。既有层组数值实现沿用原验收，仅当修改其独立数值实现时补跑相应 spec。日常提交使用定向测试，昂贵对照由影响其结果的源码变更触发；收尾引用最终对应源码的有效结果。首轮先测加载及代表层成本，若完整对照明显超出预算，在调整验收前提交用户确认。

## 证据

- 2026-11-25 · 工作树 · `ctest --preset <cpu-release|cpu-debug|cpu-asan-core> -R '^artifact.model_runner.test_shape$'` · 三步完整 logits / 贪心 parity 三配置通过；scratch/p0080-validation/artifact-parity-{release,debug,asan}.log。
- 2026-11-25 · 工作树 · Debug / Release / cpu-asan-core 的 `artifact.model.contract`、`artifact.cli.smoke` · 各配置 2 项通过。
- 2026-11-25 · 工作树 · Debug 全量 223/223；Release 全量 222/223 加唯一失败项修正重跑通过；模型组 ASan 14/15 加该项重跑通过 · scratch/p0080-validation/gate-summary.json。
- 2026-11-25 · 工作树 · `scratch/p0080-validation/load_checkpoint <snapshot>` · 全模型权重绑定通过；成本与环境见 load-checkpoint.json、environment.json。
- 2026-11-25 · 工作树 · `df_model_run --tokens 3 --capacity 3 --generate 2`（完整命令见 scratch/p0080-validation/first-run-cost.json）· 真实三步运行与 logits/argmax 检查通过，首步数值对照另验。

- 2026-11-26 · 工作树 · `tools/ckpt_check.py model_runner --steps 3`（单 Release，环境与完整路径见 scratch/p0080-validation）· 129283 项通过；real-model-runner.json，参照源码与生产源码摘要核对一致。

## 收尾

- 验收或停止依据：全部验收项通过，2026-11-26 用户批准合入；实现 ff0ac45 与已验源码摘要一致，证据见 scratch/p0080-validation/final-source-manifest.json。
- 知识处置：docs/BUILD.md §3.1、§7.7；docs/MODEL.md §4。
- 剩余义务：无。
