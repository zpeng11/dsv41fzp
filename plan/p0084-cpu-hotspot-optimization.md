---
id: P0084
title: CPU FP4 专家热点优化与端到端收益测量
status: completed
created: 2026-11-27
updated: 2026-11-27
decisions: [D0061]
followups: []
---

## 意图

以 FP4 专家投影为首选热点，在既有 scalar 契约下交付 CPU 优化路径与局部、端到端开关对照。与 P0083 并行开发，利用其首轮分项测量确认热点与投入重点。

## 验收

- [x] 从 `src/quant/compute.cpp`、`linear.cpp`、`expert.cpp` 共用调用链实现 FP4 专家投影优化，普通与 construction-bound 入口均接入；保留生产 scalar 参照与默认关闭的运行时开关，复用既有行并行。
- [x] 保持 docs/QUANT.md §5 的逐步舍入、scale 顺序、特殊值及现有浮点环境契约。实现技术由测量与等价性决定，优化数值直接对照生产 scalar。
- [x] 扩展现有 expert/linear 数值 parity 与必要 environment 用例，覆盖开关两侧、普通/bound 入口和直接下游生产组合；复用既有对外边界检查。
- [x] 黄金回归为上述小尺寸 parity、直接下游组合及 `ratio1_full_block` 真实单步。一次上级参照供 scalar/优化两侧比较，执行器须实际触发优化；bound 调用差异由小尺寸组合覆盖。若形成独立数值路径，按影响面确认验收调整。
- [x] 固定输入测代表形状微基准，并复用 P0083 短文本入口完成端到端开关对照；比较时固定行并行 worker 等其余配置。输出逐位一致，收益或退化如实记录，优化针对的代表形状须有可复现收益，不预设倍数。
- [x] `bench/results/<日期-p0084主题>/` 记录方法、硬件、亲和、冷热条件、负载与 version/git_sha/dirty；按下表收尾，更新 docs/QUANT.md 或 docs/FFN.md 实现事实、docs/BUILD.md 开关入口及 plan/STATUS.md。

### 门禁与代价预算

遵循 D0061 §结论 3–4；下表为 ENV-A 单轮排程预算，构建另计，新增用例首轮校准。真实对照与测量预算均含开关两侧；首轮证据仍适用时用于收尾，相关实现或条件改变时再跑。

| 时点 | 门禁/交付 | 大致代价 |
| --- | --- | --- |
| 草案准备 | 模板、编号、worktree 与 check_repo | 秒至分钟级估计 |
| 每实现提交 | check_repo --range；expert/linear 及直接下游定向，长测选 --case | 目标 <2 分钟；P0082 expert 定向约 42 秒 |
| P 收尾 | Debug、Release 全量 CTest 各一次，含黄金小尺寸测试 | 历史每配置约 32–40 分钟；顺序预留 65–80 分钟 |
| P 收尾 | expert 与直接下游组 ASan/UBSan 一次 | 预留 5–20 分钟；历史 bound 组约 12.5 分钟 |
| 首轮集成及最终有效证据 | ratio1_full_block 单步，一次参照供开关两侧 | 预留 45–75 分钟；P0082 实测约 42.5 分钟 |
| 性能交付 | 微基准；P0083 固定短文本端到端对照 | 微基准 10–30 分钟；端到端暂留 1–3 小时，按 P0083 首轮测量校准 |

成本来源：docs/BUILD.md §7.7、P0082 门禁与收尾证据、原工作树 `scratch/p0080-validation/first-run-cost.json`。历史数据是排程依据，不作为本项性能结果。

真实对照按优化路径影响面选择代表 spec，收尾记录选择依据；同一参照共享给开关两侧。昂贵证据仅在相关实现、输入或依赖变化影响结果时重跑。全模型首步参照首次生成历史约 29.4 小时，不纳入本项固定门禁；覆盖共用路径后不默认遍历全部 FFN spec。必要环境用例并入已有 suite，按 D0061 维持最低充分证据。

### 并行安排

分支 `p0084-cpu-hotspot-optimization`，工作树 `/root/dsv41fzp-p0084-cpu-hotspot-optimization`，起点 `0335485`。本树负责 quant 内核及其测试；P0083 分支 `p0083-text-generation-baseline` 负责文本、profiling 和端到端入口。可先推进 FP4 候选的等价性与微基准，首轮 profiling 后集中投入；如需转向另一组件，先确认 P 的验收调整。

各树独立 build/scratch，冻结输入只读共享；正式性能测量时另一树暂停大型编译、全量测试、ASan 与真实参照计算。P0083 先合入，本项同步 main 后完成最终受影响验证及端到端对照；相关实现未变的昂贵证据可沿用。STATUS、docs/BUILD.md 与 VERSION 串行整合。启动关口批准后，首个实现提交同步 active/STATUS。

## 证据

- 2026-11-27 · 工作树实现 · `tests/quant/test_{compute,linear,expert}_parity.py` · scalar 直接对照查表；量化 ASan 定向 13/13，最终 parallel 调整后复测通过。
- 2026-11-27 · 工作树实现 · `core.{moe,full_moe,ffn}` 定向 · Release 7/7、ASan/UBSan 7/7；`block.ratio1_block.scalar.*` 2/2。日志与源码溯源：`scratch/p0084-validation/`。
- 2026-11-27 · `ratio1_full_block` 真实单步 · scalar/lookup 共享一次上级参照，128432 次比较通过，2532.3 秒；`scratch/p0084-validation/ratio1-real.json`，固定 3 worker。
- 2026-11-27 · Debug/Release 全量 CTest · 各分段 1–35、36–225，各 225 项通过；`tools.text_codec` 补入既有 `tokenizers==0.22.1` 环境后两配置重测通过。日志：`scratch/p0084-validation/{debug,release}-{full,full-remaining,text-codec}.log`。
- 2026-11-27 · 微基准 · [测量](../bench/results/2026-11-27-p0084-product-lookup/README.md)：模型代表形状固定 worker 下 lookup/scalar 稳态耗时比 0.580–0.589，48 对进程内与 96 次跨进程检查通过。复现：`bench/run_p0084_product_lookup_bench.sh`。

- 2026-11-27 · `5683e72` 同步 P0083 · Release 定向 24/24、Debug artifact/text 4/4、artifact ASan 3/3；`scratch/p0084-integration/` 保存日志与开关环境。其余全量、量化/下游 sanitizer 与真实单步依赖未变，沿用前轮证据。
- 2026-11-27 · `8a7d778` · [端到端测量](../bench/results/2026-11-27-p0084-text-lookup/README.md) · 固定 3-worker、四步完整 logits/token/text 相同，scalar/lookup 墙钟 1269.555/1147.313 s。

## 收尾

- 验收或停止依据：全部验收通过；2026-11-27 用户批准 P0084 合入。共用 FP4 路径以 `ratio1_full_block` 真实单步覆盖，普通/bound 差异由小尺寸组合覆盖。
- 知识处置：docs/QUANT.md §9 的实现事实，docs/BUILD.md §3.4 的开关、测量与复现入口。
- 剩余义务：无。
