---
id: P0085
title: CPU 真实文本剩余主热点优化与端到端收益
status: completed
created: 2026-11-30
updated: 2026-12-01
decisions: [D0061]
followups: []
---

## 意图

在 `session.step` 内以轻量分项计时定位一个剩余主热点，交付保持现有数值契约的 CPU 优化与真实文本端到端收益。优先复用输出行并行，单行乘法、归约与 scale 顺序遵守 [QUANT §5](../docs/QUANT.md#5-分组点积)。

## 验收

- [x] 按层/子层输出可关闭的分项计时，覆盖路由专家、共享专家、注意力投影/主体、mHC 与输出 head；根据实测选定首要热点。计时开关两侧结果相同，最终收益在关闭分项计时后测量。
- [x] 优化带默认关闭的运行时开关；所选组件及直接下游对已验证 scalar 逐位一致，复用现有 parity 与必要的 MXCSR 测试。
- [x] 黄金回归：受影响组件/直接下游 parity、`artifact.model_runner.test_shape` 四步消费、受影响真实权重短步。首选 `ratio1_full_block`；若改动落在 head/模型首尾，改用 `model_io` 等已有覆盖该路径的 spec。同一参照供开关两侧共享。
- [x] 固定既有 LUT 开启、3 worker、CPU 亲和和 `Hello world` 两 prompt＋两回喂，只切新开关，执行 AB/BA 两对。四次完整 logits、steps、token 和文本一致；开启侧 model 与外层墙钟的两次中位耗时均低于关闭侧，归档各次数据。各侧使用相同预热策略，记录新进程及共享页缓存条件。
- [x] 性能证据归 `bench/results/`，含版本、SHA、dirty、硬件、命令与开关两侧数字；复现入口回写 BUILD。

工作边界：本项负责实际热点的 quant/core/block、runner metrics 和 bench；P0086 负责 codec 与其测试。各树独立 build/scratch，checkpoint 只读共享；性能测量持有 `/tmp/dsv41fzp-benchmark.lock`，同机重测试与参照计算错峰。STATUS、BUILD 交叉段落在合入时协调，VERSION 由各次合并递增。

门禁按 D0061 结论 3–4 分层；以下为排期预算，不作为超时线：

| 时点 | 门禁/测量 | 大致代价 |
| --- | --- | --- |
| 每提交 | `check_repo --range <base>..HEAD --strict`＋受影响组件及直接下游定向；按 `-R`/`--case` 选取，长 golden 在收尾运行 | 目标 <2 分钟；选中用例实测超预算时记录实际耗时 |
| 热点选择 | 一次四步分项运行 | 估计 20–30 分钟 |
| P 收尾 | Debug/Release 全量各一次，包含小尺寸 golden | 历史约 104/70 分钟；见 [BUILD §3.3](../docs/BUILD.md#33-文本连续生成与-cpu-测量)，ENV-A、0.1.82+dirty |
| P 收尾 | 受影响组 ASan/UBSan | 暂按 5–30 分钟排期；artifact/模型组历史约 21/30 分钟，同上 |
| P 收尾 | 受影响真实短步，一次 ref 对照两侧 | `ratio1_full_block` 历史约 42 分钟；见 [P0084 数值证据](../bench/results/2026-11-27-p0084-product-lookup/README.md#正确性证据)；其他 spec 随选择实测 |
| P 收尾 | AB/BA 共四次四步性能运行 | 估计 80–100 分钟；依据 [P0084 ENV-A、0.1.83 实测](../bench/results/2026-11-27-p0084-text-lookup/README.md) |

预算不含首次构建；全量已覆盖的 golden 计一次。真实权重按受影响 spec 验收，沿用短步粒度。

## 证据

- 2026-11-30 · 工作树 · `artifact.model_runner.test_shape` · Release 四步 parity、计时开关与投影并行消费通过（392.70 s）；`scratch/p0085-validation/projection-four-step-release.log`。
- 2026-11-30 · 工作树 · 首尾/CLI/编译选项 Debug、Release 各 5/5，ASan/UBSan 4/4；注意力输入/输出投影 Release 4/4；`scratch/p0085-validation/profile-*-directed*.log`。

- 2026-11-30 · 工作树 · 四步真实归因 · 注意力投影 445.295 s / 模型 1105.050 s（40.30%）；选择投影行并行，见 [测量记录](../bench/results/2026-11-30-p0085-projection-parallel/README.md)。

- 2026-11-30 · 工作树 · `ratio1_full_block` 真实单步 · 同一参照对照投影开关两侧，128432 次比较通过（2527.9 s）；`scratch/p0085-validation/real-short.json`。

- 2026-11-30 · 工作树 · 固定 LUT/3-worker 的 AB/BA 四跑 · logits/steps/token/文本一致；墙钟中位数降低 26.51%、模型中位数降低 27.48%，见同目录 `abba-manifest.json`。

- 2026-11-30 · 工作树 · Debug/Release 全量各 225 项执行；首次各 224/225，encoder 合同隔离后两配置重跑通过。ASan/UBSan quant 11/11、core/artifact 19/19、encoder 合同 1/1；同目录 `validation.json`。

- 2026-12-01 · `0bb5a0a` · 投影/直接下游/首尾/CLI/构建定向 · Release 22/22（31.70 s），`check_repo --range 53a0e08..0bb5a0a --strict` E=0/W=0；`scratch/p0085-validation/implementation-commit-directed.log`。

## 收尾

- 验收或停止依据：数值、真实短步、端到端收益与回归验收通过；2026-12-01 用户批准合入。
- 知识处置：docs/BUILD.md §3.5/§7、docs/QUANT.md §8、docs/ATTENTION.md §2.2。
- 剩余义务：无。
