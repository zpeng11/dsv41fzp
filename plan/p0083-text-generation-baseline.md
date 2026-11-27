---
id: P0083
title: 真实短文本连续生成与 CPU 端到端基线
status: completed
created: 2026-11-27
updated: 2026-11-27
decisions: [D0061]
followups: []
---

## 意图

将现有文本编解码与模型运行器接成可复现的短文本生成入口，交付 CPU 时间、资源与热点基线。首轮分项测量供并行 P0084 选择优化重点；复用现有模型数值路径。

## 验收

- [x] 复用 `tools/text_codec.py` 的 encode/chat/decode 与 `src/program/model_runner.cpp` 的 prompt 消费和贪心回喂，提供简洁文本运行入口；正确区分 prompt 中间预测与生成 token，输出可复现的输入/输出 token 和解码文本。
- [x] 扩展既有模型运行器小尺寸夹具，覆盖至少两个 prompt token 与后续回喂位置，完整 logits 对照现有上一级参照；复用文本工具测试及必要的对外 CLI 用例。
- [x] 固定极短文本、checkpoint、tokenizer、容量和生成步数，完成真实权重文本闭环；保留输入、输出与复现命令。该运行作为功能和测量证据，组合数值验收由小尺寸 parity 承担。
- [x] 分开测量加载、prompt 消费、生成时间与峰值 RSS；以现有调用边界或轻量 profiling 拆出足以定位热点的计算与供行开销。测量计时与 oracle 计算分离，首轮结果先交给 P0084。
- [x] 固定输入与环境测 P0082 行并行开关两侧，记录 worker、亲和、冷热条件、背景负载及硬件；`bench/results/<日期-p0083主题>/` 包含方法、结果与 version/git_sha/dirty。
- [x] 黄金回归：既有文本编解码用例与扩展后的小尺寸多位置模型运行器 parity。按下表分层收尾，在 docs/BUILD.md 补入口、测量方法和成本，plan/STATUS.md 同步能力与终态。

### 门禁与代价预算

遵循 D0061 §结论 3–4；下表为 ENV-A 单轮排程预算，构建另计，新增用例首轮校准。测量预算含开关两侧；首轮证据仍适用时用于收尾，相关实现或条件改变时再测。

| 时点 | 门禁/交付 | 大致代价 |
| --- | --- | --- |
| 草案准备 | 模板、编号、worktree 与 check_repo | 秒至分钟级估计 |
| 每实现提交 | check_repo --range；文本/运行器及直接下游定向，长测选 --case | 目标 <2 分钟；历史文本工具约 1 秒 |
| P 收尾 | Debug、Release 全量 CTest 各一次，含黄金小尺寸测试 | 历史每配置约 32–40 分钟；顺序预留 65–80 分钟 |
| P 收尾 | 运行器受影响组 ASan/UBSan 一次 | 预留 30–60 分钟；历史模型组约 32.5 分钟 |
| 首轮及最终测量 | 极短真实文本、行并行开关两侧与分项基线 | 暂留 1–3 小时；历史三步 C++ 运行约 27 分钟，仅作排程参考 |

成本来源：原工作树 `scratch/p0080-validation/{gate-summary,first-run-cost,real-model-runner}.json` 与 P0081/P0082 收尾证据。历史记录不作为本项性能数字；冷启动、prompt 长度和负载变化由首轮测量校准。

本项黄金回归按工具接线的数值影响面选择，收尾记录依据。真实文本运行属于交付测量，不增加真实全模型多步 oracle 门禁。既有全模型首步参照首次生成约 29.4 小时，排查时可按 docs/BUILD.md §7.7 的来源指纹复用工件，每次仍执行当前 C++ 比较；参照重算成本不计引擎性能。必要 CLI 用例并入既有 suite。

### 并行安排

分支 `p0083-text-generation-baseline`，工作树 `/root/dsv41fzp-p0083-text-generation-baseline`，起点 `0335485`。本树负责文本接线、运行器测量与组合测试；P0084 分支 `p0084-cpu-hotspot-optimization` 负责 quant 热点。各树独立 build/scratch，冻结输入只读共享。正式性能测量独占重负载时段，另一树暂停大型编译、全量测试、ASan 与真实参照计算。

默认本项先合入；P0084 同步后使用同一测量入口验收端到端收益。STATUS、docs/BUILD.md 与 VERSION 在各自收尾/合入时串行整合。草案准备不占启动提交；启动关口批准后，首个实现提交同步 active/STATUS。

## 证据

- 2026-11-27 · `0335485+dirty` · `tests/tools/test_text_codec.py` · 10 tests 通过；`tools/text_generate.py` 文本入口协议与 CLI 边界。
- 2026-11-27 · `0335485+dirty` · `ctest -R '^artifact\.'`（Debug / Release / ASan）· 各 3/3，四步完整 logits 132 项比较与真实小尺寸文本 consumer 通过；默认四步 Release 重验通过。日志 `scratch/p0083-validation/artifact-{debug,release,asan}.log`、`artifact-default-release.log`。
- 2026-11-27 · `0335485+dirty` · Debug / Release 全量分组 CTest · 各 225/225（221 未改动组 + 3 artifact + 1 文本）；模型组 ASan `-R '^block\.model_(io|forward)(\.|$)'` 7/7。日志 `scratch/p0083-validation/{debug-unaffected,release-unaffected,asan-model}.log`。

- 2026-11-27 · `0335485+dirty` · `bench/p0083_text_baseline.py` · 两侧真实文本闭环成功，四步 logits / 输出 token / 解码文本相同；串行/3-worker 墙钟 1889.56/1281.23 s。方法、输入与环境见 [基线记录](../bench/results/2026-11-27-p0083-text-generation-baseline/README.md)，原始 manifest 在 `scratch/p0083-baseline-01/`。

- 2026-11-27 · `25ce32b` · Release 定向 `tools.text_codec|artifact.cli.smoke|artifact.model.contract` · 3/3；`check_repo.py --range 0335485..25ce32b --strict` · E=0 W=0。

## 收尾

- 验收或停止依据：六项验收通过。数值路径未改变，黄金回归采用现有上一级完整小尺寸四步 parity；真实文本运行提供功能与测量证据。实现提交 `25ce32b`，用户已批准提交与合入。
- 知识处置：docs/BUILD.md §3.3、§7.7；bench/results/2026-11-27-p0083-text-generation-baseline/README.md。
- 剩余义务：无。P0084 的查表优化端到端验收复用本项入口与固定输入。
