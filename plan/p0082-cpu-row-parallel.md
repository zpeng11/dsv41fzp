---
id: P0082
title: CPU FP4 专家矩阵投影的可切换行级并行
status: completed
created: 2026-11-26
updated: 2026-11-26
decisions: [D0060, D0061]
followups: []
---

## 意图

为 CPU FP4 专家矩阵投影增加输出行并行，保留串行路径与逐位结果，测量两侧成本。
仅优化 src/quant/expert.cpp 的矩阵投影算子；数值契约与验证链见 docs/QUANT.md、docs/FFN.md 与 docs/MODEL.md §4。
从已合入 main 独立开发，不改变 P0080 正在使用的执行器与 Python 参照。

## 验收

- [x] 普通 `linear` 与 construction-bound `linear_core` 的 FP4 投影均可按输出行并行；每行复用 `expert_grouped_dot` / `detail::expert_grouped_dot_core`，保持行内归约、scale、舍入及 BF16 输出规则。串行路径保留，不扩展 FP8、attention 或跨专家调度。
- [x] 提供运行时开关与 worker 数配置，默认串行；分发保持私有，通过必要 CMake 接线接入生产调用链。复用既有只读输入与分行输出，不增加每线程权重副本或重复参数校验。
- [x] 保持公共入口的结果、失败与浮点环境语义；覆盖 worker 生命周期、非整除分片及并行资源创建失败的处理。行 core 保持既有纯整数实现，环境验收明确调用线程与 worker 的实际覆盖，不为内部调度器新建公共入口或契约套件。
- [x] 扩展 `tests/quant/test_expert_parity.py` 和直接下游已有夹具，以已验证串行 scalar 为并行路径参照；同一输入检查开关两侧、多 worker 与分片边界的逐位结果。普通与 bound 两种调用方式均须实际经过并行分发，复用既有必要 environment 用例。
- [x] 黄金回归为上述小尺寸 parity、直接下游组合与最小真实权重短步对照。真实入口优先 `ratio1_full_block` 单步，确认普通路径启用并行；bound 路径由小尺寸生产组合验收。若实现产生不能由同一分发覆盖的独立 bound 数值路径，按影响面补 `encoder_forward`，调整验收与预算先确认。
- [x] 真实对照复用 `tools/ckpt_check.py` 与现有 spec，一次参照服务串行/并行执行器，不新增整模型对照。所选执行器须实际触发并行路径。
- [x] 同输入、代表性矩阵形状测量开关两侧，记录耗时、worker 数、硬件与 version/git_sha/dirty。`bench/results/<日期-主题>/` 收录可复现命令与结果；性能论断以测量为据，不预设加速倍数。
- [x] 按分层门禁收尾，更新 docs/QUANT.md 或 docs/FFN.md 的相关实现事实、docs/BUILD.md 的开关与复现入口及 plan/STATUS.md。

### 门禁与代价预算

按 D0061 §结论 3–4 分层；以下是 ENV-A 排程预算，不是超时验收线。新增测试与测量首轮记录耗时，构建另计。

| 时点 | 门禁 | 大致代价与依据 |
| --- | --- | --- |
| 草案准备 | 编号、模板、字符上限与 worktree 检查；check_repo | 秒至分钟级估计，不构建 |
| 每个实现提交 | check_repo --range；expert 及直接下游定向，长测按 --case 选择 | 目标 <2 分钟；不每次重复全量、多配置全矩阵 |
| P 收尾 | Debug / Release 全量 CTest 各一次，含黄金小尺寸测试 | 既有 ENV-A 基线约 32 分钟/配置（-j32），顺序预留 65–80 分钟；新增测试另计 |
| P 收尾 | expert 与直接下游受影响组 ASan/UBSan 一次 | 暂留 5–20 分钟估计，首轮校准；不跑整模型 sanitizer 组 |
| 首轮集成及收尾证据 | ratio1_full_block 真实单步，参照共享给开关两侧 | 历史实测 2,524 秒，约 42 分钟；本项预留 45–75 分钟，新增执行器开销待实测 |
| P 收尾 | 代表形状串行/并行性能测量 | 暂留 10–30 分钟估计；非每提交固定门禁 |

成本来源：docs/BUILD.md §7.7（ENV-A、引擎 0.1.69 的 spec 测量）；全量预算参照原工作树 `scratch/p0079-validation/validation-summary.json` 与 `scratch/p0078-validation/gate-summary.json`。历史数字不是本项实测结果。

新并行路径按数值影响面执行最小真实短步验证；行内不变不替代分发与接线验收。共用分发由代表 spec 覆盖，其余调用差异由小尺寸组合覆盖，收尾记录选择依据。不默认跑所有 FFN spec，也不重算 P0080 完整模型参照；昂贵证据仅在影响其结果的实现变化后重跑。必要环境用例并入既有测试，不新增 HarnessTests、探针自测或内部 consumer/contract。

### 并行安排

分支 `p0082-cpu-row-parallel`，工作树 `/root/dsv41fzp-p0082-cpu-row-parallel`，基线 `ba38fda`。本树独立使用 build/scratch；开发测试先限制 worker 数，性能记录注明后台负载。本项启动时与首个实现提交同步 active/STATUS；合入时对最终基线执行受影响门禁。

## 证据

- 实现：`src/quant/expert.cpp` 共用行分发；`DF_EXPERT_ROW_PARALLEL` / `DF_EXPERT_ROW_WORKERS` 配置；`src/quant/CMakeLists.txt` 线程链接。
- ASan/UBSan：expert 5/5、完整 MXCSR 与失败语义专项复验通过，直接下游含 bound 组合 8/8 通过；日志 `scratch/p0082-asan/{expert-final,expert-parallel-final,core-joinable,bound-final}.log`。最终 bound 组 750.29 s；系统预加载兼容参数 `verify_asan_link_order=0`，保留 leak/address/undefined 检查。
- 测量：`bench/results/2026-11-26-p0082-cpu-row-parallel/`，ENV-A、0.1.79+dirty；同输入串并 24/24、普通/bound 16/16 逐位一致，四形状 × 两入口 × 串行及 2/4/8 worker 的同进程交错测量。
- Debug 全量：220/221，2133.83 s；执行器重链接期间启动失败的 `quant.act_quant.parity` 最终二进制复验通过，68.29 s。日志 `scratch/p0082-debug/{ctest,rerun}.log`。
- Release 全量：220/221，2361.98 s；旧测试桥协议不匹配的 `quant.expert.parallel` 刷新后复验通过，2.81 s。日志 `scratch/p0082-validation/{ctest-release-all,rerun-final}.log`。
- 真实单步：`ratio1_full_block` 128432 次比较通过，2549.4 s；共享参照供串行/8-worker × ordinary/trace，执行器逐次校验线程创建计数；最终串行 0、并行 126。报告与 manifest：`scratch/p0082-validation/real/`。

- 2026-11-26 · f221ccf · expert 与直接下游定向 CTest · 13/13 通过，41.85 s；scratch/p0082-validation/preclose-directed.log。

## 收尾

- 验收或停止依据：实现、黄金回归、组级 sanitizer 与开关两侧测量完成；全量初轮失败项均已定向复验通过。
- 知识处置：docs/FFN.md §6 行并行事实；docs/BUILD.md §3/§7.3 开关、测量及 sanitizer 复现；公共头与 docs/BLOCK.md 同步资源语义。
- 剩余义务：无能力验收遗留；2026-11-26 用户批准合入，最终组合基线定向门禁在合并提交前执行。
