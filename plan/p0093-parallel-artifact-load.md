---
id: P0093
title: ModelArtifact 并行 wo_a 反量化加速冷加载（Tier B1）
status: completed
created: 2026-12-04
updated: 2026-12-04
decisions: [D0062, D0063]
followups: []
---

## 意图

在 `src/artifact/` 接入已有 `df_platform` 常驻线程池，以默认关闭的 `DF_ARTIFACT_LOAD_PARALLEL=1` 对 40 层 `wo_a` FP8→BF16 转换按 32 行块并行执行，消除 ~41.5 s 单线程冷加载瓶颈并保持加载产物与后续计算逐位一致。

## 验收

- [x] **并行加载实现**：`src/artifact/CMakeLists.txt` 私有链接 `df_platform`；`src/artifact/model.cpp` 在 `DF_ARTIFACT_LOAD_PARALLEL=1` 且 `DF_CPU_THREADPOOL=1` 时先按层序完成张量校验与输出缓冲预分配，再经 `df::platform::parallel_for_domain` 按 32 行块并行执行 40 层 `wo_a` 反量化；默认关闭时保持原串行路径。
- [x] **逐位等价与故障语义（D0062 Tier B1，0 Python 推理）**：`tests/artifact/test_artifact_load_parallel.py` 在小尺寸 `df_model_runner_exec` 上验证开关关/开及多 worker（`1,2,4,8`）下完整 logits 逐位一致、MXCSR 不变及 NaN `wo_a` 确定性拒绝。
- [x] **冷加载 AB/BA 实测**：持双独占锁于 ENV-A 测量真实 checkpoint 加载耗时（`off` vs `on`，`DF_CPU_THREADS=58 DF_CPU_AFFINITY=physical`），验证 `artifact_seconds` 显著下降且首步完整 logits 逐字节一致，归档至 `bench/results/2026-12-04-p0093-artifact-load-parallel/`。
- [x] **黄金回归**：`artifact.*`、全量 Debug/Release CTest、`cpu-asan-core`（`^artifact\.`）零泄漏/零 UB，以及 `check_repo --strict` 零错误。

## 证据

- 2026-12-04 · `e1a893a` · `ctest --preset cpu-release -j 12` · 308/308 通过（`artifact.load.parallel` 19.59 s）
- 2026-12-04 · `e1a893a` · `ctest --preset cpu-debug -j 12` · 308/308 通过（`artifact.load.parallel` 125.08 s）
- 2026-12-04 · `e1a893a` · `ctest --preset cpu-asan-core -R '^(artifact\.|core\.compile_flags$)' -j 12` · 8/8 通过（`artifact.load.parallel` 281.92 s）
- 2026-12-04 · `e1a893a` · `bench/p0093_artifact_load_bench.py --output bench/results/2026-12-04-p0093-artifact-load-parallel` · `off`→`on`（58 核 `physical`）`artifact_seconds` 中位数 18.378 s → 2.240 s（8.21×），`load_seconds` 41.609 s → 26.749 s（1.56×），4 跑首步完整 logits（517,120 B）SHA-256 均一致为 `1f284c88...`

## 收尾

- 验收或停止依据：四项验收全部满足；Release/Debug 308/308 与 `cpu-asan-core` `^artifact\.` 7/7 + `core.compile_flags` 全通过，58 核 AB/BA 实测 `artifact_seconds` 降幅 87.81% 且首步完整 logits 逐字节一致。
- 知识处置：无：不修改公共契约与模型数字；运行开关与实测方法归档于 `bench/results/2026-12-04-p0093-artifact-load-parallel/README.md`。
- 剩余义务：无
