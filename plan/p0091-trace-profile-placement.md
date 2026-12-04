---
id: P0091
title: 路由/Engram trace 导出、扩展 logits 缝与放置缓存仿真
status: completed
created: 2026-12-04
updated: 2026-12-04
decisions: [D0061, D0062, D0064]
followups: []
---

## 意图

落地 [BUILD §3.6](../docs/BUILD.md#36-路由--engram-trace-导出交接契约) 定稿的 `--trace` / `extensions.trace` 导出及 `extensions.logits` 常驻 IPC 扩展缝，补齐纯标准库路由热度分析、VRAM/NUMA/NVMe 分层放置与 Engram 行缓存仿真器，并在 `data/` 归档首批真实工作负载画像。零数值核改动（D0062 Class C）。

## 验收

- [x] **Trace 与扩展缝契约**：新增私有 thread-local `src/trace.h`（未激活仅空指针判断，零分配/锁/MXCSR/数值影响），接线 `src/core/moe.cpp` 与 `encoder_group.cpp`/`decoder_group.cpp`；`df_model_run` 与 `stdio/1` 严格按 [BUILD §3.6](../docs/BUILD.md#36-路由--engram-trace-导出交接契约) 支持 `--trace` / `--trace-fields`、`ready.capabilities.trace_hooks: ["routing","engram"]`、`extensions.trace` 及独占创建的 `extensions.logits`（同 `--logits` 格式），未知扩展返回 `unsupported_extension`。
- [x] **放置/缓存仿真与画像**：`tools/trace_analyze.py` 与 `src/core/placement/` 离线仿真实现每层专家 Zipf 热度、Top-K 覆盖率、VRAM（160/192/320/384 GB）+ 双路 NUMA RAM + NVMe 命中率与 Engram 行级 LRU/LFU 命中率分析。
- [x] **契约与仿真验证（0 Python 全模型推理）**：`tests/artifact/test_model_trace.py` 与 `tests/tools/test_trace_analyze.py` 覆盖小尺寸 `--trace` 关/开完整 logits 逐位一致、40 层路由与 Engram 1/14 精度校验、IPC `extensions.trace`/`logits` 及错误拒绝、合成 Zipf/均匀仿真边界。
- [x] **真实端到端 trace 采样**：持双独占锁运行真实 4 步 `Hello world`（`--trace`，58 核 P0087 开关），核对 `df_model_run.trace/1` 输出与完整 logits SHA-256 `12f3a212...` 一致，并在 `data/` 归档首份分析摘要。
- [x] **黄金回归**：`artifact.*`、`core.moe.*`、`tools.trace_analyze`、全量 Debug/Release CTest、`cpu-asan-core`（`^artifact\.|^core\.moe`）通过，`check_repo --strict` 零错误。

## 证据

- **构建与全量 CTest**：`cpu-release`、`cpu-debug`、`cpu-asan-core`（`-j 12`）全部编译通过；Release 全量 `309/309`（`1800.85 s`）、Debug 全量 `309/309`（`4911.10 s`）通过。
- **ASan/UBSan（`cpu-asan-core`）**：`^artifact\.` `7/7`（含 `artifact.model_trace` 与 `artifact.serve_stdio.{protocol,cancel_cli}`）及 `^core\.moe\.` `2/2`（按 `BUILD §7.3` 设 `verify_asan_link_order=0` 运行）全部通过。
- **真实 4 步 trace 核验**：持 `/tmp/dsv41fzp-benchmark.lock` 与 `/tmp/dsv41fzp-cpu-work.lock`，以 P0087 58 核配置 + `DF_EXPERT_PRODUCT_LOOKUP=1` 运行 `Hello world`（`tokens=19923,2058, capacity=4, generate=2`），完整 logits SHA-256 为 `12f3a212d19e884ce512bed473e4616e2dd2ba5c6c636e2b0633c9e5593cb3a5`，与基线逐字节一致；产出 `data/hello_world_trace.ndjson` 与 `data/hello_world_trace_analysis.json`（960 次专家选择、773 个独立 `(layer, expert)`、`mean_zipf_alpha=0.3404`、`global_gini=0.9579`、Top-16 覆盖率 `86.15%`）。
- **仓库检查**：`python3 tools/check_repo.py --range 82c9f98..HEAD --strict` 返回 `E=0 W=0`。

## 收尾

- 验收或停止依据：五项验收全部完成；Class C 零数值影响，小尺寸全开关 logits 逐位一致、40 层路由与 Engram 1/14 与 `ref/` 逐位对齐，Debug/Release 全量 309/309、ASan `^artifact\.|^core\.moe\.` 9/9 及真实 4 步 SHA-256 验证通过。
- 知识处置：`BUILD §3.6` 已登记 trace/扩展契约；实测与离线仿真产物归档于 `data/hello_world_trace.ndjson`、`data/hello_world_trace_analysis.json`。
- 剩余义务：无（合入 `main` 与 `VERSION` 递增由协调者统一执行）。
