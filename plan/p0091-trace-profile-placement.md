---
id: P0091
title: 路由/Engram trace 导出、扩展 logits 缝与放置缓存仿真
status: active
created: 2026-12-04
updated: 2026-12-04
decisions: [D0061, D0062, D0064]
followups: []
---

## 意图

落地 [BUILD §3.6](../docs/BUILD.md#36-路由--engram-trace-导出交接契约) 定稿的 `--trace` / `extensions.trace` 导出及 `extensions.logits` 常驻 IPC 扩展缝，补齐纯标准库路由热度分析、VRAM/NUMA/NVMe 分层放置与 Engram 行缓存仿真器，并在 `data/` 归档首批真实工作负载画像。零数值核改动（D0062 Class C）。

## 验收

- [ ] **Trace 与扩展缝契约**：新增私有 thread-local `src/trace.h`（未激活仅空指针判断，零分配/锁/MXCSR/数值影响），接线 `src/core/moe.cpp` 与 `encoder_group.cpp`/`decoder_group.cpp`；`df_model_run` 与 `stdio/1` 严格按 [BUILD §3.6](../docs/BUILD.md#36-路由--engram-trace-导出交接契约) 支持 `--trace` / `--trace-fields`、`ready.capabilities.trace_hooks: ["routing","engram"]`、`extensions.trace` 及独占创建的 `extensions.logits`（同 `--logits` 格式），未知扩展返回 `unsupported_extension`。
- [ ] **放置/缓存仿真与画像**：`tools/trace_analyze.py` 与 `src/core/placement/` 离线仿真实现每层专家 Zipf 热度、Top-K 覆盖率、VRAM（160/192/320/384 GB）+ 双路 NUMA RAM + NVMe 命中率与 Engram 行级 LRU/LFU 命中率分析。
- [ ] **契约与仿真验证（0 Python 全模型推理）**：`tests/artifact/test_model_trace.py` 与 `tests/tools/test_trace_analyze.py` 覆盖小尺寸 `--trace` 关/开完整 logits 逐位一致、40 层路由与 Engram 1/14 精度校验、IPC `extensions.trace`/`logits` 及错误拒绝、合成 Zipf/均匀仿真边界。
- [ ] **真实端到端 trace 采样**：持双独占锁运行真实 4 步 `Hello world`（`--trace`，58 核 P0087 开关），核对 `df_model_run.trace/1` 输出与完整 logits SHA-256 `12f3a212...` 一致，并在 `data/` 归档首份分析摘要。
- [ ] **黄金回归**：`artifact.*`、`core.moe.*`、`tools.trace_analyze`、全量 Debug/Release CTest、`cpu-asan-core`（`^artifact\.|^core\.moe`）通过，`check_repo --strict` 零错误。

## 证据

<待验收填充>

## 收尾

- 验收或停止依据：<待收尾填充>
- 知识处置：<待收尾填充>
- 剩余义务：<待收尾填充>
