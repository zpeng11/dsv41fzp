---
id: P0095
title: 会话就地重置、并行初始化校验与 Artifact 预取优化
status: completed
created: 2026-12-07
updated: 2026-12-09
decisions: [D0061, D0062, D0063, D0065, D0068]
followups: []
---

## 意图

P0093 将冷加载 `artifact_seconds` 降至 2.24 s 后，`session_init_seconds`（23.2–24.5 s，单线程扫描 28.16 GB 权重）成为 91% 加载瓶颈，且 `--serve-stdio`/`serve/` 每次 `reset: true` 仍重建会话停顿 ~23.5 s。本工作项按 [D0068](decisions/d0068-session-reset-init-contract.md) 落地 `reset() noexcept`、`DF_SESSION_INIT_PARALLEL=1` 与 `DF_ARTIFACT_PREFETCH`，保持数值逐位不变（D0062 类别 C / Tier B1）。

## 验收

- [x] **就地重置实现与契约**：按 [D0068 §1、§4](decisions/d0068-session-reset-init-contract.md) 为 `ModelSession`、`EncoderGroupSession`、`DecoderGroupSession` 与 `EngramLookup` 新增 `reset() noexcept`（零权重重扫、零缓冲重分配、按层清零进度/SWA/ratio-2 pending，可从失效态恢复），并接入 `src/program/stdio_protocol.h::reset_session()`；小尺寸与 `test_shape` 合约测试覆盖活跃/满容量/失效后重置、跨多轮重置与全新会话完整 logits 逐位一致、16 态 MXCSR 保持与变容量重建失败原子性。
- [x] **并行初始化校验（`DF_SESSION_INIT_PARALLEL=1`，默认关）**：按 [D0068 §2](decisions/d0068-session-reset-init-contract.md) 在 `src/block/{model_io,encoder_group,decoder_group}.cpp` 复用 `df_platform` 实现「串行元数据预检 + 并行只读内容扫描」；小尺寸与 `test_shape` 验证开关关/开及多 worker（`1,2,4,8`）下 logits 逐位一致、非法编码/NaN scale 确定性拒绝与 MXCSR 不变。
- [x] **可选 Artifact 预取开关（`DF_ARTIFACT_PREFETCH`，默认关）**：按 [D0068 §3](decisions/d0068-session-reset-init-contract.md) 在 `src/artifact/` 实现 `sequential` 与 `willneed`（页对齐合并，排除 Engram 表与路由 `w_packed`）最佳努力 `madvise`；定向测试覆盖默认关闭零影响、各模式逐位一致与边界安全。
- [x] **服务层多独立会话验证**：在 `serve/` 与 `tests/artifact/test_model_serve_stdio.py` 补充多独立对话交替（`reset: true`）与失败后重置恢复测试，验证输出与全新会话逐位一致。
- [x] **真实权重 AB/BA 实测（ENV-A，双独占锁，0 Python 推理）**：在 58 物理核（`DF_ARTIFACT_LOAD_PARALLEL=1 DF_CPU_THREADPOOL=1 DF_CPU_THREADS=58 DF_CPU_AFFINITY=physical`）下归档 `bench/results/2026-12-08-p0095-session-reset-init/`：
  - `session_init_seconds`：`DF_SESSION_INIT_PARALLEL=0` vs `1` AB/BA 对照（目标加速 ≥3×），首步完整 logits 逐字节一致；
  - `reset: true` 延迟：常驻 `--serve-stdio` 连续独立请求同容量 `reset_seconds` **< 10 ms**，重置前后同输入完整 logits 逐字节一致；
  - `DF_ARTIFACT_PREFETCH` 受控对照（`off` vs `sequential` vs `willneed`）：记录 `artifact_seconds`、`session_init_seconds`、首步 `model_seconds`、`peak_rss_kib` 与 logits 逐字节一致。
- [x] **黄金回归（D0062 类别 C / Tier B1，0 Python 推理）**：`block.*`、`artifact.*`、`serve.*` 与 `attn.engram_lookup*` 定向测试、全量 Debug/Release CTest、`cpu-asan-core` 组级 ASan 零泄漏/零 UB，以及 `python3 tools/check_repo.py --strict` 零错误。

## 证据

- 2026-12-08 · `70466c0` · `bench/p0095_session_reset_init_bench.py --output bench/results/2026-12-08-p0095-session-reset-init` · ENV-A 58 核 AB/BA `session_init_seconds` 23.376→1.661 s（14.07×，-92.89%）；显式/隐式同容量 `reset` 0.151/0.149 ms；`DF_ARTIFACT_PREFETCH` 三档及全部首步完整 logits（517,120 B）SHA-256 逐字节一致 `1f284c88...`
- 2026-12-09 · `6efd270` · `ctest --preset cpu-release -j 16` · 316/316 通过（含 `serve.unit`/`serve.anthropic`/`artifact.session_reset_init` 143.60 s/`block.*`/`attn.engram_lookup.*`）
- 2026-12-09 · `6efd270` · `ctest --preset cpu-debug -j 16` · 316/316 通过（含 `artifact.session_reset_init` 1144.45 s/`serve.*`）
- 2026-12-09 · `6efd270`/`f103ca0` · `ctest --test-dir build/cpu-asan-core -R '^(block\.|artifact\.|attn\.engram_lookup|core\.compile_flags$)' -j 16` · 84/84 通过零泄漏/零 UB（`6efd270` 83/84 通过含 `artifact.session_reset_init` 2482.85 s；`f103ca0` 补验 `artifact.serve_stdio.protocol` Release/Debug/ASan 分别 74.93/614.00/1334.52 s 全通过）
- 2026-12-09 · `f103ca0` · `python3 tools/check_repo.py --range main..HEAD --strict` · E=0 W=0

## 收尾

- 验收或停止依据：六项验收全部满足；全量 Release/Debug 316/316 与 `cpu-asan-core` 组级 84/84 零泄漏/零 UB 通过，ENV-A 58 核实测 `session_init` 14.07×、同容量 `reset` < 0.2 ms 且完整 logits 逐字节一致。
- 知识处置：`docs/BLOCK.md` §3.1/§5、`docs/BUILD.md` §3.1/§7.5，实测归档 `bench/results/2026-12-08-p0095-session-reset-init/`。
- 剩余义务：无
