# STATUS

当前能力、在办工作与阻塞。覆盖边界见 [MODEL §4](../docs/MODEL.md#4-精确性链条)，复现入口见 [BUILD §7](../docs/BUILD.md#7-测试清单)。

## 当前能力（引擎 0.1.95，CPU，单序列单 token）

- 量化基础：FP4/FP8 格式、反量化、分组点积、动态激活量化，均有 ref 与 scalar。
- FFN：router、FP4/FP8 专家、MoE 与 mHC/RMSNorm；默认关行并行（[P0082](p0082-cpu-row-parallel.md)）与查表（[P0084](p0084-cpu-hotspot-optimization.md)）通过对照。
- Attention 基础：投影、RoPE、稀疏注意力；默认关投影行并行与归因（[P0085](p0085-cpu-hotspot-optimization.md)，[测量](../bench/results/2026-11-30-p0085-projection-parallel/README.md)）。
- SWA 与编码器/解码器：layer.0/1、ratio-2 编码器 0→19（[P0077](p0077-encoder-forward.md)）与 ratio-1 解码器 20→39 完整 session 连续前向。
- 模型与 Engram：`EngramLookup`（[P0079](p0079-engram-lookup.md)）、`ModelSession`（[P0078](p0078-model-forward.md)）与 `df_model_run`（[P0080](p0080-model-runner.md)）通过真实首步 logits 对照；CUDA 未开始。
- 文本工具与生成：`tools/text_codec.py` 支持文本/聊天与 DSML 编解码（[P0081](p0081-text-codec.md)、[P0086](p0086-dsml-tool-codec.md)，[BUILD §7.5](../docs/BUILD.md#75-按领域)）；`tools/text_generate.py` 基线通过（[P0083](p0083-text-generation-baseline.md)，[BUILD §3.3](../docs/BUILD.md#33-文本连续生成与-cpu-测量)）。
- 开发门禁与冻结语料：落地 [D0062](decisions/d0062-cpu-accel-verification-chain.md)、`golden` 分片（225→299）、参照缓存、五类冻结 `bench/prompts/` 与 trace 契约（[P0089](p0089-devflow-gate-prompts.md)）。
- CPU 常驻池与并行：`df_platform` 常驻池、亲和及 4 域并行开关交付，58 核 4.77×（[P0087](p0087-cpu-threadpool-parallel.md)，[测量](../bench/results/2026-12-03-p0087-cpu-threadpool/README.md)）。
- 常驻服务闭环：`df_model_run --serve-stdio` 与纯标准库 OpenAI HTTP/SSE、采样与取消（[P0088](p0088-runner-serving-loop.md)，[BUILD §3.1](../docs/BUILD.md#31-token-id-模型运行器)）。
- 并行冷加载：`DF_ARTIFACT_LOAD_PARALLEL=1` 并行 40 层 `wo_a` 32 行块反量化，`artifact_seconds` 8.21×（[P0093](p0093-parallel-artifact-load.md)，[测量](../bench/results/2026-12-04-p0093-artifact-load-parallel/README.md)）。
- CPU AVX-512F 微核与热点加速：`DF_CPU_SIMD=1`（[D0066](decisions/d0066-cpu-simd-kernel-contract.md)/[D0067](decisions/d0067-cpu-b1-remaining-hotspots.md)）+ `DF_ROUTER_PARALLEL=1` 覆盖 FP4/FP8、router、mHC、BF16 投影与 attention，58 核模型降 69.54%（3.28×）且 logits 逐位一致（[P0090](p0090-cpu-avx512-bitexact.md)、[P0094](p0094-cpu-b1-hotspots.md)，[测量](../bench/results/2026-12-09-p0094-cpu-b1-hotspots/README.md)）。
- Trace 与放置仿真：落地 `--trace`、`extensions.{trace,logits}`、`tools/trace_analyze.py` 与 `src/core/placement/`，归档真实 4 步画像（[P0091](p0091-trace-profile-placement.md)，[BUILD §3.6](../docs/BUILD.md#36-路由--engram-trace-导出与放置仿真)）。
- 质量门禁与服务增强：`bench/quality_gate.py`、`serve/` 多轮前缀缓存增量续跑（`reset=false`）与 `POST /v1/messages`（Anthropic API）完成（[P0092](p0092-quality-gate-serving.md)，[BUILD §7.5](../docs/BUILD.md#75-按领域)）。
- 会话重置与并行初始化：三会话与 `EngramLookup` 支持 `reset() noexcept`（`--serve-stdio` 同容量重置 < 0.2 ms），`DF_SESSION_INIT_PARALLEL=1` 58 核 14.07×，可选 `DF_ARTIFACT_PREFETCH`（[P0095](p0095-session-reset-init.md)，[测量](../bench/results/2026-12-08-p0095-session-reset-init/README.md)）。

## 在办

| 工作项 | 状态 | 下一步或阻塞 |
| --- | --- | --- |
| [P0005 — 部署资质检查与首台验证](p0005-hardware-qualification.md) | draft | 缺目标机与 CUDA 探针构建环境 |
| [P0096 — CED 编码器预填充（DF_CED_PREFILL）](p0096-ced-encoder-prefill.md) | active | 实现 `df_prefill` 与层 20 KV-only 接缝 |
