---
id: P0094
title: CPU Tier B1 剩余热点归因与位精确加速
status: completed
created: 2026-12-07
updated: 2026-12-09
decisions: [D0062, D0063, D0066, D0067]
followups: []
---

## 意图

在 `D0067` 契约下先完成 `routed_experts`（与 `attention_body`）子归因及 `/mnt/pfs/` 冷/热页缺页归因，再以默认关闭的 Tier B1 位精确 AVX-512F 微核与 `df_platform` 并行加速 `router`、`mhc`、`bf16_grouped_linear`（`wo_a`）与 `attention_body`，压低 58 核单 token 延迟并保持完整 logits 逐位一致。

## 验收

- [x] **先归因后优化（不破 `metrics/1`、零触碰 `src/program/`）**：在 `src/profile.h` 新增默认关闭 `DF_MODEL_PROFILE_DETAIL=1` 子区段，拆分 `routed_experts`（`routed_router`/`routed_fp4_gemv`/`routed_swiglu`/`routed_act_quant`）与 `attention_body`（`attention_compressor`/`attention_indexer`/`attention_sparse`），互斥无重复计时；`bench/p0094_*` 通过 Linux `getrusage`（`ru_majflt`/`ru_minflt`）与跨进程/同进程（`--serve-stdio`）冷热对照确认计算与 `/mnt/pfs/` 缺页占比，并据此门控是否对 `swiglu`/`act_quant` 向量化（阈值 `> 2%` `model_seconds`）。
- [x] **Tier B1 微核与 ISA 隔离（`D0066`/`D0067`）**：在 `src/kernels/cpu/`（`df_kernels_cpu`，`-mavx512f -mavx512bw -mavx512dq -mavx512vl` + `df_strict_fp`，无 `-march=`/`-mfma`）实现带 RAII `MxcsrGuard`（`0x1F80u`）与非有限标量回退的位精确微核，覆盖 `router`（`384×5120` BF16 矩阵乘）、`mhc`（`hc_mixes` 24×20,480 + 顺序平方和、`hc_pre`/`hc_post`/`rms_norm`）、`bf16_grouped_linear`（`wo_a`）及 `attention_body`（`compressor`、`sparse_attention` QK/PV/div、`indexer::score_row`）；认证超越函数（`softplus_fp32`、`mhc_rsqrt`/`sigmoid`/`exp`、`attention_exp`、Sinkhorn）与 trace 路径保持软件位精确。`df_core`/`df_attn` 私有链接 `df_kernels_cpu` 且通过 `check_compile_flags.py` 零泄漏检查。
- [x] **并行接入与默认关闭开关**：`DF_CPU_SIMD=1|avx512`（CPUID 校验，严格隔离于未来 Tier B2 `K-E6` VNNI）、`DF_ROUTER_PARALLEL=1`（含 384 路 `softplus`/`sqrt` 并行）、按实测启用的 `DF_MHC_PARALLEL=1` 与既有 `DF_PROJECTION_ROW_PARALLEL`/`DF_ATTENTION_PARALLEL` 均默认关闭；内部边界只用 `assert`、不重复公共校验（`AGENTS.md` 规则 2/4）。
- [x] **逐位正确性（`D0062` Tier B1，零 Python 全模型/真实权重推理）**：`tests/kernels/`、`tests/core/`、`tests/attn/` 验证关 vs 开逐位一致，覆盖非 16 倍数行尾、分组边界、次正规数、`±0`、SWA 连续无效槽、非有限上溢异常原子性与 16 态 MXCSR；`model_runner` `test_shape` 四步与真实四步 `Hello world` 关/开完整 logits 逐字节一致（SHA-256 为 `12f3a212...`）。
- [x] **58 核 AB/BA 与冷/热对照门禁**：持双独占锁于 ENV-A 58 核运行关/开 AB/BA（`off/on/on/off`）、冷/热页缺页对照及 `DF_MODEL_PROFILE=1`（含 `DETAIL=1`）归因，归档至 `bench/results/2026-12-09-p0094-cpu-b1-hotspots/`（含 `version`/`git_sha`/`dirty`），验证四大热点与 `model_seconds` 显著下降且四跑 logits 均为 `12f3a212...`。
- [x] **黄金回归**：`kernels.*`、`core.*`、`attn.*`、`bb.compile_flags`、全量 Debug/Release CTest、`cpu-asan` 零泄漏/零 UB，以及 `python3 tools/check_repo.py --strict` 零错误。

## 证据

- 2026-12-09 · `243e3a6` / `c9ed650` · `ctest --preset cpu-release -j 16` 与 `ctest --preset cpu-debug -j 16` · 全量 Release 316/316、Debug 316/316（308 + 8 `table-env` 复跑）通过；`c9ed650` 复验 `kernels.*`、`bb.version`、`bb.compile_flags` 全通过。
- 2026-12-09 · `c9ed650` · `cpu-asan` 全量与 `cpu-asan-core` 受影响组（`^(kernels\.|core\.|attn\.|platform\.|core\.compile_flags$)`）· `cpu-asan` 54/54、`cpu-asan-core` 86/86（85 CTest + 1 `--asan-preload` 复验 `ratio1_reuse_attention_sublayer`）零泄漏/零 UB。
- 2026-12-09 · `c9ed650` · [58 核 AB/BA、归因与冷/热对照](../bench/results/2026-12-09-p0094-cpu-b1-hotspots/README.md) · `0.1.93`（`dirty: false`）模型中位数 164.796→50.194 s（-69.54%，3.28×）、墙钟 193.336→78.831 s（-59.23%）；`routed_router` -97.01%、`attention_body` 总计 -92.73%、`mhc` -34.73%、`attention_projection` -28.73%；`majflt` 近零、同进程 `minflt` -46.42% 仅省 0.888 s；全部 9 跑 logits SHA-256 均为 `12f3a212...`。

## 收尾

- 验收或停止依据：六项验收及全量 Release/Debug/ASan 黄金回归全通过，遵循 D0062 Tier B1 逐位等价且零触碰 `src/program/`。
- 知识处置：`docs/BUILD.md` §3.5/§3.7/§4 已同步开关与 target 契约，[实测归档](../bench/results/2026-12-09-p0094-cpu-b1-hotspots/README.md) 已落盘。
- 剩余义务：无；后续非位精确 Tier B2 `K-E6` AVX-512 VNNI 另开工作项。
