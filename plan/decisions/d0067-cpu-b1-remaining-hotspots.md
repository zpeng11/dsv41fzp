---
id: D0067
title: CPU Tier B1 剩余热点细粒度归因、位精确微核与开关契约
status: accepted
created: 2026-12-07
updated: 2026-12-08
replaces: []
superseded-by: []
---

## 背景与问题

引擎 `0.1.93` 在 ENV-A（双路 Xeon Platinum 8350C，58 物理核 / 116 线程，NUMA 0：`0–57`、NUMA 1：`58–115`，962 GiB RAM，AVX-512F/BW/DQ/VL + VNNI）落地 `P0087` 常驻池与 `P0090` FP4/FP8 AVX-512F 微核后，真实四步 `Hello world` 模型耗时仍为 `155.362 s`（墙钟 `199.587 s`）。`DF_MODEL_PROFILE=1` 归因（[P0090 测量](../../bench/results/2026-12-04-p0090-cpu-avx512-b1/README.md)，合计 `156.889 s`）显示剩余耗时集中在四处：

1. **`routed_experts`（`97.721 s`，62.29%，160 次）**：P0090 仅降 `8.1%`（`106.380→97.721 s`），且解码器层（20–39，`60.372 s`）显著高于编码器层（0–19，`37.349 s`）。当前缺少 `router` / `fp4_gemv` / `swiglu` / `act_quant` 子归因与 `/mnt/pfs/` 冷页缺页归因，无法拆分 `run_route` 单线程软件 FP32（含 `61,440` 次单线程认证 `softplus_fp32`）与缺页 I/O 占比。
2. **`attention_body`（`23.723 s`，15.12%，160 次）**：编码器 Full 层 `compressor`（L2/L8/L14 合计 `4.852 s`）仍为单线程软件 FP32；`sparse_attention` 在 64 头并行内仍用软件 FP32 且在短上下文重复累加大量无效 `-1` 槽；`full_indexer`/`reindex_indexer` 的 `score_row` 仍为软件 FP32。
3. **`mhc`（`16.200 s`，10.33%，964 次）**：`hc_mixes`（24×20,480 BF16×FP32 矩阵向量乘 + 顺序平方和）、`hc_pre`（5120×4）与 `hc_post`（4×5120）均为单线程软件 FP32。
4. **`attention_projection`（`13.909 s`，8.87%，320 次）**：`wo_a`（`bf16_grouped_linear`，`8×1024×4096`）虽已接入 `DF_PROJECTION_ROW_PARALLEL`，内层仍为软件 FP32。

## 决策驱动

- 严格遵守 [D0062](d0062-cpu-accel-verification-chain.md) Tier B1：全部新路径默认关闭，直接对照未修改的默认 C++ scalar 逐位一致（含 16 态 MXCSR、ASan/UBSan 与真实四步 logits SHA-256 `12f3a212...`），不调用单线程 Python 真实权重或全模型推理。
- 延续 [D0066](d0066-cpu-simd-kernel-contract.md) 与 [D0063](d0063-cpu-threadpool-contract.md)：全部 AVX-512 指令隔离于 `src/kernels/cpu/`，并行调度统一走 `df_platform`，不新增 `include/df/` 公共头，不破坏 `df_model_run.metrics/1` 契约，不触碰 `src/program/`。
- 先归因、后优化：先以实测拆分 `routed_experts` 计算与 `/mnt/pfs/` 冷页占比，再按热点数据推进，避免盲目向量化低占比路径。
- 清晰隔离 Tier B1（位精确）与后续 Tier B2 `K-E6` AVX-512 VNNI（非位精确整数格）。

## 结论

### 1. `routed_experts` 与 `attention_body` 子归因及冷/热页归因

1. **计算子归因（不改 `df_model_run.metrics/1` schema、不改 `src/program/`）**：
   - 在 `src/profile.h` 的 `df::profile::Component` 中增补默认关闭的子项，并新增 `DetailScope`（仅在 `DF_MODEL_PROFILE=1` 且 `DF_MODEL_PROFILE_DETAIL=1` 时生效；未开启时仅一次空指针/布尔检查，零时钟读取、零浮点/MXCSR 影响，既有 8 项顶层归因口径不变）。
   - `routed_experts` 内嵌套四个子区段：`routed_router`（`src/core/moe.cpp`）、`routed_act_quant`、`routed_fp4_gemv`、`routed_swiglu`（均在 `src/quant/expert.cpp`）；排序与累加胶水留归 `routed_experts`。
   - `attention_body` 内嵌套三个子区段：`attention_compressor`（`src/attn/compressor.cpp`）、`attention_indexer`（`src/attn/{full,reindex}_indexer.cpp`）、`attention_sparse`（`src/attn/sparse_attention.cpp`）；RoPE/KV 量化留归 `attention_body`。
   - 依赖既有 `Scope` 独占时间扣除机制，父子区段自动互斥、零重复计时；`src/program/model_runner.h` 按 `kComponentCount` 自动输出既有四字段 `{layer, component, calls, seconds}`，无需改动 `src/program/`。
2. **冷页 vs 热页缺页归因**：
   - 基准驱动 `bench/p0094_*` 通过 Linux `getrusage`（`os.wait4` / `RUSAGE_CHILDREN` 读取 `ru_majflt`、`ru_minflt`、`ru_inblock`、`ru_utime`、`ru_stime`、`ru_maxrss`）采集每次 `df_model_run` 进程级缺页与 I/O，执行两类对照：
     - **跨进程冷/热对照**：同一提示词连续运行两次 `df_model_run --metrics`（`DF_MODEL_PROFILE=1 DF_MODEL_PROFILE_DETAIL=1`），由 `ru_majflt` 降幅分离 `/mnt/pfs/` 磁盘主缺页与 OS 页缓存命中。
     - **同进程冷/热对照**：复用既有 `df_model_run --serve-stdio` 在单进程内连续提交两次相同 `reset=true` 请求，请求前后读取 `/proc/<pid>/stat` 的 `majflt`/`minflt`，分离新进程页表建立（`minflt`）与纯稳态计算耗时。
   - 缺页数据归档于 `bench/results/` manifest，不修改 `df_model_run.metrics/1`。
3. **数据门控**：子归因须先于优化执行；`routed_router` 必做，`routed_swiglu` 与 `routed_act_quant` 仅当子归因占比 `> 2%` `model_seconds` 时才纳入本工作项 Tier B1 向量化。

### 2. Tier B1 位精确微核与软硬边界（扩展 `D0066`）

1. **ISA 隔离与链接**：
   - 全部新增 AVX-512F 微核与共享私有头（如 `MxcsrGuard`、`bf16_rne_x16`）严格落位于 `src/kernels/cpu/`（`df_kernels_cpu`，`-mavx512f -mavx512bw -mavx512dq -mavx512vl` + `df_strict_fp`，严禁 `-march=` 与 `-mfma`）。
   - `df_core` 与 `df_attn` 私有链接 `df_kernels_cpu`；`tests/cpu/build_baseline/check_compile_flags.py` 维持零跨目录 `-mavx512*` 泄漏拦截。
2. **通用位精确不变量**：
   - **16 态 MXCSR 守卫**：每个硬件 FP32 / AVX-512F 微核入口必须持 RAII `MxcsrGuard`（加载 `0x1F80u`：RNE、FTZ=0、DAZ=0、异常全屏蔽，退出或展开时恢复完整调用方 MXCSR）。
   - **严格顺序 R32**：禁止沿规约维（K / channel / length）使用水平树归约或 FMA 收缩；所有向量化只沿彼此独立的输出行、列、头或槽展开。
   - **有限域与异常原子性**：在输入已校验有限的前提下，IEEE-754 非有限值（`±Inf`/`NaN`）在有限加法下具有吸收性。微核在 tile 末校验各 lane 有限性，任一 lane 非有限时返回 `false` 并由调用方在对应 tile 回退默认 scalar，按确定性顺序抛出原 `std::invalid_argument` 且不提前提交输出。
   - **Trace 路径与防御边界**：观测入口（`trace != nullptr`）一律走默认 scalar；内部微核与调用方衔接仅用 `assert` 表达前置条件，不在内部重复公共边界已做校验（`AGENTS.md` 规则 4）。
3. **四类热点软硬划分**：

| 热点与源码 | 硬件 FP32 / AVX-512F + `df_platform`（位精确） | 保持软件位精确 / 认证路径 |
| --- | --- | --- |
| **`router`**（`src/core/router.cpp`） | `[384, 5120]` BF16×BF16→FP32 16 行 AVX-512F 微核（顺序 K 累加）；`DF_ROUTER_PARALLEL` 按 16 行对齐并行矩阵乘，并并行 384 路独立 `softplus`+`sqrt`+`bias` 行 | `softplus_fp32`（`fixed::Big` 区间认证）、`sqrt_fp32`、`divide_fp32`、`select_topk` 与 6 槽归一化 |
| **`mhc`**（`src/core/mhc.cpp`） | `hc_mixes`：`24×20,480` BF16×FP32 16 行+8 行尾 AVX-512F，顺序平方和用标量硬件 FP32（`MxcsrGuard`）；`hc_pre`（5120 列）与 `hc_post`（4×5120 列）沿列 16 宽 AVX-512F 保持 `copy/source=0..3` 顺序与 `bf16_rne_x16`；`rms_norm` 缩放/舍入 16 宽 AVX-512F（平方和保持顺序） | `mhc_rsqrt`（禁用 12 位 `rsqrtss` 与 `1/sqrt` 双舍入）、`mhc_sigmoid`、`mhc_exp` 与 20 轮 4×4 Sinkhorn（`compute_split`） |
| **`bf16_grouped_linear`**（`src/core/bf16_grouped_linear.cpp`） | `wo_a`（`8×1024×4096`）及 `full_indexer`/`ratio1_kv`/`compressed_kv`：16 行 AVX-512F（`n % 16 != 0` 按组边界切尾，顺序 K 累加）+ `DF_PROJECTION_ROW_PARALLEL` 16 行对齐分发与 `bf16_rne_x16` | 非有限回退与 trace 入口 |
| **`attention_body`**（`src/attn/{compressor,sparse_attention,full_indexer,reindex_indexer}.cpp`） | `compressor::project` 复用 BF16 16 行微核 + `DF_ATTENTION_PARALLEL`（含 512 通道独立 `pool_channel` 并行）；`sparse_attention`：QK 沿至多 16 有效槽向量化（顺序 `head_dim`），PV 沿 16 通道向量化并将连续无效槽折叠为单次 `+0.0f` 加法（严格保持 `-0.0 + +0.0 = +0.0`），末步归一化用 `_mm512_div_ps`（`0x1F80u` IEEE-754 精确 RNE，非有限回退）；`indexer::score_row` 16 头 AVX-512F + `bf16_rne_x16` | `attention_exp`（`fixed::Big` 区间认证）、`rope_sincos`、`order()` 比较、indexer 32 头顺序 FP32 汇总与 `select_topk` |

### 3. 运行时开关契约与 Tier B2（`K-E6` VNNI）边界

| 环境变量 | 取值与默认值 | 语义与组合规则 |
| --- | --- | --- |
| `DF_CPU_SIMD` | `"1"` \| `"avx512"`；默认关闭 | **Tier B1 位精确总开关**（延续 `D0066`，CPUID 校验 `avx512f/bw/dq/vl`）：同时启用 P0090（FP4/FP8）与 P0094（`router`/`mhc`/`bf16_grouped_linear`/`attention_body`）位精确微核；永不隐式启用非位精确 VNNI |
| `DF_ROUTER_PARALLEL` | `"1"`；默认关闭 | 仅在 `DF_CPU_THREADPOOL=1` 且有效并发度 `> 1` 时，启用 `router` 矩阵乘（16 行对齐）与 384 行 `softplus`/`sqrt` 并行 |
| `DF_MHC_PARALLEL` | `"1"`；默认关闭 | 仅在 `DF_CPU_THREADPOOL=1` 且实测多核收益高于栅栏开销时，启用 `mhc` 并行；单核 AVX-512F 已低于栅栏延迟时保持串行 |
| `DF_PROJECTION_ROW_PARALLEL` / `DF_ATTENTION_PARALLEL` | `"1"`；默认关闭（`D0063` 已有） | 继续管控 `bf16_grouped_linear` 与 `attention_body`（含 `compressor`）的 `df_platform` 并行 |
| `DF_MODEL_PROFILE_DETAIL` | `"1"`；默认关闭 | 仅与 `DF_MODEL_PROFILE=1` 同时生效，在 `metrics/1` 中展开子区段归因 |

- **与 Tier B2 `K-E6` VNNI 显式解耦**：未来 `K-E6`（`vpdpwssd` int8 整数格、改变归约顺序）须采用独立开关值（如 `DF_CPU_SIMD=vnni` 或 `DF_CPU_VNNI=1` 并校验 `avx512vnni` CPUID），并受 [D0062 §3](d0062-cpu-accel-verification-chain.md#3-非位精确--整数格-cpu-加速路径验收标准tier-b2如-k-e6-avx-512-vnni) 误差界与 `bench/prompts/` 质量门禁约束；即使启用 `K-E6` 加速 FP4/FP8 GEMV，本决策覆盖的 `router`/`mhc`/`bf16_grouped_linear`/`attention_body` 仍保持 Tier B1 位精确。

## 后果

- 先以无 schema 破坏的子归因与 `getrusage` 缺页测量锁定 `routed_experts` 真实瓶颈，避免在冷页 I/O 上误判算力收益。
- 四大剩余非量化热点在 `D0066` 隔离架构与 `D0062` Tier B1 门禁下获得位精确 AVX-512F 与常驻池加速，同时为后续 `K-E6` VNNI 留出清晰正交接缝。
