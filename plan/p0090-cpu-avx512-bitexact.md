---
id: P0090
title: CPU AVX-512F 位精确专家与投影微核（Tier B1）
status: active
created: 2026-12-04
updated: 2026-12-04
decisions: [D0062, D0063, D0066]
followups: []
---

## 意图

在 `src/kernels/cpu/` 落地 `D0066` 规定的默认关闭 AVX-512F 16 行向量化微核，加速 FP4 路由专家与 FP8 线性层/共享专家热路径，将默认软件位模拟 FP32 替换为位精确硬件指令并接入 `df_platform` 16 行对齐并行，大幅压低 CPU 单 token 耗时且保持完整 logits 逐位一致。

## 验收

- [ ] **ISA 隔离与 D0066 契约**：`src/kernels/cpu/`（`df_kernels_cpu`）以 `-mavx512f -mavx512bw -mavx512dq -mavx512vl` + `df_strict_fp` 编译，不含 `-march=`/`-mfma`；更新 `check_compile_flags.py` 与 `tools.check_compile_flags` 拦截跨目录 ISA 泄漏。
- [ ] **AVX-512F 位精确微核与并行接入**：`DF_CPU_SIMD=1`（或 `avx512`，默认关，含 CPUID 检测回退与 RAII MXCSR `0x1F80u` 保护）加速 `expert`（w1/w3/w2）、`fp8_linear` 与 `shared_expert`（普通与 bound 路径，trace 保持 scalar），沿 N 维 16 行向量化并保持 [QUANT §5](../docs/QUANT.md#5-分组点积) 顺序 R32；与 `DF_CPU_THREADPOOL=1` 组合时按 16 行对齐分发。
- [ ] **逐位正确性（D0062 Tier B1，0 Python 推理）**：`tests/kernels/` 覆盖非 16 倍数行尾、次正规数、±0、E8M0 极值、Inf 上溢、NaN 拒绝、[BUILD §7.2](../docs/BUILD.md#72-八模式-mxcsr) 16 态 MXCSR 保持及 `DF_CPU_SIMD=0` vs `1` 在 `expert`/`fp8_linear`/`shared_expert`/`model_runner` `test_shape` 4 步上的逐位一致；真实 4 步 `Hello world`（58 核常驻池关/开）完整 logits SHA-256 与基线 `12f3a212...` 一致。
- [ ] **性能与 AB/BA 门禁**：持双独占锁于 ENV-A 58 核运行 `DF_CPU_SIMD` 关/开 AB/BA（`off/on/on/off`）及 `DF_MODEL_PROFILE=1` 归因，验证 `routed_experts`、`shared_expert` 与 `model_seconds` 显著降低并归档至 `bench/results/2026-12-04-p0090-cpu-avx512-b1/`。
- [ ] **黄金回归**：`kernels.*`、`tools.check_compile_flags`、`bb.compile_flags`、`quant.compile_flags`、全量 Debug/Release CTest、`cpu-asan` 零泄漏/零 UB，以及 `check_repo --strict` 零错误。

## 证据

<待验收填充>

## 收尾

- 验收或停止依据：<待收尾填充>
- 知识处置：<待收尾填充>
- 剩余义务：<待收尾填充>
