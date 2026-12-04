---
id: D0066
title: CPU SIMD 微核编译隔离、CPUID 分发与 MXCSR 契约
status: accepted
created: 2026-12-04
updated: 2026-12-04
replaces: []
superseded-by: []
---

## 背景与问题

截至引擎 `0.1.89`（P0087），ENV-A 58 物理核端到端四步模型耗时 169.293 s，其中 `routed_experts` 占 63.18%、`attention_projection` + `shared_expert` + `engram` 合计占 15.81%。这些算子仍通过软件整数位运算逐元素模拟 FP32 乘法与加法，受限于单指令吞吐与分支预测。

现有 [check_compile_flags.py](../../tests/cpu/build_baseline/check_compile_flags.py) 禁止全仓 `-march=` 与非探针 `-mfma`，尚未约定 `src/kernels/cpu/` 目标级 AVX-512 ISA 编译规则与硬件 FP32 的 MXCSR 契约。

## 决策驱动

- 严格遵守 [D0062](d0062-cpu-accel-verification-chain.md) Tier B1：保留未修改的默认 C++ scalar 与 `include/df/` 公共头，以默认关闭运行时开关实现逐位等价加速。
- 保持编译基线与可移植性：不允许全局 `-march=` 或 `-mfma`（防止 FMA 收缩破坏 [QUANT §5](../../docs/QUANT.md#5-分组点积) 顺序 R32 算术）。
- 在 [BUILD §7.2](../../docs/BUILD.md#72-八模式-mxcsr) 全部 16 态 MXCSR 下保持调用方状态位与舍入模式不变，同时在硬件 FP32 内核执行期强制 RNE、FTZ=0、DAZ=0。

## 结论

1. **ISA 编译隔离与目标依赖**：
   - 新增私有静态库 `df_kernels_cpu`（`src/kernels/cpu/`），由 `df_quant` 私有链接（覆盖 `all`/`quant`/`core` 全 scope 及 `cpu-asan`）。
   - 仅 `src/kernels/cpu/` 允许显式施加 `-mavx512f -mavx512bw -mavx512dq -mavx512vl`，同时强制继承 `df_cxx_baseline`、`df_strict_fp`（`-fno-fast-math -ffp-contract=off`）与 `df_sanitize`；严禁 `-march=` 与 `-mfma`。
   - `tests/cpu/build_baseline/check_compile_flags.py` 校验 `-mavx512*` 仅限 `src/kernels/cpu/`，不得泄漏至其他目录或测试目标。
2. **运行时开关与 CPUID 安全分发**：
   - 新增默认关闭环境变量 `DF_CPU_SIMD`：取 `"1"` 或 `"avx512"` 时启用（其余值或未设保持默认 scalar）。
   - 首次分发通过 `__builtin_cpu_supports` 校验 `avx512f`、`avx512bw`、`avx512dq`、`avx512vl` 均就绪，任一不支持时静默回退默认 scalar。
3. **MXCSR RAII 守卫与位精确等价**：
   - 硬件 FP32 AVX-512F 微核入口必须以异常安全 RAII 守卫读取并保存调用方 MXCSR，临时加载默认 SSE 状态 `0x1F80u`（RNE、FTZ=0、DAZ=0、异常全屏蔽），退出或展开时恢复原 MXCSR。
   - 沿输出行 N 维 16 行并行，单行内保持 [QUANT §5](../../docs/QUANT.md#5-分组点积) 严格 K 递增顺序 R32 算术及相同 BF16 RNE 舍入与边界行为，确保相对默认 scalar 逐位一致。
4. **验证门禁**：
   - 遵循 D0062 Tier B1 直接对照默认 C++ scalar（关 vs 开），不重跑单线程 Python 真实权重或全模型参照。

## 后果

- `src/kernels/cpu/` 成为全仓 CPU SIMD 微核的唯一合法 ISA 隔离区，后续 `K-E6`（AVX-512 VNNI）可复用同一目标与编译检查架构并在 D0062 Tier B2 门禁下推进。
