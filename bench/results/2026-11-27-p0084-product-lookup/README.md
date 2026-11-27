# P0084 FP4 专家乘积查表微基准

## 结论

[实测] ENV-A、引擎 `0.1.82+dirty`、HEAD `033548577f23c45234b61f95fe8c6062fbde3a65`。模型代表形状取 [MODEL §2](../../../docs/MODEL.md#2-结构与格式) 的专家 D/H；固定 worker 数下，查表路径稳态耗时为 scalar 的 0.580–0.589，约 1.70–1.72 倍吞吐。结论适用于本次合成输入的完整 FP4 expert 调用，端到端短文本收益由 P0083 集成后另测。

| worker | 入口 | scalar 中位数 ms | lookup 中位数 ms | lookup/scalar |
| --- | --- | --- | --- | --- |
| 1 | normal | 885.749 | 521.489 | 0.589 |
| 1 | bound | 868.774 | 503.999 | 0.580 |
| 2 | normal | 443.160 | 261.095 | 0.589 |
| 2 | bound | 434.170 | 252.301 | 0.581 |
| 4 | normal | 222.831 | 131.240 | 0.589 |
| 4 | bound | 218.247 | 126.678 | 0.580 |

[实测] 32×32、128×128、512×512 合成形状的全部稳态 cell 也有收益；32×32 的 4-worker 收益最小（normal 比值 0.957，bound 0.962）。不同 worker 数的绝对耗时不可用来归因查表收益。完整数值见 `manifest.json`。

## 方法与环境

- ENV-A：双路 Intel Xeon Platinum 8350C，KVM，116 logical CPUs；固定 socket 0 的物理核 10–17，对应 CPU `20,22,24,26,28,30,32,34`，未选 SMT 兄弟核。Linux 5.15.0-72-generic，GCC 15.2.0，Release，`-fno-fast-math -ffp-contract=off`。
- 测量时间：2026-11-27 13:40:19–13:41:25（环境本地时区 +0800）。loadavg 前 `5.22 5.79 6.69`，后 `4.47 5.40 6.48`；启动前进程检查无 CTest/编译/参照计算，runner 同期 test/bench 进程快照为空。负载数包含刚结束长测试的衰减。
- 固定种子 `20261127`、route weight FP32 `1.0`、相同输入和压缩权重；weight scale 码 120–127。完整 expert 含激活量化、三次投影、SwiGLU；normal 和 construction-bound 入口分列。
- 仅 `DF_EXPERT_PRODUCT_LOOKUP=0/1` 在对照中变化。worker=1 关闭行并行，worker=2/4 固定启用。四个 cell 在同一进程轮转测量，每 cell 预热 2 次；模型形状各 7 次采样，其余按驱动自动选择轮数。表中为 wall-time 中位数。
- `cold` 模式每个 cell 独立进程，计时该进程首次 expert 调用，包含 lookup 首次建表；每 cell 单样本，仅表示首次使用延迟，不承诺硬件冷缓存。其输出和全部 workspace 逐位对照同 cell 的 warm 结果。
- 48 对进程内比较全部相同；96 次跨进程检查包含基线工件存在性、跨 worker 比较与首次调用对照，0 失败。比较完整 BF16 输出及七段 workspace。
- runner 确认 Release/source tree 后先构建 `df_quant`；本轮返回 `ninja: no work to do.`。`manifest.json` 记录库、生产源码 SHA256 与各 cell 的版本、亲和、分位数、CPU time、输出摘要。

## 复现

```bash
cmake --preset cpu-release
P0084_WORKERS='1 2 4' P0084_MODEL_ROUNDS=7 \
  bash bench/run_p0084_product_lookup_bench.sh
```

原始 JSON、BF16/workspace dump、构建与环境日志位于 `scratch/p0084-bench-measurement-1/`；提交证据为本目录 `manifest.json` 与本文。运行器每次新建 scratch 目录，拒绝覆盖已有工件。

## 正确性证据

P0084 的 `tests/quant/test_compute_parity.py`、`test_linear_parity.py`、`test_expert_parity.py` 先验证 scalar 对上一级参照，再逐位比较优化输出与中间阶段；覆盖全部合法乘积码、MXCSR、普通/bound 与行并行。Debug/Release 全量各 225 项最终通过，量化组和直接下游组 ASan/UBSan 通过。真实 `ratio1_full_block` 单步共享一次上级参照给 scalar/lookup 两侧，128432 次比较通过（2532.3 秒，固定 3 worker）。日志与真实对照报告见 `scratch/p0084-validation/`。
