# P0095 会话就地重置、并行初始化校验与 Artifact 预取测量

## 测量环境与来源

[实测] ENV-A（双路 Intel Xeon Platinum 8350C，2×29 物理核 / 116 线程，962 GiB RAM，GCC 15.2.0），引擎 `0.1.93+dirty`（`70466c0c15`）。模型形状来源为 [MODEL](../../../docs/MODEL.md)。全部测量持 `/tmp/dsv41fzp-benchmark.lock` 与 `/tmp/dsv41fzp-cpu-work.lock` 双独占锁于 `taskset -c 0-114:2`（`DF_ARTIFACT_LOAD_PARALLEL=1 DF_CPU_THREADPOOL=1 DF_CPU_THREADS=58 DF_CPU_AFFINITY=physical DF_CPU_SIMD=1` 及全 6 项算子并行 + 查表）执行，完整数据见 `manifest.json`。

## 1. `session_init_seconds` AB/BA 对照（`DF_SESSION_INIT_PARALLEL` `0` vs `1`）

[实测] 固定输入 `--tokens 3 --capacity 1 --generate 0`，按 `off1/on1/on2/off2` 顺序：

| 运行 | `DF_SESSION_INIT_PARALLEL` | `artifact_seconds` (s) | `session_init_seconds` (s) | `load_seconds` (s) | `model_seconds` (s) | `wall_seconds` (s) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `off1` | `0` | 2.244 | 23.362 | 25.608 | 32.932 | 59.818 |
| `on1` | `1` | 2.226 | 1.550 | 3.778 | 33.014 | 38.047 |
| `on2` | `1` | 2.221 | 1.773 | 3.995 | 32.960 | 38.113 |
| `off2` | `0` | 2.233 | 23.389 | 25.624 | 32.649 | 59.457 |
| **中位数（降幅）** | `0` → `1` | 2.239 → 2.224 | **23.376 → 1.661（14.07×，-92.89%）** | **25.616 → 3.886（6.59×）** | 32.790 → 32.987 | **59.638 → 38.080** |

4 次运行首步完整词表 logits（517,120 字节）逐字节一致，SHA-256 均为 `1f284c8815b6357b42eed64165e8d4820a44ebe172e4149783bf21201412c2f8`，输出 `{"position":1,"token_id":3,"greedy_token":1}`。

## 2. `--serve-stdio` 就地重置延迟（目标 `< 10 ms`）

[实测] 同 58 核配置启动常驻 `df_model_run --serve-stdio --capacity 4`（启动加载 `load_seconds = 3.727 s`，其中 `session_init_seconds = 1.471 s`）：

- 请求 `r1`（`tokens=[3], reset=true`）推进至 `position=1` 后，显式 `op:"reset"` 耗时 **`0.151 ms`**（`reset_seconds=0.000150819`）。
- 经 `r2`（`tokens=[4]`）污染状态后，独立请求 `r3`（`tokens=[3], reset=true`）就地重置耗时 **`0.149 ms`**（`reset_seconds=0.000149`）。
- `r1` 与 `r3` 完整 logits 均与 `off1` 基线逐字节一致（SHA-256 `1f284c88...`）。

## 3. `DF_ARTIFACT_PREFETCH` 受控对照（`DF_SESSION_INIT_PARALLEL=1`）

[实测] ENV-A 宿主页缓存已温状态下，排除 202.76 GB Engram 表与 278.59 GB 路由 `w_packed`：

| 模式 | `artifact_seconds` (s) | `session_init_seconds` (s) | `load_seconds` (s) | `model_seconds` (s) | `wall_seconds` (s) | 峰值 RSS (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0`（关） | 2.207 | 1.420 | 3.629 | 32.561 | 37.351 | 33,156,800 |
| `sequential` | 2.219 | 1.473 | 3.693 | 33.115 | 37.936 | 33,156,516 |
| `willneed` | 2.205 | 1.664 | 3.870 | 33.144 | 38.169 | 33,156,796 |

三档完整 logits 均与 `off1` 逐字节一致（`1f284c88...`）；温页缓存下 `willneed` 带来约 `0.24 s` 内核建议开销且无提速，故保持默认关闭。

## 4. 复现命令

```bash
python3 bench/p0095_session_reset_init_bench.py --output scratch/p0095-repro
```
