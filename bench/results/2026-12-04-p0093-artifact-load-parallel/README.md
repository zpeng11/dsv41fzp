# P0093 ModelArtifact 并行 `wo_a` 冷加载对照

## 测量环境与来源

[实测] ENV-A（双路 Intel Xeon Platinum 8350C，2×29 物理核 / 116 线程，NUMA 0 为 CPU `0–57`、NUMA 1 为 `58–115`，SMT 兄弟 `2k, 2k+1`，962 GiB RAM，GCC 15.2.0），引擎 `0.1.89+dirty`（基线 `82c9f9866d` + P0093 实现）。模型形状来源为 [MODEL](../../../docs/MODEL.md)。测量全程持 `/tmp/dsv41fzp-benchmark.lock` 与 `/tmp/dsv41fzp-cpu-work.lock` 双独占锁，每次新进程、无预热、不驱逐文件页缓存，数据见 `manifest.json`。

## 真实权重冷加载 AB/BA 对照

[实测] 固定输入 `--tokens 3 --capacity 1 --generate 0`，`taskset -c 0-114:2`，`off1/on1/on2/off2` 顺序。两侧均启用 `DF_CPU_THREADPOOL=1 DF_CPU_THREADS=58 DF_CPU_AFFINITY=physical`；`off` 侧置 `DF_ARTIFACT_LOAD_PARALLEL=0`（原串行 `convert_wo_a`），`on` 侧置 `DF_ARTIFACT_LOAD_PARALLEL=1`（40 层 `wo_a` 按 32 行块共 10,240 块经 `df::platform::parallel_for_domain` 并行反量化）。

| 阶段 / 指标 | `off1` | `on1` | `on2` | `off2` | 中位数（`off` → `on`） | 加速 / 降幅 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `artifact_seconds` (s) | 18.385 | 2.264 | 2.216 | 18.372 | **18.378 → 2.240** | **8.21×（-87.81%）** |
| `lookup_init_seconds` (s) | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 → 0.002 | — |
| `session_init_seconds` (s) | 23.147 | 23.558 | 25.457 | 23.312 | 23.229 → 24.508 | — |
| `load_seconds` (s) | 41.534 | 25.824 | 27.675 | 41.685 | **41.609 → 26.749** | **1.56×（-35.71%）** |
| `wall_seconds` (s) | 489.154 | 470.627 | 472.454 | 487.473 | **488.313 → 471.540** | **1.04×（-3.43%）** |
| `peak_rss_kib` (KiB) | 33,158,160 | 33,147,796 | 33,147,836 | 33,157,996 | — | — |

4 次运行首步完整词表 logits（517,120 字节）逐字节一致（`raw_logits_equal: true`），SHA-256 均为 `1f284c8815b6357b42eed64165e8d4820a44ebe172e4149783bf21201412c2f8`，步骤输出均为 `{"position":1,"token_id":3,"greedy_token":1}`（`steps_equal: true`），测量前后源码、权重索引、Engram 表与二进制指纹不变。

## 复现命令

```bash
python3 bench/p0093_artifact_load_bench.py --output scratch/p0093-load-repro
```
