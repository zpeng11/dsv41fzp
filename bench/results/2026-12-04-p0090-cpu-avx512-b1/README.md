# P0090 CPU AVX-512F 位精确微核 58 核 AB/BA 与归因对照

## 测量环境与来源

[实测] ENV-A（双路 Intel Xeon Platinum 8350C，2×29 物理核 / 116 线程，NUMA 0 为 CPU `0–57`、NUMA 1 为 `58–115`，962 GiB RAM，GCC 15.2.0），引擎 `0.1.89`（`git_sha: 2079e2c4a259a282c8b02400aa19b1e3955d2f24`，`dirty: false`）。模型形状来源为 [MODEL](../../../docs/MODEL.md)。全部测量持 `/tmp/dsv41fzp-benchmark.lock` 与 `/tmp/dsv41fzp-cpu-work.lock` 双独占锁运行，每次新进程、无预热、不驱逐页缓存；源码与依赖指纹前后校验一致（`fingerprints_unchanged: true`）。

## 1. 58 核真实权重四步 AB/BA 对照

[实测] 固定输入 `Hello world`（`--capacity 4 --generate 3`，2 prompt + 2 回喂），`taskset -c 0-114:2`，`DF_CPU_THREADPOOL=1 DF_CPU_THREADS=58 DF_CPU_AFFINITY=physical DF_EXPERT_PRODUCT_LOOKUP=1 DF_MODEL_PROFILE=0` 及全六项算子域开关（`DF_EXPERT_ROW_PARALLEL`、`DF_PROJECTION_ROW_PARALLEL`、`DF_HEAD_PARALLEL`、`DF_ATTENTION_PARALLEL`、`DF_SHARED_EXPERT_PARALLEL`、`DF_ENGRAM_PARALLEL`）均为 `1`，仅切换 `DF_CPU_SIMD=0`（`off`）与 `DF_CPU_SIMD=1`（`on`），按 `off1/on1/on2/off2` 顺序运行，完整记录见 `abba58-manifest.json`。

| 运行 | `DF_CPU_SIMD` | 外层墙钟 s | 模型计算 s | 峰值 RSS KiB |
| --- | --- | ---: | ---: | ---: |
| `off1` | `0` | 230.451 | 186.051 | 42369804 |
| `on1` | `1` | 199.716 | 155.603 | 42369476 |
| `on2` | `1` | 199.458 | 155.122 | 42368124 |
| `off2` | `0` | 229.803 | 185.643 | 42368800 |
| **中位数（降幅）** | `0` → `1` | **230.127 → 199.587（-13.27%）** | **185.847 → 155.362（-16.40%）** | — |

全部四次运行的完整词表 logits（2,068,480 字节）逐字节一致，SHA-256 均为 `12f3a212d19e884ce512bed473e4616e2dd2ba5c6c636e2b0633c9e5593cb3a5`；`generated_token_ids` 均为 `[201, 1, 201]`，`generated_text` 均为 `"\n\n"`。

## 2. 58 核 `DF_MODEL_PROFILE=1` 组件归因（`DF_CPU_SIMD=1`）

[实测] 与 §1 相同 58 核开关并启用 `DF_MODEL_PROFILE=1` 单次运行，外层墙钟 `200.792 s`、模型计算 `156.889 s`、峰值 RSS `42369088 KiB`，完整 logits SHA-256 同为 `12f3a212d19e884ce512bed473e4616e2dd2ba5c6c636e2b0633c9e5593cb3a5`，详见 `profile58-manifest.json`。

| 独占分项 | 四步秒数 | 模型时间占比 | 调用次数 |
| --- | ---: | ---: | ---: |
| `routed_experts` | 97.721 | 62.29% | 160 |
| `attention_body` | 23.723 | 15.12% | 160 |
| `mhc` | 16.200 | 10.33% | 964 |
| `attention_projection` | 13.909 | 8.87% | 320 |
| `shared_expert` | 2.647 | 1.69% | 160 |
| `head` | 1.559 | 0.99% | 4 |
| `engram` | 0.993 | 0.63% | 8 |

分项合计 `156.752 s`，未归类模型时间 `0.137 s`。相对 P0087 基线归因（`attention_projection` 20.107 s、`shared_expert` 5.642 s），`shared_expert` 降至 2.647 s（-53.08%），`attention_projection` 降至 13.909 s（-30.83%），`routed_experts` 由 106.380 s 降至 97.721 s（其中剩余耗时主要由 `run_route` 单线程 BF16 路由打分与冷页读取主导）。

## 3. 复现命令

```bash
python3 bench/p0090_avx512_bench.py --mode all \
  --output bench/results/2026-12-04-p0090-cpu-avx512-b1 \
  --workdir scratch/p0090-bench-raw
```
