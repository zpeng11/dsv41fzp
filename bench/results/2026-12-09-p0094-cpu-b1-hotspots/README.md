# P0094 CPU Tier B1 剩余热点归因、冷/热页对照与 58 核 AB/BA

## 测量环境与来源

[实测] ENV-A（双路 Intel Xeon Platinum 8350C，2×29 物理核 / 116 线程，NUMA 0 为 CPU `0–57`、NUMA 1 为 `58–115`，962 GiB RAM，GCC 15.2.0），引擎 `0.1.93`（`git_sha: c9ed6503755bd296be3c49f26e5f89dd37a29038`，`dirty: false`）。模型形状来源为 [MODEL](../../../docs/MODEL.md)。全部测量持 `/tmp/dsv41fzp-benchmark.lock` 与 `/tmp/dsv41fzp-cpu-work.lock` 双独占锁运行，不驱逐页缓存；源码与依赖指纹前后校验一致（`fingerprints_unchanged: true`）。

## 1. 58 核真实权重四步 AB/BA 对照

[实测] 固定输入 `Hello world`（`--capacity 4 --generate 3`，2 prompt + 2 回喂），`taskset -c 0-114:2`，`DF_CPU_THREADPOOL=1 DF_CPU_THREADS=58 DF_CPU_AFFINITY=physical DF_ARTIFACT_LOAD_PARALLEL=1 DF_EXPERT_PRODUCT_LOOKUP=1 DF_MHC_PARALLEL=0 DF_MODEL_PROFILE=0` 及六项算子域开关（`DF_EXPERT_ROW_PARALLEL`、`DF_PROJECTION_ROW_PARALLEL`、`DF_HEAD_PARALLEL`、`DF_ATTENTION_PARALLEL`、`DF_SHARED_EXPERT_PARALLEL`、`DF_ENGRAM_PARALLEL`）均为 `1`，切换 `DF_CPU_SIMD=0 DF_ROUTER_PARALLEL=0`（`off`）与 `DF_CPU_SIMD=1 DF_ROUTER_PARALLEL=1`（`on`），按 `off1/on1/on2/off2` 运行，完整记录见 `abba58-manifest.json`。

| 运行 | `DF_CPU_SIMD` / `DF_ROUTER_PARALLEL` | 外层墙钟 s | 模型计算 s | 峰值 RSS KiB | `ru_majflt` | `ru_minflt` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `off1` | `0` / `0` | 193.627 | 164.424 | 42369080 | 10 | 13,922,019 |
| `on1` | `1` / `1` | 80.259 | 50.738 | 42369832 | 7 | 13,687,126 |
| `on2` | `1` / `1` | 77.403 | 49.649 | 42370540 | 9 | 13,956,545 |
| `off2` | `0` / `0` | 193.046 | 165.167 | 42369424 | 23 | 14,037,085 |
| **中位数（降幅）** | `0/0` → `1/1` | **193.336 → 78.831（-59.23%，2.45×）** | **164.796 → 50.194（-69.54%，3.28×）** | — | — | — |

相对 [P0090 归档](../2026-12-04-p0090-cpu-avx512-b1/README.md)（仅 FP4/FP8 AVX-512F，`model_seconds = 155.362 s`），模型计算再降 `67.69%`（`3.10×`）。全部四跑（及下述冷/热与归因五跑，共九跑）的完整词表 logits（2,068,480 字节）逐字节一致，SHA-256 均为 `12f3a212d19e884ce512bed473e4616e2dd2ba5c6c636e2b0633c9e5593cb3a5`；`generated_token_ids` 均为 `[201, 1, 201]`，`generated_text` 均为 `"\n\n"`。

`DF_MHC_PARALLEL=1` 探针测得 `mhc` 由 `9.480 s` 增至 `10.173 s`（总 `model_seconds` `50.447 → 52.320 s`），并行栅栏开销大于收益，因此正式开关组合保持 `DF_MHC_PARALLEL=0`。

## 2. 58 核 `DF_MODEL_PROFILE=1 DF_MODEL_PROFILE_DETAIL=1` 子区段归因

[实测] 与 §1 `on` 相同 58 核开关并启用 `DF_MODEL_PROFILE=1 DF_MODEL_PROFILE_DETAIL=1`，外层墙钟 `77.112 s`、模型计算 `49.681 s`、峰值 RSS `42370232 KiB`（已归类 `49.628 s`，未归类 `0.053 s`），详见 `profile58-manifest.json`；对照阶段 1 子归因基线（提交 `6fe4945`，仅 P0090 AVX-512F，`model_seconds = 143.933 s`）：

| 独占分项 | 类别 | 阶段 1 基线 s | P0094 实测 s | 模型时间占比 | 降幅 | 调用次数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `routed_experts`（胶水） | top | 23.259 | 23.616 | 47.54% | +1.53% | 160 |
| `routed_router` | detail | 68.807 | 2.056 | 4.14% | **-97.01%** | 160 |
| `routed_fp4_gemv` | detail | 1.471 | 1.493 | 3.00% | +1.50% | 2880 |
| `routed_act_quant` | detail | 0.125 | 0.125 | 0.25% | 0.00% | 1920 |
| `routed_swiglu` | detail | 0.067 | 0.066 | 0.13% | -1.49% | 960 |
| `mhc` | top | 14.565 | 9.506 | 19.13% | **-34.73%** | 964 |
| `attention_projection` | top | 10.456 | 7.452 | 15.00% | **-28.73%** | 320 |
| `shared_expert` | top | 1.669 | 1.814 | 3.65% | +8.69% | 160 |
| `head` | top | 1.527 | 1.187 | 2.39% | -22.27% | 4 |
| `attention_sparse` | detail | 8.106 | 0.855 | 1.72% | **-89.45%** | 160 |
| `engram` | top | 0.990 | 0.794 | 1.60% | -19.80% | 8 |
| `attention_body`（RoPE/KV 等） | top | 8.950 | 0.511 | 1.03% | **-94.29%** | 160 |
| `attention_indexer` | detail | 0.936 | 0.090 | 0.18% | **-90.38%** | 29 |
| `attention_compressor` | detail | 2.879 | 0.062 | 0.12% | **-97.85%** | 12 |

四大目标热点合并降幅（阶段 1 → P0094）：`routed_experts` 总计 `93.729 → 27.356 s`（`-70.81%`）、`attention_body` 总计 `20.871 → 1.518 s`（`-92.73%`）、`mhc` `14.565 → 9.506 s`（`-34.73%`）、`attention_projection` `10.456 → 7.452 s`（`-28.73%`）。阶段 1 子归因确认 `routed_act_quant`（`0.09%`）与 `routed_swiglu`（`0.05%`）均低于 `D0067` 2% 门控阈值，保持默认 scalar。

## 3. 跨进程与同进程（`--serve-stdio`）冷/热页缺页对照

[实测] 在 `on` + `DF_MODEL_PROFILE=1 DF_MODEL_PROFILE_DETAIL=1` 下执行跨进程连续两跑与同进程 `--serve-stdio` 连续两次 `reset=true` 请求，详见 `cold-warm-manifest.json`：

| 模式与跑次 | 外层墙钟 s | 模型计算 s | `majflt` | `minflt` | `utime` / `stime` | logits SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 跨进程 `proc1_cold` | 77.435 | 49.723 | 2 | 13,967,621 | 276.47 s / 56.11 s | `12f3a212...` |
| 跨进程 `proc2_warm` | 79.831 | 50.081 | 8 | 13,771,815 | 272.43 s / 57.78 s | `12f3a212...` |
| 同进程 `stdio_req1_cold` | 49.620 | 49.613 | 0 | 6,031,427 | 23,894 / 4,408 ticks | `12f3a212...` |
| 同进程 `stdio_req2_warm` | 65.264 | 48.725 | 0 | 3,231,806 | 25,692 / 1,223 ticks | `12f3a212...` |

跨进程与同进程主缺页 `majflt` 均近零（`0–8`），权重已驻留 962 GiB OS 页缓存，非 `/mnt/pfs/` 磁盘 I/O 主导；同进程二跑次缺页 `minflt` 降 `46.42%`、内核态时间降 `72.25%`，`model_seconds` 仅降 `0.888 s`（`-1.79%`），确认剩余耗时以计算与内存访问为主。

## 4. 复现命令

```bash
python3 bench/p0094_hotspots_bench.py --mode all --router-parallel \
  --output bench/results/2026-12-09-p0094-cpu-b1-hotspots \
  --workdir scratch/p0094-formal-raw
```
