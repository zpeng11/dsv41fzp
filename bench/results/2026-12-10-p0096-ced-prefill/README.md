# P0096 CED 编码器预填充与解码器 SWA 有界重放测量

## 测量环境与来源

[实测] ENV-A（双路 Intel Xeon Platinum 8350C，2×29 物理核 / 116 线程，962 GiB RAM，GCC 15.2.0），引擎 `0.1.95`（`git_sha: 658edbfa57`，`quality_gate_short` 采样 `dirty=false`；随后落盘于同一目录导致 `abba.json`/`quality_gate_long` 检测到未追踪新文件而标 `dirty=true`，源码树与 runner 均无改动）。全部测量持双独占锁于 `taskset -c 0-114:2`（`DF_CPU_THREADPOOL=1 DF_CPU_THREADS=58 DF_CPU_AFFINITY=physical DF_CPU_SIMD=1 DF_EXPERT_PRODUCT_LOOKUP=1` 及全部算子并行 + `DF_ROUTER_PARALLEL=1 DF_ARTIFACT_LOAD_PARALLEL=1 DF_SESSION_INIT_PARALLEL=1`）执行，按用户确认的 D0062 分钟级受控门禁方案采样。

## 1. 短提示词逐位一致门禁（`L <= W`）

[实测] `short_text_hello`（`L = 2 <= W = 4`，`max_new_tokens = 4`），完整数据见 `quality_gate_short/report.json`：

- Verdict：**PASS**
- 全部 3 个对齐 logits 步：`max_abs_error = 0.0`、`max_rel_error = 0.0`、`min_cosine_similarity = 1.0`、`top1_agreement = 1.0 (3/3)`、`greedy_agreement = 1.0 (2/2)`、`nll_delta = 0.0`、`non_finite_logits_count = 0`。

## 2. 受控长于窗口 AB/BA 性能实测（`code_cpp_algorithm`，`L = 16, W = 4, max_new = 4`）

[实测] 按 `off1 / on1 / on2 / off2` 顺序执行，跳过前缀 12 tok、重放 4 tok，完整数据见 `abba.json`：

| 运行 | `DF_CED_PREFILL` | `prompt_seconds` (s) | `prefix_seconds` (12 tok) | `replay_seconds` (4 tok) | `generation_seconds` (4 tok) | `wall_seconds` (s) | 峰值 RSS (KiB) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off1` | `0` | 239.778 | — | — | 52.000 | 295.450 | 65,638,716 |
| `on1` | `1` | 90.416 | 33.486 | 56.928 | 47.159 | 141.146 | 54,422,716 |
| `on2` | `1` | 87.414 | 33.469 | 53.945 | 43.039 | 134.077 | 54,421,220 |
| `off2` | `0` | 221.345 | — | — | 42.339 | 267.474 | 65,638,836 |
| **中位数（变化）** | `0` → `1` | **230.561 → 88.915（2.59×，-61.44%）** | **33.477（2.79 s/tok）** | **55.437（13.86 s/tok）** | **47.170 → 45.099（无退化）** | **281.462 → 137.612（2.05×）** | **-17.09%** |

- 跳过前缀（编码器 0–19 + 层 20 KV-only）均速 **`2.79 s/tok`**，较 40 层单 token（`~13.86–14.41 s/tok`）提速约 **5.0×**。
- `on1` 与 `on2` 生成输出 token `[41401, 30363, 2366, 6019]` 一致；`off1` 与 `off2` 输出 `[6019, 11699, 32, 24216]` 一致。

## 3. 窄窗受控质量观测与剩余义务

[实测] `quality_gate_long/report.json` 复用 `off1`/`on1` 产物（零重复推理）在极端窄窗 `W = 4`（仅为默认局部 SWA-128 窗口的 1/32）下测得：
- `non_finite_logits_count = 0`；
- 4 步 `continuation_nll`：`baseline = 4.2231` vs `candidate = 4.4278`（`nll_delta = 0.2047`）；
- 末提示步 logits：`min_cosine_similarity = 0.8668`（窄窗截断前 12 步解码器局部 SWA 历史所致，默认 `W = 128` 窗口下的 608 tok `chat_dsml_tools` 与 5,339 tok `long_context_needle_4k` 质量门禁登记为 [P0096](../../../plan/p0096-ced-encoder-prefill.md) 剩余义务，待后续批量 prefill / GPU 后端落地后执行）。

## 4. 复现命令

```bash
taskset -c 0-114:2 python3 bench/p0096_ced_prefill_bench.py \
  --mode all --prompt-id code_cpp_algorithm \
  --short-prompt-ids short_text_hello --long-prompt-ids code_cpp_algorithm \
  --max-prompt-tokens 16 --replay-window 4 --chunk-size 4 \
  --max-new-tokens 4 --continuation-nll-tokens 4 \
  --long-min-cosine 0.90 --long-max-nll-delta 1.0 --long-max-ppl-rel-delta 1.0 \
  --workdir scratch/p0096-repro-work --output scratch/p0096-repro
```
