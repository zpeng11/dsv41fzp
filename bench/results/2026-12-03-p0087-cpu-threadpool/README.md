# P0087 CPU 常驻线程池与多核扩展对照

## 测量环境与来源

[实测] ENV-A（双路 Intel Xeon Platinum 8350C，2×29 物理核 / 116 线程，NUMA 0 为 CPU `0–57`、NUMA 1 为 `58–115`，SMT 兄弟 `2k, 2k+1`，962 GiB RAM，GCC 15.2.0），引擎 `0.1.86+dirty`。模型形状来源为 [MODEL](../../../docs/MODEL.md)。全部测量持 `/tmp/dsv41fzp-benchmark.lock` 与 `/tmp/dsv41fzp-cpu-work.lock` 独占运行，每次新进程、无预热、不驱逐页缓存。

**版本口径**：实现提交 `211908db59`（含 `src/platform/cpu_thread_pool.cpp` 三处 `generation.store` `memory_order_seq_cst` 修复 GCC 15 `atomic_wait.h` 唤醒屏障）上已完成微基准（`micro-postfix-manifest.json`）、58 核 AB/BA（`abba58-postfix-manifest.json`）与 58 核归因（`profile58-postfix-manifest.json`）重测，与全部 CTest/ASan 及 100k 次唤醒压测同源码；同 3 核（`abba3-manifest.json`）与单路 29 核（`abba29-manifest.json`）为该三词屏障修复前同 `src/`（SHA `1e92df3c57`）的实测，并保留修复前 58 核与微基准 manifest 供对照（原始工件索引见 `artifacts.json`、`micro-v2-artifacts.json`）。

## 1. 分发与扩展微基准（`211908db59`）

[实测] `bench/p0087_dispatch_bench.cpp`（4096 行确定性整数回调，非模型算子），对比 `DF_CPU_THREADPOOL=0`（逐次 `pthread_create`/`pthread_join`）与 `DF_CPU_THREADPOOL=1`（常驻池，`DF_CPU_AFFINITY=physical`，`taskset` 绑定对应偶号物理核）。每配置新进程 1 次未计时预热 + 21 次计时中位数；24 跑原始二进制输出逐字节一致（`raw_outputs_equal: true`），完整数据见 `micro-postfix-manifest.json`（脚本负控校验见 `micro-v2-checks.json`）。

| 物理核 | dispatch（`inner=1`）逐次 µs | dispatch 常驻池 µs | 分发加速 | compute（`inner=4096`）逐次 ms | compute 常驻池 ms | 常驻池相对 1 核 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.54 | 5.80 | 0.78× | 33.703 | 33.702 | 1.00× |
| 3 | 38.62 | 4.88 | 7.91× | 11.278 | 11.246 | 3.00× |
| 8 | 131.59 | 4.22 | 31.18× | 4.351 | 4.220 | 7.99× |
| 16 | 308.96 | 4.65 | 66.44× | 4.549 | 2.136 | 15.78× |
| 29 | 604.48 | 6.53 | 92.57× | 2.895 | 1.177 | 28.64× |
| 58 | 1280.05 | 92.75 | 13.80× | 2.030 | 0.664 | 50.78× |

## 2. 真实权重四步端到端 AB/BA 对照

[实测] 固定输入 `Hello world`（`--capacity 4 --generate 3`，2 prompt + 2 回喂）、`DF_EXPERT_PRODUCT_LOOKUP=1`、`DF_MODEL_PROFILE=0`、`off1/on1/on2/off2` 顺序。`off` 侧固定为 P0085 3-worker 基线（`DF_EXPERT_ROW_PARALLEL=1 DF_EXPERT_ROW_WORKERS=3 DF_PROJECTION_ROW_PARALLEL=1`，CPU `0,2,4`）；`on` 侧启用 `DF_CPU_THREADPOOL=1` 及全部六项算子域开关（`DF_EXPERT_ROW_PARALLEL`、`DF_PROJECTION_ROW_PARALLEL`、`DF_HEAD_PARALLEL`、`DF_ATTENTION_PARALLEL`、`DF_SHARED_EXPERT_PARALLEL`、`DF_ENGRAM_PARALLEL`）。

| 组别与版本 | 亲和与 CPU | 运行 | 外层墙钟 s | 模型计算 s | 峰值 RSS KiB |
| --- | --- | --- | ---: | ---: | ---: |
| **双路 58 核（`211908db59`，最终代码）** | `physical`（`0-114:2`） | off1 / off2 | 851.844 / 849.603 | 809.058 / 806.678 | 42374384 / 42374376 |
| `abba58-postfix-manifest.json` | | on1 / on2 | 213.222 / 211.354 | 170.199 / 168.386 | 42369284 / 42368076 |
| | | **中位数（降幅）** | **850.723 → 212.288（-75.05%）** | **807.868 → 169.293（-79.04%，4.77×）** | — |
| **单路 29 核（修复前 `1e92df3c57`）** | `numa:0`（`0-56:2`） | off1 / off2 | 849.934 / 849.169 | 807.022 / 806.218 | 42374368 / 42374420 |
| `abba29-manifest.json` | | on1 / on2 | 223.038 / 222.176 | 179.968 / 179.239 | 42372224 / 42372932 |
| | | **中位数（降幅）** | **849.551 → 222.607（-73.80%）** | **806.620 → 179.604（-77.73%，4.49×）** | — |
| **3 核同核对照（修复前 `1e92df3c57`）** | `list:0,2,4`（`0,2,4`） | off1 / off2 | 848.144 / 852.502 | 805.204 / 809.570 | 42374472 / 42374256 |
| `abba3-manifest.json` | | on1 / on2 | 610.131 / 609.644 | 566.910 / 566.614 | 42374564 / 42374584 |
| | | **中位数（降幅）** | **850.323 → 609.888（-28.28%）** | **807.387 → 566.762（-29.80%，1.42×）** | — |

（修复前 `1e92df3c57` 的 `abba58-manifest.json` 中位数为墙钟 206.716 s / 模型 162.357 s，与最终 `seq_cst` 版本差异在 4% 内。）全部 18 次真实权重四步运行的完整词表 logits（2,068,480 字节）SHA-256 逐字节一致为 `12f3a212d19e884ce512bed473e4616e2dd2ba5c6c636e2b0633c9e5593cb3a5`（与 [P0085 基线](../2026-11-30-p0085-projection-parallel/README.md) 一致），`generated_token_ids` 均为 `[201, 1, 201]`，`generated_text` 均为 `"\n\n"`。

## 3. 58 核优化后组件归因（`211908db59`）

[实测] 双路 58 物理核（`DF_CPU_AFFINITY=physical`，`taskset -c 0-114:2`）开启全部六项算子域开关与 `DF_MODEL_PROFILE=1` 单次运行，外层墙钟 `212.386 s`、模型计算 `168.373 s`、峰值 RSS `42369040 KiB`（`metrics` `peak_rss_kib: 42368788`），详见 `profile58-postfix-manifest.json`。

| 独占分项 | 四步秒数 | 模型时间占比 | 调用次数 |
| --- | ---: | ---: | ---: |
| `routed_experts` | 106.380 | 63.18% | 160 |
| `attention_projection` | 20.107 | 11.94% | 320 |
| `attention_body` | 19.198 | 11.40% | 160 |
| `mhc` | 14.690 | 8.72% | 964 |
| `shared_expert` | 5.642 | 3.35% | 160 |
| `head` | 1.347 | 0.80% | 4 |
| `engram` | 0.879 | 0.52% | 8 |

分项合计 `168.243 s`，未归类模型时间 `0.129 s`。优化后 `routed_experts` 成为首要瓶颈（63.18%），对应后续 `src/kernels/cpu/` AVX-512F/VNNI 微核目标。

## 4. P0089 基线整合验证（P0087，`0.1.88+dirty`）

[实测] ENV-A、基线 `54b57d1252` 的整合工作树，以最终 `seq_cst` 屏障代码完整补跑 3 / 29 核 AB/BA。沿用 §2 输入、开关、亲和、双独占锁与页缓存策略，计时期间源码和依赖指纹不变。

| 配置 | off / on 墙钟中位数 s | off / on 模型中位数 s | 模型加速 |
| --- | ---: | ---: | ---: |
| 3 核 `list:0,2,4` | 850.801 / 610.907 | 807.731 / 567.485 | 1.42× |
| 29 核 `numa:0` | 848.764 / 245.037 | 805.718 / 201.980 | 3.99× |

两组均完成 off1/on1/on2/off2，完整 logits 字节、prompt/output token、文本和 steps 一致，墙钟与模型时间严格更快。新增安全证据：[3 核](integration-abba3-manifest.json)、[29 核](integration-abba29-manifest.json)。历史 58 核最终屏障版测量仍标 `0.1.86+dirty`；当前生产源码、文本执行链、依赖哈希与规范化 Release 编译命令一致，MODEL 差异仅验证规则，[复用核验](integration-reuse58-manifest.json) 保留旧测量来源与完整 logits 哈希。

[实测] Debug 303/303（平台 4 项 1752.22 s + 其余 299 项 1533.03 s），Release 303/303（1360.00 s），quant ASan 52/52（183.05 s），core ASan 156/156。core 后台时限保留 107+47 个已通过测试，后续 parity 与 runner 原 workers `1,3,4,7` 两片完成覆盖；未将中断计为通过，测试无失败。ASan 使用 P0089 C++ 局部 wrapper，保留全部 sanitizer 检查。[验证 manifest](integration-validation-manifest.json) 收录精确库存、各次通过名单、源码/二进制/日志哈希与复现入口；新增工件仅白名单字段，不复制进程凭据快照。

## 5. 复现命令

```bash
# 微基准（需独占锁，脚本内部持有 /tmp/dsv41fzp-benchmark.lock）
python3 bench/p0087_dispatch_bench.py --output scratch/p0087-micro-repro

# 端到端四步 AB/BA（--workers 取 3 / 29 / 58）与 58 核归因
python3 bench/p0087_cpu_threadpool.py abba --workers 58 --output scratch/p0087-abba58-repro
python3 bench/p0087_cpu_threadpool.py profile --workers 58 --output scratch/p0087-profile58-repro
```
