# P0084 真实短文本查表开关对照

## 结论

[实测] ENV-A、引擎 `0.1.83`、提交 `8a7d778d3f65d0c441f76f47c5454ddd2f02a31d`、dirty=false。固定 3-worker 行并行及 CPU `0,2,4`，只切换 `DF_EXPERT_PRODUCT_LOOKUP=0/1`。`Hello world` 两 prompt + 两回喂的四步执行，查表侧外层墙钟降低 **9.63%**，模型计算降低 **9.98%**；完整 logits、步骤、生成 token 与文本相同。

| 项目 | scalar | lookup |
| --- | ---: | ---: |
| 外层墙钟 s | 1269.555 | 1147.313 |
| 运行器 total s | 1267.916 | 1145.658 |
| artifact 加载 s | 18.270 | 18.337 |
| session 初始化 s | 23.081 | 23.125 |
| 加载合计 s | 41.353 | 41.463 |
| prompt 两步 s | 604.851 | 544.674 |
| 后续回喂两步 s | 621.712 | 559.521 |
| Engram 供行合计 s | 0.001986 | 0.002013 |
| 模型计算合计 s | 1226.559 | 1104.191 |
| 峰值 RSS KiB | 42374372 | 42374416 |

RSS 两侧约 40.411 GiB。模型计时覆盖整个 `session.step`；外层墙钟另含 Python 编解码、进程启停。模型代表形状微基准见 [局部测量](../2026-11-27-p0084-product-lookup/README.md)，局部加速比不等同于端到端加速比。

## 输入与一致性

- 固定真实 checkpoint/Engram/tokenizer 指纹见 `manifest.json`；模型结构来源为 [MODEL](../../../docs/MODEL.md)。
- 原始文本 `Hello world`，prompt IDs `[19923,2058]`，capacity=4，文本入口 generate=3，对应底层两次反馈。
- 四步输入/预测：`19923→271`、`2058→201`、`201→1`、`1→201`；生成 `[201,1,201]`，解码文本 `"\n\n"`。
- 四步完整 logits 共 2068480 字节，两侧 SHA256 均为 `12f3a212d19e884ce512bed473e4616e2dd2ba5c6c636e2b0633c9e5593cb3a5`；驱动同时比较完整 steps、prompt/generated IDs 和 decoded text。

## 方法与环境

- 双路 Intel Xeon Platinum 8350C、KVM、Linux 5.15.0-72-generic、GCC 15.2.0 Release；CPU `0,2,4` 为 socket/NUMA 0 的三个不同物理核，固定亲和。
- `DF_EXPERT_ROW_PARALLEL=1`、`DF_EXPERT_ROW_WORKERS=3` 两侧相同；scalar 的查表开关为 0、lookup 为 1。环境显式覆盖继承值。
- 共享 `/tmp/dsv41fzp-benchmark.lock` 的独占 `flock` 覆盖构建确认和两侧测量；本轮其他构建、CTest 与参照计算均在测量前结束。逐侧前后进程/负载快照见 manifest。
- 顺序单次、scalar 在前、lookup 在后；每侧新进程，不做预热或文件页缓存驱逐，不能视为相同冷缓存。第一次 lookup 的建表计入首步模型时间。计时期间不计算 oracle。
- loadavg：scalar 前 `4.96 4.40 3.90`、后 `2.83 4.11 4.30`；lookup 后 `8.72 5.10 4.36`。结果只适用于记录的输入、亲和及背景负载。
- 运行前刷新版本并构建 `df_model_run`，manifest 保存源码、执行器、工件指纹与 version/git_sha/dirty。本次改动只在共享基线驱动新增 `--comparison product-lookup`，不复制文本或数值执行路径。

## 复现

```bash
flock /tmp/dsv41fzp-benchmark.lock \
  /root/dsv41fzp/scratch/p0079-draft/table-env/bin/python bench/p0083_text_baseline.py \
  --comparison product-lookup --build-dir build/cpu-release \
  --runner build/cpu-release/src/program/df_model_run \
  --checkpoint /mnt/pfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027 \
  --engram-tables /root/dsv41fzp/scratch/p0079-validation/engram_tables.bin \
  --tokenizer third_party/reference/tokenizer.json \
  --output scratch/p0084-text-lookup-e2e-new --cpus 0,2,4 --workers 3 \
  --text 'Hello world' --capacity 4 --generate 3
```

原始工件：`scratch/p0084-text-lookup-e2e-01/`。本目录 manifest 归档分项与溯源，二进制 logits 留在 scratch。

## 集成验证

P0083 同步后显式启用 lookup 和 3-worker：Release 专家/直接下游/artifact/text 定向 24/24（329.93 s）、Debug artifact/text 4/4（745.43 s）、artifact ASan/UBSan 3/3（1268.16 s）。日志和环境命令见 `scratch/p0084-integration/`。

前轮 Debug/Release 全量各 225 项、量化/直接下游 sanitizer 与真实 `ratio1_full_block` 单步证据沿用；P0083 未改其数值源码、参照、执行器或构建契约，当前 quant 源码及 Release 库哈希与局部测量 manifest 相同。新增四步文本组合已由上述三配置验证覆盖。真实单步代表共用 FP4 专家路径，128432 次比较通过；普通/bound 差异由小尺寸组合覆盖。
