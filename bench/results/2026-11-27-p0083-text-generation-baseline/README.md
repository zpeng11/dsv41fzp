# P0083 真实短文本 CPU 基线

## 输入与环境

- 日期：2026-11-27；ENV-A（`docs/BUILD.md §1`），Linux 5.15.0-72-generic x86_64，双路 Xeon Platinum 8350C，116 个逻辑 CPU，KVM；模型规格见 `docs/MODEL.md`。
- version：`0.1.82+dirty`；git_sha：`033548577f23c45234b61f95fe8c6062fbde3a65`；dirty：`true`。P0083 未提交工作树；运行器及源码 SHA-256 记录于原始 manifest。
- Release，GCC 15.2.0；Python 3.12.8，tokenizers 0.22.1。实际编译器与 CMake 版本、CPU 拓扑见 manifest。
- checkpoint：`/mnt/pfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027`。
- tokenizer：`third_party/reference/tokenizer.json`；三表：`/root/dsv41fzp/scratch/p0079-validation/engram_tables.bin`。manifest 保存 checkpoint 索引、tokenizer、三表指纹；权重只读共享。
- raw text：`Hello world`，prompt token：`[19923,2058]`；capacity=4；生成 3 个输出 token，即消费 2 个 prompt 后回喂 2 步。
- 两侧均 `taskset -c 0,2,4`，socket 0 的三个不同物理核；串行 `DF_EXPERT_ROW_PARALLEL=0`，并行 `=1`，均显式 `DF_EXPERT_ROW_WORKERS=3`。

## 方法

`bench/p0083_text_baseline.py` 在计时前刷新版本元数据并构建运行器，串行、并行各运行一次。每侧为新进程，不预热、不驱逐共享文件页缓存；串行先、并行后，冷热条件不等价。前置编译、等待其他工作树长测及 oracle 均不计时。运行期间没有本项目其他编译、CTest 或真实参照任务；前后进程快照保留在 manifest，宿主其他负载不受本测试控制。

`wall_seconds` 包含 Python 编解码、子进程启停；运行器 `total_seconds` 为加载和逐步供行/计算/输出区段之和，不含完整进程生命周期。prompt 时间包含首个生成 token 的预测，generation 仅含后续两次回喂；两者包含输出时间。模型 mmap 的缺页可能发生在计算期。

串行前/后 loadavg（1/5/15 分钟）：`4.17/5.30/6.44` → `1.96/2.89/3.78`；并行前/后：`1.96/2.89/3.78` → `3.13/3.95/4.05`。

## 结果

| 分项 | 串行 | 3-worker |
| --- | ---: | ---: |
| 外层墙钟 / s | 1889.561410 | 1281.226604 |
| artifact 加载 / s | 18.371653 | 18.344076 |
| lookup 初始化 / s | 0.001533 | 0.001500 |
| session 初始化 / s | 20.155563 | 19.868553 |
| 加载合计 / s | 38.528749 | 38.214130 |
| prompt 消费（2 步）/ s | 917.198043 | 612.751171 |
| 后续回喂（2 步）/ s | 932.134230 | 628.604726 |
| Engram 供行合计 / s | 1.649819 | 1.436010 |
| 模型计算合计 / s | 1847.679172 | 1239.917582 |
| 计时区段合计 / s | 1887.861022 | 1279.570026 |
| 峰值 RSS / KiB | 42374100 | 42374388 |

逐位置模型计算（s）：串行 `[454.491788,461.870170,463.928377,467.388837]`，并行 `[301.421782,310.270574,312.123710,316.101517]`。供行（s）：串行 `[0.415459,0.418048,0.406799,0.409513]`，并行 `[0.653616,0.403525,0.378356,0.000513]`。

本次外层墙钟比值 1.474807×，并行耗时减少 32.1945%；该比值仅描述本次环境、顺序和输入。供行不是该运行的主要耗时，模型计算占据绝大多数时间；本次边界计时不能将模型内部成本归因到具体 kernel。两侧峰值 RSS 约 40.411 GiB。

两侧所有步骤、输出 token 和解码文本相同：

| position | 输入 token | greedy token | 用途 |
| --- | ---: | ---: | --- |
| 1 | 19923 | 271 | prompt 中间预测 |
| 2 | 2058 | 201 | 首个生成 token |
| 3 | 201 | 1 | 第二个生成 token |
| 4 | 1 | 201 | 第三个生成 token |

生成 token 为 `[201,1,201]`，跳过特殊 token 后解码文本为 JSON 字符串 `"\n\n"`。固定步数运行不在 EOS 提前停止。四步完整 logits 共 2,068,480 字节，两侧 SHA-256 均为 `12f3a212d19e884ce512bed473e4616e2dd2ba5c6c636e2b0633c9e5593cb3a5`；这是开关两侧一致性，不替代上一级数值参照。

## 复现

在 P0083 工作树、其他重任务结束后执行；输出目录必须不存在：

```bash
PY=/root/dsv41fzp/scratch/p0079-draft/table-env/bin/python
flock /tmp/dsv41fzp-benchmark.lock "$PY" bench/p0083_text_baseline.py \
  --build-dir build/cpu-release --runner build/cpu-release/src/program/df_model_run \
  --checkpoint /mnt/pfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027 \
  --engram-tables /root/dsv41fzp/scratch/p0079-validation/engram_tables.bin \
  --tokenizer third_party/reference/tokenizer.json \
  --output scratch/p0083-baseline-new --cpus 0,2,4 --workers 3 \
  --text 'Hello world' --capacity 4 --generate 3
```

原始工件：`scratch/p0083-baseline-01/{input,manifest,serial,parallel,serial.metrics,parallel.metrics,serial.run,parallel.run}.json`，两侧 `*.logits.bin` 与空 `*.stderr`。原始生成物不入 Git。`manifest.json` 包含输入/执行器/源码指纹、命令、环境与两侧匹配结果。

数值门禁：`tests/artifact/test_model_artifact.py` 通过小尺寸两 prompt + 两回喂的 132 项完整 logits/greedy 比较，并以同夹具比较文本入口全部 logits、输出 token 与独立 piece 解码。Debug/Release 全部 225 项及模型组、artifact 组 ASan 通过；证据入口见 `plan/p0083-text-generation-baseline.md`。
