# P0085 CPU 投影热点与端到端对照

## 归因

[实测] ENV-A、引擎 `0.1.84+dirty`、SHA `53a0e08876f09978e6dec7314ae248d5b5c06516`。固定 CPU `0,2,4`、FP4 LUT 开启及 3-worker 行并行；`Hello world` 两 prompt＋两回喂，`DF_MODEL_PROFILE=1`。模型形状来源为 [MODEL](../../../docs/MODEL.md)，工件、命令、硬件及源码指纹见 `profile-manifest.json`。

| 独占分项 | 四步秒数 | 模型时间占比 |
| --- | ---: | ---: |
| 注意力输入/输出投影 | 445.295 | 40.30% |
| routed 专家 | 263.600 | 23.85% |
| 注意力主体 | 170.760 | 15.45% |
| shared 专家 | 132.522 | 11.99% |
| 输出 head | 49.174 | 4.45% |
| Engram | 29.048 | 2.63% |
| mHC | 14.522 | 1.31% |

模型计算 1105.050 s，外层墙钟 1148.374 s。四步完整 logits SHA256 为 `12f3a212d19e884ce512bed473e4616e2dd2ba5c6c636e2b0633c9e5593cb3a5`。逐层采样包含输入、输出投影，嵌套统计扣除子区段；计时结果用于选择投影行并行作为优化对象。

每次新进程、无预热、不驱逐共享页缓存；持有 `/tmp/dsv41fzp-benchmark.lock`，计时期间无其他构建、CTest 或参照计算。原始工件位于本树 `scratch/p0085-profile-01/`；日志和四步计时开关 parity 位于 `scratch/p0085-validation/`。

## 端到端收益

[实测] ENV-A、`0.1.84+dirty`、同一 SHA，固定上述输入、亲和、LUT 与 worker，只切 `DF_PROJECTION_ROW_PARALLEL=0/1`，分项计时关闭。off/on/on/off 顺序下，外层墙钟两次中位数降低 **26.51%**，模型计算中位数降低 **27.48%**。完整来源与各次前后环境见 `abba-manifest.json`。

| 运行 | 优化开关 | 外层墙钟 s | 模型计算 s | 峰值 RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| AB: off1 | 0 | 1157.725 | 1113.226 | 42374280 |
| AB: on1 | 1 | 849.928 | 806.860 | 42374172 |
| BA: on2 | 1 | 851.896 | 808.761 | 42374284 |
| BA: off2 | 0 | 1157.902 | 1114.733 | 42374464 |
| off 中位数 | 0 | 1157.813 | 1113.980 | — |
| on 中位数 | 1 | 850.912 | 807.810 | — |

四次完整 logits、steps、prompt/generated token IDs 与解码文本相同；logits 摘要与上方归因相同。两侧均为新进程、无预热、共享文件页缓存不驱逐，结果适用于该四步输入与记录环境。性能测量持锁，期间没有本项目其他重测试或编译。原始工件在 `scratch/p0085-abba-01/`。

## 正确性

- `artifact.model_runner.test_shape`：四步上一级参照共享给计时关闭、开启与投影并行开启消费，完整 logits/步骤/token/文本相同；Release 392.70 s。
- `ratio1_full_block`：同一真实单步参照对照投影开关两侧及普通/trace，128432 次比较通过，2527.9 s。
- FP8/BF16 parity 对照已验证 scalar；BF16 八模式 MXCSR × sticky 含三行 worker 内溢出，失败不提交正式输出。原 expert 行分发回归及投影/直接下游 Release 定向 17/17。
- Debug/Release 全量各执行 225 项，首次各 224 通过、1 项 `encoder_group.contract` 的专家线程探针受投影开关干扰；测试隔离后该合同 Debug/Release 重跑通过（331.55/37.61 s）。全量墙钟 3612.54/3047.81 s，最终每配置 225 项均有通过证据。
- ASan/UBSan：quant 组 11/11（15.06 s）、core/artifact 组 19/19（2274.07 s），修复后的 encoder 合同另 1/1（732.54 s）。
- 命令、日志及执行器开关见 `validation.json` 和 `scratch/p0085-validation/`。

## 归因复现

```bash
/root/dsv41fzp/scratch/p0079-draft/table-env/bin/python bench/p0083_text_baseline.py \
  --comparison profile --build-dir build/cpu-release \
  --runner build/cpu-release/src/program/df_model_run \
  --checkpoint /mnt/pfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027 \
  --engram-tables /root/dsv41fzp/scratch/p0079-validation/engram_tables.bin \
  --tokenizer third_party/reference/tokenizer.json \
  --output scratch/p0085-profile-new --cpus 0,2,4 --workers 3
```

脚本内部持锁，不再套外层 `flock`。端到端四跑将 `--comparison profile` 换为 `--comparison hotspot --optimization-env DF_PROJECTION_ROW_PARALLEL`，并指定新的 `--output` 目录。

真实短步用同一 `tools/ckpt_check.py ratio1_full_block --steps 1` 命令重复传入 `--exe scratch/p0085-validation/projection-off --exe scratch/p0085-validation/projection-on`；两包装执行器仅固定 LUT/worker 并切投影开关，调用本树 Release 的 `df_ratio1_block_ckpt_exec`。
