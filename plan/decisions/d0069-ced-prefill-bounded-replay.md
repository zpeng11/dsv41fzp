---
id: D0069
title: CED 编码器预填充与解码器 SWA 有界重放契约
status: accepted
created: 2026-12-07
updated: 2026-12-08
replaces: []
superseded-by: []
---

## 背景与问题

DeepSeek-V4.1-Flash 为因果编码器-解码器架构（CED：编码器层 0–19 + 解码器层 20–39，[MODEL §2.8](../../docs/MODEL.md#28-ced-与-mhc残差流)）：解码器层 21–39 不独立计算全局 KV，而是复用层 20 Compressor 从编码器末层（层 19）隐状态投影的共享全局 KV 与索引 K。当前 `ModelSession::step` 在 prefill 阶段对全部提示词 token 运行完整 40 层（~16B 激活），导致长提示词预填充耗时近似翻倍。

官方参考实现未包含编码器-only prefill 与 SWA Bounded Replay（[MODEL §2.9](../../docs/MODEL.md#29-参考实现与生产引擎的差异本项目的实现风险项) **[R]**），需先行确立数学语义、状态交接、模块边界与验证门禁。

## 决策驱动

- 长提示词主体仅运行编码器 0–19 与层 20 全局 KV/Index K 投影（~8B 激活），仅末尾重放窗口运行解码器 20–39，同时对短提示词（`L <= W`）保持与默认 40 层 `ModelSession::step` 逐位一致。
- 精确刻画 `L > W` 时解码器局部 SWA-128 窗口的冷启动无效槽语义，避免读取未写入槽污染在线 softmax。
- 严格遵循 [D0062](d0062-cpu-accel-verification-chain.md)（零单线程 Python 真实权重或全模型推理）、[AGENTS.md](../../AGENTS.md) 规则 2/3/4（简洁、防过度防御）与纯 CPU 范围约束（零 CUDA 工作）。
- 新模块 `src/prefill/` 与 `include/df/prefill/` 独立隔离，与并行工作树 `P0094` / `P0095` 零源码冲突，并确立 `P0095 → P0096` 合入顺序。

## 结论

### 1. CED 预填充与解码器 SWA 有界重放契约

设当前会话位置为 `P0 >= 0`，本次预填充提示词长度为 `L >= 1`，解码器重放窗口为 `W >= 1`（默认 `W = 128`，即 `kRatio1AttentionWindow`），跳过前缀长度为 `S = max(0, L - W)`：

1. **精确分支（`L <= W`，即 `S = 0`）**：
   - 不跳过任何解码层，全部 `L` 个提示词 token 直接走既有 40 层 `ModelSession::step` 路径。
   - 完整 logits、全部编码器/解码器状态（含 `reset=false` 续接）、八模式 MXCSR 与失败语义相对默认 40 层路径**逐位一致**。
2. **有界重放分支（`L > W`，即 `S >= 1`）**：
   - **阶段一：编码器 + 层 20 KV-only 前缀（`t = P0 .. P0 + S - 1`）**：
     - 逐 token 流式执行 `embedding → EncoderGroupSession::step(层 0–19) → 层 20 KV-only 投影`。
     - 层 20 KV-only 投影消费层 19 正式输出 `(encoded.residual_bf16, encoded.next_pre_bits)`，依次执行 `hc_pre` → `rms_norm(layer20.attn_norm)` → `require_finite_bf16` → `ratio1_kv(normalized, t)`（[ATTENTION §7.2](../../docs/ATTENTION.md#72-同源主-kv索引-k-双路行)），校验生成行（`main_scales ∈ (0, 0x7F)` 且 `dequantize_index_k` 有限）后写入 `DecoderGroupSession` 共享历史槽 `t`（356 B/token），推进解码器 20 层 `next_position` 至 `t + 1`，并将解码器统一有效局部窗口行数 `swa_valid_rows` 置 `0`（同时清理 `reset=false` 续接场景下的失连旧窗口）。
     - 不执行层 20 的 `hc_mixes`/主注意力/Indexer/FFN、层 21–39 与 `lm_head`；每步立即复用/覆盖层 19 残差缓冲，额外瞬态内存保持 `O(1)`。
     - 因编码器层 0–19 严格因果独立于解码器，且层 20 `ratio1_kv` 仅依赖层 19 输出与绝对位置 `t`，故全部跳过位置 `0 .. P0 + S - 1` 的编码器状态及层 20 全局双路 KV（`main_packed/scales`、`index_packed/scales`）与完整 40 层路径**逐位一致**。
   - **阶段二：解码器 SWA 有界重放（`t = P0 + S .. P0 + L - 1`，共 `W` token）**：
     - **跨层交接无隐态依赖**：层 20 直接接收层 19 产出的 `encoded.residual_bf16` 与 `encoded.next_pre_bits`（`src/block/model_forward.cpp`、`src/block/decoder_group.cpp`），在重放起点 `t = P0 + S` 对解码器 `t - 1` 无残差或 `next_pre` 依赖，仅依赖层 20 全局双路前缀 `0 .. t`、绝对位置 `t`（YaRN RoPE）及各解码层独立局部 SWA 窗口。
     - **SWA-128 冷启动无效槽语义**：对重放步 `r = t - (P0 + S)`（`0 <= r < W`），全部 20 个解码层（Full 20、Reindex 24/28/32/36、Reuse 其余层）的有效局部历史行数为 `local_rows = swa_valid_rows = min(r, 127)`（而非既有代码的 `min(t, 127)`）：`source_rows = local_rows + 1`，`local_slots = 128`（因 `t >= 1`），`build_indices` 在局部槽前部填入 `128 - source_rows = 127 - local_rows` 个 `-1` 无效槽，后接 `[0 .. local_rows]`（`0 .. local_rows - 1` 为已重放历史，`local_rows` 为当步 `current_kv`）及全局 top-512 选中行；`sparse_attention` 对 `-1` 槽置 `-Inf` / 零权重，绝不读取未写入槽。提交时若 `swa_valid_rows < 127` 则直接追加并加一，达 `127` 后常规滑动。
     - **无缝衔接 decode**：当 `W >= 128` 时，末提示词 `t = P0 + L - 1`（`r = W - 1 >= 127`）及全部后续 decode 步（`t >= P0 + L`）均具备满 128 槽有效 SWA 窗口（`swa_valid_rows == 127`），decode 路径零特判。若用户配置 `1 <= W < 128`，decode 首段继续按 `swa_valid_rows` 单调温升至 `127`。
     - **输出头（`lm_head`）**：仅末提示词 `t = P0 + L - 1`（及全部 decode 步）执行 `run_model_finish` 产出 logits 与 `greedy_token`；阶段二热身步 `t = P0 + S .. P0 + L - 2` 默认跳过 `lm_head`。
3. **块式预填充循环（Chunked Prefill Loop）**：
   - `df::prefill` 以可配置 `chunk_size >= 1`（默认 64）分块推进阶段一与阶段二，每块/每步边界支持取消轮询（适配 `--serve-stdio` 非阻塞 `cancel`）与阶段计时。
   - `P0096` 内每块顺序执行单 token 状态推进以保持既有 `EncoderGroupSession` / `DecoderGroupSession` 契约与 `O(1)` 额外内存，接口预留未来多 token 批量 GEMM 接入点。

### 2. 模块隔离、运行时开关与跨工作树接缝

1. **目标与公共边界**：
   - 新增公共头 `include/df/prefill/ced_prefill.h` 与静态库 `df_prefill`（`src/prefill/`），链接 `df_block`、`df_attn`。
   - 仅对外入口校验参数（`W >= 1`、`chunk_size >= 1`、非空 token 序列、剩余容量与词表域，遵循 [AGENTS.md](../../AGENTS.md) 规则 4），内部组合使用 debug 断言。
   - 既有 `include/df/{attn,core,quant,block}/*.h` 公共类型与函数签名保持不变。
2. **默认关闭运行时开关**：
   - `DF_CED_PREFILL=1` 启用 CED 预填充（未设或其他值保持默认 40 层路径）。
   - `DF_CED_REPLAY_WINDOW=<W>`（可选，默认 `128`，仅 `W >= 1` 有效，非法值拒绝）。
   - `DF_CED_CHUNK_SIZE=<C>`（可选，默认 `64`，仅 `C >= 1` 有效，非法值拒绝）。
3. **跨工作树隔离与 `P0095 → P0096` 合入顺序**：
   - `P0096` 独占 `include/df/prefill/`、`src/prefill/`、`tests/prefill/` 与 `bench/p0096_ced_prefill_bench.py`。
   - 不触碰 `P0094`（W1）负责的 `src/kernels/cpu/`、`src/core/`、`src/attn/` 数值热核（`sparse_attention`、`*_indexer`、`engram`）及 `src/profile.h`。
   - `src/attn/` 仅在私有 `detail::` 包装函数新增可选 `local_rows` 参数（默认仍取 `min(position, 127)`），不改动任何既有算术或公开状态结构。
   - `P0095`（W2）先行合入 `src/block/` 的 `reset()` / `session_init` 与 `src/artifact/` 后，`P0096` 再接入私有 friend 接缝（`DecoderGroupAccess::step_kv_only` + `Impl::swa_valid_rows_`、`ModelAccess::step_prefix_kv_only` / `step_replay_no_head`）与 `src/program/{model_runner.h,stdio_protocol.h}`。
4. **可观测性兼容性**：
   - `--serve-stdio` 的 `done.metrics` 附带 `ced_prefill` 统计（`enabled`、`replay_window`、`skipped_prompt_tokens`、`replayed_prompt_tokens`）；启用 `extensions.logits` 且 `S > 0` 时记录 `start_step = L - 1`，供 `bench/quality_gate.py` 精确对齐。
   - 启用 `--trace` 且包含 `routing` 字段时自动走完整 40 层路径，保持 `df_model_run.trace/1` 全 40 层 schema 不变；`--profile` 如实记录层 0–19 与层 20 KV-only 耗时。

### 3. 验证与质量门禁契约（D0062 & MODEL §4）

严格禁止重跑单线程 Python 真实权重参照或全模型 Python 推理；所有对照均以已验证的默认 C++ 40 层 `ModelSession`（`DF_CED_PREFILL=0`）为基线：

1. **小尺寸结构与位精确测试（`tests/prefill/`）**：
   - `L <= W`（含 `L = 1, 2, W` 及 `reset=false` 续接）：`DF_CED_PREFILL=1` vs 默认 40 层完整 logits、全部跨步状态与八模式 MXCSR **逐位一致**。
   - `L > W`（含 `W = 1, 4, 128, 256`）：编码器 0–19 状态与层 20 全部 `0 .. L - 1` 槽 `main_packed/scales`、`index_packed/scales` 相对 40 层 C++ **逐位一致**；验证重放步 `r = 0 .. W - 1` 的 `-1` 局部无效槽掩码、非初始化 SWA 槽零读取、单调温升至 `127`、满窗衔接 decode、异常失效原子性及组级 ASan/UBSan。
2. **真实权重质量门禁（`bench/quality_gate.py`，C++ 关 vs 开）**：
   - 短提示词（`L <= 128`：`short_text_hello` 2 tok、`short_text_zh` 48 tok、`chat_multi_turn` 94 tok）：完整 logits 逐位一致（`max_abs_error == 0`、`greedy_agreement == 1.0`、`nll_delta == 0`）。
   - 长提示词（`L > 128`：`code_cpp_algorithm` 140 tok、`chat_dsml_tools` 608 tok、`long_context_needle_4k` 5339 tok）：在对齐热身后步骤（`t >= L - 1` 与 post-warmup continuation NLL）满足：
     - `non_finite_logits_count == 0`；
     - `long_context_needle_4k` needle（`cobalt thimble 7319`，位于跳过前缀区）检索保持率 `100%`；
     - `chat_dsml_tools` DSML 解析与工具调用有效率保持率 `100%`；
     - continuation NLL 偏差 `<= 0.05`、相对困惑度偏差 `<= 5%`、`min_cosine_similarity >= 0.99`（对齐贪心/top-1 匹配率与最大误差全量归档）。
3. **长提示词 AB/BA 性能门禁**：
   - 持独占锁在 ENV-A 以 AB/BA（`DF_CED_PREFILL=0/1/1/0`）测量冻结长提示词（含 `long_context_needle_4k`，5339 tok），验证 `prompt_seconds` 显著下降（`L >= 4096` 实测加速目标 `>= 1.65×`，理论上限 `~1.94–1.95×`）且 decode 单步耗时不退化，结果归档至 `bench/results/`（含 `version`、`git_sha`、`dirty` 与硬件环境）。

## 后果

- 长提示词预填充（`L >> 128`）计算量由 40 层降至近似 20 层（~8B 激活），无需额外全长隐态缓冲，且与 `P0094` / `P0095` 加速正交叠加。
- 编码器侧 SWA Bounded Replay（含主机 DRAM 分钟级 TTL 池，[MODEL §2.4](../../docs/MODEL.md#24-kv-cache890-btoken-精确分解已验证)、§2.9）及多 token 批量 GEMM 预填充延后至后续独立 P。
