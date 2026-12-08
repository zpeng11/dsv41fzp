---
id: D0068
title: 会话就地重置、并行初始化校验与 Artifact 预取契约
status: accepted
created: 2026-12-07
updated: 2026-12-08
replaces: []
superseded-by: []
---

## 背景与问题

截至引擎 `0.1.93`（P0093），ENV-A 58 物理核启用 `DF_ARTIFACT_LOAD_PARALLEL=1` 后 `artifact_seconds` 由 18.378 s 降至 2.240 s（8.21×），而 `session_init_seconds` 仍占 23.229–24.508 s（占总加载 26.749 s 的 91.6%，见 [P0093 测量](../../bench/results/2026-12-04-p0093-artifact-load-parallel/README.md)）。根因是 `ModelSession` 构造期在单线程上对约 28.16 GB 已映射/常驻权重逐字节执行有限性与非 NaN 校验（含 `embed`/`head` 2.65 GB、40 层路由专家 `scale_b` 16.99 GB、40 层注意力/共享专家/mHC 与 Engram `wkv` 约 8.52 GB）。

此外，[D0064](d0064-runner-serving-protocol.md)（由 [D0065](d0065-sampling-scaled-overflow.md) 继承）在 P0088 刻意不改动 `src/block/`，`src/program/stdio_protocol.h` 的 `reset_session()` 每次面对 `reset: true` 独立对话均销毁并重建 `ModelSession` 与 `EngramLookup`，导致每次新会话仍停顿约 23.5 s。同期 `/mnt/pfs/` 上 `mmap` 权重在校验与首步推理期存在冷页缺页开销，需要独立可控的预取开关隔离测量。

## 决策驱动

- **零数值路径变更**：不改变任何计算算子、量化格式、权重布局或采样数值；遵守 [D0062](d0062-cpu-accel-verification-chain.md) 类别 C / Tier B1，以开关关 vs 开及重置 vs 新建的 C++ 逐位对照为门禁，不触发单线程 Python 真实权重或全模型参照。
- **简洁边界与低防御开销**：遵守 `AGENTS.md` 规则 2、4，只在对外入口校验输入，内部复用已有 `df_platform` 常驻线程池（[D0063](d0063-cpu-threadpool-contract.md)），不引入额外依赖或冗余校验层。
- **低延迟与失败可恢复**：同容量会话重置须为 `O(1)`（与 `capacity` 无关，目标 `< 10 ms`），无堆重分配、无权重重扫、无磁盘 I/O，且能从运行期失效会话恢复。
- **并行工作树零冲突**：文件范围收束在 `include/df/block/`、`src/block/`、`include/df/attn/engram_lookup.h`、`src/attn/engram_lookup.cpp`、`src/program/stdio_protocol.h`、`src/artifact/` 及对应测试/基准，不触碰 `src/kernels/cpu/`、`src/core/`、`src/attn/` 数值路径、`src/profile.h` 与 `src/prefill/`。

## 备选方案

- **在 `ModelSession` 构造期跳过权重内容校验**：破坏对外边界有限域与非 NaN 契约（[BLOCK §5](../../docs/BLOCK.md#5-多层连续前向)），否决。
- **`reset()` 零清全部容量相关压缩 KV 缓冲**：1M 上下文下全局 KV 约 0.93 GB（[MODEL §2.4](../../docs/MODEL.md#24-kv-cache890-btoken-精确分解已验证)），全量清零将破坏 `< 10 ms` 延迟目标，而所有读取已严格按 `position` 截断前缀，否决。
- **`reset_session()` 仅就地重置 `ModelSession` 而继续重建 `EngramLookup`**：每次重置仍对 `DFENGR01` 表与两 shard 执行 `open`/`fstat`/`pread`（约 1.5–2 ms 且受 `/mnt/pfs/` 元数据抖动与 I/O 失败影响），不如在 `EngramLookup` 增加 3 行 `reset() noexcept` 干净，否决。
- **对整份 510.29 GB checkpoint 施加 `MADV_WILLNEED`**：会触发 202.76 GB Engram 表与 278.59 GB 路由专家 `w_packed` 无效预读，污染页缓存并拖慢冷加载，否决。
- **采纳**：三会话 + `EngramLookup` 提供 `reset() noexcept`；两阶段并行初始化校验（`DF_SESSION_INIT_PARALLEL=1`，默认关）；按需排除 Engram 表与 `w_packed` 的 `DF_ARTIFACT_PREFETCH` 预取开关（默认关）。

## 结论

### 1. 会话就地重置契约（`reset() noexcept`）

在 `EncoderGroupSession`、`DecoderGroupSession`、`ModelSession`（`include/df/block/{encoder_group,decoder_group,model_forward}.h`）以及 `EngramLookup`（`include/df/attn/engram_lookup.h`）各自新增公共方法 `void reset() noexcept;`：

1. **零重校验与零重分配**：保留构造期已校验的借用权重视图、复制的专家描述表（`expert_tables` / `expert_descriptors`）、容量、形状及所有预分配存储与工作区；所有指向内部 owning `std::vector` 的 `state_` span 保持有效。
2. **精确状态清零（与 `capacity` 无关）**：
   - `EncoderGroupSession::reset()`：置 `position = 0`、`usable = true`；按当前 `layout`（兼容 `Layout::all` 与 `Layout::pair14`）遍历有效层，重置各层 `next_position = 0`，清零定界 SWA 窗口（`swa_`，每层至多 127 行 BF16），清零 ratio-2 Full 层的 `pending_kv_` 与 `pending_score_`（每层 4 KB），并清空 `next_pre_`、`layer_selected`、`reuse_borrow`。容量比例的压缩 KV 历史（`main_packed_`/`main_scales_`/`index_packed_`/`index_scales_`）不清零，由 `next_position == 0` 保证可见行数为 0。
   - `DecoderGroupSession::reset()`：置 `position = 0`、`usable = true`；重置 `full` 与 `1..layer_count-1` 各 Reindex/Reuse 层 `state().next_position = 0`，清零各层定界 SWA 窗口（Reindex 的 `state_.swa_bf16` 与 `common_` 共享同一缓冲），并清空 `next_pre`、`layer_selected`、`layer_pools`。容量比例压缩历史不清零。
   - `ModelSession::reset()`：依次调用 `encoder->reset()` 与 `decoder->reset()`，置 `position = 0`、`usable = true`，清空 `encoded = {}` 与 `decoded = {}`。重置前不断言两端位置相等（兼容失败后的非对称组进度与后续 CED 扩展）。
   - `EngramLookup::reset()`：置 `position = 0`、`history = {-1, -1, -1}`、`result = {}`，保留已加载三表与两个只读文件描述符。
3. **活跃、满容量与失效会话语义**：无论会话处于活跃态（`valid() == true`，任意 `0 <= position <= capacity`）还是运行期求值失败后的失效态（`valid() == false`），调用 `reset()` 均无条件恢复至 `valid() == true` 且 `next_position() == 0` 的可用空状态；在干净位置 0 上幂等。
4. **借用失效与环境**：`reset()` 使此前 `step()` 返回的全部借用 span（`logits_bits`、`residual_bf16`、`EngramRows`）失效；不触碰浮点控制/状态寄存器，保持 16 态 MXCSR 不变。
5. **失败原子性**：同容量就地 `reset()` 为 `noexcept`，不存在部分失败。变更容量时的原子性由调用方构造替换对象再交换保障（见第 4 节）。

### 2. 并行初始化权重校验（`DF_SESSION_INIT_PARALLEL=1`，默认关）

1. **开关与回退**：仅当 `DF_SESSION_INIT_PARALLEL=1` 且 `DF_CPU_THREADPOOL=1` 时启用；未设置或取其他值时走既有串行校验路径，零行为变化。`src/block/CMakeLists.txt` 已私有链接 `df_platform`，不新增目标依赖。
2. **两阶段划分与粒度**：
   - **Phase 1（串行元数据预检）**：各入口先在调用线程按升序完成全部形状、长度、非空指针、工作区容量与运行时前置检查（零载荷读取，耗时 `< 1 ms`），确保任何并发 worker 仅访问合法边界内的只读内存。
   - **Phase 2（并行只读内容扫描）**：经 `df::platform::parallel_for_domain("DF_SESSION_INIT_PARALLEL", ...)` 在升序平坦单元上并行执行：
     - `validate_model_io_weights`（`src/block/model_io.cpp`）：`embedding_bf16` 按 256 行分块并行 → `norm_bf16` 串行 → `head_bf16` 按 256 行分块并行。
     - `EncoderGroupSession::Impl::validate_binding`（`src/block/encoder_group.cpp`）：将有效层的注意力/mHC/FFN 非专家权重、路由专家 `scale_b`（按 16 专家切片，20 层共 480 片）及 Engram 权重展平为升序只读校验单元并行执行。
     - `DecoderGroupSession::Impl::validate_binding`（`src/block/decoder_group.cpp`）：同理展平有效层注意力/mHC/FFN 非专家权重与路由专家 `scale_b`（20 层共 480 片）并行执行。
3. **确定性拒绝与位精确状态**：`CpuThreadPool::dispatch` 按升序连续区间分配并重抛最小出错切片的异常（[D0063](d0063-cpu-threadpool-contract.md)），并传播/恢复调用线程 MXCSR。所有非法编码与 NaN/Inf 均确定性抛出 `std::invalid_argument`，通过校验后的会话状态与串行路径逐位一致。

### 3. 可选 Artifact 预取开关（`DF_ARTIFACT_PREFETCH`，默认关）

在 `src/artifact/model.cpp` 新增默认关闭环境变量 `DF_ARTIFACT_PREFETCH`：

- 未设置、`"0"` 或未识别值：不调用 `madvise`，与 `0.1.93` 完全一致。
- `"sequential"`：在打开非 Engram shard 映射时施加最佳努力 `::madvise(..., MADV_SEQUENTIAL)`。
- `"1"` 或 `"willneed"`：`ModelArtifact::Impl::build()` 完成张量绑定后，收集所有已绑定且排除 Engram 表（`engram.embed.{weight,scale}`，202.76 GB）与路由专家 `w_packed`（278.59 GB）的权重区间（合计约 26.8 GB：`embed`/`head`/`norm`、注意力、共享专家、`engram.wkv`、`hc_*`、`gate` 与路由专家 `scale_b`），按 shard 映射边界页对齐合并相邻/重叠区间后执行最佳努力 `::madvise(addr, len, MADV_WILLNEED)`。
- 预取严格为只读内核页缓存建议，`madvise` 返回非零不抛错、不影响加载成功语义与任何字节内容。

### 4. `stdio_protocol.h` 的 `reset_session()` 接线

保持 `df_model_run.stdio/1` 线协议与 `serve/runner_client.py` 接口零破坏，更新 `src/program/stdio_protocol.h::reset_session(capacity)` 为三分支：

1. **已干净位置 0**：`session && session->valid() && session->next_position() == 0 && current_capacity == capacity && lookup && lookup->next_position() == 0` → 直接返回 `0.0`。
2. **同容量就地重置**：`session && lookup && current_capacity == capacity`（含 `!session->valid()` 失效恢复）→ 计时执行 `lookup->reset(); session->reset();` 并返回 `reset_seconds`。
3. **变容量重建（失败原子）**：`current_capacity != capacity`（或指针为空）→ 先构造 `next_session = Factory::create_session(artifact->weights(), capacity)`；仅在成功后执行 `lookup->reset()`、`session.swap(next_session)` 并更新 `current_capacity = capacity`。若构造抛错，原 `session`、`lookup` 与 `current_capacity` 保持原样不变。

## 后果

- 2026-12-08 经用户审议接受并批准启动 [P0095](../p0095-session-reset-init.md)；完成后常驻服务独立会话 `reset: true` 停顿由约 23.5 s 降至毫秒级，冷加载 `session_init_seconds` 可经 `DF_SESSION_INIT_PARALLEL=1` 多核加速，且与 `DF_ARTIFACT_PREFETCH` 解耦独立测量。
- `ModelSession`/`EncoderGroupSession`/`DecoderGroupSession` 的存储布局与 `detail::*Access` 保持稳定，为后续 CED prefill（`P0096`）复用 `reset()` 与扩展解码器仅 KV 追加接缝留出零冲突边界。
- 在 `P0095` 收尾时同步更新 [BLOCK §3.1/§5](../../docs/BLOCK.md#5-多层连续前向) 与 [BUILD §3.1](../../docs/BUILD.md#31-token-id-模型运行器)。
