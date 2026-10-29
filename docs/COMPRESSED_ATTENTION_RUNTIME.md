# COMPRESSED_ATTENTION_RUNTIME — 单序列 Full 压缩注意力跨步状态契约

本页 §1～§5 是 [P0053](../plan/p0053-compressed-attention-runtime-closure.md) 的状态、步进及提交契约；取舍与审议状态见 [D0045](../plan/decisions/d0045-compressed-attention-runtime-state.md)。§6 是 [P0054](../plan/p0054-reuse-compressed-attention-closure.md) 的正式选择发布扩展，取舍与审议状态见 [D0046](../plan/decisions/d0046-reuse-compressed-attention-handoff.md)；实施与验收状态归 P/STATUS，不因新增契约提前声明入口交付。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:410–426,476–485,527–580,700–778` 的 decode 可见性与接线；**[CPU]** 为本项目显式状态、存储及单步事务选择，不推定官方 GPU 逐位等价。模型常量、形状及 dtype 唯一引用 [MODEL](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述长度与关系为规格，不是性能测量。

## 1. 输入、状态与正式结果

D、L、I、W、K、C 沿 [COMPRESSED_ATTENTION §1](COMPRESSED_ATTENTION.md#1-输入历史与正式结果)。公开入口固定完整模型形状、ratio=2、Full、单层单序列、单 token；输入仍是本层已完成 attn_norm 的 D 个有限 BF16 原始位，输出仍到注意力输出投影、mHC 残差回写前。参数组合既有 `CompressorParams`、`CompressedKvParams`、`CompressedAttentionParams`，不接收外部 Q/qr、latent、预选槽、profile 或形状配置。[CPU]

调用前令 `p=state.next_position`，要求调用参数 `position==p` 且 `0<=p<C`；记 `J=p//2`、`h=min(p,W-1)`。全部状态由调用方持有，不保存隐藏全局状态或权重句柄。[CPU]

| 状态材料 | 调用前有效内容 |
| --- | --- |
| `next_position` | 唯一进度标量；压缩行数与局部行数由它推导，不另收可矛盾的计数或槽号 |
| `pending_kv_bits`、`pending_score_bits` | 各 L 个 FP32 原始位，规范相位及有限域沿 [COMPRESSOR §2.1](COMPRESSOR.md#21-单-pending-行) |
| `main_packed`、`main_scales` | 连续压缩槽 `0..J-1`，有效长度分别 J*L/2、J*L/16 字节 |
| `index_packed`、`index_scales` | 与主行同槽同源，有效长度分别 J*I/2、J*I/32 字节；布局沿 [COMPRESSED_KV §1](COMPRESSED_KV.md#1-材料位置与行产物) |
| `swa_bf16` | h*L 个有限 BF16，最老在前，对应位置 `p-h..p-1`，为本入口此前实际消费并返回的 current KV |

规范空状态为 p=0、两份 pending 全部 FP32 正零、双路及局部有效历史为空；C++ 未使用容量无需清零。终点 `next_position=C` 可作为最后一步结果，但不能继续调用。不新增初始化、导入、截断或重置 API。[CPU]

状态可被调用方检查，但描述符不是来源证明：跨调用须保持同层、同套参数、真实连续状态及已提交前缀不被篡改；入口验证位置、相位、长度/容量与编码，不认证人工伪造的历史、pending 来源或权重一致性。不保存额外指纹，不按层号认证。局部行须使用压缩层的 YaRN 及正式 SWA 回写，不能混入纯 SWA 层的 base 历史。[CPU]

正式结果为更新后的完整状态和 `hidden_bf16`、`current_kv_bf16` 两项输出；二者定义沿 COMPRESSED_ATTENTION §1。调用成功后，调用方直接用该状态进行下一步，无需外部再次调用 Compressor、追加行或维护窗口。[CPU]

## 2. 步进、可见性与提交

先完整预检全部外部材料，再依次消费同次正式结果；组件内部算术、舍入、编码和预算只引用 [COMPRESSOR](COMPRESSOR.md)、[COMPRESSED_KV](COMPRESSED_KV.md)、[COMPRESSED_ATTENTION](COMPRESSED_ATTENTION.md)，不增加数值算法。[CPU]

```text
next_compressor, latent = compressor_step(input, p, old_pending, params.compressor)
if completed:
    new_rows = compressed_kv(latent, p, params.compressed_kv)
visible_history = committed_prefix ++ [new_rows only if completed]
hidden, current_kv = compressed_attention(input, p, old_swa, visible_history,
                                          params.attention)
commit(next_compressor, new_rows if completed,
       last_W_minus_1(old_swa ++ [current_kv]), hidden, current_kv)
```

- 偶数 p 只形成 pending，压缩行数不变；奇数 p 完成组，正式位置必须为 `group_start_position=p-1`、`cache_slot=J`，两路新行共同作为本步逻辑历史最后一行。Attention 可见行数始终为 `N=(p+1)//2`；不能延迟到下一 token、提前纳入 pending、重复旋转或重新量化历史。压缩行与局部窗口允许覆盖相同原始 token，不能跨分支去重。[官方][CPU]
- Attention 接收相同 input 和本步可见历史，同源 qr、Full 检索、裸槽顺序、紧凑候选及当前 KV 消费完全沿 COMPRESSED_ATTENTION §2。当前 KV 已由 Attention 内部生成并参与本步计算，不能从外部预造；下步窗口仅接其正式返回值。[官方][CPU]
- 成功后的进度为 p+1，压缩行数为 N，局部历史为 `min(p+1,W-1)` 行；窗口未满则追加，已满则丢弃最老一行后追加 current KV，保持绝对位置连续。既有压缩前缀不淘汰、不改写。[CPU]
- 第一次正式写入前完成所有可失败的检查、求值和认证。之后仅执行不会失败的 pending/新行/窗口/输出/观测复制与进度更新；窗口允许此时在其自身范围内移动，不以第二遍数值重算替代暂存。这里保证调用返回/抛出边界上的整体交付，不承诺并发观察下的事务原子性，不提供历史回滚或重放。[CPU]

Compressor 合法生成的 BF16 Inf 若进入双路行的有限输入域，或新索引行合法编码在 Attention 消费时重建非有限，均为本次步进的运行失败，不能记成外部历史拒绝；不收窄旧组件输出域、饱和、换算法或扩大认证预算。最终 hidden 仍继承输出投影的合法 Inf/NaN 域，不额外筛除。[CPU]

## 3. Python 参照与最小观测

`ref/compressed_attention_runtime.py` 定义冻结的 `CompressedAttentionRuntimeState`（§1 同名八字段）、`CompressedAttentionRuntimeParams(compressor, compressed_kv, attention)` 与 `CompressedAttentionRuntimeOutput(state, hidden_bf16, current_kv_bf16)`；所有序列载荷为不可变原始位 tuple，状态只含有效前缀，无容量尾部。[CPU]

```text
compressed_attention_step(input_bf16, position, state, params)
    -> CompressedAttentionRuntimeOutput
trace_compressed_attention_step(...) -> CompressedAttentionRuntimeTrace
```

普通/trace 共核心。trace 仅含 output、同次完成组的 `latent_bf16`（偶位置为 None）和 Attention 实际选出的 `selected`（长度 `min(K,N)`）；不复制新行、窗口、pending 或聚合旧组件内部 trace。latent 来自本次 Compressor 正式结果，selected 来自本次 Attention 核心，不重算，不用旧 trace/工作区作为下一数值阶段的输入。[CPU]

先核对全部类型、位置、形状与相位，再取得全部外部载荷的不可变快照并完整校验，最后求值；包含偶位置本步不使用的双路参数及晚执行的输出权重、全部已提交历史编码与索引重建有限性。序列一维、长度精确，整数不接受 bool，不隐式 flatten、广播或转换 dtype。类型错误为 TypeError，位置/长度/编码及外部或运行数值域失败为 ValueError，认证耗尽为 ArithmeticError；失败不返回部分状态/结果/trace，输入不变。主动修改其他材料的自定义序列或并发修改不在一致性保证内。[CPU]

只组合既有标准库精确算术参照；Python 可用不可变 tuple 拼接逻辑历史，不因生产接缝修改旧 oracle。私有小尺寸验证共核心且保持 ratio、量化分组、旋转维度与各组件约束交集。浮点环境保证取既有参照交集，不外推 C++ 完整 MXCSR 保证；无 Torch/TileLang/CUDA、网络或权重依赖。[CPU]

## 4. C++ 接口、容量与存储

公共头 `include/df/attn/compressed_attention_runtime.h`，命名空间 `df::attn`，实现归 df_attn；依赖及 core sanitizer scope 沿 [BUILD](BUILD.md)。BF16/FP32/字节分别使用 uint16_t/uint32_t/uint8_t 原始位，计数为 size_t。除可变状态按引用传入以提交进度，其他描述符按值快照；所有借用载荷全调用期有效稳定。[CPU]

```cpp
struct CompressedAttentionRuntimeState {
  std::uint32_t next_position;
  std::span<std::uint32_t> pending_kv_bits, pending_score_bits;
  CompressedKvRows compressed;
  std::span<std::uint16_t> swa_bf16;
};
struct CompressedAttentionRuntimeParams {
  CompressorParams compressor;
  CompressedKvParams compressed_kv;
  CompressedAttentionParams attention;
};
struct CompressedAttentionRuntimeWorkspace {
  CompressorWorkspace compressor;
  CompressedKvWorkspace compressed_kv;
  CompressedAttentionWorkspace attention;
  std::span<std::uint32_t> next_pending_kv_bits, next_pending_score_bits;
  std::span<std::uint16_t> latent_bf16;
  CompressedKvRows new_rows;
  std::span<std::uint16_t> hidden_bf16, current_kv_bf16;
};
void compressed_attention_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out);
```

### 4.1 容量与暂存

- state.pending 两行各恰为 L；state.compressed 四字段容量分别至少 N*L/2、N*L/16、N*I/2、N*I/32，state.swa 至少 `min(p+1,W-1)*L`，同时包含 §1 调用前有效前缀。可以预分配更大容量，未使用部分不读取、不校验内容；不要求四字段容量相同，但逻辑行数统一由 p 推导，不接受缺失的有效行。hidden_out/current_kv_out 至少 D/L，仅写有效前缀。[CPU]
- 三份嵌套工作区容量沿原完整模型契约；Attention 按本步 N、h 计算。Compressor 与 Attention 始终预留全部所需容量；双路工作区及 new_rows 始终预留一组行容量，即使偶位置本步不执行双路阶段。next_pending 两行各至少 L、latent 至少 L、hidden/current 暂存至少 D/L，向组件只传精确有效前缀。[CPU]
- Compressor 的下一 pending 与 latent、双路行的正式结果、Attention 的正式 hidden/current 都只落本项工作区，不直接写 state 或输出；这些暂存与各组件内部 staged/输出暂存分离。偶位置不写 latent、双路工作区或 new_rows；不读取其旧内容，不用零 latent 占位。[CPU]

### 4.2 分段历史私有接缝

C++ Attention 和 Indexer 共核心须能读取“已提交连续前缀＋可选的单行尾部”：槽 `<J` 读取 state 对应前缀，完成组时槽 J 读取 work.new_rows，两路使用同一逻辑槽。该视图只改变取行地址，不改变 N、槽号、打分/选择、主行解码、候选序或归约次序；旧公开快照入口仍提供连续完整历史，不增加公开任意分片配置。[CPU]

允许提取必要的私有行访问、联合预检/范围枚举及同次 selected 结果接缝，旧连续入口与新入口共享原数值核心。不得为拼接历史复制整个压缩前缀、解码全部主行、重写 Indexer/Attention 算术，或先写 state 的未使用槽再撤销；包括未使用尾槽在内，正式状态整个借用范围在失败时保持不变。[CPU]

### 4.3 联合预检、失败与资源

- 先快照 state 与其他描述符，检查全部位置/相位、形状、容量、计数/字节/地址溢出和存储关系，再完整检查外部 input、全部参数、pending 和已提交历史的编码/有限域。全部通过前不求值、不写任何调用方存储；未生成的 latent/新行/qr 等仅预检存储，运行生成后到达有限消费者时再校验，不用占位数值调用组件替代预检。[CPU]
- state 对象本身及其所有完整载荷范围、hidden_out/current_kv_out 和观测完整范围两两分离，并与全部外部只读材料分离；有效工作区写前缀（含嵌套及暂存）两两分离，并与上述全部范围及外部只读材料分离。这里允许 state 的已提交前缀在同次调用内先读、成功后按规定更新，这是新入口自己的存储责任，不放宽任何旧组件原地限制。只读材料可共享，精确相邻允许；各工作区无效尾部可承载其他合法角色，不承诺逐工作区尾部独立不变。[CPU]
- 成功只改 next_position、两行 pending、完成时新增槽、局部窗口更新前缀及正式输出/观测有效前缀；既有压缩行、state 的各 span 描述符及各未使用容量尾部保持不变。对完整 state 对象范围的存储检查也须保护进度标量，避免其与 span 载荷、参数、工作区或输出重叠。[CPU]
- 外部错误（含容量及元数据溢出）和运行数值域失败为 std::invalid_argument，认证耗尽为 std::runtime_error，内部定宽容量不足为 std::overflow_error。外部拒绝时全部调用方存储不变；运行失败仅有效工作区可变，state 对象及全部载荷、只读材料、正式输出和观测完整范围不变。不返回半步；调用方修正失败原因后可用原状态和相同 input 重试，结果与同材料无失败路径一致。[CPU]
- 私有 `df::attn::detail::trace_compressed_attention_step` 与普通入口共核心，额外按值接收 latent（至少 L）与 selected（至少 `min(K,N)` 个 int32）观测 span。偶位置 latent 整个观测范围保持不变，selected 仍按本步有效长度写；所有观测只在整步成功后复制同次结果。[CPU]
- 成功路径无动态分配、递归、随 N 增长的自动存储或完整历史副本，异常对象运行库分配除外；压缩状态及 Indexer score 等容量仍随历史增长，不声称常量总内存。普通/trace 的成功、外部拒绝、运行失败及耗尽均须独立验证完整 MXCSR 不变，结果不依赖舍入及 FTZ/DAZ，硬件异常须屏蔽；仅私有测试允许缩减既有预算验证耗尽传播。[CPU]

## 5. layer.2 绑定与知识路由

由 `tools/ckpt_compressed_attention_runtime.py` 与测试专用 `df_compressed_attention_runtime_ckpt_exec` 实际调用本项入口；张量名称、形状/dtype、读取区间、原始载荷与 wo_a 转换身份沿 [COMPRESSED_ATTENTION §5](COMPRESSED_ATTENTION.md#5-layer2-真实绑定与知识路由)，不重复维护权重清单或新增生产加载器。[CPU]

同快照、共享人工有限 BF16 序列从规范空状态逐步推进，上一正式状态直接进入下步；新入口自己完成 Compressor、双路行、Full 检索、Attention 和窗口提交，工具不得替它执行正式状态追加。一次新编排参照供普通/trace 与多执行器复用，核对每步完整有效状态、两项正式输出及 §3 最小接缝。来源身份可沿用已核验工件，但新数值证据必须由本项入口实际运行产生，不拼接旧报告。[CPU]

报告身份与故障门禁沿 COMPRESSED_ATTENTION §5，并包含本项状态/容量描述、逐步提交结果和新入口/参照身份；正式证据须 formal_clean、dirty=false、运行窗口身份稳定。人工激活与真实权重的组合不称真实模型激活、完整模型轨迹或质量证明。[CPU]

§1～§5 的验收方法、错误检出、增量成本及阶段人工关口只归 P0053，理由只归 D0045；实际交付后才向 [MODEL §4](MODEL.md#4-精确性链条)、[BUILD §7](BUILD.md#7-测试清单) 登记覆盖与入口。该既有入口不承担持久化/换出、任意回滚/重放、候选池/Reindex/Reuse 消费、跨层调度或完整层包装。[CPU]

## 6. Full 正式选择发布

本节只扩展 Full 同次结果的正式交付，不改变 §1～§5 的旧入口、状态及数值语义；消费侧规则唯一归 [REUSE_COMPRESSED_ATTENTION](REUSE_COMPRESSED_ATTENTION.md)。令 N、M 沿 COMPRESSED_ATTENTION §1。发布描述符 `CompressedAttentionSelection(position, visible_rows, selected)` 的位置是本次 p（不是更新后的 p+1），visible_rows=N；selected 为同次 Attention 实际检索出的 M 个裸压缩槽，编码、严格升序及无补位规则沿 [INDEXER §1](INDEXER.md#1-输入历史与结果)。它不带 SWA 偏移、不包含主行或索引 K 副本，也不认证源层身份。[CPU]

### 6.1 Python 正式出口

`ref/compressed_attention_selection.py` 定义冻结的上述三字段描述符，selected 为不可变 int tuple。`ref/compressed_attention_publish.py` 新增 `compressed_attention_step_publish(input_bf16, position, state, params)`，返回冻结的 `CompressedAttentionPublishedOutput(output, selection)`；output 是既有 CompressedAttentionRuntimeOutput，selection 与其同次状态/输出共同成功返回。`trace_compressed_attention_step_publish` 返回冻结的 `CompressedAttentionPublishedTrace(output, latent_bf16)`，其中 output 是上述 PublishedOutput，latent 的奇偶与内容沿 §3，不重复 selected。[CPU]

Python 只新增模块，不迁移、改写或提取旧 oracle。新发布编排按 §2 的阶段与状态次序组合既有上级参照，投影、归一化、旋转、量化、检索与归约均消费现有组件的正式结果；同次 qr 只生成一次，正式 selected 直接来自该次 Indexer 并供后继候选消费，不调用旧 Full/runtime trace 或通过其旧组合结果重算检索。新普通/trace 共享新增编排核心，允许与新增 Reuse 共用必要私有消费辅助，不复制组件数值算法。全部外部校验、不可变快照、错误类别及环境沿 §3；失败不返回任何部分发布结果，旧模块与私有验证接缝保持不变。[CPU]

### 6.2 C++ 正式出口

只读小头 `include/df/attn/compressed_attention_selection.h` 定义被动描述符，无缓存/状态所有权；`compressed_attention_runtime.h` 新增发布入口：[CPU]

```cpp
struct CompressedAttentionSelection {
  std::uint32_t position;
  std::size_t visible_rows;
  std::span<const std::int32_t> selected;
};
CompressedAttentionSelection compressed_attention_step_publish(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionRuntimeState& state,
    CompressedAttentionRuntimeParams params,
    CompressedAttentionRuntimeWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out,
    std::span<std::int32_t> selected_out);
```

selected_out 容量至少 M，只写有效前缀，额外容量不读不写；M=0 时不写任何元素，但仍完整预检描述符/范围。返回 selected 精确借用 `selected_out.first(M)`，不指向工作区或隐藏全局缓冲；position/visible_rows 作为值返回，构造与返回不分配、不失败。[CPU]

selected_out 的完整范围作为新增正式输出加入 §4.3 联合预检：与 state 对象及全部载荷、外部只读材料、其他完整正式输出/观测范围和全部有效工作区写前缀分离。外部拒绝时全部调用方存储不变；运行失败时 state、selected_out 全范围及其他正式输出不变，只有既有有效工作区可变。成功时从同次核心暂存复制 M 个 selected，与状态、hidden/current KV 在全部可失败操作结束后统一提交；不能先写 selected 后执行剩余数值。已返回描述符只借用调用方缓冲，其寿命及消费者结束前不得覆盖的责任归调用方，不新增锁、指纹或持久引用。[CPU]

私有 `detail::trace_compressed_attention_step_publish` 与发布普通入口共核心并返回同一描述符，额外仅接收 latent 观测 span（至少 L）；奇偶行为沿 §3，selected 已是正式结果，不再接收其观测副本。别名/尾部/资源/预算及普通、trace 的完整 MXCSR 保证沿 §4，但须对新增出口独立验收。旧入口不要求提供 selected_out，也不新增其正式交付义务。[CPU]

本节扩展的验收与成本只归 P0054，理由只归 D0046；不改变格式版本，不建立跨 Full/Reuse 调用的事务、调度或所有权。Full 发布成功后，后续消费者失败不回滚已提交源层状态。[CPU]
