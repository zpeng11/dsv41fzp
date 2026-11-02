# RATIO1_REUSE_ATTENTION — 显式共享主行与正式选择上的单 token ratio-1 Reuse 契约

本页是 [P0060](../plan/p0060-ratio1-reuse-attention-closure.md) 的唯一新增消费/交接契约，取舍与审议状态见 [D0052](../plan/decisions/d0052-ratio1-reuse-attention-handoff.md)，实施与验收只归 P/STATUS；契约存在不表示已获审或已交付。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:653–661,700–789` 的共享与本层注意力，**[CPU]** 指本项目显式材料、适配、消费域和交付选择，不推定官方 GPU 逐位等价。模型常量、形状、dtype 与层映射唯一引用 [MODEL §1、§2.1、§2.4～§2.5](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述尺寸关系为规格，不是性能测量。

## 1. 材料、正式选择与借用

D、A、L、W、K、C 及 p、h、n、N、M 沿 [RATIO1_ATTENTION §1](RATIO1_ATTENTION.md#1-材料历史与正式结果)，即 `h=min(p,W-1)`、`n=h+1`、`N=p+1`、`M=min(K,N)`。入口固定完整模型形状、ratio=1、单 token 无状态 Reuse；不收层号、任意 shape/ratio、外部 Q/qr、RoPE profile、batch 或缓存配置。[CPU]

| 材料或结果 | 长度与语义 |
| --- | --- |
| `input_bf16`、`history.swa_bf16` | D、h*L 个有限 BF16；本层已完成 attn_norm 的输入及本层位置 `p-h..p-1` 的正式局部行，最老在前 |
| `history.main_packed`、`main_scales` | 精确 N*L/2、N*L/16 字节；源层裸槽 `0..p` 的完整连续主 KV 前缀，格式沿 RATIO1_ATTENTION §1 |
| `selection` | `Ratio1ReuseSelection(position, visible_rows, selected)`；p、N 与 M 个严格升序的全局裸槽，每槽在 `[0,N)`，无 SWA 偏移、池内下标或补位 |
| `params` | 本层前投影、输出投影及 sink；字段角色沿 [REUSE_COMPRESSED_ATTENTION §1](REUSE_COMPRESSED_ATTENTION.md#1-材料来源与正式结果)，不含任何 Indexer/Compressor 参数 |
| `hidden_bf16`、`current_kv_bf16` | D、L 个 BF16；分别为本层输出投影后、mHC 回写前 hidden，以及本次实际消费的本层已旋转/量化回写 SWA 行 |

主历史沿源层 [RATIO1_KV](RATIO1_KV.md) 正式产物追加，已含当步 p，槽 j 的位置和旋转锚点均为 j，无 pending、奇偶相位或空全局历史分支；不传未来占位、缺行、容量尾部或候选子集。本层 SWA 的 YaRN/回写来源沿 RATIO1_ATTENTION §1，不能借源层局部行或用主行替代。Reuse 不接收索引 K 或候选池。[官方][CPU]

选择来自当前步最近索引源的正式结果；Full 生产语义只归 [RATIO1_ATTENTION §1、§4](RATIO1_ATTENTION.md#4-c-接口工作区与统一交付)，Reindex 只归 [REINDEX_ATTENTION §1、§4](REINDEX_ATTENTION.md#4-c-接口工作区与统一交付)。新增只读适配只提取下表字段，不复制槽载荷、求值、重选、校验池或改变旧生产者类型；Python 借用原不可变 tuple，C++ 借用原正式输出的只读有效 span：[CPU]

| 正式结果 | position / visible_rows / selected 的提取 |
| --- | --- |
| `Ratio1AttentionOutput` / `Ratio1AttentionResult` | `result.selection.pool.position` / `.visible_rows` / `result.selection.selected` |
| `ReindexAttentionOutput` / `ReindexAttentionResult` | `result.selection.position` / `.visible_rows` / `result.selection.selected` |

适配只收这两类完整正式结果描述符，不收 trace、工作区或旧 ratio-2 选择。它不是来源认证；Reuse 入口仍完整检查位置、可见行数与槽关系，不能识别元数据一致但载荷被调换或伪造的材料。调用方负责共享主行与最新选择的同源性、同一步可见前缀及全调用期稳定；在全部消费者结束前不得推进或复用相关缓冲，或须另保留稳定材料。描述符不持有指纹、锁、租约或所有权。[CPU]

成功后只用本层 current KV 续接本层最近 W-1 行；入口不改共享材料、不持有窗口，也不重新发布选择。Reuse 失败不撤销已成功的上游，原材料稳定时可修正原因后重试，不承诺跨调用事务或回滚。[CPU]

## 2. 同次接线与有界消费域

全部外部预检后，普通/trace 共用以下同次链；投影、YaRN 正逆旋转、SWA 回写和输出投影算法分别沿 [REUSE_COMPRESSED_ATTENTION §2](REUSE_COMPRESSED_ATTENTION.md#2-数值接线与失败域) 及其上级契约，位置和历史关系以本页为准：[官方][CPU]

```text
projected_q, projected_kv = attention_projection(input, params.projection)
rotated_q, rotated_kv = rope_qkv(p, yarn, projected_q, projected_kv)
current_kv = dequantize_swa(act_quant(rotated_kv), output=bf16)
candidates, indices = compact(history.swa, current_kv,
                              history.main, selection.selected)
attention = sparse_attention(rotated_q, candidates, n+M, indices, params.sink)
inverse = rope_attention_inverse(p, yarn, attention)
hidden = attention_output_projection(inverse, params.output_projection)
```

- **消费与映射**：完整沿 [COMPRESSED_ATTENTION §2.2](COMPRESSED_ATTENTION.md#22-主-kv-解码紧凑行与槽顺序)，仅将 N/M 换成本页、selected 换成外部正式材料。局部源偏移用 n，主行按选择顺序映射至 `n+t`；不直接把全局裸槽交给稀疏核，不用 W、池内下标或源层窗口作偏移，不重新旋转/量化主行，不按位置合并或去重。局部槽数 `S_w=1`（p=0），否则 `S_w=W`；indices 长度为 `S_w+M`。[CPU]
- **外部内容域**：完整预检输入、本层 SWA、全部前后权重/scale 和 sink；共享主历史只核描述、精确长度、计数及地址范围，主行内容只预检 selected 对应载荷。选中 scale 接受既有解码器完整严格正有限 E4M3FN 域；E2M1 全部 nibble 合法，C++ 字节无需额外逐值拒绝，Python 仅在选中行验证原始字节整数。主行合法编码的 BF16 有限性只沿 [COMPRESSED_ATTENTION §2.3](COMPRESSED_ATTENTION.md#23-外部域与运行失败)，不增加不可达上溢拒绝类。[CPU]
- **读取边界**：未选中主行不读取、不校验、不快照、不解码；其非法载荷不使本入口拒绝。全部 selected 内容必须在任何数值求值前通过，不把外部非法 scale 拖到解码时发现。仅解码 M 个选中主行，不建完整历史副本、分数或掩码；不运行 Compressor、索引 K 生产、Indexer 或候选池展开。投影内部正常 qr 仍存在，但不增加供索引使用的额外 qr 出口或阶段。[CPU]
- **运行失败**：复用组件的有限域、阶段和认证预算沿上述 §2.3；真实生成值在到达后继有限输入阶段时检查，失败不追溯为外部拒绝，不以饱和、后序抵消、换算法或扩预算挽救。成功 current KV 必有限，最终 hidden 保留输出投影合法 Inf/NaN 域。[CPU]

本页仅约束 Reuse 的内容读取与额外存储，不改变上游 Full/Reindex 的消费域，不推定历史构造、整条组合或延迟与上下文无关。官方选择/注意力接线的比较限全部相关历史均合法的材料，不把未选中非法材料下的拒绝差异称为官方等价。[CPU]

## 3. Python 参照与最小观测

拟新增 `ref/ratio1_reuse_attention.py`，定义冻结的 `Ratio1ReuseSelection`、`Ratio1ReuseAttentionHistory`、`Ratio1ReuseAttentionParams` 和 `Ratio1ReuseAttentionOutput(hidden_bf16, current_kv_bf16)`。History 的字段/顺序为 `swa_bf16, main_packed, main_scales`；Params 的字段、顺序和材料类型完整沿 [REUSE_COMPRESSED_ATTENTION §3](REUSE_COMPRESSED_ATTENTION.md#3-python-参照与最小观测)，但为独立 ratio-1 类型，不增加 projection/output_projection 嵌套。正式输出为不可变原始位 tuple。[CPU]

```text
make_ratio1_reuse_selection(result: Ratio1AttentionOutput | ReindexAttentionOutput)
    -> Ratio1ReuseSelection
ratio1_reuse_attention(input_bf16, position, history, selection, params)
    -> Ratio1ReuseAttentionOutput
trace_ratio1_reuse_attention(...) -> Ratio1ReuseAttentionTrace
```

适配按 §1 提取，错误结果类型为 TypeError；不作数值求值或主历史校验。普通/trace 共核心；不可变 trace 只含 output 及同次实际 `rotated_q_bf16`、`candidates_bf16`、`indices`、`attention_bf16`、`inverse_bf16`，编码与长度沿旧 Reuse §3，n/M/indices 长度取本页。不重复选择或聚合旧组件内部 trace，不重算。[CPU]

类型、位置、精确长度先检，再对输入、本层历史/权重、selected 和选中主行取得不可变快照并完整预检，最后求值；不 tuple/全量切片主历史，快照保留全局槽对应关系。一维原始位、非 bool 整数、错误类别、输入不变及自定义序列/并发主动修改的排除沿 [COMPRESSED_ATTENTION §3](COMPRESSED_ATTENTION.md#3-python-参照与最小观测)。仅复用标准库精确参照及必要私有校验/消费构件，不修改旧 oracle，不初始化 Torch/TileLang/CUDA、不依赖网络或权重。私有小尺寸共核心保持 ratio=1、模型选择上限、量化分组、固定 RoPE 及组件约束交集；Python 环境保证取复用组件交集，不外推完整 MXCSR。[CPU]

## 4. C++ 接口、工作区与统一交付

归 `df_attn`，拟新增 `include/df/attn/ratio1_reuse_attention.h`；编码、构建与 core sanitizer scope 沿 [RATIO1_ATTENTION §4](RATIO1_ATTENTION.md#4-c-接口工作区与统一交付)，命名空间为 `df::attn`。`Ratio1ReuseSelection` 独立放在 `ratio1_reuse_selection.h`，只依赖标准库；消费公共头不要求任何 Indexer/候选池/runtime 类型。描述符按值快照，span 载荷全调用期稳定。[CPU]

```cpp
struct Ratio1ReuseSelection {
  std::uint32_t position;
  std::size_t visible_rows;
  std::span<const std::int32_t> selected;
};
void ratio1_reuse_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1ReuseAttentionHistory history, Ratio1ReuseSelection selection,
    Ratio1ReuseAttentionParams params, Ratio1ReuseAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out);
```

独立的 `ratio1_reuse_attention_handoff.h` 仅需选择小头及两类正式结果的前置声明，提供下列不分配、不校验载荷的适配；定义处才依赖生产者公共头，消费入口无需构造生产者参数或工作区。旧公开类型不变。[CPU]

```cpp
Ratio1ReuseSelection make_ratio1_reuse_selection(
    const Ratio1AttentionResult& result) noexcept;
Ratio1ReuseSelection make_ratio1_reuse_selection(
    const ReindexAttentionResult& result) noexcept;
```

History/Params/Workspace 为独立 ratio-1 类型，字段与类型逐项沿 [REUSE_COMPRESSED_ATTENTION §4](REUSE_COMPRESSED_ATTENTION.md#4-c-接口工作区与交付) 的对应定义，不通过包含旧 ratio-2 组合头或类型别名引入 Indexer 依赖。容量仍沿该页及引用的 [COMPRESSED_ATTENTION §4](COMPRESSED_ATTENTION.md#4-c-接口容量与整体交付)，n/M 和候选槽数取本页；无 indexer、selected 暂存或额外 qr 字段。hidden_out/current_kv_out 至少 D/L，只写有效前缀，上下游只传有效前缀。[CPU]

完整沿上述 COMPRESSED_ATTENTION §4 的联合预检、角色分离、尾部保护、异常、资源和环境规则；元数据/容量/计数/地址溢出及存储关系先于内容读取，全部外部内容通过前不求值或写调用方存储。完整主历史地址范围和 selection.selected 都纳入只读角色，不能借未选中历史作写区，登记范围不代表读取载荷；其他内容域按 §2，不继承全历史校验。允许提取必要私有预检/映射/消费核心，不调用 Full 后丢弃检索或复制数值算法。[CPU]

所有可失败操作完成后，才统一复制 hidden/current KV 与观测；首次正式写入后不检查、分配、求值或调用可失败组件，不以重算代替暂存。外部拒绝全部调用方存储不变，运行失败仅有效工作区可变，只读材料和完整输出/观测范围不变。私有 `detail::trace_ratio1_reuse_attention` 与普通入口共核心，仅成功后复制 §3 同名观测；普通/trace 的成功、外部拒绝、运行失败与认证耗尽均须独立验证完整 MXCSR 保持。成功路径无动态分配、递归或随 N 增长的存储，异常对象运行库分配除外；旧预算不变，仅私有验证入口可缩减。[CPU]

## 5. layer.20→layer.24→layer.25 真实绑定与知识路由

拟新增 `tools/ckpt_ratio1_reuse_attention.py` 与测试专用 `df_ratio1_reuse_attention_ckpt_exec`。同一 checkpoint 快照中，layer.20/24 材料、按名/形状/dtype/长度及有界区间绑定、双 wo_a 转换及完整载荷独立核验全部沿 [REINDEX_ATTENTION §5](REINDEX_ATTENTION.md#5-layer20layer24-真实绑定与知识路由)，不复制清单。仅新增 `layers.25.attn.{wq_a,wq_b,wkv,wo_a,wo_b}.{weight,scale}`、`layers.25.attn.{q_norm,kv_norm}.weight` 和 `layers.25.attn.attn_sink`；该层 wo_a 亦按 [ATTENTION_PROJECTION §9](ATTENTION_PROJECTION.md#9-输出投影真实权重转换与验证路由) 一次转换/核验。不读 layer.25 不存在的 Compressor/Indexer 或无关 shard。[官方][CPU]

从 p=0、空共享双路历史及三份各自空局部历史开始，使用三条分别记录的可复现人工有限 BF16 输入序列。每步实际执行 layer.20 ratio1_kv→Full，将正式池送入 layer.24 Reindex；把该次新正式选择按 §1 适配送入 layer.25 Reuse，同时借用 layer.20 已含当前行的精确共享主前缀。各层只以自身正式 current KV 续接下一步局部历史，选择/共享缓冲保留到消费者结束。不手造行/池/选择、不复用旧 Full 选择、不读 trace/工作区作协议或拼接旧报告；失败报告失败，不替换输入/材料/算法续跑，不建立跨调用事务。[CPU]

一次新组合参照共享给普通/trace 和多执行器，比较既有双路编码/前缀、Full 正式结果/池、Reindex 正式结果、新适配的元数据/槽载荷身份及 Reuse 两项正式输出和 §3 接缝。有限值/Inf 按位，只有最终 hidden 的 NaN 沿既有分类规则；三条人工输入不解释为层间连续生成的 hidden，不称真实模型激活、完整层或质量证明。真实代表历史不替代大历史和错误选择区分的合成证据。[CPU]

报告的快照/实际张量区间、原始/转换载荷、输入/初始历史/逐步产物、源码/模块/执行器和二进制身份、原始退出/stdout/stderr、隔离及身份门禁沿上述 REINDEX_ATTENTION §5，扩展至三方实际依赖和正式适配交接。正式证据须完整模型形状、formal_clean、dirty=false、运行窗口身份稳定；缺材料、短读、转换、绑定/协议/执行器或身份故障非零退出、不 skip，合成形状不冒充 formal。[CPU]

验收方法、Full→Reuse 接缝覆盖、错误检出、增量成本与人工关口只归 P0060，取舍只归 D0052；旧算法/生产者正文留原位，实际交付后才向 [MODEL §4](MODEL.md#4-精确性链条) / [BUILD §7](BUILD.md#7-测试清单) 登记覆盖/入口。本页不承担跨步缓存、共享所有权、完整层或通用跨层调度责任。[CPU]
