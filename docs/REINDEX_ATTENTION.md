# REINDEX_ATTENTION — 显式候选池与共享双路历史上的单 token Reindex 主注意力契约

本页是 [P0059](../plan/p0059-reindex-attention-closure.md) 的唯一新增组合契约，取舍与审议状态见 [D0051](../plan/decisions/d0051-reindex-attention-composition.md)，实施与验收只归 P/STATUS；契约存在不表示已获审或已交付。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:496–580,653–661,700–789` 的共享、检索与注意力阶段，**[CPU]** 指本项目消费域、接口及交付选择，不推定官方 GPU 逐位等价。模型常量、形状、dtype 与层映射唯一引用 [MODEL §1、§2.1、§2.4～§2.5](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述尺寸关系为规格推导，不是性能测量。

## 1. 材料、来源与正式结果

D、R、A、L、I、W、K、C 沿 [RATIO1_ATTENTION §1](RATIO1_ATTENTION.md#1-材料历史与正式结果)，S、T 取 MODEL 的候选块规格。入口固定完整模型形状、ratio=1、单 token 无状态 Reindex；不收层号、任意 shape/ratio、外部 Q/qr、预选槽、RoPE profile、batch 或缓存配置。令 `0 <= p < C`、`h=min(p,W-1)`、`n=h+1`、`N=p+1`、`M=min(K,N)`；U 表示 [REINDEX_INDEXER §1](REINDEX_INDEXER.md#1-输入池结构与正式结果) 展开后的有效池槽数（该页记作 A），不与本页主注意力头数 A 混用。[CPU]

| 材料或结果 | 长度与语义 |
| --- | --- |
| `input_bf16`、`history.swa_bf16` | D、h*L 个有限 BF16，本层已完成 attn_norm 的 x 及本层位置 `p-h..p-1` 的正式局部行，最老在前 |
| `history.main_packed`、`main_scales` | 精确 N*L/2、N*L/16 字节，源层裸槽 `0..p` 的完整连续主 KV 历史 |
| `history.index` | FullIndexerHistory，精确 N 行，与 main 同槽来自源层同次 ratio1_kv 正式产物 |
| `pool` | 源层同一步正式 CandidatePool；位置、可见行数、块数/顺序、latest 必含及展开规则完整沿 REINDEX_INDEXER §1 |
| `params` | 本层前投影、Reindex 的 wq_b/weights_proj、输出投影与 sink；角色沿 RATIO1_ATTENTION §1，不收 Compressor 或索引 K 生产权重 |
| `hidden_bf16`、`current_kv_bf16` | D、L 个 BF16，分别为本层输出投影后、mHC 回写前 hidden，以及本次实际消费的本层已旋转/量化回写 SWA 行 |
| `selection` | 本层新正式选择：position=p、visible_rows=N、M 个严格升序全局裸槽 selected；不带 SWA 偏移、池内下标或补位，不重新发布池 |

共享双路历史已包含当前位置 p，行 j 的位置及旋转锚点均为 j；无 pending、奇偶相位或空全局历史分支。来源层、同源性及有效前缀要求沿 [RATIO1_ATTENTION §1](RATIO1_ATTENTION.md#1-材料历史与正式结果)，但本层 x/qr 不要求等于源层输入；本层 SWA 必须由本层参数与各位置 YaRN/正式回写产生，不能借用源层窗口或主行。[官方][CPU]

入口只核验结构、编码及可表达的时步关系，不认证池的 top 块来源、层号或两路实际同源性。调用方负责追加历史及借用期稳定；成功后仅用本层 current_kv 续接本层最近 W-1 行。本入口不改共享材料、不推进源状态，失败不撤销此前成功的源层生产或 Full；不建立跨调用事务、缓存所有权、锁、指纹或租约。[CPU]

## 2. 同次接线与有界消费域

全部外部预检通过后，普通/trace 共用下列同次链；前投影共享 qr、主/索引投影各自消费并量化 qr、YaRN 正逆旋转与 SWA 回写落点完整沿 [RATIO1_ATTENTION §2](RATIO1_ATTENTION.md#2-同次接线候选映射与失败域)，检索替换为 [REINDEX_INDEXER §2](REINDEX_INDEXER.md#2-数值阶段与消费域)：[官方][CPU]

```text
projected_q, projected_kv, qr = pre_rope_projection_with_qr(input, params.projection)
rotated_q, rotated_kv = rope_qkv(p, yarn, projected_q, projected_kv)
current_kv = dequantize_swa(act_quant(rotated_kv), output=bf16)
selected = reindex_indexer(input, qr, p, history.index, pool, params.indexer)
candidates, indices = compact(history.swa, current_kv, history.main, selected)
attention = sparse_attention(rotated_q, candidates, n+M, indices, params.sink)
inverse = rope_attention_inverse(p, yarn, attention)
hidden = attention_output_projection(inverse, params.output_projection)
return hidden, current_kv, selection(p, N, selected)
```

- **检索与映射**：每个池槽实际按本层权重打分，按既有同分/重排规则交付全局裸槽；不复用源层 selected、不在全历史打分后掩码、不重选块。紧凑源、局部无效槽及归约槽序完整沿 [COMPRESSED_ATTENTION §2.2](COMPRESSED_ATTENTION.md#22-主-kv-解码紧凑行与槽顺序)：仅把选中主行映射为 `n+t`，不把 U、W 或池内下标当作源偏移，不重新旋转/量化历史行，不排序合并或按位置去重。[CPU]
- **联合外部域**：完整校验 x、本层 SWA、全部前后权重/scale、sink 和 pool 结构。两路历史均核验完整描述、精确长度、计数与地址范围；索引 K 内容仅校验池内 U 行，包括既有 BF16 重建有限性。池内所有主行在求值前检查编码域及严格正有限 E4M3FN scale，接受既有解码器完整合法域，不限于生成器范围；E2M1 的全部 nibble 均合法，C++ 字节载荷无需额外逐值拒绝。Python 原始字节整数仍须在池内验证。主行合法编码的 BF16 有限性沿 [COMPRESSED_ATTENTION §2.3](COMPRESSED_ATTENTION.md#23-外部域与运行失败)，不为预检反量化整池或增加不可达上溢拒绝类。[CPU]
- **读取边界**：池外两路载荷和不存在的末块尾部不读取、不校验、不快照、不重建或打分，池外非法编码不导致本入口拒绝；池内非法主 scale 即使最终未入选，也在求值前拒绝。实际主 KV 解码只覆盖最终 M 个 selected 行，不建立完整 N 行副本、分数数组或掩码。完整历史地址登记不等于载荷扫描，不能逐行登记池外范围。[CPU]
- **运行失败**：生成值到达后继有限输入阶段时检查，沿上述旧契约的阶段、异常与预算；不以饱和、后序抵消、换算法或扩预算挽救。hidden 保留输出投影的合法 Inf/NaN 成功域，成功 current_kv 必有限。检索选择先暂存，晚执行的逆旋转或输出投影失败也不得提前发布 selected。[CPU]

有界责任覆盖本入口的内容校验、快照、打分与额外存储，不按 N 增长；不改变源层 Full 的全历史责任，不推定历史构造、整条调用链的成本或延迟与上下文无关。与官方全历史求分后掩码的选择等价，仅适用于全部历史均合法的材料，不把池外非法材料下的拒绝差异称为官方等价。[CPU]

## 3. Python 参照与最小观测

拟新增 `ref/reindex_attention.py`，定义冻结的 `ReindexAttentionHistory`、`ReindexAttentionParams`、`ReindexAttentionSelection(position, visible_rows, selected)` 与 `ReindexAttentionOutput(hidden_bf16, current_kv_bf16, selection)`。History/Params 的字段、顺序及材料类型完整沿 [RATIO1_ATTENTION §3](RATIO1_ATTENTION.md#3-python-参照与最小观测) 的同角色类型；pool 复用 CandidatePool，selected 及输出载荷为不可变原始位 tuple。新 selection 仅表达本页正式结果，不沿用具有 ratio-2 生产语义的旧发布契约，也不返回源池副本。[CPU]

```text
reindex_attention(input_bf16, position, history, pool, params) -> ReindexAttentionOutput
trace_reindex_attention(...) -> ReindexAttentionTrace
```

普通/trace 共核心；不可变 trace 含 output 及 RATIO1_ATTENTION §3 同名、同编码/长度的 `qr_bf16`、`rotated_q_bf16`、`candidates_bf16`、`indices`、`attention_bf16`、`inverse_bf16`。selected 已是正式结果，不重复保存；不聚合检索分数、池展开槽或旧组件内部 trace，不重算。[CPU]

类型、位置、精确长度先检，再取得 x、本层历史/权重、pool 块 ID 及池内两路编码的不可变快照并完整预检，最后求值。共享历史只查元数据及池内有效载荷，不 tuple/全量切片完整历史；按池顺序保留的编码须保有全局槽映射，仅在选择完成后解码对应主行。异常类别、一维原始位、非 bool 整数及并发/自定义序列排除沿 [COMPRESSED_ATTENTION §3](COMPRESSED_ATTENTION.md#3-python-参照与最小观测)，消费域以本页为准。[CPU]

只复用既有标准库整数/精确参照及必要私有校验/映射构件，不初始化 Torch/TileLang/CUDA、不依赖权重或网络、不修改旧 oracle。私有小尺寸共核心保留 ratio、模型选择/池与块规格、量化分组、固定 RoPE 及组件约束交集；Python 环境保证取实际复用组件交集，不外推 C++ 完整 MXCSR。[CPU]

## 4. C++ 接口、工作区与统一交付

归 `df_attn`，拟新增公共头 `include/df/attn/reindex_attention.h`，命名空间 `df::attn`；编码类型、构建与 core sanitizer scope 沿 [RATIO1_ATTENTION §4](RATIO1_ATTENTION.md#4-c-接口工作区与统一交付)。描述符按值快照，载荷为调用方拥有、全调用期稳定的 span。[CPU]

```cpp
struct ReindexAttentionHistory {
  std::span<const std::uint16_t> swa_bf16;
  std::span<const std::uint8_t> main_packed, main_scales;
  FullIndexerHistory index;
};
struct ReindexAttentionParams {
  df::core::AttentionProjectionParams projection;
  FullIndexerParams indexer;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};
struct ReindexAttentionSelection {
  std::uint32_t position;
  std::size_t visible_rows;
  std::span<const std::int32_t> selected;
};
struct ReindexAttentionBuffers {
  std::span<std::uint16_t> hidden_bf16, current_kv_bf16;
  std::span<std::int32_t> selected;
};
struct ReindexAttentionResult {
  std::span<const std::uint16_t> hidden_bf16, current_kv_bf16;
  ReindexAttentionSelection selection;
};
ReindexAttentionResult reindex_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReindexAttentionHistory history, CandidatePool pool,
    ReindexAttentionParams params, ReindexAttentionWorkspace work,
    ReindexAttentionBuffers out);
```

只读长度精确取 §1；out 三字段容量至少 D/L/M，仅写有效前缀，返回结果精确借用这些只读前缀，selection.position=p、visible_rows=N；不指向工作区、观测或尾部，不携带认证或状态所有权。[CPU]

`ReindexAttentionWorkspace` 为独立类型，字段及容量沿 RATIO1_ATTENTION §4 和其引用的 COMPRESSED_ATTENTION §4 工作区表，仅将 `indexer` 换为 [REINDEX_INDEXER §4](REINDEX_INDEXER.md#4-c-接口存储与交付) 的 ReindexIndexerWorkspace，移除外层 `candidate_blocks`。其 pool_score_bf16/pool_slots 容量至少 U，内层 selected 与外层 selected 均至少 M、角色分离；其他 qr/投影、旋转、SWA 回写、候选消费及输出字段不变，候选行/槽数取本页 n/M。pool 是外部只读材料，不是输出或可写工作区。[CPU]

元数据/容量/计数及地址溢出/全部存储关系检查先于内容读取，完整外部内容通过前不求值或写调用方存储；只对尚未生成的 qr/Q/KV 预检存储，不以占位求值替代。角色分离、尾部保护、异常类别完整沿 [COMPRESSED_ATTENTION §4](COMPRESSED_ATTENTION.md#4-c-接口容量与整体交付)，额外纳入完整 pool.blocks、两路完整历史范围及 out.selected：不能借池外历史字节作写区，不按阶段复用有效写区，不原地改历史。允许提取必要私有联合预检、池内检索及投影/消费接缝，保持旧公开入口责任；不调用 Full 后丢弃结果或从 trace/隐藏工作区取生产输入。[CPU]

全部可失败操作结束后，才统一复制 hidden/current_kv/selected 与观测并返回元数据；首次正式写入后不检查、分配、求值或调用可失败组件，不以二次重算代替暂存，不承诺并发观察下的事务原子性。外部拒绝全部调用方存储不变；运行失败仅有效工作区可变，只读材料及完整 out/观测范围不变。私有 `detail::trace_reindex_attention` 与普通入口共核心，额外按值接收 §3 同名可写 span，仅成功后复制。[CPU]

成功路径无动态分配、递归、随 N 增长的自动存储或完整历史副本，异常对象运行库分配除外。普通/trace 的成功、外部拒绝、运行失败和认证耗尽须独立验证完整 MXCSR 保持，结果不依赖舍入/FTZ/DAZ，硬件异常须屏蔽；认证预算不变，仅私有验证入口可缩减。[CPU]

## 5. layer.20→layer.24 真实绑定与知识路由

拟新增 `tools/ckpt_reindex_attention.py` 与测试专用 `df_reindex_attention_ckpt_exec`。同一 checkpoint 快照按名、MODEL 形状/dtype、字节长度及有界区间绑定所需材料：[官方][CPU]

- 源层完整沿 [RATIO1_ATTENTION §5](RATIO1_ATTENTION.md#5-layer20-真实绑定与知识路由) 的 layer.20 主体、检索及测试侧双路行绑定，不复制张量清单。
- 消费层读取 `layers.24.attn.{wq_a,wq_b,wkv,wo_a,wo_b}.{weight,scale}`、`layers.24.attn.{q_norm,kv_norm}.weight`、`layers.24.attn.attn_sink`，及 `layers.24.attn.indexer.wq_b.{weight,scale}`、`layers.24.attn.indexer.weights_proj.weight`。已存在的 qr/检索绑定沿 [REINDEX_INDEXER §5](REINDEX_INDEXER.md#5-layer20layer24-真实绑定与知识路由)；新增主投影/输出权重按既有 FP8/BF16 契约核验，wo_a 一次 BF16 转换及完整载荷独立核验沿 [ATTENTION_PROJECTION §9](ATTENTION_PROJECTION.md#9-输出投影真实权重转换与验证路由)。不读取该层不存在的 Compressor 或索引 K 生产权重，不要求无关 shard 存在或全量扫描。

两条分别记录的可复现人工有限 BF16 输入序列从 p=0、空双路历史和各自空局部历史开始。每步实际执行源层 ratio1_kv，按正式 position 追加两路行；源层同一步 x 和完整前缀进入 ratio1_attention，正式池原样交接给新主体，后者用 layer.24 自身 x/参数实际生成 qr、重检索并消费共享主行。每层成功后仅用各自正式 current_kv 维护下一步局部历史，选择及池缓冲在消费者结束前保持稳定。不得手造行/池、复用源 selected、读 trace/工作区替代正式协议或拼接旧报告；失败报告失败，不改输入、材料或算法续跑，不构成生产跨层事务。[CPU]

一次新组合参照供普通/trace 与多执行器复用，比较正式双路编码/前缀身份、源层全部正式产物及池交接、新主体三类正式结果与 §3 接缝；有限值及 Inf 按位，只有最终 hidden 的 NaN 沿既有分类规则。代表真实历史不替代大历史裁剪/读域/映射的合成验证；两层输入不解释为中间层连续生成的 hidden，不声称真实模型激活、完整层轨迹或质量证明。[CPU]

报告的实际张量区间、原始/转换载荷、两层输入/初始历史及逐步产物、源码/模块/执行器与二进制身份、原始退出/stdout/stderr、源码隔离和起止门禁沿 RATIO1_ATTENTION §5，扩展至本次双方实际依赖闭包及交接身份。正式证据须完整模型形状、formal_clean、dirty=false、运行窗口身份稳定；缺材料、短读、绑定/协议/执行器或身份故障非零退出、不 skip，合成形状不得冒充 formal。[CPU]

验收方法、错误检出、增量成本及人工关口只归 P0059，理由只归 D0051；既有组件正文留原位，实际交付后才向 [MODEL §4](MODEL.md#4-精确性链条) 与 [BUILD §7](BUILD.md#7-测试清单) 登记覆盖/入口。本页不承担下游 Reuse 执行、持久缓存或完整层责任。[CPU]
