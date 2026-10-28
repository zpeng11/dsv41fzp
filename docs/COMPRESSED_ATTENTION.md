# COMPRESSED_ATTENTION — 显式双路历史上的单 token Full 压缩注意力组合契约

本页是 [P0052](../plan/p0052-compressed-attention-closure.md) 的唯一新增组合契约，取舍与审议状态见 [D0044](../plan/decisions/d0044-compressed-attention-composition.md)，实施与验收状态归 P/STATUS。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:410–426,550–580,680–789`、`kernel.py:311–404` 的阶段及寻址；**[CPU]** 为本项目快照、映射、接口与交付选择，不推定官方 GPU 归约、融合、cast 或 FTZ 逐位等价。模型常量、形状及 dtype 唯一引用 [MODEL §1、§2.1、§2.4～§2.5](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述尺寸与关系为规格，不是性能测量。

## 1. 输入、历史与正式结果

D、R、A、L、I、W、K、C 分别取 MODEL 的隐藏维度、Q 低秩维度、主注意力头数、head_dim、索引行宽、SWA 窗口、index_topk 和上下文上限。公开入口固定完整模型形状、ratio=2、单 token Full 模式；不接受层号、shape、外部 Q/qr、预选槽、RoPE profile、batch 或缓存配置。[CPU]

令当前绝对位置为整数 `0 <= p < C`，`h=min(p,W-1)`、`n=h+1`、`N=(p+1)//2`、`M=min(K,N)`。[CPU]

| 材料或结果 | 布局与语义 |
| --- | --- |
| `input_bf16` | D 个有限 BF16 原始位，视为本层已完成 attn_norm 的 x |
| `history.swa_bf16` | 精确 h*L 个有限 BF16，行优先、最老在前，对应绝对位置 `p-h..p-1` |
| `history.main_packed`、`main_scales` | 精确 N*L/2、N*L/16 个字节，连续压缩槽前缀 `0..N-1`，沿用 COMPRESSED_KV 的主 KV 行布局 |
| `history.index` | INDEXER 的 `FullIndexerHistory`，精确 N 行，与 main 的相同槽号对应同一压缩组 |
| `params.projection` | ATTENTION_PROJECTION 的 wq_a、q_norm、主 wq_b、wkv、kv_norm |
| `params.indexer` | INDEXER 的索引 wq_b、weights_proj；不是主注意力 wq_b |
| `params.output_projection`、`sink` | ATTENTION_PROJECTION 的 wo_a/wo_b；A 个有限 FP32 sink 原始位 |
| `hidden_bf16` | D 个 BF16，完整输出投影后、mHC 残差回写前 |
| `current_kv_bf16` | L 个有限 BF16，本次实际消费的已旋转及量化回写后的局部 SWA 行 |

局部历史须由同层参数及各自绝对位置的 **YaRN** 旋转、SWA 量化回写产生；不能直接沿用纯 SWA 层的 base 历史。双路历史须由同一上游激活序列的已完成组生成，行 j 对应组首位置 `2*j`；奇数 p 的新完成组已包含，偶数 p 的 pending 组不包含。不接受未来占位行、缺组、候选子集或两路不等长。行语义沿 [COMPRESSED_KV §1](COMPRESSED_KV.md#1-材料位置与行产物)、[INDEXER §1](INDEXER.md#1-输入历史与结果)；入口验证长度、编码与位置关系，不认证历史来源、两路实际同源性或跨调用权重一致性。[官方][CPU]

两项正式结果共同成功交付。调用方自行推进 Compressor、在完成组时生成并追加双路行，再提供本步快照；新入口不接受/返回 Compressor 状态或新增压缩行。成功后调用方把 current_kv 追加至局部历史并仅保留最近 W-1 行；失败不撤销调用方已完成的上游操作，不建立跨步事务或缓存所有权。[CPU]

## 2. 数值接线与候选映射

### 2.1 同源投影与旋转

完整外部预检后，普通/trace 依次消费同次实际 BF16 结果：[官方][CPU]

```text
projected_q, projected_kv, qr = pre_rope_projection_with_qr(input, params.projection)
rotated_q, rotated_kv = rope_qkv(p, yarn, projected_q, projected_kv)
kv_codes, kv_scales = act_quant(rotated_kv)
current_kv = dequantize_swa(kv_codes, kv_scales, output=bf16)
selected = full_indexer(input, qr, p, history.index, params.indexer)
candidates, indices = §2.2 的解码及映射
attention = sparse_attention(rotated_q, candidates, n+M, indices, sink)
inverse = rope_attention_inverse(p, yarn, attention)
hidden = attention_output_projection(inverse, params.output_projection)
return hidden, current_kv
```

`pre_rope_projection_with_qr` 沿 [ATTENTION_PROJECTION §2](ATTENTION_PROJECTION.md#2-计算接线与数值域) 的原次序执行，只把同一次 `q_norm(wq_a(input))` 的 qr 额外交给 Indexer。主 wq_b 与索引 wq_b 分别消费并重新量化此 qr；不重算 wq_a/q_norm、不复用另一投影的激活编码，不从最终 Q 反推 qr。Python 新组合可直接调用已验收的 fp8_linear/RMSNorm 正式入口；生产只提取既有投影共核心的最小私有结果接缝，不将旧工作区/trace 内容当生产输入，不改旧 oracle 或公开接口。[CPU]

主 Q、当前局部 KV 及输出逆旋转均固定为同层 YaRN，取当前位置 p；压缩行的组首旋转已经由上游完成。不能因局部行属于 SWA 就选 base，也不对历史行再次旋转或量化。RoPE、当前 SWA 回写、Full 检索及输出投影的内部算术分别只引用 [ROPE](ROPE.md)、[SWA_ATTENTION §3](SWA_ATTENTION.md#3-数值接线与失败域)、[INDEXER §2](INDEXER.md#2-接线与新增数值语义)、[ATTENTION_PROJECTION §6～§7](ATTENTION_PROJECTION.md#6-输出投影输入分组与输出)。SWA 的组合规则不覆盖本页的 profile、历史与全局分支。[官方][CPU]

### 2.2 主 KV 解码、紧凑行与槽顺序

selected 是既有 Indexer 正式返回的 M 个严格升序裸压缩槽号。逐项调用既有 `dequantize_main_kv(..., output=bf16)` 解码所选行；格式及落点仅引用 [QUANT §4、§7](QUANT.md#4-反量化-api-与布局)，不折叠 scale、不直接用未量化 latent、不复用索引 K 充当主 KV。[CPU]

仅装配以下连续 BF16 源行，不解码完整 N 行主历史：[CPU]

```text
candidates[0:n] = history.swa ++ [current_kv]
for t in 0..M-1:
    candidates[n+t] = decode_main(history.main[selected[t]])
```

候选槽序列固定为 `indices = local_indices ++ [n,n+1,...,n+M-1]`。local_indices 原样沿用 [SWA_ATTENTION §2](SWA_ATTENTION.md#2-窗口与候选槽)：p=0 时一个槽 `[0]`；p>0 时 W 个槽，未满窗口保留前置 `-1`，有效行按最老到当前排列。令局部槽数 `S_w=1`（p=0），否则 `S_w=W`，总槽数 `S=S_w+M`。压缩分支不补到 K，不添加额外 `-1`；稀疏核最后一块的隐式补位只沿 SPARSE_ATTENTION 规则。[官方][CPU]

逻辑全量源为 `window ++ all_main_rows`，原压缩索引为 `n+selected[t]`；紧凑源只把该索引重映射为 `n+t`。每个候选槽取到的 BF16 行、槽位置、无效槽和块边界均不变，因此不改变既有在线归约次序。n 是有效局部源行数，不是 W 个局部槽数；不能以 W 或 S_w 代替源偏移，也不能将两类候选重新排序、按位置去重或压紧前置无效槽。[CPU]

### 2.3 外部域与运行失败

预检完整 input、局部历史、全部权重/scale、sink、两路历史编码；main scale 接受既有解码器规定的全部严格正有限 E4M3FN 编码，不以 P0048 的生成范围进一步限域。全部索引 K 行须按 INDEXER 完整检查 BF16 重建有限性，N=0 仍检查所有参数与空历史长度；该分支只省略 Indexer 自身未执行的算术，不省略主注意力计算。[CPU]

合法主 KV 的 E2M1 与严格正有限 E4M3FN scale 相乘，按 QUANT 的格式有限值域可知 BF16 重建必有限；不照搬索引 K 的 UE8M0 重建上溢分支，不给主行增加不可达的数值拒绝类。其余组件的舍入、带符号零、有限域与认证规则完整继承。前投影非有限结果在进入后继有限阶段时构成组合运行失败；旋转后局部 KV 及其 BF16 回写、主 Q 须满足稀疏注意力有限输入域；attention 的合法最终 BF16 Inf 不能进入逆旋转。最终 hidden 继承输出投影成功域，允许其合法 Inf/NaN，不额外饱和或筛除。运行生成的失败不追溯为外部拒绝，不用后续成功挽救前序失败，也不回退算法或扩展旧预算。[CPU]

## 3. Python 参照与最小观测

`ref/compressed_attention.py` 定义冻结的 `CompressedAttentionHistory(swa_bf16, main_packed, main_scales, index)`、`CompressedAttentionParams` 与 `CompressedAttentionOutput(hidden_bf16, current_kv_bf16)`。params 按 §1 四个角色组合既有矩阵/参数描述；描述本身不替代入口校验，输出载荷均为不可变原始位 tuple。[CPU]

```text
compressed_attention(input_bf16, position, history, params) -> CompressedAttentionOutput
trace_compressed_attention(...) -> CompressedAttentionTrace
```

不可变 trace 含 output 和以下同次实际接缝，普通/trace 共核心；不重算、不聚合旧投影、量化、Indexer 打分或稀疏归约内部 trace，不重复正式结果或可由编码直接重建的独立字段。[CPU]

| 字段 | 编码与长度 |
| --- | --- |
| `qr_bf16` | BF16，R，同次共享结果 |
| `projected_q_bf16`、`projected_kv_bf16` | BF16，A*L、L |
| `rotated_q_bf16`、`rotated_kv_bf16` | BF16，A*L、L |
| `kv_codes`、`kv_scales` | 字节，L、L/32，当前局部 KV 实际编码 |
| `selected` | int32，M，Indexer 的裸压缩槽结果 |
| `candidates_bf16`、`indices` | BF16、int32，(n+M)*L、S，实际送入稀疏核的材料 |
| `attention_bf16`、`inverse_bf16` | BF16，各 A*L |

先检查全部类型、形状和位置元数据，再对所有外部材料取得不可变快照并完整校验，最后求值；包括晚执行的输出权重及全部历史编码。不用占位中间值求值代替参数预检。序列一维、长度精确，位置/计数/编码只收非 bool 整数，不隐式 flatten、广播或转换 dtype。类型错误为 TypeError，长度/编码及外部或运行数值域失败为 ValueError，认证耗尽为 ArithmeticError；输入不变，失败不返回部分结果/trace，不保证自定义序列或并发主动修改其他材料时的一致性。[CPU]

参照仅复用既有标准库整数/精确算术组件，不初始化 Torch/TileLang/CUDA，不依赖网络或权重。私有小尺寸验证共核心，保持 ratio、量化分组、旋转维度及组件约束交集，不开放其他模型。Python 环境保证取复用组件的交集，沿 ATTENTION_PROJECTION §3，不外推生产完整 MXCSR 保证。[CPU]

## 4. C++ 接口、容量与整体交付

公共头 `include/df/attn/compressed_attention.h`，命名空间 `df::attn`，归 df_attn；依赖及 core sanitizer scope 沿 BUILD。BF16/FP32/字节/槽号分别为 uint16_t/uint32_t/uint8_t/int32_t 原始位，计数为 size_t，描述符均按值传递。[CPU]

```cpp
struct CompressedAttentionHistory {
  std::span<const std::uint16_t> swa_bf16;
  std::span<const std::uint8_t> main_packed, main_scales;
  FullIndexerHistory index;
};
struct CompressedAttentionParams {
  df::core::AttentionProjectionParams projection;
  FullIndexerParams indexer;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};
void compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressedAttentionHistory history, CompressedAttentionParams params,
    CompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out);
```

只读长度按 §1 精确匹配；hidden_out/current_kv_out 容量至少 D/L，只写对应前缀。`CompressedAttentionWorkspace` 由调用方提供，字段与有效容量如下；嵌套容量沿原组件，向下游只传有效前缀：[CPU]

| 字段 | 类型与有效容量 |
| --- | --- |
| `projection` | AttentionProjectionWorkspace，原完整模型容量 |
| `qr_bf16`、`projected_q_bf16`、`projected_kv_bf16` | BF16，R、A*L、L，接收私有投影共核心的实际结果 |
| `forward_rope`、`inverse_rope` | 两份 RopeWorkspace，原对应容量 |
| `rotated_q_bf16`、`rotated_kv_bf16` | BF16，A*L、L |
| `kv_codes`、`kv_scales`、`current_kv_bf16` | 字节、字节、BF16，L、L/32、L |
| `indexer`、`selected` | FullIndexerWorkspace 及 int32 span；前者按 INDEXER 的 N/M 容量，后者至少 M |
| `candidates_bf16`、`indices` | BF16、int32，(n+M)*L、S |
| `attention`、`attention_bf16` | SparseAttentionWorkspace，按 S 及其块数；BF16，A*L |
| `inverse_bf16` | BF16，A*L |
| `output_projection`、`hidden_bf16` | AttentionOutputProjectionWorkspace，原完整模型容量；BF16，D |

候选 BF16 源容量上界为 `(W+K)*L`，不随 N 增长；Indexer 的 score 等容量仍随 N，不能据此宣称整个工作区与上下文无关。不同角色有效写区分离，不按阶段重用；主行解码直接写对应候选行，外部索引行重建预检只用既有固定单行私有暂存，不创建完整历史 BF16 副本。[CPU]

- **联合预检**：先快照描述符，检查全部位置/历史关系、形状、嵌套参数、容量、计数/字节/地址溢出和存储关系，再完整检查外部编码及要求有限的外部重建；全部通过前不求值或写调用方存储。尚未生成的 qr、Q、KV 等只预检存储，数值在生成后到达下一级时检查；允许提取必要私有预检/范围枚举，不复制数值算法。
- **存储**：角色规则沿 ATTENTION_PROJECTION §4.1、§8.3：全部有效工作区写前缀（含嵌套）两两分离，并与全部只读材料及完整正式输出/观测范围分离；全部正式输出/观测完整范围两两分离，其有效写前缀与只读材料分离。只读可共享，精确相邻允许；工作区无效尾部可承载其他合法角色，不承诺各尾部独立不变。正式输出/观测尾部始终保护，不支持原地改历史或输入。
- **提交与失败**：每阶段先写工作区，所有可失败操作完成后，才复制 hidden/current_kv 与观测；首次正式写入后不检查、分配、求值或调用可失败组件，不以第二遍重算省暂存，不承诺并发观察下的事务原子性。外部错误（含元数据溢出）及运行数值域失败为 std::invalid_argument，认证耗尽为 std::runtime_error，内部定宽容量不足为 std::overflow_error。外部拒绝时全部调用方存储不变；运行失败仅有效工作区可变，只读材料及全部正式输出/观测完整范围不变。
- **观测/资源/环境**：私有 `df::attn::detail::trace_compressed_attention` 与普通接口共核心，额外按值接收 §3 同名可写 span，容量按表，成功后从同次工作区复制。成功路径无动态分配、递归或随 N 增长的自动存储，异常对象运行库分配除外。普通/trace 的成功、外部拒绝、运行失败及耗尽均须保持完整 MXCSR，结果不依赖舍入及 FTZ/DAZ，硬件异常须屏蔽；这是新组合的独立保证，不扩大旧预算，仅私有验证允许缩减预算检验传播。[CPU]

## 5. layer.2 真实绑定与知识路由

`tools/ckpt_compressed_attention.py` 与测试专用 `df_compressed_attention_ckpt_exec` 固定同一快照的下列材料，按实际名称、MODEL 的形状与存储 dtype、字节数及有界读取区间核验：[官方][CPU]

- `layers.2.attn.{wq_a,wq_b,wkv,wo_a,wo_b}.{weight,scale}`、`layers.2.attn.{q_norm,kv_norm}.weight`、`layers.2.attn.attn_sink`；wo_a 离线 BF16 转换沿 ATTENTION_PROJECTION §9。
- `layers.2.attn.indexer.wq_b.{weight,scale}`、`layers.2.attn.indexer.{weights_proj,wk,k_norm}.weight`。
- `layers.2.attn.compressor.{wkv,wgate,norm}.weight`，运行时精确拓宽沿 COMPRESSOR §5。

可复现人工有限 BF16 序列从空 Compressor 状态和空双路/局部历史开始。每步先传递上一正式状态，完成组时将正式 pre-RoPE latent 原样送入 compressed_kv，按正式 cache_slot 追加两路行；pending 不追加。该步同一 x 及更新后的双路历史进入新 Attention，返回的 current_kv 用于维护下步局部窗口；qr 及检索必须由新组合实际计算，不读旧 trace、伪造上游或拼旧报告。这里是测试侧实际串接，不新增跨入口事务；上游已成功、Attention 失败时报告失败，不替换状态/latent 或换算法续跑。[CPU]

一次新组合参照供普通/trace 和多执行器复用，核对正式上游状态/latent/行位置与编码、两路历史身份、§3 接缝及两项正式结果。有限值与 Inf 按位，最终 hidden 的 NaN 沿 COMPUTE 既有分类规则，不扩展其他阶段的 NaN 例外。代表真实历史证明实际接线，大历史选择/截断另由合成边界验证；人工激活、历史与真实权重组合不称真实模型激活、完整模型轨迹或质量证明。[CPU]

报告保留快照、实际张量/区间及原始与转换载荷身份、共享输入/位置/初始状态、逐步实际结果、源码/模块/执行器身份和原始退出/stdout/stderr。正式证据须 formal_clean、dirty=false、运行窗口身份稳定；缺材料、短读、绑定/协议/执行器故障非零退出、不 skip，不新增生产加载器或 pack 格式。[CPU]

验收方法、错误检出与增量成本只归 P0052，选择理由只归 D0044；实际交付后再向 [MODEL §4](MODEL.md#4-精确性链条) 登记覆盖、[BUILD §7](BUILD.md#7-测试清单) 登记入口，不因契约存在提前登记能力。旧组件规则各留原文，本页不承担持久缓存、候选池或跨层调度责任。[CPU]
