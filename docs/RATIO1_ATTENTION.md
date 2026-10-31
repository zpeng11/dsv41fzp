# RATIO1_ATTENTION — 显式双路历史上的单 token ratio-1 Full 主注意力契约

本页是 [P0058](../plan/p0058-ratio1-attention-closure.md) 的唯一新增组合契约，取舍与审议状态见 [D0050](../plan/decisions/d0050-ratio1-attention-composition.md)，实施与验收状态归 P/STATUS；契约存在不表示已获审或已交付。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:550–610,680–789` 的阶段与寻址，**[CPU]** 指本项目显式快照、接口、观测及交付选择，不推定官方 GPU 逐位等价。模型常量、形状、dtype 与层映射唯一引用 [MODEL §1、§2.1、§2.4～§2.5](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述尺寸及位置关系为规格推导，不是性能测量。

## 1. 材料、历史与正式结果

D、R、A、L、I、W、K、C 沿 [COMPRESSED_ATTENTION §1](COMPRESSED_ATTENTION.md#1-输入历史与正式结果)，S、T 取 MODEL 的 candidate_block_size、candidate_topk_blocks。公开入口固定完整模型形状、ratio=1、单 token Full；不收层号、任意 shape/ratio、外部 Q/qr、预选槽/池、RoPE profile、batch 或缓存配置。令 `0 <= p < C`，`h=min(p,W-1)`、`n=h+1`、`N=p+1`、`M=min(K,N)`，`B=ceil(N/S)`、`P=min(T,B)`。[CPU]

| 材料或结果 | 长度与语义 |
| --- | --- |
| `input_bf16` | D 个有限 BF16 原始位，本层已完成 attn_norm 的 x |
| `history.swa_bf16` | 精确 h*L 个有限 BF16，本层位置 `p-h..p-1` 的正式局部行，最老在前 |
| `history.main_packed`、`main_scales` | 精确 N*L/2、N*L/16 字节，裸槽 `0..p` 的完整连续主 KV 行 |
| `history.index` | `FullIndexerHistory`，精确 N 行，同槽与 main 来自同次 ratio1_kv |
| `params` | 本层前投影、Indexer 检索、输出投影与 sink，字段角色沿 COMPRESSED_ATTENTION §1；不收双路行生产权重 |
| `hidden_bf16`、`current_kv_bf16` | D、L 个 BF16；分别为输出投影后、mHC 回写前的 hidden，以及本次实际消费的已旋转/量化回写局部 SWA 行 |
| `selection` | 同次 `CandidateIndexerOutput(selected, pool)`；M 个严格升序裸槽及含 P 个块 ID 的 `CandidatePool`，语义只归 CANDIDATE_INDEXER |

全局历史由同层参数及各步同一上游激活序列的 [RATIO1_KV](RATIO1_KV.md) 正式产物生成；主行与索引行均已包含当前位置 p，槽 j 的位置及旋转锚点就是 j，无 pending、奇偶相位或空全局历史分支。局部历史沿 [COMPRESSED_ATTENTION §1](COMPRESSED_ATTENTION.md#1-输入历史与正式结果) 的本层 YaRN/SWA 回写来源要求；不能借用纯 SWA 的 base 历史，不能用主行替代局部行。不接受缺行、未来占位行、两路不等长、候选子集或容量尾部。[官方][CPU]

入口只核验可表达的长度、编码与位置关系，不认证实际同源性、层号或跨调用参数一致性。调用方负责材料稳定与历史追加；成功后可用 current_kv 维护最近 W-1 行。全部正式结果共同成功交付；失败不撤销先前独立成功的行生产，不建立跨调用事务、缓存所有权或跨层调度。selection 的 span/描述符不持有指纹、锁、租约或持久所有权，后续消费者结束前须保留正式缓冲及相关共享历史稳定。[CPU]

## 2. 同次接线、候选映射与失败域

完整外部预检后，普通/trace 执行以下同次链：[官方][CPU]

```text
projected_q, projected_kv, qr = pre_rope_projection_with_qr(input, params.projection)
rotated_q, rotated_kv = rope_qkv(p, yarn, projected_q, projected_kv)
current_kv = dequantize_swa(act_quant(rotated_kv), output=bf16)
selection = candidate_indexer(input, qr, p, history.index, params.indexer)
candidates, indices = compact(history.swa, current_kv,
                              history.main, selection.selected)
attention = sparse_attention(rotated_q, candidates, n+M, indices, params.sink)
inverse = rope_attention_inverse(p, yarn, attention)
hidden = attention_output_projection(inverse, params.output_projection)
return hidden, current_kv, selection
```

- **共享 qr 与数值落点**：投影共核心、同次 qr 分叉、主/索引 wq_b 各自消费并重新量化 qr、YaRN 正逆旋转及 SWA 回写沿 [COMPRESSED_ATTENTION §2.1](COMPRESSED_ATTENTION.md#21-同源投影与旋转)。主注意力的 FP8 wkv 与上游行生产的 BF16 compressor.wkv 是不同权重；不重算 wq_a/q_norm、不从最终 Q 反推 qr、不复用另一投影的激活编码，不把 trace/工作区当生产协议。允许复用必要私有投影结果接缝，不改旧 oracle 或公开入口。[CPU]
- **实际检索与发布**：用 [CANDIDATE_INDEXER §2.2](CANDIDATE_INDEXER.md#22-full-打分与双出口) 在全部 N 行打分并生成 selected/pool，完整继承其有限域、同分、latest 块优先及升序规则。池来自同次实际分数，不能由 selected 反推、再次检索或手造；池不是本层主注意力的候选掩码，本层仅按 selected 消费主行。本项不使用 ratio-2 Full 的旧选择发布描述符。[官方][CPU]
- **紧凑映射**：完整复用 [COMPRESSED_ATTENTION §2.2](COMPRESSED_ATTENTION.md#22-主-kv-解码紧凑行与槽顺序) 的解码、源布局与槽序，唯独 N/M 取本页、selected 取本次检索。源为 `history.swa ++ [current_kv] ++ decode_main(history.main[selected])`；全局槽映射到 `n+t`，不以 W 代替 n。不重新旋转/量化历史主行，不压紧局部前置无效槽，不重排、按位置去重或合并局部/全局重复位置；只解码所选主行，不创建全历史 BF16 副本。总槽数仍为 `S_w+M`，其中 p=0 时 `S_w=1`，否则 `S_w=W`。[CPU]
- **有限域与拒绝**：沿 [COMPRESSED_ATTENTION §2.3](COMPRESSED_ATTENTION.md#23-外部域与运行失败) 完整检查输入、局部历史、所有前后权重/scale、sink 及两路全部历史；将索引校验换为 CANDIDATE_INDEXER 的 N 行规则，不继承 ratio-2 的空历史分支。主行 scale 接受既有解码器的全部严格正有限 E4M3FN 域，不按生成器额外收窄；索引 K 的合法编码可重建 Inf，因此全部 N 行须通过 BF16 重建有限性校验，不能只检查被选中行。组件间真实生成值到达后继有限输入阶段时检查，失败不追溯为外部拒绝，不以饱和、后序抵消、换算法或扩大预算挽救。最终 hidden 保留输出投影的合法 Inf/NaN 域，成功 current_kv 必有限。[CPU]

## 3. Python 参照与最小观测

`ref/ratio1_attention.py` 定义冻结的 `Ratio1AttentionHistory(swa_bf16, main_packed, main_scales, index)`、`Ratio1AttentionParams` 与 `Ratio1AttentionOutput(hidden_bf16, current_kv_bf16, selection)`。Params 字段/顺序及类型沿既有 `CompressedAttentionParams`：`wq_a, q_norm_weight_bf16, wq_b, wkv, kv_norm_weight_bf16, indexer, wo_a, wo_b, sink_bits`，不另造 Python projection/output_projection 嵌套类型；只是材料布局复用，不调用 ratio-2 组合入口。selection 复用 [CANDIDATE_INDEXER §3](CANDIDATE_INDEXER.md#3-python-参照与最小观测) 的冻结正式结果，输出载荷均为不可变原始位 tuple。[CPU]

```text
ratio1_attention(input_bf16, position, history, params) -> Ratio1AttentionOutput
trace_ratio1_attention(...) -> Ratio1AttentionTrace
```

普通/trace 共核心；trace 仅含 output 与同次实际 `qr_bf16`（R 个 BF16）、`rotated_q_bf16`（A*L）、`candidates_bf16`（(n+M)*L）、`indices`（S_w+M 个 int32）、`attention_bf16` 和 `inverse_bf16`（各 A*L）。selected/pool 已属正式结果，不在 trace 重复；不聚合旧投影、量化、检索打分/块分数或稀疏归约内部 trace，不重算。[CPU]

类型、位置、形状先检，全部外部材料取得不可变快照并完整校验后才求值；一维精确长度、非 bool 整数、错误类别、输入不变及自定义序列/并发主动修改的排除沿 [COMPRESSED_ATTENTION §3](COMPRESSED_ATTENTION.md#3-python-参照与最小观测)。不以占位中间值求值代替预检。只复用既有标准库整数/精确参照及必要私有校验/映射构件，不初始化 Torch/TileLang/CUDA、不依赖权重或网络、不修改旧参照。私有小尺寸共核心保留 ratio=1、模型选择/块规格、量化分组、固定 RoPE 与组件约束交集；Python 环境保证取实际复用组件交集，不外推 C++ 完整 MXCSR。[CPU]

## 4. C++ 接口、工作区与统一交付

归 `df_attn`，公共头 `include/df/attn/ratio1_attention.h`，命名空间 `df::attn`；构建及 core sanitizer scope 沿 BUILD。BF16/FP32/字节/槽号分别为 uint16_t/uint32_t/uint8_t/int32_t 原始位，描述符按值快照，载荷为调用方拥有、全调用期稳定的 span。选择/池复用既有只读类型，不依赖 runtime 状态。[CPU]

```cpp
struct Ratio1AttentionHistory {
  std::span<const std::uint16_t> swa_bf16;
  std::span<const std::uint8_t> main_packed, main_scales;
  FullIndexerHistory index;
};
struct Ratio1AttentionParams {
  df::core::AttentionProjectionParams projection;
  FullIndexerParams indexer;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};
struct Ratio1AttentionBuffers {
  std::span<std::uint16_t> hidden_bf16, current_kv_bf16;
  std::span<std::int32_t> selected, candidate_blocks;
};
struct Ratio1AttentionResult {
  std::span<const std::uint16_t> hidden_bf16, current_kv_bf16;
  CandidateIndexerOutput selection;
};
Ratio1AttentionResult ratio1_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    Ratio1AttentionHistory history, Ratio1AttentionParams params,
    Ratio1AttentionWorkspace work, Ratio1AttentionBuffers out);
```

只读长度精确取 §1；out 四字段容量至少 D/L/M/P，只写有效前缀，结果精确借用 out 的只读有效前缀，不指向工作区、观测或尾部；pool.position=p、visible_rows=N。`Ratio1AttentionWorkspace` 为独立类型，字段及容量按 [COMPRESSED_ATTENTION §4](COMPRESSED_ATTENTION.md#4-c-接口容量与整体交付) 的工作区表逐项复用，只作以下替换：[CPU]

| 差异 | 定义 |
| --- | --- |
| `indexer` | 换成 `CandidateIndexerWorkspace`，容量沿 CANDIDATE_INDEXER §4，N/M/B/P 取本页 |
| `candidate_blocks` | 新增 int32 span，容量至少 P，暂存同次正式检索的块 ID |
| 其他同名字段 | 类型/容量不变；selected 至少 M，候选源至少 (n+M)*L，indices/attention 按 S_w+M；上下游只传有效前缀 |

嵌套 indexer 的 candidate_blocks 与新增同名暂存是不同角色：前者沿旧检索工作区规则，后者接收检索正式返回的块 ID，与 selected 一起留到本入口最终提交。检索返回描述符只借用这两份暂存，不把旧 trace、内部打分或工作区隐藏字段当正式输入。其他普通/trace 投影及消费可复用既有必要私有共核心、联合预检/范围枚举；不调用 ratio-2 组合再丢弃结果，不复制数值算法。[CPU]

联合预检、存储角色分离、尾部保护、异常类别、资源及环境规则完整沿上述 COMPRESSED_ATTENTION §4，应用于本页全部只读材料、嵌套工作区、out 和观测。元数据/容量/溢出/全部存储关系检查先于内容读取，完整外部内容通过前不求值或写调用方存储；尚未生成的 qr/Q/KV 只预检存储，不以占位求值替代。全部有效工作区写前缀相互分离，并与只读材料及完整正式输出/观测范围分离；正式输出/观测完整范围两两分离，其有效写前缀与只读材料分离。不按阶段复用写区或原地改历史。[CPU]

所有可失败操作（包括晚执行的逆旋转和输出投影）结束后，才统一复制 hidden/current_kv/selected/块 ID 及观测并返回描述符；不提前向 out 发布选择或池。首次正式写入后不检查、分配、求值或调用可失败组件，不以第二遍重算省暂存，不承诺并发观察下的事务原子性。外部拒绝全部调用方存储不变；运行失败仅有效工作区可变，全部只读材料及完整 out/观测范围不变。私有 `detail::trace_ratio1_attention` 与普通入口共核心，额外按值接收 §3 同名可写 span，仅成功后复制。[CPU]

成功路径无动态分配、递归或随 N 增长的自动存储，异常对象运行库分配除外；不创建完整历史 BF16 副本。紧凑候选存储有界不代表总工作区或检索成本与 N 无关。普通/trace 的成功、外部拒绝、运行失败及认证耗尽须独立验证完整 MXCSR 保持，结果不依赖舍入/FTZ/DAZ，硬件异常须屏蔽；只允许私有测试入口缩减原有预算，不改变旧预算。[CPU]

## 5. layer.20 真实绑定与知识路由

`tools/ckpt_ratio1_attention.py` 与测试专用 `df_ratio1_attention_ckpt_exec` 固定同一 checkpoint 快照，按实际名字、MODEL 的形状/dtype、字节长度及有界读取区间核验以下材料：[官方][CPU]

- 主注意力：`layers.20.attn.{wq_a,wq_b,wkv,wo_a,wo_b}.{weight,scale}`、`layers.20.attn.{q_norm,kv_norm}.weight`、`layers.20.attn.attn_sink`。wo_a 存储 FP8、运行时 BF16 的一次转换及完整载荷独立核验只沿 [ATTENTION_PROJECTION §9](ATTENTION_PROJECTION.md#9-输出投影真实权重转换与验证路由)，不把源字节当 BF16。
- 检索：`layers.20.attn.indexer.wq_b.{weight,scale}` 与 `layers.20.attn.indexer.weights_proj.weight`，角色与存储沿 [CANDIDATE_INDEXER §5](CANDIDATE_INDEXER.md#5-layer20-真实绑定与知识路由)。
- 测试侧上游：`layers.20.attn.compressor.{wkv,norm}.weight`、`layers.20.attn.indexer.{wk,k_norm}.weight`，四份 BF16 绑定只沿 [RATIO1_KV §5](RATIO1_KV.md#5-layer20-真实绑定与知识路由)。不读取不存在的 wgate、不将 compressor.wkv 拓宽为 FP32，不重复绑定已列的 wq_a/q_norm。只读取所需张量及其 shard，不要求无关 shard 存在或全量扫描。

可复现人工有限 BF16 输入从空局部/双路历史、位置零开始；每步实际调用 ratio1_kv，把正式返回的两路行按 position 追加至调用方历史，同一步 x 及已含当前行的完整前缀进入新主体，qr/检索必须由主体实际计算。成功后只用正式 current_kv 推进下步局部窗口，保存本次正式 selection/池；不将上步 hidden 当作下步 x，不运行 Reindex/Reuse，不新增生产状态 API。失败报告失败，不替换行、输入或算法续跑；不以 trace/工作区/手造行或池替代正式产物，不拼接旧报告。[CPU]

一次新组合参照供普通/trace 与多执行器复用，比较位置/双路正式编码、两路历史身份、四类正式产物及 §3 接缝；有限值和 Inf 按位，只有最终 hidden 的 NaN 沿既有 COMPUTE 分类规则。代表真实历史证明实际接线，不代替大历史截断的合成验证；人工输入与真实权重组合不称真实模型激活、完整层轨迹或质量证明。[CPU]

报告的原始/转换载荷、张量区间、输入及逐步结果、源码/模块/执行器和二进制身份、原始退出/stdout/stderr、源码隔离与身份门禁沿 [COMPRESSED_ATTENTION §5](COMPRESSED_ATTENTION.md#5-layer2-真实绑定与知识路由)，改为本页实际绑定及依赖闭包，并纳入双路历史和正式 selection/池身份。正式证据须完整模型形状、formal_clean、dirty=false、运行窗口身份稳定；缺材料、短读、转换、绑定/协议/执行器或身份故障非零退出、不 skip，合成形状不冒充 formal。[CPU]

验收方法、错误检出、增量成本和人工关口只归 P0058，理由只归 D0050。旧组件正文保留原位，实际交付后才向 [MODEL §4](MODEL.md#4-精确性链条) 与 [BUILD §7](BUILD.md#7-测试清单) 登记覆盖/入口；本页不承担跨步缓存、共享历史所有权、下游消费者或完整层责任。[CPU]
