# REUSE_COMPRESSED_ATTENTION — 显式共享结果上的单 token Reuse 注意力契约

本页是 [P0054](../plan/p0054-reuse-compressed-attention-closure.md) 的唯一新增消费契约；取舍与审议状态见 [D0046](../plan/decisions/d0046-reuse-compressed-attention-handoff.md)，实施与验收状态归 P/STATUS，契约存在不表示入口已交付。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:653–661,700–789` 的共享与本层计算；**[CPU]** 为本项目显式交接、接口和失败选择，不推定官方 GPU 逐位等价。模型常量、形状及 dtype 唯一引用 [MODEL](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述尺寸为规格，不是性能测量。

## 1. 材料、来源与正式结果

D、R、A、L、W、K、C 以及 p、h、n、N、M 沿 [COMPRESSED_ATTENTION §1](COMPRESSED_ATTENTION.md#1-输入历史与正式结果)。公开入口固定完整模型形状、ratio=2、单 token Reuse，不收层号、任意 shape/profile、外部 Q、索引 K、Indexer 或 Compressor 参数。[CPU]

| 材料或结果 | 布局与语义 |
| --- | --- |
| `input_bf16` | D 个有限 BF16 原始位，本层已完成 attn_norm 的输入 |
| `history.swa_bf16` | 精确 h*L 个有限 BF16，本层在位置 `p-h..p-1` 的正式局部行，最老在前 |
| `history.main_packed`、`main_scales` | 精确 N*L/2、N*L/16 字节，源层已提交的完整主压缩行前缀，格式沿 COMPRESSED_ATTENTION §1 |
| `selection` | [COMPRESSED_ATTENTION_RUNTIME §6](COMPRESSED_ATTENTION_RUNTIME.md#6-full-正式选择发布) 的只读正式选择描述符 |
| `params` | 本层前投影、输出投影和 sink；类型与域沿 COMPRESSED_ATTENTION §1，去掉 indexer |
| `hidden_bf16`、`current_kv_bf16` | D、L 个 BF16；沿 COMPRESSED_ATTENTION §1 定义，但属于本 Reuse 层 |

selection 的字段定义、裸槽格式及发布规则只归生产者契约。消费前要求 `selection.position==p`、`selection.visible_rows==N`，selected 精确 M 项、严格升序且每项在 `[0,N)`；N=0 时为空。主历史必须为相同 source、同一 token 可见前缀，奇位置已含当步完成组、偶位置不含 pending，不用未来占位行或候选子集替代。这里检查可表达的元数据、编码及槽关系，不验证槽是否真的由某次 Full 选出，也不能检出元数据一致但载荷被调换的伪造来源。[CPU]

本层 SWA 由本层参数、各自位置的 YaRN 和正式量化回写产生，不能借用源层局部窗口。调用方负责共享主行与选择的同源性、同位置及全调用期稳定，并从源层 state 只取已提交的精确有效前缀；不传容量尾部。下一次源层推进或复用选择缓冲前，应完成当前全部消费者，或由调用方保留稳定材料；描述符不持有所有权、指纹、锁或租约。[官方][CPU]

本入口不改共享材料、不推进源层状态，也不持有本层窗口。成功后调用方仅将本层 current KV 追加至本层历史并保留最近 W-1 行。两项结果共同成功交付；Reuse 失败不撤销先前成功的 Full，原共享材料保持稳定时可以修正原因后重试，不承诺跨调用事务。[CPU]

## 2. 数值接线与失败域

完整外部预检后执行以下同次链；不运行 Compressor、索引 K 投影、Indexer Q/打分/选择，也不要求这些未使用材料。[官方][CPU]

```text
projected_q, projected_kv = attention_projection(input, params.projection)
rotated_q, rotated_kv = rope_qkv(p, yarn, projected_q, projected_kv)
current_kv = dequantize_swa(act_quant(rotated_kv), output=bf16)
candidates, indices = 既有紧凑映射(history.swa, current_kv,
                                  history.main, selection.selected)
attention = sparse_attention(rotated_q, candidates, n+M, indices, params.sink)
inverse = rope_attention_inverse(p, yarn, attention)
hidden = attention_output_projection(inverse, params.output_projection)
```

- 投影、正逆旋转及当前局部 KV 的算法与落点只引用 [COMPRESSED_ATTENTION §2.1](COMPRESSED_ATTENTION.md#21-同源投影与旋转) 及其上级契约；不计算供 Indexer 使用的额外正式 qr，不改变投影核心中的正常 qr 阶段。[CPU]
- 主行解码、紧凑源、源行偏移、局部前置无效槽、压缩槽顺序及块补位完整沿 [COMPRESSED_ATTENTION §2.2](COMPRESSED_ATTENTION.md#22-主-kv-解码紧凑行与槽顺序)，唯一差异是 selected 来自外部正式交接。不得把原裸槽直接交给稀疏核、叠加源层窗口偏移、重排或去重；只解码选中主行，不复制或解码完整历史。[CPU]
- 外部完整校验沿 [COMPRESSED_ATTENTION §2.3](COMPRESSED_ATTENTION.md#23-外部域与运行失败)，去掉索引 K 及 Indexer 参数；仍校验全部主历史编码/scale、本层窗口及全部前后权重和 sink。N=0 只没有压缩候选，本层注意力照常执行。[CPU]
- 所有复用组件的有限域、认证预算与逐阶段失败规则保持原文；中间生成的非有限拒绝为运行失败，不追溯为外部拒绝，不改算法、饱和或扩大预算。hidden 保留既有合法 Inf/NaN 域；成功 current KV 必有限。[CPU]

## 3. Python 参照与最小观测

`ref/reuse_compressed_attention.py` 定义冻结的 `ReuseCompressedAttentionHistory(swa_bf16, main_packed, main_scales)`、`ReuseCompressedAttentionParams` 和 `ReuseCompressedAttentionOutput(hidden_bf16, current_kv_bf16)`。Python Params 字段与顺序为 `wq_a, q_norm_weight_bf16, wq_b, wkv, kv_norm_weight_bf16, wo_a, wo_b, sink_bits`：直接沿用既有 `CompressedAttentionParams` 的同名字段类型，唯独删除 indexer；四个 FP8 矩阵用既有 `FP8Matrix`，wo_a 用既有 `Bf16GroupedMatrix`，norm/sink 用一维原始位序列，不新增 projection/output_projection 嵌套描述符。selection 类型见生产者契约，正式输出为不可变原始位 tuple。[CPU]

```text
reuse_compressed_attention(input_bf16, position, history, selection, params)
    -> ReuseCompressedAttentionOutput
trace_reuse_compressed_attention(...) -> ReuseCompressedAttentionTrace
```

普通/trace 共核心；trace 仅含 output 与同次实际 `rotated_q_bf16`（A*L 个 BF16）、`candidates_bf16`（(n+M)*L 个 BF16）、`indices`（S 个 int32）、`attention_bf16` 和 `inverse_bf16`（各 A*L 个 BF16）。S 沿既有候选映射。selected 是外部正式材料，不重复存入 trace；不聚合旧组件内部观测或重算。[CPU]

类型/元数据先检，全部外部材料取得不可变快照并完整校验后才求值；包含 selection、全部主行和晚执行权重，不用占位中间值求值代替预检。一维、精确长度、非 bool 整数、错误类别、输入不变及自定义序列/并发主动修改的排除沿 [COMPRESSED_ATTENTION §3](COMPRESSED_ATTENTION.md#3-python-参照与最小观测)。仅复用既有标准库精确参照；私有小尺寸共核心保持既有 ratio、量化分组、旋转维度与组件约束交集。Python 环境保证取实际复用参照交集，不外推 C++ 完整 MXCSR 保证。[CPU]

## 4. C++ 接口、工作区与交付

公共头 `include/df/attn/reuse_compressed_attention.h`，命名空间 `df::attn`，归 df_attn；依赖及 core sanitizer scope 沿 BUILD。selection 的只读小头见生产者契约，不为引用其类型而要求 Reuse 使用 runtime 状态或 Indexer 工作区。[CPU]

```cpp
struct ReuseCompressedAttentionHistory {
  std::span<const std::uint16_t> swa_bf16;
  std::span<const std::uint8_t> main_packed, main_scales;
};
struct ReuseCompressedAttentionParams {
  df::core::AttentionProjectionParams projection;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};
struct ReuseCompressedAttentionWorkspace {
  df::core::AttentionProjectionWorkspace projection;
  std::span<std::uint16_t> projected_q_bf16, projected_kv_bf16;
  df::core::RopeWorkspace forward_rope, inverse_rope;
  std::span<std::uint16_t> rotated_q_bf16, rotated_kv_bf16;
  std::span<std::uint8_t> kv_codes, kv_scales;
  std::span<std::uint16_t> current_kv_bf16, candidates_bf16;
  std::span<std::int32_t> indices;
  SparseAttentionWorkspace attention;
  std::span<std::uint16_t> attention_bf16, inverse_bf16;
  df::core::AttentionOutputProjectionWorkspace output_projection;
  std::span<std::uint16_t> hidden_bf16;
};
void reuse_compressed_attention(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    ReuseCompressedAttentionHistory history,
    CompressedAttentionSelection selection, ReuseCompressedAttentionParams params,
    ReuseCompressedAttentionWorkspace work,
    std::span<std::uint16_t> hidden_out,
    std::span<std::uint16_t> current_kv_out);
```

描述符按值快照，借用载荷全调用期有效稳定。只读长度按 §1 精确匹配；hidden_out/current_kv_out 至少 D/L。workspace 与 [COMPRESSED_ATTENTION §4](COMPRESSED_ATTENTION.md#4-c-接口容量与整体交付) 同名字段逐项采用相同类型和有效容量，唯独没有额外 qr、indexer 或 selected 暂存；嵌套投影本身仍有正常 qr 工作区。下游只传有效前缀，不按阶段复用不同角色写区。[CPU]

联合预检、角色存储分离、尾部保护、提交、异常类别、资源和环境规则完整沿上述 §4：全部外部元数据与载荷通过前不写调用方存储或求值；selection.selected 是外部只读材料，不是可写工作区。有效写区与它分离，正式结果不能覆盖它或共享主历史。运行阶段只写工作区，所有可失败操作完成后才统一提交两项结果/观测；外部拒绝全部调用方存储不变，运行失败仅有效工作区可变，不另放宽任何角色重叠。[CPU]

允许提取 Full/Reuse 的必要私有投影后消费核心、预检及范围枚举；不要求 Reuse 构造虚假 indexer 材料，不把其实现成调用 Full 后丢弃检索结果。私有 `detail::trace_reuse_compressed_attention` 与普通入口共核心，额外按值接收 §3 同名可写 span，仅成功后复制。普通/trace 的成功、外部拒绝、运行失败及认证耗尽须独立验证完整 MXCSR 不变；仅测试私有入口允许缩减既有预算，成功路径无动态分配、递归或随 N 增长的自动存储/历史副本，异常对象运行库分配除外。不作性能或常量总内存论断。[CPU]

## 5. layer.2→layer.3 真实绑定与知识路由

`tools/ckpt_reuse_compressed_attention.py` 与测试专用 `df_reuse_compressed_attention_ckpt_exec` 固定同一 checkpoint 快照。源层 layer.2 所需张量、读取/转换身份沿 [COMPRESSED_ATTENTION_RUNTIME §5](COMPRESSED_ATTENTION_RUNTIME.md#5-layer2-绑定与知识路由)；消费者只增加 `layers.3.attn.{wq_a,wq_b,wkv,wo_a,wo_b}.{weight,scale}`、`layers.3.attn.{q_norm,kv_norm}.weight` 和 `layers.3.attn.attn_sink`，不读取不存在的 layer.3 Compressor/Indexer。wo_a 转换及完整载荷独立核验沿 [ATTENTION_PROJECTION §9](ATTENTION_PROJECTION.md#9-输出投影真实权重转换与验证路由)。[官方][CPU]

从空源层状态及空 Reuse 局部历史开始，使用两条明确区分的受控有限 BF16 输入序列；它们不是完整 Block 的层间激活。每步先运行 Full 新正式发布入口，随即把更新后的精确主行前缀和发布结果送入本项 Reuse；各层下一步只接各自正式状态/局部 KV。工具不得重新选择、手造源索引、读取旧 trace 或从 Full hidden 冒充生成 layer.3 合法输入；Reuse 失败报告失败，不改源材料重跑成成功，不建立生产跨层调度器。[CPU]

一次新组合参照供普通/trace 和多执行器复用，比较逐步源层有效状态/两项输出、正式发布字段、消费者两项输出及 §3 最小接缝。有限值与 Inf 按位，最终 hidden 的 NaN 沿既有分类；快照/实际张量区间、原始与转换载荷、两层输入及初始状态、源码/模块/执行器和退出/stdout/stderr 身份、formal_clean/dirty 门禁沿 COMPRESSED_ATTENTION §5，并纳入共享发布材料及逐步交接身份。材料缺失、短读、绑定/协议/执行器故障非零退出、不 skip；不拼接旧报告，不新增生产加载器/pack，不称真实模型激活、完整模型轨迹或质量证明。[CPU]

验收方法、错误检出、增量成本及人工关口只归 P0054，理由只归 D0046。实际交付后才向 [MODEL §4](MODEL.md#4-精确性链条) 和 [BUILD §7](BUILD.md#7-测试清单) 登记覆盖与入口；本页不复制 Full 发布正文或旧组件数值规则，不承担 Reindex/候选池、会话、完整层或通用跨层调度责任。[CPU]
