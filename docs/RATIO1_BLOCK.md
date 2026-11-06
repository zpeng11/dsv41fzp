# RATIO1_BLOCK — 单序列 ratio-1 Full 完整 Block 差异契约

本页是 [P0065](../plan/p0065-ratio1-block-closure.md) 的唯一新增组合契约，取舍见 [D0057](../plan/decisions/d0057-ratio1-block-composition.md)，审议与实施状态只归 P/D/STATUS。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:976–994` 的双半层接线；**[CPU]** 指本项目组合、存储与失败边界。模型常量、层差异和 dtype 只引用 [MODEL §1、§2](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述容量关系是规格，不是性能测量。

## 1. 继承边界与正式结果

公开入口固定完整模型形状、单序列单 token、ratio-1 Full，不接收层号或 shape 配置。H/D 沿 [MHC §1](MHC.md#1-接口与输入)，L 及本步 M/P 沿 [RATIO1_ATTENTION_RUNTIME §1、§4.1](RATIO1_ATTENTION_RUNTIME.md)，FFN 维度和完整专家表沿 MODEL 与 [FFN §1、§4](FFN.md)。[CPU]

| 材料或结果 | 本入口差异 |
| --- | --- |
| 残差、显式 incoming_pre、position、state、Attention 参数 | 完整沿 [RATIO1_ATTENTION_SUBLAYER §1](RATIO1_ATTENTION_SUBLAYER.md#1-继承边界与正式结果)，state 仍为 Ratio1AttentionRuntimeState |
| FFN 参数 | 同层的 FFN §1、§4 参数组；隐藏维度、残差副本及专家形状须与完整模型一致。image_token/可选 bias_vl 只透传，保留提供但未选择材料也须验证的规则 |
| 正式结果 | 更新后的同一 state、FFN 最终残差 H*D BF16、FFN next_pre H 个 FP32，以及 Attention 同次 current KV 和 CandidateIndexerOutput |

当前 KV、选择/池和源历史的借用期限、下游消费与失败边界沿 RATIO1_ATTENTION_SUBLAYER §1；本入口只把发布时点延后到整块成功，不接入下游或取得其所有权。层身份由 §5 真实绑定负责，不从相同形状推断同层。[CPU]

## 2. 同次接线与提交边界

```text
attention = ratio1_attention_sublayer_uncommitted(residual, incoming_pre,
                                                 position, state, params.attention)
ffn       = ffn_sublayer(attention.residual, attention.next_pre, params.ffn)
commit(attention.next_state, ffn.residual, ffn.next_pre,
       attention.current_kv, attention.selection)
```

uncommitted/commit 是逻辑阶段，不是新增公共 API。Attention→FFN 的残差/pre 接线、正式 BF16/FP32 落点及相邻有限域完整沿 [SWA_BLOCK §2](SWA_BLOCK.md#2-接线与数值域)，只将无状态 SWA 半层换成本页的有状态 ratio-1 Full 半层；两个子层内部数值、异常与认证预算仍各归 [RATIO1_ATTENTION_SUBLAYER §2](RATIO1_ATTENTION_SUBLAYER.md#2-同次接线数值域与提交) / [FFN §2](FFN.md#2-接线与数值域)。Block next_pre 来自 FFN，不返回 Attention pre 作为最终 pre。[官方][CPU]

所有可失败检查和求值结束前，不写正式状态、结果或观测。Attention 残差只是 Block 工作区中间量；其合法 Inf 进入 FFN 时按后继有限域失败，不收窄旧子层输出域。最终残差保留 FFN 的合法 Inf 域、无成功 NaN，不额外做末端全有限筛选。[CPU]

C++ 复用 FFN 最后 hc_post 的成功后写出保证（FFN §4），先完成最终残差写出，随后只执行已预检且不会失败的状态追加/窗口移动、KV/选择/观测复制及定长返回。不得先调用会提交状态的公共 Attention 子层再执行 FFN，不复制完整历史、提前提交后撤销或二次重算。此为返回/抛出边界的整体交付，不是并发或崩溃原子性，也不建立跨调用/跨层事务。[CPU]

## 3. Python 参照与最小观测

拟新增 `ref/ratio1_block.py`，冻结参数记录 `Ratio1BlockParams(attention, ffn)` 分别复用 Ratio1AttentionSublayerParams 与 [SWA_BLOCK §3](SWA_BLOCK.md#3-python-参照与观测) 的既有 SwaBlockFfnParams；后者只承载 FFN 材料，不限制本入口为 SWA。state 复用旧类型，不新增状态或第二套算术。[CPU]

```text
ratio1_block_step(residual_bf16, incoming_pre_bits, position, state, params)
    -> Ratio1BlockOutput
trace_ratio1_block_step(...) -> Ratio1BlockTrace
```

不可变 Output 含 `state`、`residual_bf16`、`next_pre_bits`、`current_kv_bf16`、`selection`，编码及旧字段类型沿 Attention 子层；residual/pre 改为 §1 的 FFN 最终结果。Trace 仅含 output、`attention_residual_bf16`（H*D BF16）与 `attention_pre_bits`（H FP32），即同次实际交给 FFN 的两个接缝；不聚合子层内部 trace、不重算观测、不把观测当生产协议。[CPU]

普通/trace 共核心，实际调用两个已审普通子层。先核对两个参数组的全部外部元数据与跨组件形状，再取得全部外部材料的不可变快照并完整校验，最后才求值；包含晚执行 FFN、未选专家/偏置及有效旧历史。生成的残差/pre 只提前检查元数据，内容生成后按后继域检查，不用占位数值调用组件代替预检。Python 下一不可变 state 保持局部，FFN 失败即不返回。[CPU]

序列编码、精确长度、非 bool 整数、异常分类、输入不变、环境保证及自定义序列/并发主动修改排除，取 RATIO1_ATTENTION_SUBLAYER §3 与 FFN §3 的交集；可复用旧私有元数据/快照检查，缺少组合差异时只补新模块，不修改旧 oracle。私有小尺寸共核心保留两子层约束交集，不扩大公开形状域。[CPU]

## 4. C++ 接口与整体交付

拟新增 `include/df/block/ratio1_block.h`，归 `df_block` / `df::block`；依赖方向、构建与既有 core sanitizer scope 沿 [SWA_BLOCK §4](SWA_BLOCK.md#4-c-生产接口与存储)，不使 core/attn 反向依赖 block。[CPU]

```cpp
struct Ratio1BlockParams {
  df::attn::Ratio1AttentionSublayerParams attention;
  df::core::FfnParams ffn;
};
struct Ratio1BlockWorkspace {
  df::attn::Ratio1AttentionSublayerWorkspace attention;
  df::core::FfnWorkspace ffn;
  std::span<std::uint16_t> attention_residual_bf16;
};
struct Ratio1BlockBuffers {
  std::span<std::uint16_t> residual_bf16, current_kv_bf16;
  std::span<std::int32_t> selected, candidate_blocks;
};
struct Ratio1BlockResult {
  std::array<std::uint32_t, df::core::kMhcCopies> next_pre_bits;
  std::span<const std::uint16_t> current_kv_bf16;
  df::attn::CandidateIndexerOutput selection;
};
Ratio1BlockResult ratio1_block_step(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre, std::uint32_t position,
    df::attn::Ratio1AttentionRuntimeState& state, Ratio1BlockParams params,
    Ratio1BlockWorkspace work, Ratio1BlockBuffers out);
```

### 4.1 容量与末端交付

嵌套工作区/state 容量分别沿 RATIO1_ATTENTION_SUBLAYER §4.1 / FFN §4；唯一新增变长暂存 `attention_residual_bf16` 至少 H*D，Attention pre 使用有界定长私有存储。Attention 新行、hidden、current KV、selected/候选池继续使用既有 runtime new_rows/staged，不新增 KV/选择暂存或最终残差副本。两个半层及新增暂存的有效写前缀彼此分离，不按阶段生命周期复用；只向子层传精确有效前缀。[CPU]

out 四字段分别至少 H*D、L、M、P，next_pre 按值返回；多余输出容量不写，返回描述符只借 out 精确有效前缀，不借工作区。复用必要私有子层未提交求值、联合预检/范围枚举及 runtime 提交/发布接缝，公共旧入口保持原行为；FFN 成功后尾段按 §2 交付，不再调用任何可能失败的组件。[CPU]

### 4.2 联合预检、失败与环境

先快照 state 和全部非拥有描述符，借用载荷全调用期稳定；完整核对两个参数组、位置/旧前缀、容量、计数/字节/地址溢出及存储关系，再校验全部外部内容。全部外部预检通过前不求值或写调用方存储；特别是 FFN 参数不能推迟到 Attention 完成后首次检查。未来残差/pre 和各组件生成值只预检元数据/存储，生成后按 §2 检查。[CPU]

存储保护沿 RATIO1_ATTENTION_SUBLAYER §4.2，联合范围扩至全部 FFN 参数（含专家描述符表）、FFN 工作区及新增残差暂存：state 对象/全部载荷完整范围、正式输出/观测完整范围两两分离，并与全部外部只读材料分离；全部有效工作区写前缀两两分离，且与上述完整保护范围和全部外部只读材料分离。只读材料可共享，精确相邻合法；state 有效历史仅允许本次先读、成功后按旧规则追加/滚动，无效工作区尾部不扩成保护范围。[CPU]

异常分类、外部拒绝全存储不变、运行失败仅有效工作区可变、原状态/同输入重试及 state 尾部规则沿 RATIO1_ATTENTION_RUNTIME §4.3；保护扩至本页全部正式结果/观测，不返回部分 next_pre。私有 `detail::trace_ratio1_block_step` 与普通入口共核心，额外按值接收 §3 两个观测 span（至少 H*D/H），只在整块成功后复制有效前缀。资源与完整 MXCSR 保证取 Attention 子层 §4.2 与 FFN §4.2 的交集，在 Block 自身边界独立验证；原认证预算不变、不新增整块预算参数，不作常量总内存或性能论断。[CPU]

## 5. layer.20 联合绑定与知识路由

拟新增 `tools/ckpt_ratio1_block.py` 与测试专用 `df_ratio1_block_ckpt_exec`。同快照 Attention 绑定完整沿 [RATIO1_ATTENTION_SUBLAYER §5](RATIO1_ATTENTION_SUBLAYER.md#5-layer20-绑定与知识路由)；FFN 沿 [SWA_BLOCK §5](SWA_BLOCK.md#5-固定层绑定与验证路由) 的 hc/norm、Gate/bias、完整专家表与 shared 三矩阵模式，仅将 FFN 命名空间替换为 `layers.20`。全部名字、实际存储 dtype/shape、字节长度、分片来源与有界读取/映射须核对，不能只改显示层号却沿用 layer.0 载荷；沿旧规则校验提供但未选择的 bias_vl，真实组合采用文本路径。不新增生产加载器或 pack，不重复权重清单。[CPU]

同一组记录的人工残差/显式非默认 pre 实际贯穿两个半层，FFN 路由与结果来自本次 Attention 输出。续步材料和状态更新责任沿 Attention 子层 §5，只续上一正式 state，不把前步残差当作下一 token 输入。一次新 Block 参照供普通/trace 与多执行器复用，比较完整有效 state、§1 全部正式结果及 §3 两个接缝；有限值、零符号及合法最终 Inf 按位，无成功 NaN 例外，不拼旧半层报告。[CPU]

协议、报告及身份/故障门禁沿上述两个绑定入口的规则，覆盖联合载荷、共享输入与实际参照/工具/执行器依赖闭包；缺材料、短读、转换/绑定/协议/执行器或身份故障非零退出、不 skip。验收步数、配置、增量成本与人工关口只归 P0065，理由只归 D0057；实际交付后覆盖/限制归 [MODEL §4](MODEL.md#4-精确性链条)，复现入口归 [BUILD §7](BUILD.md#7-测试清单)，不提前登记已实现能力。[CPU]
