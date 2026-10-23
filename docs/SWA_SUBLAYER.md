# SWA_SUBLAYER — 显式窗口快照上的单 token 纯 SWA Attention 子层契约

本页是 [P0043](../plan/p0043-swa-attention-sublayer-closure.md) 的唯一新增组合契约，接口取舍及审议状态见 [D0035](../plan/decisions/d0035-swa-sublayer-composition.md)，实施与验收状态只见 P/STATUS。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:981–986` 的注意力半层接线；**[组合]** 为本项目 CPU 组合约束，**[生产]** 为 C++ 存储与环境约束。模型常量及存储格式只引用 [MODEL §1、§2.1、§2.8](MODEL.md#1-概览)，支持环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述尺寸为接口规格，不是性能测量。既有算术、舍入与窗口规则分别由 [MHC](MHC.md)、[SWA_ATTENTION](SWA_ATTENTION.md) 定义，不在本页重述，也不由组合推定官方 GPU 等价。

## 1. 输入与结果

H、D、L 分别取 MODEL 的主干残差副本数、隐藏维度及 head_dim。公开入口固定单 token、单进程、完整模型形状的纯 SWA 注意力子层，不接收层号、维度配置、压缩分支或缓存管理器。[组合]

| 材料 | 布局与语义 |
| --- | --- |
| `residual_bf16` | H*D 个有限 BF16 原始位，按 `[H,D]` 行连续展开，整个调用中保持稳定 |
| `incoming_pre_bits` | H 个有限 FP32 原始位，为上一个子层提供的系数 |
| `hc_params` | [MHC §1](MHC.md#1-接口与输入) 的 HcParams，dim 必须等于 D |
| `norm_weight_bf16` | D 个有限 BF16，为本层 attn_norm 权重，不是投影内部的 q_norm/kv_norm |
| `position`、`history_bf16` | 完整继承 [SWA_ATTENTION §1～§2](SWA_ATTENTION.md#1-输入与结果) 的位置、精确历史长度、时间序及候选映射 |
| SWA 参数 | 完整复用 SWA_ATTENTION 的前后投影、内部 norm 和 sink 参数 |
| `output_bf16` | H*D 个 BF16，完成本次 mHC 残差回写的新残差 |
| `next_pre_bits` | H 个 FP32，本次 hc_mixes 产生、供下一子层消费的 pre |
| `current_kv_bf16` | L 个 BF16，本次 SWA 实际消费的已旋转、量化回写后的当前行 |

incoming_pre 只要求形状与有限编码，不强制 one-hot、正值或归一化，也不裁剪或重算。首层由调用方按 [MHC §4](MHC.md#4-single-pass-接线与观测) 提供初始 pre；后继调用消费上一子层结果，本入口不按层号推导默认值。[官方][组合]

历史来源仍是调用方语义前提：它应来自同层、同参数和对应位置的 SWA 回写逻辑行，本入口不证明来源或重算历史。三个正式结果共同成功交付；本次 current_kv 的值不受最后 mHC 残差回写改变，但其交付必须等待整个子层成功。成功后由调用方按 SWA_ATTENTION 管理下一步历史，本入口不修改历史或持有跨调用状态。[组合]

## 2. 接线与数值域

所有阶段消费同次实际结果：[官方][组合]

```text
next_pre, post, comb = hc_mixes(residual, hc_params)
collapsed           = hc_pre(residual, incoming_pre)
normalized          = rms_norm(collapsed, norm_weight)
hidden, current_kv  = swa_attention(normalized, position, history, swa_params)
output              = hc_post(hidden, residual, post, comb)
return output, next_pre, current_kv
```

本次折叠使用 incoming_pre，不回灌本次 next_pre；post 使用原始输入残差和本次 post/comb，不另加残差。collapsed、normalized、hidden 均为上游正式 BF16 结果，不保留高精度旁路；归一化后的输入实际决定本次投影及当前 KV，不能复用旧输入对应的 SWA 结果。[组合]

外部材料完整预检先于求值，中间值在生成并到达下一级时检查其输入域：[组合]

| 接缝 | 子层行为 |
| --- | --- |
| collapsed 进入 RMSNorm | 非有限 BF16 按 MHC 有限输入域拒绝 |
| normalized 进入 SWA | 非有限 BF16 按 SWA 输入域拒绝 |
| SWA 内部 | 完整继承 SWA_ATTENTION §3，不改变旋转、回写、窗口遍历或内部失败域 |
| hidden 进入 hc_post | SWA 可以合法产生的 Inf/NaN 在此按 MHC 有限输入域拒绝 |
| 最终 post 输出 | 继承 MHC 最终 BF16 转换规则，允许 Inf，不额外筛除；不产生成功 NaN |
| 成功 current_kv、next_pre | 沿用各自上游成功域，均须有限 |

组件成功不保证子层成功。中间域拒绝属于组合运行失败，不追溯为调用方参数错误；不钳位、回退或改变旧入口的合法输出域。上游阶段内有限性检查及认证耗尽继续适用，Python/C++ 异常按各自上游规则传播。[组合]

## 3. Python 参照与观测

`ref/swa_sublayer.py` 定义普通/trace 同参数入口，复用现有 HcParams、FP8 与 BF16 分组矩阵描述：[组合]

```text
swa_sublayer(residual_bf16, incoming_pre_bits, position, history_bf16,
             hc_params, norm_weight_bf16,
             wq_a, q_norm_weight_bf16, wq_b, wkv, kv_norm_weight_bf16,
             wo_a, wo_b, sink_bits) -> SwaSublayerOutput
trace_swa_sublayer(...) -> SwaSublayerTrace
```

不可变 `SwaSublayerOutput` 含原始位 tuple `output_bf16`、`next_pre_bits`、`current_kv_bf16`。不可变 `SwaSublayerTrace` 含 `output` 及下表同次边界；正式结果不重复记录：[组合]

| 观测字段 | 编码与长度 |
| --- | --- |
| `post_bits`、`comb_bits` | FP32，H、H*H，布局与源/目标次序沿用 MHC |
| `collapsed_bf16` | BF16，D，实际 hc_pre 结果 |
| `normalized_bf16` | BF16，D，实际 attn_norm 结果 |
| `swa_hidden_bf16` | BF16，D，实际 SWA 输出投影结果，尚未残差回写 |

普通/trace 共核心，只观测子层边界，不调用上游完整 trace 或重建内部轨迹。SWA 当前行生成并参与注意力的既有内部链由 SWA_ATTENTION 继承；子层必须实际消费该入口的结果，不用回调或外部重算替代。[组合]

先核对全部元数据、类型和形状关系，再对外部材料取得不可变快照并完整校验，包含 hc/norm、history、sink 及全部前后投影载荷，之后才求值。序列是一维、长度精确的原始位序列，编码与 position 不接受 bool，不隐式 flatten、广播或转换 dtype。既有私有参数检查可复用，缺少参数专用检查时仅在新模块补必要检查；不为尚未产生的 normalized 构造占位输入或提前求值，不修改旧 oracle。已有公开入口可再次检查快照。[组合]

类型错误为 TypeError，形状、长度、位置、编码及数值域失败为 ValueError，认证耗尽为 ArithmeticError。输入不变；失败不返回部分结果或 trace，包括已经求出的 next_pre/current_kv。不保证并发修改或自定义序列主动修改其他对象时的一致性。[组合]

环境保证取 [MHC §5](MHC.md#5-拒绝环境与认证方法) 与 [SWA_ATTENTION §4](SWA_ATTENTION.md#4-python-参照与观测) 的共同边界：硬件异常须屏蔽；结果不依赖舍入及 FTZ/DAZ，控制位不变、已有 sticky 不清除，允许上游私有 Decimal 新增 sticky；调用方 Decimal context 不被污染，不承诺完整 MXCSR 不变。[组合]

## 4. C++ 生产接口与存储

公共头为 `include/df/attn/swa_sublayer.h`，实现归 `df_attn`，命名空间 `df::attn`，沿用 attn 对 core/quant 的依赖。消费者只依赖公共头和生产库，不引入反向链接。BF16/FP32 分别以 uint16_t/uint32_t 原始位表示：[生产]

```cpp
struct SwaSublayerParams {
  df::core::HcParams hc;
  std::span<const std::uint16_t> norm_weight;
  SwaAttentionParams attention;
};

std::array<std::uint32_t, df::core::kMhcCopies> swa_sublayer(
    std::span<const std::uint16_t> residual,
    std::span<const std::uint32_t> incoming_pre,
    std::uint32_t position, std::span<const std::uint16_t> history,
    SwaSublayerParams params, SwaSublayerWorkspace work,
    std::span<std::uint16_t> out,
    std::span<std::uint16_t> current_kv_out);
```

参数与工作区描述符按值传递、非拥有。只读载荷长度精确；out 至少 H*D 个 BF16，current_kv_out 至少 L 个 BF16，定长按值返回值承载 next_pre，不另设系数输出 span。正式输出允许多余容量且尾部不写。[生产]

### 4.1 工作区与提交位置

`SwaSublayerWorkspace` 的全部变长存储由调用方提供，各字段有效容量如下：[生产]

| 字段 | 类型与有效容量 |
| --- | --- |
| `pre`、`norm`、`post` | df::core 的 HcPreWorkspace、RmsNormWorkspace、HcPostWorkspace；容量沿用 MHC §6.1，维度为 D |
| `attention` | SwaAttentionWorkspace，完整继承 SWA_ATTENTION §5.1，并按本次位置确定窗口容量 |
| `collapsed_bf16`、`normalized_bf16`、`swa_hidden_bf16` | BF16 span，各 D |
| `current_kv_bf16` | BF16 span，L，暂存 SWA 交付的当前行 |

上述写前缀包含全部嵌套工作区，彼此分离，不按阶段生命周期复用。子层的 swa_hidden_bf16/current_kv_bf16 接收 SWA 的两个正式结果，必须与 attention 内部的 hidden_bf16/current_kv_bf16 及其他写区分离；不能将 SWA 内部暂存同时当作其输出。向下游只传有效前缀，不把多余容量扩成下游输出保护范围。[生产]

hc_mixes 结果使用有界私有定长存储。最终直接调用既有 hc_post 写入正式 out，复用其求值及成功后提交保证，不另设最终 BF16 残差副本；其返回后只允许执行已经完整预检、不会失败的 current_kv/观测复制及 next_pre 按值返回。全部可能失败的检查、分配或求值必须位于正式 out 首次写入之前。[生产]

### 4.2 联合预检与失败

按值快照描述符，借用载荷在整个调用期稳定有效，不复制整套权重。先检查全部元数据、固定形状、hc.dim 与 D 的关系、位置/历史关系、容量、计数乘法、字节数、地址范围及存储分离，再完整检查全部外部编码，最后才求值或写入调用方存储。尚未产生的中间值不参与外部参数预检，实际生成后按 §2 检查。允许局部提取必要生产私有预检及下游重复校验，不改变旧公开入口行为。[生产]

有效工作区写前缀两两分离，并与全部外部只读材料及完整正式输出/观测 span 分离。out、current_kv_out 和各观测 span 的完整范围互不重叠，其有效写前缀与全部只读材料分离；只读区可共享、精确相邻合法。工作区未使用尾部不纳入工作区写范围，若另承载其他角色的合法写前缀，可随该角色改变；正式输出/观测的完整范围保护各自尾部。不支持原地改历史、结果覆盖输入或跨阶段别名。[生产]

外部拒绝为 std::invalid_argument，全部调用方存储不变。中间数值域失败及认证/定宽异常按上游传播，仅有效工作区可变；只读材料、两个正式输出及全部观测的完整范围保持不变，next_pre 不返回。全部数值求值和可失败检查结束后，按 §4.1 统一交付新残差、当前 KV、观测和下一 pre；此为异常可见性保证，不承诺并发观察下的事务原子性。[生产]

### 4.3 观测、资源与环境

私有 `df::attn::detail::trace_swa_sublayer` 与普通入口共核心，保留相同正式输出与返回值，另按值接收观测描述符。字段、类型与有效长度逐项对应 §3 表；观测 span 允许多余容量，仅成功后从同次工作区或定长混合结果复制有效前缀。全部观测纳入 §4.2 预检，不重复输出 next_pre/current_kv，不调用 SWA 或 mHC 完整 trace。[生产]

成功数值路径无动态分配，私有自动存储有界，不随 D、历史或上下文位置增长，无递归或变长自动数组；异常对象的运行库分配不在此保证内。普通/观测在外部拒绝、运行失败和成功下均保持完整 MXCSR，结果不依赖舍入及 FTZ/DAZ，硬件异常须屏蔽；这是新子层的独立验收义务，不从组件外推，也不外推给 Python。[生产]

## 5. 固定层绑定与验证路由

固定 layers.0；注意力材料及 wo_a 离线转换继承 [SWA_ATTENTION §6](SWA_ATTENTION.md#6-固定层绑定与验证路由)。新增读取 `layers.0.hc_attn_fn`、`layers.0.hc_attn_base`、`layers.0.hc_attn_scale`、`layers.0.attn_norm.weight`，形状按 MHC 与 `tools/ckpt_inventory.py:310–316` 的主干定义；存储依据只见 [MODEL §2.1](MODEL.md#21-权重分量格式表)。hc 读取复用 FFN 工具的按实际存储 dtype 解码/精确拓宽规则，norm 必须按 BF16 原始位读取，不把运行时 FP32 参数一律当作磁盘四字节元素，不静默接受不支持的 dtype。[组合]

新增 `tools/ckpt_swa_sublayer.py` 与 `df_swa_sublayer_ckpt_exec` 沿用限界读取、只读映射和临时转换载荷模式，不新增生产加载器或 pack 格式。独立核对新增名称、dtype/shape、字节长度及读取区间；沿用注意力绑定和转换校验机制并保留本次原始/转换载荷身份，不以继承旧证据跳过新绑定或使用无身份的旧转换文件。[组合]

可复现人工有限残差、显式非默认 pre、position 和历史共同进入新组合；同输入一次参照供生产普通/观测及多执行器复用。比较三个正式结果及 §3 全部边界，有限值/零符号/Inf 按位；成功子层不含 NaN，不沿用 SWA 最终 hidden 的 NaN 分类例外。保存快照、源码/执行器、输入/历史/pre、原始与转换载荷指纹、实际 dtype、读取/映射边界以及退出状态与 stdout/stderr；缺材料或执行器故障非零退出、不 skip。人工输入和历史只验证真实权重的新组合路径，不构成真实模型激活或跨步缓存轨迹。[组合]

参照以独立期望验证新增接缝，生产直接对照已验证的子层参照；不重验旧组件算术或重建其全部内部观测。小尺寸合成探针仅经私有形状入口复用同一组合核心，不扩大公开形状域，替代组件的受控探针须与真实组件链证据区分。增量范围、错误检出和最终证据只记 P0043；依 D0011，实际交付后再向 MODEL §4 登记覆盖、BUILD §7 登记运行入口，不在本页保留运行计数或评审过程。[组合]
