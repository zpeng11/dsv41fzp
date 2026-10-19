# FFN — 单 token 子层组合契约

本页是 [P0037](../plan/p0037-ffn-sublayer-closure.md) 新增组合规则的唯一来源，接口取舍见 [D0029](../plan/decisions/d0029-ffn-sublayer-composition.md)。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:988-994`；**[组合]** 为沿用既有组件数值语义的 CPU 接口约束；**[生产]** 为对应 C++ 存储与环境约束。模型常量引用 [MODEL](MODEL.md)，支持环境引用 [BUILD §1](BUILD.md#1-支持环境)。审议及实施状态只见 P/D，本文不声明实现或验收已经完成。

## 1. 输入与结果

以 H 表示 [MHC §1](MHC.md#1-接口与输入) 的固定残差副本数，D 为隐藏维度，I 为专家中间维度。输入采用同一单 token、单进程形状域：[组合]

- `residual_bf16` 为按 `[H,D]` 行连续展开的 BF16 位序列，`incoming_pre_bits` 为长度 H 的 FP32 位序列；二者均须有限。pre 是调用方提供的上游系数，不强制 one-hot、正值或归一化，不在组合层重算或裁剪。
- `hc_params` 复用 MHC 的 `HcParams`，其 `dim == D`；`norm_weight_bf16` 为长度 D 的有限 BF16。投影、拆分、归约和转换完全继承 MHC。
- 完整 MoE 参数复用 [MOE §6](MOE.md#6-单-token-完整-moe-参照) 的 Gate、bias、完整 routed 专家表、共享三矩阵及 `image_token`/可选 `bias_vl_bits`。Gate 输入维度及两类专家输入/输出维度均为 D，两类专家采用共同 I；各自维度倍数、布局和编码限制继续引用 MOE 及其上游，不扩展形状域。提供但未选择的视觉 bias 也须验证。
- 结果为长度 H*D 的 `output_bf16` 和长度 H 的 `next_pre_bits`。前者为新残差，后者来自当前 FFN 的混合计算，供下一子层使用。输入并不代表已验证的真实模型激活。[官方][组合]

## 2. 接线与数值域

以下变量均为真实上游结果，残差在整个调用中保持稳定：[官方][组合]

```text
next_pre, post, comb = hc_mixes(residual, hc_params)
collapsed           = hc_pre(residual, incoming_pre)
normalized          = rms_norm(collapsed, norm_weight)
moe_output          = full_moe(normalized, moe_params)
output              = hc_post(moe_output, residual, post, comb)
return output, next_pre
```

当前折叠仅使用 `incoming_pre`；当前计算的 `next_pre` 不回灌给本次折叠。`collapsed`、`normalized`、`moe_output` 均为各组件正式 BF16 结果，不旁路已有舍入落点；post 使用原始输入残差和当前混合系数，不另加残差或路由权重。[官方][组合]

外部参数在求值前完整验证，生成的中间值则在到达下一组件时检查其输入域：[组合]

| 边界 | 子层行为 |
| --- | --- |
| `collapsed` 进入 RMSNorm | 非有限 BF16 按 RMSNorm 的有限输入域拒绝 |
| `normalized` 进入完整 MoE | 非有限 BF16 按 MoE 的有限输入域拒绝 |
| `moe_output` 进入 post | MoE 自身允许成功产生的 Inf/NaN，在此按 mHC 有限输入域拒绝 |
| 最终 post 输出 | 继承 MHC 的最终转换规则，可成功产生 BF16 Inf，不额外增加有限性筛选 |

这些中间拒绝属于组合运行失败，不追溯为调用方参数错误；不钳位、回退或改变旧入口的合法输出域。阶段内部有限性检查和认证耗尽继续沿用 [MHC §5](MHC.md#5-拒绝环境与认证方法)、[MOE §6.3](MOE.md#63-特殊值失败与环境)；Python 异常类别与 C++ 上游异常原样传播，不新增异常层级。[组合]

## 3. Python 参照

`ref/ffn.py` 定义下列接口；`ffn` 与 `trace_ffn` 参数相同，共用一个求值核心：[组合]

```text
ffn(residual_bf16, incoming_pre_bits, hc_params, norm_weight_bf16,
    gate, bias_bits, experts, shared_w1, shared_w2, shared_w3,
    *, image_token=False, bias_vl_bits=None) -> FfnOutput
trace_ffn(...) -> FfnTrace
```

`FfnOutput` 为不可变记录，字段为 `output_bf16`、`next_pre_bits`，均为原始位 tuple。`FfnTrace` 为不可变记录，仅含 `output: FfnOutput`、`post_bits`、`comb_bits`、`collapsed_bf16`、`normalized_bf16`、`moe_bf16`；comb 按 MHC 的源/目标次序展开。普通与观测结果相同，观测只保留组合边界，不重建上游内部轨迹。[组合]

进入求值前，对所有调用方序列、参数和专家载荷完成不可变快照及参数专用预检，包含未选专家与全部共享矩阵；跨组件形状关系也在此检查。不为尚未生成的 MoE 输入构造零向量或其他占位输入，不提前执行 pre、归一化或路由来完成预检。既有私有参数检查可以复用，缺少参数专用入口时仅在新组合模块补必要检查，不修改旧 oracle、不复制数值核心。生成真实中间量后允许既有公开入口再次检查已经快照的材料。[组合]

参数拒绝先于任何数值求值；类型、形状和编码错误遵循上游 `TypeError`/`ValueError`。调用方材料不变，不承诺并发修改或自定义序列主动修改其他对象时的一致性。任何阶段失败均不返回结果或部分 trace，`next_pre_bits` 也不提前交付。Python 的环境保证按上游共同约束继承：输出不依赖调用方舍入模式和 FTZ/DAZ，硬件异常须屏蔽，既有 sticky 不清除，允许 Decimal 新增 sticky，不宣称完整 MXCSR 不变。[组合]

## 4. C++ 生产接口

公共头 `include/df/core/ffn.h`，命名空间 `df::core`，仅链接 `df_core` 即可消费。BF16/FP32 分别用 `uint16_t`/`uint32_t` 原始位表示。拟入口为：[生产]

```text
std::array<uint32_t, kMhcCopies> ffn(
    span<const uint16_t> residual, span<const uint32_t> incoming_pre,
    FfnParams params, FfnWorkspace work, span<uint16_t> out);
```

`FfnParams` 是按值传递的非拥有描述符，含 `HcParams hc`、只读 BF16 `norm_weight`、`GateMatrix gate`、只读 FP32 `bias`、只读 `RoutedExpert` 表 `experts`、`SharedExpertMatrix shared_w1/shared_w2/shared_w3`、`bool image_token` 和可选只读 FP32 `bias_vl`；路由选择默认值沿用完整 MoE。它只组织既有参数，不引入拥有式模型或新的矩阵格式。`out` 至少 H*D 个 BF16 元素；定长返回数组承载下一 pre，不另引入系数输出 span。[生产]

`FfnWorkspace` 的变长存储全部由调用方提供：[生产]

| 字段 | 类型与有效容量 |
| --- | --- |
| `pre`、`norm`、`moe`、`post` | 分别为既有 `HcPreWorkspace`、`RmsNormWorkspace`、`FullMoEWorkspace`、`HcPostWorkspace`，容量沿用各自契约 |
| `collapsed_bf16`、`normalized_bf16`、`moe_bf16` | 各 D 个 BF16 元素 |

不跨阶段复用这些有效存储；`hc_mixes` 的固定尺寸结果使用有界私有存储。容量允许大于有效前缀，尾部不写。最终直接调用既有 `hc_post` 写入正式 `out`，复用其工作区求值及成功后提交保证，不另设最终 BF16 副本；其返回后仅允许执行已完整预检且不会失败的观测复制和下一 pre 按值返回。[生产]

### 4.1 联合预检与提交

描述符在入口按值快照，借用载荷及专家描述符表在整个调用期间须稳定有效，不复制整套权重。先检查全部外部元数据、维度关系、容量、计数乘法及地址范围，再完整检查全部外部编码；参数预检完成前不得数值求值或写入调用方存储。未生成的中间量不参与外部参数预检，生成后依 §2 检查。允许局部提取、复用旧生产私有预检和公开求值的再次校验，不改变旧公开入口行为。[生产]

所有有效工作区写前缀两两分离，并与全部只读材料（含专家描述符表）及完整正式输出/观测 span 分离。正式输出与各观测 span 的完整范围互不重叠，其有效写前缀与全部只读材料分离；只读材料可共享，精确相邻合法。工作区非有效尾部不作为工作区写范围。不支持输入与结果原地覆盖，也不以阶段生命周期允许工作区重叠。[生产]

外部参数拒绝抛 `std::invalid_argument`，所有调用方存储不变。运行失败按上游异常传播，§2 的中间非有限拒绝同样使用 `std::invalid_argument`，仅有效工作区可变；只读材料、完整正式输出和观测保持不变，下一 pre 不返回。所有可能失败的检查和求值完成后，才以不再失败的复制与按值返回统一交付正式结果及观测。此为异常可见性保证，不承诺并发观察下的事务原子性。[生产]

### 4.2 观测、资源与环境

私有 `df::core::detail::trace_ffn` 与普通入口共用核心，返回相同下一 pre、使用相同 `out`，额外按值接收只读观测描述符。观测缓冲为 `post_bits`（H 个 FP32）、`comb_bits`（H*H 个 FP32）及 `collapsed_bf16`、`normalized_bf16`、`moe_bf16`（各 D 个 BF16）；容量可更大，仅写有效前缀。最终输出及下一 pre 不重复存储。观测沿用 §4.1 的联合预检、分离与成功后提交规则，不要求调用上游完整 trace。[生产]

成功数值路径无动态分配，私有自动存储有界、不随 D/I/专家数增长；全部变长存储由工作区承载。异常对象的运行库分配不在此保证内。普通/观测在参数拒绝、运行失败与成功下均保持完整 MXCSR，输出不依赖舍入模式或 FTZ/DAZ，调用要求硬件异常屏蔽；该保证不外推给 Python。[生产]

## 5. 验证与知识路由

生产组合直接对照本页 Python 参照的组合边界与结果；参照复用已经验证的上游算术，并以独立期望验证新增接线。真实权重验证只负责固定层张量绑定及同一组合路径，不另造 oracle。旧组件的数值证明、真实权重既有证据与昂贵离线复跑约束分别沿用其契约和 BUILD；新增验收清单及最终证据只记 P0037，实际覆盖与可运行命令在交付后分别归 MODEL §4、BUILD §7，不在本页复制。[组合]
