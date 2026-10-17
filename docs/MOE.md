# MOE.md — 单 token routed 分支 CPU 契约

本页 §1～§5 定义单 token routed 分支的参照与生产契约，§6 定义完整 MoE 参照的组合契约，§7 定义其生产接口与存储保证。上游接口与数值分别只见 [ROUTER](ROUTER.md)、[EXPERT](EXPERT.md)，模型依据与验证链边界只见 [MODEL §3.5/§4](MODEL.md#35-路由srccore)。routed 选择理由见 [D0020](../plan/decisions/d0020-routed-branch-reference.md)，参照与生产实施证据分别归 [P0025](../plan/p0025-routed-branch-oracle.md)、[P0026](../plan/p0026-routed-branch-scalar.md)；决策与验收状态以相应 D/P 为准。

**来源标记**：**[官方]** 只读镜像 `model.py:841–851,889–904`；**[D]** D0020 记录的 CPU 选择；**[实现]** `ref/moe.py` 与 §5 列出的生产文件。下述数字为编码、接口或算法约束，不是性能测量；环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A。

## 1. 接口与预检

- `FP4Expert(w1, w2, w3)` 按 EXPERT 的 `FP4Matrix` 表达一个专家的三矩阵。[实现]
- `routed(input_bf16, gate, bias_bits, experts, *, image_token=False, bias_vl_bits=None)` 返回 D 长 FP32 原始位 tuple，即 routed 部分和。Gate、bias 与图像选择参数沿用 ROUTER；`experts` 为按全局编号组织的一维 `Sequence[FP4Expert]`，长度须等于 Gate 行数 N，不接收生成器或多维 memoryview。[D]
- D 等于 Gate 的 K；全部专家采用共同 H，w1/w3 为 H×D，w2 为 D×H，维度与矩阵编码合法域沿用 EXPERT。不支持缺失、惰性或按需加载的专家。[D]
- 所有提供的输入、Gate、两种 bias 及全部专家矩阵在任何数值计算前完整校验并快照，包括未选用的 bias 和未选专家；之后只消费快照。调用方序列不变，允许只读内容共享。不保证并发修改或自定义序列主动修改其他对象时的一致性。[D]

## 2. 聚合与精度落点

令 `R32` 为 binary32 round-to-nearest ties-to-even，有限加法渐进下溢；`expert` 与 `route` 严格沿用各自既有契约。[D]

```text
(indices, weights_bits) = route(input_bf16, gate, bias_bits, ...)
pairs = paired indices/weights sorted by increasing expert index
accumulator = D copies of FP32 +0
for (index, weight) in pairs:
    output_bf16 = expert(input_bf16, experts[index], route_weight_bits=weight)
    for j in increasing D order:
        accumulator[j] = R32(accumulator[j] + widen(output_bf16[j]))
return accumulator as FP32 raw bits
```

路由编号与权重排序时始终配对；专家只求值一次，按全局编号递增累加，不能以 top-k 返回的选择分数次序替代。[官方][D]

专家内部已经在第二次激活量化与 W2 之前应用权重。聚合不再乘权重，不移动权重或量化落点；每个专家 BF16 输出精确拓宽后参与逐步 FP32 加法，不使用精确总和一次舍入、宿主浮点 sum 或中间 BF16 累加。[官方][D]

routed 部分和保持 FP32，不转换 BF16。官方在 routed 求和后加入共享专家才转换回输入 dtype；本入口停在共享支路加入之前，不能将其输出视为完整 MoE 输出。编号顺序与逐步 RNE 是确定性的 CPU 规范，不推定官方 GPU kernel 或多进程 all-reduce 的逐位行为。[官方][D]

## 3. 特殊值、失败与环境

- 上游拒绝边界保持不变。专家最终 BF16 Inf/NaN 仍是合法输出；加法传播 NaN，异号 Inf 相加得 NaN，溢出得带符号 Inf，不因后续抵消而回退。NaN 的比较口径沿用 [COMPUTE](COMPUTE.md)，不承诺 payload 或符号。[D]
- 精确抵消及异号零相加得正零，同号负零相加得负零；初始累加器为正零。[D]
- 类型或 bool 伪装编码错误抛 `TypeError`，形状、长度、位宽或非法内容抛 `ValueError`。参数校验先于路由/专家求值；上游数值拒绝或非线性认证失败按原异常传播，不返回部分结果或部分 trace。[D]
- 硬件异常须屏蔽。数值不依赖调用方舍入/FTZ/DAZ；控制位不变、已有 sticky 异常位不清除，允许上游 Decimal/Python 新增 sticky。显式 Decimal context 不继承或污染调用方精度、舍入、traps 与 flags；不承诺完整浮点环境无副作用。[D]

## 4. 观测与验证方法

`trace_routed` 与普通入口共用执行核心，返回不可变 `RoutedTrace`：[实现]

| 字段 | 内容 |
| --- | --- |
| `route` | 既有 `RouteTrace`，保持原路由返回顺序 |
| `expert_indices` | 实际求值与累加的专家编号，递增 |
| `expert_traces` | 同序的既有 `ExpertTrace` |
| `partial_sums_bits` | 每个专家加入后的 D 长 FP32 位 tuple |
| `output_bits` | 最后一个部分和，即正式输出 |

聚合复用既有 FP32 加法；trace 不新增整矩阵点积轨迹，也不改变上游观测字段。[实现]

新增聚合期望用独立精确算术与 FP32 格点判定生成，覆盖逐步舍入与特殊值；完整组合核对实际路由、专家映射、权重落点及部分和。不可控的特殊值用私有聚合节点定向补证，不冒充真实专家组合证据。错误链与环境验证过程归 P0025，复现入口只见 [BUILD §7](BUILD.md#7-测试清单)。[实现]

## 5. 生产 CPU scalar

本节来源为 `include/df/core/moe.h`、`src/core/moe.cpp` 与用户审议通过的 [P0026](../plan/p0026-routed-branch-scalar.md) 设计；数值语义继承 §2～§3 与 D0020，不另立数值选择。支持环境限 BUILD 的 ENV-A，验收证据与状态由 P0026 记录。[实现]

- **接口与存储**：`df::core::routed(input, gate, bias, experts, work, out, image_token, bias_vl)` 接收按全局编号排列的 `RoutedExpert` span，每项复用既有 `ExpertMatrix` 表达 w1/w2/w3。`RoutedWorkspace` 含既有 router/expert 工作区、一份 D 长 BF16 专家临时输出及 D 长 FP32 累加区；工作区允许更大容量，仅有效前缀参与写入。`out` 至少 D 个 FP32 raw-bit 元素，仅成功后提交该前缀，不做最终 BF16 转换。[实现]
- **预检与快照**：全部尺寸、容量与字节数，以及实际读区、有效写前缀和完整正式输出的地址区间检查先于数值载荷读取；全部输入、Gate、两种 bias 和专家矩阵在首次数值写入前检查，包括未选专家。调用方拥有全部存储；入口参数与当前使用的描述符按值快照，数值载荷保持只读，不复制全模型权重，不保证并发修改的一致性。专家数、共同 H 与三矩阵关系沿用 §1；上游校验由私有预检复用。[实现]
- **别名与失败**：有效工作区写前缀互不重叠，并与所有只读输入（含专家描述符表）及完整 `out` span 分离；正式输出有效前缀与只读输入分离，只读内容可共享、精确相邻允许。参数拒绝抛 `std::invalid_argument` 且全部存储不变；上游运行中拒绝或认证失败原样传播，工作区有效前缀可变，完整正式输出与只读输入保持不变。[实现]
- **观测与环境**：普通与私有观测共用核心。`RoutedTrace` 只保留实际路由结果、升序执行编号与每步 FP32 部分和，不复制专家内部观测。私有调用另需至少 `6*D` 个 FP32 位的暂存工作区；其有效前缀允许在运行失败时改变，正式 trace 对象及部分和仅成功后提交，尾部不写。观测相关对象与缓冲同样参与跨组件别名检查。普通与观测均无动态数值存储分配，纯整数数值路径在成功与拒绝下保持完整 MXCSR 不变。[实现]
- **验证路由**：真实生产组合直接对照 `ref/moe.py` 的路由结果、执行编号、部分和及最终输出；聚合边界复用 P0025 的独立精确期望，同一私有聚合节点仅用于定向补证。公共消费者、存储/失败、环境及错误检出证据归 P0026，命令只见 BUILD §7。[实现]

## 6. 单 token 完整 MoE 参照

本节为 [P0031](../plan/p0031-full-moe-oracle.md) 的组合契约，选择理由见 [D0023](../plan/decisions/d0023-full-moe-reference.md)，决策与实施状态以对应 D/P 为准。**[官方合流]** 指只读镜像 `model.py:841–851,875–904`；**[合流契约]** 指 D0023 的 CPU 接口与组合保证。格式转换沿用 [QUANT](QUANT.md)，两支路分别沿用 §1～§4 与 [EXPERT §7](EXPERT.md#7-单-token-fp8-共享专家)，环境限 BUILD 的 ENV-A；数字为算法或接口约束，不是性能测量。

### 6.1 接口与预检

- `ref/full_moe.py` 的 `moe(input_bf16, gate, bias_bits, experts, shared_w1, shared_w2, shared_w3, *, image_token=False, bias_vl_bits=None)` 返回 D 长 BF16 原始位 tuple。Gate、两种 bias、FP4 专家表与图像路由选择沿用 §1/ROUTER；共享三矩阵复用 EXPERT 的 `FP8Matrix`，不引入新的矩阵格式或加载协议。[合流契约]
- 两类专家采用共同 D/H：D 等于 Gate 的 K 和输入长度，H 等于每个 routed 专家与共享专家 w1/w3 的输出维度，w2 为 D×H；正数、分组倍数及各矩阵布局沿用上游。只接一个共享专家，主干路由配置沿用 ROUTER，不因合流扩大独立组件的形状域。[官方合流][合流契约]
- 全部提供参数在任一支路数值求值前完成校验与不可变快照，包括两种 bias、未选 routed 专家及共享全部三矩阵。输入只从调用方取得一次快照，后续共享预检与两支路求值均使用它；其余数值载荷也只消费已验证快照。允许复用私有预检构件及公开入口的再次校验，不复制旧数值核心。[合流契约]
- 调用方序列不变，允许只读材料共享；不保证并发修改或自定义序列主动修改其他对象时的一致性。不要求错误参数之间的固定报错优先级，但任何参数拒绝须先于路由、量化、点积或非线性求值。[合流契约]

### 6.2 合流与最终转换

令 `R32` 沿用 §2，`B16` 为既有 FP32 原始位到 BF16 的 RNE 转换。全部预检成功后：[合流契约]

```text
routed_bits = routed(validated input, validated routing and FP4 experts)
shared_bf16 = shared_expert(same input, validated FP8 matrices)
for j in increasing D order:
    merged_bits[j] = R32(routed_bits[j] + widen(shared_bf16[j]))
    output_bf16[j] = B16(merged_bits[j])
return output_bf16
```

先完成 routed 的既有有序 FP32 部分和，再加入共享 BF16 输出的精确拓宽值，最终仅转换一次 BF16。合流不再乘路由权重；共享入口仍完全省略该乘法，不能用权重为 1 的专家调用替代。没有跨进程归约，也不推定官方设备的逐位行为。[官方合流][合流契约]

### 6.3 特殊值、失败与环境

- 新增加法的特殊值、零符号、溢出与渐进下溢沿用 §3；最终转换沿用 QUANT，保留合法 Inf/NaN，不回退重算或截断为有限值。有限值、零和 Inf 按位比较，NaN 仅比较分类，不承诺 payload 或符号。[合流契约]
- 类型、形状、编码及非有限输入拒绝沿用上游异常类别；任一支路的 hidden 拒绝或非线性认证失败原样传播。普通与观测入口只有完整成功才返回，不交付部分输出或 trace。[合流契约]
- 环境保证继承 §3 与 EXPERT；合流和最终转换复用整数位运算，不引入宿主浮点加法或 dtype cast。整个组合仍允许上游 Python/Decimal 新增 sticky，不承诺完整 MXCSR 不变。[合流契约]

### 6.4 观测与验证方法

`trace_moe` 与普通入口共用核心，返回不可变 `MoETrace`：`routed` 为既有 `RoutedTrace`，`shared` 为既有 `SharedExpertTrace`，`merged_bits` 为合流后 D 长 FP32 位 tuple，`output_bf16` 为正式结果；两支路原有输出字段分别保留合流前的 FP32 部分和与 BF16 共享输出。不重复复制上游字段，也不增加矩阵内部轨迹。[合流契约]

完整组合验证实际支路接线；新增加法和最终转换用独立精确算术与格点判定期望，不调用被测合流或转换 helper 自证。特殊值在私有合流节点的注入证据与真实专家组合证据分开，不以注入代替完整组合。验收过程归 P0031，实际覆盖与复现入口交付后分别归 MODEL §4、BUILD §7。[合流契约]

## 7. 完整 MoE 生产 CPU scalar

本节接口与存储选择见 [D0024](../plan/decisions/d0024-full-moe-scalar.md)，审议及实施证据见 [P0032](../plan/p0032-full-moe-scalar.md)；数值语义继承 §6.1 的形状域、§6.2～§6.3 的合流和特殊值规则。**[生产合流]** 指 `include/df/core/full_moe.h`、`src/core/full_moe.cpp` 的组合契约；环境限 BUILD 的 ENV-A，不推定设备逐位等价或性能。

- **接口与工作区**：`df::core::full_moe(input, gate, bias, experts, shared_w1, shared_w2, shared_w3, work, out, image_token, bias_vl)` 接收既有 `RoutedExpert` 表和 `SharedExpertMatrix` 视图。`FullMoEWorkspace` 含独立的 `RoutedWorkspace`、`SharedExpertWorkspace`，以及各至少 D 个元素的 `routed_bits`（FP32 位）、`shared_output`（BF16 位）、`merged_bits`（FP32 位）；`out` 至少 D 个 BF16 元素，仅写有效前缀。两支路使用同一只读输入，不复用其工作区存储。[生产合流]
- **联合预检**：全部元数据、容量、计数及地址范围检查先于数值载荷读取，所有提供的数值参数在任一支路求值前检查，包括两种 bias、未选 routed 专家及共享三矩阵。必要私有预检复用原组件，允许公开求值入口再次校验。描述符按值快照，载荷与专家描述符表在调用期间必须保持稳定，不保证并发修改一致性、不复制整套权重。[生产合流]
- **存储分离**：两支路与合流的有效工作区写前缀两两分离，并与全部只读材料（含专家描述符表）和完整正式输出/观测 span 分离。正式结果有效写前缀与全部只读材料分离；正式输出与各观测 span 的完整范围互不重叠。只读材料允许共享，精确相邻允许；工作区非有效尾部不写，不作为工作区写范围。[生产合流]
- **失败与提交**：参数拒绝抛 `std::invalid_argument`，所有调用方存储不变。上游运行中拒绝或认证失败按原异常传播，仅有效工作区可变；只读材料、完整正式输出及观测保持不变。两支路成功后使用既有整数加法与 BF16 转换，完成全部求值才提交最终结果及观测，成功也不写其尾部。[生产合流]
- **观测与环境**：普通与私有 `trace_full_moe` 共用核心；`FullMoETrace` 的 `routed_bits`、`shared_bf16`、`merged_bits` 各至少 D 个元素，与正式输出共同保留新增组合边界，不复制上游内部阶段。观测描述符只读并按值快照；结果缓冲受同一联合预检与提交约束。成功数值路径无动态分配，普通/观测在成功及拒绝下保持完整 MXCSR 不变；不把生产保证套用于 §6 的 Python 参照。[生产合流]
- **验证路由**：完整生产调用直接对照 `ref/full_moe.py` 的对应支路输出、合流结果与最终 BF16；上游组件证据继承，新边界定向补证与真实组合分开。实际覆盖只见 MODEL §4，可运行入口只见 BUILD §7，验收过程归 P0032。[生产合流]
