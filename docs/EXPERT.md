# EXPERT.md — 单 token 专家与 SwiGLU CPU 契约

本页 §1～§6 定义 `ref/expert.py` 的 FP4 组合与非线性语义，以及同契约生产 SwiGLU bridge 与完整专家；§7 定义 FP8 共享专家组合。输入量化只引用 [ACTQUANT](ACTQUANT.md)，逐行点积与线性输出转换只引用 [COMPUTE §3](COMPUTE.md#3-逐步计算与舍入)，格式只引用 [QUANT](QUANT.md)。参照选择见 [D0015](../plan/decisions/d0015-expert-oracle.md)，生产选择见 [D0016](../plan/decisions/d0016-swiglu-scalar.md)、[D0017](../plan/decisions/d0017-expert-scalar.md)，实施证据由 [P0020](../plan/p0020-expert-oracle.md)、[P0021](../plan/p0021-swiglu-bridge-scalar.md)、[P0022](../plan/p0022-expert-scalar.md) 路由，验证链覆盖边界只见 [MODEL §4](MODEL.md#4-精确性链条)。

**来源标记**：**[官方]** 只读镜像 `model.py:830–851`、`kernel.py:478–484,550–557`；**[D]** D0015/D0016/D0017 接受的 CPU 选择；**[实现]** `ref/expert.py`、`src/quant/swiglu.cpp` 与 `src/quant/expert.cpp`。下述数字为格式、算法或接口约束，不是性能测量；支持环境为 [BUILD §1](BUILD.md#1-支持环境) 的 ENV-A。

## 1. 接口与输入

- `FP4Matrix(n, k, w_packed, scale_b)` 表达逐行连续 packed E2M1 及 E8M0 scale。每行长度分别为 `K/2`、`K/32`；组大小来自 [MODEL §2](MODEL.md#2-结构与格式)。不广播、转置或隐式 flatten。[D]
- `expert(input_bf16, w1, w2, w3, *, route_weight_bits=None)` 返回 BF16 位模式 tuple。D/H 为正且整除组大小；输入长度 D，w1/w3 为 H×D，w2 为 D×H。输入、权重及 scale 是一维原始整数编码序列；位宽、类型及 scale 合法域沿用上述格式与量化契约，bool 不作整数编码。计算前完整校验并快照，不修改调用方序列。[D][实现]
- `swiglu(gate_bf16, up_bf16, *, route_weight_bits=None)` 单独执行 §2 的桥接，返回 BF16 tuple；两输入等长，允许空序列及非有限 BF16，以便观察特殊值。[D]
- 外部权重为有限 FP32 原始位整数，允许次正规数和正负零，不限制概率范围；`None` 完全省略权重乘法。这里不生成或归一化权重。[D]
- `trace_expert`/`trace_swiglu` 与普通入口共享执行核心。桥接 trace 返回钳位后 gate/up、SiLU、两次乘积的 FP32 位及 BF16 输出；专家 trace 另含两次量化编码/scale、w1/w3 BF16 与最终输出。不增加整矩阵点积内部 trace。[实现]

## 2. 运算与舍入

令 `R32` 为 binary32 RNE，`B16` 为 QUANT 的 FP32→BF16 RNE，`linear_bf16` 为既有量化编码供每行点积并输出 BF16。[D]

```text
(codes, scales) = act_quant(input_bf16)
gate = widen(linear_bf16(codes, scales, w1))
up   = widen(linear_bf16(codes, scales, w3))
gate = min(gate, limit)
up   = clamp(up, -limit, limit)
silu = R32(real(gate / (1 + exp(-gate))))
gated = R32(silu * up)
weighted = gated if route_weight_bits is None else R32(weight * gated)
hidden_bf16 = B16(weighted)
(hidden_codes, hidden_scales) = act_quant(hidden_bf16)
out = linear_bf16(hidden_codes, hidden_scales, w2)
```

`limit` 为 [MODEL §3.5](MODEL.md#35-路由srccore) 的模型钳位参数，非可配置激活函数。非对称钳位、外部权重在 w2 前及转换回输入 dtype 的顺序来自官方；每个线性层均保留 BF16 落点，再精确拓宽。禁止提前 BF16、跨步骤融合、重排乘法或把权重移至 w2 输出后。[官方][D]

SiLU 是实数函数一次正确舍入 FP32，**不是 exp/add/div 各自 FP32 舍入**，也不规定官方 GPU 的 SiLU 内部实现。有限运算渐进下溢，乘积零符号异或；BF16 与 NaN 比较规则沿用 QUANT/COMPUTE。[D]

## 3. 特殊值、失败与环境

- clamp 传播 NaN，保留未越界的零符号；gate 的正 Inf 被钳位、负 Inf 保留，up 的两种 Inf 均被钳位。SiLU 正负零保号，NaN 与负 Inf 得 NaN。乘法传播 NaN，零乘 Inf 得 NaN，溢出得带符号 Inf。[D]
- 完整专家只在原始输入和进入第二次激活量化的 BF16 边界要求有限；不提前拒绝能被钳位恢复的线性 Inf。最终 w2 Inf/NaN 是合法结果。[D]
- 类型错误抛 `TypeError`，维度、长度、位宽、非法 scale/权重及上述有限性错误抛 `ValueError`。不返回部分结果；SiLU 区间无法认证舍入时抛 `ArithmeticError`，不猜测、不饱和或清零兜底。[D]
- 硬件浮点异常须屏蔽。数值独立于调用方舍入/FTZ/DAZ，控制位不变、已有 sticky 异常位不清除；Decimal/Python 内部允许新增 sticky 异常位。**不承诺完整浮点环境无副作用，也不放宽已有生产 scalar 的环境契约。** 显式 Decimal context 不污染或继承调用方的精度、舍入、trap 与 flags。[D][实现]

## 4. 实现与验证方法

参照 SiLU 用显式 Decimal context 的正确舍入 exp 及相邻十进制值包围真实指数，精确有理数传播区间；整数商余数决定两端 FP32 舍入，只有同码才返回。使用稳定负指数；有限 gate≤−128 时由 `128*exp(-128)<2^-150` 及单调性直接得到负零。初始精度 192 位、递增至 3072 位，仍未认证则失败；这是实现资源上限，不是近似容差。[实现]

独立期望使用 Fraction Taylor 正项级数、保守余项界、区间平方及格点搜索；三矩阵期望复用测试侧独立量化和点积，始终消费期望的前阶段结果。生产桥穷举全部 BF16 gate 编码并逐阶段对照参照，另保留独立边界期望与临时生产变体门禁；环境、命令与覆盖范围归 [BUILD §7](BUILD.md#7-测试清单)，最终证据归对应 P。[实现]

## 5. 生产 SwiGLU bridge

- `df::quant::swiglu(gate, up, out)` 与带 `route_weight_bits` 的重载消费等长 BF16 raw-bit span，返回写入 `out` 前缀的 BF16。无权重重载完全省略 §2 的可选乘法；带权重重载要求有限 FP32 raw bits，即使输入为空也先验证。输入可为空，两个只读 span 可重叠；实际输出前缀必须与两个输入读区间分离。[D][实现]
- 输出容量至少为输入长度，只写该前缀。长度、容量、字节计数、重叠或非法权重抛 `std::invalid_argument`；全部元数据先于输入元素读取，全部拒绝先于写入，失败时完整输出 span 不变。非有限 gate/up 不作内容拒绝，按 §3 传播。[D][实现]
- 生产 SiLU 只覆盖钳位后的有限域，不提供通用数学 API；以构建期全域表实现，生成物不入库。运行时钳位、查表、两次可能的 FP32 RNE 乘法与 BF16 RNE 均为整数位运算，不读写宿主浮点控制或状态。选择理由见 D0016，生成与命令见 [BUILD §7](BUILD.md#7-测试清单)。[D][实现]

## 6. 生产完整专家

- `df::quant::expert(input, w1, w2, w3, workspace, out)` 及显式 `route_weight_bits` 重载执行 §2，结果只为 BF16。`ExpertMatrix` 是含 N/K、packed 权重及 scale span 的只读视图，形状与布局沿用 §1；`ExpertWorkspace` 持有独立的 input/hidden codes 与 scales，以及 gate/up/hidden BF16 span。描述符按值快照，存储由调用方持有，不动态分配；工作区容量分别至少 D、D/32、H、H/32 和三个 H，out 至少 D，只写有效前缀。[D]
- 全部维度、乘法/字节计数、容量、区间及观测形状检查先于元素读取；全部原始输入、三矩阵 scale 与 route weight 拒绝先于第一处写入。约定拒绝抛 `std::invalid_argument`。参数错误时完整 out、workspace 与观测缓冲不变；非法对象/span 或并发修改不在保证内。[D]
- 有效写入前缀互不重叠并与全部输入读取区间分离，只读区间可重叠。完整 out span（含容量尾部）还须与全部有效 scratch/观测写区间分离。未使用 scratch 尾部不作为写区间，未使用 out 尾部可与只读输入重叠；不变区域按全部有效写区间的并集判定，精确相邻可接受。[D]
- 运行中 hidden 非有限在第二次激活量化边界拒绝，完整 out 与只读输入不变，scratch/观测的有效前缀可能已改变，不构成可消费结果；其余特殊值边界沿用 §3。W2 是唯一正式输出写入阶段，预检覆盖其外部拒绝条件，量化保证其内部编码合法，不产生因后续行拒绝而暴露的部分 out。[D]
- 两次量化分别调用既有 `act_quant`，W1/W3 共享第一套编码，各矩阵逐行调用 BF16 `expert_grouped_dot`，非线性直接调用 §5。私有观测与普通入口共享执行核心，工作区保留边界张量，仅额外复用桥内 FP32 阶段，不增加整矩阵点积 trace。生产成功、观测及拒绝路径均不读写宿主浮点环境，完整 MXCSR 不变。[D]

## 7. 单 token FP8 共享专家

本节定义 [P0029](../plan/p0029-shared-expert-oracle.md) 的共享专家组合契约，选择理由见 [D0022](../plan/decisions/d0022-shared-expert-reference.md)，决策与验收状态以对应 D/P 为准。**[官方共享]** 指只读镜像 `model.py:27–30,181–205,225–233,830–851,886–904`、`kernel.py:227–270,277–307`；**[共享契约]** 指 D0022 的 Python 接口与组合保证。格式、分组及模型参数只引用 MODEL/QUANT，点积数值只引用 [COMPUTE §8](COMPUTE.md#8-fp8-块缩放单输出点积)，环境限 BUILD 的 ENV-A；下述数字为编码、接口或算法约束，不是性能测量。

### 7.1 接口与预检

- `ref/shared_expert.py` 的 `FP8Matrix(n, k, w_codes, scale_b)`：权重按输出行连续存储，E4M3FN 编码总长 `N*K`；E8M0 scale 按 `[N/32,K/32]` 连续存储。N/K 为不含 bool 的 Python int，均为 32 的正整数倍；输出行 r 的 K 块 j 使用 `scale_b[(r//32)*(K//32)+j]`，不复用 FP4 的逐输出行 scale 布局。不广播、转置、隐式 flatten、补齐或接收任意 stride。[官方共享][共享契约]
- `shared_expert(input_bf16, w1, w2, w3)` 返回 D 长 BF16 原始位 tuple；输入长 D，w1/w3 为 H×D，w2 为 D×H。三矩阵须为上述描述符，D/H 为 32 的正整数倍。只接收一维 `collections.abc.Sequence` 编码序列，memoryview 须一维，不接收生成器；BF16 位宽与类型沿用 ACTQUANT，权重及 scale 的位宽、合法码点与类型沿用 COMPUTE §8.2。[共享契约]
- 全部元数据、输入与三矩阵编码在任何量化或点积前完整校验并取得不可变快照，计算仅消费快照；快照长度仍须与元数据一致。调用方序列不变，允许只读内容共享；不保证并发修改或自定义序列主动修改其他对象时的一致性。[共享契约]

### 7.2 阶段、失败与观测

- 执行 §2 中 `route_weight_bits=None` 的专家流水，但各线性阶段改用 COMPUTE §8 的 FP8 单输出点积及 §7.1 的 scale 行映射。第一次 ACTQUANT 的实际编码与 scale 供 W1/W3 共同消费，投影分别落 BF16；桥接直接复用公开 `swiglu`/`trace_swiglu` 的无权重入口，完全省略权重乘法，不传值为 1 的权重。BF16 hidden 经第二次 ACTQUANT 后供 W2 消费，结果仍为 BF16。普通与观测入口共用执行核心。[官方共享][共享契约]
- 钳位、正确舍入 SiLU、特殊值、量化边界有限性与环境完整沿用 §2～§3；不提前拒绝可被钳位恢复的投影 Inf，hidden 非有限在第二次量化边界拒绝，最终 W2 Inf/NaN 合法。类型错误抛 `TypeError`，形状、长度、编码或有限性错误抛 `ValueError`；上游认证失败的 `ArithmeticError` 原样传播。不返回部分结果或部分 trace。[共享契约]
- `trace_shared_expert` 返回不可变 `SharedExpertTrace`，字段为 `input_codes`、`input_scales`、`gate_bf16`、`up_bf16`、`bridge`、`hidden_codes`、`hidden_scales`、`output_bf16`；`bridge` 复用既有 `BridgeTrace`，其无权重 `weighted_bits` 与 `gated_bits` 相同。不复制整矩阵点积内部轨迹，也不新增舍入或宿主浮点路线。[共享契约]

### 7.3 生产 CPU scalar

本节承接用户审议通过的 [P0030](../plan/p0030-shared-expert-scalar.md) 实现方式，数值与布局沿用 §7.1～§7.2；生产存储与分层失败沿用 §6 的方式，不新增数值选择。来源为 `include/df/quant/shared_expert.h`、`src/quant/shared_expert.cpp`；环境限 BUILD 的 ENV-A，验收证据与状态以 P0030 为准。[实现]

- `df::quant::shared_expert(input, w1, w2, w3, workspace, out)` 仅输出 BF16 raw bits，没有 route weight 参数。`SharedExpertMatrix` 含 N/K、行主序 FP8 `w_codes` 与二维 `scale_b` span；`SharedExpertWorkspace` 含独立的 input/hidden codes、scales 与 gate/up/hidden BF16 span，容量及有效前缀同 §6。描述符按值快照，调用方持有全部存储，无动态分配，不复制整份权重。[实现]
- 全部形状、精确载荷长度、容量、计数/字节溢出、区间和观测形状检查先于元素读取；输入 BF16 有限性及三矩阵全部权重/scale 合法域检查先于第一处写入，包含 W2 的晚位置错误。约定拒绝抛 `std::invalid_argument`，参数拒绝时完整 out、工作区与观测缓冲不变。[实现]
- 别名规则与不变区域判定直接沿用 §6：有效工作区/观测写前缀互不重叠并与全部读取区间及完整 out span 分离，正式输出前缀与全部读区分离；只读内容可共享，精确相邻允许。调用方须提供合法对象/span，不保证并发修改的一致性。[实现]
- hidden 非有限只在第二次激活量化边界拒绝，此时工作区/观测有效前缀可变，完整 out 与只读输入不变；最终 W2 Inf/NaN 合法。W2 是唯一正式输出写入阶段，完整外部预检与内部量化编码保证排除后续行的约定拒绝。[实现]
- 两次量化、逐行 BF16 FP8 点积与无权重桥均调用既有公开生产入口；普通与私有观测共用核心，工作区保留边界张量，额外观测只复用桥的 FP32 阶段。成功、观测与拒绝均不读写宿主浮点环境，完整 MXCSR 不变；不增加矩阵内部点积 trace。[实现]
