# ATTENTION_PROJECTION — 单 token 注意力前后投影契约

本页收录两个独立的无状态投影边界，不定义 RoPE、cache 或注意力打分，不将投影接口等同于完整 attention。章节、选择理由与验收分别对应：

| 边界 | 章节 | 决策与工作项 |
| --- | --- | --- |
| RoPE 前 Q/共享 KV 投影 | §1～§5 | [D0030](../plan/decisions/d0030-attention-projection-composition.md)、[P0038](../plan/p0038-attention-projection-closure.md) |
| 逆 RoPE 后输出投影 | [§6～§9](#6-输出投影输入分组与输出) | [D0031](../plan/decisions/d0031-attention-output-projection-composition.md)、[P0039](../plan/p0039-attention-output-projection-closure.md) |

**[官方]** 指只读镜像 `third_party/reference/inference/`：前投影依据 `model.py:640–644,700–707,765–774`，输出投影依据 `model.py:645–650,780–789`、`convert.py:157–173`；**[组合]** 为前投影 CPU 组合约束，**[CPU]** 为输出投影数值与接口选择，**[生产]** 为各节 C++ 存储与环境约束。模型常量与 dtype 见 [MODEL](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A，尺寸均为规格而非性能测量。覆盖边界与验证链原则统一见 [MODEL §4](MODEL.md#4-精确性链条)，实际运行入口见 [BUILD §7](BUILD.md#7-测试清单)；审议、实施与验收状态以各自 P/D 为准，不由同页收录推定另一投影已获批准或完成。

## 1. 输入与输出

D、R、A、L 分别为 [MODEL §1](MODEL.md#1-概览) 的隐藏维度、Q 低秩维度、注意力头数及 head_dim。公开入口固定单 token、单进程完整模型形状，不接受 head 分片、维度配置或 batch：[官方][组合]

| 材料 | 布局及编码 |
| --- | --- |
| `input_bf16` | D 个有限 BF16 原始位，视为已完成 attn_norm |
| `wq_a`、`wq_b`、`wkv` | `[R,D]`、`[A*L,R]`、`[L,D]` 的 FP8 矩阵，遵循 [COMPUTE §9](COMPUTE.md#9-单-token-fp8-矩阵投影) |
| `q_norm_weight_bf16`、`kv_norm_weight_bf16` | R、L 个有限 BF16，按 [MHC §1](MHC.md#1-接口与输入) 精确拓宽 |
| `q_bf16` | A*L 个 BF16，`[head,channel]` 行连续，行号 `head*L+channel` |
| `kv_bf16` | L 个 BF16 的共享 latent KV，不拆成独立 K、V 投影 |

两输出均未旋转，KV 未作缓存量化。本入口不执行 attn_norm，不把人工输入称为真实激活，共享 latent 不表示跨层缓存复用。RMSNorm 沿用 MHC 的固定模型 epsilon。[组合]

## 2. 计算接线与数值域

各阶段消费同次实际结果：[官方][组合]

```text
q_a = fp8_linear(input_bf16, wq_a)
qr  = rms_norm(q_a, q_norm_weight_bf16)
q   = fp8_linear(qr, wq_b)
v   = fp8_linear(input_bf16, wkv)
kv  = rms_norm(v, kv_norm_weight_bf16)
return q, kv
```

各边界均为组件的正式 BF16 结果，不保留高精度旁路。每个矩阵各自量化输入；wq_b 重新量化实际 qr，不能复用原输入、q_a 或旧编码。wq_a 与 wkv 分别量化 input，不跨投影缓存或融合。[组合]

| 边界 | 行为 |
| --- | --- |
| q_a/v 进入 q_norm/kv_norm | 非有限 BF16 按 RMSNorm 有限输入域拒绝 |
| qr 进入 wq_b | 非有限 BF16 按 ACTQUANT 有限输入域拒绝 |
| RMSNorm 内部 FP32 阶段 | 沿用 [MHC §5](MHC.md#5-拒绝环境与认证方法) 的有限域、立即拒绝与认证规则 |
| 最终 q | 沿用 FP8 点积输出域，可成功产生 BF16 Inf/NaN |
| 最终 kv | 沿用 RMSNorm 转换规则，可成功产生 BF16 Inf，不产生成功 NaN |

外部参数完整预检后才求值；中间值生成后检查，不追溯为外部参数错误，不钳位或回退。最终结果不另筛有限性，下游自行规定输入域。普通/观测顺序一致，任一阶段失败均不交付任一支路结果。[组合]

## 3. Python 参照

`ref/attention_projection.py` 提供同参数入口：[组合]

```text
attention_projection(input_bf16, wq_a, q_norm_weight_bf16,
                     wq_b, wkv, kv_norm_weight_bf16) -> AttentionProjectionOutput
trace_attention_projection(...) -> AttentionProjectionTrace
```

不可变 `AttentionProjectionOutput` 含原始位 tuple `q_bf16`、`kv_bf16`；不可变 `AttentionProjectionTrace` 含 `output` 及以下原始位 tuple：[组合]

| 字段 | 内容 |
| --- | --- |
| `q_a_codes`、`q_a_scales` | wq_a 实际量化结果，长度 D、D/32 |
| `q_a_bf16`、`qr_bf16` | 第一投影及 q_norm 输出，各 R |
| `q_b_codes`、`q_b_scales` | qr 重新量化结果，长度 R、R/32 |
| `kv_codes`、`kv_scales` | wkv 实际量化结果，长度 D、D/32 |
| `kv_projected_bf16` | wkv 输出，长度 L |

普通/trace 共核心，仅记录实际组件边界，不重建点积、量化或 RMSNorm 内部轨迹；最终 q/kv 只在 output 保存，qr 不是普通结果。[组合]

先检查全部形状与元数据，再对所有外部序列及矩阵载荷取不可变快照并完整验证，包含后执行的 KV 支路；之后才求值。矩阵类型复用 COMPUTE §9，norm 参数检查沿用 MHC。预检不构造占位中间输入、不提前量化或归一化；可复用必要私有检查，求值可再次检查快照，不修改旧 oracle。[组合]

类型、形状、编码错误沿用 `TypeError`/`ValueError`，运行期数值域及认证异常向上传播。输入不变，失败不返回部分结果/trace；不保证并发修改或自定义序列主动修改其他对象的一致性。环境取上游共同约束：硬件异常须屏蔽；结果不依赖舍入与 FTZ/DAZ，控制位不变、已有 sticky 不清除，允许 MHC Decimal 实现新增 sticky，不承诺完整 MXCSR 不变。[组合]

## 4. C++ 生产接口

公共头 `include/df/core/attention_projection.h`，入口归 `df::core`、库为 `df_core`，消费者仅依赖公共头和生产库；矩阵核心归 `df_quant`：[生产]

```text
void attention_projection(span<const uint16_t> input,
                          AttentionProjectionParams params,
                          AttentionProjectionWorkspace work,
                          span<uint16_t> q_out, span<uint16_t> kv_out);
```

`AttentionProjectionParams` 为按值传递的非拥有描述符，含 `df::quant::Fp8Matrix wq_a/wq_b/wkv` 及只读 BF16 span `q_norm_weight`、`kv_norm_weight`。BF16/FP32 原始位使用 `uint16_t`/`uint32_t`；q_out 至少 A*L、kv_out 至少 L，变长存储均由调用方拥有：[生产]

| 工作区字段 | 类型与有效容量 |
| --- | --- |
| `q_a_linear`、`q_b_linear`、`kv_linear` | COMPUTE §9 的 `Fp8LinearWorkspace`，输入长度分别 D、R、D |
| `q_norm`、`kv_norm` | MHC 的 `RmsNormWorkspace`，归一化长度 R、L |
| `q_a_bf16`、`qr_bf16` | 各 R 个 BF16 |
| `kv_projected_bf16` | L 个 BF16 |
| `q_bf16`、`kv_bf16` | A*L、L 个 BF16，暂存两支路结果 |

工作区不跨阶段复用，各 span 可有多余容量，仅写有效前缀。两支路均先写暂存区，全部成功后才提交 q_out/kv_out。[生产]

### 4.1 联合预检与提交

按值快照描述符，借用载荷全调用期稳定有效，不复制完整权重。先检查全部元数据、固定形状、容量、计数乘法、字节数、地址范围及存储分离，再完整检查外部编码，最后求值或写工作区；包含晚行权重/scale、norm 及 KV 支路，不预检尚未生成的中间值。[生产]

有效工作区写前缀两两分离，并与全部只读材料和完整正式输出/观测 span 分离。q_out、kv_out 及各观测 span 的完整范围互不重叠，其有效写前缀与只读材料分离。只读材料可共享、精确相邻合法；工作区无效尾部不写也不作为写区。不支持原地输出或按阶段生命周期复用存储，规则适用于跨 Q/KV 支路。[生产]

外部参数错误（含尺寸/字节计数溢出）抛 `std::invalid_argument`，全部调用方存储不变。运行失败沿用上游异常；中间非有限拒绝为 `std::invalid_argument`，MHC 认证与定宽资源异常类别不变。运行失败仅有效工作区可变，只读材料和完整输出/观测范围不变。全部可失败操作结束后，以不再失败的复制统一提交结果与观测；不承诺并发观察下的事务原子性。[生产]

### 4.2 观测、资源与环境

私有 `df::core::detail::trace_attention_projection` 与普通入口共核心，沿用正式输出与工作区，额外按值接收观测描述符。其 byte/BF16 span 字段及最小容量见 §3 边界表，只写有效前缀、尾部不变；最终 q/kv 不重复存储。观测联合预检，成功后从同次工作区复制，不重算或调用上游完整 trace。[生产]

成功数值路径无动态分配，私有自动存储有界且不随矩阵尺寸增长；异常对象运行库分配不计入。硬件异常须屏蔽；普通/观测在外部拒绝、运行失败和成功下均保持完整 MXCSR，结果不依赖舍入及 FTZ/DAZ；需组合级证据，不从上游外推，也不外推给 Python。[生产]

## 5. 真实权重绑定与验证路由

`tools/ckpt_attention_projection.py` 固定绑定 `layers.0.attn` 的 wq_a/wq_b/wkv 全部权重与 scale，以及 q_norm/kv_norm weight。依 [MODEL §2.1](MODEL.md#21-权重分量格式表) 和 checkpoint 实际 dtype/shape 消费 E4M3FN、E8M0、BF16 原始位；不得把 norm 字节当 FP32 或静默转换不符 dtype。复用清点、限界读取及只读映射，不新增生产加载器或 pack 格式。[组合]

独立核对名称、dtype、shape、字节长度和读取区间绑定，不以被测选择器重算为证据；报告保留快照、源码/执行器、完整载荷及输入指纹。可复现人工有限 BF16 输入经过完整两支路，全部输出与 §3 边界对照参照：有限值/Inf 按位、NaN 按 COMPUTE 分类比较。缺权重、读取/协议/执行器故障非零退出，不 skip。[组合]

参照以独立期望验证新增布局、接线与转换，生产直接对照参照；小尺寸探针只能经测试私有形状入口复用组合核心。验收方法与证据见 P0038；覆盖与复现路由见页首。[组合]

## 6. 输出投影输入、分组与输出

本节及后续章节只定义逆 RoPE 后输出投影，与 §1～§5 的前投影分别适用。D、A、L、G、R 分别为 [MODEL §1](MODEL.md#1-概览) 的隐藏维度、注意力头数、head_dim、o_groups、o_lora；令 K=A*L/G、M=G*R。此处 R 专指输出低秩维度，不是前投影 §1 的 Q 低秩维度。组合入口固定单 token、单进程完整模型形状，不接受 head 分片、维度配置或 batch。[官方][CPU]

| 材料 | 布局及编码 |
| --- | --- |
| `input_bf16` | A*L 个有限 BF16 原始位，`[head,channel]` 行连续；视为已完成逆 RoPE |
| `wo_a` | G 组 `[R,K]` 有限 BF16 权重，`[group,row,column]` 行连续，来自官方转换阶段 |
| `wo_b` | `[D,M]` E4M3FN 权重及 `[D/32,M/32]` E8M0 scale，遵循 [COMPUTE §9](COMPUTE.md#9-单-token-fp8-矩阵投影) |
| `output_bf16` | D 个 BF16 原始位，不作残差或 mHC 包装 |

输入只按连续区间重解释为 `[G,K]`：组 g 消费 `input_bf16[g*K:(g+1)*K]`，权重索引为 `(g*R+r)*K+j`，组输出索引为 `g*R+r`。不跨组收缩，不转置或重新排列 head。接口不执行逆 RoPE，不检查输入的位置来源，不把人工输入称为真实 attention 激活。[官方][CPU]

## 7. 输出投影 BF16 分组收缩与组合数值域

### 7.1 独立分组收缩

`Bf16GroupedMatrix(g,n,k,weight_bf16)` 描述 g 组 `[n,k]` 行连续 BF16 权重。g、n、k 为正整数，输入与权重长度精确为 g*k、g*n*k，输出长度 g*n；无 stride、bias、转置、广播、尾块或 batch。此独立单向量入口允许小尺寸验证，不是通用 GEMM 框架；组合强制 g=G、n=R、k=K。[CPU]

输入与全部权重必须为有限 BF16。拓宽为 FP32 位采用 `bf16_bits << 16`；逐乘积与逐累加的 R32、渐进下溢、零符号规则沿用 [ROUTER §2](ROUTER.md#2-运算与舍入)，末端转换沿用 [QUANT](QUANT.md) 的 FP32→BF16 RNE：[CPU]

```text
for group in increasing g order:
    for row in increasing n order:
        acc = +0
        for column in increasing k order:
            product = R32(widen(input[group*k+column]) *
                          widen(weight[(group*n+row)*k+column]))
            require_finite(product)
            acc = R32(acc + product)
            require_finite(acc)
        accumulator_bits[group*n+row] = acc
        output_bf16[group*n+row] = RNE_BF16(acc)
```

每次乘法、加法独立舍入，不融合乘加、不树形归约、不以精确总和替代逐步和。任何乘积或前缀和非有限立即失败，不允许后续抵消挽救。有限 FP32 最终值转 BF16 可产生 Inf，独立分组入口允许该结果，不产生成功 NaN；不钳位，也不为下游预设更窄输出域。BF16 权重不得重新量化为 FP8。[CPU]

### 7.2 两级组合

```text
middle = bf16_grouped_linear(input_bf16, wo_a)
output = fp8_linear(middle, wo_b)
```

`middle` 按组顺序拼接，实际 BF16 位直接交给 `fp8_linear`，由其执行一次完整 M 维输入的动态量化。不得传递未落 BF16 的 FP32 累加值、复用其他激活编码或以各组分别调用 `wo_b` 再合流替代跨组矩阵。[官方][CPU]

| 边界 | 行为 |
| --- | --- |
| `wo_a` 的 FP32 乘积或前缀和 | 非有限立即运行失败，依 §7.1 |
| `middle` 进入 `wo_b` | BF16 Inf 按 ACTQUANT 有限输入域拒绝，属于组合运行失败 |
| 最终 `output` | 沿用 FP8 矩阵输出域，可成功产生 BF16 Inf/NaN；不另筛有限性 |

外部参数完整预检后才求值；中间值只在生成后检查，不追溯为外部参数错误。普通与观测采用相同顺序；任一阶段失败均不交付结果或观测。CPU 归约不推定官方 GPU 的归约、融合、cast 或 FTZ 逐位等价。[CPU]

## 8. 输出投影参照、生产与存储

### 8.1 Python 参照

`ref/bf16_grouped_linear.py` 提供描述符及独立入口，`ref/attention_output_projection.py` 提供固定模型组合：[CPU]

```text
bf16_grouped_linear(input_bf16, matrix) -> tuple[int, ...]
trace_bf16_grouped_linear(input_bf16, matrix) -> Bf16GroupedLinearTrace
attention_output_projection(input_bf16, wo_a, wo_b) -> tuple[int, ...]
trace_attention_output_projection(input_bf16, wo_a, wo_b) -> AttentionOutputProjectionTrace
```

独立 trace 为不可变对象，含 `output_bf16` 与长度 g*n 的 FP32 原始位 tuple `accumulator_bits`。组合 trace 含最终 `output_bf16` 及以下原始位 tuple：[CPU]

| 字段 | 类型与长度 |
| --- | --- |
| `wo_a_accumulator_bits` | FP32，M |
| `wo_a_bf16` | BF16，M |
| `wo_b_codes`、`wo_b_scales` | E4M3FN、E8M0 字节，M、M/32 |

普通与 trace 共核心，只记录实际行累加结果和组件边界，不重算、不构造完整乘积/前缀和轨迹。组合在同次分组求值中取得累加结果，`wo_b` 复用既有 FP8 矩阵实际量化与求值，不复制数值核心。[CPU]

先检查全部元数据、形状与序列类型，再对输入及两级权重/scale 取得不可变快照并完整验证编码，之后才求值。组合预检包含晚组、晚行及尚未执行的 `wo_b`；不构造占位中间输入来调用量化。BF16 序列只收一维整数原始位，不收 bool、浮点、隐式 flatten 或广播；形状整数也不收 bool。类型错误为 `TypeError`，形状、长度、编码位宽、非有限外部输入及运行期数值域失败为 `ValueError`，不返回部分结果。输入不变，不保证并发修改或自定义序列主动修改其他对象时的一致性。[CPU]

数值仅用标准库整数位运算及已验证的舍入原语，不经宿主浮点或 Decimal，不初始化官方 Torch/CUDA。成功及约定拒绝路径均不读写浮点环境、保持完整 MXCSR，结果不依赖调用方舍入和 FTZ/DAZ；新增入口须独立取得相应证据，不能继承 router 整条含非线性路径的环境保证。[CPU]

### 8.2 C++ 生产接口与容量

两个入口归 `df::core`、库为 `df_core`，公共头分别为 `include/df/core/bf16_grouped_linear.h` 与 `include/df/core/attention_output_projection.h`。BF16/FP32 原始位分别为 `uint16_t`/`uint32_t`，尺寸为 `size_t`：[生产]

```text
struct Bf16GroupedMatrix {
    size_t g, n, k;
    span<const uint16_t> weight_bf16;
};
struct Bf16GroupedLinearWorkspace {
    span<uint32_t> accumulator_bits;
};
void bf16_grouped_linear(span<const uint16_t> input,
                         Bf16GroupedMatrix matrix,
                         Bf16GroupedLinearWorkspace work,
                         span<uint16_t> out);

struct AttentionOutputProjectionParams {
    Bf16GroupedMatrix wo_a;
    df::quant::Fp8Matrix wo_b;
};
struct AttentionOutputProjectionWorkspace {
    Bf16GroupedLinearWorkspace wo_a;
    span<uint16_t> wo_a_bf16;
    df::quant::Fp8LinearWorkspace wo_b;
    span<uint16_t> result_bf16;
};
void attention_output_projection(span<const uint16_t> input,
                                 AttentionOutputProjectionParams params,
                                 AttentionOutputProjectionWorkspace work,
                                 span<uint16_t> out);
```

描述符按值快照，借用载荷在全调用期稳定有效，不复制完整权重；全部变长存储由调用方拥有。独立工作区 `accumulator_bits` 与 out 至少 g*n 个元素。组合中分组工作区、`wo_a_bf16` 至少 M，FP8 工作区依 COMPUTE §9 取输入长度 M，`result_bf16` 和 out 至少 D。每个写入角色仅写自己的有效前缀；全部有效写前缀并集之外的字节不变。工作区无效尾部若承载另一角色的合法有效写前缀，可随该角色改变，不承诺每个工作区尾部独立不变；out/观测尾部由 §8.3 的完整范围分离规则保护。各工作区有效写前缀不跨阶段重用。[生产]

### 8.3 联合预检与失败提交

检查顺序为元数据、固定组合形状、元素计数与字节数乘法/地址溢出、全部容量和区间分离，然后完整检查外部编码，最后计算或写工作区。只读输入长度精确符合 §6/§7；对所有计数链逐步检查，不在溢出后继续构造 span。组合不预检尚未生成的中间值。[生产]

有效工作区写前缀两两分离，且与全部只读材料及完整 out/观测 span 分离。out 与各观测 span 的完整范围互不重叠，其有效写前缀与只读材料分离。只读区可共享，精确相邻允许，工作区无效尾部不作写区；不支持原地输出或生命周期重叠复用。所有约定参数错误（含计数溢出）抛 `std::invalid_argument`，全部调用方存储不变。[生产]

独立分组入口先在工作区完成所有行的 FP32 求值；每步有限检查失败抛 `std::invalid_argument`，不得提前写 out 或观测。全部求值成功后，执行不会失败的 BF16 转换与结果/观测复制。组合以自身工作区接收分组结果，再以 `result_bf16` 接收 `wo_b` 结果；中间 Inf 拒绝同为 `std::invalid_argument`，继承上游异常时不改写其类别。运行失败仅允许有效工作区改变，只读材料与完整 out/观测范围不变。全部可失败操作结束后才统一交付结果与观测，不承诺并发观察下的事务原子性。[生产]

### 8.4 观测、资源与环境

私有 `df::core::detail::trace_bf16_grouped_linear` 与 `trace_attention_output_projection` 沿用对应公开参数，并额外按值接收观测描述符。独立观测仅含 g*n 容量的 FP32 `accumulator_bits` span，最终 BF16 由 out 接收；组合观测字段、类型和最小容量见 §8.1 表。全部联合预检，成功后从同次工作区复制，仅写有效前缀，最终结果不重复存储。[生产]

成功数值路径无动态分配，私有自动存储有界、不随矩阵尺寸增长；异常对象的运行库分配不计入。直接复用既有整数 FP32 乘加与 BF16 RNE，不调用 router 管线或复制量化核心。普通/观测的成功、外部拒绝与运行失败均保持完整 MXCSR，结果不依赖舍入和 FTZ/DAZ；以新增入口证据验证，不从组件外推。[生产]

## 9. 输出投影真实权重转换与验证路由

`tools/ckpt_attention_output_projection.py` 固定 `layers.0.attn`，消费原始 checkpoint 的以下四个张量。格式依据 [MODEL §2.1](MODEL.md#21-权重分量格式表) 与 `tools/ckpt_inventory.py`；B 为该快照的 FP8 权重二维块边长，不取官方转换器其他可接受布局扩大本项范围：[官方][CPU]

| 张量后缀 | shape | 存储 dtype |
| --- | --- | --- |
| `wo_a.weight` | `[M,K]` | F8_E4M3 |
| `wo_a.scale` | `[M/B,K/B]` | F8_E8M0 |
| `wo_b.weight` | `[D,M]` | F8_E4M3 |
| `wo_b.scale` | `[D/B,M/B]` | F8_E8M0 |

按名称、dtype、shape、字节长度及限界读取区间独立校验，不能以被测选择器重算作为绑定证据。注意 `wo_a` 的存储 FP8 与运行时 BF16 不同：其 scale 在转换阶段被消费，不因 inventory 的运行时标记不同而错选、拒绝正确原始张量或把源字节当 BF16。[CPU]

`wo_a` 先按二维块 scale 完成 FP8→FP32 乘 scale，再落 BF16；复用 [QUANT §4](QUANT.md#4-反量化-api-与布局) 的 BF16 输出契约及 [QUANT §7](QUANT.md#7-给定-scale-的生产-scalar-反量化) 的同契约生产能力，不复制转换数值核心。转换保持 `[M,K]` 的行顺序，仅重解释为 `[G,R,K]`，转换后完整载荷须为有限 BF16。独立校验源字节及二维块映射，生产转换结果直接对照已验证的反量化参照，比较完整 BF16 原始位；不得只比较原始指纹、两侧共用未核验转换载荷或把转换成功当作收缩验收。转换后的同一份已核验载荷可复用于多个投影执行器，不写回原 checkpoint，不新增 pack 或生产加载器。[CPU]

可复现人工有限 BF16 输入经完整组合，与 §8.1 参照比较完整输出及全部边界；有限值、零、Inf 按位，最终 NaN 按 COMPUTE 分类比较。报告保留快照/分片身份、源码/执行器身份、输入配方与指纹、原始与转换后载荷指纹、绑定/转换比较、阶段比较、退出状态及 stdout/stderr；运行前后核对身份稳定。缺权重、转换不一致、读取/协议/执行器故障均非零退出，不 skip。[CPU]

分组参照以独立精确算术核对新归约与落点，组合参照以独立布局/接线期望核对实际组件结果；生产分别直接对照对应上一级参照。小尺寸组合探针只能经测试私有形状入口复用核心，不代替固定完整模型形状和真实权重验收。旧反量化、激活量化、FP8 点积与矩阵证据继承，仅补新增接线及实际修改影响；具体验收与成本控制见 P0039。[CPU]

输出投影的参照、生产与真实权重入口分别在 MODEL §4 登记覆盖，在 BUILD §7 登记可运行入口，路由见页首；实施与验收证据归 P0039，不由接口定义或合成验证推定真实权重验收、完整 attention、真实模型激活或官方 GPU 等价。[CPU]
