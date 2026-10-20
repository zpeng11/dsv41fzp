# ATTENTION_PROJECTION — 单 token RoPE 前投影契约

本页定义新增组合规则；选择理由见 [D0030](../plan/decisions/d0030-attention-projection-composition.md)，验收归 [P0038](../plan/p0038-attention-projection-closure.md)。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:640–644,700–707,765–774`；**[组合]** 为 CPU 组合约束；**[生产]** 为 C++ 存储与环境约束。模型常量与 dtype 见 [MODEL](MODEL.md)，环境引用 [BUILD §1](BUILD.md#1-支持环境) ENV-A。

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

参照以独立期望验证新增布局、接线与转换，生产直接对照参照；小尺寸探针只能经测试私有形状入口复用组合核心。覆盖边界统一见 [MODEL §4](MODEL.md#4-精确性链条)，复现见 [BUILD §7](BUILD.md#7-测试清单)，验收方法与证据见 P0038。[组合]
