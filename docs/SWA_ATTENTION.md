# SWA_ATTENTION — 显式窗口快照上的单 token 注意力组合契约

本页是 [P0042](../plan/p0042-swa-attention-closure.md) 的唯一组合契约，选择理由见 [D0034](../plan/decisions/d0034-swa-attention-composition.md)，审议与交付状态只在 P/D。**[官方]** 指只读镜像 `inference/model.py:410–426,680–720,765–789` 与 `kernel.py:74–91,98–124` 的阶段及窗口排列；**[组合]** 为本项目 CPU 接口和衔接规则，**[生产]** 为 C++ 存储保证。模型参数唯一来源为 [MODEL §1、§2.4～§2.5](MODEL.md#1-概览)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；以下尺寸为规格，不是性能测量。既有组件内部算术不在本页重述，也不由 CPU 组合推定官方 GPU 逐位等价。

## 1. 输入与结果

D、A、L、W、C 分别取 MODEL 的隐藏维度、注意力头数、head_dim、SWA 窗口与上下文上限。只处理单 token、完整模型 heads/channels 的纯 SWA 主体；正逆旋转固定使用 [ROPE §1](ROPE.md#1-固定配置与布局) 的 base 配置，不接收 profile、layer id、外部索引或维度旋钮。[组合]

令当前位置为整数 `0 <= p < C`，历史行数 `h=min(p,W-1)`，本次窗口行数 `n=h+1`。[组合]

| 材料 | 布局与语义 |
| --- | --- |
| `input_bf16` | D 个有限 BF16 原始位，视为已完成 attn_norm |
| `history_bf16` | 精确 h*L 个有限 BF16 原始位，按 `[row,channel]` 行连续；行 i 对应位置 `p-h+i`，最老在前 |
| 前投影参数 | 沿用 [ATTENTION_PROJECTION §1](ATTENTION_PROJECTION.md#1-输入与输出) 的 wq_a、q_norm、wq_b、wkv、kv_norm |
| 输出投影参数 | 沿用 [ATTENTION_PROJECTION §6](ATTENTION_PROJECTION.md#6-输出投影输入分组与输出) 的 BF16 wo_a 与 FP8 wo_b |
| `sink_bits` | A 个有限 FP32 原始位，沿用 [SPARSE_ATTENTION §1](SPARSE_ATTENTION.md#1-输入边界与索引) |
| `hidden_bf16` | D 个 BF16，完整输出投影之后，尚未做 mHC 残差回写 |
| `current_kv_bf16` | L 个 BF16，本次实际消费的已旋转、量化回写后的当前 KV 行 |

历史行视为在各自绝对位置、同一层及参数下生成的 base RoPE 与 SWA 量化回写逻辑值；本入口检查长度与有限编码，不证明历史来源或重算其投影、旋转、量化。调用方负责这些语义前提。历史为空仅在 p=0 合法，不接受任意缺失的早期历史。[组合]

两个正式结果共同成功交付。下一步仍由调用方管理历史：将本次 current_kv 追加后仅保留最近 W-1 行。本入口不保留跨调用状态、不修改输入历史，也不返回或拥有长期缓存。输出投影的合法 Inf/NaN 不另筛除；成功返回的 current_kv 必须有限，原因见 §3。[组合]

## 2. 窗口与候选槽

窗口快照在调用内部组装为 `window = history ++ [current_kv]`，行号为 `0..n-1`，当前行固定为 h。候选由 p 派生，调用方不另给选择器：[官方][组合]

| 位置 | 候选槽数 S | 按槽顺序的 indices |
| --- | --- | --- |
| p=0 | 1 | `[0]` |
| 0<p<W-1 | W | `[-1]` 重复 `W-1-p` 次，然后接 `[0,1,...,p]` |
| p>=W-1 | W | `[0,1,...,W-1]` |

p=0 对应官方单 token 起始分支；p>0 对应先写当前环形槽、再从最老槽开始列举的 decode 分支。将有效环形槽映射为时间序行号只改变寻址，不改变槽数、无效槽位置或有效值的遍历次序。所有窗口行恰好消费一次，当前行为最后一个有效候选；不引入压缩或全局候选。[官方][组合]

块宽 b 与尾块补位沿用 [SPARSE_ATTENTION §2](SPARSE_ATTENTION.md#2-数值阶段)，`B=ceil(S/b)`。前置无效槽是正式候选的一部分，不等于最后一块的隐式补位。不能将未满窗口压紧为 n 个槽、把无效槽挪到尾部或重排有效行：它们可能改变在线归约的分块及舍入路径；仅候选集合相同不构成逐位等价。也不因跳过全无效块而改变约定观测。[组合]

## 3. 数值接线与失败域

以下各值均为同次实际计算结果，不保留高精度旁路，也不重算上游结果：[官方][组合]

```text
projected_q, projected_kv = attention_projection(input, projection_params)
rotated_q, rotated_kv     = rope_qkv(p, base, projected_q, projected_kv)
kv_codes, kv_scales       = act_quant(rotated_kv)
current_kv               = dequantize_swa(kv_codes, kv_scales, output=bf16)
window                   = history ++ [current_kv]
indices                  = §2 的候选
attention                = sparse_attention(rotated_q, window, n, indices, sink)
inverse                  = rope_attention_inverse(p, base, attention)
hidden                   = attention_output_projection(inverse, output_params)
return hidden, current_kv
```

当前 KV 回写覆盖整个旋转后向量，含 RoPE 尾部；量化分组、scale 与编码只引用 [ACTQUANT §2～§3](ACTQUANT.md#2-输入输出与失败)，反量化和 BF16 落点只引用 [QUANT §4、§7](QUANT.md#7-给定-scale-的生产-scalar-反量化)。当前行不直接沿用旋转后的 BF16，也不对历史再次量化。[组合]

官方 inplace 路径在 FP8 cast 后乘回计算用 scale，再转输入 dtype；本组合消费对应的非 inplace 编码和 scale。ACTQUANT 的 scale 是可由 E8M0 精确表示的二次幂，因此存储/解码 scale 不增加舍入；FP8 解码、FP32 乘 scale 及最终 BF16 转换沿 QUANT 执行。这只确定 CPU 阶段映射，官方 cast/FTZ 等设备仲裁边界仍见 ACTQUANT §6。[官方][组合]

外部有限材料不保证组合成功；每个组件内部有限域及认证规则继续适用，中间值到达下一级时检查其输入域：[组合]

| 接缝 | 行为 |
| --- | --- |
| 前投影 Q/KV 进入正 RoPE | 投影可能合法产生的非有限值按 ROPE 的有限输入域拒绝 |
| 旋转后 KV 进入 act_quant | BF16 Inf 按 ACTQUANT 的有限输入域拒绝 |
| 旋转后 Q、历史与回写当前行进入 sparse_attention | 必须有限；所有窗口行都被选中，不能遗漏当前行检查 |
| attention 进入逆 RoPE | 最终 BF16 转换产生的 Inf 按 ROPE 拒绝 |
| inverse 进入输出投影 | 按输出投影有限输入域拒绝；wo_a 到 wo_b 的内部边界继续沿用原契约 |
| 最终 hidden | 继承输出投影成功域，允许 BF16 Inf/NaN，不额外钳位或拒绝 |

尤其不能从 act_quant 接受有限 BF16 推定其反量化回写必有限：较大幅值可能向上量化后乘 scale 溢出，QUANT 允许该反量化结果，而 sparse_attention 拒绝该被选行。因此任何成功的 current_kv 都有限；失败时不提前返回可供保存的当前行。[组合]

中间域拒绝是组合运行失败，不追溯为调用方参数错误；认证耗尽或定宽异常按上游传播，不回退、不修改旧 oracle。Python 异常类别沿各组件；C++ 统一外部拒绝见 §5.2。[组合]

## 4. Python 参照与观测

`ref/swa_attention.py` 提供同参数普通/trace 入口；矩阵描述符复用现有 FP8 与 BF16 分组矩阵类型：[组合]

```text
swa_attention(input_bf16, position, history_bf16,
              wq_a, q_norm_weight_bf16, wq_b, wkv, kv_norm_weight_bf16,
              wo_a, wo_b, sink_bits) -> SwaAttentionOutput
trace_swa_attention(...) -> SwaAttentionTrace
```

不可变 `SwaAttentionOutput` 含 `hidden_bf16`、`current_kv_bf16` 两个原始位 tuple。`SwaAttentionTrace` 含 `output` 以及下表同次边界，不另存正式结果副本；普通/trace 共用核心，仅记录实际求值与窗口装配，不调用上游完整 trace 或重建内部轨迹。[组合]

| 观测字段 | 编码、长度与含义 |
| --- | --- |
| `projected_q_bf16`、`projected_kv_bf16` | BF16，A*L、L，前投影正式结果 |
| `rotated_q_bf16`、`rotated_kv_bf16` | BF16，A*L、L，正 RoPE 正式结果 |
| `kv_codes`、`kv_scales` | E4M3FN、E8M0 字节，L、L/32，当前 KV 的实际量化产物；分组依据 ACTQUANT |
| `window_bf16` | BF16，n*L，实际交给 sparse_attention 的连续快照 |
| `indices` | 有符号整数，S，含正式无效槽 |
| `attention_bf16`、`inverse_bf16` | BF16，各 A*L，稀疏注意力输出及其逆旋转结果 |

所有编码及 position 只收非 bool 整数，序列一维、长度精确，不隐式 flatten、广播或改变 dtype。先检查全部元数据、类型与形状，再对所有外部材料取得不可变快照并完整校验，包含晚执行的输出投影权重；之后才求值。仅复用必要私有参数检查，不构造占位中间输入或提前执行组件来完成预检；既有入口可再次检查快照。[组合]

类型错误为 `TypeError`，位置、形状、长度、编码及数值域失败为 `ValueError`，认证耗尽为 `ArithmeticError`。输入不变，失败不返回部分结果或 trace；不保证并发修改或自定义序列主动改变其他材料的一致性。[组合]

环境保证采用 [ATTENTION_PROJECTION §3](ATTENTION_PROJECTION.md#3-python-参照) 与 [MHC §5](MHC.md#5-拒绝环境与认证方法) 的共同边界：硬件异常须屏蔽；结果不依赖舍入及 FTZ/DAZ，控制位不变，既有 sticky 不清除，允许上游私有 Decimal 新增硬件 sticky，不承诺完整 MXCSR 不变；调用方 Decimal context 不被污染。本组合不为增强环境承诺而重写已有参照。[组合]

## 5. C++ 生产接口与存储

公共头 `include/df/attn/swa_attention.h`，命名空间 `df::attn`、库 `df_attn`；消费已有 core/quant 公共组件，不反向增加 core 到 attn 的依赖。BF16、FP32 与量化字节分别为 `uint16_t`、`uint32_t`、`uint8_t`。[生产]

```cpp
struct SwaAttentionParams {
  df::core::AttentionProjectionParams projection;
  df::core::AttentionOutputProjectionParams output_projection;
  std::span<const std::uint32_t> sink;
};

void swa_attention(std::span<const std::uint16_t> input,
                   std::uint32_t position,
                   std::span<const std::uint16_t> history,
                   SwaAttentionParams params, SwaAttentionWorkspace work,
                   std::span<std::uint16_t> hidden_out,
                   std::span<std::uint16_t> current_kv_out);
```

参数及工作区描述符按值传递，不拥有载荷。input、history 及参数载荷长度精确；hidden_out、current_kv_out 容量分别至少 D、L，额外容量不写。current_kv_out 与本次窗口最后一行逐位一致。[生产]

### 5.1 工作区与观测

`SwaAttentionWorkspace` 的全部变长缓冲由调用方拥有；下表为各字段有效容量，下游收到相应有效前缀而非整个多余容量：[生产]

| 字段 | 类型与容量 |
| --- | --- |
| `projection` | `df::core::AttentionProjectionWorkspace`，沿用前投影完整模型容量 |
| `projected_q_bf16`、`projected_kv_bf16` | BF16 span，A*L、L；与 projection 内部暂存分离，接收其正式结果 |
| `forward_rope`、`inverse_rope` | 两份 `df::core::RopeWorkspace`，分别沿用 ROPE 正向与逆向容量 |
| `rotated_q_bf16`、`rotated_kv_bf16` | BF16 span，A*L、L |
| `kv_codes`、`kv_scales` | 字节 span，L、L/32 |
| `current_kv_bf16` | BF16 span，L，暂存回写结果 |
| `window_bf16`、`indices` | BF16 span、int32_t span，n*L、S |
| `attention` | `SparseAttentionWorkspace`，沿用 SPARSE_ATTENTION §4，以本次 S 和 B 确定容量 |
| `attention_bf16`、`inverse_bf16` | BF16 span，各 A*L |
| `output_projection` | `df::core::AttentionOutputProjectionWorkspace`，沿用完整输出投影容量 |
| `hidden_bf16` | BF16 span，D；与 output_projection 内部暂存分离，接收其正式结果 |

window 容量上界为 W*L，不随上下文位置增长。各工作区有效写前缀包括嵌套组件的全部写区，彼此分离，不按阶段生命周期复用；本项不优化暂存副本。[生产]

私有 `df::attn::detail::trace_swa_attention` 保留公共参数及两个正式输出，另按值接收观测描述符；字段、类型和有效长度逐项对应 §4 表。观测 span 允许多余容量，仅成功后从同次工作区复制有效前缀；不另接收 hidden/current_kv 副本。[生产]

### 5.2 联合预检与提交

借用载荷在整个调用期有效稳定。先检查全部位置、固定形状与历史关系、嵌套参数、容量、计数乘法、字节数、地址范围和存储分离，再完整检查全部外部编码，最后才写调用方存储或求值。所有历史行、sink、norm 和前后投影的全部权重/scale 都预检；尚未生成的中间量在实际到达下一级时检查。允许局部提取必要生产私有检查及子入口重复校验，不改变旧公开语义。[生产]

有效工作区写前缀两两分离，并与全部外部只读材料及完整正式输出/观测 span 分离。两个输出及各观测 span 的完整范围互不重叠，其有效写前缀与全部只读材料分离；只读区可共享、精确相邻合法。工作区未使用尾部不作为写区，若其中另承载其他角色的合法写前缀，可随该角色改变；下游只传有效前缀，不将多余容量扩大为其保护范围。正式输出/观测的完整范围保护各自尾部。不支持原地改历史或结果覆盖输入。[生产]

外部拒绝（含位置/历史不符、计数或地址溢出）为 `std::invalid_argument`，所有调用方存储不变。运行失败按上游传播，仅有效工作区可变；全部只读材料、两个正式输出和全部观测的完整范围保持不变。所有可失败操作完成后，才以不再失败的复制同时交付 hidden、current_kv 和观测；“同时”指异常可见性的统一提交，不承诺并发观察下原子性。[生产]

### 5.3 资源与环境

成功数值路径无动态分配；私有自动存储有界，无递归或随历史/上下文增长的自动数组，异常对象的运行库分配除外。只用调用方工作区装配窗口，不建立缓存所有权。[生产]

生产普通/观测在外部拒绝、运行失败和成功下均保持完整 MXCSR，结果不依赖舍入及 FTZ/DAZ，硬件异常须屏蔽。此为新入口的独立验收义务，不从旧组件外推，不外推给 §4 的 Python。[生产]

## 6. 固定层绑定与验证路由

固定绑定 MODEL 的 layers.0 纯 SWA 权重，前投影及 norm、输出投影及 wo_a 离线转换、sink 的读取机制分别复用 [ATTENTION_PROJECTION §5、§9](ATTENTION_PROJECTION.md#5-真实权重绑定与验证路由) 与 [SPARSE_ATTENTION §5](SPARSE_ATTENTION.md#5-固定层-sink-绑定与知识路由)。新增 `tools/ckpt_swa_attention.py` 与 `df_swa_attention_ckpt_exec` 消费完整所需载荷；不加载 attn_norm/mHC，不新增生产加载器或格式。[组合]

独立核对张量名称、实际 dtype/shape、限界读取字节、原始及转换后载荷身份；人工 input 和历史窗口共同进入同一参照/生产组合，当前 KV 从本次输入产生。比较两个正式结果及 §4 全部边界；有限值与 Inf 按位，最终 hidden 的 NaN 按 [COMPUTE](COMPUTE.md) 既有分类规则比较，不将其余阶段变成 NaN 分类例外。保存快照、源码/执行器、输入/历史/权重身份及退出状态、stdout/stderr，缺材料或执行器故障非零退出、不 skip。[组合]

独立期望验证新增回写、窗口映射和跨组件接线，生产只对照已验证的组合参照；继承旧组件证据，增量范围及错误检出清单只在 P0042。按 [D0011](../plan/decisions/d0011-doc-single-source.md)，实际交付后再在 MODEL §4 登记覆盖、BUILD §7 登记入口，不在本页保存运行计数或评审轮次；人工历史与权重组合不构成真实模型激活、跨步缓存轨迹或质量证明。
