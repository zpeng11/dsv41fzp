# FFN — 路由、专家、MoE 与 FFN 子层

单 token 的主干 MoE 路由、FP4 routed 专家、FP8 共享专家、MoE 合流与 FFN 残差子层的 CPU 数值契约。模型常量（激活专家数、温度、防零项、缩放、SwiGLU 钳位）只见 [MODEL §3.5](MODEL.md#35-路由srccore)；格式、激活量化与分组点积见 [QUANT](QUANT.md)；mHC 与 RMSNorm 见 [BLOCK](BLOCK.md)。`R32` 与特殊值规则沿用 QUANT §3。本页数字均为规格或算术约束，不是性能测量。

**来源**：**[代码]** 官方只读镜像 `model.py:809–827`（路由）、`model.py:830–851`（专家）、`model.py:875–904`（MoE 合流）、`model.py:988–994`（FFN 子层）、`kernel.py:478–484,550–557`；**[CPU]** 本项目选择。

## 1. 路由

```text
for each expert row i:
    linear[i]    = sequential R32 dot(widen(input), widen(gate[i]))   # K 递增，逐步 R32
    temp[i]      = R32(linear[i] / model_temperature)
    softplus[i]  = temp[i] if above_softplus_threshold(temp[i])
                   else R32(log(1 + exp(temp[i])))
    score[i]     = R32(sqrt(softplus[i]))
    selection[i] = R32(score[i] + chosen_bias[i])
indices     = top model_topk rows by descending selection, ties by ascending index
selected    = score[indices]                       # 不含 bias
denominator = R32(sequential R32 sum(selected) + R32(model_routing_epsilon))
weights[t]  = R32(R32(selected[t] / denominator) * model_route_scale)
```

- Gate 为行连续 N×K BF16，bias 为 N 个有限 FP32。`image_token` 为真且提供视觉 bias 时用视觉 bias，否则用普通 bias；两份都提供时都要校验。[代码][CPU]
- 投影不重排归约、不融合乘加；投影乘积、累加与加 bias 后的选择分数都要求有限，出现非有限即拒绝，不靠后续抵消挽救。[CPU]
- softplus 保留 PyTorch 算子的严格阈值分支；非线性为实数函数一次正确舍入，sqrt 消费已舍入的 softplus，不能合并为一次舍入。bias 只参与选择，权重来自未加 bias 的 score。[代码][CPU]
- top-k 数值比较，正负零同分，同分编号升序；返回顺序就是归一化求和顺序。这不推定官方 `torch.topk` 平局或 GPU 归约行为。[CPU]
- **正确舍入的认证**：softplus 用稳定形式 `max(x,0)+ln(1+exp(-|x|))` 外向区间包围，两端 FP32 RNE 同码才返回；`x ≤ −128` 时直接得到正零（`softplus(x) < exp(−128) < 2^−150`）。Python 参照用 Decimal 从 192 位十进制精度翻倍到 3072 位；C++ 用私有定宽整数（exp 级数与几何余项、atanh 级数包围 log1p），从 192 位二进制小数翻倍到 12288 位。预算耗尽即失败，这是资源上限，不是数值容差。sqrt 用整数平方根与精确中点比较。[CPU]

## 2. FP4 routed 专家与 SwiGLU

```text
(codes, scales) = act_quant(input_bf16)
gate  = widen(linear_bf16(codes, scales, w1))      # w1/w3 共享同一套激活编码
up    = widen(linear_bf16(codes, scales, w3))
gate  = min(gate, limit)
up    = clamp(up, -limit, limit)
silu  = R32(gate / (1 + exp(-gate)))               # 实数函数一次正确舍入
gated = R32(silu * up)
weighted    = gated if route_weight is None else R32(route_weight * gated)
hidden_bf16 = RNE_BF16(weighted)
out = linear_bf16(act_quant(hidden_bf16), w2)
```

- 矩阵为逐行连续 packed E2M1 与逐行 E8M0 scale（QUANT §5），w1/w3 为 H×D，w2 为 D×H；D、H 为 32 的正整数倍。`linear_bf16` 为 QUANT §8 的 FP4 专家线性层，每个线性层保留 BF16 落点。[CPU]
- 非对称钳位、路由权重在 w2 之前、最后转回输入 dtype 的顺序来自官方；禁止把权重移到 w2 之后、提前 BF16 或跨步融合。[代码]
- SiLU 不是 exp/add/div 各自舍入。`gate ≤ −128` 直接得到负零。Python 参照用 Decimal 区间认证（192～3072 位）；生产 SiLU 只覆盖钳位后的有限域，用构建期生成的全域表实现（`tools/gen_silu_table.py`，生成物不入库）。[CPU]
- 特殊值：clamp 传播 NaN；gate 的 +Inf 被钳位、−Inf 保留，up 的两种 Inf 都被钳位；SiLU 对 NaN 与 −Inf 得 NaN；零乘 Inf 得 NaN。只有原始输入与 hidden（第二次量化入口）要求有限，能被钳位恢复的投影 Inf 不提前拒绝；w2 输出的 Inf/NaN 是合法结果。[CPU]

## 3. FP8 共享专家

与 §2 相同的流水，`route_weight` 完全省略（不是乘以 1），三个线性层改为 QUANT §8 的 FP8 矩阵线性层：E4M3FN 权重 `[N,K]`，E8M0 scale `[N/32,K/32]`，输出行 r 的第 j 块用 `scale_b[(r//32)*(K//32)+j]`。D、H 为 32 的正整数倍。依据 `model.py:27–30,181–205,225–233,830–851,886–904` 与 `kernel.py:227–307`。[代码][CPU]

## 4. routed 聚合与完整 MoE

```text
(indices, weights) = route(input, gate, bias, ...)
routed = D copies of +0
for (index, weight) in pairs sorted by ascending expert index:
    routed[j] = R32(routed[j] + widen(expert(input, experts[index], weight)[j]))
shared = shared_expert(input, shared_w1, shared_w2, shared_w3)
merged[j] = R32(routed[j] + widen(shared[j]))
output[j] = RNE_BF16(merged[j])
```

- 编号与权重始终配对，按全局专家编号递增累加，不按 top-k 返回次序；每个专家只求值一次。聚合不再乘权重（已在专家内部 w2 之前应用）。[代码][CPU]
- routed 部分和保持 FP32，加入共享专家的 BF16 输出后才转换一次 BF16。逐步 RNE 与编号顺序是确定性 CPU 规范，不推定官方 GPU 或多进程 all-reduce 的逐位行为。[代码][CPU]
- 全部 routed 专家采用共同 H，与共享专家相同；专家表按全局编号组织，长度等于 Gate 行数，全部专家（含未选中的）在求值前校验。只有一个共享专家。[CPU]
- 累加器初值为正零；精确抵消与异号零相加得正零，同号负零相加保持负零。[CPU]

## 5. FFN 残差子层

以 H 为 mHC 残差副本数（BLOCK §1），D 为隐藏维度：

```text
next_pre, post, comb = hc_mixes(residual, hc_params)
collapsed  = hc_pre(residual, incoming_pre)
normalized = rms_norm(collapsed, norm_weight)
moe_output = full_moe(normalized, moe_params)
output     = hc_post(moe_output, residual, post, comb)
return output, next_pre
```

- 残差为 `[H,D]` 行连续 BF16，`incoming_pre` 为 H 个有限 FP32（由上游子层给出，不强制 one-hot 或归一化）。本次折叠只用 `incoming_pre`，当前算出的 `next_pre` 交给下一子层，不回灌。[代码]
- `collapsed`、`normalized`、`moe_output` 均为各组件的正式 BF16 结果，不旁路舍入落点；post 使用原始输入残差与当前混合系数。[代码]
- 中间值在进入下一组件时按其输入域检查：`collapsed` 与 `normalized` 须有限；`moe_output` 允许 MoE 成功产生的 Inf/NaN，但在进入 `hc_post` 时被拒绝。最终输出可以是 BF16 Inf，不额外做有限性筛选。[CPU]

## 6. 实现

- **Python 参照**：`ref/router.py`、`ref/expert.py`（含 `swiglu`）、`ref/shared_expert.py`、`ref/moe.py`（routed）、`ref/full_moe.py`、`ref/ffn.py`。各有 `trace_*` 入口与普通入口共用核心。
- **C++**：`df::quant::swiglu` / `expert` / `shared_expert`（`include/df/quant/`），`df::core::route` / `routed` / `full_moe` / `ffn`（`include/df/core/`）。调用方提供全部张量存储，默认串行成功路径无动态分配；纯整数数值路径，不读写调用方浮点环境，完整 MXCSR 不变。
- **FP4 专家行并行**（P0082）：`src/quant/expert.cpp` 的普通与 construction-bound 投影共用连续输出行分片；行内分别复用 `expert_grouped_dot` 与 `detail::expert_grouped_dot_core`，归约、scale 与 BF16 落点不变。worker 只共享只读输入并写各自输出行，不复制权重；启用时系统线程创建可分配资源，每次投影返回前回收，创建不足的分片由调用线程计算。运行时开关与 worker 配置见 [BUILD §3](BUILD.md#3-命令)。
- **环境**：Python 参照的输出不依赖调用方舍入模式与 FTZ/DAZ，要求硬件异常屏蔽；Decimal 可能新增 sticky 异常位，不承诺完整 MXCSR 不变。生产 C++ 在 [BUILD §1](BUILD.md#1-支持环境) ENV-A 上保持完整 MXCSR。
- **独立期望**：Fraction 精确运算、Taylor 级数与保守余项、FP32 格点搜索；不调用被测的 exp/ln/sqrt 或舍入 helper。生产 SwiGLU 穷举全部 BF16 gate 编码对照参照。
