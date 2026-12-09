# BLOCK — mHC、残差子层、Block 与多层前向

单 token 的 mHC 残差流、RMSNorm、Attention 残差子层、Engram 消费、完整 Block 与多层连续前向的 CPU 数值契约。模型常量（残差副本数、Sinkhorn 迭代数、两个 epsilon、层类型映射、Engram 尺寸）只见 [MODEL §1、§2](MODEL.md#2-结构与格式)；格式与线性层见 [QUANT](QUANT.md)；FFN 子层见 [FFN §5](FFN.md#5-ffn-残差子层)；注意力本体（SWA、ratio-1 Full/Reindex/Reuse、投影、RoPE）见 [ATTENTION](ATTENTION.md)。`R32`、BF16 转换与特殊值规则沿用 [QUANT §3](QUANT.md#3-浮点运算)。本页数字均为规格或算术约束，不是性能测量。

**来源**：**[代码]** 官方只读镜像 `model.py:281–293`（RMSNorm）、`model.py:296–365`（Engram）、`model.py:927–994`（mHC 与 Block）、`model.py:1159–1163,1251–1269`（初始 pre、逐层循环）、`kernel.py:407–474`（拆分/Sinkhorn）、`engram.py:179–184`（列序）；**[CPU]** 本项目选择。

## 1. mHC 与 RMSNorm

H 为 mHC 残差副本数（`hc_mult`），T 为 Sinkhorn 迭代数，D 为隐藏维度；残差为 `[H,D]` 行连续 BF16。`en = R32(norm_eps)` 用于 RMSNorm 与 hc_mixes，`eh = R32(hc_eps)` 用于拆分/Sinkhorn，两者取值见 [MODEL §2.8](MODEL.md#2-结构与格式)，不得混用，也不采用 RMSNorm 类构造器默认值。D 与 H*D 不超过 `2^24`，长度可精确表示为 FP32。[代码][CPU]

记号：`S(v)` 从 FP32 正零开始按索引升序逐项 `R32(acc + v[i])`；点积每项乘积先独立 `R32` 再进入 S，二维展开先行后列；均值为 `R32(S(v)/n)`，不预乘倒数；max 按数值比较、正负零相等、同值取最小索引。非线性 `rsqrt(t) = R32(1/sqrt(t))`（一次舍入，不是 `R32(1/R32(sqrt(t)))`）、`exp`、`sigmoid(t) = R32(1/(1+exp(-t)))` 均为实函数一次正确舍入；softmax 按下文多个落点执行。`B` 为 FP32→BF16。[CPU]

```text
rms_norm(X, w):                                   # w 为 BF16，精确拓宽
    mean = R32(S([R32(X[j]*X[j])]) / D)
    inverse = rsqrt(R32(mean + en))
    output[j] = B(R32(w[j] * R32(X[j] * inverse)))

hc_mixes(residual, fn, scale, base):              # fn [(2+H)*H, H*D]，scale 3，base (2+H)*H，均 FP32
    flat = residual flattened [H,D] row-major
    inverse = rsqrt(R32(R32(S([R32(flat[k]*flat[k])]) / (H*D)) + en))
    mixes[i] = R32(S([R32(flat[k] * fn[i,k]) for k ascending]) * inverse)
    pre[j]  = R32(sigmoid(R32(R32(mixes[j] * scale[0]) + base[j])) + eh)
    post[j] = R32(2 * sigmoid(R32(R32(mixes[H+j] * scale[1]) + base[H+j])))
    L[j,k]  = R32(R32(mixes[2H+j*H+k] * scale[2]) + base[2H+j*H+k])
    for row j:    m = max(L[j,:]); E[j,k] = exp(R32(L[j,k] - m))
                  C[j,k] = R32(R32(E[j,k] / S(E[j,:])) + eh)
    for column k: d = R32(S(C[:,k]) + eh); C[j,k] = R32(C[j,k] / d)
    repeat T-1 times:
        for row j:    d = R32(S(C[j,:]) + eh); C[j,k] = R32(C[j,k] / d)
        for column k: d = R32(S(C[:,k]) + eh); C[j,k] = R32(C[j,k] / d)
    return pre, post, comb = C

hc_pre(residual, pre):  output[d] = B(S([R32(pre[h] * residual[h,d]) for h ascending]))
hc_post(x, residual, post, comb):
    merged[k,d] = R32(R32(post[k] * x[d]) + S([R32(comb[j,k] * residual[j,d]) for j ascending]))
    output[k,d] = B(merged[k,d])
```

- 投影消费未归一化的 flat，归约结束后才乘 inverse；不能先归一化输入再投影。[代码]
- Sinkhorn 每个归一化阶段先由该阶段输入算出全部分母再更新元素；行和按列升序，列和按行升序。初始化是行 softmax 加 eh 后直接列归一化，不另加一次行除法。带 epsilon 的有限迭代不以「行列和精确为一」作契约。[代码][CPU]
- comb 第一维是残差源 j，第二维是输出目标 k（不是 `comb[k,j]`）。hc_pre、hc_post 的输出都落 BF16，不把 FP32 中间值直接送入下一子层。[代码]
- **有限域**：全部输入编码须有限；每一步 FP32 结果（逐项乘积、归约前缀、减 max、非线性输出）须有限，溢出或生成 NaN 即拒绝，不由后续阶段挽救；除法分母与 rsqrt 参数须正且有限；渐进下溢到次正规或带符号零合法。最终 BF16 转换可得 Inf，该 Inf 再作为本节入口输入时被拒绝。成功不产生 NaN。pre/post/comb 只验证有限与形状，不强制非负、概率和或双随机，以便受控验证。[CPU]
- **正确舍入的认证**：rsqrt 用整数/有理平方与格点中点比较；相邻正规格点中点含非一奇数因子，有限 binary32 参数不能恰落中点。exp 只在实际非正的减 max 值上求值，sigmoid 经 `exp(-|t|)` 变换；`|t| < 104` 时取 `r = |t|/256 < 13/32` 求级数，饱和界由 `sum(k=0..200, 104^k/k!) > 2^150` 得 `exp(-104) < 2^-150`。Python 参照用隔离 Decimal 外向区间，十进制精度从 192 翻倍至 3072；C++ 用定宽整数，二进制小数位从 192 翻倍至 12288，复用 `src/core/router_fixed.h` 的容量。预算耗尽即失败，这是资源上限，不是数值容差。[CPU]

## 2. Attention 残差子层

各注意力变体共用同一残差包装（`model.py:976–986`），只替换中间的注意力步：

```text
next_pre, post, comb = hc_mixes(residual, hc_attn)
collapsed  = hc_pre(residual, incoming_pre)
normalized = rms_norm(collapsed, attn_norm_weight)
hidden, attention_results = attention_step(normalized, ...)     # 未提交
output     = hc_post(hidden, residual, post, comb)
commit(state, output, next_pre, attention_results)
```

| 变体 | 注意力步与状态 | 正式结果 |
| --- | --- | --- |
| SWA | 无状态；调用方提供同层、同参数、对应位置的窗口历史，本步不修改历史 | 新残差、next_pre、current KV |
| ratio-1 Full | 持有本层进度、SWA 窗口与双路压缩历史；同次 normalized 产生新双路行、qr、检索与主注意力 | 更新后的 state、新残差、next_pre、current KV、selection（selected 与候选池） |
| ratio-1 Reuse | state 只有本层进度与 SWA 窗口；只读借用同一步 Full/Reindex 发布的共享主前缀与正式选择 | 更新后的 state、新残差、next_pre、current KV |
| ratio-2 Full | 持有本层进度、窗口、双路压缩历史与 pending；注意力只写暂存 | state、残差、next_pre、current KV、selection |
| ratio-2 Reuse | 仅本层进度与窗口；借用同组 Full 已提交主前缀与选择 | state、残差、next_pre、current KV |

注意力本体分别见 [ATTENTION §5](ATTENTION.md#5-swa-注意力)（纯 SWA）、[ATTENTION §6](ATTENTION.md#6-ratio-2-压缩注意力)（ratio-2 压缩）与 [ATTENTION §7.6](ATTENTION.md#76-跨步状态)（ratio-1 Full / Reuse 跨步状态）。

- **pre**：`incoming_pre` 为 H 个有限 FP32，由上一子层给出，不强制 one-hot、正值或归一化，不裁剪或重算。本次折叠只用 incoming_pre，本次 next_pre 交给下一子层（FFN），不回灌。post 使用原始输入残差与本次 post/comb，不另加残差。[代码]
- **BF16 落点**：collapsed、normalized、hidden 都是上游正式 BF16 结果，不保留高精度旁路。`attn_norm` 权重不是投影内部的 q_norm/kv_norm。注意力的投影、当前 KV（Full 另含新双路行、qr 与检索）必须实际消费同次 normalized，不以原始残差、collapsed 或旧输入替代。[代码][CPU]
- **数值域**：collapsed 与 normalized 按后继有限输入域检查；注意力可合法产生的 hidden Inf/NaN 在进入 hc_post 时被拒绝，属于子层运行失败，不改变注意力本体的成功域。最终残差沿 §1 的 BF16 转换可为 Inf，不额外筛除；next_pre 与 current KV 须有限。[CPU]
- **状态语义**：current KV 的值不受 hc_post 影响，但与 state 推进、选择发布一起等到整个子层成功才交付。全部可失败求值结束前不写正式 state、结果或观测；此后只执行不会失败的窗口追加/滚动、进度更新与复制。Full 以「已提交前缀加当步新行」的视图求值，新行当步可见，成功后才追加进 state。Reuse 的局部窗口只由本层正式 current KV 续接，不借源层窗口或以共享主行替代；Reuse 不生产共享主行、不运行 Indexer、不重新选槽，只读取选中的共享主行。Reindex 直接消费 Full 的正式候选池；Reuse 从正式 `selection.pool.position`、`visible_rows` 与 `selection.selected` 构造自身选择，不复制或重算选择。下游失败不回滚已成功的上游。[CPU]

## 3. Engram 消费

Engram 位于层 1、14 的 Block 之前（[MODEL §2.6](MODEL.md#2-结构与格式)），作用于整个 `[H,D]` 残差，不读写 pre（`model.py:1261–1263`）。C 为 Engram 列数，J 为单行维度，K = C*J，N = (H+1)*D。列序为 n-gram 阶数递增、同阶内 head 递增（`engram.py:179–184`）；第 c 个行号与第 c 行 E4M3FN 码 `[C,J]`、E8M0 scale `[C,J/32]` 配对，行号重复时保留各列，不排序或去重。行号只验证数量与 `[0, rows)` 范围（rows 为该层表行数），不用于取数。[代码][CPU]

```text
rows_bf16 = dequantize_engram(w_codes, scales, output=BF16)       # model.py:319–320
require_finite(rows_bf16)
kv_bf16   = fp8_linear(flatten(rows_bf16), wkv)                   # wkv [N,K]
require_finite(kv_bf16)
key = widen(kv_bf16[0:H*D]) as [H,D];  value = widen(kv_bf16[H*D:N])
for copy i ascending:
    rstd[i] = R32(rsqrt(R32(R32(S([R32(h[i,d]*h[i,d])]) / D) + en))
                * rsqrt(R32(R32(S([R32(key[i,d]*key[i,d])]) / D) + en)))
    dot[i]  = R32(R32(S([R32(R32(h[i,d] * R32(q[i,d]*k[i,d])) * key[i,d])]) * rstd[i]) * a)
    gate[i] = sigmoid(copysign(sqrt(max(abs(dot[i]), c)), dot[i]))
    merged[i,d] = R32(h[i,d] + R32(gate[i] * value[d]))
output = B(merged)
```

- 常量：`en` 同 §1；`c = R32(1e-6)` 来自官方 `clamp_value`；`a = R32(1/sqrt(D))` 为实数一次正确舍入，认证方法同 [ATTENTION §4.2](ATTENTION.md#42-指数与常量认证) 的固定 scale，不以宿主 binary64 幂结果为规范。sqrt 为实数开方一次正确舍入，用整数平方根与精确中点比较（同 [FFN §1](FFN.md#1-路由)）。[代码][CPU]
- 两个 BF16 接缝是行反量化输出与 wkv 输出（[QUANT §4、§8](QUANT.md#4-给定-scale-的反量化)）；key 与 value 取自同一次矩阵输出。统计沿每个副本的 D 维分别计算，不合并 H 份；`q*k`、乘 h、乘 key 各自舍入，两个 rsqrt 分别认证后相乘。q/k 权重各为 `[H,D]` BF16，不接收预乘替代。[代码][CPU]
- abs 只清符号位，copysign 从已舍入的 dot 取符号（含负零）；钳位在 sqrt 之前，不把零点门值特判为一半。value 广播到 H 份，先完成 FP32 乘加再转 BF16。[代码]
- 数值域：反量化可产生 Inf、矩阵可产生 Inf/NaN，在各自后继处拒绝；门控、统计与 merged 的每个 FP32 结果采用 §1 的有限域；最终 BF16 可为 Inf，成功不含 NaN。[CPU]
- 官方在图像 span 内经 `token_mask` 关闭门值（`model.py:1251,1263`）；本入口只覆盖文本路径，不接收 token_mask。入口不做 I/O、不读取整张表、不拥有缓存，行选择与来源由调用方负责。磁盘上第 r 行的码与 scale 分别位于 `embed.weight` 的 `[r*J,(r+1)*J)` 与 `embed.scale` 的 `[r*(J/32),(r+1)*(J/32))` 字节区间，scale 按同一行号取，不用矩阵权重的 `row//32` 映射。[代码][CPU]

### 3.1 token 驱动的调用方供行

`include/df/attn/engram_lookup.h` 的 `EngramLookup` 拥有三表和两个只读表文件；构造参数为三表工件路径及层 1、14 的 `EngramTableSource{path, codes_offset, scales_offset}`。两个偏移分别是 safetensors 对应张量载荷的绝对文件偏移，行布局见上文。三表工件为 `DFENGR01`、小端 u64 的 token 数/压缩类数/pad token id、`token_map`、两层各四个乘子及各二十四个素数；桶偏移从素数前缀和推导。生成命令与来源 manifest 见 [BUILD §7.6](BUILD.md#76-构建期生成物)。[代码]

`step(token_id, active=true)` 按 [MODEL §2.6](MODEL.md#26-engram-条件记忆层-114k-g1-规格) 生成两层行号，依列序直接读取码与同号 scale；`active=false` 在历史中记 DEAD。选行只需最近三个压缩 id，成功后 `next_position()` 加一。`reset() noexcept` 清零位置与三窗口历史及暂存行，不重新打开或校验表文件句柄。任一文件读取失败保持历史和上次结果，允许修复文件后重试；返回的两层 `EngramRows` 借用至下次成功 step、`reset()` 或对象销毁。供行器不解释图像门控。[代码]

调用方先取齐两层材料，再分别赋给 `ModelInput.engram_layer1` / `.engram_layer14` 或 `EncoderGroupInput` 同名字段；`engram_consume` 保持显式行输入。供行位置独立于模型 session；模型预求值拒绝时保留并复用当步材料，直到模型成功接受该 token 才调用下一次供行。模型求值失败后的会话处置沿用模型契约。[代码]

## 4. 完整 Block

Block 由 Attention 残差子层（§2）接 FFN 残差子层（FFN §5）组成（`model.py:976–994`）：

```text
attention = attention_sublayer(residual, incoming_pre, ...)       # 未提交
ffn       = ffn_sublayer(attention.residual, attention.next_pre, ffn_params)
commit(attention.state_update, ffn.residual, ffn.next_pre,
       attention.current_kv, attention.selection_if_any)
```

- FFN 的 hc_mixes、折叠、归一化与残差回写都基于 Attention 更新后的残差；FFN 折叠只用 Attention 产生的 next_pre，不用 Block incoming_pre，也不回灌 FFN 自己的 pre。Block 返回的 next_pre 来自 FFN，交给下一层的 Attention。[代码]
- **ratio-2 局部提交**：Full 只写暂存的 pending、新双路行、hidden、current KV 与 selected，FFN 成功后才提交 pending/新行/窗口并发布；失败不提交，重试与无失败路径一致。三 Full 各持独立历史/pending/窗口；Reuse 先暂存本层 KV，FFN 成功后只续本层窗口/进度，并借用同组 Full 已提交主前缀与选择。[CPU]
- Attention 残差合法的 BF16 Inf 在进入 FFN 时按有限输入域拒绝，成为 Block 运行失败；最终残差保留 FFN 的合法 Inf 域，成功不含 NaN。[CPU]
- **整块成功后才推进状态**：Attention 已成功而 FFN 失败时，state、残差、current KV、选择与 pre 都不交付；C++ 复用 FFN 末端 hc_post 的成功后写出，之后只执行不会失败的状态推进与复制。修正失败原因后，以原 state 与同输入重试须与无失败路径一致。[CPU]

| Block | 层（模型事实） | 组成 | 正式结果 |
| --- | --- | --- | --- |
| SWA Block | 层 0（层 0–1 为纯 SWA） | SWA 子层 → FFN | 残差、next_pre、current KV |
| layer.1 Block | 层 1：纯 SWA 且带 Engram | Engram（§3）→ 有限性检查 → SWA Block | 同上 |
| ratio-1 Full Block | 层 20（Full，kv_source） | Full 子层 → FFN | state、残差、next_pre、current KV、selection |
| ratio-1 Reindex Block | 层 24/28/32/36 | mHC/RMSNorm → Reindex 注意力 → mHC 残差 → FFN | state、残差、next_pre、current KV、selection |
| ratio-1 Reuse Block | ratio-1 段的 Reuse 层 | Reuse 子层 → FFN | state、残差、next_pre、current KV |
| ratio-2 Full Block | 编码器层 2/8/14 | ratio-2 Full 子层 → FFN | state、残差、next_pre、current KV、selection |
| ratio-2 Reuse Block | 编码器层 3–7、9–13、15–19 | ratio-2 Reuse 子层 → FFN | state、残差、next_pre、current KV |

- layer.1：Engram 合法的 BF16 Inf 输出在进入 Attention 前成为整层运行失败；Engram 成功不是整层成功。Attention 的 hc_mixes 与折叠都基于 Engram 输出，incoming_pre 原样进入 Attention。[代码][CPU]
- FFN 的 `image_token` 与可选 `bias_vl` 只透传给 FFN；layer.1 与多层入口固定文本路径，`image_token` 须为假，提供的 bias_vl 仍完整验证但不选择。[CPU]
- 观测：Python Block 的 trace 保留实际交给 FFN 的 `attention_residual_bf16`（H*D）与 `attention_pre_bits`（H），layer.1 另有 `engram_residual_bf16`（H*D）；子层 trace 保留 `collapsed_bf16`、`normalized_bf16` 与注意力 hidden（各 D）。[CPU]

## 5. 多层连续前向

官方逐层循环（`model.py:1257–1269`）：初始 pre 为选择第一个残差副本的 FP32 one-hot（`model.py:1159–1163`）；每层先执行该层 Engram（若有），再执行 Block，Block 返回的 FFN pre 进入下一层；末层之后以最后的 pre 做一次 hc_pre 折叠，再进入最终 norm 与 head。[代码]

```text
first = swa_block(residual, incoming_pre, position, layer0_history, layer0)
require_finite(first.output)
last  = layer1_block(first.output, first.next_pre, position, layer1_history, layer1)
return last.output, last.next_pre, first.current_kv, last.current_kv
```

- 前层实际 BF16 残差进入后层 Engram，FFN pre 原样进入后层，不被 Engram 修改；不以原始输入、重算值或高精度旁路替代。前层合法最终 Inf 在 Engram 前成为运行失败；后层最终 Inf 不再筛除。[代码][CPU]
- 两层历史各属本层，同一 position，不互换，也不把前层 current KV 当作后层历史。四个正式结果共同成功后，调用方才分别续接各层历史。[CPU]
- **同一步跨层交接（ratio-1）**：Full 层（层 20）发布已提交且含当步新行的共享主前缀与正式选择；Reindex 层在其候选池内重检索，Reuse 层只读借用最新正式选择与共享主前缀。源材料在消费者完成前保持稳定，消费者失败不回滚源层；各层只续自己的上一正式 state。[代码][CPU]

### 5.1 解码器 session

`DecoderGroupSession` 固定组合 MODEL §2.5 的 layer.20→39：首组 Full Block → 三个 Reuse Block，后四组各为 Reindex Block → 三个 Reuse Block。每层消费上一层实际 BF16 残差与 FFN pre；全部 Reindex 只读借用 layer.20 同一步发布的双路前缀与候选池，每个 Reuse 借用共享主前缀和本组索引源的正式选择。各层 SWA 窗口独立，选择与候选池的源缓冲保持稳定至全部消费者完成。[代码][CPU]

- **构造与所有权**：只读绑定二十层权重，复制权重描述符及专家描述表，权重载荷在 session 存活期间保持有效且不变。构造时验证权重形状与编码；session 持有一份共享压缩历史、各层窗口、选择、工作区与中间结果，从空历史、position 0 开始。容量为可执行 token 步数，取值在 MODEL 上下文范围内。[代码][CPU]
- **调用**：`step(residual_bf16, incoming_pre_bits)` 输入为 `[H,D]` 有限 BF16 与 H 个有限 FP32 编码，位置由 session 管理。成功返回末层残差的只读借用与按值 next_pre，随后组位置推进一步。借用在下一次有效 step 开始或 session 销毁时失效；末层合法 BF16 Inf 不另行筛除。[代码][CPU]
- **失败与重置**：求值前的非法输入与容量用尽拒绝不损坏仍有效的 session。进入层序列求值后发生运行失败，本步不交付有效结果，session 失效，后续 step 拒绝；各层按成功顺序独立提交，已提交层不回滚。`reset() noexcept` 不重扫权重、不重分配缓冲，清零位置/KV/SWA/ratio-2 pending 并将失效 session 恢复为可用态。[代码][CPU]

### 5.2 编码器 session

`EncoderGroupSession` 固定 layer.0→19：层 0 SWA，层 1 Engram→SWA，层 2/8/14 为 ratio-2 Full，其余 Reuse；Reuse 按 3–7、9–13、15–19 借用同组 Full 同一步已提交主前缀与正式选择。层 1、14 各接收当步行号/行码/scale，层 14 按自身表行数校验，Engram 不改 pre；层间传递实际残差与 FFN pre。[代码][CPU]

- **所有权与失败**：权重、容量、输入拒绝、失败失效、各层独立提交与 `reset() noexcept` 同 §5.1（`DF_SESSION_INIT_PARALLEL=1` 与 `DF_CPU_THREADPOOL=1` 同开时并行扫描权重内容）；编码器另有固定 20 层、三组互不共享的 Full 历史/pending/窗口，以及层 1/14 两组 Engram 输入。位置由 session 管理，成功返回末层残差借用与 next_pre。[代码][CPU]

### 5.3 模型 session

`ModelSession` 从 token id 与两处显式 Engram 行材料推进一次完整前向：BF16 embedding 行复制到 H 份残差，每 token 初始 pre 取 one-hot；编码器实际残差与 FFN pre 进入解码器，解码器首层从自身归一化输入生成共享 KV。末层 residual/pre 经 hc_pre 与最终 RMSNorm 后进入 head。[代码][CPU]

- 构造时校验并借用 embedding / norm / head 的有限 BF16 载荷（`DF_SESSION_INIT_PARALLEL=1` 时并行扫描）；两层组各负责自身绑定，模型持有其 session 与首尾工作区。token 须落在词表内，Engram 行沿 §3。输入拒绝与容量耗尽保持会话可用；进入求值后的运行失败使整个模型失效。`reset() noexcept` 重置位置与两层组状态而不重扫权重，并可从失效态恢复。模型位置仅在 head 成功后推进，层组已提交状态沿 §5.1 保留。[CPU]
- head 将归一化 BF16 与 checkpoint BF16 权重精确拓宽为 FP32，各行从正零按列升序逐项乘法、加法，各自 R32；乘积与累加前缀均须有限。输出完整 FP32 位模式 logits；贪心选择按数值比较，正负零同分、同分取最小 token id。logits 为借用，至下一有效求值开始或 session 销毁失效。[CPU]

## 6. 实现与环境

- **Python 参照**：`ref/mhc.py`（`rms_norm`、`hc_mixes`、`hc_split_sinkhorn`、`hc_pre`、`hc_post`）、`ref/engram.py`（`engram_consume`）、`ref/swa_sublayer.py`、`ref/swa_block.py`、`ref/layer1_block.py`、`ref/two_layer_forward.py`、`ref/ratio1_attention_sublayer.py`、`ref/ratio1_block.py`、`ref/ratio1_reuse_attention_sublayer.py`、`ref/ratio1_reuse_block.py`、`ref/reindex_block.py`、`ref/decoder_group.py`、`ref/ratio2_block.py`、`ref/encoder_group.py`；模型首尾为 `ref/model_io.py`，完整数值链为 `ref/model_forward.py` 的 `initial_state/advance`。层组及下层入口有共用核心的 `trace_*` 对应入口，只在成功时返回同次阶段值：RMSNorm 保留 mean、denominator、inverse、normalized、weighted；hc_mixes 保留投影统计、mixes 与拆分/Sinkhorn 各轮分母及矩阵；hc_pre 保留 collapsed，hc_post 保留 expanded、mixed、merged；Engram 保留 rows_bf16、kv_bf16、两侧统计、rstd、点积三阶段、sqrt、gate 与 merged；子层与 Block 的观测见 §4。
- **权重**：每层 mHC 参数为 `layers.N.hc_{attn,ffn}_{fn,base,scale}`（FP32），归一化权重为 `layers.N.{attn,ffn}_norm.weight`（BF16）；Engram 为 `layers.N.engram` 下的 embed、wkv 与 q/k 权重，存储格式见 [MODEL §2.1](MODEL.md#2-结构与格式)。
- **C++**：对外 Block 入口为 `df::block::swa_block`、`layer1_block`、`two_layer_forward`、`DecoderGroupSession`、`EncoderGroupSession` 与 `ModelSession`（`include/df/block/{decoder_group,encoder_group,model_forward}.h`）。前三者由调用方提供存储，默认串行成功路径无动态分配，启用 FP4 专家行并行时可分配系统线程资源（[FFN §6](FFN.md#6-实现)），失败不提交正式结果；session 自持存储，生命周期与失败语义见 §5.1–5.3。ratio-1/ratio-2 的 Full、Reindex、Reuse Block 与已内收的 Attention 子层、runtime 计算头位于 `src/`，权重数据描述与计算入口分离。mHC / RMSNorm、FFN 与 Attention 数值实现仍由 Block 组合复用。
- **环境**：Python 参照的输出不依赖舍入模式与 FTZ/DAZ，要求硬件异常屏蔽，Decimal 可能新增 sticky 位，不承诺完整 MXCSR 不变。C++ 为纯整数数值路径，输出不依赖舍入模式与 FTZ/DAZ，在 [BUILD §1](BUILD.md#1-支持环境) ENV-A 上的成功、拒绝与运行失败分支均保持完整 MXCSR 不变（验证模式见 [BUILD §7](BUILD.md#7-测试清单)）。
- **验证**：参照以 Fraction 精确运算、独立格点搜索与级数界构造期望，不调用被测 helper；生产直接对照上一级参照。真实权重连续对照入口覆盖层 0→1、20→23、20→25 与编码器 layer.14→15，见 BUILD §7；覆盖边界见 [MODEL §4](MODEL.md#4-精确性链条)。

## 7. 待设备仲裁

官方 `hc_split_sinkhorn_kernel` 与 `F.linear`/`torch.sum` 的归约顺序、融合与 fast-math/FTZ；`torch.rsqrt`、`sigmoid`、`exp`、`sqrt` 的设备精度；Engram `self.dim**-0.5` 标量在设备上的实际取值；官方对 Inf/NaN 的传播与本页有限域拒绝的差异；多进程下 Engram 行的 all-reduce。CPU 契约与源码阅读不能代替 GPU parity。
