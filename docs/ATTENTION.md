# ATTENTION — 投影、RoPE、稀疏注意力、SWA、ratio-2 压缩与 ratio-1 注意力

单 token decode 的注意力本体：从 attn_norm 输出 x 到输出投影后的 hidden，不含 mHC 残差回写（见 [BLOCK](BLOCK.md)）。模型常量、层类型与 RoPE 配置见 [MODEL §1、§2](MODEL.md#2-结构与格式)；格式、激活量化与线性层见 [QUANT](QUANT.md)。本页数字均为规格、格式推导或认证预算，不是性能测量。

## 1. 来源与约定

- **[代码]** 官方只读镜像 `third_party/reference/inference/`（来源见 [PROVENANCE](../third_party/reference/PROVENANCE.md)），下文行号均指该镜像。权重要点中的张量名、dtype 与 shape 是 checkpoint 实测格式（MODEL §2.1）。
- **[CPU]** 本项目选择：官方源码未确定的归约顺序、舍入、有限域、同分规则、状态表示与接口。

**符号**（取值见 [MODEL §1](MODEL.md#1-概览)）：D 隐藏维度、R q_lora、A 注意力头数、L head_dim、d RoPE 维度、G o_groups、O o_lora、H index_n_heads、I index_head_dim、K index_topk、W SWA 窗口、C 上下文上限、S/T ratio-1 候选块大小与块数；p 为当前绝对位置。各节另有局部推导量（§2.2 的 `Kg`、`Mo`，§6 的 J、N、M，§7 的 h、n、N、M、B、P）。

**算术约定**：`R32`、`widen`（BF16 按位精确拓宽）、`RNE_BF16` 与特殊值规则沿用 [QUANT §3](QUANT.md#3-浮点运算)。减法是翻转第二操作数符号后相加；全页禁止 FMA、树形归约、精确求和后一次舍入与跨步代数化简。生成后的中间非有限值是运行失败，不能由后续抵消挽救。CPU 顺序 R32 与渐进下溢不推定官方 GPU 逐位等价。

| 组件 | 官方依据 |
| --- | --- |
| §2.1 前投影 | `model.py:640–644,700–707,765–774` |
| §2.2 输出投影与 wo_a 转换 | `model.py:645–650,780–789`；`convert.py:157–173` |
| §3 RoPE | `model.py:368–406,680–707,752–781`；`config.json:21–22,29–33,51–52` |
| §4 稀疏注意力核 | `kernel.py:311–403`；`model.py:639–651,700–720,739–781` |
| §5 SWA 注意力 | `model.py:410–426,680–720,765–789`；`kernel.py:74–91,98–124` |
| §6.1 Compressor | `model.py:429–485,739–763` |
| §6.2 双路压缩 KV | `model.py:281–293,518–548,739–763` |
| §6.3 Full Indexer | `model.py:181–207,502–580,728–776`；`kernel.py:127–204` |
| §6.4～§6.6 压缩注意力、跨步状态、Reuse | `model.py:410–426,476–485,527–580,653–661,680–789` |
| §7 ratio-1 | `model.py:437–462,496–610,653–661,680–789,1166–1170`；`config.json:27–28,37–39` |

## 2. 投影

### 2.1 RoPE 前 Q 与共享 KV 投影

```text
q_a = fp8_linear(x, wq_a)              # [R,D]
qr  = rms_norm(q_a, q_norm_weight)     # R
q   = fp8_linear(qr, wq_b)             # [A*L,R]，行号 head*L+channel
v   = fp8_linear(x, wkv)               # [L,D]
kv  = rms_norm(v, kv_norm_weight)      # L，共享 latent
return q, kv, qr
```

- 输入 x 为 attn_norm 之后的 D 个有限 BF16。q 按 `[head,channel]` 行连续；kv 是 MQA 式共享 latent，不拆成独立 K、V。两者均未旋转、未作缓存量化。[代码]
- `fp8_linear` 为 [QUANT §8](QUANT.md#8-线性层) 的 FP8 矩阵线性层；`rms_norm` 见 [BLOCK §1](BLOCK.md#1-mhc-与-rmsnorm)，epsilon 取主干 `norm_eps`（[MODEL §2.8](MODEL.md#2-结构与格式)）。每个矩阵各自对实际输入做一次 act_quant：wq_b 重新量化 qr，wq_a 与 wkv 分别量化 x，不跨投影缓存编码或融合。[代码][CPU]
- 各边界都是组件的正式 BF16 结果，无高精度旁路。qr 只由本链产生一次；Full 层把同一 qr 交给 Indexer（§6.3），不重算、不从 q 反推。[CPU]
- 数值域：q_a、v 的非有限值按 RMSNorm 有限输入域拒绝，qr 的非有限值按 act_quant 有限输入域拒绝；最终 q 继承 FP8 线性层输出域（可为 BF16 Inf/NaN），最终 kv 可为 BF16 Inf、不产生 NaN。中间拒绝是运行失败；最终结果不另筛有限性，由下游规定输入域。[CPU]
- 权重：`layers.N.attn.{wq_a,wq_b,wkv}.{weight,scale}` 为 E4M3FN `[R,D]`、`[A*L,R]`、`[L,D]` 及 E8M0 二维块 scale；`attn.{q_norm,kv_norm}.weight` 为 R、L 个 BF16。

### 2.2 BF16 分组收缩与注意力输出投影

令 `Kg=A*L/G`、`Mo=G*O`。

```text
# x：逆 RoPE 后 A*L 个有限 BF16，按连续区间视为 [G,Kg]
for g in 0..G-1:                       # 组、行、列均递增
    for r in 0..O-1:
        acc = +0
        for j in 0..Kg-1:
            prod = R32(widen(x[g*Kg+j]) * widen(wo_a[(g*O+r)*Kg+j]))
            require_finite(prod)
            acc  = R32(acc + prod);  require_finite(acc)
        middle[g*O+r] = RNE_BF16(acc)
out = fp8_linear(middle, wo_b)         # [D,Mo]，对完整 Mo 维一次 act_quant
```

- 块对角分组（MODEL K-A4）：组 g 只消费自己的连续输入区间，不跨组收缩，不转置或重排 head；middle 按组拼接，以实际 BF16 位整体交给 wo_b。不能传未落 BF16 的累加值、各组分别调用 wo_b 再合流，或复用其他激活编码。[代码][CPU]
- 收缩的每次乘、加独立 R32，禁止 FMA、树形归约与精确总和；乘积或前缀和非有限立即失败，不允许后续抵消挽救。有限最终值转 BF16 可得 Inf，不产生成功 NaN；BF16 权重不重新量化为 FP8。[CPU]
- 组合数值域：middle 中的 BF16 Inf 被 act_quant 拒绝（运行失败）；最终 out 继承 FP8 线性层输出域，可为 BF16 Inf/NaN。输出不含残差或 mHC 包装。[CPU]
- 独立入口 `bf16_grouped_linear(g,n,k)` 是任意正 g、n、k 的单向量分组收缩（输入 g*k、权重 g*n*k、输出 g*n，无 stride、bias、广播或尾块），输出投影取 g=G、n=O、k=Kg；§6 的索引 wk 与 weights_proj 复用其 g=1 形态。[CPU]
- wo_a 转换：checkpoint 的 `attn.wo_a` 存为 E4M3FN `[Mo,Kg]` 及 E8M0 `[Mo/B,Kg/B]`（B 为 FP8 二维块边长），运行前按二维块做 FP8→FP32 乘 scale 后落 BF16（[QUANT §4](QUANT.md#4-给定-scale-的反量化) `dequantize_fp8_weights` 的 BF16 输出，官方 `convert.py:157–173`），保持行序，重解释为 `[G,O,Kg]`；结果须全部有限，同一份转换载荷可复用，不写回 checkpoint。[代码][CPU]
- 权重：`attn.wo_b` 为 E4M3FN `[D,Mo]` 及 E8M0 `[D/B,Mo/B]`。

CPU 的 FP8 投影与 BF16 分组收缩共用默认关闭的输出行并行开关 `DF_PROJECTION_ROW_PARALLEL`（[BUILD §3.5](BUILD.md#35-cpu-层级归因与热点对照)，P0085）。独立行可同时求值；每行列递增的乘法/累加与分组输入布局不变，BF16 收缩全部行成功后才提交输出。[CPU]

## 3. RoPE

两套配置（base / YaRN）的参数及按层选择条件见 [MODEL §2.4.1](MODEL.md#241-rope-位置配置)。令 `m=d/2`，位置域为整数 `0 <= p < C`；官方运行期 `max_seq_len` 不是模型参数。

### 3.1 频率生成

```text
e[j] = R32(R32(2*j) / R32(d))                     # j = 0..m-1
p[j] = R32(real_pow(theta, e[j]))
f[j] = R32(1 / p[j])                              # base 配置到此结束
# YaRN：T = original_seq_len，F = factor；ln、pi 不预先舍入
corr(beta) = d * ln(T / (beta*2*pi)) / (2*ln(theta))
low  = max(floor(corr(beta_fast)), 0)
high = min(ceil(corr(beta_slow)), d-1)
den  = R32(max(high-low, 1/1000))
r[j] = clamp(R32(R32(j-low) / den), +0, 1)
s[j] = R32(1 - r[j])
a[j] = R32(R32(f[j] / R32(F)) * R32(1 - s[j]))
b[j] = R32(f[j] * s[j])
f[j] = R32(a[j] + b[j])
```

- 该链唯一确定频率位模式，不以宿主 `pow` 或已舍入的倒幂代替。幂的实值 `z=theta^(j/m)` 满足 `z^m=theta^j`，以精确整数/有理中点比较确定 `p[j]=R32(z)`；YaRN 按已舍入基频逐步求值，不把混合式一次舍入。[CPU]
- low/high 以独立区间认证到唯一整数，并核对固定参数下与官方 Python binary64 分界相同；一般参数下实数公式不等同 Python 求值。生产嵌入两组经此链核对的最终 FP32 频率表，表不是第二套规范。[CPU]

### 3.2 相位与正逆旋转

```text
phase[j] = R32(R32(p) * f[j])                     # 域内整数位置精确为 FP32
c[j] = R32(real_cos(phase[j]));  s[j] = R32(real_sin(phase[j]))
t = s（正向） | s 翻转符号位（逆向，含 ±0）
ac = R32(a*c);  bt = R32(b*t);  at = R32(a*t);  bc = R32(b*c)
pair = (RNE_BF16(R32(ac - bt)), RNE_BF16(R32(at + bc)))
```

- 布局：Q 与 attention 输出为 `[A,L]`，共享 KV 为 `[L]`；每行只旋转末尾 d 个通道，按 `(L-d+2j, L-d+2j+1)` 相邻配对，(a,b) 为该对的精确拓宽。未旋转前缀逐位复制，但前缀也须有限。[代码][CPU]
- `rope_qkv` 对 Q 与 KV 使用同次位置/配置因子正向旋转，按 Q 的 head、对索引递增，再 KV 对索引递增求值；`rope_attention_inverse` 对 attention 输出逆旋转，按 head、对递增。两者只从位置生成因子，不接受外部频率；调用方按层条件选配置，入口无法识别选错的另一合法配置。[CPU]
- sin/cos 消费已舍入的相位；正零相位定义 `s=+0, c=1`。位置 0 仍按乘加与零符号语义求值，不以直接复制代替；正逆连续调用经两次 BF16 舍入后不承诺精确还原。[CPU]
- 每个乘积与加减结果生成后立即要求有限，不允许后续抵消；最终有限 FP32 可转为 BF16 Inf（不钳位），不允许成功 NaN。[CPU]
- 私有单行核心以同一因子链按行宽与位置旋转尾部 d 通道，供 §6 的压缩行（组首位置，行宽 L、I）与索引 Q 行（当前位置）使用，不扩展公开形状、不复制旋转算术。[CPU]

### 3.3 sin/cos 认证

- 区间严格包围实值：以有证明的 pi/2、2/pi 界确定最近象限与范围缩减，缩减区间须在 `[-pi/4, pi/4]`，以带严格余项界的级数求值后恢复符号与象限。象限不能唯一确定或两端 RNE 编码不同即提高精度，不先挑近似象限；区间跨极值时显式包含极值。pi 由带余项界的 Machin 恒等式认证。[CPU]
- 二进制定点小数精度从 192 位起逐次翻倍到 12288 位，精度即认证迭代预算，不是误差容差；耗尽即失败，不回退 libm、经验近似或外部高精度库。生产预算固定，仅私有测试入口可缩减。[CPU]
- 生产 `src/core/rope_math.cpp` 在 `2^-p` 格点上外向求界：Machin 的 atan 项幅比 < 1/25，循环界 `p/4+4`；缩减后 Taylor 项幅比 < 1/2，循环界 `p+8`。两者以首省略项上下界包围余项，累计格点误差留在区间内，到循环界也不接受近似。相位 < C、最近象限 < C、`pi*q/2 < 2*C`；既有 `Big` 的最大精度 +64 位与双宽乘积 +128 位容纳这些临时量、Machin 系数与级数分母；精度为 192 的倍增值，满足整 limb 边界。私有相位探针拒绝模型域外值。[CPU]

## 4. 稀疏注意力核

单 query、完整 A 头的无状态在线 softmax 注意力；Q 已旋转，输出在逆 RoPE 之前。

| 材料 | 布局与域 |
| --- | --- |
| q | A*L 个有限 BF16，`[head,channel]` |
| kv | n 行 × L 个 BF16，`0 <= n <= C+W`；同一行同时作 K 与 V |
| indices | S 个 int32，`0 <= S <= W+K`；每项为 `-1`（无效槽，不读 KV）或 `[0,n)` 的行号 |
| sink | A 个有限 FP32，每头一个可学习 sink |
| out | A*L 个 BF16 |

- 保留索引顺序与重复项（重复行按不同槽分别归约），不排序、去重或检查因果可见性；其他负值与越界行号拒绝。只读取并检查合法索引指向的完整 KV 行；KV 视为上游量化回写或解码后的逻辑值，不再量化或按格式分支。槽语义（纯 SWA 或 SWA 加全局）由调用方准备（§5、§6.4）。[CPU]
- `scale = R32(1/sqrt(L))` 由实数定义，生产嵌入经有理中点认证的位模式；块宽 `b=64`（官方 kernel），`B=ceil(S/b)`，尾块补无效槽，补位不计入 S。[代码][CPU]

### 4.1 分块在线归约

```text
per head: m = R32(-1e30);  l = +0;  a[0..L-1] = +0
for block, head（槽、通道递增）:
    score[j] = R32(dot(q[h], kv[idx[j]]) * scale)   # dot：+0 起逐通道 R32 乘、R32 加
             = -Inf                                 # 无效/补位槽，不算点积
    m_new = max(m, score[0..b-1])                   # 数值比较，相等保留先者（旧 m 先于槽）
    rho   = E32(R32(m - m_new))
    e[j]  = E32(R32(score[j] - m_new)) 有效槽；+0 无效/补位槽
    w[j]  = RNE_BF16(e[j])
    u = +0;  for j: u = R32(u + e[j])               # 含无效槽的 +0
    l = R32(R32(l*rho) + u)
    for c: a[c] = R32(a[c]*rho)
           for j: a[c] = R32(a[c] + R32(widen(w[j]) * widen(v[j,c])))   # 无效槽 v=+0 仍相加
    m = m_new
sink_exp   = E32(R32(sink[h] - m))
normalizer = R32(l + sink_exp)
out[h,c]   = RNE_BF16(R32(a[c] / normalizer))
```

- 先完成该头当前块全部打分再更新状态；最大值比较中正负零同分。分母用 FP32 的 e，值聚合用落 BF16 再拓宽的 w，旧分子重缩放用 FP32 rho。零乘积项不能跳过，否则改变零符号。`E32(x)=R32(real_exp(x))`，消费已舍入的 FP32 参数。[代码][CPU]
- sink 只进分母，不提供 value，不参与 running max；不得纳入 max 稳定化，或以一次全候选 softmax 替代在线阶段。[代码][CPU]
- 数值域：有效点积的每个乘积与前缀和、缩放分数、差值、exp、在线乘加与最终商生成后立即要求有限，不允许后续抵消；最终 normalizer 须严格为正，中途 l 或 e 下溢为零合法；`-Inf` 只作无效槽掩码。有限初始 m 可使极低分数权重全部下溢，sink 差值可为正，exp 或分母可上溢——这些均为运行失败，不返回零、不钳位、不切换稳定化算法。最终商转 BF16 允许 Inf，不允许成功 NaN。[CPU]
- 空选择（S=0 或全为 -1）是独立分支：完整预检（Q、sink 仍须有限）后输出全 BF16 +0，不打分、不求指数；观测中 score 全为 -Inf、max 为初始 m、rescale 为 1、其余为正零（sink_exp/normalizer 为 0 表示未求值）。不声称复现 GPU 在极端 sink 下的行为。[CPU]

### 4.2 指数与常量认证

- E32 的正负零返回精确 1；`x <= -104` 由严格实数界得正零，`x >= 89` 超出 FP32 有限域而拒绝。两阈值是保守捷径，其间逐值认证；正指数的有限/Inf 分界按 binary32 RNE 判定。[CPU]
- 方法：对 `abs(x)/256 < 1/2` 用带严格余项界的正项级数得 exp 区间，再八次平方恢复；负参数对未舍入区间交换端点取倒数，不能对已舍入到 FP32 的 exp(-x) 求倒数。格点误差、区间传播与上溢中点保留到最终判定。精度 192 位起翻倍至 12288 位，两端 RNE 同码才接受，耗尽即失败，不回退 libm 或 Decimal。scale 以平方关系与有理中点认证，初始 m 以精确十进制有理数认证。[CPU]
- Python `ref/_sparse_attention_math.py`：项与和外向投影到 `p+bit_length(p+64)+20` 位 dyadic 格点，首遗漏尾界阈值 `2^-(p+12)`，最多 `p+64` 项；约化后项比 < 1/2；外向平方逐步重新落格点，避免分母膨胀。独立验证用 atanh 对数区间证明输入落在输出 RNE 中点的对数区间内。[CPU]
- 生产 `src/attn/sparse_attention_math.cpp` 复用既有非正指数区间，正域另用带独立指数的定宽端点。约化前 FP32 到 `q=p+32` 位格点的临时值至多 `p+39` 位；q 为整 limb 倍数且 `q-149 >= 75`，右移八位精确。Taylor 端点误差 `E_n < (r/n)*E_(n-1) + 2^-q < 2*2^-q`，到 `N=p+64` 时尾界 `< 2^-N + 4*2^-q < 2^-(p+12)`。平方恢复端点为 `mantissa*2^(exponent-p)`，`S=2^p <= mantissa <= 2S-1`，每层指数至多增一，八层不超过 255；约化工作值/乘积 < `p+34`/`2p+68` 位，平方乘积至多 `2p+2` 位，均在既有 Big 最大精度 +64 位与双宽 +128 位内。最终只按有效指数舍入一次到 FP32 格点，无双重舍入。[CPU]

## 5. SWA 注意力

纯 SWA 层（compress_ratio=0，[MODEL §2.4](MODEL.md#2-结构与格式)）的单 token 注意力：输入为 attn_norm 之后的 x，hidden 止于输出投影，尚未做 mHC 残差回写。令 `h=min(p,W-1)`、`n=h+1`。

```text
q0, kv0 = attention_projection(x)                    # §2.1
q, kv   = rope_qkv(p, base, q0, kv0)                 # §3
codes, scales = act_quant(kv)                        # QUANT §6
current_kv = dequantize_swa(codes, scales) → BF16    # QUANT §4
window  = history ++ [current_kv]                    # n 行，当前行号 h
attn    = sparse_attention(q, window, n, local_indices(p), sink)   # §4
inverse = rope_attention_inverse(p, base, attn)
hidden  = attention_output_projection(inverse)       # §2.2
return hidden, current_kv
```

| 位置 | S | local_indices（按槽顺序） |
| --- | --- | --- |
| p=0 | 1 | `[0]` |
| 0<p<W-1 | W | W-1-p 个 `-1`，接 `[0,1,...,p]` |
| p>=W-1 | W | `[0,1,...,W-1]` |

- history 为 h 行有限 BF16，最老在前，行 i 对应位置 `p-h+i`，须为同层参数在各自位置的 base RoPE 与 SWA 量化回写结果；入口不验证来源，历史为空仅在 p=0 合法。入口无跨调用状态：调用方在成功后把 current_kv 追加到历史，只保留最近 W-1 行。[CPU]
- p=0 对应官方单 token 起始分支；p>0 对应先写当前环形槽、再从最老槽列举的 decode 分支。把环形槽映射为时间序行号只改寻址，不改槽数、无效槽位置或有效值遍历次序；每个窗口行恰好消费一次，当前行是最后一个有效候选。[代码][CPU]
- 前置 -1 是正式候选，不同于尾块隐式补位；不能把未满窗口压紧为 n 个槽、把 -1 挪到尾部或重排有效行——这会改变在线归约的分块与舍入路径，候选集合相同不构成逐位等价；也不跳过全无效块。[CPU]
- 当前 KV 回写覆盖整个旋转后向量（含 RoPE 尾部），不直接沿用旋转后的 BF16，也不重新量化历史。官方 inplace 路径在 FP8 cast 后乘回 scale 再转输入 dtype；CPU 消费对应的非 inplace 编码与 scale——act_quant 的 scale 是 E8M0 可精确表示的二次幂，存取不增加舍入。[代码][CPU]
- 有限 BF16 被 act_quant 接受不意味着回写有限：较大幅值可能向上量化后乘 scale 溢出，QUANT 允许该反量化结果，而 sparse_attention 拒绝该被选行。因此成功返回的 current_kv 必有限，失败时不返回可保存的当前行。[CPU]
- 接缝域：投影非有限由正 RoPE 拒绝；旋转后 KV 的 Inf 由 act_quant 拒绝；旋转后 Q、全部历史与当前行须满足 §4 的有限输入（窗口行全部被选中）；attention 的 BF16 Inf 由逆 RoPE 拒绝；逆旋转结果按输出投影有限输入域检查；最终 hidden 允许 BF16 Inf/NaN。中间拒绝是运行失败，不追溯为调用方参数错误。[CPU]

## 6. ratio-2 压缩注意力

ratio-2 层（MODEL §2.4）每 2 个 token 压成一个 latent，全部使用 YaRN 配置；Full/Reuse 的层划分见 [MODEL §2.5](MODEL.md#2-结构与格式)。下文 `J=p//2` 为调用前已提交的压缩行数，`N=(p+1)//2` 为位置 p 可见的压缩行数，`M=min(K,N)`；压缩槽 j 对应组首位置 `2*j`。数据流：Compressor 维护 pending，奇数 p 产出 latent → 生成主 KV 与索引 K 两路行并追加到压缩历史 → Full 层 Indexer 用索引 K 选出 M 个槽 → 注意力主体只解码选中的主 KV 行；Reuse 层只读借用 Full 层的主 KV 前缀与选择。

### 6.1 Compressor

```text
# 状态：next_position、pending_kv[L]、pending_score[L]（FP32 位）；初始 0 与全 +0
require p == next_position
kv[c]    = +0 起按 k 递增累加 R32(widen(x[k]) * widen(wkv[c,k]))     # 逐步 R32，保持 FP32
score[c] = +0 起按 k 递增累加 R32(widen(x[k]) * widen(wgate[c,k]))
if p even: pending ← (kv, score); next_position = p+1; return 无 latent
# p 奇：slot 0 = pending（p-1 的投影），slot 1 = 本步投影；逐通道 c
m    = max(score0[c], score1[c])                   # 相等取 slot 0，±0 视为相等
e[i] = E32(R32(score_i[c] - m))                    # §4.2，i = 0,1
den  = R32(R32(+0 + e[0]) + e[1])
a[i] = R32(e[i] / den)
pooled[c] = R32(R32(+0 + R32(kv0[c]*a[0])) + R32(kv1[c]*a[1]))
latent = rms_norm(RNE_BF16(pooled), norm_weight)   # 主干 epsilon
pending ← 全 +0;  next_position = p+1
```

- 状态语义：pending 只表达一个未完成 token，不含完整组历史或持久 KV。偶 p 调用时两行须逐位为 `0x00000000`（不接纳负零或残留非零），奇 p 时须有限（零投影合法）；终点 `next_position=C` 可作为最后返回的状态，但不能继续调用。入口只检查相位与位置一致，不能证明 pending 的真实历史或跨调用参数一致。[CPU]
- 与官方的差异：官方用完整状态槽与 `-Inf` 初值，完成组后保留旧槽字节；本项目只在两个真实 token 到齐后池化，空槽不参与算术，完成后清为规范正零。位置 0 的单 token 调用只产生 pending，不支持多 token 的 `start_pos=0` 分支。[代码][CPU]
- 投影权重为 checkpoint 的 BF16，每次乘法前精确拓宽到 FP32（MODEL §2.1 的运行时 FP32），不先转 FP8，不另存完整 FP32 矩阵；两路可交错求值，但各自归约次序不变。[代码][CPU]
- softmax 只在两个 token 间、每通道独立；概率保持 FP32，分母不加 epsilon，不以乘倒数、sigmoid 捷径或一次整体舍入替代；池化从 +0 起按 slot 顺序累加，不能省略首项加零。E32 只消费有限非正参数，可下溢到正零。[CPU]
- 数值域：外部输入、权重与奇相位 pending 须有限；每个乘积、前缀、差、指数、分母、概率与池化结果生成后要求有限——两个有限 score 相减仍可能溢出，分母须正且有限（次正规与带符号零合法）。pooled 落 BF16 可产生 Inf，进入 RMSNorm 前即为运行失败；latent 允许 RMSNorm 合法的 BF16 Inf，不含 NaN。[CPU]
- latent 是已归一化、尚未 RoPE 或 FP4 量化的结果；索引路要在主 KV 旋转前消费它（§6.2）。[代码]
- 权重：`attn.compressor.{wkv,wgate}.weight` 各 `[L,D]` BF16（`[channel,input]`，无 bias）；`attn.compressor.norm.weight` 为 L 个 BF16。

### 6.2 双路压缩 KV：主 KV 与索引 K

```text
# 仅在 Compressor 完成组（p 奇）时调用；group_start = p-1，cache_slot = p//2
index_projected  = bf16_grouped_linear(latent, g=1, n=I, k=L, wk)   # §2.2
index_normalized = rms_norm(index_projected, k_norm_weight)          # 主干 epsilon
factors          = yarn_factors(group_start)                        # §3，两路共用
index_rotated    = rotate_tail(index_normalized, factors, d)
index_packed, index_scales = fp4_act_quant(index_rotated, index_qk) # I/2 字节 + I/32 UE8M0
main_rotated     = rotate_tail(latent, factors, d)
main_packed, main_scales   = fp4_act_quant(main_rotated, main_kv)   # L/2 字节 + L/16 E4M3FN
```

- 两路都用组首绝对位置旋转（MODEL §2.4.1），不能用 p 或 cache_slot；位置由 p 推导，不另收组号。索引投影消费未改写的原始 latent，不能从主路旋转结果或任一路的反量化结果投影。[代码][CPU]
- 两种 profile 的分组、scale 格式与 main_kv 幅值域见 [QUANT §7](QUANT.md#7-fp4-激活量化压缩-kv-与索引-qk)；幅值限制只在旋转后的量化入口检查，不给原始 latent 加上界、不饱和。BF16 重建用 `dequantize_main_kv` / `dequantize_index_k`，保留 index_qk 合法重建出 Inf 的语义。[CPU]
- latent 须有限：Compressor 合法产生的 BF16 Inf 作为本组合输入时被拒绝（在 §6.5 中记为该步运行失败）。投影、归一化、旋转合法生成的 Inf 进入后继有限阶段即为运行失败。[CPU]
- 正式结果只有两路编码与位置；本组合不写缓存槽、不与 Compressor 构成事务。未完成组不调用，也不以零 latent 代替。[CPU]
- 权重：`attn.indexer.wk.weight` 为 `[I,L]` BF16，`attn.indexer.k_norm.weight` 为 I 个 BF16。

### 6.3 Full Indexer

```text
# 输入：x、同次 qr（§2.1）、位置 p、索引历史 N 行
if N == 0: return []                                      # 完整预检后直接返回
q_proj = fp8_linear(qr, indexer.wq_b)                     # [H*I,R]
for h: q_rot[h] = rotate_tail(q_proj[h], yarn_factors(p), d)    # 当前位置，不是组首
       q_packed[h], q_scales[h] = fp4_act_quant(q_rot[h], index_qk)
       q_rec[h] = dequantize_index_k(q_packed[h], q_scales[h]) → BF16
w_proj      = bf16_grouped_linear(x, g=1, n=H, k=D, weights_proj)
w_scaled[h] = RNE_BF16(R32(widen(w_proj[h]) * mixing_scale))     # 0x3C800000
for slot j in 0..N-1:
    k = dequantize_index_k(history[j]) → BF16
    head_sum = +0
    for h:
        dot = +0;  for c: dot = R32(dot + R32(widen(q_rec[h,c]) * widen(k[c])))
        dot_bf = RNE_BF16(dot)
        relu   = +0 if dot_bf <= 0 else dot_bf
        head_sum = R32(head_sum + widen(RNE_BF16(R32(widen(relu) * widen(w_scaled[h])))))
    score[j] = RNE_BF16(head_sum)
selected = 按（score 数值降序，槽号升序）取前 M 个，再按槽号升序输出
```

- 历史须是槽 `0..N-1` 的完整连续前缀；奇 p 完成的新组当步可见，偶 p 的 pending 组不含。不接受未来占位、缺组或候选子集。结果为 M 个 int32 裸压缩槽，无重复、严格升序；不加 SWA 偏移，不返回分数顺序，不补位或 -1。[代码][CPU]
- `mixing_scale = R32(I^(-1/2) * H^(-1/2))`，由 MODEL 固定参数与精确平方关系得实值 `2^-6`，嵌入位 `0x3C800000`，以有理中点独立核验，不在运行时调用 sqrt/pow，也不把官方 Python binary64 求值当作 CPU 规范。weights_proj 结果先落 BF16，乘系数后再落 BF16；权重可为负，不作 ReLU、softmax 或归一化。[代码][CPU]
- 每头 Q 行宽 I，只旋转尾部 d 通道，同一 p 的 YaRN 因子供全部头复用；量化按头/通道分组、不跨行，重建只消费同次编码。不使用主注意力的 Q 或 wq_b。[代码][CPU]
- 每个乘积、点积前缀和、缩放与加权乘积、head_sum 生成后要求有限，每次 BF16 落点也须有限——负 Inf 不能经 ReLU 清零挽救。全部头参与，零项不跳过；ReLU 把正负零与负数统一为 +0，加权乘法保留正常零符号。禁止 FMA、树归约、精确求和、把 scale 移入点积或用整数格改写。[CPU]
- top-k 中正负零同分，不按原始位无符号排序；官方 `topk` 未规定跨设备同分选择，固定 tie 是 CPU 选择。[代码][CPU]
- 外部域：历史 scale 接受解码器允许的全部非 NaN UE8M0 编码（不以实际生成范围限域），但每行 BF16 重建必须有限，否则为外部材料拒绝。Q 投影与旋转的非有限值、index_qk 有限输入重建出的 Inf，都在进入下一有限阶段（打分前）时成为运行失败，不饱和、不套用 main_kv 幅值上限。N=0 仍完整校验全部外部材料，但不执行投影、频率认证、量化或打分。[CPU]
- 权重：`attn.indexer.wq_b.{weight,scale}` 为 E4M3FN `[H*I,R]` 及 E8M0 块 scale；`attn.indexer.weights_proj.weight` 为 `[H,D]` BF16，无 bias。

### 6.4 压缩注意力主体（Full）

```text
q0, kv0, qr = attention_projection(x)                     # §2.1，同次 qr
q, kv = rope_qkv(p, yarn, q0, kv0)
current_kv = dequantize_swa(act_quant(kv)) → BF16         # 同 §5
selected = full_indexer(x, qr, p, history.index)          # §6.3
candidates[0:n] = history.swa ++ [current_kv]
candidates[n+t] = dequantize_main_kv(history.main[selected[t]]) → BF16    # t < M
indices = local_indices(p) ++ [n, n+1, ..., n+M-1]        # local_indices 同 §5
attn    = sparse_attention(q, candidates, n+M, indices, sink)    # §4
inverse = rope_attention_inverse(p, yarn, attn)
hidden  = attention_output_projection(inverse)            # §2.2
return hidden, current_kv, selected
```

- 输入：主 KV 与索引历史均为 N 行连续槽前缀，相同槽号对应同一压缩组；局部历史为本层 h 行，须由同层参数在各自位置的 **YaRN** 旋转与 SWA 回写产生，不能沿用纯 SWA 层的 base 历史。[代码][CPU]
- qr 只生成一次，主 wq_b 与索引 wq_b 各自重新量化它；不重算 wq_a/q_norm。主 Q、当前局部 KV 与输出逆旋转都用当前位置 p 的 YaRN；压缩行的组首旋转已在上游完成，不再旋转或量化历史。[代码][CPU]
- 候选映射：逻辑全量源是 `window ++ 全部主行`，原压缩索引为 `n+selected[t]`；紧凑源只把它重映射为 `n+t`，每个槽取到的 BF16 行、槽位置、无效槽与块边界不变，因此不改变在线归约次序。局部槽数 `S_w=1`（p=0）否则为 W，总槽数 `S=S_w+M`；压缩分支不补到 K、不加额外 -1。n 是有效局部源行数，不能以 W 或 S_w 代替源偏移；两类候选不重排、不按位置去重（压缩行与局部窗口可覆盖同一 token）。[代码][CPU]
- 只解码选中的 M 个主行，不解码全部 N 行；候选源上界为 `(W+K)*L`，但 Indexer 的分数存储仍随 N 增长。[CPU]
- 主 KV scale 接受全部严格正有限 E4M3FN；合法 E2M1 乘严格正有限 E4M3FN 的 BF16 重建必有限，所以主行没有索引 K 那样的重建上溢拒绝。N=0 时没有压缩候选、Indexer 不执行，本层注意力照常计算。其余接缝域与 §5 相同，最终 hidden 允许输出投影的合法 Inf/NaN。[CPU]
- 权重：Full 层持有 §2 的投影张量、`attn.attn_sink`（A 个 FP32）及 §6.1～§6.3 的 compressor 与 indexer 张量。

### 6.5 跨步状态

| 状态（`p=next_position`、`J=p//2`、`h=min(p,W-1)`） | 调用前有效内容 |
| --- | --- |
| next_position | 唯一进度标量，各行数都由它推导 |
| pending_kv / pending_score | 各 L 个 FP32，§6.1 的相位规则 |
| main_packed / main_scales | 槽 `0..J-1`，J*L/2、J*L/16 字节 |
| index_packed / index_scales | 与主行同槽同源，J*I/2、J*I/32 字节 |
| swa | h 行 BF16，对应位置 `p-h..p-1`，即此前各步返回的 current_kv |

```text
next_pending, latent = compressor_step(x, p, pending)                # §6.1
if p odd: rows = compressed_kv(latent, p)                             # §6.2，cache_slot = J
visible = committed[0:J] ++ ([rows] if p odd)                         # N 行
hidden, current_kv, selected = compressed_attention(x, p, swa, visible)    # §6.4
# 以上全部成功后统一提交
pending ← next_pending;  if p odd: rows 写入槽 J
swa ← (swa ++ [current_kv]) 的最后 W-1 行;  next_position ← p+1
```

- 规范空状态为 p=0、pending 全 +0、双路与局部历史为空；终点 `next_position=C` 不能再调用。没有初始化、导入、截断或重置入口。[CPU]
- 可见性：奇 p 完成的组在**当步**作为逻辑历史最后一行参与检索与注意力，不延迟到下一 token；偶 p 只形成 pending，不提前纳入。正式位置须为 `group_start=p-1`、`cache_slot=J`。既有压缩前缀不淘汰、不改写、不重复旋转或量化；局部窗口未满则追加，已满则丢最老一行后追加，保持绝对位置连续。[代码][CPU]
- 提交：全部可失败的检查、求值与认证完成后才首次写正式状态；失败时整个状态（含未使用容量）不变，修正原因后用原状态与相同输入重试，结果与无失败路径一致。不提供历史回滚或重放。[CPU]
- 失败归类：Compressor 合法生成的 BF16 Inf 进入双路行的有限输入域，或新索引行的合法编码在注意力中重建出非有限值，都是本步运行失败，不记为外部历史拒绝。[CPU]
- 状态是可检查的描述，不是来源证明：跨调用须保持同层、同参数与真实连续状态；入口验证位置、相位、长度与编码，不认证人工伪造的历史或 pending。[CPU]

### 6.6 Reuse 共享交接

```text
# Full 层整步成功后同时发布（与状态、hidden、current_kv 统一提交）
selection = (position = p,               # 本步位置，不是 p+1
             visible_rows = N,
             selected = 同次 Indexer 的 M 个裸槽)
# Reuse 层消费
require selection.position == p and selection.visible_rows == N
require selected 恰 M 项、严格升序、均在 [0,N)
q0, kv0 = attention_projection(x)                         # 本层参数
q, kv = rope_qkv(p, yarn, q0, kv0)
current_kv = dequantize_swa(act_quant(kv)) → BF16
candidates, indices = §6.4 的紧凑映射(本层 swa, current_kv, 源层主行, selection.selected)
attn   = sparse_attention(q, candidates, n+M, indices, sink)
hidden = attention_output_projection(rope_attention_inverse(p, yarn, attn))
return hidden, current_kv
```

- 产生方：Full 层（源层）产生主 KV 行前缀与 selection。selection 不含 SWA 偏移、主行或索引 K 副本，也不认证源层身份。[CPU]
- 只读方：Reuse 层只读借用源层已提交的精确 N 行主 KV 前缀（同一 token 的可见前缀：奇 p 含当步完成组，偶 p 不含 pending）与 selection，不改共享材料、不推进源层状态。不运行 Compressor、索引 K 投影或 Indexer，也不需要这些材料；投影内部正常的 qr 阶段不变，只是不再交给 Indexer。[代码][CPU]
- Reuse 自有：本层前后投影参数、sink 与局部窗口。局部窗口由本层参数、YaRN 与本层正式回写产生，不能借用源层窗口；调用方成功后把本层 current_kv 追加到本层历史，保留最近 W-1 行。[代码][CPU]
- 候选映射完全沿 §6.4，唯一差异是 selected 来自外部交接；不能把裸槽直接交给稀疏核、叠加源层窗口偏移、重排或去重。N=0 只是没有压缩候选。[CPU]
- 生命周期：selection 借用调用方缓冲；源层再次推进或复用该缓冲前，调用方须完成当前全部消费者，或保留稳定副本。描述符不持有所有权、指纹或锁；入口检查元数据、编码与槽关系，检不出元数据一致而载荷被调换的伪造来源。[CPU]
- 失败：Full 成功后 Reuse 失败不回滚源层；共享材料保持稳定时可修正后重试，不承诺跨调用事务。[CPU]
- 权重：Reuse 层只有 `attn.{wq_a,wq_b,wkv,wo_a,wo_b}.{weight,scale}`、`attn.{q_norm,kv_norm}.weight` 与 `attn.attn_sink`，没有 compressor/indexer 张量（例如 layer.3）。

## 7. ratio-1 注意力

解码器层 20–39 的 compress_ratio 为 1（[MODEL §2.4～§2.5](MODEL.md#2-结构与格式)）：每个 token 自成一组，主 KV 与索引 K 每步各新增一行，槽号、位置与旋转锚点都等于当前位置 p。本节入口固定完整模型形状、ratio=1、单序列单 token decode，不接受层号、任意 shape、batch 或 prefill。D、R、A、L、H、I、d、C、W、K 分别为隐藏维度、q_lora、注意力头数、head_dim、index_n_heads、index_head_dim、RoPE 维度、上下文上限、SWA 窗口与 index_topk，S、T 为候选块大小与候选块数（[MODEL §1](MODEL.md)、§2.5）。`R32`、BF16 落点与特殊值规则沿 [QUANT §3](QUANT.md#3-浮点运算)。

全节共用以下推导量，全部由 p 唯一确定：

```text
h = min(p, W-1)        n = h+1           N = p+1          M = min(K, N)
B = ceil(N/S)          P = min(T, B)     latest = (N-1)//S
S_w = 1 if p == 0 else W                 # 局部候选槽数
```

### 7.1 层类型与三种模式

| 模式 | 层 | 本层计算 | 同一步发布 | 只读借用 |
| --- | --- | --- | --- | --- |
| Full | 20 | 双路行生产、全历史检索、候选池、主注意力 | 双路行 p（追加入共享历史）、选择、候选池 | — |
| Reindex | 24、28、32、36 | 用本层 qr 与 Indexer 权重在池内重检索、主注意力 | 新选择 | 共享双路 N 行、层 20 同一步的候选池 |
| Reuse | 21–23、25–27、29–31、33–35、37–39 | 只做主注意力 | — | 共享主 KV N 行、同一步最近一个索引源的选择 |

- 层 20 是 ratio-1 唯一的 kv_source 与 candidate_source；Reindex 层是 index_source 但不拥有 K，且位于候选源之后，因而用层 20 的池掩蔽检索；非 index_source 层直接读取最近发布的 topk 结果。解码器按 4 层一组排列，故层 21–23 借用层 20 的选择，层 25–27 借用层 24 的选择，依此类推。[代码] `model.py:496–505,653–661,722–735,1166–1170`、`config.json:27–28,37–39`
- 每层各自持有 YaRN SWA 窗口（§5），不共享、不借用源层窗口，也不能用主行替代局部行。
- 与 ratio-2（§6）的差异：N=p+1 而非 (p+1)//2；槽 j 的位置与旋转锚点为 j 而非组首 2j；N≥1，没有 pending、奇偶相位或空全局历史分支；行生产不用 wgate、FP32 投影或池化。
- 真实权重对照分别以 layer.20/24/25 代表 Full/Reindex/Reuse。

### 7.2 同源主 KV／索引 K 双路行

```text
projected        = bf16_linear(x, compressor.wkv)                  # [L,D]，g=1
latent           = rms_norm(projected, compressor.norm)
index_projected  = bf16_linear(latent, indexer.wk)                 # [I,L]，g=1
index_normalized = rms_norm(index_projected, indexer.k_norm)
index_rotated    = rotate_forward(index_normalized, yarn(p), tail=d)
index_packed, index_scales = fp4_act_quant(index_rotated, index_qk)
main_rotated     = rotate_forward(latent, yarn(p), tail=d)
main_packed, main_scales   = fp4_act_quant(main_rotated, main_kv)
```

- 官方 ratio-1 Compressor 是 `norm(wkv(x))` 的普通投影，wkv 保持 checkpoint 的 BF16，无 wgate、FP32 池化或跨步 state（`model.py:437–462`）；索引 K 由未旋转 latent 投影，须在 Attention 改写同一存储前完成（`model.py:518–548`）；主路随后对同一 latent 旋转并量化，写入槽 p（`model.py:739–763`）。[代码]
- 相邻阶段之间都是实际 BF16 原始位，不以 FP32 旁路跨越落点。BF16 线性为 §2 的分组收缩（g=1，矩阵 `[output,input]` 行连续、无 bias），RMSNorm 见 [BLOCK §1](BLOCK.md#1-mhc-与-rmsnorm)，旋转只作用于末尾 d 通道、前缀逐位复制（§3），两路量化分别为 [QUANT §7](QUANT.md#7-fp4-激活量化压缩-kv-与索引-qk) 的 `index_qk` 与 `main_kv` profile。[CPU]
- wkv/norm 只算一次，YaRN 因子只生成一次并供两路共用；索引分支先消费未改写的 latent。不从旋转值、索引投影或反量化结果反推 latent，不伪造 ratio-2 完成组。两路全部成功后才一起交付，主路失败不留下索引行。[CPU]
- 主行为 L/2 字节 packed E2M1 与 L/16 个 E4M3FN scale，索引行为 I/2 字节与 I/32 个 UE8M0 scale（字节分解见 MODEL §2.4）。正式产物只有位置 p 与两路编码；重建用 [QUANT §4](QUANT.md#4-给定-scale-的反量化) 的 `dequantize_main_kv` / `dequantize_index_k`。[CPU]
- 外部 x 与四份权重须有限；中间值进入后继有限输入阶段时检查，失败是运行失败，不靠缩放、量化或后续抵消挽救。`main_kv` 的幅值上限只在 main_rotated 进入量化时检查，不约束 latent 或索引分支。`index_qk` 合法编码可能重建为 Inf，生产者不收窄，由 §7.3～§7.5 的消费者拒绝。[CPU]
- 主注意力的 FP8 `attn.wkv`（[QUANT §8](QUANT.md#8-线性层)）与这里的 BF16 `compressor.wkv` 是不同权重。另有只执行索引分支的单行入口 `ratio1_index_k`，与上式索引链同义。

### 7.3 Full 检索与候选池

```text
score_bf16[0..N-1] = §6 Full Indexer 逐行打分(x, qr, p, index_history)
selected = ascending(top M of slots by (score desc, slot asc))
block_score[b] = max(score_bf16[b*S : min((b+1)*S, N)])   # 同值取最小槽的原始位
order  = [latest] ++ other blocks by (block_score desc, block asc)
pool   = CandidatePool(position=p, visible_rows=N, blocks=ascending(order[0:P]))
return selected, pool
```

- qr 是同一 x 经 `q_norm(wq_a(x))` 的正式结果；历史为槽 `0..N-1` 的完整连续前缀，行 j 位置为 j，已含当前行。Q 投影、p 处 YaRN、逐头量化与重建、混合权重、逐行打分及同分规则完全沿 §6 Full Indexer，只是全部 N 行实际打分且无空历史分支。selected 为裸槽，严格升序，无 SWA 偏移或补位。[代码][CPU]
- 池与选择从同一份 score_bf16 分叉，不重算 Q 或分数，也不由 selected 反推。池不能用 selected 的块扩展代替：两者截断单位与容量不同，latest 还带强制优先。[CPU]
- latest 无条件优先于其他块，最新块恰好填满时也一样；这对应官方 `select_candidate_blocks` 把 latest 块分数置 +Inf（`model.py:583–610`）。CPU 以优先键表达，不向块分数或观测写入伪造 Inf，trace 的 block_score 保留优先前的真实最大值。块分数正负零视为同值。[代码][CPU]
- 块 b 覆盖 `[b*S, min((b+1)*S,N))`，不存在的末块尾部不读、不算。块 ID 是 `[0,B)` 内无重复的 int32；池只记块 ID，不复制索引 K、全长掩码或展开槽列表，候选位置总数不超过 MODEL §2.5 的池上限。完整历史下 B 个块都可达，不出现官方 prefill 的 -Inf 不可达块或 `-1` 补位。[代码][CPU]
- 外部历史校验覆盖全部 N 行的编码与 BF16 重建有限性，不只检查被选中行；Full 的打分与校验随 N 增长。[CPU]

### 7.4 Reindex 池内检索

```text
require pool.position == p, pool.visible_rows == N
require pool.blocks: P 个 int32，严格升序，均在 [0,B)，最后一项 == latest
slots = concat(range(b*S, min((b+1)*S, N)) for b in pool.blocks)     # U 个升序全局槽
U = (P-1)*S + (N - latest*S)                                         # M <= U <= 池上限
score[s] = §6 Full Indexer 逐行打分(x, qr, p, index_history[s])  for s in slots
selected = ascending(top M of slots by (score desc, global slot asc))
```

- 结构校验意味着 B≤T 时池必为全部块；拒绝子池、缺块、重复、乱序、未来块、过期位置或省略 latest（latest 恰满也不能省）。不验证这些块确为源层分数选出的 top 块，也不认证来源层或两路同源性。U 可在读取块 ID 之前由 p 与规格推导。[CPU]
- 使用本层 x、本层 qr（本层 `q_norm(wq_a(x))`）与本层 Indexer 的 wq_b/weights_proj，逐行阶段与 §6 Full Indexer 相同；本层 x/qr 不要求等于源层输入，共享 K 不再投影或旋转。不复用源层 selected，不按本层分数再过滤或重选块。紧凑工作下标必须映射回全局槽，不能作为正式结果或决胜键。[代码][CPU]
- 读取域：历史只检查描述、长度、计数与地址范围；编码与 BF16 重建有限性只检查池内 U 行。池外行和不存在的末块尾部不读取、校验、重建或打分，池外非法载荷不导致拒绝；不按 N 建分数数组、掩码或行副本。[CPU]
- 官方先对全历史打分，再用 `~candidates` 掩为 -Inf（`model.py:554–575`）；本实现只算池内槽的相同逐行阶段。两者选择等价仅限全历史合法的材料，池外非法时两者拒绝行为不同。有界读取只覆盖本层检索，源层 Full 仍全历史打分。[代码][CPU]
- p=0 也消费当前索引行，不继承 ratio-2 的空历史分支。

### 7.5 主注意力：Full / Reindex / Reuse

```text
projected_q, projected_kv, qr = pre_rope_projection_with_qr(x, projection)   # §2
rotated_q, rotated_kv = rope_qkv(p, yarn, projected_q, projected_kv)         # §3
current_kv = dequantize_swa(act_quant(rotated_kv), output=bf16)              # §5
selected = Full:    candidate_indexer(x, qr, p, index_history)               # 同时产出 pool
           Reindex: reindex_indexer(x, qr, p, index_history, pool)
           Reuse:   selection.selected
candidates = history.swa ++ [current_kv] ++ [decode_main(main[selected[t]]) for t in 0..M-1]
indices    = local_indices(p) ++ [n, n+1, ..., n+M-1]                        # 共 S_w+M 槽
attention  = sparse_attention(rotated_q, candidates, n+M, indices, sink)    # §4
hidden     = attention_output_projection(rope_attention_inverse(p, yarn, attention))
```

| 模式 | 正式结果 | 外部内容校验域 |
| --- | --- | --- |
| Full | hidden、current_kv、`(selected, pool)` | 两路全部 N 行 |
| Reindex | hidden、current_kv、`(position=p, visible_rows=N, selected)` | pool 结构；两路池内 U 行 |
| Reuse | hidden、current_kv | selection 元数据；selected 对应的主行 |

- x 是本层 attn_norm 输出的 D 个有限 BF16，hidden 是输出投影之后、mHC 残差回写（[BLOCK](BLOCK.md)）之前的 D 个 BF16。history.swa 是本层位置 `p-h..p-1` 的 h 行正式局部行，最老在前。共享双路历史须为槽 `0..p` 的完整连续前缀且两路等长，不接受缺行、未来占位、候选子集或容量尾部。Reuse 不接收索引 K、候选池或任何 Indexer/Compressor 参数。[CPU]
- 同一次 `q_norm(wq_a(x))` 的 qr 只算一次，主 wq_b 与索引 wq_b 各自消费并重新量化它，不从最终 Q 反推；Reuse 投影内部的 qr 照常存在，但不增加索引出口。Q、current_kv 与输出逆旋转都用本层 YaRN、取位置 p。[代码][CPU]
- 紧凑映射与 §6 压缩注意力相同，N、M 取本节：`selected[t]` 映射到源行 `n+t`，n 是局部有效行数，不以 W、S_w、U 或池内下标代替；局部槽沿 §5（p=0 一个槽，否则 W 个槽并保留前置 `-1`）。不重新旋转或量化历史行，不重排，不按位置合并或去重局部与全局重复位置；只解码 M 个选中主行，不建完整历史 BF16 副本。[CPU]
- Full 的池只发布给 Reindex，不是本层主注意力的掩码；本层只按 selected 消费主行。[代码]
- 主行 scale 接受解码器完整的严格正有限 E4M3FN 域，E2M1 全部 nibble 合法；合法主行重建必有限（§6），不增加上溢拒绝类。Reindex 池内非法主 scale 即使最终未入选，也在求值前拒绝；Reuse 未选主行不读取、不校验，其非法载荷不导致拒绝。索引 K 合法编码可重建 Inf，读取域内每行都须通过 BF16 重建有限性检查。[CPU]
- Reuse 的 selection 须满足 position=p、visible_rows=N、M 项严格升序且每项在 `[0,N)`。适配 `make_ratio1_reuse_selection` 只从两类正式结果提取三元组：Full 取 `selection.pool.position`、`selection.pool.visible_rows`、`selection.selected`；Reindex 取 `selection.position`、`selection.visible_rows`、`selection.selected`。它不复制、不求值、不校验，也不是来源认证。[CPU]
- 生成值到达后继有限输入阶段时检查，失败是运行失败，不追溯为外部拒绝，不以饱和、后序抵消、换算法或扩大认证预算挽救。成功 current_kv 必有限，hidden 保留输出投影的合法 Inf/NaN。selected 与 pool 和 hidden 一起，在全部可失败操作（含晚执行的逆旋转与输出投影）结束后才提交。[代码][CPU] `model.py:550–610,680–789`

### 7.6 跨步状态

| runtime | 状态（调用前有效前缀） | 每步写入 | 同一步只读借用 | 发布 |
| --- | --- | --- | --- | --- |
| Full（层 20） | `next_position`；`main_packed`/`main_scales` p 行（p·L/2、p·L/16 字节）；`index_packed`/`index_scales` p 行（p·I/2、p·I/32 字节）；`swa_bf16` h 行 | 追加双路行 p；滚动窗口 | — | hidden、current_kv、selected、pool |
| Reindex | `next_position`；`swa_bf16` h 行 | 滚动窗口 | 层 20 已提交的双路 N 行、层 20 同一步的池 | hidden、current_kv、selection |
| Reuse | `next_position`；`swa_bf16` h 行 | 滚动窗口 | 层 20 已提交的主 KV N 行、最近索引源的选择 | hidden、current_kv |

```text
p = state.next_position;  require position == p and 0 <= p < C
Full:    new_rows = ratio1_kv(x, p)                                   # §7.2
         att = full_attention(x, p, state.swa, state.dual[0:p] ++ [new_rows])
Reindex: att = reindex_attention(x, p, state.swa, shared.dual[0:N], source_pool)
Reuse:   att = reuse_attention(x, p, state.swa, shared.main[0:N], selection)
commit:  Full only: state.dual[p] = new_rows
         state.swa = last_(W-1)(state.swa ++ [att.current_kv])
         state.next_position = p+1
```

- 规范空状态为 p=0、全部有效历史为空，未使用容量不要求清零；终点 `next_position=C` 可作为结果，但不能再调用。没有初始化、导入、重置或截断入口。状态只有唯一进度，不另存行数、槽号、pending 或奇偶相位；Reindex/Reuse 不保存共享历史、池或上步选择。[CPU]
- 行生产与 Full 主注意力消费同一 x。每步恰新增同槽双路行 p，并在同一步对 Full 检索和下游可见（官方先写缓存再读取，`model.py:739–763`）；不得延迟到下一 token 或沿用旧选择/池。已提交双路前缀不淘汰、不改写。窗口为最近 `min(p+1,W-1)` 行，只追加本层当步的正式 current_kv，满时丢弃最老行。[代码][CPU]
- 同一步次序：Full 提交双路行 p 并发布选择与池 → Reindex 借双路前缀与池并发布新选择 → Reuse 借主前缀与最近选择。下游只取 N 行精确前缀，不带容量尾部。源状态与发布缓冲在全部下游消费者结束前保持稳定，之后才能推进下一步；描述符不持有锁、指纹或所有权，同源性与稳定期由调用方保证。[代码][CPU]
- 所有可失败的检查、求值与认证结束后才写状态与输出，之后只做不会失败的复制、窗口移动和进度更新。失败时状态不变，修正原因后以原状态与相同输入重试，结果与无失败路径一致；下游失败不回滚上游已提交状态，不存在跨调用或跨层事务。新索引行编码成功但 BF16 重建非有限属本步运行失败，不提交该行，也不记作外部历史拒绝。[CPU]
- 发布池的 position 为本步 p（不是 p+1），visible_rows=N；Full runtime 的结果可直接交给 Reindex 与 `make_ratio1_reuse_selection`。[CPU]

## 8. 实现与环境

| 组件 | Python（`ref/`） | C++ |
| --- | --- | --- |
| 前投影 / 输出投影 / BF16 分组收缩 | `attention_projection.py`、`attention_output_projection.py`、`bf16_grouped_linear.py` | `df::core::attention_projection` / `attention_output_projection` / `bf16_grouped_linear` |
| RoPE | `rope.py`（profile `"base"`、`"yarn"`） | `df::core::rope_qkv`、`rope_attention_inverse`；认证 `src/core/rope_math.cpp` |
| 稀疏核 | `sparse_attention.py`；指数 `_sparse_attention_math.py` | `df::attn::sparse_attention`；认证 `src/attn/sparse_attention_math.cpp` |
| SWA | `swa_attention.py` | `df::attn::swa_attention` |
| ratio-2 | `compressor.py`、`compressed_kv.py`、`full_indexer.py`、`compressed_attention.py`、`compressed_attention_runtime.py`、`compressed_attention_publish.py`、`reuse_compressed_attention.py` | `df::attn::compressor_step` / `compressed_kv` / `full_indexer` / `compressed_attention` / `compressed_attention_step(_publish)` / `reuse_compressed_attention` |
| ratio-1 | `ratio1_kv.py`、`ratio1_index_k.py`、`candidate_indexer.py`、`reindex_indexer.py`、`ratio1_attention.py`、`reindex_attention.py`、`ratio1_reuse_attention.py`、`ratio1_attention_runtime.py`、`reindex_attention_runtime.py`、`ratio1_reuse_attention_runtime.py` | `df::attn::ratio1_kv` / `ratio1_index_k` / `candidate_indexer` / `reindex_indexer` / `ratio1_attention` / `reindex_attention` / `ratio1_reuse_attention` / `make_ratio1_reuse_selection` / `ratio1_attention_step` / `reindex_attention_step` / `ratio1_reuse_attention_step` |

- 头文件在 `include/df/core/` 与 `include/df/attn/`，库为 `df_core` 与 `df_attn`；各组件的 `trace_*`（C++ 为 `detail::trace_*`）与普通入口共用核心。调用方提供全部存储，非法参数抛异常，失败不提交任何正式输出或状态。
- 跨步入口的检索与注意力读取「已提交连续前缀 + 当步单行」的分段视图（槽 J 或 p 来自暂存新行），只改取行地址，不复制历史、不解码全部主行。成功路径无动态分配、无递归、无随 N 增长的自动存储；检索工作区与状态容量仍随 N 增长。
- **C++ 环境**：全部入口用定宽整数位运算，不执行宿主浮点；在 [BUILD §1](BUILD.md#1-支持环境) ENV-A 上，成功、外部拒绝、运行失败与认证耗尽都在 [BUILD §7](BUILD.md#7-测试清单) 的八模式 MXCSR 下保持完整 MXCSR，结果不依赖舍入与 FTZ/DAZ，要求屏蔽硬件异常。认证预算固定，仅私有测试入口可缩减。
- **Python 环境**：输出投影、RoPE 与稀疏核只用标准库整数/有理数，保持完整 MXCSR；含 RMSNorm 的组合（前投影及其后各组合）按 BLOCK 的 Python 边界：控制位不变、既有 sticky 不清除、可新增 sticky，不承诺完整 MXCSR，调用方 Decimal context 不被污染。
- **独立期望**：RoPE 用另写的有理区间与中点判定；稀疏核用 atanh 对数区间核验指数；常量（`scale`、`mixing_scale`、初始 m、频率表）以有理中点独立认证。
- **真实权重对照**：layer.0（投影、sink、SWA）、layer.2（ratio-2 各组件与跨步状态）、layer.2→3（Reuse 交接）、layer.20 / 24 / 25（ratio-1 Full / Reindex / Reuse）。入口见 BUILD §7，覆盖见 [MODEL §4](MODEL.md#4-精确性链条)。

## 9. 待设备仲裁

- 官方 GPU 的归约顺序、乘加融合、TF32、cast 舍入与 FTZ：前后投影、Compressor 投影、BF16 分组收缩、Indexer 点积与稀疏核在线归约。
- 官方 Torch 的 pow/sin/cos/exp 与本页正确舍入的差异：RoPE 频率、相位因子与稀疏核 exp。YaRN 分界只核对了固定参数下与官方 Python binary64 相同。
- 稀疏核空选择全零分支、极端 sink（分母下溢或溢出）与固定有限初始 m `-1e30` 导致的下溢在 GPU 上的行为。
- SWA 当前 KV 与 FP4 KV/索引 Q/K 的官方 inplace 量化（cast 后乘回 scale 再转输入 dtype）的设备 cast/FTZ 行为；CPU 映射到非 inplace 编码加 scale 只在 CPU 上等价。
- 官方 `torch.topk`（`sorted=False`）在逐行选择与候选块选择中的同分行为、GPU 块 `amax` 对正负零的取值、latest 块 +Inf 置位与 `-inf` 补位过滤。
- 已知差异：Compressor 官方用完整状态槽、`-Inf` 初值并保留旧槽字节，本项目用单 pending 行并在完成组后清零，不支持官方 `start_pos=0` 多 token 分支；Reindex 官方全历史打分后掩蔽，本实现只算池内，全历史合法时选择等价，池外非法材料下拒绝行为不同。
