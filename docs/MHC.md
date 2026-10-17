# MHC.md — 单 token mHC 与 RMSNorm CPU 契约

本页是 [P0035](../plan/p0035-mhc-rmsnorm-oracle.md) 的唯一数值契约，选择理由及审议状态见 [D0027](../plan/decisions/d0027-mhc-rmsnorm-reference.md)。模型常量只见 [MODEL §2.8](MODEL.md#28-ced-与-mhc残差流)，支持环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；实际能力与验收入口由 [STATUS](../plan/STATUS.md) 路由，验证链边界只见 [MODEL §4](MODEL.md#4-精确性链条)。

**来源标记**：**[官方]** 只读镜像 `third_party/reference/inference/model.py:281–293,927–994,1159–1163,1257–1267` 与 `kernel.py:407–474`；**[CPU]** D0027 接受的 CPU 数值/API 选择。下述数字是算法、编码或接口约束，不是性能测量。位编码及 BF16 转换复用 [QUANT](QUANT.md)，不重新定义量化格式。

## 1. 接口与输入

`ref/mhc.py` 的契约入口如下；`H`、迭代次数 `T`、`norm_eps`、`hc_eps` 固定取 MODEL 的主干配置，不提供其他模型配置开关。`D` 为正的隐藏维度整数，允许较小合成维度；统计长度 `D` 及 `H*D` 不大于 `2^24`，保证长度可精确表示为 FP32。bool 不作维度或编码。[CPU]

| 入口 | 输入布局 | 普通结果 |
| --- | --- | --- |
| `rms_norm(x_bf16, weight_bf16)` | 两个长度 D 的序列 | 长度 D 的 BF16 tuple |
| `HcParams(dim, fn_bits, scale_bits, base_bits)` | fn 为行连续 `[(2+H)*H, H*D]`，scale 长度 3，base 长度 `(2+H)*H` | 不可变参数描述 |
| `hc_mixes(residual_bf16, params)` | residual 按 `[H,D]` 行连续展开 | `(pre_bits, post_bits, comb_bits)` |
| `hc_split_sinkhorn(mixes_bits, scale_bits, base_bits)` | 长度分别为 `(2+H)*H`、3、`(2+H)*H` | 同上 |
| `hc_pre(residual_bf16, pre_bits)` | residual 按 `[H,D]` 展开，pre 长度 H | 长度 D 的 BF16 tuple |
| `hc_post(x_bf16, residual_bf16, post_bits, comb_bits)` | x 长度 D，residual 按 `[H,D]` 展开，post 长度 H，comb 按 `[H,H]` 展开 | 按 `[H,D]` 展开的 BF16 tuple |

pre/post 为长度 H 的 FP32 tuple，comb 为行连续 H×H 的 FP32 tuple；全部数值输入输出均为原始位整数，不隐式接受 Python float、嵌套张量、生成器或多维 memoryview。BF16 位宽为 16，FP32 位宽为 32；输入编码均须有限。RMSNorm weight 使用主干 BF16 存储编码，参与计算时精确拓宽；hc 参数为 FP32，存储依据见 [MODEL §2.1](MODEL.md#21-权重分量格式表)。[官方][CPU]

`hc_pre` 从 residual 长度推导 D，须可被 H 整除且 D 合法；`hc_post` 从 x 推导 D，residual 长度须精确匹配。独立 pre/post/comb 入口只验证有限编码与形状，不强制非负、概率和或双随机性质，以允许受控验证。描述构造完成快照；每次运算入口仍在任何数值求值前完整验证并快照所有参数，只消费该快照，调用方输入不变。[CPU]

## 2. 基本运算

`R(a)` 表示实数 a 的 binary32 round-to-nearest ties-to-even；`B(a)` 表示既有 FP32→BF16 转换。BF16 拓宽精确。每个下列加、减、乘、除分别落 FP32，渐进下溢，不融合乘加，不移动 scale，不以精确求和后一次舍入或树归约替代。[CPU]

`S(v)` 从 FP32 正零开始，按给定索引升序逐项执行 `R(acc+v[i])`。点积的每项乘积先独立 R，再进入 S；二维统计先行后列展开。均值为 `R(S(v)/n)`，n 为精确表示的长度，不预乘倒数。最大值按数值比较，同值取最小索引，正负零视为相等。零符号与基本运算遵守 [COMPUTE §3](COMPUTE.md#3-逐步计算与舍入) 的 IEEE 规则；本页有限域与拒绝规则另见 §5。[CPU]

非线性定义为 `rsqrt(t)=R(real(1/sqrt(t)))`、`exp(t)=R(real(exp(t)))`、`sigmoid(t)=R(real(1/(1+exp(-t))))`。其中 rsqrt 的参数须正且有限；倒平方根仅一次舍入，不是 `R(1/R(sqrt(t)))`。sigmoid 整个实函数一次舍入，softmax 则按 §3 的多个落点执行，不能整个 softmax 一次舍入。非线性内部实函数值不是额外 FP32 中间结果。[CPU]

模型十进制 epsilon 各自正确舍入为 FP32 常量 `en`、`eh`；定义值只引用 MODEL，不采用 RMSNorm 类构造器默认值。[官方][CPU]

## 3. 阶段契约

以下 `X`、`w`、`x`、`residual` 均指输入精确拓宽后的值；每条赋值中的 R/S/B 明示落点。[官方][CPU]

### 3.1 RMSNorm 与 mHC 投影

```text
RMSNorm:
    q[j] = R(X[j] * X[j])
    mean = R(S(q) / D)
    denominator = R(mean + en)
    inverse = rsqrt(denominator)
    normalized[j] = R(X[j] * inverse)
    weighted[j] = R(w[j] * normalized[j])
    output[j] = B(weighted[j])

hc_mixes:
    flat = residual flattened in [H,D] row-major order
    q[k] = R(flat[k] * flat[k])
    mean = R(S(q) / (H*D))
    denominator = R(mean + en)
    inverse = rsqrt(denominator)
    linear[i] = S([R(flat[k] * fn[i,k]) for k in increasing order])
    mixes[i] = R(linear[i] * inverse)
    result = hc_split_sinkhorn(mixes, scale, base)
```

投影消费未归一化的 flat，归约结束后才乘 inverse；不能先归一化每个输入再投影。[官方][CPU]

### 3.2 系数拆分与 Sinkhorn

```text
pre_logit[j] = R(R(mixes[j] * scale[0]) + base[j])
pre[j] = R(sigmoid(pre_logit[j]) + eh)
post_logit[j] = R(R(mixes[H+j] * scale[1]) + base[H+j])
post[j] = R(2 * sigmoid(post_logit[j]))
L[j,k] = R(R(mixes[2*H+j*H+k] * scale[2]) + base[2*H+j*H+k])

for row j:
    m = max(L[j,:])
    E[j,k] = exp(R(L[j,k] - m))
    d[j] = S(E[j,:])
    C[j,k] = R(R(E[j,k] / d[j]) + eh)
for column k:
    d[k] = R(S(C[:,k]) + eh)
    C[j,k] = R(C[j,k] / d[k])
repeat T-1 times:
    for row j:
        d[j] = R(S(C[j,:]) + eh)
        C[j,k] = R(C[j,k] / d[j])
    for column k:
        d[k] = R(S(C[:,k]) + eh)
        C[j,k] = R(C[j,k] / d[k])
return pre, post, C
```

各归一化阶段先由该阶段输入计算分母，再更新元素；行和按列升序，列和按行升序。初始化是行 softmax 后加 eh、再列归一化，不另加一次行除法。带 epsilon 和有限迭代的 C 不以“行列和必须精确等于一”作契约。[官方][CPU]

### 3.3 pre 折叠与 post 合流

```text
hc_pre:
    collapsed[d] = S([R(pre[h] * residual[h,d]) for h in increasing order])
    output[d] = B(collapsed[d])
hc_post:
    expanded[k,d] = R(post[k] * x[d])
    mixed[k,d] = S([R(comb[j,k] * residual[j,d]) for j in increasing order])
    merged[k,d] = R(expanded[k,d] + mixed[k,d])
    output[k,d] = B(merged[k,d])
```

comb 的第一维是残差源 j，第二维是输出目标 k；不是 `comb[k,j]`。pre、post 的输出都转回 BF16，不直接将 FP32 中间结果送入下个子层。[官方][CPU]

## 4. Single-Pass 接线与观测

测试侧包装编排遵循下列边界，不新增公开 block 执行 API：[官方][CPU]

```text
residual_a = snapshot(h)
attn_pre, attn_post, attn_comb = hc_mixes(residual_a, attn_params)
a = rms_norm(hc_pre(residual_a, incoming_pre), attn_norm_weight)
h = hc_post(controlled_attention(a), residual_a, attn_post, attn_comb)
residual_f = snapshot(h)
ffn_pre, ffn_post, ffn_comb = hc_mixes(residual_f, ffn_params)
f = rms_norm(hc_pre(residual_f, attn_pre), ffn_norm_weight)
h = hc_post(controlled_ffn(f), residual_f, ffn_post, ffn_comb)
return h, ffn_pre
```

初始 incoming_pre 为选择第一个残差拷贝的 FP32 one-hot，后续包装消费上一层返回的 ffn_pre。受控子层输入输出均为 BF16 向量；接线数值期望不调用被测包装核心。[官方][CPU]

每个运算入口提供 `trace_` 前缀观测入口，与普通入口共用核心，返回不可变结果记录：公共 `output` 字段与普通返回值相同，其余字段按下列阶段保存 FP32 编码 tuple（标量为编码整数）。[CPU]

| 入口 | 必须保留的阶段 |
| --- | --- |
| RMSNorm | mean、denominator、inverse、normalized、weighted |
| hc_mixes | mean、denominator、inverse、linear、mixes、拆分/Sinkhorn 子 trace |
| 拆分/Sinkhorn | pre/post logits 及 sigmoid、comb logits、row max、减 max 后值、exp、初始行分母、softmax 加 eh 后矩阵、初始列分母与矩阵、后续各轮行/列分母及矩阵 |
| hc_pre | collapsed |
| hc_post | expanded、mixed、merged |

不默认保存每个点积乘积/前缀和；有限检查仍逐步执行，不能因为不记录而略过。trace 仅在成功时返回，不泄露部分结果。[CPU]

## 5. 拒绝、环境与认证方法

类型、bool 伪装编码及序列维数错误抛 `TypeError`；长度、形状、位宽、非有限编码与非法维度抛 `ValueError`。所有外部参数完整预检先于计算；`rms_norm`、mHC 所有基础入口采用同一有限输入域。[CPU]

每一步 FP32 算术结果（包括逐项乘积、归约前缀、减 max、非线性输出）都要求有限；溢出为 Inf 或生成 NaN 时立即 `ValueError`，不允许后续阶段挽救。除法分母必须正且有限，rsqrt 定义域同上；渐进下溢到次正规或带符号零合法。最终 BF16 转换允许按 QUANT 产生 Inf，普通/trace 须一致；再次作为本页入口的输入时该 Inf 按有限输入规则拒绝。NaN 不作为本页合法输入或成功输出。[CPU]

输出编码不依赖调用方舍入模式、FTZ/DAZ；调用要求硬件异常屏蔽，控制位保持不变，既有 sticky 位不清除，允许私有 Decimal 运算新增 sticky。显式 Decimal context 不继承或污染调用方精度、舍入、traps、flags；不承诺完整硬件浮点环境无副作用。[CPU]

实现方法约束：精确加乘除和编码复用既有参照；rsqrt 用整数/有理数格点与中点的平方比较认证，exp/sigmoid 用隔离 Decimal 外向区间认证，饱和捷径须有严格界证明。指数区间从十进制精度 192 逐次翻倍至 3072，未能证明两端舍入一致即 `ArithmeticError`，不使用经验容差或宿主浮点回退；这些数字是认证资源预算，不是模型参数或性能目标。独立测试采用另写的格点搜索、精确中点判定及指数级数界，不调用被测认证或舍入 helper。验收案例与错误检出清单只见 P0035，实际运行命令见 [BUILD §7](BUILD.md#7-测试清单)。[CPU]
