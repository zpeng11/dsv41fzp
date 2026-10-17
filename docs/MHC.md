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

## 6. 生产 C++ scalar

本节定义 [P0036](../plan/p0036-mhc-rmsnorm-scalar.md) 的生产接口、存储与认证边界，选择理由及审议状态见 [D0028](../plan/decisions/d0028-mhc-rmsnorm-scalar.md)。**[生产]** 为 C++ 接口约束，支持环境仍限 BUILD 的 ENV-A；数值域、阶段与编码继承 §1～§5。本节的借用载荷、异常及整数认证规则分别取代 Python 的载荷快照、异常类型和 Decimal 实现要求，不改变数值落点或有限域。

### 6.1 接口与工作区

公共头为 `include/df/core/mhc.h`，入口归 `df::core`，仅链接 `df_core` 即可消费。BF16/FP32 分别用 `uint16_t`/`uint32_t` 原始位 span；只读输入长度须精确匹配 §1，工作区和正式输出允许容量更大，仅使用下表有效前缀。[生产]

| 入口 | 描述与结果 | 调用方工作区（FP32 位） |
| --- | --- | --- |
| `rms_norm(x, weight, work, out)` | `out` 至少 D 个 BF16 元素 | `RmsNormWorkspace`：`normalized_bits`、`weighted_bits` 各 D |
| `hc_mixes(residual, params)` | 按值返回 `HcMixes` | 无变长工作区 |
| `hc_split_sinkhorn(mixes, scale, base)` | 按值返回 `HcMixes` | 无变长工作区 |
| `hc_pre(residual, pre, work, out)` | `out` 至少 D 个 BF16 元素 | `HcPreWorkspace`：`collapsed_bits` 为 D |
| `hc_post(x, residual, post, comb, work, out)` | `out` 至少 H*D 个 BF16 元素 | `HcPostWorkspace`：`expanded_bits`、`mixed_bits`、`merged_bits` 各 H*D |

`HcParams` 为按值传递的非拥有描述符，含 `dim` 及只读 `fn_bits`、`scale_bits`、`base_bits` span，布局沿用 §1；构造描述符不读取或复制载荷，合法性由每次入口检查。`HcMixes` 含按值定长数组 `pre_bits`、`post_bits`、`comb_bits`，布局同 §1；模型固定尺寸引用 MODEL，不增加配置旋钮。固定投影、Sinkhorn 阶段与标量统计使用有界私有自动存储，所有随 D 增长的阶段存储均由调用方提供。[生产]

### 6.2 预检、存储与提交

- 所有描述符进入核心前按值快照；调用方须保证数值载荷在整个调用期间稳定且存储有效，不承诺并发修改一致性，不复制完整 fn 权重。先检查全部元数据、容量、计数乘法及地址范围，再完整检查所有输入编码，最后才数值求值或写工作区；包括 fn、scale、base 的晚位置值和所有观测缓冲，不因某参数暂时不参与计算而略过。[生产]
- 有效工作区写前缀两两分离，并与全部只读载荷、完整正式输出/观测 span 分离；正式输出与各观测 span 的完整范围互不重叠，其有效写前缀与全部只读载荷分离。只读载荷可共享，精确相邻合法；工作区非有效尾部不写、不纳入工作区写范围，不支持输入与结果原地覆盖。[生产]
- 参数拒绝抛 `std::invalid_argument`，所有调用方存储不变；运行中非法算术域或非有限 FP32 也抛 `std::invalid_argument`，认证预算耗尽抛 `std::runtime_error`，定宽内部容量不足抛 `std::overflow_error`。运行失败仅允许有效工作区改变，正式输出与观测的完整范围保持不变；定长结果不返回部分值。所有数值求值和可失败检查完成后才提交正式结果与观测，成功也不写尾部；最终 BF16 转换仍执行 §5 的规则。[生产]

### 6.3 同核心观测与环境

五个入口各有 `df::core::detail::trace_` 私有对应入口，与普通入口共用核心并保留 §4 的全部阶段；不新增公共 block 或 trace API。观测描述符只读并按值快照，以调用方 FP32 位 span 接收阶段，标量长度为 1，其余维度按 §4；各轮行/列分母与矩阵按迭代优先、行连续展开。最终结果沿用普通入口的返回值或 `out`，不另存一份；`hc_mixes` 的观测嵌套拆分/Sinkhorn 描述符，不另写一套算法。阶段先存入工作区或固定私有存储，完整成功后再向观测缓冲提交。[生产]

普通/观测的成功数值路径不动态分配；私有整数存储容量固定，不递归、不以 D 创建自动数组，异常对象的运行库分配不在此保证内。参数拒绝、运行失败及成功均保持完整 MXCSR 不变，输出不依赖舍入模式或 FTZ/DAZ；调用仍要求硬件异常屏蔽。验收覆盖四种舍入模式、四种 FTZ/DAZ 组合及 sticky 全清/全置两种初值，检查完整 MXCSR 和输出/存储行为，不把本保证外推给 Python 参照。[生产]

### 6.4 非线性认证与验证路由

精确编码及加乘除局部复用既有生产原语，不改变旧公开入口或数值语义。rsqrt 以整数/有理数平方比较定位格点并判定中点，不调用舍入后的 sqrt 再求倒数。Sinkhorn 的 exp 只在实际非正减 max 结果上求值；sigmoid 经 `exp(-abs(t))` 的实数区间变换认证，指数中间区间不先舍入为 FP32。指数采用定宽整数外向区间、范围缩减和带严格余项界的级数；饱和捷径须有严格界，区间端点正确舍入一致后才交付编码。[生产]

生产认证精度为二进制定点小数位，从 192 翻倍至 12288，复用 `src/core/router_fixed.h` 的私有定宽容量，不把位数与 §5 的十进制精度等同；容量、区间包围与余项须有独立依据。到上限仍不能认证即按 §6.2 失败，不回退宿主浮点、外部高精度库或经验容差。预算固定于生产入口，仅私有测试入口允许缩减预算以检验耗尽传播；自动存储上界取决于固定模型尺寸及定宽整数容量，不随 D 增长。[生产]

认证依据：对 `a=abs(t)<104`，以 `r=a/256<13/32` 求指数级数；在 `S=2^P` 格点上缩减精确，每项外向误差小于 `2/S`，上端整数递推不大于前项除二向上取整，至迟 P 项停止。截断余项小于两倍下一项，故指数上端小于 `32/19+(2P+2)/S<2`；取倒数及八次平方保持端点在 `[0,1]`，sigmoid 分母不大于 2。最大定点输入小于 `104S`，除法余数更新小于 `4S`，rsqrt 精确比较不超过 450 位，均落在既有定宽容量内。饱和界由正项有理部分和 `sum(k=0..200,104^k/k!)>2^150` 得 `exp(-104)<2^-150`；sigmoid 负端小于此值，正端距一小于此值。rsqrt 相邻正规格点中点含非一奇数因子，有限 binary32 参数不能使结果恰落该中点；近中点测试不宣称触发不可达 tie。[生产]

普通与 trace 直接对照 `ref/mhc.py` 对应入口；继承既有独立期望构件，增量验证生产阶段、认证构件、存储和受控接线。验收清单与证据归 P0036，实际覆盖和可运行入口分别登记 MODEL §4、BUILD §7，不在本节复制过程记录。[生产]
