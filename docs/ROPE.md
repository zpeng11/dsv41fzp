# ROPE — 单 token 模型位置旋转契约

本页定义 [P0040](../plan/p0040-rope-closure.md) / [D0032](../plan/decisions/d0032-rope-numerics.md) 的位置旋转契约；审议记录与状态归 P/D。模型参数唯一来源为 [MODEL §1、§2.4.1](MODEL.md#241-rope-位置配置)，官方阶段依据为只读镜像 `inference/model.py:368–406,680–707,752–781`。下述正确舍入、有限域、接口与资源保证是 CPU 选择，不由 Torch 源码推定 GPU 逐位等价。环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；本页数值是规格或认证预算，不是性能测量。

## 1. 固定配置与布局

以 MODEL 的 A、L、d、C 分别表示注意力头数、head_dim、RoPE 维度和上下文上限，m=d/2。单次处理一个位置，合法域为整数 `0 <= position < C`；这是本接口选择，不把官方运行期 `max_seq_len` 当作固定模型参数。

| 配置 | 参数及调用方责任 |
| --- | --- |
| `base` | MODEL §2.4.1 的基础配置，无 YaRN |
| `yarn` | MODEL §2.4.1 的 YaRN 配置 |

调用方按该表的层条件选择配置；入口不接收 layer id，不能运行时识别选错了另一个合法配置。输入和输出均为 BF16 原始位；Q/attention 输出为 `[A,L]` 行连续，共享 KV 为 `[L]`，不拆成独立 K、V。每行只旋转最后 d 个通道，按 `(L-d+2j, L-d+2j+1)` 配对，未旋转前缀逐位复制。所有输入元素（含前缀）必须有限；前投影成功不替代该检查，见 [ATTENTION_PROJECTION §2](ATTENTION_PROJECTION.md#2-计算接线与数值域)。

`rope_qkv` 对完整 Q 和共享 KV 正向旋转，两输出使用同次位置/配置因子；`rope_attention_inverse` 对完整 attention 输出作逆旋转。两者均从位置生成因子，不接受外部频率或任意维度，不管理缓存或压缩组的位置选择。

## 2. 数值语义

`R32` 为实数结果的 binary32 最近偶数舍入；加减乘除逐步舍入、渐进下溢及零符号沿用 [ROUTER §2](ROUTER.md#2-运算与舍入)、[COMPUTE §3](COMPUTE.md#3-逐步计算与舍入)。BF16 拓宽与最终 RNE 转换只引用 [QUANT §2～§3](QUANT.md#2-位模式与零符号)。所有减法是对第二操作数翻转符号后相加，禁止 FMA 或跨步骤代数化简。

### 2.1 固定频率

theta、T、F、beta_fast、beta_slow 取所选 MODEL 配置，j 从 0 到 m-1；下式唯一确定频率位模式，不以宿主 `pow` 或已舍入倒幂代替：

```text
e[j] = R32(R32(2*j) / R32(d))
p[j] = R32(real_pow(theta, e[j]))
f[j] = R32(1 / p[j])
```

基础配置至此结束。YaRN 的分界由实数公式定义，先作 floor/ceil，再按源码钳位；ln、pi 不预先舍入到 binary32：

```text
corr(beta) = d * ln(T / (beta * 2*pi)) / (2 * ln(theta))
low  = max(floor(corr(beta_fast)), 0)
high = min(ceil(corr(beta_slow)), d-1)
den  = R32(max(high-low, 1/1000))
r[j] = clamp(R32(R32(j-low) / den), +0, 1)
s[j] = R32(1 - r[j])
a[j] = R32(R32(f[j] / R32(F)) * R32(1 - s[j]))
b[j] = R32(f[j] * s[j])
f[j] = R32(a[j] + b[j])
```

分界须以独立区间认证到唯一整数，并核对固定参数下与官方 Python binary64 分界相同；不能把一般参数下的实数公式等同于 Python 求值。参照按公式计算并认证，生产嵌入两组经该链核对的最终 FP32 频率位表，表不是第二套规范。幂函数实值 `z=theta^(j/m)` 满足 `z^m=theta^j`，可用精确整数/有理中点比较确定 `p[j]=R32(z)`；YaRN 按上述已舍入基频逐步求值，不能把整个混合公式一次舍入。表值与认证证据随参照交付，不在本文重复十六进制表。

### 2.2 相位与旋转

整数位置在本域可精确表示为 FP32；每个因子执行：

```text
phase[j] = R32(R32(position) * f[j])
c[j] = R32(real_cos(phase[j]))
s[j] = R32(real_sin(phase[j]))
```

sin/cos 消费已经舍入的相位，不消费精确位置乘积；正零相位定义 `s=+0,c=1`。每对 BF16 精确拓宽为 a、b，正向令 t=s，逆向令 t 为 s 原始位翻转符号后的值（含正负零），共同执行：

```text
ac = R32(a*c); bt = R32(b*t)
at = R32(a*t); bc = R32(b*c)
re = R32(ac-bt); im = R32(at+bc)
output_pair = (RNE_BF16(re), RNE_BF16(im))
```

按 Q head/对索引递增、再 KV 对索引递增求值；逆向按 head/对索引递增。每个乘积、加减结果生成后立即要求有限，不允许后续抵消挽救；正负零和次正规合法。最终有限 FP32 可按 QUANT 转为 BF16 Inf，不能钳位，也不允许成功 NaN。位置零仍遵循乘加与零符号语义，不以直接复制旋转尾部替代；正逆连续调用不承诺两次 BF16 舍入后精确还原。

### 2.3 认证方法与预算

频率认证只面向固定模型常量；生产不增加通用 pow/log 接口。sin/cos 采用严格包围实值的区间：以有证明的 pi/2、2/pi 界确定最近象限和范围缩减，缩减区间须留在 `[-pi/4,pi/4]`，以带严格余项界的级数求值并恢复符号/象限。不能唯一确定象限或结果两端 RNE 编码不一致时提高精度，不能先挑一个近似象限；区间跨极值时须显式包含极值，不能只代入两端。

Python 使用标准库整数/有理区间；生产复用既有私有定宽整数构件，独立建立范围缩减、级数尾界与容量证明。两者以二进制定点小数精度 192 起、逐次翻倍至 12288；精度包括认证迭代预算，不是误差容差。固定常量的界、临时整数及乘积容量须容纳位置域放大后的误差和守护位；不能以现有 mHC/Router 的认证证明替代本域证明。pi 常量可用带余项界的 Machin 恒等式认证，生产常量与独立期望不得由被测构件自证。

生产 `src/core/rope_math.cpp` 在 `2^-p` 格点上外向求界：Machin 的 atan 项幅比小于 1/25，循环界为 `p/4+4`；缩减后 Taylor 项幅比小于 1/2，循环界为 `p+8`。两者以首省略项上下界包围余项，累计格点误差继续保留在区间内，不能因达到循环界而接受近似。模型相位小于 C，最近象限小于 C，`pi*q/2 < 2*C`；既有 `Big` 的最大精度加 64 位及双宽乘积加 128 位容纳这些临时量、Machin 系数和级数分母。所有定点乘法精度为 192 的倍增值，满足构件的整 limb 边界；私有相位探针拒绝模型域外值，不扩成通用三角 API。此为整数区间与容量依据，不声称所有位置均在首档精度收敛。

到预算上限仍不能认证即失败，不回退 libm、经验近似或外部高精度库。生产预算固定，仅私有测试入口可缩减以验证耗尽传播；独立验收使用另写的有理区间、中点判定与布局期望，不调用被测频率/三角/旋转核心重算。新证明及用例属于 P0040，不重做旧算术全域证明。

## 3. 参照与生产接口

`ref/rope.py` 的 `rope_qkv(position, profile, q_bf16, kv_bf16)` 返回不可变 Q/KV 元组结果；`rope_attention_inverse(position, profile, input_bf16)` 返回 BF16 tuple。profile 只接受字符串 `base`、`yarn`；编码、position 必须为非 bool 整数，序列一维且长度精确，入口先完整快照并校验，再求值。`trace_` 前缀入口与普通入口共核心，返回不可变记录，`output` 与普通结果相同，其余字段见下表。

生产归 `df_core`，公共头为 `include/df/core/rope.h`，命名空间 `df::core`：

```cpp
enum class RopeProfile : std::uint8_t { kBase, kYarn };
struct RopeWorkspace { std::span<std::uint32_t> rotated_bits; };

void rope_qkv(std::uint32_t position, RopeProfile profile,
              std::span<const std::uint16_t> q,
              std::span<const std::uint16_t> kv, RopeWorkspace work,
              std::span<std::uint16_t> q_out, std::span<std::uint16_t> kv_out);
void rope_attention_inverse(std::uint32_t position, RopeProfile profile,
                            std::span<const std::uint16_t> input,
                            RopeWorkspace work, std::span<std::uint16_t> out);
```

方向由入口固定，不开放方向参数。输入长度精确为 §1 的形状，正式输出容量至少等于对应输入；工作区 `rotated_bits` 存最终旋转 FP32 位，Q/KV 入口至少 `(A+1)*d`，逆向至少 `A*d`。布局为 head 优先、尾部 channel 连续，Q/KV 入口最后追加 KV 尾部。公共尺寸常量引用 MODEL，不提供任意模型配置。私有存储保存定长因子和有界认证临时量，不为完整输入另造结果副本。

| trace 字段（FP32 原始位） | 长度与语义 |
| --- | --- |
| `frequency_bits` | m，所选最终频率 |
| `phase_bits` | m，同次实际相位 |
| `cos_bits` / `sin_bits` | 各 m，正向因子；逆向翻转 sin 符号发生在使用时 |
| `rotated_bits` | 与工作区相同的有效前缀，最终 re/im，尚未转 BF16 |

生产 trace 为 `df::core::detail` 的私有对应入口，观测描述符按值传递，以调用方 span 接收上述阶段。各 span 可有多余容量，只写有效前缀；最终 BF16 沿用正式输出，不复制四个乘积、前缀或上游投影轨迹。所有可能失败的数值求值完成后，才复制未旋转前缀、转换旋转结果并提交正式输出和观测。

## 4. 存储、失败与验证路由

- **预检**：生产描述符按值快照，载荷借用且整个调用期间有效、稳定；只读载荷可以共享。全部位置/profile、长度/容量、字节计数和地址范围、别名及输入编码检查完成前不求值、不写任何调用方存储。基础与 YaRN 都遵守同一输入域，不因某前缀只复制而略过检查。
- **别名**：有效工作区写前缀与全部只读载荷、完整正式输出及观测 span 分离；正式输出和各观测 span 的完整范围互不重叠，其有效写前缀与只读载荷分离。工作区非有效尾部可与只读区域共享，但不得与正式输出或观测的有效写前缀重叠，保证任何写入均不改变该尾部；精确相邻合法，不支持原地旋转。调用方保证非空 span 指向有效存储；不承诺并发修改或多输出提交的观察原子性。
- **失败**：Python 类型/维数错误为 `TypeError`，位置/profile/长度/编码及非有限值为 `ValueError`，认证耗尽为 `ArithmeticError`。生产预检拒绝及中间非有限为 `std::invalid_argument`，认证耗尽为 `std::runtime_error`，内部定宽容量不足为 `std::overflow_error`。外部预检失败时所有存储不变；运行失败只允许有效工作区改变，正式输出和观测的完整范围不变。成功也不写多余容量，Python 不返回部分结果。
- **资源与环境**：生产普通/trace 成功数值路径不动态分配，无递归或按输入容量增长的自动存储，异常对象的运行库分配除外。Python 整数/有理求值与生产整数求值均不依赖调用方舍入或 FTZ/DAZ、不使用 Decimal；要求硬件异常屏蔽，入口成功/拒绝/运行失败均保持完整 MXCSR，不修改 Python Decimal context。此为新增保证，须由 P0040 分别验证，不能从旧组件继承其成立证据。

验证链沿用 [MODEL §4](MODEL.md#4-精确性链条)：独立频率/三角与布局期望先验证 Python 参照，生产只对照上一级同契约参照。验收及错误检出清单只在 P0040；实际交付后在 MODEL §4、[BUILD §7](BUILD.md#7-测试清单) 分别登记覆盖与运行入口，本文不重复状态、运行计数或范围外长清单。
