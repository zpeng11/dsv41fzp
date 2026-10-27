# FP4_ACTQUANT — 压缩 KV 与索引 Q/K 的单行量化契约

本页定义 [P0048](../plan/p0048-fp4-kv-index-quant-closure.md) 的唯一数值与接口契约，选择理由见 [D0040](../plan/decisions/d0040-fp4-kv-index-quant-numerics.md)；状态、验收和证据只归 P/STATUS，契约不表示参照或生产已交付。模型用途与分组来自 [MODEL §2.4、§2.5](MODEL.md)，位模式、零符号、打包及反量化沿用 [QUANT §2～§4、§7](QUANT.md)。下述数值为源码阶段、格式推导或拟定 CPU 规格，不是性能测量；支持与验证环境限 [BUILD §1](BUILD.md#1-支持环境) 的 ENV-A。

## 1. 配置与输入输出

官方阶段来源为只读镜像 `inference/kernel.py:22–38,127–204`，实际调用为 `inference/model.py:537–552,739–763`。源码给出 scale 分支及 inplace 重建顺序；RNE、渐进下溢、拒绝域及环境保证是本页的 CPU 选择，不由 dtype/cast 源码推定 GPU 等价。

| profile | MODEL 固定用途 | 组大小 G | scale 格式 |
| --- | --- | --- | --- |
| `main_kv` | 压缩主 KV | 16 | E4M3FN |
| `index_qk` | Indexer Q/K | 32 | UE8M0 |

单次输入一行 BF16 原始位，长度 K 为正且整除 G；不接受任意组大小、shape、stride、补齐或广播。输出为 K/2 个 packed E2M1 字节与 K/G 个 scale 字节；每组独立取 absmax，低 nibble 对应先出现的元素，规则不随调用方如何拆行改变。入口不判断调用方是否选对了用途或模型向量长度。

所有输入必须有限。`main_kv` 另要求每个 BF16 幅值编码不超过 `0x4528`（2688），即本页选择的 `amax <= 6*448` 保守域；`index_qk` 接受全部有限 BF16。前者不是模型激活上界，也不是 E4M3 cast 溢出阈值的官方结论：它有意不接纳除以 6 后大于最大有限 E4M3 scale 的输入，不采用隐式 scale 饱和。

## 2. 数值阶段

`R32` 为精确实值的一次 binary32 RNE，含渐进下溢和带符号 Inf 上溢；`RBF16` 沿用 QUANT 的 FP32 位到 BF16 转换。BF16 先按位精确拓宽，不经宿主浮点。absmax 以去符号后的幅值位排序，全零组的 amax 为正零。

对每组，令 A 为 absmax，B 为下限后的幅值，T 为 scale 输入，S 为解码后的正 FP32 scale：

| profile | B | T | scale |
| --- | --- | --- | --- |
| `main_kv` | `max(A, 6*2^-9)` | `R32(B / 6)` | 对 T 作 E4M3FN RNE，再精确解码为 S |
| `index_qk` | `max(A, 6*2^-126)` | `R32(B * R32(1/6))` | `e = ceil(log2(T))`，码为 `e+127`，`S=2^e` |

两下限的 FP32 位分别为 `0x3C400000`、`0x01C00000`；`R32(1/6)` 为 `0x3E2AAAAB`。`index_qk` 的 T 是正的正常 FP32，可按官方位域规则从指数和非零尾数求 e，不调用宿主 log。`main_kv` 保留精确除 6 后 R32，不能以已舍入倒数乘法替换其阶段位；也不能把 `index_qk` 的乘倒数偷换成精确除法。[代码阶段、格式推导]

E4M3FN 编码在本入口只接收 `[2^-9,448]` 内的 T，选距离最近的有限正码，中点取原始编码最低位为 0 的候选。所得 scale 码在 `0x01..0x7E`；全零或低于下限的组取 `0x01`。索引配置的 e 在 `-126..126`，scale 码在 `0x01..0xFD`，低于下限的组取 `0x01`。这些范围由 BF16 输入域和上述公式确定，后续独立参照须核验，不作为现成测试证据。

对组内每个元素 x：

```text
u = R32(x / S)
c = copysign(min(abs(u), 6), u)
a = RNE_E2M1(c)
```

E2M1 就近舍入由 QUANT 的原生码点确定；中点取幅值编码最低位为 0 的候选。原始零、商下溢到零和量化到零均保留输入符号，分别使用码点 0/8，不能经整数格零丢失符号。每对 a 按 QUANT 顺序打包。E4M3 scale 向下舍入时 clamp 可以生效；不能套用旧 FP8 激活量化的 clamp 不可达结论。下限仅参与 scale 生成，不直接把低幅度非零输入清零。

BF16 重建只使用同次输出的编码与 scale：

```text
y = RBF16(R32(decode_E2M1(a) * S))
```

乘法和最终转换遵守 QUANT，不将 Inf 钳回有限值；特别是 `index_qk` 的有限输入可能成功重建为带符号 Inf，后续只接受有限值的消费者须自行预检。零乘正 scale 保号。该重建对应官方 inplace 的结果边界，不意味着本接口支持原地覆盖，也不表示缓存或索引消费者已经实现。

## 3. Python 参照与必要观测

`ref/fp4_act_quant.py`：`fp4_act_quant(bf16_bits, profile)` 返回 `(packed, scales)` 两个不可变 tuple；profile 只收 §1 的字符串。输入是一维可索引序列，元素须为非 bool 的 `0..0xFFFF` 整数。入口先核验 profile/元数据，再快照整行并验证全部内容，最后求值；不修改输入，不返回部分结果。非法配置/长度/编码/非有限或超域抛 `ValueError`；错误类型、非整数元素或非一维 memoryview 抛 `TypeError`。

`trace_fp4_act_quant` 与普通入口共核心，返回不可变记录：正式 packed/scales，以及下列 FP32 原始位序列。scale 编码由正式输出提供，nibble 可由 packed 解包，不重复存一份。

| 字段 | 长度 | 含义 |
| --- | --- | --- |
| `amax_bits` | K/G | A |
| `bounded_amax_bits` | K/G | B |
| `scale_input_bits` | K/G | T |
| `quotient_bits` | K | u |
| `clamped_bits` | K | c |

重建组合调用既有 `ref/dequant.py` 的 `dequantize_main_kv` / `dequantize_index_k`（后者同样适用索引 Q 的该量化布局），取 BF16 输出；不在新参照复制反量化算术，不增加另一套重建 API。独立期望不能用这一组合自证。参照只用标准库整数/精确算术，不通过宿主 float 或值级解码往返，不初始化 Torch/TileLang/CUDA，不依赖权重或网络。

## 4. C++ 接口与失败保证

归入 `df_quant`，公共头 `include/df/quant/fp4_act_quant.h`，命名空间 `df::quant`：

```cpp
enum class Fp4QuantProfile : std::uint8_t { kMainKv, kIndexQk };

void fp4_act_quant(std::span<const std::uint16_t> input,
                   Fp4QuantProfile profile,
                   std::span<std::uint8_t> packed,
                   std::span<std::uint8_t> scales);
```

输出容量至少 K/2、K/G，只写结果前缀，尾部不写；读取的完整 input 与两份实际写入前缀须两两不重叠，精确相邻允许，未用尾部不参与重叠判定。私有 trace 使用 §3 的字段与精确长度，全部 trace 写区还须与读取区、正式写区及彼此分离，观测不反向影响数值。

校验次序固定：profile、长度、容量、必要字节计数/地址范围及全部别名检查先于内容读取；全部输入的有限性与配置特定域校验先于任何正式或 trace 写入。非法参数、超域或元数据计数溢出抛 `std::invalid_argument`；拒绝时正式输出与 trace 均不变。重建 Inf 是合法数值结果，不是参数拒绝。调用方保证输入在调用期间不被并发修改；静态位宽以外的协议值由执行器在窄化前拒绝，不伪装成库拒绝。

生产数值路径使用定宽整数位算术，不读取或修改浮点环境；普通、trace 及参数拒绝在调用方舍入/FTZ/DAZ 和预置状态位下保持约定结果与完整 MXCSR 不变。成功路径不进行动态分配，额外暂存不随 K 增长；先行完整域校验后，约定域内的量化没有需要回滚的运行期数值失败。新入口的环境、定宽容量及无失败路径仍须单独验证，不能靠引用旧 helper 代替。

C++ 的 BF16 重建验证直接组合 `dequantize_main_kv` / `dequantize_index_k` 的既有 BF16 重载。新公共接口不增加重建输出、原地写入、通用编码 API 或 pack 容器格式，也不改变旧格式契约版本。

## 5. 验证链与知识路由

新参照的期望独立从精确有理数和格式中点定义构造，生产只直接对照审议通过的新参照；既有反量化组合另以独立期望核对。测试清单、错误检出和最终增量证据只归 P0048，不在本页复制。实际覆盖在 [MODEL §4](MODEL.md#4-精确性链条) 登记，运行入口在 [BUILD §7](BUILD.md#7-测试清单) 登记；参照与生产分别按实际交付记录，不提前扩展覆盖。

官方 cast 的舍入/饱和、FTZ、除法降级与融合须设备仲裁。这里不以源码、CPU 契约或重建组合代替 GPU parity；后续压缩路径真实激活与缓存接线由消费者工作项验证。
