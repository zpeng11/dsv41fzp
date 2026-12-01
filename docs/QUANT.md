# QUANT — 格式、反量化、激活量化与分组点积

量化格式、逐元素反量化、动态激活量化、分组点积与线性层的 CPU 数值契约。模型用途与分组大小见 [MODEL §2](MODEL.md#2-结构与格式)；生产真源为 `src/quant`，Python 参照在 `ref/`。本页数字均为规格或算术约束，不是性能测量。

## 1. 来源

- **[MX]** [OCP Microscaling Formats (MX) v1.0，Sep 2023](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)：§5.3、Table 5（E2M1）、Table 7（E8M0）、Table 2（E4M3）。原件 SHA256 `d195d6a36dd4a0c89064af0c479bcaad5c0fe29d63f628502ea6d7c4b4279421`，取自 [存档快照](https://web.archive.org/web/20261002180025id_/https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)。
- **[FP8]** [arXiv:2209.05433v2](https://arxiv.org/abs/2209.05433v2) Table 1：E4M3FN 特殊编码、bias 与次正规范围。
- **[BF16]** [PyTorch BFloat16.h](https://raw.githubusercontent.com/pytorch/pytorch/main/torch/headeronly/util/BFloat16.h) `detail::round_to_nearest_even`（2026-10-10 快照，SHA256 `302c7ba9e45d361efc5ef6ebce3b67a0cc4083bd09b60851e350273d650ff48b`，浮动 main，未 pin commit）。
- **[PTX]** [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) §5.2.3、§6.5.2、§9.7.3：仅作浮点契约依据。
- **[代码]** 官方只读镜像，来源见 [PROVENANCE](../third_party/reference/PROVENANCE.md)；下文行号均指该镜像。
- **[CPU]** 本项目选择：官方源码未确定的归约顺序、舍入、下溢与拒绝域。

## 2. 格式与位模式

| 格式 | 契约 | 依据 |
| --- | --- | --- |
| E2M1 | `S EE M`，bias 1；`0000` 正零、`1000` 负零；无 Inf/NaN | [MX] Table 5 |
| E4M3FN | `S EEEE MMM`，bias 7；含次正规与正负零；`0x7F/0xFF` 为 NaN，无 Inf；非 FNUZ | [MX] Table 2、[FP8] |
| E8M0 / UE8M0 | 无符号，bias 127；`0x00..0xFE` 为 `2^(code-127)`，`0xFF` 为 NaN；无零与 Inf；`0x00` 在 FP32 中是次正规数 | [MX] Table 7 |
| BF16 | `S EEEEEEEE MMMMMMM`；解码为位段左移 16 位到 FP32，含次正规、正负零、Inf、NaN | [BF16]、[PTX] |

官方 `convert.py:13–15` 的 FP4_TABLE 把码点 8 写成正零；本项目解码为负零，其余码点与官方常量按位相同。[代码][MX]

E2M1 整数格为解码值乘二的精确整数；正负零都映射为整数零，反向规范编码为码点 0。打包时低 nibble 是最后维中先出现的元素，逻辑最后维须为偶数，逐行配对，不截断、不填充；来自 int8 存储的数据按位重解释为原始字节。[代码] `convert.py:31–34`

## 3. 浮点运算

令 `R32` 为一次 binary32 RNE（中点取偶），所有链条中的每步结果立即落到 FP32，不跨步保留额外精度。[CPU]

- **乘法**：先把操作数落到 FP32，精确乘整数有效数，再做一次 R32。次正规渐进下溢；有限非零乘积的零符号为操作数符号异或；上溢为带符号 Inf，不钳制。不依赖宿主 FP32 乘法、FTZ 或库 dtype。
- **加法**：精确异号相消为正零；同号零相加保号，异号零相加为正零。NaN 传播；异号 Inf 相加为 NaN；Inf 与有限数或同号 Inf 相加保留 Inf。
- **FP32 → BF16**：对 FP32 位做 RNE；有限溢出转 Inf，次正规按 RNE，保留正负零。`encode_bf16` 先到 FP32 再到 BF16，不是 binary64 直接舍入到 BF16。NaN 规范化为保号 quiet NaN。
- **比较规则**：有限值、零与 Inf 按位比较；NaN 只按分类比较，不承诺 payload、quiet/signaling 状态或符号。

## 4. 给定 scale 的反量化

入口与 MODEL §2.1～§2.3 的用途一一对应，Python 在 `ref/dequant.py`，C++ 在 `include/df/quant/dequant.h`（每个入口各有 FP32 与 BF16 位模式输出）：

| 入口 | 数据 | scale |
| --- | --- | --- |
| `dequantize_expert` | 二维 packed E2M1 | 逐行分组 E8M0 |
| `dequantize_fp8_weights` | 二维 E4M3FN | 二维块 E8M0，shape 为行列块数向上取整（含尾块） |
| `dequantize_engram` | 二维 E4M3FN 行 | 逐行 E8M0 |
| `dequantize_swa` | E4M3FN，支持批维 | 沿最后维分组 E8M0 |
| `dequantize_main_kv` | packed E2M1，支持批维 | 沿最后维分组 E4M3FN |
| `dequantize_index_k` | packed E2M1，支持批维 | 沿最后维分组 E8M0 |

数据与 scale 都是连续 row-major 存储，shape 精确匹配，不广播、不转置、不推断 scale；packed E2M1 的存储最后维是逻辑最后维的一半。逐行路径要求最后维整除组大小。NaN 数据、NaN 或非正 scale 被拒绝；合法输入的乘积可上溢为 Inf，不钳制。BF16 输出只是独立的输出边界，不表示任何 GEMM 须在乘 scale 后提前舍入。[CPU]

官方落点按路径不同：Engram `model.py:319–320` 与转换器 `convert.py:157–173` 的 wo_a 路径有明确 BF16 落点；KV/SWA 的 inplace 量化回写输入 dtype（`kernel.py:82–86,167–172`）；专家路径 `kernel.py:538–553` 是 FP4→FP32→FP8 后 GEMM，再对累加值乘 scale。逐元素反量化的验证不能推出移动 scale、提前 BF16 或整数点积改写的等价性。[代码]

## 5. 分组点积

两条单输出点积链共用 §3 的算术，块大小 32，块与块内元素都按 K 递增：

```text
acc = +0
for j in ascending K-block order:
    dot = +0
    for r in 0..31:
        i = 32*j + r
        dot = R32(dot + R32(decode(a_codes[i]) * decode(w_codes[i])))
    after_a = R32(dot * decode_e8m0(scale_a[j]))
    block   = R32(after_a * decode_e8m0(scale_b[j]))
    acc     = R32(acc + block)
fp32_result = acc
bf16_result = RNE_BF16(fp32_result)
```

| 入口 | 激活 | 权重 | 权重 scale |
| --- | --- | --- | --- |
| `expert_grouped_dot`（`ref/compute.py`） | E4M3FN | packed E2M1，K/2 字节 | 逐输出行，K/32 个 E8M0 |
| `fp8_grouped_dot`（`ref/fp8_compute.py`） | E4M3FN | E4M3FN，K 字节 | 二维 `[ceil(N/32), ceil(K/32)]`，行 n 的第 j 块用 `scale_b[n//32, j]` |

- 依据：`model.py:27–30,186–205` 将激活与权重沿 K 每 32 元素分组、scale 为 UE8M0；FP8 权重为 `[N,K]`（`model.py:225–233`）。`kernel.py:227–307,478–557` 给出块内 GEMM、`(block_dot * scale_a) * scale_b`、FP32 跨块累加与 BF16 输出。E2M1 有限值可由 E4M3FN 精确表示，CPU 直接用解码值。[代码]
- 禁止树形归约、精确求和后一次舍入、跨块重排、交换或合并两份 scale、先逐元素反量化再点积、乘加融合与提前 BF16。[CPU]
- K 为正且整除 32；NaN 激活/权重编码与 NaN scale 被拒绝。合法输入产生的中间或最终 Inf/NaN 是结果，不是拒绝；scale 严格为正，中间 Inf 乘 scale 保持原符号。[CPU]
- 官方 `T.gemm` 的内部归约、有效累加精度、融合与 FTZ 未由源码确定；以上顺序 R32 与渐进下溢是 CPU 选择，不推定 GPU 逐位等价。[CPU]

## 6. FP8 动态激活量化（`act_quant`）

模型实际调用为 `act_quant(x, 32, "ue8m0", float8_e8m0fnu)`（`model.py:27–30,181–198`），FP4 与 FP8 线性层共用；专家 w2 的输入在 `model.py:841–851` 转回 BF16。阶段来自 `kernel.py:22–38,74–91`。[代码] 输入为单行有限 BF16，K 整除 32；输出 K 个 E4M3FN 编码与 K/32 个 E8M0 scale。

```text
for each group of 32 elements:
    amax         = max(abs(x))                 # 按 BF16 幅值位比较
    bounded_amax = max(amax, fl32(1e-4))       # 0x38D1B717
    product      = R32(bounded_amax * fl32(1/448))   # 0x3B124925
    e            = ceil(log2(product))         # 位域求法
    scale_a[j]   = e + 127
    for each x: a_code = R8(clamp(R32(x / 2^e), -448, 448))
```

- `R8` 为 E4M3FN RNE。商渐进下溢，原始零与下溢零都保号，负零编码 `0x80`。
- 乘积阶段不能用精确 `amax/448` 替代：两者在 BF16 域上指数、scale 与编码相同，但乘积位可能不同，例如 amax `0x38D2` 时源码乘积位为 `0x34700001`，精确除再 R32 为 `0x34700000`。
- 全零组或低于下限时 e = −22、scale 码 `0x69`；下限不把低幅值非零元素清零（全组 `2^-14` 编码为 `0x78`，`2^-15` 为 `0x70`）。
- 全部有限 BF16 amax 上指数范围 −22～120、scale 码 `0x69～0xF7`，`amax/2^e ≤ 448` 恒成立，clamp 不可达但保留为阶段。该结论不外推到 FP32 输入。
- 中间阶段位是契约一部分：BF16 次正规被冲零或商下溢规则错误时，最终编码仍可能是同号零。

## 7. FP4 激活量化（压缩 KV 与索引 Q/K）

阶段来源 `kernel.py:22–38,127–204`，调用方 `model.py:537–552,739–763`。[代码] 单行 BF16，K 整除组大小 G；输出 K/2 个 packed E2M1 与 K/G 个 scale。

| profile | 用途 | G | scale 格式 | B（下限后） | T（scale 输入） | S |
| --- | --- | --- | --- | --- | --- | --- |
| `main_kv` | 压缩主 KV | 16 | E4M3FN | `max(A, 6*2^-9)`（`0x3C400000`） | `R32(B / 6)` | T 经 E4M3FN RNE 后精确解码 |
| `index_qk` | Indexer Q/K | 32 | UE8M0 | `max(A, 6*2^-126)`（`0x01C00000`） | `R32(B * R32(1/6))`（`0x3E2AAAAB`） | `2^e`，`e = ceil(log2(T))`，码 `e+127` |

```text
u = R32(x / S);  c = copysign(min(abs(u), 6), u);  a = RNE_E2M1(c)
reconstruct: y = RBF16(R32(decode_E2M1(a) * S))
```

- 输入必须有限；`main_kv` 另要求 BF16 幅值编码不超过 `0x4528`（2688，即 `6*448`）。这是 CPU 选择的保守域，不是模型激活上界。[CPU]
- `main_kv` 保留精确除 6，`index_qk` 保留乘已舍入的倒数，两者不可互换。`main_kv` 的 scale 码在 `0x01..0x7E`，`index_qk` 的 e 在 `-126..126`、码在 `0x01..0xFD`；低于下限的组取 `0x01`。
- E2M1 中点取幅值编码最低位为 0 的候选；零保号（码点 0/8）。E4M3 scale 向下舍入时 clamp 可生效，不能套用 §6 的 clamp 不可达结论。
- 重建由 §4 的 `dequantize_main_kv` / `dequantize_index_k` 完成；`index_qk` 的有限输入可能重建为带符号 Inf，只接受有限值的消费者须自行预检。

## 8. 线性层

- **FP4 专家线性层** `expert_linear`（`include/df/quant/linear.h`）：一次 `act_quant(input)`，其输出供全部输出行的 `expert_grouped_dot` 消费。权重按输出行连续存储，每行 K/2 字节与 K/32 个 scale；w1/w3 与 w2 只有 N/K 不同。输出 FP32 或 BF16 位。
- **FP8 矩阵线性层** `fp8_linear`（`include/df/quant/fp8_linear.h`，`ref/fp8_linear.py`）：E4M3FN 权重 `[N,K]` 与 E8M0 scale `[N/32,K/32]`，N、K 为 32 的正整数倍，不支持尾块、转置或 bias。一次 `act_quant(input)`，输出行 r 读取 `w_codes[r*K:(r+1)*K]`，第 j 块用 `scale_b[(r//32)*(K//32)+j]`，按 §5 的 BF16 输出写入。只有 BF16 输出。

FP8 线性层的默认关闭输出行并行由 `DF_PROJECTION_ROW_PARALLEL=1` 启用，worker 配置与复现见 [BUILD §3.5](BUILD.md#35-cpu-层级归因与热点对照)。一次 act_quant 的结果在各行间只读共享；每行分组点积、scale 顺序和最终 BF16 舍入保持不变，普通、bound、trace 共用行核。[CPU]（P0085）

## 9. 实现与环境

- **C++ 入口**：`df::quant`，库 `df_quant`；头文件为 `codec.h`、`dequant.h`、`compute.h`（两种点积）、`act_quant.h`、`fp4_act_quant.h`、`linear.h`、`fp8_linear.h`。调用方提供连续存储与输出缓冲，库不分配；非法参数抛 `std::invalid_argument`，元数据计数溢出抛 `std::overflow_error`，失败时输出不变。
- **数值路径**：全部以定宽整数位运算构造，不执行宿主浮点运算，不读写调用方浮点环境。在 [BUILD §1](BUILD.md#1-支持环境) ENV-A 上，所有入口在 [BUILD §7](BUILD.md#7-测试清单) 的八模式 MXCSR（含状态位预置）下与 `ref/` 逐位一致且完整 MXCSR 不变；上溢用例 `-448 × 2^127` 在向上舍入下仍为 `-inf`，次正规乘积与 E8M0 `0x00` scale 不被 FTZ/DAZ 冲刷。
- **FP4 乘积查表**：`DF_EXPERT_PRODUCT_LOOKUP=1` 在共用点积核心用 E4M3FN 与 E2M1 幅值码索引只读表，乘积符号（含零）单独恢复。表由生产 scalar 的格式解码与乘法生成；逐项 R32 加法、两次有序 scale 乘法与跨块累加不变。默认 scalar、普通/bound/trace 分发与运行入口见 [BUILD §3.4](BUILD.md#34-cpu-fp4-专家乘积查表)。[代码]（P0084）
- **独立期望**：参照测试以标准库 `Fraction` 位域定义、精确算术与相邻格点 RNE 构造期望，不调用被测 helper；C++ 测试以 `ref/` 为上一级。
- **格式契约版本**：`format_contract_version()` 返回 `src/quant/contract.h` 常量，与引擎 `VERSION` 独立；位模式、零符号、打包次序或失败契约变化时递增。当前值：

格式契约版本：1

## 10. 待设备仲裁

官方 `reduce_absmax`/`T.max` 的 NaN 语义、编译后的 fast-math/FTZ、乘除指令选择、FP8/E8M0 cast 的舍入与饱和、多行分块是否影响单行结果、`T.gemm` 内部归约顺序。CPU 契约与源码阅读不能代替 GPU parity。
