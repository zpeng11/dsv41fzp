# ENGRAM — layer.1 单 token 条件记忆消费契约

本页是 [P0045](../plan/p0045-engram-consumption-closure.md) 的唯一新增契约，选择理由及审议状态见 [D0037](../plan/decisions/d0037-engram-consumption.md)，实施与验收状态只归 P/STATUS。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:296–365,1261–1267` 的消费阶段与 `inference/engram.py:179–184` 的列序；**[CPU]** 为本项目数值/API 选择，**[生产]** 为 C++ 存储与环境约束。模型尺寸、层差异及格式只引用 [MODEL §1、§2.1、§2.6](MODEL.md#1-概览)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述数值是算法或接口规格，不是性能测量，也不推定官方 GPU 逐位等价。

## 1. 材料与责任边界

H、D、C、J、T 分别取 MODEL 的主干残差副本数、隐藏维度、Engram 列数、单行维度与 layer.1 表行数；K=C*J，N=(H+1)*D。公开入口只处理 layer.1、单 token、单进程、完整模型形状的文本消费，不接收层号、形状配置、token_mask 或表加载回调。[CPU]

| 材料 | 编码、布局与长度 |
| --- | --- |
| `residual_bf16` | H*D 个有限 BF16 原始位，`[H,D]` 行连续 |
| `rows.hash_ids` | C 个全局表行号，每项在 `[0,T)` |
| `rows.w_codes` / `rows.scales` | 调用方已取的 C 行，E4M3FN `[C,J]` / E8M0 `[C,J/32]`，各自行连续 |
| `wkv` | 既有 FP8 矩阵描述，形状 `[N,K]`；格式与二维 scale 布局沿用 COMPUTE §9 |
| `q_weight_bf16` / `k_weight_bf16` | 各 H*D 个有限 BF16 原始位，`[H,D]`；不接收预乘后的替代权重 |
| `output_bf16` | H*D 个 BF16 原始位，更新后的残差 |

列序为 n-gram 阶数递增、同阶内 head 递增，具体阶数与头数引用 MODEL。第 c 个行号与第 c 行 weight/scale 必须配对；行号重复时保留各列，不排序或去重。消费入口只验证行号数量、全表范围及材料编码/长度，按所给列序计算；不利用 hash_ids 再取数，也不从材料内容证明行号、桶段归属或 token 选择正确。行选择与材料来源由调用方负责，真实 checkpoint 的字节对应由 §5 负责。[官方][CPU]

行反量化完整继承 [QUANT §4、§7](QUANT.md#4-反量化-api-与布局)，wkv 完整继承 [COMPUTE §9](COMPUTE.md#9-单-token-fp8-矩阵投影)。所有外部内容在求值前完整校验，包括全部 wkv、两份门控权重及全部选定行；不读取整张 Engram 表。调用期间材料保持稳定；入口不执行 I/O、不拥有缓存或跨调用状态。[CPU]

## 2. 新增数值接缝

R、S、B、rsqrt、sigmoid 及有限域逐步检查沿用 [MHC §2、§5](MHC.md#2-基本运算)；sqrt 为 [ROUTER §2、§4](ROUTER.md#2-运算与舍入) 的实数开方一次 FP32 最近偶数舍入。en 沿用 MHC 的模型 norm epsilon，clamp 常量 `c=R(10^-6)` 来自官方 Engram；`a=R(real(1/sqrt(D)))`，认证方法沿用 [SPARSE_ATTENTION §2](SPARSE_ATTENTION.md#2-数值阶段) 的固定 scale，不使用宿主 binary64 幂结果充当规范。BF16 拓宽精确。[官方][CPU]

```text
rows_bf16 = dequantize_engram(rows.w_codes, rows.scales, output=BF16)
kv_bf16   = fp8_linear(flatten_rows(rows_bf16), wkv)
key       = widen(kv_bf16[0:H*D]) reshaped as [H,D]
value     = widen(kv_bf16[H*D:N])
h, q, k   = widen(residual_bf16, q_weight_bf16, k_weight_bf16)

for copy i in increasing order:
    mh = R(S([R(h[i,d] * h[i,d]) for d in increasing order]) / D)
    mk = R(S([R(key[i,d] * key[i,d]) for d in increasing order]) / D)
    rstd[i] = R(rsqrt(R(mh + en)) * rsqrt(R(mk + en)))
    dot_sum = S([R(R(h[i,d] * R(q[i,d] * k[i,d])) * key[i,d])
                 for d in increasing order])
    dot[i]  = R(R(dot_sum * rstd[i]) * a)
    signed_root = copysign(sqrt(max(abs(dot[i]), c)), dot[i])
    gate[i] = sigmoid(signed_root)
    for d in increasing order:
        merged[i,d] = R(h[i,d] + R(gate[i] * value[d]))
output_bf16 = B(merged)
```

两个模型 BF16 接缝是行反量化输出和 wkv 输出，不保留更高精度旁路；key/value 取自同一次矩阵实际输出。统计分别沿每个副本的 D 维计算，不合并 H 份；点积中的 q*k、h 乘权重、再乘 key 各自舍入，两个归一化倒平方根也分别认证后相乘。abs 只清符号位，copysign 从已舍入 dot 取得符号（含负零）；钳位在 sqrt 之前，不将零点门值特判为一半。最终先完成 FP32 乘法与加法，再转 BF16。[官方][CPU]

反量化允许产生 Inf，矩阵允许产生 Inf/NaN，分别保留上游规则；本组合在送入矩阵前检查全部 rows_bf16 有限，在门控前检查全部 kv_bf16 有限，违反时是中间运行失败。门控、统计和 merged 的每个 FP32 结果（含乘积/归约前缀）采用 MHC 的有限域，不能由后续抵消挽救；最终有限 merged 转 BF16 可得到 Inf，成功不含 NaN。不钳位中间溢出、不更改旧组件输出域。[CPU]

## 3. Python 参照与观测

`ref/engram.py` 的冻结描述为 `EngramRows(hash_ids, w_codes, scales)` 与 `EngramParams(rows, wkv, q_weight_bf16, k_weight_bf16)`；wkv 复用既有 FP8Matrix，不新增矩阵格式。公开入口固定 §1 形状：[CPU]

```text
engram_consume(residual_bf16, params: EngramParams) -> tuple[int, ...]
trace_engram_consume(...) -> EngramTrace
```

输入为一维、长度精确的原始位序列，行号及编码只收非 bool 整数，不隐式 flatten、广播或转换 dtype。先核对全部元数据/跨组件形状，再快照全部外部材料并完整检查编码，最后求值；冻结描述不代替每次入口快照。复用既有公开反量化/矩阵组件和必要私有算术，不导入官方实现、不为组合修改旧 oracle。小尺寸测试仅由私有入口复用同一核心，满足矩阵分组及 MHC 统计长度约束，不扩大公开形状域。[CPU]

普通/trace 共核心。不可变 EngramTrace 含普通结果 `output_bf16`，及以下同次接缝的原始位 tuple；不调用组件 trace、不重复矩阵量化。q*k、点积项和 gate*value 的逐元素落点及归约前缀不另存观测，但仍逐步舍入/检查，以独立期望与错误检出验证，不宣称这些未记录阶段的逐字段比对。[CPU]

| 字段 | 类型与长度 |
| --- | --- |
| `rows_bf16` | BF16，K |
| `kv_bf16` | BF16，N，保留 key/value 的原拆分位置 |
| `h_mean_bits` / `h_denominator_bits` / `h_inverse_bits` | FP32，各 H，残差侧均值、加 en 与 rsqrt |
| `key_mean_bits` / `key_denominator_bits` / `key_inverse_bits` | FP32，各 H，key 侧对应阶段 |
| `rstd_bits` | FP32，H，两侧 inverse 的实际乘积 |
| `dot_accumulator_bits` / `dot_rstd_bits` / `dot_bits` | FP32，各 H，点积和、乘 rstd、乘 a |
| `sqrt_bits` / `gate_bits` | FP32，各 H，钳位后平方根幅值、实际门值 |
| `merged_bits` | FP32，H*D |

类型错误为 TypeError，形状/长度/位宽/值域及中间非有限为 ValueError，认证耗尽为 ArithmeticError，其余适用上游异常传播。输入不变，失败不返回部分结果或 trace；不保证并发修改或自定义序列主动修改其他材料时的一致性。rsqrt/sigmoid 的实现方法、认证预算与 Python 环境边界沿用 MHC §5，sqrt 沿用 ROUTER §4；硬件异常须屏蔽，结果不依赖舍入/FTZ/DAZ，控制位及已有 sticky 保持，允许私有 Decimal 新增 sticky，不污染调用方 Decimal context，不承诺 Python 完整 MXCSR 不变。[CPU]

## 4. 生产接口与提交

公共头 `include/df/attn/engram.h`，实现归 `src/attn`、库 df_attn，命名空间 df::attn。构建继承既有 baseline/strict FP 与 core sanitizer scope，不新增 scope；BF16/FP32 分别为 uint16_t/uint32_t 原始位。[生产]

```cpp
struct EngramRows {
  std::span<const std::int64_t> hash_ids;
  std::span<const std::uint8_t> w_codes, scales;
};
struct EngramParams {
  EngramRows rows;
  df::quant::Fp8Matrix wkv;
  std::span<const std::uint16_t> q_weight_bf16, k_weight_bf16;
};
struct EngramWorkspace {
  std::span<std::uint16_t> rows_bf16;
  df::quant::Fp8LinearWorkspace wkv_linear;
  std::span<std::uint16_t> kv_bf16;
  std::span<std::uint32_t> merged_bits;
};
void engram_consume(std::span<const std::uint16_t> residual_bf16,
                    EngramParams params, EngramWorkspace work,
                    std::span<std::uint16_t> out);
```

描述符按值快照、载荷非拥有。只读长度精确；工作区容量至少为 §3 同名字段长度，wkv_linear 沿用 COMPUTE §9.3 的 K 个 code、K/32 个 scale；out 至少 H*D，仅写有效前缀。§3 的各 H 长度统计及非线性阶段使用有界私有自动存储。§2 的全部残差乘加先写 merged_bits 并检查有限，全部可失败操作结束后才以不会失败的 BF16 转换写 out；不靠第二遍重算省略暂存。[生产]

私有 `df::attn::detail::trace_engram_consume` 与普通入口共核心，另接收按值观测描述符，其 span 字段/类型/长度逐项对应 §3 的接缝表，正式结果仍只由 out 接收。所有观测只在完整成功后从同次暂存复制，不另存上游内部轨迹。[生产]

- **联合预检**：全部固定形状、行号数量、容量、计数/字节与地址溢出及存储分离先于外部内容读取；之后完整检查行号范围与全部外部编码，完成前不求值或写调用方存储。允许局部提取必要生产私有检查，不改变旧公开接口或行为；不能先反量化再首次检查后段材料。
- **别名与尾部**：所有有效工作区写前缀彼此分离，并与全部只读材料及完整 out/观测 span 分离；out 与各观测完整范围互不重叠，其有效写前缀与全部只读材料分离。只读区可共享、精确相邻合法，不支持原地覆盖或按阶段生命周期复用有效写区；工作区无效尾部不作为该角色写区，正式输出/观测尾部由完整范围保护。
- **异常与交付**：外部参数错误（含元数据计数溢出）及中间数值域失败为 std::invalid_argument；认证耗尽为 std::runtime_error，内部定宽容量不足为 std::overflow_error。外部拒绝时全部调用方存储不变；运行失败仅有效工作区可变，只读材料及完整 out/观测范围不变。成功后提交不承诺并发观察下的事务原子性。
- **资源与环境**：成功数值路径无动态分配、递归或随输入规模增长的自动存储，异常对象的运行库分配除外。整数算术、rsqrt/sigmoid 认证及预算复用 MHC §6.4，sqrt 复用 ROUTER §6；不调用整个 mHC/router、不扩展其认证上限。普通/观测的成功、外部拒绝及运行失败均保持完整 MXCSR，结果不依赖舍入/FTZ/DAZ，硬件异常须屏蔽；这是新入口的独立验收义务，不外推给 Python。

## 5. 固定层绑定与知识路由

`tools/ckpt_engram.py` 与测试专用 `df_engram_ckpt_exec` 固定同一快照的 layers.1.engram；按实际名称、dtype/shape、字节长度和边界核对 embed.weight/scale、wkv.weight/scale 与 q_weight/k_weight。磁盘布局依据 MODEL §2.1 及 `tools/ckpt_inventory.py:299–309`，不以运行时 dtype 代替磁盘存储格式。[CPU]

对每列 c 的显式行号 r，embed.weight 的相对字节区间为 `[r*J,(r+1)*J)`，embed.scale 为 `[r*(J/32),(r+1)*(J/32))`，分别在所属张量载荷起点限界读取；scale 按同一行号取，不使用矩阵权重的 row//32 映射。保持列序/重复，独立核对实际读取与原始字节，只读取所选行及必要 wkv/q/k 载荷，不遍历整张表；执行器只消费这些有界材料，不新增生产加载器或 pack。[CPU]

同一组可复现人工有限残差及显式行号贯通完整模型形状的全部消费阶段，一次新参照供生产普通/观测及多执行器复用，结果和 §3 接缝按位比较（含零符号和合法最终 Inf）。报告保存行号来源/顺序、每列的张量/区间/weight-scale 配对、原始载荷指纹、快照、共享输入、源码/模块/执行器身份及退出/stdout/stderr；运行起止身份稳定，正式证据须 formal_clean、dirty=false。缺材料、短读、绑定/协议/执行器故障非零退出、不 skip，不用小尺寸或受控探针代替完整真实消费。[CPU]

验收方法、错误检出与运行成本只记 P0045；选择理由只归 D0037。实际交付后向 [MODEL §4](MODEL.md#4-精确性链条) 登记验证链覆盖、向 [BUILD §7](BUILD.md#7-测试清单) 登记运行入口，不把契约定义当作能力成立，也不把显式行号与真实权重称为真实 token→hash 或真实模型激活。[CPU]
