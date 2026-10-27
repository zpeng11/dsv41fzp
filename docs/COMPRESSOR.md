# COMPRESSOR — ratio-2 单 token 压缩 latent 契约

本页是 [P0049](../plan/p0049-compressor-closure.md) 的唯一新增数值、状态及接口契约；选择理由与审议状态见 [D0041](../plan/decisions/d0041-compressor-numerics-state.md)，实施与验收状态只归 P/STATUS。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:429–485,739–763` 的阶段与消费顺序，**[CPU]** 为本项目确定的舍入、状态表示和接口选择；不由源码推定官方 GPU 的归约、融合、TF32、cast 或 FTZ 逐位等价。模型常量与 dtype 唯一引用 [MODEL §1、§2.1、§2.4、§2.8](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述尺寸、位模式及认证预算是规格，不是性能测量。

## 1. 材料与结果

D、L、C 分别取 MODEL 的隐藏维度、head_dim 和上下文上限；公开入口固定完整模型形状、ratio=2、单 token、单进程文本路径。无层号、任意维度、batch、prefill 或会话配置；layer.2 身份由 §5 的真实绑定负责，同形状不能证明同层。[CPU]

| 材料 | 布局与编码 |
| --- | --- |
| `input_bf16` | D 个有限 BF16 原始位，调用方提供该层 Compressor 的输入激活 |
| `wkv_weight_bf16`、`wgate_weight_bf16` | 各 L*D 个有限 BF16，`[channel,input]` 行连续，无 bias |
| `norm_weight_bf16` | L 个有限 BF16，沿用既有 RMSNorm weight 域 |
| `position` | 当前 token 的零基位置，`0 <= position < C` |
| 输入状态 | `next_position` 与两行长度 L 的 FP32 位：`pending_kv_bits`、`pending_score_bits` |
| 正式结果 | 下一状态；仅完成组时产生 L 个 BF16 的 `latent_bf16` |

投影参数以 checkpoint 的 BF16 编码传入，每次乘法前精确拓宽到 FP32，计算及跨步投影结果保持 FP32；不先转 FP8，不增加任意 FP32 权重入口，也不要求另存一份完整 FP32 矩阵。norm weight 的存储和算术沿用 [MHC §1～§3.1](MHC.md#1-接口与输入)。[官方][CPU]

latent 为已归一化、尚未 RoPE 或 FP4 量化的结果；官方 Indexer 要在主 KV 旋转前消费它。本入口不投影索引 K、不旋转、不发布缓存，也不提供 mHC/attn_norm 包装；人工输入不能称作真实模型激活。[官方][CPU]

## 2. 显式状态与数值阶段

### 2.1 单 pending 行

初始状态为 `next_position=0`、两行全部 FP32 正零。每次要求 `position == state.next_position`；状态仅表达一个未完成 token，不含完整组历史或持久 KV。[CPU]

| 调用位置 | 输入状态不变量 | 成功结果 |
| --- | --- | --- |
| 偶数 p | 两行逐位为 `0x00000000`，表示无 pending | 保存当前两份 FP32 投影，`next_position=p+1`；无 latent |
| 奇数 p | 两行均有限，表示 p-1 的原始投影 | 用 pending 与当前投影完成组；交付 latent，两行清为规范正零，`next_position=p+1` |

所有行始终长度 L；奇相位的零投影合法，偶相位不接纳负零或残留非零。终点 `next_position=C` 可作为最后一步的返回状态，但不能继续调用。调用方只在成功后接续返回状态；入口可检查相位和位置一致性，不能证明 pending 的真实调用历史、权重来源或跨调用参数一致性。[CPU]

官方完整状态槽及 `-Inf` 初值不作为本接口的字节布局；本入口只在两个真实 token 都到齐后池化，不让空槽参与算术。完整组完成后清空是本项目规范状态，不以官方保留的旧槽字节为真值；位置 0 的单 token 调用同样只产生 pending，不支持多 token 的 `start_pos=0` 分支。[官方][CPU]

### 2.2 投影与逐通道池化

R、S、B、精确 BF16 拓宽、最大值 tie 与带符号零规则完整沿用 [MHC §2](MHC.md#2-基本运算) 和 [QUANT](QUANT.md)。S 从 FP32 正零开始逐项舍入；不融合乘加、不树形归约、不以精确总和替代前缀和。[CPU]

每个 token 按输出通道 c、输入 k 递增计算两份投影，各自独立：

```text
kv[c]    = S([R(widen(input[k]) * widen(wkv[c,k])) for k in order])
score[c] = S([R(widen(input[k]) * widen(wgate[c,k])) for k in order])
```

两路执行可交错但各自的归约次序不变；结果不落 BF16。偶位置按 §2.1 返回，奇位置令 slot 0 为 pending、slot 1 为当前投影，逐通道计算：[官方][CPU]

```text
m = max(score[0,c], score[1,c])
t[i] = R(score[i,c] - m)                 for i = 0,1
e[i] = E32(t[i])                        for i = 0,1
den = S([e[0], e[1]])
a[i] = R(e[i] / den)                    for i = 0,1
pooled_bits[c] = S([R(kv[0,c] * a[0]), R(kv[1,c] * a[1])])
norm_input_bf16[c] = B(pooled_bits[c])
latent_bf16 = rms_norm(norm_input_bf16, norm_weight_bf16)
```

softmax 只沿两个 token、每通道独立；同值最大值取 slot 0，正负零视为相等。概率保持 FP32，分母不加 epsilon，不以乘倒数、sigmoid 捷径或一次整体舍入替换；池化亦从正零开始按 slot 顺序累加，不能省略首项加零而改变零符号。`E32(t)=R(real_exp(t))`，仅消费已舍入的有限非正 t，含合法下溢到正零；定义、区间认证、固定预算及失败规则复用 [SPARSE_ATTENTION §2.3](SPARSE_ATTENTION.md#23-指数与常量认证)，不实现第二套指数。[CPU]

RMSNorm 直接复用 MHC §3.1，epsilon 固定取 MODEL 的主干配置；池化结果先落 BF16，不能以 FP32 旁路进入归一化，不聚合或重算 RMSNorm 内部 trace。[官方][CPU]

### 2.3 域与失败

全部外部输入、权重和奇相位 pending 须有限；每个 FP32 乘积、归约前缀、差、指数、分母、概率和池化结果均在生成后要求有限，不能由后续抵消挽救。两个有限 score 的减 max 仍可能溢出，遇此运行失败；分母须正且有限，下溢到次正规或带符号零合法，不钳位或切换算法。[CPU]

池化后 B 可能产生 Inf；该值在进入有限输入域的 RMSNorm 前成为组合运行失败，不改写旧转换规则。RMSNorm 内部有限域完整继承 MHC §5；最终 BF16 latent 仍允许其合法 Inf 结果，成功不含 NaN，不为尚未实现的下游预设更窄输出域。[CPU]

## 3. Python 参照与观测

`ref/compressor.py` 定义冻结 `CompressorParams(wkv_weight_bf16, wgate_weight_bf16, norm_weight_bf16)`、`CompressorState(next_position, pending_kv_bits, pending_score_bits)` 与 `CompressorOutput(state, latent_bf16)`。参数/状态为被动描述，每次入口仍完整校验并快照；输出状态的两行及存在时的 latent 均为不可变原始位 tuple。[CPU]

```text
compressor_step(input_bf16, position, state, params) -> CompressorOutput
trace_compressor_step(...) -> CompressorTrace
```

未完成组的 `latent_bf16` 为 None，不以零向量代替。不可变 `CompressorTrace` 含 `output` 与同次计算的以下接缝，不复制正式 latent，不另存逐乘积/前缀和、概率或 RMSNorm 内部轨迹：[CPU]

| 字段 | 长度与编码 | 未完成组 |
| --- | --- | --- |
| `kv_projected_bits`、`score_projected_bits` | 各 L，FP32 | 正常提供 |
| `pooled_bits`、`norm_input_bf16` | 各 L，FP32 / BF16 | 各为 None |

普通/trace 共核心，先检查全部外部元数据、类型、形状和位置关系，再快照并完整验证全部外部内容，最后求值；包括本步不消费的 norm weight 和偶相位空状态。序列一维、长度精确，编码及位置只收非 bool 整数，不隐式 flatten、广播或转换 dtype；类型/维数错误为 TypeError，长度、编码、相位及外部/运行数值域失败为 ValueError，认证耗尽为 ArithmeticError。失败不返回部分状态、结果或 trace，输入不变；不保证并发修改或自定义序列主动改变其他材料的一致性。[CPU]

精确算术及指数复用既有标准库整数/有理数构件，RMSNorm 复用既有入口，不因组合修改旧 oracle；不初始化 Torch/TileLang/CUDA 或依赖网络、权重。私有小尺寸入口共核心，ratio 仍固定，形状取组件约束交集，不扩大公开域。Python 环境边界沿用 MHC §5，不把 C++ 的完整 MXCSR 保证外推给参照。[CPU]

## 4. C++ 接口与整体提交

公共头 `include/df/attn/compressor.h`，命名空间 `df::attn`，实现归 df_attn；依赖及 core sanitizer scope 沿用 BUILD，不新增通用线性层、softmax 或会话框架。BF16/FP32 用 uint16_t/uint32_t 原始位。[CPU]

```cpp
struct CompressorParams {
  std::span<const std::uint16_t> wkv_weight_bf16, wgate_weight_bf16;
  std::span<const std::uint16_t> norm_weight_bf16;
};
struct CompressorStateIn {
  std::uint32_t next_position;
  std::span<const std::uint32_t> pending_kv_bits, pending_score_bits;
};
struct CompressorStateOut {
  std::span<std::uint32_t> pending_kv_bits, pending_score_bits;
};
struct CompressorWorkspace {
  std::span<std::uint32_t> kv_projected_bits, score_projected_bits, pooled_bits;
  std::span<std::uint16_t> norm_input_bf16;
  df::core::RmsNormWorkspace norm;
};
struct CompressorStep {
  std::uint32_t next_position;
  bool completed;
};
CompressorStep compressor_step(
    std::span<const std::uint16_t> input_bf16, std::uint32_t position,
    CompressorStateIn state, CompressorParams params,
    CompressorStateOut next_state, CompressorWorkspace work,
    std::span<std::uint16_t> latent_out);
```

描述符按值快照、载荷非拥有且调用期间稳定。全部只读长度按 §1 精确匹配，next_state 两行也各恰为 L；所有工作区字段至少 L，norm 容量继承 MHC §6.1；latent_out 始终至少 L。成功返回 `next_position=position+1`，completed 仅在奇位置为 true；偶位置不写 latent_out，奇位置只写其 L 长度前缀，尾部始终不写。[CPU]

- **联合预检**：全部形状、位置/相位元数据、容量、计数/字节/地址溢出及存储关系先于外部内容读取；全部外部内容通过前不求值、不写调用方存储。尚未生成的 norm 输入只预检长度/地址，不用占位数值调用 RMSNorm 验证参数。
- **存储**：沿用 [MHC §6.2](MHC.md#62-预检存储与提交) 的只读共享、有效工作区前缀、完整正式输出/观测范围与尾部保护。next_state 两行、latent_out 及各观测完整范围两两分离；工作区有效前缀彼此分离，并与全部只读材料和上述完整范围分离；正式/观测有效写前缀与全部只读材料分离。规则不随 completed 分支放宽，state 与 next_state 不支持同址更新或部分重叠，不按阶段复用写区，精确相邻允许。
- **提交**：投影、池化及 norm 输入落工作区。完成组调用既有 rms_norm，以正式 latent_out 接收其成功后提交；该首次正式写入之后，只做不会失败的状态清零、观测复制及按值返回，不新增检查、分配或求值。未完成组在全部投影成功后才复制 next_state。两条路径均不以第二遍重算省略暂存。
- **失败**：外部错误（含元数据溢出）及中间数值域失败为 std::invalid_argument，认证耗尽为 std::runtime_error，内部定宽容量不足为 std::overflow_error。外部拒绝时全部调用方存储不变；运行失败仅有效工作区可变，全部只读材料、next_state、latent_out 和观测完整范围不变，不返回部分 CompressorStep。成功后提交不承诺并发观察下的事务原子性。
- **观测/资源/环境**：私有 `df::attn::detail::trace_compressor_step` 共核心，按值 span 描述符对应 §3 四字段，容量各至少 L，均先纳入联合预检。仅成功后复制同次暂存；偶位置只写两个投影字段，另外两个完整观测范围保持不变。成功路径不动态分配、不递归、不创建随输入规模增长的自动存储；异常对象运行库分配除外。基本算术、指数和 RMSNorm 复用既有整数构件，认证上限不扩展，仅私有测试入口可缩减预算。普通/观测成功、外部拒绝和运行失败均须独立验证完整 MXCSR 不变，结果不依赖舍入/FTZ/DAZ，硬件异常须屏蔽。

## 5. layer.2 绑定与知识路由

`tools/ckpt_compressor.py` 与测试专用 `df_compressor_ckpt_exec` 固定同一快照的 `layers.2.attn.compressor.{wkv.weight,wgate.weight,norm.weight}`，按实际名称、BF16 存储 dtype、MODEL 的形状、字节长度及载荷边界核验。wkv/wgate 的运行时 FP32 语义来自精确拓宽，不把磁盘载荷误读为 FP32，也不引入新 pack 或生产加载器。[官方][CPU]

同一组可复现人工有限 BF16 输入从初始空状态逐 token 贯通多个完整组及未完成尾部；上一正式状态原样进入下一步，不以预期状态替代。一次新参照供普通/trace 和多执行器复用，对照规范状态、完成标志、latent 及 §3 适用接缝，含零符号与合法最终 Inf；不拼接旧组件报告，不把官方状态槽字节当本接口期望。[CPU]

报告保存快照、实际张量及区间、原始载荷指纹、BF16 拓宽核验、共享输入/位置/初始状态、逐步结果、源码/模块/执行器身份及退出/stdout/stderr；正式证据须 formal_clean、dirty=false、运行窗口身份稳定。缺材料、短读或绑定/协议/执行器故障非零退出、不 skip。[CPU]

验收方法、错误检出与成本归 P0049，理由归 D0041；实际交付后分别向 [MODEL §4](MODEL.md#4-精确性链条)、[BUILD §7](BUILD.md#7-测试清单) 登记覆盖与入口，不以契约存在代替实现或把池化/状态子集称作 K-A3 全部完成。[CPU]
