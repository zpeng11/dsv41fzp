# INDEXER — 显式历史上的单 query Full 索引器契约

本页是 [P0051](../plan/p0051-full-indexer-closure.md) 的唯一新增数值与接口契约，取舍及审议状态见 [D0043](../plan/decisions/d0043-full-indexer-numerics.md)；契约不表示参照、生产或验收已交付。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:181–207,502–580,728–776`、`kernel.py:127–204` 的阶段与布局；确定的归约、舍入、有限域、同分规则及接口为 **[CPU]** 选择，不推定官方 GPU 逐位等价。模型常量及 dtype 唯一引用 [MODEL §1、§2.1、§2.4～§2.5](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述数值为规格、格式推导或 CPU 选择，不是性能测量。

## 1. 输入、历史与结果

D、R、H、I、d、C、K 分别取 MODEL 的隐藏维度、q_lora、index_n_heads、index_head_dim、RoPE 维度、上下文上限和 index_topk。公开入口固定完整模型形状、ratio=2、单 query Full 模式，不接受层号、任意 shape、候选池、batch 或 head 分片。[CPU]

| 材料 | 连续布局与域 |
| --- | --- |
| `x_bf16` | D 个有限 BF16 原始位，视为当前 token 的 attn_norm 输出 |
| `qr_bf16` | R 个有限 BF16，视为同一 x 经 `q_norm(wq_a(x))` 的正式结果 |
| `wq_b` | Indexer 自己的 FP8 `[H*I,R]` 矩阵及对应块 scale，沿用 COMPUTE §9 |
| `weights_proj_bf16` | H*D 个有限 BF16，`[head,input]` 行连续，无 bias |
| `position` | 当前 token 绝对下标 p，整数 `0 <= p < C` |
| `history.packed` / `history.scales` | 分别 N*I/2、N*I/32 个字节，行优先；每行是同组的索引 K 编码与 UE8M0 scale |

历史行数由位置唯一推导：`N=(p+1)//2`，不另收行数或稀疏行号。快照必须是压缩槽 `0..N-1` 的完整连续前缀，行 j 对应组首位置 `2*j`；奇数 p 完成的新组在当步已可见，偶数 p 的 pending 组不得加入。只有这些行属于输入，不接受未来占位行、缺组或以候选子集替代 Full 历史。[官方][CPU]

正式结果为 M 个 `int32` 压缩槽索引，`M=min(K,N)`，无重复且严格按槽号升序。不添加 SWA 偏移，不返回打分排序、补位或 `-1`；N=0 时结果为空。后续 attention 组合负责偏移及与 SWA 合并，本入口不证明历史来源、qr/x 的同源性或跨调用参数一致性，也不拥有缓存。[CPU]

历史采用 [COMPRESSED_KV §1～§2](COMPRESSED_KV.md#1-材料位置与行产物) 的索引行布局，解码规则只引用 [QUANT §4、§7](QUANT.md#4-反量化-api-与布局)。接收既有解码器允许的全部非 NaN scale 编码，不把 P0048 实际生成范围当成外部编码上限；每行实际 BF16 重建必须全部有限。scale 非法或重建非有限属于外部材料拒绝，不改变旧量化/解码的合法输出域。[CPU]

## 2. 接线与新增数值语义

`R32` 为实值结果的 binary32 最近偶数舍入，乘加分开、渐进下溢及零符号引用 [ROUTER §2](ROUTER.md#2-运算与舍入)；`B` 为 [QUANT §2～§3](QUANT.md#2-位模式与零符号) 的 FP32→BF16 RNE，`widen` 为按位精确拓宽。下述阶段都消费同次实际结果，不用更高精度旁路。[CPU]

### 2.1 Q 与混合权重

完整外部预检后，N>0 时依次执行：[官方][CPU]

```text
q_projected = fp8_linear(qr_bf16, wq_b)
q_rotated = forward_rope_rows(q_projected, position=p, profile=yarn)
for head in increasing order:
    q_packed[head], q_scales[head] = fp4_act_quant(q_rotated[head], index_qk)
    q_reconstructed[head] = dequantize_index_k(q_packed[head], q_scales[head], bf16)
weights_projected = bf16_grouped_linear(x_bf16, g=1, n=H, k=D, weights_proj_bf16)
weights_scaled[head] = B(R32(widen(weights_projected[head]) * mixing_scale))
```

FP8 矩阵、BF16 分组线性、旋转和量化/重建分别只复用 [COMPUTE §9](COMPUTE.md#9-单-token-fp8-矩阵投影)、[ATTENTION_PROJECTION §7.1](ATTENTION_PROJECTION.md#71-独立分组收缩)、[ROPE §2](ROPE.md#2-数值语义)、[FP4_ACTQUANT §1～§2](FP4_ACTQUANT.md#1-配置与输入输出)。每头 Q 行宽为 I，只旋转尾部 d 个通道；同一 p 的 YaRN 因子供所有头复用，不使用 K 的组首位置、基础频率或主注意力 Q。量化按头/通道分组，不跨模型行边界；重建只消费同次编码。只复用必要私有单行 RoPE 核心，不填充假 KV、不扩展旧公开形状或复制旋转算术。[CPU]

`mixing_scale = R32(real(I^(-1/2) * H^(-1/2)))`，生产嵌入位为 `0x3C800000`；由 MODEL 的固定参数及精确平方关系可得实值为 `2^-6`。该常量须独立用有理中点核验，不在运行时调用 sqrt/pow，不把官方 Python binary64 求值自动当作 CPU 规范。先把 `weights_proj` 结果落 BF16，再乘固定系数并再次落 BF16；权重可为负，不作 ReLU、softmax 或归一化。[官方阶段][CPU 落点]

### 2.2 点积、加权与选择

逐行解码历史 K 为 BF16；对槽 j 按 head h、通道 c 递增求值：[CPU]

```text
head_sum = FP32 +0
for head h:
    dot = FP32 +0
    for channel c:
        product = R32(widen(q_reconstructed[h,c]) * widen(k_reconstructed[j,c]))
        dot = R32(dot + product)
    dot_bf16 = B(dot)
    relu_bf16 = +0 if dot_bf16 <= 0 else dot_bf16
    weighted_bf16 = B(R32(widen(relu_bf16) * widen(weights_scaled[h])))
    head_sum = R32(head_sum + widen(weighted_bf16))
score_bf16[j] = B(head_sum)
```

每项乘积、点积前缀和、缩放/加权乘积及 head_sum 均生成后立即要求有限；每次 BF16 落点也须有限，不能先把负 Inf 经 ReLU 清零或依靠后续抵消。每个头都参与归约，零项不跳过；ReLU 将正负零及负数统一为 BF16 正零，加权乘法仍保留正常零符号。禁止 FMA、树归约、精确求和后一次舍入、将 scale 移入点积或用整数格改写替代本顺序。[CPU]

在全部 N 个有限 score 上按“分数数值降序、同分槽号升序”取前 M 个，再把选中的槽号升序排列。正负零视为同分；不按原始位无符号排序。仅按位置推导的 N 行可见，无掩码槽参与算术或 top-k；本单 query 完整前缀边界不产生不可达候选。官方 `topk` 未规定跨设备同分选择，固定 tie 是 CPU 选择。[官方阶段][CPU]

### 2.3 域、空历史与整体交付

已验收组件保留原域。Q 投影或旋转合法产生的 BF16 非有限值在进入后继有限阶段时作为本组合运行失败；index_qk 的有限输入可合法重建 Inf，本入口在打分前拒绝该重建，不饱和、不套用 main_kv 幅值上限。weights_projected 的非有限结果亦不能先缩小再消费。生成后的错误均是运行失败，不追溯为外部拒绝；后续组件成功不挽救前序非有限阶段。[CPU]

N=0 是独立空分支：仍完整验证全部外部元数据、x/qr、两张权重及 scale，之后直接返回空结果；不执行投影、频率认证、量化或打分。不伪造零 Q/权重/分数作为实际轨迹，§3 的观测字段均为空。任何非空路径的失败不交付部分索引或观测。[CPU]

## 3. Python 参照与最小观测

拟由 `ref/full_indexer.py` 定义冻结的 `FullIndexerParams(wq_b, weights_proj_bf16)` 和 `FullIndexerHistory(packed, scales)`，矩阵描述复用既有 FP8 类型；普通结果为不可变 `tuple[int,...]`。[CPU]

```text
full_indexer(x_bf16, qr_bf16, position, history, params) -> tuple[int, ...]
trace_full_indexer(...) -> FullIndexerTrace
```

描述是被动材料，每次入口仍完整校验并快照。先验证全部类型、位置、形状、元数据，再取得所有载荷的不可变快照并完整验证编码/外部有限域及历史 BF16 重建，最后求值；不消费半份旧材料和半份新材料。序列一维、长度精确，位置和原始编码只收非 bool 整数，不隐式 flatten、广播、转换 dtype 或接受生成器。类型错误为 TypeError，长度、编码、外部或运行数值域失败为 ValueError，继承认证耗尽的 ArithmeticError；输入不变，不保证自定义序列或并发主动修改其他材料的一致性。[CPU]

不可变 trace 含 `output` 及下列同次实际接缝。普通/trace 共核心，成功后交付，不重算；N=0 时以下字段长度均为零。[CPU]

| 字段 | 编码及非空长度 |
| --- | --- |
| `q_projected_bf16`、`q_rotated_bf16` | BF16，各 H*I，head/channel 连续 |
| `q_packed`、`q_scales` | 字节，分别 H*I/2、H*I/32 |
| `weights_projected_bf16`、`weights_scaled_bf16` | BF16，各 H |
| `score_bf16` | BF16，N，槽号顺序 |

不聚合旧投影/RoPE/量化内部 trace，不复制可由编码重建的 Q、历史 K、全部逐头逐槽矩阵或逐项前缀和。新增打分落点的独立期望与适用错误检出归 P0051，不靠所选索引不变就判定分数正确。[CPU]

参照仅用标准库整数/精确算术及既有组件，不初始化 Torch/TileLang/CUDA、不依赖权重或网络。私有小尺寸验证保持同一计算核心、ratio、量化分组、旋转维度及本页固定混合系数，不开放其他模型。Python 浮点环境保证取实际复用组件的交集，包含 RMSNorm 的真实贯通不外推完整 MXCSR；生产保证另见 §4。[CPU]

## 4. C++ 接口与存储

拟归 `df_attn`，公共头 `include/df/attn/full_indexer.h`，命名空间 `df::attn`。以下 span 均按值传递；BF16/FP32 为 uint16_t/uint32_t 原始位，槽索引为 int32_t，计数为 size_t。[CPU]

```cpp
struct FullIndexerParams {
  df::quant::Fp8Matrix wq_b;
  std::span<const std::uint16_t> weights_proj_bf16;
};
struct FullIndexerHistory {
  std::span<const std::uint8_t> packed, scales;
};
struct FullIndexerWorkspace {
  df::quant::Fp8LinearWorkspace q_projection;
  df::core::Bf16GroupedLinearWorkspace weights_projection;
  df::core::RopeWorkspace q_rope;
  std::span<std::uint16_t> q_projected_bf16, q_rotated_bf16, q_reconstructed_bf16;
  std::span<std::uint8_t> q_packed, q_scales;
  std::span<std::uint16_t> weights_projected_bf16, weights_scaled_bf16;
  std::span<std::uint16_t> k_row_bf16, score_bf16;
  std::span<std::int32_t> selected;
};
std::size_t full_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    FullIndexerWorkspace work, std::span<std::int32_t> out);
```

返回有效长度 M，out 容量至少 M，仅写该前缀。N>0 时，三份 Q BF16 工作区各至少 H*I，编码容量及权重 BF16 容量见 §3 表；q_projection 的 codes/scales 至少 R、R/32，weights_projection 累加器至少 H，q_rope.rotated_bits 至少 d，k_row_bf16 至少 I，score_bf16 至少 N，selected 至少 M。头间允许顺序复用同一个私有 RoPE scratch、槽间复用 k_row_bf16；不跨角色复用有效写区。N=0 时全部工作区和观测的有效前缀为零，无数值工作区容量要求，也不写其存储。[CPU]

- **联合预检**：先快照描述符，验证全部形状、容量、位置、计数/字节/地址溢出及存储关系，再完整检查 x/qr、权重/scale 和全部历史行。全部外部编码通过前不求值或写调用方存储；历史有限性校验可逐行复用既有 BF16 解码至固定大小私有暂存，不分配 N*I 缓冲，不复制反量化算术。生成后才可判定的 Q/权重等中间值不以占位载荷预检。[CPU]
- **存储**：载荷全调用期有效稳定；采用 [ATTENTION_PROJECTION §8.2～§8.3](ATTENTION_PROJECTION.md#82-c-生产接口与容量) 的角色规则。有效工作区写前缀两两分离，并与全部只读材料、完整 out/观测范围分离；全部 out/观测完整范围两两分离，其有效写前缀与只读材料分离。只读可共享、精确相邻允许；保护正式/观测尾部，工作区无效尾部可承载其他合法角色，不承诺各尾部独立不变。[CPU]
- **提交与失败**：全部阶段在工作区完成，选中槽暂存 selected；所有可失败操作结束后才复制 out/观测并返回 M，第一次正式写入后不检查、不求值、不分配或调用可失败组件，不提供并发观察下的事务原子性。外部错误（含元数据溢出）和运行数值域失败为 std::invalid_argument，认证耗尽为 std::runtime_error，内部定宽容量不足为 std::overflow_error。外部拒绝时全部调用方存储不变；运行失败仅有效工作区可变，全部只读材料及完整 out/观测范围不变。[CPU]
- **观测/资源/环境**：私有 `df::attn::detail::trace_full_indexer` 沿用普通参数，另按值接收与 §3 表同名的可写 span，成功后从同次工作区复制。普通路径也保留同一工作区。成功路径无动态分配、无递归或随 N 增长的自动存储；异常对象运行库分配除外。生产使用既有定宽整数位算术，普通/trace 的成功、外部拒绝、数值失败和耗尽均保持完整 MXCSR，结果不依赖调用方舍入与 FTZ/DAZ，硬件异常须屏蔽。新入口独立验证保证，不继承组件测试结论、不扩大旧认证预算。[CPU]

## 5. layer.2 真实绑定与知识路由

拟由 `tools/ckpt_full_indexer.py` 与测试专用 `df_full_indexer_ckpt_exec` 固定同一快照的以下材料，依实际张量名称、MODEL 的形状及存储 dtype、字节长度和读取区间核验：[官方][CPU]

- `layers.2.attn.wq_a.{weight,scale}`、`layers.2.attn.q_norm.weight`，生成 qr；
- `layers.2.attn.indexer.wq_b.{weight,scale}`、`layers.2.attn.indexer.weights_proj.weight`，供新 Indexer；
- `layers.2.attn.compressor.{wkv.weight,wgate.weight,norm.weight}` 及 `layers.2.attn.indexer.{wk.weight,k_norm.weight}`，生成历史索引 K。

可复现人工有限 BF16 序列从空 Compressor 状态实际逐步贯通，正式返回状态进入下一步，完成组的正式 latent 原样进入 compressed_kv，实际索引行按槽序组成历史；未完成组不追加。被检索 query 的同一 x 经既有 fp8_linear(wq_a) 和 rms_norm(q_norm) 正式输出生成 qr，再和 x、该步历史实际进入新 Indexer。无需计算主注意力 wq_b/wkv，不依赖旧 attention_projection trace、工作区内部内容或从最终 Q 反推 qr；仅在必要时提取既有最小私有接缝，不修改旧 oracle 或公开语义。[CPU]

一次新组合参照供普通/trace 和多执行器复用，比较 qr、上游正式状态/latent/行位置、历史编码、§3 接缝及正式索引；用代表真实权重历史验证实际接线，超过 K 的真实截断由新增合成边界另证，不强制重复大量真实上游步进。报告保留快照/张量及有界载荷身份、人工输入与位置/初始状态、源码/模块/执行器身份和退出/stdout/stderr；正式证据须 formal_clean、dirty=false、运行窗口身份稳定。缺材料、短读、绑定/协议/执行器故障非零退出、不 skip，不拼接旧报告。人工序列、历史与真实权重的组合不称真实模型激活或完整模型轨迹。[CPU]

验收、错误检出及增量成本只归 P0051，理由只归 D0043；实际交付后才向 [MODEL §4](MODEL.md#4-精确性链条) 与 [BUILD §7](BUILD.md#7-测试清单) 登记覆盖及运行入口，不提前扩展能力。组件事实只在原文维护，本页不新增缓存/候选池/跨层调度责任。[CPU]
