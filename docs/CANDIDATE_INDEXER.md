# CANDIDATE_INDEXER — ratio-1 Full 检索与候选池生产契约

本页是 [P0055](../plan/p0055-candidate-indexer-closure.md) 的唯一新增上游、检索、发布及真实绑定契约，取舍见 [D0047](../plan/decisions/d0047-candidate-indexer-production.md)；状态与验收只归 P/STATUS，契约存在不表示已获审或已交付。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:437–462,496–610` 的阶段，**[CPU]** 指本项目确定的接口、舍入复用、同分及交付选择，不推定官方 GPU 逐位等价。模型常量、dtype、层映射及候选池规格唯一引用 [MODEL §1、§2.1、§2.4～§2.5](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述尺寸为规格或格式推导，不是性能测量。

## 1. 入口边界与材料

D、R、L、H、I、d、C、K 分别取 MODEL 的隐藏维度、q_lora、head_dim、index_n_heads、index_head_dim、RoPE 维度、上下文上限与 index_topk；S、T 取 candidate_block_size、candidate_topk_blocks。两个独立无状态入口均固定完整模型形状、ratio=1、单 token/query，不收层号、任意 shape/ratio、batch、prefill 或缓存配置。[CPU]

| 入口 | 外部材料 | 正式结果 |
| --- | --- | --- |
| `ratio1_index_k` | D 个有限 BF16 的 x、位置 p；Compressor 的 BF16 wkv/norm 与 Indexer 的 BF16 wk/k_norm | 位置 p 的一行索引 K 编码 |
| `candidate_indexer` | 同一 query 的 x、R 个有限 BF16 的 qr、位置 p、完整索引 K 历史、Indexer 的 wq_b/weights_proj | 本层位置有序选择及块级候选池 |

位置要求整数 `0 <= p < C`。行生产参数四份长度依次为 L*D、L、I*L、I，矩阵行优先、无 bias；不接收 wgate、pending 或外部 latent。正式行含 `position=p`、I/2 个 packed E2M1 字节及 I/32 个 UE8M0 scale 字节，槽号与旋转锚点均为 p。[官方][CPU]

检索的 x/qr、wq_b、weights_proj 和历史行格式沿 [INDEXER §1](INDEXER.md#1-输入历史与结果)，唯独历史行数改为 `N=p+1`：必须是槽 `0..N-1` 的完整连续前缀，行 j 的位置为 j，已包含当前 token 正式索引行；不接收空历史、未来占位行、候选子集或隐式生成的尾行。本入口不执行上游行生产或 qr 生成，也不拥有/追加历史。全部历史行均须通过既有编码与 BF16 重建有限性校验，不能只检查最终被选中的行。[CPU]

## 2. 数值阶段与候选池

### 2.1 ratio-1 索引行

完整外部预检后，顺序执行以下同次链；各箭头间均为实际 BF16 原始位，不以 FP32 旁路跨越落点：[官方][CPU]

```text
projected = bf16_grouped_linear(x, g=1, n=L, k=D, wkv)
latent = rms_norm(projected, norm)
index_projected = bf16_grouped_linear(latent, g=1, n=I, k=L, wk)
index_normalized = rms_norm(index_projected, k_norm)
index_rotated = rotate_forward(index_normalized, YaRN_factors(p), tail=d)
packed, scales = fp4_act_quant(index_rotated, index_qk)
```

线性、归一化、旋转和量化的算术、有限域及认证预算分别只引用 [ATTENTION_PROJECTION §7.1](ATTENTION_PROJECTION.md#71-独立分组收缩)、[MHC §3.1](MHC.md#31-rmsnorm-与-mhc-投影)、[ROPE §2](ROPE.md#2-数值语义) 和 [FP4_ACTQUANT §1～§2](FP4_ACTQUANT.md#1-配置与输入输出)。ratio-1 不执行门控/池化、FP32 投影留存或跨步 pending，不调用 ratio-2 Compressor/双路行入口伪装完成组。[官方][CPU]

全部外部 x/权重须有限；合法组件输出一旦进入后继有限输入阶段即检查，失败记为组合运行失败，不能缩放、量化或后续抵消挽救。最终只发布编码，不重建为正式输出；index_qk 合法编码可能重建 Inf 的旧语义保留，后续检索自行按 §1 拒绝，不反向收窄生产者输出域。这里不生成或旋转主 KV。[CPU]

### 2.2 Full 打分与双出口

Q 投影、当前 p 的 YaRN、逐头量化/重建、混合权重与逐行打分，完整复用 [INDEXER §2.1～§2.3](INDEXER.md#21-q-与混合权重) 的阶段、舍入、有限域、固定混合系数及同分规则；仅可见行数取 §1 的 N，故无空历史分支。所有 N 行都实际打分，本层正式选择为 `M=min(K,N)` 个裸槽，选择后按槽号严格升序，不带 SWA 偏移或补位。[官方][CPU]

同一份有限 `score_bf16` 独立分叉产生候选池，不重算 Q/分数，也不由本层所选槽反推。令 `B=ceil(N/S)`、`P=min(T,B)`、`latest=(N-1)//S`：[官方阶段][CPU 同分与表示]

1. 块 b 覆盖 `[b*S, min((b+1)*S,N))`，块分数为这些实际可见位置分数的数值最大值；同值取最小槽对应的原始 BF16 位，正负零视为同值。不存在的末块尾部不读取、不计算或发布。
2. 选择块时，latest 无条件优先于所有其他块，包括最新块恰好填满时；其余按块分数数值降序、同分块号升序排列。取前 P 块后再按块号严格升序交付。该优先键对应官方将最新块置为正 Inf，不向有限块分数或观测中写入伪造 Inf。
3. 被动描述符 `CandidatePool(position, visible_rows, blocks)` 分别记录 p、N 和 P 个 int32 块 ID。每个 ID 在 `[0,B)` 且无重复；块内槽按第 1 条展开，集合并集才是池。只包含有效位置，不复制索引 K、全长布尔掩码或展开槽列表，候选位置总数不超过 MODEL 的池上限。

池不能以本层所选槽的块扩展替代：两者截断单位和容量不同，latest 还带有强制优先。完整历史下所有 B 块均可达；不引入 prefill 的不可达块、负 Inf 打分或 `-1` 补位。[CPU]

## 3. Python 参照与最小观测

`ref/ratio1_index_k.py` 定义冻结的 `Ratio1IndexKParams(wkv_weight_bf16, norm_weight_bf16, wk_weight_bf16, k_norm_weight_bf16)` 与正式 `Ratio1IndexKRow(position, packed, scales)`，载荷为不可变原始位 tuple。`ref/candidate_indexer.py` 复用 `FullIndexerParams`、`FullIndexerHistory` 两种被动材料类型，新增冻结的 `CandidatePool(position, visible_rows, blocks)` 与 `CandidateIndexerOutput(selected, pool)`；selected/blocks 均为不可变 int tuple。不复用具有 ratio-2 生产语义的旧选择发布描述符。[CPU]

```text
ratio1_index_k(x_bf16, position, params) -> Ratio1IndexKRow
trace_ratio1_index_k(...) -> Ratio1IndexKTrace
candidate_indexer(x_bf16, qr_bf16, position, history, params) -> CandidateIndexerOutput
trace_candidate_indexer(...) -> CandidateIndexerTrace
```

各普通/trace 入口共核心。行生产 trace 含 output 及同次 `projected_bf16`、`latent_bf16`（各 L）、`index_projected_bf16`、`index_normalized_bf16`、`index_rotated_bf16`（各 I）。检索 trace 含 output、INDEXER §3 同名的 Q/混合权重/逐行分数字段（其中 score 长度 N），以及 B 个 `block_score_bf16`；块分数保留强制优先前的真实最大值。正式位置/编码/选择/块 ID 不在 trace 重复保存，不聚合旧组件内部 trace 或全部逐头逐槽矩阵。[CPU]

先检查所有外部类型/位置/形状和元数据，再取得全部载荷不可变快照并完整验证外部内容，最后求值；规则、错误类别及并发/自定义序列排除沿 [INDEXER §3](INDEXER.md#3-python-参照与最小观测)。仅用既有标准库整数/精确算术和上级组件；允许新编排调用旧私有单行打分/选择/旋转构件，不修改旧 oracle，不调用旧 Full 公共入口再丢弃结果或从旧 trace 读取生产分数。私有小尺寸共核心保留 ratio、模型选择上限、块规格、固定混合系数及组件约束交集；Python 环境保证取实际复用参照交集，不外推 C++ 完整 MXCSR。[CPU]

## 4. C++ 接口与交付

归 `df_attn`，公共头分别为 `include/df/attn/ratio1_index_k.h`、`include/df/attn/candidate_indexer.h`，命名空间 `df::attn`；只读池小头 `candidate_pool.h` 不依赖 runtime 或工作区。载荷均为调用方拥有、全调用期稳定的 span，BF16/FP32 用 uint16_t/uint32_t 原始位，描述符按值快照。[CPU]

```cpp
struct Ratio1IndexKParams {
  std::span<const std::uint16_t> wkv_weight_bf16, norm_weight_bf16;
  std::span<const std::uint16_t> wk_weight_bf16, k_norm_weight_bf16;
};
struct Ratio1IndexKRow {
  std::uint32_t position;
  std::span<const std::uint8_t> packed, scales;
};
struct Ratio1IndexKWorkspace {
  df::core::Bf16GroupedLinearWorkspace projection, index_projection;
  df::core::RmsNormWorkspace norm, index_norm;
  df::core::RopeWorkspace rope;
  std::span<std::uint16_t> projected_bf16, latent_bf16;
  std::span<std::uint16_t> index_projected_bf16, index_normalized_bf16;
  std::span<std::uint16_t> index_rotated_bf16;
  std::span<std::uint8_t> packed, scales;
};
Ratio1IndexKRow ratio1_index_k(
    std::span<const std::uint16_t> x_bf16, std::uint32_t position,
    Ratio1IndexKParams params, Ratio1IndexKWorkspace work,
    std::span<std::uint8_t> packed_out, std::span<std::uint8_t> scales_out);

struct CandidatePool {
  std::uint32_t position;
  std::size_t visible_rows;
  std::span<const std::int32_t> blocks;
};
struct CandidateIndexerOutput {
  std::span<const std::int32_t> selected;
  CandidatePool pool;
};
struct CandidateIndexerWorkspace {
  FullIndexerWorkspace indexer;
  std::span<std::uint16_t> block_score_bf16;
  std::span<std::int32_t> candidate_blocks;
};
CandidateIndexerOutput candidate_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, FullIndexerParams params,
    CandidateIndexerWorkspace work, std::span<std::int32_t> selected_out,
    std::span<std::int32_t> blocks_out);
```

行生产的两个投影累加器容量至少 L/I，norm/index_norm 的两个 FP32 span 分别至少 L/I；rope.rotated_bits 至少 d，BF16 工作区容量按 §3，packed/scales 及对应正式输出各至少 I/2、I/32。检索的嵌套 indexer 同名字段沿 [INDEXER §4](INDEXER.md#4-c-接口与存储) 取容量，rows 改为 N；另需 B 个 block_score、P 个 candidate_blocks，两个正式输出至少 M/P。所有工作区/观测/输出只写有效前缀；返回行精确借用两个正式字节前缀，返回检索结果精确借用 selected_out 的 M 项及 blocks_out 的 P 项，不指向工作区、尾部或隐藏缓冲。[CPU]

- **预检与存储**：沿 INDEXER §4 的顺序及角色规则，各入口独立联合检查全部外部材料、晚执行权重、全部容量、计数/字节/地址溢出和别名，完整范围预检早于任何内容读取，全部外部内容通过前不求值或写调用方存储。有效工作区写前缀彼此分离，并与全部只读材料及完整正式输出/观测范围分离；正式输出/观测完整范围两两分离，其有效写前缀与只读材料分离。只读可共享、精确相邻允许；不原地输出或按阶段复用有效写区，尾部责任沿原规则。
- **提交与失败**：行编码或两项检索结果先暂存工作区；各入口全部可失败操作结束后，统一复制其正式产物/观测并返回描述符，第一次正式写入后不再检查、求值、分配或调用可失败组件。外部拒绝全部调用方存储不变，运行失败仅有效工作区可变，全部只读材料及完整正式输出/观测范围不变。异常类别沿 INDEXER §4，不承诺并发观察下的事务原子性。
- **观测/资源/环境**：私有 `detail::trace_ratio1_index_k`、`detail::trace_candidate_indexer` 额外接收 §3 同名可写 span，容量为对应长度，纳入相同联合预检，仅成功后复制同次暂存。成功路径无动态分配、递归或随 N 增长的自动存储；可逐行验证/打分，不分配 N*I 重建副本。使用既有整数算术及认证预算，普通/trace 的成功、外部拒绝、运行失败和认证耗尽均须独立验证完整 MXCSR 保持，结果不依赖舍入/FTZ/DAZ，硬件异常须屏蔽；仅私有测试入口可缩减预算。

两个入口不组成跨调用事务：行生产成功后，后续检索失败不撤销该行，也不推进其他状态。调用方负责历史/qr/x 同源性、追加及池描述符借用期；消费者结束前须保留正式缓冲及共享材料稳定。position/visible_rows 只表达元数据，不认证层号、实际来源、锁、租约或持久所有权。本页不定义 Reindex 消费，不声称检索成本与上下文无关；source Full 打分及完整历史校验仍随 N 增长。[CPU]

## 5. layer.20 真实绑定与知识路由

`tools/ckpt_candidate_indexer.py` 与测试专用 `df_candidate_indexer_ckpt_exec` 固定同一 checkpoint 快照的以下材料，按实际名称、MODEL 的形状/dtype、字节长度及有界读取区间核验：[官方][CPU]

- `layers.20.attn.compressor.{wkv.weight,norm.weight}` 与 `layers.20.attn.indexer.{wk.weight,k_norm.weight}`，全部 BF16；不读取不存在的 wgate，不把 wkv 当 FP32 或 FP8。
- `layers.20.attn.wq_a.{weight,scale}`、`layers.20.attn.q_norm.weight`，通过既有 FP8 矩阵与 RMSNorm 正式结果生成 qr。
- `layers.20.attn.indexer.wq_b.{weight,scale}`、`layers.20.attn.indexer.weights_proj.weight`，矩阵编码和 scale 沿 COMPUTE §9，weights_proj 保持 BF16。

少量可复现人工有限 BF16 输入从位置零开始，每步实际运行新的 ratio1_index_k，把正式返回行按其位置追加到调用方显式历史；同一步 x 实际生成 qr，并连同已含当前行的完整历史进入新 candidate_indexer。不得以 trace、工作区、手造索引行/候选池或预期结果代替上游正式产物；失败报告失败，不替换材料或改算法续跑。这是测试侧串接，不新增缓存容器或跨步生产 API。[CPU]

一次新组合参照供普通/trace 和多执行器复用，比较 qr、正式行/历史、§3 最小接缝、本层选择与池描述符；代表真实历史不替代超过选择/池上限的合成验证。报告保留快照/张量读取区间、原始载荷、共享人工输入与逐步产物、参照/模块/执行器源码身份及原始退出/stdout/stderr；源码隔离与身份门禁沿 [INDEXER §5](INDEXER.md#5-layer2-真实绑定与知识路由) 的原则扩展到新增入口。正式证据须 formal_clean、dirty=false、运行窗口身份稳定，缺材料、短读、绑定/协议/执行器故障非零退出、不 skip；不拼接旧报告，不称真实模型激活或完整层轨迹。[CPU]

验收方法、错误检出、增量成本和阶段人工关口只归 P0055，选择理由只留 D0047。组件正文保留原契约；实际交付后才向 [MODEL §4](MODEL.md#4-精确性链条)、[BUILD §7](BUILD.md#7-测试清单) 登记覆盖和入口，不提前登记能力，不扩大旧 ratio-2 公共责任、量化格式或认证预算。[CPU]
