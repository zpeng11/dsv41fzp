# REINDEX_INDEXER — 显式候选池上的 ratio-1 Reindex 检索契约

本页是 [P0056](../plan/p0056-reindex-indexer-closure.md) 的唯一新增消费、接口及真实绑定契约，取舍与审议状态见 [D0048](../plan/decisions/d0048-reindex-indexer-consumption.md)；契约存在不表示已获审或已交付。**[官方]** 指只读镜像 `third_party/reference/inference/model.py:496–610` 的索引阶段和候选掩码语义，**[CPU]** 指本项目的池内执行、校验域、确定性选择与交付约定，不推定官方 GPU 逐位等价。模型常量、dtype、层映射及候选池规格唯一引用 [MODEL §1、§2.1、§2.4～§2.5](MODEL.md)，环境限 [BUILD §1](BUILD.md#1-支持环境) ENV-A；下述尺寸为规格或格式推导，不是性能测量。

## 1. 输入、池结构与正式结果

D、R、H、I、d、C、K 沿 [INDEXER §1](INDEXER.md#1-输入历史与结果)；S、T 取 MODEL 的 candidate_block_size、candidate_topk_blocks。入口固定完整模型形状、ratio=1、单 query、无状态 Reindex，不收层号、任意 shape/ratio、batch、prefill 或缓存配置。[CPU]

| 材料 | 域与责任 |
| --- | --- |
| `x_bf16`、`qr_bf16`、`params` | 本层有限 BF16 输入及本层 Indexer 的 wq_b/weights_proj；形状、编码和矩阵规则沿 INDEXER §1，qr 为同一 x 经本层 q_norm(wq_a(x)) 的正式结果 |
| `position` | 当前绝对下标 p，整数 `0 <= p < C` |
| `history` | 复用 FullIndexerHistory；ratio-1 槽 `0..N-1` 的完整连续索引 K 存储，`N=p+1`，packed/scales 长度精确为 N*I/2、N*I/32，行 j 对应位置 j，已含当前步正式行 |
| `pool` | 复用 CANDIDATE_INDEXER 的被动 CandidatePool(position, visible_rows, blocks)，借用源层正式发布的同一步候选池 |

令 `B=ceil(N/S)`、`P=min(T,B)`、`latest=(N-1)//S`。必须满足 pool.position=p、pool.visible_rows=N，blocks 精确含 P 个非负 int32 块 ID，严格升序、无重复且均小于 B，最后一项为 latest。故 B<=T 时必为全部块，不接受任意子池、缺块、重复块、乱序、未来块、过期位置或省略最新块；最新块恰满时也不能省略。结构校验不验证这些块确为源层分数选出的 top 块，也不认证来源层或历史/输入的同源性。[CPU]

按块号及块内位置升序展开 `[b*S, min((b+1)*S,N))`，得到 A 个严格升序的全局槽，只有它们属于本次载荷消费域。合法池的 `A=(P-1)*S + (N-latest*S)`，不超过 MODEL 的池上限，且至少 `M=min(K,N)`；计数可在读取块 ID 内容前由位置与规格推导。非候选槽及不存在的末块尾部不读取、不校验、不重建、不打分。[CPU]

正式结果是池内前 M 名的全局裸槽，按槽号严格升序、无重复，不带 SWA 偏移、池内局部下标或 `-1` 补位。N 始终非零，p=0 也消费当前索引行，不继承 ratio-2 的空历史/pending 分支。本入口不生成 qr/K、不追加历史、不重新选择候选块，也不交付主 KV 或 attention hidden。[CPU]

## 2. 数值阶段与消费域

Q 投影、p 处 YaRN、逐头量化/重建、混合权重及逐行点积/加权，完整复用 [INDEXER §2.1～§2.3](INDEXER.md#21-q-与混合权重) 的顺序、舍入、有限域、固定混合系数和 CPU 同分规则；唯一遍历域改为 §1 的 A 个池内全局槽。每槽独立消费同次 Q 与混合权重，不按本层分数再过滤块、不把源层 top-k 当作 Reindex 结果，也不对共享 K 再投影或再旋转。[官方阶段][CPU]

- **选择**：每个有效池槽都实际打分，以“分数数值降序、同分全局槽号升序”取 M 个，之后按全局槽号重排。正负零视为同分；紧凑工作区下标必须正确映射回全局槽号，不能作为正式结果或改变决胜规则。[CPU]
- **外部校验域**：完整校验本层 x/qr、全部本层权重及 scale、pool 的全部块 ID。历史仅检查描述/长度/计数/地址范围，内容检查只覆盖池内有效行；这些行沿 INDEXER §1 的索引编码和 BF16 重建有限性规则。池外非法编码或非有限重建不导致本次拒绝，不为检查它们扫描、哈希或复制完整历史。[CPU]
- **先预检后求值**：先检查全部类型、位置、形状、容量、计数/字节/地址溢出及存储关系，再验证池结构和本次消费域的全部外部内容，全部通过后才求值或写调用方存储。预检可逐行使用固定大小私有解码暂存，不把尚未生成的 Q 等中间值伪作外部材料。生成后的非有限阶段按 INDEXER §2.3 记运行失败，不饱和、不以后续抵消挽救。[CPU]
- **有界责任**：普通/trace 的历史内容校验、快照、解码和打分只遍历池内槽；Q/权重成本取固定模型形状，池遍历、选择和额外存储受池上限约束，不按 N 建分数数组、掩码或行副本。完整历史 span 的范围登记是地址运算而非载荷扫描，不逐行登记池外范围。[CPU]

官方在 `model.py:554–575` 先全历史求分再掩码；本入口只保留池内槽的相同逐行数值阶段。两者选择等价的参照比较限全历史均合法的材料，不将池外非法材料下的不同拒绝行为称为官方等价。这里的有界责任是执行/存储契约，不是延迟测量；不改变 source Full 的全历史校验/打分，不推定历史构造或整条调用链的成本与 N 无关。[CPU]

## 3. Python 参照与最小观测

拟新增 `ref/reindex_indexer.py`，直接复用既有 FullIndexerParams、FullIndexerHistory 和 CandidatePool 被动材料类型。普通返回不可变 int tuple；冻结的 ReindexIndexerTrace 含 output 及下表同次观测。[CPU]

```text
reindex_indexer(x_bf16, qr_bf16, position, history, pool, params) -> tuple[int, ...]
trace_reindex_indexer(...) -> ReindexIndexerTrace
```

先校验全部元数据与精确长度，再取得 x/qr、权重、blocks 和池内 K 编码的不可变快照并完整验证，最后求值。历史只查询序列元数据/长度，再按有效槽取得所需编码；禁止 tuple(history.packed)、全量切片、整条复制或全历史编码校验。类型/原始编码/序列规则、错误类别与并发/自定义序列排除沿 [INDEXER §3](INDEXER.md#3-python-参照与最小观测)，但“全部载荷”在本入口仅指上述消费域。[CPU]

| 观测字段 | 编码及长度 |
| --- | --- |
| `q_projected_bf16`、`q_rotated_bf16` | BF16，各 H*I |
| `q_packed`、`q_scales` | 字节，H*I/2、H*I/32 |
| `weights_projected_bf16`、`weights_scaled_bf16` | BF16，各 H |
| `pool_slots` | A 个 int，全局槽号严格升序，与分数一一对应 |
| `pool_score_bf16` | A 个 BF16，同次实际池内分数 |

普通/trace 共核心，不重算或聚合旧组件 trace；正式选择仅在 output，pool_slots 是映射观测而非生产通道。不复制可重建的 Q、全部历史 K、逐头逐槽矩阵或前缀和。参照仅用既有标准库整数/精确算术与上级组件；可复用旧私有 Q/混合权重及逐行打分/选择构件，但不调用旧 Full 公共入口再丢弃池外分数，也不修改旧 oracle。私有小尺寸共核心保留 ratio、模型选择/池上限、块规格、固定混合系数及组件约束交集；环境保证沿实际复用参照交集，不外推生产 MXCSR。[CPU]

## 4. C++ 接口、存储与交付

归 `df_attn`，拟新增公共头 `include/df/attn/reindex_indexer.h`，命名空间 `df::attn`。复用 FullIndexerParams、FullIndexerHistory 及 candidate_pool.h，不扩展旧 ratio-2 公共入口或选择发布协议。全部 span 是调用方拥有、全调用期有效稳定的缓冲，描述符按值快照；编码类型沿 INDEXER §4。[CPU]

```cpp
struct ReindexIndexerWorkspace {
  df::quant::Fp8LinearWorkspace q_projection;
  df::core::Bf16GroupedLinearWorkspace weights_projection;
  df::core::RopeWorkspace q_rope;
  std::span<std::uint16_t> q_projected_bf16, q_rotated_bf16, q_reconstructed_bf16;
  std::span<std::uint8_t> q_packed, q_scales;
  std::span<std::uint16_t> weights_projected_bf16, weights_scaled_bf16;
  std::span<std::uint16_t> k_row_bf16, pool_score_bf16;
  std::span<std::int32_t> pool_slots, selected;
};
std::span<const std::int32_t> reindex_indexer(
    std::span<const std::uint16_t> x_bf16,
    std::span<const std::uint16_t> qr_bf16, std::uint32_t position,
    FullIndexerHistory history, CandidatePool pool, FullIndexerParams params,
    ReindexIndexerWorkspace work, std::span<std::int32_t> selected_out);
```

Q/混合权重、嵌套投影/RoPE 工作区与 k_row_bf16 的容量沿 [INDEXER §4](INDEXER.md#4-c-接口与存储) 非空路径；pool_score_bf16、pool_slots 各至少 A，selected 与 selected_out 各至少 M。私有 `detail::trace_reindex_indexer` 另按值接收 §3 同名可写 span，容量同表。工作区/观测/正式输出只写有效前缀；返回 span 精确借用 selected_out 的 M 项，不指向工作区或内部缓冲，不另造 ratio-1 attention 选择发布描述符。[CPU]

- **预检与存储**：沿 INDEXER §4 的角色规则，全部容量及范围关系早于任何载荷内容读取。登记完整只读历史 span 和池 blocks 范围，但不扫描池外载荷；有效工作区写前缀彼此分离，并与全部只读材料及完整正式输出/观测范围分离。正式输出/观测完整范围两两分离，其有效写前缀与全部只读材料分离；故不能借池外历史字节作工作区或原地输出。只读可共享、精确相邻允许，工作区无效尾部责任沿原规则。池结构/编码拒绝前不写调用方缓冲，池内有限性可用固定私有暂存逐行验证。[CPU]
- **提交与失败**：全部可失败阶段先在工作区完成，选择暂存 selected；之后统一复制 selected_out/观测并返回借用 span，首次正式写入后不再检查、求值、分配或调用可失败组件。外部拒绝全部调用方存储不变；运行失败仅有效工作区可变，全部只读材料及完整正式输出/观测范围不变。异常类别沿 INDEXER §4；不承诺并发观察下的事务原子性。[CPU]
- **资源与环境**：成功路径无动态分配、递归或随 N 增长的自动存储，不创建 N*I 重建副本。只提取必要私有预检/Q/逐行打分/选择接缝，保持旧入口数值与校验责任。使用既有整数位算术及认证预算；普通/trace 的成功、外部拒绝、数值失败和认证耗尽均独立验证完整 MXCSR 保持，结果不依赖舍入/FTZ/DAZ，硬件异常须屏蔽；仅私有验证入口可缩减预算。[CPU]

调用方负责 pool/历史/x/qr 的来源一致性、追加及借用期，消费者结束前保留正式池缓冲与共享历史稳定；position/visible_rows 不提供认证、锁或租约。此入口无持久状态，消费失败不撤销已成功的源层生产，也不推进其他状态。[CPU]

## 5. layer.20→layer.24 真实绑定与知识路由

`tools/ckpt_reindex_indexer.py` 与测试专用 `df_reindex_indexer_ckpt_exec`，同一 checkpoint 快照绑定：[官方][CPU]

- 源层完整复用 [CANDIDATE_INDEXER §5](CANDIDATE_INDEXER.md#5-layer20-真实绑定与知识路由) 的 layer.20 索引行、qr 和候选池绑定，不复制张量清单或读取主注意力材料。
- 消费层读取 `layers.24.attn.wq_a.{weight,scale}`、`layers.24.attn.q_norm.weight`，实际生成本层 qr；读取 `layers.24.attn.indexer.wq_b.{weight,scale}`、`layers.24.attn.indexer.weights_proj.weight`，不读取该层不存在的索引 K/Compressor 权重。名称、形状/dtype、字节长度及有界读取区间按 MODEL 和既有 FP8/BF16 契约核验。

可复现人工有限 BF16 输入从 p=0 开始；每步执行既有 ratio1_index_k，将正式返回行按位置追加到调用方显式历史，以源层 x 实际生成 qr 并调用 candidate_indexer；随后把同一步正式 CandidatePool 和已含当前行的共享历史原样交给新消费者，消费层以自己的输入和权重实际生成 qr，再执行 reindex_indexer。两层人工输入分别记录，不把它们解释为中间层连续产生的 hidden。不得以手造行/池、trace、工作区或旧报告代替正式交接；这是测试侧串接，不新增跨步生产容器或跨层前向 API。[CPU]

一次新组合参照供普通/trace 及多执行器复用，比较双方 qr、正式行/历史、源层正式双产物与交接身份、新入口最小接缝及选择。代表真实历史不替代池裁剪/容量的合成验证，也不强制大量真实上游步进。报告保留快照/张量与原始读取载荷、人工输入/位置/逐步正式产物、源码/模块/执行器身份及原始退出/stdout/stderr；身份隔离原则沿 [CANDIDATE_INDEXER §5](CANDIDATE_INDEXER.md#5-layer20-真实绑定与知识路由)。正式证据须 formal_clean、dirty=false、窗口身份稳定；缺材料、短读、绑定/协议/执行器故障非零退出、不 skip，不拼接旧报告，不称真实模型激活、完整层轨迹或 layer.20→layer.24 hidden 前向。[CPU]

验收方法、错误检出、增量成本及阶段人工关口只归 P0056，理由只留 D0048。既有数值与源层生产正文保留原位；仅在实际交付后向 [MODEL §4](MODEL.md#4-精确性链条) 和 [BUILD §7](BUILD.md#7-测试清单) 登记覆盖与入口，不提前登记能力或扩大 ratio-2 责任。[CPU]
