---
id: P0051
title: 建立显式索引 K 历史快照上的单 query Full Indexer 参照、生产 scalar 与 layer.2 真实闭环
status: active
created: 2026-10-27
updated: 2026-10-27
knowledge: pending
docs: [docs/INDEXER.md, docs/MODEL.md, docs/BUILD.md, docs/ATTENTION_PROJECTION.md, docs/FP4_ACTQUANT.md, docs/COMPRESSED_KV.md, docs/ROPE.md, docs/QUANT.md]
bench: []
decisions: [D0011, D0030, D0032, D0039, D0040, D0042, D0043]
followups: []
---

## 意图

接续已结项的 P0048～P0050，让已交付的索引 K 实际参与检索，而非继续增加固定层包装。固定模型形状、ratio=2、单 query Full 模式，在显式历史快照上完成 Indexer Q 生成、打分与 top-k；同一 P 内交付独立 Python 参照、生产 C++ scalar 和 layer.2 真实权重贯通。成功边界是从当前 query 材料得到位置有序的压缩槽索引，不以检索成立推定持久缓存、完整 CSA2 或整层成立。

## 验收

- [x] **契约审议**：[INDEXER §1～§4](../docs/INDEXER.md) 与 [D0043](decisions/d0043-full-indexer-numerics.md) 已获用户审议通过，进入独立参照及新增接缝验证阶段；继承前置验收，不由 CPU 契约推定官方 GPU 位等价。
- [x] **独立参照与期望**：[INDEXER §1～§3](../docs/INDEXER.md) 的共核心参照、独立期望及 39 项新增验证已交付，证据及限定见下、覆盖归 MODEL §4；用户本次审议通过参照与覆盖限定，进入生产阶段。
- [ ] **检索与错误检出**：新增验证覆盖空历史、pending 组、完成组当步可见、非零位置、零与舍入边界，以及可见槽不足、等于和超过模型 top-k 的情形；超过 top-k 必须实际发生按分数截断，并核对最终位置重排。同分、负混合权重及外部/中间非有限边界按获审契约覆盖。针对 qr/x 串线、旋转锚点、量化配置、缩放/归约顺序、可见性和截断/排序错误，适用变体须完成错误求值并产生数值、阶段位或所选索引差异；拒绝、崩溃及执行器故障不算数值检出。
- [x] **生产与联合边界**：[INDEXER §4](../docs/INDEXER.md#4-c-接口与存储) 的完整模型 scalar、公共消费及同核心观测已交付，工作树三配置新增增量与六类实际源码变体有效通过；用户本次审议通过生产、证据及覆盖限定，进入真实权重绑定阶段。
- [x] **layer.2 真实贯通**：依 [INDEXER §5](../docs/INDEXER.md#5-layer2-真实绑定与知识路由) 完成同快照绑定及 qr、正式状态/latent、P0050 索引行到检索的实际接线，不用 trace 作生产输入、不伪造上游或拼接旧报告。核对身份、位置、必要接缝及索引，缺材料或故障非零退出、不 skip；代表历史的真实组合不代替超过 top-k 的合成截断验证，不称真实模型激活。用户已审议通过 checkpoint 实现、工作树证据及覆盖限定；正式干净对照留后续验收。
- [ ] **增量复现与成本控制**：ENV-A 源码外 Debug/Release/core ASan+UBSan 的新增入口、编译选项及独立干净检出有效通过，无 skip、告警或非预期 sanitizer 报告；正式真实证据须 formal_clean、dirty=false、运行窗口身份稳定。继承前置验收，不重跑旧全量、旧长验证或已封存同阶段证明；只跑本项新增验证及实际修改影响的直接回归。配置尽可能并行，新增真实组合在合成和静态审阅稳定后集中运行，同输入的一次新参照供普通/trace 和多执行器复用。
- [ ] **治理、知识与人工收尾**：实现走本项短命分支，提交携带有效 Oracle，合入前严格仓库检查；契约、参照、生产、真实权重与最终验收保留人工关口。依 D0011 归档，最终证据、知识充分性及合入获准后按 --no-ff 合入，VERSION 仅随合并递增 patch，同提交同步 P/STATUS、knowledge 与 followups；不以测试通过或合入代替人工验收。

## 记录

### 范围与依据

- 前置 [P0048](p0048-fp4-kv-index-quant-closure.md)、[P0049](p0049-compressor-closure.md)、[P0050](p0050-compressed-kv-closure.md) 已结项，无遗留移交；上游投影复用 [P0038](p0038-attention-projection-closure.md)，遵守 [D0039](decisions/d0039-two-layer-forward-composition.md) 的非逐层包装边界。模型常量、形状与 dtype 归 [MODEL §1～§2.5](../docs/MODEL.md)，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 契约、官方来源及真实绑定唯一归 [INDEXER](../docs/INDEXER.md)，取舍归 [D0043](decisions/d0043-full-indexer-numerics.md)，均已获契约审议；组件规则只链接原文，不复制到 P/D。
- 范围止于显式完整索引 K 历史上的单 query Full 检索，不拥有缓存或认证历史来源。范围外：候选块筛选、Reindex/Reuse 与跨层共享调度、持久缓存/会话管理、SWA 与全局 KV 拼接、完整 CSA2/Block/多层包装、任意 ratio/batch/通用 prefill、生产加载器/pack、SIMD/CUDA/多卡及性能。P0005、只读镜像与冻结工件不变，不声明 minor 里程碑。
- D0011 路由：新增契约只在 INDEXER 维护，理由留 D0043；MODEL §1 仅补全原 cfg 索引常量，覆盖归 MODEL §4、运行归 BUILD §7，实际交付后登记。P/STATUS 仅保留过程、验收与证据指针。

### 最终证据

- **独立参照阶段**，ENV-A：39 项新增验证按有效窗口汇总通过，无 skip；九类全链接缝错误、一类完成组延迟可见错误、三类直接 BF16 落点变体完成错误求值，两类 drop-B 仅独立错规则对照，不计被测核心变体。普通/trace 比较全部约定接缝，覆盖及限定唯一归 MODEL §4；用户本次审议通过参照、证据及限定。
- 综合 `scratch/p0051-reference/reference-delivery.json`，SHA-256 `689598806cc0f314a1cc5239b6dc921cbf842f64b675a716365999218c54646a`；371 受测源文件及各有效运行窗身份稳定，窗后仅两段细节注释删除，已以原摘要重建及 AST 相同核验语义不变。四配置并行 configure/CTest 清单核对：仅 Debug/Release 注册同一 Python argv/环境，两个 sanitizer scope 不注册；源码外按该命令求值，无 C++ build、旧套件、权重或网络。
- 首窗及数值补窗的独立 FP8 期望符号、配置变体提前拒绝、异头夹具编码错误均保留原失败记录；修正只影响测试/期望，参照核心未变，仅补受影响项及新边界。最终 wiring 方法补跑附带七个已过变体子项重跑，不称单窗全过或零冗余。合同/环境/空历史等未受影响证据按接缝复用，非零环境与正负零选择另行定向补证。核心与数值期望/变体两路只读审阅无剩余阻塞；额外驱动/证据脚本审阅长期未返回，已停止且不计通过，合同/环境/协议结果以实际新增验证及主线程核验为据。审阅及限定随综合报告归档，生产、真实权重及最终人工关口保留。

- **生产阶段**，ENV-A：完整模型 scalar/公共非空消费及同核心观测已交付；Debug/Release/core ASan+UBSan 各新增六入口和编译选项有效通过，多执行器共享上级参照的 19 项新增验证通过，无 skip、最终编译告警或非预期 sanitizer 报告。六类实际源码变体均完成求值、与独立错误期望及正确基线核对后数值检出；不以拒绝、崩溃或协议故障充数。覆盖限定唯一归 MODEL §4；用户本次审议通过生产、证据及限定。
- 综合 `scratch/p0051-production/production-delivery.json`，SHA-256 `9e46dbcc7bb0a5958e8a5466bd2f75bc4172cdecf8c0779fb322404b3c3e74d3`；380 源文件、三配置各六工件身份及原始命令日志已核准。核心、驱动/变体与合同三路只读审阅无剩余阻塞；共享数值组件及已审 ref 未改，不跑旧全量/已审参照或真实权重。首窗合同 signed span 编译失败及测试自身存储修复保留，不改判通过；复用原构建目录做增量。四个非法 SIZE_MAX span 负例移除且不计证明，最终仅重建/复跑三配置合同，其余未改证据依影响复用，不称单窗全过或零冗余。
- **日志与方法限定**：六变体保留编译 argv/退出/stdout/stderr、运行 parsed responses 与严格成功判据，未逐子进程独立封存原始运行 rc/stdout/stderr，不补造或重跑已过变体。CTest 登记 argv/环境核对后直跑新增入口，不称完整 CTest 调度回归；环境归档为允许列表。dirty=true、非 formal_clean，独立干净及正式真实证据留后续关口，当前无性能论断。

- **checkpoint 阶段**，ENV-A：新增工具、执行器与 23 项合成验证已交付，三配置新增 checkpoint 入口及编译选项有效通过；直接链/拒绝主要用首执行器，多执行器报告覆盖三配置。三路独立只读审阅发现的 query 宽度、连续 hex、typed BF16 载荷、latent/score 字段、strict completed 与 loader 身份缺口及测试期望错误均已在首运行前修正并复核，已审生产/参照源不变。
- **同快照真实贯通**：layer.2 十一张量、五步、两完整组及 pending 尾部；一次新参照（Compressor 五次、compressed_kv 两次、末步 wq_a/RMSNorm/Full Indexer 各一次）供三执行器普通/trace 六模式，80,946 元素比较一致。六进程退出 0、stderr 空，真实运行 149 源、30 source-only 模块与身份边界稳定；人工激活，范围及控制限定唯一归 MODEL §4。
- 综合 `scratch/p0051-checkpoint/checkpoint-delivery.json`，SHA-256 `5c96693c2095191b073dbfac30779e9802bbaf1ced813a81ffd856f32da2852c`；含 404 源、三配置 12 工件及 10 命令/20 原始日志身份。合成窗 `verified-1793111298224829690/report.json`、真实窗 `real-worktree-1793111757932483286/report.json` 均原样保留，后者 SHA-256 `1396b343952c87960e9079e6361e9adc11430eac4c9ee987d3577345853f2014`。只构建新执行器、集中一次新真实组合，不跑已审参照/生产或旧真实验收，不拼旧报告。dirty=true、非 formal_clean；用户已审议通过 checkpoint 实现、工作树证据与限定，进入独立干净及正式真实对照，最终验收与合入关口保留。

- **checkpoint 证据审计**：只读核对报告摘要、字段计数、原始进程字节及 14 个身份边界，无本阶段阻塞，不重算数值或读取权重。`scratch/p0051-checkpoint/audit-summary.json`，SHA-256 `27856074a8dda27789f6e0b20785533c00c219f6e06cd991b32e33c855cb3d7a`；真实进程原始字节内嵌报告，非额外独立 stdout/stderr 文件。机械检查 E=0/W=0/I=0，本阶段文档 403 条本地链接/锚点有效；本阶段审议已通过，不代替最终验收。

### 评审处置

- 2026-10-27：用户同意单 query Full Indexer 的建议范围并要求起草 P；登记 draft。
- 2026-10-27：用户审议同意本 P 范围并要求按既定文档减负原则继续；转 active，起草 INDEXER 与 D0043，进入契约审议关口，后续人工关口保留。
- 2026-10-27：用户审议通过契约及 D0043 并要求继续实现；D 转 accepted，建立本项实现分支，进入独立 Python 参照及新增接缝验证，后续人工关口保留。
- 2026-10-27：用户审议通过独立参照、39 项新增验证及覆盖限定并要求继续实现；进入 C++ scalar、公共消费及新增生产验证，生产、真实权重及最终人工关口保留。
- 2026-10-27：用户审议通过生产 scalar、工作树三配置、六类实际源码变体及证据限定并要求继续实现；进入 layer.2 同快照真实绑定及贯通验证，真实权重、独立干净与最终人工关口保留。

- 2026-10-27：用户审议同意 checkpoint 实现、23 项合成验证、工作树真实六模式及覆盖限定并要求继续；提交已审实现，进入独立干净三配置新增增量与正式真实对照，最终人工验收、知识充分性及合入关口保留。

### 提交

- 本项实现提交建立已审参照、生产与 layer.2 绑定；独立干净检出以该提交为受测身份，证据归档提交后回填具体 SHA。VERSION 保持前次合并版本。

## 收尾

- 验收或停止依据：待实施及最终人工验收。
- 知识处置：pending；新增契约、决策及覆盖/运行入口按上述路由交付后回填，不以草案替代长期知识。
- 剩余义务：当前无前项移交；本项尚未验收，终态前核定剩余义务并填写接收 P 或明确无遗留。
