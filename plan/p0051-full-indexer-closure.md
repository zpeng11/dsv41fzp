---
id: P0051
title: 建立显式索引 K 历史快照上的单 query Full Indexer 参照、生产 scalar 与 layer.2 真实闭环
status: completed
created: 2026-10-27
updated: 2026-10-28
knowledge: updated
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
- [x] **检索与错误检出**：新增验证覆盖空历史、pending 组、完成组当步可见、非零位置、零与舍入边界，以及可见槽不足、等于和超过模型 top-k 的情形；超过 top-k 必须实际发生按分数截断，并核对最终位置重排。同分、负混合权重及外部/中间非有限边界按获审契约覆盖。针对 qr/x 串线、旋转锚点、量化配置、缩放/归约顺序、可见性和截断/排序错误，适用变体须完成错误求值并产生数值、阶段位或所选索引差异；拒绝、崩溃及执行器故障不算数值检出。参照及生产阶段证据与限定已获审，原始报告见下。
- [x] **生产与联合边界**：[INDEXER §4](../docs/INDEXER.md#4-c-接口与存储) 的完整模型 scalar、公共消费及同核心观测已交付，工作树三配置新增增量与六类实际源码变体有效通过；用户本次审议通过生产、证据及覆盖限定，进入真实权重绑定阶段。
- [x] **layer.2 真实贯通**：依 [INDEXER §5](../docs/INDEXER.md#5-layer2-真实绑定与知识路由) 完成同快照绑定及 qr、正式状态/latent、P0050 索引行到检索的实际接线，不用 trace 作生产输入、不伪造上游或拼接旧报告。核对身份、位置、必要接缝及索引，缺材料或故障非零退出、不 skip；代表历史的真实组合不代替超过 top-k 的合成截断验证，不称真实模型激活。用户已审议通过 checkpoint 实现、工作树证据及覆盖限定；正式干净对照留后续验收。
- [x] **增量复现与成本控制**：ENV-A 源码外 Debug/Release/core ASan+UBSan 的新增入口、编译选项及独立干净检出有效通过，无 skip、告警或非预期 sanitizer 报告；正式真实证据须 formal_clean、dirty=false、运行窗口身份稳定。继承前置验收，不重跑旧全量、旧长验证或已封存同阶段证明；只跑本项新增验证及实际修改影响的直接回归。配置尽可能并行，新增真实组合在合成和静态审阅稳定后集中运行，同输入的一次新参照供普通/trace 和多执行器复用。独立干净与正式真实结果及成本限定已获最终人工审议通过。
- [x] **治理、知识与人工收尾**：实现走本项短命分支，提交携带有效 Oracle，合入前严格仓库检查；契约、参照、生产、真实权重与最终验收保留人工关口。依 D0011 归档，最终证据、知识充分性及合入获准后按 --no-ff 合入，VERSION 仅随合并递增 patch，同提交同步 P/STATUS、knowledge 与 followups；不以测试通过或合入代替人工验收。

## 记录

### 范围与依据

- 前置 [P0048](p0048-fp4-kv-index-quant-closure.md)、[P0049](p0049-compressor-closure.md)、[P0050](p0050-compressed-kv-closure.md) 已结项，无遗留移交；上游投影复用 [P0038](p0038-attention-projection-closure.md)，遵守 [D0039](decisions/d0039-two-layer-forward-composition.md) 的非逐层包装边界。模型常量、形状与 dtype 归 [MODEL §1～§2.5](../docs/MODEL.md)，环境限 [BUILD §1](../docs/BUILD.md#1-支持环境) ENV-A。
- 契约、官方来源及真实绑定唯一归 [INDEXER](../docs/INDEXER.md)，取舍归 [D0043](decisions/d0043-full-indexer-numerics.md)，均已获契约审议；组件规则只链接原文，不复制到 P/D。
- 范围止于显式完整索引 K 历史上的单 query Full 检索，不拥有缓存或认证历史来源。范围外：候选块筛选、Reindex/Reuse 与跨层共享调度、持久缓存/会话管理、SWA 与全局 KV 拼接、完整 CSA2/Block/多层包装、任意 ratio/batch/通用 prefill、生产加载器/pack、SIMD/CUDA/多卡及性能。P0005、只读镜像与冻结工件不变，不声明 minor 里程碑。
- D0011 路由：新增契约只在 INDEXER 维护，理由留 D0043；MODEL §1 仅补全原 cfg 索引常量，覆盖归 MODEL §4、运行归 BUILD §7，实际交付后登记。P/STATUS 仅保留过程、验收与证据指针。

### 最终证据

- **参照（已审）**，ENV-A：39 项按有效窗口汇总；九类全链接缝、一类延迟可见及三类直接 BF16 落点错误完成求值，两类 drop-B 仅错规则对照。`scratch/p0051-reference/reference-delivery.json`，SHA-256 `689598806cc0f314a1cc5239b6dc921cbf842f64b675a716365999218c54646a`；371 源、有效/失败窗、补证及两路审阅随报告，额外未返回审阅不计通过。
- **生产（已审）**：三配置新增六入口、19 项共享对照及六类实际源码变体有效。`scratch/p0051-production/production-delivery.json`，SHA-256 `9e46dbcc7bb0a5958e8a5466bd2f75bc4172cdecf8c0779fb322404b3c3e74d3`；380 源、工件/日志及三路审阅。编译失败和测试存储修复保留；非法 SIZE_MAX span 不计证明，删除后仅补合同。变体未逐子进程独立封存原始运行 rc/stdout/stderr 的已审限定保留，不补造或重跑。
- **checkpoint 工作树（已审）**：23 项合成、layer.2 十一张量真实五步，一次新参照供三执行器六模式，80,946 元素相符。`scratch/p0051-checkpoint/checkpoint-delivery.json`，SHA-256 `5c96693c2095191b073dbfac30779e9802bbaf1ced813a81ffd856f32da2852c`；404 源、12 工件、20 日志、三路审阅及原始窗随报告。只读 `audit-summary.json`，SHA-256 `27856074a8dda27789f6e0b20785533c00c219f6e06cd991b32e33c855cb3d7a` 无阻塞；dirty=true、非 formal_clean。
- **独立干净增量**：实现 `6457cac` 经 no-local 独立克隆 detached 检出 `/tmp/p0051-clean-vykpau1j/repo`。578 跟踪文件字节/模式匹配提交、404 受测源匹配已审实现；Debug/Release/core ASan+UBSan 并发新构建，各七新增入口及编译选项有效覆盖。scalar 19 项、checkpoint 23 项各一次多执行器共享；21 工件起止稳定，34 命令/68 日志，无 skip、告警或非预期 sanitizer 报告。`scratch/p0051-clean/verified-1793118216350514524/report.json`，SHA-256 `d8ace4a68d9869e89a3b609f395581e1f7a91bab064d3165f6e6f6561732c6aa`；formal_clean、dirty=false。
- **正式真实对照**：复用该干净检出，五步、两完整组及 pending 尾部；一次新组合参照供三执行器普通/trace 六模式，80,946 元素相符。上述干净目录 `formal-full-indexer.json`，SHA-256 `96074a697d6067e867cc22fc09623ee7bd27e2652e113237e7b8e4eb1efa34e2`；formal_clean、dirty=false，149 源、30 source-only 模块与 14 身份边界稳定，六进程退出 0、stderr 空。覆盖和样本限定唯一归 MODEL §4。
- **成本与方法**：仅新增增量，不重跑旧全量/真实验收、已审独立参照或源码变体。核 CTest argv/cwd/环境后直跑 C++、合并多执行器 Python，不称完整 CTest 调度回归；checkpoint 直接链/拒绝主要首执行器，多执行器报告覆盖三配置。环境仅允许列表；真实原始进程字节内嵌报告。早期失败、补窗、注释语义等价及审阅细节归各阶段报告与压缩前 `6457cac` 本文件，不称全阶段单窗全过或零冗余。
- **最终证据审计**：同目录 `audit-summary-1793119147818432497.json`，SHA-256 `777106dca10e39d7d04ad19b8859382d2333129cb244859c97ee6646573b8b74`，与 `independent-review.json` 均无阻塞；165 字段/80,946 元素及身份/日志摘要核准。审计脚本的默认 profile、完成组元数据两处误解已修正，失败记录保留；未改受测实现、复算数值或读取权重。临时驱动漏扫标准 CMake Warning 的未触发缺口以全部 68 原始日志补扫闭合，保留原驱动身份、不重跑。严格机械检查 E=0/W=0/I=0，403 条本地链接/锚点有效；本次最终人工验收已通过。

### 评审处置

- 2026-10-27：用户同意单 query Full Indexer 的建议范围并要求起草 P；登记 draft。
- 2026-10-27：用户审议同意本 P 范围并要求按既定文档减负原则继续；转 active，起草 INDEXER 与 D0043，进入契约审议关口，后续人工关口保留。
- 2026-10-27：用户审议通过契约及 D0043 并要求继续实现；D 转 accepted，建立本项实现分支，进入独立 Python 参照及新增接缝验证，后续人工关口保留。
- 2026-10-27：用户审议通过独立参照、39 项新增验证及覆盖限定并要求继续实现；进入 C++ scalar、公共消费及新增生产验证，生产、真实权重及最终人工关口保留。
- 2026-10-27：用户审议通过生产 scalar、工作树三配置、六类实际源码变体及证据限定并要求继续实现；进入 layer.2 同快照真实绑定及贯通验证，真实权重、独立干净与最终人工关口保留。

- 2026-10-27：用户审议同意 checkpoint 实现、23 项合成验证、工作树真实六模式及覆盖限定并要求继续；提交已审实现，进入独立干净三配置新增增量与正式真实对照，最终人工验收、知识充分性及合入关口保留。

- 2026-10-28：用户最终审议通过独立干净三配置、formal_clean 真实证据、成本限定与知识处置并要求继续；按 --no-ff 合入 main，同一合并提交完成结项、同步 STATUS 与 patch+1。

### 提交

- `6457cac`：已审参照、生产与 layer.2 十一张量绑定，携带有效 Oracle；VERSION 0.1.50，为独立干净复现受测提交。
- `bd46d5e`：归档干净增量及正式真实证据，受测实现不变。
- 本次 `Merge P0051`：--no-ff 合入 main，登记最终批准与结项，VERSION 从 0.1.50 递增至 0.1.51；相对已审分支仅 VERSION 与 P/STATUS 簿记变化。

## 收尾

- 验收或停止依据：用户本次最终审议通过；契约、参照、生产、十一张量绑定、6457cac 的独立干净三配置增量及 formal_clean 真实六模式对照均已到位，机械及独立证据审计无阻塞。合入不改变受测实现，不重复数值验证；覆盖限定见 MODEL §4。
- 知识处置：updated；契约唯一归 [INDEXER](../docs/INDEXER.md)，理由归 [D0043](decisions/d0043-full-indexer-numerics.md)，覆盖归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行归 [BUILD §7](../docs/BUILD.md#7-测试清单)。用户本次接受知识充分性与处置，不新增重复正文。
- 剩余义务：无本项遗留或移交，followups 为空；未接收前项遗留。持久缓存、候选池/Reindex/Reuse、完整 CSA2/整层及 GPU/优化等是范围外后续方向，不作为本项欠账，P0005 不变。
