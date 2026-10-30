---
id: P0055
title: 建立 ratio-1 显式历史上的 Full Indexer、块级候选池正式发布与 layer.20 真实权重闭环
status: completed
created: 2026-10-30
updated: 2026-10-30
knowledge: updated
docs: [docs/CANDIDATE_INDEXER.md, docs/MODEL.md, docs/BUILD.md, docs/INDEXER.md, docs/ATTENTION_PROJECTION.md, docs/FP4_ACTQUANT.md, docs/ROPE.md, docs/QUANT.md]
bench: []
decisions: [D0011, D0039, D0043, D0046, D0047]
followups: []
---

## 意图

接续已结项的 P0051～P0054，建立真实解码端的候选池生产源头。固定 ratio-1、单 query，在显式完整索引 K 历史上完成 Full 检索并正式交付本层选择与候选池；补齐必要上游及 layer.20 真实权重闭环。成功边界止于索引侧，不推定 Reindex 消费、完整注意力或解码运行时成立。

## 验收

- [x] **契约与决策审议**：[CANDIDATE_INDEXER §1～§4](../docs/CANDIDATE_INDEXER.md) 与 [D0047](decisions/d0047-candidate-indexer-production.md) 已获用户审议通过，进入独立参照及新增接缝验证；接口、表示及新增规则只归契约，组件沿原文，不由 CPU 选择推定官方 GPU 逐位等价。
- [x] **必要上游与独立参照**：契约 §2～§3 的普通/trace 共核心参照、独立期望、正式行/qr 两步交接及 55 项新增验证已交付；用户本次审议通过参照、证据及覆盖/成本限定，进入生产阶段。正式结果来自同次求值，不用 trace/工作区作生产通道、不修改旧 oracle；实际覆盖只归 MODEL §4，不以小尺寸或合成材料外推公开完整形状。
- [x] **检索与候选池边界**：覆盖首位置、当前行当步可见、非零位置、块内/刚满块/跨块、位置选择与块选择各自不足/等于/超过模型上限，以及负分、同分和正负零。证明实际截断、位置重排、末块有效范围、未满及刚满最新块保留，以及池与本层选择独立；独立核对必要分数/块级接缝，不只比较最终槽。
- [x] **错误检出与拒绝**：对 ratio-2 映射误用、latent/索引 K 旋转串线、错误块聚合、漏 pin/仅未满块 pin、由本层选择反推池、截断/同分错误，适用变体须在正确基线同例下完成错误求值并改变数值、接缝位或正式选择/池；拒绝、崩溃或执行器故障不算数值检出。契约可表达的历史/位置/编码及存储错误须拒绝，不宣称认证来源或同源性。
- [x] **生产 scalar 与联合交付**：契约 §4 的完整模型 C++ scalar、必要上游生产入口、公共消费及同核心观测成立，直接对照验证链上一级。验证联合预检、容量/溢出/别名/尾部、失败不交付、资源及完整 MXCSR，不增加跨调用事务或历史所有权。
- [x] **layer.20 真实贯通**：依契约 §5 实际生成正式索引历史与 qr，再进入新检索及发布；核对载荷/读取身份、必要接缝及两项产物，不预造上游、拼接旧报告或将缺材料/故障记为 skip。用户已审议通过工作树真实阶段及覆盖/证据限制；代表历史不代替合成容量边界，不称真实模型激活或完整层轨迹，独立干净 formal 验收另由下一条承接。
- [x] **增量与成本控制**：继承已审前置证据，仅验证新增责任和实际修改影响的直接回归，不复跑旧全量、旧长验证或已封存同阶段证明。长历史与容量边界优先共核心合成材料；合成及静态审阅稳定后集中真实组合，一次新参照供普通/trace 与多执行器复用。源码外独立干净检出完成 ENV-A Debug/Release/core ASan+UBSan 新增增量及正式真实对照，无 skip、告警或非预期 sanitizer 报告；正式证据须 formal_clean、dirty=false、窗口身份稳定，不作性能论断。
- [x] **治理、知识与人工收尾**：草案、契约/决策、参照、生产、真实权重及最终证据/知识充分性分别保留人工关口。实现走本项短命分支，计算/量化提交携带有效 Oracle；合入前严格仓库检查及修改页引用核对通过。最终获准后 --no-ff 合入，VERSION 仅随合并递增 patch，同提交同步 P/STATUS、knowledge 与 followups，不以测试通过或合入代替人工验收。

## 记录

### 范围与依据

- 前置 [P0051](p0051-full-indexer-closure.md)～[P0054](p0054-reuse-compressed-attention-closure.md) 均结项，无遗留移交；沿 [D0039](decisions/d0039-two-layer-forward-composition.md) 非逐层包装路线，旧 ratio-2 oracle/公开责任保持不变。获准范围及唯一新增契约归 [CANDIDATE_INDEXER §1～§4](../docs/CANDIDATE_INDEXER.md)，真实绑定归 §5；官方来源、模型常量及 ENV-A 只在该页路由，不在 P/D 复述。
- 范围外：主 KV/主注意力/hidden、Reindex 消费、ratio-1 Reuse、layer.20→layer.24 跨层执行，mHC/attn_norm、FFN/MoE/完整 Block，跨步 runtime/会话/共享调度/所有权/回滚，CED/通用 prefill/batch/多序列，生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。P0005、只读镜像及冻结工件不变，不声明 minor 里程碑。
- 按 [D0011](decisions/d0011-doc-single-source.md)，新增契约与真实绑定单页维护，理由留 [D0047](decisions/d0047-candidate-indexer-production.md)，旧数值规则保留原位；MODEL §4 与 BUILD §7 仅在实际交付后登记。块 ID 表示、接口及最终知识充分性均获审，knowledge 记 updated，范围外能力不作为本项剩余义务。

### 最终证据

- **独立参照（已审）**，ENV-A：ratio-1 行生产、source Full 检索/同次池发布、独立期望和 55 项新增方法已交付；有效证据跨四稳定窗，9 命令/18 原始日志、57 次方法执行。`scratch/p0055-reference/reference-delivery.json`，SHA-256 `171e5b66d7a1156d395838adbb0410e324435db87ace9a44705df7373193b282`；首窗 656 源身份稳定，161 份既有实现/冻结工件逐字节未变。五域静态审阅及定向复核无剩余阻塞，完整覆盖限定只归 MODEL §4；本条仅记当时已审参照，后续生产及真实权重证据见下节，不追改历史窗口。
- **独立证据审计**：`scratch/p0055-reference/independent-audit.json`，SHA-256 `ed6b6372fa4ea821f42cc2d6ff81828f4df758b493ce48ce9623eb8e356f8ea3`；564 项一致性核查通过，四窗源码/日志、55 方法有效证据、两次定向修复及覆盖登记均核准，无剩余阻塞；审计不重算数值、不读权重，不代替参照人工审议。
- **失败与成本处置**：首窗 54 方法中 53 有效，零投影测试在严格独立期望相符后错误要求全正零；只改附加零符号断言并补该一项。最终接缝盘点补一项正式行/实际生成 qr 的两步交接，首次因辅助缺导入在数值前失败，补局部 import 后仅该项通过。参照/fixture/独立期望及已通过项未变，不称最终源码单窗全套通过或零冗余。原失败、开发静态修正及 scratch 驱动未触发分支限定随 disclosure 保留；Debug/Release 仅配置/注册，未 C++ build、读权重或重跑旧套件。

### 生产阶段交付（已审）

- ENV-A 工作树的 ratio-1 行入口、候选池 Indexer、被借用的正式缓冲描述符、私有同核心 trace 与必要 Full 私有接缝提取已实现。Debug/Release/core ASan+UBSan 增量重建及编译选项/六注册核对通过；新增 C++ 公共消费/合同/环境九命令、受影响 Full 九命令及三项选定数值回归通过，未重跑已审参照、旧全量或旧长证明。
- 新生产驱动 33 方法全部通过，三执行器普通/trace 共用同材料的一次上级结果；四类真实源码变体均完成错误求值，分别检出正式编码、完整历史分数、正式池及块分数接缝差异。后续只补一项 fake/helper 字节与身份门禁验证，未重复数值。实际覆盖及证据限制唯一归 MODEL §4；入口/运行说明归 BUILD §7，非性能论断。
- 证据目录 `scratch/p0055-production/`：`production-delivery.json` 汇总有效证据，`independent-audit.json` 保存独立核验，`static-reviews.json` 保存五域静态闭合，`development-disclosure.md` 保留全部编译失败、封存器误报和定向补证。旧失败报告原样保留，不称最终源码单窗全过。全部为 dirty=true、formal_clean=false 的生产阶段证据，不替代真实权重、独立干净检出或人工审议。
- 用户已审议通过生产阶段交付、覆盖/证据限制及独立审计，进入 layer.20 集成与真实权重阶段；不转 completed，knowledge 保持 pending。独立干净最终证据及真实权重/最终人工关口保留；未提交/合并，VERSION 未变。生产汇总 SHA-256 `f59944d8e53ec037f48bc9fbdc97c805467835716478da86ec37b1301e03b700`，独立审计 SHA-256 `6879eeb716b7415cf6908314c253d08bd50feb6ee4aac5c4765e3ff03538f1a5`，1396 项一致性核验通过。

### layer.20 集成交付（已审）

- ENV-A 新增 `tools/ckpt_candidate_indexer.py`、测试专用组合执行器及25项合成方法已交付；三配置只构建新增目标，编译选项/精确注册十二命令通过。合成有效证据跨三个稳定窗，49次方法执行：首窗3项通过，其余受导入 selfguard 误拒阻断；补22项中20项通过，余2项测试辅助修复后仅定向补齐。旧失败报告保留，不称最终源码单窗全套通过；未复跑已审参照、旧33/4生产证明或旧真实验收。
- 工作树真实窗 `scratch/p0055-checkpoint/real-1793343563101076259-667139/`：同快照 layer.20 十张量，完整模型 p0..4，每步正式行/qr/历史及双产物对照一次新参照；三配置六模式、224340项字段元素比较通过，14个身份边界稳定。实际覆盖与限制只归 MODEL §4，操作入口只归 BUILD §7，原始进程流/报告、三域静态审阅与失败成本记录保留于该阶段目录。
- 汇总与独立核验分别为 `scratch/p0055-checkpoint/checkpoint-delivery.json`、`independent-audit.json`；用户已审议通过本阶段交付及覆盖/证据限制。真实阶段是 dirty=true、formal_clean=false 的 worktree 非正式证据，不代替后续独立干净 formal 验收；进入独立干净验收准备，不转 completed，knowledge 仍 pending。用户随后明确授权创建本地受测提交并执行独立干净三配置增量与正式真实对照，不授权合并、推送、VERSION 递增或最终结项。

### 独立干净正式证据（已审）

- 受测提交 `77174de47febc572c57377d92c3d1de4098ffbb9`，源码外独立克隆 `/tmp/p0055-clean-zp4jt7_x/checkout`，三个外置构建目录。ENV-A Debug/Release/core ASan+UBSan 新增目标、编译选项及六 scalar/一集成精确注册十三命令通过；新增增量另十三命令单窗通过，含九 C++ 消费/合同/环境、34项 scalar 和25项集成方法，无 skip、告警或非预期 sanitizer 报告。
- `scratch/p0055-clean/formal-77174de/`：同受测提交正式路径实际五步、三配置六模式、224340项元素比较通过；`evidence_class=formal_clean`、dirty=false、状态项为空，14个身份边界及源码前后稳定。每次真实运行独立生成一份新参照，旧报告不作真值；已审参照、源码变体、旧长验证及既有直接回归继承，不重跑。覆盖限定只归 MODEL §4。
- 正式原始证据在 `scratch/p0055-clean/{build,incremental,formal}-77174de/`；汇总 `delivery.json` SHA-256 `28b789532f9ac466bfeefb25ebe8b8b457db9d5e7f2bfd077045e3dc505ea498`，独立审计 `independent-audit.json` SHA-256 `e49e44096c57dbe55b556a7b7950bca4abc6aab2aa2db683c2f0f104725c348c`。5740次证据一致性核对，无未解不匹配或阻塞，不重算数值；formal 通用后缀库存诊断不适用，实际24份工件齐全。原执行器/参照/测试/工具均未为正式路径修改；仅 scratch 运行器在执行前修正单条 checkpoint summary 解析并加编译告警检查。
- 用户已审议通过最终交付、独立审计、覆盖/证据限制及知识充分性，明确授权本地 --no-ff 合入 main、按流程 patch+1 并同步 completed / updated，不授权推送。归档提交保持 active / pending，终态与 P/STATUS、VERSION 在本次合并提交同步为 completed / updated 与0.1.55；范围外 Reindex/会话/完整模型/GPU/性能不是本 P 遗留，followups 为空。

### 评审处置

- 2026-10-30：用户同意范围并要求起草，登记 draft。
- 2026-10-30：用户审议同意本 P 范围并要求按既定文档减负原则继续；转 active，形成单页契约及 D0047 提案，进入契约审议关口，后续人工关口保留。
- 2026-10-30：用户审议通过契约及 D0047 并要求继续；D 转 accepted，建立 p0055-candidate-indexer-closure 分支，进入独立 Python 参照与新增接缝验证，后续人工关口保留。
- 2026-10-30：用户审议通过独立参照、55 项新增验证、证据审计及覆盖/成本限定并要求继续；进入 C++ scalar、公共消费与新增生产验证，生产、真实权重及最终人工关口保留。

- 2026-10-30：用户审议通过生产 scalar、三配置新增验证、四类源码变体及证据限制/独立审计并要求继续；登记生产验收，进入 layer.20 绑定、实际正式行/qr 历史贯通及新增集成验证，真实权重及最终人工关口保留。

- 2026-10-30：用户审议通过 layer.20 十张量绑定、25项新增合成、五步三配置真实六模式及独立审计并要求继续；登记工作树真实阶段验收，进入独立干净 formal 验收准备。在提交前确认后，用户明确选择授权本地提交与独立干净正式验收；不修改 dirty 门禁或用未提交快照代替受测提交，不合并、不推送、不递增 VERSION，最终验收与知识充分性关口保留。

- 2026-10-30：用户审议通过独立干净正式证据、最终审计、覆盖/成本限制及知识充分性并要求继续；随后明确授权提交正式证据归档，以 --no-ff 本地合入 main、VERSION 从0.1.54递增至0.1.55并同步 completed / knowledge: updated。仅执行治理与合并一致性核对，不重跑已审数值，不推送、不打无 bench 背书的 tag。

### 提交

- `77174de` — `P0055 attn: 建立 ratio-1 候选池生产与 layer.20 真实贯通`；本地受测实现提交，独立干净证据均绑定此提交。
- `e2c25e0` — `P0055 plan: 归档独立干净三配置与正式候选池真实贯通证据`；仅正文归档，不改变受测代码。
- `Merge P0055: 合入已审 ratio-1 候选池生产与正式真实贯通并完成最终结项` — 本地 --no-ff 合入，VERSION 0.1.54→0.1.55，同提交同步 completed / updated；未推送或打 tag。

## 收尾

- 验收或停止依据：约定交付、独立干净三配置新增增量、正式真实证据及独立审计均到位，用户最终人工验收与本地合并授权已明确通过；本地 --no-ff 合入，同提交同步 P/STATUS、VERSION 0.1.55，状态 completed，不以运行通过或合并代替人工验收。
- 知识处置：updated；新增长期契约及真实绑定归 [CANDIDATE_INDEXER](../docs/CANDIDATE_INDEXER.md)，实际覆盖和限制归 [MODEL §4](../docs/MODEL.md#4-精确性链条)、操作归 [BUILD §7](../docs/BUILD.md#7-测试清单)、理由归 [D0047](decisions/d0047-candidate-indexer-production.md)，最终知识充分性已获用户审议通过。
- 剩余义务：无；未发现需另 P 接收的实现或知识遗留，followups 为空。Reindex/会话/完整模型/GPU/性能仍在本项范围外；未推送、未打 tag，不含远端发布义务。
