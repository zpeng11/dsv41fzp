---
id: P0063
title: 建立单序列 ratio-1 Reuse 主注意力跨步状态、统一提交与三层真实 runtime 交接闭环
status: active
created: 2026-11-04
updated: 2026-11-04
knowledge: pending
docs: [docs/RATIO1_REUSE_ATTENTION_RUNTIME.md, docs/RATIO1_REUSE_ATTENTION.md, docs/RATIO1_ATTENTION_RUNTIME.md, docs/REINDEX_ATTENTION_RUNTIME.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0052, D0053, D0054, D0055]
followups: []
---

## 意图

接续已结项的 P0062，使 Reuse 入口承担本层窗口、位置与单步失败不提交责任，消除调用方手工续接。交付独立 Python 编排参照、C++ scalar 与 layer.20 Full→layer.24 Reindex→layer.25 Reuse 的真实 runtime 连续步进切片；旧算术与正式选择协议保持不变。

## 验收

- [x] **规划与契约**：本 P、[RATIO1_REUSE_ATTENTION_RUNTIME](../docs/RATIO1_REUSE_ATTENTION_RUNTIME.md) 及 [D0055](decisions/d0055-ratio1-reuse-attention-runtime-state.md) 已获用户审议，D accepted，从结项 main 建立本项分支进入参照实现。参照、生产、真实权重及最终证据/知识充分性保留人工关口。
- [x] **独立参照**：契约 §1～§3 的最小编排参照、独立组合期望与23方法单稳定窗有效证据及已披露限制已获用户审议。实际覆盖/限制只归 MODEL §4，原始流、身份与审计归下方证据指针；进入生产 scalar。
- [x] **生产与失败保护**：契约 §4 的公共入口、联合预检/本层提交与已审上级参照对照已交付；三配置原生/27方法有效对照、四变体、六直接回归、定向补证及披露限制已获用户审议。实际覆盖/限制只归 MODEL §4，无 runtime trace 或重复输出暂存。
- [ ] **真实 runtime 交接**：按契约 §5 从三份规范空状态，以分别记录的人工输入至少连续五步，工具不代做行追加或任一窗口/位置更新。一次新编排参照比较三方逐步完整有效状态、正式产物和交接身份；Full→Reuse 适配亦有直接增量覆盖。真实短序列不替代长历史、窗口淘汰与选择饱和的合成证据。
- [ ] **增量与正式证据**：ENV-A 源码外独立干净检出完成 Debug/Release/core ASan+UBSan 新增与实际受影响直接回归，无 skip、告警或非预期 sanitizer；正式真实比较三配置的公共普通入口，标记子进程严格 ASAN/UBSAN 选项。formal_clean、dirty=false、运行窗口身份稳定；依赖与影响清单说明旧证据继承，仅新增/受影响内容运行，不重跑旧全量或已封存证明。原始失败和跨窗继承如实保留。
- [ ] **知识与收尾**：按 D0011 分开契约、理由与验收，实际覆盖/限制只归 MODEL §4，复现入口只归 BUILD §7；必要知识与剩余义务处置获审。计算提交具有效 Oracle，严格仓库门禁与修改页引用通过；最终获准后 --no-ff 合入并按合并流程递增 patch，同提交同步 P/STATUS、knowledge/followups。

## 记录

### 范围与依据

- 前置 [P0062](p0062-reindex-attention-runtime-closure.md) 在 `c9428f8` 合入/结项且无followup；无状态主体/三层绑定沿 [P0060](p0060-ratio1-reuse-attention-closure.md)，Full runtime 沿 [P0061](p0061-ratio1-attention-runtime-closure.md)。本项是新批准方向，不追认前项欠账；分支 `p0063-ratio1-reuse-attention-runtime-closure` 基于该 main。
- 新规则只归差异契约，理由只归 D0055；覆盖/限制只归 MODEL §4，复现入口只归 BUILD §7。正式状态/输出承担新增观测，复用旧工作区，不铺新trace、数值契约或张量清单。
- 范围外：三模式协调/调度、通用消费者抽象、跨层事务/共享所有权、mHC/attn_norm/FFN/MoE、完整层/模型及连续hidden前向；持久化/换出/重放、prefill/batch/多序列、任意ratio/shape、生产加载器/新pack、GPU/多卡及性能优化。无minor里程碑，不把上述方向自动转成后续承诺。

### 最终证据

- **参照（已审）**，ENV-A：23/23方法单稳定窗、无skip，356.334秒，830源码起止一致；原始命令/流、0600环境及双份源码归 `scratch/p0063-reference/window-xo63dwpy/`（report SHA-256 `ba0b6b32942e04b3cfbc533ba8f83559c742367de153d330b5a53fa9943a536a`）。同根 `registration-d2arf3p9/` 为四配置仅注册核对，`cli-negative-lbch07gt/` 为两拒绝/零case（流0644、无独立环境/源码窗，仅零数值门禁）。八项审计及封存为 `independent-reference-audit.json`、`final-evidence-seal.json`；生产阶段核1812份字节继承、不复跑参照。
- **生产scalar（已审）**，ENV-A：三配置构建/flags/注册、12类原生、27方法有效共享对照、四TU变体及六旧Reuse直接回归归 `scratch/p0063-production/`。首构建告警、Debug合同测试侧末advance越尾、短选择辅助tail失败及定向修正/续跑均保留，详见 MODEL 与同根 `production-evidence-index.json`（SHA-256 `ca116f9ef20f844f11460f1fb8da5442f47e8a83d56eb8e95cf6554094a4ad5e`）。原177产物字节归 `inherited-original-binaries/`；重建只改exec/contract的12产物，生产库/consumer不变；CLI十二拒绝及跨窗继承不冒称最终源码全套单窗通过。
- 生产11窗双份839源码/原产物与27方法继承经 `independent-production-audit.json` 核验（SHA-256 `34e0585bf5d57708108b211c945dc00607ff677904f725710952e4e87d69c7b9`），知识/静态评审、仓库门禁及六页541引用/285锚点通过；封存为同根 `final-evidence-seal.json`。以上均dirty=true/formal_clean=false，起止快照非持续监控，后置簿记不重标受测字节。
- **checkpoint合成增量**，ENV-A：三配置新目标构建/专项flags/精确注册无告警，69.852秒；843源码起止稳定，构建生成153产物。证据根 `scratch/p0063-checkpoint/`，构建归 `development/build-01-{window,detail}`。首 `synthetic-01` 29方法13过，16项被工具必需清单不存在头文件阻断（35failure含subtest、4error）；只删该一行，测试/fixture/执行器及已审生产/参照不变，`synthetic-02`仅补16项结果全过，1637.059秒，测试窗源码/产物/监视对象稳定。
- 审计发现权限测试错误关闭外层raw记录器，第二窗后八方法缺逐调用持久原始流；通过摘要不能替代完整证据。缺口归 `raw-evidence-gap.json`，仅修该测试的目录恢复/回写验证，`synthetic-03`定向补八缺证方法及修改方法，9/9通过、1353.994秒，源码/153产物/监视对象稳定，其他28方法AST及依赖不变。首13项+第二窗七项+末窗九项形成29方法有效证据，合计54次方法执行，不称全套单窗。最终索引 `checkpoint-final-evidence-index.json`（SHA-256 `582ed61f8d65e869dfa863861c5945dec6ede9cedd74715d67bb9a310d0e59b9`）记录raw补证与原始失败；旧索引仅证当时结果集合，pending首审及静态复核保留。最终独立非数值审计 `independent-checkpoint-final-audit.json` 通过、无阻塞（SHA-256 `65fef21f43e17f4eb5435114b2031b28a818748efc26325c7e250399ddbc3d83`），仅开发增量，不是formal；严格门禁E0W0及六页545链接/288锚点通过。封存归同根 `final-evidence-seal.json`，后置知识另封，不重标tested bytes；正式真实权重与干净候选未运行。

### 评审处置

- 2026-11-04：用户同意范围与 D0011 文档减负原则，随后审议通过规划/差异契约/D0055并要求实现；P转active、D转accepted，从结项main建分支。后续阶段保留人工关口。
- 2026-11-04：参照测试构造mock/位置负控问题运行前修正，23方法单窗及独立审计后获用户审议，进入C++scalar。生产静态误拒绝/测试辅助修正及增量证据、独立审计与知识评审获用户审议，进入三runtime checkpoint合成集成。
- 2026-11-04：checkpoint静态复核后实际发现清单错误及raw记录器恢复缺陷，最小修复、身份继承与定向补证后，独立非数值审计和知识核对通过，集成合成阶段送审。不把辅助失败解释为生产数学失败，不以摘要掩盖取证缺口；用户随后审议通过并要求继续合入，授权本地固定候选提交及必要正式验证，条件满足后本地no-ff合入；不授权push/tag。真实证据与最终人工关口仍按本P执行。

### 提交

- 合入推进已获授权；准备固定候选，未合入/push/tag，VERSION未改。

## 收尾

- 验收或停止依据：待阶段交付及人工审议。
- 知识处置：pending；差异契约、参照/生产及合成集成覆盖与复现入口已登记，正式真实证据尚未取得，知识充分性待最终审议。
- 剩余义务：待实现与验收后判定，当前 followups=[] 不表示已完成。
