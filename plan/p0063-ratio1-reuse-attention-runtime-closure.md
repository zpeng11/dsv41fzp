---
id: P0063
title: 建立单序列 ratio-1 Reuse 主注意力跨步状态、统一提交与三层真实 runtime 交接闭环
status: completed
created: 2026-11-04
updated: 2026-11-04
knowledge: updated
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
- [x] **真实 runtime 交接**：按契约 §5 从三份规范空状态，以分别记录的人工输入至少连续五步，工具不代做行追加或任一窗口/位置更新。一次新编排参照比较三方逐步完整有效状态、正式产物和交接身份；Full→Reuse 适配亦有直接增量覆盖。真实短序列不替代长历史、窗口淘汰与选择饱和的合成证据。
- [x] **增量与正式证据**：ENV-A 源码外独立干净检出完成 Debug/Release/core ASan+UBSan 新增与实际受影响直接回归，无 skip、告警或非预期 sanitizer；正式真实比较三配置的公共普通入口，标记子进程严格 ASAN/UBSAN 选项。formal_clean、dirty=false、运行窗口身份稳定；依赖与影响清单说明旧证据继承，仅新增/受影响内容运行，不重跑旧全量或已封存证明。原始失败和跨窗继承如实保留。
- [x] **知识与收尾**：按 D0011 分开契约、理由与验收，实际覆盖/限制只归 MODEL §4，复现入口只归 BUILD §7；必要知识与剩余义务处置获审。计算提交具有效 Oracle，严格仓库门禁与修改页引用通过；最终获准后 --no-ff 合入并按合并流程递增 patch，同提交同步 P/STATUS、knowledge/followups。

## 记录

### 范围与依据

- 前置 [P0062](p0062-reindex-attention-runtime-closure.md) 在 `c9428f8` 合入/结项且无followup；无状态主体/三层绑定沿 [P0060](p0060-ratio1-reuse-attention-closure.md)，Full runtime 沿 [P0061](p0061-ratio1-attention-runtime-closure.md)。本项是新批准方向，不追认前项欠账；实现分支基于该main。
- 契约/D0055/MODEL/BUILD分别承载规则、理由、覆盖、入口；复用旧工作区，无新trace。
- 范围外：三模式协调/调度、通用消费者抽象、跨层事务/共享所有权、mHC/attn_norm/FFN/MoE、完整层/模型及连续hidden前向；持久化/换出/重放、prefill/batch/多序列、任意ratio/shape、生产加载器/新pack、GPU/多卡及性能优化。无minor里程碑，不把上述方向自动转成后续承诺。

### 最终证据

- **参照（已审）**，ENV-A：23/23方法单稳定窗、无skip，356.334秒，830源码稳定；原始流/0600环境/双份源码归 `scratch/p0063-reference/window-xo63dwpy/`（report与哈希见封存）。同根注册/CLI负控、审计归封存（CLI流0644、无独立环境/源码窗，仅零数值门禁）；`final-evidence-seal.json` 的1812份字节继承、不复跑。
- **生产scalar（已审）**，ENV-A：三配置12类原生/27方法有效对照、四TU变体与六直接回归归 `scratch/p0063-production/production-evidence-index.json`（逐窗身份见封存）。首告警、测试侧advance越尾及短选择tail失败/定向补证保留，详见MODEL；原177产物归 `inherited-original-binaries/`，仅exec/contract重建12产物。11窗839源码及继承经 `independent-production-audit.json` 核验（身份见封存），同根 `final-evidence-seal.json` 封存，不称开发最终源码全套单窗。
- **checkpoint开发（已审）**，ENV-A：根 `scratch/p0063-checkpoint/`，构建归 `development/build-01-{window,detail}`（69.852秒、843源码稳定、153产物）。清单不存在头文件令首29方法13过/16未过；只删该项后补16过，再发现权限测试关闭raw记录器导致后八方法缺原始流，按 `raw-evidence-gap.json` 只修恢复逻辑并补八项及修改方法9/9。三窗54次执行形成13+7+9=29有效，原始失败/取证缺口不回写；索引 `checkpoint-final-evidence-index.json`（SHA-256 `582ed61f8d65e869dfa863861c5945dec6ede9cedd74715d67bb9a310d0e59b9`），终审 `independent-checkpoint-final-audit.json`（通过且无阻塞）及 `final-evidence-seal.json`。以上开发均dirty=true/formal_clean=false；起止快照非持续监控，后置知识不重标tested bytes。
- **固定393b504干净证据**，ENV-A：同根 `formal/` 的 `candidate.json` 定位源码外detached worktree（共享Git对象库，非独立clone），36相关源继承封存、0差异。`build-checkpoint-01`、`synthetic-clean-01` 三配置构建/注册/flags及单窗29/29通过；增量 `build-clean-01` 无告警，只新增30测试产物，旧153未变；`native-clean-01` 三配置18结果、`parity-clean-01` 一次27/27共享对照全部通过，无skip，不复跑已审独立参照或四变体。
- `real-clean-01` 新进程完整形状五步三普通入口通过，9500.922秒；三份wo_a各一次转换/完整核验，一份新编排参照供三执行器共享，计338,865项比较，六子进程rc0且stderr空。formal_clean=true、dirty=false、843源码/183产物/预载与脚本稳定；strictASAN只标记子进程。原始流/私密环境/副本归各 `*-window/detail/artifacts`；临时converted字节删除仅留核验/hash，覆盖/限制归MODEL。索引 `formal/formal-evidence-index.json`（SHA-256 `b7a49f921ed5f7b3f09c6873172e2bc475f9082e7d2086cc204c10b4657c95aa`），正式审计更正版 `formal/independent-formal-audit-corrected.json` 通过且无阻塞（SHA-256 `dc07aa6f249ae5550caf24d50cd1d4385568f4b06d513f9ef32120fa490a1c5a`）；原审计输入hash抄录漏字保留，仅按实际raw/report更正并记录来源，不重算数值。知识复核见 `formal/knowledge-review-record.json`，无阻塞；正式封存为 `formal/final-formal-evidence-seal.json`。证据及披露限制已获最终人工审议。

### 评审处置

- 2026-11-04：用户同意范围/D0011并审议通过规划/契约/D0055；P转active、D转accepted，从结项main建分支。参照构造mock/位置负控运行前修正，23方法及独立审计获审后进入scalar；生产静态/测试辅助修正、增量证据及知识审计获审，进入checkpoint。
- 2026-11-04：checkpoint清单错误及raw恢复缺陷经最小修复/定向补证与独立审计后获用户审议；用户要求继续合入，授权固定候选提交和必要正式验证，满足条件后本地no-ff合入，不push/tag。393b504正式证据到位后，用户最终审议通过真实证据、限制及知识充分性，明确要求合入和结束生命周期；不把辅助错误当生产数学失败或摘要当完整证据。

### 提交

- `393b504`：受测实现/集成候选；`582b14c`：正式证据登记，627代码blob一致继承。本地 `Merge P0063` 以no-ff合入，同提交完成P/STATUS结项与VERSION 0.1.62→0.1.63；未push/tag。

## 收尾

- 验收或停止依据：393b504干净18原生/27共享/29合成与formal_clean五步真实338,865项通过，独立审计更正版及知识复核无阻塞；用户最终审议通过并授权合入结项。627代码blob按身份继承，不复跑已过验证。
- 知识处置：updated；长期状态/提交契约归 [RATIO1_REUSE_ATTENTION_RUNTIME](../docs/RATIO1_REUSE_ATTENTION_RUNTIME.md)，覆盖/限制归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)，理由归 [D0055](decisions/d0055-ratio1-reuse-attention-runtime-state.md)，证据归上述封存。
- 剩余义务：无；followups=[]。范围外方向不构成本项剩余义务，原失败、取证缺口及修订来源保留；未push/tag。
