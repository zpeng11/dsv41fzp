---
id: P0062
title: 建立单序列 ratio-1 Reindex 主注意力跨步状态、统一提交与 layer.20→layer.24 真实连续步进闭环
status: completed
created: 2026-11-03
updated: 2026-11-04
knowledge: updated
docs: [docs/REINDEX_ATTENTION_RUNTIME.md, docs/REINDEX_ATTENTION.md, docs/RATIO1_ATTENTION_RUNTIME.md, docs/REINDEX_INDEXER.md, docs/CANDIDATE_INDEXER.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0051, D0053, D0054]
followups: []
---

## 意图

接续已结项的 P0061，将 ratio-1 Reindex 从调用方逐步准备本层 SWA 快照，推进为入口自己维护本层窗口与进度、统一交付正式结果的最小跨步闭环。同一 P 交付独立 Python 编排参照、C++ scalar 与 layer.20 Full runtime→layer.24 Reindex runtime 真实连续步进验证；新增价值是本层状态推进、单步失败不提交及正式 runtime 交接，不是新增检索算法或完整模型前向。

## 验收

- [x] **前置与契约审议**：P0061 已最终验收、合入 main 并结项，无遗留移交；本草案及 [REINDEX_ATTENTION_RUNTIME §1～§5](../docs/REINDEX_ATTENTION_RUNTIME.md) / [D0054](decisions/d0054-reindex-attention-runtime-state.md) 已获用户审议通过，D 已 accepted；从结项后的 main 建立本项短命分支进入独立参照，后续阶段保留人工关口。旧 oracle、公开语义、格式、消费域与认证预算不变。
- [x] **最小本层状态与只读借用**：验证契约 §1～§2 的状态不变量、当步可见关系、只读借用与本层窗口来源，证明入口不推进源状态、不复制共享历史、不引入跨调用事务或通用状态类型。Python 参照及两窗有效证据、生产侧新增验证与已披露继承限制均已获用户审议。
- [x] **独立参照与边界检出**：契约 §3 的普通/trace 共核心参照、独立组合期望及31方法两窗有效证据已获用户审议，进入生产 scalar 阶段；首步/连续推进、窗口边界、选择上限及池读域等实际覆盖、数值错误检出与限制只归 MODEL §4，原失败及定点修补保留。
- [x] **生产 scalar 与单步统一提交**：契约 §4 的完整模型公共入口、最小同核心观测及上级参照对照已交付；三配置12原生有效覆盖、28方法共享对照、三变体及六直接回归与已披露跨窗/产物限制已获用户审议。联合预检、存储/资源/MXCSR及晚失败/认证/重试实际覆盖只归 MODEL §4；进入真实集成及干净正式阶段，旧 oracle 与数值核心不重验。
- [x] **layer.20→layer.24 真实 runtime 交接**：按契约 §5 从双方规范空状态实际连续步进，核对完整有效状态、双方正式产物、交接身份与必要接缝，工具不代做状态更新；两条人工输入不称连续 hidden 或真实模型激活。缺材料、绑定/协议/执行器或身份故障非零退出、不 skip。
- [x] **增量与正式证据**：继承已审且未受影响的前置证据，只执行新增及实际修改影响的直接回归，不重跑旧全量、旧长验证或同阶段已封存证明。长历史、淘汰、选择饱和及池裁剪主要由合成证据承担；合成与静态审阅稳定后集中真实组合，一次新编排参照供普通/trace 及多执行器复用。源码外独立干净检出完成 ENV-A Debug/Release/core ASan+UBSan 新增增量与完整形状正式真实对照，无 skip、告警或非预期 sanitizer 报告，formal_clean、dirty=false、运行窗口身份稳定；不作性能论断。
- [x] **治理、知识与人工收尾**：草案、契约/决策、参照、生产、真实权重及最终证据/知识充分性保留人工关口。计算/量化提交携带有效 Oracle，合入前严格仓库检查与修改页引用核对通过；按 D0011 单源归档。最终获准后 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS、knowledge 与 followups；不以测试通过代替人工验收。

## 记录

### 范围与依据

- 直接前置为 [P0061](p0061-ratio1-attention-runtime-closure.md)，已在 `b028e57` 合入/结项，无移交；既有 Reindex 主体及真实绑定来自 [P0059](p0059-reindex-attention-closure.md)。本项是新批准的相邻能力，不重开前项验收；旧数值、消费域、模型规格与 ENV-A 经新契约路由。
- 新增状态/提交唯一归 [REINDEX_ATTENTION_RUNTIME](../docs/REINDEX_ATTENTION_RUNTIME.md)，取舍归 [D0054](decisions/d0054-reindex-attention-runtime-state.md)，两者已获审；实现从 `b028e57` 的 main 建立 `p0062-reindex-attention-runtime-closure`。按 [D0039](decisions/d0039-two-layer-forward-composition.md) 保持能力入口，固定两层仅作测试切片。
- 范围外：Reuse runtime、三模式协调器/层号调度及通用消费者状态抽象，mHC/attn_norm、FFN/MoE、完整 Block/模型与跨层 hidden 连续前向，session、通用历史容器/共享所有权/调度、持久化/换出/截断/回滚/重放，CED/prefill/batch/多序列/任意 ratio 或 shape，生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。P0005、只读镜像与冻结工件不变，不声明 minor 里程碑；上述方向不自动成为本项欠账或后续承诺。
- 按 [D0011](decisions/d0011-doc-single-source.md)，旧算法及张量清单留原位，新契约只写状态/借用/提交差异，D 只写理由，P 保留验收方法和证据；实际覆盖/限制只归 MODEL §4，复现入口只归 BUILD §7，交付后登记。

### 最终证据

- **独立参照交付（已审）**，ENV-A：新增普通/trace 共核心、最小本层状态与既有正式结果、独立组件期望及31方法有效覆盖，跨两稳定窗34次方法执行。首窗28过/3敏感性断言失败，仅增强三个失败方法的材料并补同材料正确基线，次窗3/3通过；核心、独立期望与助手不变，已过方法/共用测试代码按 AST 身份继承，不称最终源码全套单窗通过。执行前静态发现的辅助接线及晚失败/窗口变体证据缺口已修复，独立定点复核无剩余阻塞；原运行失败保留。
- 原始命令、0600私密环境、stdout/stderr与每窗809份源码起止副本归 `scratch/p0062-reference/window-8bne7hl3`、`window-25vf3v56`。独立于数值执行的身份/结果核验 `reference-effective-delivery.json` SHA-256 `b430aff39883ea05767de2f57650fa3860c9d2d9ae3d87d7e612313b9cf5bac5` 核31方法覆盖、共用助手/旧 oracle未改与逐份源副本；实际覆盖/限制只归 MODEL §4，复现入口只归 BUILD §7。本阶段 dirty=true、formal_clean=false，无 C++、真实权重或性能证据。
- 仅 configure/list 的四配置注册核对通过，原始命令/流和工具版本归 `scratch/p0062-reference/registration-g1f3txk5/`：Debug/Release 各注册一次同脚本及精确环境，两个 sanitizer scope 不注册。首轮 `registration-q2wdkxkg` 因 python3 与解析后 python3.12 的字面路径比较而辅助断言失败，改为实体路径核对后通过；原失败脚本版本未封存，原因与原报告相符但不称可独立复原，不重标原报告，不 build 或执行旧测试。
- 独立非数值审计 `scratch/p0062-reference/independent-reference-audit.json` SHA-256 `af969a89df6867812fb5bbafb5f9131006d0b491e4e7358b02a37ab190f573a0` 通过，无剩余阻塞；核两窗原始流/报告、四份各809文件快照、31方法继承、46旧 oracle 未改、注册及环境0600，不复算数值。身份仅为未忽略源码的起止快照，不称持续监控；dirty/formal_clean 标记另由留存 git 身份佐证。严格仓库检查 E=0/W=0/I=0、修改页531处本地引用及278锚点核对通过，最终文件指纹归同目录 `final-evidence-seal.json`，不回写受测报告。

- **生产 scalar 交付（已审）**，ENV-A：公共入口/最小qr观测及旧Reindex必要私有预检/求值接缝完成。三配置构建/flags/七入口注册通过且无告警；新增12原生结果有效覆盖、28方法共享上级对照单窗全过、三类真实TU变体均正常完成并检出目标载荷、旧Reindex公共消费/合同六项直接回归通过。已审参照封存仅核字节继承，不重跑；实际覆盖/限制只归 MODEL，运行入口只归 BUILD。
- 原始命令、0600私密环境、流及每窗820份源码/174份生产物起止身份归 `scratch/p0062-production/`。首Debug consumer因新增zero smoke误调辅助函数编译失败，定点修复后通过；两个旧CTest摘要措辞解析导致外层失败，内层Debug新/旧consumer各rc0且身份稳定，继承而不重跑。Debug/Release新合同在非零分数探针失败，仅补正查询/权重材料并增加精确stage续跑，保留已过前段，仅补失败及未到达后段；ASan首次完整合同通过。末轮仅收紧空stage拒绝，三配置只重建合同并补12个CLI拒绝，不重算数值，不称最终源码全套单窗通过。
- 非数值有效交付汇总 `production-effective-delivery.json` SHA-256 `2de502ec1e151e527deafb8505c28093c01404c6b8baba3e22d5d9e1bf438780` 归同目录，原始失败不回写；三配置重建仅合同object/exe变化，旧六份合同产物仅留哈希而非字节，已过共享对照/变体/直接回归的执行器与库按原身份继承。审阅及定点复核无剩余生产核心阻塞；最终CLI仅测试调度差异。当前dirty=true、formal_clean=false，无真实权重/干净正式证据或性能论断。
- 独立非数值审计 `independent-production-audit.json` SHA-256 `f12e67c2f59930985ce360cbd1890c786eca8f082cdef5e8eb02367f528f0db1` 通过，核16窗报告、源码/产物起止身份、有效覆盖/继承及严格sanitizer记录，不复算数值；参考封存3321份scratch文件未改，旧封存docs/plan后置变更不追认为不变。28方法raw含预期协议/fake负控，ASan24条严格记录无诊断，不称全部子进程成功；私密环境均0600，普通summary0644、六临时二进制0755，不泛称所有raw私密。最终严格仓库门禁 E=0/W=0/I=0，534本地引用/280锚点通过；本阶段最终指纹归 `final-evidence-seal.json`，起止快照不是持续监控。

- **固定候选干净生产增量**：`50c7f45` 源码外detached worktree（共享Git对象库，非clone）完成ENV-A三配置12新增原生、六必要直接回归和一次28方法共享上级对照，全部通过，无skip/告警/非预期sanitizer。首窗仅额外版本头检查在Debug构建后失败、零测试；去掉无关运行器假设后新窗继承Debug58产物及注册/flags身份，继续Release/ASan构建与全部尚未执行测试。原报告与27关键工件未回写。证据归 `scratch/p0062-clean-50c7f45/50c7f45-20261103150748-f7bd7c/window-02/`，report SHA-256 `4177395530afd7eae20fc1a300eb9818c8e2bc7e32f03f5465e6f39c8203eb03`；820源码/HEAD/clean与174测试产物起止稳定，环境0600，dirty=false、formal_clean=false，未执行真实权重。独立非数值审计归父级 `independent-clean-production-audit.json` SHA-256 `01e31a25b14ac8d87805f85be973b34f5a6ab0c7296a36eb8e434be86ccefcf5`；报告“未执行Python reference”只限未重跑封存独立参照套件，28方法仍正常求上级ref。
- **checkpoint合成交付**：新增双runtime工具/执行器、独立consumer窗口期望及28方法有效覆盖，ENV-A三配置checkpoint构建/flags/精确注册通过。三稳定窗共58方法执行：首28中8过，类型误列函数身份导致大部分未过；仅新工具清单修复后补20，10过，其余profile计数器缺键/单exe环境错误；只修测试辅助后末窗补10全过。C++执行器与生产/参照核心三窗不变，原失败保留，已过方法按身份继承，不称最终源码全套单窗通过。原始流/源码/产物起止窗归 `scratch/p0062-checkpoint/development/`，每窗824源码与150原生产物（含三执行器）稳定；有效汇总 `effective-delivery.json` SHA-256 `817b44a4a1fc9c4857b5109f88158761ef307d995ca568fbd32e2a1dd5f4f7fe`，独立非数值审计 `independent-synthetic-audit.json` SHA-256 `72c8ddf580847e3d92205b15317d2951d107d4155797be8ecd4a7e8acf7f69ef` 通过，最终定点静态复核无剩余阻塞。当前dirty=true、formal_clean=false，无真实权重证据；下一步固定新候选完成干净新增checkpoint合成与正式真实六模式，生产增量按199份src/include/ref blob继承。

- **固定候选干净 checkpoint 及正式真实交付（待最终人工审议）**：受测 `2208820` 在源码外 detached linked worktree 完成 ENV-A 三配置新增checkpoint构建、flags与精确注册，无告警；28方法在最终源码干净单窗28/28通过、无skip。50c7f45生产证据按199份src/include/ref及十份相关生产/直接测试共209个blob一致继承，不重跑独立参照、变体或无关旧证明。源码824份/HEAD/clean起止稳定，测试期150原生产物稳定；构建0→150为正常生成，不称构建期恒定。
- 同受测提交完整形状正式真实五步六模式通过：一次新双runtime参照从规范空状态连续推进，双方wo_a各一次转换/完整独立核验；普通每模式77,085项、trace89,885项，共500,910项字段比较（含六个逐步标量元数据）。两转换加六执行共8子进程rc0、stderr空；工具及外层window均pass，原工具记录formal_clean=true、dirty=false，源码/产物/预载及包装脚本起止身份稳定。独立审计随后检出CLI未显式注入严格ASAN/UBSAN选项，仅定向预载；不把数值通过当作严格正式验收，不回写原报告。人工输入、短历史/全选及转换载荷保留边界只归MODEL，不作性能论断，不重标历史失败。
- 原始命令/报告/流/私密环境、源码副本及身份归 `scratch/p0062-formal-2208820/`；`synthetic-01-window/report.json` SHA-256 `10cf82fcf1efc2bc9d3ca9e3e9b47ec6fb2326da49415aab0e69de3638746eb0`，`real-01-report.json` SHA-256 `f3226efac44c2678f6acb70dcfe0152f57393129348dc77c74a9f6f5c838ecc4`，外层 `real-01-window/report.json` SHA-256 `4047636be0d2a9ee3a958b1f84cc32c55d38f9a2105755998814c885d81bf644`。独立构建/继承审计 `independent-build-01-audit.json` SHA-256 `c5f2976a4b676a67ab620ca48d2b5e72d4c202d1754f94dc5c448dd28fd3a6f1`、干净合成审计 `independent-synthetic-01-audit.json` SHA-256 `0e97b6ad8eea53eccc8dfe35a3e97662591486987da0ad038142c932fa915f74` 均通过且保留限制，不复算数值。通用flags检查器未列新目标，本轮专项检查和独立实际编译命令核对补足本次证据，不修改候选；linked worktree共享Git对象库、非独立clone，起止快照不是持续监控。正式真实独立审计 `independent-real-01-audit.json` SHA-256 `6d789fd7b0a3724a2886f0ebb848b78f5757e9e82ed30f43fd4a0d8f960bdc6b` 核500,910项账目/原始响应、36绑定、17内层边界及8子进程等通过，但以BLOCK-01阻塞严格正式接受：CLI缺严格ASAN/UBSAN选项。仅修工具子环境并新增CLI定点回归，后续按身份继承原参照/其余模式，只补严格ASan普通/trace；已删除转换载荷须重建、完整核验且匹配原哈希，不复算慢参照或重跑整轮。原审计与数值通过记录均保留，最终人工验收尚未成立。

- **BLOCK-01修正增量**：仅新工具child_environment为标记ASan子进程无条件赋严格ASAN/UBSAN选项并覆盖弱自定义值，不改生产/参照/执行器。新增两方法分别以profile拦截真实main→run分派及run→首执行边界，核无executor_env默认、非标记隔离、弱值覆盖与父环境不变；在子进程运行前停止、oracle/双方runtime零调用，不冒称完整CLI数值执行。连同实际受影响的旧scoped方法，三真实执行器开发稳定窗3/3、无skip通过，归同证据根 `block01-targeted-dev-window/` 及对应artifacts；原28方法体未改，新增方法开发placeholder诊断不作为正式证据。独立定点静态评审无剩余环境修正阻塞，严格真实ASan补证尚待完成。

- **BLOCK-01干净定向补证**：固定修正候选 `6132b71`，新工具除child_environment外150个AST项与2208820一致，199份生产blob一致，原28方法体未改。源码外干净检出的新增两方法及旧scoped共3/3、无skip，`scratch/p0062-strict-6132b71/targeted-01-window/report.json` SHA-256 `8e44e6d33df50c6d0ff0acb025657b5f4fa2d6330a749190191af6a2b3c96cea`；不是30方法全套复跑。
- 在同候选新干净稳定窗只补两严格ASan模式：原二进制/输入/36绑定及已存oracle身份继承，普通77,085项、trace89,885项，响应逐字节同原三配置对应模式。原转换载荷已删，重建两份各一次并完整独立核验、匹配原SHA；本窗共四执行器子进程rc0、stderr空，严格选项仅ASan，父Python不预载。源码824份/150原生产物、权重/输入/转换/预载及脚本起止稳定；转换载荷现保留供审计。不重算attention编排参照或重跑Debug/Release的attention普通/trace模式，转换反量化仍实际求值，不称零数值。恢复脚本静态三项门禁缺口在启动前修复；首两窗因snapshot symlink路径表示及header哈希区间少前缀而在binding阶段零执行器失败，原失败与各版脚本保留；第三窗通过，不回写原2208820报告或BLOCK-01审计。
- 补证归 `scratch/p0062-strict-6132b71/strict-asan-recovery-03/`，`report.json` SHA-256 `a8c4f28dcdcc3a8290827e591baa95732b2906dc39497fba37e2b6d14f1f2bef`；外层 `recovery-strict-asan-window-03/report.json` SHA-256 `43b36b634bb371dce42bd04a741fe383176ce498dd1d78b86a7d257905c7ed19`。新窗声明new_formal_clean_window=true、aggregate_supplementation，不伪称新工具完整六模式formal run。独立非数值补证审计 `independent-strict-asan-audit.json`（同strict证据根）SHA-256 `20e736fdce818a303a63b770e78efcf16b2e60dd6aced2837ff16d61eae02a65` 通过，核3方法、42份新原始工件、保留转换字节/原哈希、实际严格子环境、原报告未改及继承身份，判定aggregate证据足以解除BLOCK-01，原blocked审计不改写。最终知识定点评审无剩余阻塞，结论归同strict证据根 `final-review-record.json`；最终修改页引用及严格仓库检查通过，原工件和知识指纹归同目录 `final-evidence-seal.json`，不回写受测报告。人工验收/合入关口未越过。

### 评审处置

- 2026-11-03：用户同意本项范围并要求起草 P，登记 draft，草案待审。
- 2026-11-03：用户审议通过 P 草案，要求按既定文档减负原则推进 D；转 active，形成单页差异契约及 D0054 提案，进入契约/决策审议关口。
- 2026-11-03：用户审议通过 REINDEX_ATTENTION_RUNTIME / D0054 并要求继续实现；D 转 accepted，建立本项分支进入独立 Python 编排参照与新增验证，生产、真实及最终人工关口保留。
- 2026-11-03：参照、31方法两窗有效证据与覆盖/入口登记交付待审；三项原始失败及仅失败方法材料修补保留，等待参照阶段人工审议。
- 2026-11-03：用户审议通过参照交付、两窗继承及已披露限制并要求继续实现；进入 C++ scalar、公共消费与新增生产验证，继承封存参照，后续真实/正式及最终人工关口保留。
- 2026-11-03：生产scalar、三配置新增原生/共享上级对照、三类源码变体及必要直接回归交付待审；原始编译/辅助/探针失败、定向补证及跨窗继承限制保留。
- 2026-11-03：用户审议同意生产交付并要求继续推进合入及生命周期完结；登记本阶段及已披露限制获审，授权固化受测候选并补齐原约定的checkpoint真实runtime交接及干净正式证据。原验收不缩减，不提前合并/递增VERSION；最终证据与知识充分性保留人工审议关口。
- 2026-11-04：固定50c7f45的干净生产增量及新增checkpoint三窗有效合成交付，进入新候选干净checkpoint及正式真实阶段；继承已审参照/生产/变体，不提前登记真实或最终验收成立。

- 2026-11-04：干净28方法、真实六模式及BLOCK-01修正/干净3方法/严格两模式补证完成；独立构建、合成及补证审计通过，原真实blocked记录保留。技术验收项据证据勾选，最终证据与知识充分性送人工审议；P仍active、knowledge仍pending，不把独立审计当成人工批准，不合入/递增版本。

- 2026-11-04：用户最终审议同意并要求继续，正式认可最终证据、聚合严格补证、覆盖限制与知识充分性，授权本地合入及生命周期完结。合入前严格仓库检查E=0/W=0/I=0，12,316份封存指纹全部一致；不重跑已审数值。按授权在同一--no-ff合并提交中同步P/STATUS completed、knowledge updated、followups=[]及VERSION 0.1.61→0.1.62，不push/tag。合并结果与后置簿记身份另归 `scratch/p0062-strict-6132b71/merge-result.json`，不改写原受测封存。

### 提交

- `50c7f45` — `P0062 attn: 固化已审 Reindex 跨步参照与生产 scalar 候选`；携带新增scalar上级对照Oracle，固定已审实现及阶段审批，干净生产增量明确以此为受测候选。
- `2208820` — `P0062 attn: 建立 Full 到 Reindex 运行时 checkpoint 连续步进入口`；新增双runtime工具链/独立consumer合成及最小知识入口，携带新增checkpoint Oracle；干净28方法与原五步真实六模式明确以此为受测候选，严格选项缺口与补证不追认其原报告。
- `6132b71` — `P0062 tools: 为标记执行器默认注入严格 sanitizer 子环境`；仅工具环境/新增CLI定点回归及必要知识记录，生产/参照/执行器未改；干净三方法与严格ASan两模式补证明确以此为修正受测候选。

- `8a7a9cd` — 最终真实证据、严格补证与知识登记；不改写受测源码、原报告或历史失败。
- 本地合并提交subject以 `Merge P0062` 开头，按最终人工授权同步completed/STATUS、knowledge updated、followups=[]及VERSION 0.1.61→0.1.62；不push/tag。

## 收尾

- 验收或停止依据：completed；用户已最终审议通过约定交付、聚合证据、覆盖限制与知识充分性并要求继续。生产增量按身份继承，受测2208820干净28方法/真实五步六模式及6132b71干净3方法/严格ASan两模式补证到位，独立审计与知识评审无剩余阻塞，严格仓库门禁及修改页引用核对通过。本地--no-ff合并提交同步P/STATUS结项及patch递增，原BLOCK-01与恢复失败不回写，不以测试代替人工授权。
- 知识处置：updated；新增状态/借用/统一提交/真实绑定唯一归 [REINDEX_ATTENTION_RUNTIME](../docs/REINDEX_ATTENTION_RUNTIME.md)，取舍归 [D0054](decisions/d0054-reindex-attention-runtime-state.md)，实际覆盖与限制归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，复现与隔离入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)。最终知识充分性已获用户认可，旧算术不重复归档，原始证据与继承边界保留。
- 剩余义务：无；followups=[]，约定交付、正式门禁、知识归档与本地合入结项均完成，无需新增接收P。通用flags清单限制及范围外Reuse runtime、完整层/模型或GPU等方向不自动成为本项新增承诺。
