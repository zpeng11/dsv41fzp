---
id: P0061
title: 建立单序列 ratio-1 Full 主注意力跨步状态、统一提交与正式选择及候选池发布闭环
status: completed
created: 2026-11-03
updated: 2026-11-03
knowledge: updated
docs: [docs/RATIO1_ATTENTION_RUNTIME.md, docs/RATIO1_KV.md, docs/RATIO1_ATTENTION.md, docs/CANDIDATE_INDEXER.md, docs/REINDEX_ATTENTION.md, docs/RATIO1_REUSE_ATTENTION.md, docs/COMPRESSED_ATTENTION_RUNTIME.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0045, D0049, D0050, D0051, D0052, D0053]
followups: []
---

## 意图

接续已结项的 P0060，将 ratio-1 Full 由调用方逐步准备历史快照，推进为生产入口自己生成当步双路行、维护本层 SWA 窗口并统一交付状态、注意力结果及正式选择/候选池的最小闭环。同一 P 交付独立 Python 编排参照、C++ scalar 与 layer.20 真实权重连续步进验证；新增价值是跨步状态和单步失败不提交，不是新增注意力算法、固定层包装或三模式统一运行时。

## 验收

- [x] **前置与契约审议**：P0060 已最终验收、合入 main 并结项，无遗留移交；草案及 [RATIO1_ATTENTION_RUNTIME §1～§5](../docs/RATIO1_ATTENTION_RUNTIME.md) / [D0053](decisions/d0053-ratio1-attention-runtime-state.md) 已获用户审议，D 已 accepted；从结项后的 main 建立本项分支进入独立参照与新增验证，后续阶段保留人工关口。
- [x] **显式状态与同次步进**：契约 §1～§3 的普通/trace 共核心参照、独立组件期望及30方法三窗有效证据已获用户审议，进入 C++ scalar 阶段；实际覆盖与错误规则/描述符/注入及环境限制只归 MODEL §4，旧 oracle 不改。
- [x] **正式发布与既有接缝**：按契约 §1、§4 验证状态与正式结果共同交付、发布位置和借用期。以定点合成/公共接口覆盖既有 Reindex 池消费及 Reuse 正式选择适配，不新增下游状态入口或另铺三层真实链。
- [x] **边界与错误检出**：覆盖首步、双路同槽同序、连续追加、窗口未满/首次淘汰/跨界及超过 top-k 后的选择与消费。长历史优先用私有小尺寸共核心及合成材料。漏接当前行、错槽/旧前缀、错用旧选择或池、窗口不滚动等适用错误，须在同材料正确基线下完成错误求值并改变 hidden、后续窗口/行载荷或正式选择/池；仅改进度元数据、拒绝、崩溃或执行器故障不算数值检出。
- [x] **生产 scalar 与单步提交**：契约 §4 的完整模型公共入口、同核心观测及上级参照对照交付；验证联合预检、存储/尾部、资源与完整 MXCSR。覆盖上游成功而新索引行重建、主注意力或晚阶段失败/认证耗尽时的完整状态和正式输出保护，以及修正后同状态同输入重试；只提取必要私有接缝，补实际受影响直接回归。
- [x] **layer.20 新入口真实贯通**：按契约 §5 从规范空状态经新参照/生产入口实际连续步进，核对完整有效状态、正式结果、必要接缝与材料身份；测试工具不代做状态更新。缺材料、绑定/协议/执行器及身份故障非零退出、不 skip。
- [x] **增量与正式证据**：继承已审前置证据，不重跑旧全量、旧长验证或已封存同阶段证明，仅执行新增及实际修改影响的直接回归。合成与静态审阅稳定后集中真实组合，同输入的一次新编排参照供普通/trace 与多执行器复用；真实链只做 layer.20。源码外独立干净检出完成 ENV-A Debug/Release/core ASan+UBSan 新增增量与正式真实六模式对照，无 skip、告警或非预期 sanitizer 报告，formal_clean、dirty=false、运行窗口身份稳定；不作性能论断。
- [x] **治理、知识与人工收尾**：草案、契约/决策、参照、生产、真实权重及最终证据/知识充分性保留人工关口。实现从结项后的 main 建立本项短命分支，计算/量化提交携带有效 Oracle；合入前严格仓库检查与修改页引用核对通过。按 D0011 单源归档，最终获准后 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS、knowledge 与 followups；不以测试通过代替人工验收。

## 记录

### 范围与依据

- 直接前置为 [P0060](p0060-ratio1-reuse-attention-closure.md)，已在 `c7ff8db` 合入/结项，无移交。生产数值依赖 [P0057](p0057-ratio1-kv-closure.md)、[P0058](p0058-ratio1-attention-closure.md)；[P0059](p0059-reindex-attention-closure.md)/P0060 供既有下游接缝。[P0053](p0053-compressed-attention-runtime-closure.md)/[P0054](p0054-reuse-compressed-attention-closure.md) 仅供状态/发布设计借鉴，旧算法不重复验收。
- 新增状态/步进、参照、生产存储与真实绑定唯一归 [RATIO1_ATTENTION_RUNTIME](../docs/RATIO1_ATTENTION_RUNTIME.md)，取舍归 [D0053](decisions/d0053-ratio1-attention-runtime-state.md)，契约/决策已获审；旧组件、官方来源、模型常量及 ENV-A 经契约路由。按 [D0039](decisions/d0039-two-layer-forward-composition.md) 保持非逐层包装路线，固定 layer.20 只作测试侧绑定。
- 范围外：Reindex/Reuse 跨步状态及三模式统一协调器，mHC/attn_norm 计算、FFN/MoE、完整 Block/模型及跨层 hidden 连续前向，session、通用历史容器/共享所有权/调度、持久化/换出/截断/回滚/重放，CED/prefill/batch/多序列/任意 ratio 或 shape，生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。P0005、只读镜像和冻结工件不变，不声明 minor 里程碑。
- 按 [D0011](decisions/d0011-doc-single-source.md)，旧算术及消费者正文保留原位，新契约只写状态/提交差异，D 只留理由；MODEL §4 / BUILD §7 在实际交付后登记覆盖/入口，STATUS 只记状态，P 只留范围、验收与证据指针。

### 最终证据

- **独立参照交付（已审）**，ENV-A：普通/trace 共核心、六字段显式状态及既有正式结果/池交付，独立组件期望与30方法有效覆盖跨三稳定窗33次执行。首窗29方法26过、2区分断言失败、1方法因辅助类型转换有2个子例错误；仅修测试辅助与敏感材料，次窗定向3方法全部通过，第三窗只新增强材料正确基线1方法通过。核心及独立期望三窗不变，原始失败保留；已过项按源码/助手身份继承，不称最终源码全套单窗通过。
- 命令、完整环境、原始退出/stdout/stderr、同期源码副本与起止身份归 `scratch/p0061-reference/window-01`～`window-03`。两窗原交付包保留，新有效入口 `reference-effective-delivery.json` SHA-256 `fdd1273589e53022a1891cc0d7d6a165831a6cebc2eba8771498f4f084be9225`；实际数值/受控接缝及环境限制只归 MODEL §4，复现只归 BUILD §7。本阶段 dirty=true、formal_clean=false，无 C++、真实权重或性能证据。
- 配置/注册归同目录 `registration-builds-01/report.json` 及 `registration-window-01/report.json`：Debug/Release 同一新增 Python 命令和精确环境各注册一次，quant/core sanitizer scope 不注册；仅 configure/list，不 build 或执行旧测试。独立核心/测试静态审阅无剩余阻塞；非数值审计 `independent-reference-audit.json` SHA-256 `ba6cdef7e6adc39849f3a15b6c8c1cbd941efff94b90a25e6bd6415925906997` 的14项检查通过，核三窗方法/助手继承及789份源起止快照，不复算数值。`static-review-record.json` 保留非阻塞环境盲点；严格仓库检查 E=0/W=0/I=0、修改页链接静态核对通过。最终文档/原始工件身份归 `evidence-seal.json`，不回写原交付包。

- **生产 scalar 交付（已审）**，ENV-A：公共完整模型入口、最小 qr 观测及旧 KV/Full 必要私有接缝交付；三配置12原生有效结果跨13次执行，19方法共享上级对照跨21次执行。首Debug合同发现内部/外部暂存exact-alias未拒绝，仅新runtime补严格拒绝，旧core不改；首共享17过/1错误/1失败，修执行器快照与trace字段断言后只补2方法。原构建测试常量错误/未用变量告警及所有原失败保留，后增量无告警，已过结果继承原身份。
- 原始命令/环境/流及799份源码起止副本归 `scratch/p0061-production/`，`production-delivery.json` SHA-256 `9124e2d816b1b6d95fafb4de8222fe563c88f3acc86a01c0d8a2003f801718bf`。三类实际TU变体仅编译临时副本；前两类首窗有效，packed-only旧行未检出，仅补packed/scale共同旧行、复用已核请求/正确raw后hidden改变，不重求参照。原tuple/list多报字段另以strict JSON同类型核正，不回写原包；最终脚本等价定义不冒称全套复跑。覆盖/限制只归MODEL，入口只归BUILD。
- 已审参照3979份封存工件仅核字节继承；最小提取影响的旧KV/Full公共消费/合同三配置12项内层通过，该窗外层因文档/未调用辅助改变而rc2；301份C++依赖稳定只作限定，不称全树稳定。静态审阅无剩余阻塞；独立非数值审计 `independent-production-audit-01.json` SHA-256 `aaf92c9a720473b28c530f213c9f0b8a6ea566e5a557db3fc53ae611c179b5f5` 通过并保留限制，末窗补审 `independent-production-audit-appendix-01.json` SHA-256 `9cf45ce33bb6e0640f085363ba6b53bce611286ba6c457e4273a566d9c0e4ac5` 核ASan直接回归、内外退出及限定身份。本阶段dirty=true、formal_clean=false，无真实权重、提交/合入或版本变更。

- **受测候选的独立干净生产增量**：固定 `58b56f9`，在源码外 detached worktree（共享 Git 对象库，非独立 clone）完成 ENV-A Debug/Release/core ASan+UBSan 三配置构建、有效注册及 flags 核对，12个新增原生结果、12个旧 KV/Full 公共消费/合同直接回归结果和一次19方法共享上级对照全部通过，无构建告警或非预期 sanitizer 报告。799份源码起止及 HEAD 稳定，测试阶段183份原生产物身份稳定，dirty=false；构建期生成物变化不称恒定。继承已审参照/变体，不重跑旧证明；未执行真实权重，不称完整正式验收，formal_clean=false。
- 原始命令、私密环境、流、源码副本和逐步身份归 `scratch/p0061-clean-58b56f9/window-02/`。首次包装在写 start.json 前因 Path.open 的 opener 参数错误退出，构建/测试均未启动；修 writer 并验证独占0600后使用新目录。第二窗所有实际命令rc0，但外层将带标记的共享汇总当纯JSON解析而rc1；原 report.pass=false 与失败原因保留，未执行其后的仓库门禁。补充核验仅严格解析现有汇总、核19方法非空无skip及原始日志/哈希，并另执行严格仓库门禁 E=0/W=0/I=0，不重算数值；其首次仅因CTest摘要措辞不匹配而断言失败，调整解析规则后通过。`existing-result-verification.json` SHA-256 `03834cc4b9836486a4d5393e3939d93019c91c0544c5718f86ecd7778d3b41b9`；不将补充通过重标为原外层通过。修改页524处本地引用及275处锚点核对通过。
- 本轮只读独立实现审查在事务/别名/分段历史与关键断言范围未发现新增阻塞；原生产包及审计哈希、10,082份封存工件全部核对一致，14份受测源码与候选一致，仅 P/STATUS 审批簿记漂移。摘要归同目录 `review-record.json` SHA-256 `6719a41cf1a760949b4ee99a2dd5b0c157ad8c426be7412abde0f7ad63d4dd43`；非全工程/数值复审，不代替真实闭环或最终人工验收。

- **checkpoint 工具链合成交付**：新增 layer.20 绑定工具与连续步进执行器，复用旧二十张量绑定/转换，规范空状态的真实 state 由新入口自身维护；本阶段无真实权重运行。ENV-A 三配置构建/flags/精确注册均通过且无告警；20方法有效覆盖跨三稳定窗24次执行，首窗17过、2方法5子例失败、1方法错误，仅修测试辅助后补3方法，再补CLI严格 sanitizer 子环境后只验1方法。原始命令/私密环境/流及源码/产物起止身份归 `scratch/p0061-checkpoint/synthetic-window-01`～`03`，每窗源码、原生产物、预载及包装脚本身份稳定；跨窗不称最终源码全套单窗通过。`synthetic-effective-delivery.json` SHA-256 `83c8db245357c9b7ba54df99c799c04e0fc13a296cedcaecdef439c8c3927920`。
- 只读独立审阅发现两项身份门禁缺口（外部辅助函数替换、两份直接fixture头未纳入），均已定点修复并独立非数值复核；实际C++状态接力、统一输出及比较路径无剩余阻塞。开发诊断含内存fixture修补及部分仅会话流，不用作正式证据；摘要归 `scratch/p0061-checkpoint/development-review.json`，实际覆盖/限制只归MODEL，运行入口只归BUILD。本阶段dirty=true、formal_clean=false，下一步固定新受测候选后执行干净新增合成及正式真实六模式，不改已审生产核心或旧oracle。

- **独立干净完整正式交付（已最终审议通过）**：固定 `66ede14`，源码外 detached worktree完成ENV-A三配置新增checkpoint构建、flags与精确注册，全部无告警；新20方法合成在最终源码单窗20/20通过、无skip。此前 `58b56f9` 的12新增原生、12必要直接回归和19方法共享对照按195份src/include/ref blob完全一致继承，不复跑旧证明。合成窗803份源码/HEAD起止稳定、dirty=false，147份原生产物在测试期稳定；构建0→147为正常生成，不称构建产物恒定。
- 同受测提交的完整形状正式真实五步六模式已完成：一次新运行时参照从空状态推进、一次wo_a转换及完整独立核验；普通每模式41,200项、trace47,600项，共266,400项载荷比较，一转换加六执行共7子进程rc0且stderr空。工具与外层窗口均通过，formal_clean=true、dirty=false，803份源码、147份原生产物、预载与包装脚本起止身份稳定，ASan精确标记子进程显式严格选项；不重标历史失败，不作性能论断。人工输入、短历史/全选、共享Git对象库与临时转换载荷保留边界只归MODEL。
- 原始报告/命令/流/私密环境及源码副本归 `scratch/p0061-formal-66ede14/`；`real-report-01.json` SHA-256 `7d81c5788bf5c406a272e5185a40c878c9b29ec9d618fd401dc66d6b605f06e0`，外层 `real-window-01/report.json` SHA-256 `a128942a8a6f1a6f3296ec940a343542b45fd575dd7eba6d2bea6b4d4c5457bc`。历史继承、干净合成及真实三份独立非数值审计通过，摘要原地保留；`independent-real-audit-summary.json` SHA-256 `1dfab8cad79f0bef7bece647e3d70ea8595c142ade0c9aba3d8e69aa53167daa`，核20个张量区间、17个稳定边界点、33份原始工件与285个字段比较，不重算数值。最终文档/归档文件指纹归同目录 `final-evidence-seal.json`，原报告不回写；用户已最终审议通过证据、覆盖限制及知识充分性并授权本地合入。合并前复核2,867份封存指纹全部一致，不重跑数值；合并结果与后置簿记身份另归同目录 `merge-result.json`，不改写受测封存。

### 评审处置

- 2026-11-03：用户同意“ratio-1 Full 单层跨步状态、单步统一提交与正式选择/候选池发布”范围，本轮仅授权起草 P；登记 draft，草案待审，后续阶段保留人工关口。
- 2026-11-03：用户审议通过 P 草案并要求按既定文档减负原则推进，后续确认继续且不用弹窗；转 active，形成单页状态/提交契约和 D0053 提案，进入契约/决策审议关口。
- 2026-11-03：用户审议通过 RATIO1_ATTENTION_RUNTIME 与 D0053 并要求继续实现；D 转 accepted，从 `c7ff8db` 的 main 建立 `p0061-ratio1-attention-runtime-closure`，进入独立 Python 编排参照及新增验证，后续生产/真实/正式及最终人工关口保留。
- 2026-11-03：独立参照、30方法跨三窗有效证据及实际覆盖登记交付待审；首窗错误区分材料和测试辅助失败、两窗定点修补保留，错误规则/描述符/注入与环境限制只归 MODEL §4。
- 2026-11-03：用户审议通过参照交付、三窗继承及已披露限制并要求继续实现；进入 C++ scalar、公共消费与新增生产验证，旧参照/封存证据继承，后续真实/正式及最终人工关口保留。
- 2026-11-03：生产入口、三配置新增原生/共享对照、三类源码变体与直接影响回归交付待审；原始失败、定点修补和限定身份均保留，实际覆盖见 MODEL §4。
- 2026-11-03：用户审议同意当前 repo 进度并要求推进合入；登记当前生产 scalar 阶段及已披露证据限制审议通过。核对发现 layer.20 新入口真实绑定和独立干净正式验收尚未交付，保留原验收条件，不将本次阶段同意解释为未执行验收通过或范围缩减；先固化生产受测候选并推进干净新增增量，P 保持 active，最终合入/版本递增/结项须待原约定交付与人工关口成立。

- 2026-11-03：用户再次审议同意当前进展并要求继续推进，批准补齐原验收缺口的实现方案；进入 layer.20 新运行时 checkpoint 工具、连续步进执行器及新增合成验证，随后固化新候选并执行独立干净正式真实六模式。继承 `58b56f9` 已审生产增量，不重复未受影响旧证明；允许按实际交付最小更新 MODEL/BUILD，最终证据与知识充分性仍交人工审议，不提前合并或递增 VERSION。

- 2026-11-03：用户审议同意最终交付并明确要求继续推进合入；正式证据、独立审计、覆盖限制及知识处置已获最终人工认可。按授权本地 --no-ff 合入，在同一合并提交内将P/STATUS同步结项、knowledge转updated、followups=[]及VERSION 0.1.60→0.1.61；不重跑已审数值、不push/tag，保留原受测身份与历史失败。

### 提交

- `58b56f9` — `P0061 attn: 固化已审 ratio-1 Full 跨步参照与生产 scalar 候选`；携带新增 scalar 上级对照 Oracle，固定已审实现身份及本轮阶段审批。上述独立干净生产增量明确以此提交为受测候选。
- `66ede14` — `P0061 attn: 建立 layer20 运行时 checkpoint 连续步进验证入口`；新增工具链及最小知识入口，携带新增checkpoint Oracle。独立干净20方法和正式真实五步六模式明确以此提交为受测候选。
- `b62cfc7` — 最终正式证据与知识登记；受测源码/数值工件身份不因后置记录而重写。
- 本地合并提交subject以 `Merge P0061` 开头，按最终人工授权同步completed/STATUS、knowledge updated、followups=[]和VERSION 0.1.60→0.1.61；不push/tag。

## 收尾

- 验收或停止依据：completed；用户已最终审议通过全部约定交付、证据与限制并明确授权合入。已审生产干净12新增原生/12直接回归/19方法按195份blob身份继承，受测66ede14的干净20方法及formal_clean真实五步六模式通过，独立审查/三份审计无剩余阻塞，严格仓库门禁与修改页引用核对通过。本地--no-ff合并提交同步P/STATUS结项及patch递增，不以测试代替人工授权。
- 知识处置：updated；新增状态/统一提交/真实绑定唯一归 [RATIO1_ATTENTION_RUNTIME](../docs/RATIO1_ATTENTION_RUNTIME.md)，取舍归 [D0053](decisions/d0053-ratio1-attention-runtime-state.md)，实际覆盖与限制归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，复现与隔离入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)。最终知识充分性已获用户认可，旧算术不重复归档，历史失败与原受测身份保留。
- 剩余义务：无；followups=[]，约定交付、正式门禁、知识归档及本地合入结项均完成，无需新增接收P。已披露证据限制保留，不以重跑补造同期身份；范围外Reindex/Reuse状态、完整层/模型或GPU方向不自动成为本项承诺。
