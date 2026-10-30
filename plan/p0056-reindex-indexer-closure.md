---
id: P0056
title: 建立显式候选池上的 ratio-1 Reindex 检索、正式槽选择与 layer.24 真实权重闭环
status: completed
created: 2026-10-30
updated: 2026-10-30
knowledge: updated
docs: [docs/REINDEX_INDEXER.md, docs/CANDIDATE_INDEXER.md, docs/INDEXER.md, docs/MODEL.md, docs/BUILD.md, docs/ATTENTION_PROJECTION.md, docs/FP4_ACTQUANT.md, docs/ROPE.md, docs/QUANT.md]
bench: []
decisions: [D0011, D0039, D0043, D0047, D0048]
followups: []
---

## 意图

接续已结项的 P0055，补齐候选池的真实 Reindex 消费。固定 ratio-1、单 query，在源层正式候选池与共享索引 K 上使用本层权重重新检索，正式交付位置有序的裸槽选择，并以 layer.20→layer.24 索引侧真实交接证明生产与消费接缝。成功边界止于索引侧，不推定主注意力、完整层前向或解码运行时成立。

## 验收

- [x] **契约与决策审议**：[REINDEX_INDEXER §1～§4](../docs/REINDEX_INDEXER.md) 及 [D0048](decisions/d0048-reindex-indexer-consumption.md) 已获用户审议通过，进入独立参照及新增接缝验证；材料、池结构、消费域、全局映射、接口/观测与失败边界只归契约，不自动继承 Full 的全历史内容校验责任。
- [x] **独立参照与池内有界责任**：契约 §2～§3 的普通/trace 共核心参照、独立接缝期望及41项新增验证已交付；用户审议通过参照、覆盖/证据限制与独立核验，进入生产阶段。合法合成材料的全局掩码等价、池内访问/有界责任及真实小形状共享交接成立，实际覆盖只归 MODEL §4，不外推公开完整形状或整条链成本。
- [x] **检索与错误检出**：覆盖首位置、当前行当步可见、非零位置、非连续块、块内/满块/跨块与末块截断、选择数量和池容量边界、真正裁剪候选块的长历史，以及负分、同分和正负零。证明池外更高分不能入选、全局槽映射及重排正确；适用错误变体须在同例正确基线下完成错误求值并改变数值、接缝或正式选择，拒绝/崩溃/执行器故障不算数值检出。验证契约可表达的结构/时步、布局/长度及池内编码拒绝，池外非法载荷不影响求值，不认证来源或同源性。
- [x] **生产 scalar 与正式交付**：契约 §4 的完整模型 scalar/公共消费、三配置新增验证、共享上级对照及三类实际源码变体已交付；用户审议通过生产、独立核验及覆盖/证据限制，进入真实权重索引交接阶段。联合预检、存储/失败、资源及完整 MXCSR 代表验证成立；具体覆盖只归 MODEL §4，不推定正式干净验收或真实绑定成立。
- [x] **layer.20→layer.24 真实索引交接**：依契约 §5，同快照实际正式历史/池交接、本层真实权重 qr 与重检索、新增合成及三配置六模式工作树对照已交付；用户审议通过真实阶段、独立核验/更正及覆盖限制，进入独立干净正式验证。不得手造上游、拼接旧报告或把缺材料/故障记为 skip；这是索引侧交接，代表真实历史不替代合成容量/裁剪边界，不声称中间层 hidden 连续执行、真实模型激活或完整层轨迹。
- [x] **增量与成本控制**：继承 P0051～P0055 已审证据，仅验证新增消费者、真实交接及实际修改影响的直接回归，不重跑旧全量、旧长验证或已封存同阶段证明。合成及静态审阅稳定后集中真实组合，同次新参照供普通/trace 与多执行器复用。源码外独立干净检出完成 ENV-A Debug/Release/core ASan+UBSan 新增增量及正式真实对照，无 skip、告警或非预期 sanitizer 报告；formal_clean、dirty=false、窗口身份稳定，不作性能论断。
- [x] **治理、知识与人工收尾**：草案、契约/决策、参照、生产、真实权重及最终证据/知识充分性保留人工关口。实现走本项短命分支，计算/量化提交携带有效 Oracle；合入前严格仓库检查及修改页引用核对通过。最终获准后 --no-ff 合入，VERSION 仅随合并递增 patch，同提交同步 P/STATUS、knowledge 与 followups；不以测试通过或合入代替人工验收。

## 记录

### 范围与依据

- 前置 [P0051](p0051-full-indexer-closure.md)～[P0055](p0055-candidate-indexer-closure.md) 已结项；沿 [D0039](decisions/d0039-two-layer-forward-composition.md) 非逐层包装路线，旧 ratio-2 及 source Full 责任保持不变。唯一新增消费、接口与真实绑定归 [REINDEX_INDEXER](../docs/REINDEX_INDEXER.md)，理由留 [D0048](decisions/d0048-reindex-indexer-consumption.md)；官方来源、模型常量与 ENV-A 只由契约路由，不在 P 重述。
- 拟交付独立 Python 编排参照、df_attn Reindex scalar/公共头、最小私有观测、增量验证及固定 layer.20→layer.24 测试侧真实索引交接工具/执行器；不新增固定层生产包装。既有上游在组合中实际执行，只新增交接责任，不重验已审上游算法。
- 范围外：ratio-1 主 KV 生产、Full/Reindex 主注意力及其发布/Reuse 消费，mHC/attn_norm、FFN/MoE/完整 Block 与跨层 hidden 连续前向，跨步 runtime/会话/共享调度/所有权/回滚，CED、通用 prefill/batch/多序列、生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。P0005、只读镜像及冻结工件不变，不声明 minor 里程碑。
- 按 [D0011](decisions/d0011-doc-single-source.md)，新契约与真实绑定集中单页，既有组件正文保留原位；MODEL §4 和 BUILD §7 仅在实际交付后登记覆盖/入口。P 只记范围、验收与证据；契约及 D0048 已获审，knowledge 保持 pending。

### 最终证据

- **独立参照交付（已审）**，ENV-A：新增池内消费普通/trace 共核心参照、独立期望及41项方法均有有效通过证据；四稳定源码窗共46次方法执行、8命令/16原始日志，覆盖/限制只归 MODEL §4。Debug/Release 仅配置及精确注册通过，无 C++ build、权重读取或旧套件重跑；83份既有参照/只读及冻结材料逐字节未变。
- 原始窗、源码指纹、方法证据映射及汇总归 `scratch/p0056-reference/`，`reference-delivery.json` SHA-256 `f075d736febb28f9e31ea4125367983fc3bd3794c06561f461677331a6cb9ae6`；全部为 dirty=true、formal_clean=false 的参照阶段证据，不替代后续正式干净验收。三域独立静态审阅闭合；证据一致性核验归同目录 `independent-audit.json`，SHA-256 `677e66c73ee5aaa8e7e604af59fff87d6cb1bb689ac09eef244bf7a63bc26e52`，30类检查、零实质不匹配，不重算数值。核验保留 MODEL 窗口后纯文档措辞变更及首窗源码按原指纹精确恢复等限制，ref/test/CMake 身份未变；完整证据文件另以 `evidence-seal.json` 绑定，不追改原始窗。
- **失败与成本处置**：首22项合同/环境稳定通过；后18项中17项通过，正式交接的附加权重投影必不等断言失败，消费者此前已对照独立期望相符。修正该附加断言及同类未证假设；静态审阅另补独立全局掩码证明、逐步普通源池交接及受控核心映射错误，仅定向三项通过。合同审阅另加强反向元数据防读、变异调用正控及环境完整 trace 比较，仅该三项补证通过。原失败/源码快照与静态缺口保留于 `development-disclosure.md`，不称最终源码单窗全套通过；参照及旧期望未为失败改动，不重复无关成功项。
- 用户已审议通过独立参照、新增验证、实际覆盖/证据限制及独立核验，进入 C++ scalar、公共消费与新增生产验证；生产、真实权重及最终人工关口保留，knowledge 仍 pending。

### 生产阶段交付（已审）

- ENV-A 新增 Reindex 公共 scalar/借用 span、私有同核心观测与选择/展开接缝；Full 仅提取原 Q/混合权重和逐行打分核心。三配置增量构建、编译选项及六新增注册核对通过；新增 C++ 消费/合同/环境九项、22方法共享上级对照与两项身份收尾定向补证通过。实际覆盖与限制只归 MODEL §4，操作入口只归 BUILD §7。
- 三类 Release 实际源码变体均完成正确基线及错误求值；全局映射改变正式 selected，错行读取改变池分数，错误位置改变 Q 旋转/编码与池分数，后两类不声称 selected 改变。受影响 Full/candidate 的18项 C++ 直接回归及四方法数值回归通过，未重跑已审参照、旧全量/长验证或 checkpoint。
- 原始构建/运行与受测源码快照归 `scratch/p0056-production/`；`production-delivery.json` SHA-256 `4c880b3e5c08ef719ed681c038aaf42238ab633ad7abdb67f2684b0ddcc00b5f`，三域静态审阅归 `static-reviews.json`，失败/成本处置归 `development-disclosure.md`。保留三次编译失败、一次测试 allocator 的 ASan 不匹配及定向修复；不关闭 sanitizer，不称最终源码单窗全过。部分 C++ 构建/回归窗仅非参编 Python 脚本改变，全树 source_stable=false 原样保留，另按 C++ 依赖域核对，不追认为全树稳定。
- 全部为 dirty=true、formal_clean=false 的生产阶段证据，88份已审参照/只读及冻结工件未改；生产人工验收、真实权重与独立干净最终关口保留，knowledge 仍 pending。证据一致性独立核验归同目录 `independent-audit.json`，SHA-256 `d3a99709abd9bde87b0d99a94c6806608ccf842755c5401646d8ad0ffebb74dd`，36类检查、零实质不匹配，不重算数值。Debug/Release 合同仅继承测试 allocator 修复前语义证据，最终 driver 只补身份两项；不冒称最终源码三配置单窗。完整 raw/源码快照另由 `evidence-seal.json` 绑定，不追改原始窗。

### 真实权重索引交接阶段交付（已审）

- ENV-A 新增同快照 layer.20→layer.24 索引侧工具/执行器、十六张量有界绑定与各执行器自有正式历史/候选池直接交接。三配置新目标构建、编译选项及各一项 checkpoint 注册核对通过；21项新增合成方法均有有效通过证据，覆盖与限制只归 MODEL §4、入口只归 BUILD §7，不重复已审上游算法。
- 合成证据跨三稳定窗、28次方法执行：首21项18通过/3辅助断言失败；六项定向补证中五方法通过，一方法两处继承 source 错误码断言失败；只修该两处后单方法通过。首窗独立协议负例因缺协议前缀产生假绿，不计有效覆盖，以后窗合法请求正控及具体拒绝诊断取代。消费层非法载荷/定点短读及 oracle 身份补证已纳入；原失败、源码快照及成本处置保留，不称最终源码单窗全过，不改已审 ref/生产算术。
- 一次集中真实组合使用新参照共享 Debug/Release/core ASan+UBSan 普通/trace；完整模型形状、五步、六模式共419,400项比较一致，六进程 rc0、stderr 为空，外层全树及工具身份窗口稳定。报告 `scratch/p0056-checkpoint/real-1793361745651110789/report.json`，SHA-256 `0fc25af40704f7cc76ed51389e9dfcadbaec0588f89df5984e0c5ab3861e904d`；仅 worktree 非正式证据，dirty=true、formal_clean=false。
- 原始窗/流、受测源码身份及选定源码副本、三域静态审阅与失败披露归 `scratch/p0056-checkpoint/`；交付汇总 `checkpoint-delivery.json` SHA-256 `c1b2775c71e4a4493bbb805ca4a8920c5e15e4c1cbe94d6a3df42548f157ebfd`，独立非数值核验 `independent-audit.json` SHA-256 `27a5eeceb17dda8bec5f1b3e7f306074073bc5d80c7430b712bd9980d557edf3`，44类检查通过、零失败；原披露把全树指纹误写为全面源码副本的一处非实质差异保留并另补更正。fixture 原窗仅留哈希，后按原指纹精确恢复字节；不追认为原始捕获，不追改原审计/交付。更正及恢复的定向独立核验归 `audit-addendum.json`，SHA-256 `8d702ad96261e00726c3d686a894d308c5e24a9a2289c8671e4eacc58156bfae`，12类检查通过、原措辞差异闭合；原快照选择性与跨窗限制保留。全部原始流及副本另由 `evidence-seal.json` 绑定。
- 142份已审参照/生产与只读冻结工件未变。真实阶段人工验收、独立干净新增增量与 formal 真实对照及最终人工关口保留；无提交/合入/推送/VERSION 变化，knowledge 仍 pending。

### 独立干净正式阶段交付（已审）

- 受测候选提交 `88b0f97044f376fd66285897dd5ceb55d7eca3af` 在源码树外 detached 干净检出；ENV-A Debug/Release/core ASan+UBSan 仅构建四个新目标及既有库依赖，编译选项与每配置七项精确注册核对通过，无构建告警。三配置九项新增 C++ 消费/合同/环境、22方法共享 scalar 及21方法共享 checkpoint 合成均一次通过，各自完整稳定窗、无 skip/error 或非预期 sanitizer 报告；不重跑已审独立参照、旧套件/长证明、源码变体或旧 checkpoint。
- 同受测提交一次新 formal 真实组合共享全部三配置普通/trace，完整形状五步十六张量共419,400项比较一致；六进程 rc0、stderr 为空，报告 formal_clean=true、dirty=false，内外身份窗口稳定。原始报告 `scratch/p0056-formal/real/report.json`，工作树报告未用作数值真值；具体能力及限制只归 MODEL §4。
- 干净检出保持受测候选不变；25条命令、原始流、起止693份源码指纹、完整候选源码副本、33份构建工件及报告归 `scratch/p0056-formal/`。交付汇总 `formal-delivery.json` SHA-256 `8fa5b20235b86efbe1b473af87d8a5c4342837eb127c2d4884f8b53cf3c3c0b0`；独立非数值核验 `independent-audit.json` SHA-256 `985acebc6128fe5757fa321d068c9a59fa72db865344089183a76bc70da6992c`，1,645份绑定工件及源码/构建/正式进程身份一致、零哈希不匹配，不重算数值，完整工件另由 `evidence-seal.json` 绑定。
- formal 结论同时要求外层 rc0/clean/stable 与内层正式契约，不单凭 raw report 的 pass 字段。仅 MODEL/P/STATUS 证据归档，未改受测代码；覆盖登记不推定最终人工验收。P 仍 active、knowledge pending，VERSION 不变，未合入 main、推送或打 tag。

### 评审处置

- 2026-10-30：用户同意索引侧范围并要求起草，登记 draft。
- 2026-10-30：用户审议同意本 P 范围，并要求按既定文档减负原则继续；转 active，起草单页契约及 D0048 提案，进入契约审议关口，后续人工关口保留。
- 2026-10-30：用户审议通过契约与 D0048 并要求继续；D 转 accepted，建立 p0056-reindex-indexer-closure 分支，进入独立 Python 参照及新增接缝验证，后续人工关口保留。
- 2026-10-30：用户审议通过独立参照、41项新增验证、独立核验及覆盖/证据限制并要求继续；登记参照验收，进入 C++ scalar、公共消费与新增生产验证，后续人工关口保留。
- 2026-10-30：用户审议通过生产 scalar、三配置新增验证、实际源码变体及独立核验/覆盖限制并要求继续；登记生产验收，进入 layer.20→layer.24 绑定、实际正式历史/池交接及新增集成验证，真实阶段及最终人工关口保留。

- 2026-10-30：用户审议同意真实权重交接、独立核验及更正/覆盖限制并要求继续；登记真实阶段验收，准备受测候选提交及源码外独立干净检出，执行三配置新增增量和 formal 真实对照；最终结项与合入人工关口保留。

- 2026-10-30：用户审议同意独立干净三配置新增增量、formal 真实交接、独立核验及最终知识充分性并要求继续；最终验收成立。本地以 --no-ff 合入 main，在同一合并提交内同步 completed/STATUS、knowledge updated、followups 空及 VERSION 0.1.55→0.1.56；不重跑已审数值验证、不推送或打 tag。

### 提交

- `88b0f97` — 已审参照/生产与真实交接候选；`Oracle: tests/attn/test_reindex_indexer_scalar.py`。独立干净正式验证只针对该提交。
- `e1db050` — 仅归档 MODEL/P/STATUS 的独立干净三配置与 formal 真实交接证据，未改受测代码。
- `Merge P0056` — 本地 --no-ff 合入及最终结项，VERSION 0.1.56；相对已审分支只改 VERSION/P/STATUS，不把受测版本0.1.55报告改写为合并后版本。

## 收尾

- 验收或停止依据：各阶段及最终证据/知识充分性均获用户审议通过；受测候选 `88b0f97` 的独立干净九项 C++、22方法 scalar、21方法集成及 formal 六模式真实交接成立，原始证据与独立核验可追溯。所有约定交付物到位，completed；合并仅作已审实现落地及生命周期簿记，不替代人工验收。
- 知识处置：updated；池内消费/全局槽选择/接口与真实绑定唯一归 [REINDEX_INDEXER](../docs/REINDEX_INDEXER.md)，实际覆盖与限制归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，操作入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)，取舍理由归 [D0048](decisions/d0048-reindex-indexer-consumption.md)；沿 D0011 不复制既有组件正文。形式化证据仍标受测提交及版本，不因合入扩大覆盖。
- 剩余义务：本项无未完成交付或知识债，followups 为空。主 KV/attention/Reuse、层间 hidden/完整层模型、会话运行时及 GPU/性能均属已约定范围外，不能推定已完成，也不虚设接收 P；后续若获授权另建工作项。
