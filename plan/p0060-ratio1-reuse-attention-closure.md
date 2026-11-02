---
id: P0060
title: 建立 ratio-1 Reuse 主注意力单步消费与 layer.20→layer.24→layer.25 真实共享交接闭环
status: completed
created: 2026-11-01
updated: 2026-11-03
knowledge: updated
docs: [docs/RATIO1_REUSE_ATTENTION.md, docs/REUSE_COMPRESSED_ATTENTION.md, docs/RATIO1_ATTENTION.md, docs/REINDEX_ATTENTION.md, docs/RATIO1_KV.md, docs/COMPRESSED_ATTENTION.md, docs/SPARSE_ATTENTION.md, docs/ATTENTION_PROJECTION.md, docs/ROPE.md, docs/QUANT.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0046, D0050, D0051, D0052]
followups: []
---

## 意图

接续 ratio-1 Full 与 Reindex 主注意力，让最近索引源正式发布的选择与共享主 KV 成为后继 Reuse 层实际消费的材料。在本层已完成 attn_norm 的输入和显式局部 SWA 快照上，交付单 token Reuse 独立 Python 参照、生产 C++ scalar 及 layer.20→layer.24→layer.25 真实共享交接。新增价值是 ratio-1 Reuse 消费与正式接缝，不推定完整层、连续跨层 hidden 前向或通用运行时成立。

## 验收

- [x] **前置与契约审议**：草案及 [RATIO1_REUSE_ATTENTION §1～§5](../docs/RATIO1_REUSE_ATTENTION.md) / [D0052](decisions/d0052-ratio1-reuse-attention-handoff.md) 已获用户审议，D 已 accepted；P0059 经最终人工验收、本地合入 main 并结项，已从 main 建立本项分支进入独立参照；不扩大旧 ratio-2 或 Full/Reindex 公开责任。
- [x] **正式选择交接**：按契约 §1、§3～§4 交付最小只读适配；覆盖 Full/Reindex 两类正式生产者接缝、可表达的时步/前缀/槽错配及借用边界，不从 trace/工作区取输入、不重选槽，不宣称认证所有伪造来源。
- [x] **独立参照与同次消费**：契约 §2～§3 的普通/trace 共核心参照、独立期望与43方法有效覆盖已获用户审议，进入生产阶段；共享主行实际影响 hidden，跨三窗继承与 seam-only 限制已接受。生产仅对照验证链上一级，不复制数值真源或修改旧 oracle，实际覆盖只归 MODEL §4。
- [x] **有界读域、映射与错误检出**：按契约 §2 验证仅选中内容预检/快照/解码及未选中不读。覆盖首位置、当步主行可见、窗口边界、非连续全局槽及超过选择上限的历史；选中非法材料求值前拒绝，未选中载荷不影响结果。构造 Full/Reindex 选择实际不同的区分用例；误用旧 Full 选择、错槽/SWA 偏移、漏接共享分支或混用源层局部 KV 等适用错误，须在同材料正确基线下完成错误求值并改变 hidden；拒绝、崩溃及执行器故障不算数值检出，不据有界消费作整条链复杂度或性能论断。
- [x] **生产 scalar 与统一交付**：契约 §4 的完整模型公共入口、只读适配及最小同核心观测交付；新增验证覆盖联合预检、存储/尾部、普通与 trace 的完整 MXCSR、资源/环境、认证耗尽及晚阶段失败后的统一交付，不新增跨调用事务或所有权。
- [x] **layer.20→layer.24→layer.25 真实交接**：按契约 §5，同快照实际执行完整共享交接，比较正式材料身份、逐步产物及必要接缝，各层只续接自身正式局部 KV；不手造上游、拼接旧报告或称连续 hidden 前向/质量证明。Full→Reuse 的另一接缝以新增合成/接口验证覆盖，不另铺第二套正式真实链；缺材料、绑定/协议/执行器及身份故障非零退出、不 skip。
- [x] **增量与正式证据**：继承已审前置证据，只执行新增消费/适配/绑定验证及实际修改影响的直接回归，不重跑旧全量、旧长验证或已封存同阶段证明。大历史/读域/映射及错误区分优先合成；合成与静态审阅稳定后集中真实组合，一次新组合参照供普通/trace 和多执行器复用。源码外独立干净检出完成 ENV-A Debug/Release/core ASan+UBSan 新增增量与正式真实六模式对照，无 skip、告警或非预期 sanitizer 报告，formal_clean、dirty=false、运行窗口身份稳定；不作性能论断。
- [x] **治理、知识与人工收尾**：草案、契约/决策、参照、生产、真实权重及最终证据/知识充分性保留人工关口。实现从结项后的 main 建立本项短命分支，计算/量化提交携带有效 Oracle；合入前严格仓库检查与修改页引用核对通过。按 D0011 单源归档，最终获准后 --no-ff 合入，VERSION 只随合并流程递增 patch，同提交同步 P/STATUS、knowledge 与 followups；不以测试通过或合入代替人工验收。

## 记录

### 范围与依据

- 直接前置为 [P0059](p0059-reindex-attention-closure.md)，现已最终验收并在 `3f28e27` 本地合入/结项，无移交；本项从该 main 建立短命分支进入独立参照。复用 [P0057](p0057-ratio1-kv-closure.md)、[P0058](p0058-ratio1-attention-closure.md) 的行生产/Full 能力及 [P0054](p0054-reuse-compressed-attention-closure.md) 的 Reuse 私有消费思路，旧 ratio-2 契约不自动适用于 ratio-1。
- 新增消费/适配、接口及真实绑定唯一归 [RATIO1_REUSE_ATTENTION](../docs/RATIO1_REUSE_ATTENTION.md)，取舍归 [D0052](decisions/d0052-ratio1-reuse-attention-handoff.md)，两者已获审；官方来源、模型常量/层映射及 ENV-A 经契约路由。沿 [D0039](decisions/d0039-two-layer-forward-composition.md) 非逐层包装路线，固定三层只作测试侧材料交接，不新增固定层生产入口。
- 拟交付契约所列独立参照、生产 scalar/公共头、最小只读适配、必要观测与增量验证，以及固定三层测试侧真实工具/执行器；只提取必要私有消费/预检辅助，不为接口整齐重构旧公共类型。上游在新组合中实际执行，不重复验收其已审算法。
- 范围外：跨步 runtime、历史容器、session、通用共享调度/所有权/回滚，mHC/attn_norm 计算、FFN/MoE、完整 Block/模型及跨层 hidden 连续前向，CED/prefill/replay、通用 batch/多序列/任意 ratio 或 shape，生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。P0005、只读镜像与冻结工件不变，不声明 minor 里程碑。
- 按 [D0011](decisions/d0011-doc-single-source.md)，新增知识只在上述契约/D 归档，旧算术、来源及生产者正文保留原位；MODEL §4 / BUILD §7 仅在实际交付后登记覆盖与入口。本 P 只留范围、验收和证据指针，STATUS 只记状态。

### 最终证据

- **独立参照交付（已审）**，ENV-A：普通/trace 共核心、正式只读适配及独立期望交付，43方法有效覆盖跨三稳定窗48次方法执行。首窗42项37过，保留5方法6断言失败；只修测试侧敏感材料后次窗补五项四过，末窗仅补前向接缝一项通过。已过 inverse-base 子例按绑定调用/原 helper 身份提取继承，不重跑，不称最终源码全套单窗通过。实际覆盖及 seam-only 限制只归 MODEL §4，入口只归 BUILD §7。
- 原始命令/退出/stdout/stderr、三窗各764份源码起止指纹/同期源码快照、有效方法/继承映射与开发期限制归 `scratch/p0060-reference/`；交付 `reference-delivery.json` SHA-256 `8bca18d0d29678fee600cc9ee3a90721ee00a335616d0518599108fb6b811526`。参照核心三窗身份不变，422份继承 ref/tests/只读材料未变；tests/CMakeLists 仅新增注册行。主线非数值审计 `audit-reference.json` SHA-256 `7c4ebbd76bc11df9ee55b8957d4947b5dc72da680175d33cf4f56a7dc76d348c`，4264项检查通过，不复算数值。
- 配置/注册见同目录 `registration-1793592595490708968/registration-report.json` SHA-256 `3a79bf05050f9805bf69a1e03dd0e2bd0f1d7a26eda4be7b0cf508901ad17217`：Debug/Release 同一 Python 命令及精确环境，quant/core sanitizer scope 不注册；仅 configure-only，15份 CMake 输入闭包起止稳定，不冒称全仓窗。静态审阅未见参照实现阻塞，敏感材料与预算/后继拒绝已定点补强；独立审计 `independent-audit-1793594481575580750.json` SHA-256 `f930ef04ba3677608416f5dd47860b8e827a8e3d02991a335f15205cd18f991c` 的32项检查全部通过，补齐外部45模块及包入口、37方法/助手与四项补证身份、inverse绑定、原始计数和注册核对，不复算数值。注册只核路径/命令，针对首窗版本脚本，不冒称最终脚本数值复跑；最终 `scratch/p0060-reference/evidence-seal.json` 封存原始工件/快照、交付后审计与文档身份，不回写原交付包，不纳入配置生成树。本阶段 dirty=true、formal_clean=false，未复跑旧套件、构建项目 C++ target 或读取真实权重，不作性能论断。

- **生产 scalar 交付（已审）**，ENV-A：完整模型公共入口、独立只读适配及私有同核心观测已交付；Debug/Release/core ASan+UBSan 新增12个原生结果与一次24方法共享上级对照全部通过、零skip，运行窗源码/二进制身份稳定。旧私有核心与 oracle 未改，仅新增构建/注册和编译选项条目，不重跑旧证明或已审参照；1755份参照封存工件未变。实际覆盖及限制只归 MODEL §4，入口只归 BUILD §7。
- 生产命令/原始流、776份源码起止指纹及同期快照、逐调用环境/时间/源码/二进制与辅助失败归 `scratch/p0060-production/`；交付 `production-delivery.json` SHA-256 `65b788cdeefb90f7158b57018db7825c3905c3f503fe63c504b2467355abc983`。31个构建/注册/原生/数值/告警清理命令由独立审计 `independent-incremental-audit-1793597699553955753.json` SHA-256 `97a8c1bcd5ed8fc70de77515a389eae0406751235c11c3a98ee151d30cbf64f1` 核验，16项通过，含124份raw及63份共享对照调用元数据。首构建两类六告警、CTest错误正则的rc0假空及辅助解析失败均保留；仅移除未用测试函数/形参名后增量重建无告警。已过结果仍绑定原二进制，不称最终源码全数值复跑；注册8/8/7的ASan差项是独立Python参照，不是consumer。
- 三类实际源码变体仅编译临时TU；错主槽与局部源错误改变hidden，回写错误改变current KV。首轮局部源只改单行未改hidden不计检出，后续仅增强该变体，借用已核相同请求/正确raw，不重算参照或重跑两项已过变体；有效入口 `sensitivity-effective.json`，原报告/补证为 `sensitivity-01.json`（SHA-256 `0a93cb038265b26a6ef39ff9e0ebcc696f9e15e5f03ed70d3be79d64c12c152f`）及 `sensitivity-local-repair-02/report.json`（`572725f59155470fbf5105233e946c0a0d93626a7e4ac6439199624c9e1c809e`）。独立源码/测试静态审阅无剩余确定阻塞；变体独立审计 `independent-sensitivity-audit-1793598408394489691.json` SHA-256 `88e2a58df681fa1886c8bac8676f8caae94d907007a8e140093fcfc13869f565` 核实际TU差异、相同请求/继承raw、字段/退出及133项收尾身份，未发现推翻三项有效结果的数值反证。该补证缺复用object/库、scratch执行脚本和继承raw的同期起止身份，现存字节一致不追认为完整窗内不变；重复字段解析及依赖身份未统一fail-closed的工具限制保留，实际raw经独立严格解析。后置审计/限制说明与文档身份纳入最终 `scratch/p0060-production/evidence-seal.json`，不回写原交付包。本阶段 dirty=true、formal_clean=false，无真实权重、P0060提交/合入或版本变更；上述生产交付及覆盖/补证身份限制已获用户审议，后续真实/正式与最终人工关口保留。

- **三层 checkpoint 交付（已审）**，ENV-A：新增工具/执行器、三层合成 fixture 与门禁交付。构建首窗 Debug rc0 有四条枚举算术告警，门禁停止；仅显式转换索引操作数后续窗11命令完成，无告警，三配置各精确注册一条新增入口。独立构建审计 `scratch/p0060-checkpoint/independent-build-audit-01.json` SHA-256 `6b2b23d97521bc7d22d0ac04339f803390eaa8deb1eadd73e3fb1e27860e71ec`，781份全源码快照及产物监视一致；535份继承实现/参照/测试源码不变，旧证明不重跑。
- 新增合成29方法有效覆盖跨两窗30次方法执行：首窗28过/1删除绑定负例失败，保留原失败；工具仅加前置49项集合/类型检查后只补失败方法通过。`synthetic-effective.json` SHA-256 `b742066b7b8c006dcfb9437c6bfc9bfa29aefc8abd23bba395adbe0fad1a9e0d` 记录继承映射，独立非数值审计 `independent-synthetic-audit-01.json` / `-02.json` 核原始调用、身份和28+1继承，不复算数值。环境记录原权限及收紧只归 `permission-observation-01.json`；后续writer修复仅新增第30项权限验证，原29方法体不变；共享class setup仍做三份小尺寸合成wo_a转换，未重算组合参照/运行引擎，其前台补证留 `permission-smoke-observed.json`，不冒称完整封窗。实际覆盖及限制只归 MODEL §4，入口只归 BUILD §7。
- 新五步真实组合参照完成，原前五模式各正常完成且匹配；外层10800秒超时rc124，末ASan trace迟接管原始流与已核Debug trace字节一致但原退出码未知，原工具总报告及最终内层身份缺失保留。仅末模式沿原输入/三转换载荷另建恢复窗，已知rc0、stderr空、字节相等、49区间及依赖起止稳定；`real-final-trace-recovery-01/report.json` SHA-256 `1f22b8e6ae3c63defb6f5ab0d079f0dcb96e5f7f0896e6e97a0c3db78fbde3e4`。不重算参照/转换、不重跑前五模式；恢复PASS不改写原工具为六模式PASS，不追认缺失同期身份。源码审阅及恢复脚本限制另归同目录 `review-*.json`；独立真实审计 `independent-real-audit-01.json` SHA-256 `dfab0ae5cb65ad3d90261c698c8ec7e61e21be5284d260d89d7aa75e8768f4f7` 核原始进度/元数据、严格字节协议、49区间header及恢复依赖，明确 NOT_ORIGINAL_PASS；仅核工件不复算数值，49权重内容hash借恢复记录、不再读取权重。最终身份及限制归 `checkpoint-delivery.json`，阶段封存归 `evidence-seal.json`，不覆盖原工件；dirty=true、formal_clean=false，未创建本项提交/合入或改变版本。

- **受测提交的独立干净正式验收**，ENV-A：固定 `5c97eb646a41645dc8093b15156f5e56a2556db5`，源码外 detached worktree、外部构建目录及781份受测源码起止身份稳定，非独立git对象库。三配置新增构建/编译选项/注册12命令无告警，12个原生结果及24方法共享对照通过；独立非数值审计 `scratch/p0060-formal/independent-incremental-audit-01.json` SHA-256 `739b357113c83d3b6c920c8f1d745649ce1f68dd1b6fd09449e1b9389ae023e8`，37项通过。参照/生产/checkpoint三封存共11835份工件仅核字节继承，未重跑已审参照/变体/旧证明。
- 同受测提交新增checkpoint30方法单窗全部通过，无error/skip；独立审计 `independent-synthetic-audit-01.json` SHA-256 `0f76911d623c970bc3610c72f9ccac05436a084ba633ca1b90c7a43f9c82cf20`，26项通过，核156份调用/583份私密工件、30方法清单及共享三执行器六模式。合成工具报告仍synthetic_nonformal，不重标formal；实际覆盖及临时raw保留限制只归MODEL §4。
- 新正式真实窗口另求一次五步参照并完整完成六模式，9子进程均rc0/stderr空、5,122,932项载荷比较，`real-report-01.json` SHA-256 `11dcdb05892e2b271cb3d535ef25f166b9d4c26873b08b933d4b258d6a4530c5`，formal_clean=true、dirty=false、受测身份不变；原工作树超时/恢复史不改写。原始命令/完整环境/流、源码及执行器/库/预载起止证据归 `scratch/p0060-formal/`；独立真实审计 `independent-real-audit-01.json` SHA-256 `349402c9b166641f4cfcab202f7f5e59cc272fa6a28da67560b3919cd6c973ee`，28项通过、无阻塞，39份raw工件与报告一致。正式交付 `formal-delivery.json` SHA-256 `9764cab4b32dc3027ea499ac8fe9050751ae19fee3a66995a7fdd5e803aa68db`，合并后文档/结果及封存另补 `merge-result.json` / `evidence-seal.json`，不回写受测窗口。本轮无需再运行数值。

### 评审处置

- 2026-11-01：用户同意 ratio-1 Reuse 单步消费、最小正式选择适配及 layer.20→layer.24→layer.25 真实共享交接范围，并要求起草新 P；登记 draft，草案待审，P0059 最终关口保留。
- 2026-11-01：用户审议通过 P 草案并要求按既定文档减负原则继续；转 active，形成单页消费/交接契约与 D0052 提案，进入契约审议关口；P0059 结项前置及后续人工关口保留。
- 2026-11-02：用户审议通过 RATIO1_REUSE_ATTENTION 与 D0052 并要求继续实现；D 转 accepted，P0059 最终人工验收、合入及结项前置尚未闭合，待其完成后从 main 建立本项分支进入独立参照与新增验证，后续人工关口保留。
- 2026-11-02：用户单独最终验收 P0059 并授权本地归档/合入，已在 `3f28e27` 结项，版本0.1.59；从该 main 建立 `p0060-ratio1-reuse-attention-closure`，仅进入独立参照与新增验证，后续生产/真实/正式及最终人工关口保留。
- 2026-11-02：独立参照、43方法有效覆盖与三稳定窗证据交付；首窗敏感性材料未改变 hidden 的原始失败保留，核心错误补证仍要求 hidden 改变，额外 forward-base/bypass 仅登记接缝差异。
- 2026-11-02：用户审议通过独立参照、43方法有效覆盖、三窗继承、独立审计/封存及覆盖限制，并要求继续实现；进入 C++ scalar、公共消费与新增生产验证，不复跑已审参照，后续生产/真实/正式及最终人工关口保留。
- 2026-11-02：生产实现、三配置新增原生/共享上级对照与实际源码变体交付；告警清理、无效注册与局部变体未检出的原始经过保留。
- 2026-11-02：用户审议通过生产交付、独立审计及覆盖/补证身份限制，并要求继续实现；进入同快照三层 checkpoint 工具、执行器与新增合成/工作树真实验证。参照与生产封存逐字节继承，不复跑已过证明；独立干净正式阶段、P0060受测提交/合入及最终结项尚未授权。

- 2026-11-02：三层 checkpoint 工具/执行器、29方法跨窗有效覆盖及真实五步新参照交付；原窗超时、末模式独立恢复、环境记录原权限与后续writer补证限制均保留，独立审阅/非数值审计完成。真实阶段及覆盖/证据充分性待人工审议，不进入独立干净正式或提交/合入。

- 2026-11-02：用户审议通过本轮交付、已披露的超时恢复/覆盖/取证限制及知识登记，并要求推进合入；授权固定受测提交、完成既定独立干净正式验收后本地归档结项与 --no-ff 合入 main、随合并递增 patch。若正式验证出现新失败则保留原始证据、只修失败及实际影响项，不跳过门禁；本轮不 push/tag，不将工作树恢复证据重标为正式。

- 2026-11-03：受测5c97eb6的独立干净三配置新增增量、30方法checkpoint和完整formal_clean五步六模式均通过，三份独立非数值审计无阻塞；按用户已审议通过并推进合入的授权，验收成立，知识已单源归档且无新增移交义务。先提交证据登记，随后在本地合并提交同步completed/STATUS及patch递增，不以测试代替授权、不重跑数值。

### 提交

- 受测实现：`5c97eb646a41645dc8093b15156f5e56a2556db5`，含两条有效Oracle trailer；实现/测试受测身份不因后置证据登记而重写。
- 正式证据与知识登记：`27eaab4bb4865b0916b1a13ce413167e9f1c7d36`；本地合并提交同步状态结项与VERSION 0.1.59→0.1.60，subject以 `Merge P0060` 开头；不push/tag。

## 收尾

- 验收或停止依据：completed；用户已审草案/契约/D0052、参照/生产及三层工作树交付和限制，并要求推进合入。受测5c97eb6的独立干净新增12原生、24方法、30方法及formal_clean五步六模式均通过，三份独立非数值审计无阻塞，已按授权归档验收。此本地 --no-ff 合并提交同步P/STATUS结项及patch递增，正式受测身份与历史限制原样保留。
- 知识处置：updated；新增消费/只读适配/真实绑定唯一归 [RATIO1_REUSE_ATTENTION](../docs/RATIO1_REUSE_ATTENTION.md)，取舍归 [D0052](decisions/d0052-ratio1-reuse-attention-handoff.md)；实际覆盖/限制归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，复现与隔离入口归 [BUILD §7](../docs/BUILD.md#7-测试清单)。用户已审交付、既有知识登记及限制并授权推进合入，新增正式证据仅据本轮实际结果回填，不重复算法正文。
- 剩余义务：无；followups=[]，约定交付、正式门禁、知识归档与本地合入结项均完成，无必须移交的新数值/长期知识义务。已披露的历史证据限制保留，不以重跑补造同期身份；范围外runtime/完整层/多卡方向不自动成为本项承诺。
