---
id: P0066
title: 建立单序列 ratio-1 Reuse Attention 残差子层、子层统一提交与代表层真实权重闭环
status: completed
created: 2026-11-06
updated: 2026-11-07
knowledge: updated
docs: [docs/RATIO1_REUSE_ATTENTION_SUBLAYER.md, docs/RATIO1_REUSE_ATTENTION_RUNTIME.md, docs/RATIO1_REUSE_ATTENTION.md, docs/RATIO1_ATTENTION_SUBLAYER.md, docs/MHC.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0052, D0053, D0055, D0056, D0058]
followups: []
---

## 意图

接续已结项的 P0065，将既有 ratio-1 Reuse runtime 接入显式上游 pre 与残差流，补齐 Reuse Attention 半层。交付独立 Python 组合参照、C++ scalar 与 layer.21 代表层真实绑定，证明残差接线、只读共享消费及 hc_post 后本层状态与结果统一交付；不扩成完整 Reuse Block 或跨层连续前向。

## 验收

- [x] **草案审议**：用户已审议通过本草案并要求按 D0011 继续减负推进；转 active，进入精简差异契约/决策阶段，后续人工关口保留。
- [x] **契约与决策审议**：[RATIO1_REUSE_ATTENTION_SUBLAYER](../docs/RATIO1_REUSE_ATTENTION_SUBLAYER.md) 与 [D0058](decisions/d0058-ratio1-reuse-attention-sublayer-commit.md) 已获用户审议同意，D 转 accepted，从结项 main 建立本项短命分支进入独立参照；后续人工关口保留。接口、域与存储只归契约，取舍只归 D，旧公共语义不变。
- [x] **独立组合参照与同次接线**：契约 §1～§3 的普通/最小观测共核心参照、独立组件期望、30方法跨窗有效证据及披露限制已获用户审议同意，进入 C++ scalar；原未返回独立证据审计只核已有工件补齐，不重跑数值。旧 oracle 不改，实际覆盖/限制只归 MODEL §4。
- [x] **边界与错误检出**：覆盖规范空状态、非默认 pre、连续推进、窗口淘汰与选择饱和后的代表消费；长历史优先私有小尺寸共核心/合成材料。对契约 §2 的错 pre/残差、漏或错 norm、误借源窗口及错交接材料等建立同材料正确基线；数值类错误须实际求值并改变正式残差、窗口或 current KV，拒绝/崩溃、执行器故障或仅改进度不算数值检出。不重复既有检索证明。
- [x] **生产与整体交付**：契约 §4 的完整模型公共入口直接对照获审新参照；联合预检/存储/尾部/资源/完整 MXCSR 成立，必要私有提取补实际受影响直接回归，旧公共行为不变。
- [x] **后段失败与重试**：按契约 §2、§4 覆盖 attention 后 hc_post 拒绝/失败及适用认证耗尽，检验全部正式状态/结果/观测保护、稳定材料下原状态同输入重试，以及上游 Full 不回滚；注入不冒称自然全链可达。
- [x] **layer.21 真实组合闭环（按用户批准减负）**：按契约 §5 同快照绑定并核真实层身份；以哈希锁定的已审完整五步 Full 记录继承源端 Python 证据，核实际源输入、形状、源权重及参照依赖身份。C++ 仍从规范空状态至少连续五步实际调用既有 Full runtime 与新子层，源端完整有效状态/正式结果逐位对照继承记录；本层以真实 layer.21 权重、人工残差/显式非默认 pre 和同源交接材料实际求一份新 Python 对照，核完整本层状态、正式结果及新增接缝。工具不代做状态更新、不手造历史/选择、不以当前 C++ 结果作标准答案、不拼旧报告冒称本层新求值，不冒称跨层连续 hidden 或 CED 来源闭环。
- [x] **增量与证据继承**：当前已通过证据作为基线，只运行新增及实际受影响直接回归；ENV-A 源码外干净固定候选完成 Debug/Release/core ASan+UBSan 增量，无 skip、告警或非预期 sanitizer。完整真实权重对照不是逐 commit 门禁，可先形成可构建候选，再对固定候选验收。已通过证据按实际源码/依赖/产物身份核定继承，失败及 dirty/formal_clean 原始标记不改；不重跑旧全量或 P0065 已处置长验证。
- [x] **一次集中真实验证与成本**：绑定、合成及静态审阅稳定后，先做元数据预检和带明确超时的有界耗时采样；仅元数据估算不冒称求值算时。披露最终执行矩阵、预计总耗时及预算，获核定后才在源码外干净固定候选安排一次集中完整形状真实对照；不默认三配置×普通/trace 六模式全形状矩阵，不默认开发/正式各跑一次。继承已审 Full 源记录，一份新 Reuse 残差子层参照及必要转换供普通/观测和必要执行器共享，不为 P0066 重算 Full Python 全链；源转换按契约 §5 核身份继承已审核验，本层转换独立核验，比较范围沿契约 §5；formal_clean、dirty=false 与运行窗口身份稳定。缺材料、短读、绑定/协议/执行器、身份或核定模式缺失非零退出、不 skip；严格 sanitizer 仅指定子进程。若预计接近 P0065 长验证成本或将超出核定预算，停在启动关口由用户决定。通过后仅知识/状态/版本登记变化不触发完整重跑；数值、绑定或依赖变化时先界定失效证据，再定向补证，身份仍成立的已过部分不因重试整套重算。
- [x] **知识与人工收尾**：参照、生产、真实权重及最终证据/知识充分性保留人工关口，测试通过不代替批准。实际交付后才登记 MODEL §4/BUILD §7；计算提交具有效 Oracle，合入前严格仓库检查、差异格式与修改页引用通过。最终获准后 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS 与 knowledge/followups。

## 记录

### 范围与依据

- 前置 [P0065](p0065-ratio1-block-closure.md) 已在 `ecee4d1` 合入/结项且无 followup；本项是用户新批准方向，不接收其已取消的重复长验证义务。计算依赖 [P0063](p0063-ratio1-reuse-attention-runtime-closure.md)，残差半层组合先例为 [P0064](p0064-ratio1-attention-sublayer-closure.md)；Full 材料生产沿 [P0061](p0061-ratio1-attention-runtime-closure.md)，只复用必要已审路径。
- 新增规则唯一归 [RATIO1_REUSE_ATTENTION_SUBLAYER](../docs/RATIO1_REUSE_ATTENTION_SUBLAYER.md)，取舍只归已审 D0058。官方依据、模型事实、ENV-A 及既有数值/借用契约经该页路由，旧正文保留原位。
- 按 D0011，验收已改为引用新契约章节，不在 P/D 重复接口、域、存储或权重清单；MODEL §4/BUILD §7 仅在实际交付后登记覆盖/入口。layer.21 只作测试绑定，沿 D0039 不形成逐层生产包装；knowledge 保持 pending，待最终充分性核定。
- 范围外：FFN/MoE、完整 Reuse Block、Reindex 残差子层或 Block、ratio-2 压缩 Block、Engram、CED 全局 KV 来源闭环、多层 forward/三模式调度、跨层事务或共享所有权、token decode loop、prefill/batch/多序列/任意 ratio 或 shape、生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。无优化快路径、性能开关、bench 论断或 minor 里程碑；只读镜像、冻结工件与 P0005 环境阻塞不变，候选阶段不改 VERSION。范围外不自动成为后续承诺，不预分配 Block 工作项。

### 最终证据

- **参照（已审）**，ENV-A：`scratch/p0066-reference/` 三稳定窗 `window-{g98cxikl,_p3tnkm6,4qmq36ly}`，首28方法26过/两方法三处残差必变断言失败；只删两过强断言补2/2，再仅增Full正式交接/合法错选择2/2，32次执行形成30有效，不称最终源码全套单窗。892源码起止稳定、raw/私密环境/双份源0600；core/expected/support字节及旧方法AST继承，原失败保留。最终索引 `reference-effective-delivery-final.json` SHA-256 `f7814d6547f077dd85ec64cb09e6e4b61f9493d89f7a2f807b9ea1880feecc06`；独立非数值审计 `independent-evidence-audit-v1.json` SHA-256 `be6e6fe3077a37be9cceea17a19de6e440df73d17ab71d5aed845d6db345c84b` 核计数/继承/原始哈希一致，补齐原未返回审计，不复算数值。注册仅配置/列举，CLI三rc2，93旧oracle/冻结/镜像字节未改；身份及首次数值前静态修正随索引。
- **生产scalar（已审，含后续补强与披露限制）**，ENV-A：`scratch/p0066-production/` 三配置构建/flags、原生合同/环境/认证/资源、11组共享上级84执行、三实际TU变体、12必要直接回归及CLI三rc2到位。`production-evidence-index-final.json` SHA-256 `a656ee8a926191b306d70129c664cc7ca56fc042c109887890711295ea3e25b4` 留全部18原窗（索引pass非全窗汇总）；原span模板编译失败、认证异常误捕及全树不稳定窗不回写。只补失败/新探针，215生产/ref和数值执行器不变按身份继承，非最终源码全部单窗。核心独立静态审阅无阻塞；九窗46命令独立工件审计 `independent-evidence-audit-v1.json` SHA-256 `c71be0bb6c79e1e45641d57fa83291ae05fcafcec2bfd271e84c64979c74ba21` 只证记录/哈希一致。
- **差额补齐（已审）**：只增boundary目标/注册，生产与oracle未改。有效 `boundary-build-fpzf7ddn`、`boundary-run-6tyotckf` storage三配置各173 checks、`boundary-run-7r80z70c` 普通/trace逐调用环境各400 checks、`boundary-run-44qk97iw` 定向alias各44 checks，均rc0/空stderr/严格sanitizer隔离。原storage两窗因静态检出非法span整窗排除，修为真实window重叠/整数地址接缝后仅重跑受影响storage；九个环境/失败函数全文身份继承，不复跑环境/旧parity。有效运行窗903源码/201产物字节起止稳定，非持续监控；boundary构建窗六产物重编，只有最终201项身份匹配，不称构建窗产物字节起止稳定。
- **综合封存与限制**：`production-effective-delivery-v2.json` SHA-256 `0564192f595f683759fde85869b2b3344c3718530905c82d48c0f524c5eafd02` 汇总旧/新有效证据、身份及独立审计。边界审计v2核工件；其误核Python身份目标的结论由v3更正为实际九个C++函数，原错保留，v3 SHA-256 `0e60db0bfdfa729d0798bfdb42bd29a5414fe1e3f082226b14629a7178b6ef78`。审计均不复算数值、不代替人工验收；全部dirty=true/formal_clean=false，不读真实权重。覆盖/限制只归MODEL §4，入口归BUILD §7；详细修复/逐窗身份在上述封存，压缩前记录另留同根 `p0066-before-evidence-compaction.md`。
- **实现前核定**：`scratch/p0066-next-step/review-and-validation-plan.md` 留只读工件/静态审阅与预算方案。既有封存SHA、有效计数和645受测依赖文件、215生产/ref文件、旧201产物匹配，九环境函数全文继承；当时仅四页知识/过程页不同，不重算数值。C++ hc_post内部失败与真实工具/合成缺口由下项接收，不将核定冒称生产终审或真实结果。
- **新增实现与合成（已审）**：`scratch/p0066-implementation/implementation-effective-delivery-v2.json` SHA-256 `c3c30cc9c5b72415b8daa575613eb58c05a575718d95e9e10333a14ae8044ef7` 封存主控窗口、全部原失败与身份继承，19方法跨25次执行形成有效集，含两项新增长期报告路径/发布回归；原17方法v1封存保留，非最终源码全套单窗。三配置新增构建/专项flags、hc-post各192 checks；F32两shape普通/trace12执行与BF16六执行匹配独立期望。工具五步一次参照/两转换共享三配置六模式28230项；报告 `tool-roundtrip-report.json` 与原始流同根保留。CLI路径六例、fake发布门禁五例通过；静态审阅所见两项报告门禁已修。908源码端点、688受测闭包与165新产物核身份，旧201产物未覆盖；ASan hc-post窗仅Python工具变动，补窗仅外层发布变动，原非稳定/失败不抹平。旧生产/ref/tools未改，不复跑旧全量；临时合成载荷清理及继承边界归MODEL §4。全部dirty=true/formal_clean=false，该窗无真实checkpoint或采样；用户随后审议同意本轮生产/合成及披露限制，进入单Release一步trace、整组900秒上限的非正式采样。完整真实矩阵与总预算另待核定，不自动启动集中长跑。

- **有界真实采样（未完成，不计通过）**，ENV-A：`scratch/p0066-sampling/sample-01-report.json` SHA-256 `2ff020a419a72d89e35be4c08cb932ef085b93f1890c0f9b5cd3c6a03716042a`。单Release一步trace在worker900.383秒到限停止，总窗口900.985秒；group_gone=true、无残留采样进程，908源码/55Release产物起止稳定。37张量绑定后，两层wo_a各67108864字节转换及核验包络分别240.923/236.916秒，最后事件在546.647秒；其后353.736秒无细阶段记录，不能区分重验证或已进入参照，无已记录完成oracle步/执行比较。pass=false、dirty=true、formal_clean=false，原始流与现场保留，不自动重跑；成本核定见同根 `sample-01-cost-review.md`，尚不能可靠估五步预算，建议先补细阶段计时及超时诊断，再核定后续采样/真实预算。

- **采样诊断与去重补强（已审）**，ENV-A：`scratch/p0066-timing/timing-effective-delivery.json` SHA-256 `8445738e4d1249df31bc939a2112116601172f1f0a23ed92e879d6c90513a94d`。只改新验证工具/监督器及三项测试，保留所有重读/哈希/身份边界，以运行内不可变对象身份跳过重复解码。Release合成五步9410项位匹配；370次raw读取仅37次解码、12次converted读取仅2次解码，独立spy/八类漂移拒绝、Full/Reuse假超时定位及原异常保真通过；三新增与十一受影响回归有效。原计时回调offset缺失及end缺elapsed两失败留存，只补失败；既有测试方法AST、生产/ref/执行器及165产物未变。该补强窗无第二次真实采样或真实提速论断；用户随后要求继续，按单Release一步trace900秒安排第二次采样，不能自动延长、重试或启动五步。

- **第二次有界采样（未完成，不计通过）**，ENV-A：`scratch/p0066-sampling/sample-02-report.json` SHA-256 `deada74c84fc7ecc3287c2b007e18a5b43f6504a8c3309629f30cde15750f2ae`。worker900.468秒到限，总窗口901.088秒，group_gone=true，无残留；908源码/55Release产物起止稳定。两层C++转换合计1.069秒、独立Python核验321.121秒，首次converted加载/对应检查合计123.400秒；后续raw边界约0.36～0.38秒、converted约0.09～0.10秒。约494秒进入上游Full参照，至到限至少405.834秒未完成首步，未达Reuse/C++比较，不据此判新实现错误或外推五步总时长。诊断见同根 `sample-02-cost-review.md`；不第三次原样重跑，建议另审分段产物身份继承/复用，完整真实门禁仍未成立。

- **显式Full继承与有界新路径（已审）**，ENV-A：`scratch/p0066-source-inheritance/source-inheritance-effective-delivery.json` SHA-256 `8edec6c86bbb80b16a56c39b9f2c699ea0451802d2a12014832b59e8e7ca8916`。新三方法跨六次执行形成有效覆盖，继承/重算五步各9410项、采样一步trace589项；独立profile证Full零调用/Reuse五次，错源值由实际C++位比较检出。原字段/错误码断言、误判sample及转换身份误归io保留，修后只补失败；22旧方法AST不变，另四项受影响回归通过。helper信任锚定向复核关闭，真实报告/50 Python依赖/实际输入前缀短预检通过；非任意恶意进程内存认证，不称最终源码全套单窗。
- **新路径真实一步通过，非最终验收**：同根 `real-01-report.json` SHA-256 `f6b8e6691c279b3f780d41a9d44782cd251a06adb96a30a041da90e4e0a453c3`，外层799.042秒、未到900秒上限，43371项逐位一致；完整五步源报告来自获审P0061、核20源张量，Full Python零调用，C++仍实际Full→Reuse，新子层Python求值一次。三子进程rc0/空stderr，909源码/55 Release产物起止稳定，运行后无该采样进程且临时工作目录清理；成功报告不含supervisor细节，不冒填group_gone。source核验继承5.732秒、本层独立转换核验161.945秒、新Reuse参照444.176秒、C++9.048秒；成本记录同根 `cost-review.md`。全部dirty=true/formal_clean=false，一步不勾五步真实门禁。运行后仅显式目录0700，umask=0非数值探针通过，按身份继承而不重跑本次真实；原受测哈希保留。五步单份新Reuse参照共享Release普通/trace的预算基线约43分钟，建议60分钟硬上限仅为待核提议，不保证线性时长、不自动启动；干净增量及最终人工关口保留。

- **固定候选干净增量（已审）**，ENV-A：受测`aa9837e`独立源码外干净检出；`scratch/p0066-formal-20261107/incremental/`三配置构建/strict-FP与sanitizer选项、精确注册通过，24个新增原生/12个旧Reuse主体/runtime直接回归、11组共享scalar共84执行通过。checkpoint首25方法23过、两项单执行器sample因全局ASan标记追加第二执行器而正确拒绝，原窗保持失败；不改源码，仅单Release补这两项通过，形成25有效/27次执行，非25方法最终单窗全过。各窗909源码/207原生产物端点稳定，构建期产物变化不称恒定；dirty=false、无skip/非预期sanitizer。旧参照/变体及已审长链按身份继承，不复跑；唯一五步Release普通/trace真实在同一干净候选执行，整组3600秒上限，未超时且不再重跑。

- **唯一集中五步真实（已审）**，ENV-A：`scratch/p0066-formal-20261107/real-05-window/real-report.json` SHA-256 `0a4d641ee0900f9cd4d764fa957af367dbece4ddd19d99719d8fe20b4d711490`，外窗`window-report.json` SHA-256 `775758e164f0f51b014b51b31b2e82ac4ef40ef6ef4fda25e58a65effc3441c7`。aa9837e干净固定候选一次五步Release普通/trace，共享一份新Reuse参照五次，Full Python零重算；P0061完整源证据核五步实际输入/20张量/50 Python依赖，源转换核验继承、本层完整独立核验。普通153875/trace230675，共384550项按位一致；四子进程rc0/空stderr，总2670.319秒，未触3600秒上限，无重试/扩矩阵。formal_clean=true、dirty=false，909源码/69 Release产物及wrapper起止稳定，非持续监控；临时载荷已删、报告保留hash/完整核验与原始流，成功报告不冒填supervisor字段。实际人工输入、短历史/全选及未见特殊值限制只归MODEL；用户已最终审议同意证据、披露限制与知识充分性，真实门禁据明确批准登记，不以测试自行代替人审。后续记录与知识变化不重跑长验证。

- **本轮封存与独立核查**：`scratch/p0066-formal-20261107/formal-effective-delivery.json` SHA-256 `168c44bac3070c059b7d7e7fe46787346e49644acb4df1ef2a1442025b5b5b3b` 汇总2737工件指纹、原失败/补验、候选/旧证据继承及四页纯知识/状态差异；受测数值/绑定/ref未改。独立增量/启动审计支持记录一致；完成审计`independent-real-audit.json` SHA-256 `0e0fd1c70c2d038328331b4b81d4b6c06de5db4523504913ac670781f764ca2d` 核909源码/69产物、源封印、四子进程及两模式逐步字段账本一致，无记录阻塞。均只核工件、不复算模型、不代替最终人工审议；外层stderr为合法阶段进度，不与四子进程空stderr混称。严格仓库检查E=0/W=0/I=0、差异格式及修改页路径引用通过；本轮仅候选提交，四页后置登记未提交，不合入/推送/改VERSION，不因登记再次长跑。

### 评审处置

- 2026-11-06：用户同意范围并要求起草，随后审议通过草案、要求按 D0011 继续减负；再审议同意差异契约与 D0058 并要求继续实现，D 转 accepted，从结项 main 建本项分支进入独立 Python 组合参照。用户随后审议同意参照/30方法有效证据及披露限制，要求继续实现，进入 C++ scalar；用户再审议同意已披露生产进展并要求继续，本轮先补独立证据审计与生产存储/失败观测/逐调用环境差额；新增证据、生产充分性、真实权重及最终人工关口保留，未将本轮新结果追认为预先获审。
- 2026-11-06：用户审议同意合入缺口与减负建议并要求推进下一步：核定已有生产补强证据，明确一次性、预算受控的真实验证方法。完整真实对照不作逐 commit 门禁，允许先形成可构建候选；不默认六模式笛卡尔积或开发/正式双跑，合入前按身份继承。此次推进不含提交、合入或启动真实长跑授权；真实执行矩阵/预算及最终人工关口保留。
- 2026-11-06：用户审议同意上述核定与下一步实施计划，授权补C++ hc_post内部失败短探针、layer.20→21 checkpoint工具/执行器、独立合成夹具及三配置新增验证，并实现但不运行真实采样的15分钟整进程组成本保护；不读取真实权重、不提交或合入，不改旧oracle。实际交付/证据与最终人工关口仍待核定。
- 2026-11-06：用户审议同意本轮已交付生产补强、19方法有效合成及披露限制，并要求继续；边界/生产/后段失败关口据此登记通过。下一步限已有Release执行器的一步trace非正式真实采样，包含绑定/两转换/参照/执行整组900秒硬上限，到限停止、不自动重试或升级五步；完整矩阵、干净候选及最终预算/合入另待核定。本次不提交、不合入、不修改VERSION。
- 2026-11-06：用户同意先补清载荷检查/Full/Reuse参照/执行比较的阶段计时与超时诊断，并仅消除有证明的重复解码。保留原检查时点、重读/哈希及身份保护，只跑短合成回归；不再次读取真实权重、不启动第二次采样或增加预算，不提交或合入。
- 2026-11-06：用户在补强结果及第二次有界采样建议后要求继续；登记补强已审并按同一单Release一步trace、整组900秒上限运行第二次非正式采样，不自动延长或重试，不启动五步/多执行器，不提交、不合入或修改VERSION。

- 2026-11-06：用户明确同意缩减重复验证范围并要求修改开始：Full 源端继承已审完整证据及身份，不再重算其 Python 全链；真实独立对照集中到 P0066 新增子层，C++ 源端仍实际求值并核对继承记录。保持五步本层状态/正式结果/新增接缝门禁与干净候选增量，完整长验收不作逐 commit 门禁。先实现显式继承、短合成正负控；预检成立后仅一次单Release一步trace900秒新路径试跑，不自动扩成长跑，不提交或合入。

- 2026-11-07：用户审议同意显式继承/短正负控及真实一步结果，要求按推荐推进；核定一次五步真实矩阵仅Release普通/trace，共享一份新Reuse参照与两角色转换，Full按获审证据继承，整进程组3600秒上限，不自动重试/延长或加执行器。随后明确授权仅创建当前P0066候选提交，源码外干净固定检出完成三配置新增/直接回归，再执行上述唯一真实验证；不合入、不推送、不改VERSION，最终证据/知识人工关口保留。

- 2026-11-07：用户明确“我审议同意，继续推进合入”，最终接受固定候选干净增量、唯一五步真实、全部披露限制及知识处置，授权本地`--no-ff`合入并完成生命周期；只提交后置知识/证据记录，合并提交同步completed/knowledge updated/followups=[]、STATUS与VERSION 0.1.65→0.1.66。不重跑已审长验证，不推送或打tag。

### 提交

- `aa9837e4070ef1b366c1941de5b4557b6434aa1e`：按明确授权创建首个固定候选，含已审开发证据及原始dirty/formal_clean限制；独立`--no-local` clone detached检出，源码外三配置增量已执行，五步真实已在核定预算内通过。受测候选自身不循环回填SHA，外部记录归`scratch/p0066-formal-20261107/`；该候选原状态active、knowledge pending及VERSION不回写，最终生命周期只由本次合并提交同步。
- `1ec5eaf` / `efadc9d`：登记实际交付/覆盖限制、正式证据与最终人工合入授权；不改受测数值实现，不重跑长验证。本地合并结果及最终身份记录归`scratch/p0066-formal-20261107/merge-result.json`，不改写受测报告。

## 收尾

- 验收或停止依据：completed；用户已最终审议同意全部约定交付、证据、披露限制及知识充分性并授权合入。受测aa9837e干净三配置增量、25方法跨窗有效合成及唯一五步Release普通/trace formal_clean真实384550项通过，独立非数值核查无记录阻塞。后置1ec5eaf/efadc9d仅知识/状态，受测数值/绑定/ref不变按身份继承；本地`--no-ff`合并提交同步P/STATUS结项及VERSION 0.1.65→0.1.66，不重复长验证。
- 知识处置：updated；新增组合与存储契约归[RATIO1_REUSE_ATTENTION_SUBLAYER](../docs/RATIO1_REUSE_ATTENTION_SUBLAYER.md)，覆盖/限制归[MODEL §4](../docs/MODEL.md#4-精确性链条)，复现与继承入口归[BUILD §7](../docs/BUILD.md#7-测试清单)，理由归[D0058](decisions/d0058-ratio1-reuse-attention-sublayer-commit.md)；知识充分性已获人工核定，原始流保留既有封存而不复制，followups=[]。
- 剩余义务：无；followups=[]。范围外方向、未测输入/硬件不自动成为后续承诺；仅本地合入，不推送或打tag。
