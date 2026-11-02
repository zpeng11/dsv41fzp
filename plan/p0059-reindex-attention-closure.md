---
id: P0059
title: 建立 ratio-1 Reindex 主注意力单步组合参照、生产 scalar 与 layer.20→layer.24 真实权重闭环
status: completed
created: 2026-10-31
updated: 2026-11-02
knowledge: updated
docs: [docs/REINDEX_ATTENTION.md, docs/REINDEX_INDEXER.md, docs/RATIO1_KV.md, docs/RATIO1_ATTENTION.md, docs/CANDIDATE_INDEXER.md, docs/COMPRESSED_ATTENTION.md, docs/SPARSE_ATTENTION.md, docs/ATTENTION_PROJECTION.md, docs/ROPE.md, docs/QUANT.md, docs/MODEL.md, docs/BUILD.md]
bench: []
decisions: [D0011, D0039, D0048, D0049, D0050, D0051]
followups: []
---

## 意图

接续已结项的 P0056～P0058，补齐 ratio-1 Reindex 从池内重检索到主注意力输出的消费断口。在源层正式候选池、共享双路历史及本层显式 SWA 快照上，让本层重新选出的主 KV 行实际参与注意力并影响 hidden。同一 P 交付独立 Python 参照、生产 C++ scalar 与 layer.20→layer.24 真实权重交接；入口按 Reindex 能力定义，固定层只作验收切片，不推定完整层、连续跨层 hidden 前向或运行时成立。

## 验收

- [x] **组合契约与决策审议**：[REINDEX_ATTENTION §1～§5](../docs/REINDEX_ATTENTION.md) 与 [D0051](decisions/d0051-reindex-attention-composition.md) 已获用户审议通过，进入独立参照与新增验证；显式材料、同次接线、消费域、接口/正式结果及整体失败边界只归契约，旧 oracle、公开语义、格式与认证预算不变。
- [x] **独立参照与同次接线**：契约 §2～§3 的普通/trace 共核心参照、独立期望及45方法新增有效覆盖已交付；用户审议通过参照、三稳定窗证据、独立审阅/审计及覆盖限制，进入生产 scalar 阶段。生产仅对照验证链上一级，不以生产副本或旧报告拼接充当期望，实际覆盖只归 MODEL §4。
- [x] **有界读域、映射与错误检出**：按契约 §2 验证池内两路预检、池外不读与只解码选中主行。覆盖首位置、当前行可见、窗口边界、非连续块、末块截断、超过选择上限及真正裁剪候选块的历史；证明池外高分/非法载荷不改变结果，池内非法材料在求值前拒绝。独立接缝期望及适用实际生产源码变体须检出 qr 串线、误用源层选择、池内下标误作全局槽或 SWA 偏移错误；主行错误消费须实际改变 hidden，拒绝/崩溃/执行器故障不计数值检出。不据结构有界作整条链复杂度或性能论断。
- [x] **生产 scalar 与统一交付**：契约 §4 的 df_attn 完整模型 scalar、公共消费头与最小同核心观测交付；联合预检、存储/尾部、完整 MXCSR、资源/环境及晚阶段失败后的统一交付按契约验证。正式选择的时步/可见前缀、借用及失败不提前发布成立，不引入下游 Reuse 执行，不复制数值真源。生产、跨稳定窗增量证据及限制已获用户审议通过，进入真实权重集成。
- [x] **layer.20→layer.24 真实消费闭环**：按契约 §5，在同一 checkpoint 快照实际执行源层双路生产/Full 与消费层 Reindex/主注意力，比较正式材料、交接身份、双方正式产物及必要接缝；各层下一步仅续接各自正式局部 KV。不手造上游、依赖 trace/工作区协议或拼接旧报告；两层受控输入不称连续 hidden 前向、真实模型激活或质量证明。缺材料、绑定/协议/执行器及身份故障非零退出、不 skip，真实证据与限制保留人工审议。
- [x] **增量与正式证据**：继承已审前置证据，仅执行本项新增验证及实际修改影响的直接回归，不重跑旧全量、旧长验证或同阶段已封存证明。大历史裁剪/读域/映射优先合成验证，合成与静态审阅稳定后集中真实组合，一次新参照供普通/trace 及多执行器复用。源码外独立干净检出完成 ENV-A Debug/Release/core ASan+UBSan 新增增量及正式真实对照，无 skip、告警或非预期 sanitizer 报告，formal_clean、dirty=false、运行窗口身份稳定；不作性能论断，正式证据保留最终人工审议。
- [x] **治理、知识与人工收尾**：草案、契约/决策、参照、生产、真实权重及最终证据/知识充分性保留人工关口。实现走本项短命分支，计算/量化提交携带有效 Oracle；合入前完成严格仓库检查及修改页引用核对。按 D0011 单源归档，最终获准后 --no-ff 合入，VERSION 仅随合并流程递增 patch，同提交同步 P/STATUS、knowledge 与 followups；不以测试通过或合入代替人工验收。

## 记录

### 范围与依据

- 直接前置为 [P0056](p0056-reindex-indexer-closure.md)、[P0057](p0057-ratio1-kv-closure.md)、[P0058](p0058-ratio1-attention-closure.md)，均已结项，无移交。候选池、池内检索、同源双路行及 Full 主体规则保留原契约；本项唯一新增组合、消费域、接口和真实绑定归 [REINDEX_ATTENTION](../docs/REINDEX_ATTENTION.md)，取舍归 [D0051](decisions/d0051-reindex-attention-composition.md)，两者已获审。
- 拟交付独立参照、Reindex attention scalar/公共头、最小私有观测、增量验证及固定 layer.20→layer.24 测试侧真实交接工具/执行器。官方来源、模型常量、层映射与 ENV-A 只经新契约路由；遵守 D0039 非逐层包装路线，不新增固定层生产入口，不扩大旧 ratio-2/Full 公开责任。上游在新组合中实际执行，仅新增交接与消费责任，不重验已审算法。
- 范围外：ratio-1 Reuse 主体及下游执行，跨步 runtime、历史容器、session/共享调度/所有权/回滚，mHC/attn_norm、FFN/MoE、完整 Block/模型与跨层 hidden 连续前向，CED/prefill/replay、通用 batch/多序列/任意 ratio 或 shape，生产加载器/新 pack、SIMD/CUDA/多卡及性能优化。P0005、只读镜像与冻结工件不变，不声明 minor 里程碑。
- 按 D0011，新知识只在上述契约/D 归档，既有算术和绑定正文留原位；MODEL §4 与 BUILD §7 仅在实际交付后登记覆盖/入口。本 P 只留范围、验收与证据指针，STATUS 只记状态。

### 最终证据

- **独立参照交付（已审）**，ENV-A：新增普通/trace 共核心、独立期望与45方法有效覆盖，三稳定窗共58次方法执行。首窗44方法中32通过，保留12方法辅助失败/报错；其中 latest 错形状假绿另作无效，随后13项定向修补通过。已过 inverse-base 子例原样提取继承、不重跑；最后仅对新增同材料正确基线的错映射方法补证通过。参照核心三窗身份不变，31项有效已过方法 AST 未改，不追认为最终源码全套单窗通过。实际覆盖/限制只归 MODEL §4，运行入口归 BUILD §7。
- 原始日志、逐方法 summary、743份源码起止指纹、各窗新增源码快照及继承映射归 `scratch/p0059-reference/`；交付 `reference-delivery-1793454280065197056.json` SHA-256 `065f529c68cdc8464f774c1864cb32775b3dc0ea53f92c19a74700fd8f5abe0e`。非数值完整性核验 `audit-1793454294205446806.json` SHA-256 `c07262cda93a9751f1a7ce56f0777758029d3255cfea584916fb9299d8343652`，零问题；继承409份参照/测试/只读与冻结材料捕获后未变，与 HEAD 相比仅新增测试注册行。独立参照/测试静态审阅及修补短复核无剩余核心阻塞，错映射同材料正确/错误实际路径分别匹配独立期望并改变 hidden。
- 独立非数值审计 `scratch/p0059-reference/audit-1793454571329115393.json` SHA-256 `52ca951bfd54a4b7b1ad90f5b1369ba7fae67fe620c597675f393aa87e87e3d7`，18项检查全部通过，无阻塞；核对有效覆盖、原始工件/源码身份、继承及注册，不重算数值。仅配置核对 Debug/Release 同一 Python 命令及精确环境，core/quant sanitizer scope 不注册，原始配置/CTest JSON 与 `registration-report.json` 在同目录 `registration-1793451897945101534/`。`scratch/p0059-reference/evidence-seal.json` 独占封存80份原始/快照/报告工件，SHA-256 `ff55ffde6a9ce421b9ccc6c40428563550127a9e4f9181e12b5d7f750444ac9d`；生成的 CMake 配置树不封存，其原始配置与注册 JSON 均保留。未执行旧套件、C++ build 或真实权重；本阶段 dirty=true、formal_clean=false，不作性能论断，不替代参照人工审议。

- **生产 scalar 交付（已审）**，ENV-A：完整模型公共入口、私有同核心观测及测试侧协议/驱动已交付；三配置12个有效原生结果（修补后 consumer/contract 六个，继承原窗 environment/certification 六个），34方法有效共享上级对照（三十四次首轮执行加四次定向补证，共38次），三类实际源码变体均正常完成并在定向字段检出。首次导入零方法失败、首轮31通过/3失败、其中一项 disagreement 表面通过被剔除；有效集合为原窗30方法加最终四项补证，不称最终源码/二进制单窗全套通过。仅追加受私有接缝提取影响的九个三配置 Reindex 原生回归及三个 Release 直接数值检查；后者完成比较后因报告 bytes 序列化失败，仅从保留原始工件修复 summary，不重算。覆盖与限制只归 MODEL §4，运行入口归 BUILD §7。
- 生产原始命令/退出/stdout/stderr、753份源码起止指纹、三份全源码快照、二进制身份、逐方法与源码变体工件归 `scratch/p0059-production/`；交付 `production-delivery-1793457674721595423.json` SHA-256 `bb4eb297f92a376717d60209fc8a6e7953339c2105c2b7658f8786c244bfe879`。原始29命令窗身份均稳定，包含保留的辅助/失败窗；无效原生探针、fake假绿、晚阶段到达断言及编译名查找修补分别留处置记录。旧原生源无同期副本、驱动首轮源为事后逆补且匹配原窗哈希，均不追造同期快照；旧数值/变体证据保持其原受测执行器身份，最终执行器只执行四方法补证。
- 核心/私有提取及修补局部静态审阅无剩余实质问题；主线非数值审计 `audit-production-1793457686150479783.json` SHA-256 `abceb003f4f6f4b5bc07b6fec91d381339c042871589dc4de5bf7dc7b843233d` 零问题。独立非数值审计终版 `audit-production-final-independent-1793458096959214358.json` SHA-256 `8aca0af11f442af5a844980bd54baf3cc8d5d14ea577d29463b7be1c4a6e75b1` 无阻塞，核240份报告、19份当前源码、9份二进制、29窗145工件与有效继承；90份已审材料及80份参照封存工件未变，不重算数值。该独立审计曾为纳入两份后置说明原位改写，初版字节未保留，终版不称自创建起不变；前后哈希与真实经过见 `audit-update-provenance-1793458302831488305.json` SHA-256 `b4ea57ca7d199a4c180b62bf966f4b9d0be83b7610313827e058ae7fb8d74366`，原交付包未改。
- 本阶段最终独占清单为 `scratch/p0059-production/evidence-seal.json`，覆盖原始工件、快照、交付、审计/补充说明及交付后文档身份；不含 CMake 生成树，不回写原交付包。严格仓库/格式与内部链接检查及已审参照完整性核验另保留原始日志。本阶段 dirty=true、formal_clean=false，未复跑旧全量、旧长证明或已审参照，未运行 checkpoint；无性能论断、commit、merge、push 或 VERSION 变更，生产人工关口未越过。

- **双层 checkpoint 集成交付（已审）**，ENV-A：新工具/测试专用执行器按契约 §5 同快照选择绑定两层材料、各自转换 wo_a，实际串接正式行生产→Full 池→Reindex 主体及双 SWA 续接。三配置只增量构建新目标，配置/注册/编译选项检查通过，无编译告警或 stderr；修补构建的 Release/core ASan 宽窗仅 Python 测试文件变化，188份实际编译输入起止稳定，不称全仓稳定。旧核心、工具、参照及冻结材料未改，已审证明不复跑。
- 新增合成30方法有效覆盖跨三稳定窗共56次执行：首窗30方法10通过/18失败/2报错；第二窗只补20项，14通过/6失败；最后只补六项全部通过，零 skip。首窗50次及第二窗23次 subtest failure 与方法计数分开记，原始失败/源码快照/修补diff全部保留；工具 trace 前缀、fixture scale角色、测试环境/诊断/计数及完整性门禁修补留处置记录。10项与14项原身份有效结果经独立局部复核继承，末六项对真实原始正控核源码/二进制及重建材料/输入后复用，不重求主成功参照；post-oracle漂移与单执行器工件链仍实际执行，不称最终源码全套单窗通过。完整集合归 `scratch/p0059-checkpoint/effective-synthetic-selection.json`；独立非数值审计 `audit-synthetic-independent-1793464036362512906.json` SHA-256 `9f67dac9e8df3642e0c5ce3a1e15931c8a2848a8dbeb440d283e459fe13e7ae4` 零实质问题，589份继承材料与80/2480份参照/生产封存工件未变。
- **完整形状五步真实六模式通过（工作树，已审）**：快照与完整原始绑定/输入/逐步产物见 `scratch/p0059-checkpoint/real-1793463509667458489/report.json` SHA-256 `f956b73d81f6cffe8c5a41a58ece4ce58ee8e958307afd0031a68eaf32b99f23`。一次新组合上级参照实际逐步求值，三配置普通/trace共3,431,658项载荷比较；双转换与六模式共八进程、子进程stderr全空，未见sanitizer异常。外层 `real-shared-1793463509563143644/` 的757份源码与三二进制起止稳定，内层17身份边界稳定；dirty=true、formal_clean=false，不替代独立干净正式证据或人工验收。
- 主线非数值真实核验 `audit-real-1793470883847797499.json` SHA-256 `30e63a0200746c0cd9e72dc03fcbb578c1d0e46a03f89c80ca74f88c9161d597` 零问题；独立核验 `audit-real-independent-1793476580865604878.json` SHA-256 `6f0a2596e21165caf39bbb93c6a0641e6cb4075d7ce560b4d0b5f068d391d21a` 零实质问题，核35份原始工件、510份mode字段指纹、正式双路前缀/池交接与各自current KV递推，不重新读取权重或复算模型数值。报告command省略-I、消费转换canonical标签沿源helper键及内层197源闭包窄于外层757，均明确记为元数据/覆盖限制，actual argv、layer.24原始区间及外层稳定证据保留。覆盖与限制只归 MODEL §4，操作入口只归 BUILD §7。
- checkpoint 阶段全部证据归 `scratch/p0059-checkpoint/`；交付 `checkpoint-delivery-1793476834535415309.json` SHA-256 `b86993857ef357301cac6accb6691741dfefe0e1409ae45cd1786c5f893b7b65`。本阶段独占封存入口 `scratch/p0059-checkpoint/evidence-seal.json` 纳入原始窗口/源码快照、审计/继承说明及后置文档身份，不覆盖旧交付。初始实现期语法/结构辅助失败无原始日志或失败源副本的限制已披露，正式方法窗有同期完整快照；不重造历史工件。未开始独立干净正式阶段，无commit、merge、push、tag、VERSION变更或性能论断；真实/正式证据及最终知识充分性人工关口保留。

- **独立干净正式证据（已审）**，ENV-A：受测提交 `df8aa4fde4d32a3421df81b31f0b0b6fadcf841b`、VERSION 0.1.58 的源码外独立 clone 完成三配置构建/编译选项与9/9/8注册精确核对、12个原生结果、一次34方法 scalar 及一次30方法 checkpoint 合成，各新增套件于固定候选单窗全部通过，无error/skip、构建告警或非预期sanitizer报告。757份源码起止稳定；二进制有效哈希链自注册开始，configure/build/flags的空监视映射不称构建产物前后恒定。已审45方法独立参照、三类源码变体与旧直接回归只核身份继承，不重跑；原80/2480/5959份阶段封存字节未变，不重标历史跨窗结论。
- 正式真实 `scratch/p0059-formal/real-1793507335776492954/report.json` SHA-256 `ffa66726d053fe863da4d7c83fa30a403dfe306c98a99463ae549eefffa45377`：同快照完整形状五步、新组合参照共享三配置普通/trace，共3,431,658项载荷比较、双转换与六模式共八进程全部成功，子进程stderr全空；dirty=false、formal_clean=true，内外源码/二进制身份稳定。人工双输入与短池全选等限制只归 MODEL §4，不冒称连续hidden或质量证明。
- 主线非数值审计 `scratch/p0059-formal/audit-formal-1793514752764932898.json` SHA-256 `db7fa94f786c841acffea187aefe301e15570d8645826cab0f8798ddd169ba3f`，1477项检查通过、零失败/未完成；核原始字节、510字段指纹及正式前缀/池和双current KV递推，不复算模型或重新读取权重。独立增量审计 `independent-incremental-audit-1793509838745858301.json` SHA-256 `1c90704db82aefd96cafa66edafccd59e3550f0add1d212e613e25376e242b7e` 核26命令窗及1173文件，保留clone/checkout非标准窗元数据、二进制链起点和scalar raw无逐子进程完整环境/时间三限制；其范围仅增量，不标作真实审计。报告command省略-I，实际启动另有 `real-launch-invocation.json` 主线旁证；主审计自动发现逻辑未消费该字段的限制原样保留。首次执行前辅助脚本的签名、日志类型/报告落盘顺序及审计process元数据字段修补各有独占说明，无受测源码修改或真实重跑。

- 独立真实审计 `independent-formal-real-1793516001243768484.json` SHA-256 `bdcb54ca3d3ed124feda61996ac5970324490a42d06292c01ad43e66b2c4bb38` 与联合入口 `independent-formal-joint-1793516001243777133.json` SHA-256 `9ec1e3142819438ebe13e33124c03173401060c55b1cd4a15f369b568573713b` 均无实质问题，路径均在 `scratch/p0059-formal/`；独立核1236份受审工件、35份真实raw、510字段指纹与245项保留字节FNV，并核757源与三二进制，未复算模型。联合入口保留增量/真实原报告范围与限制，不把增量-only审计重标真实。正式交付 `formal-delivery-1793516058677683178.json` SHA-256 `13e45bd85be4cfb7134f3f290ad8a2041efb18e31022f3a4f5e53f8448835dcb` 绑定26增量命令窗、独立真实窗及1251份交付前工件；后置文档快照与静态检查另以独占工件纳入最终 `scratch/p0059-formal/evidence-seal.json`，不回写原交付包。用户已最终审议通过正式证据、覆盖限制及知识充分性，并授权本地归档/合入；受测候选与 VERSION 身份保留，终态及 patch 递增在本次合并流程同步完成，不把合并元数据冒充重新运行的数值证据。

### 评审处置

- 2026-10-31：用户同意 ratio-1 Reindex 主注意力单步消费与真实交接范围并要求起草新 P；登记 draft。
- 2026-10-31：用户审议通过 P 草案并要求按既定文档减负原则继续；转 active，形成单页契约与 D0051 提案。
- 2026-10-31：用户审议通过 REINDEX_ATTENTION 与 D0051 并要求推进实现；D 转 accepted，建立本项短命分支，进入独立参照与新增验证，后续人工关口保留。
- 2026-10-31：用户审议通过独立参照、45方法有效覆盖、三稳定窗证据、独立审阅/审计及覆盖限制，进入 C++ scalar、公共消费与新增生产验证阶段。

- 2026-10-31：用户审议通过生产 scalar、34方法有效覆盖、三配置有效原生结果、实际源码变体、跨窗继承与审计限制及最终封存；登记有界读域/生产验收，进入同快照 layer.20→layer.24 真实权重交接实现与新增验证，后续真实/正式证据及最终人工关口保留。

- 2026-11-01：双层 checkpoint 实现、30方法有效合成及完整形状五步真实六模式交付，独立实现/测试审阅与非数值审计无剩余阻塞；待用户审议本阶段交付及限制，不提前勾选真实验收或进入独立干净正式阶段。

- 2026-11-01：用户审议通过双层 checkpoint 实现、30方法有效合成、五步三配置真实六模式及跨窗/工作树限制，并要求继续合入；执行方案获准，先本地固定受测提交与源码外独立干净正式增量/真实对照，不重跑已审参照或变体。正式证据与知识充分性最终人工验收后再实际 --no-ff 合入；不推送、不打 tag，VERSION 只在合并流程递增。

- 2026-11-02：用户最终审议通过已交付正式证据、覆盖限制及知识处置，明确授权本地归档提交、--no-ff 合入 main、patch 递增及同步结项；不复跑已审数值验证，不推送或打 tag。

### 提交

- `df8aa4fde4d32a3421df81b31f0b0b6fadcf841b` — 本地受测候选；包含已审实现、契约及阶段证据/批准记录，独立干净正式新增增量与真实组合绑定此 SHA，受测 VERSION 为0.1.58。
- `c76b6ba` — 正式证据、覆盖登记与最终人工验收/本地合入授权归档；不改变受测实现。
- 本项 `Merge P0059` 提交 — 本地 --no-ff 合入 main，同提交完成 P/STATUS 结项、knowledge=updated 与合并流程 patch 递增至0.1.59；未推送或打 tag。

## 收尾

- 验收或停止依据：用户已最终人工验收约定交付物、独立干净新增增量/正式真实组合、独立审计与已披露限制，并授权本地合入；严格仓库检查及修改页引用核对通过，本次合并同步完成结项，不重跑已审数值验证或以合入代替人工验收。
- 知识处置：updated；知识充分性已获最终审议。长期组合/接口与绑定归 [REINDEX_ATTENTION](../docs/REINDEX_ATTENTION.md)，取舍归 [D0051](decisions/d0051-reindex-attention-composition.md)，覆盖与限制归 [MODEL §4](../docs/MODEL.md#4-精确性链条)，运行入口由既有 [BUILD §7](../docs/BUILD.md#7-测试清单) 完整覆盖，不重复扩写。
- 剩余义务：无本项范围内剩余义务，followups=[]；ratio-1 Reuse、runtime/完整层/模型、GPU及性能等原范围外方向不自动成为本项欠账，P0060 为另获批准的新项。
